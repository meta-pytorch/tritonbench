import math

import torch
import triton
import triton.language as tl
from tritonbench.utils.env_utils import get_num_sms


@triton.jit(do_not_specialize=["M", "N"], do_not_specialize_on_alignment=["M", "N"])
def _rms_terms(X, Terms, M, N, BLOCK: tl.constexpr, W=None, DY=None, R=None, DW=None):
    pid = tl.program_id(0).to(tl.int64)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    live = i < M.to(tl.int64) * N
    x = tl.load(X + i, live, 0).to(tl.float32)
    if DY is None:
        value = x * x
    else:
        dy = tl.load(DY + i, live, 0)
        w = tl.load(W + i % N)
        rr = tl.load(R + i // N, live, 0)
        value = (dy * w).to(DY.dtype.element_ty).to(tl.float32) * x
        tl.store(DW + i, dy * (x * rr).to(X.dtype.element_ty), live)
    tl.store(Terms + i, value, live)


@triton.jit(do_not_specialize=["M", "N"], do_not_specialize_on_alignment=["M", "N"])
def _rms_rows(
    X,
    W,
    Y,
    R,
    Reduced,
    M,
    N,
    eps,
    BM: tl.constexpr,
    BN: tl.constexpr,
    DY=None,
    DW=None,
    BC: tl.constexpr = 0,
):
    pid = tl.program_id(0).to(tl.int64)
    if BC:
        column_tiles = tl.cdiv(N, BC)
        if pid < column_tiles:
            features = pid * BC + tl.arange(0, BC)
            acc = tl.full((256, BC), 0.0, tl.float32)
            for base in range(0, M, 256):
                batch = base + tl.arange(0, 256)
                indices = batch.to(tl.int64)[:, None] * N + features[None, :]
                mask = (batch[:, None] < M) & (features[None, :] < N)
                values = tl.load(X + indices, mask, 0)
                grad = tl.load(DY + indices, mask, 0)
                scale = tl.load(R + batch, batch < M, 0)
                acc += grad * (values * scale[:, None])
            tl.store(DW + features, tl.sum(acc, 0), features < N)
            return
        pid -= column_tiles
    rows = pid * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    offsets = rows[:, None] * N + cols[None, :]
    valid = (rows[:, None] < M) & (cols[None, :] < N)
    x = tl.load(X + offsets, valid, 0).to(tl.float32)
    w = tl.load(W + cols, cols < N, 0)
    if DY is None:
        if Reduced is None:
            variance = tl.sum(x * x, 1) / N
        else:
            variance = tl.load(Reduced + rows, rows < M, 0)
        r = tl.rsqrt(variance + eps)
        result = (x * r[:, None]).to(X.dtype.element_ty) * w[None, :]
        if R is not None:
            tl.store(R + rows, r, rows < M)
    else:
        r = tl.load(R + rows, rows < M, 0)
        dy = tl.load(DY + offsets, valid, 0)
        g = (dy * w[None, :]).to(DY.dtype.element_ty).to(tl.float32)
        if Reduced is None:
            z = x * r[:, None]
            projection = tl.sum(z * g, 1) / N
            result = (g - z * projection[:, None]) * r[:, None]
            if not BC:
                tl.store(DW + offsets, dy * z, valid)
        else:
            dot = tl.load(Reduced + rows, rows < M, 0)
            dvar = (-0.5 * dot) * ((r * r) * r)
            result = g * r[:, None] + (dvar / N)[:, None] * (2.0 * x)
    tl.store(Y + offsets, result, valid)


@triton.autotune(
    configs=[
        triton.Config(
            {"M_INCREMENT": M_INCREMENT},
            num_warps=w,
        )
        for M_INCREMENT in [1, 2, 4, 8, 16]
        for w in [2, 4, 8]
    ],
    key=["M", "N"],
)
@triton.jit
def _rms_norm_bwd_fused(
    DX,  # pointer to the input gradient
    DY,  # pointer to the output gradient
    DW,  # pointer to the partial sum of weights gradient
    X,  # pointer to the input
    W,  # pointer to the weights
    RMS,  # pointer to the rms
    stride,  # how much to increase the pointer when moving by 1 row
    N,  # number of columns in X
    M,  # number of rows in X
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    M_INCREMENT: tl.constexpr,
    N_POW_2: tl.constexpr,
):
    # Map the program id to the elements of X, DX, and DY it should compute.
    pid = tl.program_id(0).to(tl.int64)
    start_row = pid * BLOCK_SIZE_M
    grad_w = tl.full([BLOCK_SIZE_N], 0, tl.float32)
    cols = tl.arange(0, BLOCK_SIZE_N)
    if N_POW_2:
        col_mask = None
    else:
        col_mask = cols < N

    w = tl.load(W + cols, mask=col_mask).to(tl.float32)[None, :]

    for cur_row in tl.range(0, BLOCK_SIZE_M, M_INCREMENT):
        rows = start_row + cur_row + tl.arange(0, M_INCREMENT)
        row_indices = rows * stride
        row_mask = (rows < M) & (rows < start_row + BLOCK_SIZE_M)

        rms = tl.load(RMS + rows, mask=row_mask).to(tl.float32)[:, None]

        if N_POW_2:
            index_mask = row_mask[:, None]
        else:
            index_mask = row_mask[:, None] & col_mask[None, :]

        indices = row_indices[:, None] + cols[None, :]

        # Load data to SRAM
        x = tl.load(X + indices, mask=index_mask, other=0).to(tl.float32)
        dy = tl.load(DY + indices, mask=index_mask, other=0).to(tl.float32)

        # Compute dx
        m = (dy * w).to(DY.dtype.element_ty).to(tl.float32)
        row_dot = tl.sum(m * x, axis=1)[:, None]
        scale = -(1.0 / N) * rms * rms * rms
        dx = rms * m
        dx += scale * row_dot * x

        # Write dx
        tl.store(DX + indices, dx, mask=index_mask)

        z = (x * rms).to(X.dtype.element_ty)
        grad_w += tl.sum((dy * z).to(DY.dtype.element_ty).to(tl.float32), axis=0)

    tl.store(DW + pid * N + cols, grad_w, mask=col_mask)


class RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, normalized_shape, weight, eps):
        n = x.shape[-1] if x.ndim else 0
        use_triton = (
            x.is_cuda
            and x.is_contiguous()
            and x.numel() > 0
            and 0 < n <= 65536
            and weight.shape == (n,)
            and weight.is_contiguous()
            and weight.device == x.device
            and x.dtype == weight.dtype
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and isinstance(eps, (int, float))
            and eps > 0
            and torch.cuda.get_device_capability(x.device) == (10, 0)
        )
        if use_triton:
            m = x.numel() // n
            bn = triton.next_power_of_2(n)
            bm = min(8, max(1, 4096 // bn))
            y = torch.empty_like(x)
            rms = (
                torch.empty(m, dtype=torch.float32, device=x.device)
                if any(ctx.needs_input_grad)
                else None
            )
            with torch.cuda.device(x.device):
                variance = None
                if x.dtype != torch.float32:
                    squared = torch.empty((m, n), dtype=torch.float32, device=x.device)
                    _rms_terms[(triton.cdiv(x.numel(), 1024),)](x, squared, m, n, 1024)
                    variance = squared.mean(dim=1)
                _rms_rows[(triton.cdiv(m, bm),)](
                    x,
                    weight,
                    y,
                    rms,
                    variance,
                    m,
                    n,
                    eps,
                    bm,
                    bn,
                    num_warps=max(4, bn // 2048),
                )
        else:
            xf = x.float()
            rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
            y = (xf * rms).to(x.dtype) * weight
        ctx.save_for_backward(x, weight, rms)
        ctx.eps = eps
        ctx.use_triton = use_triton
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, rms = ctx.saved_tensors
        if ctx.use_triton:
            n = x.shape[-1]
            m = x.numel() // n
            bn = triton.next_power_of_2(n)
            bm = min(8, max(1, 4096 // bn))
            dx = torch.empty(x.shape, dtype=x.dtype, device=x.device)
            bc = 0
            if x.dtype == torch.float32 and m <= 4096:
                bc = 8 if n <= 2048 else 16 if n <= 8192 else 32
            dw_terms = (
                torch.empty_like(w)
                if bc
                else torch.empty((m, n), dtype=w.dtype, device=w.device)
            )
            dy = dy.contiguous()
            with torch.cuda.device(x.device):
                dot = None
                if x.dtype != torch.float32:
                    terms = torch.empty((m, n), dtype=torch.float32, device=x.device)
                    _rms_terms[(triton.cdiv(x.numel(), 1024),)](
                        x,
                        terms,
                        m,
                        n,
                        1024,
                        w,
                        dy,
                        rms,
                        dw_terms,
                    )
                    dot = terms.sum(dim=1)
                grid = (triton.cdiv(m, bm) + (triton.cdiv(n, bc) if bc else 0),)
                _rms_rows[grid](
                    x,
                    w,
                    dx,
                    rms,
                    dot,
                    m,
                    n,
                    ctx.eps,
                    bm,
                    bn,
                    dy,
                    dw_terms,
                    bc,
                    num_warps=max(4, bn // 2048),
                    enable_fp_fusion=False,
                )
            return dx, None, dw_terms if bc else dw_terms.sum(0), None

        x_arg = x.reshape(-1, x.shape[-1]).contiguous()
        # heuristics for amount of parallel reduction stream for DW/DB
        N = w.shape[0]
        # allocate output
        dw = torch.empty((N,), dtype=w.dtype, device=w.device)
        dx = torch.empty(x.shape, dtype=x.dtype, device=x.device)

        M, N = x_arg.shape
        NUM_SMS = get_num_sms(x.device)
        BLOCK_SIZE_M = min(2048, triton.next_power_of_2(max(1, M // (8 * NUM_SMS))))
        PARTIAL_SIZE = math.ceil(M / BLOCK_SIZE_M)

        # Columnwise stride for reducing partial sums at end, contiguous loads
        _dw = torch.empty((PARTIAL_SIZE, N), dtype=torch.float32, device=w.device)

        MAX_FUSED_SIZE = 65536 // x.element_size()
        BLOCK_SIZE = triton.next_power_of_2(N)
        assert BLOCK_SIZE <= MAX_FUSED_SIZE, (
            "This layer norm doesn't support feature dim >= 64KB."
        )

        _rms_norm_bwd_fused[(PARTIAL_SIZE,)](  #
            dx,
            dy.contiguous(),
            _dw,
            x_arg,
            w.contiguous(),
            rms,
            x_arg.stride(0),
            N,
            M,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE,
            N_POW_2=(N % BLOCK_SIZE == 0),
        )

        dw = torch.sum(_dw, dim=0).to(w.dtype)

        return dx, None, dw, None


rms_norm = RMSNorm.apply
