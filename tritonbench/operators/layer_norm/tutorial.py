"""
Layer Normalization
====================
In this tutorial, you will write a high-performance layer normalization
kernel that runs faster than the PyTorch implementation.

In doing so, you will learn about:

* Implementing backward pass in Triton.

* Implementing parallel reduction in Triton.

"""

# %%
# Motivations
# -----------
#
# The *LayerNorm* operator was first introduced in [BA2016]_ as a way to improve the performance
# of sequential models (e.g., Transformers) or neural networks with small batch size.
# It takes a vector :math:`x` as input and produces a vector :math:`y` of the same shape as output.
# The normalization is performed by subtracting the mean and dividing by the standard deviation of :math:`x`.
# After the normalization, a learnable linear transformation with weights :math:`w` and biases :math:`b` is applied.
# The forward pass can be expressed as follows:
#
# .. math::
#    y = \frac{ x - \text{E}[x] }{ \sqrt{\text{Var}(x) + \epsilon} } * w + b
#
# where :math:`\epsilon` is a small constant added to the denominator for numerical stability.
# Let’s first take a look at the forward pass implementation.

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

try:
    # This is https://github.com/NVIDIA/apex, NOT the apex on PyPi, so it
    # should not be added to extras_require in setup.py.
    import apex

    HAS_APEX = True
except ModuleNotFoundError:
    HAS_APEX = False


@triton.jit
def _layer_norm_fwd_fused(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride,  # how much to increase the pointer when moving by 1 row
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    row = tl.program_id(0)
    Y += row * stride
    X += row * stride
    # Compute mean
    mean = 0
    _mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        a = tl.load(X + cols, mask=cols < N, other=0.0).to(tl.float32)
        _mean += a
    mean = tl.sum(_mean, axis=0) / N
    # Compute variance
    _var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X + cols, mask=cols < N, other=0.0).to(tl.float32)
        x = tl.where(cols < N, x - mean, 0.0)
        _var += x * x
    var = tl.sum(_var, axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)
    # Write mean / rstd
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)
    # Normalize and apply linear transformation
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        w = tl.load(W + cols, mask=mask)
        b = tl.load(B + cols, mask=mask)
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = (x - mean) * rstd
        y = x_hat * w + b
        # Write output
        tl.store(Y + cols, y, mask=mask)


@triton.jit
def _moments(
    x, N: tl.constexpr, BN: tl.constexpr, LANES: tl.constexpr, LOG_LANES: tl.constexpr
):
    lane = tl.arange(0, LANES)
    mean = tl.full((LANES,), 0.0, tl.float32)
    m2 = tl.full((LANES,), 0.0, tl.float32)
    count = tl.full((LANES,), 0.0, tl.float32)
    chunks: tl.constexpr = BN // (4 * LANES)
    packed = tl.reshape(
        tl.permute(tl.reshape(x, (chunks, LANES, 4)), (1, 0, 2)), (LANES, chunks * 4)
    )
    for index in range(chunks * 4):
        c = (index // 4 * LANES + lane) * 4 + index % 4
        value = tl.reshape(
            tl.gather(packed, tl.full((LANES, 1), index, tl.int32), 1), (LANES,)
        )
        delta = value - mean
        updated = tl.fma(delta, tl.div_rn(1.0, count + 1.0), mean)
        m2 = tl.where(c < N, tl.fma(delta, value - updated, m2), m2)
        mean = tl.where(c < N, updated, mean)
        count += (c < N).to(tl.float32)
    for i in tl.static_range(LOG_LANES):
        shift = (16 >> i) if i < 5 else (LANES >> (i - 4))
        other = (lane + shift) % LANES
        n2 = tl.gather(count, other, 0)
        mu2 = tl.gather(mean, other, 0)
        m2_other = tl.gather(m2, other, 0)
        fraction = count * tl.div_rn(1.0, tl.maximum(count + n2, 1.0))
        delta = tl.where((count == 0) | (n2 == 0), 0.0, mean - mu2)
        mean = tl.where(n2 == 0, mean, tl.fma(delta, fraction, mu2))
        cross = delta * delta * n2
        large = tl.abs(cross) == float("inf")
        m2 = tl.fma(
            tl.where(large, delta, cross),
            tl.where(large, delta * (n2 * fraction), fraction),
            m2 + m2_other,
        )
        count += n2
    return tl.sum(tl.where(lane == 0, mean, 0.0), 0), tl.div_rn(
        tl.sum(tl.where(lane == 0, m2, 0.0), 0), N
    )


@triton.jit
def _layer_norm_fwd_row(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride,  # how much to increase the pointer when moving by 1 row
    N: tl.constexpr,
    eps,  # epsilon to avoid division by zero
):
    width: tl.constexpr = triton.next_power_of_2(N)
    BLOCK_SIZE: tl.constexpr = (
        max(128, width) if X.dtype.element_ty == tl.bfloat16 else width
    )
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask, 0.0).to(tl.float32)
    if X.dtype.element_ty == tl.bfloat16 and N % 4 == 0:
        lanes: tl.constexpr = min(128, max(32, triton.next_power_of_2(N // 4)))
        mean, var = _moments(x, N, BLOCK_SIZE, lanes, lanes.bit_length() - 1)
    else:
        mean = tl.sum(x, 0) / N
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, 0) / N
    rstd = libdevice.rsqrt(var + eps)
    w = tl.load(W + cols, mask, 0.0)
    b = tl.load(B + cols, mask, 0.0)
    tl.store(
        Y + row * stride + cols,
        tl.fma((x - mean) * rstd, w.to(tl.float32), b.to(tl.float32)),
        mask,
    )
    tl.store(Mean + row, mean)
    tl.store(Rstd + row, rstd)


# %%
# Backward pass
# -------------
#
# The backward pass for the layer normalization operator is a bit more involved than the forward pass.
# Let :math:`\hat{x}` be the normalized inputs :math:`\frac{ x - \text{E}[x] }{ \sqrt{\text{Var}(x) + \epsilon} }` before the linear transformation,
# the Vector-Jacobian Products (VJP) :math:`\nabla_{x}` of :math:`x` are given by:
#
# .. math::
#    \nabla_{x} = \frac{1}{\sigma}\Big( \nabla_{y} \odot w - \underbrace{ \big( \frac{1}{N} \hat{x} \cdot (\nabla_{y} \odot w) \big) }_{c_1} \odot \hat{x} - \underbrace{ \frac{1}{N} \nabla_{y} \cdot w }_{c_2} \Big)
#
# where :math:`\odot` denotes the element-wise multiplication, :math:`\cdot` denotes the dot product, and :math:`\sigma` is the standard deviation.
# :math:`c_1` and :math:`c_2` are intermediate constants that improve the readability of the following implementation.
#
# For the weights :math:`w` and biases :math:`b`, the VJPs :math:`\nabla_{w}` and :math:`\nabla_{b}` are more straightforward:
#
# .. math::
#    \nabla_{w} = \nabla_{y} \odot \hat{x} \quad \text{and} \quad \nabla_{b} = \nabla_{y}
#
# Since the same weights :math:`w` and biases :math:`b` are used for all rows in the same batch, their gradients need to sum up.
# To perform this step efficiently, we use a parallel reduction strategy: each kernel instance accumulates
# partial :math:`\nabla_{w}` and :math:`\nabla_{b}` across certain rows into one of :math:`\text{GROUP_SIZE_M}` independent buffers.
# These buffers stay in the L2 cache and then are further reduced by another function to compute the actual :math:`\nabla_{w}` and :math:`\nabla_{b}`.
#
# Let the number of input rows :math:`M = 4` and :math:`\text{GROUP_SIZE_M} = 2`,
# here's a diagram of the parallel reduction strategy for :math:`\nabla_{w}` (:math:`\nabla_{b}` is omitted for brevity):
#
#   .. image:: parallel_reduction.png
#
@triton.jit
def _shuffle_sum(v, LANES: tl.constexpr, BR: tl.constexpr, LOG_LANES: tl.constexpr):
    lane = tl.arange(0, LANES)
    for i in tl.static_range(LOG_LANES):
        step = (16 >> i) if i < 5 else (LANES >> (i - 4))
        v += tl.gather(v, tl.broadcast_to((lane ^ step)[None, :], (BR, LANES)), 1)
    return tl.sum(tl.where(lane[None, :] == 0, v, 0.0), 1)


@triton.jit
def _projection_sums(
    g,
    xc,
    rstd,
    BR: tl.constexpr,
    BN: tl.constexpr,
    LANES: tl.constexpr,
    LOG_LANES: tl.constexpr,
):
    chunks: tl.constexpr = BN // (4 * LANES)
    g = tl.reshape(
        tl.permute(tl.reshape(g, (BR, chunks, LANES, 4)), (0, 2, 1, 3)),
        (BR * LANES, chunks * 4),
    )
    xc = tl.reshape(
        tl.permute(tl.reshape(xc, (BR, chunks, LANES, 4)), (0, 2, 1, 3)),
        (BR * LANES, chunks * 4),
    )
    gsum = tl.full((BR, LANES), 0.0, tl.float32)
    dot = tl.full((BR, LANES), 0.0, tl.float32)
    for j in range(chunks * 4):
        idx = tl.full((BR * LANES, 1), j, tl.int32)
        grad = tl.reshape(tl.gather(g, idx, 1), (BR, LANES))
        center = tl.reshape(tl.gather(xc, idx, 1), (BR, LANES))
        gsum += grad
        dot = tl.fma(grad * center, rstd[:, None], dot)
    return _shuffle_sum(gsum, LANES, BR, LOG_LANES), _shuffle_sum(
        dot, LANES, BR, LOG_LANES
    )


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _bf16_affine_grad(
    X, DY, Mean, Rstd, DW, DB, M, N: tl.constexpr, LANES: tl.constexpr, BC: tl.constexpr
):
    lane = tl.arange(0, 32)
    col = tl.program_id(0) * BC + tl.arange(0, BC)
    dw = tl.full((32, BC), 0.0, tl.float32)
    db = tl.full((32, BC), 0.0, tl.float32)
    for start in range(0, M, LANES * 8):
        for j in tl.static_range(8):
            row = start + lane * 8 + j
            valid = (lane < LANES) & (row < M)
            offset = row.to(tl.int64)[:, None] * N + col[None, :]
            mask = valid[:, None] & (col < N)[None, :]
            x = tl.load(X + offset, mask, 0.0).to(tl.float32)
            dy = tl.load(DY + offset, mask, 0.0).to(tl.float32)
            mu = tl.load(Mean + row, valid, 0.0)
            rr = tl.load(Rstd + row, valid, 0.0)
            dw = tl.fma(dy * (x - mu[:, None]), rr[:, None], dw)
            db += dy
    if DW is not None:
        tl.store(DW + col, _shuffle_sum(tl.trans(dw), 32, BC, 5), col < N)
    if DB is not None:
        tl.store(DB + col, _shuffle_sum(tl.trans(db), 32, BC, 5), col < N)


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _layer_norm_bwd_dx_fused(
    DX,
    DY,
    DW,
    DB,
    X,
    W,
    Mean,
    Rstd,
    M,
    N: tl.constexpr,
    BR: tl.constexpr,
    BN: tl.constexpr,
    ORDERED: tl.constexpr,
):
    group = tl.program_id(0)
    cols = tl.arange(0, BN)
    weight = tl.load(W + cols, cols < N, 0).to(tl.float32)
    dw = tl.full((BR, BN), 0, tl.float32)
    db = tl.full((BR, BN), 0, tl.float32)
    for start in range(group * BR, M, tl.num_programs(0) * BR):
        rows = start + tl.arange(0, BR)
        offsets = rows.to(tl.int64)[:, None] * N + cols[None, :]
        live = (rows[:, None] < M) & (cols[None, :] < N)
        x = tl.load(X + offsets, live, 0).to(tl.float32)
        dy = tl.load(DY + offsets, live, 0).to(tl.float32)
        mean = tl.load(Mean + rows, rows < M, 0)
        rstd = tl.load(Rstd + rows, rows < M, 0)
        xc = tl.where(live, x - mean[:, None], 0.0)
        z = xc * rstd[:, None]
        g = dy * weight[None, :]
        if ORDERED and N % 4 == 0 and BN >= 128:
            lanes: tl.constexpr = min(128, BN // 4)
            gs, dot = _projection_sums(
                g, xc, rstd, BR, BN, lanes, lanes.bit_length() - 1
            )
            dx = tl.fma(N * weight[None, :], dy, -z * dot[:, None]) - gs[:, None]
            dx *= (rstd * (1.0 / N))[:, None]
        else:
            dx = rstd[:, None] * (
                g - (z * (tl.sum(g * z, 1) / N)[:, None] + (tl.sum(g, 1) / N)[:, None])
            )
        if DX is not None:
            tl.store(DX + offsets, dx, live)
        if DW is not None:
            dw += dy * z
            db += dy
    if DW is not None:
        offset = group * N + cols
        tl.store(DW + offset, tl.sum(dw, 0), cols < N)
        tl.store(DB + offset, tl.sum(db, 0), cols < N)


@triton.jit
def _layer_norm_bwd_dwdb(
    DW,  # pointer to the partial sum of weights gradient
    DB,  # pointer to the partial sum of biases gradient
    FINAL_DW,  # pointer to the weights gradient
    FINAL_DB,  # pointer to the biases gradient
    M,  # GROUP_SIZE_M
    N,  # number of columns
):
    # Map the program id to the elements of DW and DB it should compute.
    pid = tl.program_id(0)
    cols = pid * 32 + tl.arange(0, 32)
    dw = tl.zeros((32, 32), dtype=tl.float32)
    db = tl.zeros((32, 32), dtype=tl.float32)
    # Iterate through the rows of DW and DB to sum the partial sums.
    for i in range(0, M, 32):
        rows = i + tl.arange(0, 32)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        offs = rows[:, None] * N + cols[None, :]
        dw += tl.load(DW + offs, mask=mask, other=0.0)
        db += tl.load(DB + offs, mask=mask, other=0.0)
    # Write the final sum to the output.
    sum_dw = tl.sum(dw, axis=0)
    sum_db = tl.sum(db, axis=0)
    if FINAL_DW is not None:
        tl.store(FINAL_DW + cols, sum_dw, mask=cols < N)
    if FINAL_DB is not None:
        tl.store(FINAL_DB + cols, sum_db, mask=cols < N)


# %%
# Benchmark
# ---------
#
# We can now compare the performance of our kernel against that of PyTorch.
# Here we focus on inputs that have Less than 64KB per feature.
# Specifically, one can set :code:`'mode': 'backward'` to benchmark the backward pass.


class LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, normalized_shape, weight, bias, eps):
        # allocate output
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        # reshape input data into 2D tensor
        x_arg = x.reshape(-1, x.shape[-1]).contiguous()
        M, N = x_arg.shape
        mean = torch.empty((M,), dtype=torch.float32, device=x.device)
        rstd = torch.empty((M,), dtype=torch.float32, device=x.device)
        # Less than 64KB per feature: enqueue fused kernel
        MAX_FUSED_SIZE = 65536 // x.element_size()
        BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
        if N > BLOCK_SIZE:
            raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
        # heuristics for number of warps
        num_warps = min(max(BLOCK_SIZE // 256, 1), 8)
        # enqueue kernel
        _layer_norm_fwd_row[(M,)](  #
            x_arg,
            y,
            weight.contiguous(),
            bias.contiguous(),
            mean,
            rstd,  #
            x_arg.stride(0),
            N,
            eps,  #
            num_warps=num_warps,
            num_ctas=1,
        )
        ctx.save_for_backward(x, weight, bias, mean, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, b, m, v = ctx.saved_tensors
        n = x.shape[-1]
        rows = x.numel() // n
        bn = triton.next_power_of_2(n)
        br = max(1, min(8, 4096 // bn))
        x = x.contiguous()
        dy = dy.contiguous()
        w = w.contiguous()
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(w) if ctx.needs_input_grad[2] else None
        db = (
            torch.empty_like(b, memory_format=torch.contiguous_format)
            if ctx.needs_input_grad[3]
            else None
        )
        warps = 4 if bn <= 16384 else 16
        if x.dtype == torch.bfloat16:
            if dx is not None:
                _layer_norm_bwd_dx_fused[(rows,)](
                    dx,
                    dy,
                    None,
                    None,
                    x,
                    w,
                    m,
                    v,
                    rows,
                    n,
                    1,
                    bn,
                    True,
                    num_warps=warps,
                )
            lanes = 32 if rows >= 256 else 16 if rows >= 128 else 8 if rows >= 64 else 1
            if dw is not None or db is not None:
                _bf16_affine_grad[(triton.cdiv(n, 8),)](
                    x, dy, m, v, dw, db, rows, n, lanes, 8
                )
        else:
            groups = max(1, min(256, triton.cdiv(rows, br)))
            params = dw is not None or db is not None
            dw_part = (
                torch.empty((groups, n), device=x.device, dtype=torch.float32)
                if params
                else None
            )
            db_part = torch.empty_like(dw_part) if params else None
            _layer_norm_bwd_dx_fused[(groups,)](
                dx,
                dy,
                dw_part,
                db_part,
                x,
                w,
                m,
                v,
                rows,
                n,
                br,
                bn,
                False,
                num_warps=warps,
            )
            if params:
                _layer_norm_bwd_dwdb[(triton.cdiv(n, 32),)](
                    dw_part, db_part, dw, db, groups, n
                )
        return dx, None, dw, db, None


layer_norm = LayerNorm.apply


def test_layer_norm(M, N, dtype, eps=1e-5, device="cuda"):
    # create data
    x_shape = (M, N)
    w_shape = (x_shape[-1],)
    weight = torch.rand(w_shape, dtype=dtype, device="cuda", requires_grad=True)
    bias = torch.rand(w_shape, dtype=dtype, device="cuda", requires_grad=True)
    x = -2.3 + 0.5 * torch.randn(x_shape, dtype=dtype, device="cuda")
    dy = 0.1 * torch.randn_like(x)
    x.requires_grad_(True)
    # forward pass
    y_tri = layer_norm(x, w_shape, weight, bias, eps)
    y_ref = torch.nn.functional.layer_norm(x, w_shape, weight, bias, eps).to(dtype)
    # backward pass (triton)
    y_tri.backward(dy, retain_graph=True)
    dx_tri, dw_tri, db_tri = [_.grad.clone() for _ in [x, weight, bias]]
    x.grad, weight.grad, bias.grad = None, None, None
    # backward pass (torch)
    y_ref.backward(dy, retain_graph=True)
    dx_ref, dw_ref, db_ref = [_.grad.clone() for _ in [x, weight, bias]]
    # compare
    assert torch.allclose(y_tri, y_ref, atol=1e-2, rtol=0)
    assert torch.allclose(dx_tri, dx_ref, atol=1e-2, rtol=0)
    assert torch.allclose(db_tri, db_ref, atol=1e-2, rtol=0)
    assert torch.allclose(dw_tri, dw_ref, atol=1e-2, rtol=0)


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["N"],
        x_vals=[512 * i for i in range(2, 32)],
        line_arg="provider",
        line_vals=["triton", "torch"] + (["apex"] if HAS_APEX else []),
        line_names=["Triton", "Torch"] + (["Apex"] if HAS_APEX else []),
        styles=[("blue", "-"), ("green", "-"), ("orange", "-")],
        ylabel="GB/s",
        plot_name="layer-norm-backward",
        args={"M": 4096, "dtype": torch.float16, "mode": "backward"},
    )
)
def bench_layer_norm(M, N, dtype, provider, mode="backward", eps=1e-5, device="cuda"):
    # create data
    x_shape = (M, N)
    w_shape = (x_shape[-1],)
    weight = torch.rand(w_shape, dtype=dtype, device="cuda", requires_grad=True)
    bias = torch.rand(w_shape, dtype=dtype, device="cuda", requires_grad=True)
    x = -2.3 + 0.5 * torch.randn(x_shape, dtype=dtype, device="cuda")
    dy = 0.1 * torch.randn_like(x)
    x.requires_grad_(True)
    quantiles = [0.5, 0.2, 0.8]
    # utility functions
    if provider == "triton":

        def y_fwd():
            return layer_norm(x, w_shape, weight, bias, eps)  # noqa: F811, E704

    if provider == "torch":

        def y_fwd():
            return torch.nn.functional.layer_norm(x, w_shape, weight, bias, eps)  # noqa: F811, E704

    if provider == "apex":
        apex_layer_norm = (
            apex.normalization.FusedLayerNorm(w_shape).to(x.device).to(x.dtype)
        )

        def y_fwd():
            return apex_layer_norm(x)  # noqa: F811, E704

    # forward pass
    if mode == "forward":
        gbps = lambda ms: 2 * x.numel() * x.element_size() / ms * 1e-6
        ms, min_ms, max_ms = triton.testing.do_bench(
            y_fwd, quantiles=quantiles, rep=500
        )
    # backward pass
    if mode == "backward":

        def gbps(ms):
            return 3 * x.numel() * x.element_size() / ms * 1e-6  # noqa: F811, E704

        y = y_fwd()
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: y.backward(dy, retain_graph=True),
            quantiles=quantiles,
            grad_to_none=[x],
            rep=500,
        )
    return gbps(ms), gbps(max_ms), gbps(min_ms)


if __name__ == "__main__":
    test_layer_norm(1151, 8192, torch.float16)
    bench_layer_norm.run(save_path=".", print_data=True)

# %%
# References
# ----------
#
# .. [BA2016] Jimmy Lei Ba and Jamie Ryan Kiros and Geoffrey E. Hinton, "Layer Normalization", Arxiv 2016
