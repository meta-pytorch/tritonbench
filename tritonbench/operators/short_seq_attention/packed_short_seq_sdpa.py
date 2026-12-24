# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Batch-packed materialized softmax attention for short sequences (Tq <= Tk <= 16).

The same kernel is proposed to attention-gym as
``attn_gym.dense.packed_short_seq_sdpa``.

Flash-style kernels stream K/V in blocks and keep a running max and sum so the score
matrix never has to fit on chip. For very short sequences that machinery only costs
time: the whole ``[Tq, Tk]`` score tile for one (batch, head) is a few dozen values, but
a flash kernel still pads each sequence to a full block (typically 64 or 128 rows).

These kernels instead pack ``PACK`` (batch, head) pairs into one ``PACK * Tq`` by
``PACK * Tk`` tile, so a single program computes several independent attentions with
tensor-core matmuls. A block-diagonal mask keeps the packed pairs from attending to each
other. Each program computes the full score tile, one numerically stable softmax
(max-subtract, exp, sum, divide) and ``O = P @ V``, and stores the row log-sum-exp for
the backward pass. The backward recomputes ``P`` from the saved log-sum-exp and keeps
``S``, ``P``, ``dP``, ``dS`` and the gradient accumulators in fp32; fp16/bf16 is used as
the operand dtype of ``tl.dot``, which accumulates in fp32. ``delta = rowsum(dO * O)``
is taken on the stored fp16/bf16 output.
"""

import math

import torch
import triton
import triton.language as tl

_MAX_SEQ_LEN = 16
_MIN_BLOCK = 16


@triton.jit(do_not_specialize=["BH"])
def _packed_fwd_kernel(
    Q,  # [B*H, Tq, D]
    K,  # [B*H, Tk, D]
    V,  # [B*H, Tk, D]
    Out,  # [B*H, Tq, D]
    LSE,  # [B*H, Tq]
    stride_qb,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_om,
    stride_od,
    sm_scale,
    BH,  # B * H total elements; a runtime value, so every batch size shares one binary
    TQ: tl.constexpr,
    TK: tl.constexpr,
    D: tl.constexpr,
    PACK: tl.constexpr,  # elements packed per block
    IS_CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0)
    start_bh = pid * PACK
    BLOCK_M: tl.constexpr = PACK * TQ
    BLOCK_N: tl.constexpr = PACK * TK

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    # Which packed element does each row/col belong to?
    pack_m = offs_m // TQ
    pack_n = offs_n // TK
    tok_m = offs_m % TQ
    tok_n = offs_n % TK
    bh_m = start_bh + pack_m
    bh_n = start_bh + pack_n

    valid_m = bh_m < BH
    valid_n = bh_n < BH

    # Load Q: gather from (B*H, Tq, D)
    q_ptrs = (
        Q
        + bh_m[:, None] * stride_qb
        + tok_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd
    )
    q = tl.load(q_ptrs, mask=valid_m[:, None], other=0.0)

    # Load K: gather from (B*H, Tk, D)
    k_ptrs = (
        K
        + bh_n[:, None] * stride_kb
        + tok_n[:, None] * stride_kn
        + offs_d[None, :] * stride_kd
    )
    k = tl.load(k_ptrs, mask=valid_n[:, None], other=0.0)

    # QK^T: [BLOCK_M, BLOCK_N]
    qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

    # Block-diagonal mask: each packed element only attends to itself
    diag_mask = pack_m[:, None] == pack_n[None, :]
    boundary_mask = valid_m[:, None] & valid_n[None, :]
    mask = diag_mask & boundary_mask

    if IS_CAUSAL:
        causal_mask = tok_m[:, None] >= tok_n[None, :]
        mask = mask & causal_mask

    qk = tl.where(mask, qk, float("-inf"))

    # Full softmax (no online needed — entire attention in one tile)
    m_i = tl.max(qk, axis=1)
    p = tl.exp(qk - m_i[:, None])
    l_i = tl.sum(p, axis=1)
    p = p / l_i[:, None]

    # Load V
    v_ptrs = (
        V
        + bh_n[:, None] * stride_vb
        + tok_n[:, None] * stride_vn
        + offs_d[None, :] * stride_vd
    )
    v = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)

    # P @ V
    o = tl.dot(p.to(v.dtype), v).to(tl.float32)

    # Store output
    o_ptrs = (
        Out
        + bh_m[:, None] * stride_ob
        + tok_m[:, None] * stride_om
        + offs_d[None, :] * stride_od
    )
    tl.store(o_ptrs, o.to(Out.dtype.element_ty), mask=valid_m[:, None])

    # Store LSE
    lse = m_i + tl.log(l_i)
    lse_ptrs = LSE + bh_m * TQ + tok_m
    tl.store(lse_ptrs, lse, mask=valid_m)


@triton.jit(do_not_specialize=["BH"])
def _packed_bwd_kernel(
    Q,
    K,
    V,
    Out,
    DO,
    LSE,
    DQ,
    DK,
    DV,
    stride_qb,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_om,
    stride_od,
    sm_scale,
    BH,
    TQ: tl.constexpr,
    TK: tl.constexpr,
    D: tl.constexpr,
    PACK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    pid = tl.program_id(0)
    start_bh = pid * PACK
    BLOCK_M: tl.constexpr = PACK * TQ
    BLOCK_N: tl.constexpr = PACK * TK

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)

    pack_m = offs_m // TQ
    pack_n = offs_n // TK
    tok_m = offs_m % TQ
    tok_n = offs_n % TK
    bh_m = start_bh + pack_m
    bh_n = start_bh + pack_n
    valid_m = bh_m < BH
    valid_n = bh_n < BH

    d_mask_m = valid_m[:, None]
    d_mask_n = valid_n[:, None]

    # Load Q, K, V, O, dO
    q = tl.load(
        Q
        + bh_m[:, None] * stride_qb
        + tok_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd,
        mask=d_mask_m,
        other=0.0,
    )
    k = tl.load(
        K
        + bh_n[:, None] * stride_kb
        + tok_n[:, None] * stride_kn
        + offs_d[None, :] * stride_kd,
        mask=d_mask_n,
        other=0.0,
    )
    v = tl.load(
        V
        + bh_n[:, None] * stride_vb
        + tok_n[:, None] * stride_vn
        + offs_d[None, :] * stride_vd,
        mask=d_mask_n,
        other=0.0,
    )
    o = tl.load(
        Out
        + bh_m[:, None] * stride_ob
        + tok_m[:, None] * stride_om
        + offs_d[None, :] * stride_od,
        mask=d_mask_m,
        other=0.0,
    )
    do = tl.load(
        DO
        + bh_m[:, None] * stride_ob
        + tok_m[:, None] * stride_om
        + offs_d[None, :] * stride_od,
        mask=d_mask_m,
        other=0.0,
    )
    lse = tl.load(LSE + bh_m * TQ + tok_m, mask=valid_m, other=0.0)

    # Recompute P
    qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

    diag_mask = pack_m[:, None] == pack_n[None, :]
    boundary_mask = valid_m[:, None] & valid_n[None, :]
    mask = diag_mask & boundary_mask
    if IS_CAUSAL:
        causal_mask = tok_m[:, None] >= tok_n[None, :]
        mask = mask & causal_mask

    qk = tl.where(mask, qk, float("-inf"))
    p = tl.exp(qk - lse[:, None])

    # Delta = rowsum(dO * O)
    delta = tl.sum(do * o, axis=1)

    # dV = P^T @ dO  [BLOCK_N, D]
    dv = tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)

    # dP = dO @ V^T  [BLOCK_M, BLOCK_N]
    dp = tl.dot(do, tl.trans(v)).to(tl.float32)

    # dS = P * (dP - delta) * sm_scale
    ds = p * (dp - delta[:, None]) * sm_scale

    # dQ = dS @ K  [BLOCK_M, D]
    dq = tl.dot(ds.to(k.dtype), k).to(tl.float32)

    # dK = dS^T @ Q  [BLOCK_N, D]
    dk = tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)

    # Store dQ, dK, dV
    tl.store(
        DQ
        + bh_m[:, None] * stride_qb
        + tok_m[:, None] * stride_qm
        + offs_d[None, :] * stride_qd,
        dq.to(DQ.dtype.element_ty),
        mask=d_mask_m,
    )
    tl.store(
        DK
        + bh_n[:, None] * stride_kb
        + tok_n[:, None] * stride_kn
        + offs_d[None, :] * stride_kd,
        dk.to(DK.dtype.element_ty),
        mask=d_mask_n,
    )
    tl.store(
        DV
        + bh_n[:, None] * stride_vb
        + tok_n[:, None] * stride_vn
        + offs_d[None, :] * stride_vd,
        dv.to(DV.dtype.element_ty),
        mask=d_mask_n,
    )


class _PackedSDPA(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool,
        scale: float,
        pack: int,
    ) -> torch.Tensor:
        B, H, TQ, D = q.shape
        _, _, TK, _ = k.shape
        BH = B * H

        q_flat = q.reshape(BH, TQ, D).contiguous()
        k_flat = k.reshape(BH, TK, D).contiguous()
        v_flat = v.reshape(BH, TK, D).contiguous()

        out = torch.empty_like(q_flat)
        lse = torch.empty(BH, TQ, device=q.device, dtype=torch.float32)

        grid = (triton.cdiv(BH, pack),)
        _packed_fwd_kernel[grid](
            q_flat,
            k_flat,
            v_flat,
            out,
            lse,
            q_flat.stride(0),
            q_flat.stride(1),
            q_flat.stride(2),
            k_flat.stride(0),
            k_flat.stride(1),
            k_flat.stride(2),
            v_flat.stride(0),
            v_flat.stride(1),
            v_flat.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            scale,
            BH=BH,
            TQ=TQ,
            TK=TK,
            D=D,
            PACK=pack,
            IS_CAUSAL=is_causal,
            num_warps=8,
            num_stages=1,
        )

        ctx.save_for_backward(q_flat, k_flat, v_flat, out, lse)
        ctx.scale = scale
        ctx.is_causal = is_causal
        ctx.pack = pack
        ctx.shape = (B, H, TQ, TK, D, BH)

        return out.reshape(B, H, TQ, D)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q_flat, k_flat, v_flat, out, lse = ctx.saved_tensors
        B, H, TQ, TK, D, BH = ctx.shape
        pack = ctx.pack

        do_flat = grad_output.reshape(BH, TQ, D).contiguous()

        dq = torch.empty_like(q_flat)
        dk = torch.empty_like(k_flat)
        dv = torch.empty_like(v_flat)

        grid = (triton.cdiv(BH, pack),)
        _packed_bwd_kernel[grid](
            q_flat,
            k_flat,
            v_flat,
            out,
            do_flat,
            lse,
            dq,
            dk,
            dv,
            q_flat.stride(0),
            q_flat.stride(1),
            q_flat.stride(2),
            k_flat.stride(0),
            k_flat.stride(1),
            k_flat.stride(2),
            v_flat.stride(0),
            v_flat.stride(1),
            v_flat.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            ctx.scale,
            BH=BH,
            TQ=TQ,
            TK=TK,
            D=D,
            PACK=pack,
            IS_CAUSAL=ctx.is_causal,
            num_warps=8,
            num_stages=1,
        )

        return (
            dq.reshape(B, H, TQ, D),
            dk.reshape(B, H, TK, D),
            dv.reshape(B, H, TK, D),
            None,
            None,
            None,
        )


def _is_pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _pack_factor(tq: int) -> int:
    """(batch, head) pairs per program: the query side of the packed tile is 16 rows."""
    return max(1, _MIN_BLOCK // tq)


def _validate(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k and v must be 4-D [B, H, T, D] tensors")
    if not (q.is_cuda and k.device == q.device and v.device == q.device):
        raise ValueError("q, k and v must be CUDA tensors on the same device")
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        raise ValueError(
            "q, k and v must share one dtype: torch.float16 or torch.bfloat16"
        )
    batch, heads, tq, head_dim = q.shape
    if k.shape != v.shape or k.shape[:2] != (batch, heads) or k.shape[3] != head_dim:
        raise ValueError(
            f"expected k and v of shape [{batch}, {heads}, Tk, {head_dim}], "
            f"got {tuple(k.shape)} and {tuple(v.shape)}"
        )
    tk = k.shape[2]
    for name, length in (("Tq", tq), ("Tk", tk)):
        if not (_is_pow2(length) and length <= _MAX_SEQ_LEN):
            raise ValueError(
                f"{name}={length} must be a power of two <= {_MAX_SEQ_LEN}"
            )
    if tq > tk:
        # The packed key tile would have fewer than 16 rows, below tl.dot's minimum.
        raise ValueError(f"Tq={tq} must not exceed Tk={tk}")
    if not (_is_pow2(head_dim) and 16 <= head_dim <= 256):
        raise ValueError(f"head_dim={head_dim} must be a power of two in [16, 256]")


def packed_short_seq_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention for very short sequences, with batch packing.

    Computes ``softmax(q @ k^T * scale) @ v`` like
    ``torch.nn.functional.scaled_dot_product_attention`` (no attention mask, no
    dropout), with forward and backward Triton kernels that pack several (batch, head)
    pairs into each tensor-core tile.

    Args:
        q: Queries of shape ``[B, H, Tq, D]``.
        k: Keys of shape ``[B, H, Tk, D]``.
        v: Values of shape ``[B, H, Tk, D]``.
        is_causal: Apply a causal mask aligned to the top-left corner (query ``i``
            attends to keys ``j <= i``), as ``scaled_dot_product_attention`` does.
        scale: Softmax scale. Defaults to ``1 / sqrt(D)``.

    Returns:
        Attention output of shape ``[B, H, Tq, D]`` and the dtype of ``q``.

    Raises:
        ValueError: For unsupported inputs. Requirements: CUDA tensors sharing one
            dtype (float16 or bfloat16); ``Tq <= Tk``, both powers of two no larger
            than 16; ``D`` a power of two in ``[16, 256]``; equal batch and head counts
            for ``q``, ``k`` and ``v`` (no grouped-query attention).

    Note:
        Inputs are copied to contiguous ``[B * H, T, D]`` buffers when they are not
        already in that layout. The backward pass saves ``q``, ``k``, ``v``, the output
        and an fp32 log-sum-exp of shape ``[B * H, Tq]``.
    """
    _validate(q, k, v)
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    pack = _pack_factor(q.shape[2])
    return _PackedSDPA.apply(q, k, v, is_causal, scale, pack)
