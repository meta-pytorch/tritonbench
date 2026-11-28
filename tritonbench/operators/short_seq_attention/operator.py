# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Self-attention over very short sequences (Tq = Tk <= 16), such as small decoders that
attend over a handful of tokens with a large batch.

Flash-style kernels and FlexAttention tile the sequence in blocks of 64 to 128 rows, so
at these lengths almost the whole tile is padding. This operator compares:

* sdpa (baseline): torch.nn.functional.scaled_dot_product_attention, default backend
  selection
* sdpa_math: scaled_dot_product_attention pinned to the MATH backend
* flex_attention: torch.compile(flex_attention), causal BlockMask when --causal is set
* packed_short_seq_sdpa: Triton kernel that packs 16 // T (batch, head) pairs into each
  16-row tensor-core tile; also proposed to attention-gym as
  attn_gym.dense.packed_short_seq_sdpa

Example:
    python run.py --op short_seq_attention --mode fwd_bwd --causal \
        --metrics latency,speedup,accuracy
"""

import argparse
import math
from typing import Callable, Generator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.nn.attention.flex_attention import (
    create_block_mask,
    flex_attention as torch_flex_attention,
)
from tritonbench.utils.triton_op import (
    BenchmarkOperator,
    BenchmarkOperatorMetrics,
    Mode as BenchmarkMode,
    register_benchmark,
    register_metric,
    register_x_val,
)

from .packed_short_seq_sdpa import packed_short_seq_sdpa

# Sequence lengths swept when --seq-len is not given.
DEFAULT_SEQ_LENS = (1, 2, 4, 8, 16)


def parse_op_args(args: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=512, help="Batch size")
    parser.add_argument("--n-heads", type=int, default=16, help="Number of heads")
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Sequence length (Tq = Tk); by default sweep 1, 2, 4, 8 and 16",
    )
    parser.add_argument("--d-head", type=int, default=128, help="Head dimension")
    parser.add_argument("--causal", action="store_true", help="Enable causal masking")
    return parser.parse_args(args)


def _causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


class Operator(BenchmarkOperator):
    DEFAULT_PRECISION = "bf16"

    def __init__(
        self, tb_args: argparse.Namespace, extra_args: Optional[List[str]] = None
    ):
        super().__init__(tb_args, extra_args)
        args = parse_op_args(self.extra_args)
        self.batch = args.batch
        self.n_heads = args.n_heads
        self.seq_len = args.seq_len
        self.d_head = args.d_head
        self.causal = args.causal
        self.sm_scale = 1.0 / math.sqrt(self.d_head)
        # Same bf16 tolerances as flash_attention.
        if self.tb_args.rtol is None:
            self.tb_args.rtol = 1e-2
        if self.tb_args.atol is None:
            self.tb_args.atol = 2e-2
        self._compiled_flex_attention = torch.compile(
            torch_flex_attention, dynamic=False
        )

    @register_benchmark(baseline=True)
    def sdpa(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Callable:
        return lambda: F.scaled_dot_product_attention(
            q, k, v, is_causal=self.causal, scale=self.sm_scale
        )

    @register_benchmark()
    def sdpa_math(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Callable:
        def fn():
            with sdpa_kernel(SDPBackend.MATH):
                return F.scaled_dot_product_attention(
                    q, k, v, is_causal=self.causal, scale=self.sm_scale
                )

        return fn

    @register_benchmark()
    def flex_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> Callable:
        block_mask = (
            create_block_mask(
                _causal_mask,
                B=None,
                H=None,
                Q_LEN=q.shape[-2],
                KV_LEN=k.shape[-2],
                device=q.device,
            )
            if self.causal
            else None
        )
        return lambda: self._compiled_flex_attention(
            q, k, v, block_mask=block_mask, scale=self.sm_scale
        )

    @register_benchmark(tags=["triton"])
    def packed_short_seq_sdpa(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> Callable:
        return lambda: packed_short_seq_sdpa(
            q, k, v, is_causal=self.causal, scale=self.sm_scale
        )

    def get_grad_to_none(self, args) -> List[torch.Tensor]:
        return list(args)

    def get_input_iter(self) -> Generator:
        seq_lens = DEFAULT_SEQ_LENS if self.seq_len is None else (self.seq_len,)
        for seq_len in seq_lens:
            shape = (self.batch, self.n_heads, seq_len, self.d_head)
            yield tuple(
                torch.randn(
                    shape,
                    dtype=self.dtype,
                    device=self.device,
                    requires_grad=self.requires_grad,
                )
                for _ in range(3)
            )

    @register_x_val(label="(Batch, Heads, SeqLen, Dhead)")
    def get_x_val(self, example_inputs) -> Tuple[int, int, int, int]:
        return tuple(example_inputs[0].shape)

    @register_metric(x_only=True)
    def flops(
        self, fn_name: str, example_inputs, metrics: BenchmarkOperatorMetrics
    ) -> float:
        q, k, _ = example_inputs
        batch, heads, seq_len, d_head = q.shape
        flops = 2 * 2.0 * batch * heads * seq_len * k.shape[-2] * d_head
        if self.causal:
            flops *= 0.5
        if self.mode == BenchmarkMode.BWD:
            flops *= 2.5  # 2.0 (bwd) + 0.5 (recompute)
        elif self.mode == BenchmarkMode.FWD_BWD:
            flops *= 3.5  # 1.0 (fwd) + 2.0 (bwd) + 0.5 (recompute)
        return flops
