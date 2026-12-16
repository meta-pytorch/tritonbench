import unittest

import torch
import torch.nn.functional as F
from tritonbench.operators.gdpa.triton_autows import triton_autows_gdpa
from tritonbench.operators.jagged_softmax.operator import Operator as JaggedSoftmax
from tritonbench.operators.rms_norm.fused_triton import rms_norm
from tritonbench.operators.rms_norm.operator import LlamaRMSNorm


class KernelmathOperatorsTest(unittest.TestCase):
    def test_packed_gdpa_offsets(self):
        torch.manual_seed(11)
        q = torch.randn(301, 2, 128, device="cuda", dtype=torch.bfloat16) * 0.1
        k = torch.randn(135, 2, 128, device=q.device, dtype=q.dtype) * 0.1
        v = torch.randn_like(k)
        qs, ks = (0, 273, 28), (7, 128, 0)
        qo = torch.tensor([0, 0, 273, 301], device=q.device, dtype=torch.int32)
        ko = torch.tensor([0, 7, 135, 135], device=q.device, dtype=torch.int32)
        y = triton_autows_gdpa(
            q,
            k,
            v,
            qo,
            ko,
            max_seq_len_q=64,
            max_seq_len_kv=64,
            activation="fast_gelu",
            broadcast_q=False,
            window_size=None,
        )
        for out, query, key, value in zip(
            y.split(qs), q.split(qs), k.split(ks), v.split(ks), strict=True
        ):
            score = query.transpose(0, 1).float() @ key.transpose(
                0, 1
            ).float().transpose(1, 2)
            prob = F.gelu(score, approximate="tanh").to(q.dtype)
            ref = (
                (prob.float() @ value.transpose(0, 1).float())
                .transpose(0, 1)
                .to(q.dtype)
            )
            torch.testing.assert_close(out, ref, rtol=0.02, atol=0.015)

    def test_jagged_softmax_underestimated_hint(self):
        values = torch.randn(61, 7, device="cuda")
        lengths = (8, 0, 53)
        offsets = torch.tensor([0, 8, 8, 61], device=values.device)
        x = torch.nested.nested_tensor_from_jagged(
            values, offsets=offsets, max_seqlen=8
        )
        out = JaggedSoftmax.triton_jagged_softmax_tile(None, x, 3, 7, 8, 0.0)()
        ref = torch.cat([chunk.softmax(0) for chunk in values.split(lengths)])
        torch.testing.assert_close(out, ref)

    def test_rmsnorm_cast_order(self):
        torch.manual_seed(9)
        for dtype in (torch.float16, torch.bfloat16):
            for strided in (True, False):
                with self.subTest(dtype=dtype, strided=strided):
                    x = (
                        torch.randn(
                            (127, 17) if strided else (17, 127),
                            device="cuda",
                            dtype=dtype,
                        )
                        * 300
                    )
                    x = (x.T if strided else x).requires_grad_()
                    ref = LlamaRMSNorm(127, eps=1e-5).to(device=x.device, dtype=dtype)
                    y = rms_norm(x, (127,), ref.weight, 1e-5)
                    gold = ref(x)
                    gradient = torch.randn_like(y)
                    want = torch.autograd.grad(gold, (x, ref.weight), gradient)
                    got = torch.autograd.grad(y, (x, ref.weight), gradient)
                    torch.testing.assert_close(y, gold)
                    for a, b in zip(got, want, strict=True):
                        torch.testing.assert_close(a, b, rtol=0.02, atol=0.01)
