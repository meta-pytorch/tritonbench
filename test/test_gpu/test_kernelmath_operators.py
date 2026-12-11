import unittest

import torch
import torch.nn.functional as F
from tritonbench.operators.gdpa.triton_autows import triton_autows_gdpa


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
