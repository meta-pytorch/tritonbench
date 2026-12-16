import argparse
import unittest
from itertools import product
from unittest.mock import Mock

import torch
from tritonbench.utils.triton_op import BenchmarkOperator, DeterminismResult


class AccuracyHintTest(unittest.TestCase):
    def setUp(self):
        # Only the reporting path uses the configured device; compare CPU tensors.
        self.op = BenchmarkOperator.__new__(BenchmarkOperator)
        self.op.device = "cuda"
        self.op.name = "gemm"
        self.op.tb_args = argparse.Namespace(bitwise=False, rtol=0.0, atol=0.01)
        self.op._tlx_l2 = False
        self.op._tlx_requested_tolerances = (0.0, 0.01)

    def test_accuracy_mismatch_preserves_error_and_adds_hint(self):
        for tlx, bitwise in product((False, True), repeat=2):
            with self.subTest(tlx=tlx, bitwise=bitwise):
                self.op._tlx_l2 = tlx
                self.op.tb_args.bitwise = bitwise
                with self.assertLogs("tritonbench.utils", level="WARNING") as log:
                    self.assertFalse(
                        self.op.accuracy(lambda: torch.ones(1), lambda: torch.zeros(1))
                    )
                message = log.output[-1]
                self.assertIn("Bitwise" if bitwise else "Mismatched elements", message)
                self.assertIn("CUTracer", message)

    def test_cpu_mismatch_and_backend_errors_get_no_hint(self):
        for device, reference in (
            ("cpu", lambda: torch.zeros(1)),
            ("cuda", Mock(side_effect=torch.OutOfMemoryError("out of memory"))),
            ("cuda", Mock(side_effect=AssertionError("compiler assertion"))),
        ):
            with self.subTest(device=device, reference=reference):
                self.op.device = device
                with self.assertLogs("tritonbench.utils", level="WARNING") as log:
                    self.assertFalse(self.op.accuracy(lambda: torch.ones(1), reference))
                self.assertNotIn("CUTracer", "\n".join(log.output))

    def test_determinism_hint_only_outside_tolerance(self):
        for second, expected in (
            (1.0, DeterminismResult.PASS),
            (1.001, DeterminismResult.NON_DETERMINISTIC),
            (2.0, DeterminismResult.FAIL),
        ):
            with self.subTest(second=second):
                fn = Mock(side_effect=[torch.tensor(1.0), torch.tensor(second)])
                with self.assertLogs("tritonbench.utils", level="INFO") as log:
                    self.assertEqual(self.op._check_determinism(fn, 2), expected)
                self.assertEqual(
                    "CUTracer" in "\n".join(log.output), expected is DeterminismResult.FAIL
                )
