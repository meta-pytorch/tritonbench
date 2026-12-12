import json
import logging
import tempfile
import unittest
from pathlib import Path

import torch
from benchmarks.common import post_run_callback
from tritonbench.operators import load_opbench_by_name
from tritonbench.operators_collection import list_operators_by_collection
from tritonbench.utils.parser import get_parser


class TestTritonbenchCpu(unittest.TestCase):
    def _get_test_op(self, op_name="test_op", extra_args=[]):
        parser = get_parser(["--device", "cpu", "--op", op_name])
        args = ["--device", "cpu", "--op", op_name]
        if extra_args:
            args.extend(extra_args)
        tb_args, extra_args = parser.parse_known_args(args)
        Operator = load_opbench_by_name(tb_args.op)
        test_op = Operator(tb_args, extra_args)
        return test_op

    def test_cpu_layer_norm(self):
        layer_norm_op = self._get_test_op(
            "layer_norm",
            extra_args=[
                "--only",
                "torch_layer_norm,torch_compile_layer_norm",
                "--metrics",
                "latency,accuracy",
                "--num-inputs",
                "1",
            ],
        )
        layer_norm_op.run()
        benchmark_output = layer_norm_op.output
        headers, table = benchmark_output._table()
        self.assertIn("torch_layer_norm-latency", headers)
        self.assertIn("torch_compile_layer_norm-latency", headers)
        self.assertIn("torch_compile_layer_norm-accuracy", headers)
        # accuracy metric should be True in the table
        self.assertEqual(True, table[0][-1])

    def test_cpu_gdn_fwd_h_tflops(self):
        # tflops goes through Operator.flops, which counts flops with FlopCounterMode.
        gdn_op = self._get_test_op(
            "gdn_fwd_h",
            extra_args=[
                "--only",
                "eager",
                "--metrics",
                "latency,tflops",
                "--num-inputs",
                "1",
                "--batch",
                "1",
                "--n-heads",
                "2",
                "--seq-len",
                "128",
                "--chunk-size",
                "64",
                "--d-head",
                "16",
                "--expand-v",
                "1",
            ],
        )
        gdn_op.run()
        headers, table = gdn_op.output._table()
        self.assertGreater(table[0][headers.index("eager-tflops")], 0)

    def test_cpu_mamba2_chunk_state_unaligned_seq_len(self):
        # seq_len is not a multiple of chunk_size, so the reference pads its inputs.
        from tritonbench.operators.mamba2_chunk_state.operator import (
            torch_chunk_state_fwd,
        )

        batch, seq_len, nheads, ngroups, dhead, dstate = 1, 100, 2, 1, 4, 4
        chunk_size, nchunks = 64, 2
        pad = nchunks * chunk_size - seq_len
        torch.manual_seed(0)
        B = torch.rand(batch, seq_len, ngroups, dstate)
        x = torch.rand(batch, seq_len, nheads, dhead)
        dt = torch.rand(batch, nheads, nchunks, chunk_size)
        dA_cumsum = torch.rand(batch, nheads, nchunks, chunk_size)
        out = torch_chunk_state_fwd(B, x, dt, dA_cumsum)
        # The same inputs, zero-padded by hand, must give the same states.
        expected = torch_chunk_state_fwd(
            torch.nn.functional.pad(B, (0, 0, 0, 0, 0, pad)),
            torch.nn.functional.pad(x, (0, 0, 0, 0, 0, pad)),
            dt,
            dA_cumsum,
        )
        torch.testing.assert_close(out, expected)

    def test_cpu_metric_x_only_true(
        self,
    ):  # test x_only = True argument in register_metric()
        test_op = self._get_test_op()
        test_op.run()
        benchmark_operator_result = test_op.output
        headers, table = benchmark_operator_result._table()

        self.assertIn("test_metric", headers)  # x_only = True
        self.assertNotIn(
            "test_op-test_metric", headers
        )  # test_op-test_metric occurs only when x_only = False

    def test_cpu_metric_custom_label(self):
        test_op = self._get_test_op()
        test_op.run()
        benchmark_operator_result = test_op.output
        headers, table = benchmark_operator_result._table()

        self.assertTrue(
            ["new_op_label-" in header for header in headers]
        )  # custom benchmark label should be used in headers
        self.assertFalse(
            any(["test_op-" in header for header in headers])
        )  # default benchmark label should not be present in headers

    def test_ci_aggregate_metrics_are_all_or_nothing(self):
        test_op = self._get_test_op(
            extra_args=[
                "--metrics",
                "test_metric_per_benchmark",
            ]
        )
        test_op.run()
        benchmark_result = test_op.output
        for _, backend_metrics in benchmark_result.result:
            metrics = next(iter(backend_metrics.values()))
            metric_value = metrics.extra_metrics["test_metric_per_benchmark"]
            metrics.extra_metrics["test_metric_per_benchmark"] = metric_value[0]
        avg_key = "tritonbench_test_op_fwd[new_op_label]-test_metric_per_benchmark-avg"
        pass_key = "tritonbench_test_op_fwd-pass"

        complete_metrics = benchmark_result.userbenchmark_dict
        self.assertAlmostEqual(complete_metrics[avg_key], 23 / 3)
        self.assertEqual(complete_metrics[pass_key], 1)

        benchmark_result.metrics.append("kernel_source_hash")
        hash_metrics = benchmark_result.userbenchmark_dict
        self.assertAlmostEqual(hash_metrics[avg_key], 23 / 3)
        self.assertEqual(len(benchmark_result.result), 3)
        benchmark_result.metrics.remove("kernel_source_hash")

        last_result = benchmark_result.result.pop()
        with self.assertLogs("tritonbench.utils.triton_op", level="WARNING") as logs:
            truncated_metrics = benchmark_result.userbenchmark_dict
        self.assertNotIn(avg_key, truncated_metrics)
        self.assertEqual(truncated_metrics[pass_key], 0)
        self.assertIn("expected 3 input results, got 2", logs.output[0])

        benchmark_result.result.append(last_result)
        failed_metrics = next(iter(benchmark_result.result[1][1].values()))
        failed_metrics.error_msg = "test failure"
        partial_metrics = benchmark_result.userbenchmark_dict
        self.assertNotIn(avg_key, partial_metrics)
        self.assertEqual(partial_metrics[pass_key], 0)

    def test_ci_callback_preserves_partial_failure(self):
        reported_pass_key = "tritonbench_test_op_fwd-pass"
        ci_pass_key = "tritonbench_configured_test_op-pass"
        with tempfile.TemporaryDirectory() as temp_dir:
            output_file = Path(temp_dir) / "test_op.json"
            with open(output_file, "w") as file:
                json.dump({reported_pass_key: 0}, file)
            output_files = []

            post_run_callback(
                logging.getLogger(__name__),
                "test_group",
                "configured_test_op",
                output_file,
                output_files,
                disabled=False,
            )

            with open(output_file, "r") as file:
                metrics = json.load(file)
            self.assertEqual(metrics[ci_pass_key], 0)
            self.assertNotIn(reported_pass_key, metrics)
            self.assertEqual(output_files, [output_file])

    def test_cpu_list_operators_by_collection(self):
        all_ops = list_operators_by_collection(op_collection="all")
        self.assertTrue("aten.add.Tensor" in all_ops)
        self.assertTrue(len(all_ops) > 0)
        default_ops = list_operators_by_collection("default")
        self.assertTrue(len(default_ops) > 0)
        liger_ops = list_operators_by_collection("liger")
        self.assertTrue(len(liger_ops) > 0)
