import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from benchmarks.common import backend_failures, entry_modes, post_run_callback
from tritonbench.operators import load_opbench_by_name
from tritonbench.operators_collection import list_operators_by_collection
from tritonbench.utils.env_utils import is_fbcode
from tritonbench.utils.parser import get_parser
from tritonbench.utils.triton_op import BenchmarkOperatorMetrics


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

    @unittest.skipUnless(is_fbcode(), "fused_matmul_layernorm is internal-only")
    def test_cpu_fused_matmul_layernorm_in_bf16(self):
        # bf16 must leave the LayerNorm parameters fp32: the references
        # normalize the fp32 matmul output, and F.layer_norm rejects a bf16
        # weight next to it.
        op = self._get_test_op(
            "fused_matmul_layernorm",
            extra_args=[
                "--precision",
                "bf16",
                "--only",
                "unfused_pytorch,inductor",
                "--metrics",
                "latency",
                "--num-inputs",
                "1",
                "--M",
                "256",
                "--K",
                "64",
                "--N",
                "512",
            ],
        )
        op.run()
        headers, table = op.output._table()
        row = dict(zip(headers, table[0]))
        # A backend that raised has its error message in place of the latency.
        self.assertNotIsInstance(row["unfused_pytorch-latency"], str)
        self.assertNotIsInstance(row["inductor-latency"], str)

    @unittest.skipUnless(is_fbcode(), "the HSTU kernels are only copied in fbcode")
    def test_cpu_hstu_cross_attention_bwd_loads_its_kernel_copy(self):
        operator = load_opbench_by_name("hstu_cross_attention_bwd")
        module = sys.modules[operator.__module__]
        self.assertTrue(module.HAS_HSTU_CROSS_ATTN, repr(module.IMPORT_ERROR))
        self.assertEqual(
            Path(module.xa.__file__).absolute().parent,
            Path(module.__file__).absolute().parent / "fb",
        )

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

    def test_ci_callback_merges_per_mode_results(self):
        # `--mode fwd,bwd` writes <entry>_fwd.json and <entry>_bwd.json and
        # leaves <entry>.json empty.
        ci_pass_key = "tritonbench_configured_test_op-pass"
        with tempfile.TemporaryDirectory() as temp_dir:
            output_file = Path(temp_dir) / "test_op.json"
            output_file.touch()
            for mode in ("fwd", "bwd"):
                with open(Path(temp_dir) / f"test_op_{mode}.json", "w") as file:
                    json.dump(
                        {
                            f"tritonbench_test_op_{mode}[x_(2,)-triton]_latency": 1.0,
                            f"tritonbench_test_op_{mode}-pass": 1,
                        },
                        file,
                    )
            output_files = []

            post_run_callback(
                logging.getLogger(__name__),
                "test_group",
                "configured_test_op",
                output_file,
                output_files,
                disabled=False,
                modes=entry_modes("--op test_op --mode fwd,bwd"),
            )

            with open(output_file, "r") as file:
                metrics = json.load(file)
            self.assertEqual(metrics[ci_pass_key], 1)
            self.assertIn("tritonbench_test_op_bwd[x_(2,)-triton]_latency", metrics)

    def test_ci_callback_fails_an_entry_when_a_mode_left_no_result(self):
        # bwd timed out: run_config moves on and the callback still runs.
        ci_pass_key = "tritonbench_configured_test_op-pass"
        with tempfile.TemporaryDirectory() as temp_dir:
            output_file = Path(temp_dir) / "test_op.json"
            output_file.touch()
            with open(Path(temp_dir) / "test_op_fwd.json", "w") as file:
                json.dump({"tritonbench_test_op_fwd-pass": 1}, file)
            (Path(temp_dir) / "test_op_bwd.json").write_text('{"tritonbench_te')

            post_run_callback(
                logging.getLogger(__name__),
                "test_group",
                "configured_test_op",
                output_file,
                [],
                disabled=False,
                modes=["fwd", "bwd"],
            )

            with open(output_file, "r") as file:
                metrics = json.load(file)
            self.assertEqual(metrics[ci_pass_key], 0)

    def test_backend_failures_lists_inputs_that_errored(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_file = Path(temp_dir) / "bmm.json"
            with open(output_file, "w") as file:
                json.dump(
                    {
                        "tritonbench_bmm_fwd[x_(1, 2)-triton_bmm]_latency": "1.19",
                        "tritonbench_bmm_fwd[x_(1, 2)-triton_bmm]_best_config": "BLOCK_M: 64",
                        "tritonbench_bmm_fwd[x_(3, 4)-triton_bmm]_latency": "unsupported operand type(s) for -",
                        "tritonbench_bmm_fwd[x_average-triton_bmm]_latency": None,
                        "tritonbench_bmm_fwd[x_(1, 2)-flash_v3]_latency": "Flash Attention v3 does not support rel attention type",
                        "tritonbench_bmm_fwd[x_(3, 4)-aten]_latency": 0.5,
                        "tritonbench_bmm_fwd[x_(3, 4)-inductor]_latency": (
                            "backend='inductor' raised:\n"
                            "RuntimeError: expected scalar type Float but found BFloat16\n\n"
                            "Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace"
                        ),
                    },
                    file,
                )
            self.assertEqual(
                backend_failures([output_file]),
                [
                    {
                        "op": "bmm",
                        "backend": "flash_v3",
                        "mode": "fwd",
                        "failed": 1,
                        "inputs": 1,
                        "error": "Flash Attention v3 does not support rel attention type",
                        "unsupported": True,
                    },
                    {
                        "op": "bmm",
                        "backend": "inductor",
                        "mode": "fwd",
                        "failed": 1,
                        "inputs": 1,
                        "error": "RuntimeError: expected scalar type Float but found BFloat16",
                        "unsupported": False,
                    },
                    {
                        "op": "bmm",
                        "backend": "triton_bmm",
                        "mode": "fwd",
                        "failed": 1,
                        "inputs": 2,
                        "error": "unsupported operand type(s) for -",
                        "unsupported": False,
                    },
                ],
            )

    def test_compile_time_without_a_measurement_is_empty(self):
        # A compile-time run that measured nothing leaves compile time empty
        # instead of failing the backend's other metrics.
        test_op = self._get_test_op()
        metrics = BenchmarkOperatorMetrics(walltime=1.0)
        with mock.patch("tritonbench.operators.op_task.OpTask") as op_task:
            op_task.return_value.get_attribute.return_value = None
            self.assertEqual(
                test_op.compile_time(0, "test_backend", metrics), (None, None)
            )

    def test_cpu_list_operators_by_collection(self):
        all_ops = list_operators_by_collection(op_collection="all")
        self.assertTrue("aten.add.Tensor" in all_ops)
        self.assertTrue(len(all_ops) > 0)
        default_ops = list_operators_by_collection("default")
        self.assertTrue(len(default_ops) > 0)
        liger_ops = list_operators_by_collection("liger")
        self.assertTrue(len(liger_ops) > 0)
