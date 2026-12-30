"""Tests for the kernel_source_hash ("hashes") row of the CSV report."""

import csv
import io
import json
import unittest
from collections import OrderedDict

from tritonbench.utils.triton_op import (
    BASELINE_BENCHMARKS,
    BenchmarkOperatorBackend,
    BenchmarkOperatorMetrics,
    BenchmarkOperatorResult,
    REGISTERED_BENCHMARKS,
    REGISTERED_X_VALS,
)

OP_NAME = "_csv_hash_row_test_op"
# Placeholder hash strings; the report only copies them.
HASHES = {"A": "abc", "B": "def"}


def _make_result(metrics, simple_mode=False, **extra):
    result = []
    for x_val, latencies in ((1, (1.0, 2.0)), (2, (3.0, 4.0))):
        backend_metrics = {
            backend: BenchmarkOperatorMetrics(
                latency=latency,
                kernel_source_hash=HASHES[backend],
                extra_metrics={},
                **extra,
            )
            for backend, latency in zip(HASHES, latencies)
        }
        result.append((x_val, backend_metrics))
    return BenchmarkOperatorResult(
        benchmark_name=f"{OP_NAME}_fwd",
        op_name=OP_NAME,
        op_mode="fwd",
        metrics=metrics,
        simple_mode=simple_mode,
        result=result,
        expected_num_inputs=len(result),
    )


def _csv_rows(result):
    fileobj = io.StringIO()
    result.write_csv_to_file(fileobj)
    return list(csv.reader(io.StringIO(fileobj.getvalue()), delimiter=";"))


class CsvHashRowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        REGISTERED_X_VALS[OP_NAME] = "x_val"
        REGISTERED_BENCHMARKS[OP_NAME] = OrderedDict(
            (b, BenchmarkOperatorBackend(name=b, label=b)) for b in HASHES
        )

    @classmethod
    def tearDownClass(cls):
        REGISTERED_X_VALS.pop(OP_NAME, None)
        REGISTERED_BENCHMARKS.pop(OP_NAME, None)

    def test_hash_under_each_backend_hash_column(self):
        rows = _csv_rows(_make_result(["latency", "kernel_source_hash"]))
        self.assertEqual(
            rows[0],
            [
                "x_val",
                "A-latency",
                "A-kernel_source_hash",
                "B-latency",
                "B-kernel_source_hash",
            ],
        )
        self.assertEqual(rows[1], ["1", "1.0", "", "2.0", ""])
        self.assertEqual(rows[2], ["2", "3.0", "", "4.0", ""])
        self.assertEqual(rows[3], ["hashes", "", "abc", "", "def"])
        self.assertEqual(rows[4], ["average", "2.0", "", "3.0", ""])

    def test_hash_only(self):
        rows = _csv_rows(_make_result(["kernel_source_hash"]))
        self.assertEqual(rows[3], ["hashes", "abc", "def"])

    def test_hash_before_latency(self):
        rows = _csv_rows(_make_result(["kernel_source_hash", "latency"]))
        self.assertEqual(rows[0][1:3], ["A-kernel_source_hash", "A-latency"])
        self.assertEqual(rows[3], ["hashes", "abc", "", "def", ""])

    def test_x_only_metric(self):
        rows = _csv_rows(
            _make_result(
                ["latency", "hw_roofline", "kernel_source_hash"], hw_roofline=0.5
            )
        )
        self.assertEqual(rows[0][1], "hw_roofline")
        self.assertEqual(rows[3], ["hashes", "", "", "abc", "", "def"])
        self.assertEqual(rows[4], ["average", "0.5", "2.0", "", "3.0", ""])

    def test_metric_skipped_for_baseline(self):
        BASELINE_BENCHMARKS[OP_NAME] = ["A"]
        self.addCleanup(BASELINE_BENCHMARKS.pop, OP_NAME, None)
        rows = _csv_rows(
            _make_result(["latency", "speedup", "kernel_source_hash"], speedup=1.5)
        )
        self.assertEqual(
            rows[0],
            [
                "x_val",
                "A-latency",
                "A-kernel_source_hash",
                "B-latency",
                "B-speedup",
                "B-kernel_source_hash",
            ],
        )
        self.assertEqual(rows[3], ["hashes", "", "abc", "", "", "def"])

    def test_missing_hash(self):
        result = _make_result(["latency", "kernel_source_hash"])
        for _, backend_metrics in result.result:
            backend_metrics["B"].kernel_source_hash = None
        rows = _csv_rows(result)
        self.assertEqual(rows[3], ["hashes", "", "abc", "", ""])

    def test_hash_keys_in_userbenchmark_dict_and_json(self):
        result = _make_result(["latency", "kernel_source_hash"])
        prefix = f"tritonbench_{result.benchmark_name}[x_hashes-"
        expected = {
            f"{prefix}A]_latency": None,
            f"{prefix}A]_kernel_source_hash": "abc",
            f"{prefix}B]_latency": None,
            f"{prefix}B]_kernel_source_hash": "def",
        }
        metrics = result.userbenchmark_dict
        self.assertEqual(
            {k: v for k, v in metrics.items() if k.startswith(prefix)}, expected
        )
        fileobj = io.StringIO()
        result.write_json_to_file(fileobj)
        loaded = json.loads(fileobj.getvalue())
        self.assertEqual(
            {k: v for k, v in loaded.items() if k.startswith(prefix)}, expected
        )

    def test_simple_mode(self):
        rows = _csv_rows(
            _make_result(["latency", "kernel_source_hash"], simple_mode=True)
        )
        self.assertEqual(rows[3], ["hashes", "", "abc", "", "def"])
        self.assertEqual(rows[4], ["2.0,,3.0,"])


if __name__ == "__main__":
    unittest.main()
