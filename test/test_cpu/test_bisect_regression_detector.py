import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tritonbench.operators import load_opbench_by_name
from tritonbench.utils.parser import get_parser

DETECTOR = Path(__file__).parents[2] / ".ci/bisect/regression_detector.py"


@unittest.skipUnless(DETECTOR.exists(), "needs the source checkout")
class TestBisectRegressionDetector(unittest.TestCase):
    def setUp(self):
        args = ["--device", "cpu", "--op", "test_op", "--simple-output"]
        args += ["--metrics", "test_metric_per_benchmark"]
        tb_args, extra_args = get_parser(args).parse_known_args(args)
        test_op = load_opbench_by_name("test_op")(tb_args, extra_args)
        test_op.run()
        self.result = test_op.output
        self.metrics = [next(iter(y.values())) for _, y in self.result.result]
        self.baseline = self._benchmark_output(5.0)

    def _benchmark_output(self, value):
        for metrics in self.metrics:
            metrics.extra_metrics["test_metric_per_benchmark"] = value
        return str(self.result)

    def _detect(self, output):
        with tempfile.TemporaryDirectory() as temp_dir:
            baseline_log = Path(temp_dir) / "baseline.log"
            baseline_log.write_text(self.baseline)
            benchmark = Path(temp_dir) / "benchmark.py"
            benchmark.write_text(f"print({output!r}, end='')")
            env = {
                **os.environ,
                "FUNCTIONAL": "0",
                "BASELINE_LOG": str(baseline_log),
                "REPRO_CMDLINE": f"{sys.executable} {benchmark} --simple-output",
            }
            return subprocess.run([sys.executable, str(DETECTOR)], env=env).returncode

    def test_exit_code_for_valid_average(self):
        self.assertEqual(self._detect(self._benchmark_output(5.0)), 0)
        self.assertEqual(self._detect(self._benchmark_output(10.0)), 1)

    def test_missing_average_is_not_a_regression(self):
        self.metrics[0].error_msg = "test failure"
        output = self._benchmark_output(5.0)
        # 125 makes `git bisect` skip the commit, 1 would mark it as bad.
        self.assertEqual(self._detect(output + "\n"), 125)
        # Nothing printed at all.
        self.assertEqual(self._detect(""), 125)


if __name__ == "__main__":
    unittest.main()
