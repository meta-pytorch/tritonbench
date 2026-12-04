import contextlib
import types
import unittest
from unittest import mock

from tritonbench.components.do_bench import run as bench_run


class FakeCache:
    def zero_(self):
        raise AssertionError("cache must be cleared through the driver hook")


class FakeDriver:
    def __init__(self, cache, log):
        self.active = self
        self._cache = cache
        self._log = log

    def get_empty_cache_for_benchmark(self):
        return self._cache

    def clear_cache(self, cache):
        assert cache is self._cache
        capturing = getattr(getattr(self, "device_module", None), "capturing", False)
        self._log.append("clear_in" if capturing else "clear")


class FakeEvent:
    def __init__(self, enable_timing=True):
        pass

    def record(self):
        pass

    def elapsed_time(self, other):
        return 1.0


class FakeGraph:
    def __init__(self, log):
        self._log = log

    def replay(self):
        pass


class FakeDeviceModule:
    def __init__(self, log):
        self._log = log
        self.Event = FakeEvent
        self.capturing = False

    def Stream(self):
        return object()

    def stream(self, stream):
        return contextlib.nullcontext()

    def graph(self, graph):
        module = self

        @contextlib.contextmanager
        def capture():
            module.capturing = True
            module._log.append("capture_begin")
            try:
                yield
            finally:
                module.capturing = False
                module._log.append("capture_end")

        return capture()

    def synchronize(self):
        pass


class CacheClearKernelFilterTest(unittest.TestCase):
    def test_read_flush_kernel_is_excluded(self):
        self.assertTrue(bench_run._is_cache_clear_kernel("_read_flush_kernel"))
        self.assertTrue(bench_run._is_cache_clear_kernel("_read_flush_kernel.kd"))
        self.assertTrue(
            bench_run._is_cache_clear_kernel("_read_flush_kernel [clone]")
        )

    def test_thread_flush_kernel_is_kept(self):
        self.assertFalse(bench_run._is_cache_clear_kernel("thread_flush_kernel"))

    def test_zero_fill_kernel_still_excluded(self):
        self.assertTrue(bench_run._is_cache_clear_kernel(bench_run.CACHE_CLEAR_KERNEL))

    def test_unrelated_kernel_is_kept(self):
        self.assertFalse(bench_run._is_cache_clear_kernel("matmul_kernel"))


class CudagraphCacheClearTest(unittest.TestCase):
    def test_clears_through_hook_before_capture(self):
        log = []
        driver = FakeDriver(FakeCache(), log)
        fake_triton = types.SimpleNamespace(
            runtime=types.SimpleNamespace(driver=driver)
        )
        device_module = FakeDeviceModule(log)
        driver.device_module = device_module
        calls = []

        def fn():
            calls.append("fn")

        with (
            mock.patch.object(bench_run, "triton", fake_triton),
            mock.patch.object(bench_run, "get_device_module", lambda: device_module),
            mock.patch.object(
                bench_run, "get_graph_cls", lambda: lambda: FakeGraph(log)
            ),
        ):
            bench_run._do_bench_cudagraph_with_cache_clear(fn, rep=20)

        self.assertLess(log.index("clear"), log.index("capture_begin"))
        # One fn before capture, five estimate iterations, then the
        # captured loop's n_repeat=100 iterations.
        self.assertEqual(len(calls), 106)
        segments = []
        current = None
        for entry in log:
            if entry == "capture_begin":
                current = 0
            elif entry == "capture_end":
                segments.append(current)
                current = None
            elif entry == "clear_in" and current is not None:
                current += 1
        # A clear is captured inside the fn graph and the clear-only graph.
        self.assertEqual(segments, [100, 100])


if __name__ == "__main__":
    unittest.main()
