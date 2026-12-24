import argparse
import copy
import csv
import functools
import hashlib
import json
import logging
import os
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import types
from collections import defaultdict, OrderedDict
from dataclasses import asdict, dataclass, fields
from enum import Enum
from numbers import Number
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Type, Union

import psutil
import tabulate
import torch
from torch.utils._pytree import tree_leaves, tree_map

# Triton is optional so non-Triton devices (cpu, tpu) can run without it.
# triton is only used inside Triton/CUDA-specific code paths below.
try:
    import triton
    from triton.runtime.errors import OutOfResources as TritonOutOfResources
except ImportError:
    triton = None

    class TritonOutOfResources(Exception):
        """Placeholder when triton is absent; never raised without triton."""


try:
    from tlx.ops import UnsupportedBackward as TLXUnsupportedBackward
except ImportError:

    class TLXUnsupportedBackward(Exception):
        """Placeholder when tlx.ops.UnsupportedBackward is unavailable."""


try:
    from triton.tlx.ops import UnsupportedOp as TLXUnsupportedOp
except ImportError:

    class TLXUnsupportedOp(Exception):
        """Placeholder when triton.tlx.ops.UnsupportedOp is unavailable."""


from tritonbench.components.do_bench import do_bench_rotating, do_bench_wrapper, Latency
from tritonbench.components.do_bench.utils import (
    estimate_gpu_runtime_ms,
    resolve_warmup_and_rep,
)
from tritonbench.components.export import export_data
from tritonbench.components.power import PowerManagerTask
from tritonbench.data import get_input_loader, get_tlx_suite_loader
from tritonbench.utils.constants import (
    DEFAULT_N_REP,
    DEFAULT_N_WARMUP,
    DEFAULT_POWER_REPCNT,
    DEFAULT_QUANTILES,
    DEFAULT_SLEEP,
)
from tritonbench.utils.cudagraph_utils import CudaGraphConfig, CudaGraphError
from tritonbench.utils.diode_utils import (
    deserialize_model_config,
    setup_diode_model,
    teardown_diode_model,
)
from tritonbench.utils.env_utils import (
    apply_precision,
    get_device_module,
    get_device_name,
    get_graph_cls,
    get_llc_size,
    is_fbcode,
    is_hip,
    is_mtia,
    override_default_precision_for_input_loader,
    reset_allow_tf32,
    set_allow_tf32,
    set_env,
    set_random_seed,
)
from tritonbench.utils.input import input_cast
from tritonbench.utils.parser import get_parser
from tritonbench.utils.path_utils import add_cmd_parameter, remove_cmd_parameter
from tritonbench.utils.plugin_utils import load_plugin

if is_hip():
    from tritonbench.components.att import launch_att
else:
    from tritonbench.components.ncu import ncu_analyzer, nsys_analyzer

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@dataclass
class BenchmarkOperatorBackend:
    # backend name
    name: str
    # backend label
    label: str
    # baseline
    baseline: bool = False
    # enabled
    enabled: bool = True
    # fwd_only
    # if an operator supports backward, but one of the kernels do not
    # set fwd_only = True
    fwd_only: bool = False
    # need to be tested in ci
    # ci = False implies enabled = False
    ci: bool = True
    # tags for categorizing the backend (e.g., ['triton', 'pt2'])
    tags: Optional[List[str]] = None


REGISTERED_BENCHMARKS: Dict[str, OrderedDict[str, BenchmarkOperatorBackend]] = {}
REGISTERED_METRICS: defaultdict[str, List[str]] = defaultdict(list)
OVERRIDDEN_METRICS: defaultdict[str, List[str]] = defaultdict(list)
REGISTERED_X_VALS: Dict[str, str] = {}
BASELINE_BENCHMARKS: Dict[str, List[str]] = {}
BASELINE_SKIP_METRICS = {
    "speedup",
    "accuracy",
    "cosine_similarity",
    "snr",
    "determinism",
    "mem_footprint_compression_ratio",
    "nsys_gpu_speedup",
}
X_ONLY_METRICS = set(["hw_roofline"])
PRECISION_DTYPE_MAPPING = {
    "torch.float32": torch.float32,
    "torch.bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "tf32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "float": torch.float32,
}
_RANGE_NAME = "tritonbench_range"


class Mode(Enum):
    FWD = "fwd"
    BWD = "bwd"
    FWD_BWD = "fwd_bwd"
    FWD_NO_GRAD = "fwd_no_grad"


class DeterminismResult(Enum):
    """Result of determinism checks.

    PASS (deterministic): Bitwise identical across 3 runs
    NON_DETERMINISTIC: Not bitwise identical but within accuracy tolerance
    FAIL: Fails accuracy tolerance check
    """

    PASS = "pass"
    NON_DETERMINISTIC = "non_deterministic"
    FAIL = "fail"


class TimerContext:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.elapsed_ms = None

    def __enter__(self):
        if self.enabled:
            self._start_time = time.perf_counter()
        return self

    def __exit__(self, *args, **kwargs):
        if self.enabled:
            end_time = time.perf_counter()
            self.elapsed_ms = (end_time - self._start_time) * 1e3


def do_bench_walltime(fn, warmup=None, rep=None):
    device_module = get_device_module()
    fn()
    device_module.synchronize()

    with TimerContext() as timer:
        for _ in range(5):
            fn()
        device_module.synchronize()
    estimate_ms = timer.elapsed_ms / 5
    warmup, rep = resolve_warmup_and_rep(warmup, rep, estimate_ms)

    # compute number of warmup and repeat
    if estimate_ms == 0:
        n_warmup = DEFAULT_N_WARMUP
        n_repeat = DEFAULT_N_REP
    else:
        n_warmup = max(1, int(warmup / estimate_ms))
        n_repeat = max(1, int(rep / estimate_ms))

    # Warm-up
    for _ in range(n_warmup):
        fn()
    device_module.synchronize()

    # Benchmark
    start_time = time.perf_counter()
    for _ in range(n_repeat):
        fn()
    device_module.synchronize()
    end_time = time.perf_counter()
    wall_time_ms = (end_time - start_time) * 1e3 / n_repeat
    return wall_time_ms


def _get_current_device_id() -> int:
    return get_device_module().current_device()


def gemm_shapes(prefill: bool = False):
    """Gets an extensive list of GEMM shapes for benchmarking"""
    if not is_fbcode():
        return
    from .fb.fp8_gemm_rowwise_shapes import read_shapes_for_fp8_gemm_rowwise

    return read_shapes_for_fp8_gemm_rowwise(prefill)


def _split_params_by_comma(params: Optional[str]) -> List[str]:
    if params == None:
        return []
    return [x.strip() for x in params.split(",")] if "," in params else [params]


def _find_op_name_from_module_path(module_path: str) -> str:
    PATH_PREFIX = "tritonbench.operators."
    # We have a separate operator loader for aten operator benchmark.
    PATH_PREFIX_LOADER = "tritonbench.operator_loader."
    assert PATH_PREFIX in module_path or PATH_PREFIX_LOADER in module_path, (
        f"We rely on module path prefix to identify operator name. Expected {PATH_PREFIX}<operator_name>, get {module_path}."
    )
    if PATH_PREFIX_LOADER in module_path:
        suffix = module_path.partition(PATH_PREFIX_LOADER)[2]
        suffix = suffix.partition(".")[2]
    else:
        suffix = module_path.partition(PATH_PREFIX)[2]
    if suffix.startswith("fb."):
        return suffix.split(".")[1]
    return suffix.split(".")[0]


@dataclass
class BenchmarkOperatorMetrics:
    # latency
    latency: Optional[Latency] = None
    # tflops
    tflops: Optional[float] = None
    # speedup over baseline
    speedup: Optional[float] = None
    # accuracy over baseline (only for baseline comparison)
    accuracy: Optional[bool] = None
    # cosine similarity to baseline output (1.0 = identical direction)
    cosine_similarity: Optional[float] = None
    # signal-to-noise ratio compared to baseline (higher is better)
    snr: Optional[float] = None
    # determinism check result (independent of accuracy)
    determinism: Optional[DeterminismResult] = None
    # wall time
    walltime: Optional[float] = None
    # wall time kineto trace
    walltime_kineto_trace: Optional[str] = None
    # compile time
    compile_time: Optional[float] = None
    # synchronized wall time (ms) to build the benchmark callable, including any
    # compile, autotune, or validation call the provider runs in setup and the
    # forward run that builds a bwd/fwd_bwd callable
    setup_time: Optional[float] = None
    # synchronized wall time (ms) of the callable's first call, before warmup
    first_call_time: Optional[float] = None
    # stage breakdown of compile times
    compile_time_by_stage: Optional[Dict[str, float]] = None
    # compile time with kineto trace
    compile_trace: Optional[str] = None
    # att trace directory
    att_trace: Optional[str] = None
    # ncu replay file
    ncu_rep: Optional[str] = None
    # ncu replay file with TTGIR line numbers
    ncu_rep_ir: Optional[str] = None
    # nsys replay file
    nsys_rep: Optional[str] = None
    # kineto trace file
    kineto_trace: Optional[str] = None
    # cpu peak memory
    cpu_peak_mem: Optional[float] = None
    # gpu peak memory
    gpu_peak_mem: Optional[float] = None
    # error message
    error_msg: Optional[str] = None
    # hw roofline
    hw_roofline: Optional[float] = None
    # best config
    best_config: Optional[Dict[str, Any]] = None
    # all configs
    all_configs: Optional[str] = None
    # extra metrics
    extra_metrics: Optional[Dict[str, float]] = None
    # mem footprint
    mem_footprint_compression_ratio: Optional[float] = None
    # speedup for the summary of kernel GPU time only
    nsys_gpu_speedup: Optional[float] = None
    # hashed source code for the kernel
    kernel_source_hash: Optional[str] = None


BUILTIN_METRICS = {x.name for x in fields(BenchmarkOperatorMetrics)} - {"extra_metrics"}


@dataclass
class BenchmarkOperatorResult:
    # Print the result in a table format
    benchmark_name: str
    op_name: str
    op_mode: str
    metrics: List[str]
    simple_mode: bool
    # Tuple: (x_val, Dict[impl_name, BenchmarkOperatorMetrics])
    result: List[Tuple[Any, Dict[str, BenchmarkOperatorMetrics]]]
    expected_num_inputs: int
    _result_dict: Optional[Dict[Number, Dict[str, BenchmarkOperatorMetrics]]] = None

    def _table(self):
        table = []
        # generate headers
        headers = [REGISTERED_X_VALS[self.op_name]]
        if len(self.result) == 0:
            return headers, table
        y_val = self.result[0][1]
        backends = list(y_val.keys())
        # move the baseline benchmarks to the front of the list if they exist
        if self.op_name in BASELINE_BENCHMARKS:
            for i, bl in enumerate(BASELINE_BENCHMARKS[self.op_name]):
                if bl in backends:
                    backends.insert(i, backends.pop(backends.index(bl)))
        key_metrics = {}
        # Add header for x_only_metrics
        x_only_metrics = sorted(
            [metric for metric in self.metrics if metric in X_ONLY_METRICS]
        )
        headers.extend(x_only_metrics)
        for backend in backends:
            label = REGISTERED_BENCHMARKS[self.op_name][backend].label

            def select_metric(backend, m):
                if m in x_only_metrics:
                    return False
                if m in BASELINE_SKIP_METRICS and backend in BASELINE_BENCHMARKS.get(
                    self.op_name, []
                ):
                    return False
                if m == "all_configs":
                    return False
                return True

            key_metrics[backend] = [
                metric for metric in self.metrics if select_metric(backend, metric)
            ]
            for metric in key_metrics[backend]:
                # add extra metrics
                headers.append(f"{label}-{metric}")
        # generate rows
        hashes = {}
        results = self.result
        if "kernel_source_hash" in self.metrics:
            results = [*results, ("hashes", {})]
        avg_row = []
        # Columns of a backend that failed on some input. Their average would
        # only cover the inputs that ran, so it is left empty.
        partial_avg_cols = set()
        for x_val, y_val in results:
            col_num = 0
            row = []
            row.append(x_val)
            # Append x_only metrics
            for x_only_metric in x_only_metrics:
                if x_val == "hashes" and len(hashes) > 0:
                    continue
                next_val = None
                # retrieve x_only metrics from the first backend metrics
                x_only_metric_dict = asdict(y_val[backends[0]])
                if (
                    "extra_metrics" in x_only_metric_dict
                    and x_only_metric in x_only_metric_dict["extra_metrics"]
                ):
                    next_val = x_only_metric_dict["extra_metrics"][x_only_metric]

                else:
                    next_val = x_only_metric_dict[x_only_metric]
                row.append(next_val)
                if len(avg_row) <= col_num:
                    avg_row.append(next_val if isinstance(next_val, Number) else None)
                else:
                    if avg_row[col_num] is None:
                        avg_row[col_num] = next_val
                    elif isinstance(next_val, Number):
                        avg_row[col_num] = avg_row[col_num] + next_val
                col_num += 1
            for backend in backends:
                if x_val == "hashes" and len(hashes) > 0:
                    row.append(hashes[backend])
                    continue
                metrics_dict = asdict(y_val[backend])
                if "kernel_source_hash" in metrics_dict:
                    hashes[backend] = metrics_dict.pop("kernel_source_hash")
                if metrics_dict["error_msg"]:
                    # Add error message to the display row
                    row.append(metrics_dict["error_msg"])
                    row.extend([None] * (len(key_metrics[backend]) - 1))

                    # Skip this backend's metrics in the average row to maintain alignment
                    num_metrics_to_skip = len(key_metrics[backend])
                    for _ in range(num_metrics_to_skip):
                        if len(avg_row) <= col_num:
                            avg_row.append(None)
                        partial_avg_cols.add(col_num)
                        col_num += 1
                    continue
                for metric in key_metrics[backend]:
                    _metrics_dict = (
                        metrics_dict["extra_metrics"]
                        if metric in metrics_dict["extra_metrics"]
                        else metrics_dict
                    )
                    metric_val = _metrics_dict.get(metric, None)
                    row.append(metric_val)
                    if len(avg_row) <= col_num:
                        avg_row.append(
                            metric_val
                            if isinstance(metric_val, Number)
                            or isinstance(metric_val, Latency)
                            else None
                        )
                    else:
                        if avg_row[col_num] is None:
                            avg_row[col_num] = metric_val
                        elif isinstance(metric_val, Number) or isinstance(
                            metric_val, Latency
                        ):
                            avg_row[col_num] = avg_row[col_num] + metric_val
                    col_num += 1
            table.append(row)

        for col_num in partial_avg_cols:
            avg_row[col_num] = None
        if self.simple_mode:
            # do not print header if in simple output mode
            new_avg_row = []
            for x in avg_row:
                if isinstance(x, Number):
                    new_avg_row.append(str(x / len(self.result)))
                elif isinstance(x, Latency):
                    new_avg_row.append(str(x.to_float() / len(self.result)))
                elif isinstance(x, str):
                    new_avg_row.append(x)
                else:
                    new_avg_row.append("")
            avg_row = [",".join(new_avg_row)]
        else:
            avg_row = ["average"] + [
                x / len(self.result) if isinstance(x, Number) else None for x in avg_row
            ]
        table.append(avg_row)
        return headers, table

    def _post_process_table(self, table, style="plain"):
        """
        The "plain" style will use p50 for all List or Latency metrics.
        The "with_variance" style will use "with_variance" str for Latency.
        """

        def _inner(table_cell):
            if isinstance(table_cell, list):
                # Check if all elements are numbers before calculating median
                if all(isinstance(x, Number) for x in table_cell):
                    return statistics.median(table_cell)
                else:
                    # For non-numeric lists, convert to string representation
                    table_cell_str = str(table_cell)
                    if ";" in table_cell_str:
                        logger.warning(
                            f"Metric value '{table_cell_str}' contains semicolon which may cause CSV parsing issues"
                        )
                    return table_cell_str
            elif isinstance(table_cell, Latency):
                # print variance to latency metric
                return (
                    table_cell.to_str(mode=style)
                    if style == "with_variance"
                    else str(table_cell)
                )
            elif isinstance(table_cell, bool):
                return 1.0 if table_cell else 0.0
            elif isinstance(table_cell, DeterminismResult):
                return table_cell.value
            elif isinstance(table_cell, str):
                if ";" in table_cell:
                    logger.warning(
                        f"Metric value '{table_cell}' contains semicolon which may cause CSV parsing issues"
                    )
                return table_cell
            else:
                return table_cell

        return [[_inner(cell) for cell in row] for row in table]

    def write_csv_to_file(self, fileobj):
        headers, table = self._table()
        table = self._post_process_table(table)
        writer = csv.writer(fileobj, delimiter=";", quoting=csv.QUOTE_MINIMAL)
        writer.writerow(headers)
        writer.writerows(table)

    def write_csv(self, dir_path):
        # This is just a way to create a unique filename. It's not actually a
        # temporary file (since delete=False).
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix=os.path.join(dir_path, f"op_{self.op_name}_"),
            suffix=".csv",
            newline="",
            delete=False,
        ) as fileobj:
            self.write_csv_to_file(fileobj)
            return fileobj.name

    def write_json_to_file(self, fileobj):
        json.dump(self.userbenchmark_dict, fileobj, indent=4)

    @property
    def x_vals(self):
        return sorted(self._get_result_dict().keys())

    @property
    def userbenchmark_dict(self) -> Dict[str, Any]:
        # Userbenchmark Metric key format:
        # tritonbench_{op_name}_{op_mode}[{x_val}-{provider}-{metric}]
        userbenchmark_metrics_dict = {}
        result_count = len(self.result)
        has_errors = any(
            metrics.error_msg
            for _, backend_metrics in self.result
            for metrics in backend_metrics.values()
        )
        benchmark_complete = (
            self.expected_num_inputs > 0
            and result_count == self.expected_num_inputs
            and not has_errors
        )
        if not benchmark_complete:
            error_note = " with backend errors" if has_errors else ""
            logger.warning(
                "Skipping aggregate metrics: expected %d input results, got %d%s",
                self.expected_num_inputs,
                result_count,
                error_note,
            )
        headers, table = self._table()
        table = self._post_process_table(table)
        agg_data = {}
        benchmark_name = (
            self.benchmark_name
            if self.benchmark_name
            else f"{self.op_name}_{self.op_mode}"
        )
        for row_index, row in enumerate(table):
            x_val = row[0]

            for ind, v in enumerate(row[1:]):
                header = headers[ind + 1]
                provider, _, metrics_name = header.partition("-")
                metrics_dict = {metrics_name: v}
                if v and isinstance(v, dict):
                    metrics_dict = {
                        f"{metrics_name}-{k}": value for k, value in v.items()
                    }
                for metrics, value in metrics_dict.items():
                    metric_name = (
                        f"tritonbench_{benchmark_name}[x_{x_val}-{provider}]_{metrics}"
                    )
                    userbenchmark_metrics_dict[metric_name] = value
                    # _table adds hash and average rows after the input rows.
                    if row_index >= result_count:
                        continue
                    agg_metric_name = (
                        f"tritonbench_{benchmark_name}[{provider}]-{metrics}-avg"
                    )
                    if value is None:
                        continue
                    numeric_value = value
                    if isinstance(value, str):
                        try:
                            numeric_value = float(value)
                        except (ValueError, TypeError):
                            continue
                    if isinstance(numeric_value, (int, float)):
                        agg_data[agg_metric_name] = agg_data.get(
                            agg_metric_name, []
                        ) + [numeric_value]
        final_agg_data = {}
        if benchmark_complete:
            for key, values in agg_data.items():
                if len(values) != self.expected_num_inputs:
                    logger.warning(
                        "Skipping aggregate metric %s: expected %d values, got %d",
                        key,
                        self.expected_num_inputs,
                        len(values),
                    )
                    continue
                final_agg_data[key] = sum(values) / len(values)
        userbenchmark_metrics_dict.update(final_agg_data)
        userbenchmark_metrics_dict[f"tritonbench_{benchmark_name}-pass"] = int(
            benchmark_complete
        )

        return userbenchmark_metrics_dict

    def get_y_vals(self, x_val, provider, metric_name: str):
        if provider in X_ONLY_METRICS:
            maybe_baseline = list(REGISTERED_BENCHMARKS[self.op_name].keys())[0]
            metrics_dict = asdict(self._get_result_dict()[x_val][maybe_baseline])
            metric_name = provider
        else:
            y_vals = self._get_result_dict()[x_val][provider]
            metrics_dict = asdict(y_vals)
        if metric_name in metrics_dict:
            return metrics_dict[metric_name]
        assert metric_name in metrics_dict["extra_metrics"], (
            f"Metric {metric_name} could not be found."
        )
        return metrics_dict["extra_metrics"][metric_name]

    def _get_result_dict(self):
        if not self._result_dict:
            self._result_dict = {}
            for x_val, y_val in self.result:
                self._result_dict[x_val] = y_val
        return self._result_dict

    def __str__(self):
        headers, table = self._table()
        table = self._post_process_table(table, style="with_variance")
        table = tabulate.tabulate(table, headers=headers, stralign="right")
        return table


def find_enabled_benchmarks(mode, benchmark_backends, skip_benchmarks):
    """Condition: enabled, not skipped"""

    def runnable(m, backend):
        return (not (m == Mode.BWD or m == Mode.FWD_BWD)) or not backend.fwd_only

    if skip_benchmarks:
        # even if we are skipping benchmarks, we have to check if the backend is enabled
        # e.g., we can't run CUTLASS on AMD even if it isn't explicitly skipped
        benchmarks = [
            bm
            for bm in benchmark_backends.keys()
            if bm not in skip_benchmarks
            and runnable(mode, benchmark_backends[bm])
            and benchmark_backends[bm].enabled
        ]
    else:
        benchmarks = [
            bm
            for bm in benchmark_backends.keys()
            if benchmark_backends[bm].enabled and runnable(mode, benchmark_backends[bm])
        ]
    return benchmarks


def register_x_val(label: str = "x_val"):
    def decorator(function):
        operator_name = _find_op_name_from_module_path(function.__module__)
        REGISTERED_X_VALS[operator_name] = label

        def _inner(self, *args, **kwargs):
            return function(self, *args, **kwargs)

        return _inner

    return decorator


def register_benchmark(
    operator_name: Optional[str] = None,
    func_name: Optional[str] = None,
    baseline: bool = False,
    enabled: bool = True,
    fwd_only: bool = False,
    label: Optional[str] = None,
    tags: Optional[List[str]] = None,
    cls: Optional[Type] = None,
):
    def decorator(function):
        op_name = (
            operator_name
            if operator_name
            else _find_op_name_from_module_path(function.__module__)
        )
        fn_name = function.__name__ if not func_name else func_name
        backend_config = BenchmarkOperatorBackend(
            name=fn_name,
            label=label if label else fn_name,
            baseline=baseline,
            enabled=enabled,
            fwd_only=fwd_only,
            tags=tags,
        )
        if op_name not in REGISTERED_BENCHMARKS:
            REGISTERED_BENCHMARKS[op_name] = OrderedDict()
        REGISTERED_BENCHMARKS[op_name][fn_name] = backend_config
        if backend_config.baseline:
            if op_name not in BASELINE_BENCHMARKS:
                BASELINE_BENCHMARKS[op_name] = []
            if fn_name not in BASELINE_BENCHMARKS[op_name]:
                BASELINE_BENCHMARKS[op_name].append(fn_name)

        def _inner(self, *args, **kwargs):
            return function(self, *args, **kwargs)

        if cls:
            assert fn_name, "func_name must be provided when using class."
            setattr(cls, fn_name, _inner)
        return _inner

    return decorator


def register_metric(
    # Metrics that only apply to non-baseline impls
    # E.g., accuracy, speedup
    skip_baseline: bool = False,
    # Metrics that are the same across all impls
    # E.g., x_shape, hw_roofline
    x_only: bool = False,
):
    def decorator(func):
        metric_name = func.__name__
        operator_name = _find_op_name_from_module_path(func.__module__)
        if metric_name not in BUILTIN_METRICS:
            REGISTERED_METRICS[operator_name].append(func.__name__)
        else:
            OVERRIDDEN_METRICS[operator_name].append(metric_name)
        if skip_baseline:
            BASELINE_SKIP_METRICS.add(func.__name__)
        if x_only:
            X_ONLY_METRICS.add(func.__name__)

        def _inner(self, *args, **kwargs):
            return func(self, *args, **kwargs)

        return _inner

    return decorator


class PostInitProcessor(type):
    def __call__(cls, *args, **kwargs):
        obj = type.__call__(cls, *args, **kwargs)
        obj.__post__init__()
        return obj


def _translate_mode(tb_args):
    def _has_and_true(attr):
        if hasattr(tb_args, attr) and getattr(tb_args, attr):
            return True
        return False

    if _has_and_true("fwd"):
        tb_args.mode = "fwd"
    if _has_and_true("bwd"):
        tb_args.mode = "bwd"
    if _has_and_true("fwd_bwd"):
        tb_args.mode = "fwd_bwd"
    if _has_and_true("fwd_no_grad"):
        tb_args.mode = "fwd_no_grad"


def override_args(args_to_override):
    parser = get_parser()
    tb_args, extra_args = parser.parse_known_args(args_to_override)
    return tb_args, extra_args


def _clone_tensors(inputs):
    clones = {}

    def clone(x):
        if not isinstance(x, torch.Tensor):
            return x
        if id(x) not in clones:
            copy = x.detach().clone()
            if isinstance(x, torch.nn.Parameter):
                copy = torch.nn.Parameter(copy, requires_grad=x.requires_grad)
            else:
                copy.requires_grad_(x.requires_grad)
            clones[id(x)] = copy
        return clones[id(x)]

    return tree_map(clone, inputs)


def _tensor_bytes(inputs) -> int:
    storages = {}
    for x in tree_leaves(inputs):
        if isinstance(x, torch.Tensor):
            storage = x.untyped_storage()
            storages[(x.device, storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


_MAX_ROTATING_COPIES = 4096


def _num_rotating_copies(copy_bytes: int, llc_size: int) -> int:
    footprint = max(4 * llc_size, 256 * 2**20)
    return min(-(-footprint // copy_bytes), _MAX_ROTATING_COPIES)


class BenchmarkOperator(metaclass=PostInitProcessor):
    mode: Mode = Mode.FWD
    test: str = "eval"
    device: str = "cuda"
    # By default, do not touch the input data dtype
    DEFAULT_PRECISION = "bypass"
    # Whether the operator is forward-only
    FWD_ONLY: bool = False
    # By default, only collect latency metrics
    # Each operator can override to define their own default metrics
    DEFAULT_METRICS = ["latency"]
    required_metrics: List[str]
    _cur_input_id: Optional[int] = None
    _cur_backend_name: Optional[str] = None
    _input_iter: Optional[Generator] = None
    extra_args: List[str] = []
    example_inputs: Any = None
    use_cuda_graphs: bool = False
    is_compute_bound = True
    # reset dynamo to avoid errors like https://github.com/meta-pytorch/tritonbench/issues/90
    reset_dynamo = True
    # Hook called after each input benchmark completes
    benchmark_post_hook: Optional[Callable[[Any], None]] = None

    """
    A base class for adding operators to torch benchmark.
    """

    def __init__(
        self, tb_args: argparse.Namespace = None, extra_args: Optional[List[str]] = None
    ):
        set_env()
        set_random_seed()
        # Set Triton autotune env vars before any kernels are invoked
        if tb_args.autotune_warmup is not None:
            os.environ["TRITON_AUTOTUNE_WARMUP_MS"] = str(tb_args.autotune_warmup)
        if tb_args.autotune_rep is not None:
            os.environ["TRITON_AUTOTUNE_REP_MS"] = str(tb_args.autotune_rep)
        if tb_args.plugin:
            load_plugin(tb_args.plugin)
        if extra_args and not tb_args:
            tb_args, extra_args = override_args(extra_args)
        elif not tb_args:
            raise ValueError(
                "no args selected. Either pass in argparse namespace or give list override"
            )

        if tb_args.benchmark_name:
            self.name = tb_args.benchmark_name
        else:
            self.name = _find_op_name_from_module_path(self.__class__.__module__)
        self._raw_extra_args = copy.deepcopy(extra_args)
        self.tb_args = tb_args
        self.add_production_shapes = (
            self.tb_args.production_shapes if is_fbcode() else False
        )
        self.use_cuda_graphs = (
            self.tb_args.cudagraph if self.tb_args.cudagraph else self.use_cuda_graphs
        )
        _translate_mode(self.tb_args)
        if self.tb_args.mode == "fwd":
            self.mode = Mode.FWD
        elif self.tb_args.mode == "fwd_bwd":
            self.mode = Mode.FWD_BWD
        elif self.tb_args.mode == "fwd_no_grad":
            self.mode = Mode.FWD_NO_GRAD
        else:
            assert self.tb_args.mode == "bwd", (
                "We only accept test modes: fwd, bwd, fwd_bwd, or fwd_no_grad."
            )
            self.mode = Mode.BWD
        self.requires_grad = not (self.mode == Mode.FWD_NO_GRAD)
        self.device = tb_args.device
        self.required_metrics = (
            list(dict.fromkeys(tb_args.metrics.split(",")))
            if tb_args.metrics
            else self.DEFAULT_METRICS
        )
        # Add deprecation warning for cuda_time metric
        if "cuda_time" in self.required_metrics:
            print(
                "\033[93mWARNING: The 'cuda_time' metric is deprecated and will be removed in a future release. "
                "Please use '--metrics=latency --latency-measure-mode=profiler' instead, which provides the same "
                "functionality with L2 cache handling and kernel time measurement.\033[0m"
            )
        self.extra_args = extra_args
        if self.name not in REGISTERED_X_VALS:
            REGISTERED_X_VALS[self.name] = "x_val"
        # We rely on each operator to correctly respect the input data dtype
        if self.tb_args.precision == "bypass":
            # On TPU, fp16 fails to compile (Mosaic: "Invalid vector type for
            # load") and bf16 is the native default; prefer bf16 over an
            # operator's fp16 default when the user didn't request a precision.
            if self.device == "tpu" and self.DEFAULT_PRECISION == "fp16":
                self.tb_args.precision = "bf16"
                logger.warning(
                    "Defaulting precision to bf16 on TPU instead of this "
                    "operator's fp16 default (TPU cannot compile fp16). Pass "
                    "--precision explicitly to override."
                )
            else:
                self.tb_args.precision = self.DEFAULT_PRECISION
        self.dtype = PRECISION_DTYPE_MAPPING.get(self.tb_args.precision, None)
        if self.tb_args.baseline:
            BASELINE_BENCHMARKS[self.name] = _split_params_by_comma(
                self.tb_args.baseline
            )
        self._only = _split_params_by_comma(self.tb_args.only)
        if self._only and any(name.startswith("torch_tlx") for name in self._only):
            from tritonbench.utils.triton_utils import (
                has_tlx,
                has_torch_tlx,
                install_torch_tlx,
            )

            # Before any compile: Inductor's choices handler is thread-local and
            # backward compiles run on the autograd thread.
            if has_tlx() and has_torch_tlx():
                install_torch_tlx()
                # TLX off by default (the fleet default may turn it on), so only
                # torch_tlx_* providers, which set their own mode, get TLX; this
                # also covers lazily compiled backwards of the other providers.
                import torch._inductor.config as inductor_config

                inductor_config.triton.tlx_mode = None
        self._tlx_l2 = (
            bool(getattr(tb_args, "suite", None))
            and tb_args.suite.startswith("sm90")
            and any(
                name.startswith(("torch_tlx_", "tlx_ops_"))
                for name in (self._only or [])
            )
        )
        if self._tlx_l2:
            from tritonbench.utils.tlx_benchmark import prepare_run

            prepare_run(self)
        self._skip = _split_params_by_comma(self.tb_args.skip)
        self._force = self.tb_args.force
        self._only_match_mode = self.tb_args.only_match_mode
        # Parse input_id as comma-separated list - always store as a list
        if "," in self.tb_args.input_id:
            self._input_ids = [
                int(id.strip()) for id in self.tb_args.input_id.split(",")
            ]
        else:
            self._input_ids = [int(self.tb_args.input_id)]
        self._num_inputs = self.tb_args.num_inputs
        self._input_sample_mode = self.tb_args.input_sample_mode
        self.prod_shapes = self.tb_args.prod_shapes
        self.old_diode_topk = (
            None  # Updated in _reduce_benchmarks if running the Diode benchmark
        )
        self.old_allow_tf32 = set_allow_tf32(self.tb_args.allow_tf32)
        self.cudagraph_config = CudaGraphConfig.generate(self.use_cuda_graphs)

    # Run the post initialization
    def __post__init__(self):
        if self.tb_args.input_loader and self.tb_args.suite:
            raise ValueError("--input-loader and --suite are mutually exclusive")
        if self.tb_args.input_loader:
            override_default_precision_for_input_loader(self.tb_args)
            self.get_input_iter = get_input_loader(self, self.tb_args.input_loader)
        elif self.tb_args.suite:
            override_default_precision_for_input_loader(self.tb_args)
            self.get_input_iter = get_tlx_suite_loader(self, self.tb_args.suite)
        # Count total available inputs directly
        self._available_num_inputs = self.get_available_num_inputs()

        # Check if multiple IDs are specified explicitly
        if len(self._input_ids) > 1:
            # Multiple IDs mode
            if self._num_inputs is not None:
                raise ValueError(
                    f"Cannot use --num-inputs with multiple input IDs. "
                    f"When specifying multiple IDs (e.g., --input-id 0,2,4), the number of inputs "
                    f"is determined by the number of IDs provided ({len(self._input_ids)} in this case)."
                )
            if self._input_sample_mode in ("equally-spaced-k", "random-k"):
                raise ValueError(
                    f"Cannot use --input-sample-mode {self._input_sample_mode} with multiple input IDs. "
                    f"Either specify multiple IDs directly or use {self._input_sample_mode} with --num-inputs."
                )
            # Validate that all IDs are within range
            invalid_ids = [
                id
                for id in self._input_ids
                if id >= self._available_num_inputs or id < 0
            ]
            if invalid_ids:
                raise ValueError(
                    f"Invalid input IDs {invalid_ids}. Available inputs: 0 to {self._available_num_inputs - 1}"
                )
            self._num_inputs = len(self._input_ids)
        elif self._input_sample_mode == "equally-spaced-k":
            # Equally-spaced-k mode - generate equally spaced IDs
            if self._num_inputs is None:
                raise ValueError(
                    "--num-inputs must be specified when using --input-sample-mode equally-spaced-k"
                )

            # When using equally-spaced-k, --input-id must be 0 (the default)
            if self._input_ids[0] != 0:
                raise ValueError(
                    "--input-id must be 0 or omitted when using --input-sample-mode equally-spaced-k"
                )

            # Generate equally spaced indices
            if self._num_inputs > self._available_num_inputs:
                print(
                    f"Warning: Requested {self._num_inputs} inputs but only {self._available_num_inputs} available. "
                    f"Using all available inputs.",
                    file=sys.stderr,
                )
                self._num_inputs = self._available_num_inputs

            if self._num_inputs == 1:
                self._input_ids = [0]
            else:
                # Generate equally spaced indices
                step = (self._available_num_inputs - 1) / (self._num_inputs - 1)
                self._input_ids = [
                    int(round(i * step)) for i in range(self._num_inputs)
                ]

            print(
                f"Equally-spaced-k mode: Selected {len(self._input_ids)} equally spaced inputs (total available: {self._available_num_inputs})",
                file=sys.stderr,
            )
        elif self._input_sample_mode == "random-k":
            if self._num_inputs is None:
                raise ValueError(
                    "--num-inputs must be specified when using --input-sample-mode random-k"
                )
            if self._input_ids[0] != 0:
                raise ValueError(
                    "--input-id must be 0 or omitted when using --input-sample-mode random-k"
                )

            if self._num_inputs > self._available_num_inputs:
                logger.warning(
                    f"Requested {self._num_inputs} inputs but only {self._available_num_inputs} available. "
                    f"Using all available inputs.",
                )
                self._num_inputs = self._available_num_inputs

            # Dedicated Random instance so we don't reuse the globally-seeded MAIN_RANDOM_SEED.
            sampler = random.Random(self.tb_args.input_sample_seed)
            self._input_ids = sorted(
                sampler.sample(range(self._available_num_inputs), self._num_inputs)
            )

            logger.warning(
                f"Random-k mode: Selected {len(self._input_ids)} random inputs "
                f"(total available: {self._available_num_inputs}, seed={self.tb_args.input_sample_seed})",
            )
        else:
            # First-k mode (default) - construct sequential range based on start ID and num_inputs
            start_id = self._input_ids[0]
            if self._num_inputs is None:
                self._num_inputs = self._available_num_inputs - start_id
            if self._num_inputs > self._available_num_inputs - start_id:
                self._num_inputs = self._available_num_inputs - start_id
            # Expand single ID to sequential range
            self._input_ids = list(range(start_id, start_id + self._num_inputs))

            logger.warning(
                f"First-k mode: Selected {len(self._input_ids)} sequential inputs starting from index {start_id} "
                f"(total available: {self._available_num_inputs})",
            )

        logger.warning(
            f"Input IDs to run: {self._input_ids}",
        )

    def get_backend(self, bm_func_name: str):
        return REGISTERED_BENCHMARKS[self.name][bm_func_name]

    def _get_bm_func(self, bm_func_name: str):
        if "setup_time" not in self.required_metrics:
            return self._build_bm_func(bm_func_name)
        get_device_module().synchronize()
        with TimerContext() as timer:
            result = self._build_bm_func(bm_func_name)
            get_device_module().synchronize()
        self._bm_func_setup_ms = timer.elapsed_ms
        return result

    def _build_bm_func(self, bm_func_name: str):
        fwd_fn_lambda = getattr(self, bm_func_name, None)
        assert callable(fwd_fn_lambda), (
            f"Could not find benchmark {bm_func_name} registered in {self.name}. type is {type(getattr(self, bm_func_name, None))} "
            f"Available benchmarks: {REGISTERED_BENCHMARKS[self.name].keys()}. "
        )
        with TimerContext(enabled=logger.level <= logging.INFO) as timer:
            if isinstance(self.example_inputs, dict):
                fwd_fn = fwd_fn_lambda(**self.example_inputs)
            else:
                fwd_fn = fwd_fn_lambda(*self.example_inputs)
        logger.info(
            "Took %.02fms to get benchmark function for %s",
            timer.elapsed_ms,
            bm_func_name,
        )

        if fwd_fn is None:
            raise NotImplementedError(f"Backend {bm_func_name} returns None.")

        backend = REGISTERED_BENCHMARKS[self.name][bm_func_name]
        if self.mode == Mode.FWD:
            setattr(fwd_fn, "_name", bm_func_name)
            return fwd_fn
        elif self.mode == Mode.BWD:
            assert not backend.fwd_only, (
                f"Backend {bm_func_name} does not support backward pass."
            )
            bwd_fn = self.get_bwd_fn(fwd_fn)
            setattr(bwd_fn, "_name", bm_func_name)
            return bwd_fn
        elif self.mode == Mode.FWD_BWD:
            assert not backend.fwd_only, (
                f"Backend {bm_func_name} does not support backward pass."
            )
            bwd_fn = self.get_bwd_fn(fwd_fn)

            # FWD_BWD returns (forward_output, grad_tensors_after_backward)
            def fwd_bwd_fn():
                fwd_output = fwd_fn()
                grad_tensors = (
                    bwd_fn()
                )  # This runs backward and returns tensors with grads
                return (fwd_output, grad_tensors)

            setattr(fwd_bwd_fn, "_name", bm_func_name)
            return fwd_bwd_fn
        elif self.mode == Mode.FWD_NO_GRAD:

            def fwd_no_grad_fn():
                with torch.no_grad():
                    return fwd_fn()

            setattr(fwd_no_grad_fn, "_name", bm_func_name)
            return fwd_no_grad_fn

    def set_input_iter(self, input_iter: Callable):
        def input_decorator(input_iter):
            def input_callable(self):
                return input_iter()

            return input_callable

        self.get_input_iter = input_decorator(input_iter)
        self.get_input_iter = input_decorator(input_iter).__get__(
            self, BenchmarkOperator
        )
        self.input_iter = input_iter
        self._available_num_inputs = self.get_available_num_inputs()
        self._num_inputs = self._available_num_inputs - len(self._input_ids)
        self._input_ids = [i for i in range(0, self._num_inputs)]

    def add_benchmark(
        self, bm_func_name: str, bm_callable: Callable, baseline: bool = False
    ):
        def _inner(self, *args, **kwargs):
            # Return a callable that captures the inputs and calls the benchmark function
            def benchmark_fn():
                return bm_callable(*args, **kwargs)

            return benchmark_fn

        # Create the backend config object like register_benchmark does
        backend_config = BenchmarkOperatorBackend(
            name=bm_func_name,
            label=bm_func_name,
            baseline=baseline,
            enabled=True,
            fwd_only=False,
        )

        # Register the backend config in REGISTERED_BENCHMARKS
        if self.name not in REGISTERED_BENCHMARKS:
            REGISTERED_BENCHMARKS[self.name] = OrderedDict()
        REGISTERED_BENCHMARKS[self.name][bm_func_name] = backend_config

        # Set baseline if needed
        if backend_config.baseline:
            if self.name not in BASELINE_BENCHMARKS:
                BASELINE_BENCHMARKS[self.name] = []
            if bm_func_name not in BASELINE_BENCHMARKS[self.name]:
                BASELINE_BENCHMARKS[self.name].append(bm_func_name)

        # Bind the method to the instance
        bound_method = types.MethodType(_inner, self)
        setattr(self, bm_func_name or bm_callable.__name__, bound_method)

    def run(
        self,
        warmup: int | None = None,
        rep: int | None = None,
        quantiles=DEFAULT_QUANTILES,
        sleep=DEFAULT_SLEEP,
    ) -> None:
        """Benchmarking the operator and returning its metrics."""
        metrics: list[tuple[Any, dict[str, BenchmarkOperatorMetrics]]] = []
        if self.tb_args.power_chart:
            if PowerManagerTask is None:
                raise RuntimeError(
                    "power_chart requires a CUDA-capable GPU with pynvml support"
                )
            power_manager_task = PowerManagerTask.create(
                self.benchmark_name,
                _get_current_device_id(),
                self.tb_args.output_dir,
            )
            power_manager_task.start()
        try:
            if "proton" in self.required_metrics:
                import triton.profiler as proton

                self._proton_session_id = proton.start()
                proton.enter_scope(f"tritonbench_run_op_{self.name}")
                proton.deactivate(self._proton_session_id)
            input_id_range = self._input_ids
            if tqdm is not None:
                input_id_range = tqdm(input_id_range)

            current_pos = 0
            for input_id in input_id_range:
                self._cur_backend_name = None
                # Skip to the correct position if there are gaps
                while current_pos < input_id:
                    self.example_inputs = self.get_example_inputs()
                    current_pos += 1

                self._cur_input_id = input_id
                self.example_inputs = self.get_example_inputs()
                current_pos += 1
                if self.reset_dynamo:
                    torch._dynamo.reset()
                x_val = self.get_x_val(self.example_inputs)
                x_val_label = REGISTERED_X_VALS.get(self.name, "x_val")
                table = tabulate.tabulate(
                    [[x_val]], headers=[x_val_label], tablefmt="simple"
                )
                logger.warning(
                    f"Running input ID {input_id}:\n{table}",
                )
                if "proton" in self.required_metrics:
                    proton.activate(self._proton_session_id)
                    proton.enter_scope(f"x_val_{x_val}")
                    proton.deactivate(self._proton_session_id)
                if self.example_inputs is None:
                    logger.warning(
                        f"The input generator get_input_iter() has depleted at id {input_id}. Available number of "
                        f"inputs: {self._available_num_inputs}.",
                        stacklevel=1,
                    )
                    break
                # Move inputs to the device
                self.example_inputs = input_cast(
                    lambda x: isinstance(x, torch.Tensor),
                    lambda x: x.to(self.device),
                    self.example_inputs,
                )
                # Handle the input data types with best effort
                apply_precision(self, self.tb_args.precision)
                # CUDAGraphs run kernels on a fresh stream. Make sure all input
                # tensors produced on the default stream have finished writing
                # before we hand them to the captured graph. Otherwise we can
                # read partially initialized values (e.g. from torch.randint)
                # and hit device-side asserts in the baseline kernels.
                if self.use_cuda_graphs:
                    if torch.accelerator.is_available():
                        torch.accelerator.synchronize()
                self.baseline_fn = None
                self.baseline_metrics = None
                self.baseline_fns = {}
                self.baseline_metrics_map = {}
                self._op_flops = {}
                if self._only:
                    if self._only_match_mode == "prefix-with-baseline":
                        # Find all benchmarks that match any of the prefixes
                        all_benchmarks = find_enabled_benchmarks(
                            self.mode, REGISTERED_BENCHMARKS[self.name], []
                        )
                        benchmarks = []
                        for bm in all_benchmarks:
                            for prefix in self._only:
                                if bm.startswith(prefix):
                                    benchmarks.append(bm)
                                    break
                    else:  # exact mode (default)
                        only_benchmarks = list(
                            dict.fromkeys(self._only)
                        )  # remove duplicates while preserving order
                        # append baselines if not in the list of only_benchmarks yet
                        if (
                            set(self.required_metrics) & BASELINE_SKIP_METRICS
                            and self.name in BASELINE_BENCHMARKS
                        ):
                            for bl in BASELINE_BENCHMARKS[self.name]:
                                if bl not in only_benchmarks:
                                    only_benchmarks.append(bl)
                        enabled_benchmarks = find_enabled_benchmarks(
                            self.mode, REGISTERED_BENCHMARKS[self.name], []
                        )
                        benchmarks = []
                        for bm in only_benchmarks:
                            if bm in enabled_benchmarks or self._force:
                                benchmarks.append(bm)
                            else:
                                logger.warning(
                                    f"Skipping benchmark {bm} since it is not enabled"
                                )
                else:
                    benchmarks = find_enabled_benchmarks(
                        self.mode, REGISTERED_BENCHMARKS[self.name], self._skip
                    )

                # Handle prefix-with-baseline mode
                if (
                    self._only_match_mode == "prefix-with-baseline"
                    and self.name in BASELINE_BENCHMARKS
                ):
                    for bl in BASELINE_BENCHMARKS[self.name]:
                        if bl not in benchmarks:
                            benchmarks.append(bl)

                # Run all baselines first, if baselines exist
                baseline_names = (
                    BASELINE_BENCHMARKS[self.name]
                    if self.name in BASELINE_BENCHMARKS
                    else []
                )
                # Accuracy-like metrics require a single baseline because they
                # compare output tensors and it is ambiguous which baseline to
                # use when multiple are configured.
                _SINGLE_BASELINE_METRICS = {"accuracy", "cosine_similarity", "snr"}
                conflicting = set(self.required_metrics) & _SINGLE_BASELINE_METRICS
                if len(baseline_names) > 1 and conflicting:
                    raise ValueError(
                        f"Multiple baselines ({', '.join(baseline_names)}) are not supported "
                        f"with accuracy-like metrics ({', '.join(sorted(conflicting))}). "
                        f"These metrics compare output tensors against a single baseline "
                        f"and it is ambiguous which baseline to use. Please specify a "
                        f"single baseline with --baseline."
                    )
                for i, bl in enumerate(baseline_names):
                    if bl in benchmarks:
                        benchmarks.remove(bl)
                        benchmarks.insert(i, bl)

                # get metrics for for each registered benchmark
                def _reduce_benchmarks(acc, bm_name: str):
                    self._cur_backend_name = bm_name
                    baseline = (
                        bm_name in BASELINE_BENCHMARKS[self.name]
                        if self.name in BASELINE_BENCHMARKS
                        else False
                    )
                    if "diode" in bm_name:
                        diode_model_config = None
                        if getattr(self.tb_args, "diode_model_config", None):
                            diode_model_config = deserialize_model_config(
                                self.tb_args.diode_model_config
                            )
                        self.old_diode_topk = setup_diode_model(
                            self.tb_args.diode_version,
                            topk=self.tb_args.diode_topk,
                            model_config=diode_model_config,
                        )
                    acc[bm_name] = self._do_bench(
                        input_id=input_id,
                        fn_name=bm_name,
                        warmup=warmup,
                        rep=rep,
                        repcnt=self.tb_args.repcnt,
                        quantiles=quantiles,
                        baseline=baseline,
                    )
                    # Synchronize after each benchmark to make errors surface sooner
                    if torch.accelerator.is_available():
                        torch.accelerator.synchronize()
                    if baseline:
                        self.baseline_metrics_map[bm_name] = acc[bm_name]
                        self._update_best_baseline()
                    if sleep:
                        logging.debug(f"Sleeping for {sleep} seconds before next run")
                        time.sleep(sleep)
                    if self.old_diode_topk is not None:
                        teardown_diode_model(self.old_diode_topk)
                        self.old_diode_topk = None
                    return acc

                y_vals: Dict[str, BenchmarkOperatorMetrics] = functools.reduce(
                    _reduce_benchmarks, benchmarks, {}
                )
                # All impls of this input have run; drop the shared backward
                # grad_output so it does not persist across inputs. The next input
                # rebuilds it lazily on the first backward call (see get_bwd_fn).
                self._shared_bwd_grad = None
                if hasattr(self, "_flash_upstream_grad"):
                    del self._flash_upstream_grad
                metrics.append((x_val, y_vals))
                logger.warning(
                    f"Completed input ID {input_id}:\n{table}",
                )
                self._cur_backend_name = None
                del self.example_inputs  # save some memory
                if "proton" in self.required_metrics:
                    proton.activate(self._proton_session_id)
                    proton.exit_scope()
                    proton.deactivate(self._proton_session_id)
            if "proton" in self.required_metrics:
                proton.activate(self._proton_session_id)
                proton.exit_scope()
                proton.finalize()
        except (KeyboardInterrupt, Exception):
            backend_suffix = (
                f" on backend {self._cur_backend_name}"
                if self._cur_backend_name is not None
                else ""
            )
            logger.warning(
                "Caught exception%s, terminating early with partial results",
                backend_suffix,
                exc_info=True,
            )
            if getattr(self, "_cur_input_id", None) is not None:
                logger.warning(
                    "Failing input: --input-id %s --num-inputs 1 --input-sample-mode first-k",
                    self._cur_input_id,
                )
            if self.tb_args.exit_on_exception:
                os._exit(1)
            raise
        finally:
            result = BenchmarkOperatorResult(
                benchmark_name=self.tb_args.benchmark_name,
                op_name=self.name,
                op_mode=self.mode.value,
                metrics=self.required_metrics,
                simple_mode=self.tb_args.simple_output,
                result=metrics,
                expected_num_inputs=len(self._input_ids),
            )
            if self.tb_args.power_chart:
                power_manager_task.stop()
                power_manager_task.finalize(result)
            self.output = result
            reset_allow_tf32(self.old_allow_tf32)

    def get_x_val(self, example_inputs) -> Any:
        return self._cur_input_id

    def get_cudagraph_stream(self):
        return self.cudagraph_config.get_stream()

    def get_bwd_fn(self, fwd_fn: Callable) -> Callable:
        # Extract tensors that require gradients from example_inputs
        grad_tensors = []

        def extract_if_requires_grad(x):
            if isinstance(x, torch.Tensor) and x.requires_grad:
                grad_tensors.append(x)
            return x

        # Use tree_map to find all grad tensors in example_inputs
        # example_inputs is set by the benchmark framework and contains the current input
        tree_map(extract_if_requires_grad, self.example_inputs)

        state = {"y": None, "dy": None}

        def bwd_fn():
            # Clear existing gradients
            for t in grad_tensors:
                if t.grad is not None:
                    t.grad = None

            # Initialize on first call
            if state["y"] is None:
                output = fwd_fn()
                state["y"] = output[0] if isinstance(output, tuple) else output
                # Share ONE upstream gradient across every implementation of this
                # op/input so the backward accuracy check feeds all impls the
                # identical grad_output. We used to regenerate it per-impl via
                # `manual_seed(0); randn_like(...)`, which only yields the same
                # tensor where the *device* RNG is reset by manual_seed. On CUDA it
                # is, so per-impl regeneration matched. On TPU (torch_tpu) the
                # device RNG is not reliably reset by manual_seed at runtime, so
                # each impl drew a *different* grad_output and the backward check
                # failed spuriously even though the kernels were correct. Computing
                # it once is behavior-preserving on CUDA (same seeded values) and
                # makes TPU behave the same. The cache is scoped to the current
                # input: run() clears it once all impls of an input have run, so it
                # never persists across inputs.
                y = state["y"]
                cached = getattr(self, "_shared_bwd_grad", None)
                if cached is None:
                    torch.manual_seed(0)
                    cached = 0.1 * torch.randn_like(y)
                    self._shared_bwd_grad = cached
                state["dy"] = cached

            # Run backward
            state["y"].backward(state["dy"], retain_graph=True)

            # Return the tensors (not gradients) for accuracy checking
            return grad_tensors

        return bwd_fn

    def get_input_iter(self) -> Generator:
        """Return the dynamic input iterator for the model."""
        logger.warning("Each operator must implement its own input iterator.")
        return []

    def get_available_num_inputs(self) -> int:
        """Return the number of inputs for the model."""
        return sum(1 for _ in self.get_input_iter())

    def get_grad_to_none(self, args):
        return None

    def plot(self):
        """
        Plot the comparison between different operator implementations.

        This default implementation uses the generic plot_benchmark_results
        utility which dynamically discovers providers from benchmark results
        and creates a bar chart comparing TFLOPS across providers.

        Operators can override this method to provide custom plotting logic
        with operator-specific title maps, x-axis formatting, etc.
        """
        if "tflops" not in self.required_metrics:
            print(
                f"Skipping plot for {self.name}: 'tflops' metric not available. "
                "Override plot() method for custom plotting."
            )
            return

        if self._tlx_l2:
            from tritonbench.utils.tlx_benchmark import plot_results

            plot_results(self)
            return
        else:
            from tritonbench.utils.plot_utils import plot_benchmark_results

            plot_benchmark_results(self.output, self.tb_args, self.name)
        timing_labels = {
            "setup_time": "Setup time (ms): compile + autotune + warmup",
            "first_call_time": "First call after setup (ms)",
        }
        for metric, label in timing_labels.items():
            if metric in self.required_metrics:
                plot_benchmark_results(
                    output=self.output,
                    tb_args=self.tb_args,
                    op_name=self.name,
                    y_metric=metric,
                    y_label=label,
                    log_y=True,
                )

    def best_config(self, fn):
        from unittest import mock

        from triton.runtime import Autotuner

        original_run = Autotuner.run
        autotuner = None

        def run_and_capture(self, *args, **kwargs):
            nonlocal autotuner
            autotuner = self
            return original_run(self, *args, **kwargs)

        def python_dispatch(self, grid):
            # Native cache hits bypass run(), which updates best_config for this input.
            return lambda *args, **kwargs: self.run(
                *args, grid=grid, warmup=False, **kwargs
            )

        with (
            mock.patch.object(Autotuner, "__getitem__", python_dispatch),
            mock.patch.object(Autotuner, "run", run_and_capture),
        ):
            fn()

        if autotuner is not None:
            return autotuner.best_config.all_kwargs()
        return "unknown"

    def all_configs(self, fn):
        from unittest import mock

        from triton.runtime import Autotuner
        from triton.runtime.jit import JITFunction

        original_run = Autotuner.run
        original_run_jit = JITFunction.run
        autotuner = None
        compiled_kernels = []

        def run_and_capture(self, *args, **kwargs):
            nonlocal autotuner
            autotuner = self
            original_run(self, *args, **kwargs)

        # There isn't really a great way to get the compiled kernels without monkeypatching
        def run_and_capture_jit(self, *args, **kwargs):
            compiled_kernel = original_run_jit(self, *args, **kwargs)
            compiled_kernels.append(compiled_kernel)
            return compiled_kernel

        with mock.patch.object(JITFunction, "run", run_and_capture_jit):
            with mock.patch.object(Autotuner, "run", run_and_capture):
                fn()

        if autotuner is not None and len(compiled_kernels):
            configs = []
            for config in autotuner.configs:
                configs.append(str(config))
            all_c = ",".join(configs)
            hashed = hashlib.sha256(all_c.encode("utf-8")).hexdigest()
            return hashed
        return None

    def kernel_hash(self, fn):
        try:
            AST = triton.compiler.ASTSource(fn=fn, signature={})
            sorted_sig = [v for k, v in sorted(AST.signature.items())]
            key = f"{AST.attrs.hash()}-{sorted_sig}"
            hashed = hashlib.sha256(key.encode("utf-8")).hexdigest()
            return hashed
        except:
            return ""

    def enable_bf16(self):
        tensor_cond = lambda x: x.dtype == torch.float32
        tensor_action = lambda x: x.to(torch.bfloat16)
        self.dtype = torch.bfloat16
        self.example_inputs = input_cast(
            tensor_cond, tensor_action, self.example_inputs
        )

    def enable_fp16(self):
        tensor_cond = lambda x: x.dtype == torch.float32
        tensor_action = lambda x: x.half()
        self.dtype = torch.float16
        self.example_inputs = input_cast(
            tensor_cond, tensor_action, self.example_inputs
        )

    # a function copied from https://fburl.com/code/hdypvhjw, which generate offsets
    # for jagged tensors with the given load_factor
    def generate_offsets(
        self,
        batch_size: int,
        max_seq_len: int,
        load_factor: float,
        offsets_dtype: torch.dtype,
    ) -> torch.Tensor:
        total_length = int(batch_size * max_seq_len * load_factor)
        avg_length = total_length // batch_size
        std = avg_length // 3  # rather arbitrary, but likely reasonable
        lengths = [random.gauss(avg_length, std) for _ in range(batch_size)]
        lengths = [int(min(max_seq_len, max(L, 0))) for L in lengths]

        if load_factor == 1.0:
            lengths = [max_seq_len] * batch_size

        diff = sum(lengths) - total_length
        idx_and_lengths = list(enumerate(lengths))
        random.shuffle(idx_and_lengths)

        for i, length in idx_and_lengths:
            if diff == 0:
                break
            elif diff > 0:
                delta = min(length, diff)
                lengths[i] -= delta
                diff -= delta
            else:
                delta = min(max_seq_len - length, -diff)
                lengths[i] += delta
                diff += delta

        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)

        return torch.tensor(
            offsets,
            dtype=offsets_dtype,
        )

    def enable_channels_last(self):
        tensor_cond = lambda x: x.dim() == 4
        tensor_action = lambda x: x.to(memory_format=torch.channels_last)
        self.example_inputs = input_cast(
            tensor_cond, tensor_action, self.example_inputs
        )

    def get_example_inputs(self):
        if self._input_iter is None:
            self._input_iter = self.get_input_iter()
        try:
            return next(self._input_iter)
        except StopIteration:
            return None

    def get_temp_path(
        self,
        fn_name: Optional[str] = None,
    ) -> Path:
        unix_user: Optional[str] = os.environ.get("USER", None)
        logging_group: Optional[str] = self.logging_group
        parts = [x for x in ["tritonbench", unix_user, logging_group] if x]
        tritonbench_dir_name = "_".join(parts)
        benchmark_name = self.benchmark_name
        fn_part = f"{fn_name}_{self._cur_input_id}" if fn_name else ""
        out_part = Path(tempfile.gettempdir()) / tritonbench_dir_name / benchmark_name
        return out_part / fn_part if fn_part else out_part

    @property
    def precision(self) -> str:
        if self.tb_args.precision == "bypass" or self.tb_args.precision == "fp8":
            return ""
        return self.tb_args.precision

    @property
    def benchmark_name(self, default: bool = False) -> str:
        if not default and self.tb_args.benchmark_name:
            return self.tb_args.benchmark_name
        parts = [x for x in [self.precision, self.name, self.mode.value] if x]
        return "_".join(parts)

    @property
    def logging_group(self) -> Optional[str]:
        return self.tb_args.logging_group

    def _clone_gradients(self, tensors, mode="") -> List[Optional[torch.Tensor]]:
        """Clone gradients from the provided tensors.

        Args:
            tensors: List/tuple of tensors (each should have `.grad` possibly populated)
            mode: Optional mode information for better error messages

        Returns:
            List of cloned gradients (or None when no gradient was produced).
        """

        assert isinstance(tensors, (list, tuple)), (
            f"{mode}: Backward function must return a list/tuple of tensors"
            if mode
            else "Backward function must return a list/tuple of tensors"
        )

        grads: List[Optional[torch.Tensor]] = []
        for idx, tensor in enumerate(tensors):
            if tensor is None:
                grads.append(None)
                continue

            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{mode}: Expected tensor in backward results at index {idx}, "
                    f"got {type(tensor)}"
                    if mode
                    else (
                        "Expected tensor in backward results but received "
                        f"{type(tensor)}"
                    )
                )

            grad = tensor.grad
            grads.append(grad.detach().clone() if grad is not None else None)

        return grads

    def _with_cutracer_hint(self, message: str) -> str:
        if self.device != "cuda":
            return message
        return (
            f"{message}\nDebug with CUTracer: if results vary for the same input, "
            "check for data races; for repeatable mismatches, trace register or memory values. "
            "See https://github.com/facebookexperimental/CUTracer/blob/main/docs/Analyses.md"
        )

    def _check_gradients(self, grads, baseline_grads, mode=""):
        """Helper to check gradients between two sets of tensors.

        Args:
            grads: List of gradient tensors (or None) from implementation
            baseline_grads: List of gradient tensors (or None) from baseline
            mode: Mode name for error messages (e.g. "BWD" or "FWD_BWD")

        Returns:
            True if gradients match, False otherwise
        """
        prefix = f"{mode}: " if mode else ""

        # Ensure we have tensors to check
        assert len(grads) > 0, (
            f"{prefix}No tensors with requires_grad=True found. "
            "Check that input tensors have requires_grad set."
        )

        # Ensure same number of grad tensors
        assert len(grads) == len(baseline_grads), (
            f"{prefix}Mismatch in number of grad tensors: {len(grads)} vs "
            f"{len(baseline_grads)}"
        )

        # Compare each tensor's gradient
        has_gradient = False
        for i, (grad, baseline_grad) in enumerate(zip(grads, baseline_grads)):
            # Check gradient existence
            if (grad is None) != (baseline_grad is None):
                print(
                    f"{prefix}Gradient existence mismatch for tensor {i}: "
                    f"impl has grad={grad is not None}, "
                    f"baseline has grad={baseline_grad is not None}"
                )
                return False

            if grad is not None:
                has_gradient = True
                torch.testing.assert_close(
                    grad,
                    baseline_grad,
                    rtol=self.tb_args.rtol,
                    atol=self.tb_args.atol,
                    msg=self._with_cutracer_hint(
                        f"{prefix}Gradient mismatch for tensor {i} with shape {grad.shape}"
                    ),
                )

        # Ensure at least one tensor has a gradient
        assert has_gradient, (
            f"{prefix}No gradients were computed. All tensors have grad=None. "
            "Check that backward was called and tensors require gradients."
        )

        return True

    def _check_determinism(self, fn: Callable, num_runs: int) -> DeterminismResult:
        """Check determinism by running the same function multiple times.

        Three possible results:
        - PASS (deterministic): Bitwise identical across all runs
        - NON_DETERMINISTIC: Not bitwise identical but within accuracy tolerance
        - FAIL: Fails accuracy tolerance check

        Args:
            fn: The function to test for determinism
            num_runs: Number of times to run the function

        Returns:
            DeterminismResult indicating the determinism status
        """
        try:
            logger.info(f"Running determinism check: {num_runs} runs")

            # Capture the first output
            first_output = fn()
            is_non_deterministic = False

            # Compare each subsequent run against the first
            for run_idx in range(1, num_runs):
                current_output = fn()

                # bitwise comparison
                if torch.equal(first_output, current_output):
                    # Bitwise identical, continue to next run
                    continue

                try:
                    torch.testing.assert_close(
                        first_output,
                        current_output,
                        rtol=self.tb_args.rtol,
                        atol=self.tb_args.atol,
                    )
                    # Within tolerance but not bitwise identical
                    is_non_deterministic = True
                    logger.warning(
                        f"Determinism check on run {run_idx + 1}/{num_runs}: "
                        f"Output differs bitwise but within accuracy tolerance"
                    )
                except AssertionError:
                    # Outside tolerance - determinism check failed
                    logger.error(
                        self._with_cutracer_hint(
                            f"Determinism check failed on run {run_idx + 1}/{num_runs}: "
                            "Output differs beyond accuracy tolerance"
                        )
                    )
                    return DeterminismResult.FAIL

            if is_non_deterministic:
                logger.warning(
                    f"Determinism check: operation is non-deterministic but within accuracy tolerance"
                )
                return DeterminismResult.NON_DETERMINISTIC
            else:
                logger.info(
                    f"Determinism check passed: all {num_runs} runs produced bitwise identical results"
                )
                return DeterminismResult.PASS

        except Exception as e:
            logger.error(f"Exception during determinism check: {e}")
            return DeterminismResult.FAIL

    def _assert_outputs_not_none(self, output: Any, baseline_output: Any) -> None:
        """A None output means the backend dropped its result, which would
        otherwise make the accuracy check trivially pass."""
        none_outputs = [
            name
            for name, out in (("impl", output), ("baseline", baseline_output))
            if out is None
        ]
        if none_outputs:
            raise ValueError(
                f"Accuracy check requires non-None outputs, but {' and '.join(none_outputs)} returned None."
            )

    def accuracy(self, fn: Callable, baseline_fn: Callable) -> bool:
        # Poison the CUDA caching allocator to detect stale memory reuse.
        # Without this, torch.empty() may return memory from a previous
        # call that contains correct results, masking correctness bugs.
        # We call fn() to get an output, fill it with NaN in-place, then
        # call fn() again. If fn() reuses the same memory block without
        # fully writing it, the NaN values will remain and fail the check.
        _probe = fn()

        def _poison(t):
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                if not (t.is_leaf and t.requires_grad):
                    t.data.fill_(float("nan"))
            return t

        tree_map(_poison, _probe)
        del _probe
        if self._tlx_l2:
            from tritonbench.utils.tlx_benchmark import check_accuracy

            return check_accuracy(self, fn, baseline_fn)
        try:
            if self.mode == Mode.FWD:
                output = fn()
                baseline_output = baseline_fn()
                self._assert_outputs_not_none(output, baseline_output)
                if self.tb_args.bitwise:
                    # Bitwise comparison: exact equality, no tolerance
                    if not torch.equal(output, baseline_output):
                        raise AssertionError(
                            self._with_cutracer_hint(
                                "Bitwise comparison failed: outputs are not exactly equal"
                            )
                        )
                else:
                    torch.testing.assert_close(
                        output,
                        baseline_output,
                        rtol=self.tb_args.rtol,
                        atol=self.tb_args.atol,
                        msg=self._with_cutracer_hint,
                    )
            elif self.mode == Mode.BWD:
                # Get tensors with gradients from both implementations
                grad_tensors = fn()
                # Clone gradients to maintain an isolated copy of the result for later comparison
                impl_grads = self._clone_gradients(grad_tensors, mode="BWD")

                baseline_grad_tensors = baseline_fn()
                baseline_grads = self._clone_gradients(
                    baseline_grad_tensors, mode="BWD"
                )
                # Use helper to check gradients
                if not self._check_gradients(impl_grads, baseline_grads, "BWD"):
                    return False
            elif self.mode == Mode.FWD_BWD:
                # FWD_BWD should return (forward_output, grad_tensors) tuple
                output = fn()

                # Unpack the results - expecting (fwd_output, grad_tensors)
                if isinstance(output, tuple) and len(output) == 2:
                    fwd_output, grad_tensors = output
                    # Clone gradients to maintain an isolated copy of the result for later comparison
                    impl_grads = self._clone_gradients(grad_tensors, mode="FWD_BWD")

                    baseline_output = baseline_fn()
                    baseline_fwd_output, baseline_grad_tensors = baseline_output
                    baseline_grads = self._clone_gradients(
                        baseline_grad_tensors, mode="FWD_BWD"
                    )

                    # Check forward outputs match
                    if self.tb_args.bitwise:
                        # Bitwise comparison: exact equality, no tolerance
                        if not torch.equal(fwd_output, baseline_fwd_output):
                            raise AssertionError(
                                self._with_cutracer_hint(
                                    "Bitwise comparison failed: forward outputs are not exactly equal"
                                )
                            )
                    else:
                        torch.testing.assert_close(
                            fwd_output,
                            baseline_fwd_output,
                            rtol=self.tb_args.rtol,
                            atol=self.tb_args.atol,
                            msg=self._with_cutracer_hint,
                        )

                    # Check backward gradients using helper
                    if not self._check_gradients(impl_grads, baseline_grads, "FWD_BWD"):
                        return False
                else:
                    # FWD_BWD mode requires specific return format
                    raise AssertionError(
                        f"FWD_BWD mode expects functions to return (forward_output, grad_tensors) tuple, "
                        f"but got {type(output)}. Operators must properly implement get_bwd_fn() for FWD_BWD mode."
                    )
            else:  # FWD_NO_GRAD
                output = fn()
                baseline_output = baseline_fn()
                self._assert_outputs_not_none(output, baseline_output)
                if self.tb_args.bitwise:
                    # Bitwise comparison: exact equality, no tolerance
                    if not torch.equal(output, baseline_output):
                        raise AssertionError(
                            self._with_cutracer_hint(
                                "Bitwise comparison failed: outputs are not exactly equal"
                            )
                        )
                else:
                    torch.testing.assert_close(
                        output,
                        baseline_output,
                        rtol=self.tb_args.rtol,
                        atol=self.tb_args.atol,
                        msg=self._with_cutracer_hint,
                    )
            return True
        except Exception as e:
            logger.warning(f"Exception during accuracy check: {e}")
            return False

    def cosine_similarity(self, fn: Callable, baseline_fn: Callable) -> float:
        """
        Compute cosine similarity between the output of fn and baseline_fn.
        Returns a value between -1 and 1, where 1 means identical direction.
        """
        try:
            output = fn()
            baseline_output = baseline_fn()

            # Flatten tensors for cosine similarity computation
            if isinstance(output, torch.Tensor) and isinstance(
                baseline_output, torch.Tensor
            ):
                output_flat = output.flatten().float()
                baseline_flat = baseline_output.flatten().float()

                # Compute cosine similarity
                dot_product = torch.dot(output_flat, baseline_flat)
                norm_output = torch.norm(output_flat)
                norm_baseline = torch.norm(baseline_flat)

                if norm_output == 0 or norm_baseline == 0:
                    return 0.0

                cos_sim = dot_product / (norm_output * norm_baseline)
                return cos_sim.item()
            else:
                logger.warning("Cosine similarity only supported for tensor outputs")
                return 0.0
        except Exception as e:
            logger.warning(f"Exception during cosine similarity computation: {e}")
            return 0.0

    def snr(self, fn: Callable, baseline_fn: Callable) -> float:
        """
        Compute Signal-to-Noise Ratio (SNR) between the output of fn and baseline_fn.
        SNR = 10 * log10(signal_power / noise_power)
        where signal is the baseline output and noise is the difference (error).
        Returns SNR in decibels (dB). Higher values indicate closer match.
        """
        try:
            output = fn()
            baseline_output = baseline_fn()

            if isinstance(output, torch.Tensor) and isinstance(
                baseline_output, torch.Tensor
            ):
                output_flat = output.flatten().float()
                baseline_flat = baseline_output.flatten().float()

                # Compute signal power (baseline) and noise power (error)
                signal_power = torch.mean(baseline_flat**2)
                noise = output_flat - baseline_flat
                noise_power = torch.mean(noise**2)

                if noise_power == 0:
                    return float("inf")
                if signal_power == 0:
                    return float("-inf")

                snr_db = 10 * torch.log10(signal_power / noise_power)
                return snr_db.item()
            else:
                logger.warning("SNR only supported for tensor outputs")
                return 0.0
        except Exception as e:
            logger.warning(f"Exception during SNR computation: {e}")
            return 0.0

    def _update_best_baseline(self):
        """Update self.baseline_metrics to the baseline with the best (min) p50 latency."""
        if not self.baseline_metrics_map:
            return
        best_name = None
        best_latency = None
        for name, metrics in self.baseline_metrics_map.items():
            if metrics and metrics.latency:
                lat = (
                    metrics.latency.p50
                    if hasattr(metrics.latency, "p50")
                    else metrics.latency
                )
                if best_latency is None or lat < best_latency:
                    best_latency = lat
                    best_name = name
        if best_name is not None:
            self.baseline_metrics = self.baseline_metrics_map[best_name]
        # baseline_fn is set to the first baseline's fn for accuracy/cosine/snr
        baseline_names = BASELINE_BENCHMARKS.get(self.name, [])
        if baseline_names and not self.baseline_fn:
            for bl in baseline_names:
                if bl in self.baseline_fns:
                    self.baseline_fn = self.baseline_fns[bl]
                    break

    def _measure_latency(self, fn, warmup, rep, repcnt):
        """Allow operators to add custom measurement logic.

        Some operators need special handling to properly measure performance. For
        example, heavy compute operators may throttle at a hardware level, and it
        it more representative to alternate with low compute ops to better represent
        model steady state.
        """
        # A/B mode reports the dispersion of the raw samples and runs hypothesis
        # tests over them, so keep every sample: IQR filtering would trim the
        # tails that analysis exists to characterize.
        ab_test_mode = getattr(self.tb_args, "side_a", None) is not None
        return do_bench_wrapper(
            fn,
            warmup,
            rep,
            repcnt,
            grad_to_none=self.get_grad_to_none(self.example_inputs),
            device=self.device,
            use_cuda_graphs=self.use_cuda_graphs,
            bypass_fail=self.tb_args.bypass_fail,
            latency_measure_mode=self.tb_args.latency_measure_mode,
            skip_cache_clearing=self.tb_args.skip_cache_clearing,
            entropy_criterion=getattr(self.tb_args, "entropy_criterion", False),
            entropy_max_angle=getattr(self.tb_args, "entropy_max_angle", 0.048),
            entropy_min_r2=getattr(self.tb_args, "entropy_min_r2", 0.36),
            entropy_window_size=getattr(self.tb_args, "entropy_window_size", 299),
            entropy_max_samples=getattr(self.tb_args, "entropy_max_samples", 10000),
            cudagraph_config=self.cudagraph_config,
            remove_outliers=True,
        )

    def _measure_latency_rotating(self, fn_name, fn, warmup, rep):
        device_module = get_device_module()
        inputs = self.example_inputs
        device_module.synchronize()
        allocated = device_module.memory_allocated()
        output = fn()
        device_module.synchronize()
        output_bytes = max(0, device_module.memory_allocated() - allocated)
        del output
        copy_bytes = max(1, _tensor_bytes(inputs) + output_bytes)
        num_copies = _num_rotating_copies(copy_bytes, get_llc_size())
        fns = [fn]
        grad_to_none = [self.get_grad_to_none(inputs)]
        shared_bwd_grad = getattr(self, "_shared_bwd_grad", None)
        try:
            while len(fns) < num_copies:
                free_bytes, _ = device_module.mem_get_info()
                if free_bytes < 2 * copy_bytes:
                    logger.warning(
                        "--rotating-buffers: device memory holds only %d of %d "
                        "copies of the input of %s",
                        len(fns),
                        num_copies,
                        fn_name,
                    )
                    break
                self.example_inputs = _clone_tensors(inputs)
                self._shared_bwd_grad = None
                copy_fn = self._get_bm_func(fn_name)
                copy_fn()
                fns.append(copy_fn)
                grad_to_none.append(self.get_grad_to_none(self.example_inputs))
        finally:
            self.example_inputs = inputs
            self._shared_bwd_grad = shared_bwd_grad
        return Latency(
            times=do_bench_rotating(
                fns,
                warmup,
                rep,
                grad_to_none=grad_to_none,
                use_cuda_graphs=self.use_cuda_graphs,
            )
        )

    def _do_bench(
        self,
        input_id: int,
        fn_name: str,
        warmup: int | None,
        rep: int | None,
        repcnt=None,
        quantiles=DEFAULT_QUANTILES,
        baseline: bool = False,
    ) -> BenchmarkOperatorMetrics:
        def _init_extra_metrics() -> Dict[str, Any]:
            extra_metrics = {}
            required_custom_metrics = set(REGISTERED_METRICS.get(self.name, [])) & set(
                self.required_metrics
            )
            for metric_name in required_custom_metrics:
                assert metric_name not in BUILTIN_METRICS, (
                    "Metric name {metric_name} is built-in and should be OVERRIDDEN_METRICS. Please report a bug."
                )
                extra_metrics[metric_name] = None
            return extra_metrics

        metrics = BenchmarkOperatorMetrics(
            hw_roofline=(
                self.hw_roofline() if "hw_roofline" in self.required_metrics else None
            ),
            extra_metrics=_init_extra_metrics(),
        )
        try:
            with TimerContext() as setup_timer:
                fn = self._get_bm_func(fn_name)
                if "setup_time" in self.required_metrics:
                    get_device_module().synchronize()
            if "setup_time" in self.required_metrics:
                metrics.setup_time = setup_timer.elapsed_ms
            if "first_call_time" in self.required_metrics:
                get_device_module().synchronize()
                with TimerContext() as first_call_timer:
                    fn()
                    get_device_module().synchronize()
                metrics.first_call_time = first_call_timer.elapsed_ms
            if baseline:
                self.baseline_fns[fn_name] = fn
                if self.baseline_fn is None:
                    self.baseline_fn = fn
            if {"latency", "tflops", "gbps", "speedup", "compile_time"} & set(
                self.required_metrics
            ):
                if self.cudagraph_config is not None:
                    self.cudagraph_config.num_inputs_per_iter = (
                        self.get_num_inputs_per_iter(self.example_inputs)
                    )
                if getattr(self.tb_args, "rotating_buffers", False):
                    metrics.latency = self._measure_latency_rotating(
                        fn_name, fn, warmup, rep
                    )
                else:
                    metrics.latency = self._measure_latency(fn, warmup, rep, repcnt)
                if metrics.latency is not None:
                    metrics.latency.scale(self.get_latency_scale(self.example_inputs))
            if {
                "gpu_peak_mem",
                "gpu_mem_footprint_compression_ratio",
                "cpu_peak_mem",
            } & set(self.required_metrics):
                metrics.cpu_peak_mem, metrics.gpu_peak_mem = self.get_peak_mem(
                    fn,
                    grad_to_none=self.get_grad_to_none(self.example_inputs),
                    required_metrics=self.required_metrics,
                    use_cuda_graphs=self.use_cuda_graphs,
                    device_type=self.device,
                )
            if (
                "mem_footprint_compression_ratio" in self.required_metrics
                and "gpu_peak_mem" in self.required_metrics
                and self.baseline_metrics
            ):
                if (
                    self.baseline_metrics.gpu_peak_mem is not None
                    and metrics.gpu_peak_mem is not None
                ):
                    metrics.mem_footprint_compression_ratio = (
                        self.baseline_metrics.gpu_peak_mem / metrics.gpu_peak_mem
                    )
                else:
                    metrics.mem_footprint_compression_ratio = None
            if {"walltime", "compile_time"} & set(self.required_metrics):
                metrics.walltime = do_bench_walltime(
                    fn,
                    warmup=warmup,
                    rep=rep,
                )
            if "speedup" in self.required_metrics:
                metrics.speedup = (
                    self.baseline_metrics.latency / metrics.latency
                    if (self.baseline_metrics and self.baseline_metrics.latency)
                    and metrics.latency
                    else None
                )
                metrics.error_msg = (
                    self.baseline_metrics.error_msg
                    if self.baseline_metrics and self.baseline_metrics.error_msg
                    else None
                )
            if not baseline and "determinism" in self.required_metrics:
                metrics.determinism = self._check_determinism(fn, num_runs=3)
            if not baseline and "accuracy" in self.required_metrics:
                metrics.accuracy = (
                    self.accuracy(fn, self.baseline_fn) if self.baseline_fn else None
                )
            if not baseline and "cosine_similarity" in self.required_metrics:
                metrics.cosine_similarity = (
                    self.cosine_similarity(fn, self.baseline_fn)
                    if self.baseline_fn
                    else None
                )
            if not baseline and "snr" in self.required_metrics:
                metrics.snr = (
                    self.snr(fn, self.baseline_fn) if self.baseline_fn else None
                )
            if "hw_roofline" in self.required_metrics:
                metrics.hw_roofline = self.hw_roofline()
            if "tflops" in self.required_metrics and metrics.latency:
                # cannot compute tflops without latency so adding latency to the check here
                metrics.tflops = self.tflops(fn_name, self.example_inputs, metrics)
            if "compile_time" in self.required_metrics:
                compile_time, compile_time_by_stage = self.compile_time(
                    input_id, fn_name, metrics
                )
                metrics.compile_time = compile_time
                if compile_time_by_stage:
                    metrics.compile_time_by_stage = compile_time_by_stage
                    self.required_metrics.add("compile_time_by_stage")
            if "compile_trace" in self.required_metrics:
                metrics.compile_trace = self.compile_time(
                    input_id, fn_name, metrics, kineto_trace=True
                )
            if not is_hip():
                # ncu metrics (ncu_rep, ncu_rep_ir, or ncu_analyzer metrics)
                ncu_metrics: List[str] = ncu_analyzer.get_ncu_metrics(
                    self.required_metrics
                )
                if (
                    ncu_metrics
                    or "ncu_rep" in self.required_metrics
                    or "ncu_rep_ir" in self.required_metrics
                ):
                    profile_ir = "ncu_rep_ir" in self.required_metrics
                    out = self.ncu_trace(
                        input_id,
                        fn_name,
                        replay=True,
                        extend_ncu_args=ncu_metrics,
                        profile_ir=profile_ir,
                    )
                # Read and update NCU metrics if any required metrics match the NCU metrics
                if ncu_metrics:
                    ncu_analyzer_results = ncu_analyzer.read_ncu_report(
                        out, self.required_metrics
                    )
                    for metric_name, metric_value in ncu_analyzer_results.items():
                        metrics.extra_metrics[metric_name] = metric_value
                    if "arithmetic_intensity" in self.required_metrics:
                        logger.warning(
                            "Arithmetic intensity only supports FP32 and FP64 for now."
                        )
                if "ncu_rep" in self.required_metrics:
                    metrics.ncu_rep = out
                if "ncu_rep_ir" in self.required_metrics:
                    metrics.ncu_rep_ir = out
                # nsys metrics
                nsys_metrics = nsys_analyzer.get_nsys_metrics(self.required_metrics)
                if "nsys_rep" in self.required_metrics or nsys_metrics:
                    nsys_rep_path = self.nsys_rep(input_id, fn_name)
                    metrics.nsys_rep = nsys_rep_path
                    if nsys_metrics:
                        nsys_analyzer_results = nsys_analyzer.read_nsys_report(
                            nsys_rep_path, nsys_metrics
                        )
                        for metric_name, metric_value in nsys_analyzer_results.items():
                            metrics.extra_metrics[metric_name] = metric_value
                if "nsys_gpu_speedup" in self.required_metrics:
                    baseline_nsys_gpu_kernel_sum = (
                        self.baseline_metrics.extra_metrics.get(
                            "nsys_gpu_kernel_sum", None
                        )
                        if self.baseline_metrics
                        else None
                    )
                    current_nsys_gpu_kernel_sum = metrics.extra_metrics.get(
                        "nsys_gpu_kernel_sum", None
                    )
                    metrics.nsys_gpu_speedup = (
                        baseline_nsys_gpu_kernel_sum / current_nsys_gpu_kernel_sum
                        if baseline_nsys_gpu_kernel_sum and current_nsys_gpu_kernel_sum
                        else None
                    )
            else:
                if "att_trace" in self.required_metrics:
                    metrics.att_trace = self.att_trace(input_id, fn_name)
            if "kineto_trace" in self.required_metrics:
                metrics.kineto_trace = self.kineto_trace(input_id, fn)
            if "walltime_kineto_trace" in self.required_metrics:
                metrics.walltime_kineto_trace = self.walltime_kineto_trace(input_id, fn)
            if "proton" in self.required_metrics:
                from tritonbench.components.proton import proton_trace

                scope_name = fn_name
                flops = self.flops() if self.has_metric("flops") else None
                num_bytes = self.bytes() if self.has_metric("bytes") else None
                proton_trace(
                    self._proton_session_id,
                    scope_name,
                    fn,
                    warmup=warmup,
                    flops=flops,
                    bytes=num_bytes,
                )
            if "best_config" in self.required_metrics:
                metrics.best_config = self.best_config(fn)
            if "all_configs" in self.required_metrics:
                metrics.all_configs = self.all_configs(fn)
            if "kernel_source_hash" in self.required_metrics:
                metrics.kernel_source_hash = self.kernel_hash(fn)
            if "_compile_time_kineto_trace_in_task" in self.required_metrics:
                assert (
                    self.required_metrics == ["_compile_time_kineto_trace_in_task"]
                    and len(self._only) == 1
                    and (self._cur_input_id is not None)
                ), (
                    "_compile_time_kineto_trace_in_task must be measured by itself. "
                    f"required_metrics: {self.required_metrics}, _only: {self._only}, _input_id: {self._cur_input_id}"
                )
                from tritonbench.components.compile_time import (
                    do_compile_kineto_trace_in_task,
                )

                kineto_trace_output_dir = self.get_temp_path(fn_name)
                kineto_trace_output_dir.mkdir(parents=True, exist_ok=True)
                metrics.extra_metrics["_compile_time_kineto_trace_in_task"] = (
                    do_compile_kineto_trace_in_task(
                        fn,
                        output_dir=str(kineto_trace_output_dir),
                        cold_start=self.tb_args.compile_cold_start,
                    )
                )
                self._compile_time_kineto_trace_in_task = metrics.extra_metrics[
                    "_compile_time_kineto_trace_in_task"
                ]
            if "_compile_time_in_task" in self.required_metrics:
                assert (
                    self.required_metrics == ["_compile_time_in_task"]
                    and len(self._only) == 1
                    and (self._cur_input_id is not None)
                ), (
                    "_compile_time_in_task must be measured by itself. "
                    f"required_metrics: {self.required_metrics}, _only: {self._only}, _input_id: {self._cur_input_id}"
                )
                from tritonbench.components.compile_time import do_compile_time_in_task

                metrics.extra_metrics["_compile_time_in_task"] = (
                    do_compile_time_in_task(
                        fn, cold_start=self.tb_args.compile_cold_start
                    )
                )
                self._latency_with_compile_in_task = metrics.extra_metrics[
                    "_compile_time_in_task"
                ]
                if is_fbcode():
                    from tritonbench.components.compile_time import (
                        fbcode_do_compile_time_in_task,
                    )

                    compile_times = fbcode_do_compile_time_in_task(fn)
                    if compile_times is not None:
                        metrics.extra_metrics["compile_times"] = compile_times
                        self.compile_time_by_stage = {
                            k: v / 1_000_000
                            for k, v in compile_times.items()
                            if k != "total"
                        }
                        self.triton_hook_latency = (
                            compile_times["total"] / 1_000_000
                        )  # converting from ms to s
            if "single_run_in_task" in self.required_metrics:
                assert (
                    self.required_metrics == ["single_run_in_task"]
                    and len(self._only) == 1
                    and (self._cur_input_id is not None)
                ), (
                    "single_run_in_task must be measured by itself. "
                    f"required_metrics: {self.required_metrics}, _only: {self._only}, _input_id: {self._cur_input_id}"
                )
                from tritonbench.components.ncu import do_bench_in_task

                do_bench_in_task(
                    fn=fn,
                    grad_to_none=self.get_grad_to_none(self.example_inputs),
                    range_name=_RANGE_NAME,
                    # test_run=True calls fn() once before the NVTX range so
                    # that @triton.autotune completes outside the profiled
                    # region. NCU then only captures the winning config.
                    test_run=True,
                )
                metrics.extra_metrics["single_run_in_task"] = "success"
            if self.tb_args.export:
                export_data(
                    x_val=self.get_x_val(self.example_inputs),
                    inputs=self.example_inputs,
                    fn_mode=self.mode.value,
                    fn=fn,
                    export_type=self.tb_args.export,
                    export_dir=self.tb_args.export_dir,
                )
            # generate customized metrics
            if self.name in REGISTERED_METRICS:
                for metric_name in REGISTERED_METRICS[self.name]:
                    if metric_name in BUILTIN_METRICS:
                        continue
                    if metric_name not in self.required_metrics:
                        continue
                    func = getattr(self, metric_name)
                    metrics.extra_metrics[metric_name] = func(
                        fn, self.example_inputs, metrics
                    )
            if self.tb_args.dump_ir:
                self.dump_ir(input_id, fn, self.tb_args.dump_ir)
        except torch.OutOfMemoryError:
            metrics.error_msg = f"{self.device.upper()} OOM"
        except TritonOutOfResources as e:
            metrics.error_msg = f"Triton OOR: {e}"
        except (NotImplementedError, TLXUnsupportedBackward, TLXUnsupportedOp) as e:
            metrics.error_msg = str(e)
        except CudaGraphError:
            metrics.error_msg = "CudaGraph error"
        except Exception as e:
            if not self.tb_args.keep_going:
                raise
            metrics.error_msg = str(e)

        if self.benchmark_post_hook:
            self.benchmark_post_hook(fn_name, metrics)

        return metrics

    def do_bench_cudagraph_mem(
        self, fn, n_repeat=2, grad_to_none=None, device_type="cuda"
    ):
        device_module = get_device_module(device_type)
        graph_cls = get_graph_cls(device_type)
        with device_module.stream(device_module.Stream()):
            # warmup
            fn()
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.detach_()
                    x.requires_grad_(True)
                    x.grad = None
            g = graph_cls()
            with device_module.graph(g):
                fn()
            device_module.synchronize()
            g.replay()
            device_module.synchronize()
            g = graph_cls()
            with device_module.graph(g):
                for _ in range(n_repeat):
                    if grad_to_none is not None:
                        for x in grad_to_none:
                            x.grad = None
                    fn()
            device_module.synchronize()

    def do_bench_mem(self, fn, n_repeat=2, grad_to_none=None, device_type="cuda"):
        if device_type == "tpu":
            # torch's TpuInterface.synchronize() is an unimplemented stub, so the
            # generic get_interface_for_device path fails on TPU; sync via the
            # accelerator API instead. See google-pytorch/torch_tpu#2130.
            sync = torch.accelerator.synchronize
        else:
            di = torch._dynamo.device_interface.get_interface_for_device(device_type)
            sync = di.synchronize
        # warmup
        fn()
        sync()
        # benchmark
        for _ in range(n_repeat):
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None
            fn()
        sync()

    def get_peak_mem(
        self,
        fn: Callable,
        grad_to_none: Optional[List[torch.Tensor]] = None,
        required_metrics: Optional[List[str]] = None,
        use_cuda_graphs: bool = False,
        device_type: str = "cuda",
    ) -> Tuple[Optional[float], Optional[float]]:
        """Measures peak CPU and GPU memory usage during function execution.

        Args:
            fn (Callable): The function to measure memory usage for.
            grad_to_none (Optional[List[torch.Tensor]], optional): List of tensors whose gradients
                should be set to None between iterations. Defaults to None.
            required_metrics (Optional[List[str]], optional): List of metrics to measure.
                Supported values: ["gpu_peak_mem", "mem_footprint_compression_ratio", "cpu_peak_mem"].
                Defaults to None.
            use_cuda_graphs (bool, optional): Whether to use CUDA graphs for measurement.
                Defaults to False.
            device_type (str, optional): Device to measure memory for (any accelerator
                torch exposes a memory-stats API for, or "cpu"). Defaults to "cuda".

        Returns:
            Tuple[Optional[float], Optional[float]]: A tuple containing:
                - Peak CPU memory usage in GB (None if not requested)
                - Peak GPU memory usage in GB (None if not requested or not on an accelerator)
        """
        gpu_peak_mem = None
        cpu_peak_mem = None
        # Any accelerator with a caching allocator exposes these; gating on
        # device_type == "cuda" silently reported no gpu_peak_mem on XPU/MTIA.
        # Resolve torch.<device_type> directly rather than via get_device_module,
        # whose torch.cuda fallback would point a "tpu" run at CUDA's stats.
        device_module = getattr(torch, device_type, None)
        has_mem_stats = hasattr(device_module, "max_memory_allocated")
        if has_mem_stats:
            device_module.reset_peak_memory_stats()
            device_module.empty_cache()
        if use_cuda_graphs:
            self.do_bench_cudagraph_mem(
                fn, n_repeat=2, grad_to_none=grad_to_none, device_type=device_type
            )
        else:
            self.do_bench_mem(
                fn, n_repeat=2, grad_to_none=grad_to_none, device_type=device_type
            )
        if has_mem_stats and (
            {"gpu_peak_mem", "mem_footprint_compression_ratio"} & set(required_metrics)
        ):
            gpu_peak_mem = device_module.max_memory_allocated() / 10**9
        if "cpu_peak_mem" in required_metrics:
            total = psutil.virtual_memory().total
            percentage = psutil.Process(os.getpid()).memory_percent()
            cpu_peak_mem = percentage * total / 10**9
        return cpu_peak_mem, gpu_peak_mem

    def _get_op_task_args(
        self, input_id: str, fn_name: str, in_task_metric_name: str
    ) -> List[str]:
        """
        Get arguments for running single operator backend and input in a subprocess.
        """
        op_task_args = [] if is_fbcode() else [sys.executable]
        op_task_args.extend(copy.deepcopy(sys.argv))
        op_task_args = remove_cmd_parameter(op_task_args, "--op")
        op_task_args = add_cmd_parameter(op_task_args, "--op", self.name)
        for override_option in ["--only", "--input-id", "--num-inputs", "--metrics"]:
            op_task_args = remove_cmd_parameter(op_task_args, override_option)
        op_task_args.extend(
            [
                "--only",
                fn_name,
                "--num-inputs",
                str(1),
                "--input-id",
                str(input_id),
                "--metrics",
                in_task_metric_name,
            ]
        )
        return op_task_args

    def nsys_rep(self, input_id: int, fn_name: str) -> str:
        op_task_args = self._get_op_task_args(input_id, fn_name, "single_run_in_task")
        nsys_output_dir = self.get_temp_path(fn_name)
        nsys_output_dir.mkdir(parents=True, exist_ok=True)
        ext = ".nsys-rep"
        nsys_bin = os.environ.get("NSYS_BIN", "nsys")
        nsys_output_file = nsys_output_dir.joinpath(f"nsys_rep{ext}").resolve()
        nsys_trace_cmd = [
            nsys_bin,
            "profile",
            "-t",
            "nvtx,osrt,cuda,cudnn,cublas",
            "-w",
            "true",
            "-f",
            "true",
            "-o",
            str(nsys_output_file),
        ]
        nsys_trace_cmd.extend(op_task_args)
        try:
            subprocess.check_call(nsys_trace_cmd)
        except subprocess.CalledProcessError:
            # FIXME: calling nsys on Tritonbench will throw SIGTERM with error code 143
            pass
        return str(nsys_output_file.resolve())

    def ncu_trace(
        self,
        input_id: int,
        fn_name: str,
        replay: bool = False,
        profile_ir=False,
        extend_ncu_args: List[str] = None,
    ) -> str:
        extend_ncu_args = (
            ["--metrics", ",".join(extend_ncu_args)]
            if extend_ncu_args
            else [
                "--set",
                "full",
            ]
        )
        op_task_args = self._get_op_task_args(input_id, fn_name, "single_run_in_task")
        # Disable DCGM
        disable_dyno_dcgm = [
            "sudo",
            "dyno",
            "dcgm_profiling",
            "--mute=true",
            "--duration=100000_s",
        ]
        disable_dcgm_service = [
            "sudo",
            "systemctl",
            "stop",
            "nvidia-dcgm",
        ]

        def service_exists(service_name):
            try:
                result = subprocess.run(
                    ["systemctl", "status", service_name],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=True,
                )
                return result.returncode == 0
            except subprocess.CalledProcessError:
                return False

        if shutil.which("dyno") or service_exists("nvidia-dcgm"):
            dyno_result = subprocess.run(disable_dyno_dcgm).returncode
            systemctl_result = subprocess.run(disable_dcgm_service).returncode
            if dyno_result != 0 and systemctl_result != 0:
                logger.warn(
                    "DCGM may not have been successfully disabled. Proceeding to collect NCU trace anyway..."
                )
        ncu_output_dir = self.get_temp_path(fn_name)
        ncu_output_dir.mkdir(parents=True, exist_ok=True)
        ext = ".csv" if not replay else ".ncu-rep"
        ncu_output_file = ncu_output_dir.joinpath(
            f"ncu_rep{'_ir' if profile_ir else ''}{ext}"
        ).resolve()
        ncu_args = [
            "ncu",
            "--nvtx",
            "--nvtx-include",
            # it is for range_start and range_end. no ending /.
            f"{_RANGE_NAME}",
            "--pm-sampling-max-passes",
            "4",
            "--warp-sampling-max-passes",
            "4",
            "--target-processes",
            "all",
            "--import-source",
            "yes",
        ]
        ncu_kernel_name = getattr(self.tb_args, "ncu_kernel_name", None)
        if ncu_kernel_name:
            ncu_args.extend(["-k", ncu_kernel_name])
        ncu_args.extend(extend_ncu_args)
        if replay:
            ncu_args.extend(
                [
                    "-f",
                    "-o",
                    str(ncu_output_file.resolve()),
                ]
            )
        else:
            ncu_args.extend(
                [
                    "--csv",
                    "-f",
                    "--log-file",
                    str(ncu_output_file.resolve()),
                ]
            )
        ncu_args.extend(op_task_args)
        logger.info("Running NCU: %s", shlex.join(ncu_args))
        # Sometimes, `ncu --target-processes all` will fail with the message "Failed to connect to process". Setting
        # CUDA_INJECTION64_PATH=none seems to fix this issue.
        env = {**os.environ, "CUDA_INJECTION64_PATH": "none"}
        if profile_ir:
            env["USE_TTGIR_LOC"] = "1"
        subprocess.check_call(ncu_args, env=env)
        return str(ncu_output_file.resolve())

    def att_trace(self, input_id: int, fn_name: str) -> str:
        op_task_args = self._get_op_task_args(input_id, fn_name, "single_run_in_task")
        att_output_dir = self.get_temp_path(fn_name)
        att_trace_dir = launch_att(att_output_dir, op_task_args)
        return att_trace_dir

    def kineto_trace(
        self, input_id: int, fn: Callable, output_dir: Optional[str] = None
    ) -> str:
        from tritonbench.components.kineto import do_bench_kineto

        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        return do_bench_kineto(
            fn=fn,
            warmup=self.tb_args.warmup,
            rep=self.tb_args.rep,
            grad_to_none=self.get_grad_to_none(self.example_inputs),
            output_dir=output_dir,
            use_cuda_graphs=self.use_cuda_graphs,
            skip_cache_clearing=self.tb_args.skip_cache_clearing,
        )

    def walltime_kineto_trace(self, input_id: int, fn: Callable) -> str:
        from tritonbench.components.kineto import do_bench_kineto_walltime

        kineto_output_dir = self.get_temp_path(fn._name)
        kineto_output_dir.mkdir(parents=True, exist_ok=True)
        return do_bench_kineto_walltime(
            fn=fn,
            repcnt=self.tb_args.repcnt,
            output_dir=kineto_output_dir,
        )

    def compile_time(
        self,
        input_id: int,
        fn_name: str,
        metrics: BenchmarkOperatorMetrics,
        kineto_trace: bool = False,
    ) -> Union[float, str]:
        # We need to spawn a subprocess when user wants to measure the compile time
        # of multiple sample inputs and backends.
        from tritonbench.operators.op_task import OpTask

        op_task_args = copy.deepcopy(self._raw_extra_args)
        for override_option in ["--only", "--input-id", "--num-inputs", "--metrics"]:
            op_task_args = remove_cmd_parameter(op_task_args, override_option)
        op_task_args.extend(
            [
                "--op",
                self.name,
                "--only",
                fn_name,
                "--num-inputs",
                str(1),
                "--input-id",
                str(input_id),
                "--mode",
                self.tb_args.mode,
                "--precision",
                self.tb_args.precision,
                "--metrics",
                (
                    "_compile_time_in_task"
                    if not kineto_trace
                    else "_compile_time_kineto_trace_in_task"
                ),
            ]
        )
        if self.tb_args.compile_cold_start:
            op_task_args.append("--compile-cold-start")
        # Set this env variable if you get a Permission denied issue
        # with local testing.
        output_dir = os.environ.get(
            "TRITONBENCH_COMPILE_TIME_OUTPUT_DIR", "/tmp/tritonbench"
        )
        op_task = OpTask(
            name=self.name,
            save_output_dir=Path(output_dir),
            extra_env={
                "TRITON_ALWAYS_COMPILE": "1",
                "HELION_SKIP_CACHE": "1",
                "TRITON_LOCAL_BUILD": "1",
            },
        )
        op_task.make_operator_instance(args=op_task_args)
        op_task.run()
        if kineto_trace:
            kineto_trace_loc = op_task.get_attribute(
                "_compile_time_kineto_trace_in_task"
            )
            if is_fbcode():
                from tritonbench.components.kineto.fb.run_utils import (
                    manifold_upload_file,
                )

                return manifold_upload_file(kineto_trace_loc, perfdoctor=True)
            return kineto_trace_loc
        if op_task.get_attribute("triton_hook_latency") is not None:
            compiled_time = op_task.get_attribute("triton_hook_latency")
            compile_time_by_stage = op_task.get_attribute("compile_time_by_stage")
            return compiled_time, compile_time_by_stage
        latency_with_compile = op_task.get_attribute("_latency_with_compile_in_task")
        del op_task
        latency_without_compile = metrics.walltime
        if latency_with_compile is None or latency_without_compile is None:
            # The compile-time subprocess measured nothing; leave compile time
            # empty instead of failing the backend's other metrics.
            logger.warning(
                "No compile time for %s on input %s: the compile-time run "
                "measured nothing.",
                fn_name,
                input_id,
            )
            return None, None
        return latency_with_compile - latency_without_compile, None

    def hw_roofline(self) -> Optional[float]:
        """Hardware roofline in tflops."""
        if self.device == "tpu":
            # No TPU entries in HW_ROOFLINE_SPECS yet (and torch.cuda device
            # lookup would fail); report no roofline rather than crash.
            return None
        from tritonbench.utils.gpu_utils import HW_ROOFLINE_SPECS

        rooflines = HW_ROOFLINE_SPECS[self.is_compute_bound]

        def _get_mtia_device_name():
            from tritonbench.utils.fb.mtia_utils import get_mtia_device_name

            return get_mtia_device_name()

        device_name = (
            "AMD MI300X"
            if torch.version.hip
            else _get_mtia_device_name()
            if is_mtia()
            else get_device_name(self.device)
        )
        assert device_name in rooflines, (
            f"{device_name} is not supported in HW roofline specs."
        )
        rooflines = rooflines[device_name]
        if self.is_compute_bound:
            assert self.tb_args.precision in rooflines, (
                f"{self.tb_args.precision} is not supported by {device_name}."
            )
            return rooflines[self.tb_args.precision]
        return rooflines

    def tflops(
        self, fn_name: str, example_inputs: Any, metrics: BenchmarkOperatorMetrics
    ) -> float:
        if self.has_metric("flops"):
            flops = self.flops(fn_name, example_inputs, metrics)
            return flops / metrics.latency / 1e12 * 1e3

        def _get_flops(self, func: Callable) -> float:
            """By default, use the torch.__dispatch__ based flops counter."""
            from torch.utils.flop_counter import FlopCounterMode

            flop_counter = FlopCounterMode()

            def work_func():
                if self.device in ("cuda", "xpu"):
                    device_module = get_device_module(self.device)
                    device_module.synchronize()
                    func()
                    device_module.synchronize()
                else:
                    func()

            with flop_counter:
                work_func()
            total_flops = flop_counter.get_total_flops()
            return total_flops

        fn = self._get_bm_func(fn_name)
        if fn not in self._op_flops:
            self._op_flops[fn] = _get_flops(self, fn)
        op_flops = self._op_flops[fn]
        return op_flops / metrics.latency / 1e12 * 1e3

    def dump_ir(self, input_id, fn, output_dir):
        from unittest import mock

        from triton.runtime.jit import JITFunction

        original_run = JITFunction.run
        compiled_kernels = []

        # There isn't really a great way to get the compiled kernels without monkeypatching
        def run_and_capture(self, *args, **kwargs):
            compiled_kernel = original_run(self, *args, **kwargs)
            compiled_kernels.append(compiled_kernel)
            return compiled_kernel

        with mock.patch.object(JITFunction, "run", run_and_capture):
            fn()

        if len(compiled_kernels) > 0:
            ir_dir = Path(output_dir) / self.benchmark_name / fn._name
            ir_dir.mkdir(parents=True, exist_ok=True)
            logger.info(
                "Writing %s Triton IRs to %s",
                str(len(compiled_kernels)),
                ir_dir,
            )
        else:
            logger.info("No Triton IRs found")

        for kid, kernel in enumerate(compiled_kernels):
            for ir in ["ttir", "ttgir", "llir", "ptx", "amdgcn"]:
                if ir in kernel.asm:
                    with open(
                        ir_dir / f"{kernel.name}_k{kid}_input_x{input_id}.{ir}",
                        "w",
                    ) as f:
                        f.write(kernel.asm[ir])
            if "cubin" in kernel.asm:
                from triton.tools.disasm import get_sass

                sass = get_sass(kernel.asm["cubin"])
                with open(ir_dir / f"{kernel.name}_k{kid}_x{input_id}.sass", "w") as f:
                    f.write(sass)

    @classmethod
    def has_metric(cls, metric_name: str) -> bool:
        if metric_name == "tflops":
            return bool(getattr(cls, "flops", None))
        return bool(getattr(cls, metric_name, None))

    @classmethod
    def has_bwd(cls) -> bool:
        return not cls.FWD_ONLY

    @classmethod
    def has_baseline(cls) -> Optional[List[str]]:
        operator_name = cls.name
        return BASELINE_BENCHMARKS.get(operator_name, None)

    @classmethod
    def get_num_inputs_per_iter(cls, example_inputs):
        return 1

    @classmethod
    def get_latency_scale(cls, example_inputs):
        return 1
