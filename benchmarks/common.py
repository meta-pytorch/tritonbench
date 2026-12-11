import json
import logging
import os
import re
import shlex
import sys
import tempfile
import time
from datetime import datetime
from functools import partial
from os.path import abspath, exists
from pathlib import Path
from typing import Callable, List

import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_tritonbench_cwd():
    original_dir = abspath(os.getcwd())

    for tritonbench_dir in (
        ".",
        "../../../tritonbench",
    ):
        if exists(tritonbench_dir):
            break

    if exists(tritonbench_dir):
        tritonbench_dir = abspath(tritonbench_dir)
        os.chdir(tritonbench_dir)
        sys.path.append(tritonbench_dir)
    return original_dir


setup_tritonbench_cwd()


from tritonbench.utils.env_utils import is_fbcode
from tritonbench.utils.path_utils import REPO_PATH

BENCHMARKS_OUTPUT_DIR = REPO_PATH.joinpath(".benchmarks")

# When a benchmark driver is itself launched by torchrun (e.g. on MAST), its
# torchelastic env vars would otherwise be inherited by every benchmark
# subprocess it spawns. Tritonbench's set_torchrun_env() keys off
# TORCHELASTIC_RUN_ID + LOCAL_RANK: it would init a NCCL process group (which
# these single-GPU drivers have no use for, and which fails outright when no
# NCCL net plugin is available) and reset CUDA_VISIBLE_DEVICES to LOCAL_RANK,
# overriding whichever GPU the driver picked for the subprocess.
TORCHRUN_ENV_VARS = (
    "LOCAL_RANK",
    "RANK",
    "GROUP_RANK",
    "ROLE_RANK",
    "LOCAL_WORLD_SIZE",
    "WORLD_SIZE",
    "GROUP_WORLD_SIZE",
    "ROLE_WORLD_SIZE",
    "ROLE_NAME",
    "MASTER_ADDR",
    "MASTER_PORT",
)


def strip_torchrun_env(env):
    """Drop the torchelastic/torchrun variables from `env`, in place."""
    for key in list(env):
        if key in TORCHRUN_ENV_VARS or key.startswith("TORCHELASTIC_"):
            del env[key]
    return env


# tritonbench_<op>_<mode>[x_<input>-<backend>]_<metric>
RESULT_KEY = re.compile(
    r"^tritonbench_(?P<op>.+?)_(?P<mode>fwd_bwd|fwd_no_grad|fwd|bwd)"
    r"\[x_(?P<input>.*)-(?P<backend>[^\]-]+)\]_(?P<metric>\w+)$"
)
# Metrics a failing backend's error message takes the place of.
PERF_METRICS = ("latency", "tflops", "gbps", "speedup", "accuracy")
# A line that names an exception, e.g. "RuntimeError: ..." or
# "torch._dynamo.exc.InternalTorchDynamoError: ...".
EXCEPTION_LINE = re.compile(r"^[\w.]*(Error|Exception): ")
# Messages that mean the backend does not support the input, not that it broke.
UNSUPPORTED = re.compile(
    r"returns None|not supported|does not support|only supports|not implemented",
    re.IGNORECASE,
)


def entry_modes(args: str) -> list[str]:
    """The modes an entry's `--mode a,b` names; run_config runs each on its own
    and writes <entry>_<mode>.json for each."""
    tokens = shlex.split(args or "")
    for i, token in enumerate(tokens):
        if token == "--mode" and i + 1 < len(tokens):
            return [mode for mode in tokens[i + 1].split(",") if mode]
        if token.startswith("--mode="):
            return [mode for mode in token.split("=", 1)[1].split(",") if mode]
    return []


def merge_mode_results(output_file, modes) -> dict:
    """The per-mode result files of an entry run with `--mode a,b`, merged.

    A mode whose file is missing, empty or unreadable (it timed out or
    crashed) gets a failing pass key, so it fails the entry. Empty when no
    mode left a result.
    """
    merged = {}
    missing = []
    path = Path(output_file)
    for mode in modes:
        mode_file = path.with_name(f"{path.stem}_{mode}{path.suffix}")
        try:
            with open(mode_file, "r") as f:
                merged.update(json.load(f))
        except (OSError, ValueError):
            missing.append(mode)
    if merged:
        for mode in missing:
            merged[f"tritonbench_{path.stem}_{mode}-pass"] = 0
    return merged


def _error_line(message: str) -> str:
    """The last line of an error message that names an exception, else its last
    line: a torch.compile error ends with a hint on how to get more logs."""
    lines = message.strip().splitlines()
    return next(
        (line for line in reversed(lines) if EXCEPTION_LINE.match(line)), lines[-1]
    )


def _is_number(value) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def backend_failures(output_files) -> list[dict]:
    """Per op, backend and mode, the inputs whose result is an error message.

    With --keep-going a failing backend's error takes the place of its
    metrics in the result file. Each entry gives the inputs that failed, the
    inputs the backend ran, the first error, and whether the error says the
    backend does not support the input rather than that it broke.
    """
    runs = {}
    for output_file in output_files:
        try:
            with open(output_file, "r") as f:
                results = json.load(f)
        except (OSError, ValueError):
            continue
        for key, value in results.items():
            m = RESULT_KEY.match(key)
            if not m or m["input"] in ("average", "hashes"):
                continue
            run = runs.setdefault((m["op"], m["backend"], m["mode"]), ({}, set()))
            run[1].add(m["input"])
            if (
                m["metric"] in PERF_METRICS
                and isinstance(value, str)
                and not _is_number(value)
                and value.strip().lower() not in ("", "none", "nan", "unknown")
            ):
                run[0].setdefault(m["input"], _error_line(value))
    failures = []
    for (op, backend, mode), (errors, inputs) in sorted(runs.items()):
        if errors:
            error = next(iter(errors.values()))
            failures.append(
                {
                    "op": op,
                    "backend": backend,
                    "mode": mode,
                    "failed": len(errors),
                    "inputs": len(inputs),
                    "error": error,
                    "unsupported": bool(UNSUPPORTED.search(error)),
                }
            )
    return failures


def post_run_callback(
    logger,
    benchmark_group_name,
    benchmark,
    output_file,
    output_files,
    disabled,
    modes=(),
):
    if disabled:
        return
    if len(modes) > 1 and (
        not os.path.exists(output_file) or os.path.getsize(output_file) == 0
    ):
        merged = merge_mode_results(output_file, modes)
        if merged:
            with open(output_file, "w") as f:
                json.dump(merged, f, indent=4)
    if not os.path.exists(output_file) or os.path.getsize(output_file) == 0:
        logger.warning(f"[{benchmark_group_name}] Failed to run benchmark {benchmark}.")
        with open(output_file, "w") as f:
            json.dump({f"tritonbench_{benchmark}-pass": 0}, f)
    else:
        with open(output_file, "r") as f:
            obj = json.load(f)
        reported_pass_keys = [
            key
            for key in obj
            if key.startswith("tritonbench_")
            and key.endswith("-pass")
            and "[" not in key
        ]
        pass_value = (
            min(obj.pop(key) for key in reported_pass_keys) if reported_pass_keys else 1
        )
        obj[f"tritonbench_{benchmark}-pass"] = pass_value
        with open(output_file, "w") as f:
            json.dump(obj, f, indent=4)
    output_files.append(output_file)


def run_benchmark_config_ci(
    benchmark_group_name: str,
    benchmark_config_file: str,
    extra_args: List[str] | None = None,
    transform_func: Callable | None = None,
    output_dir: str | None = None,
    op: str | None = None,
    ci: bool = False,
    log_scuba: bool = False,
    logging_group: str | None = None,
    entry_filter: Callable[[str], bool] | None = None,
) -> str | Path:
    """Run a benchmark config, returning the output dir holding the result jsons.

    `entry_filter`, if given, is asked for each entry right before it would run;
    an entry it rejects is skipped and left out of the job summary.
    """
    from tritonbench.utils.run_utils import run_config, SPECIAL_CONFIG_FIELDS
    from tritonbench.utils.scuba_utils import decorate_benchmark_data, log_benchmark

    benchmark_start_time = time.time()
    output_files = []
    filtered_out = set()

    def selected(benchmark: str, op_name: str) -> bool:
        if op is not None and op_name != op:
            return False
        if entry_filter is not None and not entry_filter(benchmark):
            filtered_out.add(benchmark)
            return False
        return True

    run_timestamp, output_dir = setup_output_dir(
        benchmark_group_name, ci=ci, output_dir=output_dir
    )
    if transform_func is None:
        transform_func = lambda x: x
    with open(benchmark_config_file, "r") as f:
        benchmark_config_obj = yaml.safe_load(f)
    per_benchmark_map = {}
    for benchmark in benchmark_config_obj:
        if benchmark in SPECIAL_CONFIG_FIELDS:
            continue
        per_benchmark_extra_args = [] if extra_args is None else extra_args.copy()
        output_file = output_dir.joinpath(f"{benchmark}.json")
        per_benchmark_extra_args.extend(["--output-json", str(output_file.absolute())])
        per_benchmark_map[benchmark] = {
            "extra_args": per_benchmark_extra_args,
            "enable_condition": partial(selected, benchmark),
            "callback": partial(
                post_run_callback,
                logger,
                benchmark_group_name,
                benchmark,
                output_file,
                output_files,
                modes=entry_modes(
                    (benchmark_config_obj[benchmark] or {}).get("args", "")
                ),
            ),
        }
    # Run the config file w/per-benchmark extra args and callback
    maybe_scuba_args = ["--log-scuba"] if log_scuba and is_fbcode() else []
    maybe_logging_group = ["--logging-group", logging_group] if logging_group else []
    run_config(
        config_file=benchmark_config_file,
        args=["--worker-mode"] + maybe_scuba_args + maybe_logging_group,
        per_config_entry=per_benchmark_map,
        benchmark_group_name=benchmark_group_name,
    )
    # Reduce all operator CSV outputs to a single output json
    benchmark_data = [transform_func(json.load(open(f, "r"))) for f in output_files]
    aggregated_obj = decorate_benchmark_data(
        benchmark_group_name, run_timestamp, ci, benchmark_data
    )
    result_json_file = os.path.join(output_dir, "result.json")
    with open(result_json_file, "w") as fp:
        json.dump(aggregated_obj, fp, indent=4)
    logger.info(
        f"[{benchmark_group_name}] logging result json file to {result_json_file}."
    )
    # when in oss, log to scuba at the end of the run
    if log_scuba and not is_fbcode():
        log_benchmark(aggregated_obj)
        logger.info(f"[{benchmark_group_name}] logging results to scuba table.")

    if is_fbcode():
        from tritonbench.utils.fb.utils import log_job_summary_to_scuba

        metrics = aggregated_obj.get("metrics", {})
        failed_benchmarks = []
        num_success = 0
        summarized = [b for b in per_benchmark_map if b not in filtered_out]
        for benchmark in summarized:
            pass_key = f"tritonbench_{benchmark}-pass"
            if metrics.get(pass_key) == 1:
                num_success += 1
            else:
                failed_benchmarks.append(benchmark)
        num_total = len(summarized)
        num_failed = len(failed_benchmarks)
        pass_rate = num_success / num_total if num_total > 0 else 0.0
        log_job_summary_to_scuba(
            benchmark_group_name,
            benchmark_start_time,
            num_success=num_success,
            num_failed=num_failed,
            num_total=num_total,
            pass_rate=pass_rate,
            failed_benchmarks=failed_benchmarks,
            backend_failures=backend_failures(output_files),
        )

    return output_dir


def setup_output_dir(bm_name: str, ci: bool = False, output_dir: str | None = None):
    current_timestamp = datetime.fromtimestamp(time.time()).strftime("%Y%m%d%H%M%S")
    if output_dir:
        return current_timestamp, output_dir
    if is_fbcode():
        base_dir = Path(tempfile.mkdtemp(prefix="tritonbench_benchmarks_"))
    else:
        base_dir = BENCHMARKS_OUTPUT_DIR
    output_dir = base_dir.joinpath(bm_name, f"run-{current_timestamp}")
    Path.mkdir(output_dir, parents=True, exist_ok=True)
    # set writable permission for all users (used by the ci env)
    if ci:
        output_dir.chmod(0o777)
    return current_timestamp, output_dir.absolute()
