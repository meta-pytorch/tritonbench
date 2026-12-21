import argparse

import torch
from tritonbench.utils.constants import (
    DEFAULT_ENTROPY_CRITERION,
    DEFAULT_ENTROPY_MAX_ANGLE,
    DEFAULT_ENTROPY_MAX_SAMPLES,
    DEFAULT_ENTROPY_MIN_R2,
    DEFAULT_ENTROPY_WINDOW_SIZE,
)
from tritonbench.utils.env_utils import AVAILABLE_PRECISIONS, is_fbcode
from tritonbench.utils.gpu_utils import get_gpu_device_name


def get_parser(args=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--op",
        type=str,
        required=False,
        help="Operators to benchmark. Split with comma if multiple.",
    )
    parser.add_argument(
        "--op-collection",
        default="default",
        type=str,
        help="Operator collections to benchmark. Split with comma."
        " It is conflict with --op. Choices: [default, liger, all]",
    )
    parser.add_argument(
        "--mode",
        default="fwd",
        help="Test mode. Comma-separated list of: fwd, bwd, fwd_bwd, fwd_no_grad. "
        "E.g., --mode fwd,bwd to run multiple modes sequentially.",
    )
    parser.add_argument("--bwd", action="store_true", help="Run backward pass.")
    parser.add_argument(
        "--fwd-bwd",
        action="store_true",
        help="Run both forward and backward pass.",
    )
    parser.add_argument(
        "--fwd-no-grad", action="store_true", help="Run forward pass without grad."
    )
    parser.add_argument(
        "--precision",
        "--dtype",
        choices=AVAILABLE_PRECISIONS,
        default="bypass",
        help="Specify operator input dtype/precision. Default to `bypass` - using DEFAULT_PRECISION defined in the operator.",
    )
    parser.add_argument(
        "--device",
        "-d",
        default="cuda",
        choices=["cuda", "cpu", "mtia", "tpu", "xpu"],
        help="Device to benchmark.",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default=None,
        help="GPU device IDs to benchmark on, in CUDA_VISIBLE_DEVICES format "
        "(e.g., '0-2,5' means GPUs 0,1,2,5). "
        "When specified with --shard-by-inputs, inputs are distributed across devices in parallel.",
    )
    parser.add_argument(
        "--shard-by-inputs",
        action="store_true",
        default=False,
        help="Shard benchmark inputs evenly across the devices specified by --devices. "
        "Each device runs a disjoint subset of inputs in parallel using --input-id and --num-inputs.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Warmup time in ms for each benchmark run. Default: auto by estimated kernel latency.",
    )
    parser.add_argument(
        "--rep",
        type=int,
        default=None,
        help="Target measurement time in ms for each benchmark run. Default: auto by estimated kernel latency.",
    )
    parser.add_argument(
        "--autotune-warmup",
        type=int,
        default=None,
        help="Warmup time in ms for Triton autotuning (sets TRITON_AUTOTUNE_WARMUP_MS). Default: Triton's default (25ms).",
    )
    parser.add_argument(
        "--autotune-rep",
        type=int,
        default=None,
        help="Rep time in ms for Triton autotuning (sets TRITON_AUTOTUNE_REP_MS). Default: Triton's default (100ms).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="The amount of time (in seconds) to sleep between benchmark runs.",
    )
    parser.add_argument(
        "--entropy-criterion",
        action="store_true",
        default=DEFAULT_ENTROPY_CRITERION,
        help="Use entropy-based adaptive stopping criterion instead of fixed iterations.",
    )
    parser.add_argument(
        "--entropy-max-angle",
        type=float,
        default=DEFAULT_ENTROPY_MAX_ANGLE,
        help="Maximum entropy slope angle (degrees) for convergence (default: 0.048).",
    )
    parser.add_argument(
        "--entropy-min-r2",
        type=float,
        default=DEFAULT_ENTROPY_MIN_R2,
        help="Minimum R² for entropy linear regression fit (default: 0.36).",
    )
    parser.add_argument(
        "--entropy-window-size",
        type=int,
        default=DEFAULT_ENTROPY_WINDOW_SIZE,
        help="Size of rolling window for entropy tracking (default: 299).",
    )
    parser.add_argument(
        "--entropy-max-samples",
        type=int,
        default=DEFAULT_ENTROPY_MAX_SAMPLES,
        help="Maximum samples before stopping even if not converged (default: 10000).",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Print result as csv.",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None, help="Output result csv to the dir."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output result csv to file.",
    )
    parser.add_argument(
        "--output-json", type=str, default=None, help="Output result json to file."
    )
    parser.add_argument(
        "--skip-print",
        action="store_true",
        help="Skip printing result.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Plot the result.",
    )
    parser.add_argument(
        "--ci",
        action="store_true",
        help="Run in the CI mode.",
    )
    parser.add_argument(
        "--worker-mode",
        action="store_true",
        help="Indicates that the benchmark is running in the worker mode.",
    )
    parser.add_argument(
        "--metrics",
        default=None,
        help="Metrics to collect, split with comma. E.g., --metrics latency,tflops,speedup.",
    )
    parser.add_argument(
        "--list-metrics",
        action="store_true",
        help="List all available metrics. Can be used with --op or --op-collection to show operator-specific metrics.",
    )
    parser.add_argument(
        "--list-backends",
        action="store_true",
        help="List all registerd backends per operator.",
    )
    parser.add_argument(
        "--metrics-gpu-backend",
        choices=["torch", "nvml"],
        default="torch",
        help=(
            "Specify the backend [torch, nvml] to collect metrics. In all modes, the latency "
            "(execution time) is always collected using `time.time_ns()`. The CPU peak memory "
            "usage is collected by `psutil.Process()`. In nvml mode, the GPU peak memory usage "
            "is collected by the `nvml` library. In torch mode, the GPU peak memory usage is "
            "collected by `torch.cuda.max_memory_allocated()`."
        ),
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Specify one or multiple kernel implementations to run.",
    )
    parser.add_argument(
        "--skip",
        default=None,
        help="Specify one or multiple kernel implementations to skip.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Force all --only benchmarks to run, despite possibly not being enabled.",
    )
    parser.add_argument(
        "--only-match-mode",
        default="exact",
        choices=["exact", "prefix-with-baseline"],
        help="Match mode for --only argument. 'exact' for full string match, 'prefix-with-baseline' for prefix match as well as the existing baseline. Default: exact",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Override default baseline. Comma-separated list for multiple baselines (e.g., 'aten_matmul,cublas_matmul'). Speedup is computed against the best (min latency) baseline.",
    )
    parser.add_argument(
        "--num-inputs",
        type=int,
        help="Number of example inputs.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
    )
    parser.add_argument(
        "--exit-on-exception",
        action="store_true",
        default=False,
        help="Immediately terminate the process if any operator run raises an exception.",
    )
    parser.add_argument(
        "--input-id",
        type=str,
        default="0",
        help="Specify the input id(s) to run. Can be a single integer or comma-separated list of integers. "
        "For example, --input-id 0 runs only the first available input sample. "
        "--input-id 0,2,4 runs inputs at indices 0, 2, and 4. "
        "When used together like --input-id <X> --num-inputs <Y> with a single ID, start from the input id <X> "
        "and run <Y> different inputs. When multiple IDs are specified, --num-inputs is not supported.",
    )
    parser.add_argument(
        "--input-sample-mode",
        type=str,
        default="first-k",
        choices=["first-k", "equally-spaced-k", "random-k"],
        help="Input sampling mode. 'first-k' (default) uses the first k inputs starting from --input-id. "
        "'equally-spaced-k' selects k equally spaced inputs across the input range. "
        "'random-k' selects k random inputs (non-deterministic by default; pass --input-sample-seed for reproducibility).",
    )
    parser.add_argument(
        "--input-sample-seed",
        type=int,
        default=None,
        help="Optional seed for --input-sample-mode random-k. If unset, each run picks a different subset.",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Run this under test mode, potentially skipping expensive steps like autotuning.",
    )
    parser.add_argument(
        "--dump-ir",
        type=str,
        default=None,
        help="Dump Triton IR to specific directory.",
    )
    parser.add_argument(
        "--power-chart",
        action="store_true",
        help="Output power chart",
    )
    parser.add_argument(
        "--repcnt",
        type=int,
        default=None,
        help="Number of repetitions to benchmark. Overrides --rep.",
    )
    parser.add_argument(
        "--gpu-lockdown",
        nargs="?",
        const=True,
        default=False,
        type=lambda x: int(x) if x.isdigit() else (x.lower() == "true"),
        help="Lock down GPU frequency and clocks to avoid throttling. "
        "Optionally specify target clock frequency in MHz (e.g., --gpu-lockdown 1000).",
    )
    parser.add_argument(
        "--gpu-telemetry",
        action="store_true",
        help="Enable GPU telemetry collection (clock, power, temperature, utilization).",
    )
    parser.add_argument(
        "--gpu-telemetry-output",
        type=str,
        default=None,
        help="Output directory for GPU telemetry CSV and charts. Required when --gpu-telemetry is enabled.",
    )
    parser.add_argument(
        "--gpu-telemetry-interval-ms",
        type=float,
        default=10.0,
        help="GPU telemetry sampling interval in milliseconds (default: 10).",
    )
    parser.add_argument(
        "--gpu-lock-clock-mhz",
        type=int,
        default=None,
        help="Target GPU clock frequency in MHz when using --gpu-lockdown (e.g., --gpu-lock-clock-mhz 1400). If not specified, uses max supported frequency.",
    )
    parser.add_argument(
        "--operator-loader",
        action="store_true",
        help="Benchmarking aten ops in tritonbench/operator_loader.",
    )
    parser.add_argument(
        "--cudagraph", action="store_true", help="Benchmark with CUDA graph."
    )
    parser.add_argument(
        "--latency-measure-mode",
        default="triton_do_bench",
        choices=["triton_do_bench", "inductor_benchmarker", "profiler", "gpu_events"],
        help="Method to measure latency: triton_do_bench (default), inductor_benchmarker, profiler.",
    )
    parser.add_argument(
        "--isolate",
        action="store_true",
        help="Run each operator in a separate child process. By default, it will always continue on failure.",
    )
    parser.add_argument(
        "--bypass-fail",
        action="store_true",
        help="bypass and continue on operator failure.",
    )
    parser.add_argument(
        "--shuffle-shapes",
        action="store_true",
        help="when true randomly shuffles the inputs before running benchmarks where possible.",
    )
    parser.add_argument(
        "--compile-cold-start",
        action="store_true",
        help="Include cold start time in compile_time and compile_trace.",
    )
    parser.add_argument(
        "--export",
        default=None,
        choices=["input", "output", "both"],
        help="Export input or output. Must be used together with --export-dir.",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        type=str,
        help="The directory to store input or output.",
    )
    parser.add_argument(
        "--benchmark-name",
        default=None,
        help="Name of the benchmark run.",
    )

    parser.add_argument(
        "--prod-shapes",
        action="store_true",
        help="Only run with pre-defined production shapes.",
    )
    parser.add_argument(
        "--simple-output",
        action="store_true",
        help="Only print the simple output.",
    )

    parser.add_argument(
        "--tritonparse",
        nargs="?",
        const="./tritonparse_logs/",
        default=None,
        help="Enable tritonparse structured logging. Optionally specify log directory path (default: ./tritonparse_logs/).",
    )
    parser.add_argument(
        "--input-loader",
        type=str,
        help="Load input file from Tritonbench data JSON.",
    )
    parser.add_argument(
        "--suite",
        type=str,
        help="Load a named shape suite from triton.tlx.ops.kernels.<op>._shapes.",
    )
    parser.add_argument(
        "--torch-tlx-mode",
        choices=["allow", "force"],
        default=None,
        help="Inductor triton.tlx_mode for torch_tlx_* providers (default: each provider's own mode).",
    )
    parser.add_argument(
        "--torch-tlx-template-regex",
        type=str,
        default=None,
        help="Autotune choice-name regex applied only inside torch_tlx_* providers, e.g. to force one TLX template variant.",
    )
    parser.add_argument(
        "--tlx-space",
        type=str,
        default=None,
        help="space= passed to public triton.tlx.ops calls in tlx_ops_* providers (default: the op's default).",
    )
    parser.add_argument(
        "--logging-group",
        type=str,
        default=None,
        help="Name of group for benchmarking.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=None,
        help="Relative tolerance for accuracy metric.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help="Absolute tolerance for accuracy metric.",
    )
    parser.add_argument(
        "--bitwise",
        action="store_true",
        default=False,
        help="Enable bitwise accuracy comparison (atol=0, rtol=0). When enabled, results must match exactly bit-for-bit.",
    )
    parser.add_argument(
        "--allow-tf32",
        type=bool,
        default=torch.backends.cuda.matmul.allow_tf32,
        help="Set torch.backends.cuda.matmul.allow_tf32. Default to original value.",
    )

    # A/B Testing parameters
    parser.add_argument(
        "--side-a",
        type=str,
        default=None,
        help="Configuration A for A/B testing. Specify operator-specific arguments as a string. "
        "Example: '--side-a \"--max-autotune --dynamic\"'",
    )
    parser.add_argument(
        "--side-b",
        type=str,
        default=None,
        help="Configuration B for A/B testing. Specify operator-specific arguments as a string. "
        "Optional: with only --side-a, that single configuration is run and analyzed. "
        "Example: '--side-b \"--dynamic\"'",
    )
    parser.add_argument(
        "--ab-repeat",
        type=int,
        default=None,
        help="Repeat the whole A/B test N times (sides alternate A, B, A, B, ...). "
        "Each metric in --output-json then holds one value per repeat, which is "
        "how run-to-run variation shows up. Default: 1.",
    )
    parser.add_argument("--log-scuba", action="store_true", help="Log to scuba.")
    parser.add_argument(
        "--skip-cache-clearing",
        action="store_true",
        help="Skip the L2 cache clearing during benchmarking",
    )
    parser.add_argument(
        "--rotating-buffers",
        action="store_true",
        help="Measure latency over rotating copies of each input instead of clearing "
        "the cache before every call. The copies together hold several times the "
        "device's last-level cache and every call keeps its own output, so each "
        "call reads its inputs from DRAM and pays the write-back of earlier "
        "outputs, as in back-to-back execution. Works with the default "
        "--latency-measure-mode, with or without --cudagraph.",
    )
    parser.add_argument(
        "--ncu-kernel-name",
        type=str,
        default=None,
        help="Restrict NCU profiling to kernels matching this name. Passed "
        "verbatim to `ncu -k <name>`. Supports NCU's `regex:` prefix for regex "
        "matching against the mangled kernel name, e.g. "
        "'regex:.*gdpa_backward_tlx.*'. Only affects the ncu_rep/ncu_rep_ir "
        "metrics.",
    )
    parser.add_argument(
        "--plugin",
        type=str,
        help="Load plugin from a Python function. This is for loading backends at runtime.",
    )
    parser.add_argument(
        "--helion-backend",
        type=str,
        default=None,
        help=(
            "Override the Helion code-generation backend for every operator's "
            "`helion` benchmark (e.g. 'cute' for the CuTe DSL backend, 'triton' "
            "is the default). Sets HELION_BACKEND and ignores any hardcoded "
            "config= the kernels pass, so it works for any op without editing "
            "kernel files. Pair with HELION_AUTOTUNE_EFFORT=none to skip "
            "autotuning."
        ),
    )

    if is_fbcode():
        parser.add_argument(
            "--production-shapes",
            action="store_true",
            help="whether or not to take specific production shapes as input",
        )
        parser.add_argument(
            "--triton-type",
            default="stable",
            type=str,
            help="Set what version of Triton we are using for logging purposes.",
        )
        parser.add_argument(
            "--hardware",
            type=str,
            default=get_gpu_device_name(),
            help="Specify the hardware target (e.g., H100, B200, MI300) for Scuba logging.",
        )
        # Diode args (Diode not available in OSS)
        parser.add_argument(
            "--diode-version",
            type=str,
            default="recommended",
            help="Version of diode to use. Default: recommended version in MODEL_CONFIGS (~/fbsource/fbcode/diode/torch_diode/models/triton_gemm/model.py)",
        )
        parser.add_argument(
            "--diode-model-config",
            type=str,
            default=None,
            help="JSON-serialized Diode ModelConfig. Advanced option that allows testing of Diode models "
            "that are not registered in the Diode codebase. If provided, this takes precedence over "
            '--diode-version. Example: \'{"model_name": "v5/my_test_model", "n_hidden_layers": 6, '
            '"dropout_rate": 0.05, "template_op_pairs": [["triton::mm", "mm"], ["triton::bmm", "bmm"], ...], '
            '"supported_devices": ["NVIDIA H100", ...], "feature_version": "v5", "is_production": false}\'',
        )
        parser.add_argument(
            "--diode-topk",
            type=int,
            default=1,
            help="Top K kernels to return for Diode. Default: 1",
        )
        parser.add_argument(
            "--ai-analysis",
            action="store_true",
            help=(
                "Print a clickable URL after the benchmark, pre-loaded with the "
                "run's CSV and a prompt requesting an interactive chart and a "
                "per-shape table. Single-op single-device only in v0; ignored "
                "with a warning for --devices, multi --op, or --side-a/--side-b."
            ),
        )

    args, extra_args = parser.parse_known_args(args)
    if args.op and args.ci:
        parser.error("cannot specify operator when in CI mode")
    if args.cudagraph and args.entropy_criterion:
        parser.error("cannot use cudagraph with entropy-criterion")
    if args.rotating_buffers and (
        args.latency_measure_mode != "triton_do_bench"
        or args.entropy_criterion
        or args.repcnt is not None
    ):
        parser.error(
            "--rotating-buffers works only with the default --latency-measure-mode "
            "triton_do_bench, without --entropy-criterion or --repcnt"
        )
    if args.rotating_buffers and args.device not in ("cuda", "xpu"):
        parser.error("--rotating-buffers requires --device cuda or xpu")
    if not args.op and not args.op_collection:
        print(
            "Neither operator nor operator collection is specified. Running all operators in the default collection."
        )

    # A/B Testing validation
    if args.side_b is not None and args.side_a is None:
        parser.error("--side-b requires --side-a to be specified")

    if args.ab_repeat is not None:
        if args.side_a is None:
            parser.error("--ab-repeat requires --side-a to be specified")
        if args.ab_repeat < 1:
            parser.error("--ab-repeat must be at least 1")

    if args.side_a is not None:
        # A/B mode is enabled. --side-b is optional: with only --side-a we run
        # that single configuration and report its latency analysis.
        if not args.op:
            parser.error(
                "A/B testing requires a specific operator (--op) to be specified"
            )
        if args.op_collection != "default":
            parser.error(
                "A/B testing is only supported with single operators, not operator collections"
            )
        if "," in args.op:
            parser.error(
                "A/B testing is only supported with a single operator, not multiple operators"
            )
        if args.isolate:
            parser.error("A/B testing is not compatible with --isolate mode")

    valid_modes = {"fwd", "bwd", "fwd_bwd", "fwd_no_grad"}
    for mode in args.mode.split(","):
        if mode not in valid_modes:
            parser.error(
                f"invalid mode '{mode}'. Valid modes: {', '.join(sorted(valid_modes))}"
            )

    if args.metrics and "walltime_kineto_trace" in args.metrics and args.repcnt is None:
        parser.error("Walltime Kineto trace requires --repcnt to be specified")

    if args.shard_by_inputs and not args.devices:
        parser.error("--shard-by-inputs requires --devices to be specified")
    if args.devices and args.device != "cuda":
        parser.error("--devices is only supported with --device cuda")
    if args.devices:
        from tritonbench.utils.device_utils import parse_device_range

        try:
            parse_device_range(args.devices)
        except ValueError as e:
            parser.error(f"Invalid --devices value: {e}")

    return parser
