"""
Utils for checking and modifying the environment.
Requires PyTorch
"""

import argparse
import importlib
import logging
import os
import shutil
import subprocess
from contextlib import contextmanager, ExitStack
from functools import lru_cache
from typing import Optional

import torch
from tritonbench.utils.path_utils import REPO_PATH

# Triton is optional so non-Triton devices (cpu, tpu) can run without it.
# Helpers that touch triton (e.g. is_mtia) already guard for its absence.
try:
    import triton
except ImportError:
    triton = None

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

MAIN_RANDOM_SEED = 1337
AVAILABLE_PRECISIONS = [
    "bypass",
    "fp32",
    "tf32",
    "fp16",
    "amp",
    "fx_int8",
    "bf16",
    "amp_fp16",
    "amp_bf16",
    "fp8",
]


def is_fbcode() -> bool:
    return not hasattr(torch.version, "git_version")


def is_triton_beta() -> bool:
    return "fb.beta" in triton.__version__


def is_triton_stable() -> bool:
    return is_fbcode() and not is_triton_beta()


def is_meta_triton() -> bool:
    tlx_module = "triton.language.extra.tlx"
    spec = importlib.util.find_spec(tlx_module)
    return spec is not None


def has_meta_ws():
    """
    Returns whether Meta WS is enabled.
    """
    return os.environ.get("TRITON_USE_META_WS", "0") == "1"


def is_triton_main():
    return not is_fbcode() and not is_meta_triton()


def is_cuda() -> bool:
    return torch.version.cuda is not None


def is_cuda_available() -> bool:
    """Check if CUDA is actually available at runtime (not just build-time support)."""
    if not is_cuda():
        return False
    try:
        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except Exception:
        return False


def has_manifold() -> bool:
    return shutil.which("manifold") is not None


def get_nvidia_gpu_model() -> str:
    """
    Retrieves the model of the NVIDIA GPU being used.
    Will return the name of the first GPU listed.
    Returns:
        str: The model of the NVIDIA GPU or empty str if not found.
    """
    zgpu_gpu_name = os.environ.get("ZGPU_GPU_NAME", "")
    if zgpu_gpu_name:
        return zgpu_gpu_name
    try:
        model = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader,nounits"]
        )
        return model.decode().strip().split("\n")[0]
    except OSError:
        logging.warning("nvidia-smi not found. Returning empty str.")
        return ""


def is_hip() -> bool:
    return torch.version.hip is not None


def is_xpu() -> bool:
    return torch.xpu._is_compiled()


def get_current_device() -> str:
    """Return the device string of the accelerator available on this host.

    Falls back to "cuda" when torch reports no accelerator, so that CUDA-only
    hosts and CPU-only environments keep the historical default.
    """
    try:
        accelerator = torch.accelerator.current_accelerator()
    except Exception:
        return "cuda"
    return accelerator.type if accelerator is not None else "cuda"


def get_device_module(device: Optional[str] = None):
    """Return the ``torch.<device>`` module for ``device`` (default: current one)."""
    return getattr(torch, device or get_current_device(), torch.cuda)


def get_device_name(device: Optional[str] = None) -> str:
    """Marketing name of ``device`` (e.g. "NVIDIA H100", "Intel(R) Arc(TM) Pro B70")."""
    return get_device_module(device).get_device_name()


def get_graph_cls(device: Optional[str] = None):
    """Graph-capture class for ``device``: ``CUDAGraph``/``XPUGraph``/...

    ``torch.<device>.graph`` is spelled the same everywhere but the graph object
    is not (``torch.cuda.CUDAGraph`` vs ``torch.xpu.XPUGraph``), so callers that
    want a device-agnostic capture need this indirection. Raises when the
    backend has no graph capture at all, which is a clearer failure than
    ``AssertionError: Torch not compiled with CUDA enabled``.
    """
    device = device or get_current_device()
    module = get_device_module(device)
    for name in (f"{device.upper()}Graph", "CUDAGraph"):
        cls = getattr(module, name, None)
        if cls is not None:
            return cls
    raise NotImplementedError(f"Graph capture is not supported on device '{device}'")


def get_profiler_activity(device: Optional[str] = None):
    """``ProfilerActivity`` member that records kernels on ``device``."""
    device = device or get_current_device()
    activity = getattr(torch.profiler.ProfilerActivity, device.upper(), None)
    if activity is None:
        raise NotImplementedError(f"torch.profiler cannot trace device '{device}'")
    return activity


def get_profiler_device_type(device: Optional[str] = None):
    """``autograd.DeviceType`` member that profiler events on ``device`` carry."""
    device = device or get_current_device()
    device_type = getattr(torch.autograd.DeviceType, device.upper(), None)
    if device_type is None:
        raise NotImplementedError(f"torch.profiler cannot trace device '{device}'")
    return device_type


def get_num_sms(device=None) -> int:
    """Number of independently schedulable compute units on ``device``.

    NVIDIA/AMD report this as ``multi_processor_count``; Intel XPU exposes the
    equivalent quantity as ``gpu_subslice_count``. Persistent kernels use it to
    size their grid, so it must be resolved per device type.
    """
    device = torch.device(device) if device is not None else None
    device_type = device.type if device is not None else get_current_device()
    if device_type == "xpu":
        return torch.xpu.get_device_properties(device).gpu_subslice_count
    return torch.cuda.get_device_properties(device).multi_processor_count


def get_llc_size(device=None) -> int:
    device = torch.device(device) if device is not None else None
    device_type = device.type if device is not None else get_current_device()
    if device_type == "xpu":
        return torch.xpu.get_device_properties(device).last_level_cache_size
    return torch.cuda.get_device_properties(device).L2_cache_size


def is_hip_mi200():
    try:
        target = triton.runtime.driver.active.get_current_target()
        return is_hip() and target.arch == "gfx90a"
    except Exception:
        return False


def is_hip_mi300():
    try:
        target = triton.runtime.driver.active.get_current_target()
        return is_hip() and target.arch == "gfx942"
    except Exception:
        return False


def is_hip_mi350():
    try:
        target = triton.runtime.driver.active.get_current_target()
        return is_hip() and target.arch == "gfx950"
    except Exception:
        return False


def is_blackwell() -> bool:
    """Check if running on a datacenter Blackwell GPU (B200/B300, sm_100).

    Kernels gated on this flag assume TMEM / tcgen05 (5th-gen tensor cores
    with tensor memory), which exist on sm_100 only. Consumer/workstation
    Blackwell (sm_120, e.g. RTX 5090 / RTX PRO 6000) has 5th-gen tensor cores
    but no TMEM, so those kernels will not compile there. Use
    ``is_blackwell_consumer()`` for sm_120, or ``IS_BLACKWELL_ANY`` when you
    only care that the arch is some flavor of Blackwell.
    """
    if not is_cuda_available():
        return False
    gpu_model = get_nvidia_gpu_model()
    if gpu_model:
        return "B200" in gpu_model or "B300" in gpu_model
    try:
        return torch.cuda.get_device_capability()[0] == 10
    except Exception:
        return False


IS_BLACKWELL = is_blackwell()


def is_nvidia_blackwell() -> bool:
    """NV datacenter Blackwell (B200/B300, sm_100). `<vendor>_<arch>`-named
    predicate for TLX-template gating (thin wrapper over the IS_BLACKWELL check).
    """
    return IS_BLACKWELL


def is_amd_gfx950() -> bool:
    """AMD CDNA4 (gfx950 / MI350x). `<vendor>_<arch>`-named predicate for
    TLX-template gating (thin wrapper over is_hip_mi350()).
    """
    return is_hip_mi350()


def is_blackwell_consumer() -> bool:
    """Check if running on consumer/workstation Blackwell (sm_120: GB202 etc).

    Covers RTX 5090, RTX PRO 6000 Blackwell Workstation, and other GB20x
    parts. These have 5th-gen tensor cores and NVFP4/MXFP4 support but
    lack TMEM and cluster DSM, so kernels written for sm_100 (TMEM/tcgen05)
    will not run here.
    """
    if not is_cuda_available():
        return False
    try:
        if torch.cuda.get_device_capability()[0] == 12:
            return True
    except Exception:
        pass
    gpu_model = get_nvidia_gpu_model()
    if not gpu_model:
        return False
    return (
        "RTX PRO 6000" in gpu_model
        or "RTX 5090" in gpu_model
        or "RTX 5080" in gpu_model
        or "RTX 5070" in gpu_model
    )


IS_BLACKWELL_CONSUMER = is_blackwell_consumer()

# True for any Blackwell arch (sm_100 datacenter or sm_120 consumer).
# Use this ONLY for gates that don't depend on TMEM/tcgen05 (e.g. config
# defaults, NVFP4 paths). Kernel-level gates that rely on tensor memory
# must keep using IS_BLACKWELL.
IS_BLACKWELL_ANY = IS_BLACKWELL or IS_BLACKWELL_CONSUMER


def is_hopper() -> bool:
    """Check if running on an NVIDIA Hopper GPU (H100, H200, etc.)."""
    if not is_cuda_available():
        return False
    try:
        return torch.cuda.get_device_capability()[0] == 9
    except Exception:
        return False


IS_HOPPER = is_hopper()


def is_h100() -> bool:
    """Check if running on an NVIDIA H100 GPU."""
    if not is_cuda_available():
        return False
    gpu_model = get_nvidia_gpu_model()
    return "H100" in gpu_model


def is_b200() -> bool:
    """Check if running on an NVIDIA B200 GPU."""
    if not is_cuda_available():
        return False
    gpu_model = get_nvidia_gpu_model()
    return "B200" in gpu_model


def supports_tma():
    if not is_cuda_available():
        return False
    try:
        return torch.cuda.get_device_capability()[0] >= 9
    except Exception:
        return False


def triton_support_ws():
    import triton.language as tl

    HAS_TMA_DESC = "nv_tma_desc_type" in dir(tl)
    if not hasattr(tl, "async_task"):
        return False
    return HAS_TMA_DESC


def is_cu130():
    return is_cuda() and torch.version.cuda == "13.0"


@lru_cache
def is_tile_enabled():
    # Note: This assumes you have the TileIR backend.
    # We don't have a reliable way to check this at this time.
    return os.getenv("ENABLE_TILE", "0") == "1"


def is_mtia():
    try:
        return triton.runtime.driver.active.get_current_target().backend == "mtia"
    except Exception:
        return False


def set_env():
    # set cutlass dir
    # by default we use the cutlass version built with pytorch
    import torch._inductor.config as inductor_config

    if hasattr(inductor_config, "cutlass"):
        cutlass_namespace = True
        current_cutlass_dir = inductor_config.cutlass.cutlass_dir
    else:
        cutlass_namespace = False
        current_cutlass_dir = inductor_config.cuda.cutlass_dir

    if not os.path.exists(current_cutlass_dir):
        tb_cutlass_dir = REPO_PATH.joinpath("submodules", "cutlass")
        if tb_cutlass_dir.is_dir():
            if cutlass_namespace:
                inductor_config.cutlass.cutlass_dir = str(tb_cutlass_dir)
            else:
                inductor_config.cuda.cutlass_dir = str(tb_cutlass_dir)


def set_random_seed():
    """Make torch manual seed deterministic. Helps with accuracy testing."""
    import random

    import numpy
    import torch

    def deterministic_torch_manual_seed(*args, **kwargs):
        from torch._C import default_generator

        seed = MAIN_RANDOM_SEED
        import torch.cuda

        if not torch.cuda._is_in_bad_fork():
            torch.cuda.manual_seed_all(seed)

        import torch.xpu

        if not torch.xpu._is_in_bad_fork():
            torch.xpu.manual_seed_all(seed)
        return default_generator.manual_seed(seed)

    torch.manual_seed(MAIN_RANDOM_SEED)
    random.seed(MAIN_RANDOM_SEED)
    numpy.random.seed(MAIN_RANDOM_SEED)
    torch.manual_seed = deterministic_torch_manual_seed


@contextmanager
def nested(*contexts):
    """
    Chain and apply a list of contexts
    """
    with ExitStack() as stack:
        for ctx in contexts:
            stack.enter_context(ctx())
        yield contexts


@contextmanager
def fresh_inductor_cache(parallel_compile=False):
    INDUCTOR_DIR = f"/tmp/torchinductor_{os.environ['USER']}"
    if os.path.exists(INDUCTOR_DIR):
        shutil.rmtree(INDUCTOR_DIR)
    if parallel_compile:
        old_parallel_compile_threads = os.environ.get(
            "TORCHINDUCTOR_COMPILE_THREADS", None
        )
        cpu_count: Optional[int] = os.cpu_count()
        if cpu_count is not None and cpu_count > 1:
            cpu_count = min(32, cpu_count)
            log.warning(f"Set env var TORCHINDUCTOR_COMPILE_THREADS to {cpu_count}")
            os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = str(cpu_count)
    yield
    # clean up parallel compile directory and env
    if parallel_compile and "TORCHINDUCTOR_COMPILE_THREADS" in os.environ:
        if old_parallel_compile_threads:
            os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = old_parallel_compile_threads
        else:
            del os.environ["TORCHINDUCTOR_COMPILE_THREADS"]
    if os.path.exists(INDUCTOR_DIR):
        shutil.rmtree(INDUCTOR_DIR)


@contextmanager
def fresh_triton_cache():
    """
    Run with a fresh triton cache.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        old = os.environ.get("TRITON_CACHE_DIR", None)
        old_helion_cache = os.environ.get("HELION_CACHE_DIR", None)
        os.environ["TRITON_CACHE_DIR"] = tmpdir
        os.environ["HELION_CACHE_DIR"] = tmpdir
        old_cache_manager = os.environ.get("TRITON_CACHE_MANAGER", None)
        os.environ.pop("TRITON_CACHE_MANAGER", None)
        yield
        if old:
            os.environ["TRITON_CACHE_DIR"] = old
        else:
            del os.environ["TRITON_CACHE_DIR"]
        if old_helion_cache:
            os.environ["HELION_CACHE_DIR"] = old_helion_cache
        else:
            del os.environ["HELION_CACHE_DIR"]
        if old_cache_manager:
            os.environ["TRITON_CACHE_MANAGER"] = old_cache_manager


def apply_precision(
    op,
    precision: str,
):
    if precision == "bypass" or precision == "fp32":
        return
    if precision == "fp16":
        op.enable_fp16()
    elif precision == "bf16":
        op.enable_bf16()
    elif precision == "tf32":
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        log.warning(f"[tritonbench] Precision {precision} is handled by operator.")


def override_default_precision_for_input_loader(
    args: argparse.Namespace,
    override_value: str = "bypass",
):
    # Shape sources carry their own dtype, so do not apply the operator default.
    args.precision = (
        override_value
        if args.input_loader or getattr(args, "suite", None)
        else args.precision
    )


def set_allow_tf32(allow_tf32: bool) -> bool:
    old_allow_tf32, torch.backends.cuda.matmul.allow_tf32 = (
        torch.backends.cuda.matmul.allow_tf32,
        allow_tf32,
    )
    return old_allow_tf32


def reset_allow_tf32(old_allow_tf32: bool) -> None:
    torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32


def get_logger(name, level: int = logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger


@contextmanager
def set_torchrun_env():
    """Set the environment variables that are relevant to running TritonBench with torchrun (torch.distributed.run)."""
    initialized = False
    if "TORCHELASTIC_RUN_ID" in os.environ and "LOCAL_RANK" in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["LOCAL_RANK"]
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        log.info(
            f"[distributed] Found TORCHELASTIC_RUN_ID={os.environ['TORCHELASTIC_RUN_ID']} and LOCAL_RANK={os.environ['LOCAL_RANK']}. "
            f"Set current device to: {torch.cuda.current_device()}"
        )
        torch.distributed.init_process_group("nccl")
        initialized = True
    try:
        yield
    finally:
        if initialized:
            torch.distributed.destroy_process_group()
