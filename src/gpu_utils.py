"""CUDA/runtime utilities for the research pipeline."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional

_DEFAULT_ALLOC_CONF = "expandable_segments:True"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.environ.get("RESEARCH_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "research_output"))
GPU_LOG_PATH = os.path.join(OUTPUT_DIR, "gpu_execution_log.txt")


@dataclass
class GPUInfo:
    torch_available: bool
    cuda_available: bool
    selected_device: str
    device_count: int = 0
    device_name: str = "CPU"
    cuda_version: Optional[str] = None
    torch_version: Optional[str] = None
    total_memory_gb: Optional[float] = None
    capability: Optional[str] = None
    fallback_reason: Optional[str] = None


def _import_torch():
    try:
        import torch
        return torch
    except Exception:
        return None


def append_gpu_log(event: str, payload: Optional[Dict[str, Any]] = None) -> str:
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        record = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "event": event,
            "gpu": asdict(get_gpu_info()),
            "payload": payload or {},
        }
        with open(GPU_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError:
        return GPU_LOG_PATH
    return GPU_LOG_PATH


def get_gpu_info(prefer_cuda: bool = True) -> GPUInfo:
    torch = _import_torch()
    if torch is None:
        return GPUInfo(False, False, "cpu", fallback_reason="PyTorch import failed")

    info = GPUInfo(
        torch_available=True,
        cuda_available=False,
        selected_device="cpu",
        device_count=0,
        cuda_version=getattr(torch.version, "cuda", None),
        torch_version=getattr(torch, "__version__", None),
        fallback_reason="CUDA unavailable or disabled",
    )

    try:
        cuda_available = bool(torch.cuda.is_available())
        info.device_count = int(torch.cuda.device_count()) if cuda_available else 0
    except Exception as exc:
        info.fallback_reason = f"CUDA probe failed: {exc!r}"
        return info

    if not prefer_cuda or not cuda_available:
        info.fallback_reason = "CUDA explicitly disabled by caller" if not prefer_cuda else "torch.cuda.is_available() returned False"
        return info

    try:
        props = torch.cuda.get_device_properties(0)
        info.cuda_available = True
        info.selected_device = "cuda"
        info.device_name = torch.cuda.get_device_name(0)
        info.total_memory_gb = round(props.total_memory / (1024 ** 3), 3)
        info.capability = f"{props.major}.{props.minor}"
        info.fallback_reason = None
    except Exception as exc:
        info.fallback_reason = f"CUDA device introspection failed: {exc!r}"
    return info


def get_torch_device(prefer_cuda: bool = True):
    torch = _import_torch()
    if torch is None:
        return None
    if not prefer_cuda:
        return torch.device("cpu")
    try:
        if torch.cuda.is_available():
            torch.empty(1, device="cuda")
            return torch.device("cuda")
    except Exception:
        pass
    return torch.device("cpu")


def clear_gpu_cache() -> None:
    torch = _import_torch()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        except Exception:
            pass


def apply_pytorch_cuda_alloc_conf() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", _DEFAULT_ALLOC_CONF)


def is_running_in_cursor() -> bool:
    return any("cursor" in k.lower() or "cursor" in str(v).lower() for k, v in os.environ.items()) or "VSCODE_IPC_HOOK_CLI" in os.environ


def cursor_safe_mode_warnings() -> None:
    if is_running_in_cursor():
        print("⚠️ [WARNING] Detected execution inside Cursor IDE.")
        print("   Cursor uses an Electron frontend which consumes GPU VRAM.")
        print("   -> Consider disabling Hardware Acceleration in Cursor.")


def research_gpu_safe_profile() -> bool:
    enabled = os.environ.get("RESEARCH_SAFE_MODE") or os.environ.get("RESEARCH_MEMORY_SAFE")
    if enabled is not None:
        return str(enabled).strip().lower() in {"1", "true", "yes", "on"}
    auto = os.environ.get("RESEARCH_AUTO_SAFE", "1")
    if str(auto).strip().lower() in {"0", "false", "no", "off"}:
        return False
    torch = _import_torch()
    if torch is None or not torch.cuda.is_available():
        return False
    try:
        props = torch.cuda.get_device_properties(0)
        return (props.total_memory / (1024 ** 3)) <= 4.25
    except Exception:
        return False


def log_vram_snapshot(tag: str, extra: Optional[Dict[str, Any]] = None) -> None:
    try:
        payload = {"tag": tag, "gpu": asdict(get_gpu_info()), "extra": extra or {}}
        append_gpu_log("vram_snapshot", payload)
    except Exception:
        pass


def post_model_memory_cleanup(aggressive: bool = False) -> None:
    gc.collect()
    clear_gpu_cache()
    if aggressive:
        gc.collect()
        clear_gpu_cache()


def check_vram_and_delay(required_gb: float = 1.0, timeout_sec: int = 60) -> bool:
    torch = _import_torch()
    if torch is None or not torch.cuda.is_available():
        return True
    deadline = time.time() + max(0, int(timeout_sec))
    needed = max(0.0, float(required_gb))
    while time.time() < deadline:
        try:
            free_b, _total_b = torch.cuda.mem_get_info()
            if free_b / (1024 ** 3) >= needed:
                return True
            clear_gpu_cache()
            time.sleep(1.0)
        except Exception:
            return True
    return False


def set_cuda_memory_fraction_safe(fraction: float = 0.92) -> None:
    torch = _import_torch()
    if torch is None or not torch.cuda.is_available():
        return
    try:
        torch.cuda.set_per_process_memory_fraction(max(0.5, min(float(fraction), 0.98)), 0)
        append_gpu_log("cuda_memory_fraction", {"fraction": float(fraction)})
    except Exception as exc:
        append_gpu_log("cuda_memory_fraction", {"error": str(exc)})


def apply_gpu_stability_bootstrap() -> None:
    apply_pytorch_cuda_alloc_conf()
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    if is_running_in_cursor():
        cursor_safe_mode_warnings()
        set_cuda_memory_fraction_safe(0.85)
    elif research_gpu_safe_profile():
        set_cuda_memory_fraction_safe(float(os.environ.get("RESEARCH_CUDA_MEMORY_FRACTION", "0.92") or "0.92"))


def transformer_inter_run_cooldown_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("TRANSFORMER_COOLDOWN_SEC", "12")))
    except ValueError:
        return 12.0


def benchmark_torch_inference(
    model_factory: Optional[Callable[[Any], Any]] = None,
    input_factory: Optional[Callable[[Any], Any]] = None,
    repeats: int = 25,
) -> Dict[str, Any]:
    torch = _import_torch()
    if torch is None:
        result = {"error": "PyTorch is not installed"}
        append_gpu_log("benchmark", result)
        return result

    def default_model_factory(device):
        return torch.nn.Sequential(
            torch.nn.Linear(768, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 3),
        ).to(device).eval()

    def default_input_factory(device):
        return torch.randn(64, 768, device=device)

    model_factory = model_factory or default_model_factory
    input_factory = input_factory or default_input_factory

    def run(device_name: str) -> Optional[float]:
        device = torch.device(device_name)
        try:
            model = model_factory(device)
            inputs = input_factory(device)
            with torch.no_grad():
                for _ in range(3):
                    _ = model(inputs)
                if device_name == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(repeats):
                    _ = model(inputs)
                if device_name == "cuda":
                    torch.cuda.synchronize()
            return round((time.perf_counter() - t0) * 1000 / repeats, 4)
        except Exception:
            return None
        finally:
            clear_gpu_cache()

    cpu_ms = run("cpu")
    cuda_ms = run("cuda") if torch.cuda.is_available() else None
    result = {
        "cpu_latency_ms": cpu_ms,
        "gpu_latency_ms": cuda_ms,
        "speedup": round(cpu_ms / cuda_ms, 3) if cpu_ms and cuda_ms else None,
        "repeats": repeats,
    }
    append_gpu_log("benchmark", result)
    return result


def print_startup_cuda_diagnostics() -> None:
    torch = _import_torch()
    print("\n  -- Startup CUDA diagnostics --")
    print(f"  sys.executable: {sys.executable}")
    if torch is None:
        print("  torch import failed: unavailable")
        return
    print(f"  torch.__version__: {getattr(torch, '__version__', 'unknown')}")
    print(f"  torch.version.cuda: {getattr(getattr(torch, 'version', None), 'cuda', None)}")
    try:
        print(f"  torch.cuda.is_available(): {torch.cuda.is_available()}")
    except Exception:
        pass


__all__ = [
    "GPUInfo",
    "append_gpu_log",
    "apply_gpu_stability_bootstrap",
    "apply_pytorch_cuda_alloc_conf",
    "benchmark_torch_inference",
    "check_vram_and_delay",
    "clear_gpu_cache",
    "cursor_safe_mode_warnings",
    "get_gpu_info",
    "get_torch_device",
    "is_running_in_cursor",
    "log_vram_snapshot",
    "post_model_memory_cleanup",
    "print_startup_cuda_diagnostics",
    "research_gpu_safe_profile",
    "set_cuda_memory_fraction_safe",
    "transformer_inter_run_cooldown_seconds",
]

