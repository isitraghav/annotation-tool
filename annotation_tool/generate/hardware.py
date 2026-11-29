"""Detect device specs to pick the YOLO inference device.

Kept torch-free at import time — GPU is probed via the fast `nvidia-smi` path
for UI prefill; `torch.cuda` is only consulted lazily at inference time (see
`cuda_available`).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

# Spawn CLI tools without popping a console window (crashes/flicker in GUI apps).
NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def cpu_cores() -> int:
    return os.cpu_count() or 4


def total_ram_gb() -> float | None:
    """Total physical RAM in GB, or None if it can't be determined."""
    try:
        import psutil  # optional
        return psutil.virtual_memory().total / 1e9
    except Exception:
        pass
    try:  # Windows without psutil
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = _MS(); m.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.ullTotalPhys / 1e9
    except Exception:
        pass
    try:  # POSIX
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except Exception:
        return None


def gpu_name() -> str | None:
    """First NVIDIA GPU name via nvidia-smi, or None if no NVIDIA GPU."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, creationflags=NO_WINDOW)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return None


def has_nvidia_gpu() -> bool:
    return gpu_name() is not None


def gpu_available_for_training() -> bool:
    """True if isolated GPU training/detection (via `uv run`) can be launched.

    Same requirement as pipeline.gpu_detect_available(): an NVIDIA GPU plus `uv`
    on PATH to spawn the CUDA-torch subprocess. Training callers use this to
    hard-require GPU rather than silently falling back to CPU.
    """
    return has_nvidia_gpu() and shutil.which("uv") is not None


def cuda_available() -> bool:
    """Authoritative CUDA check (imports torch — call lazily, not at UI build)."""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False
