"""GPU-accelerated module detection helpers (Python port of detect_to_shapefile.py).

Detection always runs in a separate process, launched with `uv run` so it gets
its own CUDA-enabled torch: the app itself ships no torch at all (see
ai/classifier.py), and CUDA's c10.dll fails to initialize inside a process that
has already loaded Qt and GDAL. The child speaks back over stdout in marker
lines, which is what lets a QThread/UI show staged progress, ETA and a live log.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Spawn subprocesses without popping a console window (crashes/flicker in GUI apps).
NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


class Cancelled(Exception):
    """Raised when should_cancel() returns True."""


@dataclass
class Callbacks:
    stage: callable = lambda idx, total, name: None          # (1-based idx, total, name)
    progress: callable = lambda pct, detail, eta_s: None     # overall 0-100, text, seconds or None
    log: callable = lambda line: None
    should_cancel: callable = lambda: False


def _pct(frac: float) -> int:
    return int(100 * max(0.0, min(1.0, frac)))


def _cli_path(name: str) -> Path:
    return Path(__file__).resolve().parent / name


def gpu_detect_available() -> bool:
    """True if we can run YOLO on the GPU via an isolated `uv run` subprocess."""
    from . import hardware
    return hardware.has_nvidia_gpu() and shutil.which("uv") is not None


def _run_cli(cli: str, args: list[str], *, unit: str, cb: Callbacks) -> int:
    """Run one detection CLI and stream its markers back through ``cb``.

    Returns the module count it reported. Raises Cancelled on abort and
    RuntimeError on any failure, so callers can fall back or surface it.

    The raw-photo and GeoTIFF paths were two copies of this loop that differed
    only in their arguments and the word in the progress line; ``unit`` is that
    word ("images" or "chips").
    """
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv not on PATH")

    cb.log("launching GPU detection subprocess (isolated CUDA torch)...")
    cb.log("first GPU run downloads the CUDA torch wheel (~2.5 GB, cached after).")
    proc = subprocess.Popen(
        [uv, "run", str(_cli_path(cli)), *args],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, encoding="utf-8", errors="replace",
        creationflags=NO_WINDOW,
    )
    t0 = time.time()
    n_mod = None
    try:
        for line in proc.stdout:
            if cb.should_cancel():
                proc.kill()
                raise Cancelled()
            line = line.rstrip()
            if not line:
                continue
            if line.startswith("@PROGRESS"):
                try:
                    _, done_s, total_s = line.split()
                    done, total = int(done_s), int(total_s)
                except ValueError:
                    continue
                elapsed = time.time() - t0
                eta = (elapsed / done * (total - done)) if done else None
                cb.progress(_pct(done / max(1, total)),
                            f"Detecting modules (GPU) - {done}/{total} {unit}", eta)
            elif line.startswith("@RESULT"):
                n_mod = int(line.split()[1])
            else:
                cb.log(line)
    finally:
        proc.stdout.close()

    rc = proc.wait()
    if rc != 0 or n_mod is None:
        raise RuntimeError(f"GPU detect subprocess exited {rc}")
    return n_mod


def _run_detect_subprocess(*, weights, images, cameras, dem, out, conf, imgsz,
                           reuse, cb: Callbacks) -> int:
    """Detect modules in raw drone photos. Returns the module count."""
    args = [
        "--weights", str(weights), "--images", str(images),
        "--cameras", str(cameras), "--dem", str(dem), "--out", str(out),
        "--imgsz", str(imgsz), "--conf", str(conf), "--device", "cuda",
    ]
    if reuse:
        args.append("--reuse")
    return _run_cli("_detect_cli.py", args, unit="images", cb=cb)
