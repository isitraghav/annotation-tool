"""Shared subprocess launch/stream/cleanup mechanics for the GPU training
workers (TrainWorker, TrainObbWorker, TrainHotspotWorker). Each worker still
owns its own command-building, marker interpretation and progress math —
this only centralizes the Popen/readline/cancel/cleanup boilerplate that was
identical (down to the CREATE_NO_WINDOW flag and TRAIN_EMIT_MARKERS env var)
across all three.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

HEARTBEAT_INTERVAL = 1.0  # seconds between "still alive" pokes while stdout is silent


def run_training_subprocess(
    cmd: list[str],
    cwd: Path,
    on_line: Callable[[str], None],
    should_cancel: Callable[[], bool],
    set_proc: Callable[[subprocess.Popen | None], None],
    on_heartbeat: Callable[[float], None] | None = None,
) -> int | None:
    """Launch `cmd`, stream its stdout line-by-line to `on_line`.

    set_proc(proc) is called with the live Popen right after it starts (so
    the caller's own cancel() method can kill it), then with None once the
    process has exited or been killed. Returns the process's return code, or
    None if `should_cancel()` fired mid-stream (already killed; the caller
    should treat None as "stop, emit cancelled()" and not also call .wait()).

    Popen itself is NOT wrapped here — let the caller's own try/except around
    this call handle "could not start the subprocess at all" (e.g. `uv` not
    on PATH), same as each worker already did before this was extracted.

    on_heartbeat(elapsed_seconds), if given, fires roughly every
    HEARTBEAT_INTERVAL seconds while the child has produced no new line —
    the first `uv run` on a machine downloads a ~2.5 GB CUDA torch wheel
    before the training script even starts, and `uv` prints nothing to a
    non-tty pipe while it does, so without this the UI sits frozen at
    "launching…" for however long that download takes with no sign it's
    still working. Reading is done on a background thread (stdout on
    Windows is a pipe, not a socket, so select() can't be used to poll it
    with a timeout) and handed to the caller via a queue.
    """
    env = dict(os.environ)
    env["TRAIN_EMIT_MARKERS"] = "1"

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, encoding="utf-8", errors="replace",
        creationflags=NO_WINDOW, env=env, cwd=str(cwd),
    )
    set_proc(proc)

    lines: queue.Queue[str | None] = queue.Queue()

    def _reader():
        try:
            for line in proc.stdout:
                lines.put(line)
        finally:
            lines.put(None)  # sentinel: stdout closed

    threading.Thread(target=_reader, daemon=True).start()

    t0 = time.time()
    try:
        while True:
            if should_cancel():
                proc.kill()
                set_proc(None)
                return None
            try:
                line = lines.get(timeout=HEARTBEAT_INTERVAL)
            except queue.Empty:
                if on_heartbeat:
                    on_heartbeat(time.time() - t0)
                continue
            if line is None:
                break
            line = line.rstrip()
            if line:
                on_line(line)
    finally:
        if proc.stdout:
            proc.stdout.close()
    rc = proc.wait()
    set_proc(None)
    return rc
