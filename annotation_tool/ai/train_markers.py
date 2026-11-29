"""Machine-parseable progress markers shared by every standalone training
script (train.py, train_obb.py, train_hotspot.py) launched by the in-app
training screens as an isolated `uv run` subprocess.

When TRAIN_EMIT_MARKERS=1 is set in the subprocess's environment (the
*_worker.py QThreads all do this), `marker()` prints machine-parseable lines
the GUI's subprocess-output reader keys on:

    @TOTAL <n> [<extra>]   -- dataset built, n items (extra: e.g. class count)
    @EPOCH <cur> <total>   -- progress within training
    @RESULT <path>         -- final output path, on success

Harmless noise for manual CLI runs, gated off by default. Pure stdlib (no
project imports) so it's safe to import from a standalone script before
sys.path has been patched for the rest of the annotation_tool package.
"""

from __future__ import annotations

import os

EMIT = os.environ.get("TRAIN_EMIT_MARKERS") == "1"


def marker(line: str) -> None:
    if EMIT:
        print(line, flush=True)
