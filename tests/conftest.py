"""Test-suite setup.

Two things have to happen before ``annotation_tool`` is imported anywhere:

* preferences must not point at the real user config. Several tests call
  ``prefs.set``, and without this they would rewrite the preferences of whoever
  ran them.
* the anomaly-type registry must not be fetched. ``data/anomaly_types`` calls
  the API at import time; in CI that is a guaranteed three-second timeout per
  run, and on a developer machine it makes the vocabulary under test depend on
  whatever the server currently says. Pointing it at an unroutable address
  makes it fall straight through to its built-in list.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_CONFIG_DIR = Path(tempfile.mkdtemp(prefix="thermal-annotation-tests-"))
os.environ["THERMAL_ANNOTATION_CONFIG_DIR"] = str(_CONFIG_DIR)
os.environ.setdefault("SYLO_API_URL", "http://127.0.0.1:1")

# Import the app package from the repo root whether or not it is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# onnxruntime's native extension will not import once Qt is loaded (see
# ai/runtime.py) - the app hits this too, and main.py solves it the same way.
# Without this, whichever test touches Qt first breaks every later model test.
from annotation_tool.ai import runtime as _ai_runtime  # noqa: E402

_ai_runtime.preload()

# Same constraint, same reason: the model-parity tests compare against torch,
# which also refuses to load after Qt. It is training-only, so its absence is
# fine - those tests skip.
try:  # noqa: SIM105
    import torch  # noqa: F401
except Exception:  # noqa: BLE001
    pass

# One full QApplication for the whole run, created after the imports above.
# Tests that only need an event loop ask for QCoreApplication.instance(), and
# get this one; if a bare QCoreApplication came first, the widget tests
# (test_shortcuts.py drives the real annotation screen) could not run at all.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PyQt5.QtWidgets import QApplication

    _QAPP = QApplication.instance() or QApplication([])
except Exception:  # noqa: BLE001 - no PyQt5: the Qt tests skip themselves
    _QAPP = None
