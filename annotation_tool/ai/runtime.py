"""Load the inference runtime, before Qt and before anything else needs it.

Two separate Windows problems, both of which end in the same unhelpful message:

    ImportError: DLL load failed while importing onnxruntime_pybind11_state:
    A dynamic link library (DLL) initialization routine failed.

1. **Import order.** Importing onnxruntime *after* PyQt5 has initialized fails.
   This is the same loader conflict that used to hit torch's c10.dll with
   WinError 1114, and it has the same and only reliable fix: get the native
   extension loaded first, before Qt's DLLs are in the process. Registering
   onnxruntime's DLL directory afterwards does not help - measured.

2. **The frozen bundle.** Inside a PyInstaller build, onnxruntime's extension
   module is loaded by PyInstaller's own importer rather than CPython's, and it
   does not get the "look next to the .pyd" search behaviour that would
   otherwise find ``onnxruntime.dll`` sitting beside it. The DLLs are present
   and correct - they load fine from a plain interpreter with that directory on
   the search path - so the fix is to put it on the search path and load the
   core library explicitly before importing the package.

Once imported it keeps working normally for the rest of the process, including
inside Qt callbacks. This is cheap - onnxruntime is ~15MB, where the torch
preload it replaced was most of a gigabyte.

Optional by design: if it cannot load, the app still runs, just without the AI
scans. ``available()`` reports which of the two it is, and
``ThermalAnnotationTool.exe --selftest`` is what catches a regression here
before a build ships.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ERROR: str | None = None
_LOADED = False
_NOTES: list[str] = []


def _note(line: str) -> None:
    _NOTES.append(line)


def _bundled_capi_dir() -> Path | None:
    """Where the frozen build puts onnxruntime's native libraries."""
    meipass = getattr(sys, "_MEIPASS", None)
    if not meipass:
        return None
    capi = Path(meipass) / "onnxruntime" / "capi"
    return capi if capi.is_dir() else None


def _prepare_frozen_dll_search() -> None:
    """Make onnxruntime's own DLLs findable inside a PyInstaller bundle.

    No-op outside a frozen build, where the normal import machinery already
    handles this.
    """
    capi = _bundled_capi_dir()
    if capi is None or sys.platform != "win32":
        return

    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(capi))
        except OSError:
            pass

    # Load the core library by absolute path before the extension module asks
    # for it by name. Once it is in the process, the extension's own import
    # resolves against the already-loaded copy.
    core = capi / "onnxruntime.dll"
    if not core.is_file():
        _note(f"onnxruntime.dll not found in {capi}")
        return
    import ctypes

    try:
        ctypes.WinDLL(str(core))
    except OSError as exc:
        # Worth reporting: if the core library itself will not load, the
        # extension module's failure below is a consequence, not the cause.
        _note(f"could not load {core.name}: winerror={exc.winerror} {exc}")


def preload() -> bool:
    """Import onnxruntime now. Returns True if it is usable. Idempotent."""
    global _ERROR, _LOADED
    if _LOADED or _ERROR is not None:
        return _LOADED
    try:
        _prepare_frozen_dll_search()
        import onnxruntime  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - any load failure is the same story
        _ERROR = "; ".join([*_NOTES, str(exc)])
        return False
    _LOADED = True
    return True


def available() -> bool:
    return _LOADED


def error() -> str | None:
    """Why the runtime is unavailable, or None if it loaded (or wasn't tried)."""
    return _ERROR
