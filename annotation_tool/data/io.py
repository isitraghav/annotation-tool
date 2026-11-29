"""Crash-safe file writes.

Every persisted file in this app - the session, the GeoJSON report, the CSV,
preferences, the recent list - used to be written by truncating the target and
streaming into it. Autosave fires every couple of seconds while an operator
marks modules, so any crash, power cut or OneDrive lock landing inside that
window left a truncated file: a whole day of annotation gone, with the
half-written file looking like a valid session on the next launch.

Writing to a sibling temp file and renaming it over the target closes that
window. ``os.replace`` is atomic on both Windows and POSIX, so a reader sees
either the whole old file or the whole new one, never a partial write.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class SaveError(OSError):
    """A write that did not land. Callers must surface this, never swallow it."""


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write ``text`` to ``path`` atomically. Raises SaveError on failure."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding=encoding, newline="") as handle:
            handle.write(text)
            handle.flush()
            # fsync so the rename cannot be reordered ahead of the data on a
            # power cut - the whole point of the temp file otherwise evaporates.
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise SaveError(f"Could not write {path.name}: {exc}") from exc


def atomic_write_json(path: Path, data: Any, indent: int | None = 2) -> None:
    """Serialize ``data`` and write it atomically. Raises SaveError on failure."""
    try:
        text = json.dumps(data, indent=indent)
    except (TypeError, ValueError) as exc:
        raise SaveError(f"Could not serialize {Path(path).name}: {exc}") from exc
    atomic_write_text(path, text)


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Binary sibling of atomic_write_text (projection cache pickles)."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise SaveError(f"Could not write {path.name}: {exc}") from exc
