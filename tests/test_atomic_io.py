"""A save either lands whole or leaves the previous file untouched.

The failure this guards against is the one that costs a day of fieldwork: the
autosave fires every couple of seconds, and the old truncate-then-write left a
window where a crash or a locked file produced a half-written session that the
next launch happily loaded as valid.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from annotation_tool.data.io import SaveError, atomic_write_bytes, atomic_write_json, atomic_write_text


def test_write_creates_file_and_parent(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "session.json"
    atomic_write_json(target, {"annotations": [1, 2, 3]})
    assert json.loads(target.read_text()) == {"annotations": [1, 2, 3]}


def test_overwrite_replaces_content(tmp_path: Path) -> None:
    target = tmp_path / "report.geojson"
    atomic_write_text(target, "first")
    atomic_write_text(target, "second")
    assert target.read_text() == "second"


def test_no_temp_files_left_behind(tmp_path: Path) -> None:
    target = tmp_path / "report.csv"
    atomic_write_text(target, "a,b,c")
    assert [p.name for p in tmp_path.iterdir()] == ["report.csv"]


def test_failed_serialization_leaves_previous_file_intact(tmp_path: Path) -> None:
    target = tmp_path / "session.json"
    atomic_write_json(target, {"good": True})
    with pytest.raises(SaveError):
        atomic_write_json(target, {"bad": object()})
    # The point of the whole module: a failed save is a no-op, never a
    # truncated file.
    assert json.loads(target.read_text()) == {"good": True}
    assert list(tmp_path.iterdir()) == [target]


def test_failed_write_leaves_previous_file_intact(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "session.json"
    atomic_write_json(target, {"good": True})
    # A directory where the temp file needs to go: the write fails, the old
    # content survives.
    (target.parent / f".{target.name}.tmp").mkdir()
    with pytest.raises(SaveError):
        atomic_write_json(target, {"replacement": True})
    assert json.loads(target.read_text()) == {"good": True}


def test_bytes_roundtrip(tmp_path: Path) -> None:
    target = tmp_path / "cache.pkl"
    atomic_write_bytes(target, b"\x00\x01\x02binary")
    assert target.read_bytes() == b"\x00\x01\x02binary"
