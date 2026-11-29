"""Caching rules for .pt -> runtime-format conversion.

The conversion itself needs uv + torch and takes minutes; what is worth pinning
is when it is skipped. A stale cache that looks current would silently keep
running the previous model after a retrain.
"""

import os

from annotation_tool.ai import checkpoint_convert as cc


def _touch(path, content=b"x", mtime=None):
    path.write_bytes(content)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def test_converted_path_sits_beside_the_checkpoint(tmp_path):
    pt = tmp_path / "anomaly_clf.pt"
    assert cc.converted_path(pt, cc.CLASSIFIER) == tmp_path / "anomaly_clf.onnx"
    assert cc.converted_path(pt, cc.HOTSPOT) == tmp_path / "anomaly_clf.npz"


def test_missing_or_stale_output_needs_conversion(tmp_path):
    pt = _touch(tmp_path / "m.pt", mtime=2000)
    assert cc.needs_conversion(pt, cc.CLASSIFIER)

    stale = _touch(tmp_path / "m.onnx", mtime=1000)   # exported before a retrain
    assert cc.needs_conversion(pt, cc.CLASSIFIER)

    _touch(stale, mtime=2000)
    assert not cc.needs_conversion(pt, cc.CLASSIFIER)


def test_a_matching_sidecar_hash_beats_an_older_timestamp(tmp_path):
    """git does not preserve mtimes: a shipped pair must not look stale on a
    fresh clone, or the first model load overwrites a shipped artifact."""
    import hashlib
    import json

    pt = _touch(tmp_path / "m.pt", content=b"checkpoint bytes", mtime=2000)
    onnx = _touch(tmp_path / "m.onnx", mtime=1000)
    assert cc.needs_conversion(pt, cc.CLASSIFIER)

    (tmp_path / "m.json").write_text(json.dumps({
        "source_sha256": hashlib.sha256(b"checkpoint bytes").hexdigest()}))
    assert not cc.needs_conversion(pt, cc.CLASSIFIER)

    # A sidecar left over from a previous checkpoint must not vouch for this one.
    (tmp_path / "m.json").write_text(json.dumps({"source_sha256": "0" * 64}))
    assert cc.needs_conversion(pt, cc.CLASSIFIER)


def test_already_converted_paths_are_left_alone(tmp_path):
    assert not cc.needs_conversion(tmp_path / "m.onnx", cc.CLASSIFIER)
    assert not cc.needs_conversion(tmp_path / "m.npz", cc.HOTSPOT)


def test_ensure_converted_returns_the_cache_without_running_anything(tmp_path, monkeypatch):
    pt = _touch(tmp_path / "m.pt", mtime=1000)
    onnx = _touch(tmp_path / "m.onnx", mtime=1000)

    def _boom(*a, **k):
        raise AssertionError("should not spawn the exporter for a current cache")

    monkeypatch.setattr(cc.subprocess, "Popen", _boom)
    assert cc.ensure_converted(pt, cc.CLASSIFIER) == (onnx, "")


def test_missing_checkpoint_is_an_error_not_a_conversion(tmp_path, monkeypatch):
    monkeypatch.setattr(cc.subprocess, "Popen",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("spawned")))
    out, err = cc.ensure_converted(tmp_path / "gone.pt", cc.CLASSIFIER)
    assert out is None and "not found" in err
