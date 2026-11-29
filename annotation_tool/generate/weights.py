"""Resolve the bundled YOLO-OBB module-detection weights (PyInstaller-aware)."""

from __future__ import annotations

import sys
from pathlib import Path

# File name of the bundled default detection model (yolo11s-obb @ 1024px, ~75 MB).
DEFAULT_WEIGHTS_NAME = "pv_s1024.pt"
# File name of the bundled anomaly classifier (YOLO-cls exported to ONNX, ~6 MB).
# The app runs onnxruntime, not torch - see ai/classifier.py. The matching .pt
# stays in the repo as the training checkpoint but is not shipped.
DEFAULT_CLASSIFIER_NAME = "anomaly_clf.onnx"
# The torch checkpoint the ONNX was exported from. The app cannot run it, but
# ultralytics fine-tunes from it ("Fine-tune bundled classifier" in the training
# screen), and that runs in a `uv run` subprocess which can. 3MB, so it ships.
DEFAULT_CLASSIFIER_CHECKPOINT_NAME = "anomaly_clf.pt"


def _candidate_dirs() -> list[Path]:
    """Every place a bundled model may live, best first.

    Model weights are ~80 MB, so they ship in the frozen runtime layer, not in
    the app layer that updates over the network. The app layer therefore has an
    empty (or absent) models/ dir and the weights are found next to the frozen
    executable instead. A source checkout keeps them in the package.
    """
    dirs = [Path(__file__).resolve().parent.parent]  # annotation_tool/ in this layer

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        # The spec bundles them under annotation_tool/models/; the bare root is
        # kept as a fallback for older bundles that flattened the layout.
        dirs.extend([Path(meipass) / "annotation_tool", Path(meipass)])
    return dirs


def _find_model(name: str) -> Path:
    for base in _candidate_dirs():
        candidate = base / "models" / name
        if candidate.is_file():
            return candidate
    # Nothing found: hand back the in-layer path so error messages name a
    # sensible location rather than a temp dir.
    return _candidate_dirs()[0] / "models" / name


def _base_dir() -> Path:
    """Root that holds models/. Kept for callers outside this module."""
    return _candidate_dirs()[0]


def default_weights() -> Path:
    """Absolute path to the bundled default weights, or best guess if missing."""
    return _find_model(DEFAULT_WEIGHTS_NAME)


def weights_available() -> bool:
    return default_weights().is_file()


def default_classifier() -> Path:
    """Absolute path to the bundled anomaly classifier (may not exist)."""
    return _find_model(DEFAULT_CLASSIFIER_NAME)


def classifier_available() -> bool:
    return default_classifier().is_file()


def default_classifier_checkpoint() -> Path:
    """The bundled .pt, for fine-tuning. Not loadable by the app itself."""
    return _find_model(DEFAULT_CLASSIFIER_CHECKPOINT_NAME)


def resolve_classifier(model_path: str | None) -> str:
    """Prefer a valid user-set classifier path; else fall back to the bundled one.

    Returns the path to use (may be ""), so callers can load whichever exists.
    """
    if model_path and Path(model_path).is_file():
        return model_path
    bundled = default_classifier()
    return str(bundled) if bundled.is_file() else (model_path or "")


def resolve_hotspot_classifier(model_path: str | None) -> str:
    """Return a valid user-set hotspot-classifier path, or "" if unset/missing.

    No bundled default — this is a CPU-only, non-YOLO tabular classifier the
    user trains themselves with train_hotspot.py, then converts to .npz with
    tools/export_models.py (see ai/hotspot_classifier.py).
    """
    if model_path and Path(model_path).is_file():
        return model_path
    return ""


def resolve_detector(model_path: str | None) -> str:
    """Prefer a valid user-set module-detector path; else fall back to the
    bundled YOLO-OBB weights. Distinct from `resolve_classifier` — the
    detector locates modules for shapefile generation, the classifier tags
    anomalies on already-annotated panels.

    Returns the path to use (may be ""), so callers can load whichever exists.
    """
    if model_path and Path(model_path).is_file():
        return model_path
    bundled = default_weights()
    return str(bundled) if bundled.is_file() else (model_path or "")
