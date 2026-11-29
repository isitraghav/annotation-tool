"""The shipped models must predict what the training checkpoints predict.

Inference moved off PyTorch: the image classifier runs through onnxruntime and
the hotspot MLP through numpy. Both are re-implementations of somebody else's
arithmetic, and a mistake in either would not raise - it would just mark the
wrong modules. These tests compare the shipped path against the original torch
one wherever torch is installed (the training environment, and CI), and check
the parts that need no torch everywhere.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ONNX_MODEL = ROOT / "annotation_tool" / "models" / "anomaly_clf.onnx"
PT_MODEL = ROOT / "annotation_tool" / "models" / "anomaly_clf.pt"


def _crops(n: int = 8):
    from PIL import Image

    rng = np.random.default_rng(0)
    return [
        Image.fromarray(rng.integers(0, 256, (80, 80, 3), dtype=np.uint8), "RGB")
        for _ in range(n)
    ]


def _loaded_classifier():
    pytest.importorskip("onnxruntime")
    if not ONNX_MODEL.exists():
        pytest.skip("bundled ONNX classifier not present")
    from annotation_tool.ai.classifier import ModuleClassifier

    clf = ModuleClassifier()
    ok, err = clf.load(str(ONNX_MODEL))
    assert ok, err
    return clf


def test_classifier_loads_and_reports_its_classes() -> None:
    clf = _loaded_classifier()
    assert clf.is_loaded
    # Names come out of the ONNX metadata; without them every prediction would
    # resolve to the wrong anomaly.
    assert clf._names, "ONNX model carries no class names"
    assert "Normal" in clf._names.values()


def test_classifier_loads_a_pt_through_its_converted_sibling(tmp_path) -> None:
    """A .pt is accepted by resolving to the .onnx cached beside it.

    Copied into tmp_path rather than pointed at the repo's own pair: git does
    not preserve mtimes, so on a fresh clone the bundled .onnx can look older
    than its .pt and this would spawn a real (minutes-long) conversion.
    """
    pytest.importorskip("onnxruntime")
    if not PT_MODEL.exists() or not ONNX_MODEL.exists():
        pytest.skip("bundled model pair not present")
    from annotation_tool.ai.classifier import ModuleClassifier

    pt = tmp_path / "clf.pt"
    onnx = tmp_path / "clf.onnx"
    pt.write_bytes(PT_MODEL.read_bytes())
    onnx.write_bytes(ONNX_MODEL.read_bytes())
    os.utime(onnx, (os.path.getmtime(pt), os.path.getmtime(pt)))

    clf = ModuleClassifier()
    ok, err = clf.load(str(pt))
    assert ok, err
    assert clf._names, "loaded model carries no class names"


def test_classifier_rejects_an_unknown_extension(tmp_path) -> None:
    """Anything that is neither a runtime model nor a checkpoint must say so,
    rather than failing further in with a confusing onnxruntime error."""
    from annotation_tool.ai.classifier import ModuleClassifier

    bogus = tmp_path / "weights.bin"
    bogus.write_bytes(b"not a model")
    ok, err = ModuleClassifier().load(str(bogus))
    assert not ok
    assert ".onnx" in err


def test_classifier_outputs_are_probabilities() -> None:
    clf = _loaded_classifier()
    probs = clf._session.run(None, {clf._input_name: clf._to_tensor(_crops())})[0]
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert (probs >= 0).all()


def test_classifier_matches_the_pytorch_checkpoint() -> None:
    """The differential test: same crops, same probabilities as ultralytics."""
    pytest.importorskip("torch", reason="training-only")
    ultralytics = pytest.importorskip("ultralytics", reason="training-only")
    if not PT_MODEL.exists():
        pytest.skip("training checkpoint not present")

    clf = _loaded_classifier()
    crops = _crops()
    reference = np.stack([
        r.probs.data.numpy()
        for r in ultralytics.YOLO(str(PT_MODEL)).predict(
            crops, imgsz=clf._imgsz, device="cpu", verbose=False)
    ])
    got = clf._session.run(None, {clf._input_name: clf._to_tensor(crops)})[0]

    assert (reference.argmax(1) == got.argmax(1)).all()
    assert np.abs(reference - got).max() < 1e-5


def test_hotspot_forward_matches_torch() -> None:
    """The numpy MLP must be the same function as the nn.Sequential it replaced."""
    torch = pytest.importorskip("torch", reason="training-only")
    from annotation_tool.ai.hotspot_model import LAYER_KEYS, build_mlp, forward_numpy

    torch.manual_seed(0)
    model = build_mlp(15, 5, hidden=64).eval()
    weights = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    assert set(weights) == {f"{k}.{p}" for k in LAYER_KEYS for p in ("weight", "bias")}

    x = np.random.default_rng(1).normal(size=(11, 15)).astype(np.float32)
    with torch.no_grad():
        reference = model(torch.from_numpy(x)).numpy()
    assert np.abs(reference - forward_numpy(weights, x)).max() < 1e-5


def test_softmax_is_stable_on_large_logits() -> None:
    """Un-shifted exp() overflows to nan here, which would silently drop every
    prediction in the batch below the confidence threshold."""
    from annotation_tool.ai.hotspot_model import softmax

    probs = softmax(np.array([[1000.0, 999.0, 0.0], [-1000.0, -1000.0, -1000.0]]))
    assert np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_hotspot_rejects_a_torch_checkpoint(tmp_path: Path) -> None:
    from annotation_tool.ai.hotspot_classifier import HotspotClassifier

    fake = tmp_path / "hotspot_model.pt"
    fake.write_bytes(b"not really a checkpoint")
    ok, err = HotspotClassifier().load(str(fake))
    assert not ok
    assert "export_models.py" in err


def test_hotspot_rejects_mismatched_feature_columns(tmp_path: Path) -> None:
    """Features are positional; a model trained on a different set would be
    read against the wrong meanings rather than failing."""
    from annotation_tool.ai.hotspot_classifier import HotspotClassifier

    bad = tmp_path / "hotspot_model.npz"
    np.savez(
        bad,
        w_0=np.zeros((4, 2), np.float32), w_1=np.zeros(4, np.float32),
        feat_mean=np.zeros(2, np.float32), feat_std=np.ones(2, np.float32),
        feature_names=np.asarray(["delta_t", "mean_t"], dtype=object),
        classes=np.asarray(["Normal"], dtype=object),
    )
    ok, err = HotspotClassifier().load(str(bad))
    assert not ok
    assert "feature columns" in err


def test_shipped_model_matches_its_checkpoint() -> None:
    """The ONNX the app loads must be the export of the .pt beside it.

    Retraining and forgetting to re-export leaves a stale model shipping under
    a fresh version number, which nothing else would notice. CI runs the same
    comparison; this is here so it fails before the push too.
    """
    import hashlib
    import json

    sidecar = ONNX_MODEL.with_suffix(".json")
    if not (sidecar.exists() and PT_MODEL.exists()):
        pytest.skip("model or sidecar not present")

    recorded = json.loads(sidecar.read_text())["source_sha256"]
    actual = hashlib.sha256(PT_MODEL.read_bytes()).hexdigest()
    assert recorded == actual, (
        "anomaly_clf.pt has changed since anomaly_clf.onnx was exported. "
        "Re-run: uv run tools/export_models.py"
    )
