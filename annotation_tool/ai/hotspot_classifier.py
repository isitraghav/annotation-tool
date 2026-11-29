"""Tabular (non-YOLO) anomaly classifier: a tiny MLP over hotspot_features.

    clf = HotspotClassifier()
    ok, err = clf.load("path/to/hotspot_model.npz")
    if ok:
        results = clf.classify_modules(thermal_celsius_array, {shp_idx: poly_px, ...})
        # results: {shp_idx: (anomaly_name, confidence)}

Trained on GPU (train_hotspot.py, hard-requires CUDA) and saved as a torch
checkpoint; ``tools/export_models.py`` flattens that into the .npz this reads.
``load()`` also accepts the ``.pt`` directly and runs that conversion itself
(ai/checkpoint_convert.py), caching the .npz beside the checkpoint.
The network is ~5k parameters, so inference is three numpy matrix multiplies -
see ai/hotspot_model.forward_numpy. Loading torch to run it would cost the
shipped app a gigabyte for arithmetic numpy already does.

Same predict-batch/return shape as ai/classifier.py's ModuleClassifier so
callers can treat the two interchangeably as independent diagnostic signals.
"""

from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np

from annotation_tool.ai import classes
from annotation_tool.ai.hotspot_features import (
    FEATURE_NAMES, batch_crop_and_baseline, features_from_crop,
)
from annotation_tool.ai.hotspot_model import LAYER_KEYS, forward_numpy, softmax


class HotspotClassifier:
    """Wraps the npz bundle written by tools/export_models.py."""

    def __init__(self):
        self._weights: dict[str, np.ndarray] | None = None
        self._classes: list[str] = []
        self._feat_mean = None
        self._feat_std = None

    @property
    def is_loaded(self) -> bool:
        return self._weights is not None

    def load(self, model_path: str) -> tuple[bool, str]:
        """Load (or reload) the model bundle. Returns (ok, error)."""
        if not model_path:
            self._weights = None
            return False, "No model path provided"
        p = Path(model_path)
        if not p.exists():
            self._weights = None
            return False, f"Model file not found: {p}"
        if p.suffix.lower() == ".pt":
            # The train_hotspot.py checkpoint itself: flatten it to .npz once,
            # cached beside it. See ai/checkpoint_convert.py.
            from annotation_tool.ai.checkpoint_convert import HOTSPOT, ensure_converted
            converted, err = ensure_converted(p, HOTSPOT)
            if converted is None:
                self._weights = None
                return False, err
            p = converted
        elif p.suffix.lower() != ".npz":
            self._weights = None
            return False, (
                f"{p.name} is not an exported hotspot model or a .pt checkpoint. "
                "Convert with tools/export_models.py.")
        try:
            bundle = np.load(p, allow_pickle=True)

            # Feature columns are positional: a model trained on a different
            # feature set would be read column-by-column against the wrong
            # meanings and quietly produce nonsense, so mismatch is fatal.
            saved_features = [str(n) for n in bundle["feature_names"]]
            if saved_features != list(FEATURE_NAMES):
                self._weights = None
                return False, (
                    "Model's feature columns don't match the app's current "
                    "hotspot_features.FEATURE_NAMES — retrain with train_hotspot.py.")

            weights = {
                key[2:]: bundle[key].astype(np.float32)
                for key in bundle.files if key.startswith("w_")
            }
            missing = [
                f"{layer}.{part}"
                for layer in LAYER_KEYS for part in ("weight", "bias")
                if f"{layer}.{part}" not in weights
            ]
            if missing:
                self._weights = None
                return False, f"Model is missing layers: {', '.join(missing)}"

            self._classes = [str(c) for c in bundle["classes"]]
            self._feat_mean = bundle["feat_mean"].astype(np.float32)
            self._feat_std = bundle["feat_std"].astype(np.float32)
            # A zero-variance column would divide by zero and poison every
            # prediction with inf; treat a constant feature as already centred.
            self._feat_std = np.where(self._feat_std == 0, 1.0, self._feat_std)
            self._weights = weights
            return True, ""
        except Exception as e:
            self._weights = None
            print("[HotspotClassifier.load] failed:")
            traceback.print_exc()
            return False, f"{type(e).__name__}: {e}"

    def classify_modules(
        self,
        thermal,
        poly_by_idx: dict,
        conf: float = classes.DEFAULT_CONF,
    ) -> dict:
        """Classify every module polygon against one raw (Celsius) thermal frame.

        Args:
            thermal:      2D numpy array of absolute temperatures (deg C).
            poly_by_idx:  {shp_index: [[x, y], ...] pixel polygon}.
            conf:         minimum confidence to report a non-Normal anomaly.

        Returns ``{shp_index: (anomaly_name, confidence)}`` only for modules
        predicted anomalous above ``conf``. Normal / low-confidence /
        uncroppable modules are omitted.
        """
        if self._weights is None or not poly_by_idx:
            return {}

        # Crop+mask every module once and compute the array-wide baseline
        # (over every module in view, not just the suspect one — so
        # rel_mean_t/rel_peak_t can tell "hotter than its neighbors" apart
        # from "hotter than a summer afternoon", see hotspot_features.py) in
        # the same pass, instead of cropping once for the baseline and again
        # per module for its own features.
        cropped, baseline = batch_crop_and_baseline(thermal, poly_by_idx)

        indices: list = []
        rows: list = []
        for idx, (crop, mask) in cropped.items():
            feats = features_from_crop(crop, mask, baseline_mean_t=baseline)
            if feats is None:
                continue
            indices.append(idx)
            rows.append(feats)
        if not rows:
            return {}

        try:
            x = (np.asarray(rows, dtype=np.float32) - self._feat_mean) / self._feat_std
            probs = softmax(forward_numpy(self._weights, x))
        except Exception:
            print("[HotspotClassifier.classify_modules] inference failed:")
            traceback.print_exc()
            return {}

        out: dict = {}
        for shp_idx, row_probs in zip(indices, probs):
            top_i = int(row_probs.argmax())
            score = float(row_probs[top_i])
            anomaly = classes.normalize_to_anomaly(self._classes[top_i])
            if anomaly is None or score < conf:
                continue
            out[shp_idx] = (anomaly, score)
        return out
