"""ONNX classification wrapper for per-module anomaly prediction.

    clf = ModuleClassifier()
    ok, err = clf.load("path/to/anomaly_clf.onnx")
    if ok:
        results = clf.classify_modules(gray_frame, {shp_idx: poly_px, ...})
        # results: {shp_idx: (anomaly_name_or_None, confidence)}

Runs on onnxruntime rather than ultralytics+torch. The model is a YOLO11n-cls
at 64x64 - three megabytes of weights that used to drag a gigabyte of PyTorch
into the shipped bundle. The scan stays in-process, instant, and working on a
disconnected site, which a `uv run` subprocess could not promise.

onnxruntime shares torch's Windows quirk: its native extension will not import
once Qt is loaded, so it must be imported first. main.py does that through
ai/runtime.preload(); ``load()`` below only ever reaches an already-imported
module. Do not "fix" the import by moving it to the top of this file - this
module is imported from Qt screens, which is exactly too late.

Preprocessing matches ultralytics' own classify transform exactly: bilinear
resize to the model's input size, scale to [0, 1], CHW, RGB. Ultralytics'
DEFAULT_MEAN/DEFAULT_STD for classification are (0,0,0)/(1,1,1), so there is
no further normalization to mirror. tests/test_onnx_parity.py pins this
against the original .pt.

A ``.pt`` checkpoint is accepted too - ai/checkpoint_convert.py exports it to
ONNX once and caches the result beside it, so a model straight out of training
can be selected without a manual conversion step.

Class names ride inside the ONNX file's metadata (ultralytics writes them
there on export) and are normalized back to app anomaly names via
``classes.normalize_to_anomaly``; the Normal class resolves to ``None`` so
callers leave those modules unmarked.
"""

from __future__ import annotations

import ast
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from annotation_tool.ai import classes
from annotation_tool.ai.preprocess import DEFAULT_IMGSZ, crop_module_rgb


def _read_class_names(session) -> dict[int, str]:
    """Pull the {index: name} map ultralytics stamps into the ONNX metadata."""
    raw = session.get_modelmeta().custom_metadata_map.get("names")
    if not raw:
        raise ValueError("ONNX model has no 'names' metadata - re-export it")
    # literal_eval, not eval: the value is a dict repr written by the exporter,
    # but it is still data read off a file the app did not necessarily produce.
    names = ast.literal_eval(raw)
    return {int(k): str(v) for k, v in names.items()}


class ModuleClassifier:
    """Wraps an ONNX YOLO-cls model; classifies individual module crops."""

    def __init__(self):
        self._session = None
        self._names: dict[int, str] = {}
        self._input_name = ""
        self._imgsz = DEFAULT_IMGSZ

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def load(self, model_path: str) -> tuple[bool, str]:
        """Load (or reload) the classification model. Returns (ok, error)."""
        if not model_path:
            self._session = None
            return False, "No model path provided"
        p = Path(model_path)
        if not p.exists():
            self._session = None
            return False, f"Model file not found: {p}"
        if p.suffix.lower() == ".pt":
            # A freshly trained checkpoint: convert once, cached beside it.
            # See ai/checkpoint_convert.py for why this is a subprocess.
            from annotation_tool.ai.checkpoint_convert import CLASSIFIER, ensure_converted
            converted, err = ensure_converted(p, CLASSIFIER)
            if converted is None:
                self._session = None
                return False, err
            p = converted
        elif p.suffix.lower() != ".onnx":
            self._session = None
            return False, (
                f"{p.name} is not an ONNX model or a .pt checkpoint. The app "
                "loads .onnx; convert with tools/export_models.py.")
        try:
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(p), providers=["CPUExecutionProvider"])
            self._names = _read_class_names(session)
            self._input_name = session.get_inputs()[0].name
            shape = session.get_inputs()[0].shape
            # Exported with a dynamic batch axis, so only H/W are concrete.
            side = shape[-1]
            self._imgsz = int(side) if isinstance(side, int) else DEFAULT_IMGSZ
            self._session = session
            return True, ""
        except Exception as e:
            self._session = None
            print("[ModuleClassifier.load] failed:")
            traceback.print_exc()
            return False, f"{type(e).__name__}: {e}"

    def _to_tensor(self, crops: list[Image.Image]) -> np.ndarray:
        """(N, 3, imgsz, imgsz) float32 in [0, 1], matching the export."""
        size = (self._imgsz, self._imgsz)
        stack = np.stack([
            np.asarray(c.resize(size, Image.BILINEAR), dtype=np.float32)
            for c in crops
        ])
        return np.ascontiguousarray(stack.transpose(0, 3, 1, 2) / 255.0)

    def classify_modules(
        self,
        gray,
        poly_by_idx: dict,
        conf: float = classes.DEFAULT_CONF,
        imgsz: int | None = None,
        batch: int = 64,
        device: str | None = None,
    ) -> dict:
        """Classify every module polygon against one grayscale frame.

        Args:
            gray:         thermal grayscale ('L') frame.
            poly_by_idx:  {shp_index: [[x, y], ...] pixel polygon}.
            conf:         minimum confidence to report a non-Normal anomaly.
            imgsz:        ignored; the ONNX graph fixes its own input size.
            batch:        crops per inference call.
            device:       ignored; inference is CPU (a 3MB model at 64px).

        Returns ``{shp_index: (anomaly_name | None, confidence)}`` only for
        modules predicted anomalous above ``conf``. Normal / low-confidence /
        un-croppable modules are omitted.
        """
        if not self._session or not poly_by_idx:
            return {}

        indices: list = []
        crops: list = []
        for idx, poly in poly_by_idx.items():
            crop = crop_module_rgb(gray, poly)
            if crop is None:
                continue
            indices.append(idx)
            crops.append(crop)

        out: dict = {}
        for start in range(0, len(crops), batch):
            chunk = crops[start:start + batch]
            chunk_idx = indices[start:start + batch]
            try:
                logits = self._session.run(
                    None, {self._input_name: self._to_tensor(chunk)})[0]
            except Exception:
                print("[ModuleClassifier.classify_modules] inference failed:")
                traceback.print_exc()
                continue
            for shp_idx, row in zip(chunk_idx, np.asarray(logits)):
                top = int(np.argmax(row))
                anomaly = classes.normalize_to_anomaly(self._names.get(top, ""))
                score = float(row[top])
                if anomaly is None or score < conf:
                    continue
                out[shp_idx] = (anomaly, score)
        return out
