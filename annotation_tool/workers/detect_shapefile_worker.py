"""Background QThread that runs YOLO-OBB module detection to build a shapefile
from an existing image folder + cameras.xml + DEM (no photogrammetry stage —
used when the user already has cameras/DEM but is missing the shapefile).

GPU-only: detection always runs in the isolated CUDA subprocess (same path
pipeline.py uses for stage 3). There is no CPU fallback here — CPU inference on
a full image folder is impractically slow, so a missing GPU is reported to the
caller instead of silently downgrading.
"""

from __future__ import annotations

from PyQt5.QtCore import QThread, pyqtSignal


class DetectShapefileWorker(QThread):
    progress = pyqtSignal(int, str)      # 0-100, detail text
    finished_ok = pyqtSignal(str, int)   # out path, module count
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, weights, images, cameras, dem, out, parent=None):
        super().__init__(parent)
        self._weights = weights
        self._images = images
        self._cameras = cameras
        self._dem = dem
        self._out = out
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        from annotation_tool.data.preferences import prefs
        from annotation_tool.generate import pipeline

        if not pipeline.gpu_detect_available():
            self.failed.emit(
                "No GPU detected (requires an NVIDIA GPU + 'uv' on PATH). "
                "Shapefile generation requires GPU inference — aborting."
            )
            return

        cb = pipeline.Callbacks(
            progress=lambda pct, detail, eta: self.progress.emit(pct, detail),
            log=lambda line: None,
            should_cancel=lambda: self._cancel,
        )
        try:
            n = pipeline._run_detect_subprocess(
                weights=self._weights, images=self._images, cameras=self._cameras,
                dem=self._dem, out=self._out, conf=prefs.get("detector_conf"), imgsz=1024,
                reuse=False, cb=cb,
            )
        except pipeline.Cancelled:
            self.cancelled.emit()
            return
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f"GPU detection failed: {e}")
            return
        self.finished_ok.emit(str(self._out), n)
