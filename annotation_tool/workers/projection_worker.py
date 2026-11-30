"""Background QThread for per-image polygon projection."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from annotation_tool.data.projection_cache import ProjectionCache


def _intr_wh_for_image(project, image_path: Path) -> tuple[int, int] | None:
    model = getattr(project, "model", None)
    if model is None:
        return None
    pose = model.cameras.get(image_path.stem)
    if pose is None:
        return None
    intr = model.sensors.get(pose.sensor_id)
    if intr is None:
        return None
    return (intr.width, intr.height)


class ProjectionWorker(QThread):
    """Projects shapefile polygons onto a single image in a background thread.

    Emits finished(stem, pixel_dict, delta_t_dict) when done,
    or error(stem, message) on failure.
    """

    finished = pyqtSignal(str, dict, dict)
    error = pyqtSignal(str, str)

    def __init__(self, image_path: Path, cache: ProjectionCache, parent=None):
        super().__init__(parent)
        self._image_path = image_path
        self._cache = cache

    def run(self):
        stem = self._image_path.stem
        try:
            cached = self._cache.get(stem)
            if cached is not None:
                pixel_dict, delta_t_dict = cached
                # Retry any panels missing delta_t (thermal only; handles partial SDK failures)
                is_thermal = getattr(self._cache._project, "image_type", "thermal") == "thermal"
                missing = {
                    idx: c for idx, c in pixel_dict.items() if idx not in delta_t_dict
                } if is_thermal else {}
                if missing:
                    try:
                        from annotation_tool.data.projection_cache import _compute_delta_t
                        intr_wh = _intr_wh_for_image(self._cache._project, self._image_path)
                        _compute_delta_t(
                            self._image_path, missing, delta_t_dict,
                            getattr(self._cache._project, "drone_model", "M3T"),
                            intr_wh,
                        )
                        self._cache.put(stem, pixel_dict, delta_t_dict)
                    except Exception as e:
                        print(f"delta_t retry failed for {stem}: {e}")
            else:
                pixel_dict, delta_t_dict = self._cache.get_or_compute(self._image_path)
            self.finished.emit(stem, pixel_dict, delta_t_dict)
        except Exception as e:
            self.error.emit(stem, str(e))


class ProjectionPrefetcher:
    """Projects the photos around the current one in the background, nearest
    first, so stepping through a folder rarely waits on a projection.

    One daemon thread works through the latest window; navigating replaces the
    queue (the photo it is busy with finishes and is cached). The cache's
    in-flight markers make it safe to race the on-screen ProjectionWorker for the
    same photo: whichever starts second just waits for the first.
    """

    def __init__(self, cache: ProjectionCache):
        import threading
        self._cache = cache
        self._queue: list[Path] = []
        self._cv = threading.Condition()
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="projection-prefetch", daemon=True)
        self._thread.start()

    def set_window(self, paths: list[Path]) -> None:
        """Replace the queue with ``paths`` (already nearest-first)."""
        with self._cv:
            self._queue = [p for p in paths if not self._cache.is_cached(p.stem)]
            self._cv.notify()

    def stop(self, timeout: float = 2.0) -> None:
        with self._cv:
            self._stopped = True
            self._queue = []
            self._cv.notify()
        self._thread.join(timeout)

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._stopped:
                    self._cv.wait()
                if self._stopped:
                    return
                path = self._queue.pop(0)
            try:
                self._cache.get_or_compute(path)
            except Exception as e:  # noqa: BLE001 - a prefetch miss only costs time later
                print(f"prefetch projection failed for {path.name}: {e}")
