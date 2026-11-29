# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "PyQt5>=5.15",
#   "geopandas>=0.14",
#   "shapely>=2.0",
#   "rasterio>=1.3",
#   "pyproj>=3.6",
#   "pyogrio>=0.7",
#   "numpy>=1.26",
#   "Pillow>=10.0",
#   "piexif>=1.1",
#   "tqdm>=4.0",
#   "openpyxl>=3.1",       # EL testing exports
#   "onnxruntime>=1.17",   # the two scan models; see ai/classifier.py
#   "requests>=2.31",      # updater: release feed
#   "cryptography>=42.0",  # updater: Ed25519 signature check
# ]
#
# # No torch, ultralytics, scikit-learn or scipy here on purpose. The scan
# # models run on onnxruntime and numpy; everything that still needs the full
# # ML stack (YOLO-OBB layout detection, all training) runs in its own
# # `uv run` subprocess with its own dependency block, which is also what
# # keeps CUDA out of this Qt/GDAL process.
# ///
"""Thermal Annotation Tool — entry point.

Run with:
    uv run annotation_tool/main.py
    # or from project root:
    python -m annotation_tool  (after activating uv venv)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# -----------------------------------------------------------------------
# 1. Patch sys.path so parent-directory modules (extractor, dji_thermal) are importable
# -----------------------------------------------------------------------
if getattr(sys, "frozen", False):
    # Running as a PyInstaller bundle — bundled modules live in sys._MEIPASS
    ROOT = Path(sys._MEIPASS)  # type: ignore[attr-defined]
else:
    ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# -----------------------------------------------------------------------
# 2. Load the inference runtime before Qt.
#
#     This used to be a torch preload, for the same reason and with the same
#     failure: on Windows the native extension will not load once Qt's DLLs are
#     in the process. The scan models now run on onnxruntime (see
#     ai/classifier.py) so this costs ~15MB instead of most of a gigabyte, but
#     the ordering constraint is unchanged and still load-bearing - see
#     ai/runtime.py. Anything needing real torch runs in its own `uv run`
#     subprocess, which is what keeps CUDA out of this process entirely.
# -----------------------------------------------------------------------
from annotation_tool.ai import runtime as _ai_runtime

if not _ai_runtime.preload():
    print(f"AI runtime unavailable ({_ai_runtime.error()}); scans are disabled. "
          "Everything else works.")

# -----------------------------------------------------------------------
# 3. Set library search path for the DJI Thermal SDK *before* any ctypes load
# -----------------------------------------------------------------------
if getattr(sys, "frozen", False):
    SDK_DIR = str(ROOT / "dji_sdk_libs")
elif sys.platform == "win32":
    SDK_DIR = str(ROOT / "dji_thermal_sdk_v1.8_20250829/tsdk-core/lib/windows/release_x64")
else:
    SDK_DIR = str(ROOT / "dji_thermal_sdk_v1.8_20250829/tsdk-core/lib/linux/release_x64")

if sys.platform == "win32":
    # Python 3.8+: register DLL directory so ctypes dependency chain resolves
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(SDK_DIR)
        except OSError:
            pass
    existing_path = os.environ.get("PATH", "")
    if SDK_DIR not in existing_path:
        os.environ["PATH"] = SDK_DIR + os.pathsep + existing_path
else:
    existing_ld = os.environ.get("LD_LIBRARY_PATH", "")
    if SDK_DIR not in existing_ld:
        os.environ["LD_LIBRARY_PATH"] = SDK_DIR + (":" + existing_ld if existing_ld else "")

# -----------------------------------------------------------------------
# 4. Launch Qt application
# -----------------------------------------------------------------------
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPalette, QColor

from annotation_tool.app_window import AppWindow


def _dark_palette() -> QPalette:
    p = QPalette()
    p.setColor(QPalette.Window,          QColor(45, 45, 48))
    p.setColor(QPalette.WindowText,      QColor(220, 220, 220))
    p.setColor(QPalette.Base,            QColor(30, 30, 30))
    p.setColor(QPalette.AlternateBase,   QColor(45, 45, 48))
    p.setColor(QPalette.ToolTipBase,     QColor(30, 30, 30))
    p.setColor(QPalette.ToolTipText,     QColor(220, 220, 220))
    p.setColor(QPalette.Text,            QColor(220, 220, 220))
    p.setColor(QPalette.Button,          QColor(60, 60, 65))
    p.setColor(QPalette.ButtonText,      QColor(220, 220, 220))
    p.setColor(QPalette.BrightText,      QColor(255, 80, 80))
    p.setColor(QPalette.Highlight,       QColor(42, 130, 218))
    p.setColor(QPalette.HighlightedText, QColor(0, 0, 0))
    return p


def _selftest() -> int:
    """Import everything the bundle must contain, then exit. No window.

    The spec collects the geospatial stack by naming a small set of packages
    and letting PyInstaller's hooks do the rest, which is fast but only correct
    if every lazily-imported piece still resolves inside the frozen app. A GUI
    cannot be driven from CI, and the failure mode is a missing DLL that only
    shows up the first time an operator opens a project - so the bundle gets a
    way to check itself:

        ThermalAnnotationTool.exe --selftest

    Run it against a fresh build before shipping.
    """
    import traceback

    failures = []

    def check(label, fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{label}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        else:
            print(f"  ok  {label}")

    print("annotation tool self-test")
    check("geopandas + pyogrio (shapefile reading)", _check_geo)
    check("rasterio (DEM sampling)", _check_raster)
    check("pyproj (coordinate transforms)", _check_proj)
    check("shapely (geometry)", _check_shapely)
    check("onnxruntime + bundled classifier", _check_classifier)
    check("Qt widgets", lambda: __import__("PyQt5.QtWidgets", fromlist=["QWidget"]))
    check("DJI thermal SDK", _check_dji)

    if failures:
        print("\nFAILED:")
        for line in failures:
            print("  " + line)
        return 1
    print("\nall good")
    return 0


def _check_geo():
    import geopandas as gpd
    from shapely.geometry import Polygon
    gdf = gpd.GeoDataFrame(
        {"Rack": ["1"]}, geometry=[Polygon([(0, 0), (0, 1), (1, 1)])], crs="EPSG:4326")
    assert gdf.crs.to_epsg() == 4326
    import pyogrio  # noqa: F401  - the shapefile engine geopandas uses here


def _check_raster():
    import rasterio
    from rasterio.transform import from_origin
    assert from_origin(0, 0, 1, 1) is not None
    import rasterio.sample  # noqa: F401  - imported lazily by DemSampler


def _check_proj():
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", "EPSG:4978", always_xy=True)
    x, y, z = t.transform(77.0, 28.0, 200.0)
    assert abs(x) > 1e6, (x, y, z)


def _check_shapely():
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    a = Polygon([(0, 0), (0, 2), (2, 2), (2, 0)])
    assert unary_union([a, a]).area == 4.0


def _check_classifier():
    import numpy as np
    from PIL import Image

    from annotation_tool.ai.classifier import ModuleClassifier
    from annotation_tool.generate.weights import default_classifier

    model = default_classifier()
    assert model.is_file(), f"bundled classifier missing: {model}"
    clf = ModuleClassifier()
    ok, err = clf.load(str(model))
    assert ok, err
    gray = Image.fromarray(np.full((128, 128), 120, dtype=np.uint8), "L")
    clf.classify_modules(gray, {0: [[10, 10], [90, 10], [90, 90], [10, 90]]}, conf=0.0)


def _check_dji():
    import dji_thermal  # noqa: F401


def main():
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    app = QApplication(sys.argv)
    app.setApplicationName("Thermal Annotation Tool")
    app.setStyle("Fusion")
    app.setPalette(_dark_palette())

    window = AppWindow()
    window.show()

    # Silent: only speaks up when an update exists and the user is already
    # signed in. Field machines with no connection see nothing.
    QTimer.singleShot(1500, lambda: _startup_update_check(window))

    sys.exit(app.exec_())


def _startup_update_check(window) -> None:
    try:
        from annotation_tool.updater.ui import check_for_updates

        check_for_updates(window, silent=True)
    except Exception:  # noqa: BLE001 - an update check must never break startup
        pass


if __name__ == "__main__":
    main()
