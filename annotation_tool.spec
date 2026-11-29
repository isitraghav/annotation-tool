# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Thermal Annotation Tool.

Build with (from project root):
    python build_exe.py
  or directly:
    pyinstaller --clean -y annotation_tool.spec
  or, wrapped in a signed Inno Setup installer for release:
    ../deploy/release-annotation-tool.ps1

Output: dist/ThermalAnnotationTool/ThermalAnnotationTool  (Linux)
        dist/ThermalAnnotationTool/ThermalAnnotationTool.exe  (Windows)
"""
import sys as _sys
from PyInstaller.utils.hooks import (
    collect_data_files, collect_dynamic_libs, collect_submodules,
)
from pathlib import Path

project_root = Path(SPECPATH)

# ---------------------------------------------------------------------------
# Collect the geospatial stack
#
# Only what PyInstaller cannot work out for itself. collect_all() used to be
# called on seven packages here, and it was most of the build time: it sweeps a
# package's entire import surface (test suites included) into hiddenimports,
# which inflates the module graph, and every binary it finds then has to have
# its DLL dependencies resolved recursively. Measured on a warm build, that was
# ~226s of analysis and ~215s of "Looking for dynamic libraries" out of 6m37.
#
# pyproj, shapely, geopandas, PIL and onnxruntime all ship maintained
# PyInstaller hooks (in PyInstaller itself or pyinstaller-hooks-contrib) that
# collect exactly what they need. Those run automatically once the package is
# in the graph, so naming them here only duplicated the work.
#
# rasterio and pyogrio have no hooks. They still need their vendored GDAL/GEOS/
# PROJ DLLs and data files collected explicitly, and their submodules listed:
# both import parts of themselves lazily (rasterio.sample, rasterio._shim,
# the driver shims) that the graph does not otherwise reach. collect_submodules
# is the cheap half of collect_all - names, without the binary sweep.
# ---------------------------------------------------------------------------
_TEST_PARTS = ('tests', 'test', 'testing', 'conftest', 'benchmarks', 'examples')


def _is_test_module(name):
    parts = name.split('.')
    if any(part in _TEST_PARTS for part in parts[1:]):
        return True
    return any(part.startswith('test_') for part in parts[1:])


def _is_test_data(entry):
    src = Path(entry[0]).as_posix()
    return any(f'/{part}/' in src for part in ('tests', 'test', 'benchmarks'))


def _collect_unhooked(package):
    """Binaries, data and submodule names for a package with no PyInstaller hook.

    Deliberately not collect_all(): that also walks the package's binaries to
    build its own dependency list, which is the expensive part and which
    Analysis redoes anyway.
    """
    datas = [e for e in collect_data_files(package) if not _is_test_data(e)]
    binaries = [e for e in collect_dynamic_libs(package) if not _is_test_data(e)]
    hidden = [m for m in collect_submodules(package) if not _is_test_module(m)]
    return datas, binaries, hidden


datas_r,  bins_r,  hidden_r  = _collect_unhooked('rasterio')
datas_po, bins_po, hidden_po = _collect_unhooked('pyogrio')

# onnxruntime keeps its maintained hook too. Its extension module does not
# load inside a frozen build on its own - PyInstaller's importer does not give
# it the "look next to the .pyd" search behaviour CPython would - but that is a
# search-path problem, not a collection one: ai/runtime.py registers the
# directory and loads the core DLL before importing. collect_all() here does
# not fix it and costs ~70s of extra binary scanning, so it is not used.
# ThermalAnnotationTool.exe --selftest is what catches a regression.

hidden_hooked = [
    'pyproj', 'shapely', 'geopandas', 'PIL', 'onnxruntime',
    'rasterio', 'pyogrio',
]

# PyQt5 is NOT collected wholesale: that pulls in QtQml, QtQuick, QtMultimedia,
# QtWebSockets, QtDesigner and the rest of the framework - hundreds of MB of
# DLLs and translations for modules this app never imports. It uses exactly
# three, and PyInstaller's own PyQt5 hooks bring their plugins and libraries
# along. (grep: only QtCore, QtGui and QtWidgets appear in annotation_tool/.)
datas_qt, bins_qt = [], []
hidden_qt = ['PyQt5.QtCore', 'PyQt5.QtGui', 'PyQt5.QtWidgets', 'PyQt5.sip']

# Never bundled: unused Qt modules, test frameworks, and optional integrations
# that only exist to be probed for (their absence is what produced the
# "Failed to collect submodules" warnings).
UNUSED_QT = [
    'PyQt5.QAxContainer', 'PyQt5.QtBluetooth', 'PyQt5.QtDBus', 'PyQt5.QtDesigner',
    'PyQt5.QtHelp', 'PyQt5.QtLocation', 'PyQt5.QtMultimedia',
    'PyQt5.QtMultimediaWidgets', 'PyQt5.QtNfc', 'PyQt5.QtOpenGL',
    'PyQt5.QtPositioning', 'PyQt5.QtPrintSupport', 'PyQt5.QtQml', 'PyQt5.QtQuick',
    'PyQt5.QtQuick3D', 'PyQt5.QtQuickWidgets', 'PyQt5.QtRemoteObjects',
    'PyQt5.QtSensors', 'PyQt5.QtSerialPort', 'PyQt5.QtSql', 'PyQt5.QtSvg',
    'PyQt5.QtTest', 'PyQt5.QtTextToSpeech', 'PyQt5.QtWebChannel',
    'PyQt5.QtWebSockets', 'PyQt5.QtWinExtras', 'PyQt5.QtXml',
    'PyQt5.QtXmlPatterns', 'PyQt5.uic',
]
UNUSED_PACKAGES = [
    'IPython', 'jupyter', 'tkinter',
    'pytest', '_pytest', 'nose', 'hypothesis',
    'tensorboard', 'dask', 'tensorflow',
    # The ML stack is subprocess-only now (see the onnxruntime note above).
    # Excluded rather than merely uncollected: these are imported lazily inside
    # generate/detect.py and the trainers, and PyInstaller follows lazy imports
    # too - without this it would drag all of them back in.
    'torch', 'torchvision', 'ultralytics', 'sklearn', 'scipy', 'onnx',
    'pandas.tests', 'matplotlib', 'seaborn', 'cv2',
    # ultralytics imports polars lazily, inside dataset-summary and
    # label-plotting helpers that only training touches - and training runs in
    # a separate `uv run` process, not in here. It costs 179MB unpacked.
    'polars',
    'matplotlib.tests', 'numpy.testing', 'sympy.testing',
]

# Bundled models.
#
# The anomaly classifier ships as ONNX - that is what the app loads (see
# ai/classifier.py) - alongside the small .pt it was exported from, which only
# the fine-tuning subprocess reads. pv_s1024.pt is the YOLO-OBB layout detector,
# which only ever runs inside the `uv run` subprocess, but has to be on disk
# for that subprocess to be handed a path to it.
model_datas = [
    (str(project_root / "annotation_tool/models/pv_s1024.pt"), "annotation_tool/models"),
    (str(project_root / "annotation_tool/models/anomaly_clf.onnx"), "annotation_tool/models"),
    # The .pt is not loadable by the app, but the training screen's "fine-tune
    # the bundled classifier" option hands it to the ultralytics subprocess.
    (str(project_root / "annotation_tool/models/anomaly_clf.pt"), "annotation_tool/models"),
    (str(project_root / "annotation_tool/models/anomaly_clf.json"), "annotation_tool/models"),
]

# Training entry-point scripts run by the in-app trainers (via `uv run`). Placed
# at the bundle root so the workers' _train_script() (…/parents[2]) resolves them.
# These are source files handed to a subprocess, not imports - which is why the
# packages they need are excluded from this bundle rather than collected.
script_datas = [
    (str(project_root / "train.py"), "."),
    (str(project_root / "train_obb.py"), "."),
    (str(project_root / "train_hotspot.py"), "."),
    # Same deal: ai/checkpoint_convert.py hands this to `uv run` to turn a .pt
    # the operator picked in Settings into the .onnx/.npz the app can load.
    (str(project_root / "tools/export_models.py"), "tools"),
]

# ---------------------------------------------------------------------------
# DJI Thermal SDK shared libraries → bundled into dji_sdk_libs/
# ---------------------------------------------------------------------------
if _sys.platform == "win32":
    dji_sdk_src = project_root / "dji_thermal_sdk_v1.8_20250829/tsdk-core/lib/windows/release_x64"
    dji_binaries = [(str(f), "dji_sdk_libs") for f in dji_sdk_src.glob("*.dll")]
else:
    dji_sdk_src = project_root / "dji_thermal_sdk_v1.8_20250829/tsdk-core/lib/linux/release_x64"
    dji_binaries = [(str(f), "dji_sdk_libs") for f in dji_sdk_src.glob("*.so*")]
dji_datas = [(str(f), "dji_sdk_libs") for f in dji_sdk_src.glob("*.ini")]

# ---------------------------------------------------------------------------
# Assemble
# ---------------------------------------------------------------------------
all_binaries = (
    bins_r + bins_po + bins_qt +
    dji_binaries
)
all_datas = (
    datas_r + datas_po + datas_qt +
    model_datas + script_datas + dji_datas
)
all_hidden = (
    hidden_r + hidden_po + hidden_qt + hidden_hooked +
    collect_submodules('annotation_tool') +
    [
        # The updater imports these lazily, so following imports from main.py
        # does not reach them.
        'requests',
        'cryptography',
        'onnxruntime',
        'openpyxl',
        'cryptography.hazmat.primitives.asymmetric.ed25519',
        'extractor',
        'dji_thermal',
        'piexif',
        'tqdm',
        'numpy',
    ]
)

a = Analysis(
    [str(project_root / 'annotation_tool/main.py')],
    pathex=[str(project_root)],          # makes extractor.py / dji_thermal.py importable
    binaries=all_binaries,
    datas=all_datas,
    hiddenimports=all_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=UNUSED_QT + UNUSED_PACKAGES,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='ThermalAnnotationTool',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,   # keep console so errors are visible on first launch
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='ThermalAnnotationTool',
)