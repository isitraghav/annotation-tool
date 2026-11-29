# /// script
# requires-python = ">=3.12,<3.13"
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
#   "pyinstaller>=6.0",
# ]
#
# # Python is pinned to 3.12: on a machine with no Python, uv downloads the
# # newest python-build-standalone matching this range, and the 3.13 builds
# # produce a bundle whose _ctypes.pyd cannot find libffi-8.dll at runtime
# # ("DLL load failed while importing _ctypes"). 3.12 is the version every
# # shipped release so far was built with.
# #
# # torch, torchvision, ultralytics, scikit-learn and scipy are deliberately
# # absent. They were here only so PyInstaller could bundle them for the
# # in-editor scan; that now runs on onnxruntime and numpy, and everything
# # still needing the real ML stack runs out-of-process via `uv run` with its
# # own dependencies. Removing them takes ~1GB out of the bundle, most of the
# # analysis time out of the build, and several gigabytes out of what this
# # environment has to resolve and download before the build even starts.
# ///
"""Build the Thermal Annotation Tool executable.

Run with:
    uv run build_exe.py

uv resolves the dependency block above into a cached environment and runs
PyInstaller inside it, so the build needs nothing installed system-wide. That
list must stay a superset of what annotation_tool.spec collects: PyInstaller can
only bundle what is importable in the environment it runs in, and a package
missing here fails the build at spec analysis.

`python build_exe.py` still works if you have the dependencies installed
yourself.
"""
import os
import subprocess
import sys
from pathlib import Path

# PyInstaller writes the bundle into build/ and again into dist/. Kept
# inside the repo, that lands in OneDrive - which syncs and rescans every one of
# ~2000 files, and Defender walks them again. Building to a local scratch
# directory instead is worth minutes per run.
#
# Override with SYLO_BUILD_DIR; the release script reads the same variable.
BUILD_ROOT = Path(
    os.environ.get("SYLO_BUILD_DIR")
    or Path(os.environ.get("LOCALAPPDATA", Path.home())) / "sylo-annotation-build"
)

# No --clean by default: PyInstaller caches its module-dependency graph in
# build/, and re-analysing Qt and the geospatial stack from scratch is the
# single slowest part of a build. It re-analyses on its own when the spec or
# the environment changes, so the cache is safe to keep.
#
# Pass --clean explicitly (or use the release script's -Clean) when you want the
# cache thrown away - after changing the spec's collection logic, say.
args = sys.argv[1:] or []

# The PyQt5 wheel ships its own MSVCP140.dll / MSVCP140_1.dll (14.26, from
# 2020) in Qt5/bin, and PyQt5/__init__ puts that directory on the DLL search
# path ahead of System32. Anything loaded after Qt that was built with a newer
# MSVC - onnxruntime - binds to that stale copy and fails its DllMain with
# "A dynamic link library (DLL) initialization routine failed". That breaks
# PyInstaller's dependency-analysis subprocess (which imports PyQt5 then
# onnxruntime) and the frozen app (PyInstaller's PyQt5 runtime hook imports
# QtCore before main.py runs). Qt is happy with the newer runtime that
# PyInstaller bundles at the root, so the stale copies just go.
import PyQt5
for stale in Path(PyQt5.__file__).parent.glob("Qt5/bin/MSVCP140*.dll"):
    stale.unlink()
    print(f"removed stale {stale}")

subprocess.run(
    [
        sys.executable, "-m", "PyInstaller", "-y",
        "--workpath", str(BUILD_ROOT / "build"),
        "--distpath", str(BUILD_ROOT / "dist"),
        *args,
        "annotation_tool.spec",
    ],
    check=True,
)
bundle = BUILD_ROOT / "dist" / "ThermalAnnotationTool"
# Run the frozen exe's own import check before calling the build good: a
# missing DLL only shows up when the bundle runs, not when PyInstaller writes it.
subprocess.run([str(bundle / "ThermalAnnotationTool.exe"), "--selftest"], check=True)
print(f"bundle written to {bundle}")
