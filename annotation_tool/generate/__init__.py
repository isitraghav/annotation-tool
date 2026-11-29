"""YOLO-OBB module detection (GPU subprocess or in-process CPU fallback).

Heavy deps (ultralytics/torch/geopandas/rasterio) are imported lazily inside the
stage functions so importing this package stays cheap.
"""
