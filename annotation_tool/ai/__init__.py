"""Production AI package: per-module thermal anomaly classification.

The model classifies each shapefile module (one solar panel) as Normal or a
specific anomaly type. It does NOT segment the whole image. Every consumer —
the in-editor scan, the offline detector, and the dataset builder — shares the
same crop preprocessing (``preprocess.crop_module``) and class vocabulary
(``classes``) so training and inference stay perfectly consistent.
"""
