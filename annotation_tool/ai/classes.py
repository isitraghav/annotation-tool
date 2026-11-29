"""Canonical class vocabulary for the module classifier.

Single source of truth shared by training, the in-editor scan, and the offline
detector. Class *folder* names (used by the YOLO classification dataset) are the
app anomaly names with spaces replaced by underscores, plus an explicit
``Normal`` class for healthy modules.

    app anomaly  "Multi Cell"   <->  folder/class name  "Multi_Cell"
    healthy module               ->  folder/class name  "Normal"  (no anomaly)
"""

from __future__ import annotations

from annotation_tool.data.anomaly_types import THERMAL_ANOMALY_TYPES

# "Normal" = healthy module (no anomaly). Everything else mirrors the app's
# thermal anomaly list, minus the "None" placeholder.
NORMAL = "Normal"

ANOMALY_TYPES: list[str] = [a for a in THERMAL_ANOMALY_TYPES if a != "None"]

# Folder-safe class names, in a stable order. Normal is index 0.
CLASS_NAMES: list[str] = [NORMAL] + [a.replace(" ", "_") for a in ANOMALY_TYPES]

# Default minimum confidence before a non-Normal prediction is acted upon.
DEFAULT_CONF = 0.5


def anomaly_to_folder(anomaly: str) -> str:
    """App anomaly name -> class/folder name (e.g. 'Multi Cell' -> 'Multi_Cell')."""
    return anomaly.replace(" ", "_")


# Lookup from a normalized key (lowercase, no spaces/underscores) -> app anomaly.
_NORM_LOOKUP: dict[str, str] = {
    a.lower().replace(" ", "").replace("_", ""): a for a in ANOMALY_TYPES
}


def normalize_to_anomaly(pred_name: str) -> str | None:
    """Map a model's predicted class name to an app anomaly name.

    Tolerant of case and space/underscore/slash variations so a model trained on
    slightly different folder spellings still resolves. Returns ``None`` for the
    Normal / healthy class (caller should leave the module unmarked).
    """
    if not pred_name:
        return None
    key = pred_name.strip().lower().replace(" ", "").replace("_", "").replace("/", "")
    if key in ("normal", "none", ""):
        return None
    return _NORM_LOOKUP.get(key)
