"""Polygon rendering style.

Resolves user preferences into typed Qt values (QColor, float, int) and
provides a module-level singleton that the canvas and polygon items read.

Why this module exists
----------------------
polygon_item.py originally held 18 module-level variables (_COLOR_*, _LINE_WIDTH_*)
and an apply_to_globals() function that bulk-reassigned them when prefs changed.
That pattern is hard to follow and easy to break when adding new colors.

Usage::

    from annotation_tool.canvas import polygon_style

    s = polygon_style.get()       # current PolygonStyle
    pen = QPen(s.selected_line, s.lw_selected)

    # Call when preferences change:
    polygon_style.refresh()
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtGui import QColor


@dataclass
class PolygonStyle:
    """All visual parameters for rendering polygon items, resolved from prefs."""

    # ── Fill and stroke ────────────────────────────────────────────────
    unannotated_fill: QColor
    unannotated_line: QColor
    annotated_fill: QColor
    annotated_line: QColor
    annotated_selected_fill: QColor
    selected_fill: QColor
    selected_line: QColor

    # ── Handles ────────────────────────────────────────────────────────
    vertex_fill: QColor
    vertex_border: QColor
    vertex_hover: QColor
    rot_fill: QColor
    rot_border: QColor
    rot_line: QColor
    centroid: QColor

    # ── Line widths ────────────────────────────────────────────────────
    lw_normal: float
    lw_annotated: float
    lw_selected: float

    # ── Handle sizes (pixels) ──────────────────────────────────────────
    vertex_radius: int
    rot_handle_radius: int
    rot_handle_offset: int


def _build(prefs) -> PolygonStyle:
    def c(key: str) -> QColor:
        return QColor(*prefs.get(key))

    return PolygonStyle(
        unannotated_fill=c("color_unannotated_fill"),
        unannotated_line=c("color_unannotated_line"),
        annotated_fill=c("color_annotated_fill"),
        annotated_line=c("color_annotated_line"),
        annotated_selected_fill=c("color_annotated_selected_fill"),
        selected_fill=c("color_selected_fill"),
        selected_line=c("color_selected_line"),
        vertex_fill=c("color_vertex_fill"),
        vertex_border=c("color_vertex_border"),
        vertex_hover=c("color_vertex_hover"),
        rot_fill=c("color_rot_fill"),
        rot_border=c("color_rot_border"),
        rot_line=c("color_rot_line"),
        centroid=c("color_centroid"),
        lw_normal=float(prefs.get("lw_normal")),
        lw_annotated=float(prefs.get("lw_annotated")),
        lw_selected=float(prefs.get("lw_selected")),
        vertex_radius=int(prefs.get("vertex_radius")),
        rot_handle_radius=int(prefs.get("rot_handle_radius")),
        rot_handle_offset=int(prefs.get("rot_handle_offset")),
    )


_current: PolygonStyle | None = None


def get() -> PolygonStyle:
    """Return the current style, initializing from prefs on first call."""
    global _current
    if _current is None:
        from annotation_tool.data.preferences import prefs
        _current = _build(prefs)
    return _current


def defect_colors(anomaly_type: str | None, default_line: QColor, default_fill: QColor) -> tuple[QColor, QColor]:
    """Per-defect colour override for thermal/visual annotations, if set.

    Read fresh from prefs on every call rather than baked into PolygonStyle:
    it's a sparse {name: hex} map (Preferences > Thermography Defects), not a
    handful of fixed keys, so there's nothing worth caching in the dataclass.
    Falls back to the passed-in defaults when unset.
    """
    if not anomaly_type:
        return default_line, default_fill
    from annotation_tool.data.preferences import prefs
    hexval = (prefs.get("thermal_defect_colors") or {}).get(anomaly_type)
    if not hexval:
        return default_line, default_fill
    line = QColor(hexval)
    line.setAlpha(default_line.alpha())
    fill = QColor(hexval)
    fill.setAlpha(default_fill.alpha())
    return line, fill


def refresh(prefs=None) -> None:
    """Rebuild style from current preferences.

    Call this whenever the user changes a visual preference.
    After calling refresh(), existing PolygonItems pick up the new colors on
    their next _apply_style() call (triggered by ImageCanvas._on_prefs_changed).
    """
    global _current
    if prefs is None:
        from annotation_tool.data.preferences import prefs as _p
        prefs = _p
    _current = _build(prefs)
