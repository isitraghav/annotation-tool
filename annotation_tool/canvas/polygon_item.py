"""QGraphicsPolygonItem subclass for shapefile panel polygons.

Color and size constants are read from polygon_style.get() so that preference
changes take effect immediately without any module-level mutable state.
"""

from __future__ import annotations

import math

from PyQt5.QtCore import Qt, QPointF
from PyQt5.QtGui import QColor, QPen, QBrush, QPolygonF
from PyQt5.QtWidgets import (
    QGraphicsPolygonItem, QGraphicsItem, QGraphicsEllipseItem, QGraphicsLineItem,
)

from annotation_tool.canvas import polygon_style


class PolygonItem(QGraphicsPolygonItem):
    """Represents one panel polygon on the canvas.

    Supports four visual states (applied via _apply_style):
      - unannotated      — thin white outline, translucent fill
      - annotated        — thick red outline, red fill
      - selected         — cyan outline (single-select)
      - multi-selected   — orange outline (shift-click group)

    When selected, draggable vertex handles and a rotation handle appear.
    """

    def __init__(
        self,
        shp_index: int,
        pixel_coords: list,        # list of [u, v]; None = sub-polygon separator
        annotated: bool = False,
        anomaly_type: str | None = None,
        parent=None,
    ):
        poly_pts = [QPointF(float(pt[0]), float(pt[1])) for pt in pixel_coords if pt is not None]
        if not poly_pts:
            poly_pts = [QPointF(0, 0), QPointF(10, 0), QPointF(10, 10), QPointF(0, 10)]

        super().__init__(QPolygonF(poly_pts), parent)
        self._shp_index = shp_index
        self._pixel_coords = pixel_coords
        self._annotated = annotated
        self._anomaly_type = anomaly_type
        self._selected = False
        self._multi_selected = False

        self.setAcceptHoverEvents(True)
        self.setFlag(QGraphicsItem.ItemIsSelectable, False)
        self.setFlag(QGraphicsItem.ItemIsMovable, True)
        self.setZValue(1)

        self._handles: list[PolygonVertex] = []
        self._rot_handle: RotationHandle | None = None
        self._apply_style()

    # ── Public accessors ──────────────────────────────────────────────────────

    def shp_index(self) -> int:
        return self._shp_index

    def is_annotated(self) -> bool:
        return self._annotated

    def anomaly_type(self) -> str | None:
        return self._anomaly_type

    # ── State transitions ─────────────────────────────────────────────────────

    def set_annotated(self, anomaly_type: str | None):
        self._annotated = anomaly_type is not None
        self._anomaly_type = anomaly_type
        self._apply_style()

    def set_unannotated(self):
        self._annotated = False
        self._anomaly_type = None
        self._apply_style()

    def set_selected(self, selected: bool):
        if selected and not self._selected:
            self._simplify_to_corners()
        self._selected = selected
        if selected:
            self._multi_selected = False
        self._apply_style()
        self._update_handles()

    def set_multi_selected(self, val: bool):
        self._multi_selected = val
        if val:
            self._selected = False
            self._update_handles()
        self._apply_style()

    # ── Vertex management ─────────────────────────────────────────────────────

    def update_vertex(self, index: int, new_pos: QPointF):
        poly = self.polygon()
        poly[index] = new_pos
        self.setPolygon(poly)

    def notify_vertex_changed(self):
        """Sync _pixel_coords with current polygon points and notify the canvas."""
        poly = self.polygon()
        idx = 0
        new_coords = []
        for pt in self._pixel_coords:
            if pt is None:
                new_coords.append(None)
            else:
                p = poly[idx]
                new_coords.append([p.x(), p.y()])
                idx += 1
        self._pixel_coords = new_coords

        view = self.scene().views()[0] if self.scene() and self.scene().views() else None
        if view and hasattr(view, "polygon_modified"):
            view.polygon_modified.emit(self._shp_index, self._pixel_coords)

    # ── Geometry helpers ──────────────────────────────────────────────────────

    def _centroid(self) -> QPointF:
        poly = self.polygon()
        n = poly.count()
        cx = sum(poly.at(i).x() for i in range(n)) / n
        cy = sum(poly.at(i).y() for i in range(n)) / n
        return QPointF(cx, cy)

    def _rot_anchor_pos(self) -> QPointF:
        """Rotation handle sits below the polygon, aligned to centroid x."""
        s = polygon_style.get()
        rect = self.polygon().boundingRect()
        return QPointF(self._centroid().x(), rect.bottom() + s.rot_handle_offset)

    def rotate_by(self, delta_angle: float, centroid: QPointF):
        poly = self.polygon()
        cos_a = math.cos(delta_angle)
        sin_a = math.sin(delta_angle)
        new_pts = []
        for i in range(poly.count()):
            pt = poly.at(i)
            dx = pt.x() - centroid.x()
            dy = pt.y() - centroid.y()
            new_pts.append(QPointF(
                centroid.x() + dx * cos_a - dy * sin_a,
                centroid.y() + dx * sin_a + dy * cos_a,
            ))
        self.setPolygon(QPolygonF(new_pts))
        for i, handle in enumerate(self._handles):
            if i < len(new_pts):
                handle.setPos(new_pts[i])

    def _simplify_to_corners(self):
        """Reduce high-vertex-count polygons to essential corners before editing."""
        from shapely.geometry import Polygon as ShapelyPoly
        poly = self.polygon()
        pts = [(poly.at(i).x(), poly.at(i).y()) for i in range(poly.count())]
        if len(pts) < 3:
            return
        try:
            simplified = ShapelyPoly(pts).simplify(1.5, preserve_topology=True)
        except Exception:
            return
        if simplified.is_empty or simplified.geom_type != "Polygon":
            return
        corners = list(simplified.exterior.coords[:-1])
        if len(corners) < 3:
            return
        self.setPolygon(QPolygonF([QPointF(x, y) for x, y in corners]))
        self._pixel_coords = [[x, y] for x, y in corners]

    # ── Internal ──────────────────────────────────────────────────────────────

    def _update_handles(self):
        if self._selected:
            if not self._handles:
                poly = self.polygon()
                for i in range(poly.count()):
                    handle = PolygonVertex(i, self)
                    handle.setPos(poly.at(i))
                    self._handles.append(handle)
            if self._rot_handle is None:
                self._rot_handle = RotationHandle(self)
                self._rot_handle.setPos(self._rot_anchor_pos())
        else:
            for handle in self._handles:
                if self.scene():
                    self.scene().removeItem(handle)
            self._handles.clear()
            if self._rot_handle is not None:
                self._rot_handle.cleanup()
                if self.scene():
                    self.scene().removeItem(self._rot_handle)
                self._rot_handle = None

    def _apply_style(self):
        s = polygon_style.get()
        if self._multi_selected:
            pen = QPen(QColor(255, 140, 0, 255), s.lw_selected)
            brush = QBrush(QColor(255, 165, 0, 90))
        elif self._selected and self._annotated:
            line_c, fill_c = polygon_style.defect_colors(self._anomaly_type, s.annotated_line, s.annotated_selected_fill)
            pen = QPen(line_c, s.lw_selected)
            brush = QBrush(fill_c)
        elif self._selected:
            pen = QPen(s.selected_line, s.lw_selected)
            brush = QBrush(s.selected_fill)
        elif self._annotated:
            line_c, fill_c = polygon_style.defect_colors(self._anomaly_type, s.annotated_line, s.annotated_fill)
            pen = QPen(line_c, s.lw_annotated)
            brush = QBrush(fill_c)
        else:
            pen = QPen(s.unannotated_line, s.lw_normal)
            brush = QBrush(s.unannotated_fill)
        self.setPen(pen)
        self.setBrush(brush)

    # ── Qt overrides ──────────────────────────────────────────────────────────

    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)

    def translate_by(self, dx: float, dy: float):
        """Bake a pixel-space translation into the polygon's coordinates and
        notify the canvas. Shared by drag-release and programmatic nudges
        (e.g. snap-to-edges)."""
        if abs(dx) < 0.5 and abs(dy) < 0.5:
            return
        new_coords = []
        for pt in self._pixel_coords:
            if pt is None:
                new_coords.append(None)
            else:
                new_coords.append([pt[0] + dx, pt[1] + dy])
        self._pixel_coords = new_coords
        new_poly = QPolygonF([QPointF(pt[0], pt[1]) for pt in new_coords if pt is not None])
        self.setPolygon(new_poly)
        self.setPos(0, 0)
        for i, handle in enumerate(self._handles):
            if i < new_poly.count():
                handle.setPos(new_poly.at(i))
        if self._rot_handle is not None:
            self._rot_handle.setPos(self._rot_anchor_pos())
        if self.scene() and self.scene().views():
            view = self.scene().views()[0]
            if hasattr(view, "polygon_modified"):
                view.polygon_modified.emit(self._shp_index, self._pixel_coords)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        offset = self.pos()
        self.translate_by(offset.x(), offset.y())

    def hoverEnterEvent(self, event):
        if not self._selected:
            pen = self.pen()
            pen.setWidth(2)
            self.setPen(pen)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        if not self._selected:
            self._apply_style()
        super().hoverLeaveEvent(event)


class PolygonVertex(QGraphicsEllipseItem):
    """Draggable vertex handle shown when a PolygonItem is selected."""

    def __init__(self, index: int, parent_polygon: PolygonItem):
        s = polygon_style.get()
        r = s.vertex_radius
        super().__init__(-r, -r, r * 2, r * 2, parent_polygon)
        self._index = index
        self._polygon = parent_polygon
        self.setBrush(QBrush(s.vertex_fill))
        self.setPen(QPen(s.vertex_border, 1.8))
        self.setFlag(QGraphicsItem.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setAcceptHoverEvents(True)
        self.setZValue(11)
        self.setCursor(Qt.SizeAllCursor)

    def hoverEnterEvent(self, event):
        self.setBrush(QBrush(polygon_style.get().vertex_hover))
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self.setBrush(QBrush(polygon_style.get().vertex_fill))
        super().hoverLeaveEvent(event)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionChange and self.scene():
            self._polygon.update_vertex(self._index, value)
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self._polygon.notify_vertex_changed()
        poly = self._polygon.polygon()
        if self._index < poly.count():
            self.setPos(poly.at(self._index))


class RotationHandle(QGraphicsEllipseItem):
    """Cyan drag handle below a polygon — rotate the polygon around its centroid."""

    def __init__(self, parent_polygon: PolygonItem):
        s = polygon_style.get()
        r = s.rot_handle_radius
        super().__init__(-r, -r, r * 2, r * 2, parent_polygon)
        self._polygon = parent_polygon
        self._drag_centroid: QPointF | None = None
        self._last_angle: float | None = None

        self.setBrush(QBrush(s.rot_fill))
        self.setPen(QPen(s.rot_border, 2.0))
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setZValue(12)
        self.setCursor(Qt.OpenHandCursor)

        self._line = QGraphicsLineItem(parent_polygon)
        pen = QPen(s.rot_line, 1.2, Qt.DashLine)
        pen.setCosmetic(True)
        self._line.setPen(pen)
        self._line.setZValue(9)

        self._centroid_dot = QGraphicsEllipseItem(-3, -3, 6, 6, parent_polygon)
        self._centroid_dot.setBrush(QBrush(s.centroid))
        self._centroid_dot.setPen(QPen(QColor(0, 0, 0), 1))
        self._centroid_dot.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self._centroid_dot.setZValue(11)

        self._refresh_decoration()

    def _refresh_decoration(self):
        c = self._polygon._centroid()
        self._centroid_dot.setPos(c)
        p = self.pos()
        self._line.setLine(c.x(), c.y(), p.x(), p.y())

    def setPos(self, *args, **kwargs):
        super().setPos(*args, **kwargs)
        if hasattr(self, "_line"):
            self._refresh_decoration()

    def cleanup(self):
        scene = self.scene()
        if scene:
            scene.removeItem(self._line)
            scene.removeItem(self._centroid_dot)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            event.ignore()
            return
        c = self._polygon._centroid()
        self._drag_centroid = c
        sp = event.scenePos()
        self._last_angle = math.atan2(-(sp.y() - c.y()), sp.x() - c.x())
        self.setCursor(Qt.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event):
        if self._last_angle is None:
            event.ignore()
            return
        c = self._drag_centroid
        sp = event.scenePos()
        dx = sp.x() - c.x()
        dy = sp.y() - c.y()
        if dx * dx + dy * dy < 1:
            event.accept()
            return
        angle = math.atan2(-dy, dx)
        delta = (angle - self._last_angle + math.pi) % (2 * math.pi) - math.pi
        self._polygon.rotate_by(-delta, c)
        self._last_angle = angle
        self.setPos(sp)
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton:
            event.ignore()
            return
        if self._drag_centroid is not None:
            self._polygon.notify_vertex_changed()
        self._drag_centroid = None
        self._last_angle = None
        self.setCursor(Qt.OpenHandCursor)
        self.setPos(self._polygon._rot_anchor_pos())
        event.accept()
