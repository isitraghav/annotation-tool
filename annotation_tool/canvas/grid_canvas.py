"""Grid canvas for EL marking: image, grid overlay, selection, zoom and pan.

The thermography canvas draws shapefile polygons; this one draws a regular grid
whose cells can be nudged individually, so it is its own view rather than a
variant of that one.

All geometry is kept in original-image pixels and drawn through the view's
transform, so a cell offset means the same thing at any zoom - and the offsets
written to the session file stay comparable with the standalone tool's.
"""
from __future__ import annotations

from PyQt5.QtCore import QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QGraphicsScene, QGraphicsView

from annotation_tool.data.el_defects import defect_color

GRID_COLOR = QColor("#FFFF00")
SELECTION_COLOR = QColor("#00FFFF")
MIN_ZOOM = 0.05
MAX_ZOOM = 20.0


def _row_col(key: str) -> tuple[int, int]:
    """"3_5ab" -> (3, 5)."""
    row, rest = key.split("_", 1)
    return int(row), int(rest.rstrip("ab"))


class GridCanvas(QGraphicsView):
    """Displays one image with a rows x cols grid over it.

    Emits cell_clicked for a plain left click (fresh selection), cell_toggled
    for a right click (add to / remove from the selection) and cell_split for
    Ctrl+left (vertical cut at the pointer) or Alt+left (horizontal cut).

    A cell is (row, col, part); part is "" for a whole cell and a string of
    a/b letters for a split piece, see ELProject.cell_splits.
    """

    cell_clicked = pyqtSignal(int, int, str)
    cell_toggled = pyqtSignal(int, int, str)
    cell_split = pyqtSignal(int, int, str, str, float)
    zoom_changed = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self.setRenderHint(QPainter.Antialiasing, False)
        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        # Nothing here relies on the painter state Qt would otherwise save per
        # item, and the grid is axis-aligned - both flags are free frames on a
        # slow machine.
        self.setOptimizationFlags(
            QGraphicsView.DontSavePainterState | QGraphicsView.DontAdjustForAntialiasing
        )
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor("#2d2d30")))

        self._pixmap_item = None
        self._project = None
        self._selected: set[tuple[int, int, str]] = set()
        self._grid_visible = True
        self._panning = False
        self._pan_origin = None
        # QColor construction from a string is a parse; a 50x50 grid would do it
        # 2,500 times a frame.
        self._colors: dict[str, QColor] = {}

    def _color(self, name: str) -> QColor:
        color = self._colors.get(name)
        if color is None:
            color = self._colors[name] = QColor(name)
        return color

    # ── content ──────────────────────────────────────────────────────────────

    def set_project(self, project) -> None:
        self._project = project

    def load_image(self, path) -> bool:
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            return False

        self._scene.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self._selected.clear()
        self.fit_to_window()
        self.viewport().update()
        return True

    @property
    def image_size(self) -> tuple[int, int]:
        if not self._pixmap_item:
            return (0, 0)
        rect = self._pixmap_item.pixmap().rect()
        return rect.width(), rect.height()

    def has_image(self) -> bool:
        return self._pixmap_item is not None

    # ── selection ────────────────────────────────────────────────────────────

    @property
    def selected(self) -> set[tuple[int, int, str]]:
        return set(self._selected)

    def clear_selection(self) -> None:
        self._selected.clear()
        self.viewport().update()

    def select_all(self) -> None:
        if self._project is None:
            return
        self._selected = {
            (r, c, part)
            for r in range(self._project.grid_rows)
            for c in range(self._project.grid_cols)
            for part in self._project.leaves(r, c)
        }
        self.viewport().update()

    def toggle_selection(self, row: int, col: int, part: str = "") -> None:
        cell = (row, col, part)
        if cell in self._selected:
            self._selected.discard(cell)
        else:
            self._selected.add(cell)
        self.viewport().update()

    def set_grid_visible(self, visible: bool) -> None:
        self._grid_visible = visible
        self.viewport().update()

    @property
    def grid_visible(self) -> bool:
        return self._grid_visible

    def refresh(self) -> None:
        """Redraw marks after the project changed."""
        self.viewport().update()

    # ── zoom / pan ───────────────────────────────────────────────────────────

    @property
    def zoom(self) -> float:
        return self.transform().m11()

    def fit_to_window(self) -> None:
        if self._pixmap_item:
            self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)
            self.zoom_changed.emit(self.zoom)

    def zoom_by(self, factor: float) -> None:
        target = self.zoom * factor
        if target < MIN_ZOOM or target > MAX_ZOOM:
            return
        self.scale(factor, factor)
        self.zoom_changed.emit(self.zoom)

    def reset_zoom(self) -> None:
        self.resetTransform()
        self.zoom_changed.emit(self.zoom)

    def wheelEvent(self, event):
        self.zoom_by(1.15 if event.angleDelta().y() > 0 else 1 / 1.15)

    # ── mouse ────────────────────────────────────────────────────────────────

    def _cell_at(self, view_pos) -> tuple[int, int, str] | None:
        """Which cell part contains this point, taking each cell's own offset into account."""
        if not self._pixmap_item or not self._project:
            return None

        scene_pos = self.mapToScene(view_pos)
        width, height = self.image_size
        if not (0 <= scene_pos.x() <= width and 0 <= scene_pos.y() <= height):
            return None

        rows, cols = self._project.grid_rows, self._project.grid_cols
        cell_w, cell_h = width / cols, height / rows

        # Offsets can push a cell or a piece over its neighbours, so the
        # nominal cell is only a starting guess; check it first, then its
        # neighbours, before falling back to the guess.
        guess_col = min(int(scene_pos.x() / cell_w), cols - 1)
        guess_row = min(int(scene_pos.y() / cell_h), rows - 1)

        candidates = [(guess_row, guess_col)]
        for d_row in (-1, 0, 1):
            for d_col in (-1, 0, 1):
                row, col = guess_row + d_row, guess_col + d_col
                if 0 <= row < rows and 0 <= col < cols and (row, col) not in candidates:
                    candidates.append((row, col))

        px, py = scene_pos.x(), scene_pos.y()
        for row, col in candidates:
            for part in self._project.leaves(row, col):
                x, y, w, h = self._project.part_rect(row, col, part, (width, height))
                if x <= px <= x + w and y <= py <= y + h:
                    return row, col, part
        return guess_row, guess_col, self._project.leaves(guess_row, guess_col)[0]

    def mousePressEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._panning = True
            self._pan_origin = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return

        cell = self._cell_at(event.pos())
        if cell is None:
            super().mousePressEvent(event)
            return

        ctrl = bool(event.modifiers() & Qt.ControlModifier)
        alt = bool(event.modifiers() & Qt.AltModifier)
        if event.button() == Qt.RightButton:
            self.cell_toggled.emit(*cell)
        elif event.button() == Qt.LeftButton and (ctrl or alt):
            scene_pos = self.mapToScene(event.pos())
            x, y, w, h = self._project.part_rect(*cell, self.image_size)
            if ctrl:
                self.cell_split.emit(*cell, "x", (scene_pos.x() - x) / w)
            else:
                self.cell_split.emit(*cell, "y", (scene_pos.y() - y) / h)
        elif event.button() == Qt.LeftButton:
            self.cell_clicked.emit(*cell)

    def mouseMoveEvent(self, event):
        if self._panning and self._pan_origin is not None:
            delta = event.pos() - self._pan_origin
            self._pan_origin = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton and self._panning:
            self._panning = False
            self._pan_origin = None
            self.unsetCursor()
            return
        super().mouseReleaseEvent(event)

    # ── painting ─────────────────────────────────────────────────────────────

    def drawForeground(self, painter, rect):
        """Grid, marks and selection are painted here rather than added as items.

        A 50x50 grid is 2,500 cells; as scene items they would be re-laid out on
        every nudge and zoom. Painting them costs nothing to keep in sync.

        Only what intersects `rect` is drawn: zoomed in on a large image that is
        a handful of lines instead of every one of them, which is what keeps
        panning smooth on a slow machine.
        """
        if not self._pixmap_item or not self._project:
            return

        width, height = self.image_size
        rows, cols = self._project.grid_rows, self._project.grid_cols
        if rows <= 0 or cols <= 0:
            return

        cell_w, cell_h = width / cols, height / rows
        # Keep line weight constant on screen regardless of zoom.
        scale = self.zoom or 1.0
        left, right = rect.left(), rect.right()
        top, bottom = rect.top(), rect.bottom()
        painter.save()

        if self._grid_visible:
            pen = QPen(GRID_COLOR)
            pen.setWidthF(max(1.0, 2.0 / scale))
            painter.setPen(pen)
            first_col = max(0, int(left / cell_w))
            last_col = min(cols, int(right / cell_w) + 1)
            first_row = max(0, int(top / cell_h))
            last_row = min(rows, int(bottom / cell_h) + 1)
            y0, y1 = int(max(0, top)), int(min(height, bottom))
            x0, x1 = int(max(0, left)), int(min(width, right))
            for col in range(first_col, last_col + 1):
                x = int(col * cell_w)
                painter.drawLine(x, y0, x, y1)
            for row in range(first_row, last_row + 1):
                y = int(row * cell_h)
                painter.drawLine(x0, y, x1, y)

        size = (width, height)

        def part_rect(row, col, part) -> QRectF | None:
            x, y, w, h = self._project.part_rect(row, col, part, size)
            if x + w < left or x > right or y + h < top or y > bottom:
                return None
            return QRectF(x, y, w, h)

        # Pieces of a split cell are drawn at half the line weight of whole
        # cells, so the cut reads as a subdivision rather than another cell.
        def piece_pen(color: QColor, width: float, part: str) -> QPen:
            pen = QPen(color)
            pen.setWidthF(width / 2 if part else width)
            return pen

        # Split cells: outline every piece so the cut lines show. Splits are
        # rare, so walking them each frame is cheap.
        if self._grid_visible and self._project.cell_splits.get(self._project.current_image or ""):
            painter.setPen(piece_pen(GRID_COLOR, max(1.0, 2.0 / scale), "a"))
            seen = set()
            for key in self._project.cell_splits[self._project.current_image]:
                row, col = _row_col(key)
                if (row, col) in seen:
                    continue
                seen.add((row, col))
                for part in self._project.leaves(row, col):
                    rect = part_rect(row, col, part)
                    if rect:
                        painter.drawRect(rect)

        mark_width = max(2.0, 6.0 / scale)
        for cell in self._project.marks().values():
            if cell.get("status") != "Fail":
                continue
            rect = part_rect(cell["row"], cell["col"], cell.get("part", ""))
            if rect is None:
                continue
            color = self._color(defect_color(cell["defect_type"], cell.get("defect_age", "New")))
            painter.setPen(piece_pen(color, mark_width, cell.get("part", "")))
            painter.drawRect(rect)

        if self._selected:
            select_width = max(2.0, 3.0 / scale)
            for row, col, part in self._selected:
                rect = part_rect(row, col, part)
                if rect:
                    painter.setPen(piece_pen(SELECTION_COLOR, select_width, part))
                    painter.drawRect(rect)

        painter.restore()
