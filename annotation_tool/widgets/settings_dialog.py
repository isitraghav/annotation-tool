"""Settings dialog — all user preferences in one place."""

from __future__ import annotations

import io
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QPixmap, QImage, QPainter, QKeySequence
from PyQt5.QtWidgets import (
    QDialog, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QPushButton, QDoubleSpinBox, QSpinBox,
    QGroupBox, QScrollArea, QColorDialog, QDialogButtonBox,
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsTextItem,
    QSplitter, QLineEdit, QTableWidget, QTableWidgetItem, QHeaderView,
    QMessageBox, QFileDialog, QProgressDialog, QApplication,
    QInputDialog,
)

from annotation_tool.data.preferences import prefs, DEFAULTS, SHORTCUT_REGISTRY
from annotation_tool.data import el_defects
from annotation_tool.data import anomaly_types
from annotation_tool.data.el_defects import DEFECT_TYPES as EL_DEFECT_TYPES
_prefs = prefs
from annotation_tool.canvas.polygon_item import PolygonItem
from annotation_tool.canvas import polygon_style

# ---------------------------------------------------------------------------
# Preview data — real coords from /home/raghav/Downloads/m3/
# ---------------------------------------------------------------------------
_PREVIEW_IMAGE = "/home/raghav/Downloads/m3/Image/10.JPG"

# Crop window (pixel coords in the full image)
_CROP = (80, 155, 215, 230)   # left, top, right, bottom

# (label, raw pixel_coords, annotated, anomaly_type, force_selected)
_PREVIEW_PANELS = [
    (
        "Unannotated",
        [[170, 210], [155, 210], [155, 178], [171, 178]],
        False, None, False,
    ),
    (
        "Annotated",
        [[121, 211], [106, 211], [107, 179], [123, 178]],
        True, "Cell", False,
    ),
    (
        "Selected",
        [[190, 210], [175, 210], [175, 178], [191, 178]],
        False, None, True,
    ),
    (
        "Ann.+Selected",
        [[140, 208], [125, 208], [125, 176], [141, 176]],
        True, "Cell", True,
    ),
]


class _PreviewCanvas(QGraphicsView):
    """Mini live-preview canvas — shows real thermal image + 4 polygon states."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._gscene = QGraphicsScene(self)
        self.setScene(self._gscene)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumWidth(220)
        self._poly_items: list[PolygonItem] = []
        self._build()
        prefs.changed.connect(self._on_prefs_changed)

    # ------------------------------------------------------------------
    def _build(self):
        self._gscene.clear()
        self._poly_items.clear()

        bg_color = QColor(*prefs.get("color_canvas_bg"))
        self.setBackgroundBrush(bg_color)

        cl, ct, cr, cb = _CROP
        crop_w, crop_h = cr - cl, cb - ct

        # Background image
        img_path = Path(_PREVIEW_IMAGE)
        if img_path.exists():
            try:
                from PIL import Image as _PILImage
                pil = _PILImage.open(img_path).convert("RGB")
                pil_crop = pil.crop(_CROP)
                buf = io.BytesIO()
                pil_crop.save(buf, format="PNG")
                buf.seek(0)
                qimg = QImage()
                qimg.loadFromData(buf.read(), "PNG")
                px = QPixmap.fromImage(qimg)
                px_item = QGraphicsPixmapItem(px)
                px_item.setZValue(0)
                self._gscene.addItem(px_item)
            except Exception:
                pass

        # Polygon items (coords translated into crop space)
        for label, raw_coords, ann, anomaly, selected in _PREVIEW_PANELS:
            coords = [[x - cl, y - ct] for x, y in raw_coords]
            item = PolygonItem(
                shp_index=0,
                pixel_coords=coords,
                annotated=ann,
                anomaly_type=anomaly,
            )
            if selected:
                item._selected = True
                item._apply_style()
            item.setFlag(item.ItemIsMovable, False)
            self._gscene.addItem(item)
            self._poly_items.append(item)

            # State label above polygon
            cx = sum(p[0] for p in coords) / len(coords)
            ty = min(p[1] for p in coords) - 12
            text = QGraphicsTextItem(label)
            text.setDefaultTextColor(QColor(255, 255, 100))
            font = text.font()
            font.setPixelSize(7)
            text.setFont(font)
            bw = text.boundingRect().width()
            text.setPos(cx - bw / 2, ty)
            text.setZValue(5)
            self._gscene.addItem(text)

        self._gscene.setSceneRect(0, 0, crop_w, crop_h)
        QTimer.singleShot(0, self._fit)

    def _fit(self):
        self.fitInView(self._gscene.sceneRect(), Qt.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _on_prefs_changed(self, _key: str):
        polygon_style.refresh()
        self.setBackgroundBrush(QColor(*prefs.get("color_canvas_bg")))
        for item in self._poly_items:
            item._apply_style()
            item.update()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _ColorSwatch(QPushButton):
    def __init__(self, pref_key: str, parent=None):
        super().__init__(parent)
        self._key = pref_key
        self.setFixedSize(48, 24)
        self._refresh()
        self.clicked.connect(self._pick)

    def _current_color(self) -> QColor:
        return QColor(*prefs.get(self._key))

    def _refresh(self):
        c = self._current_color()
        self.setStyleSheet(
            f"background-color: rgba({c.red()},{c.green()},{c.blue()},{c.alpha()});"
            "border: 1px solid #888;"
        )

    def _pick(self):
        c = QColorDialog.getColor(
            self._current_color(), self.window(),
            options=QColorDialog.ShowAlphaChannel | QColorDialog.DontUseNativeDialog,
        )
        if c.isValid():
            prefs.set(self._key, [c.red(), c.green(), c.blue(), c.alpha()])
            self._refresh()

    def reload(self):
        self._refresh()


def _row(label: str, widget, grid: QGridLayout, row: int):
    grid.addWidget(QLabel(label), row, 0)
    grid.addWidget(widget, row, 1, alignment=Qt.AlignLeft)


def _make_scroll(inner: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setWidget(inner)
    return sa


# ---------------------------------------------------------------------------

class _KeyCaptureEdit(QLineEdit):
    """Read-only line edit that captures the next keypress as a shortcut string."""

    _MODIFIER_KEYS = {
        Qt.Key_Control, Qt.Key_Shift, Qt.Key_Alt,
        Qt.Key_Meta, Qt.Key_AltGr, Qt.Key_unknown,
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setPlaceholderText("Click here, then press a key…")
        self.setReadOnly(True)
        self._key_str = ""

    def get_key_str(self) -> str:
        return self._key_str

    def set_key_str(self, s: str):
        self._key_str = s
        self.setText(s)

    def keyPressEvent(self, event):
        key = event.key()
        if key in self._MODIFIER_KEYS:
            return
        mods = event.modifiers()
        parts = []
        if mods & Qt.ControlModifier:
            parts.append("Ctrl")
        if mods & Qt.AltModifier:
            parts.append("Alt")
        if mods & Qt.ShiftModifier:
            parts.append("Shift")
        key_name = QKeySequence(key).toString()   # "D", "Space", "F1", …
        # bare letter without modifiers → lowercase so QKeySequence("d") fires
        if not parts and len(key_name) == 1 and key_name.isalpha():
            key_name = key_name.lower()
        parts.append(key_name)
        self._key_str = "+".join(parts)
        self.setText(self._key_str)


class _KeyCaptureDialog(QDialog):
    """Small dialog that lets the user press a new key for a shortcut action."""

    def __init__(self, action_id: str, label: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Set shortcut — {label}")
        self.setFixedSize(360, 170)
        self._action_id = action_id
        self._label = label
        self._default = next(r[2] for r in SHORTCUT_REGISTRY if r[0] == action_id)
        # EL and thermography are separate screens with separately-scoped
        # shortcuts, so a key used on one is not a conflict on the other.
        self._is_el = next(r[3] for r in SHORTCUT_REGISTRY if r[0] == action_id) == "EL Testing"

        self._capture = _KeyCaptureEdit()
        current = prefs.get(f"shortcut_{action_id}")
        if current:
            self._capture.set_key_str(current)

        btn_default = QPushButton("Reset to Default")
        btn_default.clicked.connect(
            lambda: self._capture.set_key_str(self._default)
        )

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"New key for <b>{label}</b>:"))
        layout.addWidget(self._capture)
        hrow = QHBoxLayout()
        hrow.addWidget(btn_default)
        hrow.addStretch()
        layout.addLayout(hrow)
        layout.addWidget(btns)

    def _on_accept(self):
        new_key = self._capture.get_key_str()
        if not new_key:
            self.accept()
            return
        # Same rules the screens bind with (screens/shortcut_map.py): one key,
        # one action. Two actions on one key make Qt fire neither, so a clash
        # is never saved as-is - it is swapped, or refused.
        from annotation_tool.screens import shortcut_map as sm

        clash = sm.find_conflict(self._action_id, new_key, SHORTCUT_REGISTRY, prefs)
        if clash is not None:
            kind, other_id, other_label = clash
            if kind == "fixed":
                QMessageBox.warning(
                    self, "Shortcut Conflict",
                    f'"{new_key}" is already used by "{other_label}" and can\'t be '
                    "changed.\n\nPick another key.",
                )
                return
            if kind == "spare":
                r = QMessageBox.question(
                    self, "Shortcut Conflict",
                    f'"{new_key}" is also a spare key for "{other_label}".\n\n'
                    f'Use it for "{self._label}" instead? "{other_label}" keeps its main key.',
                    QMessageBox.Yes | QMessageBox.Cancel,
                )
                if r != QMessageBox.Yes:
                    return
            else:
                old_key = prefs.get(f"shortcut_{self._action_id}") or (
                    "" if self._is_el else self._default)
                swap_ok = bool(old_key) and sm.norm(old_key) != sm.norm(new_key)
                if not swap_ok:
                    QMessageBox.warning(
                        self, "Shortcut Conflict",
                        f'"{new_key}" is already used by "{other_label}".\n\n'
                        "Pick another key, or change that one first.",
                    )
                    return
                r = QMessageBox.question(
                    self, "Shortcut Conflict",
                    f'"{new_key}" is already used by "{other_label}".\n\n'
                    f'Swap keys? "{other_label}" gets "{old_key}".',
                    QMessageBox.Yes | QMessageBox.Cancel,
                )
                if r != QMessageBox.Yes:
                    return
                prefs.set(f"shortcut_{other_id}", old_key)
        prefs.set(f"shortcut_{self._action_id}", new_key)
        self.accept()


# ---------------------------------------------------------------------------

class _ConvertThread(QThread):
    """Runs ai.checkpoint_convert.ensure_converted off the GUI thread.

    The first conversion of a checkpoint takes a minute or two (it resolves and
    downloads an isolated torch environment), and doing it here rather than on
    the first P/O scan is what keeps that cost attached to the click that caused
    it instead of freezing the editor later.
    """

    line = pyqtSignal(str)
    done = pyqtSignal(object, str)   # (converted Path or None, error)

    def __init__(self, pt_path, kind, parent=None):
        super().__init__(parent)
        self._pt = pt_path
        self._kind = kind

    def run(self):
        from annotation_tool.ai.checkpoint_convert import ensure_converted
        out, err = ensure_converted(self._pt, self._kind, log=self.line.emit)
        self.done.emit(out, err)


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.resize(820, 620)
        self.setWindowFlags(self.windowFlags() | Qt.Window)

        self._swatches: list[_ColorSwatch] = []

        tabs = QTabWidget(self)
        tabs.addTab(self._build_appearance(), "Appearance")
        tabs.addTab(self._build_behavior(), "Behavior")
        tabs.addTab(self._build_performance(), "Performance")
        tabs.addTab(self._build_session(), "Session")
        tabs.addTab(self._build_model(), "Model")
        tabs.addTab(
            self._build_shortcuts(exclude_groups={"EL Testing", "Thermography Custom"}),
            "Shortcuts",
        )
        tabs.addTab(self._build_thermo_defects(), "Thermography Defects")
        tabs.addTab(self._build_el_testing(), "EL Defects")

        btn_reset = QPushButton("Reset to Defaults")
        btn_reset.clicked.connect(self._reset)
        btn_close = QDialogButtonBox(QDialogButtonBox.Close)
        btn_close.rejected.connect(self.close)

        bottom = QHBoxLayout()
        bottom.addWidget(btn_reset)
        bottom.addStretch()
        bottom.addWidget(btn_close)

        root = QVBoxLayout(self)
        root.addWidget(tabs)
        root.addLayout(bottom)

    # ------------------------------------------------------------------
    def _build_appearance(self) -> QWidget:
        splitter = QSplitter(Qt.Horizontal)

        # ---- Left: settings ----
        left = QWidget()
        vbox = QVBoxLayout(left)
        vbox.setAlignment(Qt.AlignTop)

        cg = QGroupBox("Polygon Colors")
        grid = QGridLayout(cg)
        grid.setColumnStretch(0, 1)
        color_defs = [
            ("Unannotated fill",         "color_unannotated_fill"),
            ("Unannotated border",        "color_unannotated_line"),
            ("Annotated fill",            "color_annotated_fill"),
            ("Annotated border",          "color_annotated_line"),
            ("Annotated+selected fill",   "color_annotated_selected_fill"),
            ("Selected fill",             "color_selected_fill"),
            ("Selected border",           "color_selected_line"),
            ("Vertex fill",               "color_vertex_fill"),
            ("Vertex border",             "color_vertex_border"),
            ("Vertex hover",              "color_vertex_hover"),
            ("Rotation handle fill",      "color_rot_fill"),
            ("Rotation handle border",    "color_rot_border"),
            ("Rotation line",             "color_rot_line"),
            ("Centroid dot",              "color_centroid"),
            ("Canvas background",         "color_canvas_bg"),
            ("Export overlay border",     "color_export_border"),
        ]
        for i, (lbl, key) in enumerate(color_defs):
            sw = _ColorSwatch(key)
            self._swatches.append(sw)
            _row(lbl, sw, grid, i)
        vbox.addWidget(cg)

        wg = QGroupBox("Line Widths (px)")
        wgrid = QGridLayout(wg)
        wgrid.setColumnStretch(0, 1)
        for i, (lbl, key, lo, hi, step) in enumerate([
            ("Unannotated border",  "lw_normal",    0.5, 10.0, 0.5),
            ("Annotated border",    "lw_annotated", 0.5, 10.0, 0.5),
            ("Selected border",     "lw_selected",  0.5, 10.0, 0.5),
            ("Export overlay (thermal)", "lw_export",        1.0, 20.0, 1.0),
            ("Export overlay (visual)",  "lw_export_visual", 1.0, 20.0, 1.0),
        ]):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setValue(float(prefs.get(key)))
            sp.setFixedWidth(80)
            sp.valueChanged.connect(lambda v, k=key: prefs.set(k, v))
            _row(lbl, sp, wgrid, i)
        vbox.addWidget(wg)

        hg = QGroupBox("Handle Sizes (px)")
        hgrid = QGridLayout(hg)
        hgrid.setColumnStretch(0, 1)
        for i, (lbl, key, lo, hi) in enumerate([
            ("Vertex radius",          "vertex_radius",     2, 20),
            ("Rotation handle radius", "rot_handle_radius", 4, 30),
            ("Rotation handle offset", "rot_handle_offset", 4, 50),
        ]):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setValue(int(prefs.get(key)))
            sp.setFixedWidth(80)
            sp.valueChanged.connect(lambda v, k=key: prefs.set(k, v))
            _row(lbl, sp, hgrid, i)
        vbox.addWidget(hg)

        splitter.addWidget(_make_scroll(left))

        # ---- Right: live preview ----
        right = QWidget()
        rvbox = QVBoxLayout(right)
        rvbox.setContentsMargins(4, 4, 4, 4)
        rvbox.addWidget(QLabel("<b>Live Preview</b>"))

        legend_grid = QGridLayout()
        for col, (txt, color) in enumerate([
            ("Unannotated", "#ffffff"),
            ("Annotated",   "#a00000"),
            ("Selected",    "#00dcff"),
            ("Ann+Sel",     "#dc2828"),
        ]):
            dot = QLabel("■")
            dot.setStyleSheet(f"color: {color}; font-size: 14px;")
            legend_grid.addWidget(dot, 0, col * 2)
            legend_grid.addWidget(QLabel(txt), 0, col * 2 + 1)
        rvbox.addLayout(legend_grid)

        self._preview = _PreviewCanvas(right)
        rvbox.addWidget(self._preview, stretch=1)

        splitter.addWidget(right)
        splitter.setSizes([420, 360])

        return splitter

    def _build_behavior(self) -> QWidget:
        inner = QWidget()
        vbox = QVBoxLayout(inner)
        vbox.setAlignment(Qt.AlignTop)

        bg = QGroupBox("Behavior")
        grid = QGridLayout(bg)
        grid.setColumnStretch(0, 1)

        zf = QDoubleSpinBox()
        zf.setRange(1.01, 3.0)
        zf.setSingleStep(0.01)
        zf.setDecimals(2)
        zf.setValue(float(prefs.get("zoom_factor")))
        zf.setFixedWidth(80)
        zf.valueChanged.connect(lambda v: prefs.set("zoom_factor", v))
        _row("Zoom factor (per scroll click)", zf, grid, 0)

        ud = QSpinBox()
        ud.setRange(10, 5000)
        ud.setSingleStep(10)
        ud.setValue(int(prefs.get("undo_depth")))
        ud.setFixedWidth(80)
        ud.valueChanged.connect(lambda v: prefs.set("undo_depth", v))
        _row("Undo stack depth", ud, grid, 1)

        vbox.addWidget(bg)

        pg = QGroupBox("Projection")
        pgrid = QGridLayout(pg)
        pgrid.setColumnStretch(0, 1)

        note = QLabel(
            "Each shapefile module is only drawn on the one overlapping photo "
            "where it projects closest to center, so the same physical module "
            "isn't annotated redundantly on every consecutive overlapping "
            "drone photo. Lower = smaller center window, more of each row "
            "left uncovered on any single image (annotate it on a "
            "neighboring photo instead). 100 = draw every visible module on "
            "every image that sees it, redundancy included.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #888; font-size: 10px;")
        pgrid.addWidget(note, 0, 0, 1, 2)

        cp = QSpinBox()
        cp.setRange(1, 100)
        cp.setSuffix(" %")
        cp.setValue(int(prefs.get("projection_center_pct")))
        cp.setFixedWidth(80)
        cp.valueChanged.connect(lambda v: prefs.set("projection_center_pct", v))
        _row("Center window for module projection", cp, pgrid, 1)

        vbox.addWidget(pg)
        vbox.addStretch()
        return inner

    def _build_performance(self) -> QWidget:
        inner = QWidget()
        vbox = QVBoxLayout(inner)
        vbox.setAlignment(Qt.AlignTop)

        pg = QGroupBox("Performance")
        grid = QGridLayout(pg)
        grid.setColumnStretch(0, 1)

        for i, (lbl, key, lo, hi, step) in enumerate([
            ("Image cache size (images)", "cache_size",    1,  50,    1),
            ("Thumbnail workers",         "thumb_workers", 1,  16,    1),
            ("Fast save interval (ms)",   "save_fast_ms",  100, 5000, 100),
            ("Slow save interval (ms)",   "save_slow_ms",  500, 60000, 500),
        ]):
            sp = QSpinBox()
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setValue(int(prefs.get(key)))
            sp.setFixedWidth(100)
            sp.valueChanged.connect(lambda v, k=key: prefs.set(k, v))
            _row(lbl, sp, grid, i)

        vbox.addWidget(pg)
        vbox.addStretch()
        return inner

    def _build_session(self) -> QWidget:
        inner = QWidget()
        vbox = QVBoxLayout(inner)
        vbox.setAlignment(Qt.AlignTop)

        sg = QGroupBox("Session")
        grid = QGridLayout(sg)
        grid.setColumnStretch(0, 1)

        mr = QSpinBox()
        mr.setRange(1, 50)
        mr.setValue(int(prefs.get("max_recent")))
        mr.setFixedWidth(80)
        mr.valueChanged.connect(lambda v: prefs.set("max_recent", v))
        _row("Max recent projects", mr, grid, 0)

        vbox.addWidget(sg)
        vbox.addStretch()
        return inner

    def _prepare_checkpoint(self, model_path: str, kind: str) -> bool:
        """Convert a picked .pt to what the app loads. True = safe to store.

        Already-converted paths and non-.pt files fall straight through; only a
        checkpoint with a missing or stale sibling costs anything.
        """
        from annotation_tool.ai.checkpoint_convert import needs_conversion

        if not needs_conversion(model_path, kind):
            return True

        name = Path(model_path).name
        if QMessageBox.question(
            self, "Convert checkpoint",
            f"{name} is a training checkpoint. The app runs it as "
            f".{kind}, so it has to be converted first.\n\n"
            "This runs the exporter in an isolated environment - the first "
            "time it may take a couple of minutes and needs an internet "
            "connection. The result is saved next to the checkpoint and "
            "reused from then on.\n\nConvert now?",
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes,
        ) != QMessageBox.Yes:
            return False

        progress = QProgressDialog(f"Converting {name}…", "", 0, 0, self)
        progress.setWindowTitle("Convert checkpoint")
        progress.setWindowModality(Qt.WindowModal)
        progress.setCancelButton(None)      # killing the exporter mid-write
        progress.setMinimumDuration(0)      # would leave a half-written model
        progress.setAutoClose(False)
        progress.show()

        result = {}
        worker = _ConvertThread(model_path, kind, self)
        worker.line.connect(
            lambda ln: progress.setLabelText(f"{name}\n{ln[-90:]}"))
        worker.done.connect(lambda out, err: result.update(out=out, err=err))
        worker.finished.connect(progress.close)
        worker.start()
        while worker.isRunning():
            QApplication.processEvents()
            worker.wait(50)
        progress.close()

        if result.get("out") is None:
            QMessageBox.critical(self, "Conversion failed",
                                 result.get("err") or "Unknown error.")
            return False
        return True

    def _model_group(self, *, title: str, pref_key: str, note_text: str,
                     placeholder: str, dialog_title: str,
                     file_filter: str = "PyTorch Model (*.pt);;All Files (*)",
                     conf_pref_key: str | None = None,
                     convert_kind: str | None = None) -> QGroupBox:
        """One model-path picker (Browse/Clear) bound to `pref_key`, optionally
        with a minimum-confidence spinbox bound to `conf_pref_key`.

        ``convert_kind`` ("onnx" / "npz") marks a picker whose model the app can
        only run in a converted form. Picking a .pt there converts it here and
        now, so the operator finds out immediately if it fails rather than on
        their first scan.
        """
        mg = QGroupBox(title)
        grid = QGridLayout(mg)
        grid.setColumnStretch(0, 1)

        note = QLabel(note_text)
        note.setWordWrap(True)
        note.setStyleSheet("color: #888; font-size: 10px;")
        grid.addWidget(note, 0, 0, 1, 2)

        model_path = prefs.get(pref_key) or ""
        path_display = QLineEdit()
        path_display.setText(model_path)
        path_display.setReadOnly(True)
        if not model_path:
            path_display.setPlaceholderText(placeholder)
        grid.addWidget(QLabel("Model path:"), 1, 0)
        grid.addWidget(path_display, 1, 1)

        def _browse():
            fpath, _ = QFileDialog.getOpenFileName(
                self, dialog_title, "", file_filter
            )
            if not fpath:
                return
            if convert_kind and not self._prepare_checkpoint(fpath, convert_kind):
                return
            prefs.set(pref_key, fpath)
            path_display.setText(fpath)

        def _clear():
            prefs.set(pref_key, "")
            path_display.setText("")

        btn_browse = QPushButton("Browse")
        btn_browse.setFixedWidth(100)
        btn_browse.clicked.connect(_browse)
        btn_clear = QPushButton("Clear")
        btn_clear.setFixedWidth(100)
        btn_clear.clicked.connect(_clear)

        hrow = QHBoxLayout()
        hrow.addWidget(btn_browse)
        hrow.addWidget(btn_clear)
        hrow.addStretch()
        grid.addLayout(hrow, 2, 1)

        if conf_pref_key is not None:
            sp_conf = QDoubleSpinBox()
            sp_conf.setRange(0.0, 1.0)
            sp_conf.setSingleStep(0.05)
            sp_conf.setDecimals(2)
            sp_conf.setValue(float(prefs.get(conf_pref_key)))
            sp_conf.setFixedWidth(80)
            sp_conf.valueChanged.connect(lambda v, k=conf_pref_key: prefs.set(k, v))
            grid.addWidget(QLabel("Min. confidence:"), 3, 0)
            grid.addWidget(sp_conf, 3, 1)

        return mg

    def _build_model(self) -> QWidget:
        inner = QWidget()
        vbox = QVBoxLayout(inner)
        vbox.setAlignment(Qt.AlignTop)

        from annotation_tool.ai.checkpoint_convert import CLASSIFIER, HOTSPOT
        from annotation_tool.generate.weights import classifier_available, weights_available

        _bundled_clf = ("A bundled anomaly classifier ships with the app; leave this "
                        "blank to use it." if classifier_available()
                        else "No bundled classifier found — select a .pt file.")
        vbox.addWidget(self._model_group(
            title="Anomaly Classifier (defect tagging)",
            pref_key="model_path",
            note_text=(
                "Select a trained YOLO classification model to override the default "
                "— either an exported .onnx or a .pt straight out of training, which "
                "is converted on selection. " + _bundled_clf + " Used to tag defects "
                "on already-annotated panels — press P to scan the current image."
            ),
            placeholder="(using bundled anomaly classifier)",
            dialog_title="Select Anomaly Classifier Model",
            file_filter=("YOLO classifier (*.onnx *.pt);;ONNX model (*.onnx);;"
                         "PyTorch checkpoint (*.pt);;All Files (*)"),
            conf_pref_key="classifier_conf",
            convert_kind=CLASSIFIER,
        ))

        _bundled_det = ("A bundled module detector ships with the app; leave this "
                        "blank to use it." if weights_available()
                        else "No bundled detector found — select a .pt file.")
        vbox.addWidget(self._model_group(
            title="Module Detector (shapefile generation)",
            pref_key="detector_model_path",
            note_text=(
                "Select a trained YOLO-OBB detection model (.pt file) to override the\n"
                "default. " + _bundled_det + " Used to locate panels and generate a "
                "shapefile from an image folder + DEM + cameras.xml."
            ),
            placeholder="(using bundled module detector)",
            dialog_title="Select Module Detector Model",
            conf_pref_key="detector_conf",
        ))

        vbox.addWidget(self._model_group(
            title="Hotspot Pattern Classifier (non-YOLO, CPU-only)",
            pref_key="hotspot_model_path",
            note_text=(
                "Select a model trained with train_hotspot.py (GPU-only trainer) "
                "— either an exported .npz or the .pt checkpoint, which is "
                "converted on selection. Classifies modules from numeric hotspot "
                "features (ΔT, temperature stats, hot-region shape/position) "
                "instead of raw pixels; inference itself needs no GPU. No bundled "
                "default; leave blank to disable. Press O to scan with this model."
            ),
            placeholder="(no hotspot model set — press O has no effect)",
            dialog_title="Select Hotspot Pattern Classifier Model",
            file_filter=("Hotspot model (*.npz *.pt);;Exported model (*.npz);;"
                         "PyTorch checkpoint (*.pt);;All Files (*)"),
            conf_pref_key="hotspot_conf",
            convert_kind=HOTSPOT,
        ))

        ig = QGroupBox("Inference Crop Inset (both classifiers)")
        igrid = QGridLayout(ig)
        igrid.setColumnStretch(0, 1)
        inote = QLabel(
            "Shrink each module polygon toward its center by this percent per "
            "side before scanning it — pulls the crop boundary back inside the "
            "real panel edge when polygons run a bit past it onto the dark "
            "inter-panel gap line or a neighboring module, so P/O scans score "
            "only that module's own pixels. 0 disables it. Inference-only — "
            "doesn't touch training crops or the stored polygon geometry, so "
            "it's safe to try and dial back if scan quality gets worse."
        )
        inote.setWordWrap(True)
        inote.setStyleSheet("color: #888; font-size: 10px;")
        igrid.addWidget(inote, 0, 0, 1, 2)

        sp_inset = QSpinBox()
        sp_inset.setRange(0, 40)
        sp_inset.setSuffix(" %")
        sp_inset.setValue(int(prefs.get("inference_crop_inset_pct")))
        sp_inset.setFixedWidth(80)
        sp_inset.valueChanged.connect(lambda v: prefs.set("inference_crop_inset_pct", v))
        igrid.addWidget(QLabel("Inset:"), 1, 0)
        igrid.addWidget(sp_inset, 1, 1)

        vbox.addWidget(ig)

        vbox.addStretch()
        return inner

    def _build_el_testing(self) -> QWidget:
        """EL marking screen — manage the defect vocabulary and its keys/colors."""
        _EL_FIXED = [
            ("Clear selected cells", None, "Space"),
            ("Module Pass",          None, "P"),
            ("Module Fail",          None, "L"),
            ("Default age: Old",     None, "O"),
            ("Default age: New",     None, "N"),
            ("Prev / next image",    None, "Left / Right"),
            ("Deselect",             None, "Esc"),
            ("Nudge grid",           None, "Shift + arrows"),
            ("Undo / Redo",          None, "Ctrl+Z / Ctrl+Shift+Z"),
            ("Save and export",      None, "Ctrl+S"),
        ]
        inner = self._build_shortcuts(
            only_groups={"EL Testing"},
            fixed=_EL_FIXED,
            hint="Defect keys for the EL marking screen. Double-click a row to rebind its key.",
        )
        table = inner.findChild(QTableWidget)
        toolbar = self._build_defect_crud_toolbar(
            table,
            add_fn=lambda name, color: el_defects.add_defect(name, color),
            remove_fn=el_defects.remove_defect,
            rename_fn=el_defects.rename_defect,
            recolor_fn=el_defects.set_color,
            get_color_fn=lambda name: EL_DEFECT_TYPES.get(name, "#808080"),
            is_removable_id=lambda action_id: action_id.startswith("el_defect_"),
        )
        inner.layout().insertWidget(0, toolbar)
        return inner

    def _build_defect_crud_toolbar(
        self, table: QTableWidget, *, add_fn, remove_fn, rename_fn, recolor_fn,
        get_color_fn, is_removable_id, category_choices: list[str] | None = None,
    ) -> QWidget:
        """Add/Rename/Recolor/Remove buttons acting on the selected row of a
        shortcut table built by _build_shortcuts. Shared by the EL and
        Thermography Defects tabs — same CRUD shape, different backing store."""
        bar = QWidget()
        h = QHBoxLayout(bar)
        h.setContentsMargins(0, 0, 0, 0)

        def _selected_name() -> str | None:
            row = table.currentRow()
            if row < 0:
                return None
            item = table.item(row, 0)
            if item is None:
                return None
            action_id = item.data(Qt.UserRole)
            if not action_id or not is_removable_id(action_id):
                return None
            return item.text()

        def _add():
            name, ok = QInputDialog.getText(self, "Add defect", "Defect name:")
            if not ok or not name.strip():
                return
            category = None
            if category_choices:
                category, ok = QInputDialog.getItem(
                    self, "Add defect", "Category:", category_choices, editable=False)
                if not ok:
                    return
            color = QColorDialog.getColor(QColor("#808080"), self, "Defect color")
            if not color.isValid():
                return
            ok = add_fn(name, category, color.name()) if category_choices else add_fn(name, color.name())
            if not ok:
                QMessageBox.warning(self, "Add defect", "A defect with that name already exists.")

        def _remove():
            name = _selected_name()
            if not name:
                QMessageBox.information(self, "Remove defect", "Select a defect row first.")
                return
            if QMessageBox.question(
                self, "Remove defect", f"Remove '{name}'? Existing annotations keep the name; "
                "it just leaves the picker/palette.",
            ) == QMessageBox.Yes:
                remove_fn(name)

        def _rename():
            name = _selected_name()
            if not name:
                QMessageBox.information(self, "Rename defect", "Select a defect row first.")
                return
            new_name, ok = QInputDialog.getText(self, "Rename defect", "New name:", text=name)
            if ok and new_name.strip() and new_name.strip() != name:
                if not rename_fn(name, new_name.strip()):
                    QMessageBox.warning(self, "Rename defect", "That name is already in use.")

        def _recolor():
            name = _selected_name()
            if not name:
                QMessageBox.information(self, "Recolor defect", "Select a defect row first.")
                return
            current = QColor(get_color_fn(name))
            color = QColorDialog.getColor(current, self, "Defect color")
            if color.isValid():
                recolor_fn(name, color.name())

        for label, slot in (
            ("Add…", _add), ("Rename…", _rename),
            ("Recolor…", _recolor), ("Remove", _remove),
        ):
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            h.addWidget(btn)
        h.addStretch()
        return bar

    def _build_thermo_defects(self) -> QWidget:
        """Thermography anomaly colors, plus local custom (annotation-only)
        defects with their own shortcut/color. See data/anomaly_types.py —
        the server registry stays the source of truth for the list itself;
        custom entries here are local and never reach training."""
        inner = QWidget()
        vbox = QVBoxLayout(inner)

        # ── Existing (registry) types: shortcut + color, same as EL Defects ──
        # Names come from the server and aren't add/rename/remove-able here,
        # but every one gets a rebindable key (double-click a row) and a
        # color, same UX as the EL Defects tab gives every EL defect.
        gb = QGroupBox("Existing thermography types (names come from the server)")
        gv = QVBoxLayout(gb)
        reg_action_ids = {anomaly_types.registry_action_id(n) for n in anomaly_types.registry_defect_names()}
        reg_shortcuts = self._build_shortcuts(
            only_action_ids=reg_action_ids,
            fixed=[],
            hint="Double-click a row to rebind its key. Colors apply to both thermal and visual annotation.",
        )
        reg_table = reg_shortcuts.findChild(QTableWidget)

        def _recolor_registry():
            row = reg_table.currentRow()
            if row < 0:
                return
            name = reg_table.item(row, 0).text()
            colors = dict(prefs.get("thermal_defect_colors") or {})
            current = QColor(colors.get(name, "#c81e1e"))
            color = QColorDialog.getColor(current, self, "Defect color")
            if color.isValid():
                colors[name] = color.name()
                prefs.set("thermal_defect_colors", colors)

        def _clear_registry_color():
            row = reg_table.currentRow()
            if row < 0:
                return
            name = reg_table.item(row, 0).text()
            colors = dict(prefs.get("thermal_defect_colors") or {})
            if colors.pop(name, None) is not None:
                prefs.set("thermal_defect_colors", colors)

        row_btns = QHBoxLayout()
        b1 = QPushButton("Recolor…")
        b1.clicked.connect(_recolor_registry)
        b2 = QPushButton("Clear color")
        b2.clicked.connect(_clear_registry_color)
        row_btns.addWidget(b1)
        row_btns.addWidget(b2)
        row_btns.addStretch()
        gv.addLayout(row_btns)
        gv.addWidget(reg_shortcuts)
        vbox.addWidget(gb, stretch=1)

        # ── Custom (local, annotation-only) defects: full CRUD + shortcut ──
        gb2 = QGroupBox("Custom defects (local only — not exported to training)")
        gv2 = QVBoxLayout(gb2)
        custom_shortcuts = self._build_shortcuts(
            only_groups={"Thermography Custom"},
            fixed=[],
            hint="Local defects added here get their own colour and an optional "
                 "keyboard shortcut. They're usable for annotation but are kept "
                 "out of the training export.",
        )
        custom_table = custom_shortcuts.findChild(QTableWidget)

        def _color_of(name: str) -> str:
            for d in anomaly_types.custom_defects():
                if d["name"] == name:
                    return d.get("color", "#808080")
            return "#808080"

        def _set_shared_color(name: str, color: str) -> None:
            colors = dict(prefs.get("thermal_defect_colors") or {})
            colors[name] = color
            prefs.set("thermal_defect_colors", colors)

        def _add_custom(name: str, category: str, color: str) -> bool:
            ok = anomaly_types.add_custom_defect(name, category, color)
            if ok:
                _set_shared_color(name, color)
            return ok

        def _recolor_custom(name: str, color: str) -> bool:
            # Updates BOTH the custom-defect record and the shared
            # thermal_defect_colors map the canvas actually reads.
            ok = anomaly_types.set_custom_defect_color(name, color)
            _set_shared_color(name, color)
            return ok

        toolbar2 = self._build_defect_crud_toolbar(
            custom_table,
            add_fn=_add_custom,
            remove_fn=anomaly_types.remove_custom_defect,
            rename_fn=anomaly_types.rename_custom_defect,
            recolor_fn=_recolor_custom,
            get_color_fn=_color_of,
            is_removable_id=lambda action_id: action_id.startswith("thermal_custom_"),
            category_choices=["THERMAL", "VISUAL"],
        )

        gv2.addWidget(toolbar2)
        gv2.addWidget(custom_shortcuts)
        vbox.addWidget(gb2, stretch=1)

        return inner

    def _build_shortcuts(
        self,
        only_groups: set[str] | None = None,
        exclude_groups: set[str] | None = None,
        only_action_ids: set[str] | None = None,
        fixed: list | None = None,
        hint: str = "Double-click a row to edit its key. Fixed aliases cannot be changed.",
    ) -> QWidget:
        _FIXED = fixed if fixed is not None else [
            ("Application",      None,  ""),
            ("Open preferences", None,  "Ctrl+,"),
            ("New session",      None,  "Ctrl+N"),
            ("Quit",             None,  "Ctrl+Q"),
            ("Show shortcuts",   None,  "?"),
            ("Pan",              None,  "Alt + drag"),
            ("Next image (alt)", None,  "N / Right / PageDown  (fixed aliases)"),
            ("Prev image (alt)", None,  "A / M / PageUp  (fixed aliases)"),
            ("Clear selected (alt)", None, "Backspace  (fixed alias)"),
            ("Box select",       None,  "Left-drag on empty photo (Shift adds)"),
            ("Redo (alt)",       None,  "Ctrl+Shift+Z  (fixed alias)"),
            ("Zoom in (alt)",    None,  "=  (fixed alias)"),
            ("Dust (alt)",       None,  "D  (fixed alias)"),
            ("Vegetation (alt)", None,  "V  (fixed alias)"),
            ("Short Circuit (alt)", None, "S  (fixed alias)"),
        ]

        _ACTION_ID = Qt.UserRole

        inner = QWidget()
        vbox = QVBoxLayout(inner)

        hint_label = QLabel(hint)
        hint_label.setStyleSheet("color: #888; font-size: 10px;")
        vbox.addWidget(hint_label)

        search = QLineEdit()
        search.setPlaceholderText("Search shortcuts…")
        search.setClearButtonEnabled(True)
        vbox.addWidget(search)

        table = QTableWidget(0, 2)
        table.setHorizontalHeaderLabels(["Action", "Key"])
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setAlternatingRowColors(True)

        def _add_header_row(group: str) -> None:
            row = table.rowCount()
            table.insertRow(row)
            item = QTableWidgetItem(group)
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            item.setForeground(table.palette().highlight().color())
            item.setFlags(Qt.ItemIsEnabled)
            table.setItem(row, 0, item)
            table.setItem(row, 1, QTableWidgetItem(""))

        def _add_row(label: str, key_display: str, action_id: str | None) -> None:
            row = table.rowCount()
            table.insertRow(row)
            a_item = QTableWidgetItem(label)
            k_item = QTableWidgetItem(key_display)
            # EL / custom-thermal rows are named after the defect, so they
            # can carry its colour chip — the same cue the marking
            # palette / canvas uses.
            chip_color = EL_DEFECT_TYPES.get(label) or (prefs.get("thermal_defect_colors") or {}).get(label)
            if chip_color:
                px = QPixmap(12, 12)
                px.fill(QColor(chip_color))
                a_item.setIcon(QIcon(px))
            if action_id:
                a_item.setData(_ACTION_ID, action_id)
                k_item.setData(_ACTION_ID, action_id)
            else:
                a_item.setForeground(table.palette().mid().color())
                k_item.setForeground(table.palette().mid().color())
            table.setItem(row, 0, a_item)
            table.setItem(row, 1, k_item)

        # One group on its own tab (or an explicit action-id pick, which is
        # always a single synthetic list) needs no header row repeating the
        # tab name.
        show_groups = only_action_ids is None and (only_groups is None or len(only_groups) > 1)

        def _populate(filter_text: str = "") -> None:
            ft = filter_text.lower()
            table.setRowCount(0)
            current_group = None

            # Configurable shortcuts grouped
            for action_id, label, default, group in SHORTCUT_REGISTRY:
                if only_action_ids is not None:
                    if action_id not in only_action_ids:
                        continue
                elif only_groups is not None and group not in only_groups:
                    continue
                if exclude_groups and group in exclude_groups:
                    continue
                key_display = prefs.get(f"shortcut_{action_id}") or default or "(unbound)"
                if ft and not (ft in label.lower() or ft in key_display.lower()):
                    continue
                if show_groups and group != current_group:
                    current_group = group
                    _add_header_row(group)
                _add_row(label, key_display, action_id)

            # Fixed shortcuts
            fixed_shown = False
            for label, _, key_display in _FIXED:
                if ft and not (ft in label.lower() or ft in key_display.lower()):
                    continue
                if not fixed_shown:
                    _add_header_row("Fixed (not editable)")
                    fixed_shown = True
                _add_row(label, key_display, None)

        _populate()
        search.textChanged.connect(_populate)

        def _on_double_click(row: int, col: int) -> None:
            action_item = table.item(row, 0)
            if not action_item:
                return
            action_id = action_item.data(_ACTION_ID)
            if not action_id:
                return
            reg_entry = next((r for r in SHORTCUT_REGISTRY if r[0] == action_id), None)
            if not reg_entry:
                return
            dlg = _KeyCaptureDialog(action_id, reg_entry[1], self)
            if dlg.exec_() == QDialog.Accepted:
                _populate(search.text())

        table.cellDoubleClicked.connect(_on_double_click)

        # Hot-reload table when prefs change externally - including a
        # defect being added/renamed/removed, which changes the row set
        # itself rather than just a key binding.
        def _on_pref_changed(key: str) -> None:
            if key.startswith("shortcut_") or key in (
                "", "el_defects", "thermal_custom_defects", "thermal_defect_colors",
            ):
                _populate(search.text())

        prefs.changed.connect(_on_pref_changed)

        vbox.addWidget(table)
        return inner

    def _reset(self):
        prefs.reset_to_defaults()
        # Reopen with fresh widgets
        self.close()
        dlg = SettingsDialog(self.parent())
        dlg.show()
