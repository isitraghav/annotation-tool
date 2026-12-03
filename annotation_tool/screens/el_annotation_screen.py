"""EL marking screen: grid canvas, cell dialogs, per-image stats and exports."""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

from PyQt5.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QKeySequence, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QShortcut,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from annotation_tool.canvas.grid_canvas import GridCanvas
from annotation_tool.data import el_export
from annotation_tool.data.el_defects import (
    DEFECT_TYPES,
    defect_color,
    defect_shortcut,
    grid_name,
    shortcuts,
)
from annotation_tool.data.preferences import prefs
from annotation_tool.data.el_project import ELProject, ELSessionManager, cell_key

NUDGE_STEP = 5  # original-image pixels per press

_PASS_GREEN = "#2e9e4f"
_FAIL_RED = "#d64545"


@lru_cache(maxsize=64)
def _swatch(color: str, size: int = 12) -> QIcon:
    """Solid colour chip, so a defect is recognised without reading its name.

    Cached: the marked-cell list is rebuilt on every keystroke, and painting a
    pixmap per row would be hundreds of them a second on a 30x30 grid.
    """
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setBrush(QColor(color))
    painter.setPen(QColor("#1e1e20"))
    painter.drawRect(0, 0, size - 1, size - 1)
    painter.end()
    return QIcon(pixmap)


class _ExportSignals(QObject):
    """Signals for _ExportTask; QRunnable is not a QObject, so it cannot own them."""

    finished = pyqtSignal(str, str)  # image name, error ("" on success)


class _ExportTask(QRunnable):
    """Export one image off the UI thread.

    The project handed in is a snapshot: the user carries on marking the next
    image while this runs, and the export must see the state as it was when
    they left.
    """

    def __init__(self, project: ELProject, image_name: str, signals: _ExportSignals):
        super().__init__()
        self._project = project
        self._image = image_name
        self._signals = signals

    def run(self) -> None:
        error = ""
        try:
            el_export.export_all(self._project, self._image)
        except Exception as exc:  # noqa: BLE001 - reported to the UI, never raised into the pool
            error = str(exc)
        self._signals.finished.emit(self._image, error)


class ModuleStatusDialog(QDialog):
    """Pass/Fail for the whole module, asked when leaving an image.

    Pre-selected from what was marked - a module with defects is almost always
    a Fail - so the common case is one Enter press, not a decision.
    """

    def __init__(self, image_name: str, failed_cells: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Module status")
        self.setMinimumWidth(340)

        layout = QVBoxLayout(self)

        heading = QLabel(f"<b>{image_name}</b>")
        heading.setWordWrap(True)
        summary = QLabel(
            f"{failed_cells} defective cell(s) marked."
            if failed_cells
            else "No defects marked."
        )
        summary.setStyleSheet("color: #8a8a92;")
        layout.addWidget(heading)
        layout.addWidget(summary)

        row = QHBoxLayout()
        self._pass = QRadioButton("Pass")
        self._fail = QRadioButton("Fail")
        self._pass.setStyleSheet("color: #2e9e4f; font-weight: bold;")
        self._fail.setStyleSheet("color: #d64545; font-weight: bold;")
        (self._fail if failed_cells else self._pass).setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self._pass)
        group.addButton(self._fail)
        row.addWidget(self._pass)
        row.addWidget(self._fail)
        layout.addLayout(row)

        self._remember = QCheckBox("Decide from marks for the rest of this session")
        self._remember.setToolTip(
            "Any defect marked means Fail, none means Pass. You can still override "
            "a module from the panel on the right."
        )
        layout.addWidget(self._remember)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Save and continue")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def status(self) -> str:
        return "Pass" if self._pass.isChecked() else "Fail"

    @property
    def remember(self) -> bool:
        return self._remember.isChecked()


class ELAnnotationScreen(QWidget):
    """The EL equivalent of the thermography annotation screen."""

    back_requested = pyqtSignal()

    def __init__(self, project: ELProject, parent=None):
        super().__init__(parent)
        self.project = project
        self.session = ELSessionManager(project, self)
        self._default_age = "Old"
        # Set by the module-status dialog when the user opts out of being asked.
        self._auto_module_status = False

        # Exports run one at a time on a worker thread: they are seconds of
        # disk work per image (a 30x30 grid is 900 cutout files), and marking
        # the next image must not wait for them.
        self._export_pool = QThreadPool(self)
        self._export_pool.setMaxThreadCount(1)
        self._export_signals = _ExportSignals(self)
        self._export_signals.finished.connect(self._on_export_finished)
        self._pending_exports = 0
        # image name -> fingerprint of what was last exported, so paging back
        # and forth does not re-export an image nobody changed.
        self._exported: dict[str, str] = {}
        self._export_errors: dict[str, str] = {}

        self._build()
        self._install_shortcuts()
        self.canvas.set_project(project)
        self._load_current_image()

    # ── UI ───────────────────────────────────────────────────────────────────

    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        centre = QVBoxLayout()
        centre.setSpacing(6)
        self.canvas = GridCanvas()
        # Clicking the canvas must not move focus off the screen, or the
        # marking keys stop firing.
        self.canvas.setFocusPolicy(Qt.NoFocus)
        self.canvas.cell_clicked.connect(self._on_cell_clicked)
        self.canvas.cell_toggled.connect(self._on_cell_toggled)
        self.canvas.cell_split.connect(self._on_cell_split)
        centre.addWidget(self.canvas, 1)
        centre.addWidget(self._build_nav())
        holder = QWidget()
        holder.setLayout(centre)

        # A splitter rather than fixed widths: the panels carry long file names
        # and defect names, and how much room those need is the operator's call,
        # not ours.
        self._splitter = QSplitter(Qt.Horizontal)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.addWidget(self._build_left_panel())
        self._splitter.addWidget(holder)
        self._splitter.addWidget(self._build_right_panel())
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setSizes([260, 900, 300])
        root.addWidget(self._splitter)

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(200)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        back = QPushButton("← Home")
        back.clicked.connect(self._on_back)
        layout.addWidget(back)

        info = QGroupBox("Session")
        info_layout = QVBoxLayout(info)
        self._grid_label = QLabel(f"Grid: {self.project.grid_rows} x {self.project.grid_cols}")
        self._output_label = QLabel()
        self._output_label.setWordWrap(True)
        self._output_label.setStyleSheet("color: #8a8a92; font-size: 11px;")
        change_output = QPushButton("Change output folder…")
        change_output.clicked.connect(self._pick_output)
        info_layout.addWidget(self._grid_label)
        info_layout.addWidget(self._output_label)
        info_layout.addWidget(change_output)
        layout.addWidget(info)

        images_box = QGroupBox(f"Images ({len(self.project.image_files)})")
        images_layout = QVBoxLayout(images_box)
        images_layout.setContentsMargins(6, 6, 6, 6)
        self._image_list = QListWidget()
        # A session can hold thousands of images; both of these keep the list
        # from laying out every row it is not showing.
        self._image_list.setUniformItemSizes(True)
        self._image_list.setLayoutMode(QListWidget.Batched)
        self._image_list.setStyleSheet(
            "QListWidget { background-color: #232326; border: 1px solid #3c3c40; "
            "font-size: 11px; }"
            "QListWidget::item { padding: 3px 6px; }"
            "QListWidget::item:selected { background-color: #7a4bab; color: white; }"
        )
        for name in self.project.image_files:
            item = QListWidgetItem(name)
            item.setToolTip(name)
            self._image_list.addItem(item)
        self._image_list.currentRowChanged.connect(self._on_image_row_changed)
        images_layout.addWidget(self._image_list)
        layout.addWidget(images_box, 1)

        align = QGroupBox("Cell alignment")
        align_layout = QVBoxLayout(align)
        self._selection_label = QLabel("No cells selected")
        self._selection_label.setStyleSheet("font-size: 11px;")
        self._offset_label = QLabel("Offset: (0, 0)")
        self._offset_label.setStyleSheet("color: #8a8a92; font-size: 11px;")
        align_layout.addWidget(self._selection_label)
        align_layout.addWidget(self._offset_label)

        pad = QGridLayout()
        self._nudge_buttons = []
        for text, dx, dy, row, col in (
            ("↑", 0, -NUDGE_STEP, 0, 1),
            ("←", -NUDGE_STEP, 0, 1, 0),
            ("→", NUDGE_STEP, 0, 1, 2),
            ("↓", 0, NUDGE_STEP, 2, 1),
        ):
            button = QPushButton(text)
            button.setFixedSize(36, 28)
            button.setEnabled(False)
            button.clicked.connect(lambda _, x=dx, y=dy: self._nudge(x, y))
            pad.addWidget(button, row, col)
            self._nudge_buttons.append(button)
        align_layout.addLayout(pad)

        self._reset_btn = QPushButton("Reset offset")
        self._reset_btn.setEnabled(False)
        self._reset_btn.clicked.connect(self._reset_offsets)
        self._select_all_btn = QPushButton("Select all  (Ctrl+A)")
        self._select_all_btn.clicked.connect(self._select_all)
        self._deselect_btn = QPushButton("Deselect all  (Esc)")
        self._deselect_btn.setEnabled(False)
        self._deselect_btn.clicked.connect(self._deselect)
        select_row = QHBoxLayout()
        select_row.addWidget(self._select_all_btn)
        select_row.addWidget(self._deselect_btn)
        align_layout.addWidget(self._reset_btn)
        align_layout.addLayout(select_row)

        hint = QLabel("Click a cell to select it; right-click adds/removes cells. Ctrl+click splits a cell vertically, Alt+click horizontally.")
        hint.setStyleSheet("color: #8a8a92; font-size: 10px;")
        hint.setWordWrap(True)
        align_layout.addWidget(hint)
        layout.addWidget(align)

        view = QGroupBox("View")
        view_layout = QVBoxLayout(view)
        self._grid_toggle = QCheckBox("Show grid")
        self._grid_toggle.setChecked(True)
        self._grid_toggle.toggled.connect(self.canvas_set_grid_visible)
        view_layout.addWidget(self._grid_toggle)
        zoom_row = QHBoxLayout()
        for text, action in (("−", lambda: self.canvas.zoom_by(1 / 1.25)),
                             ("+", lambda: self.canvas.zoom_by(1.25)),
                             ("Fit", lambda: self.canvas.fit_to_window())):
            button = QPushButton(text)
            button.clicked.connect(action)
            zoom_row.addWidget(button)
        view_layout.addLayout(zoom_row)
        layout.addWidget(view)

        return panel

    def _build_cell_editor(self) -> QWidget:
        """Properties of the current selection, edited in place.

        A dialog per click would put a modal between the marker and the next
        cell, thousands of times a session - so clicking selects, and the
        sidebar marks.
        """
        box = QGroupBox("Selected cell")
        layout = QVBoxLayout(box)
        layout.setSpacing(6)

        self._editor_label = QLabel("Click a cell on the image")
        self._editor_label.setStyleSheet("font-weight: bold; color: #d8d8dc;")
        self._editor_label.setWordWrap(True)
        layout.addWidget(self._editor_label)

        self._editor_current = QLabel()
        self._editor_current.setStyleSheet("font-size: 11px; color: #8a8a92;")
        self._editor_current.setWordWrap(True)
        layout.addWidget(self._editor_current)

        age_row = QHBoxLayout()
        self._age_old = QRadioButton("Old")
        self._age_new = QRadioButton("New")
        self._age_old.setChecked(True)
        self._age_old.setToolTip("Outline drawn black  (shortcut O)")
        self._age_new.setToolTip("Outline drawn in the defect colour  (shortcut N)")
        self._age_old.toggled.connect(self._on_age_changed)
        age_row.addWidget(QLabel("Age:"))
        age_row.addWidget(self._age_old)
        age_row.addWidget(self._age_new)
        age_row.addStretch(1)
        layout.addLayout(age_row)

        # Named for the cell, not the module: "Pass" here would read as the
        # image verdict, which is what P/L below do.
        self._clear_cell_btn = QPushButton("Clear cell  (Space)")
        self._clear_cell_btn.setEnabled(False)
        self._clear_cell_btn.clicked.connect(self._clear_selected_cells)
        layout.addWidget(self._clear_cell_btn)
        return box

    def _on_age_changed(self, _checked: bool = False) -> None:
        """The age radio is both the default for new marks and an edit of marked ones."""
        self._default_age = "Old" if self._age_old.isChecked() else "New"

        marks = self.project.marks()
        touched = [cell for cell in self.canvas.selected if cell_key(*cell) in marks]
        if not touched:
            return

        self.session.checkpoint()
        for row, col, part in touched:
            existing = marks[cell_key(row, col, part)]
            self.project.set_cell(row, col, existing["defect_type"], self._default_age, part)
        self.session.mark_dirty()
        self.canvas.refresh()
        self._refresh_lists()
        self._refresh_editor()

    def _refresh_editor(self) -> None:
        cells = self.canvas.selected
        marks = self.project.marks()
        self._clear_cell_btn.setEnabled(bool(cells))

        if not cells:
            self._editor_label.setText("Click a cell on the image")
            self._editor_current.setText("")
            return

        if len(cells) == 1:
            row, col, part = next(iter(cells))
            self._editor_label.setText(f"Cell {self.project.cell_name(row, col, part)}")
            existing = marks.get(cell_key(row, col, part))
            if existing:
                age = existing.get("defect_age", "New")
                color = defect_color(existing["defect_type"], age)
                self._editor_current.setText(
                    f"<span style='color:{color}'>&#9632;</span> "
                    f"{existing['defect_type']} · {age}"
                )
            else:
                self._editor_current.setText("Not marked - pick a defect below")
            self._highlight_palette(existing["defect_type"] if existing else None)
        else:
            self._editor_label.setText(f"{len(cells)} cells selected")
            marked = self._selected_marks()
            types = {m["defect_type"] for m in marked}
            ages = {m.get("defect_age", "New") for m in marked}
            if not marked:
                summary = "None marked - pick a defect to mark all of them"
            elif len(types) == 1 and len(ages) == 1:
                color = defect_color(next(iter(types)), next(iter(ages)))
                summary = (
                    f"<span style='color:{color}'>&#9632;</span> "
                    f"{len(marked)} marked · {next(iter(types))} · {next(iter(ages))}"
                )
            else:
                kind = "mixed defects" if len(types) > 1 else next(iter(types))
                age = "mixed age" if len(ages) > 1 else next(iter(ages))
                summary = f"{len(marked)} of {len(cells)} marked · {kind} · {age}"
            self._editor_current.setText(summary + "<br>Picking a defect or age applies to all")
            self._highlight_palette(next(iter(types)) if len(types) == 1 else None)

    def _highlight_palette(self, defect_type: str | None) -> None:
        """Show which defect the selected cell carries."""
        self._palette.blockSignals(True)
        if defect_type is None:
            self._palette.clearSelection()
        else:
            item = self._palette_items.get(defect_type)
            if item:
                self._palette.setCurrentItem(item)
        self._palette.blockSignals(False)

    def _build_palette(self) -> QWidget:
        """Defect list doubling as the keyboard legend.

        Marking is the thing done thousands of times a session, so each type gets
        a key: select cells, press the key, done - no dialog in the common case.
        """
        box = QGroupBox("Defects")
        outer = QVBoxLayout(box)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(4)

        self._palette = QListWidget()
        self._palette.setIconSize(QSize(12, 12))
        self._palette.setAlternatingRowColors(True)
        self._palette.setStyleSheet(
            "QListWidget { background-color: #232326; border: 1px solid #3c3c40; "
            "font-size: 11px; }"
            "QListWidget::item { padding: 4px 6px; }"
            "QListWidget::item:alternate { background-color: #26262a; }"
            "QListWidget::item:selected { background-color: #7a4bab; color: white; }"
            "QListWidget::item:hover { background-color: #35353a; }"
        )
        # One click marks; no need to select then confirm.
        self._palette.itemClicked.connect(self._on_palette_clicked)

        self._palette_items: dict[str, QListWidgetItem] = {}
        for defect in DEFECT_TYPES:
            item = QListWidgetItem(_swatch(DEFECT_TYPES[defect]), defect)
            item.setData(Qt.UserRole, defect)
            self._palette.addItem(item)
            self._palette_items[defect] = item
        self._refresh_palette_keys()
        outer.addWidget(self._palette)

        legend = QLabel(
            "Click or press its key to mark the selection.\n"
            "Space clears · O/N age · P/L module Pass/Fail · ←/→ image · Ctrl+A all\n"
            "Grid toggle and defect keys: Preferences (Ctrl+,) › EL Testing."
        )
        legend.setStyleSheet("color: #8a8a92; font-size: 10px;")
        legend.setWordWrap(True)
        outer.addWidget(legend)
        return box

    def _on_palette_clicked(self, item: QListWidgetItem) -> None:
        defect = item.data(Qt.UserRole)
        if defect:
            self._apply_defect(defect)

    def _bind(self, key, slot) -> None:
        """Scope every shortcut to this screen.

        The thermography screen binds single keys too, and both screens live in
        the same QStackedWidget - window-scoped shortcuts would collide and Qt
        would fire neither.
        """
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        shortcut.activated.connect(slot)

    def _install_defect_shortcuts(self) -> None:
        """(Re)bind the user-configurable EL keys from preferences."""
        for sc in getattr(self, "_defect_shortcuts", []):
            sc.setEnabled(False)
            sc.setParent(None)
        self._defect_shortcuts = []

        # One key, one action (screens/shortcut_map.py): a defect key equal to
        # a fixed EL key, or to another defect's key once case is ignored ("w"
        # and "W"), would make Qt fire neither. The fixed key keeps it, then
        # the first defect; the rest are reported instead of silently dying.
        from annotation_tool.screens import shortcut_map as sm
        taken = {sm.norm(k): label for k, label in sm.EL_FIXED.items()}
        taken.update({sm.norm(k): f"{label} (menu)" for k, label in sm.WINDOW_KEYS.items()})
        clashes: list[str] = []

        def add(key, slot, label=""):
            k = sm.norm(key)
            if not k:
                return
            if k in taken:
                clashes.append(f'"{k}" ({label}) is already {taken[k]}')
                return
            taken[k] = label
            sc = QShortcut(QKeySequence(k), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)
            self._defect_shortcuts.append(sc)

        add(prefs.get("shortcut_el_toggle_grid"), self._toggle_grid, "Toggle grid")
        for key, defect in shortcuts().items():
            add(key, lambda d=defect: self._apply_defect(d), defect)
        if clashes:
            msg = "Shortcut clash: " + "; ".join(clashes) + ". Change it in Preferences (Ctrl+,)."
            print(msg)
            if hasattr(self, "_flash"):
                try:
                    self._flash(msg)
                except Exception:  # noqa: BLE001 - called before the UI exists
                    pass

    def _toggle_grid(self) -> None:
        """Flip the checkbox, not the canvas — it is what drives visibility."""
        self._grid_toggle.setChecked(not self._grid_toggle.isChecked())

    def _refresh_palette_keys(self) -> None:
        """Palette doubles as the legend, so it has to track rebinds."""
        grid_key = prefs.get("shortcut_el_toggle_grid")
        toggle = getattr(self, "_grid_toggle", None)
        if toggle is not None:
            toggle.setText(f"Show grid  ({grid_key})" if grid_key else "Show grid")

        keys = defect_shortcut()
        for defect, item in self._palette_items.items():
            key = keys.get(defect, "")
            item.setText(f"{key}   {defect}" if key else f"—   {defect}")
            item.setToolTip(
                f"{defect}  —  shortcut {key}" if key
                else f"{defect}  —  no shortcut (set one in Preferences > EL Testing)"
            )

    def _on_pref_changed(self, key: str) -> None:
        if key.startswith("shortcut_el_") or key == "":
            self._install_defect_shortcuts()
            self._refresh_palette_keys()

    def _install_shortcuts(self) -> None:
        # Focus has to live on this screen for WidgetWithChildrenShortcut to fire.
        self.setFocusPolicy(Qt.StrongFocus)
        self._defect_shortcuts: list[QShortcut] = []
        self._install_defect_shortcuts()
        prefs.changed.connect(self._on_pref_changed)

        # Space marks the selection good again - the other half of triage.
        self._bind(Qt.Key_Space, self._clear_selected_cells)
        self._bind("P", lambda: self._set_module_status("Pass"))
        self._bind("L", lambda: self._set_module_status("Fail"))
        self._bind("O", lambda: self._age_old.setChecked(True))
        self._bind("N", lambda: self._age_new.setChecked(True))
        self._bind(Qt.Key_Left, lambda: self._go(-1))
        self._bind(Qt.Key_Right, lambda: self._go(1))
        self._bind(Qt.Key_Escape, self._deselect)
        self._bind("Ctrl+A", self._select_all)
        # Shift+arrows nudge, so plain arrows can stay on image navigation.
        for keys, dx, dy in (
            ("Shift+Up", 0, -NUDGE_STEP),
            ("Shift+Down", 0, NUDGE_STEP),
            ("Shift+Left", -NUDGE_STEP, 0),
            ("Shift+Right", NUDGE_STEP, 0),
        ):
            self._bind(keys, lambda x=dx, y=dy: self._nudge(x, y))
        self._bind("Ctrl+Z", self._undo)
        self._bind("Ctrl+Shift+Z", self._redo)
        self._bind("Ctrl+S", self._save_and_export)

    def _apply_defect(self, defect_type: str) -> None:
        """Mark every selected cell with this defect, at the current default age."""
        cells = self.canvas.selected
        if not cells:
            self._flash("Select cells first (click, right-click or Ctrl+A), then press a defect key")
            return

        self.session.checkpoint()
        for row, col, part in cells:
            self.project.set_cell(row, col, defect_type, self._default_age, part)
        self.session.mark_dirty()
        self._refresh_all()
        key = defect_shortcut().get(defect_type, "")
        self._flash(f"{len(cells)} cell(s) → {defect_type} ({self._default_age}) [{key}]")

    def _clear_selected_cells(self) -> None:
        cells = self.canvas.selected
        if not cells:
            return
        self.session.checkpoint()
        for cell in cells:
            self.project.clear_cell(*cell)
        self.session.mark_dirty()
        self._deselect()
        self._refresh_all()
        self._flash(f"{len(cells)} cell(s) cleared")

    def _undo(self) -> None:
        if self.session.undo():
            self._deselect()
            self._refresh_all()
            self._flash("Undo")

    def _redo(self) -> None:
        if self.session.redo():
            self._deselect()
            self._refresh_all()
            self._flash("Redo")

    def _flash(self, message: str) -> None:
        """Transient feedback in the nav bar; the next refresh overwrites it."""
        self._status_label.setText(message)

    def _build_nav(self) -> QWidget:
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)

        self._prev_btn = QPushButton("◀ Previous")
        self._prev_btn.clicked.connect(lambda: self._go(-1))
        self._next_btn = QPushButton("Next ▶")
        self._next_btn.clicked.connect(lambda: self._go(1))

        self._status_label = QLabel()
        self._status_label.setAlignment(Qt.AlignCenter)

        self._clear_btn = QPushButton("Clear marks")
        self._clear_btn.clicked.connect(self._clear_marks)
        self._save_btn = QPushButton("Save && export")
        self._save_btn.setStyleSheet(
            "background-color: #7a4bab; color: white; font-weight: bold; padding: 6px 16px;"
        )
        self._save_btn.clicked.connect(self._save_and_export)

        layout.addWidget(self._prev_btn)
        layout.addWidget(self._next_btn)
        self._export_label = QLabel()
        self._export_label.setStyleSheet("color: #8a8a92; font-size: 11px;")

        layout.addWidget(self._status_label, 1)
        layout.addWidget(self._export_label)
        layout.addWidget(self._clear_btn)
        layout.addWidget(self._save_btn)
        return bar

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(240)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        layout.addWidget(self._build_cell_editor())
        layout.addWidget(self._build_palette(), 2)

        marked_box = QGroupBox("Marked cells")
        marked_layout = QVBoxLayout(marked_box)
        self._cell_list = QListWidget()
        self._cell_list.itemDoubleClicked.connect(self._edit_from_list)
        marked_layout.addWidget(self._cell_list)
        layout.addWidget(marked_box, 2)

        summary_box = QGroupBox("Summary")
        summary_layout = QVBoxLayout(summary_box)
        self._summary_list = QListWidget()
        summary_layout.addWidget(self._summary_list)
        layout.addWidget(summary_box, 1)

        stats_box = QGroupBox("Module")
        stats_layout = QVBoxLayout(stats_box)
        self._total_label = QLabel()
        self._failed_label = QLabel()
        self._passed_label = QLabel()
        for widget in (self._total_label, self._failed_label, self._passed_label):
            widget.setStyleSheet("font-size: 11px;")
            stats_layout.addWidget(widget)

        self._module_label = QLabel()
        self._module_label.setAlignment(Qt.AlignCenter)
        stats_layout.addWidget(self._module_label)

        # The verdict for the whole image, next to each other because they are
        # one decision with two answers.
        status_row = QHBoxLayout()
        self._pass_btn = QPushButton("Pass  (P)")
        self._pass_btn.clicked.connect(lambda: self._set_module_status("Pass"))
        self._fail_btn = QPushButton("Fail  (L)")
        self._fail_btn.clicked.connect(lambda: self._set_module_status("Fail"))
        for button, color in ((self._pass_btn, _PASS_GREEN), (self._fail_btn, _FAIL_RED)):
            button.setCursor(Qt.PointingHandCursor)
            button.setMinimumHeight(30)
            button.setProperty("baseColor", color)
            status_row.addWidget(button)
        stats_layout.addLayout(status_row)
        layout.addWidget(stats_box)

        return panel

    def _on_back(self) -> None:
        """Leaving the screen commits the current image, like moving off it does."""
        if self._ensure_module_status():
            self._queue_export(self.project.current_image)
        self.session.save()
        self.back_requested.emit()

    def canvas_set_grid_visible(self, visible: bool) -> None:
        self.canvas.set_grid_visible(visible)

    # ── image navigation ─────────────────────────────────────────────────────

    def _load_current_image(self) -> None:
        path = self.project.current_image_path
        if not path or not self.canvas.load_image(path):
            self._status_label.setText("No image")
            return
        self._deselect()
        self._refresh_all()

    def _go(self, delta: int) -> None:
        self._goto(self.project.current_index + delta)

    def _goto(self, index: int) -> None:
        if index == self.project.current_index or not (
            0 <= index < len(self.project.image_files)
        ):
            self._sync_image_row()
            return

        # Record the verdict for the image being left. Cancelling the dialog
        # cancels the move, so nobody skips past a module by accident.
        if not self._ensure_module_status():
            self._sync_image_row()
            return

        # Leaving an image is what commits it: the marked copy and the reports
        # are written without anyone remembering to press Save.
        self._queue_export(self.project.current_image)

        self.project.current_index = index
        self.session.mark_dirty()
        self._load_current_image()

    def _on_image_row_changed(self, row: int) -> None:
        if row >= 0:
            self._goto(row)

    def _sync_image_row(self) -> None:
        """Keep the list on the current image without re-entering navigation."""
        self._image_list.blockSignals(True)
        self._image_list.setCurrentRow(self.project.current_index)
        self._image_list.blockSignals(False)

    def _refresh_image_item(self, index: int | None = None) -> None:
        """Redraw one row - the whole list would be thousands of items."""
        index = self.project.current_index if index is None else index
        item = self._image_list.item(index)
        if item is None:
            return
        name = self.project.image_files[index]
        failed = self.project.failed_cells(name)
        status = self.project.module_status.get(name)
        item.setText(f"{name}   ({failed})" if failed else name)
        item.setForeground(
            QColor({"Pass": _PASS_GREEN, "Fail": _FAIL_RED}.get(status, "#d8d8dc"))
        )

    # ── automatic export ─────────────────────────────

    def _fingerprint(self, image_name: str) -> str:
        """What an export of this image depends on."""
        return json.dumps(
            [
                self.project.grid_data.get(image_name, {}),
                self.project.cell_offsets.get(image_name, {}),
                self.project.module_status.get(image_name, ""),
                self.project.grid_rows,
                self.project.grid_cols,
                str(self.project.output_folder or ""),
            ],
            sort_keys=True,
        )

    def _snapshot(self) -> ELProject:
        """A copy the worker can read while the user carries on marking."""
        project = self.project
        return ELProject(
            input_folder=project.input_folder,
            output_folder=project.output_folder,
            image_files=list(project.image_files),
            grid_rows=project.grid_rows,
            grid_cols=project.grid_cols,
            grid_data=copy.deepcopy(project.grid_data),
            cell_offsets=copy.deepcopy(project.cell_offsets),
            module_status=dict(project.module_status),
        )

    def _queue_export(self, image_name: str | None) -> None:
        if not image_name:
            return
        fingerprint = self._fingerprint(image_name)
        if self._exported.get(image_name) == fingerprint:
            return
        self._exported[image_name] = fingerprint

        self._pending_exports += 1
        self._update_export_label()
        self._export_pool.start(
            _ExportTask(self._snapshot(), image_name, self._export_signals)
        )

    def _on_export_finished(self, image_name: str, error: str) -> None:
        self._pending_exports = max(0, self._pending_exports - 1)
        if error:
            # Forget the fingerprint so the next visit retries rather than
            # assuming the image is on disk.
            # No dialog from here: this arrives while the user is marking, and
            # a modal would swallow the next keystroke. Save reports them.
            self._exported.pop(image_name, None)
            self._export_errors[image_name] = error
            self._export_label.setText(f"Export failed ({len(self._export_errors)})")
            self._export_label.setStyleSheet(f"color: {_FAIL_RED}; font-size: 11px;")
            self._export_label.setToolTip(f"{image_name}: {error}")
            return
        self._export_errors.pop(image_name, None)
        self._export_label.setToolTip("")
        self._update_export_label(last=image_name)

    def _report_export_errors(self) -> None:
        """Raise background failures where a dialog is expected: on Save."""
        if not self._export_errors:
            return
        lines = "\n".join(f"{name}: {err}" for name, err in self._export_errors.items())
        self._export_errors.clear()
        QMessageBox.warning(
            self,
            "Some automatic exports failed",
            f"These images were not exported automatically:\n\n{lines}\n\n"
            "They are exported again the next time you leave them.",
        )

    def _update_export_label(self, last: str | None = None) -> None:
        if self._export_errors:
            return
        if self._pending_exports:
            self._export_label.setText(f"Exporting… ({self._pending_exports})")
            self._export_label.setStyleSheet("color: #c8a44a; font-size: 11px;")
            return
        self._export_label.setText(f"Exported {last}" if last else "")
        self._export_label.setStyleSheet("color: #8a8a92; font-size: 11px;")

    def _wait_for_exports(self) -> None:
        """Let queued exports finish - each one rewrites the shared reports."""
        if not self._pending_exports:
            return
        progress = QProgressDialog("Finishing exports…", None, 0, 0, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        while self._pending_exports:
            QApplication.processEvents()
            self._export_pool.waitForDone(50)
        progress.close()

    def _ensure_module_status(self, ask: bool = True) -> bool:
        """Give the current image a Pass/Fail. False means the user cancelled."""
        image = self.project.current_image
        if not image or image in self.project.module_status:
            return True

        failed = self.project.failed_cells()
        if self._auto_module_status or not ask:
            self.project.module_status[image] = "Fail" if failed else "Pass"
            self.session.mark_dirty()
            return True

        dialog = ModuleStatusDialog(image, failed, self)
        if dialog.exec_() != QDialog.Accepted:
            return False

        self._auto_module_status = dialog.remember
        self.project.module_status[image] = dialog.status
        self.session.mark_dirty()
        self._refresh_stats()
        return True

    # ── marking ──────────────────────────────────────────────────────────────

    def _on_cell_clicked(self, row: int, col: int, part: str) -> None:
        """Left click selects; the sidebar does the marking."""
        if (row, col, part) not in self.canvas.selected:
            # A plain click starts a fresh selection - right-click is what adds
            # to one - so a mis-click cannot silently re-mark a whole batch.
            self.canvas.clear_selection()
            self.canvas.toggle_selection(row, col, part)

        self._sync_age_to_selection()
        self._refresh_selection()

    def _selected_marks(self) -> list[dict]:
        marks = self.project.marks()
        return [m for cell in self.canvas.selected if (m := marks.get(cell_key(*cell)))]

    def _sync_age_to_selection(self) -> None:
        """Reflect the selection's own age without re-marking it.

        Only when every marked cell in the selection agrees - a mixed selection
        keeps the current default so nothing gets silently rewritten.
        """
        ages = {m.get("defect_age", "New") for m in self._selected_marks()}
        if len(ages) != 1:
            return
        age = ages.pop()
        for widget in (self._age_old, self._age_new):
            widget.blockSignals(True)
        (self._age_old if age == "Old" else self._age_new).setChecked(True)
        for widget in (self._age_old, self._age_new):
            widget.blockSignals(False)
        self._default_age = age

    def _on_cell_toggled(self, row: int, col: int, part: str) -> None:
        # Hiding the grid is a deliberate "let me see the cells" state; picking
        # a cell must not undo it. Selection outlines are drawn either way.
        self.canvas.toggle_selection(row, col, part)
        self._sync_age_to_selection()
        self._refresh_selection()

    def _on_cell_split(self, row: int, col: int, part: str, axis: str, at: float) -> None:
        """Ctrl+click cuts a cell vertically, Alt+click horizontally; pieces are numbered 1..n."""
        self.session.checkpoint()
        self.project.split(row, col, part, axis, at)
        self.session.mark_dirty()
        self.canvas.clear_selection()
        self.canvas.toggle_selection(row, col, part + "a")
        self.canvas.toggle_selection(row, col, part + "b")
        self._refresh_all()
        pieces = len(self.project.leaves(row, col))
        self._flash(f"{grid_name(row, col)} now has {pieces} pieces: {grid_name(row, col)}-1 … -{pieces}  (Ctrl+Z undoes)")

    def _edit_from_list(self, item: QListWidgetItem) -> None:
        cell = item.data(Qt.UserRole)
        if cell:
            self.canvas.clear_selection()
            self.canvas.toggle_selection(*cell)
            self._sync_age_to_selection()
            self._refresh_selection()

    def _clear_marks(self) -> None:
        if not self.project.marks():
            return
        if QMessageBox.question(
            self,
            "Clear marks",
            f"Remove all marks on {self.project.current_image}?",
        ) != QMessageBox.Yes:
            return
        self.session.checkpoint()
        self.project.clear_image()
        self.session.mark_dirty()
        self._refresh_all()

    def _set_module_status(self, status: str) -> None:
        image = self.project.current_image
        if not image:
            return
        self.session.checkpoint()
        self.project.module_status[image] = status
        self.session.mark_dirty()
        self._refresh_stats()
        self._refresh_image_item()
        self._flash(f"{image}: module {status}")

    # ── alignment ────────────────────────────────────────────────────────────

    def _nudge(self, dx: int, dy: int) -> None:
        cells = self.canvas.selected
        if not cells:
            return
        self.session.checkpoint()
        self.project.nudge(cells, dx, dy)
        self.session.mark_dirty()
        self.canvas.refresh()
        self._refresh_selection()

    def _reset_offsets(self) -> None:
        cells = self.canvas.selected
        if not cells:
            return
        self.session.checkpoint()
        self.project.reset_offsets(cells)
        self.session.mark_dirty()
        self.canvas.refresh()
        self._refresh_selection()

    def _deselect(self) -> None:
        self.canvas.clear_selection()
        self._refresh_selection()

    def _select_all(self) -> None:
        if not self.canvas.has_image():
            return
        self.canvas.select_all()
        self._sync_age_to_selection()
        self._refresh_selection()

    # ── refresh ──────────────────────────────────────────────────────────────

    def _refresh_all(self) -> None:
        self.canvas.refresh()
        self._refresh_editor()
        self._refresh_lists()
        self._refresh_stats()
        self._refresh_selection()

        total = len(self.project.image_files)
        self._status_label.setText(
            f"Image {self.project.current_index + 1} of {total}  |  {self.project.current_image}"
        )
        self._prev_btn.setEnabled(self.project.current_index > 0)
        self._next_btn.setEnabled(self.project.current_index < total - 1)
        self._grid_label.setText(f"Grid: {self.project.grid_rows} x {self.project.grid_cols}")
        self._sync_image_row()
        self._refresh_image_item()
        self._output_label.setText(
            f"Output: {self.project.output_folder}" if self.project.output_folder
            else "Output: not set"
        )

    def _refresh_selection(self) -> None:
        cells = self.canvas.selected
        enabled = bool(cells)
        for button in self._nudge_buttons:
            button.setEnabled(enabled)
        self._reset_btn.setEnabled(enabled)
        self._deselect_btn.setEnabled(enabled)
        self._select_all_btn.setEnabled(self.canvas.has_image())

        if not cells:
            self._selection_label.setText("No cells selected")
            self._offset_label.setText("Offset: (0, 0)")
        elif len(cells) == 1:
            row, col, part = next(iter(cells))
            off_x, off_y = self.project.offset(row, col, part=part)
            self._selection_label.setText(f"Selected: {self.project.cell_name(row, col, part)}")
            self._offset_label.setText(f"Offset: ({int(off_x)}, {int(off_y)})")
        else:
            self._selection_label.setText(f"Selected: {len(cells)} cells")
            self._offset_label.setText("Offset: multiple")

        self._refresh_editor()

    def _refresh_lists(self) -> None:
        # One repaint at the end instead of one per row appended.
        self._cell_list.setUpdatesEnabled(False)
        self._summary_list.setUpdatesEnabled(False)
        try:
            self._fill_lists()
        finally:
            self._cell_list.setUpdatesEnabled(True)
            self._summary_list.setUpdatesEnabled(True)

    def _fill_lists(self) -> None:
        self._cell_list.clear()
        marks = sorted(
            (c for c in self.project.marks().values() if c.get("status") == "Fail"),
            key=lambda c: (c["row"], c["col"], self.project.cell_name(c["row"], c["col"], c.get("part", ""))),
        )
        for cell in marks:
            age = cell.get("defect_age", "New")
            label = f"{self.project.cell_name(cell['row'], cell['col'], cell.get('part', ''))}: {cell['defect_type']}"
            if age == "Old":
                label += " [OLD]"
            item = QListWidgetItem(_swatch(defect_color(cell["defect_type"], age)), label)
            item.setForeground(QColor("#d8d8dc"))
            item.setData(Qt.UserRole, (cell["row"], cell["col"], cell.get("part", "")))
            self._cell_list.addItem(item)

        self._summary_list.clear()
        counts = self.project.defect_counts()
        if not counts:
            item = QListWidgetItem("No defects marked")
            item.setForeground(QColor("#2e9e4f"))
            self._summary_list.addItem(item)
            return
        for defect_type, count in sorted(counts.items(), key=lambda kv: -kv[1]):
            item = QListWidgetItem(
                _swatch(DEFECT_TYPES.get(defect_type, "#000000")),
                f"{defect_type}: {count} cell(s)",
            )
            item.setForeground(QColor("#d8d8dc"))
            self._summary_list.addItem(item)

    def _refresh_stats(self) -> None:
        total = self.project.total_cells
        failed = self.project.failed_cells()
        passed = total - failed
        fail_pct = (failed / total * 100) if total else 0.0

        self._total_label.setText(f"Total cells: {total}")
        self._failed_label.setText(f"Failed: {failed} ({fail_pct:.1f}%)")
        self._passed_label.setText(f"Passed: {passed} ({100 - fail_pct:.1f}%)")

        status = self.project.module_status.get(self.project.current_image or "", "Not set")
        color = {"Pass": _PASS_GREEN, "Fail": _FAIL_RED}.get(status, "#a0a0a8")
        self._module_label.setText(f"Module: {status}")
        self._module_label.setStyleSheet(
            f"font-size: 13px; font-weight: bold; color: {color}; padding: 4px;"
        )

        # The chosen verdict stays lit; the other stays quiet, so the current
        # answer is readable at a glance rather than from the label alone.
        for button, name in ((self._pass_btn, "Pass"), (self._fail_btn, "Fail")):
            base = button.property("baseColor")
            if status == name:
                button.setStyleSheet(
                    f"background-color: {base}; color: white; font-weight: bold; "
                    "border-radius: 4px;"
                )
            else:
                button.setStyleSheet(
                    f"background-color: #2b2b2e; color: {base}; "
                    f"border: 1px solid {base}; border-radius: 4px;"
                )

    # ── output ───────────────────────────────────────────────────────────────

    def _pick_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select the output folder")
        if folder:
            self.project.output_folder = Path(folder)
            self.session.mark_dirty()
            self._refresh_all()

    def _save_and_export(self) -> None:
        if not self._ensure_module_status():
            return
        # Queued exports rewrite the same reports, so they go first and the
        # image saved here is not queued again behind them.
        self._wait_for_exports()
        self._report_export_errors()
        current = self.project.current_image or ""
        self._exported[current] = self._fingerprint(current)
        # Cutouts write one file per grid cell - 900 of them on a 30x30 grid -
        # so the UI says something rather than appearing to hang.
        progress = QProgressDialog("Saving and exporting…", None, 0, 0, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()

        try:
            result = el_export.export_all(self.project)
        except Exception as exc:  # noqa: BLE001 - report anything that goes wrong
            progress.close()
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        finally:
            self.session.save()

        progress.close()
        QMessageBox.information(
            self,
            "Saved",
            f"Marked image written to:\n{result['marked_image']}\n\n"
            f"Reports updated and {result['cutouts']} training cutouts extracted.",
        )
