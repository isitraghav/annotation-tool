"""EL setup: pick folders, size the grid, resume previous work."""
from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from annotation_tool.data.el_export import DEFAULT_OUTPUT_NAME
from annotation_tool.data.el_project import (
    DEFAULT_GRID,
    ELProject,
    read_state,
    recent_el_sessions,
    scan_images,
)

_START = (
    "background-color: #7a4bab; color: white; font-weight: bold; "
    "padding: 10px 28px; font-size: 14px; border-radius: 4px;"
)
_HINT = "color: #8a8a92; font-size: 11px;"


class ELSetupScreen(QWidget):
    """Emits el_setup_complete(ELProject) once a folder of images is chosen."""

    el_setup_complete = pyqtSignal(object)
    back_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._resume_state: dict | None = None
        self._build()
        self._load_recent()

    # ── UI ───────────────────────────────────────────────────────────────────

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(40, 24, 40, 24)
        outer.setSpacing(14)

        header = QHBoxLayout()
        back = QPushButton("← Back")
        back.setFixedWidth(90)
        back.clicked.connect(self.back_requested.emit)
        title = QLabel("EL Testing Annotation")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #f0f0f0;")
        header.addWidget(back)
        header.addSpacing(12)
        header.addWidget(title)
        header.addStretch(1)
        outer.addLayout(header)

        # ── folders ──
        folders = QGroupBox("Folders")
        form = QFormLayout(folders)
        form.setLabelAlignment(Qt.AlignRight)

        self._input_edit = QLineEdit()
        self._input_edit.setPlaceholderText("Folder of EL images")
        self._input_edit.setReadOnly(True)
        input_btn = QPushButton("Browse…")
        input_btn.clicked.connect(self._pick_input)
        form.addRow("Image folder", self._row(self._input_edit, input_btn))

        self._output_edit = QLineEdit()
        self._output_edit.setPlaceholderText(
            f"Optional - defaults to <input folder>/{DEFAULT_OUTPUT_NAME}"
        )
        self._output_edit.setReadOnly(True)
        output_btn = QPushButton("Browse…")
        output_btn.clicked.connect(self._pick_output)
        form.addRow("Output folder", self._row(self._output_edit, output_btn))

        self._images_label = QLabel("No folder selected")
        self._images_label.setStyleSheet(_HINT)
        form.addRow("", self._images_label)
        outer.addWidget(folders)

        # ── grid ──
        grid_box = QGroupBox("Grid")
        grid_form = QFormLayout(grid_box)
        grid_form.setLabelAlignment(Qt.AlignRight)

        self._rows_spin = QSpinBox()
        self._rows_spin.setRange(1, 50)
        self._rows_spin.setValue(DEFAULT_GRID)
        self._cols_spin = QSpinBox()
        self._cols_spin.setRange(1, 50)
        self._cols_spin.setValue(DEFAULT_GRID)

        spins = QHBoxLayout()
        spins.addWidget(QLabel("Rows"))
        spins.addWidget(self._rows_spin)
        spins.addSpacing(16)
        spins.addWidget(QLabel("Columns"))
        spins.addWidget(self._cols_spin)
        spins.addStretch(1)
        holder = QWidget()
        holder.setLayout(spins)
        grid_form.addRow("Cells", holder)

        hint = QLabel("Cells can be nudged individually later, so a close-enough grid is fine.")
        hint.setStyleSheet(_HINT)
        grid_form.addRow("", hint)
        outer.addWidget(grid_box)

        # ── resume ──
        self._recent_box = QGroupBox("Recent EL sessions")
        recent_layout = QVBoxLayout(self._recent_box)
        self._recent_combo = QComboBox()
        self._recent_combo.currentIndexChanged.connect(self._pick_recent)
        recent_layout.addWidget(self._recent_combo)
        outer.addWidget(self._recent_box)

        self._resume_label = QLabel()
        self._resume_label.setStyleSheet("color: #b58900; font-size: 12px;")
        self._resume_label.hide()
        outer.addWidget(self._resume_label)

        outer.addStretch(1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self._start_btn = QPushButton("Start marking")
        self._start_btn.setStyleSheet(_START)
        self._start_btn.setEnabled(False)
        self._start_btn.clicked.connect(self._start)
        footer.addWidget(self._start_btn)
        outer.addLayout(footer)

    @staticmethod
    def _row(edit: QLineEdit, button: QPushButton) -> QWidget:
        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        layout.addWidget(button)
        return holder

    # ── behaviour ────────────────────────────────────────────────────────────

    def _load_recent(self) -> None:
        sessions = recent_el_sessions()
        self._recent_combo.blockSignals(True)
        self._recent_combo.clear()
        self._recent_combo.addItem("—", None)
        for entry in sessions:
            folder = entry.get("input_folder", "")
            if folder:
                self._recent_combo.addItem(
                    f"{Path(folder).name}  ({entry.get('images', '?')} images, {entry.get('grid', '')})",
                    folder,
                )
        self._recent_combo.blockSignals(False)
        self._recent_box.setVisible(self._recent_combo.count() > 1)

    def _pick_recent(self, index: int) -> None:
        folder = self._recent_combo.itemData(index)
        if folder:
            self._set_input(Path(folder))

    def _pick_input(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select the folder of EL images")
        if folder:
            self._set_input(Path(folder))

    def _set_input(self, folder: Path) -> None:
        images = scan_images(folder)
        if not images:
            QMessageBox.warning(
                self, "No images", f"No image files found in:\n{folder}"
            )
            return

        self._input_edit.setText(str(folder))
        self._images_label.setText(f"{len(images)} image(s) found")
        self._start_btn.setEnabled(True)

        # Offer to pick up where the last session stopped - including one saved
        # by the standalone tool, which writes the same file.
        self._resume_state = read_state(folder)
        if self._resume_state:
            rows = self._resume_state.get("grid_rows", DEFAULT_GRID)
            cols = self._resume_state.get("grid_cols", DEFAULT_GRID)
            marked = sum(len(v) for v in (self._resume_state.get("grid_data") or {}).values())
            self._rows_spin.setValue(int(rows))
            self._cols_spin.setValue(int(cols))
            saved_output = self._resume_state.get("output_folder") or ""
            if saved_output and Path(saved_output).is_dir():
                self._output_edit.setText(saved_output)
            self._resume_label.setText(
                f"Previous session found: {marked} marked cell(s), {rows}x{cols} grid. "
                "Starting will resume it."
            )
            self._resume_label.show()
        else:
            self._resume_label.hide()

    def _pick_output(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select the output folder")
        if folder:
            self._output_edit.setText(folder)

    def _start(self) -> None:
        input_folder = Path(self._input_edit.text())
        if not input_folder.is_dir():
            QMessageBox.warning(self, "Missing folder", "Pick a folder of EL images first.")
            return

        project = ELProject(input_folder=input_folder)
        project.image_files = scan_images(input_folder)

        if self._resume_state:
            project.apply_state(self._resume_state)

        # The form wins over the saved grid: the user just looked at it.
        project.grid_rows = self._rows_spin.value()
        project.grid_cols = self._cols_spin.value()

        output = self._output_edit.text().strip()
        if output:
            project.output_folder = Path(output)

        # Left blank, exports go to a subfolder of the input folder, so the
        # originals stay untouched without the user having to choose anything.
        project.output_folder = project.output_folder or input_folder / DEFAULT_OUTPUT_NAME

        self.el_setup_complete.emit(project)
