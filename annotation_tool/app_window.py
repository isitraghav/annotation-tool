"""Main application window: manages screen stack."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QMainWindow, QStackedWidget, QAction, QMessageBox

from annotation_tool.screens.home_screen import HomeScreen
from annotation_tool.screens.setup_screen import SetupScreen
from annotation_tool.screens.el_setup_screen import ELSetupScreen
from annotation_tool.screens.annotation_screen import AnnotationScreen
from annotation_tool.data.project import ProjectState
from annotation_tool.version import __version__


class AppWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Annotation Tool")
        self.resize(1400, 900)
        self._settings_dialog = None

        self._stack = QStackedWidget(self)
        self.setCentralWidget(self._stack)

        # The home screen is the entry point; each annotation type owns its own
        # setup form from there.
        self._home_screen = HomeScreen(self)
        self._home_screen.thermography_selected.connect(self._go_setup)
        self._home_screen.el_selected.connect(self._go_el_setup)
        self._stack.addWidget(self._home_screen)

        self._setup_screen = SetupScreen(self)
        self._setup_screen.setup_complete.connect(self._on_setup_complete)
        self._stack.addWidget(self._setup_screen)

        self._el_setup_screen = ELSetupScreen(self)
        self._el_setup_screen.el_setup_complete.connect(self._on_el_setup_complete)
        self._el_setup_screen.back_requested.connect(self._go_home)
        self._stack.addWidget(self._el_setup_screen)
        self._el_screen = None

        self._annotation_screen: AnnotationScreen | None = None
        self._train_screen = None
        self._train_detector_screen = None
        self._train_hotspot_screen = None

        self._build_menu()

    def _build_menu(self):
        menu = self.menuBar()

        edit_menu = menu.addMenu("Edit")
        act_prefs = QAction("Preferences…", self)
        act_prefs.setShortcut("Ctrl+,")
        act_prefs.triggered.connect(self._open_settings)
        edit_menu.addAction(act_prefs)

        file_menu = menu.addMenu("File")
        act_new = QAction("New Session…", self)
        act_new.setShortcut("Ctrl+N")
        act_new.triggered.connect(self._go_home)
        file_menu.addAction(act_new)

        tools_menu = menu.addMenu("Tools")
        act_train = QAction("Train Anomaly Classifier…", self)
        act_train.triggered.connect(self._go_train)
        tools_menu.addAction(act_train)

        act_train_det = QAction("Train Module Detector (shapefile)…", self)
        act_train_det.triggered.connect(self._go_train_detector)
        tools_menu.addAction(act_train_det)

        act_train_hotspot = QAction("Train Hotspot Pattern Classifier (non-YOLO)…", self)
        act_train_hotspot.triggered.connect(self._go_train_hotspot)
        tools_menu.addAction(act_train_hotspot)

        file_menu.addSeparator()
        act_quit = QAction("Quit", self)
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        help_menu = menu.addMenu("Help")
        act_shortcuts = QAction("Keyboard Shortcuts", self)
        act_shortcuts.setShortcut("?")
        act_shortcuts.triggered.connect(self._show_shortcuts)
        help_menu.addAction(act_shortcuts)

        act_update = QAction(f"Check for Updates  (v{__version__})", self)
        act_update.triggered.connect(self._check_for_updates)
        help_menu.addAction(act_update)

    def _check_for_updates(self):
        # Imported lazily: the updater pulls in requests/cryptography, and the
        # tool has to start on a machine that never talks to sylo.cloud.
        from annotation_tool.updater.ui import check_for_updates

        check_for_updates(self)

    def _on_setup_complete(self, project: ProjectState, session_info):
        # Remove old annotation screen if present
        if self._annotation_screen:
            self._annotation_screen.stop_workers()
            self._stack.removeWidget(self._annotation_screen)
            self._annotation_screen.deleteLater()

        image_type = getattr(project, "image_type", "thermal")
        mode_label = "Visual Ortho" if image_type == "visual" else "Thermal"
        self.setWindowTitle(f"{mode_label} Annotation Tool — {project.image_dir.name}")

        self._annotation_screen = AnnotationScreen(project, parent=self)
        self._annotation_screen.back_to_setup.connect(self._go_setup)
        self._stack.addWidget(self._annotation_screen)
        self._stack.setCurrentWidget(self._annotation_screen)

        # Apply session/GeoJSON import if provided
        if session_info:
            self._annotation_screen.apply_session(session_info)

    def _open_settings(self):
        from annotation_tool.widgets.settings_dialog import SettingsDialog
        if self._settings_dialog and self._settings_dialog.isVisible():
            self._settings_dialog.raise_()
            self._settings_dialog.activateWindow()
            return
        self._settings_dialog = SettingsDialog(self)
        self._settings_dialog.show()

    def _go_home(self):
        self.setWindowTitle("Annotation Tool")
        self._stack.setCurrentWidget(self._home_screen)

    def _go_setup(self):
        self.setWindowTitle("Thermography Annotation")
        self._stack.setCurrentWidget(self._setup_screen)

    def _go_el_setup(self):
        self.setWindowTitle("EL Testing Annotation")
        self._el_setup_screen._load_recent()
        self._stack.setCurrentWidget(self._el_setup_screen)

    def _on_el_setup_complete(self, project):
        from annotation_tool.screens.el_annotation_screen import ELAnnotationScreen

        if self._el_screen is not None:
            # Flush the outgoing session before dropping it: its autosave timer
            # dies with the widget.
            self._el_screen.session.save()
            self._stack.removeWidget(self._el_screen)
            self._el_screen.deleteLater()

        self.setWindowTitle(f"EL Testing Annotation — {project.input_folder.name}")
        self._el_screen = ELAnnotationScreen(project, parent=self)
        self._el_screen.back_requested.connect(self._leave_el)
        self._stack.addWidget(self._el_screen)
        self._stack.setCurrentWidget(self._el_screen)

    def _leave_el(self):
        if self._el_screen is not None:
            self._el_screen.session.save()
        self._go_home()

    def _project_training_dir(self):
        """The training_dataset/ export beside the setup screen's report path,
        or None. Same location data/session.py writes it to."""
        from pathlib import Path
        out = self._setup_screen._ed_output.text().strip()
        if not out:
            return None
        d = Path(out).parent / "training_dataset"
        return d if d.is_dir() else None

    def _go_train(self):
        if self._train_screen is None:
            from annotation_tool.screens.train_screen import TrainScreen
            self._train_screen = TrainScreen(self)
            self._train_screen.back_to_setup.connect(self._go_setup)
            self._stack.addWidget(self._train_screen)
        # Seed the list with this project's own training_dataset/ export.
        self._train_screen.prefill(dataset_dir=self._project_training_dir())
        self.setWindowTitle("Annotation Tool — Train Model")
        self._stack.setCurrentWidget(self._train_screen)

    def _go_train_detector(self):
        if self._train_detector_screen is None:
            from annotation_tool.screens.train_detector_screen import TrainDetectorScreen
            self._train_detector_screen = TrainDetectorScreen(self)
            self._train_detector_screen.back_to_setup.connect(self._go_setup)
            self._stack.addWidget(self._train_detector_screen)
        # Seed the list with this project's own training_dataset/ export.
        self._train_detector_screen.prefill(dataset_dir=self._project_training_dir())
        self.setWindowTitle("Annotation Tool — Train Module Detector")
        self._stack.setCurrentWidget(self._train_detector_screen)

    def _go_train_hotspot(self):
        if self._train_hotspot_screen is None:
            from annotation_tool.screens.train_hotspot_screen import TrainHotspotScreen
            self._train_hotspot_screen = TrainHotspotScreen(self)
            self._train_hotspot_screen.back_to_setup.connect(self._go_setup)
            self._stack.addWidget(self._train_hotspot_screen)
        # Seed the list with this project's own training_dataset/ export.
        self._train_hotspot_screen.prefill(dataset_dir=self._project_training_dir())
        self.setWindowTitle("Annotation Tool — Train Hotspot Pattern Classifier")
        self._stack.setCurrentWidget(self._train_hotspot_screen)

    def _show_shortcuts(self):
        from PyQt5.QtWidgets import QMessageBox
        msg = QMessageBox(self)
        msg.setWindowTitle("Keyboard Shortcuts")
        msg.setText(
            "<b>Navigation</b><br>"
            "← / A — Previous image<br>"
            "→ / D — Next image<br>"
            "<br>"
            "<b>Annotation (quick-save if panel selected)</b><br>"
            "1 — Bypass Diode<br>"
            "2 — Cell<br>"
            "3 — Dust<br>"
            "4 — Module Missing<br>"
            "5 — Module Offline<br>"
            "6 — Multi Cell<br>"
            "7 — Partial String Offline<br>"
            "8 — Physical Damage<br>"
            "9 — Shading<br>"
            "0 — String Offline<br>"
            "S — Short Circuit<br>"
            "V — Vegetation<br>"
            "<br>"
            "<b>Actions</b><br>"
            "Delete — Clear selected annotation<br>"
            "Escape — Deselect<br>"
            "Ctrl+Z — Undo<br>"
            "Ctrl+Y / Ctrl+Shift+Z — Redo<br>"
            "Shift+click — Add/remove polygon from multi-select (orange)<br>"
            "M — Merge all multi-selected polygons into one (or prev image if none)<br>"
            "Ctrl+C — Copy selected polygon + annotation<br>"
            "Ctrl+V — Paste copy as new polygon (offset 20 px, annotation pre-filled)<br>"
            "P — Scan &amp; mark anomalies (AI image classifier)<br>"
            "O — Scan &amp; mark anomalies (hotspot pattern classifier)<br>"
            "<br>"
            "<b>View</b><br>"
            "F — Fit to window<br>"
            "+ / − — Zoom in/out<br>"
            "Scroll wheel — Zoom<br>"
            "Middle-mouse drag / Alt+drag — Pan<br>"
        )
        msg.exec_()

    def closeEvent(self, event):
        # Flush before anything is torn down: the autosave timers are debounced,
        # so closing inside that window used to drop the last few edits without
        # a word. If the write still fails, the operator decides - never quit
        # silently on top of unwritten work.
        if self._annotation_screen and self._annotation_screen.has_unsaved_changes:
            if not self._annotation_screen.flush():
                choice = QMessageBox.warning(
                    self, "Unsaved changes",
                    "The last edits could not be written to disk.\n\n"
                    "Quitting now loses them. Close anyway?",
                    QMessageBox.Discard | QMessageBox.Cancel,
                    QMessageBox.Cancel,
                )
                if choice != QMessageBox.Discard:
                    event.ignore()
                    return
        if self._el_screen:
            self._el_screen.session.save()

        # Stop background projection threads before teardown.
        if self._annotation_screen:
            self._annotation_screen.stop_workers()
        if self._train_screen:
            self._train_screen.stop_worker()
        if self._train_detector_screen:
            self._train_detector_screen.stop_worker()
        if self._train_hotspot_screen:
            self._train_hotspot_screen.stop_worker()
        super().closeEvent(event)
