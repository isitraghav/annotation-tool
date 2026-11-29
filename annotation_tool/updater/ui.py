"""Qt front end for updates: sign in, review, install, restart.

Deliberately opt-in and non-blocking. The tool is used on site with no
connection at all, so a failed check is a status message, never a wall.
The one exception is a build the server has explicitly retired, which is
blocked because the API will refuse its requests anyway.
"""
from __future__ import annotations

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QVBoxLayout,
)

from pathlib import Path

from ..version import __version__
from . import auth, client


class LoginDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Sign in to sylo.cloud")
        self.setMinimumWidth(360)

        self.email = QLineEdit()
        self.email.setPlaceholderText("you@example.com")
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.Password)
        self.error = QLabel()
        self.error.setStyleSheet("color: #b91c1c;")
        self.error.setWordWrap(True)
        self.error.hide()

        form = QFormLayout()
        form.addRow("Email", self.email)
        form.addRow("Password", self.password)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Sign in")
        buttons.accepted.connect(self._submit)
        buttons.rejected.connect(self.reject)
        self.buttons = buttons

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Updates are served to admin accounts only."))
        layout.addLayout(form)
        layout.addWidget(self.error)
        layout.addWidget(buttons)

    def _submit(self) -> None:
        self.buttons.setEnabled(False)
        ok, message = auth.login(self.email.text().strip(), self.password.text())
        self.buttons.setEnabled(True)
        if ok:
            self.accept()
            return
        self.error.setText(message)
        self.error.show()


class _DownloadThread(QThread):
    progress = pyqtSignal(int, int)
    finished_ok = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, update: client.Update, parent=None):
        super().__init__(parent)
        self.update = update

    def run(self) -> None:
        try:
            # Download and unpack on the worker thread; both are slow enough to
            # freeze the UI if run on it.
            archive = client.download(self.update, __version__, self.progress.emit)
            staging = client.unpack(archive, self.update.version)
            self.finished_ok.emit(str(staging))
        except client.UpdateError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - a crashed thread must still report
            self.failed.emit(f"Update failed: {exc}")


class UpdateDialog(QDialog):
    def __init__(self, update: client.Update, parent=None):
        super().__init__(parent)
        self.update = update
        self.setWindowTitle(f"Update {update.version} available")
        self.setMinimumWidth(420)

        headline = QLabel(
            f"<b>Version {update.version}</b> is available (you have {__version__})."
        )
        headline.setWordWrap(True)

        # The whole app ships as one zip, so this is a large download. Saying
        # so up front beats a progress bar that appears to hang.
        size_note = QLabel(
            "The whole app is replaced, so this is a large download (~450 MB). "
            "The tool closes while the files are swapped, then reopens."
        )
        size_note.setWordWrap(True)
        size_note.setStyleSheet("color: #4b5563;")

        notes = QLabel(update.notes or "No release notes.")
        notes.setWordWrap(True)
        notes.setStyleSheet("color: #4b5563;")

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.hide()

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Download and update")
        self.buttons.button(QDialogButtonBox.Cancel).setText(
            "Quit" if update.mandatory else "Later"
        )
        self.buttons.accepted.connect(self._install)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(headline)
        layout.addWidget(size_note)
        layout.addWidget(notes)
        if update.mandatory:
            warning = QLabel(
                "This update is required - the server no longer accepts this build."
            )
            warning.setStyleSheet("color: #b45309;")
            warning.setWordWrap(True)
            layout.addWidget(warning)
        layout.addWidget(self.bar)
        layout.addWidget(self.status)
        layout.addWidget(self.buttons)

        self.thread: _DownloadThread | None = None

    def _install(self) -> None:
        self.buttons.setEnabled(False)
        self.bar.show()
        self.status.setText("Downloading...")

        self.thread = _DownloadThread(self.update, self)
        self.thread.progress.connect(self._on_progress)
        self.thread.finished_ok.connect(self._on_done)
        self.thread.failed.connect(self._on_failed)
        self.thread.start()

    def _on_progress(self, received: int, total: int) -> None:
        if total:
            self.bar.setMaximum(total)
            self.bar.setValue(received)
        else:
            self.bar.setRange(0, 0)

    def _on_done(self, staging: str) -> None:
        self.status.setText("Installing - the app will reopen...")
        try:
            client.swap_and_relaunch(Path(staging))
        except client.UpdateError as exc:
            self._on_failed(str(exc))
            return
        # The swap script waits for this process to exit before touching the
        # files it is running from, so leaving promptly is the whole job.
        QApplication.quit()

    def _on_failed(self, message: str) -> None:
        self.bar.hide()
        self.buttons.setEnabled(True)
        self.status.setText(message)
        self.status.setStyleSheet("color: #b91c1c;")


def check_for_updates(parent=None, silent: bool = False) -> None:
    """Menu action and startup check. `silent` keeps quiet unless there is news."""
    if not auth.load_token():
        if silent:
            return
        if LoginDialog(parent).exec_() != QDialog.Accepted:
            return

    try:
        update = client.check(__version__)
    except client.UpdateError as exc:
        if not silent:
            QMessageBox.warning(parent, "Check for updates", str(exc))
        return

    if update is None:
        if not silent:
            QMessageBox.information(
                parent, "Check for updates", f"You are on the latest version ({__version__})."
            )
        return

    UpdateDialog(update, parent).exec_()
