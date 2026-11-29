"""Check the release feed, verify a release zip, and swap it in.

The tool ships as a zip of the frozen bundle. An update is: download it, check
its signature against the key compiled into this app, unpack it somewhere safe,
then hand the swap to a small script and quit - a running process cannot
overwrite its own executable and DLLs on Windows.
"""
from __future__ import annotations

import base64
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import requests
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from . import auth
from .config import PUBLIC_KEY_B64, TARGET, TOOL, downloads_dir, server_url

TIMEOUT = 30
CHUNK = 1024 * 256
# A ceiling on a runaway or hostile response, not a real size limit. It also
# bounds _verify()'s read: signature checking has to hold the whole payload in
# memory, so an 8GB cap meant a broken server could OOM the machine the
# streaming download exists to protect. The bundle is well under 200MB now that
# PyTorch is out of it, so this leaves an order of magnitude of headroom.
MAX_PAYLOAD_BYTES = 2 * 1024 * 1024 * 1024
EXE_NAME = "ThermalAnnotationTool.exe"


class UpdateError(RuntimeError):
    pass


@dataclass
class Update:
    version: str
    notes: str
    url: str
    signature: str
    mandatory: bool


def _headers(app_version: str) -> dict[str, str]:
    token = auth.load_token()
    if not token:
        raise UpdateError("Not signed in")
    return {
        "Authorization": f"Bearer {token}",
        "x-tool-name": TOOL,
        "x-tool-version": app_version,
    }


def check(app_version: str) -> Update | None:
    """None when this build is current. Raises UpdateError when it cannot tell."""
    url = f"{server_url()}/api/tool-releases/check"
    params = {"tool": TOOL, "target": TARGET, "current_version": app_version}

    def _get():
        return requests.get(url, params=params, headers=_headers(app_version), timeout=TIMEOUT)

    try:
        response = _get()
        # A stored token outlives a session; try once with a fresh one before
        # making the user log in again.
        if response.status_code == 401 and auth.refresh():
            response = _get()
    except requests.RequestException as exc:
        raise UpdateError(f"Could not reach the update server: {exc}") from exc

    if response.status_code == 204:
        return None
    if response.status_code == 401:
        raise UpdateError("Session expired - sign in again to check for updates.")
    if response.status_code == 403:
        raise UpdateError("Updates are restricted to admin accounts.")
    if response.status_code != 200:
        raise UpdateError(f"Update server returned HTTP {response.status_code}")

    try:
        payload = response.json()
        platform = payload["platforms"][TARGET]
    except (ValueError, KeyError) as exc:
        raise UpdateError("Update server sent a response this build cannot read") from exc

    return Update(
        version=payload["version"],
        notes=payload.get("notes") or "",
        url=platform["url"],
        signature=platform["signature"],
        mandatory=bool(payload.get("mandatory")),
    )


def _verify(path: Path, signature_b64: str) -> None:
    """Check the payload against the key compiled into this build.

    Ed25519 signs a message, not a stream, so this reads the file whole -
    which is why MAX_PAYLOAD_BYTES is enforced during the download.
    """
    key = Ed25519PublicKey.from_public_bytes(base64.b64decode(PUBLIC_KEY_B64))
    try:
        key.verify(base64.b64decode(signature_b64), path.read_bytes())
    except (InvalidSignature, ValueError) as exc:
        raise UpdateError(
            "Downloaded update failed its signature check and was discarded."
        ) from exc


def download(
    update: Update,
    app_version: str,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Stream the release zip to disk, verify it, and return its path.

    Streamed to a file rather than held in memory: the download is hundreds of
    megabytes, and buffering it would take the machine down with it.
    """
    target = downloads_dir() / f"SyloAnnotationTool_{update.version}_x64.zip"
    partial = target.with_suffix(".zip.part")

    try:
        response = requests.get(
            update.url, headers=_headers(app_version), timeout=TIMEOUT, stream=True
        )
    except requests.RequestException as exc:
        raise UpdateError(f"Download failed: {exc}") from exc

    if response.status_code != 200:
        raise UpdateError(f"Download failed with HTTP {response.status_code}")

    total = int(response.headers.get("Content-Length") or 0)
    received = 0
    try:
        with partial.open("wb") as handle:
            for chunk in response.iter_content(CHUNK):
                handle.write(chunk)
                received += len(chunk)
                if received > MAX_PAYLOAD_BYTES:
                    raise UpdateError("Update payload is unexpectedly large - aborted.")
                if on_progress:
                    on_progress(received, total)
    except OSError as exc:
        partial.unlink(missing_ok=True)
        raise UpdateError(f"Could not write the download: {exc}") from exc
    except UpdateError:
        partial.unlink(missing_ok=True)
        raise

    # Verify before it takes its real name, so a failed check never leaves
    # something that looks like a usable release lying around.
    try:
        _verify(partial, update.signature)
    except UpdateError:
        partial.unlink(missing_ok=True)
        raise

    target.unlink(missing_ok=True)
    partial.rename(target)
    return target


def install_root() -> Path:
    """The directory the running app lives in - what an update replaces."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    raise UpdateError("Updates only apply to an installed build, not a checkout.")


def unpack(archive: Path, version: str) -> Path:
    """Unpack a verified zip into its own staging directory."""
    staging = downloads_dir() / f"staging-{version}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)

    # Any failure past this point takes the staging directory with it: a
    # half-unpacked release left on disk is one a later run could mistake for a
    # good one.
    try:
        try:
            with zipfile.ZipFile(archive) as bundle:
                root = staging.resolve()
                for member in bundle.namelist():
                    # Reject path traversal before writing anything.
                    # is_relative_to, not a string prefix: "staging-1.0" is a
                    # prefix of "staging-1.0-evil", so the old check passed
                    # paths that escaped the directory it was guarding.
                    if not (staging / member).resolve().is_relative_to(root):
                        raise UpdateError(f"Update contains an unsafe path: {member}")
                bundle.extractall(staging)
        except zipfile.BadZipFile as exc:
            raise UpdateError("Update payload is not a readable archive") from exc

        if not (staging / EXE_NAME).exists():
            raise UpdateError(f"Update payload has no {EXE_NAME} - refusing to install it")
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return staging


_SWAP_SCRIPT = r"""@echo off
setlocal
set "TARGET={target}"
set "STAGING={staging}"

rem Wait for the running app to exit; it cannot overwrite its own files.
:waitloop
tasklist /FI "PID eq {pid}" 2>nul | find "{pid}" >nul
if not errorlevel 1 (
    timeout /t 1 /nobreak >nul
    goto waitloop
)

rem Refuse to mirror into anything that is not an install of this app: /MIR
rem deletes whatever it finds in the target that is not in the source.
if not exist "%TARGET%\{exe}" (
    echo Update aborted: "%TARGET%" does not look like an install.
    pause
    exit /b 1
)

robocopy "%STAGING%" "%TARGET%" /MIR /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (
    echo Update failed while copying files into "%TARGET%".
    pause
    exit /b 1
)

start "" "%TARGET%\{exe}"
rmdir /s /q "%STAGING%" 2>nul
del "%~f0" 2>nul
"""


def swap_and_relaunch(staging: Path) -> None:
    """Hand the file swap to a detached script, so this process can exit.

    Elevates only when the install directory is not writable (a Program Files
    install), because prompting for admin on every update is its own annoyance.
    """
    if sys.platform != "win32":
        raise UpdateError(f"Automatic update is Windows-only; unpack {staging} manually.")

    target = install_root()
    script = Path(tempfile.gettempdir()) / f"sylo-annotation-update-{os.getpid()}.cmd"
    script.write_text(
        _SWAP_SCRIPT.format(
            target=str(target), staging=str(staging), pid=os.getpid(), exe=EXE_NAME
        ),
        encoding="ascii",
    )

    writable = os.access(target, os.W_OK)
    try:
        if writable:
            subprocess.Popen(
                ["cmd.exe", "/c", str(script)],
                close_fds=True,
                creationflags=getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        else:
            # ShellExecute with "runas" is the only way to raise a UAC prompt.
            ctypes.windll.shell32.ShellExecuteW(
                None, "runas", "cmd.exe", f'/c "{script}"', None, 1
            )
    except OSError as exc:
        raise UpdateError(f"Could not start the update: {exc}") from exc


def apply(
    update: Update,
    app_version: str,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    archive = download(update, app_version, on_progress)
    staging = unpack(archive, update.version)
    swap_and_relaunch(staging)
    return staging
