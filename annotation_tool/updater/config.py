"""Where updates come from, and what proves they are genuine."""
from __future__ import annotations

import os
import sys
from pathlib import Path

TOOL = "annotation-tool"
TARGET = "windows-x86_64"

# Public half of the Ed25519 key in ~/.sylo/annotation-tool-ed25519.pem.
# An update is only unpacked if its signature verifies against this, so a
# tampered payload in S3 is useless without the private key.
PUBLIC_KEY_B64 = "HDcJjRHihOh/KjpoDt8dkTeodXJ17zyvcuwX5nY0WAU="

_DEFAULT_SERVER = "https://sylo.cloud"


def server_url() -> str:
    """Where release metadata and payloads come from.

    Deliberately NOT SYLO_API_URL: that variable points the anomaly-type
    registry at a developer's local server, and sharing it here would silently
    redirect update downloads to the same machine. Signature verification would
    still reject a bad payload, but the failure mode is confusing enough to be
    worth its own variable.
    """
    return (os.environ.get("SYLO_UPDATE_URL") or _DEFAULT_SERVER).rstrip("/")


def data_dir() -> Path:
    """Per-user state: the auth token, downloaded releases and staging dirs."""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share")
    path = Path(base) / "SyloAnnotationTool"
    path.mkdir(parents=True, exist_ok=True)
    return path


def downloads_dir() -> Path:
    path = data_dir() / "downloads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def auth_file() -> Path:
    return data_dir() / "auth.json"


def is_frozen() -> bool:
    return getattr(sys, "frozen", False)
