"""sylo.cloud login, only ever used to reach the admin-gated release feed.

The tool itself stays usable offline: nothing here runs unless the user asks to
check for updates, and a missing or expired token degrades to "cannot check"
rather than blocking annotation work in the field.
"""
from __future__ import annotations

import json
from typing import Any

import requests

from .config import auth_file, server_url

TIMEOUT = 20


def load_token() -> str | None:
    try:
        data = json.loads(auth_file().read_text())
    except (OSError, ValueError):
        return None
    token = data.get("accessToken")
    return token if isinstance(token, str) and token else None


def load_user() -> dict[str, Any] | None:
    try:
        return json.loads(auth_file().read_text()).get("user")
    except (OSError, ValueError):
        return None


def _store(payload: dict[str, Any]) -> None:
    auth_file().write_text(
        json.dumps(
            {
                "accessToken": payload.get("accessToken"),
                "refreshToken": payload.get("refreshToken"),
                "user": payload.get("user"),
            },
            indent=2,
        )
    )


def logout() -> None:
    try:
        auth_file().unlink()
    except OSError:
        pass


def login(email: str, password: str) -> tuple[bool, str]:
    """Returns (ok, message). Message is what the dialog shows on failure."""
    try:
        response = requests.post(
            f"{server_url()}/api/auth/login",
            json={"email": email, "password": password, "rememberMe": True},
            timeout=TIMEOUT,
        )
    except requests.RequestException as exc:
        return False, f"Could not reach {server_url()}: {exc}"

    try:
        payload = response.json()
    except ValueError:
        return False, f"Unexpected response from server (HTTP {response.status_code})"

    token = payload.get("accessToken")
    if not token:
        return False, payload.get("message") or payload.get("error") or "Login failed"

    user = payload.get("user") or {}
    if user.get("role") != "ADMIN":
        # Say so here rather than letting every update check 403 later.
        return False, "Updates are restricted to admin accounts."

    _store(payload)
    return True, "Signed in"


def refresh() -> bool:
    """Swap a stored refresh token for a fresh access token. False if expired."""
    try:
        stored = json.loads(auth_file().read_text())
    except (OSError, ValueError):
        return False

    refresh_token = stored.get("refreshToken")
    if not refresh_token:
        return False

    try:
        response = requests.post(
            f"{server_url()}/api/auth/refresh-token",
            json={"refreshToken": refresh_token},
            timeout=TIMEOUT,
        )
        payload = response.json()
    except (requests.RequestException, ValueError):
        return False

    if not payload.get("accessToken"):
        return False

    stored.update(
        {
            "accessToken": payload["accessToken"],
            "refreshToken": payload.get("refreshToken", refresh_token),
            "user": payload.get("user", stored.get("user")),
        }
    )
    auth_file().write_text(json.dumps(stored, indent=2))
    return True
