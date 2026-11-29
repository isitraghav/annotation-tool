# /// script
# requires-python = ">=3.11"
# dependencies = ["cryptography>=42.0"]
# ///
"""Sign (or verify) an annotation-tool release artifact with Ed25519.

The annotation tool is not a Tauri app, so it has no minisign toolchain. The
scheme here is the same shape: a detached signature over the artifact bytes,
verified against a public key compiled into the app, so a tampered payload in
S3 is rejected before it is ever unpacked.

    uv run sign_release.py keygen  <key.pem>
    uv run sign_release.py sign    <artifact> <key.pem> [<artifact>.sig]
    uv run sign_release.py verify  <artifact> <artifact>.sig <pubkey-b64>

(uv pulls `cryptography` from the block above; plain `python` works too when it
is already installed.)
"""
from __future__ import annotations

import base64
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.exceptions import InvalidSignature


def keygen(key_path: Path) -> None:
    if key_path.exists():
        raise SystemExit(f"refusing to overwrite existing key: {key_path}")
    key = Ed25519PrivateKey.generate()
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    pub_b64 = base64.b64encode(
        key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
    ).decode()
    (key_path.with_suffix(key_path.suffix + ".pub")).write_text(pub_b64 + "\n")
    print(f"private key : {key_path}  (keep it secret, back it up)")
    print(f"public key  : {pub_b64}")


def sign(artifact: Path, key_path: Path, out: Path) -> None:
    key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise SystemExit("not an Ed25519 private key")
    signature = key.sign(artifact.read_bytes())
    out.write_text(base64.b64encode(signature).decode() + "\n")

    # Never hand over a signature that was not checked: a bad .sig only shows up
    # on someone else's machine, mid-update, as a failed install.
    pub_b64 = base64.b64encode(
        key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
    ).decode()
    verify(artifact, out, pub_b64)
    print(f"signed  : {out}")


def verify(artifact: Path, sig_path: Path, pub_b64: str) -> None:
    pub = Ed25519PublicKey.from_public_bytes(base64.b64decode(pub_b64))
    signature = base64.b64decode(sig_path.read_text().strip())
    try:
        pub.verify(signature, artifact.read_bytes())
    except InvalidSignature:
        raise SystemExit(f"SIGNATURE INVALID for {artifact}")
    print(f"verified: {artifact.name}")


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        raise SystemExit(__doc__)
    cmd = argv[1]
    if cmd == "keygen":
        keygen(Path(argv[2]))
    elif cmd == "sign":
        artifact = Path(argv[2])
        out = Path(argv[4]) if len(argv) > 4 else Path(str(artifact) + ".sig")
        sign(artifact, Path(argv[3]), out)
    elif cmd == "verify":
        verify(Path(argv[2]), Path(argv[3]), argv[4])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
