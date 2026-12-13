"""Security primitives. Standard library plus `cryptography` (AES-256-GCM). No home-made crypto.

- Passwords: scrypt with a per-user random salt, constant-time comparison, policy checks.
- Tokens: 256-bit random, only their SHA-256 is stored.
- Data at rest: envelope encryption. Each dataset has its own random data key, wrapped by a master key.
  Every ciphertext is bound to its dataset (AAD), so blobs cannot be swapped between datasets undetected.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

SCRYPT_N = int(os.getenv("INSIGHTFLOW_SCRYPT_N", 2 ** 15))   # ~100 ms and 32 MiB; tests lower it
_R, _P, _MAXMEM = 8, 1, 256 * 1024 * 1024
MAGIC = b"IFE1"


class IntegrityError(Exception):
    """Ciphertext failed authentication: wrong key, wrong context, or tampered data."""


def b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


# ------------------------------------------------------------------------------- passwords
def hash_password(password: str, n: int | None = None) -> str:
    n = n or SCRYPT_N
    salt = os.urandom(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=_R, p=_P, maxmem=_MAXMEM, dklen=32)
    return f"scrypt${n}${_R}${_P}${b64(salt)}${b64(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, h = stored.split("$")
        if scheme != "scrypt":
            return False
        dk = hashlib.scrypt(password.encode("utf-8"), salt=unb64(salt), n=int(n), r=int(r), p=int(p), maxmem=_MAXMEM, dklen=32)
        return hmac.compare_digest(dk, unb64(h))
    except Exception:  # noqa: BLE001 - malformed hash must never raise into the login path
        return False


def needs_rehash(stored: str) -> bool:
    try:
        return int(stored.split("$")[1]) < SCRYPT_N
    except Exception:  # noqa: BLE001
        return True


_COMMON = {"password", "password1", "password123", "123456789012", "qwertyuiop12", "iloveyou1234", "admin1234567", "welcome12345",
           "letmein12345", "changeme1234", "passw0rd1234", "abc123456789", "111111111111", "000000000000", "qazwsxedc123"}


def password_problems(password: str, email: str = "") -> list[str]:
    out = []
    if len(password) < 12:
        out.append("Use at least 12 characters.")
    if len(password) > 256:
        out.append("Use at most 256 characters.")
    low = password.lower()
    if low in _COMMON or any(w in low for w in ("password", "qwerty", "123456", "letmein")):
        out.append("That password is too easy to guess.")
    local = email.split("@")[0].lower()
    if len(local) >= 4 and local in low:
        out.append("Do not include the name part of your email.")
    classes = sum(bool(re.search(p, password)) for p in (r"[a-z]", r"[A-Z]", r"\d", r"[^A-Za-z0-9]"))
    if len(password) < 20 and classes < 3:
        out.append("Mix at least three of: lowercase, uppercase, digits, symbols (or use 20+ characters).")
    return out


# ------------------------------------------------------------------------------- tokens
def new_token(nbytes: int = 32) -> str:
    return secrets.token_urlsafe(nbytes)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------- encryption
def seal(key: bytes, plaintext: bytes, aad: bytes) -> bytes:
    nonce = os.urandom(12)
    return MAGIC + nonce + AESGCM(key).encrypt(nonce, plaintext, aad)


def open_sealed(key: bytes, blob: bytes, aad: bytes) -> bytes:
    if not blob.startswith(MAGIC) or len(blob) < len(MAGIC) + 12 + 16:
        raise IntegrityError("Not a valid encrypted blob.")
    nonce, ct = blob[4:16], blob[16:]
    try:
        return AESGCM(key).decrypt(nonce, ct, aad)
    except InvalidTag as e:
        raise IntegrityError("Decryption failed: wrong key, wrong context or tampered data.") from e


class KeyRing:
    """Holds the master key (key-encryption key). In production keep it in a KMS/HSM and inject via the environment."""

    def __init__(self, master_key: bytes):
        if len(master_key) != 32:
            raise ValueError("The master key must be 32 bytes.")
        self._k = master_key

    @classmethod
    def load(cls, path: Path) -> "KeyRing":
        env = os.getenv("INSIGHTFLOW_MASTER_KEY")
        if env:
            return cls(unb64(env))
        if path.exists():
            return cls(unb64(path.read_text().strip()))
        key = os.urandom(32)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(b64(key))
        return cls(key)

    def export(self) -> str:
        return b64(self._k)

    def wrap(self, data_key: bytes, aad: bytes) -> bytes:
        return seal(self._k, data_key, aad)

    def unwrap(self, wrapped: bytes, aad: bytes) -> bytes:
        return open_sealed(self._k, wrapped, aad)
