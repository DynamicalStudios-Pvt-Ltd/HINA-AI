"""Official OAuth 2.0 PKCE (Google, GitHub, Microsoft) + Windows DPAPI Token Vault for H.I.N.A AI Studio."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional, Tuple

_ENTROPY = b"HINA-AI-Studio-OAuth-DPAPI-v1"

if sys.platform == "win32":
    from ctypes import wintypes

    class _DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]

    def _make_blob(raw: bytes) -> Tuple[_DATA_BLOB, ctypes.Array]:
        buf = (ctypes.c_ubyte * max(1, len(raw))).from_buffer_copy(raw if raw else b"\x00")
        return _DATA_BLOB(len(raw), buf), buf


def _portable_keys() -> Tuple[bytes, bytes]:
    master = (
        os.environ.get("HINA_OAUTH_SECRET", "").strip()
        or os.environ.get("HINA_ADMIN_SECRET", "").strip()
        or "hina-default-oauth-vault-key-change-in-prod"
    ).encode("utf-8")
    enc_k = hashlib.pbkdf2_hmac("sha256", master, _ENTROPY + b":enc", 100_000, dklen=32)
    mac_k = hashlib.pbkdf2_hmac("sha256", master, _ENTROPY + b":mac", 100_000, dklen=32)
    return enc_k, mac_k


def _portable_encrypt(raw: bytes) -> bytes:
    nonce = secrets.token_bytes(16)
    enc_k, mac_k = _portable_keys()
    stream = bytearray()
    blk_idx = 0
    while len(stream) < len(raw):
        stream.extend(hashlib.sha256(enc_k + nonce + blk_idx.to_bytes(4, "big")).digest())
        blk_idx += 1
    ct = bytes(a ^ b for a, b in zip(raw, stream))
    tag = hmac.new(mac_k, nonce + ct, hashlib.sha256).digest()
    return b"HINAENC1" + nonce + tag + ct


def _portable_decrypt(blob: bytes) -> bytes:
    if not blob.startswith(b"HINAENC1") or len(blob) < 56:
        raise ValueError("Invalid encrypted OAuth vault blob")
    nonce = blob[8:24]
    tag = blob[24:56]
    ct = blob[56:]
    enc_k, mac_k = _portable_keys()
    expected = hmac.new(mac_k, nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise ValueError("OAuth vault authentication failed")
    stream = bytearray()
    blk_idx = 0
    while len(stream) < len(ct):
        stream.extend(hashlib.sha256(enc_k + nonce + blk_idx.to_bytes(4, "big")).digest())
        blk_idx += 1
    return bytes(a ^ b for a, b in zip(ct, stream))


def protect_secret_bytes(plaintext: str) -> bytes:
    """Encrypt secret via Windows DPAPI on Win32, or HMAC-authenticated stream cipher elsewhere."""
    raw = (plaintext or "").encode("utf-8")
    if sys.platform != "win32":
        return _portable_encrypt(raw)
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    in_b, _bi = _make_blob(raw)
    ent_b, _be = _make_blob(_ENTROPY)
    out_b = _DATA_BLOB()
    if not crypt32.CryptProtectData(ctypes.byref(in_b), wintypes.LPCWSTR("HINA-AI OAuth Token"), ctypes.byref(ent_b), None, None, 0x01, ctypes.byref(out_b)):
        raise OSError(f"CryptProtectData failed (winerr={ctypes.get_last_error()})")
    try:
        return bytes(ctypes.string_at(out_b.pbData, out_b.cbData))
    finally:
        kernel32.LocalFree(out_b.pbData)


def unprotect_secret_bytes(cipher_bytes: bytes) -> str:
    if sys.platform != "win32":
        return _portable_decrypt(cipher_bytes).decode("utf-8")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    in_b, _bi = _make_blob(cipher_bytes)
    ent_b, _be = _make_blob(_ENTROPY)
    out_b = _DATA_BLOB()
    if not crypt32.CryptUnprotectData(ctypes.byref(in_b), None, ctypes.byref(ent_b), None, None, 0x01, ctypes.byref(out_b)):
        raise OSError(f"CryptUnprotectData failed (winerr={ctypes.get_last_error()})")
    try:
        return bytes(ctypes.string_at(out_b.pbData, out_b.cbData)).decode("utf-8")
    finally:
        kernel32.LocalFree(out_b.pbData)


def generate_pkce_pair() -> Tuple[str, str]:
    """Generate RFC 7636 `(code_verifier, code_challenge_S256)`."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    return verifier, challenge


def build_google_pkce_url(client_id: str, redirect_uri: str, state: str, code_challenge: str, extra_scopes: bool = True) -> str:
    scopes = "openid email profile"
    if extra_scopes:
        scopes += " https://www.googleapis.com/auth/gmail.readonly https://www.googleapis.com/auth/drive.readonly https://www.googleapis.com/auth/calendar.readonly"
    return "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": scopes,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "access_type": "offline",
        "prompt": "select_account consent",
    })


def build_github_pkce_url(client_id: str, redirect_uri: str, state: str, code_challenge: str) -> str:
    return "https://github.com/login/oauth/authorize?" + urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scope": "read:user user:email repo",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    })


def build_microsoft_pkce_url(client_id: str, redirect_uri: str, state: str, code_challenge: str, tenant: str = "common") -> str:
    return f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/authorize?" + urllib.parse.urlencode({
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile offline_access User.Read Mail.Read",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "prompt": "select_account",
    })


def exchange_oauth_code(
    token_url: str,
    client_id: str,
    code: str,
    redirect_uri: str,
    code_verifier: str = "",
    client_secret: str = "",
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    form: Dict[str, str] = {
        "grant_type": "authorization_code",
        "client_id": client_id,
        "code": code,
        "redirect_uri": redirect_uri,
    }
    if client_secret:
        form["client_secret"] = client_secret
    if code_verifier:
        form["code_verifier"] = code_verifier
    req_hdrs = {"Accept": "application/json", **(headers or {})}
    req = urllib.request.Request(token_url, data=urllib.parse.urlencode(form).encode("utf-8"), headers=req_hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=12) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    data["obtained_at"] = time.time()
    return data


def save_dpapi_oauth_token(vault_dir: str, user_id: str, provider: str, token_payload: Dict[str, Any]) -> str:
    os.makedirs(vault_dir, exist_ok=True)
    safe_u = "".join(c for c in user_id if c.isalnum() or c in ("-", "_")) or "anon"
    safe_p = "".join(c for c in provider if c.isalnum() or c in ("-", "_")) or "oauth"
    path = os.path.join(vault_dir, f"{safe_u}_{safe_p}.dpapi")
    enc = protect_secret_bytes(json.dumps(token_payload, ensure_ascii=False))
    with open(path, "wb") as f:
        f.write(enc)
    return path


def load_dpapi_oauth_token(vault_dir: str, user_id: str, provider: str) -> Optional[Dict[str, Any]]:
    safe_u = "".join(c for c in user_id if c.isalnum() or c in ("-", "_")) or "anon"
    safe_p = "".join(c for c in provider if c.isalnum() or c in ("-", "_")) or "oauth"
    path = os.path.join(vault_dir, f"{safe_u}_{safe_p}.dpapi")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as f:
            raw = unprotect_secret_bytes(f.read())
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None
