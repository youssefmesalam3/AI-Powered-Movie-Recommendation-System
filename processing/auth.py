"""
processing/auth.py
-------------------
Authentication helpers: password hashing, session management.

Uses bcrypt for password hashing (NFR: security).
Uses Flask session for login state — no external auth library needed.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
from typing import Optional

log = logging.getLogger(__name__)

# Use bcrypt if available, else fall back to PBKDF2-HMAC-SHA256
try:
    import bcrypt as _bcrypt
    _USE_BCRYPT = True
except ImportError:
    _USE_BCRYPT = False
    log.info("bcrypt not installed — using PBKDF2-HMAC-SHA256 for password hashing.")

SECRET = os.getenv("SECRET_KEY", "cinematch-secret-change-in-production-2025")


# ─────────────────────────────────────────────────────────────────────────────
# Password hashing
# ─────────────────────────────────────────────────────────────────────────────

def hash_password(plain: str) -> str:
    if _USE_BCRYPT:
        return _bcrypt.hashpw(plain.encode(), _bcrypt.gensalt(rounds=12)).decode()
    # PBKDF2 fallback
    dk = hashlib.pbkdf2_hmac("sha256", plain.encode(), SECRET.encode(), 260_000)
    return "pbkdf2:" + dk.hex()


def verify_password(plain: str, stored_hash: str) -> bool:
    try:
        if stored_hash.startswith("pbkdf2:"):
            dk = hashlib.pbkdf2_hmac("sha256", plain.encode(), SECRET.encode(), 260_000)
            return hmac.compare_digest("pbkdf2:" + dk.hex(), stored_hash)
        if _USE_BCRYPT:
            return _bcrypt.checkpw(plain.encode(), stored_hash.encode())
        return False
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────────────

def validate_registration(username: str, email: str, password: str) -> list[str]:
    """Return a list of error messages (empty = valid)."""
    errors = []
    username = username.strip()
    email    = email.strip()

    if len(username) < 3:
        errors.append("Username must be at least 3 characters.")
    if len(username) > 30:
        errors.append("Username must be 30 characters or fewer.")
    if not username.replace("_", "").replace("-", "").isalnum():
        errors.append("Username may only contain letters, numbers, hyphens and underscores.")
    if "@" not in email or "." not in email.split("@")[-1]:
        errors.append("Please enter a valid email address.")
    if len(password) < 6:
        errors.append("Password must be at least 6 characters.")
    return errors


# ─────────────────────────────────────────────────────────────────────────────
# Flask session helpers
# ─────────────────────────────────────────────────────────────────────────────

def login_user_session(session, user: dict) -> None:
    """Store user info in Flask session."""
    session.permanent = True
    session["user_id"]  = user["user_id"]
    session["username"] = user["username"]
    session["is_admin"] = bool(user.get("is_admin", 0))


def logout_user_session(session) -> None:
    session.clear()


def current_user(session) -> dict:
    """Return minimal user dict from session, or empty dict if not logged in."""
    if "user_id" not in session:
        return {}
    return {
        "user_id":  session["user_id"],
        "username": session["username"],
        "is_admin": session.get("is_admin", False),
    }


def is_logged_in(session) -> bool:
    return "user_id" in session


def is_admin(session) -> bool:
    return session.get("is_admin", False)
