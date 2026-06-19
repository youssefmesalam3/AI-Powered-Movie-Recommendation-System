"""
processing/database.py
-----------------------
SQLite database layer for CineMatch.

Tables (matching ER Diagram in report):
  users        — user_id, username, email, password_hash, join_date, is_admin
  ratings      — rating_id, user_id, movie_id, score, rated_at
  watchlists   — watchlist_id, user_id, movie_id, added_at
  history      — history_id, user_id, movie_id, last_viewed

All write operations return the affected row ID or None on failure.
All read operations return plain dicts (JSON-serialisable).
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

DB_PATH = Path("cinematch.db")


# ─────────────────────────────────────────────────────────────────────────────
# Connection helper
# ─────────────────────────────────────────────────────────────────────────────

@contextmanager
def _conn():
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def _row_to_dict(row) -> dict:
    return dict(row) if row else {}


# ─────────────────────────────────────────────────────────────────────────────
# Schema creation
# ─────────────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create all tables if they don't exist. Safe to call multiple times."""
    with _conn() as con:
        con.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                user_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT    NOT NULL UNIQUE,
                email         TEXT    NOT NULL UNIQUE,
                password_hash TEXT    NOT NULL,
                join_date     TEXT    NOT NULL DEFAULT (datetime('now')),
                is_admin      INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS ratings (
                rating_id  INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                movie_id   INTEGER NOT NULL,
                score      REAL    NOT NULL CHECK(score >= 0.5 AND score <= 5.0),
                rated_at   TEXT    NOT NULL DEFAULT (datetime('now')),
                UNIQUE(user_id, movie_id)
            );

            CREATE TABLE IF NOT EXISTS watchlists (
                watchlist_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id      INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                movie_id     INTEGER NOT NULL,
                added_at     TEXT    NOT NULL DEFAULT (datetime('now')),
                UNIQUE(user_id, movie_id)
            );

            CREATE TABLE IF NOT EXISTS history (
                history_id  INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                movie_id    INTEGER NOT NULL,
                last_viewed TEXT    NOT NULL DEFAULT (datetime('now')),
                UNIQUE(user_id, movie_id)
            );

            CREATE INDEX IF NOT EXISTS idx_ratings_user   ON ratings(user_id);
            CREATE INDEX IF NOT EXISTS idx_ratings_movie  ON ratings(movie_id);
            CREATE INDEX IF NOT EXISTS idx_watchlist_user ON watchlists(user_id);
            CREATE INDEX IF NOT EXISTS idx_history_user   ON history(user_id);
        """)
    log.info("Database initialised at %s", DB_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# User operations
# ─────────────────────────────────────────────────────────────────────────────

def create_user(username: str, email: str, password_hash: str) -> Optional[int]:
    try:
        with _conn() as con:
            cur = con.execute(
                "INSERT INTO users (username, email, password_hash) VALUES (?,?,?)",
                (username.strip(), email.strip().lower(), password_hash),
            )
            return cur.lastrowid
    except sqlite3.IntegrityError:
        return None


def get_user_by_id(user_id: int) -> dict:
    with _conn() as con:
        row = con.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone()
    return _row_to_dict(row)


def get_user_by_username(username: str) -> dict:
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM users WHERE username=?", (username.strip(),)
        ).fetchone()
    return _row_to_dict(row)


def get_user_by_email(email: str) -> dict:
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM users WHERE email=?", (email.strip().lower(),)
        ).fetchone()
    return _row_to_dict(row)


def update_user_profile(user_id: int, username: str, email: str) -> bool:
    try:
        with _conn() as con:
            con.execute(
                "UPDATE users SET username=?, email=? WHERE user_id=?",
                (username.strip(), email.strip().lower(), user_id),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def update_password(user_id: int, new_hash: str) -> None:
    with _conn() as con:
        con.execute("UPDATE users SET password_hash=? WHERE user_id=?", (new_hash, user_id))


def get_all_users(limit: int = 200) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT user_id, username, email, join_date, is_admin FROM users LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def update_user_admin(user_id: int, is_admin: bool) -> None:
    """Grant or revoke admin privileges for a user."""
    with _conn() as con:
        con.execute(
            "UPDATE users SET is_admin=? WHERE user_id=?",
            (1 if is_admin else 0, user_id),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Rating operations
# ─────────────────────────────────────────────────────────────────────────────

def upsert_rating(user_id: int, movie_id: int, score: float) -> bool:
    """Insert or update a rating. Returns True on success."""
    try:
        with _conn() as con:
            con.execute(
                """INSERT INTO ratings (user_id, movie_id, score, rated_at)
                   VALUES (?,?,?,datetime('now'))
                   ON CONFLICT(user_id, movie_id)
                   DO UPDATE SET score=excluded.score, rated_at=excluded.rated_at""",
                (user_id, movie_id, score),
            )
        return True
    except Exception as exc:
        log.error("upsert_rating failed: %s", exc)
        return False


def get_user_ratings(user_id: int) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM ratings WHERE user_id=? ORDER BY rated_at DESC",
            (user_id,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_movie_rating_for_user(user_id: int, movie_id: int) -> Optional[float]:
    with _conn() as con:
        row = con.execute(
            "SELECT score FROM ratings WHERE user_id=? AND movie_id=?",
            (user_id, movie_id),
        ).fetchone()
    return float(row["score"]) if row else None


def get_movie_avg_rating(movie_id: int) -> Optional[float]:
    with _conn() as con:
        row = con.execute(
            "SELECT AVG(score) AS avg, COUNT(*) AS cnt FROM ratings WHERE movie_id=?",
            (movie_id,),
        ).fetchone()
    if row and row["cnt"] > 0:
        return round(float(row["avg"]), 2)
    return None


def delete_rating(user_id: int, movie_id: int) -> None:
    with _conn() as con:
        con.execute("DELETE FROM ratings WHERE user_id=? AND movie_id=?", (user_id, movie_id))


def get_rating_stats() -> dict:
    with _conn() as con:
        row = con.execute(
            "SELECT COUNT(*) AS total, AVG(score) AS avg FROM ratings"
        ).fetchone()
    return {"total_ratings": row["total"], "avg_score": round(float(row["avg"] or 0), 2)}


# ─────────────────────────────────────────────────────────────────────────────
# Watchlist operations
# ─────────────────────────────────────────────────────────────────────────────

def add_to_watchlist(user_id: int, movie_id: int) -> bool:
    try:
        with _conn() as con:
            con.execute(
                "INSERT OR IGNORE INTO watchlists (user_id, movie_id) VALUES (?,?)",
                (user_id, movie_id),
            )
        return True
    except Exception:
        return False


def remove_from_watchlist(user_id: int, movie_id: int) -> None:
    with _conn() as con:
        con.execute(
            "DELETE FROM watchlists WHERE user_id=? AND movie_id=?",
            (user_id, movie_id),
        )


def get_watchlist(user_id: int) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM watchlists WHERE user_id=? ORDER BY added_at DESC",
            (user_id,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def is_in_watchlist(user_id: int, movie_id: int) -> bool:
    with _conn() as con:
        row = con.execute(
            "SELECT 1 FROM watchlists WHERE user_id=? AND movie_id=?",
            (user_id, movie_id),
        ).fetchone()
    return row is not None


# ─────────────────────────────────────────────────────────────────────────────
# History operations
# ─────────────────────────────────────────────────────────────────────────────

def record_view(user_id: int, movie_id: int) -> None:
    with _conn() as con:
        con.execute(
            """INSERT INTO history (user_id, movie_id, last_viewed)
               VALUES (?,?,datetime('now'))
               ON CONFLICT(user_id, movie_id)
               DO UPDATE SET last_viewed=datetime('now')""",
            (user_id, movie_id),
        )


def get_history(user_id: int, limit: int = 50) -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM history WHERE user_id=? ORDER BY last_viewed DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


# ─────────────────────────────────────────────────────────────────────────────
# Admin / analytics
# ─────────────────────────────────────────────────────────────────────────────

def get_analytics() -> dict:
    with _conn() as con:
        users      = con.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"]
        ratings    = con.execute("SELECT COUNT(*) AS n FROM ratings").fetchone()["n"]
        watchlists = con.execute("SELECT COUNT(*) AS n FROM watchlists").fetchone()["n"]
        history    = con.execute("SELECT COUNT(*) AS n FROM history").fetchone()["n"]
        avg_score  = con.execute("SELECT AVG(score) FROM ratings").fetchone()[0]
        top_movies = con.execute(
            """SELECT movie_id, COUNT(*) AS cnt, AVG(score) AS avg_score
               FROM ratings GROUP BY movie_id ORDER BY cnt DESC LIMIT 10"""
        ).fetchall()
        recent_users = con.execute(
            "SELECT username, email, join_date FROM users ORDER BY join_date DESC LIMIT 10"
        ).fetchall()

    return {
        "total_users":      users,
        "total_ratings":    ratings,
        "total_watchlists": watchlists,
        "total_views":      history,
        "avg_rating":       round(float(avg_score or 0), 2),
        "top_rated_movies": [_row_to_dict(r) for r in top_movies],
        "recent_users":     [_row_to_dict(r) for r in recent_users],
    }
