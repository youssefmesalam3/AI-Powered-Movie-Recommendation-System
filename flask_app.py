"""
flask_app.py
-------------
Flask application factory for CineMatch.

All JSON routes live under /api/.
HTML page routes serve Jinja2 templates.

The @require_data decorator guards every data-dependent route,
returning 503 if the data singleton isn't ready yet.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from urllib.parse import quote

from datetime import timedelta

from flask import Flask, jsonify, render_template, request, session, redirect, url_for
import pandas as pd

from processing.app_data import app_data
from processing.auth import (
    current_user, hash_password, is_admin, is_logged_in,
    login_user_session, logout_user_session, validate_registration, verify_password,
)
from processing.database import (
    add_to_watchlist, create_user, delete_rating, get_analytics, get_history,
    get_movie_avg_rating, get_movie_rating_for_user, get_user_by_email,
    get_user_by_id, get_user_by_username, get_user_ratings, get_watchlist,
    init_db, is_in_watchlist, record_view, remove_from_watchlist,
    update_user_profile, upsert_rating, get_all_users,
)
from processing.emotion_service import EmotionServiceError, emotion_service
from processing.preprocess import (
    SIM_COLUMNS,
    fetch_person_details,
    fetch_poster,
    get_movie_details,
    recommend,
)

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Emotion → genre / keyword preferences
# ─────────────────────────────────────────────────────────────────────────────

EMOTION_PREFS: dict[str, dict[str, list[str]]] = {
    "happy":    {"genres": ["comedy", "family", "animation", "adventure", "musical"],
                 "keywords": ["fun", "friendship", "joy", "music", "feel-good"]},
    "sad":      {"genres": ["drama", "romance", "biography"],
                 "keywords": ["healing", "inspiration", "hope", "loss", "grief"]},
    "angry":    {"genres": ["action", "thriller", "crime", "war"],
                 "keywords": ["revenge", "fight", "justice", "battle", "power"]},
    "fear":     {"genres": ["horror", "mystery", "thriller"],
                 "keywords": ["survival", "ghost", "dark", "suspense", "supernatural"]},
    "surprise": {"genres": ["adventure", "sciencefiction", "fantasy", "mystery"],
                 "keywords": ["twist", "journey", "discovery", "future", "unexpected"]},
    "disgust":  {"genres": ["crime", "thriller", "mystery"],
                 "keywords": ["corruption", "betrayal", "dark", "justice"]},
    "neutral":  {"genres": ["drama", "adventure", "comedy", "documentary"],
                 "keywords": ["story", "journey", "character", "world", "true story"]},
}


# ─────────────────────────────────────────────────────────────────────────────
# App factory
# ─────────────────────────────────────────────────────────────────────────────

def create_app() -> Flask:
    import os
    base = Path(__file__).parent
    flask_app = Flask(
        __name__,
        template_folder=str(base / "templates"),
        static_folder=str(base / "static"),
    )
    flask_app.config["JSON_SORT_KEYS"]      = False
    flask_app.config["SECRET_KEY"]          = os.getenv("SECRET_KEY", "cinematch-secret-change-in-production-2025")
    flask_app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=7)
    # Initialise SQLite database
    init_db()
    _register_routes(flask_app)
    _register_collab_routes(flask_app)
    _register_auth_routes(flask_app)
    _register_user_routes(flask_app)
    _register_admin_routes(flask_app)
    return flask_app


# ─────────────────────────────────────────────────────────────────────────────
# Guard decorator
# ─────────────────────────────────────────────────────────────────────────────

def require_data(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if not app_data.is_ready:
            return jsonify({"error": "Data is still loading — try again shortly."}), 503
        return fn(*args, **kwargs)
    return wrapper


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

def _register_routes(app: Flask) -> None:

    # ── Context processor ─────────────────────────────────────────────────
    @app.context_processor
    def inject_session_user():
        """Injects auth state into every Jinja2 template automatically."""
        u = current_user(session)
        return {
            "session_user":       u,
            "session_logged_in":  bool(u),
            "session_is_admin":   bool(u.get("is_admin", False)),
            "session_username":   u.get("username", ""),
        }

    # ── HTML pages ────────────────────────────────────────────────────────

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/browse")
    def browse():
        return render_template("browse.html")

    @app.route("/discover")
    def discover():
        return render_template("discover.html")

    @app.route("/movie/<int:movie_id>")
    def movie_detail(movie_id: int):
        user = current_user(session)
        if user:
            record_view(user["user_id"], movie_id)
        return render_template("movie_detail.html", movie_id=movie_id)

    @app.route("/login")
    def login_page():
        if is_logged_in(session):
            return redirect("/profile")
        return render_template("login.html")

    @app.route("/register")
    def register_page():
        if is_logged_in(session):
            return redirect("/profile")
        return render_template("register.html")

    @app.route("/profile")
    def profile_page():
        if not is_logged_in(session):
            return redirect("/login")
        return render_template("profile.html")

    @app.route("/watchlist")
    def watchlist_page():
        if not is_logged_in(session):
            return redirect("/login")
        return render_template("watchlist.html")

    @app.route("/admin")
    def admin_page():
        if not is_admin(session):
            return redirect("/")
        return render_template("admin.html")

    # ── Status ────────────────────────────────────────────────────────────

    @app.route("/api/status")
    def api_status():
        return jsonify({
            "ready":       app_data.is_ready,
            "movie_count": app_data.movie_count,
        })

    # ── Movies list (paginated, fast — no poster fetches) ─────────────────

    @app.route("/api/movies")
    @require_data
    def api_movies():
        """
        Params: page (int, default 1), per_page (int, default 24, max 100)
        Returns movie list with title, movie_id, release_year, vote_average.
        Posters are intentionally omitted here — fetch them asynchronously
        via GET /api/movies/<id>/poster.
        """
        try:
            page     = max(1, int(request.args.get("page", 1)))
            per_page = min(100, max(1, int(request.args.get("per_page", 24))))
        except (ValueError, TypeError):
            return jsonify({"error": "page and per_page must be integers."}), 400

        df    = app_data.movies2
        total = len(df)
        start = (page - 1) * per_page
        chunk = df.iloc[start: start + per_page]

        movies_out = []
        for _, row in chunk.iterrows():
            rd = str(row.get("release_date", ""))
            movies_out.append({
                "movie_id":     int(row["movie_id"]),
                "title":        str(row["title"]),
                "release_year": rd[:4] if rd else "",
                "vote_average": round(float(row.get("vote_average", 0)), 1),
            })

        return jsonify({
            "movies":      movies_out,
            "page":        page,
            "per_page":    per_page,
            "total":       total,
            "total_pages": -(-total // per_page),
        })

    # ── Poster (async) ─────────────────────────────────────────────────────

    @app.route("/api/movies/<int:movie_id>/poster")
    def api_poster(movie_id: int):
        return jsonify({"poster": fetch_poster(movie_id)})

    # ── Search ─────────────────────────────────────────────────────────────

    @app.route("/api/movies/search")
    @require_data
    def api_search():
        q = request.args.get("q", "").strip()
        if not q:
            return jsonify({"error": "Query param 'q' is required."}), 400

        df   = app_data.movies2
        mask = df["title"].str.contains(q, case=False, na=False, regex=False)
        hits = df[mask].head(15)

        results = []
        for _, row in hits.iterrows():
            mid = int(row["movie_id"])
            rd  = str(row.get("release_date", ""))
            results.append({
                "movie_id":     mid,
                "title":        str(row["title"]),
                "release_year": rd[:4] if rd else "",
                "vote_average": round(float(row.get("vote_average", 0)), 1),
                "poster":       fetch_poster(mid),
            })

        return jsonify({"query": q, "results": results})

    # ── All titles (for autocomplete seed) ────────────────────────────────

    @app.route("/api/movies/titles")
    @require_data
    def api_titles():
        return jsonify({"titles": app_data.titles})

    # ── Movie detail ───────────────────────────────────────────────────────

    @app.route("/api/movies/<int:movie_id>")
    @require_data
    def api_movie_detail(movie_id: int):
        df   = app_data.movies2
        rows = df[df["movie_id"] == movie_id]
        if rows.empty:
            return jsonify({"error": f"Movie {movie_id} not found."}), 404

        title = str(rows.iloc[0]["title"])
        try:
            details = get_movie_details(title)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404
        return jsonify(details)

    # ── Cast ───────────────────────────────────────────────────────────────

    @app.route("/api/movies/<int:movie_id>/cast")
    @require_data
    def api_cast(movie_id: int):
        """
        Query params:
            photos=true   → include photo + biography (slower; makes TMDB calls)
            limit=N       → cap results (default 8, max 12)
        """
        include_photos = request.args.get("photos", "false").lower() == "true"
        try:
            limit = min(12, max(1, int(request.args.get("limit", 8))))
        except (ValueError, TypeError):
            limit = 8

        df   = app_data.movies2
        rows = df[df["movie_id"] == movie_id]
        if rows.empty:
            return jsonify({"error": f"Movie {movie_id} not found."}), 404

        title = str(rows.iloc[0]["title"])
        try:
            details = get_movie_details(title)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404

        cast_out = []
        for person_id in details["cast_ids"][:limit]:
            entry: dict = {"person_id": person_id}
            if include_photos:
                info = fetch_person_details(person_id)
                entry.update({
                    "name":      info["name"],
                    "photo":     info["photo"],
                    "biography": info["biography"][:400] + "…" if len(info.get("biography","")) > 400 else info.get("biography",""),
                    "known_for": info["known_for"],
                })
            cast_out.append(entry)

        return jsonify({
            "movie_id":  movie_id,
            "director":  details["director"],
            "director_photo": (
                f"https://ui-avatars.com/api/?name={quote(details['director'])}"
                "&size=185&background=1e293b&color=f1f5f9&bold=true"
            ),
            "cast": cast_out,
        })

    # ── Content-based recommendations ─────────────────────────────────────

    @app.route("/api/recommendations", methods=["POST"])
    @require_data
    def api_recommendations():
        """
        Body (JSON):
            movie_title  – required
            type         – tags|genres|cast|production|keywords (default: tags)
            top_n        – 1-25 (default: 10)
        """
        body     = request.get_json(silent=True) or {}
        title    = str(body.get("movie_title", "")).strip()
        rec_type = str(body.get("type", "tags")).strip()
        try:
            top_n = min(25, max(1, int(body.get("top_n", 10))))
        except (ValueError, TypeError):
            top_n = 10

        if not title:
            return jsonify({"error": "'movie_title' is required."}), 400
        if rec_type not in SIM_COLUMNS:
            return jsonify({"error": f"Invalid type. Choose: {list(SIM_COLUMNS)}"}), 400

        try:
            results = recommend(app_data.new_df, title, rec_type=rec_type, top_n=top_n)
        except (ValueError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 404

        return jsonify({
            "original_movie":      title,
            "recommendation_type": rec_type,
            "recommendations":     results,
        })

    # ── Emotion-based recommendations ─────────────────────────────────────

    @app.route("/api/recommendations/by-emotion", methods=["POST"])
    @require_data
    def api_emotion_recs():
        """
        Body (JSON):
            emotion  – one of 7 valid emotions (required)
            top_n    – 1-25 (default: 12)

        Uses fully vectorised pandas string matching — no iterrows().
        Returns movies scored by genre + keyword overlap with emotion preferences.
        """
        body    = request.get_json(silent=True) or {}
        emotion = str(body.get("emotion", "")).strip().lower()
        try:
            top_n = min(25, max(1, int(body.get("top_n", 12))))
        except (ValueError, TypeError):
            top_n = 12

        if not emotion:
            return jsonify({"error": "'emotion' is required."}), 400
        prefs = EMOTION_PREFS.get(emotion)
        if prefs is None:
            return jsonify({
                "error": f"Unknown emotion '{emotion}'. Valid: {sorted(EMOTION_PREFS)}"
            }), 400

        df = app_data.new_df.copy()

        # Vectorised matching on pre-built string columns
        genre_pattern   = "|".join(prefs["genres"])
        keyword_pattern = "|".join(prefs["keywords"])

        genre_mask   = df["genres_str"].str.contains(genre_pattern,   case=False, na=False)
        keyword_mask = df["keywords_str"].str.contains(keyword_pattern, case=False, na=False)

        # Score: genre match = 2, keyword match = 1, both = 3
        df["_score"] = (
            genre_mask.astype(int) * 2
            + keyword_mask.astype(int)
        )
        matched = df[df["_score"] > 0].sort_values("_score", ascending=False).head(top_n)

        # Enrich with movies2 data
        movies2 = app_data.movies2
        results = []
        for _, row in matched.iterrows():
            mid  = int(row["movie_id"])
            m2   = movies2[movies2["movie_id"] == mid]
            va   = round(float(m2.iloc[0]["vote_average"]), 1) if not m2.empty else ""
            rd   = str(m2.iloc[0].get("release_date", ""))[:4] if not m2.empty else ""
            results.append({
                "movie_id":          mid,
                "title":             str(row["title"]),
                "poster":            fetch_poster(mid),
                "vote_average":      va,
                "release_year":      rd,
                "emotion_match_score": int(row["_score"]),
            })

        return jsonify({
            "emotion":             emotion,
            "mapped_preferences":  prefs,
            "recommendation_type": "emotion",
            "recommendations":     results,
        })

    # ── Face emotion analysis ──────────────────────────────────────────────

    @app.route("/api/emotion/analyze", methods=["POST"])
    def api_analyze_emotion():
        """
        Accepts multipart/form-data with key 'image' (JPEG / PNG / WEBP).
        Returns EmotionResult JSON.
        """
        if "image" not in request.files:
            return jsonify({"error": "Field 'image' required in multipart/form-data."}), 400

        img_file = request.files["image"]
        if not img_file or not img_file.filename:
            return jsonify({"error": "Empty image file."}), 400

        img_bytes = img_file.read()
        try:
            result = emotion_service.analyze(img_bytes)
        except EmotionServiceError as exc:
            status_map = {
                "missing_api_key":       500,
                "invalid_api_key":       401,
                "quota_exceeded":        429,
                "network_error":         503,
                "model_error":           502,
                "invalid_response":      502,
                "missing_model_dependency": 500,
                "empty_image":           400,
                "image_too_large":       413,
                "invalid_image":         400,
                "image_decode_failed":   400,
                "no_backend":            503,
            }
            return jsonify({"error": str(exc), "error_code": exc.code}), status_map.get(exc.code, 500)

        return jsonify({"success": True, **result})

    # ── Error handlers ─────────────────────────────────────────────────────

    @app.errorhandler(404)
    def not_found(_):
        return jsonify({"error": "Endpoint not found."}), 404

    @app.errorhandler(405)
    def method_not_allowed(_):
        return jsonify({"error": "Method not allowed."}), 405

    @app.errorhandler(500)
    def server_error(exc):
        log.exception("Unhandled server error: %s", exc)
        return jsonify({"error": "Internal server error."}), 500


def _register_collab_routes(app: Flask) -> None:
    """
    Collaborative + Hybrid recommendation routes.
    Called from create_app() after _register_routes().
    """

    def _enrich(raw: list[dict], score_key: str = "score") -> list[dict]:
        results = []
        for entry in raw:
            tmdb_id = entry.get("tmdb_id")
            if not tmdb_id:
                continue
            try:
                mid = int(tmdb_id)
            except (ValueError, TypeError):
                continue
            title        = f"Movie {mid}"
            poster       = fetch_poster(mid)
            vote_average = 0.0
            release_year = ""
            if app_data.movies2 is not None:
                rows = app_data.movies2[app_data.movies2["movie_id"] == mid]
                if not rows.empty:
                    r            = rows.iloc[0]
                    title        = str(r["title"])
                    vote_average = round(float(r["vote_average"]) if r["vote_average"] else 0.0, 1)
                    rd           = str(r["release_date"]) if r["release_date"] else ""
                    release_year = rd[:4] if rd else ""
            enriched = {
                "tmdb_id":      mid,
                "movie_id":     mid,
                "title":        title,
                "poster":       poster,
                "vote_average": vote_average,
                "release_year": release_year,
                score_key:      entry.get(score_key, 0),
            }
            for k in ("collab_score", "content_score", "hybrid_score"):
                if k in entry and k != score_key:
                    enriched[k] = entry[k]
            results.append(enriched)
        return results

    def collab_guard():
        if not app_data.collab_ready:
            msg = (
                "Collaborative engine not available. "
                "Add ratings.csv and links.csv to Files/ from Kaggle to enable it."
            )
            if app_data.collab_error:
                msg += f" Detail: {app_data.collab_error}"
            return jsonify({"error": msg}), 503
        return None

    # ── Status ──────────────────────────────────────────────────────────────

    @app.route("/api/collaborative/status")
    def api_collab_status():
        return jsonify({
            "available": app_data.collab_ready,
            "error":     app_data.collab_error or None,
        })

    # ── Sample users (for demo) ──────────────────────────────────────────────

    @app.route("/api/collaborative/users/sample")
    def api_collab_sample_users():
        err = collab_guard()
        if err:
            return err
        from processing.collaborative import collaborative_engine
        return jsonify({"users": collaborative_engine.known_users(limit=50)})

    # ── User profile ─────────────────────────────────────────────────────────

    @app.route("/api/collaborative/users/<int:user_id>")
    def api_user_profile(user_id: int):
        err = collab_guard()
        if err:
            return err
        from processing.collaborative import collaborative_engine
        try:
            profile = collaborative_engine.user_profile(user_id)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404

        enriched = []
        for entry in profile.get("top_rated", []):
            tmdb_id = entry["tmdb_id"]
            row = (
                app_data.movies2[app_data.movies2["movie_id"] == tmdb_id]
                if app_data.movies2 is not None else None
            )
            title  = str(row.iloc[0]["title"]) if row is not None and not row.empty else f"Movie {tmdb_id}"
            poster = fetch_poster(int(tmdb_id))
            enriched.append({**entry, "title": title, "poster": poster})
        profile["top_rated"] = enriched
        return jsonify(profile)

    # ── Similar users ────────────────────────────────────────────────────────

    @app.route("/api/collaborative/users/<int:user_id>/similar")
    def api_similar_users(user_id: int):
        err = collab_guard()
        if err:
            return err
        from processing.collaborative import collaborative_engine
        try:
            users = collaborative_engine.similar_users(user_id, top_n=8)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404
        return jsonify({"user_id": user_id, "similar_users": users})

    # ── Pure collaborative recommendations ────────────────────────────────────

    @app.route("/api/recommendations/collaborative", methods=["POST"])
    @require_data
    def api_collab_recommendations():
        """
        Body: { user_id (int, required), top_n (int, default 12) }
        """
        err = collab_guard()
        if err:
            return err

        body = request.get_json(silent=True) or {}
        try:
            user_id = int(body.get("user_id", 0))
        except (ValueError, TypeError):
            return jsonify({"error": "'user_id' must be an integer."}), 400
        if not user_id:
            return jsonify({"error": "'user_id' is required."}), 400
        try:
            top_n = min(25, max(1, int(body.get("top_n", 12))))
        except (ValueError, TypeError):
            top_n = 12

        from processing.collaborative import collaborative_engine
        try:
            raw = collaborative_engine.recommend_for_user(user_id, top_n=top_n)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404
        except Exception as exc:
            log.exception("Collaborative recommendation error: %s", exc)
            return jsonify({"error": f"Recommendation engine error: {exc}"}), 500

        try:
            enriched = _enrich(raw, "score")
        except Exception as exc:
            log.exception("Enrich error: %s", exc)
            enriched = []

        return jsonify({
            "user_id":             user_id,
            "recommendation_type": "collaborative",
            "recommendations":     enriched,
        })

    # ── Hybrid recommendations ────────────────────────────────────────────────

    @app.route("/api/recommendations/hybrid", methods=["POST"])
    @require_data
    def api_hybrid_recommendations():
        """
        Body: {
            user_id      (int,   required),
            movie_title  (str,   required — content anchor),
            top_n        (int,   default 12),
            alpha        (float, default 0.6 — 1=pure collab, 0=pure content)
        }
        """
        err = collab_guard()
        if err:
            return err

        body = request.get_json(silent=True) or {}
        try:
            user_id = int(body.get("user_id", 0))
        except (ValueError, TypeError):
            return jsonify({"error": "'user_id' must be an integer."}), 400
        if not user_id:
            return jsonify({"error": "'user_id' is required."}), 400

        movie_title = str(body.get("movie_title", "")).strip()
        if not movie_title:
            return jsonify({"error": "'movie_title' is required."}), 400

        try:
            top_n = min(25, max(1, int(body.get("top_n", 12))))
            alpha = max(0.0, min(1.0, float(body.get("alpha", 0.6))))
        except (ValueError, TypeError):
            top_n, alpha = 12, 0.6

        from processing.collaborative import collaborative_engine
        try:
            raw = collaborative_engine.recommend_hybrid(
                user_id     = user_id,
                movie_title = movie_title,
                new_df      = app_data.new_df,
                top_n       = top_n,
                alpha       = alpha,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404
        except Exception as exc:
            log.exception("Hybrid recommendation error: %s", exc)
            return jsonify({"error": f"Hybrid engine error: {exc}"}), 500

        try:
            enriched = _enrich(raw, "hybrid_score")
        except Exception as exc:
            log.exception("Enrich hybrid error: %s", exc)
            enriched = []

        return jsonify({
            "user_id":             user_id,
            "movie_title":         movie_title,
            "alpha":               alpha,
            "recommendation_type": "hybrid",
            "recommendations":     enriched,
        })


# ─────────────────────────────────────────────────────────────────────────────
# Auth routes
# ─────────────────────────────────────────────────────────────────────────────

def _register_auth_routes(app: Flask) -> None:

    @app.route("/api/auth/register", methods=["POST"])
    def api_register():
        body     = request.get_json(silent=True) or {}
        username = str(body.get("username", "")).strip()
        email    = str(body.get("email", "")).strip()
        password = str(body.get("password", ""))

        errors = validate_registration(username, email, password)
        if errors:
            return jsonify({"error": errors[0], "errors": errors}), 400

        if get_user_by_username(username):
            return jsonify({"error": "Username already taken."}), 409
        if get_user_by_email(email):
            return jsonify({"error": "Email already registered."}), 409

        uid = create_user(username, email, hash_password(password))
        if not uid:
            return jsonify({"error": "Registration failed. Please try again."}), 500

        user = get_user_by_id(uid)
        login_user_session(session, user)
        return jsonify({"success": True, "user_id": uid, "username": username}), 201

    @app.route("/api/auth/login", methods=["POST"])
    def api_login():
        body     = request.get_json(silent=True) or {}
        login    = str(body.get("login", "")).strip()       # username or email
        password = str(body.get("password", ""))

        user = get_user_by_username(login) or get_user_by_email(login)
        if not user or not verify_password(password, user["password_hash"]):
            return jsonify({"error": "Invalid username/email or password."}), 401

        login_user_session(session, user)
        return jsonify({
            "success":  True,
            "user_id":  user["user_id"],
            "username": user["username"],
            "is_admin": bool(user["is_admin"]),
        })

    @app.route("/api/auth/logout", methods=["POST"])
    def api_logout():
        logout_user_session(session)
        return jsonify({"success": True})

    @app.route("/api/auth/me")
    def api_me():
        user = current_user(session)
        if not user:
            return jsonify({"logged_in": False}), 200
        db_user = get_user_by_id(user["user_id"])
        if not db_user:
            logout_user_session(session)
            return jsonify({"logged_in": False}), 200
        return jsonify({
            "logged_in": True,
            "user_id":   db_user["user_id"],
            "username":  db_user["username"],
            "email":     db_user["email"],
            "join_date": db_user["join_date"],
            "is_admin":  bool(db_user["is_admin"]),
        })


# ─────────────────────────────────────────────────────────────────────────────
# User routes (ratings, watchlist, history, profile update)
# ─────────────────────────────────────────────────────────────────────────────

def _register_user_routes(app: Flask) -> None:

    def _require_login():
        if not is_logged_in(session):
            return jsonify({"error": "Login required."}), 401
        return None

    # ── Profile update ────────────────────────────────────────────────────

    @app.route("/api/user/profile", methods=["POST"])
    def api_update_profile():
        err = _require_login()
        if err: return err
        body     = request.get_json(silent=True) or {}
        uid      = session["user_id"]
        username = str(body.get("username", "")).strip()
        email    = str(body.get("email", "")).strip()
        if not username or not email:
            return jsonify({"error": "Username and email required."}), 400
        ok = update_user_profile(uid, username, email)
        if not ok:
            return jsonify({"error": "Username or email already taken."}), 409
        session["username"] = username
        return jsonify({"success": True})

    # ── Ratings ───────────────────────────────────────────────────────────

    @app.route("/api/movies/<int:movie_id>/rate", methods=["POST"])
    def api_rate_movie(movie_id: int):
        err = _require_login()
        if err: return err
        body = request.get_json(silent=True) or {}
        try:
            score = float(body.get("score", 0))
        except (TypeError, ValueError):
            return jsonify({"error": "Score must be a number between 0.5 and 5."}), 400
        if not (0.5 <= score <= 5.0):
            return jsonify({"error": "Score must be between 0.5 and 5.0."}), 400
        uid = session["user_id"]
        ok  = upsert_rating(uid, movie_id, score)
        if not ok:
            return jsonify({"error": "Failed to save rating."}), 500
        avg = get_movie_avg_rating(movie_id)
        return jsonify({"success": True, "your_score": score, "movie_avg": avg})

    @app.route("/api/movies/<int:movie_id>/rate", methods=["DELETE"])
    def api_delete_rating(movie_id: int):
        err = _require_login()
        if err: return err
        delete_rating(session["user_id"], movie_id)
        return jsonify({"success": True})

    @app.route("/api/movies/<int:movie_id>/view", methods=["POST"])
    def api_record_view(movie_id: int):
        """Explicitly record a view so the history updates after rating."""
        if is_logged_in(session):
            record_view(session["user_id"], movie_id)
        return jsonify({"success": True})

    @app.route("/api/movies/<int:movie_id>/rating")
    def api_get_rating(movie_id: int):
        user_score = None
        if is_logged_in(session):
            user_score = get_movie_rating_for_user(session["user_id"], movie_id)
        avg = get_movie_avg_rating(movie_id)
        return jsonify({
            "movie_id":   movie_id,
            "user_score": user_score,
            "avg_score":  avg,
        })

    @app.route("/api/user/ratings")
    def api_my_ratings():
        err = _require_login()
        if err: return err
        rows = get_user_ratings(session["user_id"])
        # Enrich with titles
        enriched = []
        for r in rows:
            mid = r["movie_id"]
            row2 = (
                app_data.movies2[app_data.movies2["movie_id"] == mid]
                if app_data.movies2 is not None else None
            )
            title  = str(row2.iloc[0]["title"]) if row2 is not None and not row2.empty else f"Movie {mid}"
            poster = fetch_poster(mid)
            enriched.append({**r, "title": title, "poster": poster})
        return jsonify({"ratings": enriched})

    # ── Watchlist ─────────────────────────────────────────────────────────

    @app.route("/api/movies/<int:movie_id>/watchlist", methods=["POST"])
    def api_add_watchlist(movie_id: int):
        err = _require_login()
        if err: return err
        add_to_watchlist(session["user_id"], movie_id)
        return jsonify({"success": True, "in_watchlist": True})

    @app.route("/api/movies/<int:movie_id>/watchlist", methods=["DELETE"])
    def api_remove_watchlist(movie_id: int):
        err = _require_login()
        if err: return err
        remove_from_watchlist(session["user_id"], movie_id)
        return jsonify({"success": True, "in_watchlist": False})

    @app.route("/api/movies/<int:movie_id>/watchlist")
    def api_watchlist_status(movie_id: int):
        in_wl = is_in_watchlist(session.get("user_id", -1), movie_id) if is_logged_in(session) else False
        return jsonify({"movie_id": movie_id, "in_watchlist": in_wl})

    @app.route("/api/user/watchlist")
    def api_my_watchlist():
        err = _require_login()
        if err: return err
        rows = get_watchlist(session["user_id"])
        enriched = []
        for r in rows:
            mid = r["movie_id"]
            row2 = (
                app_data.movies2[app_data.movies2["movie_id"] == mid]
                if app_data.movies2 is not None else None
            )
            title  = str(row2.iloc[0]["title"]) if row2 is not None and not row2.empty else f"Movie {mid}"
            poster = fetch_poster(mid)
            rd     = str(row2.iloc[0].get("release_date", ""))[:4] if row2 is not None and not row2.empty else ""
            enriched.append({**r, "title": title, "poster": poster, "release_year": rd})
        return jsonify({"watchlist": enriched})

    # ── History ───────────────────────────────────────────────────────────

    @app.route("/api/user/history")
    def api_my_history():
        err = _require_login()
        if err: return err
        rows = get_history(session["user_id"], limit=50)
        enriched = []
        for r in rows:
            mid = r["movie_id"]
            row2 = (
                app_data.movies2[app_data.movies2["movie_id"] == mid]
                if app_data.movies2 is not None else None
            )
            title  = str(row2.iloc[0]["title"]) if row2 is not None and not row2.empty else f"Movie {mid}"
            poster = fetch_poster(mid)
            enriched.append({**r, "title": title, "poster": poster})
        return jsonify({"history": enriched})

    # ── Genre filter ──────────────────────────────────────────────────────

    @app.route("/api/movies/by-genre")
    @require_data
    def api_movies_by_genre():
        """
        Query params:
            genre   – e.g. Action, Comedy, Drama (required)
            page    – int (default 1)
            per_page– int (default 24, max 100)
        """
        genre = request.args.get("genre", "").strip()
        if not genre:
            return jsonify({"error": "Query param 'genre' is required."}), 400
        try:
            page     = max(1, int(request.args.get("page", 1)))
            per_page = min(100, max(1, int(request.args.get("per_page", 24))))
        except (ValueError, TypeError):
            page, per_page = 1, 24

        df      = app_data.new_df
        mask    = df["genres_str"].str.contains(genre.lower(), case=False, na=False)
        matched = df[mask]

        total   = len(matched)
        start   = (page - 1) * per_page
        chunk   = matched.iloc[start: start + per_page]

        movies2 = app_data.movies2
        results = []
        for _, row in chunk.iterrows():
            mid  = int(row["movie_id"])
            m2   = movies2[movies2["movie_id"] == mid] if movies2 is not None else None
            va   = round(float(m2.iloc[0]["vote_average"]), 1) if m2 is not None and not m2.empty else ""
            rd   = str(m2.iloc[0].get("release_date", ""))[:4] if m2 is not None and not m2.empty else ""
            results.append({
                "movie_id":     mid,
                "title":        str(row["title"]),
                "release_year": rd,
                "vote_average": va,
            })

        return jsonify({
            "genre":       genre,
            "movies":      results,
            "page":        page,
            "per_page":    per_page,
            "total":       total,
            "total_pages": -(-total // per_page),
        })

    # ── Available genres ──────────────────────────────────────────────────

    @app.route("/api/genres")
    @require_data
    def api_genres():
        """Return sorted list of all unique genres in the dataset."""
        df     = app_data.new_df
        genres = set()
        for val in df["genres_str"].dropna():
            for g in str(val).split():
                if len(g) > 2:
                    genres.add(g.capitalize())
        return jsonify({"genres": sorted(genres)})

    # ── Keyword filter ─────────────────────────────────────────────────────

    @app.route("/api/movies/by-keyword")
    @require_data
    def api_movies_by_keyword():
        keyword = request.args.get("keyword", "").strip()
        if not keyword:
            return jsonify({"error": "keyword param required"}), 400
        try:
            page     = max(1, int(request.args.get("page", 1)))
            per_page = min(100, max(1, int(request.args.get("per_page", 24))))
        except (ValueError, TypeError):
            page, per_page = 1, 24

        df      = app_data.new_df
        mask    = df["keywords_str"].str.contains(keyword, case=False, na=False, regex=False)
        matched = df[mask]
        total   = len(matched)
        chunk   = matched.iloc[(page-1)*per_page : page*per_page]

        movies2 = app_data.movies2
        results = []
        for _, row in chunk.iterrows():
            mid = int(row["movie_id"])
            m2  = movies2[movies2["movie_id"] == mid] if movies2 is not None else None
            va  = round(float(m2.iloc[0]["vote_average"]),1) if m2 is not None and not m2.empty else ""
            rd  = str(m2.iloc[0].get("release_date",""))[:4] if m2 is not None and not m2.empty else ""
            results.append({"movie_id":mid,"title":str(row["title"]),"release_year":rd,"vote_average":va})
        return jsonify({"keyword":keyword,"movies":results,"page":page,"per_page":per_page,
                        "total":total,"total_pages":-(-total//per_page)})

    # ── Combined genre + keyword filter ───────────────────────────────────────

    @app.route("/api/movies/filter")
    @require_data
    def api_movies_filter():
        genre   = request.args.get("genre",   "").strip()
        keyword = request.args.get("keyword", "").strip()
        if not genre and not keyword:
            return jsonify({"error": "genre or keyword required"}), 400
        try:
            page     = max(1, int(request.args.get("page", 1)))
            per_page = min(100, max(1, int(request.args.get("per_page", 24))))
        except (ValueError, TypeError):
            page, per_page = 1, 24

        df   = app_data.new_df
        mask = pd.Series([True]*len(df), index=df.index)
        if genre:
            mask &= df["genres_str"].str.contains(genre, case=False, na=False, regex=False)
        if keyword:
            mask &= df["keywords_str"].str.contains(keyword, case=False, na=False, regex=False)

        matched = df[mask]
        total   = len(matched)
        chunk   = matched.iloc[(page-1)*per_page : page*per_page]

        movies2 = app_data.movies2
        results = []
        for _, row in chunk.iterrows():
            mid = int(row["movie_id"])
            m2  = movies2[movies2["movie_id"] == mid] if movies2 is not None else None
            va  = round(float(m2.iloc[0]["vote_average"]),1) if m2 is not None and not m2.empty else ""
            rd  = str(m2.iloc[0].get("release_date",""))[:4] if m2 is not None and not m2.empty else ""
            results.append({"movie_id":mid,"title":str(row["title"]),"release_year":rd,"vote_average":va})
        return jsonify({"genre":genre,"keyword":keyword,"movies":results,"page":page,"per_page":per_page,
                        "total":total,"total_pages":-(-total//per_page)})

    # ── Personalised recs — content + collaborative blended ───────────────────

    @app.route("/api/recommendations/personalized")
    @require_data
    def api_personalized_recs():
        """
        Uses the logged-in user's DB ratings to produce recommendations.
        - liked movies  (score >= 3.5): pull item-vectors in SVD space
        - disliked movies (score <= 2.5): push away from those directions
        Falls back to top-voted films when user has no ratings yet.
        Query param: top_n (default 12), mode (hybrid|content|collab)
        """
        if not is_logged_in(session):
            return jsonify({"error": "Login required."}), 401

        try:
            top_n = min(25, max(1, int(request.args.get("top_n", 12))))
            mode  = request.args.get("mode", "hybrid")
        except (ValueError, TypeError):
            top_n, mode = 12, "hybrid"

        uid  = session["user_id"]
        rows = get_user_ratings(uid)   # [{movie_id, score, ...}]

        if not rows:
            # No ratings yet — return top-voted as default
            df  = app_data.movies2
            top = df.nlargest(top_n, "vote_average")
            out = []
            for _, row in top.iterrows():
                mid = int(row["movie_id"])
                rd  = str(row.get("release_date",""))
                out.append({
                    "movie_id":     mid,
                    "title":        str(row["title"]),
                    "release_year": rd[:4] if rd else "",
                    "vote_average": round(float(row.get("vote_average",0)),1),
                    "poster":       fetch_poster(mid),
                })
            return jsonify({"source":"popular","recommendations":out})

        rated_ids = {r["movie_id"] for r in rows}

        # ── Content-based leg: seed from highest-rated film ────────────────
        content_recs = []
        liked_rows   = [r for r in rows if r["score"] >= 3.5]
        if liked_rows:
            seed_mid  = max(liked_rows, key=lambda r: r["score"])["movie_id"]
            df2       = app_data.movies2
            seed_rows = df2[df2["movie_id"] == seed_mid]
            if not seed_rows.empty:
                seed_title = str(seed_rows.iloc[0]["title"])
                try:
                    content_recs = recommend(app_data.new_df, seed_title,
                                             rec_type="tags", top_n=top_n+20)
                    content_recs = [r for r in content_recs
                                    if r["movie_id"] not in rated_ids]
                except Exception as exc:
                    log.warning("Personalized content leg failed: %s", exc)

        # ── Collaborative leg: use app-user ratings as pseudo-vector ───────
        collab_recs = []
        if app_data.collab_ready and mode in ("collab", "hybrid"):
            try:
                from processing.collaborative import collaborative_engine
                raw = collaborative_engine.recommend_for_app_user(
                    app_ratings=rows,
                    top_n=top_n+20,
                )
                collab_recs = _enrich(raw, "score")
                collab_recs = [r for r in collab_recs if r["movie_id"] not in rated_ids]
            except Exception as exc:
                log.warning("Personalized collab leg failed: %s", exc)

        # ── Merge ──────────────────────────────────────────────────────────
        if mode == "content" or not collab_recs:
            final  = content_recs[:top_n]
            source = "content"
        elif mode == "collab" or not content_recs:
            final  = collab_recs[:top_n]
            source = "collab"
        else:
            # Hybrid: interleave collab + content, deduplicated
            seen  = set()
            final = []
            ci, ni = iter(collab_recs), iter(content_recs)
            while len(final) < top_n:
                added = False
                for it in (ci, ni):
                    try:
                        m = next(it)
                        if m["movie_id"] not in seen and len(final) < top_n:
                            final.append(m); seen.add(m["movie_id"]); added = True
                    except StopIteration:
                        pass
                if not added:
                    break
            source = "hybrid"

        return jsonify({"source":source,"recommendations":final})


# ─────────────────────────────────────────────────────────────────────────────
# Admin routes
# ─────────────────────────────────────────────────────────────────────────────

def _register_admin_routes(app: Flask) -> None:

    def _require_admin():
        if not is_admin(session):
            return jsonify({"error": "Admin access required."}), 403
        return None

    @app.route("/api/admin/analytics")
    def api_admin_analytics():
        err = _require_admin()
        if err: return err
        analytics = get_analytics()
        analytics["movie_count"]   = app_data.movie_count
        analytics["collab_ready"]  = app_data.collab_ready
        analytics["collab_error"]  = app_data.collab_error or ""
        analytics["data_ready"]    = app_data.is_ready
        return jsonify(analytics)

    @app.route("/api/admin/users")
    def api_admin_users():
        err = _require_admin()
        if err: return err
        users = get_all_users(limit=500)
        for u in users:
            u.pop("password_hash", None)
        return jsonify({"users": users})

    @app.route("/api/admin/users/set-admin", methods=["POST"])
    def api_set_admin():
        err = _require_admin()
        if err: return err
        body          = request.get_json(silent=True) or {}
        user_id       = int(body.get("user_id", 0))
        is_admin_flag = bool(body.get("is_admin", False))
        if not user_id:
            return jsonify({"error": "user_id required"}), 400
        if user_id == session["user_id"] and not is_admin_flag:
            return jsonify({"error": "You cannot demote yourself"}), 400
        from processing.database import update_user_admin
        update_user_admin(user_id, is_admin_flag)
        return jsonify({"success": True, "user_id": user_id, "is_admin": is_admin_flag})

    @app.route("/api/admin/status")
    def api_admin_status():
        err = _require_admin()
        if err: return err
        return jsonify({
            "data_ready":   app_data.is_ready,
            "movie_count":  app_data.movie_count,
            "collab_ready": app_data.collab_ready,
            "collab_error": app_data.collab_error or None,
            "db_path":      "cinematch.db",
        })
