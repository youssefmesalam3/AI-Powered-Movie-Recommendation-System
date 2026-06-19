"""
processing/preprocess.py
-------------------------
Complete TMDB data pipeline:
  - Reads tmdb_5000_credits.csv + tmdb_5000_movies.csv
  - Engineers features (genres, keywords, cast, crew, production companies)
  - Stems & filters text with NLTK
  - Builds / caches 5 cosine-similarity matrices
  - Exposes LRU-cached TMDB API helpers (poster, person details)
  - Returns clean movie detail dicts to Flask routes

Environment variables (optional):
  TMDB_API_KEY   override the default key
"""

from __future__ import annotations

import ast
import logging
import os
import pickle
import string
from functools import lru_cache
from pathlib import Path
from typing import Optional

import nltk
import pandas as pd
import requests
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ── Logging ──────────────────────────────────────────────────────────────────
log = logging.getLogger(__name__)

# ── TMDB config ──────────────────────────────────────────────────────────────
TMDB_KEY    = os.getenv("TMDB_API_KEY", "6177b4297dff132d300422e0343471fb")
TMDB_BASE   = "https://api.themoviedb.org/3"
IMG_W780    = "https://image.tmdb.org/t/p/w780"
IMG_FACE    = "https://image.tmdb.org/t/p/w220_and_h330_face" 
PLACEHOLDER = "https://via.placeholder.com/300x450/111827/6B7280?text=No+Image"

# ── File paths ────────────────────────────────────────────────────────────────
FILES = Path("Files")

# ── NLP tools ────────────────────────────────────────────────────────────────
_stemmer = PorterStemmer()
_stopwords: set[str] = set()


def _ensure_nltk() -> None:
    global _stopwords
    if not _stopwords:
        nltk.download("stopwords", quiet=True)
        _stopwords = set(stopwords.words("english"))


# ─────────────────────────────────────────────────────────────────────────────
# Private: raw JSON column parsers
# ─────────────────────────────────────────────────────────────────────────────

def _names(raw: str, limit: Optional[int] = None) -> list[str]:
    """Parse TMDB JSON array column → list of 'name' values."""
    try:
        items = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    out = [i["name"] for i in items if isinstance(i, dict) and "name" in i]
    return out[:limit] if limit is not None else out


def _directors(raw: str) -> list[str]:
    try:
        items = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    return [i["name"] for i in items if isinstance(i, dict) and i.get("job") == "Director"]


def _cast_ids(raw: str, limit: int = 10) -> list[int]:
    """Return person IDs for top cast members."""
    try:
        items = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    return [int(i["id"]) for i in items[:limit] if isinstance(i, dict) and "id" in i]


def _stem(tokens: list[str]) -> str:
    """Stem, lowercase, remove stop-words & punctuation; join into string."""
    _ensure_nltk()
    table = str.maketrans("", "", string.punctuation)
    out = []
    for tok in tokens:
        w = _stemmer.stem(tok).lower().translate(table)
        if w and w not in _stopwords and len(w) > 2:
            out.append(w)
    return " ".join(out)


def _nospace(lst: list[str]) -> list[str]:
    return [v.replace(" ", "") for v in lst]


# ─────────────────────────────────────────────────────────────────────────────
# Public: build DataFrames from raw CSV
# ─────────────────────────────────────────────────────────────────────────────

def build_dataframes(
    credits_csv: str = str(FILES / "tmdb_5000_credits.csv"),
    movies_csv:  str = str(FILES / "tmdb_5000_movies.csv"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Read raw TMDB CSVs → (movies_df, new_df, movies2_df)

    movies_df  – full metadata DataFrame with list columns (genres, cast …)
    new_df     – NLP-ready slim DataFrame for similarity matrices
    movies2_df – display-only DataFrame with numeric/string columns
    """
    log.info("Reading CSV files …")
    credits = pd.read_csv(credits_csv)
    movies  = pd.read_csv(movies_csv)
    merged  = movies.merge(credits, on="title")

    # ── movies2: display columns ──────────────────────────────────────────
    display_cols = [
        "movie_id", "title", "budget", "overview", "popularity",
        "release_date", "revenue", "runtime", "spoken_languages",
        "status", "vote_average", "vote_count",
    ]
    movies2 = merged[display_cols].copy()

    # ── movies: feature-engineering ───────────────────────────────────────
    feat_cols = [
        "movie_id", "title", "overview", "genres", "keywords",
        "cast", "crew", "production_companies", "release_date",
    ]
    mdf = merged[feat_cols].copy()
    mdf.dropna(inplace=True)

    mdf["genres"]    = mdf["genres"].apply(_names)
    mdf["keywords"]  = mdf["keywords"].apply(_names)
    mdf["top_cast"]  = mdf["cast"].apply(lambda x: _names(x, limit=10))
    mdf["director"]  = mdf["crew"].apply(_directors)
    mdf["prod_comp"] = mdf["production_companies"].apply(_names)

    # Remove spaces so multi-word names aren't split during vectorisation
    mdf["tgenres"]  = mdf["genres"].apply(_nospace)
    mdf["tkeywords"]= mdf["keywords"].apply(_nospace)
    mdf["tcast"]    = mdf["top_cast"].apply(_nospace)
    mdf["tcrew"]    = mdf["director"].apply(_nospace)
    mdf["tprod"]    = mdf["prod_comp"].apply(_nospace)

    # Combined tags for overall similarity
    mdf["tags"] = (
        mdf["overview"].apply(lambda x: x.split())
        + mdf["tgenres"]
        + mdf["tkeywords"]
        + mdf["tcast"]
        + mdf["tcrew"]
    )

    # ── new_df ────────────────────────────────────────────────────────────
    new_df = mdf[[
        "movie_id", "title", "tags",
        "tgenres", "tkeywords", "tcast", "tcrew", "tprod",
        "genres", "keywords",        # keep list forms for emotion matching
    ]].copy()

    # Stringify for CountVectorizer
    for col in ("tgenres", "tcast", "tprod"):
        new_df[col] = new_df[col].apply(lambda lst: " ".join(lst).lower())

    new_df["tags"]      = new_df["tags"].apply(_stem)
    new_df["tkeywords"] = new_df["tkeywords"].apply(_stem)

    # Keep list cols as-is for emotion filtering (do NOT stringify them yet)
    # Rename to cleaner names
    new_df = new_df.rename(columns={
        "tgenres":   "genres_str",
        "tcast":     "cast_str",
        "tprod":     "prod_str",
        "tkeywords": "keywords_str",
    })

    log.info("DataFrames built: %d movies.", len(new_df))
    return mdf, new_df, movies2


# ─────────────────────────────────────────────────────────────────────────────
# Public: pickle cache helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pkl_load(path: Path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _pkl_save(obj, path: Path) -> None:
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)


def load_or_build_dataframes() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load from pickle cache, or build from CSV and cache."""
    cache = {
        "movies":  FILES / "movies_dict.pkl",
        "new_df":  FILES / "new_df_dict.pkl",
        "movies2": FILES / "movies2_dict.pkl",
    }
    if all(p.exists() for p in cache.values()):
        log.info("Loading DataFrames from pickle cache …")
        movies  = pd.DataFrame.from_dict(_pkl_load(cache["movies"]))
        new_df  = pd.DataFrame.from_dict(_pkl_load(cache["new_df"]))
        movies2 = pd.DataFrame.from_dict(_pkl_load(cache["movies2"]))
        return movies, new_df, movies2

    log.info("Cache missing – building from CSV …")
    movies, new_df, movies2 = build_dataframes()
    FILES.mkdir(exist_ok=True)
    _pkl_save(movies.to_dict(),  cache["movies"])
    _pkl_save(new_df.to_dict(),  cache["new_df"])
    _pkl_save(movies2.to_dict(), cache["movies2"])
    log.info("DataFrames persisted to cache.")
    return movies, new_df, movies2


# ─────────────────────────────────────────────────────────────────────────────
# Similarity columns → pickle file names
# ─────────────────────────────────────────────────────────────────────────────

SIM_COLUMNS = {
    "tags":       ("tags",        "similarity_tags_tags.pkl"),
    "genres":     ("genres_str",  "similarity_tags_genres.pkl"),
    "cast":       ("cast_str",    "similarity_tags_tcast.pkl"),
    "production": ("prod_str",    "similarity_tags_tprduction_comp.pkl"),
    "keywords":   ("keywords_str","similarity_tags_keywords.pkl"),
}


def build_all_similarity(new_df: pd.DataFrame) -> None:
    """Build & cache all 5 cosine-similarity matrices that don't exist yet."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    for rec_type, (col, fname) in SIM_COLUMNS.items():
        path = FILES / fname
        if path.exists():
            log.debug("Similarity[%s] already cached.", rec_type)
            continue
        if col not in new_df.columns:
            log.warning("Column '%s' missing, skipping similarity[%s].", col, rec_type)
            continue
        log.info("Building similarity matrix [%s] …", rec_type)
        cv  = CountVectorizer(max_features=5_000, stop_words="english")
        vec = cv.fit_transform(new_df[col]).toarray()
        sim = cosine_similarity(vec)
        _pkl_save(sim, path)
        log.info("Saved similarity[%s] → %s", rec_type, path)


# ─────────────────────────────────────────────────────────────────────────────
# Public: recommendation engine
# ─────────────────────────────────────────────────────────────────────────────

def recommend(
    new_df: pd.DataFrame,
    movie_title: str,
    rec_type: str = "tags",
    top_n: int = 10,
) -> list[dict]:
    """
    Return up to *top_n* movie recommendations as:
        [{"title", "movie_id", "poster", "vote_average", "release_year"}, …]

    rec_type: tags | genres | cast | production | keywords
    """
    if rec_type not in SIM_COLUMNS:
        raise ValueError(f"Invalid rec_type '{rec_type}'. Choose: {list(SIM_COLUMNS)}")

    _, fname = SIM_COLUMNS[rec_type]
    path = FILES / fname
    if not path.exists():
        raise FileNotFoundError(f"Similarity matrix not found: {path}. Run build_all_similarity() first.")

    sim = _pkl_load(path)

    mask = new_df["title"] == movie_title
    if not mask.any():
        raise ValueError(f"Movie not found: {movie_title!r}")

    row_idx = new_df.index.get_loc(new_df[mask].index[0])
    scores  = sorted(enumerate(sim[row_idx]), key=lambda x: x[1], reverse=True)

    results: list[dict] = []
    seen:    set[str]   = set()

    # Also grab movies2 for vote_average
    try:
        movies2 = pd.DataFrame.from_dict(_pkl_load(FILES / "movies2_dict.pkl"))
    except Exception:
        movies2 = None

    for pos, _ in scores[1:]:
        title    = str(new_df.iloc[pos]["title"])
        if title in seen:
            continue
        seen.add(title)
        movie_id = int(new_df.iloc[pos]["movie_id"])

        # Extra metadata
        vote_avg = ""
        year     = ""
        if movies2 is not None:
            r2 = movies2[movies2["movie_id"] == movie_id]
            if not r2.empty:
                va = r2.iloc[0].get("vote_average", "")
                rd = str(r2.iloc[0].get("release_date", ""))
                vote_avg = round(float(va), 1) if va else ""
                year     = rd[:4] if rd else ""

        results.append({
            "title":        title,
            "movie_id":     movie_id,
            "poster":       fetch_poster(movie_id),
            "vote_average": vote_avg,
            "release_year": year,
        })
        if len(results) >= top_n:
            break

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Public: TMDB API helpers (LRU-cached in-process)
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=8192)
def fetch_poster(movie_id: int) -> str:
    """Fetch TMDB w780 poster URL for a movie_id."""
    try:
        r = requests.get(
            f"{TMDB_BASE}/movie/{movie_id}",
            params={"api_key": TMDB_KEY},
            timeout=6,
        )
        r.raise_for_status()
        path = r.json().get("poster_path")
        return f"{IMG_W780}{path}" if path else PLACEHOLDER
    except Exception as exc:
        log.debug("fetch_poster(%s) → %s", movie_id, exc)
        return PLACEHOLDER


# Alias used by old flask_app references
fetch_posters = fetch_poster


@lru_cache(maxsize=8192)
def fetch_person_details(person_id: int) -> dict:
    """
    Return {"name", "photo", "biography", "known_for"} for a TMDB person.
    """
    try:
        r = requests.get(
            f"{TMDB_BASE}/person/{person_id}",
            params={"api_key": TMDB_KEY},
            timeout=6,
        )
        r.raise_for_status()
        d     = r.json()
        photo = f"{IMG_FACE}{d['profile_path']}" if d.get("profile_path") else PLACEHOLDER
        return {
            "name":      d.get("name", ""),
            "photo":     photo,
            "biography": d.get("biography", ""),
            "known_for": d.get("known_for_department", "Acting"),
        }
    except Exception as exc:
        log.debug("fetch_person_details(%s) → %s", person_id, exc)
        return {"name": "", "photo": PLACEHOLDER, "biography": "", "known_for": ""}


# ─────────────────────────────────────────────────────────────────────────────
# Public: full movie detail dict
# ─────────────────────────────────────────────────────────────────────────────

def get_movie_details(movie_title: str) -> dict:
    """
    Return a fully serialisable movie detail dict.
    Reads from cached pickle files (must already exist on disk).
    """
    movies  = pd.DataFrame.from_dict(_pkl_load(FILES / "movies_dict.pkl"))
    movies2 = pd.DataFrame.from_dict(_pkl_load(FILES / "movies2_dict.pkl"))

    row  = movies[movies["title"] == movie_title]
    row2 = movies2[movies2["title"] == movie_title]

    if row.empty or row2.empty:
        raise ValueError(f"Movie not found: {movie_title!r}")

    r  = row.iloc[0]
    r2 = row2.iloc[0]

    movie_id = int(r2["movie_id"])

    # Genres (stored as Python list after build_dataframes)
    genres_raw = r.get("genres", [])
    genres: list[str] = (
        genres_raw if isinstance(genres_raw, list)
        else _names(str(genres_raw))
    )

    # Director
    director_raw = r.get("director", [])
    director: str = (
        director_raw[0] if isinstance(director_raw, list) and director_raw
        else str(director_raw) if director_raw else "Unknown"
    )

    # Spoken languages
    languages: list[str] = []
    try:
        for lang in ast.literal_eval(str(r2.get("spoken_languages", "[]"))):
            if isinstance(lang, dict):
                name = lang.get("name") or lang.get("english_name", "")
                if name:
                    languages.append(name)
    except (ValueError, SyntaxError):
        pass

    # Cast person IDs
    cast_ids: list[int] = _cast_ids(str(r.get("cast", "[]")))

    return {
        "movie_id":     movie_id,
        "title":        str(r2["title"]),
        "poster":       fetch_poster(movie_id),
        "budget":       int(r2["budget"])      if r2.get("budget")      else 0,
        "revenue":      int(r2["revenue"])     if r2.get("revenue")     else 0,
        "runtime":      int(r2["runtime"])     if r2.get("runtime")     else 0,
        "overview":     str(r2["overview"])    if r2.get("overview")    else "",
        "release_date": str(r2.get("release_date", "")),
        "vote_average": round(float(r2.get("vote_average", 0)), 1),
        "vote_count":   int(r2.get("vote_count", 0)),
        "popularity":   round(float(r2.get("popularity", 0)), 1),
        "genres":       genres,
        "director":     director,
        "languages":    languages,
        "cast_ids":     cast_ids,
    }
