"""
processing/collaborative.py
-----------------------------
Three recommendation systems built on the MovieLens 20M dataset:

  1. Collaborative filtering  — SVD matrix factorisation on user–item ratings
  2. Content-based filtering  — cosine similarity on TMDB feature vectors (re-uses preprocess.py)
  3. Hybrid filtering         — weighted blend of collaborative + content scores

Data files required in Files/:
  ratings.csv   — MovieLens ratings  (userId, movieId, rating, timestamp)
  links.csv     — ID bridge          (movieId, imdbId, tmdbId)

Both available from:
  https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset

Public API:
  collab  = CollaborativeEngine()
  collab.load()

  collab.recommend_for_user(user_id, top_n)          → list[dict]
  collab.recommend_hybrid(user_id, movie_title, top_n,
                           alpha)                     → list[dict]
  collab.similar_users(user_id, top_n)                → list[dict]
  collab.user_profile(user_id)                        → dict
  collab.movie_avg_rating(tmdb_id)                    → float | None
  collab.is_ready                                     → bool
"""

from __future__ import annotations

import logging
import pickle
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

log = logging.getLogger(__name__)

FILES = Path("Files")

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

MIN_RATINGS_PER_USER  = 20    # drop users with fewer ratings (cold-start guard)
MIN_RATINGS_PER_MOVIE = 10    # drop movies rated fewer times
SVD_FACTORS           = 50    # latent factors for SVD
MAX_USERS_IN_MATRIX   = 50_000  # cap to keep memory reasonable

COLLAB_CACHE   = FILES / "collab_model.pkl"
RATINGS_SAMPLE = FILES / "ratings_sample.pkl"   # sampled & filtered ratings


# ─────────────────────────────────────────────────────────────────────────────
# Engine
# ─────────────────────────────────────────────────────────────────────────────

class CollaborativeEngine:
    """
    Lazy-loaded collaborative filtering engine.
    Thread-safe: call .load() once at startup.
    """

    def __init__(self) -> None:
        self._lock   = threading.Lock()
        self._loaded = False
        self._error  = ""

        # DataFrames
        self._ratings:   pd.DataFrame | None = None   # (userId, tmdb_id, rating)
        self._links:     pd.DataFrame | None = None   # movieId → tmdb_id
        self._movie_map: pd.DataFrame | None = None   # tmdb_id ↔ matrix col index

        # SVD artefacts
        self._user_factors:  np.ndarray | None = None  # (n_users, k)
        self._item_factors:  np.ndarray | None = None  # (n_items, k)
        self._user_bias:     np.ndarray | None = None
        self._item_bias:     np.ndarray | None = None
        self._global_mean:   float = 0.0

        # Lookup tables
        self._user_index:  dict[int, int] = {}   # userId  → row in SVD matrix
        self._item_index:  dict[int, int] = {}   # tmdb_id → col in SVD matrix
        self._index_item:  dict[int, int] = {}   # col → tmdb_id
        self._index_user:  dict[int, int] = {}   # row → userId

    # ── Public ────────────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._loaded

    @property
    def error(self) -> str:
        return self._error

    def load(self) -> None:
        """Idempotent; safe to call from multiple threads."""
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            try:
                self._load()
                self._loaded = True
            except Exception as exc:
                self._error = str(exc)
                log.error("CollaborativeEngine failed to load: %s", exc)

    # ── Recommendations ───────────────────────────────────────────────────────

    def recommend_for_user(
        self,
        user_id: int,
        top_n: int = 12,
        exclude_seen: bool = True,
    ) -> list[dict]:
        """
        Pure collaborative recommendations for *user_id*.
        Returns list of {"tmdb_id", "score", "already_rated"} dicts.
        Raises ValueError if user_id is not in the training set.
        """
        self._assert_ready()

        if user_id not in self._user_index:
            raise ValueError(
                f"User {user_id} not found in the collaborative model. "
                "They may have too few ratings or not be in the training set."
            )

        u_idx  = self._user_index[user_id]
        scores = self._predict_row(u_idx)          # (n_items,) predicted ratings

        seen_cols: set[int] = set()
        if exclude_seen:
            seen_cols = self._seen_cols(user_id)

        ranked = sorted(
            [(col, float(scores[col])) for col in range(len(scores)) if col not in seen_cols],
            key=lambda x: x[1],
            reverse=True,
        )

        results = []
        for col, score in ranked[:top_n]:
            tmdb_id = self._index_item.get(col)
            if tmdb_id is None:
                continue
            results.append({"tmdb_id": tmdb_id, "score": round(score, 3)})

        return results


    def recommend_for_app_user(
        self,
        app_ratings: list[dict],
        top_n: int = 12,
        liked_threshold: float = 3.5,
        disliked_threshold: float = 2.5,
    ) -> list[dict]:
        """
        Recommend for a CineMatch DB user using their saved ratings.
        Works even when the user is NOT in the MovieLens training set.

        app_ratings: list of dicts with keys:
            movie_id  — TMDB movie ID (int)
            score     — user score 0.5–5.0 (float)

        Strategy:
          1. Split ratings into liked (>= liked_threshold) and
             disliked (<= disliked_threshold).
          2. Build a pseudo user-vector = weighted avg of liked item-factors.
          3. Subtract 0.5 × weighted avg of disliked item-factors.
          4. Score all items via dot product, normalise, rank.
          5. Exclude already-rated movie IDs from results.

        Returns list of {"tmdb_id", "score"} sorted descending.
        """
        self._assert_ready()

        if not app_ratings:
            return []

        rated_ids = {int(r["movie_id"]) for r in app_ratings}

        liked = [
            (int(r["movie_id"]), float(r["score"]))
            for r in app_ratings
            if float(r["score"]) >= liked_threshold
            and int(r["movie_id"]) in self._item_index
        ]
        disliked = [
            (int(r["movie_id"]), float(r["score"]))
            for r in app_ratings
            if float(r["score"]) <= disliked_threshold
            and int(r["movie_id"]) in self._item_index
        ]

        if not liked and not disliked:
            # None of the user's rated movies are in the ML item space
            return []

        k = self._item_factors.shape[1]

        # Weighted average of liked item vectors
        if liked:
            w = np.array([s for _, s in liked], dtype=np.float32)
            v = np.array(
                [self._item_factors[self._item_index[mid]] for mid, _ in liked],
                dtype=np.float32,
            )
            pseudo_vec = np.average(v, axis=0, weights=w)
        else:
            pseudo_vec = np.zeros(k, dtype=np.float32)

        # Subtract weighted disliked vectors
        if disliked:
            dw = np.array([s for _, s in disliked], dtype=np.float32)
            dv = np.array(
                [self._item_factors[self._item_index[mid]] for mid, _ in disliked],
                dtype=np.float32,
            )
            pseudo_vec = pseudo_vec - 0.5 * np.average(dv, axis=0, weights=dw)

        # Dot product: pseudo_vec · every item vector → predicted affinity
        raw = self._item_factors @ pseudo_vec  # shape (n_items,)

        # Normalise to [0, 1]
        mn, mx = float(raw.min()), float(raw.max())
        span = (mx - mn) or 1.0
        norm = (raw - mn) / span

        # Rank and exclude already-rated
        ranked = [
            (col, float(norm[col]))
            for col in range(len(norm))
            if self._index_item.get(col) not in rated_ids
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)

        results = []
        for col, score in ranked[:top_n]:
            tmdb_id = self._index_item.get(col)
            if tmdb_id is not None:
                results.append({"tmdb_id": tmdb_id, "score": round(score, 4)})

        return results


    def recommend_hybrid(
        self,
        user_id: int,
        movie_title: str,
        new_df: pd.DataFrame,
        top_n: int = 12,
        alpha: float = 0.6,
    ) -> list[dict]:
        """
        Hybrid = alpha × collaborative_score + (1-alpha) × content_score.

        alpha=1.0 → pure collaborative
        alpha=0.0 → pure content
        alpha=0.6 → recommended default (collaborative-leaning)

        Returns list of {"tmdb_id", "title", "hybrid_score",
                          "collab_score", "content_score"} dicts.
        """
        self._assert_ready()

        # ── Collaborative scores (all items) ─────────────────────────────────
        collab_scores: dict[int, float] = {}
        if user_id in self._user_index:
            u_idx = self._user_index[user_id]
            raw   = self._predict_row(u_idx)
            seen  = self._seen_cols(user_id)
            for col, score in enumerate(raw):
                if col in seen:
                    continue
                tmdb_id = self._index_item.get(col)
                if tmdb_id is not None:
                    collab_scores[tmdb_id] = float(score)

        # Normalise collab scores to [0, 1]
        if collab_scores:
            mn = min(collab_scores.values())
            mx = max(collab_scores.values())
            span = mx - mn or 1.0
            collab_scores = {k: (v - mn) / span for k, v in collab_scores.items()}

        # ── Content scores from preprocess similarity matrix ──────────────────
        content_scores: dict[int, float] = {}
        try:
            from processing.preprocess import FILES as PFILES, _pkl_load, SIM_COLUMNS
            sim_path = PFILES / SIM_COLUMNS["tags"][1]
            if sim_path.exists():
                sim   = _pkl_load(sim_path)
                mask  = new_df["title"] == movie_title
                if mask.any():
                    row_idx = new_df.index.get_loc(new_df[mask].index[0])
                    scores  = sim[row_idx]
                    mn, mx  = scores.min(), scores.max()
                    span    = float(mx - mn) or 1.0
                    for pos, score in enumerate(scores):
                        mid = int(new_df.iloc[pos]["movie_id"])
                        content_scores[mid] = float((score - mn) / span)
        except Exception as exc:
            log.warning("Hybrid: content scoring failed: %s", exc)

        # ── Merge ─────────────────────────────────────────────────────────────
        all_ids = set(collab_scores) | set(content_scores)
        merged  = []
        for tmdb_id in all_ids:
            cs = collab_scores.get(tmdb_id, 0.0)
            ct = content_scores.get(tmdb_id, 0.0)
            hybrid = alpha * cs + (1.0 - alpha) * ct
            merged.append({
                "tmdb_id":       tmdb_id,
                "hybrid_score":  round(hybrid, 4),
                "collab_score":  round(cs, 4),
                "content_score": round(ct, 4),
            })

        merged.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return merged[:top_n]

    def similar_users(self, user_id: int, top_n: int = 5) -> list[dict]:
        """Return users most similar to *user_id* by cosine similarity of latent vectors."""
        self._assert_ready()
        if user_id not in self._user_index:
            raise ValueError(f"User {user_id} not in model.")

        u_idx = self._user_index[user_id]
        u_vec = self._user_factors[u_idx]
        norms = np.linalg.norm(self._user_factors, axis=1)
        u_norm = np.linalg.norm(u_vec)
        if u_norm == 0:
            return []

        sims = self._user_factors @ u_vec / (norms * u_norm + 1e-9)
        sims[u_idx] = -1.0   # exclude self

        top_idx = np.argsort(sims)[::-1][:top_n]
        return [
            {
                "user_id":    self._index_user[int(i)],
                "similarity": round(float(sims[i]), 4),
            }
            for i in top_idx if int(i) in self._index_user
        ]

    def user_profile(self, user_id: int) -> dict:
        """Return statistics about a user's rating history."""
        self._assert_ready()
        if self._ratings is None:
            return {}

        user_rows = self._ratings[self._ratings["userId"] == user_id]
        if user_rows.empty:
            raise ValueError(f"User {user_id} has no ratings in the dataset.")

        top_rated = (
            user_rows.sort_values("rating", ascending=False)
            .head(10)[["tmdb_id", "rating"]]
            .to_dict("records")
        )

        return {
            "user_id":      user_id,
            "total_ratings":int(len(user_rows)),
            "avg_rating":   round(float(user_rows["rating"].mean()), 2),
            "min_rating":   float(user_rows["rating"].min()),
            "max_rating":   float(user_rows["rating"].max()),
            "in_model":     user_id in self._user_index,
            "top_rated":    top_rated,
        }

    def movie_avg_rating(self, tmdb_id: int) -> Optional[float]:
        """Return the average MovieLens rating for a TMDB movie ID, or None."""
        if self._ratings is None:
            return None
        rows = self._ratings[self._ratings["tmdb_id"] == tmdb_id]
        if rows.empty:
            return None
        return round(float(rows["rating"].mean()), 2)

    def known_users(self, limit: int = 20) -> list[int]:
        """Return a sample of user IDs known to the model (for demo/testing)."""
        return [int(i) for i in list(self._user_index.keys())[:limit]]

    # ── Private: loading ──────────────────────────────────────────────────────

    def _load(self) -> None:
        if COLLAB_CACHE.exists():
            log.info("Loading collaborative model from cache …")
            self._load_from_cache()
        else:
            log.info("Building collaborative model from ratings CSV …")
            self._build_and_cache()

    def _load_from_cache(self) -> None:
        with open(COLLAB_CACHE, "rb") as fh:
            data = pickle.load(fh)
        self._user_factors  = data["user_factors"]
        self._item_factors  = data["item_factors"]
        self._user_bias     = data["user_bias"]
        self._item_bias     = data["item_bias"]
        self._global_mean   = data["global_mean"]
        self._user_index    = data["user_index"]
        self._item_index    = data["item_index"]
        self._index_item    = data["index_item"]
        self._index_user    = data["index_user"]
        self._ratings       = data.get("ratings")
        log.info(
            "Collaborative model loaded: %d users, %d items.",
            len(self._user_index), len(self._item_index),
        )

    def _build_and_cache(self) -> None:
        ratings_path = FILES / "ratings.csv"
        links_path   = FILES / "links.csv"

        if not ratings_path.exists():
            raise FileNotFoundError(
                f"ratings.csv not found at {ratings_path}. "
                "Download from https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset"
            )
        if not links_path.exists():
            raise FileNotFoundError(
                f"links.csv not found at {links_path}. "
                "Download from the same Kaggle page as ratings.csv."
            )

        # ── 1. Load links (movieId → tmdbId) ──────────────────────────────
        log.info("Loading links.csv …")
        links = pd.read_csv(links_path, usecols=["movieId", "tmdbId"])
        links = links.dropna(subset=["tmdbId"])
        links["tmdbId"]  = links["tmdbId"].astype(int)
        links["movieId"] = links["movieId"].astype(int)
        ml_to_tmdb = dict(zip(links["movieId"], links["tmdbId"]))

        # ── 2. Load ratings ────────────────────────────────────────────────
        log.info("Loading ratings.csv (this may take a moment) …")
        ratings = pd.read_csv(
            ratings_path,
            usecols=["userId", "movieId", "rating"],
            dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
        )

        # Map movieId → tmdb_id, drop unmapped
        ratings["tmdb_id"] = ratings["movieId"].map(ml_to_tmdb)
        ratings.dropna(subset=["tmdb_id"], inplace=True)
        ratings["tmdb_id"] = ratings["tmdb_id"].astype(int)
        ratings.drop(columns=["movieId"], inplace=True)

        # ── 3. Filter low-activity users and movies ────────────────────────
        log.info("Filtering low-activity users and movies …")
        movie_counts = ratings["tmdb_id"].value_counts()
        ratings = ratings[ratings["tmdb_id"].isin(
            movie_counts[movie_counts >= MIN_RATINGS_PER_MOVIE].index
        )]
        user_counts = ratings["userId"].value_counts()
        ratings = ratings[ratings["userId"].isin(
            user_counts[user_counts >= MIN_RATINGS_PER_USER].index
        )]

        # Cap users to keep SVD tractable
        if ratings["userId"].nunique() > MAX_USERS_IN_MATRIX:
            top_users = (
                ratings["userId"].value_counts()
                .head(MAX_USERS_IN_MATRIX).index
            )
            ratings = ratings[ratings["userId"].isin(top_users)]

        log.info(
            "Filtered: %d ratings, %d users, %d movies.",
            len(ratings), ratings["userId"].nunique(), ratings["tmdb_id"].nunique(),
        )

        # ── 4. Build user/item index maps ─────────────────────────────────
        users   = sorted(ratings["userId"].unique())
        items   = sorted(ratings["tmdb_id"].unique())
        user_index = {uid: i for i, uid in enumerate(users)}
        item_index = {mid: i for i, mid in enumerate(items)}
        index_item = {i: mid for mid, i in item_index.items()}
        index_user = {i: uid for uid, i in user_index.items()}

        # ── 5. Build sparse user-item matrix ──────────────────────────────
        log.info("Building sparse rating matrix …")
        rows = ratings["userId"].map(user_index).values
        cols = ratings["tmdb_id"].map(item_index).values
        vals = ratings["rating"].values.astype(np.float32)

        n_users = len(users)
        n_items = len(items)
        matrix  = csr_matrix((vals, (rows, cols)), shape=(n_users, n_items))

        # ── 6. Mean-centre per user ────────────────────────────────────────
        log.info("Mean-centring matrix …")
        global_mean = float(vals.mean())
        matrix_dense = matrix.toarray().astype(np.float32)
        user_means   = np.true_divide(
            matrix_dense.sum(axis=1),
            (matrix_dense != 0).sum(axis=1) + 1e-9,
        )
        # Subtract user mean from non-zero entries
        for i in range(n_users):
            mask = matrix_dense[i] != 0
            matrix_dense[i, mask] -= user_means[i]

        # ── 7. SVD ────────────────────────────────────────────────────────
        log.info("Running SVD (k=%d) …", SVD_FACTORS)
        k = min(SVD_FACTORS, min(n_users, n_items) - 1)
        U, sigma, Vt = svds(csr_matrix(matrix_dense), k=k)
        # Sort descending by singular value
        idx   = np.argsort(sigma)[::-1]
        U     = U[:, idx]
        sigma = sigma[idx]
        Vt    = Vt[idx, :]

        user_factors = U * sigma            # (n_users, k)
        item_factors = Vt.T                 # (n_items, k)

        # Simple biases
        user_bias = user_means - global_mean
        item_means = np.true_divide(
            matrix_dense.sum(axis=0),
            (matrix_dense != 0).sum(axis=0) + 1e-9,
        )
        item_bias = item_means

        # ── 8. Cache everything ────────────────────────────────────────────
        log.info("Saving collaborative model to cache …")
        FILES.mkdir(exist_ok=True)
        payload = {
            "user_factors": user_factors,
            "item_factors": item_factors,
            "user_bias":    user_bias,
            "item_bias":    item_bias,
            "global_mean":  global_mean,
            "user_index":   user_index,
            "item_index":   item_index,
            "index_item":   index_item,
            "index_user":   index_user,
            "ratings":      ratings,
        }
        with open(COLLAB_CACHE, "wb") as fh:
            pickle.dump(payload, fh, protocol=4)

        self._user_factors = user_factors
        self._item_factors = item_factors
        self._user_bias    = user_bias
        self._item_bias    = item_bias
        self._global_mean  = global_mean
        self._user_index   = user_index
        self._item_index   = item_index
        self._index_item   = index_item
        self._index_user   = index_user
        self._ratings      = ratings

        log.info(
            "Collaborative model built: %d users, %d items.",
            n_users, n_items,
        )

    # ── Private: inference ────────────────────────────────────────────────────

    def _predict_row(self, u_idx: int) -> np.ndarray:
        """Predicted ratings for every item for user at row u_idx."""
        pred = (
            self._global_mean
            + self._user_bias[u_idx]
            + self._item_bias
            + self._user_factors[u_idx] @ self._item_factors.T
        )
        return pred

    def _seen_cols(self, user_id: int) -> set[int]:
        """Column indices of items already rated by user_id."""
        if self._ratings is None:
            return set()
        user_rows = self._ratings[self._ratings["userId"] == user_id]
        seen_ids  = set(user_rows["tmdb_id"].values)
        return {self._item_index[mid] for mid in seen_ids if mid in self._item_index}

    def _assert_ready(self) -> None:
        if not self._loaded:
            raise RuntimeError(
                "CollaborativeEngine is not loaded. "
                "Call collaborative_engine.load() first."
            )


# Module-level singleton
collaborative_engine = CollaborativeEngine()
