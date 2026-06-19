"""
processing/app_data.py
-----------------------
Thread-safe singleton that loads all DataFrames and builds all
similarity matrices once at startup.

Usage:
    from processing.app_data import app_data
    app_data.load()         # call once at startup
    df = app_data.new_df    # access anywhere
"""

from __future__ import annotations

import logging
import threading

import pandas as pd

from processing.preprocess import build_all_similarity, load_or_build_dataframes

log = logging.getLogger(__name__)


class AppData:
    def __init__(self) -> None:
        self._lock   = threading.Lock()
        self._loaded = False

        self.movies:  pd.DataFrame | None = None
        self.new_df:  pd.DataFrame | None = None
        self.movies2: pd.DataFrame | None = None

        self._collab_ready = False
        self._collab_error = ""

    # ── Public ────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Idempotent; safe to call from multiple threads."""
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            log.info("AppData: loading …")
            self.movies, self.new_df, self.movies2 = load_or_build_dataframes()
            build_all_similarity(self.new_df)
            self._loaded = True
            log.info("AppData: ready — %d movies.", len(self.movies2))
            self._start_collab_loader()

    def _start_collab_loader(self) -> None:
        """Load the collaborative engine in a background thread."""
        def _worker():
            try:
                from processing.collaborative import collaborative_engine
                collaborative_engine.load()
                if collaborative_engine.is_ready:
                    self._collab_ready = True
                    log.info("AppData: collaborative engine ready.")
                else:
                    self._collab_error = getattr(collaborative_engine, "error", "Not ready")
                    log.warning("AppData: collab not ready — %s", self._collab_error)
            except Exception as exc:
                self._collab_error = str(exc)
                log.error("AppData: collab load failed — %s", exc)
        import threading as _t
        _t.Thread(target=_worker, daemon=True, name="collab-loader").start()

    @property
    def collab_ready(self) -> bool:
        return self._collab_ready

    @property
    def collab_error(self) -> str:
        return self._collab_error

    @property
    def is_ready(self) -> bool:
        return self._loaded

    @property
    def movie_count(self) -> int:
        return len(self.movies2) if self.movies2 is not None else 0

    @property
    def titles(self) -> list[str]:
        if self.new_df is None:
            return []
        return self.new_df["title"].tolist()


app_data = AppData()
