"""
run_app.py
----------
Entry point for CineMatch.

Usage:
    python run_app.py                    # default
    FLASK_DEBUG=1 python run_app.py      # debug mode
    FLASK_PORT=8080 python run_app.py    # custom port

Data is loaded synchronously before the server binds so
  /api/status always returns ready=true once connections are accepted.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt = "%H:%M:%S",
)

from processing.app_data import app_data
from flask_app import create_app

log = logging.getLogger("run_app")


def main() -> None:
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    host  = os.getenv("FLASK_HOST", "0.0.0.0")
    port  = int(os.getenv("FLASK_PORT", "5000"))

    log.info("CineMatch starting …")
    log.info("Loading data (first run builds pickle cache — may take ~30 s) …")

    app_data.load()

    app = create_app()

    log.info("Server ready →  http://localhost:%d", port)
    app.run(host=host, port=port, debug=debug, use_reloader=False)


if __name__ == "__main__":
    main()
