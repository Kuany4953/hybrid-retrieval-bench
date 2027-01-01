"""ASGI entrypoint: builds the engine from environment settings."""

from __future__ import annotations

import os
from pathlib import Path

from hybench.server import build_engine, create_app

DATA = Path(os.environ.get("HYBENCH_DATA", "data/raw/extracted/scifact"))
INDEX = Path(os.environ.get("HYBENCH_INDEX", "data/qdrant"))
SPLIT = os.environ.get("HYBENCH_SPLIT", "test")

app = create_app(engine=build_engine(DATA, INDEX, split=SPLIT))
