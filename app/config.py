"""Shared config. Kept tiny on purpose — no Pydantic settings class needed."""

from __future__ import annotations

import os

# asyncpg DSN. Override via env for prod.
DATABASE_URL: str = os.environ.get(
    "DATABASE_URL",
    "postgresql+asyncpg://musicgpt:musicgpt@127.0.0.1:5433/musicgpt",
)

# Sync DSN (used by Alembic — Alembic's default env.py doesn't support asyncpg directly
# without extra plumbing, so we keep a sync URL parallel to the async one).
SYNC_DATABASE_URL: str = os.environ.get(
    "SYNC_DATABASE_URL",
    "postgresql+psycopg2://musicgpt:musicgpt@127.0.0.1:5433/musicgpt",
)

# Embedding dimension. 384 matches small MiniLM-style models; we use deterministic
# hashing to stand in for a real embedding model in this assessment so that the system
# is reproducible without a GPU / network. See app/embeddings.py.
EMBEDDING_DIM: int = 384
