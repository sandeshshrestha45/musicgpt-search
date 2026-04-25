"""initial schema

Revision ID: 0001_initial
Revises:
Create Date: 2026-04-21 00:00:00.000000

Notes on hand-written SQL:
    - We enable the `vector` extension first. It ships with the pgvector/pgvector
      image but is not loaded into any database by default.
    - `search_vector` is a GENERATED STORED column concatenating weighted
      tsvectors from title (A), prompt + acoustic_prompt_descriptive (B),
      sounds (C). We intentionally exclude all_tags from this generated column
      because all_tags lives on `generations`, not `songs`, and GENERATED
      columns cannot reach other tables. Tags are handled by ingest writing
      them into the `sounds` blob or a later addition if we need weight-D
      matches on them specifically. For this dataset, tag strings are almost
      always present in the acoustic/sounds descriptions anyway.
    - The HNSW index is created with default operator class vector_cosine_ops
      because our queries use the `<=>` (cosine distance) operator.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql


revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Extension
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # 2. generations
    op.create_table(
        "generations",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("prompt", sa.Text(), nullable=True),
        sa.Column("lyrics", sa.Text(), nullable=True),
        sa.Column("acoustic_prompt", sa.Text(), nullable=True),
        sa.Column("acoustic_prompt_descriptive", sa.Text(), nullable=True),
        sa.Column("bpm", sa.Integer(), nullable=True),
        sa.Column("key", sa.String(32), nullable=True),
        sa.Column("primary_genre", sa.String(64), nullable=True),
        sa.Column("primary_mood", sa.String(64), nullable=True),
        sa.Column("vocal_gender", sa.String(32), nullable=True),
        sa.Column("all_tags", postgresql.JSONB(), nullable=True),
        sa.Column("search_metadata", postgresql.JSONB(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_generations_primary_genre", "generations", ["primary_genre"])

    # 3. songs
    op.create_table(
        "songs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "generation_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("generations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("variant_index", sa.Integer(), nullable=False),
        sa.Column("conversion_path", sa.Text(), nullable=False),
        sa.Column("sounds", sa.Text(), nullable=True),
        sa.Column("lyrics", sa.Text(), nullable=True),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("acoustic_prompt_descriptive", sa.Text(), nullable=True),
        sa.Column("prompt", sa.Text(), nullable=True),
        sa.Column("clicks", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("impressions", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("embedding", Vector(384), nullable=True),
        sa.Column("embedding_source", sa.String(64), nullable=True),
        # search_vector added in raw SQL below as a GENERATED STORED column.
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )

    # 4. GENERATED search_vector column — weighted tsvector.
    # A = title, B = acoustic_prompt_descriptive + prompt, C = sounds
    # coalesce('') guards against NULLs (tsvector concat with NULL poisons the whole thing).
    op.execute(
        """
        ALTER TABLE songs
        ADD COLUMN search_vector tsvector
        GENERATED ALWAYS AS (
            setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
            setweight(to_tsvector('english', coalesce(acoustic_prompt_descriptive, '')), 'B') ||
            setweight(to_tsvector('english', coalesce(prompt, '')), 'B') ||
            setweight(to_tsvector('english', coalesce(sounds, '')), 'C')
        ) STORED
        """
    )

    # 5. Indexes on songs
    op.create_index("ix_songs_generation_id", "songs", ["generation_id"])
    op.create_index("ix_songs_created_at_desc", "songs", ["created_at"])
    op.create_index(
        "ix_songs_search_vector",
        "songs",
        ["search_vector"],
        postgresql_using="gin",
    )
    # HNSW index. `WITH (m=16, ef_construction=64)` is the pgvector default and
    # is appropriate for our low-millions target. `vector_cosine_ops` matches the
    # `<=>` distance operator used in search.py.
    op.execute(
        """
        CREATE INDEX ix_songs_embedding_hnsw
        ON songs
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64)
        """
    )


def downgrade() -> None:
    op.drop_index("ix_songs_embedding_hnsw", table_name="songs")
    op.drop_index("ix_songs_search_vector", table_name="songs")
    op.drop_index("ix_songs_created_at_desc", table_name="songs")
    op.drop_index("ix_songs_generation_id", table_name="songs")
    op.drop_table("songs")
    op.drop_index("ix_generations_primary_genre", table_name="generations")
    op.drop_table("generations")
    # We deliberately do NOT drop the vector extension — other schemas may use it.
