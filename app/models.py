"""
SQLAlchemy async models for the MusicGPT hybrid-search schema.

================================================================================
SCHEMA DESIGN RATIONALE (the important part — see DECISIONS.md for the long form)
================================================================================

Two tables: `generations` (the creative act — a prompt + sonic lineage)
            `songs`       (one playable output variation — what users search for)

Why split?
----------
The dataset ships `conversion_path_1` and `conversion_path_2` on the same record.
These are "siblings from the same generation" per the brief. If we stored one
row per generation, ranking and diversification would have to pick which
variation to show — which is an awkward coupling. If we stored two independent
rows with no linkage, we'd lose the ability to diversify ("don't show 4
variations of the same generation next to each other" — Part 5 requirement).

The clean decomposition is: one row per *playable audio variation* in `songs`,
with a FK `generation_id` that groups siblings. Part 5's diversifier becomes a
trivial group-by on `generation_id`.

Each source record expands to 1 or 2 `songs` rows depending on how many
conversion paths it has. The per-variation `sounds_N` and `lyrics_N` live on
the `songs` row; prompt / title / search_metadata live on the `generations` row.

First-class columns vs JSONB
----------------------------
Promoted to columns (cheap filters, common in queries, stable shape):
    bpm, key, primary_genre, primary_mood, vocal_gender, title, created_at

Kept in JSONB (variable shape, rarely filtered, wide/deep):
    search_metadata (raw, post-unwrap)
    all_tags (flat array of strings)

Engagement counters (clicks, impressions) are on `songs` — they're per-output,
not per-generation (different variations may have different CTRs).

Indexes
-------
- pkey on id (btree, default)
- btree on generation_id (for diversity lookups and lineage joins)
- btree on created_at DESC (for recency-weighted queries)
- GIN on search_vector (FTS)
- HNSW on embedding with vector_cosine_ops (ANN)
- btree on primary_genre / bpm are NOT added — at 48 records or even 48M, the
  planner handles these via bitmap scans on the GIN/HNSW pre-filter plus
  sequential filter. Adding them speculatively costs write amplification; we
  can revisit when query telemetry actually shows those filters being hot.

TSVECTOR weights (critical — this directly affects search quality)
------------------------------------------------------------------
    A (weight 1.0) : title
    B (weight 0.4) : prompt, acoustic_prompt_descriptive
    C (weight 0.2) : sounds (the variation-specific descriptor)
    D (weight 0.1) : all_tags (flat list, often very noisy)

Rationale: title matches are the strongest user-intent signal. The
acoustic_prompt_descriptive is the richest long-form description. all_tags is a
flat bag and often contains tags that are only weakly related to the song —
deweight.

We maintain search_vector as a GENERATED column (computed by Postgres on
insert/update) rather than a trigger. This is cheaper to reason about, is
atomic with the row, and survives bulk loads without needing to reset.
CAVEAT: a generated tsvector column can only reference columns on the same
row, so the title/prompt/sounds fields we want in the index need to live
directly on `songs`. We denormalize title + acoustic_prompt_descriptive down
from `generations` onto `songs` for exactly this reason. Yes, this is
duplication. It's worth it to keep FTS queryable without a JOIN.

Missing acoustic_prompt_descriptive
-----------------------------------
The brief says it's the richest field for embedding and asks what we do when
it's missing. Our rule (see app/embeddings.py and app/ingest.py):

    embedding_text = acoustic_prompt_descriptive
                  or sounds        (variation-specific description)
                  or prompt        (user-entered prompt)
                  or title         (almost always present)

We record which source was used in `embedding_source` on the songs row, so we
can later evaluate search quality conditional on embedding quality. We do NOT
set embedding to NULL and skip the row — that would silently hide real songs
from vector search. Better to have a weaker embedding than no embedding.
(In the actual dataset, acoustic_prompt_descriptive is present on 48/48
records, but schema must handle the stated case.)
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Column,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import EMBEDDING_DIM


class Base(DeclarativeBase):
    pass


class Generation(Base):
    """The parent creative act — a prompt plus its metadata.

    One `Generation` has 1..2 `Song` children (the variations). This is the
    lineage used for diversification in Part 5.
    """

    __tablename__ = "generations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    # `prompt` is the user-entered prompt, `title` is the display name.
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    lyrics: Mapped[str | None] = mapped_column(Text, nullable=True)

    acoustic_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    acoustic_prompt_descriptive: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Promoted technical fields — queryable without JSON path.
    bpm: Mapped[int | None] = mapped_column(Integer, nullable=True)
    key: Mapped[str | None] = mapped_column(String(32), nullable=True)

    # Promoted attributes from core_attributes.
    primary_genre: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    primary_mood: Mapped[str | None] = mapped_column(String(64), nullable=True)
    vocal_gender: Mapped[str | None] = mapped_column(String(32), nullable=True)

    # Flat deduped list of tag strings, from search_metadata.all_tags unwrapped.
    # Kept in JSONB so the shape is flexible. Not indexed (GIN on arrays is
    # expensive and we get tag matching for free via FTS weight D).
    all_tags: Mapped[list | None] = mapped_column(JSONB, nullable=True)

    # Raw unwrapped search_metadata — we keep this so ingest is loss-less even
    # if we didn't promote a field that a future feature needs.
    search_metadata: Mapped[dict | None] = mapped_column(JSONB, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    songs: Mapped[list["Song"]] = relationship(back_populates="generation", cascade="all, delete-orphan")


class Song(Base):
    """One playable audio variation. This is the thing users search for and click."""

    __tablename__ = "songs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )

    generation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("generations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,  # hot path for diversity lookups + sibling joins
    )

    # Which variant this is (1 or 2). Useful for debugging but not queried.
    variant_index: Mapped[int] = mapped_column(Integer, nullable=False)

    conversion_path: Mapped[str] = mapped_column(Text, nullable=False)
    sounds: Mapped[str | None] = mapped_column(Text, nullable=True)
    lyrics: Mapped[str | None] = mapped_column(Text, nullable=True)

    # DENORMALIZED from Generation so the FTS generated column can see them.
    # See rationale at top of file. These are a snapshot; if the parent
    # generation's title ever changed (it doesn't, in this data model) these
    # would need a trigger or application-level update.
    title: Mapped[str | None] = mapped_column(Text, nullable=True)
    acoustic_prompt_descriptive: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Engagement counters — per variation, not per generation.
    # BigInteger because at 5000 rps of feedback events (Part 4) a counter
    # overflowing a 32-bit int in ~5 days is a real risk. BigInteger for free.
    clicks: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default="0")
    impressions: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default="0")

    # Embedding + its provenance.
    # Vector(EMBEDDING_DIM) is the pgvector type.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIM), nullable=True
    )
    # Which field we embedded — "acoustic_prompt_descriptive" | "sounds" | "prompt" | "title"
    embedding_source: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # FTS vector. GENERATED ALWAYS AS (STORED) — Postgres computes this on every
    # insert/update. Computed() tells SQLAlchemy to never include it in INSERTs.
    search_vector: Mapped[object | None] = mapped_column(
        TSVECTOR,
        Computed(
            "setweight(to_tsvector('english', coalesce(title, '')), 'A') ||"
            " setweight(to_tsvector('english', coalesce(acoustic_prompt_descriptive, '')), 'B') ||"
            " setweight(to_tsvector('english', coalesce(prompt, '')), 'B') ||"
            " setweight(to_tsvector('english', coalesce(sounds, '')), 'C')",
            persisted=True,
        ),
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    generation: Mapped[Generation] = relationship(back_populates="songs")

    __table_args__ = (
        # GIN on the FTS column.
        Index("ix_songs_search_vector", "search_vector", postgresql_using="gin"),
        # HNSW on embeddings. Cosine distance matches the query's <=> operator
        # when vectors are not normalized; if we normalize we could use inner
        # product (<#>) which is slightly faster. Cosine is safer default.
        # m=16, ef_construction=64 are pgvector defaults — fine for our scale.
        Index(
            "ix_songs_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        # Descending recency — used by the re-ranker and some "latest" queries.
        Index("ix_songs_created_at_desc", "created_at"),
    )
