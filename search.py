"""
Hybrid search (vector + FTS) with Reciprocal Rank Fusion.

================================================================================
BUGS IN THE ORIGINAL QUERY (Part 2 of the assessment)
================================================================================

Original (abridged):

    WITH vector_ranked AS (
        SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> $1) AS rank
        FROM songs LIMIT 100
    ),
    fts_ranked AS (
        SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank(search_vector, query) DESC) AS rank
        FROM songs, to_tsquery('english', $2) query
        WHERE search_vector @@ query LIMIT 100
    ),
    fused AS (
        SELECT COALESCE(v.id, f.id) AS id,
               (1.0 / (60 + COALESCE(v.rank, 100))) +
               (1.0 / (60 + COALESCE(f.rank, 100))) AS score
        FROM vector_ranked v FULL OUTER JOIN fts_ranked f ON v.id = f.id
    )
    SELECT s.*, fused.score
    FROM fused JOIN songs s ON s.id = fused.id
    ORDER BY fused.score DESC LIMIT $3;


Bug #1 — FTS parser: `to_tsquery('english', $2)`
------------------------------------------------
`to_tsquery` requires a formal boolean expression — tokens separated by the
operators `&`, `|`, `!`, `<->` (or using parenthesis / prefix `:*`). When the
user types plain English like "C major female vocal", the raw string is sent
directly to `to_tsquery`, which raises a syntax error on the space between
"C" and "major". Postgres either raises or returns nothing depending on how
the client handles errors; in either case the FTS CTE is empty.

User impact: keyword-specific queries ("C major", "128 BPM", "female vocal")
return results ranked purely by vector similarity, which is a worse signal
for exact lexical/symbolic tokens like "C" or "128" — those tokens rarely
dominate a dense embedding. So the user sees results where the keyword is
absent. Vibe queries ("sad rainy piano") appear to work only because they
don't trip the parser's syntax rules as reliably AND because the vector side
actually does well at mood-like text.

Fix: use `websearch_to_tsquery('english', $2)`. It accepts Google-style query
syntax ("foo bar", "foo OR bar", "-baz") and never raises on user input.
`plainto_tsquery` is an alternative but doesn't support quoted phrases.


Bug #2 — RRF fusion: `COALESCE(v.rank, 100)` / `COALESCE(f.rank, 100)`
----------------------------------------------------------------------
RRF's discriminating power comes from the gap between "doc present on this
side" and "doc absent from this side". The original query defaults a missing
rank to 100 — the same position as the worst doc that IS present. So a doc
that didn't match FTS at all contributes `1/(60 + 100) ≈ 0.00625` to its
fused score, which is nearly indistinguishable from `1/(60 + 90) ≈ 0.00667`
for a doc at rank 90 on the FTS side. The "miss" penalty is effectively zero.

User impact: the fusion collapses toward "whichever side has the doc
anywhere in its top 100". Since the vector side always returns exactly 100
results (because the original CTE has no distance threshold), EVERY doc in
the database gets full vector-side credit. FTS signal gets washed out.
Precision drops — results that merely look vaguely like the query via
embedding float above docs that lexically match.

Fix: contribute 0 from a side when the doc isn't present on that side,
i.e. `CASE WHEN v.rank IS NOT NULL THEN 1.0/(k + v.rank) ELSE 0 END`.
This is the textbook RRF formulation. Note that we also don't need
COALESCE of v.id / f.id because the FULL OUTER JOIN gives us the id from
whichever side matched — but we keep the COALESCE for correctness under
NULL-safe joins.


Fix applied below.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.embeddings import embed


@dataclass(frozen=True)
class SearchHit:
    """One retrieved song. The fields here are exactly what the re-ranker needs."""

    song_id: uuid.UUID
    generation_id: uuid.UUID
    title: str | None
    conversion_path: str
    hybrid_score: float
    created_at: datetime
    clicks: int
    impressions: int
    # Keep the raw vector + FTS ranks around for debugging; they're useful when
    # explaining why a result won.
    vector_rank: int | None
    fts_rank: int | None


# The corrected hybrid query. See bug analysis above.
#
# A few additional choices worth naming:
#
#   - We order the vector CTE explicitly and apply LIMIT there. The original
#     was ambiguous (no ORDER BY on the outer LIMIT).
#   - k = 60 is the RRF constant recommended in the original Cormack et al.
#     paper. Larger k damps the head of the distribution; 60 is the standard.
#   - We fetch a CANDIDATE_POOL larger than the user's `limit` because the
#     second-stage re-ranker (ranking.py) will reorder, and the diversifier
#     (ranking.py) needs enough headroom to enforce its lineage constraint.
_HYBRID_SQL = text(
    """
    WITH vector_ranked AS (
        SELECT id,
               ROW_NUMBER() OVER (ORDER BY embedding <=> CAST(:qvec AS vector)) AS rank
        FROM songs
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> CAST(:qvec AS vector)
        LIMIT :pool
    ),
    fts_query AS (
        SELECT websearch_to_tsquery('english', :qtext) AS q
    ),
    fts_ranked AS (
        SELECT s.id,
               ROW_NUMBER() OVER (ORDER BY ts_rank_cd(s.search_vector, fts_query.q) DESC) AS rank
        FROM songs s, fts_query
        WHERE s.search_vector @@ fts_query.q
        ORDER BY ts_rank_cd(s.search_vector, fts_query.q) DESC
        LIMIT :pool
    ),
    fused AS (
        SELECT COALESCE(v.id, f.id) AS id,
               (CASE WHEN v.rank IS NOT NULL THEN 1.0 / (60 + v.rank) ELSE 0 END) +
               (CASE WHEN f.rank IS NOT NULL THEN 1.0 / (60 + f.rank) ELSE 0 END) AS score,
               v.rank AS vrank,
               f.rank AS frank
        FROM vector_ranked v
        FULL OUTER JOIN fts_ranked f ON v.id = f.id
    )
    SELECT s.id,
           s.generation_id,
           s.title,
           s.conversion_path,
           s.created_at,
           s.clicks,
           s.impressions,
           fused.score   AS hybrid_score,
           fused.vrank   AS vector_rank,
           fused.frank   AS fts_rank
    FROM fused
    JOIN songs s ON s.id = fused.id
    ORDER BY fused.score DESC
    LIMIT :limit
    """
)


async def hybrid_search(
    session: AsyncSession,
    query: str,
    *,
    limit: int = 50,
    candidate_pool: int = 100,
) -> list[SearchHit]:
    """Run the corrected hybrid search.

    Returns up to `limit` SearchHits, ordered by descending hybrid score.
    The caller (ranking.py) is expected to re-rank and diversify.
    """
    if not query or not query.strip():
        return []

    qvec = embed(query)
    # pgvector accepts a Python list directly when the column is typed as
    # Vector(n). When going through raw SQL we cast it using `::vector`. The
    # asyncpg binding will serialize the list as a text representation of the
    # vector literal.
    qvec_str = "[" + ",".join(f"{x:.6f}" for x in qvec) + "]"

    result = await session.execute(
        _HYBRID_SQL,
        {
            "qvec": qvec_str,
            "qtext": query,
            "pool": candidate_pool,
            "limit": limit,
        },
    )
    rows = result.mappings().all()

    return [
        SearchHit(
            song_id=r["id"],
            generation_id=r["generation_id"],
            title=r["title"],
            conversion_path=r["conversion_path"],
            hybrid_score=float(r["hybrid_score"]),
            created_at=r["created_at"],
            clicks=int(r["clicks"] or 0),
            impressions=int(r["impressions"] or 0),
            vector_rank=int(r["vector_rank"]) if r["vector_rank"] is not None else None,
            fts_rank=int(r["fts_rank"]) if r["fts_rank"] is not None else None,
        )
        for r in rows
    ]
