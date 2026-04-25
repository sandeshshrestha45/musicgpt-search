"""
Offline simulation of the 'new pop' verification (Part 3 + Part 5 integration).

This replicates, in pure Python, what will happen in seed.py once Postgres
is up. We mock the two candidate songs from the brief directly:

    B: 2-year-old pop song, clicks=1000/impressions=5000, hybrid=0.80
       (raw hybrid score higher because both tokens 'new' and 'pop' are weak
       matches — but let's assume it ranks well in FTS/embedding)

    A: 3-day-old pop song, clicks=40/impressions=60, hybrid=0.72
       (slightly lower hybrid than B — this is the point of the exercise:
       relevance alone is not enough)

Expected: after re-rank + diversify, A ranks above B.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from ranking import diversify_results, rerank


@dataclass
class MockHit:
    song_id: str
    generation_id: str
    title: str
    conversion_path: str
    hybrid_score: float
    created_at: datetime
    clicks: int
    impressions: int
    vector_rank: int | None = None
    fts_rank: int | None = None


def run() -> None:
    now = datetime.now(timezone.utc)

    hits = [
        MockHit(
            song_id="B",
            generation_id="gen-B",
            title="Old Pop Hit (2 years old)",
            conversion_path="/b.mp3",
            hybrid_score=0.80,
            created_at=now - timedelta(days=730),
            clicks=1000,
            impressions=5000,
        ),
        MockHit(
            song_id="A",
            generation_id="gen-A",
            title="Fresh New Pop (3 days old)",
            conversion_path="/a.mp3",
            hybrid_score=0.72,
            created_at=now - timedelta(days=3),
            clicks=40,
            impressions=60,
        ),
    ]

    print("Pre-rerank (by hybrid_score only):")
    for h in sorted(hits, key=lambda x: x.hybrid_score, reverse=True):
        print(f"  {h.song_id}: hybrid={h.hybrid_score:.3f}  title={h.title!r}")
    print()

    ranked = rerank(hits, now=now)
    diversified = diversify_results(ranked)

    print("Post-rerank + diversify (FINAL):")
    for r in diversified:
        print(f"  {r.song_id}: final={r.final_score:.4f}  "
              f"hybrid={r.hybrid_score:.3f}  title={r.title!r}")
    print()

    assert diversified[0].song_id == "A", (
        f"Expected A (new) to rank above B (old), got {[r.song_id for r in diversified]}"
    )
    print(" PASS — new pop with good CTR beats old pop with high raw clicks.")


if __name__ == "__main__":
    run()
