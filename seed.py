"""
Seed script: ingest the provided song_metadata.json into Postgres, then run
the two verification queries called out in the assessment deliverables.

Usage:
    docker compose up -d
    # wait for db to be healthy, then:
    alembic upgrade head
    python seed.py

What we synthesize (because the source data doesn't carry this):
    - created_at: a plausible age drawn so we have a mix of "brand new",
      "weeks old", and "years old". This is deterministic per song_id so
      re-runs are stable.
    - clicks / impressions: drawn from an assumed CTR band by age, so older
      songs tend to have accumulated more raw counts. We deliberately plant
      TWO specific songs to make the "new pop with good CTR beats old pop
      with big raw counts" demo work. See SEED_FIXTURES below.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import DATABASE_URL
from app.ingest import record_to_rows
from app.models import Generation, Song

# Fixtures: we pin the age + engagement for a couple of songs so the
# verification queries are reproducible. Everything else gets randomized
# deterministically via the id hash.
#
# We identify fixtures by a substring search on the title (safer than hard
# coding UUIDs, which vary per dataset export).

FIXTURE_RULES = [
    # Title substring -> (age_days, clicks, impressions, note)
    {
        "title_contains": "Snowy Holiday",
        "age_days": 730,  # 2 years
        "clicks": 1000,
        "impressions": 3000,  # ~33% CTR but old
        "note": "Old popular pop song — should NOT win 'new pop'",
    },
]

# We also need a "new pop with good CTR" song for the verification. Ideally
# the dataset contains one with `primary_genre=pop`. We pick the FIRST pop
# generation we see at ingest time that isn't already targeted by another
# fixture, and assign it age=3d, clicks=40, impressions=60.

NEW_POP_FIXTURE = {
    "age_days": 3,
    "clicks": 40,
    "impressions": 60,
    "note": "New pop with high CTR — should WIN 'new pop'",
}


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("seed")


# ----------------------------------------------------------------------------

SONG_METADATA_PATH = Path(__file__).parent / "song_metadata.json"


def _deterministic_rng(key: str) -> random.Random:
    """Stable RNG derived from a string — so reruns produce the same ages."""
    h = hashlib.blake2b(key.encode(), digest_size=16).digest()
    seed = int.from_bytes(h, "little")
    return random.Random(seed)


def _synthesize_age_days(gen_id: uuid.UUID) -> float:
    """Stable age per generation. Mix of fresh/mid/old to exercise recency."""
    rng = _deterministic_rng(str(gen_id))
    # Three buckets with hand-tuned probabilities to produce a realistic mix.
    bucket = rng.choices(
        population=["fresh", "mid", "old"],
        weights=[0.25, 0.45, 0.30],
        k=1,
    )[0]
    if bucket == "fresh":
        return rng.uniform(1, 21)  # 1-21 days
    if bucket == "mid":
        return rng.uniform(21, 180)  # 3 weeks - 6 months
    return rng.uniform(180, 900)  # 6mo - 2.5yr


def _synthesize_engagement(gen_id: uuid.UUID, age_days: float) -> tuple[int, int]:
    """Plausible click/impression counts given an age.

    Older songs have more impressions accumulated; CTR band is random per song.
    """
    rng = _deterministic_rng("engagement:" + str(gen_id))
    # Impressions roughly scale with age (capped).
    impressions = int(rng.uniform(5, 50) * min(age_days, 365))
    ctr = rng.betavariate(2, 10)  # mode around 0.1-ish
    clicks = int(impressions * ctr)
    return clicks, impressions


# ----------------------------------------------------------------------------


async def seed() -> None:
    engine = create_async_engine(DATABASE_URL, echo=False)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    with SONG_METADATA_PATH.open() as f:
        records = json.load(f)

    log.info("loaded %d raw records from %s", len(records), SONG_METADATA_PATH)

    # Convert all records first so we can decide fixtures in Python.
    parsed: list[tuple[Generation, list[Song]]] = []
    for r in records:
        try:
            parsed.append(record_to_rows(r))
        except Exception:
            log.exception("failed to parse record id=%s — skipping", r.get("id"))

    log.info("parsed %d generations", len(parsed))

    # Pick the "new pop" fixture: first pop generation that isn't already
    # pinned by another rule.
    pinned_gen_ids: set[uuid.UUID] = set()

    def _matches_rule(g: Generation, rule: dict) -> bool:
        if rule.get("title_contains") and g.title and rule["title_contains"].lower() in g.title.lower():
            return True
        return False

    # Pre-apply title-based rules.
    rule_assignments: dict[uuid.UUID, dict] = {}
    for g, _ in parsed:
        for rule in FIXTURE_RULES:
            if _matches_rule(g, rule):
                rule_assignments[g.id] = rule
                pinned_gen_ids.add(g.id)
                log.info("pinned %s -> %s", g.title, rule["note"])
                break

    # Pick "new pop" fixture.
    new_pop_id: uuid.UUID | None = None
    for g, _ in parsed:
        if g.id in pinned_gen_ids:
            continue
        if (g.primary_genre or "").lower() == "pop":
            new_pop_id = g.id
            rule_assignments[g.id] = NEW_POP_FIXTURE
            pinned_gen_ids.add(g.id)
            log.info("new-pop fixture -> %s (%s)", g.title, g.id)
            break

    if new_pop_id is None:
        log.warning("no pop song available for new-pop fixture; verification will be weak")

    # Apply synthesized age + engagement, honoring fixtures.
    now = datetime.now(timezone.utc)

    async with session_factory() as session:
        async with session.begin():
            # Optional: wipe any prior seed so this is idempotent.
            await session.execute(text("DELETE FROM songs"))
            await session.execute(text("DELETE FROM generations"))

            for g, songs in parsed:
                if g.id in rule_assignments:
                    rule = rule_assignments[g.id]
                    age_days = float(rule["age_days"])
                    clicks = int(rule["clicks"])
                    impressions = int(rule["impressions"])
                else:
                    age_days = _synthesize_age_days(g.id)
                    clicks, impressions = _synthesize_engagement(g.id, age_days)

                created_at = now - timedelta(days=age_days)

                g.created_at = created_at
                session.add(g)
                # flush so FK to generations resolves for children.
                await session.flush()

                for s in songs:
                    s.created_at = created_at
                    s.clicks = clicks
                    s.impressions = impressions
                    session.add(s)

    # Sanity check count.
    async with session_factory() as session:
        gen_count = (await session.execute(text("SELECT COUNT(*) FROM generations"))).scalar_one()
        song_count = (await session.execute(text("SELECT COUNT(*) FROM songs"))).scalar_one()
        log.info("seeded %d generations, %d songs", gen_count, song_count)

    # Verification.
    await _run_verification(session_factory)
    await engine.dispose()


async def _run_verification(session_factory: async_sessionmaker[AsyncSession]) -> None:
    from ranking import rerank, diversify_results
    from search import hybrid_search

    async with session_factory() as session:
        for query in ["new pop", "C major female vocal"]:
            print()
            print("=" * 78)
            print(f"QUERY: {query!r}")
            print("=" * 78)
            hits = await hybrid_search(session, query, limit=20, candidate_pool=200)
            print(f"hybrid_search returned {len(hits)} hits")
            print()
            print("Top 10 by raw hybrid_score (pre re-rank):")
            for i, h in enumerate(hits[:10], 1):
                age_days = (datetime.now(timezone.utc) - h.created_at).days
                print(
                    f"  {i:2d}. hybrid={h.hybrid_score:.4f} "
                    f"v={h.vector_rank} f={h.fts_rank} "
                    f"age={age_days}d clicks={h.clicks}/{h.impressions} "
                    f"title={h.title!r}"
                )

            ranked = rerank(hits)
            diversified = diversify_results(ranked)

            print()
            print("Top 10 after re-rank + diversify (FINAL):")
            for i, r in enumerate(diversified[:10], 1):
                age_days = (datetime.now(timezone.utc) - r.created_at).days
                print(
                    f"  {i:2d}. final={r.final_score:.4f} hybrid={r.hybrid_score:.4f} "
                    f"age={age_days}d clicks={r.clicks}/{r.impressions} "
                    f"gen={str(r.generation_id)[:8]} "
                    f"penalty={r.diversity_penalty_applied:.2f} "
                    f"title={r.title!r}"
                )


if __name__ == "__main__":
    try:
        asyncio.run(seed())
    except KeyboardInterrupt:
        sys.exit(1)
