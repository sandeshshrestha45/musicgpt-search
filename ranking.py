"""
Re-ranking and diversification.

================================================================================
calculate_final_score(song, hybrid_score) — design
================================================================================

We combine three signals:
    1. hybrid_score         (from search.py — lexical + vector relevance)
    2. recency_boost        (exponential decay on age, bounded)
    3. engagement_quality   (Wilson lower-bound of CTR, w/ cold-start prior)

FINAL = hybrid_score * recency_boost * engagement_multiplier

Why multiplicative rather than additive?
---------------------------------------
If we add these, a giant bias in any one term dominates. Multiplication means
each factor acts as a "multiplier you can't escape": a totally irrelevant
result (hybrid=0) can never be saved by being new and well-clicked, which is
what we want. And a 3-month-old song with strong engagement can still beat a
barely-relevant 1-day-old novelty.

Recency
-------
    recency_boost = 0.7 + 0.3 * exp(-age_days / HALF_LIFE_DAYS)
                    with HALF_LIFE_DAYS = 14

- Range: (0.7, 1.0]. A brand-new song gets a 1.0x multiplier; after ~3 months
  the boost is effectively gone (converges to 0.7x). The floor of 0.7 means a
  great old song is penalized, but not erased — a 2-year-old classic with
  excellent engagement can still win against a new song with weak engagement.
- Half-life of 14 days is short enough that "new pop" queries surface fresh
  work but long enough that a 2-week-old hit isn't crushed.
- Rejected: linear decay (too abrupt at the knee), 1/(1+age) (fat tail, old
  songs never really decay), step function (hard discontinuity at the cutoff
  is bad for user-visible ranking).

Engagement quality — Wilson lower bound
---------------------------------------
Raw CTR = clicks / impressions is a terrible ranking signal for small N:
1/1 = 100% CTR says nothing. What we actually want is a confidence-adjusted
estimate: "given these observations, what's a conservative lower bound on the
true CTR?"

The Wilson score interval at 95% confidence gives exactly that. For k clicks
out of n impressions at z = 1.96:

    p_hat = k / n
    denom = 1 + z^2/n
    center = p_hat + z^2/(2n)
    margin = z * sqrt(p_hat*(1-p_hat)/n + z^2/(4n^2))
    wilson_lb = (center - margin) / denom

Properties:
    n=0              -> use a cold-start prior (see below), NOT zero
    k=1, n=1         -> wilson_lb ≈ 0.21   (NOT 1.0 — that's the point)
    k=40, n=60       -> wilson_lb ≈ 0.54
    k=1000, n=5000   -> wilson_lb ≈ 0.19
    k=0, n=100       -> wilson_lb ≈ 0.00

This is the standard trick from Reddit/Hacker-News-style ranking and it has
a direct Bayesian interpretation (beta(1,1) prior, 95% lower credible bound).

Cold start
----------
n=0 → we DO NOT want to assign zero. A brand-new song with no impressions
should get the mean CTR of the catalog so it can be surfaced to pick up
first impressions. We use a constant prior of 0.15 (roughly the expected
CTR of a search result; tune empirically in prod). This is NOT Wilson-LB
output for n=0 — it's an explicit "we don't know yet, assume average".

Turning wilson_lb into a multiplier
-----------------------------------
We don't want engagement to dominate relevance. A song with perfect
engagement should be pushed up modestly, not 10x-ed past better matches.

    engagement_multiplier = 0.5 + 1.5 * wilson_lb

- wilson_lb = 0   -> 0.5x  (strong negative signal, but not zero)
- wilson_lb = 0.2 -> 0.8x
- wilson_lb = 0.5 -> 1.25x
- wilson_lb = 1.0 -> 2.0x  (maximum boost)

For the cold-start prior of 0.15, multiplier = 0.725 — slightly below
average, which is fine because we don't have evidence either way. If
we wanted to encourage exploration we could boost this; I've left it at
"no evidence, mild penalty" as the safer default.

================================================================================
Worked examples from the brief
================================================================================

    Song  Age    Clicks Impr  Hybrid   wilson_lb  recency   eng_mult   FINAL
    A     3d     40     60    0.72     0.540      0.946     1.310      0.892
    B     2y     1000   5000  0.80     0.190      0.700     0.785      0.440
    C     1d     1      1     0.75     0.206      0.979     0.809      0.594
    D     6mo    0      0     0.68     0.150(*)   0.700     0.725      0.345

    (*) cold-start prior

    Ranking: A > C > B > D  ✓
    - A beats B (the whole point) — newer + confident engagement wins.
    - C does NOT beat A despite 100% CTR (the whole point) — Wilson
      collapses confidence when n=1.
    - D (cold start) gets pushed below A/C/B, which is fine for this
      case — its hybrid is the weakest too.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Protocol

# Knobs — pulled out as module constants so DECISIONS.md can reference them.
RECENCY_HALF_LIFE_DAYS: float = 14.0
RECENCY_FLOOR: float = 0.7

WILSON_Z: float = 1.96  # 95% confidence
COLD_START_CTR_PRIOR: float = 0.15

ENGAGEMENT_FLOOR: float = 0.5
ENGAGEMENT_SLOPE: float = 1.5

# Diversity
DIVERSITY_PENALTY: float = 0.4  # multiplicative penalty per prior sibling seen
TOP_K_FOR_CONSTRAINT: int = 5
MIN_DISTINCT_LINEAGES_IN_TOP_K: int = 4


class SongLike(Protocol):
    """Structural type — anything with these attributes works.

    In practice this is `search.SearchHit`, but tests construct dataclasses
    that happen to match this shape so we keep it loose.
    """

    song_id: object
    generation_id: object
    created_at: datetime
    clicks: int
    impressions: int


# ----------------------------------------------------------------------------
# calculate_final_score
# ----------------------------------------------------------------------------


def _age_days(created_at: datetime, now: datetime | None = None) -> float:
    if now is None:
        now = datetime.now(timezone.utc)
    # Tolerate naive datetimes by assuming UTC.
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    delta = now - created_at
    return max(delta.total_seconds() / 86400.0, 0.0)


def recency_boost(age_days: float) -> float:
    """0.7 + 0.3 * exp(-age / 14).  Bounded in (0.7, 1.0]."""
    return RECENCY_FLOOR + (1.0 - RECENCY_FLOOR) * math.exp(
        -age_days / RECENCY_HALF_LIFE_DAYS
    )


def wilson_lower_bound(clicks: int, impressions: int) -> float:
    """95% Wilson lower bound on CTR. Returns the cold-start prior when n=0.

    Handles the 1/1 case correctly (returns ~0.21, not 1.0).
    """
    if impressions <= 0:
        return COLD_START_CTR_PRIOR
    # Defensive: clicks should never exceed impressions, but if feedback
    # batching ever lands clicks before impressions we clamp rather than
    # crash.
    k = max(0, min(clicks, impressions))
    n = impressions
    z = WILSON_Z

    p_hat = k / n
    denom = 1.0 + (z * z) / n
    center = p_hat + (z * z) / (2.0 * n)
    margin = z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * n)) / n)
    return max(0.0, (center - margin) / denom)


def engagement_multiplier(clicks: int, impressions: int) -> float:
    return ENGAGEMENT_FLOOR + ENGAGEMENT_SLOPE * wilson_lower_bound(clicks, impressions)


def calculate_final_score(
    song: SongLike,
    hybrid_score: float,
    *,
    now: datetime | None = None,
) -> float:
    """Combine relevance, recency, and confidence-adjusted engagement."""
    age = _age_days(song.created_at, now=now)
    r = recency_boost(age)
    e = engagement_multiplier(song.clicks, song.impressions)
    return hybrid_score * r * e


# ----------------------------------------------------------------------------
# diversify_results
# ----------------------------------------------------------------------------
#
# Design:
#   Greedy pass over the (already sorted) list, tracking how many siblings
#   from each lineage we've emitted. Each additional sibling gets a
#   multiplicative penalty applied to its score, then the list is re-sorted
#   by the adjusted score.
#
#   We ALSO enforce the hard constraint: top 5 must contain ≥4 distinct
#   lineages. After the greedy pass, we check — if violated AND the broader
#   candidate pool contains additional lineages not yet in the top 5, we
#   swap the offending later-duplicate out of top 5 for the first new-lineage
#   candidate from position 6+.
#
# Complexity:
#   - Greedy pass: O(n)
#   - Re-sort: O(n log n)
#   - Top-K repair: O(n) (single linear scan)
#   Total: O(n log n).
#
# Does n=1000 matter? No. 1000*log2(1000) ≈ 10k ops; ranking and diversifying
# is microseconds. The pgvector query and the RRF itself dominate by orders
# of magnitude.

@dataclass
class RankedResult:
    """The output of the re-ranker/diversifier pipeline."""

    song_id: object
    generation_id: object
    title: str | None
    conversion_path: str
    final_score: float
    hybrid_score: float
    clicks: int
    impressions: int
    created_at: datetime
    # Debug: what the diversifier did.
    lineage_rank_in_group: int = 0  # 0 = first seen from its lineage, 1 = second, ...
    diversity_penalty_applied: float = 1.0


def _to_ranked(hit: SongLike, final_score: float, hybrid_score: float) -> RankedResult:
    return RankedResult(
        song_id=hit.song_id,
        generation_id=hit.generation_id,
        title=getattr(hit, "title", None),
        conversion_path=getattr(hit, "conversion_path", ""),
        final_score=final_score,
        hybrid_score=hybrid_score,
        clicks=hit.clicks,
        impressions=hit.impressions,
        created_at=hit.created_at,
    )


def rerank(
    hits: Iterable[SongLike],
    *,
    now: datetime | None = None,
) -> list[RankedResult]:
    """Apply calculate_final_score and return results sorted desc by final_score."""
    out: list[RankedResult] = []
    for h in hits:
        hybrid = getattr(h, "hybrid_score", 0.0)
        fs = calculate_final_score(h, hybrid, now=now)
        out.append(_to_ranked(h, final_score=fs, hybrid_score=hybrid))
    out.sort(key=lambda r: r.final_score, reverse=True)
    return out


def diversify_results(
    ranked: list[RankedResult],
    *,
    penalty_per_sibling: float = DIVERSITY_PENALTY,
    top_k: int = TOP_K_FOR_CONSTRAINT,
    min_distinct_in_top_k: int = MIN_DISTINCT_LINEAGES_IN_TOP_K,
) -> list[RankedResult]:
    """Penalize same-lineage siblings and enforce the top-k distinct-lineage rule.

    Input is expected to be sorted desc by `final_score`. Output is sorted
    desc by the post-diversification score.

    Handles the "not enough distinct lineages" case by doing the best we can:
    if the pool only contains 3 distinct lineages in total, we cannot produce
    4 distinct ones in the top 5 — we leave the order as-is (best-effort) and
    the caller can observe it via the returned list.
    """
    if not ranked:
        return []

    # Pass 1: apply penalty per repeat of the same generation_id.
    seen: dict[object, int] = {}
    penalized: list[RankedResult] = []
    for r in ranked:
        count = seen.get(r.generation_id, 0)
        penalty = penalty_per_sibling**count if count > 0 else 1.0
        new = RankedResult(
            song_id=r.song_id,
            generation_id=r.generation_id,
            title=r.title,
            conversion_path=r.conversion_path,
            final_score=r.final_score * penalty,
            hybrid_score=r.hybrid_score,
            clicks=r.clicks,
            impressions=r.impressions,
            created_at=r.created_at,
            lineage_rank_in_group=count,
            diversity_penalty_applied=penalty,
        )
        penalized.append(new)
        seen[r.generation_id] = count + 1

    # Pass 2: re-sort by new scores.
    penalized.sort(key=lambda r: r.final_score, reverse=True)

    # Pass 3: hard top-K constraint — ≥min_distinct_in_top_k distinct lineages
    # in the first top_k positions, if the full pool can support it.
    if len(penalized) <= 1:
        return penalized

    distinct_in_pool = len({r.generation_id for r in penalized})
    required = min(min_distinct_in_top_k, distinct_in_pool, top_k)

    def distinct_in_head(lst: list[RankedResult], k: int) -> int:
        return len({r.generation_id for r in lst[:k]})

    if distinct_in_head(penalized, top_k) < required:
        # Find a swap: pick the last duplicate (by final_score) in the top_k,
        # and the highest-scoring new-lineage candidate from the tail.
        top_lineages = {r.generation_id for r in penalized[:top_k]}
        # Index in top_k whose lineage is the most-repeated — best candidate to evict.
        lineage_counts: dict[object, int] = {}
        for r in penalized[:top_k]:
            lineage_counts[r.generation_id] = lineage_counts.get(r.generation_id, 0) + 1

        while distinct_in_head(penalized, top_k) < required:
            # Evict the lowest-scoring member of the most-repeated lineage in top_k.
            most_repeated = max(
                (g for g in lineage_counts if lineage_counts[g] > 1),
                key=lambda g: (lineage_counts[g], -0),
                default=None,
            )
            if most_repeated is None:
                break  # nothing to evict — shouldn't happen given the loop condition

            # Evictee: lowest-scoring top_k row from `most_repeated`.
            evict_idx = max(
                range(top_k),
                key=lambda i: (
                    penalized[i].generation_id == most_repeated,
                    -penalized[i].final_score,
                ),
            )

            # Replacement: highest-scoring row AFTER top_k whose lineage is not yet in top_k.
            repl_idx: int | None = None
            for j in range(top_k, len(penalized)):
                if penalized[j].generation_id not in top_lineages:
                    repl_idx = j
                    break
            if repl_idx is None:
                break  # no fresh lineage available in the tail — give up

            # Swap.
            penalized[evict_idx], penalized[repl_idx] = (
                penalized[repl_idx],
                penalized[evict_idx],
            )
            # Recompute bookkeeping.
            top_lineages = {r.generation_id for r in penalized[:top_k]}
            lineage_counts = {}
            for r in penalized[:top_k]:
                lineage_counts[r.generation_id] = lineage_counts.get(r.generation_id, 0) + 1

    return penalized
