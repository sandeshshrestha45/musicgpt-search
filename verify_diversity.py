"""Offline smoke test for the diversifier. No Postgres needed."""

from __future__ import annotations

from datetime import datetime, timezone

from ranking import RankedResult, diversify_results


def _r(gen: str, score: float) -> RankedResult:
    return RankedResult(
        song_id=f"s-{gen}-{score}",
        generation_id=gen,
        title=f"song from lineage {gen}",
        conversion_path="/tmp/x.mp3",
        final_score=score,
        hybrid_score=score,
        clicks=0,
        impressions=0,
        created_at=datetime.now(timezone.utc),
    )


def test_penalty_demotes_siblings() -> None:
    """Two results from same lineage: the second should be pushed down."""
    ranked = [
        _r("A", 0.9),  # top
        _r("A", 0.85),  # same lineage as top — should be penalized
        _r("B", 0.80),
        _r("C", 0.70),
        _r("D", 0.60),
        _r("E", 0.50),
    ]
    out = diversify_results(ranked)
    top5 = [r.generation_id for r in out[:5]]
    print("penalty test top5 lineages:", top5)
    assert len(set(top5)) >= 4, f"expected >=4 distinct lineages in top5, got {top5}"
    print("  PASS")


def test_top_k_repair_swaps_in_new_lineage() -> None:
    """Input has 4 A's at the top with high scores — diversifier must repair."""
    ranked = [
        _r("A", 0.99),
        _r("A", 0.98),
        _r("A", 0.97),
        _r("A", 0.96),
        _r("B", 0.50),  # 5th position, fine
        _r("C", 0.40),  # rescue candidate 1
        _r("D", 0.30),  # rescue candidate 2
        _r("E", 0.20),  # rescue candidate 3
    ]
    out = diversify_results(ranked)
    top5 = [r.generation_id for r in out[:5]]
    distinct = len(set(top5))
    print("repair test top5 lineages:", top5, "distinct:", distinct)
    assert distinct >= 4, f"expected >=4 distinct in top5, got {top5}"
    print("  PASS")


def test_not_enough_lineages_best_effort() -> None:
    """Only 2 distinct lineages in the pool — best-effort, don't crash."""
    ranked = [
        _r("A", 0.9),
        _r("A", 0.85),
        _r("A", 0.80),
        _r("B", 0.75),
        _r("B", 0.70),
    ]
    out = diversify_results(ranked)
    print("not-enough test returns:", [(r.generation_id, round(r.final_score, 3)) for r in out])
    assert len(out) == 5
    print("  PASS")


def test_empty() -> None:
    assert diversify_results([]) == []
    print("empty test  PASS")


if __name__ == "__main__":
    test_penalty_demotes_siblings()
    test_top_k_repair_swaps_in_new_lineage()
    test_not_enough_lineages_best_effort()
    test_empty()
    print()
    print("All diversifier tests PASSED.")
