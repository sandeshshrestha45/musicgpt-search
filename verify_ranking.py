"""Part 3 verification: prints the scoring table required by the brief.

Runs WITHOUT Postgres — pure Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from ranking import (
    calculate_final_score,
    engagement_multiplier,
    recency_boost,
    wilson_lower_bound,
    _age_days,
)


@dataclass
class FakeSong:
    created_at: datetime
    clicks: int
    impressions: int
    song_id: str = "test"
    generation_id: str = "test"


def run() -> None:
    now = datetime(2026, 4, 21, tzinfo=timezone.utc)

    cases = [
        ("A", 3, 40, 60, 0.72),
        ("B", 730, 1000, 5000, 0.80),
        ("C", 1, 1, 1, 0.75),
        ("D", 180, 0, 0, 0.68),
    ]

    print()
    print(
        f"{'Song':<5} {'Age':<6} {'Clicks':<7} {'Impr':<6} "
        f"{'Hybrid':<7} {'wilsonLB':<10} {'recency':<8} {'engMult':<8} {'FINAL':<7}"
    )
    print("-" * 78)

    scored = []
    for name, age_days, clicks, impressions, hybrid in cases:
        created = now - timedelta(days=age_days)
        song = FakeSong(created_at=created, clicks=clicks, impressions=impressions)
        wlb = wilson_lower_bound(clicks, impressions)
        rb = recency_boost(age_days)
        em = engagement_multiplier(clicks, impressions)
        final = calculate_final_score(song, hybrid, now=now)
        scored.append((name, final))
        print(
            f"{name:<5} {age_days:<6} {clicks:<7} {impressions:<6} "
            f"{hybrid:<7.3f} {wlb:<10.4f} {rb:<8.4f} {em:<8.4f} {final:<7.4f}"
        )

    print()
    scored.sort(key=lambda x: x[1], reverse=True)
    print("Ranking (best to worst):", " > ".join(s[0] for s in scored))

    a_final = [f for n, f in scored if n == "A"][0]
    b_final = [f for n, f in scored if n == "B"][0]
    c_final = [f for n, f in scored if n == "C"][0]

    assert a_final > b_final, "Expected A > B (new+confident beats old+big counts)"
    assert c_final < a_final, "Expected C < A (1/1 CTR should not beat 40/60 CTR)"
    print()
    print("Assertions PASSED: A beats B, and C does not beat A.")


if __name__ == "__main__":
    run()
