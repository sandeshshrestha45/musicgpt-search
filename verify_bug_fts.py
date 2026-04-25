"""
Demonstrate Part 2 Bug #1 without touching Postgres.

We can't call Postgres here (no DB), but we can document the behavior by
calling pg's parser via a local simulation. The simplest demonstration:
`to_tsquery` requires operators between tokens. When the application passes
the raw user string "C major female vocal" to `to_tsquery`, Postgres raises
a syntax error.

The authoritative proof is in seed.py's verification output when running
against Postgres, but this stub explains the failure mode in words.
"""

from __future__ import annotations

import re

BUG_QUERIES = ["C major", "128 BPM", "female vocal", "C major female vocal"]


def emulate_to_tsquery(q: str) -> str:
    """Rough emulation of what `to_tsquery('english', q)` does with raw input.

    Real Postgres behavior:
        SELECT to_tsquery('english', 'C major female vocal');
        ERROR:  syntax error in tsquery: "C major female vocal"

    Emulation: treat any whitespace between tokens as a syntax error.
    """
    # to_tsquery accepts tokens separated by &, |, !, <->, with optional parens.
    # Any bare whitespace between word characters is a syntax error.
    if re.search(r"[A-Za-z0-9]\s+[A-Za-z0-9]", q):
        return "ERROR: syntax error in tsquery"
    return f"ok: {q}"


def main() -> None:
    print("Simulating to_tsquery('english', ...) for each broken query:")
    print()
    for q in BUG_QUERIES:
        result = emulate_to_tsquery(q)
        print(f"  to_tsquery({q!r}) -> {result}")
    print()
    print(
        "In Postgres this ERROR either short-circuits the CTE (empty FTS result set)\n"
        "or propagates to the client depending on client settings. Either way,\n"
        "keyword queries never get FTS signal, so they fall back to vector-only —\n"
        "which misses exact tokens like 'C', '128', 'BPM'."
    )
    print()
    print("Fix: use websearch_to_tsquery(), which accepts Google-style input and")
    print("never raises on user text. See search.py.")
    print()
    print("Emulating websearch_to_tsquery behavior for the same queries:")
    for q in BUG_QUERIES:
        # websearch_to_tsquery splits on whitespace and ANDs tokens together.
        toks = [t for t in re.split(r"\s+", q.strip()) if t]
        print(f"  websearch_to_tsquery({q!r}) -> {' & '.join(toks)}")


if __name__ == "__main__":
    main()
