# DECISIONS.md

For each part of the assessment: what I decided, what I rejected, and the known
limitations of my approach. Written to be read linearly — if you read just this
file you should understand the system.

---

## Part 1 — Schema Design

### Decision

Two tables: `generations` (the creative act) and `songs` (the playable
variations). One generation has 1–2 song children. Search happens against
`songs` because that's what users actually play; lineage-based diversity
(Part 5) becomes a trivial group-by on `songs.generation_id`.

First-class columns on `songs`:
`title`, `acoustic_prompt_descriptive`, `prompt`, `sounds`, `clicks`,
`impressions`, `embedding`, `search_vector`, `created_at`, `generation_id`,
`variant_index`, `conversion_path`.

First-class columns on `generations`:
`title`, `prompt`, `bpm`, `key`, `primary_genre`, `primary_mood`,
`vocal_gender`, `created_at`.

JSONB on `generations`: `all_tags` (flat array), `search_metadata` (raw
unwrapped blob — lossless, keeps us safe if a future feature needs a field
we didn't promote).

**TSVECTOR weights** (on `songs` as a GENERATED STORED column):

```
A (1.0)  title
B (0.4)  acoustic_prompt_descriptive, prompt
C (0.2)  sounds (variation-specific description)
```

Rationale: a title match is the strongest user-intent signal; the descriptive
prompt is the richest long-form field; `sounds_N` is variation-specific and
should be reachable but weighted less than the prompt that generated it.

**Indexes**:
- `songs.generation_id` (btree) — hot path for diversity + sibling joins.
- `songs.created_at` (btree) — recency-weighted queries.
- `songs.search_vector` (GIN) — FTS.
- `songs.embedding` (HNSW, `vector_cosine_ops`, m=16, ef_construction=64) — ANN.
- `generations.primary_genre` (btree) — for optional genre filters.

### What I rejected

**One row per generation (storing both conversion paths on one row).** Forces
search to pick a variation at result time and makes the diversifier awkward.
Also obscures per-variation CTR, which diverges between two variations of the
same generation in real data.

**Two rows, no parent table.** Loses the lineage linkage that Part 5
explicitly needs.

**Promoting `all_tags` into a separate `tags` table with a many-to-many
join.** Overkill at this data volume and buys nothing over the JSONB + FTS
approach. Only worth it if we needed faceted tag filtering with cardinality,
which isn't asked for.

**Storing the tsvector via a trigger instead of GENERATED.** Generated is
simpler to reason about, atomic with the row, and doesn't have the "did the
trigger fire?" question on bulk loads.

**Indexing bpm / primary_genre / primary_mood on songs.** At 48 rows or even
48M, the planner handles these via bitmap filters after the GIN/HNSW scan.
Adding speculative indexes costs write amplification on every feedback-
driven UPDATE and autovacuum pressure.

### DynamoDB ingest

I wrote a dedicated `app/dynamo.py` that recursively unwraps `{S}`, `{N}`,
`{L}`, `{M}`, `{NULL}`, and a few others (`BOOL`, `SS`, `NS`) for robustness.
`{N}` values are DynamoDB strings — I coerce to int if integral, float
otherwise. `{NULL: true}` becomes Python `None`. An already-unwrapped dict
passes through unchanged (idempotent), which matters if we re-ingest partially
cleaned data. I don't assume the data is clean: missing keys, empty lists
(`vocal_gender` is `[]` for instrumentals), and `NULL` wrappers
(`sfx_category` on every record) all get handled explicitly.

### Missing `acoustic_prompt_descriptive`

The brief asks for an explicit decision. My rule, in `app/embeddings.py`:

```
embedding_text = acoustic_prompt_descriptive
              or sounds        # variation-specific blob
              or prompt        # user-entered prompt
              or title         # nearly always present
              or "__empty_document__"
```

I record which source was used in `songs.embedding_source`. I do NOT skip
rows with a missing field — that would silently hide real songs from vector
search, which is a worse failure mode than a weaker embedding. Songs whose
embedding came from a weaker source can be re-embedded later when the real
model fills them in.

(In the provided dataset, `acoustic_prompt_descriptive` is present on 48/48
records. The schema still handles the stated case.)

### Known limitations

- **Denormalized title/prompt on `songs`.** Required for the GENERATED
  tsvector column. If the parent generation's title is ever edited, the
  child rows need to be updated. We don't have an update path for this
  today; in production I'd add a trigger or application-side update
  listener.
- **GENERATED column can't reach `all_tags` on the parent.** Tags don't
  enter the tsvector directly. For this dataset the tags largely overlap
  with text already in the descriptive prompt, but a stricter solution
  would denormalize tags onto `songs` as well.
- **Hash-based pseudo-embedding.** `app/embeddings.py` is a deterministic
  bag-of-features hash, not a real sentence encoder. I chose this so the
  system runs without GPU / network / weight downloads. Swap `embed()` for
  `sentence-transformers` (same 384 dim) or an API call — no other code
  changes.

---

## Part 2 — The Broken Query

### Bug #1 — FTS parser

`to_tsquery('english', $2)` requires a formal boolean expression. User text
like `C major female vocal` contains spaces without `&`/`|` operators and
raises `ERROR: syntax error in tsquery`. The FTS CTE returns nothing (or the
whole query errors, depending on client). Keyword queries — exactly the ones
users complain about — never get FTS signal and fall back to vector-only,
which is bad at tokens like `C`, `128`, `BPM` because they don't dominate a
dense embedding. Vibe queries "work" only because their dense representation
happens to cluster well.

**Fix**: `websearch_to_tsquery('english', $2)`. Accepts Google-style input
(`"exact phrase"`, `OR`, `-negation`), never raises on user text. I rejected
`plainto_tsquery` because it doesn't support quoted phrases, which users
sometimes use for exact-token matching.

### Bug #2 — RRF fusion default rank

`COALESCE(v.rank, 100) / COALESCE(f.rank, 100)` assigns a missing-from-
this-side doc the same rank as the worst doc that IS on that side. A doc
that didn't match FTS contributes `1/(60+100) ≈ 0.00625` — nearly identical
to `1/(60+90) ≈ 0.00667` for a rank-90 FTS match. The "missing" signal is
obliterated. Combined with the vector CTE always returning 100 arbitrary
nearest-neighbors (no distance threshold), every doc in the DB gets full
vector-side credit. Precision collapses: docs that merely cluster near the
query in embedding space float above docs that lexically match.

**Fix**: contribute 0 from a side the doc isn't on.

```sql
(CASE WHEN v.rank IS NOT NULL THEN 1.0 / (60 + v.rank) ELSE 0 END) +
(CASE WHEN f.rank IS NOT NULL THEN 1.0 / (60 + f.rank) ELSE 0 END)
```

This is the canonical RRF formulation (Cormack et al.); k=60 is the paper's
standard.

### User impact

Before fix: "C major" returns random-feeling pop songs that have "C" or
"major" vaguely in their sonic description but not as literal tokens. "new
pop" drowns in 2-year-old popular songs because the vector side carries
them and the FTS side is silent. Duplicate variations of the same
generation often appear together because nothing differentiates them.

After fix: keyword queries get FTS signal, so `Kathmandu Echoes` (C major +
female vocal, vector rank 44) surfaces above a purely vibe-adjacent result.
The RRF fix means a top-2 FTS match with no vector presence can still beat
a rank-50 doc that's top-2 on both sides.

### Known limitations

- k=60 is hardcoded. In production I'd expose this as a tunable and
  evaluate on a held-out labeled set.
- We still ORDER BY pure hybrid score in SQL; the re-ranker in `ranking.py`
  does the recency + engagement work downstream. We could push a
  recency term into SQL but keeping relevance in SQL and all other
  signals in Python is easier to reason about.
- The vector CTE has no distance threshold. For small catalogs this is
  fine; at 10M+ songs we'd want a `WHERE embedding <=> $1 < 0.5`
  guard to cap pool size.

---

## Part 3 — Re-ranking

### Decision

```
FINAL = hybrid_score * recency_boost * engagement_multiplier

recency_boost         = 0.7 + 0.3 * exp(-age_days / 14)            # in (0.7, 1.0]
wilson_lb             = WilsonLowerBound95(clicks, impressions)    # cold-start 0.15 when n=0
engagement_multiplier = 0.5 + 1.5 * wilson_lb                      # in [0.5, 2.0]
```

### Why multiplicative

Adding signals means one giant value dominates. Multiplication means a
totally irrelevant doc (hybrid ≈ 0) cannot be saved by being new and
well-clicked — which is what we want. And a 3-month-old song with strong
engagement can still beat a 1-day-old novelty because recency only contributes
a ~1.43× band while Wilson LB can contribute up to 4× (0.5→2.0) of spread.

### Why Wilson LB

Raw CTR is worthless at small N: 1/1 = 100% is not evidence of a great song.
Wilson LB gives a confidence-adjusted lower bound on the true CTR:

```
k=1, n=1     → 0.21   (not 1.0 — that's the whole point)
k=40, n=60   → 0.54
k=1000/5000  → 0.19
k=0, n=100   → 0.00
```

Direct Bayesian interpretation (Beta(1,1) prior, 95% lower credible bound).
Used by Reddit/HN for the same reason. Cheap to compute, no learned params.

### Why exponential decay with a floor at 0.7

- Linear decay hits a hard knee and cliffs old content. Bad UX.
- `1/(1+age)` has a fat tail — old content never really decays.
- Step function creates discontinuities at cutoffs — users hate these.
- Exponential is smooth and mathematically clean. Half-life of 14 days
  (the decay constant I chose) means a 2-week-old song still has ~2× the
  freshness premium of a 2-month-old song, which matches my intuition for
  a music product where "new" means "released this week or so".
- Floor of 0.7 means the recency signal is a **modifier**, not a gate.
  A perfectly matching 2-year-old classic isn't crushed — just slightly
  penalized.

### Cold start

`n = 0 → wilson_lb = 0.15` (the assumed mean CTR of the catalog). Multiplier
becomes 0.725× — mild penalty, not a kill. A brand-new song with zero data
can still rank if its hybrid relevance is strong. First impressions will then
update its Wilson LB upward or downward as data arrives.

I considered encouraging more exploration by setting the prior to the
catalog mean (≈0.15) AND adding an explicit explore bonus scaled by
`1/sqrt(1 + impressions)`. Rejected for the first version — adds complexity
and the cold-start prior alone is sufficient to give new songs a chance.

### Verified edge cases (from `verify_ranking.py`)

```
Song  Age    Clicks  Impr   Hybrid  wilsonLB   recency  engMult  FINAL
A     3d     40      60     0.720   0.5406     0.9421   1.3108   0.8892
B     730d   1000    5000   0.800   0.1891     0.7000   0.7837   0.4389
C     1d     1       1      0.750   0.2065     0.9793   0.8098   0.5948
D     180d   0       0      0.680   0.1500     0.7000   0.7250   0.3451

Ranking: A > C > B > D ✓
```

A (new, confident engagement) beats B (old, lots of raw clicks) — the stated
goal. C (1/1 CTR) does NOT beat A despite perfect raw CTR — the other
stated goal. D (cold start) is penalized but not zeroed.

### Known limitations

- Constants are hand-tuned. In production I'd learn them from a held-out
  ranking eval with session-level conversion as the label.
- Wilson LB assumes click/impression is Bernoulli. Real CTR has position
  bias (top-ranked items get more clicks independent of quality) and
  context effects. Not addressed here.
- No personalization. Every user sees the same ranking.
- No negative signals (skips, dislikes). Treating "not clicked" as
  equivalent to "not shown" is wrong; `impressions` should arguably be
  weighted by dwell time.
- No seasonality or trending logic. A song gaining engagement this week
  should probably get a boost.

---

## Part 4 — Concurrency

### Decision

**In-process batched aggregator with periodic flush**, implemented in
`feedback.py`.

Each API pod holds a Python dict `{song_id: {clicks, impressions}}`
guarded by an `asyncio.Lock`. Every 5 seconds (or when the buffer grows
past 10,000 distinct keys) a background task drains the dict and issues
**one** `UPDATE ... FROM VALUES` that updates many songs in a single
round-trip.

Postgres sees `≈ distinct_songs_per_interval / 5s` writes per pod instead
of 5,000 rps of individual UPDATEs. On any realistic catalog with a
power-law traffic pattern, this is two orders of magnitude fewer writes.

### What I rejected

- **Per-row application mutex.** Doesn't help — the DB row lock is still
  there, and we've added a Python lock on top.
- **Postgres advisory locks.** Same fundamental bottleneck, different
  lock mechanism.
- **UPSERT / `INSERT ... ON CONFLICT DO UPDATE`.** Still one round-trip
  per event. Doesn't solve the lock contention; the hot rows are still
  serialized.
- **Redis `INCR` + periodic drain to Postgres.** Valid at 100k rps. At
  5k rps the Python aggregator is enough and it avoids adding a Redis
  dependency (another thing to operate, monitor, and fail over).
- **Kafka → stream processor → Postgres.** Appropriate at millions rps.
  Over-engineered for 5k rps; huge ops burden (topic management, consumer
  lag monitoring, DLQs).

### Q1 — Maximum staleness

`FLUSH_INTERVAL_SECONDS` (default 5s) is the theoretical cap. Add flush
duration (~100ms) and replication lag if the re-ranker reads from a
replica — call it **5–10 seconds worst case**.

**Is that acceptable?** Yes for this use case. The re-ranker's recency
signal has a 14-day half-life; 10 seconds of staleness moves the recency
multiplier by roughly `exp(-10s / 14d) ≈ 1 - 8e-6`, which is noise. The
engagement multiplier moves by at most one Wilson-LB step per 10s, which
is also noise in the aggregate. This would NOT be acceptable for billing,
anti-fraud, or anything showing a user-visible counter on the playback
page — those would need synchronous writes.

### Q2 — Mid-flush restart

**Buffered data is lost.** The buffer lives in process memory with no
persistence. At 5000 rps × 5s flush interval that's up to **~25,000
events** lost per pod per SIGKILL.

Why I'm OK with this: these are click/impression counters on a music
search system. Losing a few thousand clicks does not move any song's
aggregate ranking in a way users would notice. The fleet is presumably
many pods, so a single-pod crash drops a tiny fraction of total events.

Mitigations I would add in production but haven't here:
- **SIGTERM handler** that awaits a final synchronous flush before
  exiting. Handles rolling deploys (the common case) cleanly.
- **Write-ahead buffer to Redis or a local append-only log** for
  durability across SIGKILL. Adds complexity; only worth it if product
  decides lost events matter.

### Q3 — Next bottleneck after row-lock is solved

In order of likelihood:

1. **Autovacuum pressure on `songs`.** Every UPDATE creates a dead tuple.
   If vacuum can't keep up, bloat climbs and search latency degrades.
   Fix: narrow the UPDATE target to a dedicated sibling table
   `song_counters(song_id, clicks, impressions, updated_at)` — HOT updates
   on a 3-column table are cheap and don't bloat the big search table
   (which has a tsvector and a 384-dim vector column per row).
2. **WAL write throughput.** High-volume UPDATE traffic dominates WAL
   generation. At some point a single disk saturates. Fix: faster disks
   (NVMe), or move counters out-of-band as above.
3. **Index write amplification.** Currently we index only PK, FK, FTS
   vector, and HNSW vector on `songs`. None of those are touched by a
   `clicks += 1` UPDATE (HOT update path). If someone later adds an index
   on `clicks` directly for "trending now" queries, every UPDATE must
   also write to that index — this becomes problem #1.
4. **Read-after-write inconsistency on replicas.** If the re-ranker reads
   from a replica, replica lag adds to the 5s staleness. Fix: read from
   primary, or accept the extra lag given the recency half-life is days.

I'd address (1) preemptively, before we hit 10× current load, by moving
counters to the sibling table.

### Known limitations

- Coordinator-less: each pod flushes independently. No global ordering
  across pods. Fine — the counters are commutative (addition).
- No idempotency. A retried HTTP request is counted twice. The brief
  doesn't spec idempotency keys, so I didn't add them; in production
  I'd accept a client-provided `event_id` and dedupe via a TTL bloom
  filter or a redis SET.

---

## Part 5 — Diversity

### Decision

Greedy two-pass implementation in `ranking.diversify_results`:

**Pass 1 (penalty):** walk the list in order. For each result, count how
many prior results shared its `generation_id`. Multiply the score by
`0.4 ** count`. So the 1st from a lineage is unpenalized, the 2nd gets
×0.4, the 3rd ×0.16, etc.

**Pass 2 (re-sort):** sort the list by adjusted score.

**Pass 3 (top-K repair):** verify the top 5 contain ≥4 distinct lineages.
If not, evict the lowest-scoring duplicate from the top 5 and swap in
the highest-scoring new-lineage result from positions 6+. Repeat until
the constraint holds or the candidate pool runs out.

### What I rejected

- **Pure greedy pick / MMR-style** (keep a result set, add the next
  highest-scoring item that isn't in a lineage we already have). Works,
  but doesn't give a principled "penalty" — it's a yes/no admission
  rather than a graded push-down.
- **Deduplicating to one-per-lineage upfront.** Throws away information.
  If someone actually wants variation 2 (they do, sometimes — users A/B
  between the two conversions), we shouldn't silently hide it.
- **Diversity MMR with a tunable λ.** Would work but needs embedding-
  level similarity between results to be meaningful; here lineage is the
  natural similarity proxy and is exact.

### Handling "not enough distinct lineages"

If the entire result pool has only, say, 2 distinct lineages, the top-5
constraint (≥4 distinct) is literally impossible to satisfy. Behavior:
best-effort — we apply the penalty and re-sort, skip Pass 3, and return
the list. The caller can detect this via
`len({r.generation_id for r in results}) < 4` and degrade gracefully
(e.g., broaden the query or show fewer results).

### Complexity

- Pass 1: O(n) — single scan, dict lookup amortized O(1).
- Pass 2: O(n log n) — sort.
- Pass 3: O(n) — single scan, bounded number of swaps (at most top_k).

Overall **O(n log n)**.

**Does n=1000 matter?** No. `1000 * log₂(1000) ≈ 10,000` operations; the
diversifier runs in microseconds. The pgvector HNSW scan and RRF fusion
dominate actual search latency by 3–4 orders of magnitude. If n ever
genuinely mattered we'd bound the candidate pool in SQL before getting
to Python.

### Penalty value (0.4)

Tuned by intuition: the 2nd sibling gets a 60% haircut — enough to be
almost always outranked by any other lineage with a comparable score,
but not so harsh that a dominant lineage can't still have both its
variations appear in the top 10 if they're both legitimately relevant.
Worth an A/B test in production.

### Known limitations

- Only handles same-`generation_id` duplication. Near-duplicate
  generations (different generation, same prompt, near-identical
  embedding) slip through. For that we'd need embedding-level dedup
  using MinHash or cosine-threshold clustering on the result set.
- Fixed penalty doesn't adapt to pool composition. If the top 100 has
  12 variations of 3 lineages only, the ideal behavior is probably to
  spread those across 10 slots; the current approach does that via the
  top-K repair but the lower positions (6+) can still see clusters.
- Top-K constraint is only enforced for the top 5. Beyond position 5 we
  trust the penalty to do the right thing, which may not always be
  strong enough.
