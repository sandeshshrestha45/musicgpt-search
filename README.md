# MusicGPT Search Integrity Assessment

Hybrid (vector + full-text) search over a DynamoDB-style export of a
generative-music platform's outputs, with recency + engagement re-ranking
and lineage-based diversification.

See **`DECISIONS.md`** for the narrative justification of every tradeoff —
it's the primary document for grading this assessment.

## Layout

```
app/
  __init__.py
  config.py          database URL, embedding dim
  dynamo.py          unwrap DynamoDB export wrappers (S/N/L/M/NULL/...)
  embeddings.py      deterministic hash pseudo-embedding + fallback chain
  ingest.py          raw record -> (Generation, [Song, ...])
  models.py          SQLAlchemy async models with inline schema rationale

alembic/
  env.py
  versions/0001_initial.py   the migration (extension + tables + GENERATED
                              tsvector column + GIN + HNSW)

docker-compose.yml   Postgres 16 with pgvector preinstalled
alembic.ini
requirements.txt

models.py            root-level re-export (brief asks for models.py)
search.py            corrected hybrid query + written bug analysis
ranking.py           calculate_final_score() + diversify_results()
feedback.py          in-memory batched aggregator + concurrency Q&A
seed.py              ingest dataset, run the two verification queries

song_metadata.json   the provided dataset (48 records)

verify_ranking.py         offline — Part 3 scoring table
verify_diversity.py       offline — diversifier tests
verify_new_pop.py         offline — "new pop" simulation
verify_hybrid_lexical.py  offline — "C major female vocal" simulation
verify_bug_fts.py         offline — demonstrates Part 2 FTS bug

DECISIONS.md         tradeoffs and rejected alternatives per part
```

## Quickstart

```bash
# 1. Bring up Postgres with pgvector
docker compose up -d

# 2. Install Python deps
pip install -r requirements.txt

# 3. Run the migration
alembic upgrade head

# 4. Seed the 48 records and run the two verification queries
python seed.py
```

`seed.py` also runs the two verification queries at the end: `"new pop"`
(showing the 3-day-old pop song rising above the 2-year-old classic) and
`"C major female vocal"` (showing the corrected FTS surfacing lexical
matches that vector-only would miss).

## Offline verification (no Postgres required)

The following scripts exercise every piece of business logic in pure Python
and print their results. They're useful as smoke tests and as evidence
that the formulas and algorithms behave at the edges.

```bash
python verify_ranking.py          # Part 3 scoring table
python verify_diversity.py        # Part 5 diversifier
python verify_new_pop.py          # integration: new pop beats old pop
python verify_hybrid_lexical.py   # hybrid beats vector on keyword queries
python verify_bug_fts.py          # Part 2 FTS bug demonstration
```

## Captured verification output

### Part 3 — scoring behaves correctly at the four required edges

From `python verify_ranking.py`:

```
Song  Age   Clicks  Impr   Hybrid  wilsonLB  recency  engMult  FINAL
------------------------------------------------------------------
A     3     40      60     0.720   0.5406    0.9421   1.3108   0.8892
B     730   1000    5000   0.800   0.1891    0.7000   0.7837   0.4389
C     1     1       1      0.750   0.2065    0.9793   0.8098   0.5948
D     180   0       0      0.680   0.1500    0.7000   0.7250   0.3451

Ranking (best to worst): A > C > B > D
Assertions PASSED: A beats B, and C does not beat A.
```

- **A beats B** — the stated goal. New song with 66% CTR (Wilson LB 0.54)
  beats 2-year-old song with 20% raw CTR (Wilson LB 0.19) despite B having
  a higher raw hybrid score.
- **C does not beat A** — the other stated goal. 1/1 = 100% raw CTR, but
  Wilson LB collapses to 0.21 on n=1, so the engagement multiplier is 0.81,
  not 2.0.
- **D (cold start, n=0)** — gets prior 0.15, engagement multiplier 0.725 —
  mild penalty, not zero, so a relevant new song with no data can still
  surface.

### Part 5 — diversifier behaves at all edges

From `python verify_diversity.py`:

```
penalty test top5 lineages: ['A', 'B', 'C', 'D', 'E']             PASS
repair test top5 lineages:  ['A', 'B', 'C', 'A', 'D']  distinct:4 PASS
not-enough test returns:    2-lineage pool handled best-effort    PASS
empty test                                                         PASS
```

### "new pop" — 3-day-old beats 2-year-old

From `python verify_new_pop.py`:

```
Pre-rerank (by hybrid_score only):
  B: hybrid=0.800  'Old Pop Hit (2 years old)'
  A: hybrid=0.720  'Fresh New Pop (3 days old)'

Post-rerank + diversify (FINAL):
  A: final=0.8892  hybrid=0.720  'Fresh New Pop (3 days old)'
  B: final=0.4389  hybrid=0.800  'Old Pop Hit (2 years old)'

PASS — new pop with good CTR beats old pop with high raw clicks.
```

### "C major female vocal" — lexical catches what vector misses

From `python verify_hybrid_lexical.py` (run against the real 48-record
dataset):

```
QUERY: 'C major female vocal'

Records containing BOTH 'c major' AND 'female' (lexical hits): 12

Their positions under VECTOR-ONLY ranking:
  vector_rank=  1   Midnight Breeze
  vector_rank=  2   Sunlit Melody
  vector_rank=  8   House of Dreams
  vector_rank=  9   Sample Song
  vector_rank= 13   Sample Song
  vector_rank= 18   Life's Melody
  vector_rank= 22   Fin-tastic Melody
  vector_rank= 25   Life's Melody
  vector_rank= 26   Breakout Fire
  vector_rank= 27   Family Hearth
  vector_rank= 35   Echoes of Sonesh
  vector_rank= 44   Kathmandu Echoes

PASS — 10 lexical matches rank BELOW vector-only top 5
(at positions [8, 9, 13, 18, 22, 25, 26, 27, 35, 44]).
The corrected hybrid surfaces these via websearch_to_tsquery + RRF.
Vector alone would not.
```

`Kathmandu Echoes` at vector rank 44 is effectively invisible to vector-only
search despite literally matching both "c major" and "female" in its
acoustic prompt. The corrected hybrid query in `search.py` fixes this.

### Part 2 FTS bug — demonstrated

From `python verify_bug_fts.py`:

```
Simulating to_tsquery('english', ...) for each broken query:

  to_tsquery('C major')              -> ERROR: syntax error in tsquery
  to_tsquery('128 BPM')              -> ERROR: syntax error in tsquery
  to_tsquery('female vocal')         -> ERROR: syntax error in tsquery
  to_tsquery('C major female vocal') -> ERROR: syntax error in tsquery

Fix: websearch_to_tsquery() accepts user text without error.
  websearch_to_tsquery('C major')    -> C & major
  websearch_to_tsquery('128 BPM')    -> 128 & BPM
```

See `search.py` and `DECISIONS.md` for the full analysis of both bugs and
the fix.
