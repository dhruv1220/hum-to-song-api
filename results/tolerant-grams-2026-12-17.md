# Tolerant grams, near-duplicates, octave cost — 2026-12-17 (session 6)

Synthesized proxy only — NOT human hums, not the kill-rule gate.
Identical cached queries throughout: Dec-14 (hook n=100 + random
n=150) + fresh held-out (n=250), pooled n=500, deduped catalog
(3,714 songs + 43 seed), true ids mapped to duplicate-group
representatives; 27 queries whose true song was degenerate-filtered
count as misses. Baseline reproduces Dec-16 shipped numbers exactly
(top-1 38.8%, top-5 46.2%, pool recall 86.8%), validating the harness.
Scripts: `exp_tolerant.py`, `exp_rerank.py`, `exp_neardup.py`,
`exp_combine.py`, `exp_validate_shipped.py` (local; logs in `results/`).

## Tolerant grams: recall up, accuracy flat

Pool 4,000 exceeds the 3,757-song DB, so the pool was every
gram-positive song and ~13% of queries' true song (zero indexed
grams) was excluded before DP. Candidate fixes, pooled top-1/top-5:

| variant | recall | top-1 | top-5 |
|---|---|---|---|
| base (Dec-16 shipped) | 86.8 | 38.8 | 46.2 |
| exhaustive DP (all songs) | 90.2 | 38.8 | 46.2 |
| + contour bigrams | 89.6 | 38.6 | 46.6 |
| + sign-only 4-grams | 88.4 | 38.8 | 46.2 |
| + skip-one-interval grams | 87.4 | 38.6 | 46.0 |
| + merged-interval grams | 87.6 | 38.8 | 46.2 |
| + octave-folded grams | 87.0 | 38.8 | 46.0 |
| + ±1-semitone query expansion | 88.8 | 38.2 | 45.6 |
| + all tolerant combined | 89.8 | 38.6 | 46.0 |

Read: admitting zero-gram true songs does not move top-1/top-5 —
once admitted, DP ranks them outside top-5 anyway. They are the
hard extractions (short/bad queries: queries under 8 intervals are
169/451 ranked and score top-1 23%; "bad" variant top-1 23% vs
"good" 70%). Ranking quality, not recall, remains the ceiling.
At smaller pools (500/1,000, simulating a larger catalog) tolerant
grams also add ~nothing to recall — the gram score ranking, not
gram coverage, decides the pool.

Shipped anyway, on correctness grounds: exhaustive DP when the DB
fits under the pool cap (the pre-filter then only excludes songs
for no benefit; ~0.48s vs 0.41s/query), and contour bigrams (best
recall/top-5 trade; they matter once the catalog outgrows the pool).
Skip/merge/fold/±1 grams not shipped.

## Near-duplicates: same title ≠ same melody

Exact dedupe left 339 same-(artist, title) groups covering 761
songs ("Good Vibrations.1" ×5, …). But most copies are different
arrangements/tracks: median within-group interval-trigram Jaccard
0.07. Merging all same-title copies costs top-1 38.8% → 36.2%.
Similarity-gated merge (every copy ≥0.5 Jaccard vs the representative)
merges only true near-copies: catalog 3,714 → 3,666, top-1
38.8% → 39.2%, top-5 46.2% → 46.4%. Shipped in `ingest.py`
(`merge_near_duplicates`).

## Octave cost: trend continues

DP sweep on top-50+true candidate sets: OCTAVE_COST
0.0/0.35/0.7/1.0/1.2/1.5 → top-5 43.6/45.4/46.2/46.8/47.0/46.8%,
top-1 36.8/38.6/39.0/39.2/39.2/39.4%. An octave-displaced interval
is impostor evidence, not a hummer jump. Shipped 0.7 → 1.2
(conservative point on the plateau). Gap cost 1.3 stands
(0.9–2.0 swept, no gain). Re-ranking features (longest exact/contour
run, gram coverage, length penalty, gram beta) all ≤ +0.6 top-5 at
a top-1 cost — none shipped; impostors match the true song on every
cheap feature (mean coverage is higher for impostors: long
references cover everything).

## Shipped validation

End-to-end `Matcher.identify` with all three changes on the
near-dup-merged catalog (3,666 songs + 43 seed), identical 500
queries: **top-1 39.8%, top-5 47.6%** (dec14 36.4/44.8, fresh
43.2/50.4) vs Dec-16 shipped 38.8/46.2, at 0.48s/query
(`shipped-validate-2026-12-17.log`). 30 unit tests green (2 new:
near-dup gate, exhaustive-under-cap).

## Next

- Ranking is still the ceiling; cheap features are exhausted. The
  remaining levers are extraction quality on short/bad hums and
  passage-level DP scoring — or accepting proxy limits and getting
  the human gate run.
- The gate is unchanged: 50 human hums vs ACRCloud trial (both need
  Dhruv: trial signup + recordings). Proxy top-1 39% at 3.7k songs
  says nothing about beating ACRCloud on human hums.

## Addendum: alignment-span features also flat (same session)

Hypothesis: impostors stretch (skipped reference notes) to fit a short
hum somewhere in a long reference, true passages align compactly.
DP backtrack over top-20+true candidates (`exp_span.py`): the opposite
holds — top impostors are *more* compact (mean span 9.2 vs true 9.8
intervals, ref-gaps 0.08 vs 0.26) and more exact (exact-interval
fraction 0.77 vs 0.71); they fit a clean passage of a different song.
Span/gap/exact re-ranking terms all flat-to-negative. Not shipped.
Cheap ranking features are now thoroughly exhausted; what remains is
extraction quality and the human gate.
