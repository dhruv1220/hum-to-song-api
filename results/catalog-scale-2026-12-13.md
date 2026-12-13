# Catalog-scale diagnosis + validation — 2026-12-13

Synthesized proxy hums only — NOT human hums, does not satisfy the
kill-rule gate. DB: 43 seed + 4,824 Lakh clean_midi catalog = 4,867 songs.

## Diagnosis (60 random-excerpt hums, seed 20261213)

- Pre-filter recall@300 was only ~47-50%: 29 of 40 misses never reached
  the DP. Catalog melodies are long (median 365 notes, 41% repeated-note
  intervals), so unnormalized IDF gram scores favor long songs that match
  every query gram somewhere.
- Median extracted query: 8 notes / 3.4s — far shorter than a real
  10-15s hum. Random windows of dense MIDI tracks are much harder than
  hooks people actually hum.
- Diagonal/proximity pre-filter scoring was tried and added ~nothing
  over sqrt(distinct-grams) length normalization.

## Changes

1. Vectorized DP (numpy cumulative-min skip chain), pinned to the
   plain-Python reference by randomized equivalence tests. Pool-1000
   query ~0.7s vs pool-300 ~2.2s end-to-end before.
2. Pre-filter length normalization: score / sqrt(distinct grams).
3. Candidate pool 300 -> 1000.
4. DP ranking length penalty: score = cost/interval +
   0.03 * log(ref_len / median_ref_len), catalog scale only. Without
   it, widening the pool hurt top-1 (more long-song distractors win
   local alignment by chance).
5. Hook-aware benchmark excerpts (`humto/hook.py`,
   `benchmark_catalog.py --excerpt hook`): most-repeated ~24-beat
   passage instead of a uniform random window.

## Validation (identical cached hums, old config -> new config)

Old = pool 300, no norm, no length penalty. New = pool 1000, sqrt norm,
length penalty 0.03. Full table: `validate-2026-12-13.json`.

| set | top-1 | top-5 | pool recall |
|---|---|---|---|
| random excerpt, n=150, seed 20261214 | 17.3% -> 18.0% | 26.7% -> 28.7% | 41% -> 60% |
| hook excerpt, n=100, seed 20261213 | 29% -> 35% | 34% -> 41% | 40% -> 58% |

Pool 2000 adds ~1-2 points (random 20.0%/30.7%, hook 36%/41%) at ~2x
latency. Seed-DB proxy benchmark unchanged: top-1 70%, top-5 86%
(n=50, seed 20261212). 20 unit tests green.

Note: the 2026-12-12 catalog number (top-1 28%, n=50) was a small,
easier sample; n=150 random-excerpt top-1 is 18%. "Bad" hums are
near-zero at catalog scale (5% top-1 random) — the next lever is
query quality (re-articulated repeat splitting, longer hums) and
reference quality (lead-melody extraction), not more pool.

## Still blocked on Dhruv

- ACRCloud 14-day trial signup (no account created in his name).
- Human 50-hum set (see recording guide) — the actual gate.
