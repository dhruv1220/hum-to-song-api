# Repeat-collapsed representation — 2026-12-14

Synthesized proxy hums only — NOT human hums, does not satisfy the
kill-rule gate. DB: 43 seed + 4,824 Lakh clean_midi catalog = 4,867 songs.

## Diagnosis

Catalog melodies are 40.4% repeated-note intervals (median 365 notes),
but extracted proxy queries contain almost no repeats: 1 repeat interval
in 1,439 (hook excerpts, n=100) and 6 in 1,033 (random, n=150).
Segmentation merges re-articulated same-pitch notes, so extracted note
count is ~0.6x performed — almost exactly the repeat fraction. Queries
and references were living in different representations: every
pre-filter gram containing a repeat was unmatchable, and the DP paid
repeat-skip + rhythm-mismatch costs on the true song.

## Change

Run-length collapse consecutive same-pitch notes (durations summed) on
both sides before feature extraction (`humto/match.py:_collapse`).
Matching becomes invariant to whether repeats were split — which also
makes it robust to however a real hummer re-articulates. Repeat-count
detail is lost; run duration retains most of it. The reference-length
penalty (0.03, tuned in uncollapsed space) no longer helps in collapsed
space and is set to 0.0.

## Validation (identical cached extracted queries, before -> after)

| set | top-1 | top-5 | pool recall |
|---|---|---|---|
| hook excerpt, n=100, seed 20261213 | 35% -> 35% | 43% -> 44% | 58% -> 72% |
| random excerpt, n=150, seed 20261214 | 20% -> 24% | 28% -> 36% | 60% -> 71% |
| combined | 26.0% -> 28.4% | 34.0% -> 39.2% | — |

Collapsed grams alone (DP uncollapsed) already took pool recall to
72%/71% but top-5 only to 44%/29%: DP ranking, not recall, is now the
bottleneck — the true song is in the pool but outside the top-5.
Norm-exponent (0.35/0.75/1.0) and length-penalty (0.06) variants were
flat-to-worse. Seed-DB proxy (n=50): top-1 70% -> 76%, top-5 86% -> 78%
— collapsing costs discrimination on a 43-song DB where repeat counts
distinguish near neighbours; catalog scale is the product direction and
improves on both metrics combined. 23 unit tests green (3 new).

## Next levers

- Ranking in collapsed space: score normalization (cost/interval is
  noisy on short collapsed queries), substitution/rhythm cost re-tune,
  explicit run-length feature.
- Reference quality: lead-melody extraction audit.
- Still blocked on Dhruv: ACRCloud trial signup; human 50-hum gate.

End-to-end with shipped code (fresh synth + extraction + identify, same
seeds): hook top-1 37% / top-5 43%, random 21% / 36% — vs 35%/41% and
18%/29% reported 2026-12-13. Small differences from the cached-query
table are tie-breaking in ranking sorts.
