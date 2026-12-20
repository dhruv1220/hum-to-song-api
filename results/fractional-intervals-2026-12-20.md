# Fractional (cents-aware) interval matching — 2026-12-20 (session 9)

## Why

Session 8 left bad-variant hums at 10.0% top-1 on the vocal-line
proxy benchmark (n=150, 12,687-song catalog). Decomposition of the
same 150 queries (exp_bad_diag.py):

| query source | good | bad | offkey | ALL |
|---|---|---|---|---|
| true excerpt notes | 88.3/91.7 | 95.0/98.3 | 100/100 | 93.3/96.0 |
| performed notes, quantized (oracle extraction) | 86.7/93.3 | 30.0/38.3 | 46.7/56.7 | 56.0/64.0 |
| extracted notes (pipeline) | 76.7/85.0 | 10.0/21.7 | 30.0/36.7 | 40.7/50.0 |

(top-1/top-5 %.) The matcher and catalog are fine on true notes.
The bad performance itself (per-note error sigma 45 cents, drift to
80 cents, semitone errors, dropped notes) destroys quantized
intervals: a note sung 40 cents sharp becomes a full +-1 semitone
interval error, charged the same 0.3 as a genuinely wrong interval,
and exact grams break (bad pool recall@4000 only 71.7%). Extraction
then loses a further ~20 points on bad.

## Change

Extracted notes already carry `cents_off`; the matcher now keeps
fractional pitch through the DP instead of quantizing:

- Query intervals are fractional (duration-weighted cents over
  collapsed same-pitch runs). Substitution cost is a continuous
  extension of the tuned discrete table: quadratic within one
  semitone (`0.3*ad^2`), piecewise linear beyond, exact at integer
  deviations — in-tune queries score exactly as before.
- The gram pre-filter also scores floor/ceil variant grams of
  ambiguous fractional intervals (fractional part within 0.35 of a
  half-semitone) at half weight.

## Evidence

Candidate-restricted sweep (top-400 gram pool + true song, same 150):
discrete ALL top-1/top-5 44.6/54.7 -> fractional-quad 50.7/60.1
(bad 13.3/26.7 -> 23.3/35.0, offkey 36.7/43.3 -> 46.7/53.3, good
unchanged 81.0/89.7). Linear/sqrt cost shapes and quad scales
0.5/1.5/2/3 all worse than quad x1.

Pool recall@4000 with variant grams: ALL 80.7% -> 84.0%, bad
71.7% -> 78.3%, good unchanged 95.0%, +~9ms/query.

End-to-end (real 4,000 pool, same 150): ALL top-1/top-5
40.7/50.0 -> 42.0/54.0; bad 10.0/21.7 -> 11.7/28.3; offkey
30.0/36.7 -> 33.3/43.3; good unchanged 76.7/85.0. The end-to-end
gain is smaller than candidate-restricted because partial credit
also discounts thousands of impostors. Two-stage discrete-shortlist
-> soft re-rank (bad+offkey, n=90) traded +2 top-1 for -1 top-5 at
2x DP latency — not shipped.

Held-out validation (fresh seed 20261220, tuning songs excluded,
n=150, end-to-end): discrete ALL top-1/top-5 44.7/53.3 ->
fractional 47.3/55.3; bad 16.7/25.0 -> 23.3/30.0; offkey
30.0/40.0 -> 36.7/43.3; good 80.0/88.3 -> 76.7/86.7 (-2 queries).
Combined tuning+held-out (n=300): ALL 42.7/51.7 -> 44.7/54.7,
bad top-1 13.3% -> 17.5%.

Seed-DB proxy benchmark (n=50): top-1/top-5 76/78% -> 78/80%.
40 unit tests green (4 new: integer-exactness of the continuous
cost, fractional-vs-quantized ordering, cents reaching the matcher,
variant-gram coverage; DP equivalence tests now use fractional
query intervals).

## Still open

- Extraction gap on bad hums: performed-quantized 30.0% top-1 vs
  extracted 10.0% (pre-change). Segmentation of drifting pitch is
  the next lever.
- Human gate unchanged: 50 human hums vs ACRCloud trial (needs
  Dhruv's signup + recordings). All numbers above are synthesized
  proxy, not human hums.
