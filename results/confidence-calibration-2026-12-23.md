# Confidence calibration — 2026-12-23 (session 12)

## Why

`Match.confidence` was `1/(1+score)` — monotone but meaningless as
a probability (a wrong top-1 routinely showed 0.87). An API needs a
confidence customers can threshold for no-match decisions.

## Finding

On two fresh vocal-line proxy sets (seeds 20261223/20261224,
n=300, catalog scale, hysteresis extraction, top-1 accuracy 62%):

- Top score alone: AUC 0.776 for correctness.
- Top-1/top-2 margin: AUC **0.930** (correct median margin 0.147,
  wrong median 0.011). When the true song is found it usually wins
  by a lot; impostor wins are near-ties among many similar songs.
- Softmax over candidate scores captures the margin for every
  rank. Temperature T=0.03 fitted on either set transfers to the
  other: cross-set Brier **0.079 / 0.105**, vs 0.272 / 0.257 for
  `1/(1+score)` and 0.085 / 0.111 for a two-feature logistic on
  (score, margin).

## Change

`identify()` sets `confidence = softmax(-score / 0.03)` over all
scored candidates (`Matcher.CONFIDENCE_TEMPERATURE`). Accept rule
for API consumers: confidence >= 0.8 gave precision 0.97–0.99 at
~0.48 accept rate on both sets (cross-fitted logistic numbers;
softmax is at least as sharp).

Caveat: fitted on synthesized proxy hums at catalog scale. Refit
the temperature on the 50-human-hum gate set before quoting
probabilities to customers; the margin mechanism should transfer,
the exact T may not.

48 tests green (1 new). Smoke: a bad-variant hum whose top-1 is
wrong now reports confidence 0.14 (was 0.87).
