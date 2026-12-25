# Alignment backtrace re-rank: penalize uninterrupted substitution runs (2026-12-25)

Session 13 shipped a longest-near-exact-run penalty (190/207 on its
two sets). This session asked whether the DP *path* — how the fit was
bought: substitutions vs query drops vs reference skips, error
magnitude/coherence, span — separates the true song from impostors
whose DP total already beats it.

## Setup

Three fresh vocal-line proxy sets (seeds 20261229/30/31, n=150 each,
never used for tuning; same generator as sessions 8–13: good/bad/
offkey 2:2:1, hook/random excerpts, 12,687-song catalog). Session
13's sets were not reused. Baseline is the shipped config
(score + 0.10·run_tol_frac, top-50 re-rank): tune 100/109 of 149,
held 97/107 of 150, valid 87/99 of 148 — combined **284/315 of 447**
(63.5%/70.5% top-1/top-5). Set-to-set variance is large (offkey
top-1 18/30, 20/30, 11/30); single-set deltas of ±2 are noise.

Backtrace features for the top-200 (+ true song appended if outside):
sub/drop/skip fractions, span/query length, mean |deviation| of
substituted intervals, near/bad substitution fractions, signed-dev
coherence, mean substitution cost, rhythm cost per substitution,
cost-decomposition shares, longest uninterrupted substitution run,
mean |aligned reference interval|, octave/contour-flip fractions,
head/tail drops. The backtrace replicates the production DP exactly
(asserted: path cost == batched DP cost for every candidate).

## Finding: impostor alignments are cleaner in almost every way

On the 42 misses (tune+held) where the shipped top-1 was wrong but
the true song was in the top-50, the true song's alignment is worse
than the top impostor's on nearly every "cleanliness" feature: fewer
substitutions (true better in 14%), more query drops (14%), more
reference skips (19%), larger mean |deviation| (33%), fewer near
substitutions (29%), more bad substitutions (10%). Signed-dev
coherence — the "drifting hummer stays sharp" hypothesis — does not
separate (45%, mean diff 0.000). This is session 13's mechanism seen
from inside the DP: the impostor fits a generic passage cleanly; the
true alignment carries the hum's errors and edits throughout.
Logistic regression on feature subsets overfit cross-set in both
directions (best subset lost 4–7 top-1 cross-set), as in session 13 —
not shipped.

Two single features were consistent in both fit directions:

- **Longest uninterrupted substitution run** (fraction of query):
  penalizing it is the alignment-aware cousin of the run penalty
  (corr 0.76 with run_tol_frac, but counts edits, not exactness).
  True run is longer than the impostor's in only 14% of misses.
- Mean |aligned reference interval|: rewarding larger intervals
  (impostors fit small stepwise figures) also helped both ways at
  w=−0.03, but failed the fresh validation set (top-5 99→98) and
  did not stack with the sub-run penalty. Not shipped.

Re-ranking deeper does not help: depth 100/200 with the shipped key
changed nothing on either set (true song at ranks 51–200 in only
13/299; >200 or not-in-pool in 47/299 — that tail is extraction /
wrong-vocal-line territory, not re-rank territory).

## What shipped

`Matcher.SUBRUN_PENALTY = 0.03`: top-50 head score +=
0.03 · (longest uninterrupted substitution run / query intervals),
catalog scale only, alongside RUN_PENALTY. Coefficient swept on
tune+held (plateau 0.02–0.03 top-1, 0.02–0.10 top-5; 0.15
overshoots badly), pre-registered at 0.03, then validated once on
the third fresh set: 87→88 top-1, top-5 held at 99, good hums
untouched.

| config | tune | held | valid | combined |
|---|---|---|---|---|
| shipped (run penalty only) | 100/109 | 97/107 | 87/99 | 284/315 |
| + 0.02 · subrun_frac | 100/110 | 98/107 | 87/99 | 285/316 |
| + 0.03 · subrun_frac (shipped) | 100/110 | 98/109 | 88/99 | **286/318** |
| + 0.05 · subrun_frac | 100/110 | 97/109 | 88/99 | 285/318 |

By variant at 0.03 (combined): good untouched, gains in bad/offkey
top-5. Modest (+0.4pt top-1, +0.7pt top-5) but consistent across
three fresh sets with an interpretable mechanism. Implementation is
a batched DP that keeps all rows for the 50-candidate head and
backtraces each path (`_sub_run_fracs`), so it costs milliseconds
per query vs 53ms for per-candidate backtraces. Shipped
`identify()` verified end-to-end on all three sets: **287/319 of
447** (one query better than the head-only eval above — head-boundary
tie/order effects), 506ms/query average at 12,730 songs.

Caveat: synthesized-proxy numbers, not a human-hum benchmark. Refit
RUN_PENALTY, SUBRUN_PENALTY, and the confidence temperature on the
50-human-hum gate set. The remaining big losses are outside the
re-rank's reach: true song >200/not-in-pool in ~16% of queries.

Experiment: `exp_align14.py`, logs `results/align14-2026-12-25.log`,
`results/align14-valid-2026-12-25.log`,
`results/align14-e2e-2026-12-25.log`.
