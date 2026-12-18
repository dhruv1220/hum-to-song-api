# Query cleaning, cost shape, extraction — 2026-12-18 (session 7)

Synthesized proxy only — NOT human hums, not the kill-rule gate.
Cached-query experiments: identical 500 queries (Dec-14 + fresh
held-out), near-dup-merged catalog (3,666 + 43 seed), variants
rescored on baseline top-60+true candidates. Baseline in this
harness: top-1 39.2%, top-5 47.0% (shipped end-to-end Dec-17:
39.8/47.6; small delta is true-id mapping). Scripts:
`exp_query_clean.py`, `exp_rhythm.py`, `exp_extraction.py`
(logs alongside).

## Query cleaning: everything hurts, badly

Hypothesis: short/bad hums (top-1 23%) suffer from spurious
extracted notes; clean the query before matching. Opposite result —
extracted short notes are real fast melody, and the DP already
forgives the rest:

| transform | top-1 | top-5 |
|---|---|---|
| baseline | 39.2 | 47.0 |
| drop notes <0.10s | 30.8 | 39.4 |
| drop notes <0.15s | 25.8 | 34.4 |
| remove short A-B-A middles | 32.8 | 42.0 |
| octave-fix isolated notes | 35.4 | 43.6 |
| median-3 pitch smoothing | 19.6 | 29.6 |
| cap durations 2.5× median | 38.8 | 46.4 |

Do not retry query cleaning. The information is in the notes as
extracted; ranking/extraction are the ceiling, not query noise.

## Cost shape: rhythm weight was under-tuned

The one parameter never swept since Dec-12: rhythm (log2
duration-ratio) weight, hard-coded 0.2.

| rhythm weight | 0 | 0.1 | 0.2 | 0.28 | 0.32 | 0.35 | 0.5 |
|---|---|---|---|---|---|---|---|
| top-1 | 32.6 | 37.0 | 39.2 | 39.4 | 40.2 | 40.0 | 39.6 |
| top-5 | 40.4 | 45.4 | 47.0 | 46.0 | 46.6 | 46.8 | 46.0 |

NOT shipped: end-to-end validation at 0.3 (full `Matcher.identify`,
identical 500) gave top-1 flat 39.8% and top-5 47.6% -> 46.0% —
the candidate-restricted gain did not survive full ranking, and
synthesized hums keep MIDI rhythm far better than humans do, so
the proxy optimum likely over-weights rhythm for the human gate
anyway. `RHYTHM_WEIGHT` is now a named constant (0.2, all three DP
paths) so the next sweep is one line. Everything else
flat/noise: ad1 0.15 (+0.6 top-1, −1.6 top-5, not shipped), ad2/ad3/
flip/gap/octave/gram-beta all ≤±0.4. Contour-flip penalty is inert
(0 vs 1.0 identical — ad>2 already prices it).

## Extraction: ground truth now measurable, min_note 0.05

`synthesize_hum` meta now carries `performed_notes` (what was
actually rendered), so extraction error is measurable separately
from matcher error for the first time. Fresh 150-case proxy set
(seed 20261218, hook+random, good/bad/offkey): extracted-vs-performed
interval similarity 0.795 at min_note 0.07 → 0.801 at 0.03–0.05,
0.70 at 0.10 (fast notes destroyed — same lesson as query
cleaning). Matcher on the fresh set: top-1/top-5 44.7/53.3% →
45.3/54.0% at min_note ≤0.05. Shipped default `min_note_s=0.05`
(plateau's conservative end). max_gap inert (0.05–0.15 identical).
Extraction count-ratio is 0.64 (repeats merged, as known); bad
variant similarity 0.72 vs good 0.89.

## Next

- Human gate unchanged and still Dhruv-owned: ACRCloud trial signup
  + 50 human hums. Proxy tuning is hitting diminishing/noise returns
  (every lever this session ≤ +1.0, most negative) — further proxy
  gains increasingly risk overfitting synth artifacts (rhythm!).
- If another proxy session: catalog coverage/lead-melody extraction
  quality (the reference side), not query/matcher tweaks.

## Addendum: oracle decomposition (same session)

Fresh 150-case set, matcher on performed notes directly (perfect
extraction oracle, semitone-rounded, perturbations intact) vs
extracted notes: **61.3/66.7% vs 45.3/54.0%** top-1/top-5
(good 83.3 vs 71.7, bad 41.7 vs 23.3, offkey 56.7 vs 36.7;
`exp_oracle.py`). Extraction costs ~16 points of top-1; ranking/
catalog/excerpt-recognizability costs the other ~39. Both ceilings
are real, ranking is the bigger one, and neither is visible from
the pooled number alone — this decomposition is now one script.
