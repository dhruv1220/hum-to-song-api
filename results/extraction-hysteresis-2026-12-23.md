# Extraction: sticky semitone boundaries — 2026-12-23 (session 12)

## Why

Session 11 left extraction as the biggest lever. Fresh diagnosis
under the current matcher (two new vocal-line proxy sets, seeds
20261223/20261224, n=150 each, 12,687-song catalog): extracted notes
scored 181/210 top-1/top-5 candidate-restricted (gram pool 400 +
true, fixed pool) vs a performed-notes ceiling of 200/230. The
mechanism: bad/offkey hums over-segment — extracted/performed
note-count ratio 1.23 (set A) / 1.33 (set B), 1.36–1.43 on
bad/offkey alone. Drift + per-note error puts the sung pitch near a
semitone boundary, where plain rounding oscillates and fragments
one sung note into many.

## Change

`segment_notes(..., hysteresis=0.20)` (new default): quantization
keeps the current semitone until the smoothed pitch is 0.20
semitones past the boundary; large jumps switch immediately; state
resets on unvoiced frames. `cents_off` still carries the fractional
pitch, so a sticky note sung 65 cents sharp reports +65.

## Evidence

Candidate-restricted (pool 400 + true), top-1/top-5:

| config | set A | set B | combined |
|---|---|---|---|
| baseline | 89/99 | 92/111 | 181/210 |
| hysteresis 0.15 | 96/110 | 99/115 | 195/225 |
| hysteresis 0.20 | 99/113 | 97/116 | **196/229** |
| performed ceiling | 101/115 | 99/115 | 200/230 |

End-to-end `identify()` (pool 8,000, own grams), top-1/top-5:
set A 85/98 -> 93/102, set B 86/100 -> 93/104, combined
**171/198 -> 186/206** (top-1 57.0% -> 62.0%, top-5 66.0% -> 68.7%).
Note-count ratio -> 0.99–1.00. Bad-variant end-to-end top-1
36/120 -> 43/120; offkey 27/60 -> 34/60; good flat (108/120 ->
109/120). This is synthesized-proxy evidence, not the human gate.

## Rejected with evidence (set A unless noted)

- Longer de-flutter window (0.07–0.12s): 0.08–0.09 looked good on
  set A (90/104–106) but flat on set B (92/110–111 vs baseline
  92/111); 0.12 eats real notes. Time-window absorption is not the
  mechanism; boundary stickiness is.
- Flutter 0.08 + hysteresis 0.20: 100/114 candidate-restricted on
  A, but end-to-end 91/103 (A) / 93/104 (B) — no gain over
  hysteresis alone, so flutter stays 0.06.
- median_k 3/7/9, min_note 0.04/0.06, cents estimators (trimmed
  median/mean, pitch reassignment), voicing aper_max 0.15/0.30:
  all within noise of baseline (87–90 top-1 on set A).

46 tests green (1 new: boundary-oscillation track fragments under
plain rounding, stays one note under hysteresis, real stepwise move
still switches).
