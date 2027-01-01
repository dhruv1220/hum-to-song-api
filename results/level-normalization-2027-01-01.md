# Level normalization (2027-01-01, session 21)

## The hole

`track_f0` gated frames on absolute RMS < 0.01 and nothing normalized
recording level or removed DC. Every proxy hum is synthesized at peak
0.5, so the benchmark never saw it — but phone hums arrive anywhere
from clipping to -40 dBFS. A quiet human-gate recording would have
extracted zero notes and read as a matcher failure.

Measured on 60 proxy hums (seed DB, good/bad/offkey mix,
`exp_gain21.py`), before the fix:

| condition | notes avg | <3 notes | top-1 |
|---|---|---|---|
| clean | 11.6 | 0/60 | 57/60 |
| gain 0.1 | 11.6 | 0/60 | 57/60 |
| gain 0.03 | 11.7 | 0/60 | 55/60 |
| gain 0.01 (peak -46 dBFS) | 0.0 | 60/60 | 0/60 |
| gain 0.003 | 0.0 | 60/60 | 0/60 |
| DC +0.3 | 11.5 | 0/60 | 58/60 |
| quiet (0.05) + DC 0.2 | 0.3 | 57/60 | 0/60 |
| quiet (0.03) + 2s silence pad | 11.7 | 0/60 | 55/60 |

A cliff, not a slope: below the RMS gate the melody simply does not
exist for the pipeline.

## The fix

`normalize_level()` in `humto/pitch.py`, applied at `track_f0` entry
(the single path for CLI, API, and benchmarks): subtract mean (DC),
scale so the 99.5th-percentile |x| is 0.5. Percentile peak so a
click/pop cannot set the level; gain capped at 1000x; near-digital
silence (robust peak < 1e-5) is DC-removed but not amplified, so
silence/room tone stays under the gate. YIN aperiodicity remains the
voicing decision for amplified noise.

## After

Every level/DC condition above now extracts identical note counts
(11.6 avg) and identical top-1 57/60 — exact level invariance, clean
unchanged. Adversarial checks: white noise at levels 0.5/0.01/0.0001
-> 0 notes; silence and 1e-6 dither -> 0; full-scale click before a
gain-0.01 hum -> same melody; clipped x4 -> same note count. A quiet
120 Hz mains tone alone extracts one long note (pre-existing pure-tone
behavior; <3 notes still rejects at the API). End-to-end: a hum at
peak -42 dBFS identifies top-1 against the full 12,687-song catalog
via `identify.py`.

Noise robustness is unchanged and remains the open extraction risk:
SNR 10 dB top-1 54/60, SNR 0 dB extracts nothing (aperiodicity gate
rejects all frames — fails safe, no false notes).

100 tests green (3 new). Also fixed a pre-existing flaky server test
(single `recv()` racing TCP segmentation; now reads per
Content-Length, 5/5 passes).

Synthesized proxy only — the human 50-hum gate vs ACRCloud is still
the decision, still waiting on trial signup + recordings. This fix
means recording level won't contaminate that measurement.

## Addendum: band-limiting (same session)

The SNR rows above pointed at the next hole: at SNR 0 dB extraction
returned nothing at all — out-of-band noise energy destroys YIN's
aperiodicity voicing gate before it masks the melody. `band_limit()`
(zero-phase FFT, raised-cosine transitions 40-70 Hz / 1400-1800 Hz,
reflection padding) now runs in `track_f0` after normalization.

Two independent 60-hum proxy sets (seed DB), raw -> band-limited:

| condition | set 1 top-1 | set 2 (fresh seed) top-1 |
|---|---|---|
| clean | 57/60 -> 57/60 | 51/60 -> 51/60 |
| white SNR 10 dB | 54/60 -> 56/60 | 53/60 -> 53/60 |
| white SNR 5 dB | 22/60 -> 52/60 | 17/60 -> 53/60 |
| white SNR 0 dB | 0/60 -> 43/60 | 0/60 -> 48/60 |
| pink SNR 0 dB | — | 0/60 -> 20/60 |

Noise-only (white/pink, 20 clips each) still extracts zero notes —
band-limiting does not make noise look voiced. Shipped implementation
reproduces the probe (SNR 0: 44/60 on set 1). 101 tests green.
Caveat: synth hums are tone-like; real voices carry more harmonic
energy above 1400 Hz, but YIN needs the fundamental, which the
passband preserves up to FMAX. The human gate will tell.
