# Whistle range + decode normalization — 2027-01-02 (session 22)

Recording-condition robustness, round 2. All numbers are synthesized
proxy hums (seed DB, 43 songs) — not the human gate.

## The gap

The product brief and recording guide promise hum/sing/**whistle**,
but the pitch track capped f0 at 1200 Hz and band-limited above
1400–1800 Hz. Whistled fundamentals sit at 1–3 kHz, so whistled
notes folded down an octave inconsistently and intervals broke.
Rendered from performed-note ground truth (60 hums/condition,
good/bad/offkey mix):

| condition | narrow top-1 | narrow top-5 |
|---|---|---|
| voice +0 st (render) | 54/60 | 60/60 |
| voice +12 st | 50/60 | 58/60 |
| whistle +12 st | 49/60 | 58/60 |
| whistle +19 st | 31/60 | 44/60 |
| whistle +24 st | 13/60 | 21/60 |
| voice −12 st | 53/60 | 60/60 |
| voice −19 st | 43/60 | 54/60 |

Other conditions probed the same session were already fine and
shipped nothing: hard clipping (to 0.03 full-scale), 8/22.05/44.1/
48 kHz sample rates, 30 s leading silence — all 50–53/60 top-1,
same as the 51/60 synth baseline. 24-bit/float WAV already decode
via the ffmpeg fallback.

## Why not just widen the track

A single 65–3000 Hz track (band hi 3200–4000) fixed whistle
(+19: 54/60, +24: 51/60) but destroyed session 21's noise
robustness: white-noise SNR 0 dB went 48/60 → **0/60** (every
frame unvoiced — the wider band lets broadband noise veto YIN
aperiodicity again). SNR 5 dB also slipped 53 → 52/60. Lowering
FMIN to 45 Hz gained nothing on voice −19 (43 vs 44/60), so the
low end is unchanged.

## Shipped: wide hypothesis, confidence-fused

`extract_hypotheses` now returns (default, coarse, **wide**): the
wide track runs f0 to 3000 Hz with the band-limit edge raised to
3200–4000 Hz. `Matcher.identify_ensemble` consults it only when
≥10% of its notes sit above the narrow ceiling (MIDI > 86) — a
sung hum's wide track produced zero above-ceiling notes in
240/240 proxy clips (clean/voice/SNR 5/SNR 0), so normal hums
pay no second catalog identify — and fuses by max-confidence,
unscaled. Confidence-gating the wide pass on the narrow reading
(<0.5) was tried first and failed: octave-folded whistle readings
are often confidently wrong (median narrow confidence 0.70 at
+19 st), recovering only 41/60 vs 54/60 for always-consult-when-
high. Server/CLI/gate note counts now take max(narrow, wide), so
a whistle the narrow track hears as <3 notes no longer 422s.

Fresh validation (seed 20270103, unused in probes, shipped code):

| condition | narrow top-1/top-5 | ensemble top-1/top-5 | wide gate |
|---|---|---|---|
| voice +0 | 50/57 | 50/57 | 0/60 |
| voice +12 | 45/51 | 49/55 | 15/60 |
| whistle +19 | 27/38 | **45/55** | 40/60 |
| whistle +24 | 9/20 | **45/54** | 54/60 |
| synth clean | 50/56 | 50/56 | 0/60 |
| synth SNR 5 | 52/57 | 51/57 | 0/60 |
| synth SNR 0 | 46/53 | 45/56 | 0/60 |

(SNR rows differ from narrow only via the pre-existing coarse
ensemble; the wide gate never fires there.) Proxy benchmark
n=50 unchanged: top-1 84%, top-5 92%. Extraction now runs two
tracks: ~0.20 s/clip seed-DB end-to-end vs ~0.12 s before;
catalog identify still dominates at scale.

Caveat: rendered whistles are near-pure tones like real whistling,
but breath noise, vibrato width, and pitch accuracy of real
whistlers are unmeasured until gate recordings exist.

## Also shipped: WAV decode normalization

The ffmpeg path always returned first-60 s 16 kHz mono; native
WAV returned whatever arrived. A 48 kHz stereo phone WAV cost
~4× extraction time (0.45 s vs 0.12 s/clip) and a 25 MB body
could carry ~13 minutes into the per-frame YIN loop.
`decode_audio_bytes` now caps WAV at 60 s and FFT-downsamples
above 16 kHz (anti-alias by truncation; wide track tops out at
3 kHz). 48 kHz stereo extracts note-identical to 16 kHz mono;
below-16 kHz rates are kept as-is.
