# Discriminative residual re-rank + non-WAV decode (2026-12-26)

Session 15. Two ships: a learned residual on top of the shipped
re-rank key, and audio-format decoding for the API/CLI/gate benchmark.

## Residual re-rank

Sessions 13/14 found logistic regression on alignment features
overfit cross-set at n=300 (42 top-1 misses). With three cached
vocal-line proxy sets (seeds 20261229/30/31, n=447, top-200 alignment
features from session 14), this session trained a *pairwise logistic
residual*: key = shipped key (score + 0.10·run_tol + 0.03·subrun)
+ w·(standardized alignment features), w init 0, L2 lambda chosen by
leave-one-set-out on the training sets only (lambda 1.0; LOSO
top-1/top-5 290/319 vs shipped 286/318). Retrained on all 447, then
evaluated once on two fresh sets (seeds 20261232/33, collected after
training, never used for tuning):

| config | tune15 | held15 | combined |
|---|---|---|---|
| shipped key | 92/105 | 100/114 | 192/219 of 297 |
| + residual | 95/110 | 101/114 | **196/224 of 297** |

Gains in bad (46→49 top-1) and good (104→106), offkey top-1 −1,
top-5 +1. Largest standardized weights: reward mean |deviation|
(−0.033), reward larger aligned reference intervals (−0.021),
reward near-substitution fraction (−0.021), penalize rhythm
mismatch per substitution (+0.020) — consistent with the session
13/14 mechanism (impostors fit generic passages cleaner than the
true alignment carries the hum's errors), now with enough data to
hold cross-set.

Shipped as `RESIDUAL_COEFS` in `humto/match.py` (raw feature units;
the standardization constant is candidate-invariant and dropped).
Production features come from the same batched backtrace that
computes the sub-run penalty (`_head_alignment`), definitions
identical to training (`exp_align14.align_features`). End-to-end
`identify()` on the fresh sets: see `results/rerank15-e2e-2026-12-26.log`.

Caveat unchanged: synthesized-proxy fitted. Refit residual,
RUN_PENALTY, SUBRUN_PENALTY, and confidence temperature on the
50-human-hum gate set.

Experiment: `exp_rerank15.py`, log `results/rerank15-2026-12-26.log`,
model `results/rerank15-model.npz`.

## Non-WAV decode

Phone hums are m4a, browsers send webm/opus, voice notes are ogg —
the API previously rejected everything but WAV. `decode_audio_bytes`
(`humto/pitch.py`) parses WAV natively and decodes anything else via
ffmpeg when present (temp-file input because mp4/m4a demux needs
seekable input — moov at end breaks pipe demux; raw s16le output
because piped WAV headers report 0 frames). Capped at 60 s / 20 s
decode timeout for untrusted input. Wired into the HTTP API
(error code `invalid_wav` → `invalid_audio`), `identify.py`, and
`benchmark_human.py` (gate recordings go in as-is, no conversion
step). Tests encode a synthesized hum to m4a + mp3 and identify it
through the real HTTP server.
