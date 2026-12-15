# hum-to-song-api

Hum-to-song identification for developers: send 10–15s of hummed, sung, or
whistled audio, get ranked song candidates back. Google's Hum to Search is
excellent and has no public API; this project builds the API version —
starting with the matching engine, validated before any hosted service.

## Status (2026-12-15)

Prototype matcher + synthesized-proxy benchmark. **Not yet validated on
human hums** — that gate (50 human hums vs the incumbent humming API)
comes before building the hosted `POST /v1/identify-hum` service.

Proxy benchmark (50 synthesized hums with drift/jitter/dropped notes/
off-key shifts, 43-song seed DB): **top-1 76%, top-5 78%**. See
`results/`. Synthesized numbers measure the pipeline, not real-world
accuracy.

Catalog scale is the hard part. Against the ingested Lakh clean_midi
catalog (17,256 files -> 4,824 songs; 4,867 with the seed DB), proxy
accuracy depends heavily on what is hummed: **top-1 37%, top-5 47%**
for hook excerpts (the most-repeated passage, n=100) vs **21% / 36%**
for uniform random windows (n=150, 2026-12-14), which are shorter and
far less distinctive than anything a person hums. Recent changes:
run-length collapsing repeated notes on both sides (2026-12-14;
segmentation merges re-articulated repeats while catalog melodies are
~40% repeats) took pre-filter pool recall from ~59% to ~72%
(`results/collapsed-repeats-2026-12-14.md`), and a gram-overlap
ranking bonus + higher octave-displacement cost (2026-12-15) took
pooled top-5 from 42.6% to 44.2% over 500 proxy queries including a
fresh held-out set, and raising the candidate pool to 4,000 (funded
by a batched DP) took it to 45.8% (`results/ranking-2026-12-15.md`).
Ranking quality against impostors is the ceiling, ahead of the
human-hum gate.

## How it works

1. **Pitch extraction** (`humto/pitch.py`) — YIN fundamental-frequency
   tracking (numpy, no ML runtime), median smoothing, de-fluttered note
   segmentation. Monophonic hum/sing/whistle only.
2. **Matching** (`humto/match.py`) — repeated notes run-length collapsed
   on both sides (segmentation merges re-articulated repeats; catalog
   melodies are ~40% repeats), then pitch-interval + duration-ratio
   sequences (key- and tempo-invariant) aligned against the reference DB
   with an edit-distance DP that is local in the reference (a hum is an
   excerpt) and forgiving of off-by-a-semitone notes, octave jumps,
   dropped notes, and merged repeated notes. The DP row is vectorized
   with numpy (cumulative-min skip chain; equivalence-tested against
   the plain-Python reference) and batched over the candidate pool in
   length-bucketed chunks. Above 500 songs an interval n-gram
   pre-filter (exact + bucketed-contour grams, IDF weighted,
   length-normalized so long catalog melodies don't crowd out the true
   song) picks 4,000 candidates for the DP, and ranking subtracts a
   small gram-overlap bonus: ~0.7s/query at a 4.9k-song DB.
   Pitch extraction is robust to phone-like conditions in proxy tests:
   no top-1 change under 1.2kHz lowpass, echo, −26dB gain, or noise
   down to 10dB SNR (0dB SNR collapses, as expected).
3. **Reference DB** (`humto/melodies.py`) — 43 hand-encoded seed melodies
   (pop / classical / folk / Bollywood hooks) for pipeline measurement.
   Catalog ingestion from MIDI corpora via `ingest.py` + `humto/midi.py`
   (SMF parser + lead-melody extraction) — melodies directly from MIDI,
   no audio licensing needed for v1. Catalog data derives from the
   [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/) (CC-BY 4.0;
   Colin Raffel, *Learning-Based Methods for Comparing Sequences, with
   Applications to Audio-to-MIDI Alignment and Matching*, PhD thesis,
   Columbia University, 2016) and is not committed to this repo.
4. **Proxy hums** (`humto/synth.py`, `humto/hook.py`) — renders melody
   excerpts as hum-like tones with human imperfections (good / bad /
   off-key variants) so the matcher can be measured before human
   recordings exist. Excerpts are uniform random windows or, with
   `--excerpt hook`, the most-repeated ~24-beat passage a person would
   actually hum.

## Try it

```bash
python3 identify.py path/to/hum.wav        # WAV, any sample rate, mono/stereo
python3 benchmark.py --n 50                # synthesized-proxy benchmark (seed DB)
python3 benchmark_catalog.py --n 100 --excerpt hook   # catalog scale (needs data/catalog.jsonl)
python3 -m unittest discover -s tests -v   # tests (stdlib unittest)
```

Requires Python 3.10+ and numpy. For non-WAV audio:
`ffmpeg -i in.m4a -ar 16000 -ac 1 hum.wav`.

## Roadmap

- [x] Prototype matcher (YIN + interval alignment)
- [x] Synthesized-proxy benchmark harness
- [x] MIDI-corpus catalog ingestion (Lakh clean_midi -> 4,824 songs)
- [ ] Catalog-scale accuracy: ranking vs impostors, passage-level
      indexing (hook-excerpt proxy top-1 37% at 4.9k songs)
- [ ] 50 human hums benchmark vs incumbent humming API (the gate)
- [ ] Verified Bollywood catalog
- [ ] Hosted API: `POST /v1/identify-hum`, API-key auth, free tier
