# hum-to-song-api

Hum-to-song identification for developers: send 10–15s of hummed, sung, or
whistled audio, get ranked song candidates back. Google's Hum to Search is
excellent and has no public API; this project builds the API version —
starting with the matching engine, validated before any hosted service.

## Status (2026-12-12)

Prototype matcher + synthesized-proxy benchmark. **Not yet validated on
human hums** — that gate (50 human hums vs the incumbent humming API)
comes before building the hosted `POST /v1/identify-hum` service.

Proxy benchmark (50 synthesized hums with drift/jitter/dropped notes/
off-key shifts, 43-song seed DB): **top-1 70%, top-5 86%**; good hums
100% top-1, deliberately bad hums 50% top-1 / 70% top-5. See
`results/`. Synthesized numbers measure the pipeline, not real-world
accuracy.

Catalog scale is the hard part: ingesting the Lakh clean_midi subset
(17,256 files -> 4,824 catalog songs) and humming random excerpts from
catalog melodies drops proxy accuracy to **top-1 28%, top-5 42%**
(good hums 50%/65%). Random verse/bridge excerpts are far less
distinctive than hooks, extraction sometimes picks accompaniment, and
4.9k real melodies contain many near-matches. Closing this gap —
hook-aware indexing, better lead-melody extraction, re-ranking — is
the current work, ahead of the human-hum gate.

## How it works

1. **Pitch extraction** (`humto/pitch.py`) — YIN fundamental-frequency
   tracking (numpy, no ML runtime), median smoothing, de-fluttered note
   segmentation. Monophonic hum/sing/whistle only.
2. **Matching** (`humto/match.py`) — pitch-interval + duration-ratio
   sequences (key- and tempo-invariant) aligned against the reference DB
   with an edit-distance DP that is local in the reference (a hum is an
   excerpt) and forgiving of off-by-a-semitone notes, octave jumps,
   dropped notes, and merged repeated notes. Above 500 songs an
   interval n-gram pre-filter (exact + bucketed-contour grams, IDF
   weighted) picks 300 candidates for the DP: 199ms/query at a 5k-song
   DB vs 3.1s for exact search, with no accuracy loss on the proxy set.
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
4. **Proxy hums** (`humto/synth.py`) — renders melody excerpts as
   hum-like tones with human imperfections (good / bad / off-key
   variants) so the matcher can be measured before human recordings exist.

## Try it

```bash
python3 identify.py path/to/hum.wav        # WAV, any sample rate, mono/stereo
python3 benchmark.py --n 50                # synthesized-proxy benchmark
python3 -m unittest discover -s tests -v   # tests (stdlib unittest)
```

Requires Python 3.10+ and numpy. For non-WAV audio:
`ffmpeg -i in.m4a -ar 16000 -ac 1 hum.wav`.

## Roadmap

- [x] Prototype matcher (YIN + interval alignment)
- [x] Synthesized-proxy benchmark harness
- [x] MIDI-corpus catalog ingestion (Lakh clean_midi -> 4,824 songs)
- [ ] Catalog-scale accuracy: hook-aware indexing, better melody
      extraction, re-ranking (proxy top-1 28% at 4.9k songs today)
- [ ] 50 human hums benchmark vs incumbent humming API (the gate)
- [ ] Verified Bollywood catalog
- [ ] Hosted API: `POST /v1/identify-hum`, API-key auth, free tier
