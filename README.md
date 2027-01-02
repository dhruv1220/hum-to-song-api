# hum-to-song-api

Hum-to-song identification for developers: send 10–15s of hummed, sung, or
whistled audio, get ranked song candidates back. Google's Hum to Search is
excellent and has no public API; this project builds the API version —
starting with the matching engine, validated before any hosted service.

## Status (2026-12-30)

Prototype matcher + synthesized-proxy benchmark. **Not yet validated on
human hums** — that gate (50 human hums vs the incumbent humming API)
comes before building the hosted `POST /v1/identify-hum` service.

Proxy benchmark (50 synthesized hums with drift/jitter/dropped notes/
off-key shifts, 43-song seed DB): **top-1 80%, top-5 94%**. See
`results/`. Synthesized numbers measure the pipeline, not real-world
accuracy.

Catalog scale is the hard part. Against the ingested Lakh clean_midi
catalog, proxy accuracy depends heavily on what is hummed: hook
excerpts (the most-repeated passage) score far above uniform random
windows, which are shorter and far less distinctive than anything a
person hums. Recent changes: run-length collapsing repeated notes on
both sides (2026-12-14) took pre-filter pool recall from ~59% to ~72%
(`results/collapsed-repeats-2026-12-14.md`); a gram-overlap ranking
bonus + higher octave-displacement cost + pool 4,000 (2026-12-15)
took pooled top-1/top-5 to 31.4%/45.8% over 500 proxy queries
including a fresh held-out set (`results/ranking-2026-12-15.md`); and
a catalog audit (2026-12-16) found **one-third of the catalog was
exact duplicates** (661 groups, 1,607 of 4,824 songs — the same song
as many MIDI files), so ingest now dedupes by exact collapsed-interval
melody and rejects degenerate references: catalog 4,824 -> 3,714
songs, and the same 500 queries score **top-1 38.8%, top-5 46.2%**
(mostly measurement honesty — a copy of the true song ranking first
now counts). Passage/window indexing was measured the same day:
top-1 +0.6, top-5 −0.2, 2.4× faster at pool 8k — not shipped yet,
union pool adds nothing (`results/windows-2026-12-16.md`). Tolerant
grams (2026-12-17) raise pool recall 86.8% -> 89.8% but not accuracy
— zero-gram true songs rank outside top-5 once admitted; contour
bigrams and exhaustive DP under the pool cap shipped on correctness
grounds. Same-title near-duplicates merge only when melodies are
similar (most same-title copies are different arrangements; merging
those wholesale hurts), and the octave-displacement cost rose to 1.2:
catalog 3,714 -> 3,666 songs, identical 500 queries now score
**top-1 39.8%, top-5 47.6%** (`results/tolerant-grams-2026-12-17.md`).
Ranking quality against impostors is the ceiling, ahead of the
human-hum gate. Session 7 (2026-12-18): query cleaning (dropping
short/odd extracted notes) hurts badly — short notes are real fast
melody; the rhythm-weight sweep's candidate-restricted gain did not
survive end-to-end validation, so 0.2 stands; extraction now
measures against performed ground truth (`performed_notes` in synth
meta) and `min_note_s` dropped 0.07 -> 0.05 (fresh 150-case set:
top-1/top-5 44.7/53.3% -> 45.3/54.0%). Pooled proxy unchanged at
**top-1 39.8%, top-5 47.6%** (`results/query-clean-2026-12-18.md`).
Proxy tuning is at diminishing returns; the human gate is next.
Session 8 (2026-12-19) audited the reference side and found the
catalog was largely the wrong musical line: lead-track selection
picked the densest track (piano/guitar accompaniment), matching an
explicitly named MELODY/Voice track only 9.5% of the time, and
ingest dropped songs whose densest track failed plausibility even
when a clean vocal track existed. The pooled proxy could not see
this — its queries are hummed from the reference itself. Candidate
scoring by track name, GM program, monophony, and melodic shape
takes named-track agreement to 97.1% and plausible coverage
26.9% -> 95.4% (3,444-file sample); the rebuilt catalog is
**12,687 songs** (was 3,666), 79% of shared songs with a new
reference. On vocal-line queries (hums synthesized from named
MELODY tracks, songs in both DBs, n=150) top-1/top-5 go
**8.7%/10.7% (old DB) -> 40.7%/50.0% (new DB)** despite 3.5x the
distractors; fresh hook proxy on the new catalog is 52%/64%
(n=100). The identical-500 pooled set is retired as a comparator —
its queries came from the old, wrong references
(`results/track-selection-2026-12-19.md`). Session 9 (2026-12-20)
decomposed the bad-hum failure: true excerpt notes score 95% top-1
on bad-variant songs, performed notes quantized to semitones only
30%, extracted notes 10% — quantization turns a 40-cent singing
error into a full semitone interval error. The matcher now keeps
fractional pitch (`cents_off`) through the DP with a continuous
substitution cost (exact at integer deviations), and the gram
pre-filter scores floor/ceil variants of ambiguous intervals:
end-to-end vocal-line proxy ALL top-1/top-5 40.7/50.0% ->
42.0/54.0% on the tuning set and 44.7/53.3% -> 47.3/55.3% on a
held-out set (bad top-1 16.7% -> 23.3% held-out)
(`results/fractional-intervals-2026-12-20.md`). A segmentation
sweep the same session found the 0.12s de-flutter window was eating
real stepwise notes (extracted/performed note count 0.70); at
0.06s, held-out end-to-end ALL top-1/top-5 rose 47.3/55.3% ->
55.3/58.7% (good 76.7% -> 91.7%)
(`results/segment-flutter-2026-12-20.md`). Session 10 (2026-12-21)
made the DP exact-but-4.4x-faster: reference intervals are integers,
so per query interval the pitch substitution cost is a lookup table
over the integer interval range instead of a piecewise evaluation on
every cell (bit-identical costs; DP 1.46s -> 0.33s/query at pool
4,000). The headroom funds pool 8,000 (≈ exhaustive accuracy on both
proxy sets) and a halved gram-overlap bonus (beta 0.05 -> 0.025,
which beat 0.05 on both sets): held-out end-to-end ALL top-1/top-5
55.3/58.7% -> **58.7/66.0%** (bad 26.7/28.3% -> 31.7/43.3%) at
0.81s/query identify, down from 1.29s
(`results/latency-lut-2026-12-21.md`).
Session 11 (2026-12-22) found the DP had conflated two gap events
in one GAP_COST since the first tuning: dropping a query interval
vs skipping a reference interval (a note the hummer/extractor merged
or dropped, which happens all through the true alignment). Splitting
out a cheap REF_SKIP_COST (1.3 -> 0.45) took combined vocal-line
proxy top-1/top-5 52.0/61.3% -> **57.0/62.7%** end-to-end at pool
8,000 (held-out 59.3/64.0%, bad 35.0/41.7%; fresh top-5 dipped
99 -> 96 while top-1 rose — see the caveat in
`results/skip-gap-2026-12-22.md`). Rarity-weighted skip costs
reached the same place and added nothing on top. Matcher cold start
also fell ~10s -> 3.4s at 12.7k songs via vectorized features and
integer-coded gram indexing, index identical
(`results/cold-start-2026-12-22.md`).
Session 12 (2026-12-23) closed most of the remaining extraction gap.
On two fresh vocal-line proxy sets (n=300), extracted notes scored
181/210 top-1/top-5 candidate-restricted vs a performed-notes
ceiling of 200/230: bad/offkey hums over-segmented
(extracted/performed note count 1.23–1.33) because drift near a
semitone boundary oscillates the rounded pitch. Sticky boundaries —
leave the current semitone only once the smoothed pitch is 0.20
semitones past the boundary — take candidate-restricted to
**196/229** and end-to-end `identify()` 171/198 -> **186/206**
(top-1 57.0% -> 62.0%), note-count ratio ~1.00. A longer de-flutter
window could not do this (flat on the validation set); median-k,
min-note, cents-estimator and voicing-threshold variants were all
flat (`results/extraction-hysteresis-2026-12-23.md`).
Session 13 (2026-12-24) attacked the impostor ranking loss (pool
recall@8000 was already 295/300). On two fresh proxy sets (n=300),
the top impostor's longest near-exact contiguous interval run is
*longer* than the true song's in 84% of top-1 misses — impostors win
by fitting one generic scale/arpeggio passage exactly, while the
true alignment carries the hum's errors. Penalizing run-length
fraction in a top-50 re-rank (`RUN_PENALTY=0.10`, catalog scale
only) takes combined top-1/top-5 187/205 -> **190/207**, good hums
untouched (`results/rerank-2026-12-24.md`). The same session shipped
the local API server (`serve.py`): `POST /v1/identify-hum` takes raw
WAV bytes and returns ranked JSON with calibrated confidence,
API-key auth via `HUMTO_API_KEYS`, stdlib-only — the demoable shape
of the hosted API, ahead of the human-hum gate.
Session 14 (2026-12-25) backtraced the DP alignment itself on three
fresh proxy sets (n=447): impostor alignments are cleaner than the
true song's on nearly every feature (fewer drops/skips, smaller
errors — true better in only 14–33% of top-1 misses), and logreg on
alignment features overfit cross-set again. One feature held in both
fit directions and on a pre-registered third-set validation: the
longest *uninterrupted substitution run* (impostors align a generic
passage with zero edits; true alignments are interrupted by
dropped/merged notes). `SUBRUN_PENALTY=0.03` in the same top-50
re-rank takes combined top-1/top-5 284/315 -> **286/318**, good hums
untouched (`results/align-rerank-2026-12-25.md`). The remaining big
loss is outside re-rank reach: true song ranked >200 or not in the
pool in ~16% of queries. Session 15 (2026-12-26) trained a pairwise
logistic *residual* on alignment-path features over the three cached
proxy sets (n=447, lambda by leave-one-set-out) — where session
13/14 logreg overfit at n=300, the residual form generalized: on two
fresh sets (n=297) head top-1/top-5 192/219 -> **196/224**
(`results/rerank-residual-2026-12-26.md`). The API/CLI/gate benchmark
also accept m4a/mp3/ogg/webm now (ffmpeg decode; WAV native) —
phone hums are not WAV. Session 16 (2026-12-27) added an extraction
ensemble: a coarse second segmentation of the same f0 track (stickier
boundaries, longer de-flutter/min-note) is fused by scaled
max-confidence only when the default reading is unconfident
(top-1 confidence < 0.5, ~40% of queries). Tuning sets (n=297)
top-1/top-5 196/224 -> 199/229; fresh validation (n=300) 205/230 ->
**206/236**, bad-hum driven, good-hum top-1 -4
(`results/ensemble-2026-12-27.md`). The catalog also has zero
Bollywood/Indian-film artists -- that vertical needs an external
MIDI source, Lakh clean_midi cannot supply it. Session 17
(2026-12-28) tried to close the remaining oracle gap with a
corroboration-weighted fusion (sum of confidences, coarse weight
by its own confidence): +8 top-1 on the cached sets, but it failed
the pre-registered fresh validation (182/203 vs shipped 183/206,
n=299) and did not ship -- while the shipped ensemble itself
re-validated at +7/+6 over base (`results/selector-2026-12-28.md`).
The hour instead shipped flat-vectorized Matcher init with a
binary-catalog fast path (`load_matcher`): identical index/refs,
warm load+init ~2.0s -> ~0.7s at 12,730 songs
(`results/flat-init-2026-12-28.md`).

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
   song) picks 8,000 candidates for the DP, and ranking subtracts a
   small gram-overlap bonus: ~0.8s/hum identify at a 12.7k-song DB.
   Pitch extraction is robust to phone-like conditions in proxy tests:
   no top-1 change under 1.2kHz lowpass, echo, −26dB gain, or noise
   down to 10dB SNR (0dB SNR collapses, as expected).
3. **Reference DB** (`humto/melodies.py`) — 43 hand-encoded seed melodies
   (pop / classical / folk / Bollywood hooks) for pipeline measurement.
   Catalog ingestion from MIDI corpora via `ingest.py` + `humto/midi.py`
   (SMF parser + lead-melody extraction: (track, channel) candidates
   scored by track name, GM program, monophony, and melodic shape so
   the reference is the sung line, not the densest accompaniment;
   first plausible candidate wins) — melodies directly from MIDI,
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
python3 identify.py path/to/hum.m4a        # WAV native; m4a/mp3/ogg/webm via ffmpeg
HUMTO_API_KEYS=dev-key HUMTO_DAILY_QUOTA=100 python3 serve.py  # local API
curl -X POST --data-binary @hum.m4a -H "X-API-Key: dev-key" \
    http://127.0.0.1:8000/v1/identify-hum  # raw audio in, ranked JSON out
python3 benchmark.py --n 50                # synthesized-proxy benchmark (seed DB)
python3 benchmark_catalog.py --n 100 --excerpt hook   # catalog scale (needs data/catalog.jsonl)
python3 -m unittest discover -s tests -v   # tests (stdlib unittest)
```

Requires Python 3.10+ and numpy; ffmpeg on PATH for non-WAV audio
(m4a/mp3/ogg/webm decode, capped at 60s).

## Roadmap

- [x] Prototype matcher (YIN + interval alignment)
- [x] Synthesized-proxy benchmark harness
- [x] MIDI-corpus catalog ingestion (Lakh clean_midi -> 12,687 songs after lead-track selection + melody/near-duplicate dedupe)
- [x] Catalog-scale accuracy: bad-hum extraction (fractional
      matching 2026-12-20; sticky semitone boundaries 2026-12-23
      closed most of the extracted-vs-performed gap on proxy hums)
- [ ] 50 human hums benchmark vs incumbent humming API (the gate) —
      recording kit ready (`gate_kit.py` -> `gate-kit/`, 2026-12-29:
      29 in-DB slots self-checked, 12 Bollywood placeholder, 9 modern
      coverage probes; `benchmark_human.py --preflight` guards trial
      quota). Waiting on trial signup + recordings.
- [ ] Verified Bollywood catalog
- [x] Level normalization + band-limiting (2027-01-01): DC removal
      + robust-peak scaling at extraction entry, so recording level
      can't zero out a quiet hum (gain 0.01 proxy hums 0/60 -> 57/60
      top-1); FFT band-limit to the hum band so out-of-band noise
      can't veto voicing (white-noise SNR 0 dB 0/60 -> 43-48/60 on
      two proxy sets, clean unchanged, noise-only still empty)
      (`results/level-normalization-2027-01-01.md`)
- [x] Whistle range + decode normalization (2027-01-02): the
      brief promises hum/sing/whistle but the pitch track capped
      f0 at 1200 Hz, folding whistled notes (1-3 kHz) down an
      octave inconsistently (whistle proxy +19 st top-1 31/60,
      +24: 13/60). Widening the single track killed SNR 0 dB
      noise robustness (48/60 -> 0/60), so the wide range is a
      second hypothesis track fused by confidence only when it
      hears high fundamentals: fresh-set whistle +19 27 -> 45/60
      top-1, +24 9 -> 45/60, clean unchanged, gate never fires
      on sung/noisy hums. Native WAV decode now also caps at
      60 s and downsamples to 16 kHz like the ffmpeg path
      (`results/whistle-range-2027-01-02.md`)
- [x] Multi-source catalog merge (2026-12-31): `ingest.py --source
      --metadata --merge-into` with provenance/year tagging,
      cross-source exact + near-duplicate dropping, coverage by
      source/decade; `metadata_from_xlsx.py` converts a corpus index
      spreadsheet to the metadata sidecar. POP909 identified as the
      best second source (909 pop songs, labeled MELODY track, MIT);
      no commercially usable modern-pop corpus exists, so recency
      past ~2010 stays v2 (`results/catalog-merge-2026-12-31.md`)
- [x] Local API server: `POST /v1/identify-hum`, API-key auth,
      per-key usage counting, stdlib-only (`serve.py`, 2026-12-24)
- [x] Hosted shape (2026-12-30): per-key rate limiting (429 +
      `Retry-After`), daily quota counting successes only
      (reserve/refund), bounded identify concurrency (503 when
      saturated), persistent hashed usage log, `GET /v1/usage`,
      request ids, `Dockerfile`, `openapi.yaml`
      (`results/hosted-shape-2026-12-30.md`)
- [x] Non-WAV decoding: m4a/mp3/ogg/webm via ffmpeg (2026-12-26)
- [x] Extraction ensemble: gated coarse segmentation fused by
      scaled max-confidence (2026-12-27; corroboration-weighted
      selector tried 2026-12-28, failed fresh validation, not shipped)
- [x] Flat-vectorized init + binary fast path: warm load+init
      ~0.7s at 12,730 songs (2026-12-28)
- [ ] Hosted API: deployment, free tier, billing
