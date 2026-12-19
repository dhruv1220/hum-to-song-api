# Lead-track selection — 2026-12-19 (session 8)

Synthesized proxy + catalog audit only — NOT human hums, not the
kill-rule gate. But this session found the reference DB was largely
the wrong musical line, which the pooled proxy benchmark was
structurally unable to see.

## The bug

`extract_melody` picked the track with the most singable note-ons.
In Lakh clean_midi that is almost always a dense accompaniment track
(piano/guitar/strings), not the vocal line a person hums — even
though most files label the vocal line explicitly ("MELODY",
"Voice", "lyrics") and carry GM program numbers. The parser
discarded track names and program changes entirely. Ingest then
judged only that one track: if it failed the plausibility filter,
the song was dropped even when a clean MELODY track existed.

The pooled proxy benchmark could not catch this: its queries are
synthesized from the catalog reference itself, so humming the wrong
reference back at the matcher scores fine. Session 7's oracle
decomposition attributed the ceiling to extraction + ranking; a
large share was actually reference fidelity.

## Evidence (strided sample, 3,444 of 17,256 files; `exp_track_eval.py`)

Files with an explicitly named melody/vocal/lead/theme track: 1,044.

| metric | old (densest track) | new (candidate scoring) |
|---|---|---|
| pick = named melody track | 99/1,044 = 9.5% | 1,014/1,044 = 97.1% |
| first plausible pick = named | — | 978/1,040 = 94.0% |
| file yields a plausible melody | 925/3,444 = 26.9% | 3,285/3,444 = 95.4% |

Remaining misses are mostly arguably correct picks the weak ground
truth counts wrong (a "lyrics"/"Back Vox"/"CHOIR AAHS" track beating
"Lead Guitar"/"Lead Stgs").

## The fix

- Parser captures track/instrument names (meta 0x03/0x04) and first
  GM program per (track, channel).
- Candidate units are (track, channel) groups, scored by name
  (melody/vocal/lyrics/vox vs bass/piano/guitar/…), program family
  (voice/flute/sax vs bass/piano/guitar/strings/pad), monophony
  (notes per onset — a vocal line is ~1, accompaniment 2–4),
  stepwise motion on run-length-collapsed pitches, singable range,
  median pitch, collapsed length, and note density.
- Ingest takes the first plausible candidate in ranked order
  instead of judging only the single densest track.

## Catalog rebuild (full corpus, 17,256 files)

3,666 → **12,687 songs** (828 filtered, 3,390 exact-melody dupes,
312 near-dupes merged, 39 parse errors). Of the 3,415 song ids in
both catalogs, 2,706 (79%) now carry a different reference melody;
median reference length 367 → 254 notes (vocal lines are sparser
than accompaniment top-lines).

## Vocal-line cross-benchmark (`exp_vocal_benchmark.py`, n=150)

Query = synthesized hum (good/bad/offkey, hook+random excerpts)
from a file's named MELODY/Voice track — what a person would hum —
for songs present in BOTH catalogs, identified against each DB.
The new DB has 3.5× the distractors, which handicaps it.

| DB | top-1 | top-5 |
|---|---|---|
| old (3,666 accompaniment refs) | 13/150 = 8.7% | 16/150 = 10.7% |
| new (12,687 lead-track refs) | 61/150 = 40.7% | 75/150 = 50.0% |

By variant (new): good 76.7/85.0, bad 10.0/21.7, offkey 30.0/36.7.
Old DB good-variant top-1 was only 18.3% — even a perfect hum of
the vocal line usually missed, because the reference was a
different line. This is the number the human gate would have
resembled; the pooled proxy's 39.8% was measuring self-consistency.

Fresh self-consistent proxy on the new catalog (hook excerpts,
n=100, seed 20261219): top-1 52%, top-5 64% at 12,687 songs,
0.93 s/hum end-to-end including synthesis + extraction
(`results/catalog-benchmark-2026-12-19-hook.json`). Seed-DB proxy
unchanged at 76/78. The old identical-500 pooled set is retired as
a comparator: its queries were hummed from the old, wrong
references, so a drop there would be expected and meaningless.

## Next

- Human gate unchanged and still Dhruv-owned: ACRCloud trial signup
  + 50 human hums. It is now much more likely to be a fair test —
  and catalog coverage for the gate composition (pop/Bollywood/
  obscure in both catalogs) is 3.5× wider.
- Bad-variant accuracy (10% top-1) is now the clearest matcher
  ceiling on vocal-line queries; extraction quality on bad hums
  (session 7: similarity 0.72 vs 0.89 good) is the lever.
- Plausibility filter still rejects some named vocal lines
  (>600 notes, stepwise <0.65); revisit thresholds against the
  named-track set before loosening.
