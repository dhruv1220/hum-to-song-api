# Matcher cold start: vectorized init — 2026-12-22 (session 11)

## Why

`Matcher.__init__` at 12,730 songs took ~10-13s (10.0s measured this
session before the change; ~13s in the 2026-12-21 log), all Python
loops over ~2.4M catalog notes: `_ngrams` ~6.4s and
`_collapse`/`_features` ~7.3s under cProfile. That is the hosted
API's cold start (and every CLI/benchmark invocation).

## Change

- `_ref_features(notes)`: collapsed intervals/rhythms via numpy
  (run-start mask + `np.add.reduceat` for merged durations), replacing
  per-song `_collapse` + `_features` loops in `__init__`. The Python
  versions stay as the reference implementation; a unit test pins
  them together on randomized songs.
- `_gram_codes(r_int)` / `_decode_gram(code)`: grams pack into one
  int64 (tag + 10-bit offset interval fields / 3-bit contour
  buckets), so the index builds with per-song `np.unique` and one
  global stable sort instead of ~2M set/dict operations. A unit test
  pins decoded codes against `Matcher._ngrams` on randomized
  intervals. Query-side `_ngrams` is unchanged (one query is small).
- `load_catalog`: `tuple(map(tuple, row["notes"]))` instead of a
  Python generator converting 2.4M pairs (JSON numbers are already
  int/float).

## Evidence

Same machine, 12,730-song catalog, before -> after:

- Matcher init: 10.0s -> **3.4s**
- Catalog load: ~3.7s -> ~3.3s
- Load + init total: ~13.7s -> **~6.8s**

Index identity: 24,145 distinct grams and 2,094,222 total postings
before and after (exact counts), same IDF weights by construction;
identify results are unchanged apart from the separate
REF_SKIP_COST change shipped the same session
(`results/skip-gap-2026-12-22.md`). 45 tests green (3 new).

Remaining cold start is dominated by JSON parsing of the 2.4M-note
catalog (~3.3s). A binary catalog format would cut that further;
deferred until the hosted API shape is decided — the human-hum gate
comes first.
