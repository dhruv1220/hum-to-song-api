# Binary catalog format + identify.py catalog search — 2026-12-23 (session 12)

## Why

Cold start after session 11: load ~3.3s (JSON parse of 12,687
songs / 3.3M notes) + Matcher init ~3.4s. JSON was half the total,
and `identify.py` searched only the 43-song seed DB — the demo
path never touched the catalog at all.

## Change

- `humto/catalog.py`: `save_catalog_binary()` writes flat arrays
  (ids/titles/segments, note offsets, int16 midis, float64 beats —
  exact) to a `.npz`; `load_catalog()` dispatches on extension.
  The loader zips all note pairs once at C speed and slices tuples
  per song (per-song Python pair building measured ~2s).
- `ingest.py` writes the `.npz` sibling next to the `.jsonl`.
- `identify.py` searches seed + catalog (`data/catalog.npz`
  preferred, else `.jsonl`; `--catalog PATH|none`).

## Evidence

Same machine, 12,687-song catalog:

- JSON load 3.55s -> binary load 0.89–1.52s (warm ~0.9s)
- Loaded songs bit-identical (`json == binary`, all 12,687)
- Matcher init 2.95s, index 24,145 grams (unchanged)
- `identify.py` end-to-end on a synthesized bad-variant hum: 4.7s
  wall including extraction and full-catalog search
- File size 52MB binary vs 43MB JSONL (uncompressed for load
  speed; compressed variant measured 4.7MB at ~1.1–1.6s load —
  available later if distribution size matters)

47 tests green (1 new: binary roundtrip exact, incl. empty-notes
song). Catalog data itself is not committed (Lakh-derived).
