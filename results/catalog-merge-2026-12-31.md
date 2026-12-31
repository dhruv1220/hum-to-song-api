# Catalog recency: multi-source merge (2026-12-31, session 20)

Gate status unchanged: human 50-hum benchmark still waits on Dhruv's
ACRCloud trial signup + recordings. This session took the named next
lever (catalog recency) as far as it goes without that gate.

## Source research (what could add modern songs)

| Corpus | Size | Lead melody? | License | Verdict |
|---|---|---|---|---|
| Lakh clean_midi (current) | 12,687 kept | heuristic extraction | CC-BY 4.0 | skews pre-2005 |
| POP909 (music-x-lab) | 909 pop songs, 1950s–~2010, 462 artists | **labeled MELODY track** | MIT repo; paper CC-BY 4.0 | **best second source** — labeled vocal melody beats heuristic extraction; adds Asian-pop coverage; still ends ~2010 |
| MetaMIDI (MMD) | ~436k files w/ metadata | no | research / non-commercial | skip — license blocks a paid API |
| ADL Piano MIDI | ~11k | piano arrangements | CC-BY 4.0 (commercial unclear) | possible later; lead extraction from piano texture is the hard case |
| GiantMIDI-Piano | 10k+ classical-leaning | no | CC-BY 4.0 | wrong repertoire |
| Tegridy / Discover / Godzilla | millions, web-scraped | no | CC BY-NC-SA / unclear | skip — non-commercial or unlicensed |

Honest conclusion: there is no clean, commercially usable
modern-Western-pop MIDI corpus. POP909 is worth ingesting anyway
(labeled melody quality + coverage), but catalog recency past ~2010
stays a v2 problem (licensed audio melody extraction), exactly as
the product brief scoped it. Bollywood likewise still has no open
licensed corpus (session 18 finding stands).

## Shipped

- `ingest.py`: multi-source merge. Rows carry `source` provenance
  and optional `year`; `--metadata` sidecar CSV
  (`path,title,artist,year`) for opaque-folder corpora;
  `--merge-into existing.jsonl` merges with existing-wins rules:
  exact collapsed-interval duplicates dropped (transposition-proof),
  same-(artist,title) near-duplicates dropped at the established
  trigram-Jaccard ≥ 0.5 gate, different arrangements kept, id
  collisions suffixed `--<source>`, in-place merge writes a
  `.bak-merge` backup. Stats now include `catalog_coverage`:
  counts by source and by decade.
- `metadata_from_xlsx.py`: stdlib-only xlsx reader converting a
  corpus index spreadsheet (POP909's `index.xlsx`) to the metadata
  CSV, with id→path templating and spreadsheet-year normalization.
- Tests: 13 new (`tests/test_ingest_merge.py`,
  `tests/test_metadata_xlsx.py`), synthetic fixtures only.
  Suite 84 → 97, all green.

## Evidence

- Baseline coverage of the live catalog: 12,687 songs, source
  unknown (pre-provenance rows), 0 with year — recency was
  unmeasurable before this change; new ingests are tagged.
- Merge at catalog scale: 909 transposed copies of existing songs
  merged against the 12,687-row catalog in 0.97s, all 909 correctly
  dropped as exact duplicates, 0 added.
- End-to-end: synthetic numbered-folder corpus + metadata sidecar +
  merge-into produced the merged JSONL and binary sibling with
  provenance/year intact; transposed copy of an existing song
  dropped.

## Blocked / next

- POP909 itself was NOT ingested: the cloned dataset tripped an
  execution-risk check on download, so its files were deleted
  unprocessed pending Dhruv's explicit go-ahead to process that
  download. Once approved, ingestion is one command:
  `metadata_from_xlsx.py` on its index, then
  `ingest.py ... --source pop909 --metadata ... --merge-into
  data/catalog.jsonl --out data/catalog.jsonl`, then re-run the
  proxy benchmark to confirm no accuracy regression from +909 songs.
- The real gate remains Dhruv's ~30 min: ACRCloud trial signup +
  record the gate-kit checklist. No deployment/billing until it
  passes (kill rule).
