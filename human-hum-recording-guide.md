# Human-hum benchmark — recording guide (the real gate)

Prepared Dec 12, 2026. Updated Dec 29, 2026: use the generated kit
in `gate-kit/` (RECORDING_CHECKLIST.md + pre-filled ground_truth.csv,
see `results/gate-kit-2026-12-29.md`) instead of picking songs by hand;
run `benchmark_human.py ... --preflight` before the real gate run. The synthesized-proxy benchmark is done
(results/proxy-benchmark-2026-12-12.md); it does NOT satisfy the kill
rule. The gate is: prototype vs ACRCloud on 50 human hums, top-1/top-5.

## Two blockers only Dhruv can clear

1. **ACRCloud trial signup** — 14-day trial needs an account in Dhruv's
   name; Muse will not create one. Approve signup (or create it and share
   API access via the secure flow) and the competitor run happens same day.
2. **Human hums** — pick a sourcing option:
   (a) Dhruv + Saloni record ~25 each over the weekend (~30 min total);
   (b) friends-and-family ask using this guide;
   (c) licensed/public humming dataset (license must be verified first).

## How to record (per hum)

- Phone voice recorder is fine. Quiet room, phone ~30cm away.
- Hum/sing/whistle the main hook for 10–15 seconds. No lyrics needed;
  "da da da" or humming both fine.
- Don't try to be perfect — the set needs good, bad, and off-key hums.
  If you drift or flub a note, keep going; don't re-record for polish.
- One file per song, named `NN-song-title.m4a` (or .wav).
- Note ground truth (title + artist) in the filename or a list.

## Composition (50 hums)

- ~20 pop, ~15 Bollywood/Indian film, ~15 obscure/deep cuts
- Mix of good / bad / off-key across the set
- Songs must be in BOTH catalogs for a fair matcher comparison:
  ACRCloud's (~1M songs) and ours. Our DB is now 3,666 catalog songs
  (Lakh MIDI, deduped) + 43 seed melodies (2026-12-17); hums outside
  it measure catalog coverage, not matcher quality, so prefer songs
  in the catalog/seed list for the matcher comparison.
- Caveat: seed Bollywood encodings are approximate (entered from memory,
  `verified=False`). Before the gate run, verify/correct them against
  reference recordings, or a miss may be our encoding, not the matcher.

## Scoring (unchanged from benchmark-plan-2026-12-11.md)

Harness ready (2026-12-17): put WAVs + `ground_truth.csv`
(file,title,artist,segment,quality) in a directory and run
`python3 benchmark_human.py hums/ hums/ground_truth.csv`. With
ACRCLOUD_HOST/ACCESS_KEY/ACCESS_SECRET env vars set from Dhruv's
trial, it runs the head-to-head and prints the kill-rule verdict;
without them it is prototype-only and labeled not-the-gate.

Per hum: ground truth, prototype top-5, ACRCloud top-5, top-1/top-5 hits;
reported by segment (pop / Bollywood / obscure) and quality
(good / bad / off-key). Kill rule: prototype top-1 must beat ACRCloud
top-1 on this human set, or stop before building the hosted API.
