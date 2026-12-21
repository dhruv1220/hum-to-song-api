# Exact LUT DP + pool 8000 + gram-beta 0.025 — 2026-12-21 (session 10)

## Why

Session 9 left latency at 1.29s/query (pool 4,000, 12,687-song
catalog) and bad-variant top-1 at 26.7% on the held-out vocal-line
proxy. Profiling (30 fresh-set queries, current segmentation) showed
the DP's piecewise pitch-cost evaluation (`np.select` over every cell)
was the dominant cost: reference intervals are integers, so for a
fixed query interval the pitch+octave+contour substitution cost is a
function of the integer reference interval alone.

## Change

- `_pitch_lut(qi, lo, hi)`: per-query-interval lookup table over the
  integer reference-interval range; the vectorized DP gathers from it
  instead of evaluating the piecewise cost per cell. Rhythm term
  unchanged. **Exact**: max |cost diff| vs the previous implementation
  was 0.0 over 30 queries × 4,000-song pools, and a unit test pins the
  LUT to `_sub_cost` for every integer reference interval in
  [-30, 30] across fractional/octave/flip query intervals.
- DP latency at pool 4,000: **1.46s → 0.33s/query** (4.4×). Float32
  (0.28s, max diff 4.8e-4), chunk 512/1024, and gather-based chunk
  construction were measured and not shipped — exactness and the
  simple chunk-256 loop won.
- The headroom funds **pool 4,000 → 8,000** and a re-tuned
  **GRAM_BETA 0.05 → 0.025** (below).

## Pool / beta evidence

DP costs against all 12,730 songs were computed once per query and
cached (`exp_pool_all.py`), then pool size × beta evaluated offline.
Sets: fresh held-out vocal-line proxy (n=150, current segmentation)
and tuning vocal-line proxy (n=150, cached extracted notes from
2026-12-20). Pool-4000/beta-0.05 reproduces the shipped numbers
exactly (fresh 55.3/58.7, tuning 42.0/54.0 top-1/top-5 %), validating
the cache.

| config | fresh ALL | fresh bad | tuning ALL | combined ALL |
|---|---|---|---|---|
| pool 4000, beta 0.05 (was) | 55.3/58.7 | 26.7/28.3 | 42.0/54.0 | 48.7/56.3 |
| pool 8000, beta 0.05 | 56.7/64.0 | 30.0/38.3 | 43.3/55.3 | 50.0/59.7 |
| pool 8000, beta 0.025 (shipped) | 58.7/66.0 | 31.7/43.3 | 45.3/56.7 | 52.0/61.3 |
| exhaustive, beta 0.025 | 58.7/66.7 | 31.7/43.3 | 45.3/56.7 | 52.0/61.7 |
| exhaustive, beta 0 | 60.7/66.0 | 35.0/43.3 | 45.3/55.3 | 53.0/60.7 |

Pool 8000 ≈ exhaustive (one fresh top-5 query differs), so the cap
stays for catalog growth. Beta 0.025 beats 0.05 on both sets; beta 0
trades +1.0 combined top-1 for −1.3 top-5 and leaves zero-gram
impostors unpenalized as the catalog grows, so 0.025 stands.
Length-penalty alpha ≠ 0 and alternative bonus shapes (sqrt, capped
log, query-length-scaled) were all worse. Two tuning queries have
zero extracted intervals and count as misses in every config.

End-to-end verification of the shipped config on the fresh set is in
`results/lut-e2e-2026-12-21.log`.

## Still open

- Human gate unchanged: 50 human hums vs ACRCloud trial (needs
  Dhruv's signup + recordings). All numbers above are synthesized
  proxy, not human hums.
- Gram scoring followed the same session: index frozen as
  (postings array, IDF weight) per gram, scoring via `np.bincount`
  instead of ~236k dict updates/query — 0.031s -> 0.008s/query,
  bit-identical scores/pools, identify 0.81s -> 0.72s/query on the
  fresh set with identical top-1/top-5. Matcher init (gram index
  build) is still ~13s at 12.7k songs; that matters for a hosted
  API cold start, not for the gate.
