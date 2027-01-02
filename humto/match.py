"""Melody matching: interval-sequence alignment.

A hum is transposed, tempo-shifted, and imperfect, so we match on
pitch *intervals* (semitone differences, key-invariant) plus duration
ratios (tempo-invariant), aligned with an edit-distance DP that is local
in the reference (the hum is usually an excerpt) and global in the query.

Cost model, tuned for how people actually hum:
- exact interval: 0
- off by one semitone: cheap (drift / off-key singing)
- octave-displaced interval: cheap-ish (hummer or tracker octave jump)
- contour flip (up vs down): expensive
- dropped reference note: cheap (REF_SKIP_COST); extra hum note: GAP_COST

Both sides are run-length collapsed before feature extraction:
consecutive same-pitch notes merge into one note with summed duration.
Catalog melodies are ~40% repeated-note intervals, but pitch
segmentation merges re-articulated repeats in a hum almost always
(measured 2026-12-14: 7 repeat intervals in 2,472 extracted query
intervals), so uncollapsed references and queries live in different
representations — every pre-filter gram containing a repeat is
unmatchable, and the DP pays repeat-skip + rhythm-mismatch costs on
the true song. Collapsing makes matching invariant to whether repeats
were split, at the cost of repeat-count detail (run duration retains
most of it). Validation on identical cached proxy queries, catalog
scale: pool recall 58% -> 72% (hook excerpts) / 60% -> 71% (random),
combined top-1 26.0% -> 28.4%, top-5 34.0% -> 39.2%.

Query intervals are fractional (2026-12-20): extracted notes carry
cents_off, and quantizing to semitones turns a 40-cent singing error
into a full +-1 interval error, indistinguishable from an impostor a
whole semitone off. The substitution cost is therefore a continuous
extension of the discrete table (quadratic within one semitone, so
near-exact intervals are much cheaper than half-semitone ones; exact
at integer deviations, so in-tune queries score as before). On the
vocal-line proxy benchmark (n=150, 12.7k catalog) this took bad-hum
top-1 10.0% -> 23.3% candidate-restricted, offkey 30.0% -> 46.7%
(end-to-end in results/fractional-intervals-2026-12-20.md). The gram
pre-filter likewise scores floor/ceil variants of ambiguous
fractional intervals at half weight (pool recall@4000 80.7% -> 84.0%).

The DP row is vectorized with numpy: the skip-reference chain
cur[j] = min(base[j], cur[j-1] + skip_cost[j]) is a cumulative minimum
once skip costs are prefix-summed, so each query interval is one pass
over the reference instead of a Python loop per cell. align_cost() is
the plain-Python reference implementation; the test suite pins the
vectorized path to it on randomized inputs.

Reference intervals are integers, so for a fixed query interval the
pitch+octave+contour part of the substitution cost is a function of
the reference interval alone: the vectorized DP precomputes it as a
lookup table over the integer interval range instead of evaluating
the piecewise cost on every cell (2026-12-21). Exact -- bit-identical
costs on the benchmark pool -- and ~4.4x faster end-to-end DP
(1.46s -> 0.33s/query at pool 4,000, 12.7k catalog;
results/latency-lut-2026-12-21.md).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .melodies import Song
from .pitch import Note

GAP_COST = 1.3  # dropping a query interval; tuned on 200-hum proxy, 2026-12-12
# Skipping a *reference* interval is far cheaper than dropping a query
# interval (2026-12-22): the two were conflated in GAP_COST since the
# first tuning, and every later gap sweep scaled both together
# (gapboth x0.5: combined top-1 166 -> 157/300 candidate-restricted).
# Scaling only the reference skip, 1.3 -> 0.45, took the vocal-line
# proxy (fresh held-out + tuning, n=300, gram pool 400 + true) top-1
# 166 -> 178 and top-5 196 -> 205, bad-variant top-1 36 -> 44/120 --
# the largest single ranking gain since fractional intervals. A hum
# drops/merges reference notes constantly (extraction merges repeats,
# singers simplify), so the true alignment skips reference intervals
# all through the excerpt; impostors gain less because their fit was
# already buying cheap substitutions. Rarity-weighting the skip cost
# (idf of the skipped interval) reached the same place and added
# nothing on top of the uniform cheap skip, so the uniform cost ships
# (results/skip-gap-2026-12-22.md).
REF_SKIP_COST = 0.45
REPEAT_GAP_COST = 0.15  # skipping a repeated-note interval (interval == 0)
# Octave-displacement surcharge. Raised 0.35 -> 0.7 on 2026-12-15: in
# collapsed space an octave-displaced interval is more often an impostor
# fitting by luck than a hummer/tracker octave jump. Pooled over the
# Dec-14 cached queries + fresh held-out proxy cases (n=500, catalog
# scale), together with GRAM_BETA below: top-1 30.2% -> 30.6%,
# top-5 42.6% -> 44.2% (results/ranking-2026-12-15.md).
# Raised again 0.7 -> 1.2 on 2026-12-17: sweep on the same 500 queries
# (top-50+true candidate sets, deduped catalog) is monotone
# 0.0/0.35/0.7/1.2 -> top-5 43.6/45.4/46.2/47.0%, plateauing at 1.5;
# 1.2 is the conservative point on the plateau
# (results/tolerant-grams-2026-12-17.md).
OCTAVE_COST = 1.2
# Rhythm (log2 duration-ratio) mismatch weight. Swept 2026-12-18 on
# the identical 500 cached proxy queries (top-60+true candidates):
# 0.0/0.1/0.2/0.32/0.35/0.5 -> top-1 32.6/37.0/39.2/40.2/40.0/39.6%,
# but end-to-end at 0.3 top-1 was flat (39.8%) and top-5 fell
# 47.6% -> 46.0%, so 0.2 stands -- synthesized hums keep MIDI rhythm
# far better than humans, and the candidate-restricted gain did not
# survive full ranking (results/query-clean-2026-12-18.md). Named
# constant so the next sweep is one line, not three hard-codes.
RHYTHM_WEIGHT = 0.2


@dataclass
class Match:
    song: Song
    cost: float  # total alignment cost
    cost_per_interval: float
    confidence: float  # softmax P(this candidate is the song), proxy-calibrated
    # Ranking score: cost_per_interval, plus a reference-length penalty
    # (Matcher.LENGTH_PENALTY, currently 0), minus a gram-overlap bonus
    # at catalog scale (Matcher.GRAM_BETA). Equals cost_per_interval on
    # small DBs.
    score: float = 0.0


def _features(midis: list[int], durations: list[float]) -> tuple[list[int], list[float]]:
    intervals = [midis[i + 1] - midis[i] for i in range(len(midis) - 1)]
    rhythms = []
    for i in range(len(durations) - 1):
        r = math.log2(max(durations[i + 1], 1e-3) / max(durations[i], 1e-3))
        rhythms.append(max(-2.0, min(2.0, r)))
    return intervals, rhythms


def _collapse(midis: list[int], durations: list[float]) -> tuple[list[int], list[float]]:
    """Run-length compress consecutive same-pitch notes, summing durations."""
    out_m: list[int] = []
    out_d: list[float] = []
    for m, d in zip(midis, durations):
        if out_m and out_m[-1] == m:
            out_d[-1] += d
        else:
            out_m.append(m)
            out_d.append(d)
    return out_m, out_d


def _pitch_cost(ad: float) -> float:
    """Substitution cost for an interval deviation of ad semitones.

    Continuous extension of the discrete table tuned 2026-12-12
    (0 / 0.3 / 0.9 / 1.4+0.1*ad at ad = 0 / 1 / 2 / >=3): quadratic
    within one semitone (a 0.4-off interval from a sharp note is far
    stronger evidence than a 1.0-off impostor interval), piecewise
    linear beyond, exact at every integer ad.
    """
    if ad <= 1:
        return 0.3 * ad * ad
    if ad <= 2:
        return 0.3 + 0.6 * (ad - 1)
    if ad <= 3:
        return 0.9 + 0.8 * (ad - 2)
    return 1.7 + 0.1 * min(ad - 3, 3)


def _pitch_lut(q_int: float, lo: int, hi: int) -> np.ndarray:
    """Pitch+octave+contour substitution cost for integer ref intervals.

    Entry k is the cost of aligning query interval q_int against
    reference interval lo + k, exactly as _sub_cost computes it (the
    rhythm term is added separately in the DP). Reference intervals
    are integers spanning a small range, so this table replaces a
    piecewise-cost evaluation on every DP cell with one fancy-index
    gather; costs are bit-identical (2026-12-21, see module docstring).
    """
    rs = np.arange(lo, hi + 1)
    d = q_int - rs
    d_oct = d - 12 * np.round(d / 12)
    ad = np.abs(d_oct)
    pitch = np.array([_pitch_cost(float(a)) for a in ad])
    pitch = pitch + np.where(np.abs(d - d_oct) > 6, OCTAVE_COST, 0.0)
    if abs(q_int) > 0.5:
        flip = (rs != 0) & ((q_int > 0) != (rs > 0)) & (ad > 2)
        pitch = pitch + np.where(flip, 0.5, 0.0)
    return pitch


def _sub_cost(q_int: float, r_int: int, q_rhy: float, r_rhy: float) -> float:
    d = q_int - r_int
    d_oct = d - 12 * round(d / 12)
    ad = abs(d_oct)
    pitch_cost = _pitch_cost(ad)
    if abs(d - d_oct) > 6:
        pitch_cost += OCTAVE_COST  # octave displacement is forgiven, not free
    if abs(q_int) > 0.5 and r_int != 0 and (q_int > 0) != (r_int > 0) and ad > 2:
        pitch_cost += 0.5  # contour flip
    rhythm_cost = RHYTHM_WEIGHT * min(abs(q_rhy - r_rhy), 1.5)
    return pitch_cost + rhythm_cost


def _query_features(notes: list[Note]) -> tuple[list[float], list[float], list[int]]:
    """Query notes -> (fractional intervals, rhythms, quantized intervals).

    Collapse runs of the same quantized pitch (duration-weighted mean
    fractional pitch, so a run sung 30 cents sharp stays 30 cents
    sharp), then interval/rhythm features. Quantized intervals feed
    the gram pre-filter; fractional intervals feed the DP.
    """
    q_midis: list[int] = []
    f_midis: list[float] = []
    durs: list[float] = []
    for n in notes:
        f = n.midi + n.cents_off / 100.0
        if q_midis and q_midis[-1] == n.midi:
            f_midis[-1] = (f_midis[-1] * durs[-1] + f * n.duration) / (
                durs[-1] + n.duration)
            durs[-1] += n.duration
        else:
            q_midis.append(n.midi)
            f_midis.append(f)
            durs.append(n.duration)
    q_int_f = [f_midis[i + 1] - f_midis[i] for i in range(len(f_midis) - 1)]
    q_int_q, q_rhy = _features(q_midis, durs)
    return q_int_f, q_rhy, q_int_q


def _variant_grams(q_int_f: list[float], band: float = 0.35) -> set[tuple]:
    """Exact grams over plausible integer readings of fractional intervals.

    An interval of 2.6 quantizes to 3, but the sung interval may well
    be a sharp 2; when the fractional part is ambiguous (within
    `band` of a half-semitone) both floor and ceil readings generate
    grams. Scored at half weight in _gram_scores: pool recall@4000
    on the vocal-line proxy 80.7% -> 84.0% (bad 71.7% -> 78.3%),
    good unchanged, +~9ms/query (2026-12-20).
    """
    plaus: list[tuple[int, ...]] = []
    for v in q_int_f:
        lo = math.floor(v)
        frac = v - lo
        if frac < band or frac > 1 - band:
            plaus.append((int(round(v)),))
        else:
            plaus.append((lo, lo + 1))
    grams: set[tuple] = set()
    for n in (2, 3):
        for i in range(len(plaus) - n + 1):
            for combo in itertools.product(*plaus[i:i + n]):
                grams.add(("e",) + combo)
    return grams


def _longest_tolerant_run(q_int: list[float], r_int: np.ndarray,
                          tol: float = 0.6) -> int:
    """Longest contiguous run where |query interval - ref interval| <= tol.

    Used as an impostor penalty, counter-intuitively: at catalog scale
    the top impostor usually fits one generic passage (a scale or
    arpeggio figure shared by hundreds of songs) near-exactly, while
    the true song's alignment carries the hum's errors, so the true
    song's longest near-exact run is *shorter* than the impostor's
    (true better in only 16% of top-1 misses, 2026-12-24). Penalizing
    run length in the top-50 re-rank took two fresh vocal-line proxy
    sets (n=300) top-1/top-5 187/205 -> 190/207, good hums untouched,
    gains in bad/offkey (results/rerank-2026-12-24.md).
    """
    if not len(q_int) or not len(r_int):
        return 0
    match = np.abs(np.asarray(q_int)[:, None] - r_int[None, :]) <= tol
    best = 0
    run = np.zeros(match.shape[1], dtype=np.int64)
    for i in range(match.shape[0]):
        prev = np.concatenate(([0], run[:-1]))
        run = np.where(match[i], prev + 1, 0)
        best = max(best, int(run.max()))
    return best


def align_cost(q_int: list[float], q_rhy: list[float], r_int: list[int], r_rhy: list[float]) -> float:
    """Min cost of aligning the whole query to a contiguous reference span.

    Plain-Python reference implementation (see _align_cost_np for the
    vectorized equivalent used by Matcher).
    """
    m, n = len(q_int), len(r_int)
    if m == 0:
        return float("inf")
    if n == 0:
        return GAP_COST * m
    prev = [0.0] * (n + 1)  # dp[0][j] = 0: excerpt may start anywhere
    for i in range(1, m + 1):
        cur = [GAP_COST * i] + [0.0] * n
        for j in range(1, n + 1):
            sub = prev[j - 1] + _sub_cost(q_int[i - 1], r_int[j - 1], q_rhy[i - 1], r_rhy[j - 1])
            # Extra note in the hum; cheap if it's a re-articulated repeat.
            drop_query = prev[j] + (REPEAT_GAP_COST if abs(q_int[i - 1]) < 0.5 else GAP_COST)
            # Note the hummer dropped; cheap if it's a repeat the hum merged.
            skip_ref = cur[j - 1] + (REPEAT_GAP_COST if r_int[j - 1] == 0
                                     else REF_SKIP_COST)
            cur[j] = min(sub, drop_query, skip_ref)
        prev = cur
    return min(prev)


class _RefArrays:
    """Precomputed numpy form of one reference melody for the DP."""

    __slots__ = ("r_int", "r_rhy", "prefix_skip", "r_min", "r_max")

    def __init__(self, r_int: list[int], r_rhy: list[float]):
        self.r_int = np.asarray(r_int, dtype=np.int64)
        self.r_rhy = np.asarray(r_rhy, dtype=np.float64)
        self.r_min = int(self.r_int.min()) if len(self.r_int) else 0
        self.r_max = int(self.r_int.max()) if len(self.r_int) else 0
        skip = np.where(self.r_int == 0, REPEAT_GAP_COST, REF_SKIP_COST)
        # prefix_skip[j] = cost of skipping the first j reference intervals
        self.prefix_skip = np.concatenate(([0.0], np.cumsum(skip)))

    @classmethod
    def _from_views(cls, r_int, r_rhy, prefix_skip, r_min, r_max):
        """Ref whose arrays are views into Matcher's flat buffers."""
        self = cls.__new__(cls)
        self.r_int, self.r_rhy = r_int, r_rhy
        self.prefix_skip = prefix_skip
        self.r_min, self.r_max = r_min, r_max
        return self


def _align_cost_np(q_int: list[float], q_rhy: list[float], ref: _RefArrays) -> float:
    """Vectorized align_cost; must agree with the reference exactly."""
    m = len(q_int)
    n = len(ref.r_int)
    if m == 0:
        return float("inf")
    if n == 0:
        return GAP_COST * m
    r_int, r_rhy, prefix_skip = ref.r_int, ref.r_rhy, ref.prefix_skip
    lo = min(ref.r_min, 0)
    r_shift = r_int - lo
    luts = [_pitch_lut(qi, lo, max(ref.r_max, 0)) for qi in q_int]
    prev = np.zeros(n + 1)  # dp[0][j] = 0: excerpt may start anywhere
    for i in range(m):
        qi, qr = q_int[i], q_rhy[i]
        sub = luts[i][r_shift] + RHYTHM_WEIGHT * np.minimum(
            np.abs(qr - r_rhy), 1.5)
        # Extra note in the hum; cheap if it's a re-articulated repeat.
        drop_cost = REPEAT_GAP_COST if abs(qi) < 0.5 else GAP_COST
        base = np.empty(n + 1)
        base[0] = GAP_COST * (i + 1)
        base[1:] = np.minimum(prev[:-1] + sub, prev[1:] + drop_cost)
        # Skip-reference chain: cur[j] = min(base[j], cur[j-1] + skip[j])
        #   = prefix_skip[j] + min_{k<=j} (base[k] - prefix_skip[k])
        prev = prefix_skip + np.minimum.accumulate(base - prefix_skip)
    return float(prev.min())


def _align_costs_batched(q_int: list[float], q_rhy: list[float],
                         refs: list[_RefArrays]) -> list[float]:
    """_align_cost_np for many references at once, length-bucketed.

    References are sorted by length and processed in chunks of 256,
    zero-padded to the chunk's max length (padding is free to skip and
    cannot be substituted into). Same DP, one numpy pass per query
    interval per chunk instead of per reference: ~0.15s vs ~0.7s per
    query over a 1,000-song pool at catalog scale (2026-12-15). The
    test suite pins it to align_cost() on randomized inputs, including
    empty references. Substitution pitch costs come from _pitch_lut
    (2026-12-21): exact, ~4.4x faster at pool 4,000.
    """
    m = len(q_int)
    if m == 0:
        return [float("inf")] * len(refs)
    # LUT range covers every reference interval plus 0 (the padding
    # value, whose cost is overwritten with inf below).
    lo = min([0] + [r.r_min for r in refs])
    hi = max([0] + [r.r_max for r in refs])
    luts = [_pitch_lut(qi, lo, hi) for qi in q_int]
    order = sorted(range(len(refs)), key=lambda i: len(refs[i].r_int))
    out = [0.0] * len(refs)
    for c0 in range(0, len(order), 256):
        chunk = order[c0:c0 + 256]
        width = max(1, max(len(refs[i].r_int) for i in chunk))
        r_int = np.zeros((len(chunk), width), dtype=np.int64)
        r_rhy = np.zeros((len(chunk), width))
        prefix_skip = np.zeros((len(chunk), width + 1))
        lens = np.zeros(len(chunk), dtype=np.int64)
        for row, idx in enumerate(chunk):
            ref = refs[idx]
            n = len(ref.r_int)
            lens[row] = n
            r_int[row, :n] = ref.r_int
            r_rhy[row, :n] = ref.r_rhy
            prefix_skip[row, :n + 1] = ref.prefix_skip
            prefix_skip[row, n + 1:] = ref.prefix_skip[n]  # padding: free skip
        pad = np.arange(width)[None, :] >= lens[:, None]
        r_shift = r_int - lo
        prev = np.zeros((len(chunk), width + 1))
        for i in range(m):
            qi, qr = q_int[i], q_rhy[i]
            sub = luts[i][r_shift] + RHYTHM_WEIGHT * np.minimum(
                np.abs(qr - r_rhy), 1.5)
            sub[pad] = np.inf  # cannot align a query interval into padding
            drop_cost = REPEAT_GAP_COST if abs(qi) < 0.5 else GAP_COST
            base = np.empty((len(chunk), width + 1))
            base[:, 0] = GAP_COST * (i + 1)
            base[:, 1:] = np.minimum(prev[:, :-1] + sub, prev[:, 1:] + drop_cost)
            prev = prefix_skip + np.minimum.accumulate(base - prefix_skip, axis=1)
        costs = prev.min(axis=1)
        for row, idx in enumerate(chunk):
            # Empty reference: align_cost charges GAP_COST per interval;
            # the padded DP would let repeat drops in cheaper.
            out[idx] = GAP_COST * m if lens[row] == 0 else float(costs[row])
    return out


# Pairwise-logistic residual re-rank coefficients (raw feature units),
# trained 2026-12-26 on three cached vocal-line proxy sets (seeds
# 20261229/30/31, n=447; lambda by leave-one-set-out, LOSO top-1/top-5
# 290/319 vs shipped-key 286/318) and validated once on two fresh sets
# (seeds 20261232/33, n=297): head top-1/top-5 192/219 -> 196/224.
# Sessions 13/14 logreg overfit at n=300; the residual form (learned
# correction on top of the shipped key, not a replacement score) at
# n=447 generalized. Largest terms: reward mean |deviation| and
# near-substitution fraction (true alignments carry larger, coherent
# errors -- the impostor fits cleaner), penalize rhythm mismatch per
# substitution and reward larger aligned reference intervals.
# Proxy-fitted: refit on the human-hum gate set
# (results/rerank-residual-2026-12-26.md).
RESIDUAL_COEFS = {
    "sub_frac": -0.012938, "drop_frac": 0.012938,
    "skip_per_m": 0.073166, "span_per_m": 0.031148,
    "mean_abs_dev": -0.183167, "frac_sub_near": -0.113904,
    "frac_sub_bad": 0.029497, "dev_coherence": 0.029245,
    "mean_sub_cost": 0.122759, "rhythm_per_sub": 0.417263,
    "sub_cost_share": -0.008090, "skip_cost_share": -0.112001,
    "mean_abs_ref_int": -0.019478, "octave_frac": -0.433341,
    "flip_frac": 0.084394, "head_tail_drop_frac": -0.055161,
    "signed_dev_mean": 0.030957,
}


def _sub_run_fracs(q_int: list[float], q_rhy: list[float],
                   refs: list[_RefArrays]) -> list[float]:
    return _head_alignment(q_int, q_rhy, refs)[0]


def _head_alignment(q_int: list[float], q_rhy: list[float],
                    refs: list[_RefArrays]
                    ) -> tuple[list[float], list[float]]:
    """(sub-run fractions, residual re-rank terms) per reference.

    Longest run of consecutive substitutions in the optimal alignment,
    as a fraction of query length, plus the RESIDUAL_COEFS dot product
    over alignment-path features from the same backtrace.

    Same DP as _align_costs_batched (padded chunks), but every row is
    kept so the optimal path can be backtraced (ties prefer
    substitution, then query-drop, then reference-skip). Used as an
    impostor penalty alongside _longest_tolerant_run: an impostor
    typically aligns one generic passage with zero edits, while the
    true alignment is interrupted by the hum's dropped/merged notes,
    so the true song's longest uninterrupted substitution run is
    *shorter* (true better in only 14% of top-1 misses where it was
    in the top-50, 2026-12-25). Penalizing it in the top-50 re-rank
    (Matcher.SUBRUN_PENALTY) took three fresh vocal-line proxy sets
    (n=447) top-1/top-5 284/315 -> 286/318, good hums untouched
    (results/align-rerank-2026-12-25.md). Batched over the re-rank
    head, so it costs milliseconds per query, not a DP per candidate.
    """
    m = len(q_int)
    if m == 0:
        return [0.0] * len(refs), [0.0] * len(refs)
    lo = min([0] + [r.r_min for r in refs])
    hi = max([0] + [r.r_max for r in refs])
    luts = [_pitch_lut(qi, lo, hi) for qi in q_int]
    drop_costs = [REPEAT_GAP_COST if abs(qi) < 0.5 else GAP_COST
                  for qi in q_int]
    out = [0.0] * len(refs)
    residuals = [0.0] * len(refs)
    for c0 in range(0, len(refs), 64):
        chunk = refs[c0:c0 + 64]
        width = max(1, max(len(r.r_int) for r in chunk))
        r_int = np.zeros((len(chunk), width), dtype=np.int64)
        r_rhy = np.zeros((len(chunk), width))
        prefix_skip = np.zeros((len(chunk), width + 1))
        lens = np.zeros(len(chunk), dtype=np.int64)
        for row, ref in enumerate(chunk):
            n = len(ref.r_int)
            lens[row] = n
            r_int[row, :n] = ref.r_int
            r_rhy[row, :n] = ref.r_rhy
            prefix_skip[row, :n + 1] = ref.prefix_skip
            prefix_skip[row, n + 1:] = ref.prefix_skip[n]
        pad = np.arange(width)[None, :] >= lens[:, None]
        r_shift = r_int - lo
        rows = np.zeros((m + 1, len(chunk), width + 1))
        subs = np.empty((m, len(chunk), width))
        for i in range(m):
            sub = luts[i][r_shift] + RHYTHM_WEIGHT * np.minimum(
                np.abs(q_rhy[i] - r_rhy), 1.5)
            sub[pad] = np.inf
            subs[i] = sub
            base = np.empty((len(chunk), width + 1))
            base[:, 0] = GAP_COST * (i + 1)
            base[:, 1:] = np.minimum(rows[i, :, :-1] + sub,
                                     rows[i, :, 1:] + drop_costs[i])
            rows[i + 1] = prefix_skip + np.minimum.accumulate(
                base - prefix_skip, axis=1)
        for row, ref in enumerate(chunk):
            n = int(lens[row])
            if n == 0:
                continue
            j = int(np.argmin(rows[m, row, :n + 1]))
            j_end = j
            total = float(rows[m, row, j])
            i, best, run = m, 0, 0
            sub_ops: list[tuple[int, int]] = []
            n_drop = n_skip = 0
            skip_cost_total = 0.0
            while i > 0:
                cur = rows[i, row, j]
                if j > 0 and abs(cur - (rows[i - 1, row, j - 1]
                                        + subs[i - 1, row, j - 1])) < 1e-9:
                    run += 1
                    best = max(best, run)
                    sub_ops.append((i - 1, j - 1))
                    i -= 1
                    j -= 1
                elif abs(cur - (rows[i - 1, row, j]
                                + drop_costs[i - 1])) < 1e-9:
                    run = 0
                    n_drop += 1
                    i -= 1
                elif j > 0:  # reference skip
                    run = 0
                    n_skip += 1
                    skip_cost_total += (REPEAT_GAP_COST
                                        if int(ref.r_int[j - 1]) == 0
                                        else REF_SKIP_COST)
                    j -= 1
                else:
                    run = 0
                    n_drop += 1
                    i -= 1
            out[c0 + row] = best / m
            residuals[c0 + row] = _residual_term(
                q_int, q_rhy, ref, sub_ops, n_drop, n_skip,
                j_end - j, total, skip_cost_total,
                [float(subs[qi, row, rj]) for qi, rj in sub_ops])
    return out, residuals


def _residual_term(q_int, q_rhy, ref, sub_ops, n_drop, n_skip, span,
                   total, skip_cost_total, sub_costs) -> float:
    """RESIDUAL_COEFS dot alignment-path features (see RESIDUAL_COEFS).

    Feature definitions are exactly the training ones
    (exp_align14.align_features); the offline validation script pins
    production residuals to the trained model on the fresh sets.
    """
    m = len(q_int)
    n_sub = len(sub_ops)
    if n_sub:
        devs = np.array([q_int[qi] - int(ref.r_int[rj])
                         for qi, rj in sub_ops], dtype=float)
        devs_fold = devs - 12 * np.round(devs / 12)
        abs_dev = np.abs(devs_fold)
        mean_abs_dev = float(abs_dev.mean())
        feats = {
            "mean_abs_dev": mean_abs_dev,
            "frac_sub_near": float((abs_dev <= 0.6).mean()),
            "frac_sub_bad": float((abs_dev > 1.5).mean()),
            "dev_coherence": (abs(float(devs_fold.mean())) / mean_abs_dev
                              if mean_abs_dev > 1e-9 else 1.0),
            "mean_sub_cost": float(np.mean(sub_costs)),
            "rhythm_per_sub": float(np.mean([
                RHYTHM_WEIGHT * min(abs(q_rhy[qi] - float(ref.r_rhy[rj])),
                                    1.5)
                for qi, rj in sub_ops])),
            "mean_abs_ref_int": float(np.mean(
                [abs(int(ref.r_int[rj])) for _, rj in sub_ops])),
            "octave_frac": float((np.abs(devs - devs_fold) > 6).mean()),
            "flip_frac": float(np.mean([
                abs(q_int[qi]) > 0.5 and int(ref.r_int[rj]) != 0
                and (q_int[qi] > 0) != (int(ref.r_int[rj]) > 0)
                for qi, rj in sub_ops])),
            "signed_dev_mean": float(devs_fold.mean()),
            "sub_cost_share": (float(np.sum(sub_costs)) / total
                               if total > 1e-9 else 0.0),
        }
    else:
        feats = {k: 0.0 for k in (
            "mean_abs_dev", "frac_sub_near", "frac_sub_bad",
            "dev_coherence", "mean_sub_cost", "rhythm_per_sub",
            "mean_abs_ref_int", "octave_frac", "flip_frac",
            "signed_dev_mean", "sub_cost_share")}
    matched_q = {qi for qi, _ in sub_ops}
    feats.update({
        "sub_frac": n_sub / m,
        "drop_frac": n_drop / m,
        "skip_per_m": n_skip / m,
        "span_per_m": span / m,
        "skip_cost_share": (skip_cost_total / total
                            if total > 1e-9 else 0.0),
        "head_tail_drop_frac": sum(
            1 for qi in (0, m - 1) if qi not in matched_q) / 2.0,
    })
    return sum(RESIDUAL_COEFS[k] * v for k, v in feats.items())


def _ref_features(notes) -> tuple[np.ndarray, np.ndarray]:
    """Collapsed (intervals, rhythms) for one reference, vectorized.

    Same values as _collapse + _features (the test suite pins them
    together); Matcher.__init__ runs this over ~2.4M catalog notes,
    where the Python loops cost ~7s of the ~13s cold start
    (2026-12-22).
    """
    if not notes:
        return np.empty(0, dtype=np.int64), np.empty(0)
    # zip(*notes) + per-column array beats asarray(tuple-of-tuples)
    # by ~0.3s over the 12.7k-song catalog (2026-12-23).
    midi_col, dur_col = zip(*notes)
    midis = np.array(midi_col, dtype=np.int64)
    durs = np.array(dur_col, dtype=np.float64)
    starts = np.flatnonzero(
        np.concatenate(([True], midis[1:] != midis[:-1])))
    collapsed_m = midis[starts]
    collapsed_d = np.add.reduceat(durs, starts)
    r_int = np.diff(collapsed_m)
    if len(collapsed_d) > 1:
        r_rhy = np.clip(
            np.log2(np.maximum(collapsed_d[1:], 1e-3)
                    / np.maximum(collapsed_d[:-1], 1e-3)), -2.0, 2.0)
    else:
        r_rhy = np.empty(0)
    return r_int, r_rhy


def _bucket_value(interval: int) -> int:
    a = abs(interval)
    cls = 0 if a == 0 else 1 if a <= 2 else 2 if a <= 5 else 3
    return cls if interval >= 0 else -cls


# Gram codes pack a gram into one int64 so the catalog index builds
# with np.unique + one global sort instead of ~2M Python set/dict
# operations (the other ~6s of cold start, 2026-12-22). Layout:
# tag in bits 30-31 (0 exact bigram, 1 exact trigram, 2 contour
# trigram, 3 contour bigram), exact intervals offset by +512 in
# 10-bit fields (MIDI intervals span at most +-127), contour buckets
# offset by +4 in 3-bit fields. _decode_gram inverts it; the test
# suite pins codes against Matcher._ngrams on randomized intervals.
_BUCKET_LUT = np.array([_bucket_value(v - 512) + 4 for v in range(1024)],
                       dtype=np.int64)


def _gram_codes(r_int: np.ndarray) -> np.ndarray:
    """Distinct gram codes for one reference (see Matcher._ngrams)."""
    if len(r_int) < 2:
        return np.empty(0, dtype=np.int64)
    e = r_int + 512
    b = _BUCKET_LUT[e]
    parts = [(e[:-1] << 10) | e[1:],
             (3 << 30) | (b[:-1] << 3) | b[1:]]
    if len(r_int) >= 3:
        parts.append((1 << 30) | (e[:-2] << 20) | (e[1:-1] << 10) | e[2:])
        parts.append((2 << 30) | (b[:-2] << 6) | (b[1:-1] << 3) | b[2:])
    return np.unique(np.concatenate(parts))


def _decode_gram(code: int) -> tuple:
    tag, p = code >> 30, code & ((1 << 30) - 1)
    if tag == 0:
        return ("e", (p >> 10) - 512, (p & 1023) - 512)
    if tag == 1:
        return ("e", (p >> 20) - 512, ((p >> 10) & 1023) - 512,
                (p & 1023) - 512)
    if tag == 2:
        return ("b", ((p >> 6) & 7) - 4, ((p >> 3) & 7) - 4, (p & 7) - 4)
    return ("c2", ((p >> 3) & 7) - 4, (p & 7) - 4)


def _notes_key(notes: list[Note]) -> tuple:
    """Identity key for a note list (ensemble dedupe)."""
    return tuple((n.midi, round(n.start, 3), round(n.end, 3),
                  round(n.cents_off, 1)) for n in notes)


def _flat_build(n_songs: int, midis: np.ndarray, beats: np.ndarray,
                lens: np.ndarray, catalog_scale: bool):
    """Refs + gram index from flat note arrays (2026-12-28).

    Same values as the per-song _ref_features/_gram_codes/_RefArrays
    loop it replaced (tests pin the equivalence, prefix_skip within
    float rounding), computed with global numpy ops over the
    concatenated catalog: collapse repeated notes, intervals,
    rhythms, gram codes, (gram, song) dedupe and postings are each a
    handful of passes over ~3.3M notes instead of 12.7k Python-level
    per-song calls. Per-song refs are views into the flat buffers.
    Returns (refs, distinct_grams, index, ref_lens).
    """
    song_of = np.repeat(np.arange(n_songs), lens)
    start_mask = np.ones(len(midis), dtype=bool)
    if len(midis) > 1:
        start_mask[1:] = (midis[1:] != midis[:-1]) | \
            (song_of[1:] != song_of[:-1])
    starts = np.flatnonzero(start_mask)
    collapsed_m = midis[starts]
    collapsed_d = np.add.reduceat(beats, starts) if len(starts) \
        else np.empty(0)
    c_counts = np.bincount(song_of[starts], minlength=n_songs)
    c_off = np.concatenate(([0], np.cumsum(c_counts)))
    if len(collapsed_m) > 1:
        keep = np.ones(len(collapsed_m) - 1, dtype=bool)
        bounds = c_off[1:-1]
        keep[bounds[bounds > 0] - 1] = False  # song-boundary diffs
        r_int = np.diff(collapsed_m)[keep]
        r_rhy = np.clip(np.log2(
            np.maximum(collapsed_d[1:], 1e-3)
            / np.maximum(collapsed_d[:-1], 1e-3)), -2.0, 2.0)[keep]
    else:
        r_int = np.empty(0, dtype=np.int64)
        r_rhy = np.empty(0)
    i_counts = np.maximum(c_counts - 1, 0)
    i_off = np.concatenate(([0], np.cumsum(i_counts)))
    # prefix_skip[j] = REF_SKIP_COST*j - (REF_SKIP_COST -
    # REPEAT_GAP_COST) * (#zero intervals in first j), per song with a
    # leading 0. Integer zero-counts keep it exact; a global float
    # cumsum minus segment bases cancels to ~3e-8 at catalog scale.
    prefix = np.zeros(len(r_int) + n_songs)
    if len(r_int):
        zeros = np.cumsum(r_int == 0, dtype=np.int64)
        base = np.zeros(n_songs, dtype=np.int64)
        first = i_off[:-1][i_counts > 0]
        base[i_counts > 0] = np.where(
            first > 0, zeros[np.maximum(first - 1, 0)], 0)
        zeros_seg = zeros - np.repeat(base, i_counts)
        j_local = np.arange(len(r_int)) - np.repeat(i_off[:-1],
                                                    i_counts) + 1
        pos = np.arange(len(r_int)) + np.repeat(np.arange(n_songs),
                                                i_counts) + 1
        prefix[pos] = (REF_SKIP_COST * j_local
                       - (REF_SKIP_COST - REPEAT_GAP_COST) * zeros_seg)
    # Per-song interval min/max via reduceat (sentinel-padded so
    # empty songs index safely; their values are reset to 0).
    if n_songs:
        r_min = np.minimum.reduceat(
            np.concatenate((r_int, [10 ** 9])), i_off[:-1])
        r_max = np.maximum.reduceat(
            np.concatenate((r_int, [-10 ** 9])), i_off[:-1])
        r_min[i_counts == 0] = 0
        r_max[i_counts == 0] = 0
    else:
        r_min = r_max = np.empty(0, dtype=np.int64)
    refs = [_RefArrays._from_views(
        r_int[i_off[s]:i_off[s + 1]], r_rhy[i_off[s]:i_off[s + 1]],
        prefix[i_off[s] + s:i_off[s + 1] + s + 1],
        int(r_min[s]), int(r_max[s])) for s in range(n_songs)]
    distinct = np.ones(n_songs)
    index: dict[tuple, tuple[np.ndarray, float]] = {}
    if catalog_scale and len(r_int) >= 2:
        e = r_int + 512
        bkt = _BUCKET_LUT[e]
        pair_ok = np.ones(len(r_int) - 1, dtype=bool)
        bounds = i_off[1:-1]
        pair_ok[bounds[bounds > 0] - 1] = False  # pairs crossing songs
        song_of_int = np.repeat(np.arange(n_songs), i_counts)
        code_parts = [((e[:-1] << 10) | e[1:])[pair_ok],
                      ((3 << 30) | (bkt[:-1] << 3) | bkt[1:])[pair_ok]]
        song_parts = [song_of_int[:-1][pair_ok]] * 2
        if len(r_int) >= 3:
            tri_ok = pair_ok[:-1] & pair_ok[1:]
            code_parts += [
                ((1 << 30) | (e[:-2] << 20) | (e[1:-1] << 10)
                 | e[2:])[tri_ok],
                ((2 << 30) | (bkt[:-2] << 6) | (bkt[1:-1] << 3)
                 | bkt[2:])[tri_ok]]
            song_parts += [song_of_int[:-2][tri_ok]] * 2
        # One unique over (code, song) keys: sorted by code then song,
        # so postings come out song-ordered exactly as the old
        # stable-argsort build produced them.
        keys = np.unique(np.concatenate(code_parts) * n_songs
                         + np.concatenate(song_parts))
        codes_u, owners_u = keys // n_songs, keys % n_songs
        distinct = np.maximum(
            1, np.bincount(owners_u, minlength=n_songs)).astype(float)
        uniq, starts_g = np.unique(codes_u, return_index=True)
        ends = np.concatenate((starts_g[1:], [len(codes_u)]))
        # Exact trigrams x2 (far more discriminative), contour
        # trigrams x0.5, contour bigrams x0.35 (tolerant fallbacks).
        mult = np.array([1.0, 2.0, 0.5, 0.35])[uniq >> 30]
        weights = np.log(1.0 + n_songs / (ends - starts_g)) * mult
        for code, st, en, w in zip(uniq.tolist(), starts_g.tolist(),
                                   ends.tolist(), weights.tolist()):
            index[_decode_gram(code)] = (owners_u[st:en].copy(), w)
    return refs, distinct, index, i_counts + 1


class Matcher:
    """Alignment matcher with an interval n-gram pre-filter for catalog scale.

    Above PREFILTER_MIN_DB songs we first rank candidates by
    IDF-weighted interval bigram/trigram overlap and run the DP only on
    the top PREFILTER_CANDIDATES. Small DBs skip the pre-filter entirely
    (exact search).

    Pre-filter scores are divided by sqrt(distinct grams in the song):
    catalog melodies run to hundreds of notes, and without length
    normalization long songs match every query gram somewhere and crowd
    the true song out of the pool. (Diagonal/proximity scoring was also
    tried and added ~nothing over the length norm, so it is not used.)

    Pool recall is the dominant loss at catalog scale, and the
    vectorized DP makes a 1,000-song pool affordable (~0.7s/query at
    4.9k songs on a shared vCPU, vs 0.22s for pool 300). Validation
    2026-12-13, identical cached proxy hums, old config (pool 300, no
    norm, no length penalty) -> this config: random-excerpt n=150
    top-1 17.3% -> 18.0%, top-5 26.7% -> 28.7%, pool recall 41% -> 60%;
    hook-excerpt n=100 top-1 29% -> 35%, top-5 34% -> 41%. Pool 2000
    adds ~1-2 points at ~2x latency; raise PREFILTER_CANDIDATES if
    latency budget allows.

    2026-12-14: run-length collapsing both sides (see module docstring)
    took pool recall to 72%/71% and combined top-1/top-5 to
    28.4%/39.2% on the same cached queries; DP ranking is now the
    bottleneck (true song in pool but outside top-5), not recall.

    2026-12-15: ranking adds the gram-overlap bonus (GRAM_BETA) and
    OCTAVE_COST rises to 0.7; validated on the Dec-14 queries plus
    fresh held-out proxy cases (pooled n=500: top-1 30.2% -> 30.6%,
    top-5 42.6% -> 44.2%). Pool DP is batched (_align_costs_batched),
    which also funded raising the pool 1000 -> 4000 the same day
    (pooled top-1 31.4%, top-5 45.8%, ~0.69s/query).
    """

    PREFILTER_MIN_DB = 500
    # 1000 -> 4000 on 2026-12-15 once the batched DP made it cheap:
    # pooled Dec-14 + fresh proxy queries (n=500) top-1 30.6% -> 31.4%,
    # top-5 44.2% -> 45.8%, pool recall ~71% -> ~89%, at ~0.69s/query
    # vs ~0.23s (results/ranking-2026-12-15.md). Recall gains convert
    # weakly because the extra candidates are mostly impostors the DP
    # ranks above the true song — ranking, not recall, is the ceiling
    # again at pool 4000.
    # 4000 -> 8000 on 2026-12-21, funded by the exact LUT DP (~4.4x
    # faster): on the vocal-line proxy sets (fresh held-out n=150 +
    # tuning n=150, 12,730-song catalog, all-songs costs cached) pool
    # 8000 matches exhaustive DP accuracy at beta 0.05 and, with
    # GRAM_BETA 0.025 below, combined top-1/top-5 go 48.7/56.3% ->
    # 52.0/61.3% vs the pool-4000/beta-0.05 config, still faster
    # end-to-end than that config was (results/latency-lut-2026-12-21.md).
    PREFILTER_CANDIDATES = 8000
    # Local alignment over a several-hundred-note reference gives long
    # songs more chances to fit a short hum by luck, so ranking can add
    # LENGTH_PENALTY * log(ref_len / median_ref_len) to the cost per
    # interval. In the uncollapsed representation 0.03 helped
    # (2026-12-13); in collapsed space it no longer does — measured
    # 2026-12-14 on 250 cached catalog queries, alpha 0 beat 0.03 on
    # combined top-1 (28.4% vs 27.2%) at similar top-5, so it is off.
    # Kept as a knob for re-tuning as the catalog grows.
    LENGTH_PENALTY = 0.0
    # Ranking also subtracts GRAM_BETA * log1p(prefilter gram score):
    # the DP cost alone lets long references fit a short hum somewhere
    # by luck, while exact-gram overlap is independent evidence the
    # passage is really there. 2026-12-15, pooled Dec-14 cached +
    # fresh held-out proxy queries (n=500): beta 0.05 (with
    # OCTAVE_COST 0.7) top-1 30.2% -> 30.6%, top-5 42.6% -> 44.2%;
    # beta 0.1+ over-weights grams and loses top-1. Catalog scale only
    # (small DBs have no gram index and rank on pure DP cost).
    # Halved to 0.025 on 2026-12-21: with fractional intervals, the
    # de-flutter fix, and pool 8000, beta 0.05 over-weights grams --
    # on fresh+tuning vocal-line proxy (n=300) beta 0.025 beats 0.05
    # on both sets (combined top-1/top-5 52.0/61.3% vs 50.0/59.7% at
    # pool 8000); beta 0 trades +1.0 top-1 for -1.3 top-5 and leaves
    # zero-gram impostors unpenalized, so 0.025 stands
    # (results/latency-lut-2026-12-21.md).
    GRAM_BETA = 0.025
    # Top-50 re-rank penalty per unit of longest-near-exact-run fraction
    # (see _longest_tolerant_run): impostors fit generic passages
    # exactly, true alignments carry hum errors. Swept 2026-12-24 on
    # two fresh vocal-line proxy sets (n=300, catalog scale): plateau
    # 0.08-0.10 both sets, 0.15 overshoots; 0.10 takes combined
    # top-1/top-5 187/205 -> 190/207. Catalog scale only -- on a small
    # curated DB an exact run is genuine evidence, not generic-passage
    # luck. Logistic regression on candidate features independently
    # learned the same sign (results/rerank-2026-12-24.md).
    RUN_PENALTY = 0.10
    # Companion penalty per unit of longest uninterrupted-substitution
    # run fraction in the optimal alignment (see _sub_run_fracs): the
    # alignment-aware version of the same impostor mechanism -- a
    # generic passage fits with zero edits, the true alignment is
    # interrupted by dropped/merged notes. Swept 2026-12-25 on two
    # fresh vocal-line proxy sets (plateau 0.02-0.03 top-1, 0.02-0.10
    # top-5), pre-registered at 0.03 and validated on a third fresh
    # set (87 -> 88 top-1, top-5 held); combined n=447 top-1/top-5
    # 284/315 -> 286/318, good hums untouched, gains in bad/offkey.
    # Catalog scale only, same head as RUN_PENALTY
    # (results/align-rerank-2026-12-25.md).
    SUBRUN_PENALTY = 0.03
    RERANK_TOP = 50
    # Softmax temperature for Match.confidence (see identify()).
    CONFIDENCE_TEMPERATURE = 0.03
    # Extraction ensemble (see identify_ensemble): fuse a coarse
    # second segmentation only when the default reading's top-1
    # confidence is below the gate, coarse confidences scaled by
    # COARSE_CONF_WEIGHT (fewer intervals -> sharper softmax ->
    # overconfident). Tuned 2026-12-27 on the session-15 proxy sets
    # (plateau tau 0.3-0.5 / weight 0.85; top-1/top-5 196/224 ->
    # 199/229, n=297), validated once on two fresh sets (205/230 ->
    # 206/236, n=300; gains in bad hums, good-hum top-1 -4 -- the
    # gate still fires on some unconfident good hums and the coarse
    # reading occasionally wins wrongly; results/ensemble-2026-12-27.md).
    # Proxy-fitted like the rest; refit on the human-hum gate set.
    ENSEMBLE_GATE = 0.5
    COARSE_CONF_WEIGHT = 0.85
    ENSEMBLE_DEPTH = 50

    def __init__(self, songs: list[Song], flat=None):
        """Build refs + gram index for `songs`.

        `flat` optionally carries pre-flattened notes as
        (midis, beats, lens) arrays aligned with `songs` -- the
        binary-catalog path (humto.catalog.load_matcher), which skips
        building 3.3M note tuples only to flatten them again here.
        Without it, notes are flattened from the Song tuples. Either
        way _flat_build computes the identical index (2026-12-28;
        cold start at 12.7k songs ~4.7s load+init -> ~1.6s via the
        binary path, results/flat-init-2026-12-28.md).
        """
        self.songs = songs
        if flat is None:
            lens = np.array([len(s.notes) for s in songs],
                            dtype=np.int64)
            midis = np.array([m for s in songs for m, _ in s.notes],
                             dtype=np.int64)
            beats = np.array([d for s in songs for _, d in s.notes],
                             dtype=np.float64)
        else:
            midis, beats, lens = flat
            midis = np.asarray(midis, dtype=np.int64)
            beats = np.asarray(beats, dtype=np.float64)
            lens = np.asarray(lens, dtype=np.int64)
            if len(lens) != len(songs) or lens.sum() != len(midis) \
                    or len(beats) != len(midis):
                raise ValueError("flat arrays do not align with songs")
        catalog_scale = len(songs) > self.PREFILTER_MIN_DB
        (self._ref_np, self._distinct_grams, self._index,
         ref_lens) = _flat_build(len(songs), midis, beats, lens,
                                 catalog_scale)
        self._length_norm = np.sqrt(self._distinct_grams)
        ref_lens = ref_lens.astype(float)
        self._log_len_rel = np.log(np.maximum(ref_lens, 1.0)) - math.log(
            max(float(np.median(ref_lens)) if len(ref_lens) else 1.0, 1.0)
        )

    _bucket = staticmethod(_bucket_value)

    @classmethod
    def _ngrams(cls, intervals: list[int]) -> set[tuple]:
        grams: set[tuple] = set()
        for n in (2, 3):
            for i in range(len(intervals) - n + 1):
                grams.add(("e",) + tuple(intervals[i : i + n]))
        bucketed = [cls._bucket(v) for v in intervals]
        for i in range(len(bucketed) - 2):
            grams.add(("b",) + tuple(bucketed[i : i + 3]))
        # Contour bigrams (2026-12-17): the tolerant fallback with the
        # best measured trade -- pool recall 86.8% -> 89.6% and
        # top-5 +0.4 on the identical 500 proxy queries, where
        # skip/merge/fold/+-1 grams raised recall but not accuracy.
        for i in range(len(bucketed) - 1):
            grams.add(("c2", bucketed[i], bucketed[i + 1]))
        return grams

    def _gram_scores(self, q_int: list[int],
                     q_int_f: list[float] | None = None) -> dict[int, float]:
        """Length-normalized IDF gram-overlap score per song (index only).

        With fractional intervals, floor/ceil variant grams of
        ambiguous intervals (see _variant_grams) also score, at half
        the weight of a certain gram.
        """
        base_grams = self._ngrams(q_int)
        weighted = [(gram, 1.0) for gram in base_grams]
        if q_int_f is not None:
            weighted += [(gram, 0.5) for gram in _variant_grams(q_int_f)
                         if gram not in base_grams]
        idx_parts, w_parts = [], []
        for gram, scale in weighted:
            entry = self._index.get(gram)
            if entry is None:
                continue
            postings, weight = entry
            idx_parts.append(postings)
            w_parts.append(np.full(len(postings), weight * scale))
        if not idx_parts:
            return {}
        scores = np.bincount(np.concatenate(idx_parts),
                             weights=np.concatenate(w_parts),
                             minlength=len(self.songs))
        scores = scores / self._length_norm
        nz = np.flatnonzero(scores)
        return dict(zip(nz.tolist(), scores[nz].tolist()))

    def _candidates(self, q_int: list[int]) -> list[int]:
        scores = self._gram_scores(q_int)
        ranked = sorted(scores, key=lambda i: scores[i], reverse=True)
        return ranked[: self.PREFILTER_CANDIDATES]

    def identify(self, notes: list[Note], top_k: int = 5) -> list[Match]:
        if len(notes) < 3:
            return []
        q_int, q_rhy, q_int_q = _query_features(notes)
        if len(q_int) < 2:
            return []
        gram_scores: dict[int, float] = {}
        if self._index:
            gram_scores = self._gram_scores(q_int_q, q_int)
            if len(self.songs) <= self.PREFILTER_CANDIDATES:
                # The pool cap does not bind, so the pre-filter would
                # only exclude zero-gram songs (~13% of proxy queries'
                # true song shares no indexed gram, 2026-12-16) for no
                # latency saving worth having: run the DP exhaustively
                # and let gram overlap act purely as a ranking bonus.
                # Measured identical top-1/top-5, recall 86.8% -> 90.2%
                # (rest is unmapped/short queries), ~0.48s vs 0.41s/q.
                pool = list(range(len(self.songs)))
            else:
                ranked = sorted(gram_scores, key=lambda i: gram_scores[i],
                                reverse=True)
                pool = ranked[: self.PREFILTER_CANDIDATES]
        else:
            pool = list(range(len(self.songs)))
        costs = _align_costs_batched(
            q_int, q_rhy, [self._ref_np[idx] for idx in pool])
        scored = []
        for idx, cost in zip(pool, costs):
            cpi = cost / len(q_int)
            # Length penalty only at catalog scale, where reference
            # lengths vary by orders of magnitude; on a small curated DB
            # it is noise. Currently 0.0 even at catalog scale (see
            # LENGTH_PENALTY). Gram bonus likewise catalog-only.
            alpha = self.LENGTH_PENALTY if self._index else 0.0
            score = cpi + alpha * float(self._log_len_rel[idx])
            if gram_scores:
                score -= self.GRAM_BETA * math.log1p(gram_scores.get(idx, 0.0))
            scored.append((idx, Match(
                song=self.songs[idx], cost=cost, cost_per_interval=cpi,
                confidence=0.0, score=score)))
        scored.sort(key=lambda pair: pair[1].score)
        if self._index and len(scored) > 1:
            # Impostor re-rank (see RUN_PENALTY): penalize the top
            # candidates by their longest near-exact contiguous run
            # fraction, then re-sort just that head. Tail scores are
            # unchanged; a head candidate can only fall within the
            # head, never below it.
            head = scored[: self.RERANK_TOP]
            sub_runs, residuals = _head_alignment(
                q_int, q_rhy, [self._ref_np[idx] for idx, _ in head])
            for (idx, mt), sub_run, residual in zip(
                    head, sub_runs, residuals):
                run = _longest_tolerant_run(q_int, self._ref_np[idx].r_int)
                mt.score += (self.RUN_PENALTY * run / len(q_int)
                             + self.SUBRUN_PENALTY * sub_run
                             + residual)
            head.sort(key=lambda pair: pair[1].score)
            scored = head + scored[self.RERANK_TOP:]
        scored = [mt for _, mt in scored]
        if scored:
            # Calibrated confidence: softmax over candidate scores.
            # The top-1/top-2 margin is the strongest correctness
            # signal (AUC 0.93 vs 0.78 for the top score alone), and
            # softmax captures it for every rank. Temperature fitted
            # 2026-12-23 on two fresh vocal-line proxy sets (n=300,
            # catalog scale), cross-set Brier 0.079/0.105 vs
            # 0.272/0.257 for the old 1/(1+score); accept-at-0.8
            # precision 0.97-0.99 at ~0.48 accept rate. Proxy-fitted:
            # refit on the human-hum gate set before quoting these
            # probabilities to API customers
            # (results/confidence-calibration-2026-12-23.md).
            best = scored[0].score
            weights = [math.exp(-(mt.score - best) / self.CONFIDENCE_TEMPERATURE)
                       for mt in scored]
            total = sum(weights)
            for mt, w in zip(scored, weights):
                mt.confidence = w / total
        return scored[:top_k]

    # Wide (whistle-range) hypothesis gate: consult it only when
    # at least this fraction of its notes sit above the narrow
    # track's 1200 Hz ceiling (MIDI 86.4). A normal hum's wide
    # track hears the same fundamentals as the narrow one, so
    # the gate stays shut and no second catalog identify is
    # paid; a whistled hum's wide notes are mostly above the
    # ceiling. 0.10 (not median) so a melody that only crosses
    # into whistle range at its peaks still consults wide; a
    # sung hum's wide track produced zero above-ceiling notes
    # in 240/240 proxy clips (clean/voice/noisy), so the gate
    # threshold is not load-bearing for normal hums.
    WIDE_HIGH_MIDI = 86
    WIDE_HIGH_FRACTION = 0.10

    def identify_ensemble(self, base_notes: list[Note],
                          coarse_notes: list[Note],
                          wide_notes: list[Note] | None = None,
                          top_k: int = 5) -> list[Match]:
        """identify() over alternative readings of one hum, fused.

        One segmentation is a point estimate of an ambiguous f0
        track. The coarse reading (humto.pitch.COARSE_SEGMENTATION)
        recovers drift-y hums the default loses but eats fast
        melody, so it is only consulted when the default reading
        is unconfident (top-1 confidence < ENSEMBLE_GATE, ~40% of
        proxy queries). The wide reading is the whistle-range
        track (humto.pitch.WIDE_FMAX, 2027-01-02): consulted
        whenever it hears high fundamentals, confident base or
        not, because a whistled hum's narrow reading can be
        confidently wrong (octave-folded notes still match
        something). Fusion is max-confidence, coarse scaled by
        COARSE_CONF_WEIGHT, wide unscaled; rank fusion (RRF) and
        min-score fusion both lost to this on the tuning sets
        because the alternative lists' tails are mostly impostors
        and only their confident heads carry signal. Measured
        2027-01-02 (seed DB, 60 proxy hums/condition): whistle
        +19 semitones top-1 31 -> 54/60, +24: 13 -> 48/60,
        clean and SNR 0 dB unchanged.

        Returned confidence is the fused (scaled-max) value:
        identical to identify()'s calibrated confidence when no
        alternative is consulted, approximate when one is.
        Match.score is set to -confidence so ordering is
        consistent across hypotheses; cost/cost_per_interval
        come from the winning hypothesis.
        """
        depth = max(top_k, self.ENSEMBLE_DEPTH)
        base = self.identify(base_notes, top_k=depth)
        hypotheses: list[tuple[list[Match], float]] = [(base, 1.0)]
        if (base and base[0].confidence < self.ENSEMBLE_GATE
                and len(coarse_notes) >= 3
                and _notes_key(coarse_notes) != _notes_key(base_notes)):
            hypotheses.append(
                (self.identify(coarse_notes, top_k=depth),
                 self.COARSE_CONF_WEIGHT))
        if (wide_notes is not None and len(wide_notes) >= 3
                and _notes_key(wide_notes) != _notes_key(base_notes)
                and sum(n.midi > self.WIDE_HIGH_MIDI
                        for n in wide_notes)
                >= self.WIDE_HIGH_FRACTION * len(wide_notes)):
            hypotheses.append(
                (self.identify(wide_notes, top_k=depth), 1.0))
        if len(hypotheses) == 1:
            return base[:top_k]
        fused: dict[str, Match] = {}
        for matches, weight in hypotheses:
            for mt in matches:
                conf = mt.confidence * weight
                if mt.song.id not in fused or conf > fused[mt.song.id].confidence:
                    fused[mt.song.id] = Match(
                        song=mt.song, cost=mt.cost,
                        cost_per_interval=mt.cost_per_interval,
                        confidence=conf, score=-conf)
        ranked = sorted(fused.values(), key=lambda mt: -mt.confidence)
        return ranked[:top_k]
