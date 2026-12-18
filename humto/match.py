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
- dropped / extra note: one gap penalty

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

The DP row is vectorized with numpy: the skip-reference chain
cur[j] = min(base[j], cur[j-1] + skip_cost[j]) is a cumulative minimum
once skip costs are prefix-summed, so each query interval is one pass
over the reference instead of a Python loop per cell. align_cost() is
the plain-Python reference implementation; the test suite pins the
vectorized path to it on randomized inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .melodies import Song
from .pitch import Note

GAP_COST = 1.3  # tuned on 200-hum proxy sweep, 2026-12-12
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
    confidence: float  # 0..1, monotone in score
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


def _sub_cost(q_int: int, r_int: int, q_rhy: float, r_rhy: float) -> float:
    d = q_int - r_int
    d_oct = d - 12 * round(d / 12)
    ad = abs(d_oct)
    if ad == 0:
        pitch_cost = 0.0
    elif ad == 1:
        pitch_cost = 0.3  # tuned on 200-hum proxy sweep, 2026-12-12
    elif ad == 2:
        pitch_cost = 0.9
    else:
        pitch_cost = 1.4 + 0.1 * min(ad, 6)
    if d != d_oct:
        pitch_cost += OCTAVE_COST  # octave displacement is forgiven, not free
    if q_int != 0 and r_int != 0 and (q_int > 0) != (r_int > 0) and ad > 2:
        pitch_cost += 0.5  # contour flip
    rhythm_cost = RHYTHM_WEIGHT * min(abs(q_rhy - r_rhy), 1.5)
    return pitch_cost + rhythm_cost


def align_cost(q_int: list[int], q_rhy: list[float], r_int: list[int], r_rhy: list[float]) -> float:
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
            drop_query = prev[j] + (REPEAT_GAP_COST if q_int[i - 1] == 0 else GAP_COST)
            # Note the hummer dropped; cheap if it's a repeat the hum merged.
            skip_ref = cur[j - 1] + (REPEAT_GAP_COST if r_int[j - 1] == 0 else GAP_COST)
            cur[j] = min(sub, drop_query, skip_ref)
        prev = cur
    return min(prev)


class _RefArrays:
    """Precomputed numpy form of one reference melody for the DP."""

    __slots__ = ("r_int", "r_rhy", "prefix_skip")

    def __init__(self, r_int: list[int], r_rhy: list[float]):
        self.r_int = np.asarray(r_int, dtype=np.int64)
        self.r_rhy = np.asarray(r_rhy, dtype=np.float64)
        skip = np.where(self.r_int == 0, REPEAT_GAP_COST, GAP_COST)
        # prefix_skip[j] = cost of skipping the first j reference intervals
        self.prefix_skip = np.concatenate(([0.0], np.cumsum(skip)))


def _align_cost_np(q_int: list[int], q_rhy: list[float], ref: _RefArrays) -> float:
    """Vectorized align_cost; must agree with the reference exactly."""
    m = len(q_int)
    n = len(ref.r_int)
    if m == 0:
        return float("inf")
    if n == 0:
        return GAP_COST * m
    r_int, r_rhy, prefix_skip = ref.r_int, ref.r_rhy, ref.prefix_skip
    prev = np.zeros(n + 1)  # dp[0][j] = 0: excerpt may start anywhere
    for i in range(m):
        qi, qr = q_int[i], q_rhy[i]
        d = qi - r_int
        d_oct = d - 12 * np.round(d / 12).astype(np.int64)
        ad = np.abs(d_oct)
        pitch = np.select(
            [ad == 0, ad == 1, ad == 2],
            [0.0, 0.3, 0.9],
            default=1.4 + 0.1 * np.minimum(ad, 6),
        )
        pitch = pitch + np.where(d != d_oct, OCTAVE_COST, 0.0)
        if qi != 0:
            flip = (r_int != 0) & ((qi > 0) != (r_int > 0)) & (ad > 2)
            pitch = pitch + np.where(flip, 0.5, 0.0)
        sub = pitch + RHYTHM_WEIGHT * np.minimum(np.abs(qr - r_rhy), 1.5)
        # Extra note in the hum; cheap if it's a re-articulated repeat.
        drop_cost = REPEAT_GAP_COST if qi == 0 else GAP_COST
        base = np.empty(n + 1)
        base[0] = GAP_COST * (i + 1)
        base[1:] = np.minimum(prev[:-1] + sub, prev[1:] + drop_cost)
        # Skip-reference chain: cur[j] = min(base[j], cur[j-1] + skip[j])
        #   = prefix_skip[j] + min_{k<=j} (base[k] - prefix_skip[k])
        prev = prefix_skip + np.minimum.accumulate(base - prefix_skip)
    return float(prev.min())


def _align_costs_batched(q_int: list[int], q_rhy: list[float],
                         refs: list[_RefArrays]) -> list[float]:
    """_align_cost_np for many references at once, length-bucketed.

    References are sorted by length and processed in chunks of 256,
    zero-padded to the chunk's max length (padding is free to skip and
    cannot be substituted into). Same DP, one numpy pass per query
    interval per chunk instead of per reference: ~0.15s vs ~0.7s per
    query over a 1,000-song pool at catalog scale (2026-12-15). The
    test suite pins it to align_cost() on randomized inputs, including
    empty references.
    """
    m = len(q_int)
    if m == 0:
        return [float("inf")] * len(refs)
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
        prev = np.zeros((len(chunk), width + 1))
        for i in range(m):
            qi, qr = q_int[i], q_rhy[i]
            d = qi - r_int
            d_oct = d - 12 * np.round(d / 12).astype(np.int64)
            ad = np.abs(d_oct)
            pitch = np.select(
                [ad == 0, ad == 1, ad == 2],
                [0.0, 0.3, 0.9],
                default=1.4 + 0.1 * np.minimum(ad, 6),
            )
            pitch = pitch + np.where(d != d_oct, OCTAVE_COST, 0.0)
            if qi != 0:
                flip = (r_int != 0) & ((qi > 0) != (r_int > 0)) & (ad > 2)
                pitch = pitch + np.where(flip, 0.5, 0.0)
            sub = pitch + RHYTHM_WEIGHT * np.minimum(np.abs(qr - r_rhy), 1.5)
            sub[pad] = np.inf  # cannot align a query interval into padding
            drop_cost = REPEAT_GAP_COST if qi == 0 else GAP_COST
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
    PREFILTER_CANDIDATES = 4000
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
    GRAM_BETA = 0.05

    def __init__(self, songs: list[Song]):
        self.songs = songs
        self._ref = []
        self._ref_np = []
        for s in songs:
            midis, durs = _collapse([m for m, _ in s.notes], [d for _, d in s.notes])
            feats = _features(midis, durs)
            self._ref.append(feats)
            self._ref_np.append(_RefArrays(*feats))
        # Two indexes: exact interval n-grams, and bucketed-contour
        # trigrams (step/skip/leap classes) that survive off-by-a-semitone
        # hum errors which destroy exact grams.
        self._index: dict[tuple, list[int]] = {}
        self._distinct_grams = np.ones(len(songs))
        if len(songs) > self.PREFILTER_MIN_DB:
            for idx, (r_int, _) in enumerate(self._ref):
                grams = self._ngrams(r_int)
                self._distinct_grams[idx] = max(1, len(grams))
                for gram in grams:
                    self._index.setdefault(gram, []).append(idx)
        self._length_norm = np.sqrt(self._distinct_grams)
        ref_lens = np.array([len(f[0]) + 1 for f in self._ref], dtype=float)
        self._log_len_rel = np.log(np.maximum(ref_lens, 1.0)) - math.log(
            max(float(np.median(ref_lens)), 1.0)
        )

    @staticmethod
    def _bucket(interval: int) -> int:
        a = abs(interval)
        cls = 0 if a == 0 else 1 if a <= 2 else 2 if a <= 5 else 3
        return cls if interval >= 0 else -cls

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

    def _gram_scores(self, q_int: list[int]) -> dict[int, float]:
        """Length-normalized IDF gram-overlap score per song (index only)."""
        n_songs = len(self.songs)
        scores: dict[int, float] = {}
        for gram in self._ngrams(q_int):
            postings = self._index.get(gram)
            if not postings:
                continue
            weight = math.log(1.0 + n_songs / len(postings))
            if gram[0] == "e" and len(gram) == 4:
                weight *= 2.0  # exact trigrams are far more discriminative
            elif gram[0] == "b":
                weight *= 0.5  # contour grams are a tolerant fallback
            elif gram[0] == "c2":
                weight *= 0.35  # contour bigrams: weaker still
            for idx in postings:
                scores[idx] = scores.get(idx, 0.0) + weight
        return {i: s / self._length_norm[i] for i, s in scores.items()}

    def _candidates(self, q_int: list[int]) -> list[int]:
        scores = self._gram_scores(q_int)
        ranked = sorted(scores, key=lambda i: scores[i], reverse=True)
        return ranked[: self.PREFILTER_CANDIDATES]

    def identify(self, notes: list[Note], top_k: int = 5) -> list[Match]:
        if len(notes) < 3:
            return []
        q_midis, q_durs = _collapse([n.midi for n in notes], [n.duration for n in notes])
        if len(q_midis) < 3:
            return []
        q_int, q_rhy = _features(q_midis, q_durs)
        gram_scores: dict[int, float] = {}
        if self._index:
            gram_scores = self._gram_scores(q_int)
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
            scored.append(
                Match(song=self.songs[idx], cost=cost, cost_per_interval=cpi,
                      confidence=1.0 / (1.0 + max(score, 0.0)), score=score)
            )
        scored.sort(key=lambda mt: mt.score)
        return scored[:top_k]
