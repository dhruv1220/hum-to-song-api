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
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .melodies import Song
from .pitch import Note

GAP_COST = 1.3  # tuned on 200-hum proxy sweep, 2026-12-12
REPEAT_GAP_COST = 0.15  # skipping a repeated-note interval (interval == 0)


@dataclass
class Match:
    song: Song
    cost: float  # total alignment cost
    cost_per_interval: float
    confidence: float  # 0..1, monotone in cost_per_interval


def _features(midis: list[int], durations: list[float]) -> tuple[list[int], list[float]]:
    intervals = [midis[i + 1] - midis[i] for i in range(len(midis) - 1)]
    rhythms = []
    for i in range(len(durations) - 1):
        r = math.log2(max(durations[i + 1], 1e-3) / max(durations[i], 1e-3))
        rhythms.append(max(-2.0, min(2.0, r)))
    return intervals, rhythms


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
        pitch_cost += 0.35  # octave displacement is forgiven, not free
    if q_int != 0 and r_int != 0 and (q_int > 0) != (r_int > 0) and ad > 2:
        pitch_cost += 0.5  # contour flip
    rhythm_cost = 0.2 * min(abs(q_rhy - r_rhy), 1.5)
    return pitch_cost + rhythm_cost


def align_cost(q_int: list[int], q_rhy: list[float], r_int: list[int], r_rhy: list[float]) -> float:
    """Min cost of aligning the whole query to a contiguous reference span."""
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


class Matcher:
    """Alignment matcher with an interval n-gram pre-filter for catalog scale.

    DP alignment against every song is ~3s/query at 5k songs (~100s at
    Lakh scale, 176k), so above PREFILTER_MIN_DB songs we first rank
    candidates by IDF-weighted interval bigram/trigram overlap and run
    the DP only on the top PREFILTER_CANDIDATES. Small DBs skip the
    pre-filter entirely (exact search).
    """

    PREFILTER_MIN_DB = 500
    PREFILTER_CANDIDATES = 300

    def __init__(self, songs: list[Song]):
        self.songs = songs
        self._ref = []
        for s in songs:
            midis = [m for m, _ in s.notes]
            durs = [d for _, d in s.notes]
            self._ref.append(_features(midis, durs))
        # Two indexes: exact interval n-grams, and bucketed-contour
        # trigrams (step/skip/leap classes) that survive off-by-a-semitone
        # hum errors which destroy exact grams.
        self._index: dict[tuple, list[int]] = {}
        if len(songs) > self.PREFILTER_MIN_DB:
            for idx, (r_int, _) in enumerate(self._ref):
                for gram in self._ngrams(r_int):
                    self._index.setdefault(gram, []).append(idx)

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
        return grams

    def _candidates(self, q_int: list[int]) -> list[int]:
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
            for idx in postings:
                scores[idx] = scores.get(idx, 0.0) + weight
        ranked = sorted(scores, key=lambda i: scores[i], reverse=True)
        return ranked[: self.PREFILTER_CANDIDATES]

    def identify(self, notes: list[Note], top_k: int = 5) -> list[Match]:
        if len(notes) < 3:
            return []
        q_int, q_rhy = _features([n.midi for n in notes], [n.duration for n in notes])
        if self._index:
            cand = self._candidates(q_int)
            pool = [(self.songs[i], self._ref[i]) for i in cand] or list(
                zip(self.songs, self._ref)
            )
        else:
            pool = list(zip(self.songs, self._ref))
        scored = []
        for song, (r_int, r_rhy) in pool:
            cost = align_cost(q_int, q_rhy, r_int, r_rhy)
            cpi = cost / len(q_int)
            scored.append(
                Match(song=song, cost=cost, cost_per_interval=cpi,
                      confidence=1.0 / (1.0 + cpi))
            )
        scored.sort(key=lambda mt: mt.cost_per_interval)
        return scored[:top_k]
