"""Hook finding: the passage a person would actually hum.

People hum the chorus/hook — the most-repeated, singable passage —
not a random window of the verse. Benchmark excerpts sampled uniformly
from a several-hundred-note catalog melody are therefore much harder
(and shorter: median 8 extracted notes, 3.4s) than a real 10-15s hum,
which understates matcher quality and misdirects tuning.

find_hook scores every window of roughly `target_beats` by:
- repetition: how often the window's interval trigrams recur elsewhere
  in the song (chorus proxy), capped per trigram so one ostinato
  doesn't dominate;
- hum-ability: penalties for very short notes (fast runs nobody hums
  note-for-note) and large leaps.

Returns (start, length) in notes. Deterministic; ties break to the
earliest window. Short songs return the whole song.
"""

from __future__ import annotations

from collections import Counter


def find_hook(
    notes: list[tuple[int, float]] | tuple[tuple[int, float], ...],
    target_beats: float = 24.0,
    max_notes: int = 32,
    min_notes: int = 10,
) -> tuple[int, int]:
    n = len(notes)
    if n <= min_notes:
        return 0, n
    intervals = [notes[i + 1][0] - notes[i][0] for i in range(n - 1)]
    trigram_counts = Counter(
        tuple(intervals[i : i + 3]) for i in range(len(intervals) - 2)
    )
    # Prefix sums so each window scores in O(1) after O(n) setup.
    rep = [0.0] * n  # per-note repetition credit of trigram starting here
    for i in range(len(intervals) - 2):
        rep[i] = min(trigram_counts[tuple(intervals[i : i + 3])] - 1, 3)
    tiny = [1.0 if d < 0.2 else 0.0 for _, d in notes]
    leap = [0.0] * n
    for i, iv in enumerate(intervals):
        leap[i] = 1.0 if abs(iv) > 12 else 0.0

    def prefix(xs: list[float]) -> list[float]:
        out = [0.0]
        for x in xs:
            out.append(out[-1] + x)
        return out

    rep_p, tiny_p, leap_p = prefix(rep), prefix(tiny), prefix(leap)
    beats_p = prefix([d for _, d in notes])

    best_start, best_len, best_score = 0, min(n, max_notes), float("-inf")
    end = 0
    for start in range(n):
        # Extend end to cover target_beats (or max_notes), monotonically.
        end = max(end, start + min_notes)
        while (
            end < n
            and end - start < max_notes
            and beats_p[end] - beats_p[start] < target_beats
        ):
            end += 1
        length = min(end, start + max_notes, n) - start
        if length < min_notes:
            break
        beats = beats_p[start + length] - beats_p[start]
        if beats < target_beats * 0.4:
            continue  # too short to be a hum, whatever its repetition
        score = (
            2.0 * (rep_p[start + length] - rep_p[start]) / length
            - 1.5 * (tiny_p[start + length] - tiny_p[start]) / length
            - 1.0 * (leap_p[start + length] - leap_p[start]) / length
        )
        if score > best_score:
            best_start, best_len, best_score = start, length, score
    return best_start, best_len
