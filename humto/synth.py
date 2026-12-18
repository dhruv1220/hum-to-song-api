"""Synthesized proxy hums.

Renders a melody excerpt as a hum-like harmonic tone with human-ish
imperfections. These exist to measure the matcher pipeline when no human
hums are available. They are a PROXY: results on this set must never be
reported as a human-hum benchmark, and they do not satisfy the kill-rule
gate (prototype vs ACRCloud on 50 human hums).

Variants:
- good:    in tune, steady tempo, mild drift/jitter
- bad:     larger drift + per-note pitch error, timing jitter, a dropped
           note, shortened notes
- offkey:  bad-lite plus a semitone shift partway through the phrase
           (the classic "drifted into the wrong key" hum)
"""

from __future__ import annotations

import numpy as np

from .hook import find_hook
from .melodies import Song

SR = 16000


def _excerpt(
    song: Song, rng: np.random.Generator, mode: str = "random", max_notes: int = 16
) -> tuple[list[tuple[int, float]], int]:
    """-> (excerpt notes, start index in the song).

    random: uniform 10-16 note window (the original, harder-than-real
    benchmark). hook: the most-repeated ~24-beat passage — what a
    person actually hums for 10-15s. See humto/hook.py.
    """
    notes = list(song.notes)
    if mode == "hook":
        start, length = find_hook(notes)
        return notes[start : start + length], start
    if mode != "random":
        raise ValueError(f"unknown excerpt mode {mode!r}")
    if len(notes) <= max_notes:
        return notes, 0
    length = int(rng.integers(10, max_notes + 1))
    start = int(rng.integers(0, len(notes) - length + 1))
    return notes[start : start + length], start


def synthesize_hum(
    song: Song,
    variant: str,
    rng: np.random.Generator,
    sr: int = SR,
    excerpt_mode: str = "random",
) -> tuple[np.ndarray, dict]:
    """-> (audio float32, ground-truth/perturbation metadata)."""
    notes, excerpt_start = _excerpt(song, rng, mode=excerpt_mode)
    transpose = int(rng.integers(-5, 6))
    beat_s = float(rng.uniform(0.38, 0.55))  # seconds per beat
    if variant == "good":
        drift_cents = float(rng.uniform(-20, 20))
        note_err_cents = 12.0
        jitter = 0.03
        drop_p = 0.0
        semitone_err_p = 0.0
        shift_at, shift = None, 0
    elif variant == "bad":
        drift_cents = float(rng.uniform(-80, 80))
        note_err_cents = 45.0
        jitter = 0.10
        drop_p = 0.08
        semitone_err_p = 0.08
        shift_at, shift = None, 0
    elif variant == "offkey":
        drift_cents = float(rng.uniform(-50, 50))
        note_err_cents = 35.0
        jitter = 0.07
        drop_p = 0.04
        semitone_err_p = 0.04
        shift_at = int(rng.integers(max(2, len(notes) // 3), max(3, 2 * len(notes) // 3)))
        shift = int(rng.choice([-1, 1]))
    else:
        raise ValueError(f"unknown variant {variant!r}")

    # Build the performed note list with perturbations.
    performed: list[tuple[float, float]] = []  # (midi_float, duration_s)
    dropped = 0
    for i, (midi, beats) in enumerate(notes):
        if rng.random() < drop_p and 0 < i < len(notes) - 1:
            dropped += 1
            continue
        m = midi + transpose
        if shift_at is not None and i >= shift_at:
            m += shift
        if rng.random() < semitone_err_p:
            m += int(rng.choice([-1, 1]))
        frac = i / max(1, len(notes) - 1)
        cents = drift_cents * frac + float(rng.normal(0, note_err_cents))
        dur = beats * beat_s * float(rng.normal(1.0, jitter))
        if variant != "good" and rng.random() < 0.15:
            dur *= float(rng.uniform(0.5, 0.75))  # clipped note
        performed.append((m + cents / 100.0, max(dur, 0.09)))

    # Render: harmonics + vibrato + per-note envelope + breath noise.
    total = sum(d for _, d in performed) + 0.15
    x = np.zeros(int(total * sr), dtype=np.float64)
    t_cursor = 0.05
    vib_rate = float(rng.uniform(4.5, 6.0))
    vib_depth_cents = float(rng.uniform(8, 25))
    for midi_f, dur in performed:
        n = int(dur * sr)
        t = np.arange(n) / sr
        f0 = 440.0 * 2 ** ((midi_f - 69) / 12.0)
        # Vibrato fades in over the first 120 ms of each note.
        vib_env = np.minimum(1.0, t / 0.12)
        cents_t = vib_depth_cents * vib_env * np.sin(2 * np.pi * vib_rate * t)
        freq_t = f0 * 2 ** (cents_t / 1200.0)
        phase = 2 * np.pi * np.cumsum(freq_t) / sr
        tone = (
            np.sin(phase)
            + 0.45 * np.sin(2 * phase)
            + 0.22 * np.sin(3 * phase)
            + 0.10 * np.sin(4 * phase)
        )
        env = np.ones(n)
        atk = min(n, int(0.03 * sr))
        rel = min(n, int(0.05 * sr))
        env[:atk] *= np.linspace(0, 1, atk)
        env[-rel:] *= np.linspace(1, 0.25, rel)  # legato-ish dip, not silence
        start = int(t_cursor * sr)
        x[start : start + n] += 0.5 * tone * env
        t_cursor += dur
    x += rng.normal(0, 0.004, len(x))  # breath / room noise
    x = np.clip(x, -0.95, 0.95).astype(np.float32)
    meta = {
        "song_id": song.id,
        "title": song.title,
        "segment": song.segment,
        "variant": variant,
        "transpose_semitones": transpose,
        "drift_cents": round(drift_cents, 1),
        "dropped_notes": dropped,
        "key_shift_at_note": shift_at,
        "key_shift_semitones": shift,
        "excerpt_notes": len(notes),
        "excerpt_start": excerpt_start,
        "excerpt_mode": excerpt_mode,
        "duration_s": round(len(x) / sr, 2),
        # Ground truth actually rendered (after drops/errors/shift), so
        # extraction error can be measured separately from matcher
        # error. Added 2026-12-18; before this the benchmark could not
        # tell a bad extraction from a bad ranking.
        "performed_notes": [[round(m, 3), round(d, 3)] for m, d in performed],
    }
    return x, meta
