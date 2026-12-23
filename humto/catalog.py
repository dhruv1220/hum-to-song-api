"""Load an ingested reference catalog (see ingest.py).

Two formats: JSONL (one song per line, human-inspectable, what
ingest.py writes) and a binary .npz sibling for cold start. At
12,687 songs / 3.3M notes JSON parsing + tuple construction costs
~3.3s of the ~6.8s load+init; the binary format (flat midi/beats
arrays + offsets, one C-speed zip into note pairs) loads in ~0.9s
with bit-identical songs (2026-12-23,
results/binary-catalog-2026-12-23.md). load_catalog dispatches on
the .npz extension; ingest.py writes both.
"""

from __future__ import annotations

import json
import os

import numpy as np

from .melodies import Song


def default_catalog_path() -> str:
    """data/catalog.npz when present (fast load), else the JSONL."""
    if os.path.exists("data/catalog.npz"):
        return "data/catalog.npz"
    return "data/catalog.jsonl"


def load_catalog(path: str) -> list[Song]:
    if path.endswith(".npz"):
        return _load_binary(path)
    songs = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            songs.append(Song(
                id=row["id"],
                title=f"{row['title']} — {row['artist']}",
                segment=row.get("segment", "catalog"),
                # JSON numbers are already int/float; map(tuple, ...)
                # skips 2.4M Python-level conversions at catalog scale.
                notes=tuple(map(tuple, row["notes"])),
                verified=False,
            ))
    return songs


def save_catalog_binary(path: str, songs: list[Song]) -> None:
    """Write songs as flat arrays: ids/titles/segments + note offsets
    into concatenated midi (int16) and beats (float64, exact)."""
    lens = np.array([len(s.notes) for s in songs], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(lens)))
    midis = np.empty(offsets[-1], dtype=np.int16)
    beats = np.empty(offsets[-1], dtype=np.float64)
    for song, start in zip(songs, offsets):
        if song.notes:
            arr = np.asarray(song.notes, dtype=np.float64)
            midis[start:start + len(song.notes)] = arr[:, 0]
            beats[start:start + len(song.notes)] = arr[:, 1]
    np.savez(
        path,
        ids=np.array([s.id for s in songs]),
        titles=np.array([s.title for s in songs]),
        segments=np.array([s.segment for s in songs]),
        offsets=offsets,
        midis=midis,
        beats=beats,
    )


def _load_binary(path: str) -> list[Song]:
    with np.load(path) as z:
        ids, titles, segments = z["ids"], z["titles"], z["segments"]
        offsets, midis, beats = z["offsets"], z["midis"], z["beats"]
    # One zip over all 3.3M notes, then per-song tuple slices of the
    # shared pair list: building pairs per song in Python was ~2s.
    pairs = list(zip(midis.tolist(), beats.tolist()))
    return [
        Song(
            id=str(ids[i]),
            title=str(titles[i]),
            segment=str(segments[i]),
            notes=tuple(pairs[int(offsets[i]):int(offsets[i + 1])]),
            verified=False,
        )
        for i in range(len(ids))
    ]
