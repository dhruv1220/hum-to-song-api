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


def load_matcher(extra_songs: list[Song], path: str):
    """Matcher over extra_songs + the catalog at `path`, fast path.

    For a binary (.npz) catalog the flat midi/beats arrays go
    straight into Matcher (flat=...), skipping construction of
    ~3.3M note tuples that load_catalog + Matcher would build only
    to flatten again: cold start at 12.7k songs drops from ~4.7s to
    ~1.6s (2026-12-28, results/flat-init-2026-12-28.md). Catalog
    entries in matcher.songs then carry notes=() -- identification
    uses the flat buffers, but callers needing catalog notes (query
    synthesis) must use load_catalog instead. JSONL catalogs take
    the ordinary path.
    """
    from .match import Matcher
    if not path.endswith(".npz"):
        return Matcher(list(extra_songs) + load_catalog(path))
    with np.load(path) as z:
        ids, titles, segments = z["ids"], z["titles"], z["segments"]
        offsets, midis, beats = z["offsets"], z["midis"], z["beats"]
    songs = list(extra_songs) + [
        Song(id=str(ids[i]), title=str(titles[i]),
             segment=str(segments[i]), notes=(), verified=False)
        for i in range(len(ids))]
    lens = np.concatenate((
        np.array([len(s.notes) for s in extra_songs], dtype=np.int64),
        np.diff(offsets.astype(np.int64))))
    flat_midis = np.concatenate((
        np.array([m for s in extra_songs for m, _ in s.notes],
                 dtype=np.int64),
        midis.astype(np.int64)))
    flat_beats = np.concatenate((
        np.array([d for s in extra_songs for _, d in s.notes],
                 dtype=np.float64),
        beats.astype(np.float64)))
    return Matcher(songs, flat=(flat_midis, flat_beats, lens))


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
