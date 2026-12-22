"""Load an ingested reference catalog (see ingest.py)."""

from __future__ import annotations

import json

from .melodies import Song


def load_catalog(path: str) -> list[Song]:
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
