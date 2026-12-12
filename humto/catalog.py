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
                notes=tuple((int(p), float(d)) for p, d in row["notes"]),
                verified=False,
            ))
    return songs
