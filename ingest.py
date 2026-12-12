#!/usr/bin/env python3
"""Build the reference catalog from a MIDI corpus directory.

Expects the Lakh "clean_midi" layout (Artist/Title.mid) but works on any
tree of .mid files. For each file: parse, extract the lead melody
(humto.midi.extract_melody), filter to plausible sung melodies, dedupe by
(artist, title). Output: data/catalog.jsonl, one song per line:
{id, title, artist, segment, notes: [[midi, beats], ...]}.

Data attribution: Lakh MIDI Dataset (CC-BY 4.0), Colin Raffel,
https://colinraffel.com/projects/lmd/ — the catalog file itself is a
derived work and is not committed to the repo (see .gitignore).

Usage: python3 ingest.py data/clean_midi [--out data/catalog.jsonl] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from humto.midi import extract_melody, read_midi

MIN_NOTES = 12
MAX_NOTES = 600


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80]


def plausible(melody: list[tuple[int, float]]) -> bool:
    if not (MIN_NOTES <= len(melody) <= MAX_NOTES):
        return False
    pitches = [p for p, _ in melody]
    if min(pitches) < 36 or max(pitches) > 96:
        return False
    # A lead melody moves mostly by step/small leap; reject arpeggio/chord
    # tracks and random-note tracks by interval profile.
    intervals = [abs(pitches[i + 1] - pitches[i]) for i in range(len(pitches) - 1)]
    if not intervals:
        return False
    stepwise = sum(1 for v in intervals if v <= 5) / len(intervals)
    return stepwise >= 0.65


def ingest(root: str, out_path: str, limit: int | None = None) -> dict:
    seen: set[tuple[str, str]] = set()
    stats = {"files": 0, "kept": 0, "parse_errors": 0, "filtered": 0, "dupes": 0}
    t0 = time.time()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as out:
        for dirpath, _dirs, files in os.walk(root):
            for name in sorted(files):
                if not name.lower().endswith((".mid", ".midi")):
                    continue
                stats["files"] += 1
                if limit and stats["files"] > limit:
                    break
                artist = os.path.basename(dirpath)
                title = os.path.splitext(name)[0]
                key = (artist.lower(), title.lower())
                if key in seen:
                    stats["dupes"] += 1
                    continue
                seen.add(key)
                try:
                    mf = read_midi(os.path.join(dirpath, name))
                    melody = extract_melody(mf)
                except Exception:
                    stats["parse_errors"] += 1
                    continue
                if not plausible(melody):
                    stats["filtered"] += 1
                    continue
                stats["kept"] += 1
                out.write(json.dumps({
                    "id": f"{slug(artist)}--{slug(title)}",
                    "title": title,
                    "artist": artist,
                    "segment": "catalog",
                    "notes": [[p, round(d, 3)] for p, d in melody],
                }) + "\n")
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="data/catalog.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    print(json.dumps(ingest(args.root, args.out, args.limit), indent=2))
