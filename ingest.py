#!/usr/bin/env python3
"""Build the reference catalog from a MIDI corpus directory.

Expects the Lakh "clean_midi" layout (Artist/Title.mid) but works on any
tree of .mid files. For each file: parse, extract the lead melody
(humto.midi.extract_candidates, ranked; first plausible candidate wins),
filter to plausible sung melodies, dedupe by
(artist, title) and by exact collapsed-interval melody. Output:
data/catalog.jsonl, one song per line:
{id, title, artist, segment, notes: [[midi, beats], ...]}.

Melody dedupe matters: Lakh clean_midi carries the same song as many
files ("Eternal Flame.1.mid" ... "Eternal Flame.8.mid", plus variant
titles/artists), and an audit on 2026-12-16 found 661 exact-duplicate
groups covering 1,607 of 4,824 catalog songs (33%). Copies waste
candidate-pool and top-5 slots and make measured top-1 understate
real accuracy (returning copy .2 for truth .5 is the right song).
One representative per identical melody is kept, preferring a title
without a trailing ".N" copy suffix. Genuinely different songs with an
identical melody (covers) collapse to one entry, which is the right
behavior for hum identification.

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
from humto.catalog import save_catalog_binary
from humto.melodies import Song
from humto.midi import extract_candidates, read_midi

MIN_NOTES = 12
MAX_NOTES = 600
# After run-length collapsing repeated notes (the matcher's space), a
# reference needs enough distinct melodic content to be identifiable;
# below this it is an impostor magnet, not a song. The 2026-12-16 audit
# found 32 catalog entries collapsing to a single note.
MIN_COLLAPSED_NOTES = 8
MIN_DISTINCT_PITCHES = 4


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80]


def collapsed_pitches(melody: list[tuple[int, float]]) -> list[int]:
    """Pitches with consecutive repeats merged (the matcher's space)."""
    out: list[int] = []
    for p, _ in melody:
        if not out or out[-1] != p:
            out.append(p)
    return out


def melody_key(melody: list[tuple[int, float]]) -> tuple[int, ...]:
    """Exact-duplicate key: collapsed interval sequence (key-invariant)."""
    pitches = collapsed_pitches(melody)
    return tuple(pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1))


def plausible(melody: list[tuple[int, float]]) -> bool:
    if not (MIN_NOTES <= len(melody) <= MAX_NOTES):
        return False
    pitches = [p for p, _ in melody]
    if min(pitches) < 36 or max(pitches) > 96:
        return False
    collapsed = collapsed_pitches(melody)
    if len(collapsed) < MIN_COLLAPSED_NOTES:
        return False
    if len(set(collapsed)) < MIN_DISTINCT_PITCHES:
        return False
    # A lead melody moves mostly by step/small leap; reject arpeggio/chord
    # tracks and random-note tracks by interval profile.
    intervals = [abs(pitches[i + 1] - pitches[i]) for i in range(len(pitches) - 1)]
    if not intervals:
        return False
    stepwise = sum(1 for v in intervals if v <= 5) / len(intervals)
    return stepwise >= 0.65


def _representative_rank(row: dict) -> tuple:
    """Prefer a clean title (no trailing '.N' copy suffix), then shortest."""
    title = row["title"]
    suffixed = bool(re.search(r"\.\d+$", title))
    return (suffixed, len(title), title.lower())


def dedupe_melodies(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop exact collapsed-interval duplicates, keeping one representative.

    Rows are catalog dicts with a "notes" list of [midi, beats]. Returns
    (kept rows in first-seen group order, number dropped).
    """
    best: dict[tuple[int, ...], dict] = {}
    order: list[tuple[int, ...]] = []
    dropped = 0
    for row in rows:
        key = melody_key([(int(p), float(d)) for p, d in row["notes"]])
        if key not in best:
            best[key] = row
            order.append(key)
        else:
            dropped += 1
            if _representative_rank(row) < _representative_rank(best[key]):
                best[key] = row
    return [best[k] for k in order], dropped


def _interval_trigrams(melody: list[tuple[int, float]]) -> set[tuple[int, ...]]:
    key = melody_key(melody)
    return {key[i:i + 3] for i in range(len(key) - 2)}


# Same (artist, normalized title) copies whose melodies are near-identical
# (interval-trigram Jaccard vs the representative at least this) are the
# same song extracted slightly differently; merge them. The gate matters:
# most same-title copies are DIFFERENT arrangements/tracks (2026-12-17
# audit: 339 title groups, 761 songs, median within-group Jaccard 0.07),
# and merging those wholesale cost 2.6 points of proxy top-1, while the
# similarity-gated merge (3,714 -> 3,666 songs) gained top-1
# 38.8% -> 39.2%, top-5 46.2% -> 46.4% on identical 500 proxy queries.
NEAR_DUP_JACCARD = 0.5


def merge_near_duplicates(rows: list[dict]) -> tuple[list[dict], int]:
    """Merge same-title near-duplicate copies (see NEAR_DUP_JACCARD).

    Representative: clean title (no ".N" suffix), then longest melody.
    A group merges only if every copy is similar to the representative;
    otherwise all copies stay (different arrangements are different
    references). Returns (kept rows, number dropped).
    """
    groups: dict[tuple[str, str], list[dict]] = {}
    order: list[tuple[str, str]] = []
    for row in rows:
        title = re.sub(r"\s+", " ",
                       re.sub(r"\.\d+$", "", row["title"].strip()).lower())
        key = (row["artist"].lower(), title)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)
    kept: list[dict] = []
    dropped = 0
    for key in order:
        group = groups[key]
        if len(group) == 1:
            kept.append(group[0])
            continue
        rep = max(group, key=lambda r: (
            not re.search(r"\.\d+$", r["title"].strip()), len(r["notes"])))
        rep_tri = _interval_trigrams(
            [(int(p), float(d)) for p, d in rep["notes"]])
        mergeable = True
        for row in group:
            if row is rep:
                continue
            tri = _interval_trigrams(
                [(int(p), float(d)) for p, d in row["notes"]])
            union = tri | rep_tri
            jaccard = len(tri & rep_tri) / len(union) if union else 0.0
            if jaccard < NEAR_DUP_JACCARD:
                mergeable = False
                break
        if mergeable:
            kept.append(rep)
            dropped += len(group) - 1
        else:
            kept.extend(group)
    return kept, dropped


def ingest(root: str, out_path: str, limit: int | None = None) -> dict:
    seen: set[tuple[str, str]] = set()
    stats = {"files": 0, "kept": 0, "parse_errors": 0, "filtered": 0,
             "dupes": 0, "melody_dupes": 0, "near_dupes": 0}
    rows: list[dict] = []
    t0 = time.time()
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
                # Ranked (track, channel) candidates, best lead first;
                # take the first that is a plausible sung melody. The
                # pre-2026-12-19 ingest judged only the single densest
                # track and dropped the song if it failed, even when a
                # named MELODY track was present (audit: 233/368
                # implausible picks in a 500-file sample had a plausible
                # alternative track).
                melody = next(
                    (c.melody for c in extract_candidates(mf)
                     if plausible(c.melody)), [])
            except Exception:
                stats["parse_errors"] += 1
                continue
            if not melody:
                stats["filtered"] += 1
                continue
            rows.append({
                "id": f"{slug(artist)}--{slug(title)}",
                "title": title,
                "artist": artist,
                "segment": "catalog",
                "notes": [[p, round(d, 3)] for p, d in melody],
            })
    rows, stats["melody_dupes"] = dedupe_melodies(rows)
    rows, stats["near_dupes"] = merge_near_duplicates(rows)
    stats["kept"] = len(rows)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    # Binary sibling for cold start (humto/catalog.py): same songs,
    # ~0.9s load instead of ~3.3s JSON parse at catalog scale.
    if out_path.endswith(".jsonl"):
        save_catalog_binary(out_path[: -len(".jsonl")] + ".npz", [
            Song(id=r["id"], title=f"{r['title']} — {r['artist']}",
                 segment=r["segment"],
                 notes=tuple(map(tuple, r["notes"])), verified=False)
            for r in rows
        ])
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="data/catalog.jsonl")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    print(json.dumps(ingest(args.root, args.out, args.limit), indent=2))
