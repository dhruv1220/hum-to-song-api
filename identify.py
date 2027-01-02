#!/usr/bin/env python3
"""Identify a hummed/sung/whistled melody from an audio file.

Usage: python3 identify.py path/to/hum.m4a [--top-k 5] [--catalog PATH]
Searches the seed DB plus the ingested catalog when present
(data/catalog.npz preferred, else data/catalog.jsonl; --catalog
overrides, --catalog none for seed-only).
WAV is parsed natively; m4a/mp3/ogg/webm decode via ffmpeg when present.
"""

from __future__ import annotations

import argparse
import os
import sys

from humto.catalog import default_catalog_path, load_matcher
from humto.match import Matcher
from humto.melodies import SEED_SONGS
from humto.pitch import extract_hypotheses_from_audio


def _matcher(path: str | None) -> Matcher:
    if path != "none":
        candidate = path or default_catalog_path()
        if candidate and os.path.exists(candidate):
            matcher = load_matcher(SEED_SONGS, candidate)
            print(f"catalog: {len(matcher.songs) - len(SEED_SONGS)} "
                  f"songs from {candidate}")
            return matcher
    print("catalog: none found, seed DB only")
    return Matcher(SEED_SONGS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--catalog", default=None,
                    help="catalog .npz/.jsonl path, or 'none' for seed-only")
    args = ap.parse_args()

    notes, coarse, wide = extract_hypotheses_from_audio(args.audio)
    print(f"extracted {len(notes)} notes: {[n.midi for n in notes]}")
    if max(len(notes), len(wide)) < 3:
        print("too few notes to identify — hum 10-15s, one clear melodic line")
        return 1
    matcher = _matcher(args.catalog)
    for rank, m in enumerate(matcher.identify_ensemble(notes, coarse, wide, top_k=args.top_k), 1):
        print(f"{rank}. {m.song.title} [{m.song.segment}] "
              f"confidence={m.confidence:.2f} cost/interval={m.cost_per_interval:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
