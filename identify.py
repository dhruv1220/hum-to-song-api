#!/usr/bin/env python3
"""Identify a hummed/sung/whistled melody from a WAV file.

Usage: python3 identify.py path/to/hum.wav [--top-k 5]
For non-WAV audio, convert first: ffmpeg -i in.m4a -ar 16000 -ac 1 hum.wav
"""

from __future__ import annotations

import argparse
import sys

from humto.match import Matcher
from humto.melodies import SEED_SONGS
from humto.pitch import extract_notes_from_wav


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    notes = extract_notes_from_wav(args.wav)
    print(f"extracted {len(notes)} notes: {[n.midi for n in notes]}")
    if len(notes) < 3:
        print("too few notes to identify — hum 10-15s, one clear melodic line")
        return 1
    for rank, m in enumerate(Matcher(SEED_SONGS).identify(notes, top_k=args.top_k), 1):
        print(f"{rank}. {m.song.title} [{m.song.segment}] "
              f"confidence={m.confidence:.2f} cost/interval={m.cost_per_interval:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
