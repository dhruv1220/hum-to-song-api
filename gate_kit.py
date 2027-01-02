#!/usr/bin/env python3
"""Generate the 50-hum gate recording kit (the kill-rule benchmark).

The gate (product-brief-2026-12-11.md): prototype vs ACRCloud on 50
human hums, top-1/top-5. This script makes Dhruv's part mechanical:
it emits a pre-filled ground_truth.csv + recording checklist with
exact filenames, so recording is just "hum the hook, save as NN-*.m4a".

Slot design (each slot is labeled, and benchmark_human.py reports by
slot, because the three kinds measure different things):

- in_db (35): song is in our reference DB. Measures matcher quality —
  the fair head-to-head against ACRCloud.
- placeholder (12): Bollywood seed hooks hand-encoded from memory
  (verified=False in humto/melodies.py). Measures the Bollywood
  catalog gap as it stands today; a miss here may be our encoding,
  not the matcher.
- coverage_probe (6 pop + 3 Bollywood): modern hits NOT in our DB
  (the Lakh-derived catalog skews pre-2005; verified 2026-12-29:
  Perfect / Shape of You / Someone Like You / Counting Stars /
  Viva La Vida / Let Her Go all absent). Prototype is expected to
  miss these; they quantify catalog coverage vs ACRCloud's ~1M songs
  instead of silently rigging the set either way.

Every in_db slot is self-checked before the kit is written: a clean
synthesized "good" hum of the song's hook must identify back to the
same title (top-5). A slot that fails even that would waste a human
hum, so obscure picks iterate candidates until 15 pass, and pop
failures are reported loudly rather than silently kept.

Usage:
    python3 gate_kit.py [--out gate-kit] [--seed 20261229] [--no-self-check]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_human import title_matches
from humto.catalog import default_catalog_path, load_catalog, load_matcher
from humto.melodies import SEED_SONGS, Song
from humto.pitch import extract_hypotheses
from humto.synth import synthesize_hum

# (title, artist) — verified present in data/catalog.jsonl 2026-12-29.
POP_IN_DB = [
    ("Hey Jude", "The Beatles"), ("Yesterday", "The Beatles"),
    ("Let It Be", "The Beatles"), ("Imagine", "John Lennon"),
    ("Bohemian Rhapsody", "Queen"), ("Dancing Queen", "ABBA"),
    ("Billie Jean", "Michael Jackson"), ("Hotel California", "Eagles"),
    ("Wonderwall", "Oasis"), ("My Heart Will Go On", "Celine Dion"),
    ("Smells Like Teen Spirit", "Nirvana"),
    ("Every Breath You Take", "The Police"), ("Take On Me", "a-ha"),
    ("Africa", "Toto"),
]
POP_PROBES = [
    ("Perfect", "Ed Sheeran"), ("Shape of You", "Ed Sheeran"),
    ("Someone Like You", "Adele"), ("Counting Stars", "OneRepublic"),
    ("Viva La Vida", "Coldplay"), ("Let Her Go", "Passenger"),
]
BOLLYWOOD_PROBES = [
    ("Kesariya", "Arijit Singh"), ("Channa Mereya", "Arijit Singh"),
    ("Apna Bana Le", "Arijit Singh"),
]
QUALITIES = ["good", "good", "bad", "good", "offkey"]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def find_catalog_song(songs: list[Song], title: str, artist: str) -> Song | None:
    """Best catalog entry for (title, artist): exact title preferred,
    then the longest melody (fullest transcription)."""
    cands = [s for s in songs
             if title_matches(s.title, title)
             and artist.split()[-1].lower() in s.title.lower()]
    if not cands:
        return None
    exact = [s for s in cands
             if s.title.lower().startswith(title.lower() + " —")]
    pool = exact or cands
    return max(pool, key=lambda s: len(s.notes))


def self_check(matcher, song: Song, title: str,
               rng: np.random.Generator) -> bool:
    """Clean synth hum of the hook must come back top-5 for `title`."""
    audio, _ = synthesize_hum(song, "good", rng, excerpt_mode="hook")
    notes, coarse, wide = extract_hypotheses(audio, 16000)
    top = matcher.identify_ensemble(notes, coarse, wide, top_k=5)
    return any(title_matches(m.song.title, title) for m in top)


def obscure_candidates(songs: list[Song],
                       rng: np.random.Generator) -> list[Song]:
    """Deep cuts a person might actually know: non-hit songs by
    well-represented artists (>=50 catalog songs). Random one-hit
    artists produce unhummable slots (first kit draft picked
    "Cunhada Boa" / "Il cielo in una stanza"); a Beatles/Queen/ABBA
    deep cut is obscure relative to the pop segment but recordable.
    Copy-suffix titles ("Et maintenant.1") are excluded."""
    # Curated English-language acts: raw catalog counts are dominated
    # by Italian/French artists (Pooh, Battisti, Brassens) whose deep
    # cuts Dhruv cannot hum.
    known = {"The Beatles", "Queen", "ABBA", "Led Zeppelin", "Metallica",
             "U2", "The Rolling Stones", "Billy Joel", "John Elton",
             "Madonna", "Elvis Presley", "Nirvana", "Genesis",
             "Depeche Mode", "Eric Clapton", "Jackson Michael",
             "Celine Dion", "Roxette", "Eagles", "Oasis", "Pink Floyd",
             "David Bowie", "Bob Dylan", "Bruce Springsteen"}
    pop_titles = {t.lower() for t, _ in POP_IN_DB}
    pool = [s for s in songs if " — " in s.title
            and s.title.rsplit(" — ", 1)[-1] in known
            and 60 <= len(s.notes) <= 400
            and not re.search(r"\.\d+$", s.title.rsplit(" — ", 1)[0])
            and s.title.rsplit(" — ", 1)[0].lower() not in pop_titles
            and not _near_pop_title(s.title.rsplit(" — ", 1)[0],
                                    pop_titles)]
    order = rng.permutation(len(pool))
    return [pool[i] for i in order]


def _near_pop_title(title: str, pop_titles: set[str]) -> bool:
    """True if `title` is a variant of a pop-segment title (e.g.
    "Smell Like Teen Spirit" vs "Smells Like Teen Spirit") — the
    same song in two segments would double-count one hum."""
    words = set(re.findall(r"[a-z0-9]+", title.lower()))
    for p in pop_titles:
        pwords = set(re.findall(r"[a-z0-9]+", p))
        if words and pwords and len(words & pwords) / len(words | pwords) >= 0.6:
            return True
    return False


def build_slots(matcher, catalog_songs: list[Song], seed: int,
                do_self_check: bool) -> list[dict]:
    # catalog_songs must carry notes (load_catalog, not matcher.songs:
    # the binary fast path leaves catalog notes=() in the matcher).
    rng = np.random.default_rng(seed)
    songs = catalog_songs
    slots: list[dict] = []

    def add(title, artist, segment, slot, song=None):
        slots.append({"title": title, "artist": artist,
                      "segment": segment, "slot": slot, "song": song})

    for title, artist in POP_IN_DB:
        song = find_catalog_song(songs, title, artist)
        if song is None:
            print(f"WARNING: pop in_db slot not in catalog: {title} — {artist}")
        add(title, artist, "pop", "in_db", song)
    for title, artist in POP_PROBES:
        add(title, artist, "pop", "coverage_probe")
    for s in SEED_SONGS:
        if s.segment == "bollywood":
            title = s.title.split(" (")[0]
            add(title, "", "bollywood", "placeholder", s)
    for title, artist in BOLLYWOOD_PROBES:
        add(title, artist, "bollywood", "coverage_probe")

    obscure_needed = 50 - len(slots)
    picked = 0
    for cand in obscure_candidates(songs, rng):
        if picked >= obscure_needed:
            break
        title, artist = cand.title.rsplit(" — ", 1)
        if do_self_check and not self_check(matcher, cand, title, rng):
            continue
        add(title, artist, "obscure", "in_db", cand)
        slots[-1]["self_check"] = "pass" if do_self_check else "skipped"
        picked += 1
    if picked < obscure_needed:
        raise RuntimeError(f"only {picked}/{obscure_needed} obscure slots "
                           "passed self-check")

    if do_self_check:
        for slot in slots:
            if (slot["slot"] == "in_db" and slot["song"] is not None
                    and "self_check" not in slot):
                ok = self_check(matcher, slot["song"], slot["title"], rng)
                slot["self_check"] = "pass" if ok else "FAIL"
                if not ok:
                    print(f"WARNING: self-check FAIL (clean synth hum not "
                          f"top-5): {slot['title']} — {slot['artist']}")
    for i, slot in enumerate(slots, 1):
        slot["file"] = f"{i:02d}-{slug(slot['title'])}.m4a"
        slot["quality"] = QUALITIES[(i - 1) % len(QUALITIES)]
    return slots


def write_kit(slots: list[dict], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ground_truth.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "title", "artist", "segment", "quality", "slot"])
        for s in slots:
            w.writerow([s["file"], s["title"], s["artist"], s["segment"],
                        s["quality"], s["slot"]])
    lines = [
        "# Gate recording checklist — 50 hums",
        "",
        "Phone voice recorder, quiet room, phone ~30cm away. Hum/sing/"
        "whistle the main hook 10–15s per song. Save each file with the",
        "exact name below (m4a as-is, no conversion). Don't re-record "
        "for polish — flubs are data, especially on bad/offkey slots.",
        "Don't know a song? Swap in any song you know from the same "
        "segment and edit that row of ground_truth.csv to match.",
        "",
        "| # | file | song | segment | quality aim | slot |",
        "|---|------|------|---------|-------------|------|",
    ]
    for i, s in enumerate(slots, 1):
        who = f"{s['title']} — {s['artist']}" if s["artist"] else s["title"]
        lines.append(f"| {i} | {s['file']} | {who} | {s['segment']} | "
                     f"{s['quality']} | {s['slot']} |")
    lines += [
        "",
        "Slot meanings: in_db = in our catalog (matcher head-to-head);",
        "placeholder = Bollywood seed encoding from memory (catalog-gap",
        "measure); coverage_probe = modern hit not in our catalog",
        "(coverage measure). See gate_kit.py docstring.",
        "",
        "When done: `python3 benchmark_human.py <hum_dir> "
        "<hum_dir>/ground_truth.csv --preflight` first, then the real",
        "run with ACRCLOUD_* env vars from the trial signup.",
    ]
    with open(os.path.join(out_dir, "RECORDING_CHECKLIST.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="gate-kit")
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--no-self-check", action="store_true")
    args = ap.parse_args()

    path = default_catalog_path()
    matcher = load_matcher(SEED_SONGS, path)
    print(f"DB {len(matcher.songs)} songs")
    slots = build_slots(matcher, load_catalog(path), args.seed,
                        not args.no_self_check)
    write_kit(slots, args.out)
    summary = Counter((s["segment"], s["slot"]) for s in slots)
    print(json.dumps({f"{k[0]}/{k[1]}": v for k, v in sorted(summary.items())},
                     indent=2))
    fails = [s["title"] for s in slots if s.get("self_check") == "FAIL"]
    print(f"kit written to {args.out}/ ({len(slots)} slots, "
          f"self-check fails: {fails or 'none'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
