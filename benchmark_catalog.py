#!/usr/bin/env python3
"""Catalog-scale proxy benchmark: hums synthesized from catalog melodies,
identified against the full ingested catalog (+ seed DB).

This measures matcher + pre-filter at real catalog scale with real
melodies as distractors. Still synthesized hums — NOT the human gate.
Note the circularity limit: query hums derive from the same extracted
melody the matcher searches, so this measures pipeline robustness and
distractor confusion, not extraction fidelity vs the original recording.

Usage: python3 benchmark_catalog.py [--n 50] [--seed 20261212] [--excerpt random|hook]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from humto.catalog import default_catalog_path, load_catalog
from humto.match import Matcher
from humto.melodies import SEED_SONGS
from humto.pitch import extract_notes
from humto.synth import SR, synthesize_hum


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--catalog", default=None,
                    help="default: data/catalog.npz if present, else .jsonl")
    ap.add_argument("--excerpt", choices=("random", "hook"), default="random",
                    help="random window (hard, unrealistic) or most-repeated "
                         "hook passage (what people actually hum)")
    args = ap.parse_args()

    catalog = load_catalog(args.catalog or default_catalog_path())
    matcher = Matcher(SEED_SONGS + catalog)
    rng = np.random.default_rng(args.seed)
    variants = (["good"] * 2 + ["bad"] * 2 + ["offkey"]) * (args.n // 5 + 1)
    rows = []
    t0 = time.time()
    for i in range(args.n):
        song = catalog[int(rng.integers(0, len(catalog)))]
        var = variants[i]
        audio, meta = synthesize_hum(song, var, rng, excerpt_mode=args.excerpt)
        notes = extract_notes(audio, SR)
        matches = matcher.identify(notes, top_k=5)
        top_ids = [m.song.id for m in matches]
        rows.append({
            "song_id": song.id, "title": song.title, "variant": var,
            "top1_hit": bool(top_ids and top_ids[0] == song.id),
            "top5_hit": song.id in top_ids,
            "got": matches[0].song.title if matches else None,
        })
    elapsed = time.time() - t0
    by_var = {}
    for var in ("good", "bad", "offkey"):
        rs = [r for r in rows if r["variant"] == var]
        if rs:
            by_var[var] = {"n": len(rs),
                           "top1": round(sum(r["top1_hit"] for r in rs) / len(rs), 3),
                           "top5": round(sum(r["top5_hit"] for r in rs) / len(rs), 3)}
    summary = {
        "kind": "synthesized-proxy at catalog scale (NOT human hums)",
        "n": args.n, "seed": args.seed, "excerpt": args.excerpt,
        "catalog_size": len(catalog), "db_size": len(SEED_SONGS) + len(catalog),
        "top1": round(sum(r["top1_hit"] for r in rows) / args.n, 3),
        "top5": round(sum(r["top5_hit"] for r in rows) / args.n, 3),
        "by_variant": by_var,
        "seconds_per_hum": round(elapsed / args.n, 2),
    }
    print(json.dumps(summary, indent=2))
    stamp = time.strftime("%Y-%m-%d")
    with open(f"results/catalog-benchmark-{stamp}-{args.excerpt}.json", "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
