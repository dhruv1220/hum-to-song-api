#!/usr/bin/env python3
"""Synthesized-proxy benchmark (NOT the human-hum gate).

Generates N proxy hums from the seed DB (stratified by segment/variant),
runs pitch extraction + matching, and reports top-1/top-5 by segment and
variant. The real gate remains 50 human hums vs ACRCloud; see
benchmark-plan-2026-12-11.md.

Usage: python3 benchmark.py [--n 50] [--seed 20261212] [--save-wavs]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np

from humto.match import Matcher
from humto.melodies import SEED_SONGS
from humto.pitch import extract_notes, write_wav
from humto.synth import SR, synthesize_hum

# Stratification mirroring the planned human set: 20 pop / 15 bollywood /
# 15 other (classical+folk = "obscure" proxy); variants 20/20/10.
SEGMENT_PLAN = [("pop", 0.40), ("bollywood", 0.30), ("classical", 0.15), ("folk", 0.15)]
VARIANT_PLAN = [("good", 0.40), ("bad", 0.40), ("offkey", 0.20)]


def _plan(n: int, weights: list[tuple[str, float]]) -> list[str]:
    counts = [(name, int(round(n * w))) for name, w in weights]
    diff = n - sum(c for _, c in counts)
    counts[0] = (counts[0][0], counts[0][1] + diff)
    return [name for name, c in counts for _ in range(c)]


def run(n: int = 50, seed: int = 20261212, save_wavs: bool = False,
        out_dir: str = "results") -> dict:
    rng = np.random.default_rng(seed)
    matcher = Matcher(SEED_SONGS)
    by_segment: dict[str, list] = defaultdict(list)
    for s in SEED_SONGS:
        by_segment[s.segment].append(s)
    segments = _plan(n, SEGMENT_PLAN)
    variants = _plan(n, VARIANT_PLAN)
    rng.shuffle(segments)
    rng.shuffle(variants)

    os.makedirs(out_dir, exist_ok=True)
    if save_wavs:
        os.makedirs(os.path.join(out_dir, "proxy-wavs"), exist_ok=True)

    rows = []
    t0 = time.time()
    for i in range(n):
        seg, var = segments[i], variants[i]
        song = by_segment[seg][int(rng.integers(0, len(by_segment[seg])))]
        audio, meta = synthesize_hum(song, var, rng)
        if save_wavs:
            write_wav(os.path.join(out_dir, "proxy-wavs", f"{i:02d}-{song.id}-{var}.wav"),
                      audio, SR)
        notes = extract_notes(audio, SR)
        matches = matcher.identify(notes, top_k=5)
        top_ids = [m.song.id for m in matches]
        rows.append({
            **meta,
            "extracted_notes": len(notes),
            "top5": [{"id": m.song.id, "title": m.song.title,
                      "confidence": round(m.confidence, 3)} for m in matches],
            "top1_hit": bool(top_ids and top_ids[0] == song.id),
            "top5_hit": song.id in top_ids,
        })
    elapsed = time.time() - t0

    def agg(key: str) -> dict:
        groups: dict[str, list] = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        return {
            g: {"n": len(rs),
                "top1": round(sum(r["top1_hit"] for r in rs) / len(rs), 3),
                "top5": round(sum(r["top5_hit"] for r in rs) / len(rs), 3)}
            for g, rs in sorted(groups.items())
        }

    summary = {
        "kind": "synthesized-proxy (NOT human hums; does not satisfy kill-rule gate)",
        "n": n,
        "seed": seed,
        "db_size": len(SEED_SONGS),
        "top1": round(sum(r["top1_hit"] for r in rows) / n, 3),
        "top5": round(sum(r["top5_hit"] for r in rows) / n, 3),
        "by_segment": agg("segment"),
        "by_variant": agg("variant"),
        "seconds_total": round(elapsed, 1),
        "seconds_per_hum": round(elapsed / n, 2),
    }
    stamp = time.strftime("%Y-%m-%d")
    with open(os.path.join(out_dir, f"proxy-benchmark-{stamp}.json"), "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    with open(os.path.join(out_dir, f"proxy-benchmark-{stamp}.md"), "w") as f:
        f.write(render_markdown(summary, rows))
    return summary


def render_markdown(summary: dict, rows: list[dict]) -> str:
    lines = [
        "# Proxy benchmark — synthesized hums (NOT the human gate)",
        "",
        f"- n={summary['n']} proxy hums, seed DB={summary['db_size']} songs, "
        f"seed={summary['seed']}",
        f"- **Top-1: {summary['top1']:.0%} · Top-5: {summary['top5']:.0%}**",
        f"- Runtime: {summary['seconds_per_hum']}s/hum end-to-end (CPU, this VM)",
        "",
        "| segment | n | top-1 | top-5 |",
        "|---|---|---|---|",
    ]
    for seg, a in summary["by_segment"].items():
        lines.append(f"| {seg} | {a['n']} | {a['top1']:.0%} | {a['top5']:.0%} |")
    lines += ["", "| variant | n | top-1 | top-5 |", "|---|---|---|---|"]
    for var, a in summary["by_variant"].items():
        lines.append(f"| {var} | {a['n']} | {a['top1']:.0%} | {a['top5']:.0%} |")
    misses = [r for r in rows if not r["top1_hit"]]
    lines += ["", f"## Top-1 misses ({len(misses)})", ""]
    for r in misses:
        got = r["top5"][0]["id"] if r["top5"] else "(no match)"
        lines.append(
            f"- {r['song_id']} [{r['segment']}/{r['variant']}] -> {got} "
            f"(top5_hit={r['top5_hit']}, extracted {r['extracted_notes']} notes "
            f"from {r['excerpt_notes']}-note excerpt)"
        )
    lines += [
        "",
        "Reminder: synthesized proxy only. The kill-rule gate is 50 human",
        "hums vs ACRCloud (see ../benchmark-plan-2026-12-11.md).",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--save-wavs", action="store_true")
    args = ap.parse_args()
    s = run(n=args.n, seed=args.seed, save_wavs=args.save_wavs)
    print(json.dumps(s, indent=2))
