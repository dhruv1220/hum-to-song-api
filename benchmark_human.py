#!/usr/bin/env python3
"""Human-hum gate benchmark: prototype vs ACRCloud (the kill rule).

Reads a directory of hum recordings plus a ground-truth CSV:

    file,title,artist,segment,quality
    01-tum-hi-ho.wav,Tum Hi Ho,Arijit Singh,bollywood,good
    ...

Runs the prototype matcher (seed DB + ingested catalog when present)
on every hum. If ACRCLOUD_HOST / ACRCLOUD_ACCESS_KEY /
ACRCLOUD_ACCESS_SECRET are set in the environment (from Dhruv's own
trial signup -- never create an account in his name), also runs each
hum through ACRCloud's identify API and reports the head-to-head.
Without those variables it reports prototype-only and says so; a
prototype-only run does NOT satisfy the kill-rule gate.

Kill rule (product-brief-2026-12-11.md): prototype top-1 must beat
ACRCloud top-1 on the human set, or stop before the hosted API.

Usage:
    python3 benchmark_human.py hums/ hums/ground_truth.csv [--out results/human-gate.json]
    python3 benchmark_human.py hums/ hums/ground_truth.csv --preflight
WAV natively; m4a/mp3/ogg/webm via ffmpeg when present -- phone
recordings go in as-is, no conversion step.

--preflight validates the hum set WITHOUT calling ACRCloud (missing
files, undecodable audio, silence, clipping, too few extracted notes),
so a bad recording is caught before it burns trial quota. Run it
first; fix or re-record flagged files; then run the real gate.
Ground-truth rows may carry a `slot` column (see gate_kit.py:
in_db / placeholder / coverage_probe); results are then also broken
out by slot, separating matcher quality from catalog coverage.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import hmac
import json
import os
import re
import time
import urllib.request
import uuid

from humto.catalog import default_catalog_path, load_matcher
from humto.match import Matcher
from humto.melodies import SEED_SONGS
from humto.pitch import decode_audio_bytes, extract_hypotheses_from_audio


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).strip()


def title_matches(candidate_title: str, truth_title: str) -> bool:
    """Loose title equality: normalized containment either way.

    Candidate titles come as "Title — Artist" (catalog) or
    "Title (Film)" (seed); ground truth is the plain song title.
    """
    cand, truth = _norm(candidate_title), _norm(truth_title)
    if not truth:
        return False
    return truth in cand or cand in truth


def acr_signature(access_key: str, access_secret: str, timestamp: int,
                  data_type: str = "audio") -> str:
    """ACRCloud identify API signature (HMAC-SHA1, base64).

    Per ACRCloud's documented identify flow; unverified against a
    live trial until Dhruv's signup exists.
    """
    string_to_sign = "\n".join([
        "POST", "/v1/identify", access_key, data_type, "1", str(timestamp),
    ])
    digest = hmac.new(access_secret.encode(), string_to_sign.encode(),
                      hashlib.sha1).digest()
    return base64.b64encode(digest).decode()


def acr_identify(wav_path: str, host: str, access_key: str,
                 access_secret: str) -> list[dict]:
    """One ACRCloud identify call; returns ranked {title, artist} list."""
    with open(wav_path, "rb") as f:
        sample = f.read()
    timestamp = int(time.time())
    fields = {
        "access_key": access_key,
        "data_type": "audio",
        "signature_version": "1",
        "signature": acr_signature(access_key, access_secret, timestamp),
        "timestamp": str(timestamp),
        "sample_bytes": str(len(sample)),
    }
    boundary = uuid.uuid4().hex
    body = b""
    for name, value in fields.items():
        body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                 f'name="{name}"\r\n\r\n{value}\r\n').encode()
    body += (f"--{boundary}\r\nContent-Disposition: form-data; "
             f'name="sample"; filename="hum.wav"\r\n'
             "Content-Type: application/octet-stream\r\n\r\n").encode()
    body += sample + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"https://{host}/v1/identify", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read())
    music = (payload.get("metadata") or {}).get("music") or []
    humming = (payload.get("metadata") or {}).get("humming") or []
    out = []
    for item in humming + music:
        artists = ", ".join(a.get("name", "") for a in item.get("artists", []))
        out.append({"title": item.get("title", ""), "artist": artists,
                    "score": item.get("score")})
    return out


def score(rows: list[dict], key: str) -> dict:
    n = len(rows)
    return {
        "n": n,
        "top1": round(sum(r[key]["top1_hit"] for r in rows) / n, 3) if n else None,
        "top5": round(sum(r[key]["top5_hit"] for r in rows) / n, 3) if n else None,
    }


def preflight(hum_dir: str, truth: list[dict]) -> list[dict]:
    """Validate recordings before any ACRCloud call. Returns problems.

    Checks per row: file exists, decodes, 4-60s, not silent
    (RMS < -50 dBFS), not hard-clipped (>1% samples at full scale),
    and pitch extraction finds >=5 notes. A hum failing any of these
    would score as a miss for both systems and waste a gate slot.
    """
    import math

    problems = []
    seen = set()
    for t in truth:
        name = t["file"]
        if name in seen:
            problems.append({"file": name, "problem": "duplicate row"})
            continue
        seen.add(name)
        path = os.path.join(hum_dir, name)
        if not os.path.exists(path):
            problems.append({"file": name, "problem": "missing file"})
            continue
        try:
            with open(path, "rb") as f:
                x, sr = decode_audio_bytes(f.read())
        except (OSError, ValueError) as e:
            problems.append({"file": name, "problem": f"undecodable: {e}"})
            continue
        dur = len(x) / sr
        if dur < 4:
            problems.append({"file": name,
                             "problem": f"too short ({dur:.1f}s, want 10-15s)"})
            continue
        rms = float((x.astype("float64") ** 2).mean() ** 0.5)
        if rms <= 0 or 20 * math.log10(rms) < -50:
            problems.append({"file": name, "problem": "silent / near-silent"})
            continue
        clipped = float((abs(x) >= 0.999).mean())
        if clipped > 0.01:
            problems.append({"file": name,
                             "problem": f"hard-clipped ({clipped:.1%} of samples)"})
            continue
        notes, _, wide = extract_hypotheses_from_audio(path)
        if max(len(notes), len(wide)) < 5:
            problems.append({"file": name,
                             "problem": f"only {len(notes)} notes extracted"})
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("hum_dir")
    ap.add_argument("ground_truth_csv")
    ap.add_argument("--catalog", default=None,
                    help="default: data/catalog.npz if present, else .jsonl")
    ap.add_argument("--out", default="results/human-gate.json")
    ap.add_argument("--preflight", action="store_true",
                    help="validate recordings only; no matcher/ACRCloud run")
    args = ap.parse_args()

    with open(args.ground_truth_csv, newline="") as f:
        truth = list(csv.DictReader(f))
    if args.preflight:
        problems = preflight(args.hum_dir, truth)
        for p in problems:
            print(f"PROBLEM {p['file']}: {p['problem']}")
        print(f"preflight: {len(truth) - len(problems)}/{len(truth)} hums OK"
              + ("" if not problems else " — fix flagged files before the gate run"))
        return 1 if problems else 0
    catalog_path = args.catalog or default_catalog_path()
    if os.path.exists(catalog_path):
        matcher = load_matcher(SEED_SONGS, catalog_path)
    else:
        matcher = Matcher(SEED_SONGS)
    songs = matcher.songs
    acr = {k: os.environ.get(f"ACRCLOUD_{k}")
           for k in ("HOST", "ACCESS_KEY", "ACCESS_SECRET")}
    run_acr = all(acr.values())
    print(f"{len(truth)} hums, DB {len(songs)} songs, "
          f"ACRCloud {'ON' if run_acr else 'OFF (prototype-only, not the gate)'}")
    if run_acr:
        problems = preflight(args.hum_dir, truth)
        if problems:
            for p in problems:
                print(f"PROBLEM {p['file']}: {p['problem']}")
            print("aborting before ACRCloud calls: fix flagged recordings "
                  "(trial quota is finite)")
            return 1

    rows = []
    for t in truth:
        path = os.path.join(args.hum_dir, t["file"])
        notes, coarse, wide = extract_hypotheses_from_audio(path)
        top = matcher.identify_ensemble(notes, coarse, wide, top_k=5)
        proto_titles = [m.song.title for m in top]
        row = {
            "file": t["file"], "title": t["title"],
            "artist": t.get("artist", ""), "segment": t.get("segment", ""),
            "quality": t.get("quality", ""), "slot": t.get("slot", ""),
            "extracted_notes": len(notes),
            "prototype": {
                "top5": proto_titles,
                "top1_hit": bool(proto_titles
                                 and title_matches(proto_titles[0], t["title"])),
                "top5_hit": any(title_matches(x, t["title"])
                                for x in proto_titles),
            },
        }
        if run_acr:
            t0 = time.time()
            cands = acr_identify(path, acr["HOST"], acr["ACCESS_KEY"],
                                 acr["ACCESS_SECRET"])
            titles = [c["title"] for c in cands[:5]]
            row["acrcloud"] = {
                "top5": titles, "latency_s": round(time.time() - t0, 2),
                "top1_hit": bool(titles and title_matches(titles[0], t["title"])),
                "top5_hit": any(title_matches(x, t["title"]) for x in titles),
            }
        rows.append(row)
        print(f"{t['file']}: proto top1={row['prototype']['top1_hit']} "
              f"top5={row['prototype']['top5_hit']}"
              + (f" acr top1={row['acrcloud']['top1_hit']}" if run_acr else ""))

    summary = {"kind": "human-hum gate" if run_acr else
               "human hums, prototype-only (NOT the gate: no ACRCloud run)",
               "db_size": len(songs), "prototype": score(rows, "prototype")}
    if run_acr:
        summary["acrcloud"] = score(rows, "acrcloud")
        summary["kill_rule"] = (
            "PASS: prototype top-1 beats ACRCloud"
            if summary["prototype"]["top1"] > summary["acrcloud"]["top1"]
            else "FAIL: prototype top-1 does not beat ACRCloud — stop")
    for field in ("segment", "quality", "slot"):
        groups = {}
        for r in rows:
            groups.setdefault(r[field] or "?", []).append(r)
        summary[f"by_{field}"] = {
            g: {"prototype": score(rs, "prototype"),
                **({"acrcloud": score(rs, "acrcloud")} if run_acr else {})}
            for g, rs in sorted(groups.items())}
    print(json.dumps(summary, indent=2))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
