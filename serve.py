#!/usr/bin/env python3
"""Serve the hum-to-song API: POST /v1/identify-hum.

Usage: python3 serve.py [--host 127.0.0.1] [--port 8000] [--catalog PATH]
API keys come from the HUMTO_API_KEYS env var (comma-separated); unset
means open dev mode (anyone who can reach the port can identify).
Searches the seed DB plus the ingested catalog when present, like
identify.py (--catalog none for seed-only).

Hosted-shape knobs (flag wins over env):
  --rate-per-minute / HUMTO_RATE_PER_MINUTE  per-key limit (default 60)
  --daily-quota     / HUMTO_DAILY_QUOTA      per-key identifications/day
                                             (default unlimited; the
                                             free tier is e.g. 100)
  --max-concurrent  / HUMTO_MAX_CONCURRENT   identifications in flight
                                             (default 4; beyond -> 503)
  --usage-log       / HUMTO_USAGE_LOG        append-only usage log path;
                                             survives restarts, stores
                                             key hashes only
  --workers         / HUMTO_WORKERS          forked identify worker
                                             processes (default 1 =
                                             in-process; >1 escapes the
                                             GIL under parallel load)

    HUMTO_API_KEYS=dev-key HUMTO_DAILY_QUOTA=100 python3 serve.py
curl -X POST --data-binary @hum.wav -H "X-API-Key: <key>" \
        http://127.0.0.1:8000/v1/identify-hum
"""

from __future__ import annotations

import argparse
import os
import sys

from humto.catalog import default_catalog_path, load_matcher
from humto.match import Matcher
from humto.melodies import SEED_SONGS
from humto.server import (DEFAULT_MAX_CONCURRENT, DEFAULT_RATE_PER_MINUTE,
                          IdentifyServer, make_worker_pool)


def _env_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"{name} must be an integer, got {raw!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--catalog", default=None,
                    help="catalog .npz/.jsonl path, or 'none' for seed-only")
    ap.add_argument("--rate-per-minute", type=int, default=None)
    ap.add_argument("--daily-quota", type=int, default=None)
    ap.add_argument("--max-concurrent", type=int, default=None)
    ap.add_argument("--usage-log", default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    rate = args.rate_per_minute
    if rate is None:
        rate = _env_int("HUMTO_RATE_PER_MINUTE", DEFAULT_RATE_PER_MINUTE)
    quota = args.daily_quota
    if quota is None:
        quota = _env_int("HUMTO_DAILY_QUOTA", None)
    max_concurrent = args.max_concurrent
    if max_concurrent is None:
        max_concurrent = _env_int("HUMTO_MAX_CONCURRENT",
                                  DEFAULT_MAX_CONCURRENT)
    usage_log = args.usage_log or os.environ.get("HUMTO_USAGE_LOG") or None
    workers = args.workers
    if workers is None:
        workers = _env_int("HUMTO_WORKERS", 1)
    if workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.max_concurrent is None and not os.environ.get(
            "HUMTO_MAX_CONCURRENT"):
        # In-flight slots should cover every worker, else workers
        # idle behind the 503 gate.
        max_concurrent = max(max_concurrent, workers)

    catalog = args.catalog or default_catalog_path()
    if catalog != "none" and os.path.exists(catalog):
        matcher = load_matcher(SEED_SONGS, catalog)
        print(f"catalog: {len(matcher.songs) - len(SEED_SONGS)} songs "
              f"from {catalog}")
    else:
        print("catalog: none found, seed DB only")
        matcher = Matcher(SEED_SONGS)
    songs = matcher.songs

    keys = {k.strip() for k in os.environ.get("HUMTO_API_KEYS", "").split(",")
            if k.strip()}
    if not keys:
        print("WARNING: HUMTO_API_KEYS unset -- open dev mode, no auth",
              file=sys.stderr)
    identify_fn, pool = (make_worker_pool(matcher, workers)
                         if workers > 1 else (None, None))
    try:
        server = IdentifyServer((args.host, args.port), matcher,
                                api_keys=keys, rate_per_minute=rate,
                                daily_quota=quota,
                                max_concurrent=max_concurrent,
                                usage_log_path=usage_log,
                                identify_fn=identify_fn)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"hum-to-song API on http://{args.host}:{args.port} "
          f"({len(songs)} songs, auth={'api-key' if keys else 'open'}, "
          f"rate={rate}/min/key, "
          f"daily_quota={quota if quota is not None else 'unlimited'}, "
          f"max_concurrent={max_concurrent}, workers={workers}, "
          f"usage_log={usage_log or 'in-memory'})")
    print("POST /v1/identify-hum with raw audio bytes (WAV/m4a/mp3/ogg/webm); "
          "GET /healthz; GET /v1/usage")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
