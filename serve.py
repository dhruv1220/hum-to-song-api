#!/usr/bin/env python3
"""Serve the hum-to-song API locally: POST /v1/identify-hum.

Usage: python3 serve.py [--host 127.0.0.1] [--port 8000] [--catalog PATH]
API keys come from the HUMTO_API_KEYS env var (comma-separated); unset
means open dev mode (anyone who can reach the port can identify).
Searches the seed DB plus the ingested catalog when present, like
identify.py (--catalog none for seed-only).

    HUMTO_API_KEYS=dev-key python3 serve.py
    curl -X POST --data-binary @hum.wav -H "X-API-Key: dev-key" \
        http://127.0.0.1:8000/v1/identify-hum
"""

from __future__ import annotations

import argparse
import os
import sys

from humto.catalog import default_catalog_path, load_matcher
from humto.match import Matcher
from humto.melodies import SEED_SONGS
from humto.server import IdentifyServer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--catalog", default=None,
                    help="catalog .npz/.jsonl path, or 'none' for seed-only")
    args = ap.parse_args()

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
    server = IdentifyServer((args.host, args.port), matcher, api_keys=keys)
    print(f"hum-to-song API on http://{args.host}:{args.port} "
          f"({len(songs)} songs, auth={'api-key' if keys else 'open'})")
    print("POST /v1/identify-hum with raw audio bytes (WAV/m4a/mp3/ogg/webm); GET /healthz")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
