"""HTTP API for hum identification: POST /v1/identify-hum.

Stdlib-only (http.server) so the prototype is demoable to design
partners with zero new dependencies: send raw WAV bytes, get ranked
song candidates with calibrated confidence as JSON. This is the local
shape of the hosted API in the product brief -- API-key auth and
per-key usage counting are in; billing, rate limiting, and non-WAV
decoding (ffmpeg upstream) are hosted-deployment concerns, not here.

    curl -X POST --data-binary @hum.wav -H "X-API-Key: $KEY" \
        "http://localhost:8000/v1/identify-hum?top_k=5"

Auth: if api_keys is non-empty, X-API-Key must match one (401
otherwise). Empty/None means open dev mode -- serve.py warns loudly.
Matcher.identify is read-only over shared arrays, so a threading
server can serve concurrent identifications off one Matcher.
"""

from __future__ import annotations

import hmac
import json
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .match import Matcher
from .pitch import extract_notes_from_wav_bytes

MAX_BODY_BYTES = 25 * 1024 * 1024  # ~13 min of 16kHz mono 16-bit; hums are 10-15s
MAX_TOP_K = 20


class IdentifyServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, matcher: Matcher,
                 api_keys: set[str] | None = None,
                 max_body_bytes: int = MAX_BODY_BYTES):
        self.matcher = matcher
        self.api_keys = api_keys or set()
        self.max_body_bytes = max_body_bytes
        self.usage: dict[str, int] = {}  # api key (or "open") -> identifications
        self._usage_lock = threading.Lock()
        super().__init__(address, _Handler)

    def record_usage(self, key: str) -> None:
        with self._usage_lock:
            self.usage[key] = self.usage.get(key, 0) + 1


class _Handler(BaseHTTPRequestHandler):
    server: IdentifyServer
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep stdout for serve.py's banner
        pass

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, code: str, message: str, **extra) -> None:
        self._send_json(status, {"error": {"code": code, "message": message},
                                 **extra})

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/healthz":
            self._send_json(200, {
                "status": "ok",
                "songs": len(self.server.matcher.songs),
                "auth": "api-key" if self.server.api_keys else "open",
                "identifications_served": sum(self.server.usage.values()),
            })
        elif path == "/v1/identify-hum":
            self._error(405, "method_not_allowed",
                        "POST WAV bytes to /v1/identify-hum")
        else:
            self._error(404, "not_found", f"no route for {path}")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/v1/identify-hum":
            self._error(404, "not_found", f"no route for {parsed.path}")
            return
        key = self.headers.get("X-API-Key", "")
        if self.server.api_keys and not any(
                hmac.compare_digest(key, k) for k in self.server.api_keys):
            self._error(401, "unauthorized",
                        "missing or invalid X-API-Key header")
            return
        query = parse_qs(parsed.query)
        try:
            top_k = int(query.get("top_k", ["5"])[0])
            if not 1 <= top_k <= MAX_TOP_K:
                raise ValueError
        except ValueError:
            self._error(400, "invalid_top_k",
                        f"top_k must be an integer in 1..{MAX_TOP_K}")
            return
        length = self.headers.get("Content-Length")
        if length is None:
            self._error(411, "length_required",
                        "send the WAV as the request body with Content-Length")
            return
        try:
            length = int(length)
        except ValueError:
            self._error(400, "invalid_content_length",
                        "Content-Length must be an integer")
            return
        if length > self.server.max_body_bytes:
            self._error(413, "body_too_large",
                        f"WAV body exceeds {self.server.max_body_bytes} bytes; "
                        "hum 10-15s")
            return
        body = self.rfile.read(length)
        t0 = time.time()
        try:
            notes = extract_notes_from_wav_bytes(body)
        except (wave.Error, EOFError, ValueError) as e:
            self._error(400, "invalid_wav",
                        f"could not parse WAV body: {e}. For non-WAV audio, "
                        "convert first: ffmpeg -i in.m4a -ar 16000 -ac 1 hum.wav")
            return
        if len(notes) < 3:
            self._error(422, "too_few_notes",
                        "could not hear a melody; hum 10-15s, one clear "
                        "melodic line",
                        notes_extracted=len(notes))
            return
        matches = self.server.matcher.identify(notes, top_k=top_k)
        self.server.record_usage(key or "open")
        self._send_json(200, {
            "matches": [
                {
                    "rank": rank,
                    "id": m.song.id,
                    "title": m.song.title,
                    "segment": m.song.segment,
                    "confidence": round(m.confidence, 4),
                    "cost_per_interval": round(m.cost_per_interval, 4),
                }
                for rank, m in enumerate(matches, 1)
            ],
            "notes_extracted": len(notes),
            "elapsed_ms": round((time.time() - t0) * 1000),
        })
