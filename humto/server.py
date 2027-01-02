"""HTTP API for hum identification: POST /v1/identify-hum.

Stdlib-only (http.server) so the prototype is demoable to design
partners with zero new dependencies: send raw audio bytes (WAV
natively; m4a/mp3/ogg/webm via ffmpeg), get ranked song candidates
with calibrated confidence as JSON. This is the local shape of the
hosted API in the product brief, hardened toward hosted deployment
(2026-12-30): API-key auth, per-key rate limiting (token bucket),
a per-key daily quota (the free-tier shape), bounded identify
concurrency (identification is ~0.7s of CPU at catalog scale, so
unbounded threads are a self-DoS), and usage counting that persists
across restarts in an append-only log keyed by API-key hash -- raw
keys never touch disk. Billing itself is still a hosted-deployment
concern, not here; quota/usage are the metering surface it needs.

    curl -X POST --data-binary @hum.wav -H "X-API-Key: <key>" \
        "http://localhost:8000/v1/identify-hum?top_k=5"
    curl -H "X-API-Key: <key>" http://localhost:8000/v1/usage

Auth: if api_keys is non-empty, X-API-Key must match one (401
otherwise). Empty/None means open dev mode -- serve.py warns loudly.
Rate limit and quota apply per key (the shared "open" bucket in dev
mode). Quota counts successful identifications only: a slot is
reserved before processing and refunded on any failure, so invalid
audio never burns a customer's quota, and concurrent requests
cannot race past the limit. Matcher.identify is read-only over
shared arrays, so a threading server can serve concurrent
identifications off one Matcher, up to max_concurrent at a time;
beyond that, requests get 503 + Retry-After instead of queueing
unboundedly behind CPU-bound work. Threads still share the GIL,
though: measured 2026-12-30 on the 12.7k catalog, 4 parallel
identifies took 2.9s each threaded vs 0.51s solo (BLAS thread caps
did not help -- the contention is Python-level). So serve.py can
run identification in a forked worker-process pool (--workers N):
workers inherit the loaded Matcher copy-on-write, and the same 4
parallel identifies took 1.3s wall on a 1.5-CPU VM (2.2x threaded
throughput; scales with real cores). IdentifyServer takes an
identify_fn so the pool is wiring, not a server rewrite.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .match import Matcher
from .pitch import extract_hypotheses_from_audio_bytes

MAX_BODY_BYTES = 25 * 1024 * 1024  # ~13 min of 16kHz mono 16-bit; hums are 10-15s
MAX_TOP_K = 20
DEFAULT_RATE_PER_MINUTE = 60
DEFAULT_MAX_CONCURRENT = 4


class TooFewNotes(Exception):
    """Audio decoded but no melody heard; carries the note count."""

    def __init__(self, notes_extracted: int):
        super().__init__("too few notes")
        self.notes_extracted = notes_extracted


def identify_audio(matcher: Matcher, body: bytes, top_k: int):
    """The CPU pipeline: extract notes, match. Returns (matches,
    notes_extracted); raises ValueError (invalid audio) or
    TooFewNotes. Top-level and side-effect free so it can run in a
    worker process unchanged."""
    notes, coarse, wide = extract_hypotheses_from_audio_bytes(body)
    heard = max(len(notes), len(wide))
    if heard < 3:
        raise TooFewNotes(heard)
    return (matcher.identify_ensemble(notes, coarse, wide, top_k=top_k),
            heard)


_WORKER_MATCHER: Matcher | None = None


def _identify_worker(body: bytes, top_k: int):
    assert _WORKER_MATCHER is not None  # set before fork
    return identify_audio(_WORKER_MATCHER, body, top_k)


def make_worker_pool(matcher: Matcher, workers: int):
    """ProcessPoolExecutor of forked workers sharing `matcher`
    copy-on-write. Returns (identify_fn, pool); caller shuts the
    pool down. Fork is required -- spawn would re-import and need
    the catalog reloaded per worker -- so this is Unix-only."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    global _WORKER_MATCHER
    _WORKER_MATCHER = matcher
    pool = ProcessPoolExecutor(max_workers=workers,
                               mp_context=mp.get_context("fork"))

    def identify_fn(body: bytes, top_k: int):
        return pool.submit(_identify_worker, body, top_k).result()

    return identify_fn, pool


def _key_id(key: str) -> str:
    """Stable non-secret identifier for an API key (usage/rate buckets)."""
    return hashlib.sha256((key or "open").encode()).hexdigest()[:16]


class IdentifyServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, matcher: Matcher,
                 api_keys: set[str] | None = None,
                 max_body_bytes: int = MAX_BODY_BYTES,
                 rate_per_minute: int = DEFAULT_RATE_PER_MINUTE,
                 daily_quota: int | None = None,
                 max_concurrent: int = DEFAULT_MAX_CONCURRENT,
                 usage_log_path: str | None = None,
                 identify_fn=None,
                 clock=time.time):
        if rate_per_minute < 1:
            raise ValueError("rate_per_minute must be >= 1")
        if daily_quota is not None and daily_quota < 1:
            raise ValueError("daily_quota must be >= 1 or None")
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        self.matcher = matcher
        self.api_keys = api_keys or set()
        self.max_body_bytes = max_body_bytes
        self.rate_per_minute = rate_per_minute
        self.daily_quota = daily_quota
        self.max_concurrent = max_concurrent
        self.usage_log_path = usage_log_path
        # (body, top_k) -> (matches, notes_extracted); default runs
        # the pipeline in the handler thread, serve.py --workers
        # passes a process-pool version.
        self.identify_fn = identify_fn or (
            lambda body, top_k: identify_audio(matcher, body, top_k))
        self.clock = clock
        # key hash -> total successful identifications (all time)
        self.usage: dict[str, int] = {}
        # (key hash, UTC day) -> committed + in-flight reserved count
        self._daily: dict[tuple[str, str], int] = {}
        # key hash -> [tokens, last refill epoch]
        self._buckets: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(max_concurrent)
        if usage_log_path:
            self._load_usage_log(usage_log_path)
        super().__init__(address, _Handler)

    # -- metering ----------------------------------------------------

    def _today(self) -> str:
        return datetime.fromtimestamp(
            self.clock(), tz=timezone.utc).strftime("%Y-%m-%d")

    def _load_usage_log(self, path: str) -> None:
        if not os.path.exists(path):
            return
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    key_id, day = row["key_id"], row["day"]
                except (ValueError, KeyError, TypeError):
                    continue  # a torn final write must not block startup
                self.usage[key_id] = self.usage.get(key_id, 0) + 1
                self._daily[(key_id, day)] = \
                    self._daily.get((key_id, day), 0) + 1

    def check_rate(self, key: str) -> tuple[bool, int, int]:
        """Token bucket per key. Returns (allowed, retry_after_s,
        tokens_remaining). Capacity = one minute of rate, so a
        client may burst a minute's worth then is throttled."""
        key_id = _key_id(key)
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(
                key_id, [float(self.rate_per_minute), now])
            tokens = min(float(self.rate_per_minute),
                         tokens + (now - last) * self.rate_per_minute / 60.0)
            if tokens >= 1.0:
                tokens -= 1.0
                self._buckets[key_id] = [tokens, now]
                return True, 0, int(tokens)
            self._buckets[key_id] = [tokens, now]
            retry = math.ceil((1.0 - tokens) * 60.0 / self.rate_per_minute)
            return False, max(1, retry), 0

    def reserve_quota(self, key: str) -> tuple[bool, int, str]:
        """Reserve one of today's identifications. Returns (allowed,
        retry_after_s to UTC midnight, UTC day reserved). Pair every
        successful reservation with exactly one of
        commit_usage/refund_quota, passing the day back so a request
        straddling midnight settles against the day it reserved."""
        day = self._today()
        if self.daily_quota is None:
            return True, 0, day
        slot = (_key_id(key), day)
        with self._lock:
            if self._daily.get(slot, 0) >= self.daily_quota:
                now = datetime.fromtimestamp(self.clock(), tz=timezone.utc)
                midnight = (now + timedelta(days=1)).replace(
                    hour=0, minute=0, second=0, microsecond=0)
                return False, max(1, math.ceil((midnight - now).total_seconds())), day
            self._daily[slot] = self._daily.get(slot, 0) + 1
            return True, 0, day

    def refund_quota(self, key: str, day: str | None = None) -> None:
        if self.daily_quota is None:
            return
        slot = (_key_id(key), day or self._today())
        with self._lock:
            if self._daily.get(slot, 0) > 0:
                self._daily[slot] -= 1

    def commit_usage(self, key: str, day: str | None = None) -> None:
        """Record one successful identification (daily slot was
        already counted by reserve_quota when a quota is set)."""
        key_id = _key_id(key)
        day = day or self._today()
        with self._lock:
            self.usage[key_id] = self.usage.get(key_id, 0) + 1
            if self.daily_quota is None:
                slot = (key_id, day)
                self._daily[slot] = self._daily.get(slot, 0) + 1
            if self.usage_log_path:
                with open(self.usage_log_path, "a") as f:
                    f.write(json.dumps(
                        {"ts": self.clock(), "day": day,
                         "key_id": key_id}) + "\n")

    def usage_today(self, key: str) -> int:
        with self._lock:
            return self._daily.get((_key_id(key), self._today()), 0)


class _Handler(BaseHTTPRequestHandler):
    server: IdentifyServer
    protocol_version = "HTTP/1.1"
    timeout = 30  # a stalled upload must not pin a thread forever

    def log_message(self, fmt, *args):  # keep stdout for serve.py's banner
        pass

    def _send_json(self, status: int, payload: dict,
                   headers: dict | None = None) -> None:
        request_id = uuid.uuid4().hex
        body = json.dumps({"request_id": request_id, **payload}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", request_id)
        for name, value in (headers or {}).items():
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, code: str, message: str,
               headers: dict | None = None, **extra) -> None:
        self._send_json(status, {"error": {"code": code, "message": message},
                                 **extra}, headers=headers)

    def _authorized_key(self) -> str | None:
        """The caller's API key ('' in open mode), or None after
        sending 401."""
        key = self.headers.get("X-API-Key", "")
        if self.server.api_keys and not any(
                hmac.compare_digest(key, k) for k in self.server.api_keys):
            self.close_connection = True  # body, if any, stays unread
            self._error(401, "unauthorized",
                        "missing or invalid X-API-Key header")
            return None
        return key

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/healthz":
            self._send_json(200, {
                "status": "ok",
                "songs": len(self.server.matcher.songs),
                "auth": "api-key" if self.server.api_keys else "open",
                "identifications_served": sum(self.server.usage.values()),
            })
        elif path == "/v1/usage":
            key = self._authorized_key()
            if key is None:
                return
            today = self.server.usage_today(key)
            quota = self.server.daily_quota
            self._send_json(200, {
                "identifications_today": today,
                "daily_quota": quota,
                "remaining_today": (None if quota is None
                                    else max(0, quota - today)),
                "rate_per_minute": self.server.rate_per_minute,
            })
        elif path == "/v1/identify-hum":
            self._error(405, "method_not_allowed",
                        "POST audio bytes (WAV/m4a/mp3/ogg/webm) to /v1/identify-hum")
        else:
            self._error(404, "not_found", f"no route for {path}")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/v1/identify-hum":
            self.close_connection = True
            self._error(404, "not_found", f"no route for {parsed.path}")
            return
        key = self._authorized_key()
        if key is None:
            return
        query = parse_qs(parsed.query)
        try:
            top_k = int(query.get("top_k", ["5"])[0])
            if not 1 <= top_k <= MAX_TOP_K:
                raise ValueError
        except ValueError:
            self.close_connection = True
            self._error(400, "invalid_top_k",
                        f"top_k must be an integer in 1..{MAX_TOP_K}")
            return
        length = self.headers.get("Content-Length")
        if length is None:
            self._error(411, "length_required",
                        "send the audio as the request body with Content-Length")
            return
        try:
            length = int(length)
        except ValueError:
            length = -1
        if length <= 0:
            # Also guards rfile.read(negative), which reads to EOF.
            self.close_connection = True
            self._error(400, "invalid_content_length",
                        "Content-Length must be a positive integer")
            return
        if length > self.server.max_body_bytes:
            self.close_connection = True
            self._error(413, "body_too_large",
                        f"body exceeds {self.server.max_body_bytes} bytes; "
                        "hum 10-15s")
            return
        allowed, retry_after, remaining = self.server.check_rate(key)
        rate_headers = {
            "X-RateLimit-Limit": self.server.rate_per_minute,
            "X-RateLimit-Remaining": remaining,
        }
        if not allowed:
            self.close_connection = True  # body stays unread
            self._error(429, "rate_limited",
                        f"rate limit is {self.server.rate_per_minute} "
                        "identifications/minute per API key",
                        headers={**rate_headers, "Retry-After": retry_after})
            return
        allowed, retry_after, day = self.server.reserve_quota(key)
        if not allowed:
            self.close_connection = True
            self._error(429, "quota_exceeded",
                        f"daily quota of {self.server.daily_quota} "
                        "identifications reached; resets at UTC midnight",
                        headers={**rate_headers, "Retry-After": retry_after})
            return
        committed = False
        try:
            body = self.rfile.read(length)
            if len(body) < length:
                self._error(400, "incomplete_body",
                            f"expected {length} bytes, got {len(body)}")
                return
            if not self.server._slots.acquire(blocking=False):
                self._error(503, "overloaded",
                            "too many identifications in flight; retry shortly",
                            headers={"Retry-After": 1})
                return
            try:
                t0 = time.time()
                try:
                    matches, notes_extracted = self.server.identify_fn(
                        body, top_k)
                except TooFewNotes as e:
                    self._error(422, "too_few_notes",
                                "could not hear a melody; hum 10-15s, one clear "
                                "melodic line",
                                notes_extracted=e.notes_extracted)
                    return
                except ValueError as e:
                    self._error(400, "invalid_audio", str(e))
                    return
            finally:
                self.server._slots.release()
            self.server.commit_usage(key, day)
            committed = True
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
                "notes_extracted": notes_extracted,
                "elapsed_ms": round((time.time() - t0) * 1000),
            }, headers=rate_headers)
        finally:
            if not committed:
                # Invalid audio, overload, disconnect: the customer
                # was not served, so the reserved slot goes back.
                self.server.refund_quota(key, day)
