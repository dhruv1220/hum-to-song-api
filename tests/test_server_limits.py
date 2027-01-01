"""Tests for hosted-shape server limits (2026-12-30): per-key rate
limiting, daily quota with refund-on-failure, bounded concurrency,
persistent hashed usage log, /v1/usage, request ids, and the
negative Content-Length guard. Real sockets on ephemeral ports,
like TestServer in test_humto.py.
"""

import http.client
import io
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
import wave as wave_mod

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from humto.match import Matcher
from humto.melodies import BY_ID, SEED_SONGS
from humto.server import IdentifyServer, make_worker_pool
from humto.synth import SR, synthesize_hum

KEY = "test-key-limits"


def hum_wav() -> bytes:
    rng = np.random.default_rng(7)
    audio, _ = synthesize_hum(BY_ID["ode-to-joy"], "good", rng)
    buf = io.BytesIO()
    with wave_mod.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


HUM = hum_wav()


class ServerCase(unittest.TestCase):
    """One server per test, configured by class attrs."""

    server_kwargs: dict = {}

    def setUp(self):
        self.server = IdentifyServer(
            ("127.0.0.1", 0), Matcher(SEED_SONGS), api_keys={KEY},
            **self.server_kwargs)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def request(self, method, path, body=None, key=KEY):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {"X-API-Key": key} if key else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        payload = json.loads(resp.read())
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        return resp.status, payload, resp_headers

    def identify(self, body=HUM, key=KEY):
        return self.request("POST", "/v1/identify-hum?top_k=3",
                            body=body, key=key)


class TestRateLimit(ServerCase):
    server_kwargs = {"rate_per_minute": 2}

    def test_burst_then_429_with_retry_after(self):
        for _ in range(2):
            status, payload, headers = self.identify()
            self.assertEqual(status, 200, payload)
            self.assertEqual(headers["x-ratelimit-limit"], "2")
        status, payload, headers = self.identify()
        self.assertEqual(status, 429)
        self.assertEqual(payload["error"]["code"], "rate_limited")
        self.assertGreaterEqual(int(headers["retry-after"]), 1)
        self.assertEqual(headers["x-ratelimit-remaining"], "0")

    def test_bucket_refills_with_clock(self):
        now = [1_800_000_000.0]
        server = IdentifyServer(("127.0.0.1", 0), Matcher(SEED_SONGS),
                                api_keys={KEY}, rate_per_minute=2,
                                clock=lambda: now[0])
        try:
            self.assertTrue(server.check_rate(KEY)[0])
            self.assertTrue(server.check_rate(KEY)[0])
            self.assertFalse(server.check_rate(KEY)[0])
            now[0] += 30.0  # half a minute at 2/min = one token
            self.assertTrue(server.check_rate(KEY)[0])
            self.assertFalse(server.check_rate(KEY)[0])
        finally:
            server.server_close()


class TestDailyQuota(ServerCase):
    server_kwargs = {"daily_quota": 2}

    def test_quota_exceeded_after_two_successes(self):
        for _ in range(2):
            status, payload, _ = self.identify()
            self.assertEqual(status, 200, payload)
        status, payload, headers = self.identify()
        self.assertEqual(status, 429)
        self.assertEqual(payload["error"]["code"], "quota_exceeded")
        self.assertGreaterEqual(int(headers["retry-after"]), 1)

    def test_failed_identifications_do_not_burn_quota(self):
        for _ in range(3):
            status, payload, _ = self.identify(body=b"not audio at all")
            self.assertEqual(status, 400)
            self.assertEqual(payload["error"]["code"], "invalid_audio")
        status, payload, _ = self.request("GET", "/v1/usage")
        self.assertEqual(status, 200)
        self.assertEqual(payload["identifications_today"], 0)
        self.assertEqual(payload["remaining_today"], 2)
        # And the quota is still fully available afterwards.
        status, payload, _ = self.identify()
        self.assertEqual(status, 200, payload)

    def test_usage_endpoint_reports_quota(self):
        self.identify()
        status, payload, _ = self.request("GET", "/v1/usage")
        self.assertEqual(status, 200)
        self.assertEqual(payload["identifications_today"], 1)
        self.assertEqual(payload["daily_quota"], 2)
        self.assertEqual(payload["remaining_today"], 1)
        self.assertEqual(payload["rate_per_minute"], 60)

    def test_usage_requires_auth(self):
        status, payload, _ = self.request("GET", "/v1/usage", key=None)
        self.assertEqual(status, 401)
        self.assertEqual(payload["error"]["code"], "unauthorized")


class TestBoundedConcurrency(ServerCase):
    server_kwargs = {"max_concurrent": 1, "daily_quota": 5}

    def test_overloaded_503_and_quota_refunded(self):
        self.assertTrue(self.server._slots.acquire(blocking=False))
        try:
            status, payload, headers = self.identify()
        finally:
            self.server._slots.release()
        self.assertEqual(status, 503)
        self.assertEqual(payload["error"]["code"], "overloaded")
        self.assertEqual(headers["retry-after"], "1")
        # The reserved quota slot came back.
        self.assertEqual(self.server.usage_today(KEY), 0)
        status, payload, _ = self.identify()
        self.assertEqual(status, 200, payload)


class TestUsagePersistence(unittest.TestCase):
    def test_usage_survives_restart_and_key_never_on_disk(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "usage.jsonl")
            server = IdentifyServer(("127.0.0.1", 0), Matcher(SEED_SONGS),
                                    api_keys={KEY}, daily_quota=5,
                                    usage_log_path=path)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever,
                                      daemon=True)
            thread.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port,
                                                  timeout=30)
                conn.request("POST", "/v1/identify-hum", body=HUM,
                             headers={"X-API-Key": KEY})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200, resp.read())
                conn.close()
            finally:
                server.shutdown()
                server.server_close()
            with open(path) as f:
                log = f.read()
            self.assertNotIn(KEY, log)  # hashes only
            self.assertEqual(len(log.strip().splitlines()), 1)
            # A torn final line (crash mid-append) must not block boot.
            with open(path, "a") as f:
                f.write('{"ts": 1, "day": "20')
            server2 = IdentifyServer(("127.0.0.1", 0), Matcher(SEED_SONGS),
                                     api_keys={KEY}, daily_quota=5,
                                     usage_log_path=path)
            try:
                self.assertEqual(server2.usage_today(KEY), 1)
                self.assertEqual(sum(server2.usage.values()), 1)
            finally:
                server2.server_close()


class TestRequestShape(ServerCase):
    def test_request_id_in_body_and_header(self):
        status, payload, headers = self.request("GET", "/healthz", key=None)
        self.assertEqual(status, 200)
        self.assertTrue(payload["request_id"])
        self.assertEqual(headers["x-request-id"], payload["request_id"])

    def test_negative_content_length_rejected(self):
        # rfile.read(-1) would read to EOF; the guard must 400 fast
        # instead of pinning the thread on a slow/absent body.
        with socket.create_connection(("127.0.0.1", self.port),
                                      timeout=10) as sock:
            sock.sendall(
                b"POST /v1/identify-hum HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"X-API-Key: " + KEY.encode() + b"\r\n"
                b"Content-Length: -1\r\n\r\n")
            # Read headers + full body: they can arrive in separate
            # TCP segments (buffered wfile), so one recv() is racy.
            raw = b""
            while b"\r\n\r\n" not in raw:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                raw += chunk
            head, _, body = raw.partition(b"\r\n\r\n")
            length = next((int(line.split(b":", 1)[1]) for line
                           in head.split(b"\r\n")
                           if line.lower().startswith(b"content-length:")),
                          0)
            while len(body) < length:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                body += chunk
            response = (head + b"\r\n\r\n" + body).decode(errors="replace")
        self.assertIn(" 400 ", response.splitlines()[0])
        self.assertIn("invalid_content_length", response)

    def test_invalid_limits_rejected_at_construction(self):
        for kwargs in ({"rate_per_minute": 0}, {"daily_quota": 0},
                       {"max_concurrent": 0}):
            with self.assertRaises(ValueError):
                IdentifyServer(("127.0.0.1", 0), Matcher(SEED_SONGS),
                               api_keys={KEY}, **kwargs)


class TestWorkerPool(unittest.TestCase):
    def test_forked_workers_identify_and_map_errors(self):
        # Workers inherit the matcher via fork; results and the
        # TooFewNotes/ValueError mapping must survive pickling.
        identify_fn, pool = make_worker_pool(Matcher(SEED_SONGS), 2)
        try:
            matches, notes = identify_fn(HUM, 3)
            self.assertEqual(matches[0].song.id, "ode-to-joy")
            self.assertGreaterEqual(notes, 3)
            with self.assertRaises(ValueError):
                identify_fn(b"not audio at all", 3)
        finally:
            pool.shutdown(wait=True)


class TestOpenApiSpec(unittest.TestCase):
    def test_spec_parses_and_covers_routes(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("pyyaml not installed (not a runtime dep)")
        path = os.path.join(os.path.dirname(__file__), "..", "openapi.yaml")
        with open(path) as f:
            spec = yaml.safe_load(f)
        self.assertEqual(spec["openapi"], "3.1.0")
        self.assertEqual(set(spec["paths"]),
                         {"/healthz", "/v1/usage", "/v1/identify-hum"})


if __name__ == "__main__":
    unittest.main()
