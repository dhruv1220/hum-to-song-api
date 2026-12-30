# Hosted shape: rate limit, quota, bounded concurrency (2026-12-30, session 19)

Direction from session 18: gate kit shipped; next levers were
persisted index, hosted API shape, catalog recency. Proxy tuning is
at the noise floor and the human gate is Dhruv-owned (ACRCloud
trial signup + 50 recordings from `gate-kit/`), so this hour took
the hosted-shape lever: make `serve.py` safe to put in front of a
design partner the day the gate passes, instead of a local demo
with in-memory counting.

## What shipped

- **Per-key rate limiting** (`humto/server.py`): token bucket,
  default 60 identifications/minute/key, burst = one minute.
  429 `rate_limited` + `Retry-After` + `X-RateLimit-Limit/Remaining`
  headers. Checked after auth, before the body is read, so a
  throttled client cannot make the server ingest 25MB first.
- **Per-key daily quota** (the free-tier shape): optional
  `daily_quota` / `HUMTO_DAILY_QUOTA` (e.g. 100). Counts
  *successful* identifications only — a slot is reserved before
  processing and refunded on invalid audio / too-few-notes /
  overload / disconnect, so failures never burn a customer's quota
  and concurrent requests cannot race past the limit (reservation
  is atomic under the metering lock; day is threaded through
  reserve/commit/refund so a request straddling UTC midnight
  settles against the day it reserved). 429 `quota_exceeded` +
  `Retry-After` to UTC midnight.
- **Bounded concurrency**: `max_concurrent` (default 4)
  identifications in flight; beyond that 503 `overloaded` +
  `Retry-After: 1` instead of unbounded threads queueing behind
  ~0.7s of CPU each at catalog scale. Slot is taken after the body
  is read, so a slow upload does not hold a CPU slot.
- **Persistent usage**: optional append-only JSONL log
  (`HUMTO_USAGE_LOG`), loaded at startup (torn final line tolerated),
  storing only a SHA-256 key hash — raw API keys never touch disk.
  Internal usage buckets are keyed by the same hash.
- **`GET /v1/usage`**: caller's identifications today, quota,
  remaining, rate limit. Auth required.
- **Request ids** on every response (`request_id` + `X-Request-Id`).
- **Bug fix**: negative `Content-Length` previously reached
  `rfile.read(-1)` — read-to-EOF, pinning a thread on a slow or
  absent body. Now 400 `invalid_content_length`; short bodies get
  400 `incomplete_body`; handler socket timeout 30s. Early rejects
  (401/429/413/bad top_k) close the connection since the body is
  deliberately unread.
- **`serve.py` env/flag wiring** for all of the above, validated
  (`HUMTO_RATE_PER_MINUTE`, `HUMTO_DAILY_QUOTA`,
  `HUMTO_MAX_CONCURRENT`, `HUMTO_USAGE_LOG`).
- **`Dockerfile` + `requirements.txt` + `.dockerignore`**: python
  3.12-slim + ffmpeg + numpy, non-root, healthcheck; catalog is
  mounted at `/app/data/catalog.npz`, never baked in (it is not
  committed to the repo), seed-DB fallback is announced in the
  banner. Not built/deployed this session — deployment still waits
  on the human gate.
- **`openapi.yaml`**: OpenAPI 3.1 for `/healthz`, `/v1/usage`,
  `/v1/identify-hum`, incl. 429/503 + `Retry-After` and the full
  error-code enum — the design-partner-facing contract.

## Evidence

- Tests: 71 -> **84 green** (`tests/test_server_limits.py`, 13 new:
  burst-then-429, bucket refill under injected clock, quota after
  2 successes, failures don't burn quota, usage endpoint + auth,
  503 + quota refund with the single slot held, usage survives
  restart + key absent from log + torn-line tolerance, request id,
  negative Content-Length over a raw socket, invalid limit config,
  OpenAPI parses and covers the routes).
- E2E smoke against the real catalog (12,730 songs) via env config
  (`HUMTO_DAILY_QUOTA=2`, usage log on): identify #1 correct
  (ode-to-joy, conf 0.935, 514ms) with rate-limit headers; then 4
  parallel identifies -> exactly 1x200 + 3x429 `quota_exceeded`
  (reservation is race-proof); usage log holds exactly 2 lines,
  key hash only. Smoke also exposed block-buffered stdout under
  redirection -> `PYTHONUNBUFFERED=1` in the Dockerfile.

- **Worker-process pool** (`--workers N` / `HUMTO_WORKERS`,
  Dockerfile defaults 4): a load check after the first PR merged
  found 4 parallel identifies at catalog scale took 2.9s each
  threaded vs 0.51s solo, and BLAS thread caps (1 and 2) did not
  help — Python-level GIL contention. Forked workers inherit the
  Matcher copy-on-write and run the whole extract+identify
  pipeline; same 4 parallel identifies: 1.3s wall on this 1.5-CPU
  VM (2.2x threaded throughput, scales with real cores).
  `max_concurrent` auto-covers the worker count. Default stays 1
  (in-process) outside the container.

## Still blocked / next

- Human gate unchanged: ACRCloud trial signup + 50 hums
  (`gate-kit/RECORDING_CHECKLIST.md`, ~30 min). Nothing here
  substitutes for it; the kill rule still applies before any
  hosted deployment or billing work.
- Next levers if the gate stays blocked: catalog recency source
  (modern pop MIDI — Lakh skews pre-2005), persisted matcher index
  (warm load+init already ~0.7s; marginal), per-key quota tiers
  (needs key provisioning, only worth it post-gate).
