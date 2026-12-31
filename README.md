English | [简体中文](README.zh-CN.md)

# GitLab AI Reviewer

GitLab AI Reviewer is a standalone, evidence-verified AI code review service for GitLab Merge Requests. It accepts signed Merge Request webhooks, stores deliveries in a durable SQLite queue, reviews the current merge request with a configured model protocol, and writes structured gate status back to an idempotent GitLab Discussion.

## Highlights

- **Two-stage read-only evidence verification to reduce hallucination.** The default `hybrid` mode runs a single no-tool diff first pass and sends only candidates with confidence of at least `0.6` to Stage 2 read-only agent review; `agent` mode enters that evidence loop directly. The tools `list_files`, `search_code`, and `read_file` are bound to the exact merge request project and base/head SHAs. `read_file` reads immutable repository files by exact SHA, and the service never clones the repository or executes commands, shell, or write operations.
- **Fail-closed gates and an idempotent GitLab Discussion state machine.** The webhook validates body size, Standard Webhooks signature, timestamp window, event type, project allowlist, and target-branch allowlist before enqueueing. The worker and review coordinator recheck the current MR SHA and target-branch allowlist before model calls and before remote writes. A same-SHA human resolve is preserved as an override. Before an old terminal report is overwritten, it is archived into a single history Note with idempotent markers and bounded entries and characters; archive failures keep the original body. GitLab provides no remote compare-and-swap, so post-write checks detect races and reconciliation converges subsequent state.
- **Line-preserving Secret redaction and prompt-injection tag cleanup before model calls.** The standard-library engine in `redaction.py` (3,000+ lines) redacts high-confidence secrets and cleans prompt-control injection tags from diff and source text while preserving physical line numbers. Sensitive, generated, compressed, or over-budget files are skipped, and the report explicitly discloses coverage gaps, skipped files, truncation, and unverified candidates.
- **Durable queue, recovery, reconciliation, budgets, and multi-channel failover.** SQLite WAL persists deliveries, deduplicates the same MR/SHA, grants and renews leases, retries bounded attempts, and recovers after crashes. A periodic open-MR reconciler re-enqueues allowed open merge requests. The persistent MR/SHA model-call ledger (`AI_REVIEW_MAX_REVIEW_MODEL_CALLS`, default `24`) spans webhook, reconciliation, retry, and process restart. Models use `responses_sse` or `claude_messages`; optional `AI_REVIEW_MODEL_CHANNELS` selects channels by priority and rotates with bounded cooldown (up to `900` seconds and honoring a longer `Retry-After`) without weakening validation or protocol checks.

## Architecture

```mermaid
flowchart LR
    GL["GitLab MR webhook"] --> GW["Standard Webhooks signing adapter (required for native GitLab webhooks)"]
    GW --> WH["Webhook service<br/>POST /webhooks/gitlab"]
    WH --> Q[("SQLite WAL queue")]
    REC["Open-MR reconciler"] --> Q
    Q --> W["Worker and review coordinator"]
    W --> API["GitLab API<br/>MR snapshot, diffs, repository files"]
    API --> RED["Secret redaction<br/>and tag cleanup"]
    RED --> MOD["Model channels<br/>responses_sse / claude_messages"]
    W --> DISC["GitLab Discussions<br/>pending, result, history"]
    W --> STATUS["Heartbeat and consumption status"]
    STATUS --> HEALTH["GET /healthz"]
```

The webhook and worker are separate processes sharing the SQLite database volume. The worker also writes a heartbeat and a versioned consumption-status file used by `/healthz`.

## Quick start with Docker Compose

Prerequisites: Docker with BuildKit, Docker Compose, a GitLab Project Access Token or dedicated reviewer account token with the `api` scope and a role such as `Developer` or above to read repository/Merge Request data and write MR Discussions/Notes, a model endpoint and API key, and a 32-byte webhook signing key encoded as `whsec_<base64>`.

Native GitLab webhooks send only `X-Gitlab-Token`, not Standard Webhooks headers. Before connecting native GitLab webhooks to this service, you must deploy a lightweight Standard Webhooks signing adapter or gateway in front of it. The adapter's minimum contract is: (1) verify the incoming `X-Gitlab-Token`; (2) preserve the exact raw request body bytes without re-serializing JSON; (3) generate a `Webhook-Id` without `.` and a current Unix-seconds `Webhook-Timestamp`; (4) compute `v1,<base64(HMAC-SHA256("{id}.{timestamp}.{raw_body}"))>` with the shared 32-byte key (`whsec_<base64>`) into `Webhook-Signature`, then forward `X-Gitlab-Event` and the signed headers to `POST /webhooks/gitlab`.

1. Build the runtime image:

```bash
docker build --target runtime --tag gitlab-ai-reviewer:local .
```

2. Prepare runtime configuration from the examples:

```bash
cp config/webhook.env.example config/webhook.env
cp config/worker.env.example config/worker.env
```

Edit both files and replace every `REPLACE_WITH_*` placeholder and `*.example.test` endpoint with your real values. Also update `AI_REVIEW_ALLOWED_TARGET_BRANCHES` to match the target repository's actual protected branches (for example `["main"]` or `["dev","main"]`), and do not leave placeholder IDs such as `123` or `REPLACE_WITH_GITLAB_PROJECT_ID` in production. Keep real credentials out of Git; `config/*.env` is ignored. Generate a signing token when needed:

```bash
python3 -c 'import base64, os; print("whsec_" + base64.b64encode(os.urandom(32)).decode())'
```

The GitLab token must be a Project Access Token or dedicated reviewer account token with the `api` scope and sufficient role permissions (`Developer` or above) to read repository/MR data and write MR Discussions/Notes. Set `AI_REVIEW_GITLAB_REVIEWER_USER_ID` to the numeric user ID of the bot user associated with that Project Access Token: find it on the GitLab user profile page or call `GET https://<your-gitlab-host>/api/v4/user` with the token (use `REPLACE_WITH_GITLAB_TOKEN` as the example placeholder) and use the returned `id` field. Native GitLab webhooks send only `X-Gitlab-Token`, so before starting the services you must also deploy and configure the required Standard Webhooks signing adapter or gateway described in Prerequisites and the webhook contract below.

3. Start the webhook and worker services:

```bash
docker compose -f compose.example.yml up -d
```

4. Check health:

```bash
curl -fsS http://127.0.0.1:8080/healthz
```

Compose binds the webhook to `127.0.0.1:8080` and persists SQLite data in the `reviewer-data` volume mounted at `/var/lib/gitlab-ai-reviewer`. `GET /healthz` returns `200` with service, worker, and queue status when healthy and `503` with a fail-closed reason when the database or worker consumption status is unavailable, invalid, stale, or starting. Readiness requires a `AI_REVIEW_PROCESS_ROLE` of `webhook` or `worker` in the health probe environment; Compose sets it per service. The `GET /healthz` endpoint is unauthenticated and returns queue depth, the oldest queued wait time, and worker health status; expose it only to `127.0.0.1`, an internal load balancer, or a controlled monitoring network, and never expose it directly to the public internet.

## Webhook and signature contract

The ingress endpoint is `POST /webhooks/gitlab`.

Processing requires the `X-Gitlab-Event: Merge Request Hook` header together with Standard Webhooks HMAC-SHA256 headers:

- `Webhook-Id`: non-empty delivery identifier; it must not contain `.`.
- `Webhook-Timestamp`: integer Unix seconds within `AI_REVIEW_TIMESTAMP_TOLERANCE_SECONDS` (default `300`, range `30..900`).
- `Webhook-Signature`: `v1,<base64_hmac_sha256>`. Space-separated candidates are accepted when any candidate matches a configured token.
- The exact signed bytes are `{webhook_id}.{webhook_timestamp}.{raw_body}`, where the three components are joined by literal dots and `raw_body` is the unmodified request body.
- Each token in `AI_REVIEW_WEBHOOK_SIGNING_TOKENS` (JSON array) starts with `whsec_` and its Base64 payload decodes to exactly 32 bytes. The service computes HMAC-SHA256 over the signed bytes with that key and compares the Base64 digest against `v1,<digest>` in constant time.

Example signature calculation for the signing adapter or gateway:

```python
import base64
import hashlib
import hmac

webhook_id = "delivery-123"
webhook_timestamp = "1700000000"
raw_body = b'{"object_kind":"merge_request"}'
key = base64.b64decode("REPLACE_WITH_BASE64_32_BYTE_KEY")
message = f"{webhook_id}.{webhook_timestamp}.".encode() + raw_body
signature = "v1," + base64.b64encode(hmac.new(key, message, hashlib.sha256).digest()).decode()
```

The service validates signature and timestamp before event processing. A validly signed non-`Merge Request Hook` request returns `{"status":"ignored"}`. Bodies over `AI_REVIEW_MAX_BODY_BYTES` return `413`, invalid signatures or stale timestamps return `401`, invalid JSON or event schema returns `422`, disallowed projects return `403`, and a transient SQLite queue lock returns `503` with `Retry-After: 5`. Merge requests that are not opened, are drafts, use actions outside `open`/`reopen`/`update`, or target branches outside `AI_REVIEW_ALLOWED_TARGET_BRANCHES` are ignored with `{"status":"ignored"}`. Accepted deliveries return `202` with `queued` or `duplicate`.

Native GitLab webhooks send `X-Gitlab-Token` rather than Standard Webhooks headers, and this service does not verify `X-Gitlab-Token` directly. You must place a lightweight Standard Webhooks signing adapter or gateway in front of the service. Its minimum contract is to verify the GitLab `X-Gitlab-Token`, preserve the exact raw request body bytes without re-serializing JSON, generate a `Webhook-Id` without `.` and a current Unix-seconds `Webhook-Timestamp`, compute `v1,<base64(HMAC-SHA256("{id}.{timestamp}.{raw_body}"))>` with the shared 32-byte key (`whsec_<base64>`) into `Webhook-Signature`, and forward `X-Gitlab-Event` and the signed headers to `POST /webhooks/gitlab`.

## Core environment variables

| Variable | Default / requirement | Purpose |
| --- | --- | --- |
| `AI_REVIEW_WEBHOOK_SIGNING_TOKENS` | Required JSON array | One or more `whsec_` tokens whose Base64 payload is exactly 32 bytes. |
| `AI_REVIEW_ALLOWED_PROJECTS` | Required JSON integer array | GitLab project IDs accepted by webhook and worker. |
| `AI_REVIEW_ALLOWED_TARGET_BRANCHES` | `["dev","main"]` | Non-empty JSON array of allowed target branches. |
| `AI_REVIEW_DATABASE_PATH` | `/var/lib/gitlab-ai-reviewer/reviewer.db` | Shared SQLite WAL database path. |
| `AI_REVIEW_HOST` / `AI_REVIEW_PORT` | `0.0.0.0` / `8080` | Webhook bind address and port. |
| `AI_REVIEW_TIMESTAMP_TOLERANCE_SECONDS` | `300` | Allowed webhook clock skew, range `30..900`. |
| `AI_REVIEW_MAX_BODY_BYTES` | `1000000` | Maximum webhook body size. |
| `AI_REVIEW_GITLAB_BASE_URL` | Required HTTPS URL | GitLab instance base URL. |
| `AI_REVIEW_GITLAB_PROJECT_TOKEN` | Required secret | GitLab API token used by the worker; requires the `api` scope and sufficient role permissions to read repository/MR data and write MR Discussions/Notes. |
| `AI_REVIEW_GITLAB_REVIEWER_USER_ID` | Required positive integer | Numeric user ID of the bot user associated with the token, from the GitLab profile page or `GET https://<your-gitlab-host>/api/v4/user`. |
| `AI_REVIEW_OPENAI_BASE_URL` | Required when channels are unset | Model API base URL; HTTPS is required unless the explicit insecure-HTTP opt-in is enabled. |
| `AI_REVIEW_OPENAI_API_KEY` | Required when channels are unset | API key for the single model configuration. |
| `AI_REVIEW_OPENAI_MODEL` | Required when channels are unset | Model name for the single model configuration. |
| `AI_REVIEW_OPENAI_API_MODE` | `responses_sse` | Streaming protocol: `responses_sse` or `claude_messages` only. |
| `AI_REVIEW_OPENAI_REASONING_EFFORT` | Unset | Optional `low`, `medium`, `high`, `xhigh`, or `max`. |
| `AI_REVIEW_OPENAI_MAX_OUTPUT_TOKENS` | Unset | Optional for `responses_sse`; required positive integer for `claude_messages`. |
| `AI_REVIEW_MODEL_CHANNELS` | Unset | Optional ordered JSON channel list with `id`, `base_url`, `api_key_env`, `model`, `api_mode`, `reasoning_effort`, and `max_output_tokens`. Channel IDs and key environment variables must be unique; each key is read from its own environment variable, and channel URLs require HTTPS. |
| `AI_REVIEW_REVIEW_MODE` | `hybrid` | `hybrid` or `agent`. |
| `AI_REVIEW_MAX_REVIEW_MODEL_CALLS` | `24` | Persistent model-call budget per MR/SHA. |
| `AI_REVIEW_MAX_CONTEXT_CHARS` | `300000` | Per-batch read-only source character budget, range `1000..1000000`. |
| `AI_REVIEW_MAX_FILES` | `200` | Maximum reviewed files per review. |
| `AI_REVIEW_MAX_REVIEW_BATCHES` | `4` | Maximum serial review batches per merge request. |
| `AI_REVIEW_AGENT_EXECUTION_TIMEOUT_SECONDS` | `1800` | Execution limit per claimed review, independent of queue wait. |
| `AI_REVIEW_WORKER_CONCURRENCY` | `1` | Worker concurrency, `1` or `2`; the same MR is always serialized. |
| `AI_REVIEW_QUEUE_LEASE_SECONDS` | `300` | SQLite delivery lease duration. |
| `AI_REVIEW_QUEUE_POLL_SECONDS` | `2` | Worker polling interval. |
| `AI_REVIEW_MAX_ATTEMPTS` | `3` | Bounded delivery retry attempts. |
| `AI_REVIEW_RETRY_DELAY_SECONDS` | `30` | Base retry delay. |
| `AI_REVIEW_RECONCILIATION_INTERVAL_SECONDS` | `300` | Open-MR reconciliation interval. |
| `AI_REVIEW_WORKER_HEARTBEAT_PATH` | `worker.heartbeat` beside the database | Worker process heartbeat file; Compose uses `/run/gitlab-ai-reviewer/worker.heartbeat`. |
| `AI_REVIEW_WORKER_HEARTBEAT_MAX_AGE_SECONDS` | `180` | Maximum accepted heartbeat age. |
| `AI_REVIEW_WORKER_CONSUMPTION_STATUS_PATH` | Unset | Optional shared JSON status file used by `/healthz`; Compose uses `/var/lib/gitlab-ai-reviewer/worker-consumption.json`. |
| `AI_REVIEW_WORKER_CONSUMPTION_MAX_AGE_SECONDS` | `180` | Maximum accepted consumption-status age. |
| `AI_REVIEW_PROCESS_ROLE` | Set per service | Health probe role: `webhook` or `worker`. |

See `config/webhook.env.example` and `config/worker.env.example` for the complete example configuration. Those files contain placeholders only.

## Local development and verification

The project requires Python 3.12 or newer; the runtime image uses Python 3.13. Install locked dependencies and run the checks locally:

```bash
uv sync --frozen --all-groups --no-editable
python3 -m py_compile scripts/validate_docs.py
python3 scripts/validate_docs.py . --profile generic
uv run --frozen --no-sync ruff check .
uv run --frozen --no-sync ruff format --check .
uv run --frozen --no-sync mypy src
uv run --frozen --no-sync pytest
git diff --check
docker build --target runtime --tag gitlab-ai-reviewer:local .
```

The installed command exposes three subcommands:

```bash
gitlab-ai-reviewer serve
gitlab-ai-reviewer worker
gitlab-ai-reviewer once
```

`once` processes at most one queued delivery. GitHub Actions runs the same document checks, builds the Dockerfile `test` stage, runs Ruff, mypy, and pytest inside `--network none` with a tmpfs `/tmp`, and builds and removes the `runtime` image.

## License

Apache License 2.0. See [LICENSE](LICENSE).

Copyright 2026 TingRuDeng
