import base64
import json
import time

import httpx
import pytest

from ai_reviewer.config import WebhookSettings, WorkerSettings
from ai_reviewer.diffing import DiffFile, DiffLimits, build_review_plan
from ai_reviewer.evidence import RepositoryEvidence
from ai_reviewer.health import (
    WorkerConsumptionStatus,
    read_worker_consumption_status,
    write_worker_consumption_status,
)
from ai_reviewer.review import ReviewCoordinator
from ai_reviewer.runtime import build_webhook_app, build_worker

SIGNING_TOKEN = "whsec_" + base64.b64encode(b"k" * 32).decode()


@pytest.mark.parametrize(
    "change",
    [
        {"openai_reasoning_effort": "high"},
        {"openai_max_output_tokens": 16000},
        {"openai_reasoning_max_chars": 300_000},
        {"openai_model": "test-gpt-model"},
        {"openai_api_mode": "claude_messages", "openai_max_output_tokens": 128000},
    ],
)
async def test_reasoning_settings_change_checkpoint_identity(tmp_path, change):
    settings = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.test",
        gitlab_project_token="test",
        gitlab_reviewer_user_id=1,
        allowed_projects={1},
        openai_base_url="https://relay.test/v1",
        openai_api_key="test",
        openai_model="gpt-5.6-sol",
        openai_api_mode="responses_sse",
    )
    plan = build_review_plan(
        [DiffFile("a.py", "@@ -1 +1 @@\n-old\n+new\n")], DiffLimits(10, 1000, 5000)
    )
    async with httpx.AsyncClient() as client:
        before = build_worker(settings, client)._coordinator
        queue = before._checkpoint_store
        sha = "a" * 40
        key = "1:1:" + sha
        queue.enqueue(
            "delivery-1",
            json.dumps(
                {
                    "object_kind": "merge_request",
                    "project": {"id": 1},
                    "object_attributes": {
                        "iid": 1,
                        "action": "open",
                        "target_branch": "dev",
                        "last_commit": {"id": sha},
                    },
                }
            ).encode(),
        )
        item = queue.claim_next(now=100)
        assert item is not None
        assert queue.reserve_review_model_call(
            "delivery-1", item.lease_id, review_key=key, limit=1, now=100
        )
        old_hash = before._checkpoint_plan_hash(plan)
        assert queue.save_review_checkpoint(key, sha, old_hash, 0, {"result": "old"})
        after = build_worker(settings.model_copy(update=change), client)._coordinator
    assert before._checkpoint_plan_hash(plan) != after._checkpoint_plan_hash(plan)
    assert (
        after._checkpoint_store.load_review_checkpoints(key, sha, after._checkpoint_plan_hash(plan))
        == {}
    )
    assert (
        after._checkpoint_store.get_review_model_calls(
            "delivery-1", item.lease_id, review_key=key, now=100
        )
        == 1
    )
    assert not after._checkpoint_store.reserve_review_model_call(
        "delivery-1", item.lease_id, review_key=key, limit=1, now=100
    )
    assert after._model._reasoning_effort == change.get("openai_reasoning_effort")
    assert after._model._max_output_tokens == change.get("openai_max_output_tokens")
    assert after._model._max_reasoning_chars == change.get("openai_reasoning_max_chars", 200_000)


async def test_max_context_chars_setting_propagates_to_coordinator_and_checkpoint_hash(
    tmp_path,
):
    settings = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.test",
        gitlab_project_token="test",
        gitlab_reviewer_user_id=1,
        allowed_projects={1},
        openai_base_url="https://relay.test/v1",
        openai_api_key="test",
        openai_model="gpt-5.6-sol",
    )
    assert settings.max_context_chars == 300_000
    plan = build_review_plan(
        [DiffFile("a.py", "@@ -1 +1 @@\n-old\n+new\n")], DiffLimits(10, 1000, 5000)
    )
    sha = "a" * 40
    async with httpx.AsyncClient() as client:
        default_worker = build_worker(settings, client)
        custom_worker = build_worker(
            settings.model_copy(update={"max_context_chars": 300_001}), client
        )
    default = default_worker._coordinator
    custom = custom_worker._coordinator
    assert default._max_context_chars == 300_000
    assert custom._max_context_chars == 300_001
    assert default._checkpoint_plan_hash(
        plan, evidence=RepositoryEvidence(None, 1, sha, None, max_context_chars=300_000)
    ) != custom._checkpoint_plan_hash(
        plan, evidence=RepositoryEvidence(None, 1, sha, None, max_context_chars=300_001)
    )


@pytest.mark.parametrize("value", [0, 999, 1_000_001, True, False])
def test_review_coordinator_rejects_invalid_max_context_chars(value):
    with pytest.raises(ValueError, match="source context character budget"):
        ReviewCoordinator(
            None,
            None,
            DiffLimits(10, 1000, 5000),
            allowed_projects=frozenset({1}),
            allowed_target_branches=frozenset({"dev"}),
            max_context_chars=value,
        )


@pytest.mark.asyncio
async def test_multi_channel_runtime_applies_reasoning_budget_and_checkpoint_identity(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("RUNTIME_GPT_KEY", "gpt-secret")
    monkeypatch.setenv("RUNTIME_GPT_BACKUP_KEY", "gpt-backup-secret")
    settings = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.test",
        gitlab_project_token="test",
        gitlab_reviewer_user_id=1,
        allowed_projects={1},
        model_channels=[
            {
                "id": "gpt",
                "base_url": "https://relay.test/v1",
                "api_key_env": "RUNTIME_GPT_KEY",
                "model": "test-gpt-model",
                "api_mode": "responses_sse",
                "reasoning_effort": "high",
            },
            {
                "id": "gpt-backup",
                "base_url": "https://relay.test/v1",
                "api_key_env": "RUNTIME_GPT_BACKUP_KEY",
                "model": "test-gpt-model",
                "api_mode": "responses_sse",
                "reasoning_effort": "high",
            },
        ],
        openai_reasoning_max_chars=321_000,
    )
    plan = build_review_plan(
        [DiffFile("a.py", "@@ -1 +1 @@\n-old\n+new\n")], DiffLimits(10, 1000, 5000)
    )
    async with httpx.AsyncClient() as client:
        before = build_worker(settings, client)._coordinator
        after = build_worker(
            settings.model_copy(update={"openai_reasoning_max_chars": 321_001}), client
        )._coordinator

    assert before._channels is not None and after._channels is not None
    assert all(
        channel.reviewer._max_reasoning_chars == 321_000 for channel in before._channels.channels
    )
    assert all(
        channel.reviewer._max_reasoning_chars == 321_001 for channel in after._channels.channels
    )
    assert before._channels.fingerprint == after._channels.fingerprint
    assert before._channels.fingerprint in before._checkpoint_context
    assert before._checkpoint_context != after._checkpoint_context
    assert before._checkpoint_plan_hash(plan) != after._checkpoint_plan_hash(plan)


@pytest.mark.asyncio
async def test_webhook_runtime_creates_its_persistent_database(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    settings = WebhookSettings(
        database_path=database,
        webhook_signing_tokens=[SIGNING_TOKEN],
        allowed_projects={7},
    )
    app = build_webhook_app(settings)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://reviewer.test"
    ) as client:
        response = await client.get("/healthz")

    assert response.json() == {"status": "ok"}
    assert database.is_file()


@pytest.mark.asyncio
async def test_webhook_health_reports_worker_and_empty_queue_state(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    status_path = tmp_path / "worker-consumption.json"
    now = time.time()
    write_worker_consumption_status(
        status_path,
        WorkerConsumptionStatus(
            updated_at=now,
            status="idle",
            consecutive_queue_unavailable=0,
            queue_unavailable_since=None,
            last_queue_success_at=now,
            last_claimed_at=None,
            last_completed_at=None,
        ),
    )
    settings = WebhookSettings(
        database_path=database,
        webhook_signing_tokens=[SIGNING_TOKEN],
        allowed_projects={7},
        worker_consumption_status_path=status_path,
        worker_consumption_max_age_seconds=180,
        worker_queue_unavailable_grace_seconds=60,
    )
    app = build_webhook_app(settings)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://reviewer.test"
    ) as client:
        response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "worker": {
            "status": "idle",
            "updated_at": now,
            "consecutive_queue_unavailable": 0,
            "queue_unavailable_since": None,
            "last_queue_success_at": now,
            "last_claimed_at": None,
            "last_completed_at": None,
        },
        "queue": {
            "depth": 0,
            "queued": 0,
            "available": 0,
            "running": 0,
            "oldest_pending_age_seconds": None,
        },
    }


@pytest.mark.asyncio
async def test_webhook_health_reports_sustained_queue_unavailability(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    status_path = tmp_path / "worker-consumption.json"
    now = time.time()
    write_worker_consumption_status(
        status_path,
        WorkerConsumptionStatus(
            updated_at=now,
            status="queue_unavailable",
            consecutive_queue_unavailable=4,
            queue_unavailable_since=now - 61,
            last_queue_success_at=now - 62,
            last_claimed_at=None,
            last_completed_at=None,
        ),
    )
    settings = WebhookSettings(
        database_path=database,
        webhook_signing_tokens=[SIGNING_TOKEN],
        allowed_projects={7},
        worker_consumption_status_path=status_path,
        worker_consumption_max_age_seconds=180,
        worker_queue_unavailable_grace_seconds=60,
    )
    app = build_webhook_app(settings)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://reviewer.test"
    ) as client:
        response = await client.get("/healthz")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert body["reason"] == "queue_unavailable"
    assert body["worker"]["status"] == "queue_unavailable"
    assert body["worker"]["consecutive_queue_unavailable"] == 4
    assert body["queue"]["depth"] == 0


@pytest.mark.asyncio
async def test_webhook_health_fails_closed_until_worker_records_consumption(tmp_path) -> None:
    settings = WebhookSettings(
        database_path=tmp_path / "reviewer.db",
        webhook_signing_tokens=[SIGNING_TOKEN],
        allowed_projects={7},
        worker_consumption_status_path=tmp_path / "worker-consumption.json",
    )
    app = build_webhook_app(settings)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://reviewer.test"
    ) as client:
        response = await client.get("/healthz")

    assert response.status_code == 503
    assert response.json()["reason"] == "worker_status_unavailable"


@pytest.mark.asyncio
async def test_webhook_health_rejects_a_status_number_beyond_the_json_integer_limit(
    tmp_path,
) -> None:
    status_path = tmp_path / "worker-consumption.json"
    status_path.write_text(
        '{"version":1,"updated_at":'
        + "1" * 5_000
        + ',"status":"idle","consecutive_queue_unavailable":0,'
        '"queue_unavailable_since":null,"last_queue_success_at":null,'
        '"last_claimed_at":null,"last_completed_at":null}',
        encoding="utf-8",
    )
    settings = WebhookSettings(
        database_path=tmp_path / "reviewer.db",
        webhook_signing_tokens=[SIGNING_TOKEN],
        allowed_projects={7},
        worker_consumption_status_path=status_path,
    )
    app = build_webhook_app(settings)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://reviewer.test",
    ) as client:
        response = await client.get("/healthz")

    assert response.status_code == 503
    assert response.json()["reason"] == "worker_status_invalid"


@pytest.mark.asyncio
async def test_worker_runtime_can_start_without_an_outbound_request(tmp_path) -> None:
    settings = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        allowed_target_branches={"dev", "main"},
        openai_base_url="https://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
    )

    def fail_on_request(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_on_request)) as client:
        worker = build_worker(settings, client)
        result = await worker.run_once(now=100)

    assert result == "idle"
    coordinator = worker._coordinator
    assert coordinator._limits.max_review_batches == settings.max_review_batches
    assert coordinator._limits.max_review_model_calls == settings.max_review_model_calls
    assert coordinator._checkpoint_store is not None
    assert coordinator._checkpoint_context.startswith("review-contract-v34|")
    assert coordinator._model._max_reasoning_chars == 200_000
    assert coordinator._review_mode == "hybrid"


@pytest.mark.asyncio
async def test_worker_runtime_writes_configured_consumption_status(tmp_path) -> None:
    status_path = tmp_path / "worker-consumption.json"
    settings = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        allowed_target_branches={"dev", "main"},
        openai_base_url="https://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
        worker_consumption_status_path=status_path,
    )

    def fail_on_request(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_on_request)) as client:
        worker = build_worker(settings, client)
        assert await worker.run_once(now=100) == "idle"

    status = read_worker_consumption_status(status_path)
    assert status.status == "idle"
    assert status.last_queue_success_at == 100


@pytest.mark.asyncio
async def test_worker_runtime_can_start_with_explicit_insecure_model_http(tmp_path) -> None:
    settings = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        allowed_target_branches={"dev", "main"},
        openai_allow_insecure_http=True,
        openai_base_url="http://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
    )

    def fail_on_request(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_on_request)) as client:
        worker = build_worker(settings, client)
        result = await worker.run_once(now=100)

    assert result == "idle"


@pytest.mark.asyncio
async def test_worker_runtime_scans_open_merge_requests_after_the_configured_interval(
    tmp_path,
) -> None:
    settings = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        allowed_target_branches={"dev", "main"},
        openai_base_url="https://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
        reconciliation_interval_seconds=30,
    )
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, headers={"X-Next-Page": ""}, json=[])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        worker = build_worker(settings, client)
        assert await worker.run_once(now=100) == "idle"
        result = await worker.run_once(now=130)

    assert result == "reconciled"
    assert [(request.method, request.url.path) for request in requests] == [
        ("GET", "/api/v4/projects/7/merge_requests")
    ]


@pytest.mark.asyncio
async def test_worker_heartbeat_interval_stays_below_health_age(tmp_path) -> None:
    settings = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        allowed_target_branches={"dev", "main"},
        openai_base_url="https://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
        worker_heartbeat_max_age_seconds=300,
        worker_consumption_max_age_seconds=30,
    )

    transport = httpx.MockTransport(lambda request: httpx.Response(200))
    async with httpx.AsyncClient(transport=transport) as client:
        worker = build_worker(settings, client)

    assert worker.heartbeat_interval_seconds <= settings.worker_heartbeat_max_age_seconds / 3
    assert worker.heartbeat_interval_seconds <= settings.worker_consumption_max_age_seconds / 3
