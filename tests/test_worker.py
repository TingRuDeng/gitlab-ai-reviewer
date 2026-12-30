import asyncio
import json
import logging
import sqlite3
from dataclasses import dataclass, field
from time import time

import httpx
import pytest

import ai_reviewer.queue as queue_module
import ai_reviewer.worker as worker_module
from ai_reviewer.health import HeartbeatError, read_worker_consumption_status
from ai_reviewer.model import ModelResponseError
from ai_reviewer.model_errors import ChannelFailure
from ai_reviewer.queue import QueueUnavailableError, SQLiteQueue
from ai_reviewer.review import ReviewRequest, ReviewResult, ReviewValidationError
from ai_reviewer.worker import ReviewWorker


def event_payload() -> bytes:
    return json.dumps(
        {
            "object_kind": "merge_request",
            "project": {"id": 7},
            "object_attributes": {
                "iid": 3,
                "action": "open",
                "state": "opened",
                "draft": False,
                "target_branch": "dev",
                "last_commit": {"id": "a" * 40},
            },
        }
    ).encode()


def build_worker(
    queue: SQLiteQueue,
    coordinator: "FakeCoordinator",
    *,
    reconciler: "FakeReconciler | None" = None,
    reconciliation_interval_seconds: int = 300,
    heartbeat_seconds: float = 30,
    consumption_status_path=None,
) -> ReviewWorker:
    return ReviewWorker(
        queue,
        coordinator,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        heartbeat_seconds=heartbeat_seconds,
        consumption_status_path=consumption_status_path,
        reconciler=reconciler,
        reconciliation_interval_seconds=reconciliation_interval_seconds,
    )


@dataclass
class FakeCoordinator:
    result: ReviewResult = field(default_factory=lambda: ReviewResult(status="reviewed"))
    error: Exception | None = None
    publish_error_error: Exception | None = None
    requests: list[ReviewRequest] = field(default_factory=list)
    published_errors: list[tuple[ReviewRequest, str]] = field(default_factory=list)

    async def review(self, request: ReviewRequest) -> ReviewResult:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.result

    async def publish_error(self, request: ReviewRequest, error_code: str) -> ReviewResult:
        self.published_errors.append((request, error_code))
        if self.publish_error_error is not None:
            raise self.publish_error_error
        return ReviewResult(status="error_published", gate_status="error")


@dataclass
class FakeReconciler:
    queue: SQLiteQueue | None = None
    error: Exception | None = None
    calls: int = 0

    async def reconcile(self) -> int:
        self.calls += 1
        if self.error is not None:
            raise self.error
        if self.queue is None:
            return 0
        queued = self.queue.enqueue_reconciliation("reconcile:7:3:" + "a" * 40, event_payload())
        return int(queued)


@dataclass
class BlockingReconciler:
    started: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def reconcile(self) -> int:
        self.started.set()
        await self.release.wait()
        return 0


@dataclass
class BlockingCoordinator(FakeCoordinator):
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)

    async def review(self, request: ReviewRequest) -> ReviewResult:
        self.requests.append(request)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        raise AssertionError("unreachable")


@dataclass
class LeaseGuardedBlockingCoordinator(FakeCoordinator):
    started: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    side_effects: list[ReviewRequest] = field(default_factory=list)

    async def review(self, request: ReviewRequest) -> ReviewResult:
        self.requests.append(request)
        self.started.set()
        await self.release.wait()
        request.require_active_lease()
        self.side_effects.append(request)
        return self.result


@pytest.mark.asyncio
async def test_reconciliation_starts_after_the_configured_interval(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    reconciler = FakeReconciler()
    worker = build_worker(queue, FakeCoordinator(), reconciler=reconciler)

    assert await worker.run_once(now=100) == "idle"
    assert await worker.run_once(now=399) == "idle"
    assert await worker.run_once(now=400) == "reconciled"
    assert await worker.run_once(now=401) == "idle"
    assert reconciler.calls == 1


@pytest.mark.asyncio
async def test_due_reconciliation_is_processed_through_the_persistent_queue(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    coordinator = FakeCoordinator()
    reconciler = FakeReconciler(queue=queue)
    worker = build_worker(queue, coordinator, reconciler=reconciler)

    assert await worker.run_once(now=100) == "idle"
    result = await worker.run_once(now=400)

    assert result == "processed"
    assert reconciler.calls == 1
    assert coordinator.requests == [ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40)]


@pytest.mark.asyncio
async def test_reconciliation_failure_is_visible_without_crashing_the_worker(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    reconciler = FakeReconciler(error=RuntimeError("GitLab unavailable"))
    worker = build_worker(queue, FakeCoordinator(), reconciler=reconciler)

    assert await worker.run_once(now=100) == "idle"
    assert await worker.run_once(now=400) == "reconciliation_failed"
    assert await worker.run_once(now=401) == "idle"


@pytest.mark.asyncio
async def test_successful_claim_recovers_reconciliation_queue_unavailability_in_same_cycle(
    tmp_path,
) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    reconciler = FakeReconciler(error=QueueUnavailableError("queue database is busy"))
    status_path = tmp_path / "worker-consumption.json"
    worker = build_worker(
        queue,
        FakeCoordinator(),
        reconciler=reconciler,
        reconciliation_interval_seconds=1,
        consumption_status_path=status_path,
    )

    assert await worker.run_once(now=100) == "idle"
    queue.enqueue("delivery-1", event_payload())
    assert await worker.run_once(now=101) == "processed"

    status = read_worker_consumption_status(status_path)
    assert status.status == "processed"
    assert status.consecutive_queue_unavailable == 0
    assert status.queue_unavailable_since is None
    assert reconciler.calls == 1


@pytest.mark.asyncio
async def test_worker_refreshes_heartbeat_during_long_reconciliation(tmp_path, monkeypatch) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    heartbeat = tmp_path / "worker.heartbeat"
    reconciler = BlockingReconciler()
    heartbeat_writes: list[object] = []

    def record_heartbeat(path) -> None:
        heartbeat_writes.append(path)
        path.touch(exist_ok=True)

    monkeypatch.setattr("ai_reviewer.worker.touch_heartbeat", record_heartbeat)
    worker = ReviewWorker(
        queue,
        FakeCoordinator(),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        heartbeat_seconds=0.01,
        heartbeat_path=heartbeat,
        reconciler=reconciler,
        reconciliation_interval_seconds=1,
    )

    assert await worker.run_once(now=100) == "idle"
    task = asyncio.create_task(worker.run_once(now=101))
    await reconciler.started.wait()
    writes_at_reconciliation_start = len(heartbeat_writes)
    await asyncio.sleep(0.035)
    assert len(heartbeat_writes) > writes_at_reconciliation_start
    reconciler.release.set()

    assert await task == "reconciled"


@pytest.mark.asyncio
async def test_worker_fails_closed_when_reconciliation_heartbeat_fails(
    tmp_path, monkeypatch
) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    reconciler = BlockingReconciler()
    heartbeat_calls = 0

    def failing_heartbeat(path) -> None:
        nonlocal heartbeat_calls
        heartbeat_calls += 1
        if heartbeat_calls >= 3:
            raise HeartbeatError("heartbeat unavailable")

    monkeypatch.setattr("ai_reviewer.worker.touch_heartbeat", failing_heartbeat)
    worker = ReviewWorker(
        queue,
        FakeCoordinator(),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        heartbeat_seconds=0.01,
        heartbeat_path=tmp_path / "worker.heartbeat",
        reconciler=reconciler,
        reconciliation_interval_seconds=1,
    )

    assert await worker.run_once(now=100) == "idle"
    with pytest.raises(HeartbeatError, match="heartbeat unavailable"):
        await worker.run_once(now=101)
    assert heartbeat_calls >= 3


@pytest.mark.asyncio
async def test_worker_completes_a_persisted_delivery(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", event_payload())
    coordinator = FakeCoordinator()
    worker = build_worker(queue, coordinator)

    result = await worker.run_once(now=100)

    assert result == "processed"
    assert coordinator.requests == [ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40)]
    request = coordinator.requests[0]
    assert request.checkpoint_key == "7:3:" + "a" * 40
    assert request.checkpoint_delivery_id == "delivery-1"
    assert request.checkpoint_lease_id
    assert queue.claim_next(now=200) is None


@pytest.mark.asyncio
async def test_worker_retires_an_event_when_json_decoding_hits_the_recursion_limit(
    tmp_path,
    monkeypatch,
) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", b"deeply-nested-json")
    coordinator = FakeCoordinator()

    def raise_recursion_error(payload: bytes) -> None:
        del payload
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr("ai_reviewer.worker.json.loads", raise_recursion_error)
    worker = build_worker(queue, coordinator)

    assert await worker.run_once(now=100) == "failed"
    assert coordinator.requests == []
    with sqlite3.connect(database) as connection:
        state = connection.execute(
            "SELECT status, error_code FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert state == ("failed", "invalid_event")


@pytest.mark.asyncio
async def test_worker_wires_a_durable_model_call_budget_to_the_request(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())

    class Coordinator:
        async def review(self, request: ReviewRequest) -> ReviewResult:
            assert request.model_call_count is not None
            assert request.model_call_reserver is not None
            assert request.model_call_count() == 0
            assert request.model_call_reserver() is True
            assert request.model_call_count() == 1
            return ReviewResult(status="reviewed")

        async def publish_error(self, request: ReviewRequest, error_code: str) -> ReviewResult:
            del request, error_code
            raise AssertionError("the happy path must not publish an error")

    worker = ReviewWorker(
        queue,
        Coordinator(),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        max_review_model_calls=1,
    )

    assert await worker.run_once(now=100) == "processed"
    with sqlite3.connect(database) as connection:
        count = connection.execute(
            "SELECT review_model_calls FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()[0]
    assert count == 1


@pytest.mark.asyncio
async def test_worker_aclose_forwards_to_coordinator(tmp_path) -> None:
    class Coordinator(FakeCoordinator):
        def __init__(self) -> None:
            super().__init__()
            self.closed = 0

        async def aclose(self) -> None:
            self.closed += 1

    coordinator = Coordinator()
    worker = build_worker(SQLiteQueue(tmp_path / "reviewer.db"), coordinator)
    await worker.aclose()
    assert coordinator.closed == 1

    plain_worker = build_worker(SQLiteQueue(tmp_path / "plain.db"), FakeCoordinator())
    await plain_worker.aclose()


@pytest.mark.asyncio
async def test_worker_logs_review_status_and_keeps_stale_delivery_processed(
    tmp_path, caplog
) -> None:
    database = tmp_path / "stale-review.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    worker = build_worker(queue, FakeCoordinator(result=ReviewResult(status="stale")))

    with caplog.at_level(logging.INFO):
        assert await worker.run_once(now=100) == "processed"

    assert "review_status=stale" in caplog.text
    assert "gate_status=none" in caplog.text
    with sqlite3.connect(database) as connection:
        state = connection.execute(
            "SELECT status FROM deliveries WHERE delivery_id = ?", ("delivery-1",)
        ).fetchone()[0]
    assert state == "succeeded"


@pytest.mark.asyncio
async def test_worker_records_a_heartbeat_before_processing(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    heartbeat = tmp_path / "worker.heartbeat"
    worker = ReviewWorker(
        queue,
        FakeCoordinator(),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        heartbeat_path=heartbeat,
    )

    assert await worker.run_once(now=100) == "idle"
    assert heartbeat.is_file()


@pytest.mark.asyncio
async def test_worker_records_a_successful_empty_queue_poll(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    status_path = tmp_path / "worker-consumption.json"
    worker = ReviewWorker(
        queue,
        FakeCoordinator(),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        heartbeat_path=tmp_path / "worker.heartbeat",
        consumption_status_path=status_path,
    )

    assert await worker.run_once(now=100) == "idle"

    status = read_worker_consumption_status(status_path)
    assert status.status == "idle"
    assert status.updated_at == 100
    assert status.last_queue_success_at == 100
    assert status.last_claimed_at is None
    assert status.last_completed_at is None
    assert status.consecutive_queue_unavailable == 0
    assert status.queue_unavailable_since is None


@pytest.mark.asyncio
async def test_worker_records_consecutive_queue_unavailability(tmp_path, monkeypatch) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    status_path = tmp_path / "worker-consumption.json"

    def unavailable_claim(*, now=None, max_running=1):
        del now, max_running
        raise QueueUnavailableError("queue database is busy")

    monkeypatch.setattr(queue, "claim_next", unavailable_claim)
    worker = ReviewWorker(
        queue,
        FakeCoordinator(),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        heartbeat_path=tmp_path / "worker.heartbeat",
        consumption_status_path=status_path,
    )

    assert await worker.run_once(now=100) == "queue_unavailable"
    first = read_worker_consumption_status(status_path)
    assert first.status == "queue_unavailable"
    assert first.updated_at == 100
    assert first.consecutive_queue_unavailable == 1
    assert first.queue_unavailable_since == 100

    assert await worker.run_once(now=130) == "queue_unavailable"
    second = read_worker_consumption_status(status_path)
    assert second.status == "queue_unavailable"
    assert second.updated_at == 130
    assert second.consecutive_queue_unavailable == 2
    assert second.queue_unavailable_since == 100


@pytest.mark.asyncio
async def test_worker_persists_each_queue_unavailable_result_within_heartbeat_interval(
    tmp_path, monkeypatch
) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    status_path = tmp_path / "worker-consumption.json"
    clock = iter((100, 100, 100, 101, 101, 101))
    monkeypatch.setattr(worker_module, "time", lambda: next(clock))

    def unavailable_claim(*, now=None, max_running=1):
        del now, max_running
        raise QueueUnavailableError("queue database is busy")

    monkeypatch.setattr(queue, "claim_next", unavailable_claim)
    worker = build_worker(
        queue,
        FakeCoordinator(),
        heartbeat_seconds=30,
        consumption_status_path=status_path,
    )

    assert await worker.run_once() == "queue_unavailable"
    assert await worker.run_once() == "queue_unavailable"

    status = read_worker_consumption_status(status_path)
    assert status.updated_at == 101
    assert status.consecutive_queue_unavailable == 2
    assert status.queue_unavailable_since == 100


@pytest.mark.asyncio
async def test_worker_preserves_queue_unavailable_streak_across_restart(
    tmp_path, monkeypatch
) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    status_path = tmp_path / "worker-consumption.json"

    def unavailable_claim(*, now=None, max_running=1):
        del now, max_running
        raise QueueUnavailableError("queue database is busy")

    monkeypatch.setattr(queue, "claim_next", unavailable_claim)
    first_worker = build_worker(
        queue,
        FakeCoordinator(),
        consumption_status_path=status_path,
    )
    assert await first_worker.run_once(now=100) == "queue_unavailable"

    restarted_worker = build_worker(
        queue,
        FakeCoordinator(),
        consumption_status_path=status_path,
    )
    assert await restarted_worker.run_once(now=101) == "queue_unavailable"

    status = read_worker_consumption_status(status_path)
    assert status.updated_at == 101
    assert status.consecutive_queue_unavailable == 2
    assert status.queue_unavailable_since == 100


@pytest.mark.asyncio
async def test_worker_recovers_after_queue_access_returns(tmp_path, monkeypatch) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    status_path = tmp_path / "worker-consumption.json"
    original_claim = queue.claim_next
    attempts = 0

    def intermittent_claim(*, now=None, max_running=1):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise QueueUnavailableError("queue database is busy")
        return original_claim(now=now, max_running=max_running)

    monkeypatch.setattr(queue, "claim_next", intermittent_claim)
    worker = ReviewWorker(
        queue,
        FakeCoordinator(),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        heartbeat_path=tmp_path / "worker.heartbeat",
        consumption_status_path=status_path,
    )

    assert await worker.run_once(now=100) == "queue_unavailable"
    assert await worker.run_once(now=130) == "idle"

    recovered = read_worker_consumption_status(status_path)
    assert recovered.status == "idle"
    assert recovered.last_queue_success_at == 130
    assert recovered.consecutive_queue_unavailable == 0
    assert recovered.queue_unavailable_since is None


@pytest.mark.asyncio
async def test_worker_records_successful_claim_and_completion(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", event_payload())
    status_path = tmp_path / "worker-consumption.json"
    worker = ReviewWorker(
        queue,
        FakeCoordinator(),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        heartbeat_path=tmp_path / "worker.heartbeat",
        consumption_status_path=status_path,
    )

    assert await worker.run_once(now=100) == "processed"

    status = read_worker_consumption_status(status_path)
    assert status.status == "processed"
    assert status.last_queue_success_at == 100
    assert status.last_claimed_at == 100
    assert status.last_completed_at == 100
    assert status.consecutive_queue_unavailable == 0


@pytest.mark.asyncio
async def test_worker_fails_closed_when_heartbeat_cannot_be_written(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", event_payload())
    heartbeat = tmp_path / "missing" / "worker.heartbeat"
    worker = ReviewWorker(
        queue,
        FakeCoordinator(),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        heartbeat_path=heartbeat,
    )

    with pytest.raises(RuntimeError, match="heartbeat"):
        await worker.run_once(now=100)
    assert queue.claim_next(now=100) is not None


@pytest.mark.asyncio
async def test_worker_cancels_review_when_lease_renewal_is_lost(tmp_path, monkeypatch) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", event_payload())
    coordinator = BlockingCoordinator()
    monkeypatch.setattr(
        queue,
        "renew",
        lambda delivery_id, lease_id, *, now=None: False,
    )
    worker = build_worker(queue, coordinator, heartbeat_seconds=0.01)

    result = await worker.run_once(now=100)

    assert result == "lease_lost"
    assert coordinator.cancelled.is_set()
    assert coordinator.published_errors == []


@pytest.mark.asyncio
async def test_worker_does_not_publish_error_when_lease_renewal_hits_a_busy_queue(
    tmp_path, monkeypatch
) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", event_payload())
    coordinator = BlockingCoordinator()
    status_path = tmp_path / "worker-consumption.json"

    def busy_renewal(delivery_id, lease_id, *, now=None):
        del delivery_id, lease_id, now
        raise QueueUnavailableError("queue database is busy")

    monkeypatch.setattr(queue, "renew", busy_renewal)
    worker = build_worker(
        queue,
        coordinator,
        heartbeat_seconds=0.01,
        consumption_status_path=status_path,
    )

    result = await worker.run_once(now=100)

    assert result == "queue_unavailable"
    status = read_worker_consumption_status(status_path)
    assert status.status == "queue_unavailable"
    assert status.consecutive_queue_unavailable == 1
    assert coordinator.cancelled.is_set()
    assert coordinator.published_errors == []
    with sqlite3.connect(tmp_path / "reviewer.db") as connection:
        assert connection.execute(
            "SELECT status FROM deliveries WHERE delivery_id = 'delivery-1'"
        ).fetchone() == ("running",)


@pytest.mark.asyncio
async def test_worker_recovers_a_delivery_after_completion_hits_a_busy_queue(
    tmp_path, monkeypatch
) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db", lease_seconds=300)
    queue.enqueue("delivery-1", event_payload())
    status_path = tmp_path / "worker-consumption.json"
    original_complete = queue.complete
    complete_calls = 0

    def intermittent_complete(delivery_id, lease_id, *, now=None):
        nonlocal complete_calls
        complete_calls += 1
        if complete_calls == 1:
            raise QueueUnavailableError("queue database is busy")
        return original_complete(delivery_id, lease_id, now=now)

    monkeypatch.setattr(queue, "complete", intermittent_complete)
    worker = build_worker(
        queue,
        FakeCoordinator(),
        consumption_status_path=status_path,
    )

    assert await worker.run_once(now=100) == "queue_unavailable"
    unavailable = read_worker_consumption_status(status_path)
    assert unavailable.status == "queue_unavailable"
    assert unavailable.consecutive_queue_unavailable == 1

    assert await worker.run_once(now=401) == "processed"
    recovered = read_worker_consumption_status(status_path)
    assert recovered.status == "processed"
    assert recovered.last_queue_success_at == 401
    assert recovered.last_completed_at == 401
    assert recovered.consecutive_queue_unavailable == 0
    with sqlite3.connect(tmp_path / "reviewer.db") as connection:
        assert connection.execute(
            "SELECT status, payload FROM deliveries WHERE delivery_id = 'delivery-1'"
        ).fetchone() == ("succeeded", b"")


@pytest.mark.asyncio
async def test_worker_renews_lease_until_long_review_finishes(tmp_path, monkeypatch) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", event_payload())
    coordinator = FakeCoordinator()
    renewals: list[tuple[str, str]] = []
    second_renewal = asyncio.Event()
    original_renew = queue.renew

    async def delayed_review(request: ReviewRequest) -> ReviewResult:
        coordinator.requests.append(request)
        await asyncio.wait_for(second_renewal.wait(), timeout=2)
        return ReviewResult(status="reviewed")

    def recording_renew(
        delivery_id: str,
        lease_id: str,
        *,
        now: float | None = None,
    ) -> bool:
        renewals.append((delivery_id, lease_id))
        renewed = original_renew(delivery_id, lease_id, now=now)
        if renewed and len(renewals) >= 2:
            second_renewal.set()
        return renewed

    monkeypatch.setattr(coordinator, "review", delayed_review)
    monkeypatch.setattr(queue, "renew", recording_renew)
    worker = build_worker(queue, coordinator, heartbeat_seconds=0.01)

    result = await worker.run_once(now=100)

    assert result == "processed"
    assert len(renewals) >= 2


@pytest.mark.asyncio
async def test_reclaimed_delivery_fences_the_stale_worker_before_its_side_effect(
    tmp_path,
) -> None:
    database = tmp_path / "reviewer.db"
    stale_queue = SQLiteQueue(database, lease_seconds=1)
    current_queue = SQLiteQueue(database, lease_seconds=1)
    stale_queue.enqueue("delivery-1", event_payload())
    stale_coordinator = LeaseGuardedBlockingCoordinator()
    stale_worker = build_worker(stale_queue, stale_coordinator, heartbeat_seconds=60)

    stale_task = asyncio.create_task(stale_worker.run_once(now=100))
    await stale_coordinator.started.wait()

    current_coordinator = FakeCoordinator()
    current_worker = build_worker(current_queue, current_coordinator)
    assert await current_worker.run_once(now=102) == "processed"

    stale_coordinator.release.set()
    assert await stale_task == "lease_lost"
    assert stale_coordinator.side_effects == []
    assert current_coordinator.requests == [
        ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40)
    ]


@pytest.mark.asyncio
async def test_decoding_failure_is_retried_without_crashing_worker(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", event_payload())
    request = httpx.Request("GET", "https://git.example.test/api/v4/projects/7/merge_requests/3")
    coordinator = FakeCoordinator(
        error=httpx.DecodingError("invalid compressed response", request=request)
    )
    worker = build_worker(queue, coordinator)

    result = await worker.run_once(now=100)

    assert result == "retrying"
    assert queue.claim_next(now=109) is None
    retried = queue.claim_next(now=110)
    assert retried is not None
    assert retried.attempts == 2
    assert coordinator.published_errors == []


@pytest.mark.asyncio
async def test_transient_http_failure_is_retried_without_storing_error_text(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", event_payload())
    request = httpx.Request("POST", "https://relay.example.test/v1/chat/completions")
    coordinator = FakeCoordinator(error=httpx.ReadTimeout("secret response body", request=request))
    worker = build_worker(queue, coordinator)

    result = await worker.run_once(now=100)

    assert result == "retrying"
    assert queue.claim_next(now=109) is None
    retried = queue.claim_next(now=110)
    assert retried is not None
    assert retried.attempts == 2
    assert coordinator.published_errors == []


@pytest.mark.asyncio
async def test_model_response_failure_is_retried_with_its_specific_error_code(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    error_code = "invalid_model_api_response"
    coordinator = FakeCoordinator(
        error=ModelResponseError(error_code, "model response unavailable")
    )
    worker = build_worker(queue, coordinator)

    result = await worker.run_once(now=100)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status, attempts, available_at, error_code FROM deliveries "
            "WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert result == "retrying"
    assert row == ("queued", 1, 110, error_code)
    assert coordinator.published_errors == []
    assert queue.claim_next(now=109) is None
    retried = queue.claim_next(now=110)
    assert retried is not None
    assert retried.attempts == 2


@pytest.mark.parametrize(
    "error_code",
    ["model_response_too_large", "model_reasoning_too_large"],
)
@pytest.mark.asyncio
async def test_local_output_budget_failure_is_published_once_without_retry(
    tmp_path,
    error_code,
) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    coordinator = FakeCoordinator(
        error=ModelResponseError(error_code, "model output budget exceeded")
    )
    worker = build_worker(queue, coordinator)

    result = await worker.run_once(now=100)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status, attempts, error_code FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert result == "failed"
    assert row == ("failed", 1, error_code)
    assert coordinator.published_errors == [
        (ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40), error_code)
    ]
    assert len(coordinator.requests) == 1
    assert queue.claim_next(now=200) is None


@pytest.mark.parametrize("status_code", [429, 503])
@pytest.mark.asyncio
async def test_transient_http_status_failure_still_retries(tmp_path, status_code) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    request = httpx.Request("POST", "https://relay.example.test/v1/responses")
    coordinator = FakeCoordinator(
        error=httpx.HTTPStatusError(
            "temporary",
            request=request,
            response=httpx.Response(status_code, request=request),
        )
    )
    worker = build_worker(queue, coordinator)

    assert await worker.run_once(now=100) == "retrying"
    retried = queue.claim_next(now=110)
    assert retried is not None
    assert retried.attempts == 2
    assert coordinator.published_errors == []


@pytest.mark.parametrize(
    ("error_code", "failure"),
    [
        ("model_stream_idle_timeout", None),
        ("model_response_failed", ChannelFailure("overloaded")),
    ],
)
@pytest.mark.asyncio
async def test_explicit_transient_model_failure_still_retries(
    tmp_path, error_code, failure
) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    coordinator = FakeCoordinator(
        error=ModelResponseError(error_code, "temporary", channel_failure=failure)
    )
    worker = build_worker(queue, coordinator)

    assert await worker.run_once(now=100) == "retrying"
    retried = queue.claim_next(now=110)
    assert retried is not None
    assert retried.attempts == 2
    assert coordinator.published_errors == []


@pytest.mark.asyncio
async def test_final_model_response_failure_publishes_the_specific_error(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    error_code = "invalid_model_api_response"
    coordinator = FakeCoordinator(
        error=ModelResponseError(error_code, "model response unavailable")
    )
    worker = build_worker(queue, coordinator)

    assert await worker.run_once(now=100) == "retrying"
    assert await worker.run_once(now=110) == "retrying"
    result = await worker.run_once(now=130)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status, attempts, error_code FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert result == "failed"
    assert coordinator.published_errors == [
        (ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40), error_code)
    ]
    assert row == ("failed", 3, error_code)


@pytest.mark.asyncio
async def test_model_response_retry_can_succeed_without_publishing_an_error(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    coordinator = FakeCoordinator(
        error=ModelResponseError(
            "invalid_model_api_response",
            "model response unavailable",
        )
    )
    worker = build_worker(queue, coordinator)

    assert await worker.run_once(now=100) == "retrying"
    coordinator.error = None
    result = await worker.run_once(now=110)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status, attempts, error_code FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert result == "processed"
    assert row == ("succeeded", 2, None)
    assert coordinator.published_errors == []


@pytest.mark.asyncio
async def test_plain_value_error_is_not_retried_as_a_model_response_failure(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    coordinator = FakeCoordinator(error=ValueError("programming error"))
    worker = build_worker(queue, coordinator)

    result = await worker.run_once(now=100)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status, attempts, error_code FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert result == "failed"
    assert row == ("failed", 1, "invalid_review")
    assert coordinator.published_errors == [
        (
            ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40),
            "invalid_review",
        )
    ]


@pytest.mark.asyncio
async def test_unexpected_review_error_is_terminalized_without_blocking_the_queue(
    tmp_path,
    caplog,
) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    coordinator = FakeCoordinator(error=AttributeError("secret-coordinator-output"))
    worker = build_worker(queue, coordinator)

    with caplog.at_level(logging.ERROR, logger="ai_reviewer.worker"):
        result = await worker.run_once(now=100)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status, attempts, error_code FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert result == "failed"
    assert row == ("failed", 1, "internal_error")
    assert coordinator.published_errors == [
        (
            ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40),
            "internal_error",
        )
    ]
    assert "AttributeError" in caplog.text
    assert "secret-coordinator-output" not in caplog.text

    coordinator.error = None
    queue.enqueue("delivery-2", event_payload())
    assert await worker.run_once(now=101) == "processed"


@pytest.mark.asyncio
async def test_unexpected_error_publication_failure_releases_the_delivery_lease(
    tmp_path,
    caplog,
) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    coordinator = FakeCoordinator(
        error=AttributeError("secret-review-output"),
        publish_error_error=KeyError("secret-publication-output"),
    )
    worker = build_worker(queue, coordinator)

    with caplog.at_level(logging.ERROR, logger="ai_reviewer.worker"):
        result = await worker.run_once(now=100)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status, error_code FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert result == "error_report_failed"
    assert row == ("failed", "internal_error")
    assert "AttributeError" in caplog.text
    assert "KeyError" in caplog.text
    assert "secret-review-output" not in caplog.text
    assert "secret-publication-output" not in caplog.text


@pytest.mark.asyncio
async def test_final_transient_failure_publishes_error_before_failing_delivery(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    request = httpx.Request("POST", "https://relay.example.test/v1/chat/completions")
    coordinator = FakeCoordinator(error=httpx.ReadTimeout("timeout", request=request))
    worker = build_worker(queue, coordinator)

    assert await worker.run_once(now=100) == "retrying"
    assert await worker.run_once(now=110) == "retrying"
    result = await worker.run_once(now=130)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status, error_code FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert result == "failed"
    assert coordinator.published_errors == [
        (ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40), "transport")
    ]
    assert row == ("failed", "transport")


@pytest.mark.asyncio
async def test_error_publication_failure_is_reported_without_leaving_the_lease_running(
    tmp_path,
) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    request = httpx.Request("POST", "https://relay.example.test/v1/chat/completions")
    coordinator = FakeCoordinator(
        error=httpx.ReadTimeout("timeout", request=request),
        publish_error_error=RuntimeError("GitLab unavailable"),
    )
    worker = build_worker(queue, coordinator)

    assert await worker.run_once(now=100) == "retrying"
    assert await worker.run_once(now=110) == "retrying"
    result = await worker.run_once(now=130)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status, error_code FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert result == "error_report_failed"
    assert row == ("failed", "transport")


@pytest.mark.asyncio
async def test_worker_renews_and_refreshes_heartbeat_during_error_publication(
    tmp_path, monkeypatch
) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", event_payload())
    heartbeat = tmp_path / "worker.heartbeat"
    heartbeat_writes: list[object] = []
    renewals: list[tuple[str, str]] = []
    second_renewal = asyncio.Event()
    original_renew = queue.renew

    def record_heartbeat(path) -> None:
        heartbeat_writes.append(path)
        path.touch(exist_ok=True)

    def recording_renew(
        delivery_id: str,
        lease_id: str,
        *,
        now: float | None = None,
    ) -> bool:
        renewals.append((delivery_id, lease_id))
        renewed = original_renew(delivery_id, lease_id, now=now)
        if renewed and len(renewals) >= 2:
            second_renewal.set()
        return renewed

    coordinator = FakeCoordinator(error=ValueError("invalid review"))

    async def delayed_publish_error(request: ReviewRequest, error_code: str) -> ReviewResult:
        await asyncio.wait_for(second_renewal.wait(), timeout=2)
        coordinator.published_errors.append((request, error_code))
        return ReviewResult(status="error_published", gate_status="error")

    monkeypatch.setattr("ai_reviewer.worker.touch_heartbeat", record_heartbeat)
    monkeypatch.setattr(queue, "renew", recording_renew)
    monkeypatch.setattr(coordinator, "publish_error", delayed_publish_error)
    worker = ReviewWorker(
        queue,
        coordinator,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        heartbeat_seconds=0.01,
        heartbeat_path=heartbeat,
    )

    result = await worker.run_once()

    assert result == "failed"
    assert len(heartbeat_writes) >= 3
    assert len(renewals) >= 2


@pytest.mark.asyncio
async def test_worker_fails_closed_when_error_publication_heartbeat_fails(
    tmp_path, monkeypatch
) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    heartbeat_calls = 0

    def failing_heartbeat(path) -> None:
        nonlocal heartbeat_calls
        heartbeat_calls += 1
        if heartbeat_calls >= 2:
            raise HeartbeatError("heartbeat unavailable")

    coordinator = FakeCoordinator(error=ValueError("invalid review"))

    async def blocked_publish_error(request: ReviewRequest, error_code: str) -> ReviewResult:
        await asyncio.sleep(1)
        return ReviewResult(status="error_published", gate_status="error")

    monkeypatch.setattr("ai_reviewer.worker.touch_heartbeat", failing_heartbeat)
    monkeypatch.setattr(coordinator, "publish_error", blocked_publish_error)
    worker = ReviewWorker(
        queue,
        coordinator,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        heartbeat_seconds=0.01,
        heartbeat_path=tmp_path / "worker.heartbeat",
    )

    with pytest.raises(HeartbeatError, match="heartbeat unavailable"):
        await worker.run_once()

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert row == ("running",)


@pytest.mark.asyncio
async def test_attempts_exhausted_after_lease_recovery_publishes_error(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database, lease_seconds=1)
    queue.enqueue("delivery-1", event_payload())
    assert queue.claim_next(now=100) is not None
    assert queue.claim_next(now=102) is not None
    assert queue.claim_next(now=104) is not None
    coordinator = FakeCoordinator()
    worker = build_worker(queue, coordinator)

    result = await worker.run_once(now=106)

    assert result == "failed"
    assert coordinator.requests == []
    assert coordinator.published_errors == [
        (
            ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40),
            "attempts_exhausted",
        )
    ]


@pytest.mark.asyncio
async def test_error_publication_rechecks_lease_after_async_side_effect(
    tmp_path, monkeypatch
) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database, lease_seconds=1)
    queue.enqueue("delivery-1", event_payload())
    clock = [time()]
    for claim_time in (clock[0], clock[0] + 2, clock[0] + 4):
        assert queue.claim_next(now=claim_time) is not None
    clock[0] += 6

    coordinator = FakeCoordinator()

    async def publish_error(request: ReviewRequest, error_code: str) -> ReviewResult:
        coordinator.published_errors.append((request, error_code))
        clock[0] += 100
        return ReviewResult(status="error_published", gate_status="error")

    monkeypatch.setattr(coordinator, "publish_error", publish_error)
    monkeypatch.setattr("ai_reviewer.worker.time", lambda: clock[0])
    monkeypatch.setattr(queue_module.time, "time", lambda: clock[0])
    worker = build_worker(queue, coordinator)

    result = await worker.run_once()

    assert result == "lease_lost"
    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status, error_code FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert row == ("running", "lease_expired")


@pytest.mark.asyncio
async def test_invalid_delivery_is_failed_without_calling_the_coordinator(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", b"{}")
    coordinator = FakeCoordinator()
    worker = build_worker(queue, coordinator)

    result = await worker.run_once(now=100)

    assert result == "failed"
    assert coordinator.requests == []
    assert queue.claim_next(now=200) is None


@pytest.mark.parametrize("error_code", ["invalid_location", "invalid_model_schema"])
@pytest.mark.asyncio
async def test_worker_preserves_review_validation_error_code(tmp_path, error_code) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", event_payload())
    coordinator = FakeCoordinator(error=ReviewValidationError(error_code, "validation details"))
    worker = build_worker(queue, coordinator)

    result = await worker.run_once(now=100)

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT status, error_code FROM deliveries WHERE delivery_id = ?",
            ("delivery-1",),
        ).fetchone()
    assert result == "failed"
    assert row == ("failed", error_code)
    assert coordinator.published_errors == []


@pytest.mark.asyncio
async def test_worker_rejects_a_tampered_out_of_scope_project_before_api_access(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    payload = json.loads(event_payload())
    payload["project"]["id"] = 8
    queue.enqueue("delivery-1", json.dumps(payload).encode())
    coordinator = FakeCoordinator()
    worker = build_worker(queue, coordinator)

    result = await worker.run_once(now=100)

    assert result == "ignored"
    assert coordinator.requests == []
    assert queue.claim_next(now=200) is None


@pytest.mark.asyncio
async def test_worker_rejects_a_tampered_out_of_scope_target_branch(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    payload = json.loads(event_payload())
    payload["object_attributes"]["target_branch"] = "feature/untrusted"
    queue.enqueue("delivery-1", json.dumps(payload).encode())
    coordinator = FakeCoordinator()
    worker = build_worker(queue, coordinator)

    result = await worker.run_once(now=100)

    assert result == "ignored"
    assert coordinator.requests == []
    assert queue.claim_next(now=200) is None
