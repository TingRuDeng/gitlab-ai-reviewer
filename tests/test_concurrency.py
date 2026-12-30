import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from threading import Barrier

import httpx
import pytest
from pydantic import ValidationError
from test_queued_notices import GitLabHTTP, event

from ai_reviewer import cli
from ai_reviewer.config import WorkerSettings
from ai_reviewer.health import HeartbeatError, read_worker_consumption_status
from ai_reviewer.model import ModelResponseError
from ai_reviewer.queue import QueueUnavailableError, SQLiteQueue
from ai_reviewer.runtime import build_worker

_WAIT_TIMEOUT = 10


def settings_for(tmp_path, **kwargs):
    return WorkerSettings(
        database_path=tmp_path / "queue.db",
        gitlab_base_url="https://git.test",
        gitlab_project_token="test",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        openai_base_url="https://relay.test",
        openai_api_key="test",
        openai_model="test",
        queue_poll_seconds=0.1,
        **kwargs,
    )


@pytest.mark.parametrize("value", ["1", "2"])
def test_concurrency_environment(tmp_path, monkeypatch, value):
    monkeypatch.setenv("AI_REVIEW_WORKER_CONCURRENCY", value)
    assert settings_for(tmp_path).worker_concurrency == int(value)


@pytest.mark.parametrize("value", ["0", "3", "-1", "", "true", "1.5", "1.0"])
def test_invalid_concurrency_environment(tmp_path, monkeypatch, value):
    monkeypatch.setenv("AI_REVIEW_WORKER_CONCURRENCY", value)
    with pytest.raises(ValidationError):
        settings_for(tmp_path)


def test_concurrency_defaults_to_serial(tmp_path):
    assert settings_for(tmp_path).worker_concurrency == 1


def event_sha(iid, sha):
    payload = json.loads(event(iid))
    payload["object_attributes"]["last_commit"]["id"] = sha
    return json.dumps(payload).encode()


def test_claim_skips_same_mr_across_multiple_pages(tmp_path):
    queue = SQLiteQueue(tmp_path / "queue.db")
    queue.enqueue("first", event(1))
    first = queue.claim_next(max_running=2)
    for n in range(105):
        queue.enqueue(f"same-mr-{n}", event_sha(1, f"{n:040x}"))
    queue.enqueue("other", event(2))
    second = queue.claim_next(max_running=2)
    assert second.delivery_id == "other"
    assert queue.claim_next(max_running=2) is None
    queue.complete(second.delivery_id, second.lease_id)
    assert queue.claim_next(max_running=2) is None
    queue.complete(first.delivery_id, first.lease_id)
    assert queue.claim_next(max_running=2).delivery_id == "same-mr-0"


@pytest.mark.parametrize("same_mr", [False, True])
def test_two_connections_enforce_atomic_capacity_and_mr_exclusion(tmp_path, same_mr):
    database = tmp_path / "queue.db"
    queues = [SQLiteQueue(database) for _ in range(4)]
    for iid in range(1, 5):
        queues[0].enqueue(f"mr-{iid}", event_sha(1 if same_mr else iid, f"{iid:040x}"))
    barrier = Barrier(4)

    def claim(index):
        barrier.wait(timeout=5)
        return queues[index].claim_next(max_running=2)

    with ThreadPoolExecutor(max_workers=4) as pool:
        claimed = [item for item in pool.map(claim, range(4)) if item is not None]
    assert len(claimed) == (1 if same_mr else 2)
    assert len({json.loads(item.payload)["object_attributes"]["iid"] for item in claimed}) == len(
        claimed
    )


def test_unidentified_payload_is_claimed_exclusively(tmp_path):
    queue = SQLiteQueue(tmp_path / "queue.db")
    queue.enqueue("valid", event(1))
    first = queue.claim_next(max_running=2)
    queue.enqueue("invalid", b"invalid")
    queue.enqueue("other", event(2))
    second = queue.claim_next(max_running=2)
    assert second.delivery_id == "other"
    queue.complete(second.delivery_id, second.lease_id)
    assert queue.claim_next(max_running=2) is None
    queue.complete(first.delivery_id, first.lease_id)
    assert queue.claim_next(max_running=2).delivery_id == "invalid"
    queue.enqueue("third", event(3))
    assert queue.claim_next(max_running=2) is None


@pytest.mark.asyncio
async def test_two_reviews_overlap_while_third_stays_queued(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, worker_concurrency=2)
    entered = [asyncio.Event() for _ in range(3)]
    release = [asyncio.Event() for _ in range(3)]
    gitlab = GitLabHTTP()

    class Model:
        calls = 0
        active = 0
        peak = 0

        async def review(self, prompt):
            index = self.calls
            self.calls += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
            entered[index].set()
            try:
                await release[index].wait()
                return '{"summary":"ok","findings":[]}'
            finally:
                self.active -= 1

    async with httpx.AsyncClient(transport=httpx.MockTransport(gitlab)) as http:
        worker = build_worker(settings, http)
        worker._reconciler = None
        model = Model()
        worker._coordinator._model = model
        for iid in range(1, 4):
            worker._queue.enqueue(f"mr-{iid}", event(iid))
        monkeypatch.setattr(cli, "WorkerSettings", lambda: settings)
        monkeypatch.setattr(cli, "build_worker", lambda settings, client: worker)
        monkeypatch.setattr(cli, "QUEUED_NOTICE_INTERVAL_SECONDS", 0.01)
        task = asyncio.create_task(cli._run_worker(once=False))
        try:
            await asyncio.wait_for(entered[0].wait(), _WAIT_TIMEOUT)
            await asyncio.wait_for(entered[1].wait(), _WAIT_TIMEOUT)
            assert not entered[2].is_set()
            with sqlite3.connect(settings.database_path) as c:
                assert c.execute(
                    "SELECT status,attempts FROM deliveries WHERE delivery_id='mr-3'"
                ).fetchone() == ("queued", 0)
            for _ in range(100):
                if 3 in gitlab.notes:
                    break
                await asyncio.sleep(0.01)
            assert "phase=queued" in gitlab.notes[3]["notes"][0]["body"]
            release[0].set()
            await asyncio.wait_for(entered[2].wait(), _WAIT_TIMEOUT)
            assert model.peak == 2
            assert model.active == 2
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        assert model.active == 0
        with sqlite3.connect(settings.database_path) as c:
            assert (
                c.execute("SELECT count(*) FROM deliveries WHERE status='running'").fetchone()[0]
                == 2
            )
            assert (
                c.execute("SELECT attempts FROM deliveries ORDER BY delivery_id").fetchall()
                == [(1,)] * 3
            )


class TwoModels:
    def __init__(self, error=None):
        self.error = error
        self.calls = 0
        self.entered = [asyncio.Event(), asyncio.Event()]
        self.release = [asyncio.Event(), asyncio.Event()]

    async def review(self, prompt):
        index = self.calls
        self.calls += 1
        self.entered[index].set()
        await self.release[index].wait()
        if index == 0 and self.error is not None:
            raise self.error
        return '{"summary":"ok","findings":[]}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("secret-timeout"),
        ModelResponseError("model_stream_error", "secret-stream"),
        httpx.HTTPStatusError(
            "secret-overload",
            request=httpx.Request("POST", "https://relay.test"),
            response=httpx.Response(429),
        ),
        httpx.HTTPStatusError(
            "secret-overload",
            request=httpx.Request("POST", "https://relay.test"),
            response=httpx.Response(503),
        ),
    ],
)
async def test_one_review_retries_without_affecting_other_ledger(tmp_path, error, caplog):
    settings = settings_for(tmp_path, max_review_batches=2)
    gitlab = GitLabHTTP()
    async with httpx.AsyncClient(transport=httpx.MockTransport(gitlab)) as http:
        worker = build_worker(settings, http)
        worker._reconciler = None
        model = TwoModels(error)
        worker._coordinator._model = model
        for iid in (1, 2):
            worker._queue.enqueue(str(iid), event(iid))
        tasks = [asyncio.create_task(worker.run_once(max_running=2))]
        try:
            await asyncio.wait_for(model.entered[0].wait(), _WAIT_TIMEOUT)
            tasks.append(asyncio.create_task(worker.run_once(max_running=2)))
            await asyncio.wait_for(model.entered[1].wait(), _WAIT_TIMEOUT)
            model.release[0].set()
            assert await asyncio.wait_for(tasks[0], _WAIT_TIMEOUT) == "retrying"
            assert not tasks[1].done()
            model.release[1].set()
            assert await asyncio.wait_for(tasks[1], _WAIT_TIMEOUT) == "processed"
            with sqlite3.connect(settings.database_path) as c:
                assert c.execute(
                    "SELECT status,attempts,review_model_calls FROM deliveries ORDER BY delivery_id"
                ).fetchall() == [("queued", 1, 1), ("succeeded", 1, 1)]
                assert c.execute(
                    "SELECT review_key,model_calls FROM review_budgets ORDER BY review_key"
                ).fetchall() == [(f"7:{iid}:{'a' * 40}", 1) for iid in (1, 2)]
                assert (
                    c.execute(
                        "SELECT count(*) FROM review_checkpoints WHERE review_key=?",
                        (f"7:2:{'a' * 40}",),
                    ).fetchone()[0]
                    == 1
                )
            assert "status=passed" in gitlab.notes[2]["notes"][0]["body"]
            assert "secret-" not in caplog.text
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_health_aggregates_active_reviews_and_preserves_queue_failure(tmp_path, monkeypatch):
    status_path = tmp_path / "status.json"
    settings = settings_for(tmp_path, worker_consumption_status_path=status_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(GitLabHTTP())) as http:
        worker = build_worker(settings, http)
        worker._reconciler = None
        model = TwoModels()
        worker._coordinator._model = model
        for iid in (1, 2):
            worker._queue.enqueue(str(iid), event(iid))
        tasks = [asyncio.create_task(worker.run_once(max_running=2))]
        try:
            await asyncio.wait_for(model.entered[0].wait(), _WAIT_TIMEOUT)
            tasks.append(asyncio.create_task(worker.run_once(max_running=2)))
            await asyncio.wait_for(model.entered[1].wait(), _WAIT_TIMEOUT)
            assert await worker.run_once(max_running=2) == "idle"
            assert read_worker_consumption_status(status_path).status == "processing"
            original = worker._queue.claim_next

            def fail(**kwargs):
                raise QueueUnavailableError("secret-path")

            monkeypatch.setattr(worker._queue, "claim_next", fail)
            assert await worker.run_once(max_running=2) == "queue_unavailable"
            failure = read_worker_consumption_status(status_path)
            model.release[0].set()
            assert await asyncio.wait_for(tasks[0], _WAIT_TIMEOUT) == "processed"
            state = read_worker_consumption_status(status_path)
            assert state.status == "queue_unavailable"
            assert state.queue_unavailable_since == failure.queue_unavailable_since
            monkeypatch.setattr(worker._queue, "claim_next", original)
            assert await worker.run_once(max_running=2) == "idle"
            state = read_worker_consumption_status(status_path)
            assert state.status == "processing"
            assert state.consecutive_queue_unavailable == 0
            model.release[1].set()
            assert await asyncio.wait_for(tasks[1], _WAIT_TIMEOUT) == "processed"
            assert read_worker_consumption_status(status_path).status == "processed"
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_once_remains_single_delivery_with_concurrency_two(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, worker_concurrency=2)
    async with httpx.AsyncClient(transport=httpx.MockTransport(GitLabHTTP())) as http:
        worker = build_worker(settings, http)
        worker._reconciler = None
        model = TwoModels()
        model.release[0].set()
        worker._coordinator._model = model
        for iid in (1, 2):
            worker._queue.enqueue(str(iid), event(iid))
        monkeypatch.setattr(cli, "WorkerSettings", lambda: settings)
        monkeypatch.setattr(cli, "build_worker", lambda settings, client: worker)
        assert await cli._run_worker(once=True) == 0
        assert model.calls == 1
        assert len(worker._queue.list_queued()) == 1


@pytest.mark.asyncio
async def test_lost_lease_cancels_only_its_own_model(tmp_path):
    settings = settings_for(tmp_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(GitLabHTTP())) as http:
        worker = build_worker(settings, http)
        worker._reconciler = None
        worker._heartbeat_seconds = 0.01
        model = TwoModels()
        worker._coordinator._model = model
        for iid in (1, 2):
            worker._queue.enqueue(str(iid), event(iid))
        tasks = [asyncio.create_task(worker.run_once(max_running=2))]
        try:
            await asyncio.wait_for(model.entered[0].wait(), _WAIT_TIMEOUT)
            tasks.append(asyncio.create_task(worker.run_once(max_running=2)))
            await asyncio.wait_for(model.entered[1].wait(), _WAIT_TIMEOUT)
            with sqlite3.connect(settings.database_path) as c:
                previous = c.execute(
                    "SELECT locked_at FROM deliveries WHERE delivery_id='2'"
                ).fetchone()[0]
                c.execute("UPDATE deliveries SET lease_id='new-owner' WHERE delivery_id='1'")
            assert await asyncio.wait_for(tasks[0], _WAIT_TIMEOUT) == "lease_lost"
            assert not tasks[1].done()
            await asyncio.sleep(0.03)
            with sqlite3.connect(settings.database_path) as c:
                assert (
                    c.execute("SELECT locked_at FROM deliveries WHERE delivery_id='2'").fetchone()[
                        0
                    ]
                    > previous
                )
            model.release[1].set()
            assert await asyncio.wait_for(tasks[1], _WAIT_TIMEOUT) == "processed"
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_fatal_heartbeat_stops_concurrent_pool_and_joins_models(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, worker_concurrency=2)
    stopped = []
    model = TwoModels()
    original_review = model.review

    async def tracked(prompt):
        try:
            return await original_review(prompt)
        finally:
            stopped.append(True)

    model.review = tracked
    async with httpx.AsyncClient(transport=httpx.MockTransport(GitLabHTTP())) as http:
        worker = build_worker(settings, http)
        worker._reconciler = None
        worker._heartbeat_seconds = 0.01
        worker._coordinator._model = model
        for iid in (1, 2):
            worker._queue.enqueue(str(iid), event(iid))
        task = asyncio.create_task(cli._consume_worker(worker, settings, once=False))
        try:
            await asyncio.wait_for(model.entered[1].wait(), _WAIT_TIMEOUT)

            def fatal():
                raise HeartbeatError("heartbeat unavailable")

            monkeypatch.setattr(worker, "_record_heartbeat", fatal)
            with pytest.raises(HeartbeatError):
                await asyncio.wait_for(task, _WAIT_TIMEOUT)
            assert len(stopped) == 2
            assert worker._active_reviews == 0
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_reconciliation_remains_single_even_when_interval_elapses(tmp_path):
    from test_worker import BlockingReconciler

    reconciler = BlockingReconciler()
    settings = settings_for(tmp_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(GitLabHTTP())) as http:
        worker = build_worker(settings, http)
        worker._reconciler = reconciler
        worker._reconciliation_interval_seconds = 1
        assert await worker.run_once(now=100) == "idle"
        task = asyncio.create_task(worker.run_once(now=101, max_running=2))
        try:
            await asyncio.wait_for(reconciler.started.wait(), _WAIT_TIMEOUT)
            assert (
                await asyncio.wait_for(worker.run_once(now=105, max_running=2), _WAIT_TIMEOUT)
                == "idle"
            )
            reconciler.release.set()
            assert await asyncio.wait_for(task, _WAIT_TIMEOUT) == "reconciled"
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_slow_reconciliation_does_not_publish_a_stale_health_timestamp(tmp_path):
    from test_worker import BlockingReconciler

    status_path = tmp_path / "status.json"
    settings = settings_for(tmp_path, worker_consumption_status_path=status_path)
    reconciler = BlockingReconciler()
    async with httpx.AsyncClient(transport=httpx.MockTransport(GitLabHTTP())) as http:
        worker = build_worker(settings, http)
        worker._reconciler = reconciler
        worker._next_reconciliation_at = 0
        model = TwoModels()
        model.release[0].set()
        worker._coordinator._model = model
        slow = asyncio.create_task(worker.run_once(max_running=2))
        try:
            await asyncio.wait_for(reconciler.started.wait(), _WAIT_TIMEOUT)
            worker._queue.enqueue("first", event(1))
            assert await worker.run_once(max_running=2) == "processed"
            worker._queue.enqueue("second", event(2))
            reconciler.release.set()
            await asyncio.wait_for(model.entered[1].wait(), _WAIT_TIMEOUT)
            status = read_worker_consumption_status(status_path)
            assert status.status == "processing"
            assert status.updated_at >= status.last_completed_at
        finally:
            slow.cancel()
            await asyncio.gather(slow, return_exceptions=True)
