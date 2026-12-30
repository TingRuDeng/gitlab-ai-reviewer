import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import time

import pytest

import ai_reviewer.queue as queue_module
from ai_reviewer.queue import QueueUnavailableError, SQLiteQueue


def _active_review_payload(sha="a" * 40, project=7, iid=3):
    return json.dumps(
        {"project": {"id": project}, "object_attributes": {"iid": iid, "last_commit": {"id": sha}}}
    ).encode()


@pytest.mark.parametrize("state", ["queued", "running", "retrying"])
@pytest.mark.parametrize("first_reconciliation", [False, True])
def test_same_head_active_delivery_prevents_duplicate_enqueue(
    tmp_path, state, first_reconciliation
):
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    payload = _active_review_payload()
    first = queue.enqueue_reconciliation if first_reconciliation else queue.enqueue
    second = queue.enqueue if first_reconciliation else queue.enqueue_reconciliation
    assert first("first", payload)
    if state != "queued":
        item = queue.claim_next(now=100)
        assert item is not None
        if state == "retrying":
            queue.retry("first", item.lease_id, available_at=200, error_code="transport", now=100)
    with sqlite3.connect(tmp_path / "reviewer.db") as connection:
        before = connection.execute("SELECT * FROM deliveries").fetchall()
    assert second("second", payload) is False
    with sqlite3.connect(tmp_path / "reviewer.db") as connection:
        assert connection.execute("SELECT * FROM deliveries").fetchall() == before


def test_concurrent_webhook_and_reconciliation_admit_one_head(tmp_path):
    database = tmp_path / "reviewer.db"
    queues = [SQLiteQueue(database), SQLiteQueue(database)]
    barrier = Barrier(2)

    def enqueue(index):
        barrier.wait(timeout=5)
        method = queues[index].enqueue if index == 0 else queues[index].enqueue_reconciliation
        return method(str(index), _active_review_payload())

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(enqueue, [0, 1])) == [False, True]


@pytest.mark.parametrize("state", ["succeeded", "failed"])
def test_terminal_webhook_does_not_prevent_reconciliation(tmp_path, state):
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    payload = _active_review_payload()
    assert queue.enqueue("webhook", payload)
    item = queue.claim_next(now=100)
    assert item is not None
    if state == "succeeded":
        queue.complete(item.delivery_id, item.lease_id, now=100)
    else:
        queue.fail(item.delivery_id, item.lease_id, error_code="transport", now=100)
    assert queue.enqueue_reconciliation("reconcile", payload)


@pytest.mark.parametrize("change", [{"sha": "b" * 40}, {"project": 8}, {"iid": 4}])
def test_distinct_review_identity_is_not_coalesced(tmp_path, change):
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    assert queue.enqueue("first", _active_review_payload())
    assert queue.enqueue_reconciliation("second", _active_review_payload(**change))


def test_active_webhook_blocks_revival_of_terminal_reconciliation(tmp_path):
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    payload = _active_review_payload()
    assert queue.enqueue_reconciliation("reconcile", payload)
    item = queue.claim_next(now=100)
    assert item is not None
    queue.complete(item.delivery_id, item.lease_id, now=100)
    assert queue.enqueue("webhook", payload)
    assert queue.enqueue_reconciliation("reconcile", payload) is False
    assert queue.claim_next(now=100).delivery_id == "webhook"


def test_unparseable_identity_keeps_delivery_id_deduplication(tmp_path):
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    assert queue.enqueue("first", b"invalid")
    assert queue.enqueue_reconciliation("second", b"invalid")
    assert queue.enqueue("first", b"invalid") is False


def test_running_rows_without_a_lease_are_requeued_during_startup(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE deliveries (
                delivery_id TEXT PRIMARY KEY,
                payload BLOB NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL,
                available_at REAL NOT NULL,
                locked_at REAL,
                lease_id TEXT,
                error_code TEXT,
                review_model_calls INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO deliveries (
                delivery_id, payload, status, attempts, available_at, locked_at,
                lease_id, error_code, review_model_calls, created_at, updated_at
            ) VALUES ('stuck', X'01', 'running', 1, 0, NULL, NULL, NULL, 0, 1, 1)
            """
        )
        connection.execute(
            """
            INSERT INTO deliveries (
                delivery_id, payload, status, attempts, available_at, locked_at,
                lease_id, error_code, review_model_calls, created_at, updated_at
            ) VALUES ('queued', X'02', 'queued', 0, 0, NULL, NULL, NULL, 0, 2, 2)
            """
        )

    queue = SQLiteQueue(database, lease_seconds=30)

    claimed = queue.claim_next(now=100)

    assert claimed is not None
    assert claimed.delivery_id == "stuck"
    assert claimed.attempts == 2


def test_locked_delivery_write_uses_a_retryable_queue_error(tmp_path, monkeypatch) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", b"event")
    item = queue.claim_next(now=100)
    assert item is not None

    blocker = sqlite3.connect(database, timeout=0.1)
    blocker.execute("BEGIN IMMEDIATE")

    def fast_connect():
        connection = sqlite3.connect(database, timeout=0.01)
        connection.row_factory = sqlite3.Row
        return connection

    monkeypatch.setattr(queue, "_connect", fast_connect)
    try:
        with pytest.raises(QueueUnavailableError, match="queue database is busy"):
            queue.complete(item.delivery_id, item.lease_id, now=100)
    finally:
        blocker.rollback()
        blocker.close()


def test_sqlite_queue_deduplicates_deliveries_across_process_instances(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    first = SQLiteQueue(database)
    second = SQLiteQueue(database)

    assert first.enqueue("delivery-1", b'{"event":1}') is True
    assert second.enqueue("delivery-1", b'{"event":1}') is False


def test_sqlite_queue_creates_indexes_for_claim_and_lease_expiry_queries(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    SQLiteQueue(database)

    with sqlite3.connect(database) as connection:
        indexes = {row[1] for row in connection.execute("PRAGMA index_list(deliveries)").fetchall()}

    assert "idx_deliveries_claimable" in indexes
    assert "idx_deliveries_lease_expiry" in indexes


def test_queue_health_snapshot_reports_depth_and_oldest_wait(tmp_path, monkeypatch) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    enqueue_times = iter((90, 110))
    monkeypatch.setattr(queue_module.time, "time", lambda: next(enqueue_times))
    queue.enqueue("delivery-1", b'{"event":1}')
    queue.enqueue("delivery-2", b'{"event":2}')
    assert queue.claim_next(now=110) is not None

    snapshot = queue.health_snapshot(now=125)

    assert snapshot.database_ready is True
    assert snapshot.depth == 1
    assert snapshot.queued == 1
    assert snapshot.available == 1
    assert snapshot.running == 1
    assert snapshot.oldest_pending_age_seconds == 15


def test_claimed_delivery_is_not_visible_until_retried(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", b'{"event":1}')

    item = queue.claim_next(now=100)

    assert item is not None
    assert item.delivery_id == "delivery-1"
    assert item.payload == b'{"event":1}'
    assert item.attempts == 1
    assert item.lease_id
    assert queue.claim_next(now=100) is None

    queue.retry(
        "delivery-1",
        item.lease_id,
        available_at=120,
        error_code="model_timeout",
        now=100,
    )

    assert queue.claim_next(now=119) is None
    retried = queue.claim_next(now=120)
    assert retried is not None
    assert retried.attempts == 2


REVIEW_KEY = "7:3:" + "a" * 40


def test_large_review_history_does_not_refund_an_old_model_call_budget(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("old-review", b"event")
    old_item = queue.claim_next(now=100)
    assert old_item is not None
    assert (
        queue.reserve_review_model_call(
            old_item.delivery_id,
            old_item.lease_id,
            review_key=REVIEW_KEY,
            limit=1,
            now=100,
        )
        is True
    )
    queue.complete(old_item.delivery_id, old_item.lease_id, now=100)

    with sqlite3.connect(database) as connection:
        connection.executemany(
            """
            INSERT INTO review_budgets (review_key, model_calls, updated_at)
            VALUES (?, 1, ?)
            """,
            ((f"history:{index}", 1_000 + index) for index in range(10_000)),
        )

    queue.enqueue("current-review", b"event")
    current_item = queue.claim_next(now=20_000)
    assert current_item is not None
    assert (
        queue.reserve_review_model_call(
            current_item.delivery_id,
            current_item.lease_id,
            review_key="7:4:" + "b" * 40,
            limit=1,
            now=20_000,
        )
        is True
    )
    queue.complete(current_item.delivery_id, current_item.lease_id, now=20_000)

    queue.enqueue("old-review-retry", b"event")
    retry_item = queue.claim_next(now=30_000)
    assert retry_item is not None
    assert (
        queue.reserve_review_model_call(
            retry_item.delivery_id,
            retry_item.lease_id,
            review_key=REVIEW_KEY,
            limit=1,
            now=30_000,
        )
        is False
    )


def test_delivery_model_call_budget_is_durable_and_lease_fenced(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database, lease_seconds=30)
    queue.enqueue("delivery-1", b"event")
    first = queue.claim_next(now=100)
    assert first is not None

    assert (
        queue.get_review_model_calls(
            first.delivery_id,
            first.lease_id,
            review_key=REVIEW_KEY,
            now=100,
        )
        == 0
    )
    assert (
        queue.reserve_review_model_call(
            first.delivery_id,
            first.lease_id,
            review_key=REVIEW_KEY,
            limit=2,
            now=100,
        )
        is True
    )
    assert (
        queue.get_review_model_calls(
            first.delivery_id,
            first.lease_id,
            review_key=REVIEW_KEY,
            now=100,
        )
        == 1
    )
    assert (
        queue.reserve_review_model_call(
            first.delivery_id,
            "wrong-lease",
            review_key=REVIEW_KEY,
            limit=2,
            now=100,
        )
        is False
    )
    assert (
        queue.reserve_review_model_call(
            first.delivery_id,
            first.lease_id,
            review_key=REVIEW_KEY,
            limit=2,
            now=100,
        )
        is True
    )
    assert (
        queue.reserve_review_model_call(
            first.delivery_id,
            first.lease_id,
            review_key=REVIEW_KEY,
            limit=2,
            now=100,
        )
        is False
    )

    queue.retry(
        first.delivery_id,
        first.lease_id,
        available_at=120,
        error_code="transport",
        now=100,
    )
    recovered = queue.claim_next(now=120)
    assert recovered is not None
    assert (
        queue.get_review_model_calls(
            recovered.delivery_id,
            recovered.lease_id,
            review_key=REVIEW_KEY,
            now=120,
        )
        == 2
    )
    assert (
        queue.reserve_review_model_call(
            recovered.delivery_id,
            recovered.lease_id,
            review_key=REVIEW_KEY,
            limit=2,
            now=120,
        )
        is False
    )


def test_completed_delivery_remains_deduplicated(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", b'{"event":1}')
    item = queue.claim_next(now=100)
    assert item is not None
    queue.complete("delivery-1", item.lease_id, now=100)

    assert queue.claim_next(now=200) is None
    assert SQLiteQueue(database).enqueue("delivery-1", b'{"event":1}') is False
    with sqlite3.connect(database) as connection:
        payload = connection.execute(
            "SELECT payload FROM deliveries WHERE delivery_id = ?", ("delivery-1",)
        ).fetchone()[0]
    assert payload == b""


def test_failed_delivery_is_not_requeued_but_remains_deduplicated(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    queue.enqueue("delivery-1", b'{"event":1}')
    item = queue.claim_next(now=100)
    assert item is not None
    queue.fail("delivery-1", item.lease_id, error_code="invalid_event", now=100)

    assert queue.claim_next(now=200) is None
    assert SQLiteQueue(database).enqueue("delivery-1", b'{"event":1}') is False
    with sqlite3.connect(database) as connection:
        payload = connection.execute(
            "SELECT payload FROM deliveries WHERE delivery_id = ?", ("delivery-1",)
        ).fetchone()[0]
    assert payload == b""


def test_expired_worker_lease_is_recovered_after_a_process_crash(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database, lease_seconds=30)
    queue.enqueue("delivery-1", b'{"event":1}')
    first = queue.claim_next(now=100)
    assert first is not None

    assert SQLiteQueue(database, lease_seconds=30).claim_next(now=129) is None
    recovered = SQLiteQueue(database, lease_seconds=30).claim_next(now=130)

    assert recovered is not None
    assert recovered.delivery_id == "delivery-1"
    assert recovered.attempts == 2
    assert recovered.lease_id != first.lease_id

    with pytest.raises(RuntimeError, match="lease"):
        queue.complete(first.delivery_id, first.lease_id, now=130)

    queue.complete(recovered.delivery_id, recovered.lease_id, now=130)


def test_only_one_delivery_can_run_across_worker_instances(tmp_path) -> None:
    database = tmp_path / "reviewer.db"
    first_queue = SQLiteQueue(database)
    second_queue = SQLiteQueue(database)
    first_queue.enqueue("delivery-1", b'{"event":1}')
    first_queue.enqueue("delivery-2", b'{"event":2}')

    first = first_queue.claim_next(now=100)

    assert first is not None
    assert second_queue.claim_next(now=100) is None
    first_queue.complete(first.delivery_id, first.lease_id, now=100)
    second = second_queue.claim_next(now=101)
    assert second is not None
    assert second.delivery_id == "delivery-2"


def test_review_checkpoints_round_trip_and_are_scoped_to_plan(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    result = {
        "status": "succeeded",
        "summary": "safe batch",
        "findings": [],
    }

    queue.save_review_checkpoint("review:7:3", "a" * 40, "plan-a", 0, result)

    assert queue.load_review_checkpoints("review:7:3", "a" * 40, "plan-a") == {0: result}
    assert queue.load_review_checkpoints("review:7:3", "b" * 40, "plan-a") == {}
    assert queue.load_review_checkpoints("review:7:3", "a" * 40, "plan-b") == {}


def test_review_checkpoint_upsert_is_idempotent_for_a_batch(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.save_review_checkpoint(
        "review:7:3",
        "a" * 40,
        "plan-a",
        1,
        {"status": "failed", "error_code": "model_call_failed"},
    )
    replacement = {"status": "succeeded", "summary": "recovered", "findings": []}

    queue.save_review_checkpoint("review:7:3", "a" * 40, "plan-a", 1, replacement)

    assert queue.load_review_checkpoints("review:7:3", "a" * 40, "plan-a") == {1: replacement}


def test_review_checkpoint_can_be_fenced_to_the_active_delivery_lease(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db", lease_seconds=30)
    queue.enqueue("delivery-1", b"event")
    item = queue.claim_next(now=time())
    assert item is not None

    result = {"status": "succeeded", "summary": "safe", "findings": []}
    assert (
        queue.save_review_checkpoint(
            "review:7:3",
            "a" * 40,
            "plan-a",
            0,
            result,
            delivery_id=item.delivery_id,
            lease_id=item.lease_id,
        )
        is True
    )
    assert (
        queue.save_review_checkpoint(
            "review:7:3",
            "a" * 40,
            "plan-a",
            1,
            result,
            delivery_id=item.delivery_id,
            lease_id="wrong-lease",
        )
        is False
    )
    assert queue.load_review_checkpoints("review:7:3", "a" * 40, "plan-a") == {0: result}


def test_review_checkpoint_retention_removes_oldest_rows(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db", review_checkpoint_max_rows=2)
    for index in range(3):
        assert queue.save_review_checkpoint(
            f"review:{index}",
            "a" * 40,
            "plan-a",
            0,
            {"status": "succeeded", "summary": str(index), "findings": []},
        )

    assert queue.load_review_checkpoints("review:0", "a" * 40, "plan-a") == {}
    assert queue.load_review_checkpoints("review:1", "a" * 40, "plan-a")
    assert queue.load_review_checkpoints("review:2", "a" * 40, "plan-a")


def test_review_checkpoint_size_limit_counts_utf8_bytes(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")

    with pytest.raises(ValueError, match="too large"):
        queue.save_review_checkpoint(
            "review:7:3",
            "a" * 40,
            "plan-a",
            0,
            {"status": "succeeded", "summary": "中" * 400_000, "findings": []},
        )


def test_checkpoint_timestamp_is_taken_after_connection_acquisition(tmp_path, monkeypatch) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    current_time = 100.0
    monkeypatch.setattr(queue_module.time, "time", lambda: current_time)
    real_connect = queue._connect

    def delayed_connect():
        nonlocal current_time
        connection = real_connect()
        # Keep the lease alive while still proving that the timestamp is
        # sampled after connection acquisition.
        current_time = 120.0
        return connection

    monkeypatch.setattr(queue, "_connect", delayed_connect)
    queue.save_review_checkpoint(
        "review:7:3",
        "a" * 40,
        "plan-a",
        0,
        {"status": "succeeded", "summary": "safe", "findings": []},
    )

    with sqlite3.connect(tmp_path / "reviewer.db") as connection:
        updated_at = connection.execute(
            "SELECT updated_at FROM review_checkpoints WHERE review_key = ?",
            ("review:7:3",),
        ).fetchone()[0]
    assert updated_at == 120.0


def test_renew_timestamp_is_taken_after_connection_acquisition(tmp_path, monkeypatch) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db", lease_seconds=30)
    queue.enqueue("delivery-1", b"event")
    item = queue.claim_next(now=100)
    assert item is not None

    current_time = 100.0
    monkeypatch.setattr(queue_module.time, "time", lambda: current_time)
    real_connect = queue._connect

    def delayed_connect():
        nonlocal current_time
        connection = real_connect()
        # Keep the lease alive while still proving that the timestamp is
        # sampled after connection acquisition.
        current_time = 120.0
        return connection

    monkeypatch.setattr(queue, "_connect", delayed_connect)
    assert queue.renew(item.delivery_id, item.lease_id) is True

    with sqlite3.connect(tmp_path / "reviewer.db") as connection:
        locked_at = connection.execute(
            "SELECT locked_at FROM deliveries WHERE delivery_id = ?",
            (item.delivery_id,),
        ).fetchone()[0]
    assert locked_at == 120.0


def test_active_lease_can_be_renewed_only_by_its_owner(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db", lease_seconds=30)
    queue.enqueue("delivery-1", b'{"event":1}')
    item = queue.claim_next(now=100)
    assert item is not None

    assert queue.renew(item.delivery_id, item.lease_id, now=120) is True
    assert queue.renew(item.delivery_id, "wrong-lease", now=121) is False
    assert SQLiteQueue(tmp_path / "reviewer.db", lease_seconds=30).claim_next(now=149) is None


def test_expired_lease_cannot_be_renewed_or_completed_before_reclaim(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db", lease_seconds=30)
    queue.enqueue("delivery-1", b'{"event":1}')
    item = queue.claim_next(now=100)
    assert item is not None

    assert queue.renew(item.delivery_id, item.lease_id, now=131) is False
    with pytest.raises(RuntimeError, match="lease"):
        queue.complete(item.delivery_id, item.lease_id, now=131)


@pytest.mark.parametrize("terminal_status", ["succeeded", "failed"])
def test_reconciliation_delivery_can_restart_only_after_reaching_a_terminal_state(
    tmp_path,
    terminal_status: str,
) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    delivery_id = "reconcile:7:3:" + "a" * 40
    assert queue.enqueue_reconciliation(delivery_id, b'{"version":1}') is True
    assert queue.enqueue_reconciliation(delivery_id, b'{"version":2}') is False
    item = queue.claim_next(now=100)
    assert item is not None
    assert queue.enqueue_reconciliation(delivery_id, b'{"version":2}') is False
    if terminal_status == "succeeded":
        queue.complete(delivery_id, item.lease_id, now=100)
    else:
        queue.fail(delivery_id, item.lease_id, error_code="transport", now=100)

    assert queue.enqueue_reconciliation(delivery_id, b'{"version":2}') is True
    restarted = queue.claim_next(now=200)

    assert restarted is not None
    assert restarted.payload == b'{"version":2}'
    assert restarted.attempts == 1


def test_reconciliation_restart_does_not_refund_the_model_call_budget(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", b"event")
    item = queue.claim_next(now=100)
    assert item is not None
    for _ in range(2):
        assert (
            queue.reserve_review_model_call(
                item.delivery_id,
                item.lease_id,
                review_key=REVIEW_KEY,
                limit=2,
                now=100,
            )
            is True
        )
    queue.fail(item.delivery_id, item.lease_id, error_code="attempts_exhausted", now=100)

    # Reviving a terminal delivery must not buy a second budget: the spend
    # already happened at the provider.
    for cycle in range(3):
        assert queue.enqueue_reconciliation("delivery-1", b"event") is True
        revived = queue.claim_next(now=200 + cycle)
        assert revived is not None
        assert (
            queue.get_review_model_calls(
                revived.delivery_id,
                revived.lease_id,
                review_key=REVIEW_KEY,
                now=200 + cycle,
            )
            == 2
        )
        assert (
            queue.reserve_review_model_call(
                revived.delivery_id,
                revived.lease_id,
                review_key=REVIEW_KEY,
                limit=2,
                now=200 + cycle,
            )
            is False
        )
        queue.fail(
            revived.delivery_id,
            revived.lease_id,
            error_code="attempts_exhausted",
            now=200 + cycle,
        )


def test_model_call_budget_is_shared_across_deliveries_for_one_review(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("webhook-delivery", b"event")
    webhook_item = queue.claim_next(now=100)
    assert webhook_item is not None
    assert (
        queue.reserve_review_model_call(
            webhook_item.delivery_id,
            webhook_item.lease_id,
            review_key=REVIEW_KEY,
            limit=2,
            now=100,
        )
        is True
    )
    queue.fail(
        webhook_item.delivery_id,
        webhook_item.lease_id,
        error_code="attempts_exhausted",
        now=100,
    )

    # A reconciliation delivery has its own delivery_id but reviews the same
    # merge request head, so it must observe the spend already made.
    assert queue.enqueue_reconciliation("reconcile:" + REVIEW_KEY, b"event") is True
    reconcile_item = queue.claim_next(now=200)
    assert reconcile_item is not None
    assert reconcile_item.delivery_id == "reconcile:" + REVIEW_KEY
    assert (
        queue.get_review_model_calls(
            reconcile_item.delivery_id,
            reconcile_item.lease_id,
            review_key=REVIEW_KEY,
            now=200,
        )
        == 1
    )
    assert (
        queue.reserve_review_model_call(
            reconcile_item.delivery_id,
            reconcile_item.lease_id,
            review_key=REVIEW_KEY,
            limit=2,
            now=200,
        )
        is True
    )
    assert (
        queue.reserve_review_model_call(
            reconcile_item.delivery_id,
            reconcile_item.lease_id,
            review_key=REVIEW_KEY,
            limit=2,
            now=200,
        )
        is False
    )


def test_a_new_head_sha_receives_its_own_model_call_budget(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    queue.enqueue("delivery-1", b"event")
    first = queue.claim_next(now=100)
    assert first is not None
    assert (
        queue.reserve_review_model_call(
            first.delivery_id,
            first.lease_id,
            review_key=REVIEW_KEY,
            limit=1,
            now=100,
        )
        is True
    )
    queue.complete(first.delivery_id, first.lease_id, now=100)

    queue.enqueue("delivery-2", b"event")
    second = queue.claim_next(now=200)
    assert second is not None
    assert (
        queue.reserve_review_model_call(
            second.delivery_id,
            second.lease_id,
            review_key="7:3:" + "b" * 40,
            limit=1,
            now=200,
        )
        is True
    )


def test_a_far_future_lease_is_not_stolen_across_large_clock_disagreement(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db", lease_seconds=30)
    queue.enqueue("skewed", b"event")
    queue.enqueue("unrelated", b"event")
    skewed = queue.claim_next(now=2_000_000_000)
    assert skewed is not None
    assert skewed.delivery_id == "skewed"

    # Wall-clock skew alone cannot prove that the owner died.  Reclaiming here
    # would allow two workers with different clocks to process the same event.
    assert queue.claim_next(now=100) is None
    assert queue.renew("skewed", skewed.lease_id, now=2_000_000_001) is True


def test_a_small_clock_disagreement_does_not_steal_an_active_lease(tmp_path) -> None:
    queue = SQLiteQueue(tmp_path / "reviewer.db", lease_seconds=300)
    queue.enqueue("delivery-1", b"event")
    item = queue.claim_next(now=1_000)
    assert item is not None

    assert queue.claim_next(now=995) is None
    assert queue.renew(item.delivery_id, item.lease_id, now=995) is True
