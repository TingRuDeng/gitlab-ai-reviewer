import json
import os
import sqlite3
import time

from ai_reviewer.health import (
    WorkerConsumptionStatus,
    heartbeat_is_fresh,
    main,
    worker_consumption_health,
    write_worker_consumption_status,
)
from ai_reviewer.queue import SQLiteQueue


def test_missing_worker_heartbeat_is_unhealthy(tmp_path) -> None:
    assert heartbeat_is_fresh(tmp_path / "worker.heartbeat", max_age_seconds=60) is False


def test_worker_heartbeat_must_be_recent(tmp_path) -> None:
    heartbeat = tmp_path / "worker.heartbeat"
    heartbeat.touch()

    assert heartbeat_is_fresh(heartbeat, max_age_seconds=60) is True

    old = time.time() - 61
    os.utime(heartbeat, (old, old))
    assert heartbeat_is_fresh(heartbeat, max_age_seconds=60) is False


def test_future_worker_heartbeat_is_not_accepted(tmp_path) -> None:
    heartbeat = tmp_path / "worker.heartbeat"
    heartbeat.touch()
    future = time.time() + 61
    os.utime(heartbeat, (future, future))

    assert heartbeat_is_fresh(heartbeat, max_age_seconds=60) is False


def test_worker_heartbeat_requires_a_regular_file_and_finite_age(tmp_path) -> None:
    assert heartbeat_is_fresh(tmp_path, max_age_seconds=60) is False
    heartbeat = tmp_path / "worker.heartbeat"
    heartbeat.touch()
    assert heartbeat_is_fresh(heartbeat, max_age_seconds=float("inf")) is False
    assert heartbeat_is_fresh(heartbeat, max_age_seconds=float("nan")) is False


def test_worker_healthcheck_requires_a_fresh_heartbeat(tmp_path, monkeypatch) -> None:
    database = tmp_path / "reviewer.db"
    SQLiteQueue(database)
    heartbeat = tmp_path / "worker.heartbeat"
    monkeypatch.setenv("AI_REVIEW_DATABASE_PATH", str(database))
    monkeypatch.setenv("AI_REVIEW_PROCESS_ROLE", "worker")
    monkeypatch.setenv("AI_REVIEW_WORKER_HEARTBEAT_PATH", str(heartbeat))
    monkeypatch.setenv("AI_REVIEW_WORKER_HEARTBEAT_MAX_AGE_SECONDS", "60")

    assert main() == 1
    heartbeat.touch()
    assert main() == 0


def test_worker_healthcheck_rejects_sustained_queue_unavailability(tmp_path, monkeypatch) -> None:
    database = tmp_path / "reviewer.db"
    SQLiteQueue(database)
    heartbeat = tmp_path / "worker.heartbeat"
    heartbeat.touch()
    status_path = tmp_path / "worker-consumption.json"
    now = time.time()
    status_path.write_text(
        json.dumps(
            {
                "version": 1,
                "updated_at": now,
                "status": "queue_unavailable",
                "consecutive_queue_unavailable": 4,
                "queue_unavailable_since": now - 61,
                "last_queue_success_at": now - 62,
                "last_claimed_at": None,
                "last_completed_at": None,
            }
        )
    )
    monkeypatch.setenv("AI_REVIEW_DATABASE_PATH", str(database))
    monkeypatch.setenv("AI_REVIEW_PROCESS_ROLE", "worker")
    monkeypatch.setenv("AI_REVIEW_WORKER_HEARTBEAT_PATH", str(heartbeat))
    monkeypatch.setenv("AI_REVIEW_WORKER_HEARTBEAT_MAX_AGE_SECONDS", "60")
    monkeypatch.setenv("AI_REVIEW_WORKER_CONSUMPTION_STATUS_PATH", str(status_path))
    monkeypatch.setenv("AI_REVIEW_WORKER_CONSUMPTION_MAX_AGE_SECONDS", "180")
    monkeypatch.setenv("AI_REVIEW_WORKER_QUEUE_UNAVAILABLE_GRACE_SECONDS", "60")

    assert main() == 1


def test_transient_queue_unavailability_stays_within_the_health_grace_period(tmp_path) -> None:
    status_path = tmp_path / "worker-consumption.json"
    write_worker_consumption_status(
        status_path,
        WorkerConsumptionStatus(
            updated_at=100,
            status="queue_unavailable",
            consecutive_queue_unavailable=2,
            queue_unavailable_since=50,
            last_queue_success_at=49,
            last_claimed_at=None,
            last_completed_at=None,
        ),
    )

    health = worker_consumption_health(
        status_path,
        max_age_seconds=180,
        queue_unavailable_grace_seconds=60,
        now=100,
    )

    assert health.healthy is True
    assert health.reason is None
    assert health.status is not None
    assert health.status.status == "queue_unavailable"


def test_stale_worker_consumption_status_is_unhealthy(tmp_path) -> None:
    status_path = tmp_path / "worker-consumption.json"
    write_worker_consumption_status(
        status_path,
        WorkerConsumptionStatus(
            updated_at=100,
            status="idle",
            consecutive_queue_unavailable=0,
            queue_unavailable_since=None,
            last_queue_success_at=100,
            last_claimed_at=None,
            last_completed_at=None,
        ),
    )

    health = worker_consumption_health(
        status_path,
        max_age_seconds=180,
        queue_unavailable_grace_seconds=60,
        now=281,
    )

    assert health.healthy is False
    assert health.reason == "worker_status_stale"


def test_starting_worker_consumption_status_is_unhealthy(tmp_path) -> None:
    status_path = tmp_path / "worker-consumption.json"
    write_worker_consumption_status(
        status_path,
        WorkerConsumptionStatus(
            updated_at=100,
            status="starting",
            consecutive_queue_unavailable=0,
            queue_unavailable_since=None,
            last_queue_success_at=None,
            last_claimed_at=None,
            last_completed_at=None,
        ),
    )

    health = worker_consumption_health(
        status_path,
        max_age_seconds=180,
        queue_unavailable_grace_seconds=60,
        now=100,
    )

    assert health.healthy is False
    assert health.reason == "worker_starting"


def test_unknown_worker_consumption_status_is_unhealthy(tmp_path) -> None:
    status_path = tmp_path / "worker-consumption.json"
    write_worker_consumption_status(
        status_path,
        WorkerConsumptionStatus(
            updated_at=100,
            status="corrupt",
            consecutive_queue_unavailable=0,
            queue_unavailable_since=None,
            last_queue_success_at=100,
            last_claimed_at=None,
            last_completed_at=None,
        ),
    )

    health = worker_consumption_health(
        status_path,
        max_age_seconds=180,
        queue_unavailable_grace_seconds=60,
        now=100,
    )

    assert health.healthy is False
    assert health.reason == "worker_status_invalid"


def test_non_string_worker_consumption_status_is_unhealthy(tmp_path) -> None:
    status_path = tmp_path / "worker-consumption.json"
    status_path.write_text(
        json.dumps(
            {
                "version": 1,
                "updated_at": 100,
                "status": ["idle"],
                "consecutive_queue_unavailable": 0,
                "queue_unavailable_since": None,
                "last_queue_success_at": 100,
                "last_claimed_at": None,
                "last_completed_at": None,
            }
        )
    )

    health = worker_consumption_health(
        status_path,
        max_age_seconds=180,
        queue_unavailable_grace_seconds=60,
        now=100,
    )

    assert health.healthy is False
    assert health.reason == "worker_status_invalid"


def test_inconsistent_worker_consumption_status_is_unhealthy(tmp_path) -> None:
    status_path = tmp_path / "worker-consumption.json"
    write_worker_consumption_status(
        status_path,
        WorkerConsumptionStatus(
            updated_at=100,
            status="idle",
            consecutive_queue_unavailable=1,
            queue_unavailable_since=90,
            last_queue_success_at=100,
            last_claimed_at=None,
            last_completed_at=None,
        ),
    )

    health = worker_consumption_health(
        status_path,
        max_age_seconds=180,
        queue_unavailable_grace_seconds=60,
        now=100,
    )

    assert health.healthy is False
    assert health.reason == "worker_status_invalid"


def test_oversized_worker_consumption_timestamp_is_unhealthy(tmp_path) -> None:
    status_path = tmp_path / "worker-consumption.json"
    status_path.write_text(
        json.dumps(
            {
                "version": 1,
                "updated_at": 10**1000,
                "status": "idle",
                "consecutive_queue_unavailable": 0,
                "queue_unavailable_since": None,
                "last_queue_success_at": None,
                "last_claimed_at": None,
                "last_completed_at": None,
            }
        )
    )

    health = worker_consumption_health(
        status_path,
        max_age_seconds=180,
        queue_unavailable_grace_seconds=60,
        now=100,
    )

    assert health.healthy is False
    assert health.reason == "worker_status_invalid"


def test_worker_healthcheck_rejects_an_empty_heartbeat_path(tmp_path, monkeypatch) -> None:
    database = tmp_path / "reviewer.db"
    SQLiteQueue(database)
    monkeypatch.setenv("AI_REVIEW_DATABASE_PATH", str(database))
    monkeypatch.setenv("AI_REVIEW_PROCESS_ROLE", "worker")
    monkeypatch.setenv("AI_REVIEW_WORKER_HEARTBEAT_PATH", "")

    assert main() == 1


def test_webhook_healthcheck_only_requires_database(tmp_path, monkeypatch) -> None:
    database = tmp_path / "reviewer.db"
    SQLiteQueue(database)
    monkeypatch.setenv("AI_REVIEW_DATABASE_PATH", str(database))
    monkeypatch.setenv("AI_REVIEW_PROCESS_ROLE", "webhook")

    assert main() == 0


def test_webhook_healthcheck_does_not_wait_for_a_writer(tmp_path, monkeypatch) -> None:
    database = tmp_path / "reviewer.db"
    SQLiteQueue(database)
    monkeypatch.setenv("AI_REVIEW_DATABASE_PATH", str(database))
    monkeypatch.setenv("AI_REVIEW_PROCESS_ROLE", "webhook")

    connection = sqlite3.connect(database, timeout=0.1)
    try:
        connection.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        assert main() == 0
        assert time.monotonic() - started < 1
    finally:
        connection.rollback()
        connection.close()


def test_unknown_process_role_is_unhealthy(tmp_path, monkeypatch) -> None:
    database = tmp_path / "reviewer.db"
    SQLiteQueue(database)
    monkeypatch.setenv("AI_REVIEW_DATABASE_PATH", str(database))
    monkeypatch.setenv("AI_REVIEW_PROCESS_ROLE", "unknown")

    assert main() == 1


def test_missing_process_role_is_unhealthy(tmp_path, monkeypatch) -> None:
    database = tmp_path / "reviewer.db"
    SQLiteQueue(database)
    monkeypatch.setenv("AI_REVIEW_DATABASE_PATH", str(database))
    monkeypatch.delenv("AI_REVIEW_PROCESS_ROLE", raising=False)

    assert main() == 1
