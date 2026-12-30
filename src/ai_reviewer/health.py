import json
import math
import os
import sqlite3
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ai_reviewer.queue import QueueHealthSnapshot

DEFAULT_HEARTBEAT_MAX_AGE_SECONDS = 180.0
DEFAULT_CONSUMPTION_MAX_AGE_SECONDS = 180.0
DEFAULT_QUEUE_UNAVAILABLE_GRACE_SECONDS = 60.0
_WORKER_CONSUMPTION_STATUSES = frozenset(
    {
        "starting",
        "processing",
        "idle",
        "reconciled",
        "processed",
        "ignored",
        "queue_unavailable",
        "lease_lost",
        "reconciliation_failed",
        "retrying",
        "failed",
        "error_report_failed",
    }
)


class HeartbeatError(RuntimeError):
    pass


class WorkerConsumptionStatusUnavailable(ValueError):
    pass


class WorkerConsumptionStatusInvalid(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class WorkerConsumptionStatus:
    updated_at: float
    status: str
    consecutive_queue_unavailable: int
    queue_unavailable_since: float | None
    last_queue_success_at: float | None
    last_claimed_at: float | None
    last_completed_at: float | None


@dataclass(frozen=True, slots=True)
class WorkerConsumptionHealth:
    healthy: bool
    reason: str | None
    status: WorkerConsumptionStatus | None


@dataclass(frozen=True, slots=True)
class WorkerHealthPolicy:
    consumption_status_path: Path
    consumption_max_age_seconds: float
    queue_unavailable_grace_seconds: float


@dataclass(frozen=True, slots=True)
class ServiceHealth:
    healthy: bool
    payload: dict[str, object]


class QueueHealthPort(Protocol):
    def health_snapshot(self, *, now: float | None = None) -> QueueHealthSnapshot: ...


def _timestamp(value: object, *, optional: bool = False) -> float | None:
    if optional and value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise WorkerConsumptionStatusInvalid("worker consumption timestamp is invalid")
    try:
        timestamp = float(value)
    except (OverflowError, ValueError) as error:
        raise WorkerConsumptionStatusInvalid("worker consumption timestamp is invalid") from error
    if not math.isfinite(timestamp) or timestamp < 0:
        raise WorkerConsumptionStatusInvalid("worker consumption timestamp is invalid")
    return timestamp


def read_worker_consumption_status(path: Path) -> WorkerConsumptionStatus:
    try:
        contents = path.read_text(encoding="utf-8")
    except OSError as error:
        raise WorkerConsumptionStatusUnavailable(
            "worker consumption status is unavailable"
        ) from error
    except UnicodeDecodeError as error:
        raise WorkerConsumptionStatusInvalid("worker consumption status is invalid") from error
    try:
        payload = json.loads(contents)
    except (ValueError, RecursionError) as error:
        raise WorkerConsumptionStatusInvalid("worker consumption status is invalid") from error
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise WorkerConsumptionStatusInvalid("worker consumption status is invalid")
    status = payload.get("status")
    consecutive = payload.get("consecutive_queue_unavailable")
    if not isinstance(status, str) or status not in _WORKER_CONSUMPTION_STATUSES:
        raise WorkerConsumptionStatusInvalid("worker consumption status is invalid")
    if not isinstance(consecutive, int) or isinstance(consecutive, bool) or consecutive < 0:
        raise WorkerConsumptionStatusInvalid("worker consumption status is invalid")
    updated_at = _timestamp(payload.get("updated_at"))
    queue_unavailable_since = _timestamp(payload.get("queue_unavailable_since"), optional=True)
    last_queue_success_at = _timestamp(payload.get("last_queue_success_at"), optional=True)
    last_claimed_at = _timestamp(payload.get("last_claimed_at"), optional=True)
    last_completed_at = _timestamp(payload.get("last_completed_at"), optional=True)
    if updated_at is None or any(
        timestamp is not None and timestamp > updated_at
        for timestamp in (
            queue_unavailable_since,
            last_queue_success_at,
            last_claimed_at,
            last_completed_at,
        )
    ):
        raise WorkerConsumptionStatusInvalid("worker consumption status is invalid")
    if status == "queue_unavailable":
        if consecutive < 1 or queue_unavailable_since is None:
            raise WorkerConsumptionStatusInvalid("worker consumption status is invalid")
    elif consecutive != 0 or queue_unavailable_since is not None:
        raise WorkerConsumptionStatusInvalid("worker consumption status is invalid")
    return WorkerConsumptionStatus(
        updated_at=updated_at,
        status=status,
        consecutive_queue_unavailable=consecutive,
        queue_unavailable_since=queue_unavailable_since,
        last_queue_success_at=last_queue_success_at,
        last_claimed_at=last_claimed_at,
        last_completed_at=last_completed_at,
    )


def write_worker_consumption_status(path: Path, status: WorkerConsumptionStatus) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            os.fchmod(temporary.fileno(), 0o600)
            json.dump(
                {
                    "version": 1,
                    "updated_at": status.updated_at,
                    "status": status.status,
                    "consecutive_queue_unavailable": status.consecutive_queue_unavailable,
                    "queue_unavailable_since": status.queue_unavailable_since,
                    "last_queue_success_at": status.last_queue_success_at,
                    "last_claimed_at": status.last_claimed_at,
                    "last_completed_at": status.last_completed_at,
                },
                temporary,
                separators=(",", ":"),
            )
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    except OSError as error:
        if temporary_path is not None:
            with suppress(OSError):
                temporary_path.unlink(missing_ok=True)
        raise HeartbeatError(f"worker consumption status is unavailable: {path}") from error


def worker_consumption_health(
    path: Path,
    *,
    max_age_seconds: float,
    queue_unavailable_grace_seconds: float,
    now: float | None = None,
) -> WorkerConsumptionHealth:
    if (
        not math.isfinite(max_age_seconds)
        or max_age_seconds <= 0
        or not math.isfinite(queue_unavailable_grace_seconds)
        or queue_unavailable_grace_seconds <= 0
    ):
        return WorkerConsumptionHealth(False, "worker_status_config_invalid", None)
    try:
        status = read_worker_consumption_status(path)
    except WorkerConsumptionStatusUnavailable:
        return WorkerConsumptionHealth(False, "worker_status_unavailable", None)
    except WorkerConsumptionStatusInvalid:
        return WorkerConsumptionHealth(False, "worker_status_invalid", None)
    check_time = time.time() if now is None else now
    age = check_time - status.updated_at
    if not 0 <= age <= max_age_seconds:
        return WorkerConsumptionHealth(False, "worker_status_stale", status)
    if status.status == "starting":
        return WorkerConsumptionHealth(False, "worker_starting", status)
    if status.status == "queue_unavailable":
        unavailable_since = status.queue_unavailable_since
        if unavailable_since is None or not 0 <= check_time - unavailable_since:
            return WorkerConsumptionHealth(False, "worker_status_invalid", status)
        if check_time - unavailable_since >= queue_unavailable_grace_seconds:
            return WorkerConsumptionHealth(False, "queue_unavailable", status)
    return WorkerConsumptionHealth(True, None, status)


def service_health(
    queue: QueueHealthPort,
    policy: WorkerHealthPolicy,
    *,
    now: float | None = None,
) -> ServiceHealth:
    check_time = time.time() if now is None else now
    queue_status = queue.health_snapshot(now=check_time)
    worker_health = worker_consumption_health(
        policy.consumption_status_path,
        max_age_seconds=policy.consumption_max_age_seconds,
        queue_unavailable_grace_seconds=policy.queue_unavailable_grace_seconds,
        now=check_time,
    )
    worker_status = worker_health.status
    worker_payload: dict[str, object]
    if worker_status is None:
        worker_payload = {
            "status": "unknown",
            "updated_at": None,
            "consecutive_queue_unavailable": 0,
            "queue_unavailable_since": None,
            "last_queue_success_at": None,
            "last_claimed_at": None,
            "last_completed_at": None,
        }
    else:
        worker_payload = {
            "status": worker_status.status,
            "updated_at": worker_status.updated_at,
            "consecutive_queue_unavailable": worker_status.consecutive_queue_unavailable,
            "queue_unavailable_since": worker_status.queue_unavailable_since,
            "last_queue_success_at": worker_status.last_queue_success_at,
            "last_claimed_at": worker_status.last_claimed_at,
            "last_completed_at": worker_status.last_completed_at,
        }
    queue_payload = {
        "depth": queue_status.depth,
        "queued": queue_status.queued,
        "available": queue_status.available,
        "running": queue_status.running,
        "oldest_pending_age_seconds": queue_status.oldest_pending_age_seconds,
    }
    reason = None
    if not queue_status.database_ready:
        reason = "database_unavailable"
    elif not worker_health.healthy:
        reason = worker_health.reason
    payload: dict[str, object] = {
        "status": "ok" if reason is None else "error",
        "worker": worker_payload,
        "queue": queue_payload,
    }
    if reason is not None:
        payload["reason"] = reason
    return ServiceHealth(reason is None, payload)


def heartbeat_is_fresh(
    path: Path,
    *,
    max_age_seconds: float,
    now: float | None = None,
) -> bool:
    if not math.isfinite(max_age_seconds) or max_age_seconds <= 0:
        return False
    try:
        if not path.is_file():
            return False
        modified_at = path.stat().st_mtime
    except OSError:
        return False
    age = (time.time() if now is None else now) - modified_at
    return 0 <= age <= max_age_seconds


def touch_heartbeat(path: Path) -> None:
    try:
        path.touch(exist_ok=True)
    except OSError as error:
        raise HeartbeatError(f"worker heartbeat is unavailable: {path}") from error


def database_is_ready(path: Path) -> bool:
    try:
        with sqlite3.connect(path, timeout=5) as connection:
            # Readiness is a read-only probe.  Taking a write lock here makes
            # health checks contend with webhook enqueue/worker claim writes
            # and can report a healthy database as unavailable under load.
            connection.execute("SELECT 1 FROM deliveries LIMIT 1").fetchone()
        return True
    except sqlite3.Error:
        return False


def main() -> int:
    database_path = Path(
        os.environ.get("AI_REVIEW_DATABASE_PATH", "/var/lib/gitlab-ai-reviewer/reviewer.db")
    )
    if not database_is_ready(database_path):
        return 1

    # A missing role must not silently make a worker look like a healthy
    # webhook.  Compose and standalone env files set this explicitly.
    role = os.environ.get("AI_REVIEW_PROCESS_ROLE", "").strip()
    if role == "webhook":
        return 0
    if role != "worker":
        return 1

    heartbeat_path = Path(
        os.environ.get(
            "AI_REVIEW_WORKER_HEARTBEAT_PATH",
            str(database_path.with_name("worker.heartbeat")),
        )
    )
    try:
        max_age_seconds = float(
            os.environ.get(
                "AI_REVIEW_WORKER_HEARTBEAT_MAX_AGE_SECONDS",
                str(DEFAULT_HEARTBEAT_MAX_AGE_SECONDS),
            )
        )
    except ValueError:
        return 1
    if not heartbeat_is_fresh(heartbeat_path, max_age_seconds=max_age_seconds):
        return 1

    consumption_status_path = os.environ.get("AI_REVIEW_WORKER_CONSUMPTION_STATUS_PATH", "").strip()
    if not consumption_status_path:
        return 0
    try:
        consumption_max_age_seconds = float(
            os.environ.get(
                "AI_REVIEW_WORKER_CONSUMPTION_MAX_AGE_SECONDS",
                str(DEFAULT_CONSUMPTION_MAX_AGE_SECONDS),
            )
        )
        queue_unavailable_grace_seconds = float(
            os.environ.get(
                "AI_REVIEW_WORKER_QUEUE_UNAVAILABLE_GRACE_SECONDS",
                str(DEFAULT_QUEUE_UNAVAILABLE_GRACE_SECONDS),
            )
        )
    except ValueError:
        return 1
    health = worker_consumption_health(
        Path(consumption_status_path),
        max_age_seconds=consumption_max_age_seconds,
        queue_unavailable_grace_seconds=queue_unavailable_grace_seconds,
    )
    return 0 if health.healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
