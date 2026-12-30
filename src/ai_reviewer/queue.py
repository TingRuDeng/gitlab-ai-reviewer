import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from ai_reviewer.events import MergeRequestPayload


@dataclass(frozen=True, slots=True)
class QueueItem:
    delivery_id: str
    payload: bytes
    attempts: int
    lease_id: str


@dataclass(frozen=True)
class QueuedDelivery:
    delivery_id: str
    payload: bytes
    created_at: float


@dataclass(frozen=True, slots=True)
class QueueHealthSnapshot:
    database_ready: bool
    depth: int
    queued: int
    available: int
    running: int
    oldest_pending_age_seconds: float | None


class QueueUnavailableError(RuntimeError):
    """A transient SQLite lock prevented a queue operation from completing."""


class SQLiteQueue:
    def __init__(
        self,
        database: str | Path,
        *,
        lease_seconds: int = 300,
        review_checkpoint_max_rows: int = 10_000,
    ) -> None:
        if not 1 <= review_checkpoint_max_rows <= 1_000_000:
            raise ValueError("review checkpoint row limit is out of range")
        self._database = str(database)
        self._lease_seconds = lease_seconds
        self._review_checkpoint_max_rows = review_checkpoint_max_rows
        self._initialize()

    @staticmethod
    def _validated_review_key(review_key: str) -> str:
        # The budget is billed per merge request head, not per delivery, so an
        # invalid identity must fail loudly rather than silently open a second
        # budget for work that has already been paid for.
        if not isinstance(review_key, str) or not review_key or len(review_key) > 500:
            raise ValueError("review budget key is invalid")
        return review_key

    @classmethod
    def _review_key_from_payload(cls, payload: bytes) -> str | None:
        try:
            event = json.loads(payload)
        except (TypeError, UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            return None
        if not isinstance(event, dict):
            return None
        project = event.get("project")
        attributes = event.get("object_attributes")
        if not isinstance(project, dict) or not isinstance(attributes, dict):
            return None
        last_commit = attributes.get("last_commit")
        if not isinstance(last_commit, dict):
            return None
        project_id = project.get("id")
        mr_iid = attributes.get("iid")
        head_sha = last_commit.get("id")
        if (
            not isinstance(project_id, int)
            or isinstance(project_id, bool)
            or project_id <= 0
            or not isinstance(mr_iid, int)
            or isinstance(mr_iid, bool)
            or mr_iid <= 0
            or not isinstance(head_sha, str)
            or not head_sha
        ):
            return None
        try:
            return cls._validated_review_key(f"{project_id}:{mr_iid}:{head_sha}")
        except ValueError:
            return None

    def _has_active_review(self, connection: sqlite3.Connection, payload: bytes) -> bool:
        review_key = self._review_key_from_payload(payload)
        if review_key is None:
            return False
        # 必须在写事务内检查：webhook 与补偿扫描来自不同进程，
        # 仅按 delivery ID 去重会让同一 SHA 绕过已有任务的退避等待。
        rows = connection.execute(
            "SELECT payload FROM deliveries WHERE status IN ('queued', 'running')"
        )
        return any(self._review_key_from_payload(row[0]) == review_key for row in rows)

    def enqueue(self, delivery_id: str, payload: bytes) -> bool:
        now = time.time()
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                if self._has_active_review(connection, payload):
                    return False
                connection.execute(
                    """
                    INSERT INTO deliveries (
                        delivery_id, payload, status, attempts, available_at, created_at, updated_at
                    ) VALUES (?, ?, 'queued', 0, ?, ?, ?)
                    """,
                    (delivery_id, payload, 0, now, now),
                )
        except sqlite3.IntegrityError:
            return False
        except sqlite3.OperationalError as error:
            self._raise_if_locked(error)
            raise
        return True

    def list_queued(self, *, after: tuple[float, str] | None = None) -> list[QueuedDelivery]:
        """只读 keyset 分页，不领取任务或修改调用账本。"""
        try:
            with self._connect() as connection:
                connection.execute("PRAGMA query_only=ON")
                if after is None:
                    rows = connection.execute(
                        "SELECT delivery_id,payload,created_at FROM deliveries "
                        "WHERE status='queued' ORDER BY created_at,delivery_id LIMIT 100"
                    ).fetchall()
                else:
                    rows = connection.execute(
                        "SELECT delivery_id,payload,created_at FROM deliveries "
                        "WHERE status='queued' AND (created_at,delivery_id) > (?,?) "
                        "ORDER BY created_at,delivery_id LIMIT 100",
                        after,
                    ).fetchall()
            return [QueuedDelivery(**dict(row)) for row in rows]
        except sqlite3.OperationalError as error:
            self._raise_if_locked(error)
            raise

    def is_queued(self, delivery: QueuedDelivery) -> bool:
        try:
            with self._connect() as connection:
                connection.execute("PRAGMA query_only=ON")
                return (
                    connection.execute(
                        "SELECT 1 FROM deliveries WHERE delivery_id=? AND status='queued' "
                        "AND created_at=? AND payload=?",
                        (delivery.delivery_id, delivery.created_at, delivery.payload),
                    ).fetchone()
                    is not None
                )
        except sqlite3.OperationalError as error:
            self._raise_if_locked(error)
            raise

    def enqueue_reconciliation(self, delivery_id: str, payload: bytes) -> bool:
        now = time.time()
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                if self._has_active_review(connection, payload):
                    return False
                cursor = connection.execute(
                    """
                    INSERT INTO deliveries (
                        delivery_id, payload, status, attempts, available_at, created_at, updated_at
                    ) VALUES (?, ?, 'queued', 0, 0, ?, ?)
                    ON CONFLICT(delivery_id) DO UPDATE SET
                        payload = excluded.payload,
                        status = 'queued',
                        attempts = 0,
                        available_at = 0,
                        locked_at = NULL,
                        lease_id = NULL,
                        error_code = NULL,
                        created_at = excluded.created_at,
                        updated_at = excluded.updated_at
                    WHERE deliveries.status IN ('succeeded', 'failed')
                    """,
                    (delivery_id, payload, now, now),
                )
        except sqlite3.OperationalError as error:
            self._raise_if_locked(error)
            raise
        return cursor.rowcount == 1

    def get_review_model_calls(
        self,
        delivery_id: str,
        lease_id: str,
        *,
        review_key: str,
        now: float | None = None,
    ) -> int:
        """Return the durable model-call count for a merge request head.

        The count is keyed on ``review_key`` rather than the delivery so that a
        reconciliation re-enqueue, a second webhook delivery for the same head,
        or a terminal-state revival all observe spend that already happened.
        The delivery lease remains the owner fence.
        """

        if not isinstance(delivery_id, str) or not delivery_id:
            raise ValueError("delivery id is invalid")
        if not isinstance(lease_id, str) or not lease_id:
            raise ValueError("lease id is invalid")
        key = self._validated_review_key(review_key)
        connection = self._connect()
        try:
            # Use a write transaction so the timestamp has the same lock-order
            # semantics as reserve_review_model_call and lease mutation.
            connection.execute("BEGIN IMMEDIATE")
            read_time = time.time() if now is None else now
            owner = connection.execute(
                """
                SELECT 1
                FROM deliveries
                WHERE delivery_id = ? AND status = 'running' AND lease_id = ?
                    AND locked_at > ?
                """,
                (delivery_id, lease_id, read_time - self._lease_seconds),
            ).fetchone()
            if owner is None:
                connection.rollback()
                raise RuntimeError("delivery lease is not active")
            row = connection.execute(
                "SELECT model_calls FROM review_budgets WHERE review_key = ?",
                (key,),
            ).fetchone()
            value = 0 if row is None else row["model_calls"]
            if not isinstance(value, int) or value < 0:
                connection.rollback()
                raise RuntimeError("delivery model-call counter is invalid")
            connection.commit()
            return value
        except sqlite3.OperationalError as error:
            connection.rollback()
            self._raise_if_locked(error)
            raise
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def reserve_review_model_call(
        self,
        delivery_id: str,
        lease_id: str,
        *,
        review_key: str,
        limit: int,
        now: float | None = None,
    ) -> bool:
        """Atomically consume one model-call budget slot for a review head.

        A false return is intentionally ambiguous until the caller rechecks
        its lease: it can mean either a reached budget or a reclaimed lease.
        This keeps the queue's owner fence authoritative and prevents a stale
        worker from treating a rejected write as a normal budget stop.
        """

        if (
            not isinstance(delivery_id, str)
            or not delivery_id
            or not isinstance(lease_id, str)
            or not lease_id
            or not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
        ):
            raise ValueError("invalid model-call reservation")
        key = self._validated_review_key(review_key)
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            reserve_time = time.time() if now is None else now
            owner = connection.execute(
                """
                SELECT 1
                FROM deliveries
                WHERE delivery_id = ? AND status = 'running' AND lease_id = ?
                    AND locked_at > ?
                """,
                (delivery_id, lease_id, reserve_time - self._lease_seconds),
            ).fetchone()
            if owner is None:
                connection.rollback()
                return False
            cursor = connection.execute(
                """
                INSERT INTO review_budgets (review_key, model_calls, updated_at)
                VALUES (?, 1, ?)
                ON CONFLICT(review_key) DO UPDATE SET
                    model_calls = review_budgets.model_calls + 1,
                    updated_at = excluded.updated_at
                WHERE review_budgets.model_calls < ?
                """,
                (key, reserve_time, limit),
            )
            reserved = cursor.rowcount == 1
            if reserved:
                # Mirror the spend onto the delivery row so operators can still
                # attribute cost to an attempt.  The budget table stays
                # authoritative; this column is diagnostic only.
                connection.execute(
                    """
                    UPDATE deliveries
                    SET review_model_calls = review_model_calls + 1, updated_at = ?
                    WHERE delivery_id = ?
                    """,
                    (reserve_time, delivery_id),
                )
            connection.commit()
            return reserved
        except sqlite3.OperationalError as error:
            connection.rollback()
            self._raise_if_locked(error)
            raise
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _mr_identity(payload: bytes) -> tuple[int, int] | None:
        try:
            event = MergeRequestPayload.model_validate_json(payload)
        except (ValidationError, ValueError, RecursionError):
            return None
        return event.project.id, event.object_attributes.iid

    def _claim_candidate(
        self, connection: sqlite3.Connection, claim_time: float, max_running: int
    ) -> sqlite3.Row | None:
        running = connection.execute(
            "SELECT payload FROM deliveries WHERE status='running'"
        ).fetchall()
        if len(running) >= max_running:
            return None
        active_mrs = {self._mr_identity(row["payload"]) for row in running}
        if None in active_mrs:
            return None
        after = None
        while True:
            if after is None:
                rows = connection.execute(
                    "SELECT delivery_id,payload,attempts,created_at FROM deliveries "
                    "WHERE status='queued' AND available_at <= ? "
                    "ORDER BY created_at,delivery_id LIMIT 100",
                    (claim_time,),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT delivery_id,payload,attempts,created_at FROM deliveries "
                    "WHERE status='queued' AND available_at <= ? "
                    "AND (created_at,delivery_id) > (?,?) "
                    "ORDER BY created_at,delivery_id LIMIT 100",
                    (claim_time, *after),
                ).fetchall()
            if not rows:
                return None
            for row in rows:
                mr = self._mr_identity(row["payload"])
                # 无法识别身份的历史任务仅独占领取，由 worker 原有校验处理。
                if mr not in active_mrs and (mr is not None or not running):
                    return row
            after = (rows[-1]["created_at"], rows[-1]["delivery_id"])

    def claim_next(self, *, now: float | None = None, max_running: int = 1) -> QueueItem | None:
        if type(max_running) is not int or max_running not in (1, 2):
            raise ValueError("max_running must be 1 or 2")
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            # Sample wall-clock time only after acquiring the same write lock
            # that protects lease reclamation.  A worker that waited on a
            # busy database must not make a decision using a stale timestamp.
            claim_time = time.time() if now is None else now
            # Reclaim only a lease that has actually expired in this clock
            # domain.  A timestamp that merely appears far in the future can
            # belong to a live worker whose wall clock is ahead; stealing it
            # would allow duplicate model calls and remote writes.
            connection.execute(
                """
                UPDATE deliveries
                SET status = 'queued', available_at = 0, locked_at = NULL,
                    lease_id = NULL, error_code = 'lease_expired', updated_at = ?
                WHERE status = 'running' AND locked_at <= ?
                """,
                (
                    claim_time,
                    claim_time - self._lease_seconds,
                ),
            )
            row = self._claim_candidate(connection, claim_time, max_running)
            if row is None:
                connection.commit()
                return None
            lease_id = uuid.uuid4().hex
            connection.execute(
                """
                UPDATE deliveries
                SET status = 'running', attempts = attempts + 1,
                    lease_id = ?, locked_at = ?, updated_at = ?
                WHERE delivery_id = ?
                """,
                (lease_id, claim_time, claim_time, row["delivery_id"]),
            )
            connection.commit()
            return QueueItem(
                delivery_id=row["delivery_id"],
                payload=row["payload"],
                attempts=row["attempts"] + 1,
                lease_id=lease_id,
            )
        except sqlite3.OperationalError as error:
            connection.rollback()
            self._raise_if_locked(error)
            raise
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def renew(self, delivery_id: str, lease_id: str, *, now: float | None = None) -> bool:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            renew_time = time.time() if now is None else now
            cursor = connection.execute(
                """
                UPDATE deliveries
                SET locked_at = ?, updated_at = ?
                WHERE delivery_id = ? AND status = 'running' AND lease_id = ?
                    AND locked_at > ?
                """,
                (
                    renew_time,
                    renew_time,
                    delivery_id,
                    lease_id,
                    renew_time - self._lease_seconds,
                ),
            )
            renewed = cursor.rowcount == 1
            connection.commit()
            return renewed
        except sqlite3.OperationalError as error:
            connection.rollback()
            self._raise_if_locked(error)
            raise
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def retry(
        self,
        delivery_id: str,
        lease_id: str,
        *,
        available_at: float,
        error_code: str,
        now: float | None = None,
    ) -> None:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            update_time = time.time() if now is None else now
            cursor = connection.execute(
                """
                UPDATE deliveries
                SET status = 'queued', available_at = ?, lease_id = NULL, locked_at = NULL,
                    error_code = ?, updated_at = ?
                WHERE delivery_id = ? AND status = 'running' AND lease_id = ?
                    AND locked_at > ?
                """,
                (
                    available_at,
                    error_code,
                    update_time,
                    delivery_id,
                    lease_id,
                    update_time - self._lease_seconds,
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("delivery lease is not active")
            connection.commit()
        except sqlite3.OperationalError as error:
            connection.rollback()
            self._raise_if_locked(error)
            raise
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def complete(
        self,
        delivery_id: str,
        lease_id: str,
        *,
        now: float | None = None,
    ) -> None:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            update_time = time.time() if now is None else now
            cursor = connection.execute(
                """
                UPDATE deliveries
                SET status = 'succeeded', payload = X'', lease_id = NULL, locked_at = NULL,
                    error_code = NULL, updated_at = ?
                WHERE delivery_id = ? AND status = 'running' AND lease_id = ?
                    AND locked_at > ?
                """,
                (update_time, delivery_id, lease_id, update_time - self._lease_seconds),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("delivery lease is not active")
            connection.commit()
        except sqlite3.OperationalError as error:
            connection.rollback()
            self._raise_if_locked(error)
            raise
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def fail(
        self,
        delivery_id: str,
        lease_id: str,
        *,
        error_code: str,
        now: float | None = None,
    ) -> None:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            update_time = time.time() if now is None else now
            cursor = connection.execute(
                """
                UPDATE deliveries
                SET status = 'failed', payload = X'', lease_id = NULL, locked_at = NULL,
                    error_code = ?, updated_at = ?
                WHERE delivery_id = ? AND status = 'running' AND lease_id = ?
                    AND locked_at > ?
                """,
                (
                    error_code,
                    update_time,
                    delivery_id,
                    lease_id,
                    update_time - self._lease_seconds,
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("delivery lease is not active")
            connection.commit()
        except sqlite3.OperationalError as error:
            connection.rollback()
            self._raise_if_locked(error)
            raise
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def save_review_checkpoint(
        self,
        review_key: str,
        head_sha: str,
        plan_hash: str,
        batch_index: int,
        result: dict[str, object],
        *,
        delivery_id: str | None = None,
        lease_id: str | None = None,
        now: float | None = None,
    ) -> bool:
        if (
            not isinstance(review_key, str)
            or not isinstance(head_sha, str)
            or not isinstance(plan_hash, str)
            or not review_key
            or not head_sha
            or not plan_hash
            or not isinstance(result, dict)
            or len(review_key) > 500
            or len(head_sha) > 200
            or len(plan_hash) > 200
            or not isinstance(batch_index, int)
            or isinstance(batch_index, bool)
            or batch_index < 0
            or (delivery_id is None) != (lease_id is None)
            or (delivery_id is not None and (not isinstance(delivery_id, str) or not delivery_id))
            or (lease_id is not None and (not isinstance(lease_id, str) or not lease_id))
        ):
            raise ValueError("invalid review checkpoint identity")
        try:
            result_json = json.dumps(
                result,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("review checkpoint is not JSON serializable") from error
        if len(result_json.encode("utf-8")) > 1_000_000:
            raise ValueError("review checkpoint is too large")
        connection = self._connect()
        try:
            # Take the same SQLite write lock used by delivery leasing.  The
            # owner check and checkpoint upsert are one transaction so a
            # reclaimed/expired worker cannot publish a result that another
            # worker would later trust.
            connection.execute("BEGIN IMMEDIATE")
            save_time = time.time() if now is None else now
            if delivery_id is not None and lease_id is not None:
                owner = connection.execute(
                    """
                    SELECT 1
                    FROM deliveries
                    WHERE delivery_id = ? AND status = 'running' AND lease_id = ?
                        AND locked_at > ?
                    """,
                    (delivery_id, lease_id, save_time - self._lease_seconds),
                ).fetchone()
                if owner is None:
                    connection.rollback()
                    return False
            connection.execute(
                """
                INSERT INTO review_checkpoints (
                    review_key, head_sha, plan_hash, batch_index, result_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(review_key, head_sha, plan_hash, batch_index) DO UPDATE SET
                    result_json = excluded.result_json,
                    updated_at = excluded.updated_at
                """,
                (review_key, head_sha, plan_hash, batch_index, result_json, save_time),
            )
            connection.execute(
                """
                DELETE FROM review_checkpoints
                WHERE rowid IN (
                    SELECT rowid
                    FROM review_checkpoints
                    ORDER BY updated_at DESC, rowid DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (self._review_checkpoint_max_rows,),
            )
            connection.commit()
        except sqlite3.OperationalError as error:
            connection.rollback()
            self._raise_if_locked(error)
            raise
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return True

    def load_review_checkpoints(
        self,
        review_key: str,
        head_sha: str,
        plan_hash: str,
    ) -> dict[int, dict[str, object]]:
        if not review_key or not head_sha or not plan_hash:
            raise ValueError("invalid review checkpoint identity")
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT batch_index, result_json
                    FROM review_checkpoints
                    WHERE review_key = ? AND head_sha = ? AND plan_hash = ?
                    ORDER BY batch_index
                    """,
                    (review_key, head_sha, plan_hash),
                ).fetchall()
        except sqlite3.OperationalError as error:
            self._raise_if_locked(error)
            raise
        checkpoints: dict[int, dict[str, object]] = {}
        for row in rows:
            try:
                value = json.loads(row["result_json"])
            except (TypeError, json.JSONDecodeError) as error:
                raise ValueError("invalid review checkpoint") from error
            if not isinstance(value, dict):
                raise ValueError("invalid review checkpoint")
            checkpoints[int(row["batch_index"])] = value
        return checkpoints

    def _initialize(self) -> None:
        for attempt in range(5):
            try:
                with self._connect() as connection:
                    connection.execute("PRAGMA journal_mode = WAL")
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS deliveries (
                            delivery_id TEXT PRIMARY KEY,
                            payload BLOB NOT NULL,
                            status TEXT NOT NULL CHECK (
                                status IN ('queued', 'running', 'succeeded', 'failed')
                            ),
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
                    # A crashed process can leave a row in `running` without
                    # either timestamp or owner.  Such a row is neither
                    # reclaimable by the expiry predicate nor claimable by the
                    # single-runner guard, so normalize it before creating or
                    # using the queue indexes.  A future timestamp with an owner
                    # is preserved: wall-clock skew alone is not evidence that
                    # the owner died.
                    startup_time = time.time()
                    connection.execute(
                        """
                        UPDATE deliveries
                        SET status = 'queued', available_at = 0, locked_at = NULL,
                            lease_id = NULL, error_code = 'lease_expired', updated_at = ?
                        WHERE status = 'running'
                            AND (locked_at IS NULL OR lease_id IS NULL)
                        """,
                        (startup_time,),
                    )
                    connection.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_deliveries_claimable
                        ON deliveries (status, available_at, created_at, delivery_id)
                        """
                    )
                    connection.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_deliveries_lease_expiry
                        ON deliveries (status, locked_at)
                        """
                    )
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS review_budgets (
                            review_key TEXT PRIMARY KEY,
                            model_calls INTEGER NOT NULL CHECK (model_calls >= 0),
                            updated_at REAL NOT NULL
                        )
                        """
                    )
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS review_checkpoints (
                            review_key TEXT NOT NULL,
                            head_sha TEXT NOT NULL,
                            plan_hash TEXT NOT NULL,
                            batch_index INTEGER NOT NULL CHECK (batch_index >= 0),
                            result_json TEXT NOT NULL,
                            updated_at REAL NOT NULL,
                            PRIMARY KEY (review_key, head_sha, plan_hash, batch_index)
                        )
                        """
                    )
                    connection.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_review_checkpoints_updated
                        ON review_checkpoints (updated_at)
                        """
                    )
                return
            except sqlite3.OperationalError as error:
                if "locked" not in str(error).lower() or attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))

    def ready(self) -> bool:
        try:
            with self._connect() as connection:
                connection.execute("SELECT delivery_id FROM deliveries LIMIT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def health_snapshot(self, *, now: float | None = None) -> QueueHealthSnapshot:
        check_time = time.time() if now is None else now
        try:
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT
                        COALESCE(SUM(CASE WHEN status = 'queued' THEN 1 ELSE 0 END), 0)
                            AS queued,
                        COALESCE(SUM(
                            CASE WHEN status = 'queued' AND available_at <= ? THEN 1 ELSE 0 END
                        ), 0) AS available,
                        COALESCE(SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END), 0)
                            AS running,
                        MIN(CASE WHEN status = 'queued' THEN created_at END)
                            AS oldest_pending_created_at
                    FROM deliveries
                    WHERE status IN ('queued', 'running')
                    """,
                    (check_time,),
                ).fetchone()
        except sqlite3.Error:
            return QueueHealthSnapshot(False, 0, 0, 0, 0, None)
        oldest_pending_created_at = row["oldest_pending_created_at"]
        oldest_age = (
            None
            if oldest_pending_created_at is None
            else max(0.0, check_time - oldest_pending_created_at)
        )
        return QueueHealthSnapshot(
            True,
            row["queued"],
            row["queued"],
            row["available"],
            row["running"],
            oldest_age,
        )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._database, timeout=5)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _raise_if_locked(error: sqlite3.OperationalError) -> None:
        if "locked" in str(error).lower():
            raise QueueUnavailableError("queue database is busy") from error
