import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from time import monotonic, time
from typing import Protocol

import httpx
from pydantic import ValidationError

from ai_reviewer.channels import ModelChannelsUnavailable
from ai_reviewer.events import MergeRequestPayload
from ai_reviewer.gitlab import GitLabCoverageError
from ai_reviewer.health import (
    HeartbeatError,
    WorkerConsumptionStatus,
    read_worker_consumption_status,
    touch_heartbeat,
    write_worker_consumption_status,
)
from ai_reviewer.model import ModelResponseError
from ai_reviewer.queue import QueueItem, QueueUnavailableError, SQLiteQueue
from ai_reviewer.review import ReviewRequest, ReviewResult, ReviewValidationError
from ai_reviewer.review_context import ReviewContext

logger = logging.getLogger(__name__)

# 本地输出预算超限是确定性的，重试只会重复消耗调用额度与时间。
_LOCAL_OUTPUT_BUDGET_ERRORS = frozenset({"model_response_too_large", "model_reasoning_too_large"})


class CoordinatorPort(Protocol):
    async def review(self, request: ReviewRequest) -> ReviewResult: ...

    async def publish_error(self, request: ReviewRequest, error_code: str) -> ReviewResult: ...


class ReconcilerPort(Protocol):
    async def reconcile(self) -> int: ...


class QueuedNotifierPort(Protocol):
    async def scan_once(self) -> None: ...


class LeaseLostError(RuntimeError):
    pass


class ReviewWorker:
    def __init__(
        self,
        queue: SQLiteQueue,
        coordinator: CoordinatorPort,
        *,
        allowed_projects: frozenset[int],
        allowed_target_branches: frozenset[str],
        max_attempts: int,
        retry_delay_seconds: int,
        max_review_model_calls: int = 24,
        heartbeat_seconds: float = 30,
        heartbeat_path: Path | None = None,
        consumption_status_path: Path | None = None,
        reconciler: ReconcilerPort | None = None,
        reconciliation_interval_seconds: float = 300,
        queued_notifier: QueuedNotifierPort | None = None,
    ) -> None:
        if not isinstance(max_review_model_calls, int) or isinstance(max_review_model_calls, bool):
            raise ValueError("max_review_model_calls must be an integer")
        if max_review_model_calls < 1:
            raise ValueError("max_review_model_calls must be positive")
        self._queue = queue
        self._coordinator = coordinator
        self._allowed_projects = allowed_projects
        self._allowed_target_branches = allowed_target_branches
        self._max_attempts = max_attempts
        self._retry_delay_seconds = retry_delay_seconds
        self._max_review_model_calls = max_review_model_calls
        self._heartbeat_seconds = heartbeat_seconds
        self._heartbeat_path = heartbeat_path
        self._consumption_status_path = consumption_status_path
        self._consumption_status = "starting"
        self._consumption_status_written_at: float | None = None
        self._last_queue_success_at: float | None = None
        self._last_claimed_at: float | None = None
        self._last_completed_at: float | None = None
        self._consecutive_queue_unavailable = 0
        self._queue_unavailable_since: float | None = None
        if self._consumption_status_path is not None:
            try:
                previous_status = read_worker_consumption_status(self._consumption_status_path)
            except ValueError:
                pass
            else:
                self._last_queue_success_at = previous_status.last_queue_success_at
                self._last_claimed_at = previous_status.last_claimed_at
                self._last_completed_at = previous_status.last_completed_at
                if previous_status.status == "queue_unavailable":
                    self._consumption_status = previous_status.status
                    self._consumption_status_written_at = previous_status.updated_at
                    self._consecutive_queue_unavailable = (
                        previous_status.consecutive_queue_unavailable
                    )
                    self._queue_unavailable_since = previous_status.queue_unavailable_since
        self._reconciler = reconciler
        self._reconciliation_interval_seconds = reconciliation_interval_seconds
        self._next_reconciliation_at: float | None = None
        self._queued_notifier = queued_notifier
        self._active_reviews = 0
        self._reconciliation_running = False

    async def aclose(self) -> None:
        close = getattr(self._coordinator, "aclose", None)
        if callable(close):
            await close()

    async def notify_queued_reviews(self) -> None:
        if self._queued_notifier is not None:
            await self._queued_notifier.scan_once()

    @property
    def heartbeat_interval_seconds(self) -> float:
        return self._heartbeat_seconds

    async def run_once(self, *, now: float | None = None, max_running: int = 1) -> str:
        status = await self._run_once(now=now, max_running=max_running)
        status_time = time() if now is None else now
        if status == "queue_unavailable":
            self._consecutive_queue_unavailable += 1
            if self._queue_unavailable_since is None:
                self._queue_unavailable_since = status_time
        self._record_consumption_status(
            status,
            now=status_time,
            force=status == "queue_unavailable",
        )
        return status

    async def _run_once(self, *, now: float | None = None, max_running: int = 1) -> str:
        operation_now = time() if now is None else now
        self._record_heartbeat()
        reconciliation_status = await self._reconcile_if_due(operation_now)
        try:
            item = self._queue.claim_next(now=now, max_running=max_running)
        except QueueUnavailableError:
            return "queue_unavailable"
        # 等待 reconciliation 时其他任务可能已完成，状态时间不能沿用等待前快照。
        operation_now = time() if now is None else now
        self._last_queue_success_at = operation_now
        self._consecutive_queue_unavailable = 0
        self._queue_unavailable_since = None
        if item is None:
            return reconciliation_status or "idle"
        self._last_claimed_at = operation_now
        self._active_reviews += 1
        try:
            self._record_consumption_status("processing", now=operation_now)
            return await self._process_claimed_review(item, now=now)
        finally:
            self._active_reviews -= 1

    async def _process_claimed_review(self, item: QueueItem, *, now: float | None) -> str:
        execution_started_at = monotonic()
        # 时钟和 lease 闭包属于该 delivery；并发任务不能共享 owner 或调用计数。
        lease_now: Callable[[], float] = time if now is None else lambda: now
        queue_now = now
        try:
            event = MergeRequestPayload.model_validate(json.loads(item.payload))
        except (json.JSONDecodeError, ValidationError, RecursionError):
            # RecursionError is not a ValueError, so name it explicitly: a
            # deeply nested payload must retire the delivery instead of
            # aborting the worker loop and leaving the row leased.
            return self._finish_failed(item, "invalid_event", now=queue_now)

        attributes = event.object_attributes
        if (
            event.project.id not in self._allowed_projects
            or attributes.target_branch not in self._allowed_target_branches
        ):
            return self._finish_complete(item, "ignored", now=queue_now)

        def require_active_lease() -> None:
            if not self._queue.renew(
                item.delivery_id,
                item.lease_id,
                now=queue_now,
            ):
                raise LeaseLostError("delivery lease was lost")

        # The model-call budget is billed per merge request head, so it must be
        # keyed on the review identity rather than the delivery.  A webhook
        # delivery and a reconciliation re-enqueue for the same head then share
        # one budget instead of each buying a full one.
        review_key = f"{event.project.id}:{attributes.iid}:{attributes.last_commit.id}"

        def model_call_count() -> int:
            try:
                return self._queue.get_review_model_calls(
                    item.delivery_id,
                    item.lease_id,
                    review_key=review_key,
                    now=queue_now,
                )
            except QueueUnavailableError:
                raise
            except RuntimeError as error:
                # A read can race lease expiry between the coordinator's
                # initial guard and this counter lookup.  Preserve the worker
                # lease-lost taxonomy instead of publishing an invalid-review
                # error for a stale delivery.
                if not self._queue.renew(
                    item.delivery_id,
                    item.lease_id,
                    now=queue_now,
                ):
                    raise LeaseLostError("delivery lease was lost") from error
                raise

        def reserve_model_call() -> bool:
            return self._queue.reserve_review_model_call(
                item.delivery_id,
                item.lease_id,
                review_key=review_key,
                limit=self._max_review_model_calls,
                now=queue_now,
            )

        request: ReviewRequest

        def bind_context(context: ReviewContext) -> None:
            nonlocal request
            # 错误兜底必须使用该 delivery 实际开始时的背景，不能绑定失败后的新需求。
            request = replace(request, context=context)

        request = ReviewRequest(
            project_id=event.project.id,
            mr_iid=attributes.iid,
            head_sha=attributes.last_commit.id,
            lease_guard=require_active_lease,
            checkpoint_key=review_key,
            checkpoint_delivery_id=item.delivery_id,
            checkpoint_lease_id=item.lease_id,
            checkpoint_now=lease_now if now is not None else None,
            model_call_count=model_call_count,
            model_call_reserver=reserve_model_call,
            execution_started_at=execution_started_at,
            context_observer=bind_context,
        )
        if item.attempts > self._max_attempts:
            return await self._publish_and_finish_failed(
                item,
                request,
                "attempts_exhausted",
                queue_now=queue_now,
            )
        try:
            result = await self._review_with_heartbeat(
                item,
                request,
                queue_now=queue_now,
            )
            logger.info(
                "review worker completed project_id=%s mr_iid=%s head_sha=%s "
                "review_status=%s gate_status=%s",
                request.project_id,
                request.mr_iid,
                request.head_sha,
                result.status,
                result.gate_status or "none",
            )
        except QueueUnavailableError:
            # A transient SQLite lock is infrastructure backpressure, not a
            # malformed review.  Leave the lease recoverable and avoid any
            # GitLab error Discussion side effect.
            return "queue_unavailable"
        except LeaseLostError:
            return "lease_lost"
        except HeartbeatError:
            raise
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 429 or error.response.status_code >= 500:
                return await self._retry_or_fail(item, request, lease_now, queue_now, "remote_http")
            return await self._publish_and_finish_failed(
                item,
                request,
                "remote_rejected",
                queue_now=queue_now,
            )
        except httpx.RequestError:
            # RequestError also covers response decoding failures, which are
            # retryable remote I/O failures rather than invalid review data.
            return await self._retry_or_fail(item, request, lease_now, queue_now, "transport")
        except ModelChannelsUnavailable as error:
            return await self._retry_or_fail(
                item, request, lease_now, queue_now, error.error_code, retry_after=error.retry_after
            )
        except ModelResponseError as error:
            if error.error_code in _LOCAL_OUTPUT_BUDGET_ERRORS:
                return await self._publish_and_finish_failed(
                    item,
                    request,
                    error.error_code,
                    queue_now=queue_now,
                )
            return await self._retry_or_fail(item, request, lease_now, queue_now, error.error_code)
        except ReviewValidationError as error:
            return self._finish_failed(item, error.error_code, now=queue_now)
        except (ValueError, RuntimeError, GitLabCoverageError):
            return await self._publish_and_finish_failed(
                item,
                request,
                "invalid_review",
                queue_now=queue_now,
            )
        except Exception as error:
            logger.error(
                "review worker internal error project_id=%s mr_iid=%s head_sha=%s error_type=%s",
                request.project_id,
                request.mr_iid,
                request.head_sha,
                type(error).__name__,
            )
            return await self._publish_and_finish_failed(
                item,
                request,
                "internal_error",
                queue_now=queue_now,
            )

        return self._finish_complete(item, "processed", now=queue_now)

    async def _reconcile_if_due(self, now: float) -> str | None:
        if self._reconciler is None or self._reconciliation_running:
            return None
        if self._next_reconciliation_at is None:
            self._next_reconciliation_at = now + self._reconciliation_interval_seconds
            return None
        if now < self._next_reconciliation_at:
            return None
        self._next_reconciliation_at = now + self._reconciliation_interval_seconds
        self._reconciliation_running = True
        try:
            await self._reconcile_with_heartbeat()
        except HeartbeatError:
            raise
        except QueueUnavailableError:
            return "queue_unavailable"
        except (httpx.HTTPError, ValueError, RuntimeError, GitLabCoverageError):
            return "reconciliation_failed"
        finally:
            self._reconciliation_running = False
        return "reconciled"

    async def _reconcile_with_heartbeat(self) -> int:
        reconciler = self._reconciler
        if reconciler is None:
            return 0
        reconcile_task = asyncio.create_task(reconciler.reconcile())
        try:
            while True:
                done, _ = await asyncio.wait(
                    {reconcile_task},
                    timeout=self._heartbeat_seconds,
                )
                if reconcile_task in done:
                    return reconcile_task.result()
                self._record_heartbeat()
        except BaseException:
            reconcile_task.cancel()
            with suppress(asyncio.CancelledError):
                await reconcile_task
            raise

    async def _review_with_heartbeat(
        self,
        item: QueueItem,
        request: ReviewRequest,
        *,
        queue_now: float | None,
    ) -> ReviewResult:
        review_task = asyncio.create_task(self._coordinator.review(request))
        try:
            while True:
                done, _ = await asyncio.wait({review_task}, timeout=self._heartbeat_seconds)
                if review_task in done:
                    return review_task.result()
                self._record_heartbeat()
                if not self._queue.renew(
                    item.delivery_id,
                    item.lease_id,
                    now=queue_now,
                ):
                    raise LeaseLostError("delivery lease was lost")
        except BaseException:
            review_task.cancel()
            with suppress(asyncio.CancelledError):
                await review_task
            raise

    def _record_heartbeat(self) -> None:
        if self._heartbeat_path is not None:
            touch_heartbeat(self._heartbeat_path)
        self._record_consumption_status(self._consumption_status, now=time())

    def _record_consumption_status(self, status: str, *, now: float, force: bool = False) -> None:
        # 健康状态由单一 worker 汇总；其他任务结束或空轮询不能掩盖故障/活动任务。
        if self._queue_unavailable_since is not None:
            status = "queue_unavailable"
        elif self._active_reviews:
            status = "processing"
        previous_status = self._consumption_status
        self._consumption_status = status
        if self._consumption_status_path is None:
            return
        last_written_at = self._consumption_status_written_at
        if (
            not force
            and status == previous_status
            and last_written_at is not None
            and 0 <= now - last_written_at < self._heartbeat_seconds
        ):
            return
        write_worker_consumption_status(
            self._consumption_status_path,
            WorkerConsumptionStatus(
                updated_at=now,
                status=status,
                consecutive_queue_unavailable=self._consecutive_queue_unavailable,
                queue_unavailable_since=self._queue_unavailable_since,
                last_queue_success_at=self._last_queue_success_at,
                last_claimed_at=self._last_claimed_at,
                last_completed_at=self._last_completed_at,
            ),
        )
        self._consumption_status_written_at = now

    async def _retry_or_fail(
        self,
        item: QueueItem,
        request: ReviewRequest,
        lease_now: Callable[[], float],
        queue_now: float | None,
        error_code: str,
        *,
        retry_after: float = 0,
    ) -> str:
        try:
            now = lease_now()
            if item.attempts >= self._max_attempts:
                return await self._publish_and_finish_failed(
                    item,
                    request,
                    error_code,
                    queue_now=queue_now,
                )
            self._queue.retry(
                item.delivery_id,
                item.lease_id,
                available_at=now + max(self._retry_delay_seconds * item.attempts, retry_after),
                error_code=error_code,
                now=queue_now,
            )
            return "retrying"
        except QueueUnavailableError:
            return "queue_unavailable"
        except HeartbeatError:
            # HeartbeatError subclasses RuntimeError but must stay fail-closed:
            # reporting it as a lost lease would keep a worker running with an
            # unwritable heartbeat, invisible to the container health check.
            raise
        except RuntimeError:
            return "lease_lost"

    async def _publish_and_finish_failed(
        self,
        item: QueueItem,
        request: ReviewRequest,
        error_code: str,
        *,
        queue_now: float | None,
    ) -> str:
        try:
            await self._publish_error_with_heartbeat(
                item,
                request,
                error_code,
                queue_now=queue_now,
            )
        except LeaseLostError:
            return "lease_lost"
        except QueueUnavailableError:
            return "queue_unavailable"
        except HeartbeatError:
            raise
        except (httpx.HTTPError, ValueError, RuntimeError, GitLabCoverageError):
            status = self._finish_failed(item, error_code, now=queue_now)
            return (
                status if status in {"lease_lost", "queue_unavailable"} else "error_report_failed"
            )
        except Exception as error:
            logger.error(
                "review error publication failed project_id=%s mr_iid=%s head_sha=%s error_type=%s",
                request.project_id,
                request.mr_iid,
                request.head_sha,
                type(error).__name__,
            )
            status = self._finish_failed(item, error_code, now=queue_now)
            return (
                status if status in {"lease_lost", "queue_unavailable"} else "error_report_failed"
            )
        return self._finish_failed(item, error_code, now=queue_now)

    async def _publish_error_with_heartbeat(
        self,
        item: QueueItem,
        request: ReviewRequest,
        error_code: str,
        *,
        queue_now: float | None,
    ) -> ReviewResult:
        publish_task = asyncio.create_task(self._coordinator.publish_error(request, error_code))
        try:
            while True:
                done, _ = await asyncio.wait(
                    {publish_task},
                    timeout=self._heartbeat_seconds,
                )
                if publish_task in done:
                    return publish_task.result()
                self._record_heartbeat()
                if not self._queue.renew(
                    item.delivery_id,
                    item.lease_id,
                    now=queue_now,
                ):
                    raise LeaseLostError("delivery lease was lost")
        except BaseException:
            publish_task.cancel()
            with suppress(asyncio.CancelledError):
                await publish_task
            raise

    def _finish_complete(self, item: QueueItem, status: str, *, now: float | None) -> str:
        try:
            self._queue.complete(item.delivery_id, item.lease_id, now=now)
        except QueueUnavailableError:
            return "queue_unavailable"
        except RuntimeError:
            return "lease_lost"
        self._last_completed_at = time() if now is None else now
        return status

    def _finish_failed(self, item: QueueItem, error_code: str, *, now: float | None) -> str:
        try:
            self._queue.fail(item.delivery_id, item.lease_id, error_code=error_code, now=now)
        except QueueUnavailableError:
            return "queue_unavailable"
        except RuntimeError:
            return "lease_lost"
        self._last_completed_at = time() if now is None else now
        return "failed"
