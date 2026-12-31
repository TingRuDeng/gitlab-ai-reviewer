"""仅发布排队可见性，不领取审查任务，也不调用模型。"""

import logging

import httpx
from pydantic import ValidationError

from ai_reviewer.events import MergeRequestPayload
from ai_reviewer.gitlab import GitLabClient
from ai_reviewer.queue import QueuedDelivery, QueueUnavailableError, SQLiteQueue

logger = logging.getLogger(__name__)


def _error_code(error: Exception) -> str:
    if isinstance(error, QueueUnavailableError):
        return "queue_unavailable"
    if isinstance(error, httpx.HTTPStatusError):
        return f"gitlab_http_{error.response.status_code}"
    if isinstance(error, httpx.RequestError):
        return "gitlab_transport"
    return "notification_failed"


class QueuedReviewNotifier:
    def __init__(
        self,
        queue: SQLiteQueue,
        gitlab: GitLabClient,
        *,
        allowed_projects: frozenset[int],
        allowed_target_branches: frozenset[str],
    ):
        self._queue = queue
        self._gitlab = gitlab
        self._allowed_projects = allowed_projects
        self._allowed_target_branches = allowed_target_branches
        self._announced: set[tuple[str, float]] = set()

    async def scan_once(self) -> None:
        current: set[tuple[str, float]] = set()
        seen: set[tuple[int, int, str]] = set()
        after = None
        try:
            while page := self._queue.list_queued(after=after):
                for delivery in page:
                    identity = (delivery.delivery_id, delivery.created_at)
                    current.add(identity)
                    try:
                        event = MergeRequestPayload.model_validate_json(delivery.payload)
                    except (ValidationError, ValueError, RecursionError):
                        logger.warning("queued_notice stage=parse error_code=invalid_event")
                        continue
                    attr = event.object_attributes
                    if (
                        event.project.id not in self._allowed_projects
                        or attr.target_branch not in self._allowed_target_branches
                        or attr.state != "opened"
                        or attr.draft
                        or attr.action not in {"open", "reopen", "update"}
                    ):
                        continue
                    key = (event.project.id, attr.iid, attr.last_commit.id)
                    if key in seen or identity in self._announced:
                        seen.add(key)
                        continue
                    seen.add(key)
                    try:

                        def queue_guard(item: QueuedDelivery = delivery) -> bool:
                            return self._queue.is_queued(item)

                        if await self._gitlab.announce_queued_review(*key, queue_guard=queue_guard):
                            self._announced.add(identity)
                    except Exception as error:
                        logger.warning(
                            "queued_notice project_id=%s mr_iid=%s head_sha=%s "
                            "stage=publish error_code=%s",
                            *key,
                            _error_code(error),
                        )
                last = page[-1]
                after = (last.created_at, last.delivery_id)
        except Exception as error:
            logger.warning("queued_notice stage=scan error_code=%s", _error_code(error))
        finally:
            # 仅保留本次仍能观察到的排队任务；漏扫后重试也是幂等的。
            self._announced.intersection_update(current)
