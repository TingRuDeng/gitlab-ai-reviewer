import logging
from typing import Protocol

import httpx

from ai_reviewer.events import (
    LastCommit,
    MergeRequestAttributes,
    MergeRequestPayload,
    Project,
)
from ai_reviewer.gitlab import GitLabCoverageError, OpenMergeRequest
from ai_reviewer.queue import QueueUnavailableError, SQLiteQueue

logger = logging.getLogger(__name__)


class GitLabScanPort(Protocol):
    async def list_open_merge_requests(self, project_id: int) -> list[OpenMergeRequest]: ...

    async def review_gate_needs_reconciliation(
        self,
        project_id: int,
        mr_iid: int,
        head_sha: str,
    ) -> bool: ...


class OpenMergeRequestReconciler:
    def __init__(
        self,
        queue: SQLiteQueue,
        gitlab: GitLabScanPort,
        *,
        allowed_projects: frozenset[int],
        allowed_target_branches: frozenset[str],
    ) -> None:
        self._queue = queue
        self._gitlab = gitlab
        self._allowed_projects = allowed_projects
        self._allowed_target_branches = allowed_target_branches

    async def reconcile(self) -> int:
        queued = 0
        failures = 0
        for project_id in sorted(self._allowed_projects):
            try:
                merge_requests = await self._gitlab.list_open_merge_requests(project_id)
            except QueueUnavailableError:
                raise
            except (httpx.HTTPError, ValueError, RuntimeError, GitLabCoverageError) as error:
                failures += 1
                logger.warning(
                    "reconciliation project scan failed project_id=%s error_type=%s",
                    project_id,
                    type(error).__name__,
                )
                continue
            for merge_request in merge_requests:
                try:
                    if (
                        merge_request.draft
                        or merge_request.target_branch not in self._allowed_target_branches
                    ):
                        continue
                    if not await self._gitlab.review_gate_needs_reconciliation(
                        project_id,
                        merge_request.iid,
                        merge_request.sha,
                    ):
                        continue
                    payload = MergeRequestPayload(
                        object_kind="merge_request",
                        project=Project(id=project_id),
                        object_attributes=MergeRequestAttributes(
                            iid=merge_request.iid,
                            action="update",
                            state="opened",
                            draft=False,
                            target_branch=merge_request.target_branch,
                            last_commit=LastCommit(id=merge_request.sha),
                        ),
                    ).model_dump_json()
                    delivery_id = f"reconcile:{project_id}:{merge_request.iid}:{merge_request.sha}"
                    if self._queue.enqueue_reconciliation(delivery_id, payload.encode()):
                        queued += 1
                except QueueUnavailableError:
                    raise
                except (httpx.HTTPError, ValueError, RuntimeError, GitLabCoverageError) as error:
                    failures += 1
                    logger.warning(
                        "reconciliation merge request failed project_id=%s mr_iid=%s error_type=%s",
                        project_id,
                        merge_request.iid,
                        type(error).__name__,
                    )
                    continue
        if failures > 0:
            raise RuntimeError(f"reconciliation failed for {failures} target(s)")
        return queued
