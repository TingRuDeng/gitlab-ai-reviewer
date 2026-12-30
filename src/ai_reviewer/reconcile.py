from typing import Protocol

from ai_reviewer.events import (
    LastCommit,
    MergeRequestAttributes,
    MergeRequestPayload,
    Project,
)
from ai_reviewer.gitlab import OpenMergeRequest
from ai_reviewer.queue import SQLiteQueue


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
        for project_id in sorted(self._allowed_projects):
            merge_requests = await self._gitlab.list_open_merge_requests(project_id)
            for merge_request in merge_requests:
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
        return queued
