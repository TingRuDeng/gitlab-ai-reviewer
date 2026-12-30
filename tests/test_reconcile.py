import json
from dataclasses import dataclass, field

import pytest

from ai_reviewer.events import MergeRequestPayload
from ai_reviewer.gitlab import OpenMergeRequest
from ai_reviewer.queue import SQLiteQueue
from ai_reviewer.reconcile import OpenMergeRequestReconciler


@dataclass
class FakeScanGitLab:
    merge_requests: dict[int, list[OpenMergeRequest]]
    required: set[tuple[int, int, str]]
    list_calls: list[int] = field(default_factory=list)
    gate_calls: list[tuple[int, int, str]] = field(default_factory=list)

    async def list_open_merge_requests(self, project_id: int) -> list[OpenMergeRequest]:
        self.list_calls.append(project_id)
        return self.merge_requests.get(project_id, [])

    async def review_gate_needs_reconciliation(
        self,
        project_id: int,
        mr_iid: int,
        head_sha: str,
    ) -> bool:
        key = (project_id, mr_iid, head_sha)
        self.gate_calls.append(key)
        return key in self.required


@pytest.mark.asyncio
async def test_reconciler_enqueues_only_in_scope_merge_requests_that_need_action(tmp_path) -> None:
    sha = "a" * 40
    gitlab = FakeScanGitLab(
        merge_requests={
            7: [
                OpenMergeRequest(iid=3, sha=sha, draft=False, target_branch="dev"),
                OpenMergeRequest(iid=4, sha="b" * 40, draft=True, target_branch="dev"),
                OpenMergeRequest(
                    iid=5,
                    sha="c" * 40,
                    draft=False,
                    target_branch="feature/untrusted",
                ),
                OpenMergeRequest(iid=6, sha="d" * 40, draft=False, target_branch="main"),
            ]
        },
        required={(7, 3, sha)},
    )
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    reconciler = OpenMergeRequestReconciler(
        queue,
        gitlab,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    queued = await reconciler.reconcile()
    item = queue.claim_next(now=100)

    assert queued == 1
    assert item is not None
    assert item.delivery_id == f"reconcile:7:3:{sha}"
    event = MergeRequestPayload.model_validate(json.loads(item.payload))
    assert event.project.id == 7
    assert event.object_attributes.iid == 3
    assert event.object_attributes.action == "update"
    assert event.object_attributes.target_branch == "dev"
    assert event.object_attributes.last_commit.id == sha
    assert gitlab.gate_calls == [(7, 3, sha), (7, 6, "d" * 40)]


@pytest.mark.asyncio
async def test_reconciler_uses_stable_delivery_and_does_not_duplicate_active_work(tmp_path) -> None:
    sha = "a" * 40
    gitlab = FakeScanGitLab(
        merge_requests={7: [OpenMergeRequest(iid=3, sha=sha, draft=False, target_branch="dev")]},
        required={(7, 3, sha)},
    )
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    reconciler = OpenMergeRequestReconciler(
        queue,
        gitlab,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    assert await reconciler.reconcile() == 1
    assert await reconciler.reconcile() == 0
    item = queue.claim_next(now=100)

    assert item is not None
    assert queue.claim_next(now=100) is None


@pytest.mark.asyncio
async def test_pending_gate_does_not_bypass_webhook_retry_backoff(tmp_path) -> None:
    sha = "a" * 40
    gitlab = FakeScanGitLab(
        merge_requests={7: [OpenMergeRequest(iid=3, sha=sha, draft=False, target_branch="dev")]},
        required={(7, 3, sha)},
    )
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    payload = json.dumps(
        {
            "project": {"id": 7},
            "object_attributes": {"iid": 3, "last_commit": {"id": sha}},
        }
    ).encode()
    assert queue.enqueue("webhook", payload)
    item = queue.claim_next(now=100)
    assert item is not None
    queue.retry(
        "webhook", item.lease_id, available_at=130, error_code="model_response_failed", now=100
    )
    reconciler = OpenMergeRequestReconciler(
        queue,
        gitlab,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev"}),
    )

    assert await reconciler.reconcile() == 0
    assert queue.claim_next(now=129) is None
    retried = queue.claim_next(now=130)
    assert retried is not None
    assert retried.delivery_id == "webhook"
    assert retried.attempts == 2


@pytest.mark.asyncio
async def test_reconciler_scans_allowed_projects_in_stable_order(tmp_path) -> None:
    gitlab = FakeScanGitLab(merge_requests={}, required=set())
    reconciler = OpenMergeRequestReconciler(
        SQLiteQueue(tmp_path / "reviewer.db"),
        gitlab,
        allowed_projects=frozenset({408, 401, 402}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    assert await reconciler.reconcile() == 0
    assert gitlab.list_calls == [401, 402, 408]
