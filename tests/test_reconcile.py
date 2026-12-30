import json
from dataclasses import dataclass, field

import httpx
import pytest

from ai_reviewer.events import MergeRequestPayload
from ai_reviewer.gitlab import OpenMergeRequest
from ai_reviewer.queue import QueueUnavailableError, SQLiteQueue
from ai_reviewer.reconcile import OpenMergeRequestReconciler


@dataclass
class FakeScanGitLab:
    merge_requests: dict[int, list[OpenMergeRequest]]
    required: set[tuple[int, int, str]]
    list_calls: list[int] = field(default_factory=list)
    gate_calls: list[tuple[int, int, str]] = field(default_factory=list)
    list_errors: dict[int, Exception] = field(default_factory=dict)
    gate_errors: dict[tuple[int, int, str], Exception] = field(default_factory=dict)

    async def list_open_merge_requests(self, project_id: int) -> list[OpenMergeRequest]:
        self.list_calls.append(project_id)
        error = self.list_errors.get(project_id)
        if error is not None:
            raise error
        return self.merge_requests.get(project_id, [])

    async def review_gate_needs_reconciliation(
        self,
        project_id: int,
        mr_iid: int,
        head_sha: str,
    ) -> bool:
        key = (project_id, mr_iid, head_sha)
        self.gate_calls.append(key)
        error = self.gate_errors.get(key)
        if error is not None:
            raise error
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


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["runtime", "http"])
async def test_reconciler_isolates_single_merge_request_failure(
    tmp_path, caplog, failure_kind: str
) -> None:
    sha = "a" * 40
    healthy_sha = "b" * 40
    next_project_sha = "c" * 40
    body_text = "secret-response-body"
    request = httpx.Request("GET", "https://git.test/api/v4/projects/7/merge_requests/3")
    error: Exception
    if failure_kind == "runtime":
        error = RuntimeError("multiple reviewer discussions found")
    else:
        response = httpx.Response(500, text=body_text, request=request)
        error = httpx.HTTPStatusError(body_text, request=request, response=response)
    gitlab = FakeScanGitLab(
        merge_requests={
            7: [
                OpenMergeRequest(iid=3, sha=sha, draft=False, target_branch="dev"),
                OpenMergeRequest(iid=4, sha=healthy_sha, draft=False, target_branch="dev"),
            ],
            8: [
                OpenMergeRequest(
                    iid=1,
                    sha=next_project_sha,
                    draft=False,
                    target_branch="dev",
                )
            ],
        },
        required={
            (7, 3, sha),
            (7, 4, healthy_sha),
            (8, 1, next_project_sha),
        },
        gate_errors={(7, 3, sha): error},
    )
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    reconciler = OpenMergeRequestReconciler(
        queue,
        gitlab,
        allowed_projects=frozenset({7, 8}),
        allowed_target_branches=frozenset({"dev"}),
    )

    with caplog.at_level("WARNING"):
        with pytest.raises(RuntimeError, match=r"reconciliation failed for 1 target\(s\)"):
            await reconciler.reconcile()

    assert sorted(item.delivery_id for item in queue.list_queued()) == sorted(
        [
            f"reconcile:7:4:{healthy_sha}",
            f"reconcile:8:1:{next_project_sha}",
        ]
    )
    assert gitlab.gate_calls == [
        (7, 3, sha),
        (7, 4, healthy_sha),
        (8, 1, next_project_sha),
    ]
    assert "reconciliation merge request failed project_id=7 mr_iid=3 error_type=" in caplog.text
    assert body_text not in caplog.text
    assert "multiple reviewer discussions found" not in caplog.text


@pytest.mark.asyncio
async def test_reconciler_isolates_project_scan_failure(tmp_path, caplog) -> None:
    sha = "a" * 40
    body_text = "secret-project-response-body"
    request = httpx.Request("GET", "https://git.test/api/v4/projects/7/merge_requests")
    response = httpx.Response(503, text=body_text, request=request)
    error = httpx.HTTPStatusError(body_text, request=request, response=response)
    gitlab = FakeScanGitLab(
        merge_requests={
            8: [OpenMergeRequest(iid=2, sha=sha, draft=False, target_branch="dev")],
        },
        required={(8, 2, sha)},
        list_errors={7: error},
    )
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    reconciler = OpenMergeRequestReconciler(
        queue,
        gitlab,
        allowed_projects=frozenset({7, 8}),
        allowed_target_branches=frozenset({"dev"}),
    )

    with caplog.at_level("WARNING"):
        with pytest.raises(RuntimeError, match=r"reconciliation failed for 1 target\(s\)"):
            await reconciler.reconcile()

    assert gitlab.list_calls == [7, 8]
    assert [item.delivery_id for item in queue.list_queued()] == [
        f"reconcile:8:2:{sha}",
    ]
    assert "reconciliation project scan failed project_id=7 error_type=HTTPStatusError" in (
        caplog.text
    )
    assert body_text not in caplog.text


@pytest.mark.asyncio
async def test_reconciler_propagates_queue_unavailable_without_scanning_further(tmp_path) -> None:
    sha = "a" * 40
    gitlab = FakeScanGitLab(
        merge_requests={
            7: [
                OpenMergeRequest(iid=3, sha=sha, draft=False, target_branch="dev"),
                OpenMergeRequest(iid=4, sha="b" * 40, draft=False, target_branch="dev"),
            ],
            8: [OpenMergeRequest(iid=1, sha="c" * 40, draft=False, target_branch="dev")],
        },
        required={
            (7, 3, sha),
            (7, 4, "b" * 40),
            (8, 1, "c" * 40),
        },
    )

    class QueueUnavailable:
        def enqueue_reconciliation(self, delivery_id: str, payload: bytes) -> bool:
            raise QueueUnavailableError("queue database is busy")

    reconciler = OpenMergeRequestReconciler(
        QueueUnavailable(),
        gitlab,
        allowed_projects=frozenset({7, 8}),
        allowed_target_branches=frozenset({"dev"}),
    )

    with pytest.raises(QueueUnavailableError, match="queue database is busy"):
        await reconciler.reconcile()

    assert gitlab.gate_calls == [(7, 3, sha)]
    assert gitlab.list_calls == [7]
