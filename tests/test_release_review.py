import asyncio
import json
import logging
from dataclasses import replace

import httpx
import pytest
from test_channels import RESULT, checkpoints, event, settings_for, successful, wire_worker
from test_review import FakeGitLab

from ai_reviewer.diffing import DiffFile, DiffLimits, build_review_plan
from ai_reviewer.evidence import RepositoryEvidence
from ai_reviewer.gitlab import GitLabClient
from ai_reviewer.review import ReviewCoordinator, ReviewRequest


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        (RESULT + " private-trailing-data", "trailing_content"),
        ('{"summary":"private\\xvalue","findings":[]}', "invalid_escape"),
        ('{"summary":"private-unclosed', "unterminated_string"),
        ("private-preamble " + RESULT, "non_json"),
    ],
)
async def test_json_diagnostics_drive_one_strict_retry_without_rotating(
    tmp_path, monkeypatch, caplog, raw, kind
):
    settings = settings_for(tmp_path, monkeypatch)
    requests = []

    def handle(request):
        requests.append(request)
        return successful(request, raw)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("invalid-json", event())
        with caplog.at_level(logging.INFO):
            assert await worker.run_once() == "processed"
        assert gitlab.published[-1][0] == "error"
        assert "coverage=none" in gitlab.notes[-1]
        saved = checkpoints(worker._queue)[0]
        assert saved["json_diagnostics"]["kind"] == kind
        assert saved["json_diagnostics"]["response_chars"] == len(raw)
        assert saved["model_calls"] == 2
    assert len(requests) == 2
    assert {r.url.host for r in requests} == {"claude.test"}
    retry = json.loads(requests[1].content)["messages"][0]["content"]
    assert kind in retry
    assert "private-" not in retry
    assert "private" not in caplog.text
    assert "private" not in json.dumps(saved)
    stages = [r.review_diagnostic for r in caplog.records if hasattr(r, "review_diagnostic")]
    assert any(s.get("json_diagnostics", {}).get("kind") == kind for s in stages)


async def test_failed_batch_report_groups_affected_files(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, monkeypatch)
    diffs = [DiffFile(f"src/file_{i}.py", "@@ -1 +1 @@\n-old()\n+new()\n") for i in range(28)]
    gitlab = FakeGitLab("a" * 40, diffs)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: successful(r, "not-json"))
    ) as client:
        worker, _ = wire_worker(settings, client, gitlab)
        worker._queue.enqueue("failed-batch", event())
        assert await worker.run_once() == "processed"
    report = gitlab.notes[-1]
    assert "模型返回格式异常" in report
    assert "（共 28 个文件）" in report  # noqa: RUF001
    assert "失败批次：1" in report
    assert "模型返回格式异常，本次未审完" in report
    assert "- 另有 28 个文件未纳入本次自动审查，详见下方审查明细。" in report
    assert "并非确认代码存在缺陷" not in report
    assert "status=error findings=0 coverage=none" in report
    details_start = report.index("<details>")
    assert all(file.path in report[details_start:] for file in diffs)
    assert report.count("<details>") == report.count("</details>")


async def test_grouped_sensitive_paths_never_enter_prompt_or_discussion(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, monkeypatch)
    paths = ["src/token=private-token-value.txt", "src/password=private-password.txt"]
    diffs = [DiffFile(path, "@@ -0,0 +1 @@\n+safe()\n") for path in ["normal.py", *paths]]
    gitlab = FakeGitLab("a" * 40, diffs)
    requests = []

    def handle(request):
        requests.append(request)
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, _ = wire_worker(settings, client, gitlab)
        worker._queue.enqueue("sensitive-paths", event())
        assert await worker.run_once() == "processed"
    report = gitlab.notes[-1]
    # Paths are already visible in MR Changes and may be shown, but the file
    # content must still never reach the model.
    assert "敏感路径已隐藏" not in report
    assert "（共 2 个文件）" in report  # noqa: RUF001
    for path in paths:
        assert path in report
        assert all(path.encode() not in request.content for request in requests)


class ReleaseGitLab(FakeGitLab):
    async def get_merge_request(self, project_id, mr_iid):
        snapshot = await super().get_merge_request(project_id, mr_iid)
        return replace(
            snapshot,
            source_branch="dev" if mr_iid == 3 else "feature",
            target_branch="main",
        )


class RecordingCheckpointStore:
    def __init__(self, checkpoints=None) -> None:
        self.checkpoints = checkpoints or {}
        self.loaded_hashes: list[str] = []
        self.saved: list[tuple[int, dict[str, object]]] = []

    def load_review_checkpoints(self, review_key, head_sha, plan_hash):
        del review_key, head_sha
        self.loaded_hashes.append(plan_hash)
        return {index: dict(payload) for index, payload in self.checkpoints.items()}

    def save_review_checkpoint(
        self,
        review_key,
        head_sha,
        plan_hash,
        batch_index,
        result,
        **kwargs,
    ):
        del review_key, head_sha, plan_hash, kwargs
        self.saved.append((batch_index, result))
        return True


class SingleChannelReviewer:
    model_name = "review-model"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def review(self, prompt: str) -> str:
        self.calls.append(prompt)
        return '{"summary":"ok","findings":[]}'


def failed_hybrid_checkpoint(diff: DiffFile, calls: int) -> dict[str, object]:
    plan = build_review_plan([diff], DiffLimits(10, 100, 500))
    return {
        "status": "failed",
        "chunk_ids": [chunk.chunk_id for chunk in plan.batches[0].chunks],
        "channel_calls": [
            {
                "channel": "default",
                "model": "review-model",
                "fingerprint": "single-channel",
                "stage": "initial",
                "batch": 0,
                "error_code": None,
            }
            for _ in range(calls)
        ],
        "evidence_metadata": {},
        "evidence_refs": [],
        "agent_calls": {},
        "evidence_files": [],
        "context_chars": 0,
        "evidence_completion": {
            "locator_calls": 0,
            "locator_paths": [],
            "locator_test_paths": [],
            "pending_pages": [],
            "seen_pages": [],
            "complete_read_paths": [],
            "search_locator_paths": [],
            "directory_locator_paths": [],
            "directory_pending_pages": [],
        },
        "error_code": "server_error",
        "model_calls": calls,
        "stage": "initial",
        "schema_issues": [],
    }


async def test_release_checkpoint_plan_hash_uses_release_model_call_limit() -> None:
    diffs = [DiffFile("src/a.py", "@@ -1 +1 @@\n-old()\n+new()\n")]
    gitlab = ReleaseGitLab("a" * 40, diffs, target_branch="main")
    regular_limits = DiffLimits(
        10,
        100,
        500,
        max_review_batches=2,
        max_review_model_calls=2,
    )
    release_limits = DiffLimits(
        10,
        100,
        500,
        max_review_batches=2,
        max_review_model_calls=5,
    )
    store = RecordingCheckpointStore()
    coordinator = ReviewCoordinator(
        gitlab,
        SingleChannelReviewer(),
        regular_limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=store,
        release_limits=release_limits,
    )

    regular = await coordinator.review(ReviewRequest(7, 4, "a" * 40, checkpoint_key="review:7:4"))
    release = await coordinator.review(ReviewRequest(7, 3, "a" * 40, checkpoint_key="review:7:3"))

    assert regular.status == release.status == "reviewed"
    regular_hash, release_hash = store.loaded_hashes
    assert regular_hash != release_hash
    plan = build_review_plan(diffs, regular_limits)
    evidence = RepositoryEvidence(None, 7, "a" * 40, "b" * 40, target_branch="main")
    assert coordinator._checkpoint_plan_hash(
        plan, evidence=evidence
    ) != coordinator._checkpoint_plan_hash(plan, evidence=evidence, limits=release_limits)


@pytest.mark.parametrize(
    (
        "regular_limit",
        "release_limit",
        "checkpoint_calls",
        "durable_counter",
        "expected_calls",
        "budget_stopped",
    ),
    [
        (2, 5, 3, True, 1, False),
        (5, 2, 2, True, 0, True),
        (2, 5, 2, False, 1, False),
        (5, 2, 2, False, 0, True),
    ],
)
async def test_release_single_channel_checkpoint_and_budget_use_release_limit(
    regular_limit,
    release_limit,
    checkpoint_calls,
    durable_counter,
    expected_calls,
    budget_stopped,
) -> None:
    diff = DiffFile("src/a.py", "@@ -1 +1 @@\n-old()\n+new()\n")
    gitlab = ReleaseGitLab("a" * 40, [diff], target_branch="main")
    regular_limits = DiffLimits(
        10,
        100,
        500,
        max_review_batches=2,
        max_review_model_calls=regular_limit,
    )
    release_limits = DiffLimits(
        10,
        100,
        500,
        max_review_batches=2,
        max_review_model_calls=release_limit,
    )
    store = RecordingCheckpointStore({0: failed_hybrid_checkpoint(diff, checkpoint_calls)})
    model = SingleChannelReviewer()
    coordinator = ReviewCoordinator(
        gitlab,
        model,
        regular_limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=store,
        release_limits=release_limits,
    )
    request = ReviewRequest(7, 3, "a" * 40, checkpoint_key="review:7:3")
    if durable_counter:
        request = replace(request, model_call_count=lambda: checkpoint_calls)

    result = await coordinator.review(request)

    assert result.status == "reviewed"
    assert len(model.calls) == expected_calls
    assert ("超出模型调用预算" in gitlab.notes[-1]) is budget_stopped
    if not budget_stopped:
        assert store.saved[-1][1]["model_calls"] == checkpoint_calls + 1


@pytest.mark.parametrize("file_count", [221, 231])
async def test_release_profile_covers_large_mr_without_changing_regular_limits(
    tmp_path, monkeypatch, file_count
):
    settings = settings_for(tmp_path, monkeypatch)
    diffs = [
        DiffFile(f"src/file_{i}.py", "@@ -1 +1 @@\n-old()\n+new()\n") for i in range(file_count)
    ]
    gitlab = ReleaseGitLab("a" * 40, diffs, target_branch="main")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: successful(r))) as client:
        worker, _ = wire_worker(settings, client, gitlab)
        # 同一装配下交错执行；不同 MR 不能共用被修改的 limits。
        results = await asyncio.gather(
            worker._coordinator.review(ReviewRequest(7, 3, "a" * 40)),
            worker._coordinator.review(ReviewRequest(7, 4, "a" * 40)),
        )
    assert [r.gate_status for r in results] == ["passed", "conditional"]
    assert settings.release_max_files == 300
    assert settings.release_max_review_batches == 8
    assert settings.max_files == 200
    assert settings.max_review_batches == 4
    assert settings.max_review_model_calls == 24
    assert worker._coordinator._limits.max_files == 200


@pytest.mark.parametrize(
    "field,value", [("release_max_files", 0), ("release_max_review_batches", 0)]
)
def test_invalid_release_limits_rejected(tmp_path, monkeypatch, field, value):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        settings_for(tmp_path, monkeypatch, **{field: value})


def test_release_limits_environment_is_independent(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_REVIEW_RELEASE_MAX_FILES", "400")
    monkeypatch.setenv("AI_REVIEW_RELEASE_MAX_REVIEW_BATCHES", "6")
    settings = settings_for(tmp_path, monkeypatch)
    assert (settings.release_max_files, settings.release_max_review_batches) == (400, 6)
    assert (settings.max_files, settings.max_review_batches, settings.max_review_model_calls) == (
        200,
        4,
        24,
    )


@pytest.mark.parametrize("mode", ["hybrid", "agent"])
async def test_release_file_expansion_applies_to_hybrid_only(tmp_path, monkeypatch, mode):
    settings = settings_for(
        tmp_path,
        monkeypatch,
        max_files=1,
        release_max_files=2,
        review_mode=mode,
    )
    gitlab = ReleaseGitLab(
        "a" * 40,
        [DiffFile(f"file{i}.py", "@@ -1 +1 @@\n-old()\n+new()\n") for i in range(2)],
        target_branch="main",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(successful)) as client:
        worker, _ = wire_worker(settings, client, gitlab)
        result = await worker._coordinator.review(ReviewRequest(7, 3, "a" * 40))
    assert result.gate_status == ("passed" if mode == "hybrid" else "conditional")


@pytest.mark.parametrize("source", [None, "feature", "dev"])
@pytest.mark.parametrize("target", ["dev", "main"])
async def test_release_profile_requires_verified_source_and_target(
    tmp_path, monkeypatch, source, target
):
    settings = settings_for(tmp_path, monkeypatch, max_files=1, release_max_files=2)

    class GitLab(FakeGitLab):
        async def get_merge_request(self, *args):
            return replace(await super().get_merge_request(*args), source_branch=source)

    gitlab = GitLab(
        "a" * 40,
        [DiffFile(f"file{i}.py", "@@ -1 +1 @@\n-old()\n+new()\n") for i in range(2)],
        target_branch=target,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(successful)) as client:
        worker, _ = wire_worker(settings, client, gitlab)
        result = await worker._coordinator.review(ReviewRequest(7, 3, "a" * 40))
    expected = "passed" if (source, target) == ("dev", "main") else "conditional"
    assert result.gate_status == expected


async def test_release_metadata_uses_release_file_budget(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, monkeypatch, max_files=1, release_max_files=9)
    paths = [f"empty{i}.txt" for i in range(12)]
    gitlab = ReleaseGitLab(
        "a" * 40,
        [DiffFile(p, "", new_file=True) for p in paths],
        file_sizes={(p, "a" * 40): 0 for p in paths},
        file_size_delay=0.001,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(successful)) as client:
        worker, _ = wire_worker(settings, client, gitlab)
        result = await worker._coordinator.review(ReviewRequest(7, 3, "a" * 40))
    assert result.gate_status == "conditional"
    assert len(gitlab.file_size_requests) == 9
    assert gitlab.max_active_file_size_requests == 8
    assert "没有可审查的文本 Diff" in gitlab.notes[-1]
    assert "0 字节空文件" in gitlab.notes[-1]


@pytest.mark.parametrize("source", [False, 123, "", []])
async def test_source_branch_metadata_rejects_invalid_values(source):
    payload = dict(
        sha="a" * 40, state="opened", draft=False, target_branch="main", source_branch=source
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))
    ) as client:
        gitlab = GitLabClient(
            base_url="https://git.test", token="secret", reviewer_user_id=1, http_client=client
        )
        with pytest.raises(ValueError, match="invalid MR metadata"):
            await gitlab.get_merge_request(7, 3)


async def test_targeted_format_retry_accepts_only_new_valid_response(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, monkeypatch)
    sequence = ["not-json", "```json\n" + RESULT + "\n```"]
    requests = []

    def handle(request):
        requests.append(request)
        return successful(request, sequence.pop(0))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("fixed-json", event())
        assert await worker.run_once() == "processed"
        assert gitlab.published[-1][0] == "passed"
        saved = checkpoints(worker._queue)[0]
        assert saved["model_calls"] == len(requests) == 2
    prompt = json.loads(requests[-1].content)["messages"][0]["content"]
    assert "json_invalid" in prompt
    assert all(r.url.host == "claude.test" for r in requests)


def test_grouped_report_neutralizes_untrusted_paths():
    from ai_reviewer.review import _render_skipped_groups

    paths = ["safe.py", "</details>\n/merge\n@all", "[click](https://evil.test)"]
    report = "\n".join(_render_skipped_groups(tuple((p, "file_limit") for p in paths)))
    assert report.count("</details>") == 1
    assert "\n/merge" not in report
    assert "@all" not in report
    assert "https://" not in report
    assert "（共 3 个文件）" in report  # noqa: RUF001


async def test_release_batch_expansion_does_not_reset_persistent_call_budget(tmp_path, monkeypatch):
    settings = settings_for(
        tmp_path,
        monkeypatch,
        max_files=1,
        release_max_files=5,
        release_max_review_batches=2,
        max_total_chars=1000,
        max_review_model_calls=2,
    )
    gitlab = ReleaseGitLab(
        "a" * 40,
        [DiffFile(f"file{i}.py", "@@ -0,0 +1 @@\n+" + "x" * 800 + "\n") for i in range(5)],
    )
    requests = []

    def handle(request):
        requests.append(request)
        return successful(request)

    payload = json.loads(event())
    payload["object_attributes"]["target_branch"] = "main"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, _ = wire_worker(settings, client, gitlab)
        worker._queue.enqueue("before", json.dumps(payload).encode())
        assert await worker.run_once() == "processed"
        assert "超出大型 MR 审查批次数量上限" in gitlab.notes[-1]
        # 扩大批次选择并重建 worker，已完成批次恢复，原 MR/SHA 的两次额度仍已耗尽。
        expanded = settings.model_copy(update={"release_max_review_batches": 5})
        worker, _ = wire_worker(expanded, client, gitlab)
        worker._queue.enqueue("after", json.dumps(payload).encode())
        assert await worker.run_once() == "processed"
        assert "超出模型调用预算" in gitlab.notes[-1]
        assert "coverage=partial" in gitlab.notes[-1]
        assert "已审 2/5 个文件" in gitlab.notes[-1]
        with worker._queue._connect() as db:
            calls = db.execute("SELECT model_calls FROM review_budgets").fetchone()[0]
        assert calls == len(requests) == 2
