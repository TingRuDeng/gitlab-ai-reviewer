import asyncio
import json
import sqlite3

import httpx
import pytest
from test_review import CandidateIsolationModel, FakeGitLab, RepositoryFixture, _isolation_finding

import ai_reviewer.diffing as diffing
import ai_reviewer.review as review_module
from ai_reviewer.gitlab import MergeRequestSnapshot
from ai_reviewer.model import AgentTurn, ModelResponseError
from ai_reviewer.queue import SQLiteQueue
from ai_reviewer.review import (
    Finding,
    ModelReview,
    ReviewCoordinator,
    ReviewRequest,
    _dedupe_findings_with_truncation,
    _render_review,
    _render_skipped,
)
from ai_reviewer.worker import ReviewWorker


class KeepStageTwo:
    async def review_turn(self, messages, *, tools):
        del tools
        if isinstance(getattr(self, "calls", None), list):
            self.calls.append(messages[0]["content"])
        prompt = json.loads(messages[0]["content"])
        diff_ids = [value["evidence_id"] for value in prompt["diff_evidence"]]
        decisions = [
            {
                "candidate_id": candidate["candidate_id"],
                "decision": "keep",
                "evidence_ids": diff_ids[:1],
            }
            for candidate in prompt.get("candidate_review", [])
        ]
        text = json.dumps({"summary": "复核。", "findings": [], "candidate_decisions": decisions})
        return AgentTurn(text, "end_turn", ())


def _build_plan(files, *, per_file=80, total=120):
    build_review_plan = getattr(diffing, "build_review_plan", None)
    assert callable(build_review_plan), "large-review planner is not available"
    return build_review_plan(
        files,
        diffing.DiffLimits(
            max_files=10,
            max_chars_per_file=per_file,
            max_total_chars=total,
        ),
    )


def test_large_hunk_is_split_without_dropping_any_added_line() -> None:
    diff = "@@ -1,0 +1,8 @@\n" + "".join(f"+line-{line}\n" for line in range(1, 9))

    plan = _build_plan([diffing.DiffFile(path="src/large.py", diff=diff)], per_file=48, total=90)

    assert plan.truncated is False
    assert plan.skipped == ()
    assert len(plan.plan_hash) == 64
    assert plan.total_chunks > 1
    assert len(plan.batches) > 1
    rendered = "\n".join(batch.input.text for batch in plan.batches)
    for line in range(1, 9):
        assert f"+line-{line}" in rendered
    visible_lines = set().union(*(batch.input.visible_added_lines[0][1] for batch in plan.batches))
    assert visible_lines == set(range(1, 9))


def test_large_file_segments_interleave_by_segment_ordinal() -> None:
    def file_diff(prefix: str) -> str:
        return f"@@ -1,0 +1,1 @@\n+{prefix}-one\n@@ -10,0 +10,1 @@\n+{prefix}-two\n"

    plan = _build_plan(
        [
            diffing.DiffFile(path="src/a.py", diff=file_diff("a")),
            diffing.DiffFile(path="src/b.py", diff=file_diff("b")),
        ],
        per_file=45,
        total=65,
    )

    batch_paths = [batch.input.included_paths for batch in plan.batches]
    assert batch_paths[:4] == [("src/a.py",), ("src/b.py",), ("src/a.py",), ("src/b.py",)]
    assert plan.truncated is False
    assert plan.skipped == ()


def test_ordinary_file_chunks_stay_in_one_segment_and_batch() -> None:
    def file_diff(prefix: str) -> str:
        return "@@ -0,0 +1,4 @@\n" + "".join(
            f"+{prefix}-{index}-" + "x" * 20 + "\n" for index in range(4)
        )

    limits = diffing.DiffLimits(
        max_files=10,
        max_chars_per_file=90,
        max_total_chars=250,
        max_review_batches=10,
    )
    plan = diffing.build_review_plan(
        [
            diffing.DiffFile(path="src/a.py", diff=file_diff("a")),
            diffing.DiffFile(path="src/b.py", diff=file_diff("b")),
        ],
        limits,
    )

    assert [[chunk.path for chunk in batch.chunks] for batch in plan.batches] == [
        ["src/a.py", "src/a.py"],
        ["src/b.py", "src/b.py"],
    ]
    assert plan.skipped == ()
    assert plan.truncated is False


def test_oversized_file_splits_into_contiguous_segments_without_delaying_other_files() -> None:
    def file_diff(prefix: str, count: int, pad: int) -> str:
        lines = "".join(f"+{prefix}-{index}-" + "x" * pad + "\n" for index in range(count))
        return f"@@ -0,0 +1,{count} @@\n" + lines

    limits = diffing.DiffLimits(
        max_files=10,
        max_chars_per_file=120,
        max_total_chars=260,
        max_review_batches=10,
    )
    huge = diffing.DiffFile(path="src/a_huge.py", diff=file_diff("huge", 12, 25))
    later = diffing.DiffFile(path="src/z_later.py", diff=file_diff("later", 1, 5))
    single = diffing.build_review_plan([huge], limits)

    plan = diffing.build_review_plan([huge, later], limits)

    assert plan.skipped == ()
    assert plan.truncated is False
    assert plan.batches[0].input.included_paths == ("src/a_huge.py", "src/z_later.py")
    huge_batches = [
        batch.index
        for batch in plan.batches
        if any(chunk.path == "src/a_huge.py" for chunk in batch.chunks)
    ]
    later_batches = [
        batch.index
        for batch in plan.batches
        if any(chunk.path == "src/z_later.py" for chunk in batch.chunks)
    ]
    assert len(huge_batches) > 1
    assert later_batches == [0]
    assert later_batches[0] < huge_batches[1]
    assert (
        tuple(
            chunk.chunk_id
            for batch in plan.batches
            for chunk in batch.chunks
            if chunk.path == "src/a_huge.py"
        )
        == single.all_chunk_ids
    )
    assert plan.total_chunks == sum(len(batch.chunks) for batch in plan.batches)


def test_unsplittable_diff_line_is_explicitly_omitted() -> None:
    diff = "@@ -1,0 +1,2 @@\n+" + "X" * 200 + "\n+safe\n"

    plan = _build_plan(
        [diffing.DiffFile(path="src/long-line.py", diff=diff)],
        per_file=40,
        total=500,
    )

    assert plan.truncated is True
    assert plan.total_chunks == 2
    assert len(plan.batches) == 1
    assert plan.batches[0].input.visible_added_lines == (("src/long-line.py", frozenset({2})),)
    assert plan.skipped == (("src/long-line.py", "chunk_limit"),)


def test_oversize_line_is_bounded_before_redaction_and_fails_closed(monkeypatch) -> None:
    original_redactor = diffing._redact_secrets
    observed_line_limits: list[int | None] = []

    def record_redaction(value: str, **kwargs):
        observed_line_limits.append(kwargs.get("max_line_chars"))
        return original_redactor(value, **kwargs)

    monkeypatch.setattr(diffing, "_redact_secrets", record_redaction)
    diff = (
        "@@ -1,0 +1,3 @@\n+"
        + "a-" * 4_096
        + 'PASSWORD="start\n'
        + "+continued-secret\n"
        + "+safe\n"
    )

    plan = _build_plan(
        [diffing.DiffFile(path="src/adversarial.py", diff=diff)],
        per_file=1_000,
        total=2_000,
    )

    rendered = "\n".join(batch.input.text for batch in plan.batches)
    assert observed_line_limits == [1_000]
    assert "continued-secret" not in rendered
    assert "a-a-a-" not in rendered
    assert plan.truncated is True
    assert plan.skipped == (("src/adversarial.py", "chunk_limit"),)
    assert plan.redacted_paths == ("src/adversarial.py",)


def test_oversize_line_fail_closed_state_crosses_hunk_boundaries() -> None:
    diff = (
        "@@ -1,0 +1,1 @@\n+"
        + "a-" * 1_000
        + 'PASSWORD="start\n'
        + "@@ -10,0 +10,1 @@\n"
        + "+next-hunk-secret\n"
    )

    plan = _build_plan(
        [diffing.DiffFile(path="src/adversarial.py", diff=diff)],
        per_file=500,
        total=1_000,
    )

    rendered = "\n".join(batch.input.text for batch in plan.batches)
    assert "next-hunk-secret" not in rendered
    assert plan.truncated is True
    assert plan.skipped == (("src/adversarial.py", "chunk_limit"),)


def test_plan_hash_includes_omitted_chunk_fingerprints() -> None:
    limits = diffing.DiffLimits(
        max_files=10,
        max_chars_per_file=1_000,
        max_total_chars=10,
        max_review_batches=2,
    )
    first = diffing.build_review_plan(
        [diffing.DiffFile(path="src/oversized.py", diff="@@ -0,0 +1 @@\n+" + "A" * 200)],
        limits,
    )
    second = diffing.build_review_plan(
        [diffing.DiffFile(path="src/oversized.py", diff="@@ -0,0 +1 @@\n+" + "B" * 200)],
        limits,
    )

    assert first.batches == ()
    assert second.batches == ()
    assert first.skipped == second.skipped == (("src/oversized.py", "chunk_limit"),)
    assert first.plan_hash != second.plan_hash


def test_checkpoint_hash_is_bound_to_the_active_model_contract() -> None:
    plan = _build_plan(
        [diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")],
        per_file=100,
        total=200,
    )
    first = ReviewCoordinator(
        object(),
        object(),
        diffing.DiffLimits(10, 100, 200, max_review_batches=2),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev"}),
        checkpoint_context="relay-a|model-a|chat_completions",
    )
    second = ReviewCoordinator(
        object(),
        object(),
        diffing.DiffLimits(10, 100, 200, max_review_batches=2),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev"}),
        checkpoint_context="relay-b|model-a|chat_completions",
    )

    assert first._checkpoint_plan_hash(plan) != second._checkpoint_plan_hash(plan)


def test_hybrid_checkpoint_hash_includes_stage_two_minimum_confidence(monkeypatch) -> None:
    import ai_reviewer.review as review_module

    plan = _build_plan(
        [diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")],
        per_file=100,
        total=200,
    )
    runner = ReviewCoordinator(
        object(),
        object(),
        diffing.DiffLimits(10, 100, 200, max_review_batches=2),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev"}),
        review_mode="hybrid",
    )

    first = runner._checkpoint_plan_hash(plan)
    monkeypatch.setattr(review_module, "_HYBRID_STAGE2_MIN_FINDING_CONFIDENCE", 0.7)
    second = runner._checkpoint_plan_hash(plan)

    assert first != second


def test_unstructured_diff_is_not_claimed_as_complete_review() -> None:
    plan = _build_plan(
        [diffing.DiffFile(path="assets/image.bin", diff="Binary files differ")],
        per_file=100,
        total=500,
    )

    assert plan.batches == ()
    assert plan.skipped == (("assets/image.bin", "non_text_diff"),)


def test_binary_asset_tail_cannot_pollute_chunk_ids_or_file_limit() -> None:
    code = diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")
    binary = diffing.DiffFile(
        path="assets/logo.png",
        diff="Binary files a/assets/logo.png and b/assets/logo.png differ\n",
        a_mode="100644",
        b_mode="100644",
    )
    limits = diffing.DiffLimits(max_files=1, max_chars_per_file=100, max_total_chars=500)

    plan = diffing.build_review_plan([code, binary], limits)
    code_only = diffing.build_review_plan([code], limits)

    assert plan.eligible_paths == ("src/a.py",)
    assert plan.skipped == (("assets/logo.png", "binary_asset"),)
    assert plan.truncated is False
    assert "file_limit" not in {reason for _, reason in plan.skipped}
    assert plan.all_chunk_ids == code_only.all_chunk_ids
    assert tuple(chunk.path for batch in plan.batches for chunk in batch.chunks) == ("src/a.py",)


def test_binary_asset_with_real_text_hunk_is_planned_for_review() -> None:
    path = "locale/en/LC_MESSAGES/messages.mo"
    plan = _build_plan(
        [diffing.DiffFile(path=path, diff="@@ -1 +1 @@\n-old\n+new")],
        per_file=100,
        total=500,
    )

    assert plan.eligible_paths == (path,)
    assert plan.skipped == ()
    assert [(chunk.path, chunk.diff) for batch in plan.batches for chunk in batch.chunks] == [
        (path, "@@ -1 +1 @@\n-old\n+new")
    ]


def test_binary_asset_without_text_hunk_is_excluded_for_both_diff_shapes() -> None:
    for diff in ("", "Binary files a/font.woff2 and b/font.woff2 differ\n"):
        plan = _build_plan(
            [
                diffing.DiffFile(
                    path="assets/font.woff2",
                    diff=diff,
                    a_mode="100644",
                    b_mode="100644",
                )
            ],
            per_file=100,
            total=500,
        )
        assert plan.batches == ()
        assert plan.skipped == (("assets/font.woff2", "binary_asset"),)


def test_confirmed_zero_byte_file_is_classified_separately() -> None:
    plan = _build_plan(
        [diffing.DiffFile(path="empty.txt", diff="", is_zero_byte=True)],
        per_file=100,
        total=500,
    )

    assert plan.batches == ()
    assert plan.skipped == (("empty.txt", "empty_file"),)


def test_findings_at_the_same_location_are_deduplicated_across_batches() -> None:
    findings = [
        Finding(
            severity="P2",
            path="src/a.py",
            line=10,
            title="同一问题 (第一批)",
            body="第一批证据",
            confidence=0.88,
        ),
        Finding(
            severity="P2",
            path="src/a.py",
            line=10,
            title="同一问题 (第二批)",
            body="第二批证据更完整",
            confidence=0.96,
        ),
    ]

    result = _dedupe_findings_with_truncation(findings)[0]

    assert result == [findings[1]]


def test_finding_display_limit_is_explicitly_reported() -> None:
    findings = [
        Finding(
            severity="P2",
            path="src/a.py",
            line=line,
            title=f"问题 {line}",
            body="需要人工确认",
            confidence=0.95,
        )
        for line in range(1, 12)
    ]
    displayed, truncated = _dedupe_findings_with_truncation(findings)
    coverage = diffing.ReviewInput(
        text="",
        included_paths=("src/a.py",),
        skipped=(),
        truncated=False,
        redacted_paths=(),
        visible_added_lines=(("src/a.py", frozenset(range(1, 12))),),
        total_chunks=1,
        reviewed_chunks=1,
        findings_truncated=truncated,
    )

    published = _render_review(
        ModelReview(summary="发现多个问题", findings=displayed),
        coverage,
        "a" * 40,
    )

    assert truncated is True
    assert published.status == "conditional"
    assert "coverage=partial findings_truncated=true" in published.body
    details = "\n\n".join(published.detail_sections)
    assert "结果展示限制" in details
    assert "前 10 条" in details


def test_schema_failure_messages_distinguish_initial_and_semantic_stages() -> None:
    initial = _render_skipped("src/a.py", "invalid_model_schema")
    semantic = _render_skipped("src/a.py", "invalid_semantic_model_schema")

    assert "模型返回格式异常" in initial
    assert "模型复核返回格式异常" in semantic


def test_oversized_ignored_lockfile_is_an_expected_exclusion() -> None:
    plan = _build_plan(
        [diffing.DiffFile(path="ui/yarn.lock", diff="", too_large=True)],
    )

    assert plan.skipped == (("ui/yarn.lock", "ignored_path"),)
    assert plan.truncated is False


@pytest.mark.asyncio
async def test_coordinator_reviews_every_planned_batch_and_aggregates_findings() -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            diff = "@@ -1,0 +1,8 @@\n" + "".join(f"+line-{line}\n" for line in range(1, 9))
            return [
                diffing.DiffFile(path="src/large.py", diff=diff),
                diffing.DiffFile(path="ui/yarn.lock", diff="", too_large=True),
            ]

        async def begin_review(self, *args, **kwargs) -> bool:
            lease_guard = kwargs.get("lease_guard")
            if lease_guard is not None:
                lease_guard()
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            lease_guard = kwargs.get("lease_guard")
            if lease_guard is not None:
                lease_guard()
            self.notes.append(args[4])
            return True

    class Model(KeepStageTwo):
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def review(self, prompt: str) -> str:
            self.calls.append(prompt)
            line = next(
                int(candidate) for candidate in range(1, 9) if f"+line-{candidate}" in prompt
            )
            return (
                '{"summary":"batch reviewed","findings":['
                f'{{"severity":"P2","path":"src/large.py","line":{line},'
                '"title":"batch finding","body":"inspect","confidence":0.95}]}'
            )

    gitlab = GitLab()
    model = Model()
    limits = diffing.DiffLimits(
        max_files=10,
        max_chars_per_file=48,
        max_total_chars=90,
        max_review_batches=3,
    )
    coordinator = ReviewCoordinator(
        gitlab,
        model,
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    result = await coordinator.review(ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40))

    assert result.status == "reviewed"
    assert result.gate_status == "conditional"
    assert len(model.calls) == 4
    assert "+line-1" in model.calls[0]
    assert "+line-8" in model.calls[-1]
    assert "coverage=complete" in gitlab.notes[0]
    assert "依赖锁文件或构建产物" in gitlab.notes[0]
    assert "batch finding" in gitlab.notes[0]


@pytest.mark.asyncio
async def test_low_confidence_finding_does_not_consume_semantic_verification_budget() -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            return [diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class Model(KeepStageTwo):
        def __init__(self) -> None:
            self.calls = 0

        async def review(self, prompt: str) -> str:
            del prompt
            self.calls += 1
            if self.calls > 1:
                raise AssertionError("a non-publishable finding must not be semantically verified")
            return (
                '{"summary":"低置信候选。","findings":['
                '{"severity":"P3","path":"src/a.py","line":1,'
                '"line_type":"added","title":"低置信问题",'
                '"body":"证据不足。","confidence":0.59}]}'
            )

    gitlab = GitLab()
    model = Model()
    coordinator = ReviewCoordinator(
        gitlab,
        model,
        diffing.DiffLimits(10, 1_000, 5_000, max_review_batches=8),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    result = await coordinator.review(ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40))

    assert result.gate_status == "passed"
    assert model.calls == 1
    assert "1 次调用" in gitlab.notes[0]


@pytest.mark.asyncio
async def test_batch_limit_is_reported_as_partial_instead_of_passed() -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            diff = "@@ -1,0 +1,8 @@\n" + "".join(f"+line-{line}\n" for line in range(1, 9))
            return [diffing.DiffFile(path="src/large.py", diff=diff)]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class Model(KeepStageTwo):
        calls: list[str]

        def __init__(self) -> None:
            self.calls = []

        async def review(self, prompt: str) -> str:
            self.calls.append(prompt)
            return '{"summary":"partial","findings":[]}'

    gitlab = GitLab()
    model = Model()
    coordinator = ReviewCoordinator(
        gitlab,
        model,
        diffing.DiffLimits(10, 40, 90, max_review_batches=2),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    result = await coordinator.review(ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40))

    assert result.gate_status == "conditional"
    assert len(model.calls) == 2
    assert "coverage=partial" in gitlab.notes[0]
    assert "批次数量上限" in gitlab.notes[0]


@pytest.mark.asyncio
async def test_expected_exclusions_stay_complete_in_batched_mode() -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            return [
                diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe"),
                diffing.DiffFile(path="yarn.lock", diff="lock change"),
            ]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class Model(KeepStageTwo):
        async def review(self, prompt: str) -> str:
            del prompt
            return '{"summary":"ok","findings":[]}'

    gitlab = GitLab()
    coordinator = ReviewCoordinator(
        gitlab,
        Model(),
        diffing.DiffLimits(10, 40, 90, max_review_batches=2),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    result = await coordinator.review(ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40))

    assert result.gate_status == "passed"
    assert "coverage=complete" in gitlab.notes[0]
    assert "覆盖范围不完整" not in gitlab.notes[0]
    assert "yarn.lock：依赖锁文件或构建产物" in gitlab.notes[0]


@pytest.mark.asyncio
async def test_completed_batches_resume_after_a_process_cancellation(tmp_path) -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            diff = "@@ -1,0 +1,8 @@\n" + "".join(f"+line-{line}\n" for line in range(1, 9))
            return [diffing.DiffFile(path="src/large.py", diff=diff)]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class Model(KeepStageTwo):
        def __init__(self) -> None:
            self.calls: list[str] = []
            self.cancel_second_call = True

        async def review(self, prompt: str) -> str:
            self.calls.append(prompt)
            if self.cancel_second_call and len(self.calls) == 3:
                self.cancel_second_call = False
                raise asyncio.CancelledError()
            line = next(
                int(candidate) for candidate in range(1, 9) if f"+line-{candidate}" in prompt
            )
            return (
                '{"summary":"resumed batch","findings":['
                f'{{"severity":"P2","path":"src/large.py","line":{line},'
                '"title":"resumed finding","body":"inspect","confidence":0.95}]}'
            )

    gitlab = GitLab()
    model = Model()
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    limits = diffing.DiffLimits(
        10,
        40,
        90,
        max_review_batches=3,
        max_review_model_calls=12,
    )

    def coordinator() -> ReviewCoordinator:
        return ReviewCoordinator(
            gitlab,
            model,
            limits,
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev", "main"}),
            checkpoint_store=queue,
        )

    request = ReviewRequest(
        project_id=7,
        mr_iid=3,
        head_sha="a" * 40,
        checkpoint_key="review:7:3",
    )
    with pytest.raises(asyncio.CancelledError):
        await coordinator().review(request)

    first_run_calls = len(model.calls)
    assert first_run_calls == 3
    with sqlite3.connect(tmp_path / "reviewer.db") as connection:
        checkpoint_values = [
            json.loads(raw)
            for (raw,) in connection.execute(
                "SELECT result_json FROM review_checkpoints ORDER BY batch_index"
            )
        ]
    assert checkpoint_values[0]["model_calls"] == 2

    result = await coordinator().review(
        ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40, checkpoint_key="review:7:3")
    )

    assert result.status == "reviewed"
    assert result.gate_status == "conditional"
    assert len(model.calls) == first_run_calls + 4
    assert len(gitlab.notes) == 1
    assert "coverage=complete" in gitlab.notes[0]
    # The cancelled call did not produce a reusable checkpoint; the final
    # result accounts for two verified calls in each of the three completed batches.
    assert "6 次调用" in gitlab.notes[0]


@pytest.mark.asyncio
async def test_checkpoint_resume_keeps_schema_valid_text_without_recalling_model(tmp_path) -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            return [diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class Model(KeepStageTwo):
        def __init__(self, response: str | None) -> None:
            self.response = response
            self.calls = 0

        async def review(self, prompt: str) -> str:
            del prompt
            self.calls += 1
            if self.response is None:
                raise AssertionError("a valid checkpoint should avoid a model call")
            return self.response

    response = json.dumps(
        {
            "summary": "_" * 4_000,
            "findings": [
                {
                    "severity": "P2",
                    "path": "src/a.py",
                    "line": 1,
                    "title": "_" * 200,
                    "body": "@" * 2_000,
                    "confidence": 0.95,
                }
            ],
        }
    )
    gitlab = GitLab()
    first_model = Model(response)
    second_model = Model(None)
    limits = diffing.DiffLimits(10, 100, 500, max_review_batches=2)
    queue = SQLiteQueue(tmp_path / "reviewer.db")

    request = ReviewRequest(
        project_id=7,
        mr_iid=3,
        head_sha="a" * 40,
        checkpoint_key="review:7:3",
    )
    first = ReviewCoordinator(
        gitlab,
        first_model,
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=queue,
    )
    second = ReviewCoordinator(
        gitlab,
        second_model,
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=queue,
    )

    assert (await first.review(request)).status == "reviewed"
    assert first_model.calls == 1
    assert (await second.review(request)).status == "reviewed"
    assert second_model.calls == 0


async def _assert_previous_version_checkpoint_is_not_reused(
    tmp_path, monkeypatch, attribute, previous_version
) -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            return [diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class Model(KeepStageTwo):
        def __init__(self) -> None:
            self.calls = 0

        async def review(self, prompt: str) -> str:
            del prompt
            self.calls += 1
            return json.dumps(
                {
                    "summary": "reviewed",
                    "findings": [
                        {
                            "severity": "P2",
                            "path": "src/a.py",
                            "line": 1,
                            "title": "finding",
                            "body": "inspect",
                            "confidence": 0.95,
                        }
                    ],
                }
            )

    limits = diffing.DiffLimits(10, 100, 500, max_review_batches=2)
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    request = ReviewRequest(
        project_id=7,
        mr_iid=3,
        head_sha="a" * 40,
        checkpoint_key="review:7:3",
    )
    gitlab = GitLab()
    old_model = Model()
    new_model = Model()
    old = ReviewCoordinator(
        gitlab,
        old_model,
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev"}),
        checkpoint_store=queue,
    )
    current = ReviewCoordinator(
        gitlab,
        new_model,
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev"}),
        checkpoint_store=queue,
    )

    with monkeypatch.context() as patch:
        patch.setattr(review_module, attribute, previous_version)
        assert (await old.review(request)).status == "reviewed"
    assert old_model.calls == 1
    assert (await current.review(request)).status == "reviewed"
    assert new_model.calls == 1


@pytest.mark.parametrize(
    ("attribute", "previous_version"),
    [
        # 模拟上一版契约/策略；拆分字面量避免版本扫描把测试样例当成现存引用。
        ("_CHECKPOINT_CONTEXT_VERSION", "review-contract-v" + "21"),
        ("_CHECKPOINT_CONTEXT_VERSION", "review-contract-v" + "24"),
        ("EVIDENCE_POLICY", "repository-evidence-v" + "8"),
    ],
)
@pytest.mark.asyncio
async def test_successful_checkpoint_from_previous_version_is_not_reused(
    tmp_path, monkeypatch, attribute, previous_version
) -> None:
    await _assert_previous_version_checkpoint_is_not_reused(
        tmp_path, monkeypatch, attribute, previous_version
    )


@pytest.mark.asyncio
async def test_previous_review_contract_checkpoint_is_not_reused_after_upgrade(
    tmp_path, monkeypatch
) -> None:
    await _assert_previous_version_checkpoint_is_not_reused(
        tmp_path,
        monkeypatch,
        "_CHECKPOINT_CONTEXT_VERSION",
        "review-contract-v" + "21",
    )


@pytest.mark.asyncio
async def test_checkpoint_fence_rechecks_lease_before_returning_stale() -> None:
    class GitLab(RepositoryFixture):
        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            return [diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            raise AssertionError("a lost lease must not publish the aggregate")

    class Model(KeepStageTwo):
        async def review(self, prompt: str) -> str:
            del prompt
            return '{"summary":"ok","findings":[]}'

    class Store:
        def load_review_checkpoints(self, review_key, head_sha, plan_hash):
            del review_key, head_sha, plan_hash
            return {}

        def save_review_checkpoint(self, *args, **kwargs):
            nonlocal lease_lost
            del args, kwargs
            lease_lost = True
            return None

    lease_lost = False

    def lease_guard() -> None:
        if lease_lost:
            raise RuntimeError("lease lost")

    coordinator = ReviewCoordinator(
        GitLab(),
        Model(),
        diffing.DiffLimits(10, 40, 90, max_review_batches=2),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=Store(),
    )
    request = ReviewRequest(
        project_id=7,
        mr_iid=3,
        head_sha="a" * 40,
        lease_guard=lease_guard,
        checkpoint_key="review:7:3",
    )

    with pytest.raises(RuntimeError, match="lease lost"):
        await coordinator.review(request)


@pytest.mark.asyncio
async def test_checkpoint_is_not_saved_after_head_changes_during_model_call() -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.current_sha = "a" * 40
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha=self.current_sha,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            return [diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class Store:
        def __init__(self) -> None:
            self.saved = 0

        def load_review_checkpoints(self, review_key, head_sha, plan_hash):
            del review_key, head_sha, plan_hash
            return {}

        def save_review_checkpoint(self, *args, **kwargs):
            del args, kwargs
            self.saved += 1
            return True

    gitlab = GitLab()
    store = Store()

    class Model(KeepStageTwo):
        async def review(self, prompt: str) -> str:
            del prompt
            gitlab.current_sha = "b" * 40
            return '{"summary":"ok","findings":[]}'

    coordinator = ReviewCoordinator(
        gitlab,
        Model(),
        diffing.DiffLimits(10, 100, 500, max_review_batches=2),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=store,
    )
    request = ReviewRequest(
        project_id=7,
        mr_iid=3,
        head_sha="a" * 40,
        checkpoint_key="review:7:3",
    )

    result = await coordinator.review(request)

    assert result.status == "stale"
    assert store.saved == 0
    assert gitlab.notes == []


@pytest.mark.asyncio
async def test_failed_batch_publishes_error_gate_and_never_claims_complete() -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            diff = "@@ -1,0 +1,8 @@\n" + "".join(f"+line-{line}\n" for line in range(1, 9))
            return [diffing.DiffFile(path="src/large.py", diff=diff)]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class Model(KeepStageTwo):
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def review(self, prompt: str) -> str:
            self.calls.append(prompt)
            if "+line-5" in prompt:
                raise ValueError("provider failure")
            return '{"summary":"ok","findings":[]}'

    gitlab = GitLab()
    model = Model()
    coordinator = ReviewCoordinator(
        gitlab,
        model,
        diffing.DiffLimits(10, 40, 90, max_review_batches=3),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    result = await coordinator.review(ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40))

    assert result.gate_status == "error"
    assert len(model.calls) == 3
    assert "status=error" in gitlab.notes[0]
    assert "coverage=partial" in gitlab.notes[0]
    assert "模型调用失败" in gitlab.notes[0]
    assert "| 审查范围 |" in gitlab.notes[0]
    assert "覆盖范围不完整" in gitlab.notes[0]
    assert "失败批次：1" in gitlab.notes[0]
    assert "coverage=complete" not in gitlab.notes[0]
    assert "provider failure" not in gitlab.notes[0]


@pytest.mark.asyncio
async def test_global_model_call_budget_stops_new_batches_without_extra_calls() -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            diff = "@@ -1,0 +1,8 @@\n" + "".join(f"+line-{line}\n" for line in range(1, 9))
            return [diffing.DiffFile(path="src/large.py", diff=diff)]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class Model(KeepStageTwo):
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def review(self, prompt: str) -> str:
            self.calls.append(prompt)
            return '{"summary":"one batch","findings":[]}'

    gitlab = GitLab()
    model = Model()
    coordinator = ReviewCoordinator(
        gitlab,
        model,
        diffing.DiffLimits(
            10,
            40,
            90,
            max_review_batches=3,
            max_review_model_calls=1,
        ),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    result = await coordinator.review(ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40))

    assert result.gate_status == "conditional"
    assert len(model.calls) == 1
    assert "模型调用预算" in gitlab.notes[0]
    assert "coverage=complete" not in gitlab.notes[0]


@pytest.mark.asyncio
async def test_delivery_model_call_budget_survives_retryable_model_failure() -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            return [diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class FailingModel:
        def __init__(self) -> None:
            self.calls = 0

        async def review(self, prompt: str) -> str:
            del prompt
            self.calls += 1
            raise httpx.ReadTimeout(
                "temporary model timeout",
                request=httpx.Request("POST", "https://relay.example.test"),
            )

    class HealthyModel:
        def __init__(self) -> None:
            self.calls = 0

        async def review(self, prompt: str) -> str:
            del prompt
            self.calls += 1
            return '{"summary":"ok","findings":[]}'

    used_calls = 0

    def model_call_count() -> int:
        return used_calls

    def reserve_model_call() -> bool:
        nonlocal used_calls
        if used_calls >= 1:
            return False
        used_calls += 1
        return True

    limits = diffing.DiffLimits(
        10,
        100,
        500,
        max_review_batches=2,
        max_review_model_calls=1,
    )
    gitlab = GitLab()
    request = ReviewRequest(
        project_id=7,
        mr_iid=3,
        head_sha="a" * 40,
        checkpoint_key="review:7:3",
        model_call_count=model_call_count,
        model_call_reserver=reserve_model_call,
    )
    first_model = FailingModel()
    first = ReviewCoordinator(
        gitlab,
        first_model,
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    with pytest.raises(httpx.ReadTimeout):
        await first.review(request)

    second_model = HealthyModel()
    second = ReviewCoordinator(
        gitlab,
        second_model,
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )
    result = await second.review(request)

    assert result.status == "reviewed"
    assert result.gate_status == "conditional"
    assert first_model.calls == 1
    assert second_model.calls == 0
    assert "模型调用预算" in gitlab.notes[-1]
    assert "coverage=partial" in gitlab.notes[-1]
    assert "1 次调用" in gitlab.notes[-1]


@pytest.mark.asyncio
async def test_worker_retry_keeps_model_call_budget_after_transport_failure(tmp_path) -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            return [diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class Model(KeepStageTwo):
        def __init__(self) -> None:
            self.calls = 0

        async def review(self, prompt: str) -> str:
            del prompt
            self.calls += 1
            if self.calls == 1:
                raise httpx.ReadTimeout(
                    "temporary model timeout",
                    request=httpx.Request("POST", "https://relay.example.test"),
                )
            return '{"summary":"unexpected call","findings":[]}'

    gitlab = GitLab()
    model = Model()
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    payload = json.dumps(
        {
            "object_kind": "merge_request",
            "project": {"id": 7},
            "object_attributes": {
                "iid": 3,
                "action": "open",
                "state": "opened",
                "draft": False,
                "target_branch": "dev",
                "last_commit": {"id": "a" * 40},
            },
        }
    ).encode()
    queue.enqueue("delivery-1", payload)
    coordinator = ReviewCoordinator(
        gitlab,
        model,
        diffing.DiffLimits(
            10,
            100,
            500,
            max_review_batches=2,
            max_review_model_calls=1,
        ),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=queue,
    )
    worker = ReviewWorker(
        queue,
        coordinator,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        max_attempts=3,
        retry_delay_seconds=10,
        max_review_model_calls=1,
    )

    assert await worker.run_once(now=100) == "retrying"
    assert await worker.run_once(now=110) == "processed"

    assert model.calls == 1
    assert "模型调用预算" in gitlab.notes[-1]
    assert "coverage=partial" in gitlab.notes[-1]
    assert "1 次调用" in gitlab.notes[-1]
    assert "- 未审：src/a.py（超出模型调用预算）" in gitlab.notes[-1]  # noqa: RUF001


@pytest.mark.asyncio
async def test_retryable_model_transport_errors_remain_visible_to_worker() -> None:
    class GitLab(RepositoryFixture):
        def __init__(self) -> None:
            self.notes: list[str] = []

        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            return [diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            self.notes.append(args[4])
            return True

    class Model(KeepStageTwo):
        async def review(self, prompt: str) -> str:
            del prompt
            raise httpx.ReadTimeout(
                "temporary model timeout",
                request=httpx.Request("POST", "https://relay.example.test"),
            )

    gitlab = GitLab()
    coordinator = ReviewCoordinator(
        gitlab,
        Model(),
        diffing.DiffLimits(10, 40, 90, max_review_batches=2),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    with pytest.raises(httpx.ReadTimeout):
        await coordinator.review(ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40))


@pytest.mark.asyncio
async def test_model_protocol_errors_remain_retryable_in_batched_mode() -> None:
    class GitLab(RepositoryFixture):
        async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
            del project_id, mr_iid
            return MergeRequestSnapshot(
                sha="a" * 40,
                state="opened",
                draft=False,
                target_branch="dev",
            )

        async def get_diffs(self, project_id: int, mr_iid: int):
            del project_id, mr_iid
            return [diffing.DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe")]

        async def begin_review(self, *args, **kwargs) -> bool:
            return True

        async def publish_review(self, *args, **kwargs) -> bool:
            return True

    class Model(KeepStageTwo):
        async def review(self, prompt: str) -> str:
            del prompt
            raise ModelResponseError("model_response_failed", "temporary response failure")

    coordinator = ReviewCoordinator(
        GitLab(),
        Model(),
        diffing.DiffLimits(10, 40, 90, max_review_batches=2),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
    )

    with pytest.raises(ModelResponseError):
        await coordinator.review(ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40))


@pytest.mark.asyncio
async def test_candidate_incomplete_checkpoint_restores_without_model_calls(tmp_path) -> None:
    findings = [
        _isolation_finding("src/a.py", 1, title="已核实问题"),
        _isolation_finding("src/a.py", 2, title="缺证问题"),
    ]
    first_model = CandidateIsolationModel(
        findings,
        {("src/a.py", 1): "keep", ("src/a.py", 2): "incomplete"},
    )
    gitlab = FakeGitLab(
        current_sha="a" * 40,
        diffs=[diffing.DiffFile("src/a.py", "@@ -1,0 +1,2 @@\n+first\n+second\n")],
    )
    limits = diffing.DiffLimits(10, 1_000, 5_000, max_review_batches=8)
    queue = SQLiteQueue(tmp_path / "reviewer.db")
    request = ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40, checkpoint_key="review:7:3")
    first = ReviewCoordinator(
        gitlab,
        first_model,
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=queue,
    )

    class NoCallModel:
        async def review(self, prompt):
            raise AssertionError("a succeeded checkpoint must not call the model")

    second = ReviewCoordinator(
        gitlab,
        NoCallModel(),
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=queue,
    )

    first_result = await first.review(request)
    resume_result = await second.review(
        ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40, checkpoint_key="review:7:3")
    )

    assert first_result.gate_status == "error"
    assert resume_result.gate_status == "error"
    assert len(first_model.calls) == 2
    assert len(gitlab.notes) == 2
    for note in gitlab.notes:
        assert "已核实问题" in note
        assert "缺证问题" not in note
        assert "候选未核实（取证不足）" in note  # noqa: RUF001
        assert "2 次调用" in note
        assert "coverage=partial" in note


@pytest.mark.asyncio
async def test_same_policy_checkpoint_without_semantic_incomplete_restores_as_empty(
    tmp_path,
) -> None:
    findings = [
        _isolation_finding("src/a.py", 1, title="已核实问题"),
        _isolation_finding("src/a.py", 2, title="缺证问题"),
    ]
    first_model = CandidateIsolationModel(
        findings,
        {("src/a.py", 1): "keep", ("src/a.py", 2): "incomplete"},
    )
    gitlab = FakeGitLab(
        current_sha="a" * 40,
        diffs=[diffing.DiffFile("src/a.py", "@@ -1,0 +1,2 @@\n+first\n+second\n")],
    )
    limits = diffing.DiffLimits(10, 1_000, 5_000, max_review_batches=8)
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    request = ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40, checkpoint_key="review:7:3")
    first = ReviewCoordinator(
        gitlab,
        first_model,
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=queue,
    )
    assert (await first.review(request)).gate_status == "error"

    with sqlite3.connect(database) as connection:
        payload = json.loads(
            connection.execute("SELECT result_json FROM review_checkpoints").fetchone()[0]
        )
        # 同一 v38 策略下的成功 checkpoint 缺少可选字段：按空兼容复用，
        # 与上一个用例表达的跨策略失效边界分开。
        payload.pop("semantic_incomplete")
        connection.execute(
            "UPDATE review_checkpoints SET result_json = ?",
            (json.dumps(payload),),
        )

    class NoCallModel:
        async def review(self, prompt):
            raise AssertionError("the older succeeded checkpoint should remain reusable")

    second = ReviewCoordinator(
        gitlab,
        NoCallModel(),
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=queue,
    )
    resumed = await second.review(request)

    assert resumed.gate_status == "conditional"
    assert "已核实问题" in gitlab.notes[-1]
    assert "缺证问题" not in gitlab.notes[-1]
    assert "候选未核实" not in gitlab.notes[-1]
    assert "coverage=complete" in gitlab.notes[-1]


@pytest.mark.asyncio
async def test_invalid_semantic_incomplete_checkpoint_is_rejected_and_recalled(tmp_path) -> None:
    findings = [
        _isolation_finding("src/a.py", 1, title="已核实问题"),
        _isolation_finding("src/a.py", 2, title="缺证问题"),
    ]
    decisions = {("src/a.py", 1): "keep", ("src/a.py", 2): "incomplete"}
    gitlab = FakeGitLab(
        current_sha="a" * 40,
        diffs=[diffing.DiffFile("src/a.py", "@@ -1,0 +1,2 @@\n+first\n+second\n")],
    )
    limits = diffing.DiffLimits(10, 1_000, 5_000, max_review_batches=8)
    database = tmp_path / "reviewer.db"
    queue = SQLiteQueue(database)
    request = ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40, checkpoint_key="review:7:3")
    first = ReviewCoordinator(
        gitlab,
        CandidateIsolationModel(findings, decisions),
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=queue,
    )
    assert (await first.review(request)).gate_status == "error"

    with sqlite3.connect(database) as connection:
        payload = json.loads(
            connection.execute("SELECT result_json FROM review_checkpoints").fetchone()[0]
        )
        payload["semantic_incomplete"][0]["path"] = "src/outside-plan.py"
        connection.execute(
            "UPDATE review_checkpoints SET result_json = ?",
            (json.dumps(payload),),
        )

    second_model = CandidateIsolationModel(findings, decisions)
    second = ReviewCoordinator(
        gitlab,
        second_model,
        limits,
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev", "main"}),
        checkpoint_store=queue,
    )
    resumed = await second.review(request)

    assert resumed.gate_status == "error"
    assert len(second_model.calls) == 2
    assert "候选未核实（取证不足）" in gitlab.notes[-1]  # noqa: RUF001


def _agent_turn(value):
    from ai_reviewer.model import AgentTurn

    text = json.dumps(value, ensure_ascii=False)
    return AgentTurn(text, "end_turn", ({"type": "text", "text": text},))


class AgentIsolationModel:
    def __init__(self, findings, decisions, *, incomplete_check=False):
        self.findings = findings
        self.decisions = decisions
        self.incomplete_check = incomplete_check
        self.calls = 0

    async def review_turn(self, messages, *, tools):
        del tools
        self.calls += 1
        prompt = json.loads(messages[0]["content"])
        if prompt["stage"] == "initial":
            selected = [
                {
                    **finding,
                    "evidence_ids": [prompt["diff_evidence"][0]["evidence_id"]],
                    "context_check_ids": [],
                }
                for finding in self.findings
                if f'path="{finding["path"]}"' in prompt["diff"]
            ]
            return _agent_turn(
                {
                    "summary": "候选。",
                    "findings": selected,
                    "context_checks": [],
                    "candidate_decisions": [],
                }
            )
        decisions = []
        for candidate in prompt["candidate_review"]:
            finding = candidate["finding"]
            action = self.decisions[(finding["path"], finding["line"])]
            decisions.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "decision": action,
                    "evidence_ids": [prompt["diff_evidence"][0]["evidence_id"]],
                    "context_check_ids": [],
                }
            )
        checks = (
            [
                {
                    "check_id": "check:0123456789ab",
                    "check_type": "implementation",
                    "scope": "src/a.py",
                    "status": "incomplete",
                    "evidence_ids": [],
                }
            ]
            if self.incomplete_check
            else []
        )
        return _agent_turn(
            {
                "summary": "复核。",
                "findings": [],
                "context_checks": checks,
                "candidate_decisions": decisions,
            }
        )


def _agent_coordinator(gitlab, model):
    return ReviewCoordinator(
        gitlab,
        model,
        diffing.DiffLimits(10, 1_000, 5_000, max_review_batches=8),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev"}),
        review_mode="agent",
    )


@pytest.mark.asyncio
async def test_agent_isolates_incomplete_candidate_and_keeps_verified_finding() -> None:
    findings = [
        _isolation_finding("src/a.py", 1, title="Agent 已核实"),
        _isolation_finding("src/a.py", 2, title="Agent 缺证"),
    ]
    model = AgentIsolationModel(
        findings,
        {("src/a.py", 1): "keep", ("src/a.py", 2): "incomplete"},
    )
    gitlab = FakeGitLab(
        current_sha="a" * 40,
        diffs=[diffing.DiffFile("src/a.py", "@@ -1,0 +1,2 @@\n+first\n+second\n")],
    )

    result = await _agent_coordinator(gitlab, model).review(
        ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40)
    )

    body = gitlab.notes[0]
    assert result.gate_status == "error"
    assert model.calls == 2
    assert "Agent 已核实" in body
    assert "Agent 缺证" not in body
    assert "候选未核实（取证不足）" in body  # noqa: RUF001
    assert "失败批次" not in body


def test_agent_required_sources_ignore_locators_and_other_candidates() -> None:
    from types import SimpleNamespace

    from ai_reviewer.review import _agent_required_sources

    decision = SimpleNamespace(
        candidate_id="candidate:" + "a" * 24,
        evidence_ids=["source:own", "locator:own", "source:shared"],
        context_check_ids=["check:0123456789ab", "check:missing"],
    )
    checks = {
        "check:0123456789ab": SimpleNamespace(evidence_ids=["source:check"]),
    }
    records = {
        "source:own": {"status": "ok", "sha": "a" * 40, "path": "src/own.py"},
        "locator:own": {"status": "locator", "sha": "a" * 40, "path": "src/own.py"},
        "source:shared": {"status": "ok", "sha": "b" * 40, "path": "src/shared.py"},
        "source:check": {"status": "ok", "sha": "a" * 40, "path": "src/check.py"},
        "source:other": {"status": "ok", "sha": "a" * 40, "path": "src/other.py"},
    }

    assert _agent_required_sources(decision, checks, records) == (
        ("a" * 40, "src/own.py"),
        ("b" * 40, "src/shared.py"),
        ("a" * 40, "src/check.py"),
    )


@pytest.mark.asyncio
async def test_agent_batch_level_evidence_gap_still_fails_the_whole_batch() -> None:
    findings = [_isolation_finding("src/a.py", 1, title="Agent 批次问题")]
    model = AgentIsolationModel(
        findings,
        {("src/a.py", 1): "keep"},
        incomplete_check=True,
    )
    gitlab = FakeGitLab(
        current_sha="a" * 40,
        diffs=[diffing.DiffFile("src/a.py", "@@ -1,0 +1,1 @@\n+only\n")],
    )

    result = await _agent_coordinator(gitlab, model).review(
        ReviewRequest(project_id=7, mr_iid=3, head_sha="a" * 40)
    )

    body = gitlab.notes[0]
    assert result.gate_status == "error"
    # 关系违规先回传 1 次安全纠偏，顽固违规在第 2 次复核调用后失败关闭。
    assert model.calls == 3
    assert "Agent 批次问题" not in body
    assert "失败批次：1" in body
    assert "候选未核实" not in body
