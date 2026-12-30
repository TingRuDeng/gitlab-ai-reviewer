from dataclasses import replace

import pytest

from ai_reviewer.config import WorkerSettings
from ai_reviewer.diffing import (
    DiffFile,
    DiffLimits,
    build_file_coverage,
    build_review_plan,
)
from ai_reviewer.review import (
    ModelReview,
    ReviewRequest,
    _BatchOutcome,
    _coverage_from_plan,
    _final_report_body,
    _render_no_reviewable_diff,
    _render_review,
)

DIFF = "@@ -0,0 +1 @@\n+value = 1\n"
BUILDERS = [build_review_plan]


def paths(result):
    return result.included_paths if hasattr(result, "included_paths") else result.eligible_paths


@pytest.mark.parametrize("builder", BUILDERS)
def test_execution_records_do_not_displace_task_specs_or_deployment(builder):
    records = [
        ".trellis/tasks/task/relay/round-1/receipt.json",
        ".trellis/workspace/alice/journal.md",
    ]
    result = builder(
        [DiffFile(path=p, diff=DIFF) for p in records]
        + [DiffFile(path=".trellis/tasks/task/spec.md", diff=DIFF)]
        + [DiffFile(path="deploy/compose.prod.yaml", diff=DIFF)],
        DiffLimits(2, 1000, 5000),
    )
    assert set(paths(result)) == {"deploy/compose.prod.yaml", ".trellis/tasks/task/spec.md"}
    assert all((p, "execution_record") in result.skipped for p in records)
    assert not result.truncated


@pytest.mark.parametrize("builder", BUILDERS)
def test_implementation_is_prioritized_over_documentation_with_deterministic_repo_order(builder):
    result = builder(
        [DiffFile(path=p, diff=DIFF) for p in ("docs/guide.md", "src/z.py", "src/a.py")],
        DiffLimits(2, 1000, 5000),
    )
    assert paths(result) == ("src/a.py", "src/z.py")
    assert ("docs/guide.md", "file_limit") in result.skipped


@pytest.mark.parametrize("builder", BUILDERS)
def test_execution_record_exclusion_can_be_disabled(builder):
    result = builder(
        [
            DiffFile(path=p, diff=DIFF)
            for p in (".trellis/workspace/alice/journal.md", "docs/guide.md", "src/app.py")
        ],
        DiffLimits(3, 1000, 5000, exclude_execution_records=False),
    )
    assert paths(result) == ("src/app.py", "docs/guide.md", ".trellis/workspace/alice/journal.md")
    assert result.skipped == ()


@pytest.mark.parametrize("builder", BUILDERS)
def test_sensitive_classification_precedes_execution_record_exclusion(builder):
    sensitive = ".trellis/tasks/task/relay/.env.example"
    result = builder([DiffFile(path=sensitive, diff=DIFF)], DiffLimits(2, 1000, 5000))
    assert result.skipped == ((sensitive, "sensitive_path"),)
    assert not paths(result)


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize(
    "path",
    [
        ".trellis/tasks/task/relayish/file.md",
        ".trellis/tasks/task/nested/relay/file.md",
        ".trellis/workspace-old/file.md",
    ],
)
def test_execution_record_rule_respects_directory_boundaries(builder, path):
    result = builder([DiffFile(path=path, diff=DIFF)], DiffLimits(2, 1000, 5000))
    assert paths(result) == (path,)


@pytest.mark.parametrize("builder", BUILDERS)
def test_sensitive_old_path_cannot_be_reviewed_after_rename(builder):
    result = builder(
        [DiffFile(path="src/visible.py", old_path=".env.production", renamed_file=True, diff=DIFF)],
        DiffLimits(2, 1000, 5000),
    )
    assert not paths(result)
    assert result.skipped == (("src/visible.py", "sensitive_path"),)


def test_worker_coverage_defaults_preserve_persistent_call_budget():
    settings = WorkerSettings(
        gitlab_base_url="https://git.test",
        gitlab_project_token="test",
        gitlab_reviewer_user_id=1,
        allowed_projects={1},
        openai_base_url="https://model.test",
        openai_api_key="test",
        openai_model="test",
    )
    assert (settings.max_files, settings.max_review_batches) == (200, 4)
    assert settings.exclude_execution_records is True
    assert settings.max_review_model_calls == 24
    assert (settings.release_max_files, settings.release_max_review_batches) == (300, 8)
    assert DiffLimits(1, 1000, 5000).max_review_batches == 1


def test_file_statistics_keep_omitted_files_in_the_mr_denominator():
    files = [
        DiffFile(path=p, diff=DIFF)
        for p in (
            "src/app.py",
            "docs/guide.md",
            ".trellis/workspace/alice/journal.md",
            ".env.example",
        )
    ]
    plan = build_review_plan(files, DiffLimits(1, 1000, 5000))
    success = tuple(
        _BatchOutcome(batch=batch, response=ModelReview(summary="ok", findings=[]))
        for batch in plan.batches
    )
    coverage = _coverage_from_plan(plan, successful=success)
    stats = getattr(coverage, "file_coverage", None)
    assert stats is not None, "file-level MR denominator is missing"
    assert (stats.total, stats.planned, stats.complete, stats.partial) == (4, 1, 1, 0)
    assert (stats.unreviewed, stats.excluded, stats.sensitive) == (1, 1, 1)
    report = _render_review(ModelReview(summary="ok", findings=[]), coverage, "a" * 40)
    body = _final_report_body(
        report.body,
        ReviewRequest(7, 3, "a" * 40),
        "diff",
        detail_sections=report.detail_sections,
        coverage=coverage,
        coverage_status=report.coverage_status,
    )
    assert "| 审查范围 | 已审 1/1 个文件；未审 1；规则跳过 1；安全跳过 1" in body
    assert "已审 1/1 个文件" in body
    assert "未审 1" in body
    assert "规则跳过 1" in body
    assert "安全跳过 1" in body
    assert ".env.example" in body
    assert "敏感配置或凭据文件" in body
    assert "coverage=partial" in report.body


def test_file_with_successful_and_failed_chunks_is_only_partially_complete():
    diff = "@@ -0,0 +1,8 @@\n" + "".join(f"+line-{n}\n" for n in range(8))
    plan = build_review_plan([DiffFile(path="src/app.py", diff=diff)], DiffLimits(5, 45, 85))
    assert len(plan.batches) > 1
    first = _BatchOutcome(batch=plan.batches[0], response=ModelReview(summary="ok", findings=[]))
    coverage = _coverage_from_plan(
        plan,
        successful=(first,),
        failed=1,
        skipped=[("src/app.py", "batch_failed")],
    )
    stats = getattr(coverage, "file_coverage", None)
    assert stats is not None, "partial files must be distinguished from complete files"
    assert (
        stats.total,
        stats.planned,
        stats.complete,
        stats.partial,
        stats.unreviewed,
    ) == (1, 1, 0, 1, 0)


def test_unrepresentable_chunk_does_not_make_other_chunks_count_as_a_complete_file():
    diff = "@@ -0,0 +1,2 @@\n+" + "x" * 200 + "\n+safe\n"
    plan = build_review_plan([DiffFile(path="src/app.py", diff=diff)], DiffLimits(5, 45, 100))
    success = tuple(
        _BatchOutcome(batch=batch, response=ModelReview(summary="ok", findings=[]))
        for batch in plan.batches
    )
    coverage = _coverage_from_plan(plan, successful=success)
    stats = getattr(coverage, "file_coverage", None)
    assert stats is not None
    assert (stats.complete, stats.partial) == (0, 1)


def test_single_batch_and_no_reviewable_reports_include_file_counts():
    plan = build_review_plan(
        [
            DiffFile(path="src/app.py", diff=DIFF),
            DiffFile(path=".trellis/workspace/alice/journal.md", diff=DIFF),
        ],
        DiffLimits(2, 1000, 5000),
    )
    coverage = _coverage_from_plan(
        plan,
        successful=tuple(
            _BatchOutcome(batch=batch, response=ModelReview(summary="ok", findings=[]))
            for batch in plan.batches
        ),
    )
    report = _render_review(ModelReview(summary="ok", findings=[]), coverage, "a" * 40)
    body = _final_report_body(
        report.body,
        ReviewRequest(7, 3, "a" * 40),
        "diff",
        detail_sections=report.detail_sections,
        coverage=coverage,
        coverage_status=report.coverage_status,
    )
    assert "已审 1/1 个文件" in body
    assert "规则跳过 1" in body
    assert "coverage=complete" in report.body
    empty = _coverage_from_plan(
        build_review_plan([DiffFile(path=".env.example", diff=DIFF)], DiffLimits(2, 1000, 5000))
    )
    report = _render_no_reviewable_diff(empty, "a" * 40)
    body = _final_report_body(
        report.body,
        ReviewRequest(7, 3, "a" * 40),
        "diff",
        detail_sections=report.detail_sections,
        coverage=empty,
        coverage_status=report.coverage_status,
    )
    assert "已审 0/0 个文件" in body
    assert "安全跳过 1" in body
    assert ".env.example" in body
    assert "coverage=none" in report.body


def test_plan_hash_includes_execution_policy_even_when_selected_files_match():
    limits = DiffLimits(5, 1000, 5000)
    files = [DiffFile(path="src/app.py", diff=DIFF)]
    first = build_review_plan(files, limits)
    second = build_review_plan(files, replace(limits, exclude_execution_records=False))
    assert first.plan_hash != second.plan_hash


def test_file_coverage_buckets_are_mutually_exclusive_and_conserve_total():
    coverage = build_file_coverage(
        file_paths=("complete.py", "partial.py", "pending.py", "record.md", ".env.example"),
        planned_paths=("complete.py", "partial.py"),
        successful_paths=("complete.py", "partial.py"),
        complete_paths=("complete.py",),
        skipped=(
            ("partial.py", "chunk_limit"),
            ("pending.py", "file_limit"),
            ("record.md", "execution_record"),
            (".env.example", "sensitive_path"),
        ),
    )
    buckets = (
        coverage.complete,
        coverage.partial,
        coverage.unreviewed,
        coverage.excluded,
        coverage.sensitive,
    )
    assert buckets == (1, 1, 1, 1, 1)
    assert sum(buckets) == coverage.total == 5
    assert coverage.planned == 2


@pytest.mark.parametrize("builder", BUILDERS)
def test_sensitive_files_remain_excluded_when_execution_filter_is_disabled(builder):
    result = builder(
        [DiffFile(path=".env.example", diff=DIFF)],
        DiffLimits(2, 1000, 5000, exclude_execution_records=False),
    )
    assert not paths(result)
    assert result.skipped == ((".env.example", "sensitive_path"),)
