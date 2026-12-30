"""Diff 覆盖与定向源码取证是独立指标：状态只披露，不参与合并门禁。"""

from types import SimpleNamespace

import pytest

from ai_reviewer.diffing import DiffFile, DiffLimits, build_review_plan
from ai_reviewer.evidence import RepositoryEvidence
from ai_reviewer.gitlab import RepositoryFile, RepositoryPage
from ai_reviewer.review import (
    ModelReview,
    ReviewRequest,
    _BatchOutcome,
    _classify_evidence_status,
    _coverage_from_plan,
    _evidence_status,
    _final_report_body,
    _render_no_reviewable_diff,
    _render_review,
)

HEAD = "a" * 40
BASE = "b" * 40
DIFF = "@@ -0,0 +1 @@\n+value = 1\n"


class Repository:
    def __init__(self, files):
        self.files = files

    async def get_repository_file(self, project_id, path, ref):
        text = self.files.get(path)
        return None if text is None else RepositoryFile(path, ref, text)

    async def search_repository_code(self, project_id, query, ref, *, page):
        return RepositoryPage((), None)


def single_file_coverage():
    plan = build_review_plan([DiffFile(path="src/a.py", diff=DIFF)], DiffLimits(10, 1000, 5000))
    return _coverage_from_plan(
        plan,
        successful=tuple(
            _BatchOutcome(batch=batch, response=ModelReview(summary="ok", findings=[]))
            for batch in plan.batches
        ),
    )


@pytest.mark.parametrize(
    ("enabled", "candidates_seen", "readable_evidence", "incomplete", "expected"),
    [
        (False, True, True, True, "not_applicable"),
        (True, False, True, False, "not_applicable"),
        (True, True, False, False, "none"),
        (True, True, True, True, "partial"),
        (True, True, True, False, "complete"),
    ],
)
def test_classifier_follows_the_fixed_precedence(
    enabled, candidates_seen, readable_evidence, incomplete, expected
):
    assert (
        _classify_evidence_status(
            enabled=enabled,
            candidates_seen=candidates_seen,
            readable_evidence=readable_evidence,
            incomplete=incomplete,
        )
        == expected
    )


def test_agent_mode_pending_pages_make_readable_evidence_partial():
    repository = RepositoryEvidence(Repository({}), 7, HEAD, BASE)
    repository.requested.add((HEAD, "src/a.py"))
    repository.read_paths.add((HEAD, "src/a.py"))
    pending = ("c" * 64, 2)
    repository.note_pending(pending)

    assert _evidence_status(evidence=repository) == "partial"

    repository.resolve_pending(pending)
    assert _evidence_status(evidence=repository) == "complete"


def test_marker_and_body_disclose_independent_coverage_and_evidence_status():
    coverage = single_file_coverage()
    review = _render_review(
        ModelReview(summary="ok", findings=[]),
        coverage,
        HEAD,
        evidence_status="partial",
    )
    marker = next(line for line in review.body.splitlines() if "gitlab-ai-review-result" in line)
    assert marker == (
        "<!-- gitlab-ai-review-result:v1 "
        "status=passed findings=0 coverage=complete evidence=partial -->"
    )

    repository = RepositoryEvidence(Repository({"src/a.py": "value = 1\n"}), 7, HEAD, BASE)
    repository.requested.add((HEAD, "src/a.py"))
    repository.read_paths.add((HEAD, "src/a.py"))
    body = _final_report_body(
        review.body,
        ReviewRequest(7, 3, HEAD),
        "hybrid",
        evidence_status="partial",
        evidence=repository,
        detail_sections=review.detail_sections,
        coverage=coverage,
        coverage_status=review.coverage_status,
    )

    assert body.index("| 审查范围 |") < body.index("| 关联查阅 |")
    assert "| 审查范围 | 已审 1/1 个文件" in body
    assert "| 关联查阅 | 补读 1 个关联文件" in body
    assert "峰值" not in body
    assert "不构成全仓库正确性证明" not in body


def test_no_reviewable_diff_keeps_coverage_none_and_reports_not_applicable():
    coverage = _coverage_from_plan(
        build_review_plan([DiffFile(path=".env.example", diff=DIFF)], DiffLimits(10, 1000, 5000))
    )
    evidence_status = _evidence_status()

    review = _render_no_reviewable_diff(coverage, HEAD, evidence_status=evidence_status)
    assert (
        "<!-- gitlab-ai-review-result:v1 status=conditional findings=0 coverage=none "
        "reason=no_reviewable_diff -->" in review.body
    )

    body = _final_report_body(
        review.body,
        ReviewRequest(7, 3, HEAD),
        "hybrid",
        evidence_status=evidence_status,
        detail_sections=review.detail_sections,
        coverage=coverage,
        coverage_status=review.coverage_status,
    )
    assert "| 关联查阅 |" not in body
    assert "| 审查范围 |" in body


def test_requested_sensitive_paths_are_reduced_to_counts_in_marker_and_body():
    coverage = single_file_coverage()
    review = _render_review(
        ModelReview(summary="ok", findings=[]),
        coverage,
        HEAD,
        evidence_status="partial",
    )
    repository = RepositoryEvidence(Repository({}), 7, HEAD, BASE)
    sensitive = ".env.production"
    repository.requested.update({(HEAD, sensitive), (HEAD, "src/a.py")})

    body = _final_report_body(
        review.body,
        ReviewRequest(7, 3, HEAD),
        "hybrid",
        evidence_status="partial",
        evidence=repository,
        detail_sections=review.detail_sections,
        coverage=coverage,
        coverage_status=review.coverage_status,
    )

    assert sensitive not in body
    assert sensitive not in review.body
    assert "| 关联查阅 | 补读 2 个关联文件" in body
    assert "峰值" not in body


def test_evidence_status_never_changes_the_published_gate_status():
    coverage = single_file_coverage()
    clean = ModelReview(summary="ok", findings=[])
    passing = {
        _render_review(clean, coverage, HEAD, evidence_status=status).status
        for status in ("complete", "partial", "none", "not_applicable")
    }
    assert passing == {"passed"}

    finding = {
        "severity": "P2",
        "path": "src/a.py",
        "line": 1,
        "title": "Non-blocking",
        "body": "Needs confirmation",
        "confidence": 0.95,
    }
    flagged = ModelReview.model_validate({"summary": "ok", "findings": [finding]})
    conditional = {
        _render_review(flagged, coverage, HEAD, evidence_status=status).status
        for status in ("complete", "partial", "none", "not_applicable")
    }
    assert conditional == {"conditional"}


def test_failed_evidence_batch_degrades_evidence_status():
    # 取证阶段失败的批次说明候选未被证明，不能因为其他批次读到了源码就报完整。
    failed = [SimpleNamespace(error_code="evidence_incomplete")]

    repository = RepositoryEvidence(Repository({}), 7, HEAD, BASE)
    repository.requested.add((HEAD, "src/a.py"))
    repository.context_chars = 22_052
    assert _evidence_status(evidence=repository) == "none"
    assert _evidence_status(evidence=repository, failed=failed) == "none"
    repository.read_paths.add((HEAD, "src/a.py"))
    assert _evidence_status(evidence=repository, failed=failed) == "partial"


def test_unknown_evidence_status_omits_marker_field_and_section():
    # Agent 早期失败没有 RepositoryEvidence 句柄时返回 None：保持原标记，不编造状态。
    request = ReviewRequest(7, 3, HEAD)
    assert _evidence_status() is None

    review = _render_review(ModelReview(summary="ok", findings=[]), single_file_coverage(), HEAD)
    marker = next(line for line in review.body.splitlines() if "gitlab-ai-review-result" in line)
    assert marker == (
        "<!-- gitlab-ai-review-result:v1 status=passed findings=0 coverage=complete -->"
    )

    body = _final_report_body(review.body, request, "agent", detail_sections=review.detail_sections)
    assert "| 关联查阅 |" not in body


def test_agent_sections_share_one_details_block_with_full_disclosures():
    review = _render_review(
        ModelReview(summary="ok", findings=[]),
        single_file_coverage(),
        HEAD,
        evidence_status="complete",
    )
    body = _final_report_body(
        review.body,
        ReviewRequest(7, 3, HEAD),
        "agent",
        evidence_status="complete",
        detail_sections=review.detail_sections,
        coverage=single_file_coverage(),
        coverage_status=review.coverage_status,
    )

    assert body.count("<details>") == 1
    assert body.count("</details>") == 1
    assert "| 审查范围 |" in body
    assert "| 关联查阅 | 补读 0 个关联文件" in body
    assert "### 上下文核查" not in body
    assert "不构成全仓库正确性证明" not in body
    assert body.index("| 审查范围 |") < body.index("| 关联查阅 |") < body.index("</details>")


@pytest.mark.parametrize(
    "error_code",
    [
        "agent_stage_budget",
        "agent_tool_budget",
        "agent_session_budget",
        "agent_invalid_tool_arguments",
        "agent_duplicate_tool_id",
        "agent_invalid_terminal",
        "agent_unknown_tool",
        "evidence_path_denied",
        "evidence_file_budget",
        "evidence_context_budget",
        "evidence_scope_mismatch",
        "evidence_redaction_failed",
        "evidence_unavailable",
        "evidence_base_unavailable",
        "evidence_incomplete",
    ],
)
def test_agent_and_evidence_failures_never_report_complete(error_code):
    failed = [SimpleNamespace(error_code=error_code)]
    repository = RepositoryEvidence(Repository({}), 7, HEAD, BASE)
    repository.requested.add((HEAD, "src/a.py"))

    assert _evidence_status(evidence=repository, failed=failed) == "none"
    repository.read_paths.add((HEAD, "src/a.py"))
    assert _evidence_status(evidence=repository, failed=failed) == "partial"
