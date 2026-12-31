"""报告渲染、摘要合并与安全 Markdown 转义。

本模块只承载纯函数与展示数据；运行时不得导入 ``ai_reviewer.review``，
以免审查编排与报告渲染形成循环依赖。
"""

from __future__ import annotations

import hashlib
import html
import re
import string
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from ai_reviewer.diffing import EXPECTED_EXCLUSION_REASONS

if TYPE_CHECKING:
    from ai_reviewer.diffing import ReviewInput
    from ai_reviewer.evidence import RepositoryEvidence
    from ai_reviewer.gitlab import ReviewGateStatus
    from ai_reviewer.review import (
        CandidateIncomplete,
        Finding,
        ModelReview,
        ReviewRequest,
        _BatchOutcome,
    )

_MIN_FINDING_CONFIDENCE = 0.8
EvidenceStatus = Literal["not_applicable", "complete", "partial", "none"]
_PASSED_TITLE = "## AI Review · ✅ 通过"
_ERROR_TITLE = "## AI Review · ❌ 审查中断"
_MAX_ACTION_FILE_ITEMS = 5
_MAX_SINGLE_SUMMARY_CHARS = 600
_MAX_BATCH_SUMMARY_CHARS = 300
_MAX_TOTAL_SUMMARY_CHARS = 800
_MAX_MERGED_SUMMARY_PARAGRAPHS = 3
_MIN_REMAINING_SUMMARY_CHARS = 24
_COVERAGE_LABELS = {"complete": "完整", "partial": "部分完成", "none": "未完成"}
_CHANNEL_STAGE_LABELS = {
    "initial": "初审",
    "semantic": "复核",
    "format_retry": "格式重试",
    "location_retry": "位置重试",
}
_SAFE_INLINE_CODE_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./:=\-+]{0,63}")
_INLINE_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_INLINE_CODE_URL_PREFIX = re.compile(
    r"(?:(?:https?|ftp|file|mailto|javascript|data):|www\.)", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class PublishedReview:
    status: ReviewGateStatus
    body: str
    # Sections merged into the single collapsed review-details block by
    # ``_final_report_body``.  Keeping them separate from ``body`` lets every
    # early-return path share one disclosure wrapper without re-parsing text.
    detail_sections: tuple[str, ...] = ()
    coverage_status: str | None = None


def _unique_skipped(items: Iterable[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    seen: set[tuple[str, str]] = set()
    result: list[tuple[str, str]] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return tuple(result)


def _clip_summary(text: str, limit: int) -> str:
    """Bound rendered summary text without touching the stored model result.

    Prefer a sentence/line boundary so a truncated paragraph still reads as a
    deliberate excerpt instead of a cut-off word.
    """

    text = text.strip()
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return text[:1]
    window = text[: limit - 1]
    boundary = max(window.rfind(marker) for marker in ("。", "；", "\n"))
    if boundary >= (limit - 1) // 2:
        return window[: boundary + 1].rstrip() + "…"
    whitespace = window.rfind(" ")
    if whitespace >= (limit - 1) // 2:
        return window[:whitespace].rstrip() + "…"
    return window.rstrip() + "…"


def _split_summary_sentences(text: str) -> list[str]:
    parts = re.split(
        r"(?<=[。！？])(?![。！？])|\n+|(?<=[.!?])(?=\s)",  # noqa: RUF001
        text,
    )
    return [part.strip() for part in parts if part.strip()]


def _normalize_summary_sentence(sentence: str) -> str:
    return re.sub(r"((?<=\d)\.(?=\d))|[^\w]|_", r"\1", sentence.lower())


def _summary_sentence_features(sentence: str) -> frozenset[str]:
    normalized = sentence.lower()
    features: set[str] = set()
    for run in re.findall(r"[\u4e00-\u9fff]+", normalized):
        if len(run) == 1:
            features.add(run)
        else:
            features.update(run[index : index + 2] for index in range(len(run) - 1))
    features.update(token for token in re.findall(r"[a-z0-9_]+", normalized) if len(token) >= 2)
    return frozenset(features)


def _join_summary_sentences(sentences: Sequence[str]) -> str:
    if not sentences:
        return ""
    result = sentences[0]
    for sentence in sentences[1:]:
        previous = result[-1]
        if (
            previous.isascii()
            and (previous.isalnum() or previous in string.punctuation)
            and sentence[0].isascii()
            and sentence[0].isalnum()
        ):
            result += " "
        result += sentence
    return result


def _merge_batch_summaries(outcomes: list[_BatchOutcome]) -> str:
    summaries = [
        outcome.response.summary.strip()
        for outcome in outcomes
        if outcome.response is not None and outcome.response.summary.strip()
    ]
    if not summaries:
        return "未生成有效审查摘要。"
    if len(summaries) == 1:
        seen: set[str] = set()
        kept: list[str] = []
        for sentence in _split_summary_sentences(summaries[0]):
            norm = _normalize_summary_sentence(sentence)
            if norm in seen:
                continue
            seen.add(norm)
            kept.append(sentence)
        return _clip_summary(_join_summary_sentences(kept), _MAX_SINGLE_SUMMARY_CHARS)

    seen_normalized: set[str] = set()
    kept_union: set[str] = set()
    kept_sentence_features: list[frozenset[str]] = []
    deduped_paragraphs: list[str] = []
    for summary in summaries:
        batch_kept: list[str] = []
        batch_features: list[frozenset[str]] = []
        for sentence in _split_summary_sentences(summary):
            norm = _normalize_summary_sentence(sentence)
            if not norm or norm in seen_normalized:
                continue
            features = _summary_sentence_features(sentence)
            if kept_union and len(features) >= 12:
                union_coverage = len(features & kept_union) / len(features)
                single_jaccard = max(
                    len(features & prev) / len(features | prev) for prev in kept_sentence_features
                )
                if union_coverage >= 0.70 or single_jaccard >= 0.65:
                    continue
            batch_kept.append(sentence)
            seen_normalized.add(norm)
            batch_features.append(features)
        for features in batch_features:
            kept_union.update(features)
            kept_sentence_features.append(features)
        if batch_kept:
            deduped_paragraphs.append(_join_summary_sentences(batch_kept))
    if not deduped_paragraphs:
        return _clip_summary(summaries[0], _MAX_SINGLE_SUMMARY_CHARS)
    selected = deduped_paragraphs[:_MAX_MERGED_SUMMARY_PARAGRAPHS]
    if len(selected) == 1:
        return _clip_summary(selected[0], _MAX_SINGLE_SUMMARY_CHARS)
    blocks: list[str] = []
    used = 0
    for paragraph in selected:
        separator = 2 if blocks else 0
        remaining = _MAX_TOTAL_SUMMARY_CHARS - used - separator
        if blocks and remaining < _MIN_REMAINING_SUMMARY_CHARS:
            break
        block = _clip_summary(paragraph, min(_MAX_BATCH_SUMMARY_CHARS, remaining))
        if not block:
            continue
        blocks.append(block)
        used += len(block) + separator
    return "\n\n".join(blocks) or "未生成有效审查摘要。"


def _merge_semantic_incomplete(
    values: Iterable[Iterable[CandidateIncomplete]],
) -> tuple[CandidateIncomplete, ...]:
    merged: list[CandidateIncomplete] = []
    seen: set[str] = set()
    for group in values:
        for item in group:
            if item.candidate_id in seen:
                continue
            seen.add(item.candidate_id)
            merged.append(item)
    return tuple(merged)


def _dedupe_findings_with_truncation(
    findings: Iterable[Finding],
) -> tuple[list[Finding], bool]:
    ordered = _ordered_unique_findings(findings)
    return ordered[:10], len(ordered) > 10


def _ordered_unique_findings(findings: Iterable[Finding]) -> list[Finding]:
    unique: dict[tuple[object, ...], Finding] = {}
    severity_rank = {"P1": 0, "P2": 1, "P3": 2}
    for finding in findings:
        # A finding is anchored to an added location.  Adjacent chunks can
        # describe that same location with different wording, so text is not
        # part of the identity; retain the highest-confidence explanation.
        key = (finding.path, finding.line, finding.line_type, finding.severity)
        existing = unique.get(key)
        if existing is None or (
            finding.confidence,
            len(finding.body),
            len(finding.title),
            finding.title,
            finding.body,
        ) > (
            existing.confidence,
            len(existing.body),
            len(existing.title),
            existing.title,
            existing.body,
        ):
            unique[key] = finding
    ordered = sorted(
        unique.values(),
        key=lambda finding: (
            severity_rank[finding.severity],
            -finding.confidence,
            finding.path,
            finding.line,
            finding.line_type,
            finding.title,
            finding.body,
        ),
    )
    return ordered


def _render_pending(head_sha: str) -> str:
    return "\n\n".join(
        [
            "<!-- gitlab-ai-reviewer:v1 -->",
            "<!-- gitlab-ai-review-result:v1 status=pending -->",
            "## AI Review · ⏳ 审查中",
            "正在审查当前提交的代码变更。",
            f"<!-- gitlab-ai-review sha:{head_sha} -->",
        ]
    )


def _classify_evidence_status(
    *,
    enabled: bool,
    candidates_seen: bool,
    readable_evidence: bool,
    incomplete: bool,
) -> EvidenceStatus:
    """只按既定顺序归类取证状态；不读取文件、不接触源码或路径。"""

    if not enabled:
        return "not_applicable"
    if not candidates_seen:
        return "not_applicable"
    if not readable_evidence:
        return "none"
    if incomplete:
        return "partial"
    return "complete"


def _evidence_status(
    *,
    evidence: RepositoryEvidence | None = None,
    failed: Sequence[_BatchOutcome] = (),
    semantic_incomplete: Sequence[CandidateIncomplete] = (),
) -> EvidenceStatus | None:
    """聚合本次定向取证状态；无法确定时返回 None，调用方保持原标记。"""

    # 取证阶段失败的批次同样说明候选未被证明，不能只看已经成功的读取。
    # Agent/工具级终止错误也属于取证未完成，避免报告错误输出 evidence=complete。
    evidence_failed = any(
        outcome.error_code is not None and outcome.error_code.startswith(("evidence_", "agent_"))
        for outcome in failed
    )
    if evidence is not None:
        return _classify_evidence_status(
            enabled=True,
            candidates_seen=bool(evidence.requested)
            or bool(evidence.locator_paths)
            or bool(evidence.pending_pages)
            or evidence.has_unread_search
            or evidence_failed
            or bool(semantic_incomplete),
            readable_evidence=bool(evidence.read_paths),
            incomplete=evidence_failed
            or bool(evidence.pending_pages)
            or bool(evidence.incomplete_reasons())
            or bool(semantic_incomplete),
        )
    return None


def _result_marker(
    *,
    status: str,
    findings: int | None = None,
    coverage: str | None = None,
    evidence: EvidenceStatus | None = None,
    findings_truncated: bool = False,
    reason: str | None = None,
) -> str:
    fields = [f"status={status}"]
    if findings is not None:
        fields.append(f"findings={findings}")
    if coverage is not None:
        fields.append(f"coverage={coverage}")
    if evidence is not None:
        fields.append(f"evidence={evidence}")
    if findings_truncated:
        fields.append("findings_truncated=true")
    if reason is not None:
        fields.append(f"reason={reason}")
    return "<!-- gitlab-ai-review-result:v1 " + " ".join(fields) + " -->"


def _coverage_table_status(coverage: ReviewInput, *, coverage_status: str) -> str:
    """One compact table cell: reviewed files plus only non-zero gap counts."""

    parts: list[str] = []
    if (files := coverage.file_coverage) is not None:
        parts.append(f"已审 {files.complete}/{files.planned} 个文件")
        for label, value in (
            ("部分完成", files.partial),
            ("未审", files.unreviewed),
            ("规则跳过", files.excluded),
            ("安全跳过", files.sensitive),
        ):
            if value:
                parts.append(f"{label} {value}")
    else:
        parts.append(f"覆盖{_COVERAGE_LABELS[coverage_status]}")
    return "；".join(_safe_markdown(part) for part in parts)


def _evidence_table_status(
    evidence_status: EvidenceStatus,
    *,
    files: int,
    interrupted: bool = False,
) -> str:
    if evidence_status == "not_applicable" and files == 0:
        return ""
    if interrupted and evidence_status in {"none", "partial"}:
        if files:
            return f"未能读全关联代码（已读 {files} 个文件）"  # noqa: RUF001
        return "未能读全关联代码"
    return f"补读 {files} 个关联文件"


def _channel_table_status(calls: list[dict], coverage: ReviewInput | None = None) -> str:
    if not calls and coverage is not None and coverage.model_calls > 0:
        return f"本次 0 次调用，同提交累计 {coverage.model_calls} 次"
    counts: dict[tuple[str, str], int] = {}
    stages: dict[str, int] = {}
    channels: set[str] = set()
    for call in calls:
        channel = str(call["channel"])
        model = str(call["model"])
        channels.add(channel)
        key = (channel, model)
        counts[key] = counts.get(key, 0) + 1
        stage = call.get("stage")
        if isinstance(stage, str):
            stages[stage] = stages.get(stage, 0) + 1
    stage_text = "、".join(
        f"{_CHANNEL_STAGE_LABELS.get(stage, stage)} {count} 次" for stage, count in stages.items()
    )
    if channels == {"default"}:
        models = "、".join(
            dict.fromkeys(
                _safe_markdown(model) for channel, model in counts if channel == "default"
            )
        )
        status = f"{models} · {len(calls)} 次调用"
        if stage_text:
            status += f"（{stage_text}）"  # noqa: RUF001
    else:
        status = "；".join(
            f"{_safe_markdown(channel)}/{_safe_markdown(model)} × {count}"  # noqa: RUF001
            for (channel, model), count in counts.items()
        )
    if coverage is not None and coverage.model_calls > len(calls):
        status += f"，同提交累计 {coverage.model_calls} 次"
    return status


def _channel_anomaly_status(calls: list[dict]) -> str:
    counts: dict[str, int] = {}
    for call in calls:
        error_code = call.get("error_code")
        if isinstance(error_code, str) and error_code:
            counts[error_code] = counts.get(error_code, 0) + 1
    if not counts:
        return ""
    return "；".join(
        f"{_safe_code_span(error_code)} × {count}"  # noqa: RUF001
        for error_code, count in counts.items()
    )


def _channel_recovery_status(calls: list[dict]) -> str:
    retries = sum(1 for call in calls if call.get("stage") in {"format_retry", "location_retry"})
    transitions = 0
    previous: dict[tuple[object, object], dict] = {}
    for call in calls:
        key = (call.get("batch"), call.get("stage"))
        last = previous.get(key)
        if last is not None and last["channel"] != call["channel"] and last.get("error_code"):
            transitions += 1
        previous[key] = call
    parts: list[str] = []
    if retries:
        parts.append(f"重试 {retries} 次")
    if transitions:
        parts.append(f"渠道轮换 {transitions} 次")
    return "；".join(_safe_markdown(part) for part in parts)


def _render_details_table(rows: Sequence[tuple[str, str]]) -> str:
    lines = ["| 项目 | 说明 |", "| --- | --- |"]
    lines.extend(f"| {dimension} | {status} |" for dimension, status in rows)
    return "\n".join(lines)


def _evidence_counts(*, evidence: RepositoryEvidence | None = None) -> tuple[int, int]:
    if evidence is not None:
        return len(evidence.requested), evidence.context_chars
    return 0, 0


def _failed_batch_paths(failed_batches: Iterable[_BatchOutcome]) -> list[str]:
    paths: list[str] = []
    for outcome in failed_batches:
        for chunk in outcome.batch.chunks:
            if chunk.path not in paths:
                paths.append(chunk.path)
    return paths


def _action_path(value: str) -> str:
    # Reuse the established path neutralizer (HTML, Markdown links, URLs,
    # quick actions and mentions) and keep the list item on one line.
    return _safe_path(value).replace("\n", " ")


def _failure_reason(error_code: str) -> str:
    messages = {
        "model_call_budget": "超出模型调用预算",
        "agent_task_timeout": "审查任务超时",
        "invalid_model_schema": "模型返回格式异常",
        "invalid_semantic_model_schema": "模型复核返回格式异常",
        "semantic_verification_failed": "模型复核结果校验未通过",
        "invalid_location": "问题行号超出可定位范围",
        "model_call_failed": "模型调用失败",
        "model_response_too_large": "模型返回内容超出大小限制",
        "model_reasoning_too_large": "模型推理内容超出大小限制",
        "transport": "模型服务连接失败",
        "remote_http": "模型服务返回错误",
        "agent_invalid_tool_arguments": "工具调用参数异常",
        "agent_stage_budget": "关联代码查证轮次超限",
        "agent_session_budget": "审查上下文超出会话上限",
        "agent_tool_budget": "单轮工具调用超出上限",
        "agent_duplicate_tool_id": "工具调用协议异常",
        "agent_invalid_terminal": "工具调用协议异常",
        "agent_unknown_tool": "工具调用协议异常",
        "evidence_page_incomplete": "目录分页未读全",
        "evidence_incomplete": "未能读全关联代码",
        "evidence_path_denied": "源码路径命中安全访问限制",
        "evidence_file_budget": "补读源码超出预算上限",
        "evidence_context_budget": "补读源码超出预算上限",
        "evidence_unavailable": "GitLab 源码读取暂时不可用",
        "evidence_base_unavailable": "基线提交不可用，无法比对历史源码",
        "evidence_scope_mismatch": "源码取证校验失败",
        "evidence_redaction_failed": "源码取证校验失败",
        "evidence_invalid_range": "读取行号超出文件范围",
        "evidence_invalid_page": "无效分页页码",
        "context_check_required": "关联上下文核查未完成",
        "invalid_context_check": "关联上下文核查未完成",
        "invalid_evidence_reference": "关联上下文核查未完成",
    }
    if error_code.startswith("evidence_"):
        return "未能读全关联代码"
    return messages.get(error_code, "审查过程出错")


def _coverage_gap_pairs(
    coverage: ReviewInput,
    failed_batches: Iterable[_BatchOutcome] = (),
) -> tuple[tuple[str, str], ...]:
    gaps = [
        (path, reason)
        for path, reason in coverage.skipped
        if reason not in EXPECTED_EXCLUSION_REASONS
    ]
    seen = {path for path, _ in gaps}
    for path in _failed_batch_paths(failed_batches):
        if path not in seen:
            gaps.append((path, "batch_failed"))
            seen.add(path)
    return tuple(gaps)


def _truncation_notice(coverage: ReviewInput) -> str:
    files = coverage.file_coverage
    count = files.unreviewed if files is not None else 0
    if count <= 0:
        count = coverage.omitted_chunks
    if count > 0:
        return f"- 另有 {count} 个文件未纳入本次自动审查，详见下方审查明细。"
    return "- 另有部分文件未纳入本次自动审查，详见下方审查明细。"


def _coverage_gap_notice(
    coverage: ReviewInput,
    failed_batches: Iterable[_BatchOutcome] = (),
) -> str:
    gaps = _coverage_gap_pairs(coverage, failed_batches)
    if not gaps:
        return _truncation_notice(coverage) if coverage.truncated or coverage.omitted_chunks else ""
    if len(gaps) > _MAX_ACTION_FILE_ITEMS:
        return f"- 另有 {len(gaps)} 个文件未纳入本次自动审查，详见下方审查明细。"
    return "\n".join(
        f"- 未审：{_action_path(path)}（{_skipped_reason(reason)}）"  # noqa: RUF001
        for path, reason in gaps
    )


def _partial_no_findings_body(
    coverage: ReviewInput,
    failed_batches: Iterable[_BatchOutcome] = (),
) -> str:
    files = coverage.file_coverage
    gaps = _coverage_gap_pairs(coverage, failed_batches)
    if files is not None and (gaps or coverage.truncated or coverage.omitted_chunks):
        lines = [
            f"已审完 {files.complete}/{files.planned} 个文件（未发现问题），"  # noqa: RUF001
            "以下文件未纳入自动审查："
        ]
        notice = _coverage_gap_notice(coverage, failed_batches)
        if notice:
            lines.append(notice)
        return "\n".join(lines)
    return "部分文件因单次审查容量上限未纳入自动审查，详见下方审查明细。"


def _semantic_incomplete_body(semantic_incomplete: Iterable[CandidateIncomplete]) -> str:
    lines = ["以下位置未能读全关联代码，未得出结论："]
    seen: set[tuple[str, int]] = set()
    for item in semantic_incomplete:
        key = (item.path, item.line)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- {_safe_code_span(f'{item.path}:{item.line}')}")
    return "\n".join(lines)


def _render_semantic_incomplete_details(
    semantic_incomplete: tuple[CandidateIncomplete, ...],
) -> str:
    changed_files = {item.path for item in semantic_incomplete}
    source_files = {pair for item in semantic_incomplete for pair in item.required_sources}
    return "\n".join(
        [
            "### 候选未核实（取证不足）",  # noqa: RUF001
            f"- {len(semantic_incomplete)} 个候选因必要源码证据不足，未作为 Finding 发布。",
            f"- 涉及 {len(changed_files)} 个变更文件；必要源码文件 {len(source_files)} 个。",
        ]
    )


def _render_details(sections: Iterable[str], *, title: str = "审查明细") -> str:
    content = "\n\n".join(section.strip() for section in sections if section and section.strip())
    if not content:
        return ""
    # The blank line after ``summary`` is required for GitLab Markdown to
    # render nested content; history snapshots rely on the same layout.
    return f"<details>\n<summary>{title}</summary>\n\n" + content + "\n\n</details>"


def _render_findings(findings: Sequence[Finding]) -> str:
    severity_labels = {"P1": "🔴 P1", "P2": "🟠 P2", "P3": "🔵 P3"}
    rendered: list[str] = []
    for index, finding in enumerate(findings, start=1):
        location = _safe_code_span(f"{finding.path}:{finding.line}")
        if finding.line_type == "deleted":
            location += "（删除行）"  # noqa: RUF001
        rendered.append(
            "\n\n".join(
                [
                    f"#### {index}. {severity_labels[finding.severity]} · "
                    f"{_safe_markdown(finding.title)}",
                    location,
                    _safe_markdown(finding.body),
                ]
            )
        )
    return "\n\n".join(rendered)


def _render_review(
    response: ModelReview,
    coverage: ReviewInput,
    head_sha: str,
    *,
    failed_batches: list[_BatchOutcome] | None = None,
    evidence_status: EvidenceStatus | None = None,
    semantic_incomplete: tuple[CandidateIncomplete, ...] = (),
    summary_limit: int = _MAX_SINGLE_SUMMARY_CHARS,
) -> PublishedReview:
    findings = [
        finding for finding in response.findings if finding.confidence >= _MIN_FINDING_CONFIDENCE
    ]
    coverage_gaps = tuple(
        item for item in coverage.skipped if item[1] not in EXPECTED_EXCLUSION_REASONS
    )
    expected_exclusions = tuple(
        item for item in coverage.skipped if item[1] in EXPECTED_EXCLUSION_REASONS
    )
    coverage_status = (
        "partial"
        if coverage.truncated
        or coverage_gaps
        or coverage.failed_chunks
        or coverage.omitted_chunks
        or coverage.findings_truncated
        or semantic_incomplete
        else "complete"
    )
    if coverage.failed_chunks and not coverage.reviewed_chunks:
        coverage_status = "none"
    has_file_gaps = bool(
        coverage.truncated or coverage_gaps or coverage.failed_chunks or coverage.omitted_chunks
    )
    failed_batches = failed_batches or []
    has_batch_failure = bool(coverage.failed_chunks or failed_batches)
    pure_semantic_incomplete = bool(semantic_incomplete) and not has_batch_failure
    primary_reason = "、".join(
        dict.fromkeys(
            _failure_reason(outcome.error_code) for outcome in failed_batches if outcome.error_code
        )
    )
    p1_count = sum(1 for finding in findings if finding.severity == "P1")
    has_p1 = p1_count > 0
    result_status: Literal["error", "failed", "conditional", "passed"]
    if semantic_incomplete:
        # 未核实候选不因 P1 或其他 Finding 的存在而降级；P1 仍照常展示。
        result_status = "error"
    elif has_p1:
        result_status = "failed"
    elif coverage.failed_chunks:
        result_status = "error"
    elif findings or coverage_status == "partial":
        result_status = "conditional"
    else:
        result_status = "passed"

    if result_status == "passed":
        title = _PASSED_TITLE
    elif result_status == "failed":
        title = (
            "## AI Review · 🚫 1 个高风险问题"
            if len(findings) == 1
            else f"## AI Review · 🚫 {len(findings)} 个问题（含 {p1_count} 个 P1）"  # noqa: RUF001
        )
    elif result_status == "conditional":
        if findings:
            title = f"## AI Review · ⚠️ {len(findings)} 个问题待确认"
            if has_file_gaps:
                title += "（部分文件未审）"  # noqa: RUF001
            elif coverage.findings_truncated:
                title += "（仅展示前 10 条）"  # noqa: RUF001
        else:
            title = "## AI Review · ⚠️ 部分文件未纳入自动审查"
    elif result_status == "error" and pure_semantic_incomplete:
        if p1_count > 0:
            title = (
                "## AI Review · 🚫 1 个高风险问题，另有未核实候选"
                if len(findings) == 1
                else f"## AI Review · 🚫 {len(findings)} 个问题"
                f"（含 {p1_count} 个 P1），另有未核实候选"  # noqa: RUF001
            )
        elif findings:
            title = f"## AI Review · ⚠️ {len(findings)} 个问题，另有未核实候选"
        else:
            title = "## AI Review · ⚠️ 存在未核实候选"
    else:
        title = _ERROR_TITLE

    summary = response.summary.strip()
    safe_summary = (
        _safe_markdown(_clip_summary(summary, summary_limit))
        if summary and summary != "未生成有效审查摘要。"
        else ""
    )
    detail_sections: list[str] = []
    if result_status in {"failed", "conditional"} and findings and safe_summary:
        detail_sections.append(f"**改动说明**：{safe_summary}")

    sections = [
        "<!-- gitlab-ai-reviewer:v1 -->",
        _result_marker(
            status=result_status,
            findings=len(findings),
            coverage=coverage_status,
            evidence=evidence_status,
            findings_truncated=coverage.findings_truncated,
            reason="semantic_incomplete" if pure_semantic_incomplete else None,
        ),
        title,
    ]
    if result_status == "passed":
        if safe_summary:
            sections.append(safe_summary)
    elif result_status in {"failed", "conditional"}:
        if findings:
            sections.append(_render_findings(findings))
            notice = _coverage_gap_notice(coverage, failed_batches)
            if notice:
                sections.append(notice)
        else:
            sections.append(_partial_no_findings_body(coverage, failed_batches))
            if safe_summary:
                sections.append(safe_summary)
    else:
        if pure_semantic_incomplete:
            sections.append(
                "可审查批次已完成；存在因必要源码证据不足未核实的候选，本次结果仍阻断合并。"
            )
            sections.append(_semantic_incomplete_body(semantic_incomplete))
            if findings:
                sections.append(_render_findings(findings))
        else:
            reason = primary_reason or "审查过程出错"
            files = coverage.file_coverage
            if files is not None:
                sections.append(
                    f"{reason}，本次未审完（{files.complete}/{files.planned} 个文件完成）。"  # noqa: RUF001
                )
            else:
                sections.append(f"{reason}，本次未审完。")
            if findings:
                sections.append(_render_findings(findings))
            if semantic_incomplete:
                sections.append(_semantic_incomplete_body(semantic_incomplete))
            notice = _coverage_gap_notice(coverage, failed_batches)
            if notice:
                sections.append(notice)

    if coverage.truncated or coverage_gaps or coverage.failed_chunks or coverage.omitted_chunks:
        coverage_lines = ["### 覆盖范围不完整"]
        if coverage.truncated or coverage.omitted_chunks:
            coverage_lines.append("- 部分文件因审查预算未纳入。")
        if failed_batches:
            coverage_lines.append(f"- 失败批次：{len(failed_batches)}。")
        coverage_lines.extend(_render_skipped_groups(coverage_gaps))
        gap_paths = {path for path, _ in coverage_gaps}
        for path in _failed_batch_paths(failed_batches):
            if path not in gap_paths:
                coverage_lines.append(_render_skipped(path, "batch_failed"))
        detail_sections.append("\n".join(coverage_lines))
    if semantic_incomplete:
        detail_sections.append(_render_semantic_incomplete_details(semantic_incomplete))
    if expected_exclusions:
        exclusion_lines = ["### 按规则排除"]
        exclusion_lines.extend(_render_skipped_groups(expected_exclusions))
        detail_sections.append("\n".join(exclusion_lines))
    if coverage.findings_truncated:
        detail_sections.append(
            "### 结果展示限制\n- 去重后的高置信问题超过展示上限，仅列出优先级最高的前 10 条。"
        )

    sections.append(f"<!-- gitlab-ai-review sha:{head_sha} -->")
    return PublishedReview(
        status=result_status,
        body="\n\n".join(sections),
        detail_sections=tuple(detail_sections),
        coverage_status=coverage_status,
    )


def _safe_markdown(value: str) -> str:
    return _sanitize_markdown(value, strict=True)


def _safe_path(value: str) -> str:
    # Paths are shown outside code spans in coverage sections.  Keep ordinary
    # path punctuation readable while still neutralizing links and URLs.
    return _sanitize_markdown(value, strict=False)


def _sanitize_plain_text(value: str, *, strict: bool) -> str:
    # Remove bare backticks before URL and line-oriented escaping so an
    # attacker cannot split ``http`` + ``://evil`` or ``/approve`` to bypass
    # the protocol/quick-action neutralizers below.
    sanitized = html.escape(value.replace("`", ""), quote=False)

    # Numeric entities are rendered as the original glyphs but are not seen as
    # Markdown delimiters.  This avoids backslash-parity tricks in untrusted
    # model text and file names.
    sanitized = re.sub(
        r"(?i)\b(https?|ftp|file|mailto|javascript|data):/+",
        lambda match: f"{match.group(1)}&#58;" + "&#47;" * len(match.group(0).split(":", 1)[1]),
        sanitized,
    )
    sanitized = re.sub(r"(?i)\bwww\.", "www&#46;", sanitized)
    replacements: dict[str, str | int | None] = {
        "\\": "&#92;",
        "[": "&#91;",
        "]": "&#93;",
        "(": "&#40;",
        ")": "&#41;",
        "|": "&#124;",
    }
    if strict:
        replacements.update({"*": "&#42;", "_": "&#95;", "~": "&#126;"})
    sanitized = sanitized.translate(str.maketrans(replacements))
    sanitized = re.sub(
        r"(?m)^(\s*)([/\\#>+*\-])",
        lambda match: f"{match.group(1)}&#{ord(match.group(2))};",
        sanitized,
    )
    sanitized = re.sub(r"(?m)^(\s*)(\d+)\.", r"\1\2&#46;", sanitized)
    return sanitized.replace("@", "@\u200b")


def _sanitize_markdown(value: str, *, strict: bool) -> str:
    # Normalize all common line separators before protecting line-oriented
    # Markdown constructs such as quick actions and headings.  Strip NUL from
    # untrusted input first so the internal placeholder namespace is private.
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u2028", "\n").replace("\u2029", "\n")
    normalized = normalized.replace("\x00", "")
    if not strict:
        return _sanitize_plain_text(normalized, strict=False)

    placeholders: dict[str, str] = {}

    def protect(match: re.Match[str]) -> str:
        token = match.group(1)
        if (
            _SAFE_INLINE_CODE_TOKEN.fullmatch(token) is None
            or _INLINE_CODE_URL_PREFIX.match(token) is not None
        ):
            return match.group(0)
        placeholder = f"\x00{len(placeholders)}\x00"
        placeholders[placeholder] = f"`{token}`"
        return placeholder

    protected = _INLINE_CODE_SPAN.sub(protect, normalized)
    sanitized = _sanitize_plain_text(protected, strict=True)
    for placeholder, code_span in placeholders.items():
        sanitized = sanitized.replace(placeholder, code_span)
    return sanitized


def _safe_code_span(value: str) -> str:
    escaped = html.escape(value, quote=False).replace("`", "&#x60;")
    escaped = escaped.replace("\r", r"\r").replace("\n", r"\n").replace("@", "@\u200b")
    return f"`{escaped}`"


def _skipped_reason(reason: str) -> str:
    messages = {
        "generated": "生成文件",
        "too_large": "文件过大，GitLab 未返回 Diff",
        "sensitive_path": "敏感配置或凭据文件",
        "execution_record": "执行记录按策略不做逐文件审查",
        "ignored_path": "依赖锁文件或构建产物",
        "empty_file": "0 字节空文件",
        "binary_asset": "二进制静态资源或编译语言包",
        "non_text_diff": "没有可审查的文本 Diff",
        "file_limit": "超出单次审查文件数量上限",
        "chunk_limit": "单个审查片段超出本批输入上限",
        "batch_limit": "超出大型 MR 审查批次数量上限",
        "batch_failed": "所在审查批次中断",
        "model_call_budget": "超出模型调用预算",
        "model_call_failed": "模型调用失败",
        "agent_invalid_tool_arguments": "工具调用参数异常",
        "agent_stage_budget": "关联代码查证轮次超限",
        "agent_session_budget": "审查上下文超出会话上限",
        "agent_tool_budget": "单轮工具调用超出上限",
        "agent_duplicate_tool_id": "工具调用协议异常",
        "agent_invalid_terminal": "工具调用协议异常",
        "agent_unknown_tool": "工具调用协议异常",
        "evidence_path_denied": "源码路径命中安全访问限制",
        "evidence_file_budget": "补读源码超出预算上限",
        "evidence_context_budget": "补读源码超出预算上限",
        "evidence_unavailable": "GitLab 源码读取暂时不可用",
        "evidence_base_unavailable": "基线提交不可用，无法比对历史源码",
        "evidence_scope_mismatch": "源码取证校验失败",
        "evidence_redaction_failed": "源码取证校验失败",
        "evidence_invalid_range": "读取行号超出文件范围",
        "evidence_invalid_page": "无效分页页码",
        "evidence_page_incomplete": "目录分页未读全",
        "evidence_incomplete": "未能读全关联代码",
        "invalid_model_schema": "模型返回格式异常",
        "invalid_semantic_model_schema": "模型复核返回格式异常",
        "semantic_verification_failed": "模型复核结果校验未通过",
        "context_check_required": "关联上下文核查未完成",
        "invalid_context_check": "关联上下文核查未完成",
        "invalid_evidence_reference": "关联上下文核查未完成",
        "no_added_lines": "仅含删除或上下文行",
    }
    return messages.get(reason, f"未纳入审查（{_safe_code_span(reason)}）")  # noqa: RUF001


def _render_skipped(path: str, reason: str) -> str:
    message = _skipped_reason(reason)
    # The path is already visible in MR Changes; only the file content is kept
    # away from the model.  Escape the path before showing it.
    return f"- {_safe_path(path)}：{message}"


def _render_skipped_groups(skipped: tuple[tuple[str, str], ...]) -> list[str]:
    grouped: dict[str, list[str]] = {}
    for path, reason in skipped:
        paths = grouped.setdefault(reason, [])
        if path not in paths:
            paths.append(path)
    sections = []
    for reason, paths in grouped.items():
        if len(paths) == 1:
            sections.append(_render_skipped(paths[0], reason))
            continue
        sections.append(f"\n- {_skipped_reason(reason)}（共 {len(paths)} 个文件）")  # noqa: RUF001
        files = "\n".join(f"- {_safe_path(path)}" for path in paths)
        sections.append(
            "\n<details>\n<summary>查看未审文件列表</summary>\n\n" + files + "\n\n</details>\n"
        )
    return sections


def _render_no_reviewable_diff(
    coverage: ReviewInput,
    head_sha: str,
    *,
    evidence_status: EvidenceStatus | None = None,
) -> PublishedReview:
    # Legacy single-input reviews do not carry chunk metadata.  Preserve the
    # established ``coverage=none`` marker when no reviewable input exists;
    # batched plans with actual chunks can still report a partial budget gap.
    coverage_kind = (
        "partial"
        if coverage.total_chunks
        and (
            coverage.truncated
            or coverage.failed_chunks
            or coverage.omitted_chunks
            or any(reason not in EXPECTED_EXCLUSION_REASONS for _, reason in coverage.skipped)
        )
        else "none"
    )
    coverage_gaps = tuple(
        item for item in coverage.skipped if item[1] not in EXPECTED_EXCLUSION_REASONS
    )
    expected_exclusions = tuple(
        item for item in coverage.skipped if item[1] in EXPECTED_EXCLUSION_REASONS
    )
    detail_sections: list[str] = []
    if coverage_gaps or coverage.truncated or coverage.omitted_chunks:
        skipped_lines = ["### 覆盖范围不完整"]
        if coverage.truncated:
            skipped_lines.append("- 部分文件因审查预算未纳入。")
        skipped_lines.extend(_render_skipped_groups(coverage_gaps))
        detail_sections.append("\n".join(skipped_lines))
    if expected_exclusions:
        exclusion_lines = ["### 按规则排除"]
        exclusion_lines.extend(_render_skipped_groups(expected_exclusions))
        detail_sections.append("\n".join(exclusion_lines))

    sections = [
        "<!-- gitlab-ai-reviewer:v1 -->",
        _result_marker(
            status="conditional",
            findings=0,
            coverage=coverage_kind,
            evidence=evidence_status,
            reason="no_reviewable_diff",
        ),
        "## AI Review · ⚪ 跳过自动审查",
    ]
    if coverage_gaps:
        if len(coverage_gaps) > _MAX_ACTION_FILE_ITEMS:
            sections.append(
                f"共 {len(coverage_gaps)} 个文件无可审查的新增文本代码，详见下方审查明细。"
            )
        else:
            sections.append(
                "\n".join(
                    f"- {_action_path(path)}（{_skipped_reason(reason)}）"  # noqa: RUF001
                    for path, reason in coverage_gaps
                )
            )
    else:
        sections.append("仅包含依赖锁文件、生成产物或空文件，无可审查的新增代码。")
    sections.append(f"<!-- gitlab-ai-review sha:{head_sha} -->")
    return PublishedReview(
        status="conditional",
        body="\n\n".join(sections),
        detail_sections=tuple(detail_sections),
        coverage_status=coverage_kind,
    )


def _final_report_body(
    body: str,
    request: ReviewRequest,
    review_mode: str,
    *,
    evidence_status: EvidenceStatus | None = None,
    evidence: RepositoryEvidence | None = None,
    detail_sections: Sequence[str] = (),
    coverage: ReviewInput | None = None,
    coverage_status: str | None = None,
    failed_batches: Sequence[_BatchOutcome] = (),
    evidence_incomplete: bool = False,
) -> str:
    if request.context is not None:
        body += "\n\n<!-- gitlab-ai-review-context:v1 identity=" + request.context.identity + " -->"

    rows: list[tuple[str, str]] = []
    if coverage is not None:
        rows.append(
            (
                "审查范围",
                _coverage_table_status(
                    coverage,
                    coverage_status=coverage_status or "none",
                ),
            )
        )
    files, _ = _evidence_counts(evidence=evidence)
    if evidence_status is not None:
        evidence_cell = _evidence_table_status(
            evidence_status,
            files=files,
            interrupted=evidence_incomplete,
        )
        if evidence_cell:
            rows.append(("关联查阅", evidence_cell))
    calls = request.channel_calls
    if calls or (coverage is not None and coverage.model_calls > 0):
        rows.append(("执行记录", _channel_table_status(calls, coverage)))
    if anomalies := _channel_anomaly_status(calls):
        rows.append(("异常记录", anomalies))
    if recovery := _channel_recovery_status(calls):
        rows.append(("重试与轮换", recovery))
    if coverage is not None and coverage.redacted_paths:
        rows.append(
            (
                "脱敏保护",
                f"已自动打码 {len(coverage.redacted_paths)} 个文件中的疑似凭据或长串",
            )
        )

    sections = list(detail_sections)
    if rows:
        table = _render_details_table(rows)
        insert_at = 1 if sections and sections[0].startswith("**改动说明**：") else 0
        sections.insert(insert_at, table)

    title = "审查明细"
    if coverage is not None and (file_coverage := coverage.file_coverage) is not None:
        title = f"审查明细（{file_coverage.complete}/{file_coverage.planned} 文件）"  # noqa: RUF001
    if details := _render_details(sections, title=title):
        body += "\n\n" + details
    return _append_history_metadata(body, review_mode, request.channel_calls, request)


def _append_history_metadata(
    body: str, review_mode: str, calls: list[dict], request: ReviewRequest
) -> str:
    models = list(
        dict.fromkeys(
            model
            for call in calls
            if (model := call.get("model")) and re.fullmatch(r"[A-Za-z0-9._-]{1,100}", model)
        )
    )
    identity = (
        request.checkpoint_delivery_id
        or f"direct:{request.project_id}:{request.mr_iid}:{request.head_sha}"
    )
    task_id = hashlib.sha256(identity.encode()).hexdigest()
    report_time = datetime.now(UTC).isoformat(timespec="seconds")
    marker = (
        "<!-- gitlab-ai-review-meta:v2 "
        f"mode={review_mode} models={','.join(models)} task={task_id} time={report_time} -->"
    )
    return body + "\n\n" + marker


def _render_runtime_failure(
    error_code: str,
    head_sha: str,
    *,
    evidence_status: EvidenceStatus | None = None,
) -> PublishedReview:
    if re.fullmatch(r"[a-z][a-z0-9_]{0,63}", error_code) is None:
        raise ValueError("invalid review error code")
    reason = _failure_reason(error_code)
    sections = [
        "<!-- gitlab-ai-reviewer:v1 -->",
        _result_marker(status="error", evidence=evidence_status, reason=error_code),
        _ERROR_TITLE,
        f"{reason}，本次未审完。",
        f"<!-- gitlab-ai-review sha:{head_sha} -->",
    ]
    return PublishedReview(
        status="error",
        body="\n\n".join(sections),
    )
