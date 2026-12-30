import asyncio
import hashlib
import html
import json
import logging
import math
import re
import string
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_reviewer.channels import (
    ModelChannels,
    ModelChannelsUnavailable,
    SelectedChannel,
    channel_failure,
    restore_single_channel_calls,
)
from ai_reviewer.diffing import (
    EXPECTED_EXCLUSION_REASONS,
    DiffFile,
    DiffLimits,
    FileCoverage,
    ReviewBatch,
    ReviewInput,
    ReviewPlan,
    build_file_coverage,
    build_review_plan,
    is_binary_asset_diff_file,
    is_context_path_allowed,
    is_execution_record,
    is_sensitive_path,
)
from ai_reviewer.evidence import (
    EVIDENCE_POLICY,
    MAX_CONTEXT_CHARS,
    MAX_FILES,
    MAX_SEMANTIC_STAGE_TURNS,
    MAX_SESSION_BYTES,
    MAX_STAGE_TURNS,
    MAX_TOOL_USES_PER_TURN_HARD,
    MAX_TOOLS_PER_TURN,
    EvidenceBatch,
    EvidenceError,
    RepositoryEvidence,
    RepositoryPort,
    complete_source_paths,
    evidence_tools,
    source_total_lines_consistent,
)
from ai_reviewer.gitlab import MergeRequestSnapshot, ReviewGateStatus
from ai_reviewer.model import (
    AgentTurn,
    ModelCallContext,
    ModelResponseError,
    model_call_context,
    rule_profiles_for_paths,
)
from ai_reviewer.review_context import ReviewContext, prompt_json

_FILE_METADATA_CONCURRENCY = 8
_REVIEW_TOP_LEVEL_FIELDS = ("summary", "findings")
_REVIEW_FINDING_FIELDS = (
    "severity",
    "path",
    "line",
    "line_type",
    "title",
    "body",
    "confidence",
)
_MAX_SCHEMA_ISSUES = 8
_MIN_FINDING_CONFIDENCE = 0.8
_HYBRID_STAGE2_MIN_FINDING_CONFIDENCE = 0.6
_CHECKPOINT_CONTEXT_VERSION = "review-contract-v34"
_EVIDENCE_ID_PATTERN = re.compile(r"^(diff|source|locator):[a-f0-9]{24}$")
_EVIDENCE_ID_PREFIXES = frozenset({"diff", "source", "locator"})
_RECOVERABLE_TOOL_ERRORS = frozenset(
    {
        "agent_invalid_tool_arguments",
        "evidence_invalid_range",
        "evidence_invalid_page",
        "evidence_context_budget",
    }
)
_RECOVERABLE_TOOL_INSTRUCTIONS = {
    "agent_invalid_tool_arguments": (
        "修正只读工具参数后重试；注意必填字段、类型、取值范围，且不要传未定义字段。"
    ),
    "evidence_invalid_range": "读取行号超出文件范围，请调整 start_line/end_line 后重试。",
    "evidence_invalid_page": ("无效分页页码，请从第 1 页开始或使用已返回的 next_page 后重试。"),
    "evidence_context_budget": (
        "本次读取选区超出本批剩余源码字符额度，请围绕待核实位置缩小 start_line..end_line "
        "后重读；若确实需要整份文件而无法容纳，请将该候选标为 incomplete。"
    ),
}
_INVALID_PATH_INSTRUCTION = (
    '路径格式无效，请使用规范的仓库相对路径重试：根目录传 ""，'
    '子目录如 "src"，文件如 "src/app.py"；不要带前导或末尾 "/"，'
    '不要用 "."、"./" 或 ".."。'
)
_INVALID_PATH_FINAL_INSTRUCTION = (
    "路径格式无效。下一轮为最后 1 轮且不再允许调用工具，"
    "请基于现有证据只输出单个合法纯 JSON 对象，"
    "不得包含任何解释文字或 Markdown 代码块"
    "（仍无法证实的候选请标为 incomplete）。"  # noqa: RUF001
)
_OVERFLOW_TOOL_INSTRUCTION = (
    f"本轮最多执行 {MAX_TOOLS_PER_TURN} 个只读工具，"
    f"前 {MAX_TOOLS_PER_TURN} 个已按顺序执行，当前调用已延后。"
    "请在下一轮拆分未完成的取证调用，不要重复已返回结果的调用。"
)
_OVERFLOW_TOOL_FINAL_INSTRUCTION = (
    f"本轮最多执行 {MAX_TOOLS_PER_TURN} 个只读工具，"
    f"前 {MAX_TOOLS_PER_TURN} 个已按顺序执行，当前调用已延后。"
    "下一轮为最后 1 轮，不再允许调用工具，只能输出单个合法纯 JSON 对象，"
    "不得包含任何解释文字或 Markdown 代码块；按最初任务约束保留 evidence_ids，"
    "仍无法证实的候选请标为 incomplete，不得伪造证据或扩展 Finding 定位。"
)
_SEMANTIC_FINAL_ENVELOPE_REMINDER = (
    "findings 必须为空数组 []；必须对 candidate_review 中每个 candidate_id "
    "在 candidate_decisions 中恰好返回一条裁决（keep、exclude 或 incomplete），"  # noqa: RUF001
    "不得新增、改写或遗漏候选；保留真实 evidence_ids 与合法 context_checks 关系，"
    "无法证实的候选标为 incomplete。"
)
_SEMANTIC_CORRECTION_INSTRUCTION = (
    "禁止调用任何工具。下一轮只输出单个合法纯 JSON 对象，"
    "不得包含任何解释文字或 Markdown 代码块。" + _SEMANTIC_FINAL_ENVELOPE_REMINDER
)
_SEMANTIC_REFERENCE_CORRECTION_INSTRUCTION = (
    "禁止调用任何工具。下一轮只输出单个合法纯 JSON 对象，"
    "不得包含任何解释文字或 Markdown 代码块。"
    "严禁编造、截断或改写证据 ID，不得把文件路径、search_code 或 not_found 结果"
    "当作 evidence_id。candidate_diff_evidence_ids 仅提供候选变更行对应的 diff: ID；"
    "如需引用 source: 或目录 locator: ID，必须从前文真实 tool_result 或 source_evidence "
    "逐字核对完整 24 位 ID；无法核对对应源码证据的候选必须标为 incomplete。"
    "同时确保 context_checks 中 check_id 唯一，被 context_check_ids 引用的 check_id "
    "均已定义。" + _SEMANTIC_FINAL_ENVELOPE_REMINDER
)
_ABSENCE_CHECK_INSTRUCTION = (
    "候选的缺失类结论仍未完成核查。请按该候选的 required_context_check 补齐："
    "implementation 若裁定 keep，须对候选文件所在侧(新增行读 head，删除行读 base)"
    "调用 read_file：start_line=1，end_line 覆盖到文件末尾，不要传未定义的 complete_file 参数；"
    "可单次读完或分多段连续/重叠读取，合并覆盖完整行号区间后，把 source: 证据 ID 写入 "
    'status="complete"、check_type="implementation"、scope 为该候选路径的 context_check'
    "(complete_file=true 仅表示单次读完，分片以完整行区间覆盖为准)；"
    "若裁定 exclude，不要求 context_check 或完整文件覆盖，但必须在 decision.evidence_ids "
    "或关联 context_check 的 evidence_ids 中引用至少一条同候选文件所在侧 SHA 的真实 "
    "source: 反证(可读取跨文件符号定义，单次读取无需 complete_file=true)；"
    "migration 若裁定 keep 或 exclude 均须：(a) 对候选文件所在侧(新增行读 head，删除行读 base)"
    "调用 read_file，单次或分多段覆盖完整行号区间；(b) 对 head/base 两侧对应 migrations 目录"
    "完整递归 list_files(翻完所有分页)，并完整读取相关变更迁移文件；"
    '(c) 在 status="complete"、check_type="migration"、scope="migration:<目录>"'
    "(如 migration:migrations 或 migration:<package>/migrations)的 context_check 中引用"
    "候选文件完整源码、head/base 两侧完整递归目录扫描与相关变更迁移文件全文的证据 ID。"
    "仍无法证实的候选请标为 incomplete，不得伪造证据。"
)
_ABSENCE_CHECK_FINAL_INSTRUCTION = (
    "下一轮禁止调用工具。请基于已有证据按 required_context_check 补齐 context_checks"
    "(keep 须覆盖候选文件完整行号区间，"
    "exclude 对 implementation 须已有同 SHA 真实 source: 反证)，"
    "或将无法证实的候选标为 incomplete，并严格只输出单个合法纯 JSON 对象"
    "(不得包含任何解释文字或 Markdown 代码块)，同步给出合法 candidate_decisions 与 evidence_ids。"
)
_RECOVERABLE_TOOL_NAMES = frozenset({"list_files", "search_code", "read_file"})
logger = logging.getLogger(__name__)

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


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Literal["P1", "P2", "P3"]
    path: str = Field(min_length=1, max_length=500)
    line: int = Field(ge=1)
    line_type: Literal["added", "deleted"] = "added"
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=2_000)
    confidence: float = Field(ge=0, le=1)


class ModelReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1, max_length=4_000)
    findings: list[Finding] = Field(max_length=10)


class AgentFinding(Finding):
    model_config = ConfigDict(extra="forbid", strict=True)
    evidence_ids: list[str] = Field(min_length=1, max_length=20)
    context_check_ids: list[str] = Field(default_factory=list, max_length=10)


class AgentContextCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    check_id: str = Field(pattern=r"^check:[a-f0-9]{12}$")
    check_type: Literal["implementation", "migration"]
    scope: str = Field(min_length=1, max_length=500)
    status: Literal["complete", "incomplete"]
    evidence_ids: list[str] = Field(max_length=20)


class AgentCandidateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    candidate_id: str = Field(pattern=r"^candidate:[a-f0-9]{24}$")
    decision: Literal["keep", "exclude", "incomplete"]
    evidence_ids: list[str] = Field(min_length=1, max_length=20)
    context_check_ids: list[str] = Field(default_factory=list, max_length=10)


class AgentReview(ModelReview):
    model_config = ConfigDict(extra="forbid", strict=True)
    findings: list[AgentFinding] = Field(max_length=10)
    context_checks: list[AgentContextCheck] = Field(default_factory=list, max_length=20)
    candidate_decisions: list[AgentCandidateDecision] = Field(default_factory=list, max_length=10)


@dataclass(frozen=True, slots=True)
class ReviewRequest:
    project_id: int
    mr_iid: int
    head_sha: str
    lease_guard: Callable[[], None] | None = field(default=None, compare=False, repr=False)
    checkpoint_key: str | None = field(default=None, compare=False, repr=False)
    checkpoint_delivery_id: str | None = field(default=None, compare=False, repr=False)
    checkpoint_lease_id: str | None = field(default=None, compare=False, repr=False)
    checkpoint_now: Callable[[], float] | None = field(default=None, compare=False, repr=False)
    # Worker-backed requests use these callbacks to make the review-head-wide
    # model-call budget durable across deliveries, retries and process recovery.
    # Direct coordinator callers can omit them and retain the in-process budget.
    model_call_count: Callable[[], int] | None = field(default=None, compare=False, repr=False)
    model_call_reserver: Callable[[], bool] | None = field(default=None, compare=False, repr=False)
    execution_started_at: float | None = field(default=None, compare=False, repr=False)
    channel_calls: list[dict] = field(default_factory=list, compare=False, repr=False)

    context: ReviewContext | None = field(default=None, compare=False, repr=False)
    context_observer: Callable[[ReviewContext], None] | None = field(
        default=None, compare=False, repr=False
    )
    max_prompt_chars: int | None = field(default=None, compare=False, repr=False)

    def require_active_lease(self) -> None:
        if self.lease_guard is not None:
            self.lease_guard()


@dataclass(frozen=True, slots=True)
class ReviewResult:
    status: str
    gate_status: ReviewGateStatus | None = None


@dataclass(frozen=True, slots=True)
class PublishedReview:
    status: ReviewGateStatus
    body: str
    # Sections merged into the single collapsed review-details block by
    # ``_final_report_body``.  Keeping them separate from ``body`` lets every
    # early-return path share one disclosure wrapper without re-parsing text.
    detail_sections: tuple[str, ...] = ()
    coverage_status: str | None = None


class ReviewValidationError(ValueError):
    def __init__(
        self,
        error_code: Literal[
            "invalid_location",
            "invalid_model_schema",
            "invalid_semantic_model_schema",
            "semantic_verification_failed",
        ],
        message: str,
        *,
        schema_issues: tuple[str, ...] = (),
        json_diagnostics: dict[str, str | int] | None = None,
        semantic_diagnostics: dict[str, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.schema_issues = schema_issues
        self.json_diagnostics = json_diagnostics or {}
        self.semantic_diagnostics = semantic_diagnostics or {}


class GitLabPort(RepositoryPort, Protocol):
    async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot: ...

    async def get_diffs(self, project_id: int, mr_iid: int) -> list[DiffFile]: ...

    async def get_file_size(self, project_id: int, path: str, ref: str) -> int | None: ...

    async def begin_review(
        self,
        project_id: int,
        mr_iid: int,
        head_sha: str,
        body: str,
        *,
        lease_guard: Callable[[], None] | None = None,
    ) -> bool: ...

    async def publish_review(
        self,
        project_id: int,
        mr_iid: int,
        head_sha: str,
        status: ReviewGateStatus,
        body: str,
        *,
        lease_guard: Callable[[], None] | None = None,
    ) -> bool: ...


class ModelPort(Protocol):
    async def review(self, prompt: str) -> str: ...
    async def review_turn(self, messages: list[dict], *, tools: list[dict]) -> AgentTurn: ...


class ReviewCheckpointPort(Protocol):
    def load_review_checkpoints(
        self,
        review_key: str,
        head_sha: str,
        plan_hash: str,
    ) -> dict[int, dict[str, object]]: ...

    def save_review_checkpoint(
        self,
        review_key: str,
        head_sha: str,
        plan_hash: str,
        batch_index: int,
        result: dict[str, object],
        *,
        delivery_id: str | None = None,
        lease_id: str | None = None,
        now: float | None = None,
    ) -> bool: ...


@dataclass
class _ModelCallBudget:
    limit: int
    used: int = 0

    def acquire(self, reserver: Callable[[], bool] | None = None) -> bool:
        if self.used >= self.limit:
            return False
        if reserver is not None and not reserver():
            return False
        self.used += 1
        return True


@dataclass(frozen=True, slots=True)
class CandidateIncomplete:
    """候选级缺证的安全元数据；不包含正文、源码、prompt 或模型响应。"""

    candidate_id: str
    path: str
    line: int
    required_sources: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class _BatchOutcome:
    batch: ReviewBatch
    response: ModelReview | None = None
    error_code: str | None = None
    model_calls: int = 0
    stage: str = "initial"
    schema_issues: tuple[str, ...] = ()
    json_diagnostics: dict[str, str | int] = field(default_factory=dict)
    semantic_diagnostics: dict[str, int] = field(default_factory=dict)
    evidence_diagnostics: dict[str, object] = field(default_factory=dict, repr=False)
    evidence_metadata: dict[str, dict] = field(default_factory=dict, repr=False)
    evidence_refs: tuple[tuple[str, ...], ...] = ()
    agent_calls: dict[str, int] = field(default_factory=dict)
    evidence_files: tuple[tuple[str, str], ...] = ()
    context_chars: int = 0
    evidence_completion: dict = field(default_factory=dict, repr=False)
    channel_calls: tuple[dict, ...] | None = None
    semantic_incomplete: tuple[CandidateIncomplete, ...] = ()


class _ModelCallFailure(RuntimeError):
    def __init__(self, error_code: str) -> None:
        super().__init__(error_code)
        self.error_code = error_code


class _BatchScopeStop(RuntimeError):
    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


@dataclass(frozen=True, slots=True)
class _ReviewFailure:
    """Diff 初审/语义复核的失败结果；调用方决定如何发布或记录。"""

    error_code: str
    stage: str
    error: ReviewValidationError | None = None


class ReviewCoordinator:
    def __init__(
        self,
        gitlab: GitLabPort,
        model: ModelPort,
        limits: DiffLimits,
        *,
        allowed_projects: frozenset[int],
        allowed_target_branches: frozenset[str],
        checkpoint_store: ReviewCheckpointPort | None = None,
        checkpoint_context: str = "",
        review_mode: Literal["hybrid", "agent"] = "hybrid",
        agent_execution_timeout_seconds: float = 1800,
        channels: ModelChannels | None = None,
        release_limits: DiffLimits | None = None,
        max_context_chars: int = MAX_CONTEXT_CHARS,
    ) -> None:
        self._gitlab = gitlab
        self._model = model
        self._limits = limits
        self._release_limits = release_limits
        self._allowed_projects = allowed_projects
        self._allowed_target_branches = allowed_target_branches
        self._checkpoint_store = checkpoint_store
        if channels is not None and any(
            channel.settings.api_mode not in {"responses_sse", "claude_messages"}
            for channel in channels.channels
        ):
            raise ValueError("review channels require a supported streaming protocol")
        self._channels = channels
        if not isinstance(checkpoint_context, str) or len(checkpoint_context) > 2_000:
            raise ValueError("checkpoint context is invalid")
        self._checkpoint_context = checkpoint_context
        if review_mode not in {"hybrid", "agent"}:
            raise ValueError("invalid review mode")
        if not 0 < agent_execution_timeout_seconds <= 1800:
            raise ValueError("invalid agent execution timeout")
        if (
            isinstance(max_context_chars, bool)
            or not isinstance(max_context_chars, int)
            or not 1_000 <= max_context_chars <= 1_000_000
        ):
            raise ValueError("invalid source context character budget")
        self._review_mode = review_mode
        self._agent_execution_timeout_seconds = agent_execution_timeout_seconds
        self._max_context_chars = max_context_chars

    async def aclose(self) -> None:
        """关闭去重后的模型客户端；首个关闭异常在其余客户端关闭完成后重抛。"""
        reviewers = [self._model]
        if self._channels is not None:
            reviewers.extend(channel.reviewer for channel in self._channels.channels)
        seen: set[int] = set()
        first_error: BaseException | None = None
        for reviewer in reviewers:
            identity = id(reviewer)
            if identity in seen:
                continue
            seen.add(identity)
            close = getattr(reviewer, "aclose", None)
            if not callable(close):
                continue
            try:
                await close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    async def review(self, request: ReviewRequest) -> ReviewResult:
        started = request.execution_started_at
        remaining = self._agent_execution_timeout_seconds
        if started is not None:
            remaining -= max(0, time.monotonic() - started)
        try:
            async with asyncio.timeout(max(0, remaining)):
                try:
                    return await self._review(request)
                except _BatchScopeStop as stop:
                    return ReviewResult(status=stop.status)
        except TimeoutError as error:
            _diagnostic(request, "execution", 0, "agent_task_timeout")
            raise ModelResponseError(
                "agent_task_timeout", "agent execution deadline exceeded"
            ) from error

    async def _review(self, request: ReviewRequest) -> ReviewResult:
        if request.project_id not in self._allowed_projects:
            return ReviewResult(status="out_of_scope")
        request.require_active_lease()
        snapshot = await self._gitlab.get_merge_request(request.project_id, request.mr_iid)
        status = self._scope_status(snapshot, request.head_sha, context=request.context)
        if status is not None:
            return ReviewResult(status=status)

        request = replace(request, context=ReviewContext.build(snapshot, []))
        if request.context_observer is not None:
            request.context_observer(request.context)
        should_review = await self._gitlab.begin_review(
            request.project_id,
            request.mr_iid,
            request.head_sha,
            _render_pending(request.head_sha),
            lease_guard=request.require_active_lease,
        )
        if not should_review:
            return await self._classify_begin_decline(request)

        request.require_active_lease()
        snapshot = await self._gitlab.get_merge_request(request.project_id, request.mr_iid)
        status = self._scope_status(snapshot, request.head_sha, context=request.context)
        if status is not None:
            return ReviewResult(status=status)

        request.require_active_lease()
        diffs = await self._gitlab.get_diffs(request.project_id, request.mr_iid)
        request = replace(request, context=ReviewContext.build(snapshot, diffs))
        if request.context_observer is not None:
            request.context_observer(request.context)
        limits = self._limits
        if (
            self._review_mode == "hybrid"
            and self._release_limits is not None
            and snapshot.source_branch == "dev"
            and snapshot.target_branch == "main"
        ):
            limits = self._release_limits
        diffs = await self._mark_zero_byte_files(request, snapshot, diffs, limits=limits)
        repository = RepositoryEvidence(
            self._gitlab,
            request.project_id,
            request.head_sha,
            snapshot.base_sha,
            frozenset(
                path
                for file in diffs
                if file.generated
                for path in (file.path, file.old_path)
                if path
            ),
            target_branch=snapshot.target_branch,
            max_context_chars=self._max_context_chars,
        )
        request = replace(
            request,
            # max_total_chars 是 Diff 预算；hybrid 初审与恢复反馈合计的请求字符
            # 上限在此按 Diff 预算加上下文信封、max_context_chars 源码预算
            # 与固定余量计算，源码取证本身仍由 max_context_chars 单独约束。
            max_prompt_chars=limits.max_total_chars
            + len(request.context.envelope)
            + self._max_context_chars
            + 40_000
            if self._review_mode == "hybrid"
            else None,
        )
        # hybrid 与 agent 统一走批次路径，即使上限为 1，以保留 checkpoint 与
        # 真实模型调用归属。
        return await self._review_batched(request, diffs, evidence=repository, limits=limits)

    async def _mark_zero_byte_files(
        self,
        request: ReviewRequest,
        snapshot: MergeRequestSnapshot,
        diffs: list[DiffFile],
        *,
        limits: DiffLimits,
    ) -> list[DiffFile]:
        candidates: list[tuple[int, str, str]] = []
        for index, file in enumerate(diffs):
            if is_binary_asset_diff_file(file):
                continue
            if len(candidates) >= limits.max_files:
                break
            if file.diff or file.generated or file.too_large:
                continue
            if limits.exclude_execution_records and is_execution_record(file.path):
                continue
            if file.deleted_file:
                if snapshot.base_sha is None or file.old_path is None:
                    continue
                path = file.old_path
                ref = snapshot.base_sha
            elif file.new_file or file.renamed_file:
                path = file.path
                ref = request.head_sha
            else:
                continue
            if is_sensitive_path(file.path) or is_sensitive_path(path):
                continue
            candidates.append((index, path, ref))

        classified = list(diffs)
        for start in range(0, len(candidates), _FILE_METADATA_CONCURRENCY):
            batch = candidates[start : start + _FILE_METADATA_CONCURRENCY]
            request.require_active_lease()
            sizes = await asyncio.gather(
                *(
                    self._gitlab.get_file_size(request.project_id, path, ref)
                    for _, path, ref in batch
                )
            )
            request.require_active_lease()
            for (index, _, _), size in zip(batch, sizes, strict=True):
                if size == 0:
                    classified[index] = replace(classified[index], is_zero_byte=True)
        return classified

    async def _review_batched(
        self,
        request: ReviewRequest,
        diffs: list[DiffFile],
        *,
        evidence: RepositoryEvidence,
        limits: DiffLimits,
    ) -> ReviewResult:
        plan = build_review_plan(diffs, limits)
        if not plan.batches:
            coverage = _coverage_from_plan(plan)
            request.require_active_lease()
            snapshot = await self._gitlab.get_merge_request(request.project_id, request.mr_iid)
            status = self._scope_status(snapshot, request.head_sha, context=request.context)
            if status is not None:
                return ReviewResult(status=status)
            if (
                snapshot.base_sha != evidence.base_sha
                or snapshot.target_branch != evidence.target_branch
            ):
                return ReviewResult(status="stale")
            evidence_status = _evidence_status(evidence=evidence)
            review = _render_no_reviewable_diff(
                coverage,
                request.head_sha,
                evidence_status=evidence_status,
            )
            review = replace(
                review,
                body=_final_report_body(
                    review.body,
                    request,
                    self._review_mode,
                    evidence_status=evidence_status,
                    evidence=evidence,
                    detail_sections=review.detail_sections,
                    coverage=coverage,
                    coverage_status=review.coverage_status,
                ),
            )
            published = await self._gitlab.publish_review(
                request.project_id,
                request.mr_iid,
                request.head_sha,
                review.status,
                review.body,
                lease_guard=request.require_active_lease,
            )
            if not published:
                return ReviewResult(status="stale")
            return ReviewResult(status="no_reviewable_diff", gate_status=review.status)

        selected_batches = plan.batches[: limits.max_review_batches]
        outcomes: list[_BatchOutcome] = []
        handled_batch_indices: set[int] = set()
        budget_stop_index: int | None = None
        checkpoints: dict[int, dict[str, object]] = {}
        checkpoint_plan_hash = self._checkpoint_plan_hash(
            plan, evidence=evidence, context=request.context, limits=limits
        )
        if self._checkpoint_store is not None and request.checkpoint_key is not None:
            checkpoints = self._checkpoint_store.load_review_checkpoints(
                request.checkpoint_key,
                request.head_sha,
                checkpoint_plan_hash,
            )
        agent_progress_valid = True
        channel_history: dict[int, tuple[dict, ...] | None] = {}
        channel_count = len(self._channels.channels) if self._channels is not None else 1
        if self._channels is not None or self._review_mode in {"agent", "hybrid"}:
            for planned in plan.batches:
                if self._channels is not None:
                    history = self._channels.restore_calls(
                        checkpoints.get(planned.index),
                        planned.index,
                        max_calls=limits.max_review_model_calls,
                    )
                else:
                    history = restore_single_channel_calls(
                        checkpoints.get(planned.index),
                        planned.index,
                        getattr(self._model, "model_name", "unknown"),
                        review_mode=self._review_mode,
                        max_calls=limits.max_review_model_calls,
                    )
                channel_history[planned.index] = history
                if history is not None:
                    request.channel_calls.extend(history)
        for planned in plan.batches:
            state = _agent_checkpoint_state(
                planned,
                checkpoints.get(planned.index),
                evidence,
                review_mode=self._review_mode,
                max_calls=limits.max_review_model_calls,
                channel_count=channel_count,
            )
            if state is None:
                agent_progress_valid = False
                break
            evidence.requested.update(state[1])
            # 失败 checkpoint 不恢复 read_paths；本轮未重新读取时仍须
            # evidence=none，但历史源码字符峰值必须如实保留到报告。
            evidence.context_chars = max(evidence.context_chars, state[2])
        if len(evidence.requested) > MAX_FILES:
            agent_progress_valid = False
        if request.model_call_count is not None:
            budget = self._model_call_budget(request, limits=limits)
        else:
            # Direct coordinator callers may provide a checkpoint store without
            # a delivery-backed counter.  Sum validated checkpoint usage as a
            # conservative fallback so retries cannot reset the local budget.
            checkpoint_calls = sum(
                _checkpoint_model_calls(batch, checkpoints.get(batch.index))
                for batch in plan.batches
            )
            budget = _ModelCallBudget(limits.max_review_model_calls, used=checkpoint_calls)
        for batch in selected_batches:
            request.require_active_lease()
            snapshot = await self._gitlab.get_merge_request(request.project_id, request.mr_iid)
            status = self._scope_status(snapshot, request.head_sha, context=request.context)
            if status is not None:
                return ReviewResult(status=status)
            if (
                snapshot.base_sha != evidence.base_sha
                or snapshot.target_branch != evidence.target_branch
            ):
                return ReviewResult(status="stale")
            if not agent_progress_valid:
                _diagnostic(request, "initial", batch.index, "invalid_agent_checkpoint")
                outcomes.append(_BatchOutcome(batch=batch, error_code="invalid_agent_checkpoint"))
                handled_batch_indices.add(batch.index)
                continue
            cached = checkpoints.get(batch.index)
            cached_model_calls = _checkpoint_model_calls(batch, cached)
            history = channel_history.get(batch.index, ())
            if history is None:
                _diagnostic(request, "initial", batch.index, "invalid_channel_checkpoint")
                outcomes.append(_BatchOutcome(batch=batch, error_code="invalid_channel_checkpoint"))
                handled_batch_indices.add(batch.index)
                continue
            if cached is not None and cached.get("status") == "succeeded":
                cached_outcome = _outcome_from_checkpoint(
                    batch,
                    cached,
                    evidence=evidence,
                    review_mode=self._review_mode,
                    max_calls=limits.max_review_model_calls,
                    channel_count=channel_count,
                )
                if cached_outcome is not None:
                    # 恢复的成功批次不再读取源码，但报告仍须承认其已取得证据。
                    evidence.context_chars = max(
                        evidence.context_chars, cached_outcome.context_chars
                    )
                    cached_read_paths = {
                        (value["sha"], value["path"])
                        for identity, value in cached_outcome.evidence_metadata.items()
                        if identity.startswith("source:")
                        and isinstance(value.get("sha"), str)
                        and isinstance(value.get("path"), str)
                    }
                    evidence.read_paths.update(cached_read_paths)
                    # 同步恢复定位/分页披露信息，命中 checkpoint 后仍保持
                    # evidence=partial，不能因未重新定位而误报 complete。
                    restored_batch = evidence.new_batch()
                    restored_batch.read_paths = set(cached_read_paths)
                    restored_batch.restore_completion(
                        cached_outcome.evidence_completion, mirror=True
                    )
                    evidence.record_batch_search_disclosure(restored_batch)
                    # Reusing a validated result does not issue a provider
                    # call, so it remains safe even when the delivery has
                    # already exhausted its budget.  The next uncached batch
                    # will be stopped by the guard below.
                    outcomes.append(
                        replace(
                            cached_outcome,
                            channel_calls=(
                                history
                                if self._channels is not None
                                or self._review_mode in {"agent", "hybrid"}
                                else None
                            ),
                        )
                    )
                    handled_batch_indices.add(batch.index)
                    continue
            if budget.used >= budget.limit:
                budget_stop_index = batch.index
                break
            calls_before = budget.used
            trace_before = len(request.channel_calls)
            try:
                if self._review_mode == "hybrid":
                    outcome = await self._run_hybrid_batch(
                        request,
                        batch,
                        budget,
                        evidence,
                        diffs,
                        cached=cached,
                        plan_hash=checkpoint_plan_hash,
                        max_calls=limits.max_review_model_calls,
                        channel_count=channel_count,
                    )
                else:
                    outcome = await self._run_agent_batch(
                        request,
                        batch,
                        budget,
                        evidence,
                        diffs,
                        cached=cached,
                        plan_hash=checkpoint_plan_hash,
                        max_calls=limits.max_review_model_calls,
                        channel_count=channel_count,
                    )
            except _BatchScopeStop as stop:
                return ReviewResult(status=stop.status)
            except (httpx.HTTPStatusError, httpx.RequestError, ModelResponseError) as error:
                # Transport/protocol failures are rethrown to the worker's
                # retry policy, but the attempted calls must still be durable.
                # Otherwise the next delivery attempt would start at zero and
                # could exceed the configured provider budget.
                calls_used = budget.used - calls_before
                if self._checkpoint_store is not None and request.checkpoint_key is not None:
                    await self._ensure_agent_scope(request, evidence)
                    self._save_checkpoint(
                        request,
                        checkpoint_plan_hash,
                        batch.index,
                        _checkpoint_payload(
                            _BatchOutcome(
                                batch=batch,
                                error_code=_checkpoint_error_code(error),
                                model_calls=cached_model_calls + calls_used,
                                stage=getattr(error, "review_stage", "initial"),
                                channel_calls=(
                                    history + tuple(request.channel_calls[trace_before:])
                                    if self._channels is not None
                                    or self._review_mode in {"agent", "hybrid"}
                                    else None
                                ),
                                evidence_metadata=getattr(error, "evidence_metadata", {}),
                                agent_calls=getattr(error, "agent_calls", {}),
                                evidence_files=getattr(error, "evidence_files", ()),
                                context_chars=getattr(error, "context_chars", 0),
                                evidence_completion=getattr(error, "evidence_completion", {}),
                            )
                        ),
                    )
                    request.require_active_lease()
                raise
            outcome = replace(
                outcome,
                # Keep per-batch usage cumulative for stores that do not have
                # a delivery-level counter.  Production uses the durable
                # counter as the authority, but this also makes custom stores
                # fail closed across retries.
                model_calls=cached_model_calls + budget.used - calls_before,
                channel_calls=history + tuple(request.channel_calls[trace_before:])
                if self._channels is not None or self._review_mode in {"agent", "hybrid"}
                else None,
            )
            if self._checkpoint_store is not None and request.checkpoint_key is not None:
                try:
                    # Do not persist a result under the old head after a
                    # model call raced with a new push.  The checkpoint key is
                    # SHA-bound, but saving stale work still creates needless
                    # state and can confuse reconciliation if that commit is
                    # later replayed.
                    await self._ensure_agent_scope(request, evidence)
                except _BatchScopeStop as stop:
                    return ReviewResult(status=stop.status)
                saved = self._save_checkpoint(
                    request,
                    checkpoint_plan_hash,
                    batch.index,
                    _checkpoint_payload(outcome),
                )
                if saved is not True:
                    # A fenced store rejected the write because this worker
                    # no longer owns the delivery.  Re-run the lease guard so
                    # the worker takes its normal lease_lost path instead of
                    # attempting to complete a reclaimed queue item.  Treat any
                    # non-true result as a rejection: the port declares bool,
                    # but a store returning None must not read as success.
                    request.require_active_lease()
                    return ReviewResult(status="stale")
                request.require_active_lease()
            if outcome.error_code == "model_call_budget":
                # A batch that could not obtain a complete model response is
                # omitted from the aggregate.  The remaining batches are
                # explicitly marked with the same reason below, without
                # making no-op calls after the global budget is exhausted.
                budget_stop_index = batch.index
                break
            outcomes.append(outcome)
            handled_batch_indices.add(batch.index)

        successful = [outcome for outcome in outcomes if outcome.response is not None]
        failed = [outcome for outcome in outcomes if outcome.response is None]
        semantic_incomplete = _merge_semantic_incomplete(
            outcome.semantic_incomplete for outcome in outcomes
        )
        skipped = list(plan.skipped)
        omitted_chunks = 0
        for batch in plan.batches:
            if batch.index >= len(selected_batches):
                reason = "batch_limit"
            elif budget_stop_index is not None and batch.index >= budget_stop_index:
                reason = "model_call_budget"
            elif batch.index in handled_batch_indices:
                continue
            else:
                # This branch should only be reachable if a future outcome
                # type is added without updating the bookkeeping above.
                reason = "batch_failed"
            omitted_chunks += len(batch.chunks)
            skipped.extend((chunk.path, reason) for chunk in batch.chunks)
        for outcome in failed:
            reason = outcome.error_code or "batch_failed"
            skipped.extend((chunk.path, reason) for chunk in outcome.batch.chunks)
        coverage = _coverage_from_plan(
            plan,
            successful=successful,
            failed=sum(len(outcome.batch.chunks) for outcome in failed),
            omitted=omitted_chunks,
            skipped=skipped,
            model_calls=budget.used,
            incomplete_paths={item.path for item in semantic_incomplete},
        )
        merged_findings, findings_truncated = _dedupe_findings_with_truncation(
            finding for outcome in successful for finding in outcome.response.findings
        )
        response = ModelReview(
            summary=_merge_batch_summaries(successful),
            findings=merged_findings,
        )
        coverage = replace(coverage, findings_truncated=findings_truncated)

        request.require_active_lease()
        snapshot = await self._gitlab.get_merge_request(request.project_id, request.mr_iid)
        status = self._scope_status(snapshot, request.head_sha, context=request.context)
        if status is not None:
            return ReviewResult(status=status)
        if (
            snapshot.base_sha != evidence.base_sha
            or snapshot.target_branch != evidence.target_branch
        ):
            return ReviewResult(status="stale")
        evidence_status = _evidence_status(
            evidence=evidence,
            failed=failed,
            semantic_incomplete=semantic_incomplete,
        )
        review = _render_review(
            response,
            coverage,
            request.head_sha,
            failed_batches=failed,
            evidence_status=evidence_status,
            semantic_incomplete=semantic_incomplete,
            # The merged summary already applies the per-batch and total
            # limits; do not re-clip it to the single-batch budget.
            summary_limit=_MAX_TOTAL_SUMMARY_CHARS,
        )
        review = replace(
            review,
            body=_final_report_body(
                review.body,
                request,
                self._review_mode,
                evidence_status=evidence_status,
                evidence=evidence,
                detail_sections=review.detail_sections,
                coverage=coverage,
                coverage_status=review.coverage_status,
                failed_batches=failed,
                evidence_incomplete=bool(semantic_incomplete)
                or any(
                    outcome.error_code is not None
                    and outcome.error_code.startswith(("evidence_", "agent_"))
                    for outcome in failed
                ),
            ),
        )
        published = await self._gitlab.publish_review(
            request.project_id,
            request.mr_iid,
            request.head_sha,
            review.status,
            review.body,
            lease_guard=request.require_active_lease,
        )
        if not published:
            return ReviewResult(status="stale")
        return ReviewResult(status="reviewed", gate_status=review.status)

    def _model_call_budget(
        self,
        request: ReviewRequest,
        *,
        limits: DiffLimits | None = None,
    ) -> _ModelCallBudget:
        initial_calls = 0
        if request.model_call_count is not None:
            initial_calls = request.model_call_count()
            if (
                not isinstance(initial_calls, int)
                or isinstance(initial_calls, bool)
                or initial_calls < 0
            ):
                raise ValueError("invalid durable model-call counter")
        return _ModelCallBudget(
            (limits or self._limits).max_review_model_calls,
            used=initial_calls,
        )

    def _save_checkpoint(
        self,
        request: ReviewRequest,
        plan_hash: str,
        batch_index: int,
        result: dict[str, object],
    ) -> bool:
        store = self._checkpoint_store
        review_key = request.checkpoint_key
        if store is None or review_key is None:
            return True
        owner_kwargs: dict[str, object] = {}
        if request.checkpoint_delivery_id is not None or request.checkpoint_lease_id is not None:
            if request.checkpoint_delivery_id is None or request.checkpoint_lease_id is None:
                raise ValueError("checkpoint lease owner is incomplete")
            owner_kwargs = {
                "delivery_id": request.checkpoint_delivery_id,
                "lease_id": request.checkpoint_lease_id,
            }
        if request.checkpoint_now is not None:
            owner_kwargs["now"] = request.checkpoint_now()
        return store.save_review_checkpoint(
            review_key,
            request.head_sha,
            plan_hash,
            batch_index,
            result,
            **owner_kwargs,
        )

    def _checkpoint_plan_hash(
        self,
        plan: ReviewPlan,
        *,
        evidence: RepositoryEvidence | None = None,
        context: ReviewContext | None = None,
        limits: DiffLimits | None = None,
    ) -> str:
        """Bind resumable results to the active review/model contract.

        A diff-only hash is sufficient for pure input identity, but it would
        incorrectly reuse a result after changing the model, API mode, or
        reviewer prompt/schema.  The runtime supplies those values as a
        non-secret context string.  The contract version is always included,
        including for custom callers that leave the context empty.
        """

        payload = {
            "version": _CHECKPOINT_CONTEXT_VERSION,
            "requirement_context": context.fingerprint if context else None,
            "context": self._checkpoint_context,
            "plan_hash": plan.plan_hash,
            "review_mode": self._review_mode,
            "evidence": None
            if evidence is None
            else {
                "head_sha": evidence.head_sha,
                "base_sha": evidence.base_sha,
                "policy": EVIDENCE_POLICY,
                "context_check_policy": "complete-source-and-migration-directory-v2",
                "max_files": MAX_FILES,
                "target_branch": evidence.target_branch,
                "max_file_bytes": 1024 * 1024,
                "max_context_chars": evidence.max_context_chars,
                "stage_turns": MAX_STAGE_TURNS,
                "semantic_stage_turns": MAX_SEMANTIC_STAGE_TURNS,
                "tools_per_turn": MAX_TOOLS_PER_TURN,
                "tool_hard_cap": MAX_TOOL_USES_PER_TURN_HARD,
                "session_bytes": MAX_SESSION_BYTES,
                "format_recovery": "format-recovery-v5",
                "page_size": 100,
                "execution_timeout": self._agent_execution_timeout_seconds,
                "model_calls": (limits or self._limits).max_review_model_calls,
                "tools": evidence_tools(),
            },
        }
        if self._review_mode == "hybrid":
            payload["hybrid_stage2_min_confidence"] = _HYBRID_STAGE2_MIN_FINDING_CONFIDENCE
        if self._channels is not None:
            payload["channels"] = self._channels.fingerprint
        canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()

    async def _run_agent_batch(
        self,
        request: ReviewRequest,
        batch: ReviewBatch,
        budget: _ModelCallBudget,
        repository: RepositoryEvidence,
        diffs: list[DiffFile],
        *,
        cached: dict[str, object] | None,
        plan_hash: str,
        max_calls: int,
        channel_count: int,
    ) -> _BatchOutcome:
        # 会话、证据和阶段计数只属于当前批次，不挂到共享 Coordinator 上。
        evidence = repository.new_batch()
        diff_evidence = _diff_evidence(batch, repository)
        manifest = [
            {
                "path": file.path,
                "side": "base" if file.deleted_file else "head",
                "old_path": file.old_path
                if file.old_path and is_context_path_allowed(file.old_path)
                else None,
                "new_file": file.new_file,
                "deleted_file": file.deleted_file,
                "renamed_file": file.renamed_file,
            }
            for file in diffs
            if is_context_path_allowed(file.path) and not file.generated
        ]
        manifest_complete = len(manifest) == len(diffs)
        state = _agent_checkpoint_state(
            batch,
            cached,
            repository,
            review_mode=self._review_mode,
            max_calls=max_calls,
            channel_count=channel_count,
        )
        if state is None:
            return _BatchOutcome(batch=batch, error_code="invalid_agent_checkpoint")
        calls, _, evidence.chars = state
        if cached is not None:
            evidence.restore_completion(cached["evidence_completion"])
        calls_before = budget.used
        cached_model_calls = _checkpoint_model_calls(batch, cached)
        stage = "initial"

        def metadata() -> dict[str, dict]:
            return {value["evidence_id"]: value for value in diff_evidence} | evidence.metadata()

        async def progress() -> None:
            await self._ensure_agent_scope(request, repository)
            saved = self._save_checkpoint(
                request,
                plan_hash,
                batch.index,
                _checkpoint_payload(
                    _BatchOutcome(
                        batch=batch,
                        error_code="agent_interrupted",
                        stage=stage,
                        model_calls=cached_model_calls + budget.used - calls_before,
                        channel_calls=tuple(
                            call
                            for call in request.channel_calls
                            if call.get("batch") == batch.index
                        ),
                        evidence_metadata=metadata(),
                        agent_calls=dict(calls),
                        evidence_files=tuple(sorted(repository.requested)),
                        context_chars=evidence.chars,
                        evidence_completion=evidence.completion_checkpoint(),
                    )
                ),
            )
            if saved is not True:
                request.require_active_lease()
                raise _BatchScopeStop("stale")
            request.require_active_lease()

        evidence.on_progress = progress

        try:
            response, refs, semantic_incomplete = await self._run_agent_stage(
                request,
                batch,
                budget,
                evidence,
                diff_evidence,
                manifest,
                calls,
                manifest_complete=manifest_complete,
                stage=stage,
            )
            candidates = _semantic_candidates(response)
            if candidates.findings:
                stage = "semantic"
                verification, refs, semantic_incomplete = await self._run_agent_stage(
                    request,
                    batch,
                    budget,
                    evidence,
                    diff_evidence,
                    manifest,
                    calls,
                    manifest_complete=manifest_complete,
                    stage=stage,
                    candidates=candidates,
                )
                response = ModelReview(summary=response.summary, findings=verification.findings)
            repository.record_batch_search_disclosure(evidence)
            return _BatchOutcome(
                batch=batch,
                response=response,
                evidence_metadata=metadata(),
                evidence_refs=refs,
                agent_calls=calls,
                evidence_files=tuple(sorted(repository.requested)),
                context_chars=evidence.chars,
                evidence_completion=evidence.completion_checkpoint(),
                semantic_incomplete=semantic_incomplete,
            )
        except (_ModelCallFailure, EvidenceError, ReviewValidationError) as error:
            issues = getattr(error, "schema_issues", ())
            diagnostics = getattr(error, "evidence_diagnostics", None) or None
            json_diagnostics = getattr(error, "json_diagnostics", None) or None
            semantic_diagnostics = getattr(error, "semantic_diagnostics", None) or None
            _diagnostic(
                request,
                stage,
                batch.index,
                error.error_code,
                issues,
                evidence_diagnostics=diagnostics,
                json_diagnostics=json_diagnostics,
                semantic_diagnostics=semantic_diagnostics,
            )
            return _BatchOutcome(
                batch=batch,
                error_code=error.error_code,
                stage=stage,
                schema_issues=issues,
                json_diagnostics=dict(json_diagnostics) if json_diagnostics else {},
                semantic_diagnostics=(dict(semantic_diagnostics) if semantic_diagnostics else {}),
                evidence_diagnostics=dict(diagnostics) if diagnostics else {},
                evidence_metadata=metadata(),
                agent_calls=calls,
                evidence_files=tuple(sorted(repository.requested)),
                context_chars=evidence.chars,
                evidence_completion=evidence.completion_checkpoint(),
            )
        except (httpx.HTTPStatusError, httpx.RequestError, ModelResponseError) as error:
            error.review_stage = stage
            error.evidence_metadata = metadata()
            error.agent_calls = dict(calls)
            error.evidence_files = tuple(sorted(repository.requested))
            error.context_chars = evidence.chars
            error.evidence_completion = evidence.completion_checkpoint()
            _diagnostic(request, stage, batch.index, _checkpoint_error_code(error))
            raise
        finally:
            evidence.records.clear()
            evidence.on_progress = None

    async def _run_hybrid_batch(
        self,
        request: ReviewRequest,
        batch: ReviewBatch,
        budget: _ModelCallBudget,
        repository: RepositoryEvidence,
        diffs: list[DiffFile],
        *,
        cached: dict[str, object] | None,
        plan_hash: str,
        max_calls: int,
        channel_count: int,
    ) -> _BatchOutcome:
        # 初审只使用 Diff；仅有达到阈值的候选才进入只读取证复核。
        evidence = repository.new_batch()
        diff_evidence = _diff_evidence(batch, repository)
        manifest = [
            {
                "path": file.path,
                "side": "base" if file.deleted_file else "head",
                "old_path": file.old_path
                if file.old_path and is_context_path_allowed(file.old_path)
                else None,
                "new_file": file.new_file,
                "deleted_file": file.deleted_file,
                "renamed_file": file.renamed_file,
            }
            for file in diffs
            if is_context_path_allowed(file.path) and not file.generated
        ]
        manifest_complete = len(manifest) == len(diffs)
        state = _agent_checkpoint_state(
            batch,
            cached,
            repository,
            review_mode=self._review_mode,
            max_calls=max_calls,
            channel_count=channel_count,
        )
        if state is None:
            return _BatchOutcome(batch=batch, error_code="invalid_agent_checkpoint")
        calls, _, evidence.chars = state
        completion_restored = cached is None
        calls_before = budget.used
        cached_model_calls = _checkpoint_model_calls(batch, cached)
        stage = "initial"

        def restore_cached_completion() -> None:
            nonlocal completion_restored
            if cached is not None and not completion_restored:
                evidence.restore_completion(cached["evidence_completion"])
                completion_restored = True

        def metadata() -> dict[str, dict]:
            return {value["evidence_id"]: value for value in diff_evidence} | evidence.metadata()

        async def progress() -> None:
            await self._ensure_agent_scope(request, repository)
            saved = self._save_checkpoint(
                request,
                plan_hash,
                batch.index,
                _checkpoint_payload(
                    _BatchOutcome(
                        batch=batch,
                        error_code="agent_interrupted",
                        stage=stage,
                        model_calls=cached_model_calls + budget.used - calls_before,
                        channel_calls=tuple(
                            call
                            for call in request.channel_calls
                            if call.get("batch") == batch.index
                        ),
                        evidence_metadata=metadata(),
                        agent_calls=dict(calls),
                        evidence_files=tuple(sorted(repository.requested)),
                        context_chars=evidence.chars,
                        evidence_completion=evidence.completion_checkpoint(),
                    )
                ),
            )
            if saved is not True:
                request.require_active_lease()
                raise _BatchScopeStop("stale")
            request.require_active_lease()

        evidence.on_progress = progress

        try:
            initial_response, initial_failure = await self._run_hybrid_initial_review(
                request,
                batch.input,
                budget,
                batch_index=batch.index,
                capture_failures=True,
            )
            if initial_failure is not None:
                restore_cached_completion()
                return replace(
                    self._batch_failure_outcome(batch, initial_failure),
                    evidence_metadata=metadata(),
                    agent_calls=dict(calls),
                    evidence_files=tuple(sorted(repository.requested)),
                    context_chars=evidence.chars,
                    evidence_completion=evidence.completion_checkpoint(),
                )
            candidates = _semantic_candidates(
                initial_response,
                minimum_confidence=_HYBRID_STAGE2_MIN_FINDING_CONFIDENCE,
            )
            _diagnostic(
                request,
                "initial",
                batch.index,
                None,
                stage1_raw_findings=len(initial_response.findings),
                stage1_candidates=len(candidates.findings),
                stage1_filtered_below_threshold=(
                    len(initial_response.findings) - len(candidates.findings)
                ),
            )
            if not candidates.findings:
                repository.record_batch_search_disclosure(evidence)
                return _BatchOutcome(
                    batch=batch,
                    response=ModelReview(summary=initial_response.summary, findings=[]),
                    evidence_metadata=metadata(),
                    evidence_refs=(),
                    agent_calls=calls,
                    evidence_files=tuple(sorted(repository.requested)),
                    context_chars=evidence.chars,
                    evidence_completion=evidence.completion_checkpoint(),
                )
            restore_cached_completion()
            stage = "semantic"
            verification, refs, semantic_incomplete = await self._run_agent_stage(
                request,
                batch,
                budget,
                evidence,
                diff_evidence,
                manifest,
                calls,
                manifest_complete=manifest_complete,
                stage=stage,
                candidates=candidates,
            )
            repository.record_batch_search_disclosure(evidence)
            return _BatchOutcome(
                batch=batch,
                response=ModelReview(
                    summary=initial_response.summary,
                    findings=verification.findings,
                ),
                evidence_metadata=metadata(),
                evidence_refs=refs,
                agent_calls=calls,
                evidence_files=tuple(sorted(repository.requested)),
                context_chars=evidence.chars,
                evidence_completion=evidence.completion_checkpoint(),
                semantic_incomplete=semantic_incomplete,
            )
        except (_ModelCallFailure, EvidenceError, ReviewValidationError) as error:
            issues = getattr(error, "schema_issues", ())
            diagnostics = getattr(error, "evidence_diagnostics", None) or None
            json_diagnostics = getattr(error, "json_diagnostics", None) or None
            semantic_diagnostics = getattr(error, "semantic_diagnostics", None) or None
            _diagnostic(
                request,
                stage,
                batch.index,
                error.error_code,
                issues,
                evidence_diagnostics=diagnostics,
                json_diagnostics=json_diagnostics,
                semantic_diagnostics=semantic_diagnostics,
            )
            return _BatchOutcome(
                batch=batch,
                error_code=error.error_code,
                stage=stage,
                schema_issues=issues,
                json_diagnostics=dict(json_diagnostics) if json_diagnostics else {},
                semantic_diagnostics=(dict(semantic_diagnostics) if semantic_diagnostics else {}),
                evidence_diagnostics=dict(diagnostics) if diagnostics else {},
                evidence_metadata=metadata(),
                agent_calls=calls,
                evidence_files=tuple(sorted(repository.requested)),
                context_chars=evidence.chars,
                evidence_completion=evidence.completion_checkpoint(),
            )
        except (httpx.HTTPStatusError, httpx.RequestError, ModelResponseError) as error:
            restore_cached_completion()
            error_stage = getattr(error, "review_stage", stage)
            error.review_stage = error_stage
            error.evidence_metadata = metadata()
            error.agent_calls = dict(calls)
            error.evidence_files = tuple(sorted(repository.requested))
            error.context_chars = evidence.chars
            error.evidence_completion = evidence.completion_checkpoint()
            _diagnostic(request, error_stage, batch.index, _checkpoint_error_code(error))
            raise
        finally:
            evidence.records.clear()
            evidence.on_progress = None

    async def _run_agent_stage(
        self,
        request: ReviewRequest,
        batch: ReviewBatch,
        budget: _ModelCallBudget,
        evidence: EvidenceBatch,
        diff_evidence: list[dict],
        manifest: list[dict],
        calls: dict[str, int],
        *,
        manifest_complete: bool,
        stage: str,
        candidates: ModelReview | None = None,
    ) -> tuple[ModelReview, tuple[tuple[str, ...], ...], tuple[CandidateIncomplete, ...]]:
        max_turns = MAX_SEMANTIC_STAGE_TURNS if stage == "semantic" else MAX_STAGE_TURNS
        rule_profiles = (
            [] if stage == "semantic" else list(rule_profiles_for_paths(batch.input.included_paths))
        )
        include_search = self._review_mode != "hybrid"
        call_start = len(request.channel_calls)
        provided_ids = {value["evidence_id"] for value in diff_evidence}
        prompt = {
            "stage": stage,
            "review_context": request.context.payload if request.context else None,
            "task": (
                "按需核对实现、调用方和测试，仅报告本次变更引入且证据成立的问题。"
                "对声称缺少实现、返回值或迁移的候选，必须返回 context_checks；"
                "实现缺失须完整读取对应源文件。迁移缺失须核对完整 changed_files，"
                "递归分页枚举对应目录在 head/base SHA 的 migrations 子目录，"
                "并完整读取新增、删除或修改的候选迁移文件。"
            ),
            "diff": batch.input.text,
            "diff_evidence": diff_evidence,
            "changed_files": manifest,
            "changed_files_complete": manifest_complete,
            "limits": {
                "model_turns_including_retries": max_turns,
                "tools_per_turn": MAX_TOOLS_PER_TURN,
            },
        }
        if candidates is not None:
            prompt["task"] = (
                "独立复核下列固定候选 ID，可继续取证。必须对每个 ID 恰好返回一条裁决："
                "keep、exclude 或 incomplete。不得返回 findings，不得新增、改写或重新措辞候选。"
                "candidate_review 的 required_context_check 标明缺失类取证要求："
                "为 implementation 时，若裁定 keep，必须对候选文件所在侧"
                "(新增行读 head，删除行读 base)调用 read_file：start_line=1，"
                "end_line 覆盖到文件末尾，不要传未定义的 complete_file 参数；"
                "可单次读完或分多段连续/重叠读取，合并覆盖完整行号区间后，"
                '在 status="complete"、check_type="implementation"、scope 为候选路径的 '
                "context_check 中引用这些 source: 证据 ID"
                "(complete_file=true 仅表示单次读完，分片以完整行区间覆盖为准)；"
                "若裁定 exclude，不要求 context_check 或完整文件覆盖，"
                "但 decision.evidence_ids 或其关联 context_check 的 evidence_ids 中"
                "必须至少引用一条同候选文件所在侧 SHA 的真实 source: 反证"
                "(可读取跨文件符号定义，单次读取无需 complete_file=true)；"
                "为 migration 时，若裁定 keep 或 exclude，必须：(a) 同样对候选文件所在侧"
                "(新增行读 head，删除行读 base)调用 read_file，start_line=1 且 end_line "
                "覆盖到文件末尾，可单次或分多段覆盖完整行号区间；(b) 对 head/base 两侧对应 "
                "migrations 目录完整递归 list_files(翻完所有分页)，并完整读取相关变更迁移文件；"
                '(c) 在 status="complete"、check_type="migration"、scope="migration:<目录>"'
                "(如 migration:migrations 或 migration:<package>/migrations)的 context_check 中"
                "引用候选文件完整源码、head/base 两侧完整递归目录扫描与相关变更迁移文件全文的"
                "证据 ID。"
                "对 confidence < 0.8 的候选，必须通过 read_file 查证源码并引用至少一条"
                "真实 source: 证据才能裁定 keep，否则应 exclude 或标为 incomplete。"
                "context_checks 与 candidate_decisions 必须成对一致："
                'status="incomplete" 的检查项必须被对应 decision="incomplete" 的候选在 '
                "context_check_ids 中引用；"
                'keep 与 exclude 候选不得引用 status="incomplete" 的检查项；'
                '不得残留未被任何候选引用的 status="incomplete" 检查项；'
                "若某未完成项与任何候选裁决无关，不要将其写入 context_checks。"
            )
            prompt["candidate_review"] = [
                {
                    "candidate_id": _candidate_id(finding),
                    "required_context_check": _absence_claim_type(finding),
                    "finding": finding.model_dump(mode="json"),
                }
                for finding in candidates.findings
            ]
            prompt["source_evidence"] = list(evidence.records.values())
            provided_ids.update(evidence.records)
        messages = [{"role": "user", "content": prompt_json(prompt)}]
        seen_tool_ids: set[str] = set()
        attempted_channels: set[str] = set()
        bound_channel: SelectedChannel | None = None
        retried = {
            kind for kind in ("format_retry", "location_retry") if calls.get(stage + "_" + kind)
        }
        expected_candidate_ids = (
            tuple(_candidate_id(finding) for finding in candidates.findings)
            if candidates is not None
            else ()
        )
        # 候选级 diff: 映射只覆盖候选自身路径与变更行；全局 source:/locator:
        # 清单一律不回传，模型必须自行从前文 tool_result 逐字核对。
        candidate_diff_ids = (
            {
                _candidate_id(finding): [
                    "diff:" + chunk.chunk_id
                    for chunk in batch.chunks
                    if chunk.path == finding.path
                    and finding.line
                    in (
                        chunk.visible_added_lines
                        if finding.line_type == "added"
                        else chunk.visible_deleted_lines
                    )
                ]
                for finding in candidates.findings
            }
            if candidates is not None
            else {}
        )
        incomplete_candidates: tuple[CandidateIncomplete, ...] = ()
        # context_check 关系违规只纠偏 1 次，避免顽固违规模型反复消耗轮次；
        # 不改变既有 max_turns 与调用账本。
        context_check_status_retried = False
        force_no_tools_next_turn = False
        try:
            # 末轮无工具格式重试只在 ReviewValidationError 分支内临时扩展 1 轮；
            # next_round 先自增，避免各 continue 分支跳过轮次推进。
            turn_limit = max_turns
            next_round = calls.get(stage, 0) + 1
            while next_round <= turn_limit:
                round_index = next_round
                next_round += 1
                await self._ensure_agent_scope(request, evidence.repository)
                messages_bytes = len(json.dumps(messages, ensure_ascii=False).encode())
                if messages_bytes > MAX_SESSION_BYTES:
                    raise EvidenceError(
                        "agent_session_budget",
                        evidence_diagnostics={
                            "trigger": "coordinator_before_turn",
                            "bytes": messages_bytes,
                            "limit_bytes": MAX_SESSION_BYTES,
                            "message_count": len(messages),
                            "round": round_index,
                        },
                    )
                request.require_active_lease()
                if evidence.on_progress is not None:
                    await evidence.on_progress()
                _diagnostic(request, stage, batch.index, None, round_index=round_index)
                allow_tools = round_index < max_turns and not force_no_tools_next_turn
                force_no_tools_next_turn = False
                turn, bound_channel, rotated = await self._call_agent_turn(
                    request,
                    messages,
                    budget,
                    stage,
                    batch.index,
                    calls,
                    attempted_channels,
                    bound_channel,
                    allow_tools=allow_tools,
                    rule_profiles=rule_profiles,
                )
                if rotated:
                    source_evidence = list(evidence.records.values())
                    restarted_prompt = dict(prompt)
                    if source_evidence:
                        restarted_prompt["source_evidence"] = source_evidence
                    messages[:] = [{"role": "user", "content": prompt_json(restarted_prompt)}]
                    provided_ids.update(evidence.records)
                    seen_tool_ids.clear()
                    continue
                if turn is None:
                    raise EvidenceError("agent_invalid_terminal")
                messages.append({"role": "assistant", "content": list(turn.assistant_content)})
                messages_bytes = len(json.dumps(messages, ensure_ascii=False).encode())
                if messages_bytes > MAX_SESSION_BYTES:
                    raise EvidenceError(
                        "agent_session_budget",
                        evidence_diagnostics={
                            "trigger": "coordinator_after_turn",
                            "bytes": messages_bytes,
                            "limit_bytes": MAX_SESSION_BYTES,
                            "message_count": len(messages),
                            "round": round_index,
                            "assistant_items": len(turn.assistant_content),
                        },
                    )
                if turn.stop_reason == "tool_use":
                    if not allow_tools:
                        raise EvidenceError("agent_stage_budget")
                    if not 1 <= len(turn.tool_uses) <= MAX_TOOL_USES_PER_TURN_HARD:
                        raise EvidenceError("agent_tool_budget")
                    turn_tool_ids: set[str] = set()
                    for tool in turn.tool_uses:
                        if (
                            not isinstance(tool.id, str)
                            or not tool.id.strip()
                            or tool.id in seen_tool_ids
                            or tool.id in turn_tool_ids
                        ):
                            raise EvidenceError("agent_duplicate_tool_id")
                        turn_tool_ids.add(tool.id)
                    if any(tool.name not in _RECOVERABLE_TOOL_NAMES for tool in turn.tool_uses):
                        raise EvidenceError("agent_unknown_tool")
                    seen_tool_ids.update(turn_tool_ids)
                    remaining_turns = max_turns - round_index
                    evidence_instruction = (
                        "下一轮为最后 1 轮，不再允许调用工具。"
                        "只能输出单个合法纯 JSON 对象，"
                        "不得包含任何解释文字或 Markdown 代码块；"
                        "按最初任务约束保留 evidence_ids，"
                        "仍无法证实的候选请标为 incomplete，"
                        "不得伪造证据或扩展 Finding 定位。"
                        + (_SEMANTIC_FINAL_ENVELOPE_REMINDER if candidates is not None else "")
                        if round_index == max_turns - 1
                        else (
                            "只读定位尚不是源码证据。"
                            "按 unread_groups 的 side 读取相关文件；"
                            "目录须按 pending_directory_pages 的 side/path 从第 1 页起连续翻完；"
                            "完整目录中与当前候选无关的条目无需为消除未读组而强行打开，"
                            "将如实披露为 evidence=partial；"
                            "但任何 Finding 或 keep/exclude 仍须先调用 read_file 读取实际源码证据。"
                            "补齐全部阻塞项后再提交终态。"
                        )
                    )

                    def current_completion(
                        remaining_turns: int = remaining_turns,
                        evidence_instruction: str = evidence_instruction,
                    ) -> dict:
                        # 工具执行可能改变未读组或续页；前 4 个成功与溢出回包
                        # 都反映执行后的当前取证状态。
                        return {
                            "missing": evidence.blocking_reasons(include_search=include_search),
                            "unread_groups": evidence.blocking_unread_groups(
                                include_search=include_search
                            ),
                            "pending_directory_pages": (
                                evidence.blocking_pending_directory_pages()
                            ),
                            "remaining_turns": remaining_turns,
                            "instruction": evidence_instruction,
                        }

                    execute_tools = turn.tool_uses[:MAX_TOOLS_PER_TURN]
                    overflow_tools = turn.tool_uses[MAX_TOOLS_PER_TURN:]
                    results = []
                    for tool in execute_tools:
                        await self._ensure_agent_scope(request, evidence.repository)
                        known_tool = (
                            tool.name if tool.name in _RECOVERABLE_TOOL_NAMES else "unknown"
                        )
                        # 失败的只读工具尝试同样耗用轮次内的工具调用额度；
                        # 额度仅受既有轮次/每轮上限约束，不新增独立错误次数预算。
                        if tool.name in _RECOVERABLE_TOOL_NAMES:
                            calls["tool_" + tool.name] = calls.get("tool_" + tool.name, 0) + 1
                        started = time.monotonic()
                        try:
                            value = await evidence.execute(tool.name, tool.arguments)
                        except (EvidenceError, httpx.HTTPStatusError, httpx.RequestError) as error:
                            error_code = getattr(error, "error_code", _checkpoint_error_code(error))
                            schema_issues = getattr(error, "schema_issues", ())
                            evidence_diagnostics = getattr(error, "evidence_diagnostics", None)
                            _diagnostic(
                                request,
                                stage,
                                batch.index,
                                error_code,
                                schema_issues,
                                round_index=round_index,
                                tool=known_tool,
                                elapsed_seconds=time.monotonic() - started,
                                evidence_diagnostics=evidence_diagnostics,
                            )
                            if not (
                                isinstance(error, EvidenceError)
                                and error.error_code in _RECOVERABLE_TOOL_ERRORS
                            ):
                                raise
                            if error.error_code == "evidence_context_budget":
                                remaining = error.evidence_diagnostics.get("remaining_chars")
                                requested = error.evidence_diagnostics.get("requested_chars")
                                # 额度已耗尽时缩窗已无意义；直接终止并交由上层失败关闭。
                                if (
                                    type(remaining) is not int
                                    or remaining <= 0
                                    or type(requested) is not int
                                ):
                                    raise
                            # 失败工具可能已改变取证状态，例如读取成功后才发现
                            # 行号越界；回包使用当前状态。
                            # 可恢复参数错误只回传安全字段名/类型，不含原始参数。
                            payload: dict[str, object] = {
                                "status": "error",
                                "error_code": error.error_code,
                                "instruction": _RECOVERABLE_TOOL_INSTRUCTIONS[error.error_code],
                                "evidence_completion": current_completion(),
                            }
                            if error.error_code == "agent_invalid_tool_arguments":
                                if any(
                                    issue.startswith("invalid_path:")
                                    for issue in error.schema_issues
                                ):
                                    if round_index == max_turns - 1:
                                        payload["instruction"] = _INVALID_PATH_FINAL_INSTRUCTION + (
                                            _SEMANTIC_FINAL_ENVELOPE_REMINDER
                                            if candidates is not None
                                            else ""
                                        )
                                    else:
                                        payload["instruction"] = _INVALID_PATH_INSTRUCTION
                                payload["schema_issues"] = list(error.schema_issues)
                            if error.error_code == "evidence_context_budget":
                                payload["remaining_chars"] = remaining
                                payload["requested_chars"] = requested
                                file_total_lines = error.evidence_diagnostics.get(
                                    "file_total_lines"
                                )
                                if type(file_total_lines) is int:
                                    payload["file_total_lines"] = file_total_lines
                            results.append(
                                {
                                    "type": "tool_result",
                                    "tool_use_id": tool.id,
                                    "content": prompt_json(payload),
                                }
                            )
                            continue
                        await self._ensure_agent_scope(request, evidence.repository)
                        _diagnostic(
                            request,
                            stage,
                            batch.index,
                            None,
                            round_index=round_index,
                            tool=tool.name,
                            elapsed_seconds=time.monotonic() - started,
                        )
                        if evidence.on_progress is not None:
                            await evidence.on_progress()
                        value = {**value, "evidence_completion": current_completion()}
                        identity = value.get("evidence_id") or value.get("locator_id")
                        if isinstance(identity, str):
                            provided_ids.add(identity)
                        results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tool.id,
                                "content": prompt_json(value),
                            }
                        )
                    for tool in overflow_tools:
                        instruction = (
                            _OVERFLOW_TOOL_FINAL_INSTRUCTION
                            + (_SEMANTIC_FINAL_ENVELOPE_REMINDER if candidates is not None else "")
                            if round_index == max_turns - 1
                            else _OVERFLOW_TOOL_INSTRUCTION
                        )
                        payload: dict[str, object] = {
                            "status": "error",
                            "error_code": "agent_tool_budget",
                            "max_tools_per_turn": MAX_TOOLS_PER_TURN,
                            "instruction": instruction,
                            "evidence_completion": current_completion(),
                        }
                        _diagnostic(
                            request,
                            stage,
                            batch.index,
                            "agent_tool_budget",
                            round_index=round_index,
                            tool=tool.name,
                        )
                        results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tool.id,
                                "content": prompt_json(payload),
                            }
                        )
                    messages.append({"role": "user", "content": results})
                    continue
                if turn.stop_reason != "end_turn" or turn.tool_uses:
                    raise EvidenceError("agent_invalid_terminal")
                code = (
                    "invalid_semantic_model_schema"
                    if candidates is not None
                    else "invalid_model_schema"
                )
                json_response = _unwrap_json_code_fence(turn.text)
                try:
                    try:
                        parsed = AgentReview.model_validate_json(json_response, strict=True)
                    except ValidationError as error:
                        raise ReviewValidationError(
                            code,
                            "invalid agent result",
                            schema_issues=_schema_issue_codes(error),
                            json_diagnostics=_json_diagnostics(json_response),
                        ) from error
                    try:
                        _json_loads_strict(json_response)
                    except (ValueError, TypeError, RecursionError) as error:
                        raise ReviewValidationError(
                            code,
                            "ambiguous agent result",
                            json_diagnostics=_json_diagnostics(json_response),
                        ) from error
                    refs = tuple(tuple(finding.evidence_ids) for finding in parsed.findings)
                    checks = {check.check_id: check for check in parsed.context_checks}
                    if len(checks) != len(parsed.context_checks):
                        raise EvidenceError(
                            "invalid_context_check",
                            evidence_diagnostics={
                                "source": "context_check_id",
                                "duplicate_check_count": len(parsed.context_checks) - len(checks),
                                "missing_check_count": 0,
                            },
                        )
                    invalid_checks = [
                        check
                        for check in parsed.context_checks
                        if not set(check.evidence_ids) <= provided_ids
                    ]
                    if invalid_checks:
                        raise EvidenceError(
                            "evidence_incomplete",
                            evidence_diagnostics={
                                "source": "context_check_reference",
                                "invalid_check_count": len(invalid_checks),
                                **_evidence_reference_diagnostics(
                                    "context_check_reference",
                                    (eid for check in invalid_checks for eid in check.evidence_ids),
                                    provided_ids,
                                ),
                            },
                        )
                    if candidates is None:
                        incomplete_checks = [
                            check for check in parsed.context_checks if check.status != "complete"
                        ]
                        if incomplete_checks:
                            raise EvidenceError(
                                "evidence_incomplete",
                                evidence_diagnostics={
                                    "source": "context_check_status",
                                    "incomplete_check_count": len(incomplete_checks),
                                },
                            )
                        if parsed.candidate_decisions:
                            raise ReviewValidationError(
                                "invalid_model_schema", "initial stage returned candidate decisions"
                            )
                        if any(not set(ids) <= provided_ids for ids in refs):
                            raise EvidenceError(
                                "invalid_evidence_reference",
                                evidence_diagnostics=_evidence_reference_diagnostics(
                                    "finding_reference",
                                    (eid for ids in refs for eid in ids),
                                    provided_ids,
                                ),
                            )
                        missing_check_count = sum(
                            1
                            for finding in parsed.findings
                            for check_id in finding.context_check_ids
                            if check_id not in checks
                        )
                        if missing_check_count:
                            raise EvidenceError(
                                "invalid_context_check",
                                evidence_diagnostics={
                                    "source": "finding_context_check",
                                    "duplicate_check_count": 0,
                                    "missing_check_count": missing_check_count,
                                },
                            )
                        for finding in parsed.findings:
                            _validate_absence_claim(
                                finding,
                                [checks[key] for key in finding.context_check_ids],
                                evidence.records,
                                manifest,
                                head_sha=evidence.repository.head_sha,
                                base_sha=evidence.repository.base_sha,
                                manifest_complete=manifest_complete,
                            )
                        response = ModelReview.model_validate(
                            parsed.model_dump(
                                exclude={
                                    "findings": {"__all__": {"evidence_ids", "context_check_ids"}},
                                    "context_checks": True,
                                    "candidate_decisions": True,
                                }
                            )
                        )
                    else:
                        originals = {
                            _candidate_id(finding): finding for finding in candidates.findings
                        }
                        decisions: dict[str, AgentCandidateDecision] = {}
                        duplicate_count = 0
                        for item in parsed.candidate_decisions:
                            if item.candidate_id in decisions:
                                duplicate_count += 1
                                continue
                            decisions[item.candidate_id] = item
                        findings_count = len(parsed.findings)
                        missing_count = len(originals.keys() - decisions.keys())
                        unexpected_count = len(decisions.keys() - originals.keys())
                        issues: list[str] = []
                        if findings_count:
                            issues.append("findings_present")
                        if missing_count:
                            issues.append("candidate_decisions_missing")
                        if unexpected_count:
                            issues.append("candidate_decisions_unexpected")
                        if duplicate_count:
                            issues.append("candidate_decisions_duplicate")
                        if issues:
                            raise ReviewValidationError(
                                "semantic_verification_failed",
                                "semantic verification failed",
                                schema_issues=tuple(issues),
                                semantic_diagnostics={
                                    "findings_count": findings_count,
                                    "expected_candidate_count": len(originals),
                                    "decision_count": len(parsed.candidate_decisions),
                                    "missing_count": missing_count,
                                    "unexpected_count": unexpected_count,
                                    "duplicate_count": duplicate_count,
                                },
                            )
                        missing_check_count = sum(
                            1
                            for decision in parsed.candidate_decisions
                            for check_id in decision.context_check_ids
                            if check_id not in checks
                        )
                        if missing_check_count:
                            raise EvidenceError(
                                "invalid_context_check",
                                evidence_diagnostics={
                                    "source": "candidate_context_check",
                                    "duplicate_check_count": 0,
                                    "missing_check_count": missing_check_count,
                                },
                            )
                        # 状态不完整的核查项仅允许由明确 incomplete 的候选独占引用，
                        # 其余情况在候选循环前失败关闭，避免绕过缺失类强证据门禁。
                        check_references: dict[str, list[AgentCandidateDecision]] = {}
                        for decision in parsed.candidate_decisions:
                            for check_id in decision.context_check_ids:
                                check_references.setdefault(check_id, []).append(decision)
                        incomplete_checks = [
                            check for check in parsed.context_checks if check.status != "complete"
                        ]
                        unreferenced_incomplete_count = sum(
                            1
                            for check in incomplete_checks
                            if not check_references.get(check.check_id)
                        )
                        non_incomplete_reference_count = sum(
                            1
                            for check in incomplete_checks
                            if any(
                                decision.decision != "incomplete"
                                for decision in check_references.get(check.check_id, ())
                            )
                        )
                        if unreferenced_incomplete_count or non_incomplete_reference_count:
                            raise EvidenceError(
                                "evidence_incomplete",
                                evidence_diagnostics={
                                    "source": "context_check_status",
                                    "incomplete_check_count": len(incomplete_checks),
                                    "unreferenced_incomplete_count": (
                                        unreferenced_incomplete_count
                                    ),
                                    "non_incomplete_reference_count": (
                                        non_incomplete_reference_count
                                    ),
                                },
                            )
                        selected = []
                        selected_refs = []
                        incomplete: list[CandidateIncomplete] = []
                        submitted_keep_or_exclude = False
                        # 候选循环前统一校验，避免停在首个非法候选而漏统计后续引用。
                        if any(
                            eid not in provided_ids
                            for decision in parsed.candidate_decisions
                            for eid in decision.evidence_ids
                        ):
                            raise EvidenceError(
                                "invalid_evidence_reference",
                                evidence_diagnostics=_evidence_reference_diagnostics(
                                    "candidate_decision_reference",
                                    (
                                        eid
                                        for decision in parsed.candidate_decisions
                                        for eid in decision.evidence_ids
                                    ),
                                    provided_ids,
                                ),
                            )
                        for identity, original in originals.items():
                            decision = decisions[identity]
                            if decision.decision == "incomplete":
                                # 单个候选明确缺证只隔离该候选；其余候选继续
                                # keep/exclude，批次级分页/预算故障仍在下面失败。
                                incomplete.append(
                                    CandidateIncomplete(
                                        candidate_id=identity,
                                        path=original.path,
                                        line=original.line,
                                        required_sources=_agent_required_sources(
                                            decision, checks, evidence.records
                                        ),
                                    )
                                )
                                continue
                            try:
                                _validate_absence_claim(
                                    original,
                                    [checks[key] for key in decision.context_check_ids],
                                    evidence.records,
                                    manifest,
                                    head_sha=evidence.repository.head_sha,
                                    base_sha=evidence.repository.base_sha,
                                    manifest_complete=manifest_complete,
                                    decision=decision,
                                )
                            except EvidenceError as error:
                                if (
                                    self._review_mode == "hybrid"
                                    and candidates is not None
                                    and round_index >= max_turns
                                    and error.error_code
                                    in {"context_check_required", "evidence_incomplete"}
                                    and error.evidence_diagnostics.get("source")
                                    in {
                                        "context_check_required",
                                        "absence_claim_unverified",
                                    }
                                ):
                                    _diagnostic(
                                        request,
                                        stage,
                                        batch.index,
                                        error.error_code,
                                        round_index=round_index,
                                        evidence_diagnostics=error.evidence_diagnostics,
                                    )
                                    incomplete.append(
                                        CandidateIncomplete(
                                            candidate_id=identity,
                                            path=original.path,
                                            line=original.line,
                                            required_sources=_agent_required_sources(
                                                decision, checks, evidence.records
                                            ),
                                        )
                                    )
                                    continue
                                raise
                            if decision.decision == "exclude":
                                submitted_keep_or_exclude = True
                                continue
                            if original.confidence < _MIN_FINDING_CONFIDENCE:
                                has_source_evidence = any(
                                    evidence_id.startswith("source:")
                                    and evidence_id in evidence.records
                                    for evidence_id in decision.evidence_ids
                                )
                                if not has_source_evidence:
                                    incomplete.append(
                                        CandidateIncomplete(
                                            candidate_id=identity,
                                            path=original.path,
                                            line=original.line,
                                            required_sources=_agent_required_sources(
                                                decision, checks, evidence.records
                                            ),
                                        )
                                    )
                                    continue
                                selected.append(
                                    original.model_copy(
                                        update={"confidence": _MIN_FINDING_CONFIDENCE}
                                    )
                                )
                            else:
                                selected.append(original)
                            submitted_keep_or_exclude = True
                            selected_refs.append(tuple(decision.evidence_ids))
                        incomplete_candidates = tuple(incomplete)
                        response = ModelReview(summary=candidates.summary, findings=selected)
                        refs = tuple(selected_refs)
                    if _invalid_locations(response, batch.input):
                        raise ReviewValidationError("invalid_location", "invalid finding location")
                    error_code = None
                    diagnostics = None
                    if evidence.has_incomplete_directories():
                        error_code = "evidence_page_incomplete"
                        diagnostics = {
                            "source": "pending_pages",
                            **_agent_evidence_diagnostics(evidence, include_search=include_search),
                        }
                    elif evidence.blocking_reasons(include_search=include_search):
                        error_code = "evidence_incomplete"
                        diagnostics = {
                            "source": "unread_groups",
                            **_agent_evidence_diagnostics(evidence, include_search=include_search),
                        }
                    elif (
                        evidence.locator_calls > 0
                        and not evidence.read_paths
                        and (
                            (candidates is None and bool(response.findings))
                            or (candidates is not None and submitted_keep_or_exclude)
                        )
                    ):
                        error_code = "evidence_incomplete"
                        diagnostics = {
                            "source": "source_less_locator",
                            "reason": "no_source_read",
                            "locator_calls": evidence.locator_calls,
                        }
                    if error_code is not None:
                        if round_index >= max_turns - 1:
                            raise EvidenceError(
                                error_code,
                                evidence_diagnostics=diagnostics,
                            )
                        _diagnostic(
                            request,
                            stage,
                            batch.index,
                            error_code,
                            round_index=round_index,
                            evidence_diagnostics=diagnostics,
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": prompt_json(
                                    {
                                        "validation_error": error_code,
                                        "missing": evidence.blocking_reasons(
                                            include_search=include_search
                                        ),
                                        "unread_groups": evidence.blocking_unread_groups(
                                            include_search=include_search
                                        ),
                                        "pending_directory_pages": (
                                            evidence.blocking_pending_directory_pages()
                                        ),
                                        "instruction": (
                                            (
                                                "仅完成只读定位尚不是源码证据：须先调用 "
                                                "read_file 读取相关源码后再发布 Finding 或"
                                                "提交 keep/exclude；"
                                                "可在一轮内发出多个只读工具调用，"
                                                "补齐实际源码证据后再输出完整 JSON。"
                                            )
                                            if diagnostics.get("source") == "source_less_locator"
                                            else (
                                                "仅补齐上述阻塞项：未读组按 side 补读相关文件；"
                                                "目录续页按 side/path 从第 1 页起连续翻完，"
                                                "可在一轮内发出多个只读工具调用。"
                                                "补齐后再输出完整 JSON。"
                                            )
                                        ),
                                    }
                                ),
                            }
                        )
                        continue
                    return response, refs, incomplete_candidates
                except ReviewValidationError as error:
                    _diagnostic(
                        request,
                        stage,
                        batch.index,
                        error.error_code,
                        error.schema_issues,
                        round_index=round_index,
                        json_diagnostics=error.json_diagnostics or None,
                        semantic_diagnostics=error.semantic_diagnostics or None,
                    )
                    kind = (
                        "location_retry"
                        if error.error_code == "invalid_location"
                        else "format_retry"
                    )
                    if (
                        kind in retried
                        or round_index > max_turns
                        or (round_index == max_turns and kind != "format_retry")
                    ):
                        _mark_last_call_error(
                            request, stage, batch.index, error.error_code, start_index=call_start
                        )
                        raise
                    # 末轮首次纯 JSON 交卷失败时，唯一一次扩展：进入第 7 轮
                    # 无工具格式重试，仍沿用当前 stage 与调用账本。
                    if round_index == max_turns:
                        turn_limit = max_turns + 1
                    retried.add(kind)
                    calls[stage + "_" + kind] = calls.get(stage + "_" + kind, 0) + 1
                    next_allow_tools = (round_index + 1) < max_turns
                    if error.error_code == "semantic_verification_failed":
                        # 语义信封违规强制下一轮无工具纯 JSON 纠偏，且与
                        # invalid_semantic_model_schema 共享同一 format_retry 槽位。
                        force_no_tools_next_turn = True
                        next_allow_tools = False
                        feedback: dict[str, object] = {
                            "validation_error": error.error_code,
                            "schema_issues": list(error.schema_issues),
                            "semantic_diagnostics": error.semantic_diagnostics,
                            "expected_candidate_ids": list(expected_candidate_ids),
                            "missing": evidence.blocking_reasons(include_search=include_search),
                            "unread_groups": evidence.blocking_unread_groups(
                                include_search=include_search
                            ),
                            "pending_directory_pages": (
                                evidence.blocking_pending_directory_pages()
                            ),
                            "instruction": _SEMANTIC_CORRECTION_INSTRUCTION,
                        }
                    else:
                        feedback = {
                            "validation_error": error.error_code,
                            "schema_issues": error.schema_issues,
                            **(
                                _json_retry_feedback(
                                    error.json_diagnostics,
                                    semantic=candidates is not None,
                                )
                                if error.json_diagnostics
                                else {}
                            ),
                            "missing": evidence.blocking_reasons(include_search=include_search),
                            "unread_groups": evidence.blocking_unread_groups(
                                include_search=include_search
                            ),
                            "pending_directory_pages": (
                                evidence.blocking_pending_directory_pages()
                            ),
                            "instruction": (
                                "仍可调用只读工具。仅补齐上述阻塞项：未读组按 side "
                                "补读相关实现和测试；目录续页从第 1 页起连续翻完；"
                                "可在同轮调用多个只读工具。"
                                "完成取证后按最初任务约束重新输出完整 JSON，"
                                "保留 evidence_ids。"
                                "不得伪造证据或扩展 Finding 定位。"
                                if next_allow_tools
                                else (
                                    "下一轮不再允许调用工具。"
                                    "请基于已有证据严格只输出单个合法纯 JSON 对象"
                                    "（不得包含任何解释文字或 Markdown 代码块），"  # noqa: RUF001
                                    "按最初任务约束保留 evidence_ids，"
                                    "仍无法证实的候选请标为 incomplete，"
                                    "不得伪造证据或扩展 Finding 定位。"
                                    + (
                                        _SEMANTIC_FINAL_ENVELOPE_REMINDER
                                        if candidates is not None
                                        else ""
                                    )
                                )
                            ),
                        }
                    messages.append(
                        {
                            "role": "user",
                            "content": prompt_json(feedback),
                        }
                    )
                except EvidenceError as error:
                    recoverable_absence_check = error.error_code in {
                        "context_check_required",
                        "evidence_incomplete",
                    } and error.evidence_diagnostics.get("source") in {
                        "context_check_required",
                        "absence_claim_unverified",
                    }
                    recoverable_reference_error = error.error_code in {
                        "invalid_evidence_reference",
                        "invalid_context_check",
                    } or (
                        error.error_code == "evidence_incomplete"
                        and error.evidence_diagnostics.get("source") == "context_check_reference"
                    )
                    if (
                        candidates is not None
                        and recoverable_reference_error
                        and "format_retry" not in retried
                        and round_index <= max_turns
                    ):
                        # 引用/关系违规共享本阶段唯一 1 次无工具纠偏槽位；
                        # 末轮触发只扩展到第 7 轮，绝不进入第 8 轮。
                        _diagnostic(
                            request,
                            stage,
                            batch.index,
                            error.error_code,
                            round_index=round_index,
                            evidence_diagnostics=error.evidence_diagnostics,
                        )
                        if round_index == max_turns:
                            turn_limit = max_turns + 1
                        retried.add("format_retry")
                        calls[stage + "_format_retry"] = calls.get(stage + "_format_retry", 0) + 1
                        force_no_tools_next_turn = True
                        messages.append(
                            {
                                "role": "user",
                                "content": prompt_json(
                                    {
                                        "validation_error": error.error_code,
                                        "evidence_diagnostics": error.evidence_diagnostics,
                                        "candidate_diff_evidence_ids": candidate_diff_ids,
                                        "missing": evidence.blocking_reasons(
                                            include_search=include_search
                                        ),
                                        "unread_groups": evidence.blocking_unread_groups(
                                            include_search=include_search
                                        ),
                                        "pending_directory_pages": (
                                            evidence.blocking_pending_directory_pages()
                                        ),
                                        "instruction": _SEMANTIC_REFERENCE_CORRECTION_INSTRUCTION,
                                    }
                                ),
                            }
                        )
                        continue
                    if (
                        candidates is not None
                        and recoverable_absence_check
                        and (
                            round_index < max_turns
                            if self._review_mode == "hybrid"
                            else round_index < max_turns - 1
                        )
                    ):
                        # 早轮缺失核查只回传安全反馈并继续取证，不写
                        # channel_calls.error_code；末轮仍缺证才失败关闭。
                        _diagnostic(
                            request,
                            stage,
                            batch.index,
                            error.error_code,
                            round_index=round_index,
                            evidence_diagnostics=error.evidence_diagnostics,
                        )
                        next_allow_tools = (round_index + 1) < max_turns
                        messages.append(
                            {
                                "role": "user",
                                "content": prompt_json(
                                    {
                                        "validation_error": error.error_code,
                                        "evidence_diagnostics": error.evidence_diagnostics,
                                        "missing": evidence.blocking_reasons(
                                            include_search=include_search
                                        ),
                                        "unread_groups": evidence.blocking_unread_groups(
                                            include_search=include_search
                                        ),
                                        "pending_directory_pages": (
                                            evidence.blocking_pending_directory_pages()
                                        ),
                                        "instruction": (
                                            _ABSENCE_CHECK_INSTRUCTION
                                            if next_allow_tools
                                            else _ABSENCE_CHECK_FINAL_INSTRUCTION
                                        ),
                                    }
                                ),
                            }
                        )
                        continue
                    if (
                        candidates is not None
                        and error.error_code == "evidence_incomplete"
                        and error.evidence_diagnostics.get("source") == "context_check_status"
                        and round_index < max_turns
                        and not context_check_status_retried
                    ):
                        # 关系违规只给 1 次纠偏机会：早轮可继续取证，第 5 轮
                        # 纠偏后进入第 6 轮无工具终态；再次违规立即失败关闭。
                        context_check_status_retried = True
                        _diagnostic(
                            request,
                            stage,
                            batch.index,
                            error.error_code,
                            round_index=round_index,
                            evidence_diagnostics=error.evidence_diagnostics,
                        )
                        next_allow_tools = (round_index + 1) < max_turns
                        messages.append(
                            {
                                "role": "user",
                                "content": prompt_json(
                                    {
                                        "validation_error": error.error_code,
                                        "evidence_diagnostics": error.evidence_diagnostics,
                                        "missing": evidence.blocking_reasons(
                                            include_search=include_search
                                        ),
                                        "unread_groups": evidence.blocking_unread_groups(
                                            include_search=include_search
                                        ),
                                        "pending_directory_pages": (
                                            evidence.blocking_pending_directory_pages()
                                        ),
                                        "instruction": (
                                            "context_checks 与 candidate_decisions 的关系不合法："
                                            '所有 status="incomplete" 的 context_check 必须被 '
                                            'decision="incomplete" 的候选在 context_check_ids '
                                            "中引用，不得无主残留，也不得被 keep/exclude 引用。"
                                            "若是无主且不影响已核实候选的冗余未完成项，请从 "
                                            "context_checks 移除；若候选确因缺证或脱敏无法核实，"
                                            "请将该候选 decision 设为 incomplete 并填入对应 "
                                            "check_id；若 keep/exclude 引用了未完成项，应改标"
                                            "候选为 incomplete，或基于已有完整证据提交合法的 "
                                            'status="complete" 检查项。'
                                            + (
                                                "仍可调用只读工具，可按需补读缺失源码后再交卷。"
                                                if next_allow_tools
                                                else (
                                                    "下一轮为最后 1 轮且不再允许调用工具，"
                                                    "请基于已有证据严格只输出单个合法纯 JSON "
                                                    "对象(不得包含任何解释文字或 Markdown 代码块)，"
                                                    "按上述关系修正后重新提交完整 JSON。"
                                                    + (
                                                        _SEMANTIC_FINAL_ENVELOPE_REMINDER
                                                        if candidates is not None
                                                        else ""
                                                    )
                                                )
                                            )
                                        ),
                                    }
                                ),
                            }
                        )
                        continue
                    raise
            raise EvidenceError("agent_stage_budget")
        except EvidenceError as error:
            # 任何逃逸的终止取证/Agent 错误都只标记本轮新增的最后一次模型
            # 调用；空重试不得回写历史调用记录。
            _mark_last_call_error(
                request, stage, batch.index, error.error_code, start_index=call_start
            )
            raise
        finally:
            # 签名与思考块仅用于同阶段原生续轮，不能进入后续阶段或 checkpoint。
            messages.clear()

    def _model_call_context(
        self,
        request: ReviewRequest,
        *,
        channel: str,
        stage: str,
        batch_index: int,
        rule_profiles: Sequence[str] = (),
        allow_tools: bool | None = None,
    ) -> ModelCallContext:
        context: ModelCallContext = {
            "channel": channel,
            "project_id": request.project_id,
            "mr_iid": request.mr_iid,
            "head_sha": request.head_sha,
            "stage": stage,
            "batch": batch_index,
            "review_mode": self._review_mode,
            "rule_profiles": list(rule_profiles),
        }
        if allow_tools is not None:
            context["allow_tools"] = allow_tools
        return context

    async def _call_agent_turn(
        self,
        request: ReviewRequest,
        messages: list[dict],
        budget: _ModelCallBudget,
        stage: str,
        batch_index: int,
        calls: dict[str, int],
        attempted_channels: set[str],
        bound_channel: SelectedChannel | None,
        *,
        allow_tools: bool,
        rule_profiles: Sequence[str] = (),
    ) -> tuple[AgentTurn | None, SelectedChannel | None, bool]:
        await self._ensure_batch_scope(request)
        if self._channels is None:
            if not budget.acquire(request.model_call_reserver):
                request.require_active_lease()
                raise _ModelCallFailure("model_call_budget")
            calls[stage] = calls.get(stage, 0) + 1
            record = {
                "channel": "default",
                "model": getattr(self._model, "model_name", "unknown"),
                "fingerprint": "single-channel",
                "stage": stage,
                "batch": batch_index,
                "error_code": None,
            }
            request.channel_calls.append(record)
            started = time.monotonic()
            context = model_call_context.set(
                self._model_call_context(
                    request,
                    channel="default",
                    stage=stage,
                    batch_index=batch_index,
                    rule_profiles=rule_profiles,
                    allow_tools=allow_tools,
                )
            )
            try:
                turn = await self._model.review_turn(messages, tools=evidence_tools())
            except asyncio.CancelledError:
                record["error_code"] = "cancelled"
                raise
            except Exception as error:
                record["error_code"] = _checkpoint_error_code(error)
                raise
            finally:
                model_call_context.reset(context)
                _diagnostic(
                    request,
                    stage,
                    batch_index,
                    record["error_code"],
                    round_index=calls[stage],
                    elapsed_seconds=time.monotonic() - started,
                )
            await self._ensure_batch_scope(request)
            return turn, None, False

        selected = bound_channel
        if selected is not None and not await self._channels.is_bound_session_available(selected):
            return None, None, True
        if selected is None:
            selected = await self._channels.select(
                attempted_channels, lease_guard=request.require_active_lease
            )
        if not budget.acquire(request.model_call_reserver):
            request.require_active_lease()
            raise _ModelCallFailure("model_call_budget")
        attempted_channels.add(selected.channel.settings.id)
        calls[stage] = calls.get(stage, 0) + 1
        record = {
            "channel": selected.channel.settings.id,
            "model": selected.channel.settings.model,
            "fingerprint": selected.channel.fingerprint,
            "stage": stage,
            "batch": batch_index,
            "error_code": None,
        }
        request.channel_calls.append(record)
        started = time.monotonic()
        context = model_call_context.set(
            self._model_call_context(
                request,
                channel=selected.channel.settings.id,
                stage=stage,
                batch_index=batch_index,
                rule_profiles=rule_profiles,
                allow_tools=allow_tools,
            )
        )
        try:
            turn = await selected.channel.reviewer.review_turn(messages, tools=evidence_tools())
        except (httpx.HTTPError, ModelResponseError) as error:
            failure = channel_failure(error)
            record["error_code"] = failure.code if failure else _checkpoint_error_code(error)
            error.review_stage = stage
            _diagnostic(request, stage, batch_index, record["error_code"])
            if failure is None:
                raise
            # Scope and lease failures are not model-channel failures.
            await self._ensure_batch_scope(request)
            await self._channels.failed(selected, failure, lease_guard=request.require_active_lease)
            return None, None, True
        except asyncio.CancelledError:
            record["error_code"] = "cancelled"
            raise
        except Exception:
            record["error_code"] = "model_call_failed"
            raise
        finally:
            model_call_context.reset(context)
            logger.info(
                "channel_call %s",
                json.dumps(
                    {
                        **record,
                        "project_id": request.project_id,
                        "mr_iid": request.mr_iid,
                        "head_sha": request.head_sha,
                        "elapsed_seconds": round(time.monotonic() - started, 3),
                    }
                ),
            )
        await self._ensure_batch_scope(request)
        await self._channels.succeeded(selected, lease_guard=request.require_active_lease)
        _diagnostic(
            request,
            stage,
            batch_index,
            None,
            round_index=calls[stage],
            elapsed_seconds=time.monotonic() - started,
        )
        return turn, selected, False

    async def _ensure_agent_scope(
        self, request: ReviewRequest, evidence: RepositoryEvidence
    ) -> None:
        request.require_active_lease()
        snapshot = await self._gitlab.get_merge_request(request.project_id, request.mr_iid)
        request.require_active_lease()
        status = self._scope_status(snapshot, request.head_sha, context=request.context)
        if status is not None:
            raise _BatchScopeStop(status)
        if snapshot.base_sha != evidence.base_sha or (
            evidence.target_branch is not None and snapshot.target_branch != evidence.target_branch
        ):
            raise _BatchScopeStop("stale")

    async def _run_hybrid_initial_review(
        self,
        request: ReviewRequest,
        review_input: ReviewInput,
        budget: _ModelCallBudget,
        *,
        batch_index: int,
        capture_failures: bool,
    ) -> tuple[ModelReview | None, _ReviewFailure | None]:
        """执行 hybrid Stage 1 无工具初审，直到结构、位置校验完成。

        初审只使用当前批次的 Diff。序列化上限、严格 JSON schema、本地无损
        规范化、格式重试/位置重试各一次以及每次真实请求的预算预留保持不变。
        """
        stage = "initial"
        rule_profiles = list(rule_profiles_for_paths(review_input.included_paths))

        def failure(
            error_code: str,
            *,
            error: ReviewValidationError | None = None,
        ) -> tuple[None, _ReviewFailure]:
            _mark_last_call_error(request, stage, batch_index, error_code)
            _diagnostic(
                request,
                stage,
                batch_index,
                error_code,
                error.schema_issues if error is not None else (),
            )
            return (
                None,
                _ReviewFailure(
                    error_code=error_code,
                    stage=stage,
                    error=error,
                ),
            )

        try:
            raw_response = await self._call_model(
                request,
                review_input.text,
                budget,
                capture_failures=capture_failures,
                stage=stage,
                batch_index=batch_index,
                rule_profiles=rule_profiles,
            )
            try:
                response = _parse_stage(raw_response, request, stage, batch_index)
            except ReviewValidationError as error:
                _mark_last_call_error(request, stage, batch_index, error.error_code)
                await self._ensure_batch_scope(request)
                stage = "format_retry"
                try:
                    raw_response = await self._call_model(
                        request,
                        _render_schema_retry_prompt(
                            review_input, error.schema_issues, error.json_diagnostics
                        ),
                        budget,
                        capture_failures=capture_failures,
                        stage=stage,
                        batch_index=batch_index,
                        rule_profiles=rule_profiles,
                    )
                except _ModelCallFailure as retry_error:
                    return failure(retry_error.error_code)
                try:
                    response = _parse_stage(raw_response, request, stage, batch_index)
                except ReviewValidationError as retry_error:
                    _mark_last_call_error(request, stage, batch_index, retry_error.error_code)
                    return failure(retry_error.error_code, error=retry_error)

            invalid_locations = _invalid_locations(response, review_input)
            if invalid_locations:
                _diagnostic(request, stage, batch_index, "invalid_location")
                await self._ensure_batch_scope(request)
                stage = "location_retry"
                try:
                    raw_response = await self._call_model(
                        request,
                        _render_retry_prompt(review_input, invalid_locations),
                        budget,
                        capture_failures=capture_failures,
                        stage=stage,
                        batch_index=batch_index,
                        rule_profiles=rule_profiles,
                    )
                except _ModelCallFailure as retry_error:
                    return failure(retry_error.error_code)
                try:
                    response = _parse_stage(raw_response, request, stage, batch_index)
                except ReviewValidationError as error:
                    return failure(error.error_code, error=error)
                if _invalid_locations(response, review_input):
                    return failure(
                        "invalid_location",
                        error=ReviewValidationError("invalid_location", "invalid finding location"),
                    )

            return response, None
        except _ModelCallFailure as error:
            return failure(error.error_code)

    def _batch_failure_outcome(self, batch: ReviewBatch, failure: _ReviewFailure) -> _BatchOutcome:
        return _BatchOutcome(
            batch=batch,
            error_code=failure.error_code,
            stage=failure.stage,
            schema_issues=failure.error.schema_issues if failure.error is not None else (),
            json_diagnostics=failure.error.json_diagnostics if failure.error is not None else {},
        )

    async def _call_model(
        self,
        request: ReviewRequest,
        prompt: str,
        budget: _ModelCallBudget,
        *,
        capture_failures: bool = False,
        stage: str = "initial",
        batch_index: int = 0,
        rule_profiles: Sequence[str] = (),
    ) -> str:
        if request.context is not None:
            await self._ensure_batch_scope(request)
            prompt = request.context.envelope + prompt
        if request.max_prompt_chars is not None and len(prompt) > request.max_prompt_chars:
            raise _ModelCallFailure("model_input_budget")
        if self._channels is not None:
            return await self._call_channel(
                request, prompt, budget, stage, batch_index, rule_profiles
            )
        request.require_active_lease()
        if not budget.acquire(request.model_call_reserver):
            # A durable reservation can fail because the delivery reached its
            # limit or because its lease was reclaimed.  Re-run the lease
            # guard so the worker cannot mistake a stale owner for a budget
            # stop.
            request.require_active_lease()
            raise _ModelCallFailure("model_call_budget")
        _diagnostic(request, stage, batch_index, None)
        record = {
            "channel": "default",
            "model": getattr(self._model, "model_name", "unknown"),
            "fingerprint": "single-channel",
            "stage": stage,
            "batch": batch_index,
            "error_code": None,
        }
        request.channel_calls.append(record)
        started = time.monotonic()
        context = model_call_context.set(
            self._model_call_context(
                request,
                channel="default",
                stage=stage,
                batch_index=batch_index,
                rule_profiles=rule_profiles,
            )
        )
        try:
            response = await self._model.review(prompt)
        except (httpx.HTTPStatusError, httpx.RequestError, ModelResponseError) as error:
            record["error_code"] = _checkpoint_error_code(error)
            error.review_stage = stage
            _diagnostic(request, stage, batch_index, _checkpoint_error_code(error))
            # Preserve the worker's existing bounded retry/error taxonomy for
            # transport and model-protocol failures.  Batched review can still
            # resume successful checkpoints on the next queue attempt.
            raise
        except asyncio.CancelledError:
            record["error_code"] = "cancelled"
            raise
        except Exception as error:
            record["error_code"] = "model_call_failed"
            if capture_failures:
                raise _ModelCallFailure("model_call_failed") from error
            raise
        finally:
            model_call_context.reset(context)
            logger.info(
                "channel_call %s",
                json.dumps(
                    {
                        **record,
                        "project_id": request.project_id,
                        "mr_iid": request.mr_iid,
                        "head_sha": request.head_sha,
                        "elapsed_seconds": round(time.monotonic() - started, 3),
                    },
                    sort_keys=True,
                ),
            )
        request.require_active_lease()
        return response

    async def _call_channel(
        self,
        request: ReviewRequest,
        prompt: str,
        budget: _ModelCallBudget,
        stage: str,
        batch_index: int,
        rule_profiles: Sequence[str] = (),
    ) -> str:
        attempted: set[str] = set()
        while True:
            await self._ensure_batch_scope(request)
            try:
                selected = await self._channels.select(
                    attempted, lease_guard=request.require_active_lease
                )
            except ModelChannelsUnavailable as error:
                error.review_stage = stage
                _diagnostic(request, stage, batch_index, error.error_code)
                raise
            channel = selected.channel
            if not budget.acquire(request.model_call_reserver):
                request.require_active_lease()
                raise _ModelCallFailure("model_call_budget")
            attempted.add(channel.settings.id)
            record = {
                "channel": channel.settings.id,
                "model": channel.settings.model,
                "fingerprint": channel.fingerprint,
                "stage": stage,
                "batch": batch_index,
                "error_code": None,
            }
            request.channel_calls.append(record)
            started = time.monotonic()
            context = model_call_context.set(
                self._model_call_context(
                    request,
                    channel=channel.settings.id,
                    stage=stage,
                    batch_index=batch_index,
                    rule_profiles=rule_profiles,
                )
            )
            try:
                # 每次调用对应一次持久额度预留；适配器内部不能隐藏轮换请求。
                response = await channel.reviewer.review(prompt)
            except (httpx.HTTPError, ModelResponseError) as error:
                failure = channel_failure(error)
                record["error_code"] = failure.code if failure else _checkpoint_error_code(error)
                error.review_stage = stage
                await self._ensure_batch_scope(request)
                if failure is None:
                    raise
                await self._channels.failed(
                    selected, failure, lease_guard=request.require_active_lease
                )
            except asyncio.CancelledError:
                record["error_code"] = "cancelled"
                raise
            except Exception:
                record["error_code"] = "model_call_failed"
                raise
            finally:
                model_call_context.reset(context)
                logger.info(
                    "channel_call %s",
                    json.dumps(
                        {
                            **record,
                            "project_id": request.project_id,
                            "mr_iid": request.mr_iid,
                            "head_sha": request.head_sha,
                            "elapsed_seconds": round(time.monotonic() - started, 3),
                        }
                    ),
                )
            if record["error_code"] is None:
                await self._ensure_batch_scope(request)
                await self._channels.succeeded(selected, lease_guard=request.require_active_lease)
                return response

    async def _ensure_batch_scope(self, request: ReviewRequest) -> None:
        request.require_active_lease()
        snapshot = await self._gitlab.get_merge_request(request.project_id, request.mr_iid)
        request.require_active_lease()
        status = self._scope_status(snapshot, request.head_sha, context=request.context)
        if status is not None:
            raise _BatchScopeStop(status)

    async def publish_error(self, request: ReviewRequest, error_code: str) -> ReviewResult:
        if request.project_id not in self._allowed_projects:
            return ReviewResult(status="out_of_scope")
        request.require_active_lease()
        snapshot = await self._gitlab.get_merge_request(request.project_id, request.mr_iid)
        status = self._scope_status(snapshot, request.head_sha, context=request.context)
        if status is not None:
            return ReviewResult(status=status)

        # 尚未开始审查的耗尽任务也生成新契约错误报告；已有冻结背景不能被刷新。
        if request.context is None:
            request = replace(request, context=ReviewContext.build(snapshot, []))
        should_publish = await self._gitlab.begin_review(
            request.project_id,
            request.mr_iid,
            request.head_sha,
            _render_pending(request.head_sha),
            lease_guard=request.require_active_lease,
        )
        if not should_publish:
            return await self._classify_begin_decline(request)

        request.require_active_lease()
        snapshot = await self._gitlab.get_merge_request(request.project_id, request.mr_iid)
        status = self._scope_status(snapshot, request.head_sha, context=request.context)
        if status is not None:
            return ReviewResult(status=status)

        evidence_status = _evidence_status()
        review = _render_runtime_failure(
            error_code,
            request.head_sha,
            evidence_status=evidence_status,
        )
        review = replace(
            review,
            body=_final_report_body(
                review.body,
                request,
                self._review_mode,
                evidence_status=evidence_status,
                detail_sections=review.detail_sections,
            ),
        )
        published = await self._gitlab.publish_review(
            request.project_id,
            request.mr_iid,
            request.head_sha,
            review.status,
            review.body,
            lease_guard=request.require_active_lease,
        )
        if not published:
            return ReviewResult(status="stale")
        return ReviewResult(status="error_published", gate_status=review.status)

    def _scope_status(
        self, snapshot: MergeRequestSnapshot, head_sha: str, *, context: ReviewContext | None = None
    ) -> str | None:
        if snapshot.sha != head_sha:
            return "stale"
        if (
            snapshot.state != "opened"
            or snapshot.draft
            or snapshot.target_branch not in self._allowed_target_branches
        ):
            return "out_of_scope"
        if context is not None and not context.matches(snapshot):
            return "stale"
        return None

    async def _classify_begin_decline(self, request: ReviewRequest) -> ReviewResult:
        """Distinguish an idempotent no-op from a write-after-SHA race.

        ``GitLabPort.begin_review`` intentionally keeps a boolean contract for
        direct callers: ``False`` means the coordinator must not start model
        work.  A post-write fence can also return ``False`` after the MR head
        moved, however, and reporting that as ``already_reviewed`` would hide a
        stale event.  One final snapshot preserves the existing idempotency
        behavior while exposing the race to the worker/reconciler.
        """

        request.require_active_lease()
        snapshot = await self._gitlab.get_merge_request(request.project_id, request.mr_iid)
        status = self._scope_status(snapshot, request.head_sha, context=request.context)
        if status is not None:
            return ReviewResult(status=status)
        return ReviewResult(status="already_reviewed")


def _parse_model_response(raw_response: str) -> ModelReview:
    json_response = _unwrap_json_code_fence(raw_response)
    try:
        response = ModelReview.model_validate_json(json_response, strict=True)
    except ValidationError as error:
        normalized = _normalize_model_response(json_response)
        if normalized is not None:
            return normalized
        raise ReviewValidationError(
            "invalid_model_schema",
            "invalid model response",
            schema_issues=_schema_issue_codes(error),
            json_diagnostics=_json_diagnostics(json_response),
        ) from error
    try:
        _json_loads_strict(json_response)
    except (ValueError, TypeError, RecursionError) as error:
        # Pydantic 的 JSON 解析接受重复键；严格预检保证歧义输入不会被静默采纳。
        raise ReviewValidationError(
            "invalid_model_schema",
            "ambiguous model response",
            json_diagnostics=_json_diagnostics(json_response),
        ) from error
    return response


def _json_loads_strict(raw: str) -> object:
    """解析完整 JSON，并拒绝重复键、非有限数和尾随内容等歧义。"""

    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    return json.loads(
        raw,
        object_pairs_hook=reject_duplicates,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("non-finite number")),
    )


def _normalize_model_response(json_response: str) -> ModelReview | None:
    """在本地把完整、无歧义的 JSON 白名单规范化为审查 schema，不发起模型调用。"""

    try:
        parsed = _json_loads_strict(json_response)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(parsed, dict):
        return None
    if set(parsed) in ({"review"}, {"result"}):
        parsed = parsed[next(iter(parsed))]
    if not isinstance(parsed, dict):
        return None
    if set(parsed) != {"summary", "findings"}:
        return None
    summary, findings = parsed.get("summary"), parsed.get("findings")
    if not isinstance(summary, str) or not isinstance(findings, list) or len(findings) > 10:
        return None

    finding_fields = set(_REVIEW_FINDING_FIELDS)
    allowed_finding_fields = (finding_fields, finding_fields - {"line_type"})
    normalized: list[dict[str, object]] = []
    for finding in findings:
        if not isinstance(finding, dict) or set(finding) not in allowed_finding_fields:
            return None
        item = dict(finding)
        line = item["line"]
        confidence = item["confidence"]
        if isinstance(line, str) and re.fullmatch(r"[1-9][0-9]*", line):
            item["line"] = int(line)
        elif type(line) is not int:
            return None
        if isinstance(confidence, str) and re.fullmatch(
            r"[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", confidence
        ):
            try:
                numeric_confidence = float(confidence)
            except ValueError:
                return None
            if not math.isfinite(numeric_confidence) or not 0 <= numeric_confidence <= 1:
                return None
            item["confidence"] = numeric_confidence
        elif (
            type(confidence) not in {int, float}
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            return None
        normalized.append(item)
    candidate: dict[str, object] = {"summary": summary, "findings": normalized}
    try:
        return ModelReview.model_validate(candidate, strict=True)
    except ValidationError:
        return None


def _unwrap_json_code_fence(raw_response: str) -> str:
    """Accept one complete Markdown JSON fence without relaxing JSON validation."""

    stripped = raw_response.strip()
    lines = stripped.splitlines()
    if len(lines) < 3:
        return raw_response

    opening = lines[0].strip()
    marker = opening[:3]
    if marker not in {"```", "~~~"} or lines[-1].strip() != marker:
        return raw_response
    language = opening[3:].strip().lower()
    if language not in {"", "json"}:
        return raw_response
    return "\n".join(lines[1:-1]).strip()


def _json_diagnostics(raw: str) -> dict[str, str | int]:
    # 仅用于诊断和重试反馈；不修复或接受解析后的内容，完整 schema 仍是唯一判据。
    result: dict[str, str | int] = {"response_chars": len(raw), "kind": "schema"}
    stripped = raw.lstrip()
    if not stripped:
        result["kind"] = "empty"
    elif stripped.startswith(("```", "~~~")):
        result["kind"] = "markdown_fence"
    elif stripped[0] not in '{["-0123456789tfn':
        result["kind"] = "non_json"
    else:
        try:
            json.loads(raw)
        except json.JSONDecodeError as error:
            # 不使用异常正文中的未知文本，也不记录出错位置附近的内容。
            result.update(
                kind={
                    "Extra data": "trailing_content",
                    "Invalid \\escape": "invalid_escape",
                    "Unterminated string starting at": "unterminated_string",
                }.get(error.msg, "json_syntax"),
                offset=error.pos,
                line=error.lineno,
                column=error.colno,
            )
        except RecursionError:
            result["kind"] = "nesting_limit"
        except ValueError:
            result["kind"] = "json_syntax"
    return result


def _json_retry_feedback(diagnostic: dict[str, str | int], *, semantic: bool = False) -> dict:
    hints = {
        "empty": "Return a complete JSON object containing summary and findings.",
        "markdown_fence": "Do not wrap JSON in code fences or Markdown.",
        "non_json": "Start with the JSON object; do not add explanations before it.",
        "trailing_content": "End at the closing JSON brace; do not append prose or another object.",
        "invalid_escape": "Use only valid JSON escapes; escape literal backslashes and quotes.",
        "unterminated_string": "Close every JSON string and object; escape embedded quotes.",
        "json_syntax": (
            "Return valid JSON with properly escaped strings, commas and closing braces."
        ),
        "nesting_limit": "Use only the nesting required by the review schema.",
    }
    instruction = hints.get(diagnostic.get("kind"))
    if semantic and diagnostic.get("kind") == "empty":
        # 语义复核必须保留候选裁决，不能沿用初审空输出的 findings 提示。
        instruction = (
            "Return a complete JSON object containing summary, empty findings, "
            "context_checks and candidate_decisions."
        )
    return {"json_diagnostics": diagnostic, "syntax_instruction": instruction}


def _schema_issue_codes(error: ValidationError) -> tuple[str, ...]:
    codes: list[str] = []
    for issue in error.errors(include_url=False):
        code = issue.get("type")
        if not isinstance(code, str) or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code) is None:
            code = "unknown"
        if code not in codes:
            codes.append(code)
        if len(codes) >= _MAX_SCHEMA_ISSUES:
            break
    return tuple(codes) or ("unknown",)


def _invalid_locations(
    response: ModelReview,
    review_input: ReviewInput,
) -> tuple[Finding, ...]:
    visible_added_lines = dict(review_input.visible_added_lines)
    visible_deleted_lines = dict(review_input.visible_deleted_lines)
    return tuple(
        finding
        for finding in response.findings
        if finding.line
        not in (
            visible_deleted_lines if finding.line_type == "deleted" else visible_added_lines
        ).get(finding.path, frozenset())
    )


def _render_retry_prompt(
    review_input: ReviewInput,
    invalid_locations: tuple[Finding, ...],
) -> str:
    visible_added_lines = dict(review_input.visible_added_lines)
    visible_deleted_lines = dict(review_input.visible_deleted_lines)
    feedback = {
        "validation_error": (
            "Finding path, line_type, and line must reference a matching changed line in the diff."
        ),
        "invalid_findings": [
            {
                "path": finding.path,
                "line": finding.line,
                "line_type": finding.line_type,
                "allowed_added_lines": _format_line_ranges(
                    visible_added_lines.get(finding.path, frozenset())
                ),
                "allowed_deleted_lines": _format_line_ranges(
                    visible_deleted_lines.get(finding.path, frozenset())
                ),
            }
            for finding in invalid_locations
        ],
        "instruction": (
            "Return a complete replacement JSON review using only allowed added or deleted lines."
        ),
    }
    return "\n".join(
        [
            review_input.text,
            "<review_validation_feedback>",
            prompt_json(feedback),
            "</review_validation_feedback>",
        ]
    )


def _render_schema_retry_prompt(
    review_input: ReviewInput,
    schema_issues: tuple[str, ...],
    json_diagnostics: dict[str, str | int] | None = None,
) -> str:
    feedback = {
        **_json_retry_feedback(json_diagnostics or {}),
        "validation_error": "The previous response did not match the required JSON schema.",
        "violations": list(schema_issues) or ["unknown"],
        "required_top_level_fields": list(_REVIEW_TOP_LEVEL_FIELDS),
        "required_finding_fields": list(_REVIEW_FINDING_FIELDS),
        "instruction": (
            "Return a complete replacement JSON object only; no Markdown or additional fields."
        ),
    }
    return "\n".join(
        [
            review_input.text,
            "<review_schema_feedback>",
            prompt_json(feedback),
            "</review_schema_feedback>",
        ]
    )


def _required_source_pairs(value: object) -> tuple[tuple[str, str], ...] | None:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        return None
    pairs: list[tuple[str, str]] = []
    for pair in value:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or not all(isinstance(item, str) and item for item in pair)
        ):
            return None
        normalized = (pair[0], pair[1])
        if normalized not in pairs:
            pairs.append(normalized)
    return tuple(pairs)


def _agent_required_sources(decision, checks, records) -> tuple[tuple[str, str], ...]:
    """只从该候选自己的裁决和 context check 收集源码证据。

    locator 只能定位，不是源码证明；其他候选引用的证据不会被借给当前候选。
    """

    references = list(decision.evidence_ids)
    for check_id in decision.context_check_ids:
        check = checks.get(check_id)
        if check is not None:
            references.extend(check.evidence_ids)
    pairs: list[tuple[str, str]] = []
    for reference in references:
        record = records.get(reference)
        if not isinstance(record, dict) or record.get("status") != "ok":
            continue
        sha, path = record.get("sha"), record.get("path")
        if not isinstance(sha, str) or not isinstance(path, str) or not sha or not path:
            continue
        pair = (sha, path)
        if pair not in pairs:
            pairs.append(pair)
    return tuple(pairs)


def _semantic_candidates(
    response: ModelReview,
    *,
    minimum_confidence: float = _MIN_FINDING_CONFIDENCE,
) -> ModelReview:
    return ModelReview(
        summary=response.summary,
        findings=[
            finding for finding in response.findings if finding.confidence >= minimum_confidence
        ],
    )


def _candidate_id(finding: Finding) -> str:
    payload = finding.model_dump(mode="json")
    return (
        "candidate:"
        + hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:24]
    )


def _absence_claim_type(finding: Finding) -> str | None:
    text = f"{finding.title} {finding.body}".casefold()
    migration_terms = (
        "缺少迁移",
        "没有迁移",
        "没有对应数据库迁移",
        "未添加迁移",
        "不存在迁移",
        "无对应迁移",
        "missing migration",
        "no migration",
        "migration is missing",
        "lacks a migration",
    )
    if any(term in text for term in migration_terms):
        return "migration"
    implementation_terms = (
        "缺少实现",
        "没有实现",
        "未实现",
        "缺少定义",
        "没有定义",
        "未定义",
        "未注册",
        "没有注册",
        "缺少注册",
    )
    implementation_pattern = (
        r"\b(?:missing implementation|not implemented|unimplemented|"
        r"missing definition|not defined|missing registration|not registered)\b"
    )
    if any(term in text for term in implementation_terms) or re.search(
        implementation_pattern, text, re.IGNORECASE
    ):
        return "implementation"
    return None


def _validate_absence_claim(
    finding,
    checks,
    evidence_records,
    manifest,
    *,
    head_sha: str,
    base_sha: str | None,
    manifest_complete: bool,
    decision: AgentCandidateDecision | None = None,
) -> None:
    required_type = _absence_claim_type(finding)
    if required_type is None:
        return
    finding_sha = base_sha if finding.line_type == "deleted" else head_sha
    if (
        required_type == "implementation"
        and decision is not None
        and decision.decision == "exclude"
    ):
        references = list(decision.evidence_ids)
        for check in checks:
            references.extend(check.evidence_ids)
        if finding_sha is not None and any(
            identity.startswith("source:")
            and isinstance(record := evidence_records.get(identity), dict)
            and record.get("status") == "ok"
            and record.get("sha") == finding_sha
            for identity in references
        ):
            return
        raise EvidenceError(
            "evidence_incomplete",
            evidence_diagnostics={
                "source": "absence_claim_unverified",
                "check_type": "implementation",
                "reason": "source_evidence_missing",
            },
        )
    matching = [check for check in checks if check.check_type == required_type]
    if not matching:
        raise EvidenceError(
            "context_check_required",
            evidence_diagnostics={
                "source": "context_check_required",
                "check_type": required_type,
            },
        )
    failure_reason = "complete_file_missing"
    for check in matching:
        if check.status != "complete":
            raise EvidenceError(
                "evidence_incomplete",
                evidence_diagnostics={
                    "source": "absence_claim_unverified",
                    "check_type": required_type,
                    "reason": "check_status_incomplete",
                },
            )
        if required_type == "implementation" and check.scope != finding.path:
            failure_reason = "complete_file_missing"
            continue
        if required_type == "migration" and not manifest_complete:
            failure_reason = "migration_scan_incomplete"
            continue
        complete = complete_source_paths(evidence_records, evidence_ids=check.evidence_ids)
        if finding_sha is None or (finding_sha, finding.path) not in complete:
            failure_reason = "complete_file_missing"
            continue
        if required_type == "migration":
            package_root = _migration_package_root(finding.path)
            migration_root = f"{package_root}/migrations" if package_root else "migrations"
            if check.scope != f"migration:{migration_root}":
                failure_reason = "migration_scan_incomplete"
                continue
            directory_scans = {}
            for identity in check.evidence_ids:
                record = evidence_records.get(identity)
                if (
                    isinstance(record, dict)
                    and record.get("kind") == "directory"
                    and record.get("path") == migration_root
                    and record.get("recursive") is True
                    and record.get("complete") is True
                    and isinstance(record.get("paths"), list)
                    and record.get("sha") in {head_sha, base_sha}
                ):
                    directory_scans[record["sha"]] = set(record["paths"])
            if (
                head_sha not in directory_scans
                or base_sha is None
                or base_sha not in directory_scans
            ):
                failure_reason = "migration_scan_incomplete"
                continue
            base_files = directory_scans[base_sha]
            head_files = directory_scans[head_sha]
            if any(
                not isinstance(path, str)
                or not path.startswith(migration_root + "/")
                or not is_context_path_allowed(path)
                for path in base_files | head_files
            ):
                failure_reason = "migration_scan_incomplete"
                continue
            migration_paths = {
                (entry.get("side"), entry.get("path"))
                for entry in manifest
                if isinstance(entry, dict)
                and isinstance(entry.get("path"), str)
                and entry["path"].startswith(migration_root + "/")
            }
            migration_paths |= {("head", path) for path in head_files - base_files}
            migration_paths |= {("base", path) for path in base_files - head_files}
            unresolved = set()
            for side, path in migration_paths:
                sha = head_sha if side == "head" else base_sha if side == "base" else None
                if sha is None or (sha, path) not in complete:
                    unresolved.add((side, path))
            if unresolved:
                failure_reason = "migration_scan_incomplete"
                continue
        return
    raise EvidenceError(
        "evidence_incomplete",
        evidence_diagnostics={
            "source": "absence_claim_unverified",
            "check_type": required_type,
            "reason": failure_reason,
        },
    )


def _migration_package_root(path: str) -> str:
    """Match model/service files to migrations at their repository package root."""
    parts = path.split("/")
    if len(parts) > 1 and parts[0] in {"apps", "src", "modules", "packages"}:
        return "/".join(parts[:2])
    return parts[0] if len(parts) > 1 else ""


def _format_line_ranges(lines: frozenset[int]) -> str:
    ordered = sorted(lines)
    if not ordered:
        return ""
    ranges: list[str] = []
    start = previous = ordered[0]
    for line in ordered[1:]:
        if line == previous + 1:
            previous = line
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = line
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def _file_coverage_from_plan(
    plan: ReviewPlan,
    successful: tuple[_BatchOutcome, ...],
    skipped: tuple[tuple[str, str], ...],
    incomplete_paths: Iterable[str] = (),
) -> FileCoverage:
    planned_chunks: dict[str, set[str]] = {}
    for batch in plan.batches:
        for chunk in batch.chunks:
            planned_chunks.setdefault(chunk.path, set()).add(chunk.chunk_id)
    successful_ids = {
        chunk.chunk_id
        for outcome in successful
        if outcome.response is not None
        for chunk in outcome.batch.chunks
    }
    successful_paths = {path for path, ids in planned_chunks.items() if ids & successful_ids}
    gaps = {path for path, reason in skipped if reason not in EXPECTED_EXCLUSION_REASONS}
    # 候选级缺证不是批次故障，但该文件不能被报告为完整。
    incomplete = set(incomplete_paths)
    complete_paths = {
        path
        for path, ids in planned_chunks.items()
        if ids <= successful_ids and path not in gaps and path not in incomplete
    }
    file_paths = plan.file_paths or tuple(
        dict.fromkeys((*plan.eligible_paths, *(path for path, _ in skipped), *planned_chunks))
    )
    return build_file_coverage(
        file_paths, plan.eligible_paths, successful_paths, complete_paths, skipped
    )


def _coverage_from_plan(
    plan: ReviewPlan,
    *,
    successful: tuple[_BatchOutcome, ...] = (),
    failed: int = 0,
    omitted: int = 0,
    skipped: Iterable[tuple[str, str]] | None = None,
    model_calls: int = 0,
    incomplete_paths: Iterable[str] = (),
) -> ReviewInput:
    visible: dict[str, set[int]] = {}
    deleted: dict[str, set[int]] = {}
    included: list[str] = []
    chunk_ids: list[str] = []
    reviewed_chunks = 0
    for outcome in successful:
        reviewed_chunks += len(outcome.batch.chunks)
        chunk_ids.extend(chunk.chunk_id for chunk in outcome.batch.chunks)
        for chunk in outcome.batch.chunks:
            if chunk.path not in included:
                included.append(chunk.path)
            visible.setdefault(chunk.path, set()).update(chunk.visible_added_lines)
            deleted.setdefault(chunk.path, set()).update(chunk.visible_deleted_lines)

    planned_in_batches = sum(len(batch.chunks) for batch in plan.batches)
    omitted_chunks = max(0, plan.total_chunks - planned_in_batches) + omitted
    skipped_items = list(plan.skipped if skipped is None else skipped)
    return ReviewInput(
        text="",
        included_paths=tuple(included),
        skipped=_unique_skipped(skipped_items),
        truncated=plan.truncated,
        redacted_paths=plan.redacted_paths,
        visible_added_lines=tuple((path, frozenset(lines)) for path, lines in visible.items()),
        visible_deleted_lines=tuple((path, frozenset(lines)) for path, lines in deleted.items()),
        chunk_ids=tuple(chunk_ids),
        total_chunks=plan.total_chunks,
        reviewed_chunks=reviewed_chunks,
        failed_chunks=failed,
        omitted_chunks=omitted_chunks,
        model_calls=model_calls,
        file_coverage=_file_coverage_from_plan(
            plan, successful, tuple(skipped_items), incomplete_paths=incomplete_paths
        ),
    )


def _checkpoint_payload(outcome: _BatchOutcome) -> dict[str, object]:
    payload: dict[str, object] = {
        "status": "succeeded" if outcome.response is not None else "failed",
        "chunk_ids": [chunk.chunk_id for chunk in outcome.batch.chunks],
    }
    if outcome.channel_calls is not None:
        payload["channel_calls"] = list(outcome.channel_calls)
    if outcome.evidence_metadata or outcome.agent_calls:
        payload["evidence_metadata"] = outcome.evidence_metadata
        payload["evidence_refs"] = [list(refs) for refs in outcome.evidence_refs]
        payload["agent_calls"] = outcome.agent_calls
        payload["evidence_files"] = [list(key) for key in outcome.evidence_files]
        payload["context_chars"] = outcome.context_chars
        payload["evidence_completion"] = outcome.evidence_completion
    if outcome.response is None:
        payload["error_code"] = outcome.error_code or "batch_failed"
        payload["model_calls"] = outcome.model_calls
        payload["stage"] = outcome.stage
        payload["schema_issues"] = list(outcome.schema_issues)
        if outcome.json_diagnostics:
            payload["json_diagnostics"] = outcome.json_diagnostics
        if outcome.semantic_diagnostics:
            payload["semantic_diagnostics"] = outcome.semantic_diagnostics
        if outcome.evidence_diagnostics:
            payload["evidence_diagnostics"] = outcome.evidence_diagnostics
        return payload
    # Checkpoints hold the already schema-validated structured result, not a
    # rendered Discussion.  Markdown escaping belongs at the presentation
    # boundary; applying it here can expand a valid field past its schema
    # limit and make an otherwise reusable checkpoint fail to resume.
    payload["summary"] = outcome.response.summary
    payload["findings"] = [
        {
            "severity": finding.severity,
            # Paths and line types are validated against the batch before they
            # reach this point.  Preserve their exact spelling so a resumed
            # checkpoint still passes the changed-line location check.
            "path": finding.path,
            "line": finding.line,
            "line_type": finding.line_type,
            "title": finding.title,
            "body": finding.body,
            "confidence": finding.confidence,
        }
        for finding in outcome.response.findings
    ]
    payload["model_calls"] = outcome.model_calls
    if outcome.semantic_incomplete:
        # 可选安全元数据：只保存候选 ID、定位和必要源码 (sha, path)。
        payload["semantic_incomplete"] = [
            {
                "candidate_id": item.candidate_id,
                "path": item.path,
                "line": item.line,
                "required_sources": [[sha, path] for sha, path in item.required_sources],
            }
            for item in outcome.semantic_incomplete
        ]
    return payload


def _semantic_incomplete_from_checkpoint(
    batch: ReviewBatch, payload: dict[str, object]
) -> tuple[CandidateIncomplete, ...] | None:
    """严格校验可选候选未核实元数据；旧 checkpoint 缺字段按空处理。"""

    raw = payload.get("semantic_incomplete", [])
    if not isinstance(raw, list) or len(raw) > 10:
        return None
    visible: dict[str, set[int]] = {}
    for path, lines in (*batch.input.visible_added_lines, *batch.input.visible_deleted_lines):
        visible.setdefault(path, set()).update(lines)
    validated: list[CandidateIncomplete] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict) or set(item) != {
            "candidate_id",
            "path",
            "line",
            "required_sources",
        }:
            return None
        candidate_id = item["candidate_id"]
        path = item["path"]
        line = item["line"]
        if (
            not isinstance(candidate_id, str)
            or re.fullmatch(r"candidate:[a-f0-9]{24}", candidate_id) is None
            or not isinstance(path, str)
            or path not in batch.input.included_paths
            or type(line) is not int
            or line not in visible.get(path, set())
            or candidate_id in seen
        ):
            return None
        required = _required_source_pairs(item["required_sources"])
        if required is None:
            return None
        for sha, source_path in required:
            if re.fullmatch(r"[0-9a-f]{40}", sha) is None or not is_context_path_allowed(
                source_path
            ):
                return None
        seen.add(candidate_id)
        validated.append(
            CandidateIncomplete(
                candidate_id=candidate_id,
                path=path,
                line=line,
                required_sources=required,
            )
        )
    return tuple(validated)


def _outcome_from_checkpoint(
    batch: ReviewBatch,
    payload: dict[str, object],
    *,
    evidence: RepositoryEvidence | None = None,
    review_mode: str = "agent",
    max_calls: int = 24,
    channel_count: int = 1,
) -> _BatchOutcome | None:
    raw_chunk_ids = payload.get("chunk_ids")
    if not isinstance(raw_chunk_ids, list) or tuple(raw_chunk_ids) != batch.input.chunk_ids:
        return None
    # A successful checkpoint necessarily came from at least one model call.
    # Older rows did not persist this field; count them conservatively instead
    # of allowing a retry to bypass the review-head-wide budget.
    raw_model_calls = payload.get("model_calls", 1)
    if (
        not isinstance(raw_model_calls, int)
        or isinstance(raw_model_calls, bool)
        or raw_model_calls < 1
    ):
        return None
    try:
        response = ModelReview.model_validate(
            {
                "summary": payload.get("summary"),
                "findings": payload.get("findings"),
            }
        )
    except ValidationError:
        return None
    if any(finding.path not in batch.input.included_paths for finding in response.findings):
        return None
    if _invalid_locations(response, batch.input):
        return None
    semantic_incomplete = _semantic_incomplete_from_checkpoint(batch, payload)
    if semantic_incomplete is None:
        return None
    if evidence is not None:
        metadata = payload.get("evidence_metadata")
        refs = payload.get("evidence_refs")
        state = _agent_checkpoint_state(
            batch,
            payload,
            evidence,
            review_mode=review_mode,
            max_calls=max_calls,
            channel_count=channel_count,
        )
        if state is None or not _valid_evidence_checkpoint(
            metadata, refs, response, batch, evidence
        ):
            return None
        calls, files, chars = state
        return _BatchOutcome(
            batch=batch,
            response=response,
            model_calls=raw_model_calls,
            evidence_metadata=metadata,
            evidence_refs=tuple(tuple(ids) for ids in refs),
            agent_calls=calls,
            evidence_files=files,
            context_chars=chars,
            evidence_completion=payload["evidence_completion"],
            semantic_incomplete=semantic_incomplete,
        )
    return _BatchOutcome(
        batch=batch,
        response=response,
        model_calls=raw_model_calls,
        semantic_incomplete=semantic_incomplete,
    )


def _agent_checkpoint_state(
    batch,
    payload,
    repository,
    *,
    review_mode="agent",
    max_calls=24,
    channel_count=1,
):
    """只恢复安全预算，不恢复对话；损坏的状态不能被解释为新额度。"""
    if payload is None:
        return {}, (), 0
    calls = payload.get("agent_calls")
    files = payload.get("evidence_files")
    chars = payload.get("context_chars")
    try:
        completion = repository.new_batch()
        completion.restore_completion(payload.get("evidence_completion"), mirror=False)
    except EvidenceError:
        return None
    if (
        payload.get("chunk_ids") != list(batch.input.chunk_ids)
        or payload.get("status") not in {"succeeded", "failed"}
        or not isinstance(calls, dict)
        or not isinstance(files, list)
        or len(files) > MAX_FILES
        or type(chars) is not int
        or not 0 <= chars <= repository.max_context_chars
    ):
        return None
    if review_mode == "hybrid":
        # Hybrid 的 agent 调用只属于 Stage 2；初审调用由 Stage 1 账本归属。
        # 末轮无工具格式重试仍记在同一 semantic stage 下，只有 checkpoint
        # 明确记录该次重试时才放宽到 7 次，损坏/伪造的计数不能当新额度。
        semantic_format_retries = calls.get("semantic_format_retry")
        semantic_limit = MAX_SEMANTIC_STAGE_TURNS + (
            1 if type(semantic_format_retries) is int and semantic_format_retries == 1 else 0
        )
        allowed = {
            "semantic": semantic_limit,
            "semantic_format_retry": 1,
            "semantic_location_retry": 1,
        }
        allowed.update(
            {
                "tool_" + name: MAX_SEMANTIC_STAGE_TURNS * MAX_TOOLS_PER_TURN
                for name in ("read_file", "list_files", "search_code")
            }
        )
    else:
        initial_format_retries = calls.get("initial_format_retry")
        semantic_format_retries = calls.get("semantic_format_retry")
        allowed = {
            "initial": MAX_STAGE_TURNS
            + (1 if type(initial_format_retries) is int and initial_format_retries == 1 else 0),
            "semantic": MAX_SEMANTIC_STAGE_TURNS
            + (1 if type(semantic_format_retries) is int and semantic_format_retries == 1 else 0),
        }
        allowed.update(
            {
                f"{stage}_{kind}": 1
                for stage in ("initial", "semantic")
                for kind in ("format_retry", "location_retry")
            }
        )
        allowed.update(
            {
                "tool_" + name: (MAX_STAGE_TURNS + MAX_SEMANTIC_STAGE_TURNS) * MAX_TOOLS_PER_TURN
                for name in ("read_file", "list_files", "search_code")
            }
        )
    if any(
        key not in allowed or type(value) is not int or not 0 <= value <= allowed[key]
        for key, value in calls.items()
    ):
        return None
    model_calls = payload.get("model_calls")
    if type(model_calls) is not int or model_calls < 0:
        return None
    if review_mode == "hybrid":
        channel_calls = payload.get("channel_calls")
        stage1_stages = {"initial", "format_retry", "location_retry"}
        if (
            not 0 <= model_calls <= max_calls
            or not isinstance(channel_calls, list)
            or len(channel_calls) != model_calls
        ):
            return None
        stage_counts = dict.fromkeys(stage1_stages, 0)
        semantic_calls = 0
        successful_stage1 = False
        for call in channel_calls:
            if not isinstance(call, dict) or not isinstance(call.get("stage"), str):
                return None
            stage = call["stage"]
            if stage == "semantic":
                semantic_calls += 1
            elif stage in stage1_stages:
                stage_counts[stage] += 1
                if call.get("error_code") is None:
                    successful_stage1 = True
            else:
                return None
        if semantic_calls != calls.get("semantic", 0):
            return None
        if (
            stage_counts["format_retry"] > stage_counts["initial"] * channel_count
            or stage_counts["location_retry"] > stage_counts["initial"] * channel_count
        ):
            return None
        if payload["status"] == "succeeded" and (
            model_calls < 1 + calls.get("semantic", 0)
            or stage_counts["initial"] < 1
            or not successful_stage1
            or not channel_calls
            or channel_calls[-1].get("error_code") is not None
        ):
            return None
    elif model_calls != calls.get("initial", 0) + calls.get("semantic", 0):
        return None
    validated = []
    for key in files:
        if (
            not isinstance(key, list)
            or len(key) != 2
            or not isinstance(key[0], str)
            or key[0] not in {repository.head_sha, repository.base_sha}
            or not is_context_path_allowed(key[1])
            or key[1] in repository.excluded_paths
        ):
            return None
        validated.append(tuple(key))
    if len(set(validated)) != len(validated):
        return None
    if payload["status"] == "succeeded":
        metadata = payload.get("evidence_metadata")
        try:
            response = ModelReview.model_validate(
                {"summary": payload.get("summary"), "findings": payload.get("findings")}
            )
        except ValidationError:
            return None
        if not _valid_evidence_checkpoint(
            metadata, payload.get("evidence_refs"), response, batch, repository
        ):
            return None
        if (
            review_mode == "hybrid"
            and (bool(response.findings) or bool(payload.get("semantic_incomplete")))
            and (calls.get("semantic", 0) < 1 or channel_calls[-1].get("stage") != "semantic")
        ):
            return None
        # 仅复用完整成功结果时由已校验元数据证明读取；失败会话仍须重新读取源码。
        persisted_complete_read_paths = completion.complete_read_paths
        completion.read_paths = {
            (value["sha"], value["path"])
            for identity, value in metadata.items()
            if identity.startswith("source:")
        }
        if not source_total_lines_consistent(metadata):
            return None
        completion.complete_read_paths = complete_source_paths(metadata)
        if completion.complete_read_paths != persisted_complete_read_paths:
            return None
        # 目录记录中的每个路径都必须已登记为目录定位，避免元数据与
        # evidence_completion 脱节后绕过目录完整性门禁。
        if any(
            (value["sha"], item) not in completion.directory_locator_paths
            for identity, value in metadata.items()
            if identity.startswith("locator:")
            for item in value["paths"]
        ):
            return None
        if completion.blocking_reasons(include_search=review_mode != "hybrid"):
            return None
    return dict(calls), tuple(validated), chars


def _diff_evidence(batch: ReviewBatch, repository: RepositoryEvidence) -> list[dict]:
    return [
        {
            "evidence_id": "diff:" + chunk.chunk_id,
            "path": chunk.path,
            "sha": repository.head_sha,
            "base_sha": repository.base_sha,
            "added_lines": _format_line_ranges(chunk.visible_added_lines),
            "deleted_lines": _format_line_ranges(chunk.visible_deleted_lines),
            "content_hash": hashlib.sha256(chunk.diff.encode()).hexdigest(),
            "truncated": False,
        }
        for chunk in batch.chunks
    ]


def _valid_evidence_checkpoint(metadata, refs, response, batch, repository) -> bool:
    if (
        not isinstance(metadata, dict)
        or not isinstance(refs, list)
        or len(refs) != len(response.findings)
    ):
        return False
    expected_diff = {value["evidence_id"]: value for value in _diff_evidence(batch, repository)}
    for identity, value in metadata.items():
        if not isinstance(identity, str) or not isinstance(value, dict):
            return False
        if identity in expected_diff:
            if value != expected_diff[identity]:
                return False
            continue
        if identity.startswith("locator:"):
            path = value.get("path")
            recursive = value.get("recursive")
            if (
                set(value)
                != {
                    "status",
                    "evidence_id",
                    "kind",
                    "sha",
                    "path",
                    "recursive",
                    "paths",
                    "complete",
                    "truncated",
                }
                or value.get("status") != "locator"
                or value.get("kind") != "directory"
                or value.get("evidence_id") != identity
                or value.get("sha") not in {repository.head_sha, repository.base_sha}
                or not isinstance(path, str)
                or not is_context_path_allowed(path, directory=True)
                or type(recursive) is not bool
                or type(value.get("complete")) is not bool
                or value.get("complete") is not True
                or value.get("truncated") is not False
                or not isinstance(value.get("paths"), list)
                or len(value["paths"]) > MAX_FILES * 100
                or any(
                    not isinstance(item, str)
                    or (path != "" and not item.startswith(path + "/"))
                    or not is_context_path_allowed(item)
                    or item in repository.excluded_paths
                    for item in value["paths"]
                )
                or value["paths"] != sorted(set(value["paths"]))
                or identity
                != "locator:"
                + hashlib.sha256(
                    f"list_files\0{value['sha']}\0{path}\0{recursive}".encode()
                ).hexdigest()[:24]
            ):
                return False
            continue
        if set(value) != {
            "status",
            "evidence_id",
            "path",
            "sha",
            "start_line",
            "end_line",
            "total_lines",
            "content_hash",
            "truncated",
            "complete_file",
        }:
            return False
        if (
            value["status"] != "ok"
            or value["evidence_id"] != identity
            or type(value["truncated"]) is not bool
            or type(value["complete_file"]) is not bool
            or not is_context_path_allowed(value["path"])
            or value["path"] in repository.excluded_paths
            or value["sha"] not in {repository.head_sha, repository.base_sha}
            or not isinstance(value["content_hash"], str)
            or re.fullmatch(r"[a-f0-9]{64}", value["content_hash"]) is None
            or any(
                type(value[k]) is not int or value[k] < 0
                for k in ("start_line", "end_line", "total_lines")
            )
            or (
                value["total_lines"] == 0
                and (
                    value["start_line"] != 0
                    or value["end_line"] != 0
                    or value["complete_file"] is not True
                )
            )
            or (
                value["total_lines"] > 0
                and (
                    not 1 <= value["start_line"] <= value["end_line"] <= value["total_lines"]
                    or value["complete_file"]
                    != (value["start_line"] == 1 and value["end_line"] == value["total_lines"])
                )
            )
            or value["truncated"] == value["complete_file"]
        ):
            return False
        raw = "\0".join(
            str(value[key])
            for key in (
                "sha",
                "path",
                "start_line",
                "end_line",
                "content_hash",
            )
        )
        if identity != "source:" + hashlib.sha256(raw.encode()).hexdigest()[:24]:
            return False
    return expected_diff.keys() <= metadata.keys() and all(
        isinstance(ids, list)
        and 1 <= len(ids) <= 20
        and all(isinstance(i, str) and i in metadata for i in ids)
        for ids in refs
    )


def _checkpoint_model_calls(
    batch: ReviewBatch,
    payload: dict[str, object] | None,
) -> int:
    """Read a conservative per-batch usage value from an untrusted row."""

    if payload is None:
        return 0
    raw_chunk_ids = payload.get("chunk_ids")
    if not isinstance(raw_chunk_ids, list) or tuple(raw_chunk_ids) != batch.input.chunk_ids:
        return 0
    raw_model_calls = payload.get("model_calls")
    if raw_model_calls is None:
        # Rows written before model-call accounting existed may still represent
        # a provider call when they are marked successful or failed.
        return 1
    if (
        not isinstance(raw_model_calls, int)
        or isinstance(raw_model_calls, bool)
        or raw_model_calls < 0
    ):
        return 0
    return raw_model_calls


def _agent_evidence_diagnostics(
    evidence: EvidenceBatch, *, include_search: bool = True
) -> dict[str, object]:
    """Return only safe aggregate evidence state for stage diagnostics."""

    return {
        "reasons": evidence.blocking_reasons(include_search=include_search),
        "unread_groups": [
            {"side": group["side"], "kind": group["kind"], "path_count": len(group["paths"])}
            for group in evidence.blocking_unread_groups(include_search=include_search)
        ],
        "pending_pages": evidence.has_incomplete_directories(),
    }


def _evidence_reference_diagnostics(
    source: str,
    referenced_ids: Iterable[str],
    provided_ids: set[str],
) -> dict[str, object]:
    """Summarize invalid evidence references without echoing any raw identifier."""

    invalid_count = 0
    unknown_count = 0
    format_invalid_count = 0
    prefix_counts = {"diff": 0, "source": 0, "locator": 0, "other": 0}
    for identity in referenced_ids:
        if identity in provided_ids:
            continue
        invalid_count += 1
        match = _EVIDENCE_ID_PATTERN.fullmatch(identity)
        if match is not None:
            unknown_count += 1
            prefix_counts[match.group(1)] += 1
            continue
        format_invalid_count += 1
        prefix = identity.split(":", 1)[0] if ":" in identity else None
        # 只有明确属于三类证据前缀的畸形 ID 才计入该前缀；路径、查询片段
        # 与其他任意文本一律归入 other，不泄露原始内容。
        prefix_counts[prefix if prefix in _EVIDENCE_ID_PREFIXES else "other"] += 1
    return {
        "source": source,
        "invalid_count": invalid_count,
        "unknown_count": unknown_count,
        "format_invalid_count": format_invalid_count,
        "prefix_counts": prefix_counts,
    }


def _diagnostic(
    request: ReviewRequest,
    stage: str,
    batch: int,
    error_code: str | None,
    schema_issues: tuple[str, ...] = (),
    *,
    round_index: int | None = None,
    tool: str | None = None,
    elapsed_seconds: float | None = None,
    json_diagnostics: dict[str, str | int] | None = None,
    semantic_diagnostics: dict[str, int] | None = None,
    evidence_diagnostics: dict[str, object] | None = None,
    stage1_raw_findings: int | None = None,
    stage1_candidates: int | None = None,
    stage1_filtered_below_threshold: int | None = None,
) -> None:
    # 所有字段来自内部枚举或已过滤的 schema 类型；不包含响应、源码和异常正文。
    diagnostic = {
        "project_id": request.project_id,
        "mr_iid": request.mr_iid,
        "head_sha": request.head_sha,
        "stage": stage,
        "batch": batch,
        "error_code": error_code,
        "schema_issues": list(schema_issues),
    }
    if round_index is not None:
        diagnostic["round"] = round_index
    if json_diagnostics:
        diagnostic["json_diagnostics"] = json_diagnostics
    if semantic_diagnostics:
        diagnostic["semantic_diagnostics"] = semantic_diagnostics
    if evidence_diagnostics:
        diagnostic["evidence_diagnostics"] = evidence_diagnostics
    if tool is not None:
        diagnostic["tool"] = tool
    if elapsed_seconds is not None:
        diagnostic["elapsed_seconds"] = round(elapsed_seconds, 3)
    if stage1_raw_findings is not None:
        diagnostic["stage1_raw_findings"] = stage1_raw_findings
    if stage1_candidates is not None:
        diagnostic["stage1_candidates"] = stage1_candidates
    if stage1_filtered_below_threshold is not None:
        diagnostic["stage1_filtered_below_threshold"] = stage1_filtered_below_threshold
    logger.log(
        logging.WARNING if error_code else logging.INFO,
        "review_stage %s",
        json.dumps(diagnostic),
        extra={"review_diagnostic": diagnostic},
    )


def _parse_stage(raw: str, request: ReviewRequest, stage: str, batch: int = 0) -> ModelReview:
    try:
        return _parse_model_response(raw)
    except ReviewValidationError as error:
        _diagnostic(
            request,
            stage,
            batch,
            error.error_code,
            error.schema_issues,
            json_diagnostics=error.json_diagnostics,
        )
        # 保持既有重试分支的原始错误契约；仅诊断区分初审与复核。
        raise


def _checkpoint_error_code(error: Exception) -> str:
    if isinstance(error, ModelResponseError):
        return error.error_code
    if isinstance(error, httpx.HTTPStatusError):
        return "remote_http"
    if isinstance(error, httpx.HTTPError):
        return "transport"
    return "transport"


def _mark_last_call_error(
    request: ReviewRequest, stage: str, batch: int, error_code: str, *, start_index: int = 0
) -> None:
    """Attach a safe validation outcome to the request that produced it.

    Model transport records are created before the adapter returns.  A local
    schema/location/semantic check can therefore fail after a successful HTTP
    response while the record still has ``error_code=None``.  Mark only the
    most recent matching record so a validation failure is not later mistaken
    for a channel failure or a successful call during checkpoint restore.

    ``start_index`` bounds the scan to calls made by the current stage attempt,
    so a retry that issues no new call cannot rewrite restored history.
    """

    if not isinstance(error_code, str) or not error_code:
        return
    for record in reversed(request.channel_calls[start_index:]):
        if (
            record.get("stage") == stage
            and record.get("batch") == batch
            and record.get("error_code") is None
        ):
            record["error_code"] = error_code
            return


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


_CHANNEL_STAGE_LABELS = {
    "initial": "初审",
    "semantic": "复核",
    "format_retry": "格式重试",
    "location_retry": "位置重试",
}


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


_SAFE_INLINE_CODE_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./:=\-+]{0,63}")
_INLINE_CODE_SPAN = re.compile(r"`([^`\n]+)`")
_INLINE_CODE_URL_PREFIX = re.compile(
    r"(?:(?:https?|ftp|file|mailto|javascript|data):|www\.)", re.IGNORECASE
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
    replacements = {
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
    if coverage is not None and (files := coverage.file_coverage) is not None:
        title = f"审查明细（{files.complete}/{files.planned} 文件）"  # noqa: RUF001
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
