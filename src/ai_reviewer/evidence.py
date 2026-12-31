"""任务隔离的只读取证；只有完整脱敏后的源码片段可以成为证据。"""

import hashlib
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_reviewer.diffing import (
    context_path_denial_reason,
    is_context_path_allowed,
    recoverable_context_path_issue,
    redact_source,
)
from ai_reviewer.gitlab import GitLabCoverageError, RepositoryFile, RepositoryPage

EVIDENCE_POLICY = "repository-evidence-v10"
EVIDENCE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "agent_unknown_tool",
        "evidence_path_denied",
        "evidence_file_budget",
        "evidence_context_budget",
        "evidence_scope_mismatch",
        "evidence_redaction_failed",
        "evidence_unavailable",
        "evidence_base_unavailable",
        "evidence_invalid_range",
        "evidence_invalid_page",
        "evidence_incomplete",
        "evidence_page_incomplete",
    }
)
MAX_FILES = 100
MAX_CONTEXT_CHARS = 300_000
MAX_COMPLETE_READS = MAX_FILES
MAX_STAGE_TURNS = 4
MAX_SEMANTIC_STAGE_TURNS = 6
MAX_TOOLS_PER_TURN = 4
MAX_TOOL_USES_PER_TURN_HARD = 16
MAX_SESSION_BYTES = 8 * 1024 * 1024


class EvidenceError(ValueError):
    def __init__(
        self,
        code: str,
        evidence_diagnostics: dict[str, object] | None = None,
        *,
        schema_issues: tuple[str, ...] = (),
    ):
        super().__init__(code)
        self.error_code = code
        self.evidence_diagnostics = dict(evidence_diagnostics) if evidence_diagnostics else {}
        self.schema_issues = tuple(schema_issues)


_TOOL_ARGUMENT_NAMES = frozenset(
    {"side", "path", "page", "recursive", "query", "start_line", "end_line"}
)
_SAFE_ISSUE_TYPE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_SAFE_ISSUE_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,31}")


def _tool_schema_issue_codes(error: ValidationError, *, limit: int = 8) -> tuple[str, ...]:
    """Return only safe type/field identifiers from tool-argument validation errors.

    Pydantic diagnostics may embed rejected input, human-readable context and
    documentation URLs.  The retry response only needs to tell the model which
    field and constraint category failed, so those values never leave here.
    """

    codes: list[str] = []
    if limit <= 0:
        return ()
    for issue in error.errors(include_url=False):
        err_type = issue.get("type")
        if not isinstance(err_type, str) or _SAFE_ISSUE_TYPE.fullmatch(err_type) is None:
            err_type = "validation_error"
        field: str | None = None
        location = issue.get("loc")
        if isinstance(location, (list, tuple)):
            for part in location:
                if isinstance(part, str):
                    field = part
                    break
        if field is not None and field not in _TOOL_ARGUMENT_NAMES:
            if _SAFE_ISSUE_FIELD.fullmatch(field) is None:
                # Unknown/malicious extra keys are collapsed instead of echoed.
                field = "extra"
        code = f"{err_type}:{field}" if field is not None else err_type
        if code not in codes:
            codes.append(code)
        if len(codes) >= limit:
            break
    return tuple(codes)


def _validate_context_path(
    path: str,
    *,
    directory: bool,
    excluded_paths: frozenset[str],
) -> None:
    """在任何远端调用或额度扣减前拒绝非法路径。

    只有无歧义格式问题且规范化候选仍通过完整访问策略时才可恢复；策略
    拒绝始终硬中断，避免借错误差异探测敏感、忽略或排除路径。
    """

    denial_reason = context_path_denial_reason(path, directory=directory)
    if denial_reason is None:
        if path in excluded_paths:
            raise EvidenceError(
                "evidence_path_denied",
                evidence_diagnostics={"reason": "excluded_path"},
            )
        return

    recovered = recoverable_context_path_issue(path, directory=directory)
    if recovered is not None:
        reason, candidate = recovered
        candidate_reason = context_path_denial_reason(candidate, directory=directory)
        if candidate_reason in {"sensitive_path", "ignored_path"}:
            raise EvidenceError(
                "evidence_path_denied",
                evidence_diagnostics={"reason": candidate_reason},
            )
        if candidate in excluded_paths:
            raise EvidenceError(
                "evidence_path_denied",
                evidence_diagnostics={"reason": "excluded_path"},
            )
        if candidate_reason is None:
            raise EvidenceError(
                "agent_invalid_tool_arguments",
                evidence_diagnostics={"reason": reason},
                schema_issues=(f"invalid_path:{reason}",),
            )

    raise EvidenceError(
        "evidence_path_denied",
        evidence_diagnostics={"reason": denial_reason},
    )


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    side: Literal["head", "base"]


class ListFiles(_Arguments):
    path: str = Field(max_length=500)
    page: int = Field(ge=1, le=10_000)
    recursive: bool = False


class SearchCode(_Arguments):
    query: str = Field(min_length=1, max_length=200)
    page: int = Field(ge=1, le=10_000)


class ReadFile(_Arguments):
    path: str = Field(min_length=1, max_length=500)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)


_ARGUMENTS: dict[str, type[ListFiles] | type[SearchCode] | type[ReadFile]] = {
    "list_files": ListFiles,
    "search_code": SearchCode,
    "read_file": ReadFile,
}
_DESCRIPTIONS = {
    "list_files": "分页列出当前 MR head/base 的目录。path 必须使用规范的仓库相对路径："
    '根目录传 ""，子目录如 "src"；不要带前导或末尾 "/"，不要用 "."、"./" 或 ".."。'
    "page 从 1 开始。"
    "recursive=true 递归列出子目录；缺失迁移核查必须从第 1 页起完整枚举相关 migrations 目录。"
    "返回的是路径定位，不是已审查的源码；有 next_page 时本页不是完整目录。",
    "search_code": "在当前 MR head/base 搜索符号或短文本，page 从 1 开始。"
    "只返回路径和行号定位，不返回索引片段；读到所需源码后即可停止，"
    "无需翻完所有搜索页或读取偶然命中的无关测试。"
    "要证明问题必须再用 read_file 读取相关实现或测试。",
    "read_file": "读取当前 MR head/base 文件的闭区间行号。path 必须使用规范的仓库相对路径，"
    '如 "src/app.py"；不要带前导 "/" 或 "./"。必须提供 start_line/end_line。'
    "整份文件先脱敏再截取；返回带 SHA 和行号的证据 ID。不存在明确返回 not_found。"
    "truncated/complete_file 描述单次读取是否为整文件；"
    "单次读完或分多段覆盖完整行号区间均可组成完整源码证据。"
    "声称缺少实现时必须覆盖相关文件全部行号。"
    "优先读取被调用函数、调用方和相关测试。补读行不能成为新的 Finding 定位。",
}


def evidence_tools() -> list[dict]:
    return [
        {
            "name": name,
            "description": _DESCRIPTIONS[name],
            "strict": True,
            "input_schema": {
                **arguments.model_json_schema(),
                "required": list(arguments.model_json_schema()["properties"]),
            },
        }
        for name, arguments in _ARGUMENTS.items()
    ]


class RepositoryPort(Protocol):
    async def get_repository_file(
        self, project_id: int, path: str, ref: str
    ) -> RepositoryFile | None: ...
    async def list_repository_files(
        self,
        project_id: int,
        path: str,
        ref: str,
        *,
        page: int,
        recursive: bool = False,
    ) -> RepositoryPage: ...
    async def search_repository_code(
        self,
        project_id: int,
        query: str,
        ref: str,
        *,
        page: int,
    ) -> RepositoryPage: ...


@dataclass(repr=False)
class RepositoryEvidence:
    gitlab: RepositoryPort
    project_id: int
    head_sha: str
    base_sha: str | None
    excluded_paths: frozenset[str] = frozenset()
    target_branch: str | None = None
    max_context_chars: int = MAX_CONTEXT_CHARS
    _files: dict[tuple[str, str], str | None] = field(default_factory=dict)
    requested: set[tuple[str, str]] = field(default_factory=set)
    # 跨批次汇总只用于报告披露，不参与门禁、预算或 checkpoint。
    read_paths: set[tuple[str, str]] = field(default_factory=set)
    locator_paths: set[tuple[str, str]] = field(default_factory=set)
    locator_test_paths: set[tuple[str, str]] = field(default_factory=set)
    has_unread_search: bool = False
    # 未完成分页按出现次数计数，避免多个批次定位同一页时互相清除。
    pending_pages: dict[tuple[str, int], int] = field(default_factory=dict)
    # 单批源码上下文峰值；每次批次 consume 只保留最大值。
    context_chars: int = 0

    def new_batch(self) -> "EvidenceBatch":
        return EvidenceBatch(self)

    async def read(
        self, sha: str, path: str, *, before_fetch: Callable[[], Awaitable[None]] | None = None
    ) -> str | None:
        if not is_context_path_allowed(path) or path in self.excluded_paths:
            raise EvidenceError("evidence_path_denied")
        key = (sha, path)
        if key not in self._files:
            if key not in self.requested and len(self.requested) >= MAX_FILES:
                raise EvidenceError("evidence_file_budget")
            # 404 和失败的请求同样占用唯一文件预算；先持久预留，崩溃不能恢复额度。
            self.requested.add(key)
            if before_fetch is not None:
                await before_fetch()
            value = await self.gitlab.get_repository_file(self.project_id, path, sha)
            if value is None:
                self._files[key] = None
            else:
                if value.sha != sha or value.path != path:
                    raise EvidenceError("evidence_scope_mismatch")
                try:
                    self._files[key] = redact_source(path, value.text)
                except ValueError as error:
                    raise EvidenceError("evidence_redaction_failed") from error
        return self._files[key]

    def note_pending(self, key: tuple[str, int]) -> None:
        self.pending_pages[key] = self.pending_pages.get(key, 0) + 1

    def resolve_pending(self, key: tuple[str, int]) -> None:
        count = self.pending_pages.get(key, 0)
        if count <= 1:
            self.pending_pages.pop(key, None)
        else:
            self.pending_pages[key] = count - 1

    def unread_groups(self) -> list[dict]:
        """跨批次汇总：已定位但整轮未读到源码的实现/测试分组。"""

        return _unread_groups(
            locator_paths=self.locator_paths,
            locator_test_paths=self.locator_test_paths,
            read_paths=self.read_paths,
            head_sha=self.head_sha,
        )

    def incomplete_reasons(self) -> list[str]:
        reasons = _incomplete_reasons(self.unread_groups(), pending_pages=bool(self.pending_pages))
        if self.has_unread_search:
            reasons.append("search_unread")
        return sorted(set(reasons))

    def record_batch_search_disclosure(self, batch: "EvidenceBatch") -> None:
        if batch.has_unread_search():
            self.has_unread_search = True


@dataclass(repr=False)
class EvidenceBatch:
    repository: RepositoryEvidence
    records: dict[str, dict] = field(default_factory=dict)
    chars: int = 0
    pending_pages: set[tuple[str, int]] = field(default_factory=set)
    seen_pages: set[tuple[str, int]] = field(default_factory=set)
    locator_calls: int = 0
    locator_paths: set[tuple[str, str]] = field(default_factory=set)
    locator_test_paths: set[tuple[str, str]] = field(default_factory=set)
    # 按工具来源拆分定位义务：搜索只需读到命中实现，目录必须完整枚举。
    search_locator_paths: set[tuple[str, str]] = field(default_factory=set)
    directory_locator_paths: set[tuple[str, str]] = field(default_factory=set)
    directory_locator_test_paths: set[tuple[str, str]] = field(default_factory=set)
    # 仅记录 list_files 产生的未消费续页；搜索续页仍只进 pending_pages。
    directory_pending_pages: dict[tuple[str, int], tuple[str, str, bool]] = field(
        default_factory=dict
    )
    # 当前会话对每个目录定位从第 1 页起连续读到的最大页码；不进入 checkpoint。
    _directory_contiguous_page: dict[str, int] = field(default_factory=dict)
    read_paths: set[tuple[str, str]] = field(default_factory=set)
    complete_read_paths: set[tuple[str, str]] = field(default_factory=set)
    # 同批同文件已交付行区间，仅本次会话内存使用，不进入 checkpoint。
    delivered_ranges: dict[tuple[str, str], list[tuple[int, int]]] = field(default_factory=dict)
    on_progress: Callable[[], Awaitable[None]] | None = field(default=None, repr=False)

    def consume(self, chars: int) -> None:
        limit = self.repository.max_context_chars
        if self.chars + chars > limit:
            raise EvidenceError(
                "evidence_context_budget",
                evidence_diagnostics={
                    "remaining_chars": limit - self.chars,
                    "requested_chars": chars,
                },
            )
        self.chars += chars
        self.repository.context_chars = max(self.repository.context_chars, self.chars)

    def metadata(self) -> dict[str, dict]:
        return {
            key: {k: v for k, v in value.items() if k != "content"}
            for key, value in self.records.items()
        }

    async def execute(self, name: str, arguments: dict) -> dict:
        argument_type = _ARGUMENTS.get(name)
        if argument_type is None:
            raise EvidenceError("agent_unknown_tool")
        try:
            args = argument_type.model_validate(arguments)
        except ValidationError as error:
            if name in {"list_files", "read_file"} and isinstance(arguments, dict):
                raw_path = arguments.get("path")
                # read_file 的空 path 交给 Pydantic 报 string_too_short；
                # 其他字符串路径先按同一策略判定，避免组合参数错误掩盖硬拒绝。
                if isinstance(raw_path, str) and (name == "list_files" or raw_path != ""):
                    try:
                        _validate_context_path(
                            raw_path,
                            directory=(name == "list_files"),
                            excluded_paths=self.repository.excluded_paths,
                        )
                    except EvidenceError as path_error:
                        if path_error.error_code == "evidence_path_denied":
                            raise
            raise EvidenceError(
                "agent_invalid_tool_arguments",
                schema_issues=_tool_schema_issue_codes(error),
            ) from error
        repository = self.repository
        sha = repository.head_sha if args.side == "head" else repository.base_sha
        if sha is None:
            raise EvidenceError("evidence_base_unavailable")
        try:
            if isinstance(args, ReadFile):
                _validate_context_path(
                    args.path,
                    directory=False,
                    excluded_paths=repository.excluded_paths,
                )
                if args.end_line < args.start_line:
                    raise EvidenceError(
                        "agent_invalid_tool_arguments",
                        schema_issues=("invalid_range:end_line",),
                    )
                source = await repository.read(sha, args.path, before_fetch=self.on_progress)
                if source is None:
                    return {"status": "not_found", "path": args.path, "sha": sha}
                lines = source.splitlines()
                if args.start_line > max(1, len(lines)):
                    raise EvidenceError("evidence_invalid_range")
                selected = lines[args.start_line - 1 : args.end_line]
                text = "\n".join(f"{i}: {line}" for i, line in enumerate(selected, args.start_line))
                digest = hashlib.sha256(text.encode()).hexdigest()
                first, last = (args.start_line if lines else 0), min(args.end_line, len(lines))
                complete_file = args.start_line == 1 and args.end_line >= len(lines)
                identity = f"{sha}\0{args.path}\0{first}\0{last}\0{digest}"
                evidence_id = "source:" + hashlib.sha256(identity.encode()).hexdigest()[:24]
                key = (sha, args.path)
                existing = self.delivered_ranges.get(key, [])
                if not lines:
                    delta_chars = 0
                else:
                    new_line_nums = [
                        line_number
                        for line_number in range(first, last + 1)
                        if not any(start <= line_number <= end for start, end in existing)
                    ]
                    if not new_line_nums:
                        delta_chars = 0
                    else:
                        lengths = sum(
                            len(f"{line_number}: {lines[line_number - 1]}")
                            for line_number in new_line_nums
                        )
                        delta_chars = lengths + (
                            len(new_line_nums) if existing else len(new_line_nums) - 1
                        )
                limit = repository.max_context_chars
                if self.chars + delta_chars > limit:
                    raise EvidenceError(
                        "evidence_context_budget",
                        evidence_diagnostics={
                            "remaining_chars": limit - self.chars,
                            "requested_chars": delta_chars,
                            "file_total_lines": len(lines),
                        },
                    )
                self.consume(delta_chars)
                result = {
                    "status": "ok",
                    "evidence_id": evidence_id,
                    "path": args.path,
                    "sha": sha,
                    "start_line": first,
                    "end_line": last,
                    "total_lines": len(lines),
                    "content_hash": digest,
                    "truncated": not complete_file,
                    "complete_file": complete_file,
                    "content": text,
                }
                self.records[evidence_id] = result
                # 仅在源码成功交付后登记已读；缓存命中的缩窗重读同样需要登记。
                self.read_paths.add(key)
                repository.read_paths.add(key)
                self.delivered_ranges[key] = merge_line_ranges([*existing, (first, last)])
                if key in complete_source_paths(self.records):
                    self.complete_read_paths.add(key)
                return result
            is_directory = isinstance(args, ListFiles)
            directory_args = cast(ListFiles, args)
            search_args = cast(SearchCode, args)
            if is_directory:
                # 路径校验必须先于哈希和分页，避免孤立代理码位在 encode 时
                # 抛出未捕获异常，也避免非法路径进入分页/定位逻辑。
                _validate_context_path(
                    directory_args.path,
                    directory=True,
                    excluded_paths=repository.excluded_paths,
                )
            location = directory_args.path if is_directory else search_args.query
            recursion = directory_args.recursive if is_directory else False
            locator = hashlib.sha256(f"{name}\0{sha}\0{location}\0{recursion}".encode()).hexdigest()
            page_key = (locator, args.page)
            if (
                args.page != 1
                and page_key not in self.pending_pages
                and page_key not in self.seen_pages
            ):
                raise EvidenceError("evidence_invalid_page")
            if is_directory:
                kwargs: dict[str, Any] = {"page": args.page}
                if directory_args.recursive:
                    kwargs["recursive"] = True
                page = await repository.gitlab.list_repository_files(
                    repository.project_id, directory_args.path, sha, **kwargs
                )
            else:
                page = await repository.gitlab.search_repository_code(
                    repository.project_id,
                    search_args.query,
                    sha,
                    page=args.page,
                )
            self.locator_calls += 1
            locator_id = "locator:" + locator[:24]
            previous = self.records.get(locator_id, {})
            if is_directory:
                # 只认当前会话从第 1 页起的连续枚举。恢复游标后直接读中间页
                # 不能消费欠页，否则终态会把未完成目录误判为完整。
                contiguous = self._directory_contiguous_page.get(locator, 0)
                if args.page == 1:
                    contiguous = max(contiguous, 1)
                elif contiguous == args.page - 1:
                    contiguous = args.page
                self._directory_contiguous_page[locator] = contiguous
                continuous = contiguous >= args.page
                previously_complete = previous.get("complete") is True
                consume = continuous or previously_complete
            else:
                continuous = False
                previously_complete = False
                consume = True
            if consume:
                self.seen_pages.add(page_key)
            paths = set(previous.get("paths", []))
            for item in page.items:
                path = cast(str, item["path"])
                if item.get("type") == "tree" or path in repository.excluded_paths:
                    continue
                self.locator_paths.add((sha, path))
                repository.locator_paths.add((sha, path))
                if is_directory:
                    self.directory_locator_paths.add((sha, path))
                    if _is_test_path(path):
                        self.directory_locator_test_paths.add((sha, path))
                else:
                    self.search_locator_paths.add((sha, path))
                if _is_test_path(path):
                    self.locator_test_paths.add((sha, path))
                    repository.locator_test_paths.add((sha, path))
                paths.add(path)
            if consume and page_key in self.pending_pages:
                self.pending_pages.remove(page_key)
                repository.resolve_pending(page_key)
                self.directory_pending_pages.pop(page_key, None)
            next_page = page.next_page
            if (
                next_page is not None
                and (consume or not is_directory)
                and (locator, next_page) not in self.seen_pages
                and (locator, next_page) not in self.pending_pages
            ):
                self.pending_pages.add((locator, next_page))
                repository.note_pending((locator, next_page))
                if is_directory:
                    self.directory_pending_pages[(locator, next_page)] = (
                        sha,
                        directory_args.path,
                        directory_args.recursive,
                    )
            if is_directory:
                complete = next_page is None and (continuous or previously_complete)
                self.records[locator_id] = {
                    "status": "locator",
                    "evidence_id": locator_id,
                    "kind": "directory",
                    "sha": sha,
                    "path": directory_args.path,
                    "recursive": directory_args.recursive,
                    "paths": sorted(paths),
                    "complete": complete,
                    "truncated": not complete,
                }
            return {
                "status": "locator_only",
                **({"locator_id": locator_id} if is_directory else {}),
                "sha": sha,
                "items": [
                    item for item in page.items if item["path"] not in repository.excluded_paths
                ],
                "next_page": next_page,
                "truncated": (not complete) if is_directory else next_page is not None,
            }
        except GitLabCoverageError as error:
            raise EvidenceError("evidence_unavailable") from error

    def has_unread_search(self) -> bool:
        for sha in {key[0] for key in self.search_locator_paths}:
            search_paths = {key for key in self.search_locator_paths if key[0] == sha}
            if not search_paths & self.read_paths:
                return True
        return False

    def has_incomplete_directories(self) -> bool:
        """存在未完成目录续页或未签发完整的目录记录时，禁止成功交卷。"""

        if self.directory_pending_pages:
            return True
        return any(
            record.get("kind") == "directory" and record.get("complete") is not True
            for record in self.records.values()
        )

    def blocking_pending_directory_pages(self) -> list[dict]:
        """未完成目录续页；不含查询词，按 side/path/recursive/page 稳定排序。"""

        pages: dict[tuple[str, str, bool, int], dict] = {}
        covered: set[str] = set()
        for (locator, page), (sha, path, recursive) in self.directory_pending_pages.items():
            covered.add(locator)
            contiguous = self._directory_contiguous_page.get(locator, 0)
            target = page if contiguous >= page - 1 else contiguous + 1
            side = "head" if sha == self.repository.head_sha else "base"
            pages[(side, path, recursive, target)] = {
                "side": side,
                "path": path,
                "recursive": recursive,
                "page": target,
            }
        # 保留记录但无未消费续页时 (如重试会话直接命中已见页)，仍引导
        # 模型从当前会话连续页码的下一页补齐。
        for record in self.records.values():
            if record.get("kind") != "directory" or record.get("complete") is True:
                continue
            locator = hashlib.sha256(
                f"list_files\0{record['sha']}\0{record['path']}\0{record['recursive']}".encode()
            ).hexdigest()
            if locator in covered:
                continue
            sha = record["sha"]
            side = "head" if sha == self.repository.head_sha else "base"
            target = self._directory_contiguous_page.get(locator, 0) + 1
            pages[(side, record["path"], record["recursive"], target)] = {
                "side": side,
                "path": record["path"],
                "recursive": record["recursive"],
                "page": target,
            }
        return [pages[key] for key in sorted(pages)]

    def blocking_unread_groups(self, *, include_search: bool = True) -> list[dict]:
        """硬门禁未读组：目录按实现/测试分组，搜索按 SHA 合并为单组。"""

        directory_groups = _unread_groups(
            locator_paths=self.directory_locator_paths,
            locator_test_paths=self.directory_locator_test_paths,
            read_paths=self.read_paths,
            head_sha=self.repository.head_sha,
        )
        read_shas = {sha for sha, _ in self.read_paths}
        groups = [
            group
            for group in directory_groups
            if (self.repository.head_sha if group["side"] == "head" else self.repository.base_sha)
            not in read_shas
        ]
        if include_search:
            for sha in sorted({key[0] for key in self.search_locator_paths}):
                search_paths = {key for key in self.search_locator_paths if key[0] == sha}
                if search_paths & self.read_paths:
                    continue
                groups.append(
                    {
                        "side": "head" if sha == self.repository.head_sha else "base",
                        "kind": "search",
                        "paths": sorted(path for _, path in search_paths),
                    }
                )
        return groups

    def blocking_reasons(self, *, include_search: bool = True) -> list[str]:
        return _incomplete_reasons(
            self.blocking_unread_groups(include_search=include_search),
            pending_pages=self.has_incomplete_directories(),
        )

    def completion_checkpoint(self) -> dict:
        return {
            "locator_calls": self.locator_calls,
            "locator_paths": [list(key) for key in sorted(self.locator_paths)],
            "locator_test_paths": [list(key) for key in sorted(self.locator_test_paths)],
            "pending_pages": [list(key) for key in sorted(self.pending_pages)],
            "seen_pages": [list(key) for key in sorted(self.seen_pages)],
            "complete_read_paths": [list(key) for key in sorted(self.complete_read_paths)],
            "search_locator_paths": [list(key) for key in sorted(self.search_locator_paths)],
            "directory_locator_paths": [list(key) for key in sorted(self.directory_locator_paths)],
            "directory_pending_pages": [
                [locator, page, sha, path, recursive]
                for (locator, page), (sha, path, recursive) in sorted(
                    self.directory_pending_pages.items()
                )
            ],
        }

    def restore_completion(self, value: object, *, mirror: bool = True) -> None:
        if not isinstance(value, dict) or set(value) != {
            "locator_calls",
            "locator_paths",
            "locator_test_paths",
            "pending_pages",
            "seen_pages",
            "complete_read_paths",
            "search_locator_paths",
            "directory_locator_paths",
            "directory_pending_pages",
        }:
            raise EvidenceError("invalid_agent_checkpoint")
        count = value["locator_calls"]
        max_calls = (MAX_STAGE_TURNS + MAX_SEMANTIC_STAGE_TURNS) * MAX_TOOLS_PER_TURN
        if type(count) is not int or not 0 <= count <= max_calls:
            raise EvidenceError("invalid_agent_checkpoint")
        sets = {}
        for name in (
            "locator_paths",
            "locator_test_paths",
            "pending_pages",
            "seen_pages",
            "complete_read_paths",
            "search_locator_paths",
            "directory_locator_paths",
        ):
            entries = value[name]
            maximum = MAX_COMPLETE_READS if name == "complete_read_paths" else count * 100
            if not isinstance(entries, list) or len(entries) > maximum:
                raise EvidenceError("invalid_agent_checkpoint")
            validated = set()
            for key in entries:
                if not isinstance(key, list) or len(key) != 2 or not isinstance(key[0], str):
                    raise EvidenceError("invalid_agent_checkpoint")
                if name.endswith("paths"):
                    if (
                        key[0] not in {self.repository.head_sha, self.repository.base_sha}
                        or not is_context_path_allowed(key[1])
                        or key[1] in self.repository.excluded_paths
                    ):
                        raise EvidenceError("invalid_agent_checkpoint")
                elif (
                    len(key[0]) != 64
                    or any(c not in "0123456789abcdef" for c in key[0])
                    or type(key[1]) is not int
                    or not 1 <= key[1] <= 10000
                ):
                    raise EvidenceError("invalid_agent_checkpoint")
                validated.add(tuple(key))
            if len(validated) != len(entries):
                raise EvidenceError("invalid_agent_checkpoint")
            sets[name] = validated
        if (
            sets["locator_test_paths"]
            != {key for key in sets["locator_paths"] if _is_test_path(key[1])}
            or sets["locator_paths"]
            != sets["search_locator_paths"] | sets["directory_locator_paths"]
            or sets["pending_pages"] & sets["seen_pages"]
        ):
            raise EvidenceError("invalid_agent_checkpoint")
        directory_pending: dict[tuple[str, int], tuple[str, str, bool]] = {}
        raw_directory_pending = value["directory_pending_pages"]
        if not isinstance(raw_directory_pending, list) or len(raw_directory_pending) > count * 100:
            raise EvidenceError("invalid_agent_checkpoint")
        for entry in raw_directory_pending:
            if not isinstance(entry, list) or len(entry) != 5:
                raise EvidenceError("invalid_agent_checkpoint")
            locator, page, sha, path, recursive = entry
            if (
                not isinstance(locator, str)
                or len(locator) != 64
                or any(c not in "0123456789abcdef" for c in locator)
                or type(page) is not int
                or not 1 <= page <= 10000
                or not isinstance(sha, str)
                or sha not in {self.repository.head_sha, self.repository.base_sha}
                or not isinstance(path, str)
                or not is_context_path_allowed(path, directory=True)
                or type(recursive) is not bool
                or hashlib.sha256(f"list_files\0{sha}\0{path}\0{recursive}".encode()).hexdigest()
                != locator
            ):
                raise EvidenceError("invalid_agent_checkpoint")
            key = (locator, page)
            if key in directory_pending:
                raise EvidenceError("invalid_agent_checkpoint")
            directory_pending[key] = (sha, path, recursive)
        if not set(directory_pending) <= sets["pending_pages"]:
            raise EvidenceError("invalid_agent_checkpoint")
        self.locator_calls = count
        self.locator_paths = sets["locator_paths"]
        self.locator_test_paths = sets["locator_test_paths"]
        self.pending_pages = sets["pending_pages"]
        self.seen_pages = sets["seen_pages"]
        self.complete_read_paths = sets["complete_read_paths"]
        self.search_locator_paths = sets["search_locator_paths"]
        self.directory_locator_paths = sets["directory_locator_paths"]
        self.directory_locator_test_paths = {
            key for key in sets["directory_locator_paths"] if _is_test_path(key[1])
        }
        self.directory_pending_pages = directory_pending
        if mirror:
            # 恢复的批次同样属于本次报告范围；校验用的临时批次不登记。
            self.repository.locator_paths.update(self.locator_paths)
            self.repository.locator_test_paths.update(self.locator_test_paths)
            for key in self.pending_pages:
                self.repository.note_pending(key)


def merge_line_ranges(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            first, previous_end = merged[-1]
            merged[-1] = (first, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def _source_record_groups(
    records: Mapping[str, Mapping[str, object]],
    *,
    evidence_ids: Iterable[str] | None = None,
) -> tuple[dict[tuple[str, str], list[Mapping[str, object]]], bool]:
    allowed = None if evidence_ids is None else set(evidence_ids)
    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = {}
    for identity, record in records.items():
        if allowed is not None and identity not in allowed:
            continue
        if not identity.startswith("source:") or not isinstance(record, Mapping):
            continue
        if record.get("status") != "ok":
            continue
        sha = record.get("sha")
        path = record.get("path")
        if not isinstance(sha, str) or not sha or not isinstance(path, str) or not path:
            continue
        grouped.setdefault((sha, path), []).append(record)
    consistent = all(
        len({record.get("total_lines") for record in group}) == 1 for group in grouped.values()
    )
    return grouped, consistent


def source_total_lines_consistent(
    records: Mapping[str, Mapping[str, object]],
    *,
    evidence_ids: Iterable[str] | None = None,
) -> bool:
    _, consistent = _source_record_groups(records, evidence_ids=evidence_ids)
    return consistent


def complete_source_paths(
    records: Mapping[str, Mapping[str, object]],
    *,
    evidence_ids: Iterable[str] | None = None,
) -> set[tuple[str, str]]:
    grouped, _ = _source_record_groups(records, evidence_ids=evidence_ids)
    complete: set[tuple[str, str]] = set()
    for key, group in grouped.items():
        totals = {record.get("total_lines") for record in group}
        if len(totals) != 1:
            continue
        total = next(iter(totals))
        if type(total) is not int or total < 0:
            continue
        if total == 0:
            if any(
                record.get("start_line") == 0
                and record.get("end_line") == 0
                and record.get("complete_file") is True
                for record in group
            ):
                complete.add(key)
            continue
        ranges: list[tuple[int, int]] = []
        valid = True
        for record in group:
            start = record.get("start_line")
            end = record.get("end_line")
            if (
                type(start) is not int
                or type(end) is not int
                or start < 1
                or end > total
                or end < start
            ):
                valid = False
                break
            ranges.append((start, end))
        if valid and merge_line_ranges(ranges) == [(1, total)]:
            complete.add(key)
    return complete


def _unread_groups(
    *,
    locator_paths: set[tuple[str, str]],
    locator_test_paths: set[tuple[str, str]],
    read_paths: set[tuple[str, str]],
    head_sha: str,
) -> list[dict]:
    """已定位但对应读取范围内未读到源码的实现/测试分组。"""

    groups = []
    for sha in sorted({key[0] for key in locator_paths}):
        sources = {key for key in locator_paths - locator_test_paths if key[0] == sha}
        tests = {key for key in locator_test_paths if key[0] == sha}
        for kind, paths in (("implementation", sources), ("tests", tests)):
            if paths and not paths & read_paths:
                groups.append(
                    {
                        "side": "head" if sha == head_sha else "base",
                        "kind": kind,
                        "paths": sorted(path for _, path in paths),
                    }
                )
    return groups


def _incomplete_reasons(groups: list[dict], *, pending_pages: bool) -> list[str]:
    reasons = [group["kind"] + "_unread" for group in groups]
    if pending_pages:
        reasons.append("locator_pages_incomplete")
    return sorted(set(reasons))


def _is_test_path(path: str) -> bool:
    lowered = path.lower()
    name = lowered.rsplit("/", 1)[-1]
    return (
        any(
            part in {"test", "tests", "__tests__", "spec", "specs"}
            for part in lowered.split("/")[:-1]
        )
        or name.startswith("test_")
        or ".test." in name
        or ".spec." in name
    )
