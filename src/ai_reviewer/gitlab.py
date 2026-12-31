import asyncio
import base64
import binascii
import hashlib
import html
import json
import logging
import re
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, Literal, cast
from urllib.parse import quote, urlparse

import httpx

from ai_reviewer.diffing import (
    DiffFile,
    is_context_path_allowed,
    is_repository_path,
    is_sensitive_path,
)

_PRIVATE_REQUEST = ContextVar("reviewer_private_gitlab_request", default=False)


class _PrivateTransportFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # httpx 的 INFO URL 含搜索词，httpcore DEBUG 可能含响应头；仅抑制本任务上下文。
        return not _PRIVATE_REQUEST.get()


_PRIVATE_TRANSPORT_FILTER = _PrivateTransportFilter()

_SUMMARY_MARKER = "<!-- gitlab-ai-reviewer:v1 -->"
_HISTORY_MARKER = re.compile(r"<!-- gitlab-ai-review-history:v1 id=([a-f0-9]{64}) -->")
_HISTORY_LOG_MARKER = "<!-- gitlab-ai-review-history-log:v1 -->"
_HISTORY_LOG_TRUNCATED_MARKER = "<!-- gitlab-ai-review-history-log:truncated -->"
_HISTORY_ENTRY_START = re.compile(r"(?m)^<!-- gitlab-ai-review-history:v1 id=[a-f0-9]{64} -->$")
_HISTORY_LOG_TRUNCATED_START = re.compile(r"(?m)^<!-- gitlab-ai-review-history-log:truncated -->$")
_MAX_HISTORY_LOG_ENTRIES = 50
_MAX_HISTORY_LOG_CHARS = 500_000
_HISTORY_LOG_TRUNCATED_FOOTER = (
    f"{_HISTORY_LOG_TRUNCATED_MARKER}\n> 仅保留最近历史记录，更早记录已省略。"
)
_REPORT_META = re.compile(
    r"<!-- gitlab-ai-review-meta:v2 mode=(diff|hybrid|agent) models=([A-Za-z0-9._,-]*) "
    r"task=([a-f0-9]{64}) time=([0-9TZ:+.-]+) -->"
)
_SHA_MARKER = re.compile(r"<!-- gitlab-ai-review sha:([0-9a-f]{40}) -->")
_CONTEXT_MARKER = re.compile(r"<!-- gitlab-ai-review-context:v1 identity=([0-9a-f]{64}) -->")
_STATUS_MARKER = re.compile(
    r"<!-- gitlab-ai-review-result:v1 status=(pending|passed|conditional|failed|error)(?:\s|-->)"
)
ReviewGateStatus = Literal["pending", "passed", "conditional", "failed", "error"]


def _needs_raw_diff(item: dict[str, object]) -> bool:
    return (
        item.get("collapsed") is True
        and item.get("too_large") is not True
        and item.get("generated_file") is not True
        and item.get("diff") == ""
    )


class GitLabCoverageError(RuntimeError):
    pass


class GitLabResponseTooLargeError(GitLabCoverageError):
    pass


@dataclass(frozen=True, slots=True, repr=False)
class RepositoryFile:
    path: str
    sha: str
    text: str


@dataclass(frozen=True, slots=True)
class RepositoryPage:
    items: tuple[dict[str, object], ...]
    next_page: int | None


def _repository_scope(project_id: int, ref: str, path: str = "") -> None:
    if (
        type(project_id) is not int
        or project_id <= 0
        or not isinstance(ref, str)
        or re.fullmatch(r"[0-9a-f]{40}", ref) is None
        or not is_context_path_allowed(path, directory=True)
    ):
        raise GitLabCoverageError("invalid repository evidence scope")


def _repository_page(response: httpx.Response, page: int) -> tuple[list, int | None]:
    try:
        payload = response.json()
    except (ValueError, RecursionError) as error:
        raise GitLabCoverageError("invalid repository page") from error
    if not isinstance(payload, list) or len(payload) > 100:
        raise GitLabCoverageError("invalid repository page")
    cursor = response.headers.get("X-Next-Page")
    if cursor is None:
        next_page = page + 1 if len(payload) == 100 else None
    elif cursor == "":
        next_page = None
    elif re.fullmatch(r"[0-9]{1,8}", cursor) and int(cursor) == page + 1:
        next_page = int(cursor)
    else:
        raise GitLabCoverageError("invalid repository pagination")
    return payload, next_page


def _listed_page(
    response: httpx.Response,
    page: int,
    *,
    label: str,
) -> tuple[list, int | None]:
    """Parse one bounded list page and validate its next-page cursor.

    A full page without ``X-Next-Page`` advances instead of stopping so an
    intermediary that strips the header cannot silently truncate the listing.
    """

    payload = response.json()
    if not isinstance(payload, list) or len(payload) > 100:
        raise ValueError(f"GitLab returned invalid {label} pagination")
    cursor = response.headers.get("X-Next-Page")
    if cursor is None:
        next_page = page + 1 if len(payload) == 100 else None
    elif cursor == "":
        next_page = None
    elif re.fullmatch(r"[0-9]{1,8}", cursor) and int(cursor) == page + 1:
        next_page = int(cursor)
    else:
        raise ValueError(f"GitLab returned invalid {label} pagination")
    return payload, next_page


_HISTORY_ALLOWED_LINES = {
    "<details>",
    "</details>",
    "<summary>审查明细</summary>",
    "<summary>查看未审文件列表</summary>",
}
_HISTORY_COVERAGE_SUMMARY = re.compile(
    r"<summary>审查明细（[0-9]{1,6}/[0-9]{1,6} 文件）</summary>"  # noqa: RUF001
)


def _history_allowed_line(line: str) -> bool:
    stripped = line.strip()
    return stripped in _HISTORY_ALLOWED_LINES or (
        _HISTORY_COVERAGE_SUMMARY.fullmatch(stripped) is not None
    )


def _beijing_timestamp(value: datetime) -> str:
    return value.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M (+08:00)")


def _history_safe_markdown(body: str) -> str:
    """Preserve safe report formatting while neutralizing commands and raw HTML."""
    safe_lines = []
    for line in body.splitlines():
        if line.lstrip().startswith("<!--"):
            continue
        if _history_allowed_line(line):
            # Only the reviewer's own fixed disclosure tags pass through; every
            # other raw HTML tag is still escaped below.
            safe_lines.append(line)
            continue
        safe = re.sub(
            r"</?[A-Za-z][^<>]*>",
            lambda match: html.escape(match.group(0), quote=False),
            line,
        )
        safe = re.sub(
            r"&(?!#(?:[0-9]+|[xX][0-9a-fA-F]+);|[A-Za-z][A-Za-z0-9]+;)",
            "&amp;",
            safe,
        )
        safe = safe.replace("@", "&#64;")
        safe = re.sub(r"^(\s*)/(?=[A-Za-z])", r"\1&#47;", safe)
        safe_lines.append(safe)
    return "\n".join(safe_lines).strip()


def _parse_history_log_entries(body: str) -> tuple[list[str], bool]:
    trunc_match = _HISTORY_LOG_TRUNCATED_START.search(body)
    previously_truncated = trunc_match is not None
    if trunc_match is not None:
        body = body[: trunc_match.start()]
    starts = list(_HISTORY_ENTRY_START.finditer(body))
    entries = []
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(body)
        entries.append(body[match.start() : end].strip())
    return entries, previously_truncated


def _build_history_log_body(
    new_entry: str,
    existing_entries: Sequence[str],
    *,
    previously_truncated: bool = False,
) -> str:
    kept = [new_entry]
    truncated = previously_truncated
    footer_cost = len("\n\n") + len(_HISTORY_LOG_TRUNCATED_FOOTER)
    for index, entry in enumerate(existing_entries):
        if len(kept) >= _MAX_HISTORY_LOG_ENTRIES:
            truncated = True
            break
        candidate = "\n\n".join([_HISTORY_LOG_MARKER, *kept, entry])
        reserve_footer = truncated or index + 1 < len(existing_entries)
        if len(candidate) + (footer_cost if reserve_footer else 0) > _MAX_HISTORY_LOG_CHARS:
            truncated = True
            break
        kept.append(entry)
    parts = [_HISTORY_LOG_MARKER, *kept]
    if truncated:
        parts.append(_HISTORY_LOG_TRUNCATED_FOOTER)
    result = "\n\n".join(parts)
    if len(result) > _MAX_HISTORY_LOG_CHARS:
        raise GitLabCoverageError("review history log exceeds size limit")
    return result


@dataclass(frozen=True, slots=True)
class _Discussion:
    discussion_id: str
    note_id: int
    body: str
    resolved: bool
    resolved_by_id: int | None


@dataclass(frozen=True, slots=True)
class _HistoryScan:
    found_markers: set[str]
    log_note_id: int | None
    log_note_body: str


@dataclass(frozen=True, slots=True)
class MergeRequestSnapshot:
    sha: str
    state: str
    draft: bool
    target_branch: str
    base_sha: str | None = None
    source_branch: str | None = None
    web_url: str | None = None
    title: str = field(default="", repr=False)
    description: str = field(default="", repr=False)

    @property
    def review_context_identity(self) -> str:
        values = [
            self.sha,
            self.base_sha,
            self.source_branch,
            self.target_branch,
            self.title,
            self.description,
        ]
        return hashlib.sha256(
            json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class OpenMergeRequest:
    iid: int
    sha: str
    draft: bool
    target_branch: str


class GitLabClient:
    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        reviewer_user_id: int,
        http_client: httpx.AsyncClient,
        max_diff_pages: int = 20,
        max_merge_request_pages: int = 20,
        max_note_pages: int = 20,
        max_response_bytes: int = 4_000_000,
        max_diff_bytes: int = 20_000_000,
        allowed_target_branches: frozenset[str] | None = None,
    ) -> None:
        parsed = urlparse(base_url)
        try:
            hostname = parsed.hostname
            _port = parsed.port
        except ValueError as error:
            raise ValueError("GitLab base URL must use HTTPS") from error
        if (
            parsed.scheme != "https"
            or not hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("GitLab base URL must use HTTPS")
        self._api_url = base_url.rstrip("/") + "/api/v4"
        self._token = token
        self._reviewer_user_id = reviewer_user_id
        self._http = http_client
        self._max_diff_pages = max_diff_pages
        self._max_merge_request_pages = max_merge_request_pages
        self._max_note_pages = max_note_pages
        if max_response_bytes <= 0:
            raise ValueError("GitLab response byte limit must be positive")
        self._max_response_bytes = max_response_bytes
        if max_diff_bytes <= 0:
            raise ValueError("GitLab diff byte limit must be positive")
        self._max_diff_bytes = max_diff_bytes
        self._allowed_target_branches = (
            None if allowed_target_branches is None else frozenset(allowed_target_branches)
        )
        if self._allowed_target_branches is not None and not self._allowed_target_branches:
            raise ValueError("GitLab target branch allowlist must not be empty")
        self._note_locks: dict[tuple[int, int], asyncio.Lock] = {}
        self._note_lock_waiters: dict[tuple[int, int], int] = {}
        for name in (
            "httpx",
            "httpcore.connection",
            "httpcore.connection_pool",
            "httpcore.http11",
            "httpcore.http2",
            "httpcore.proxy",
            "httpcore.socks",
            "httpcore.http_proxy",
            "httpcore.socks_proxy",
        ):
            logging.getLogger(name).addFilter(_PRIVATE_TRANSPORT_FILTER)

    @asynccontextmanager
    async def _acquire_note_lock(self, project_id: int, mr_iid: int) -> AsyncIterator[None]:
        key = (project_id, mr_iid)
        lock = self._note_locks.setdefault(key, asyncio.Lock())
        self._note_lock_waiters[key] = self._note_lock_waiters.get(key, 0) + 1
        try:
            async with lock:
                yield
        finally:
            remaining = self._note_lock_waiters.get(key, 0) - 1
            if remaining > 0:
                self._note_lock_waiters[key] = remaining
            else:
                self._note_lock_waiters.pop(key, None)
                if not lock.locked() and self._note_locks.get(key) is lock:
                    self._note_locks.pop(key, None)

    async def get_merge_request(self, project_id: int, mr_iid: int) -> MergeRequestSnapshot:
        response = await self._request("GET", f"/projects/{project_id}/merge_requests/{mr_iid}")
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("GitLab returned invalid MR metadata")
        sha = payload.get("sha")
        state = payload.get("state")
        draft = payload.get("draft")
        target_branch = payload.get("target_branch")
        source_branch = payload.get("source_branch")
        web_url = payload.get("web_url")
        title = payload.get("title", "")
        description = payload.get("description", "")
        title = "" if title is None else title
        description = "" if description is None else description
        if not isinstance(title, str) or not isinstance(description, str):
            raise ValueError("GitLab returned invalid MR context")
        base_sha = None
        diff_refs = payload.get("diff_refs")
        if isinstance(diff_refs, dict):
            candidate_base_sha = diff_refs.get("base_sha")
            if (
                isinstance(candidate_base_sha, str)
                and re.fullmatch(r"[0-9a-f]{40}", candidate_base_sha) is not None
            ):
                base_sha = candidate_base_sha
        if not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{40}", sha) is None:
            raise ValueError("GitLab returned an invalid MR SHA")
        if not isinstance(state, str) or not isinstance(draft, bool):
            raise ValueError("GitLab returned invalid MR metadata")
        if not isinstance(target_branch, str) or not target_branch:
            raise ValueError("GitLab returned invalid MR metadata")
        if source_branch is not None and (not isinstance(source_branch, str) or not source_branch):
            raise ValueError("GitLab returned invalid MR metadata")
        if web_url is not None and (
            not isinstance(web_url, str) or not web_url.startswith("https://")
        ):
            raise ValueError("GitLab returned invalid MR metadata")
        return MergeRequestSnapshot(
            sha=sha,
            state=state,
            draft=draft,
            target_branch=target_branch,
            base_sha=base_sha,
            source_branch=source_branch,
            web_url=web_url,
            title=title,
            description=description,
        )

    async def list_open_merge_requests(self, project_id: int) -> list[OpenMergeRequest]:
        merge_requests: list[OpenMergeRequest] = []
        page = 1
        pages_fetched = 0
        while True:
            pages_fetched += 1
            if pages_fetched > self._max_merge_request_pages:
                raise GitLabCoverageError("merge request page limit exceeded")
            response = await self._request(
                "GET",
                f"/projects/{project_id}/merge_requests",
                params={
                    "state": "opened",
                    "scope": "all",
                    "page": str(page),
                    "per_page": "100",
                    "order_by": "created_at",
                    "sort": "asc",
                },
            )
            payload, next_page = _listed_page(response, page, label="open merge requests")
            for item in payload:
                if not isinstance(item, dict):
                    raise ValueError("GitLab returned invalid open merge requests")
                iid = item.get("iid")
                sha = item.get("sha")
                state = item.get("state")
                draft = item.get("draft")
                target_branch = item.get("target_branch")
                if (
                    not isinstance(iid, int)
                    or iid <= 0
                    or not isinstance(sha, str)
                    or re.fullmatch(r"[0-9a-f]{40}", sha) is None
                    or state != "opened"
                    or not isinstance(draft, bool)
                    or not isinstance(target_branch, str)
                    or not target_branch
                ):
                    raise ValueError("GitLab returned invalid open merge requests")
                merge_requests.append(
                    OpenMergeRequest(
                        iid=iid,
                        sha=sha,
                        draft=draft,
                        target_branch=target_branch,
                    )
                )
            if next_page is None:
                break
            page = next_page
        return merge_requests

    async def review_gate_needs_reconciliation(
        self,
        project_id: int,
        mr_iid: int,
        head_sha: str,
    ) -> bool:
        discussion = await self._find_review_discussion(project_id, mr_iid)
        if discussion is None or self._body_sha(discussion.body) != head_sha:
            return True
        human_override = discussion.resolved and (
            discussion.resolved_by_id != self._reviewer_user_id
        )
        if human_override:
            return False
        if _CONTEXT_MARKER.search(discussion.body) is not None and not self._body_context_matches(
            discussion.body, await self.get_merge_request(project_id, mr_iid)
        ):
            return True
        status = self._body_status(discussion.body)
        if status == "pending":
            return True
        if status == "error":
            return discussion.resolved
        if status == "passed":
            # An unresolved passed note is ambiguous: it may be a bot
            # resolution that failed, or a human deliberately reopening the
            # gate. GitLab does not expose an actor for an unresolve, so do
            # not turn that ambiguity into an automatic re-resolve.
            return False
        if status in {"conditional", "failed"}:
            return discussion.resolved
        return True

    async def get_diffs(self, project_id: int, mr_iid: int) -> list[DiffFile]:
        items: list[dict[str, object]] = []
        page = 1
        pages_fetched = 0
        diff_bytes = 0
        while True:
            pages_fetched += 1
            if pages_fetched > self._max_diff_pages:
                raise GitLabCoverageError("diff page limit exceeded")
            response = await self._request(
                "GET",
                f"/projects/{project_id}/merge_requests/{mr_iid}/diffs",
                params={"page": str(page), "per_page": "100"},
            )
            diff_bytes += len(response.content)
            if diff_bytes > self._max_diff_bytes:
                raise GitLabCoverageError("diff byte limit exceeded")
            payload, next_page = _listed_page(response, page, label="MR diffs")
            for item in payload:
                if not isinstance(item, dict):
                    raise ValueError("GitLab returned invalid MR diffs")
                path = item.get("new_path")
                diff = item.get("diff")
                if not isinstance(path, str) or not isinstance(diff, str):
                    raise ValueError("GitLab returned invalid MR diffs")
                items.append(item)
            if next_page is None:
                break
            page = next_page

        if any(_needs_raw_diff(item) for item in items):
            items = await self._recover_collapsed_diffs(
                project_id,
                mr_iid,
                items,
                consumed_bytes=diff_bytes,
            )

        return [
            DiffFile(
                path=cast(str, item["new_path"]),
                diff=cast(str, item["diff"]),
                generated=item.get("generated_file") is True,
                too_large=item.get("too_large") is True,
                old_path=(
                    cast(str, item["old_path"])
                    if isinstance(item.get("old_path"), str)
                    else cast(str, item["new_path"])
                ),
                new_file=item.get("new_file") is True,
                deleted_file=item.get("deleted_file") is True,
                renamed_file=item.get("renamed_file") is True,
                a_mode=cast(str, item["a_mode"]) if isinstance(item.get("a_mode"), str) else None,
                b_mode=cast(str, item["b_mode"]) if isinstance(item.get("b_mode"), str) else None,
            )
            for item in items
        ]

    async def get_file_size(self, project_id: int, path: str, ref: str) -> int | None:
        if is_sensitive_path(path):
            return None
        encoded_path = quote(path, safe="")
        try:
            response = await self._request(
                "HEAD",
                f"/projects/{project_id}/repository/files/{encoded_path}",
                params={"ref": ref},
            )
        except (httpx.HTTPError, GitLabCoverageError):
            return None

        raw_size = response.headers.get("X-Gitlab-Size")
        if raw_size is None or re.fullmatch(r"[0-9]+", raw_size.strip()) is None:
            return None
        try:
            return int(raw_size)
        except ValueError:
            return None

    async def get_repository_file(
        self, project_id: int, path: str, ref: str
    ) -> RepositoryFile | None:
        _repository_scope(project_id, ref, path)
        if not path:
            raise GitLabCoverageError("invalid repository file path")
        try:
            response = await self._request(
                "GET",
                f"/projects/{project_id}/repository/files/{quote(path, safe='')}",
                params={"ref": ref},
                byte_limit=1_500_000,
            )
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                return None
            raise
        try:
            payload = response.json()
            if (
                not isinstance(payload, dict)
                or payload.get("file_path") != path
                or payload.get("ref") != ref
                or payload.get("commit_id") != ref
                or payload.get("encoding") != "base64"
                or type(payload.get("size")) is not int
                or not 0 <= payload["size"] <= 1024 * 1024
                or not isinstance(payload.get("content"), str)
            ):
                raise ValueError("invalid file metadata")
            content = base64.b64decode(payload["content"], validate=True)
            if (
                len(content) != payload["size"]
                or hashlib.sha256(content).hexdigest() != payload.get("content_sha256")
                or b"\x00" in content
            ):
                raise ValueError("invalid file contents")
            text = content.decode("utf-8")
        except (ValueError, TypeError, binascii.Error, RecursionError) as error:
            raise GitLabCoverageError("invalid repository evidence file") from error
        return RepositoryFile(path, ref, text)

    async def list_repository_files(
        self,
        project_id: int,
        path: str,
        ref: str,
        *,
        page: int = 1,
        recursive: bool = False,
    ) -> RepositoryPage:
        _repository_scope(project_id, ref, path)
        if type(page) is not int or not 1 <= page <= 10_000:
            raise GitLabCoverageError("invalid repository page")
        try:
            response = await self._request(
                "GET",
                f"/projects/{project_id}/repository/tree",
                params={
                    "ref": ref,
                    "path": path,
                    "page": page,
                    "per_page": 100,
                    "recursive": str(recursive).lower(),
                },
            )
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                return RepositoryPage((), None)
            raise
        payload, next_page = _repository_page(response, page)
        items = []
        for item in payload:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise GitLabCoverageError("invalid repository tree")
            name = item["path"]
            if not is_repository_path(name) or (path and not name.startswith(path + "/")):
                raise GitLabCoverageError("repository tree scope mismatch")
            if not is_context_path_allowed(name):
                continue
            if (item.get("type"), item.get("mode")) not in {
                ("blob", "100644"),
                ("blob", "100755"),
                ("tree", "040000"),
            }:
                continue
            items.append({"path": name, "type": item["type"]})
        return RepositoryPage(tuple(items), next_page)

    async def search_repository_code(
        self,
        project_id: int,
        query: str,
        ref: str,
        *,
        page: int = 1,
    ) -> RepositoryPage:
        _repository_scope(project_id, ref)
        if (
            not isinstance(query, str)
            or not 1 <= len(query) <= 200
            or any(ord(char) < 32 for char in query)
            or type(page) is not int
            or not 1 <= page <= 10_000
        ):
            raise GitLabCoverageError("invalid repository search")
        response = await self._request(
            "GET",
            f"/projects/{project_id}/search",
            params={"ref": ref, "scope": "blobs", "search": query, "page": page, "per_page": 100},
        )
        payload, next_page = _repository_page(response, page)
        items = []
        for item in payload:
            if (
                not isinstance(item, dict)
                or item.get("ref") != ref
                or type(item.get("project_id")) is not int
                or item["project_id"] != project_id
                or not isinstance(item.get("path"), str)
                or not is_repository_path(item["path"])
                or type(item.get("startline")) is not int
                or item["startline"] < 1
            ):
                raise GitLabCoverageError("repository search scope mismatch")
            if is_context_path_allowed(item["path"]):
                # 搜索片段可能来自索引或含密钥，只返回定位，源码必须重新取证。
                items.append({"path": item["path"], "line": item["startline"]})
        return RepositoryPage(tuple(items), next_page)

    async def _recover_collapsed_diffs(
        self,
        project_id: int,
        mr_iid: int,
        items: list[dict[str, object]],
        *,
        consumed_bytes: int,
    ) -> list[dict[str, object]]:
        # GitLab v4 excludes collapsed patches from /diffs; request its structured raw fallback.
        response = await self._request(
            "GET",
            f"/projects/{project_id}/merge_requests/{mr_iid}/changes",
            params={"access_raw_diffs": "true"},
        )
        if consumed_bytes + len(response.content) > self._max_diff_bytes:
            raise GitLabCoverageError("diff byte limit exceeded")
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("overflow") is not False:
            raise GitLabCoverageError("raw diff coverage is incomplete")
        changes = payload.get("changes")
        if not isinstance(changes, list):
            raise ValueError("GitLab returned invalid raw MR diffs")

        raw_by_path: dict[str, dict[str, object]] = {}
        for change in changes:
            if not isinstance(change, dict):
                raise ValueError("GitLab returned invalid raw MR diffs")
            path = change.get("new_path")
            diff = change.get("diff")
            if not isinstance(path, str) or not isinstance(diff, str):
                raise ValueError("GitLab returned invalid raw MR diffs")
            raw_by_path[path] = change

        recovered: list[dict[str, object]] = []
        for item in items:
            if _needs_raw_diff(item):
                path = cast(str, item["new_path"])
                raw_item = raw_by_path.get(path)
                if raw_item is None or _needs_raw_diff(raw_item):
                    raise GitLabCoverageError("collapsed diff is missing from raw response")
                recovered.append(raw_item)
            else:
                recovered.append(item)
        return recovered

    async def announce_queued_review(
        self,
        project_id: int,
        mr_iid: int,
        head_sha: str,
        *,
        queue_guard: Callable[[], bool],
    ) -> bool:
        """与正式写回共用锁；排队通知不能覆盖当前 SHA 的审查或人工决定。"""
        marker = "<!-- gitlab-ai-review-result:v1 status=pending phase=queued -->"
        body = "\n\n".join(
            [
                _SUMMARY_MARKER,
                marker,
                "## AI Review · ⏳ 等待审查",
                "已进入审查队列，正在等待执行。",
                f"<!-- gitlab-ai-review sha:{head_sha} -->",
            ]
        )
        self._validate_review_body(body, head_sha, expected_status="pending")
        async with self._acquire_note_lock(project_id, mr_iid):
            current_snapshot = await self.get_merge_request(project_id, mr_iid)
            if not queue_guard() or not self._is_publishable_snapshot(current_snapshot, head_sha):
                return False
            discussion = await self._find_review_discussion(project_id, mr_iid)
            if discussion is not None and self._body_sha(discussion.body) == head_sha:
                # 包括旧版无 phase 的 pending、所有终态，以及已解决的排队提示。
                if marker not in discussion.body or discussion.resolved:
                    return False
                return queue_guard()

            if discussion is not None:
                await self._archive_current_report(
                    project_id,
                    mr_iid,
                    discussion,
                    current_snapshot=current_snapshot,
                    expected_current_sha=head_sha,
                    queue_guard=queue_guard,
                )

            async def unchanged(expected: _Discussion | None) -> bool:
                if not queue_guard() or not await self._target_is_current(
                    project_id, mr_iid, head_sha
                ):
                    return False
                return (
                    await self._find_review_discussion(project_id, mr_iid) == expected
                    and queue_guard()
                )

            if not await unchanged(discussion):
                return False
            if discussion is None:
                await self._create_review_discussion(project_id, mr_iid, body)
            else:
                if discussion.resolved:
                    await self._set_discussion_resolved(
                        project_id, mr_iid, discussion.discussion_id, resolved=False
                    )
                    fresh = await self._find_review_discussion(project_id, mr_iid)
                    if (
                        fresh is None
                        or fresh.body != discussion.body
                        or fresh.resolved
                        or fresh.discussion_id != discussion.discussion_id
                        or fresh.note_id != discussion.note_id
                    ):
                        return False
                    discussion = fresh
                    if not await unchanged(discussion):
                        return False
                await self._update_discussion_note(project_id, mr_iid, discussion, body)
            # 远端无 CAS：写后再核对，但不以删除或重写最终状态补偿竞态。
            if not queue_guard() or not await self._target_is_current(project_id, mr_iid, head_sha):
                return False
            fresh = await self._find_review_discussion(project_id, mr_iid)
            return fresh is not None and fresh.body == body and not fresh.resolved

    async def begin_review(
        self,
        project_id: int,
        mr_iid: int,
        head_sha: str,
        body: str,
        *,
        lease_guard: Callable[[], None] | None = None,
    ) -> bool:
        self._validate_review_body(body, head_sha)
        async with self._acquire_note_lock(project_id, mr_iid):
            # A stale webhook must not reopen or rewrite the Discussion for a
            # newer commit.  The coordinator also checks scope, but this
            # client-side fence protects every direct begin_review caller.
            current_snapshot = await self.get_merge_request(project_id, mr_iid)
            if not self._is_publishable_snapshot(current_snapshot, head_sha):
                return False
            discussion = await self._find_review_discussion(project_id, mr_iid)
            if discussion is None:
                if not await self._target_is_current(project_id, mr_iid, head_sha):
                    return False
                self._require_active_lease(lease_guard)
                await self._create_review_discussion(project_id, mr_iid, body)
                if not await self._begin_write_is_current(
                    project_id,
                    mr_iid,
                    head_sha,
                    lease_guard=lease_guard,
                ):
                    return False
                return True

            existing_sha = self._body_sha(discussion.body)
            existing_status = self._body_status(discussion.body)
            human_override = discussion.resolved and (
                discussion.resolved_by_id != self._reviewer_user_id
            )
            if existing_sha == head_sha and human_override:
                return False
            if existing_sha == head_sha and self._body_context_matches(
                discussion.body, current_snapshot
            ):
                if existing_status == "passed":
                    # An unresolved passed note may have been deliberately
                    # reopened by a human. GitLab does not expose who did
                    # the unresolve, so leave the decision untouched.
                    return False
                if existing_status in {"conditional", "failed"}:
                    if discussion.resolved:
                        if not await self._target_is_current(project_id, mr_iid, head_sha):
                            return False
                        self._require_active_lease(lease_guard)
                        await self._set_discussion_resolved(
                            project_id,
                            mr_iid,
                            discussion.discussion_id,
                            resolved=False,
                        )
                        if not await self._begin_write_is_current(
                            project_id,
                            mr_iid,
                            head_sha,
                            lease_guard=lease_guard,
                        ):
                            return False
                    return False
                if discussion.resolved:
                    if not await self._target_is_current(project_id, mr_iid, head_sha):
                        return False
                    self._require_active_lease(lease_guard)
                    await self._set_discussion_resolved(
                        project_id,
                        mr_iid,
                        discussion.discussion_id,
                        resolved=False,
                    )
                    if not await self._begin_write_is_current(
                        project_id,
                        mr_iid,
                        head_sha,
                        lease_guard=lease_guard,
                    ):
                        return False
                if discussion.body != body:
                    await self._archive_current_report(
                        project_id,
                        mr_iid,
                        discussion,
                        current_snapshot=current_snapshot,
                        expected_current_sha=head_sha,
                        lease_guard=lease_guard,
                    )
                    if not await self._target_is_current(project_id, mr_iid, head_sha):
                        return False
                    self._require_active_lease(lease_guard)
                    await self._update_discussion_note(project_id, mr_iid, discussion, body)
                    if not await self._begin_write_is_current(
                        project_id,
                        mr_iid,
                        head_sha,
                        lease_guard=lease_guard,
                    ):
                        return False
                return True

            self._require_active_lease(lease_guard)
            await self._archive_current_report(
                project_id,
                mr_iid,
                discussion,
                current_snapshot=current_snapshot,
                expected_current_sha=head_sha,
                lease_guard=lease_guard,
            )

            if discussion.resolved:
                if not await self._target_is_current(project_id, mr_iid, head_sha):
                    return False
                self._require_active_lease(lease_guard)
                await self._set_discussion_resolved(
                    project_id,
                    mr_iid,
                    discussion.discussion_id,
                    resolved=False,
                )
                if not await self._begin_write_is_current(
                    project_id,
                    mr_iid,
                    head_sha,
                    lease_guard=lease_guard,
                ):
                    return False
            if not await self._target_is_current(project_id, mr_iid, head_sha):
                return False
            self._require_active_lease(lease_guard)
            await self._update_discussion_note(project_id, mr_iid, discussion, body)
            if not await self._begin_write_is_current(
                project_id,
                mr_iid,
                head_sha,
                lease_guard=lease_guard,
            ):
                return False
            return True

    async def publish_review(
        self,
        project_id: int,
        mr_iid: int,
        head_sha: str,
        status: ReviewGateStatus,
        body: str,
        *,
        lease_guard: Callable[[], None] | None = None,
    ) -> bool:
        self._validate_review_body(body, head_sha, expected_status=status)
        async with self._acquire_note_lock(project_id, mr_iid):
            current_snapshot = await self.get_merge_request(project_id, mr_iid)
            if not self._is_publishable_snapshot(
                current_snapshot, head_sha
            ) or not self._body_context_matches(body, current_snapshot):
                return False
            discussion = await self._find_review_discussion(project_id, mr_iid)
            if discussion is None:
                raise RuntimeError("reviewer discussion is missing")
            if self._body_sha(discussion.body) != head_sha:
                return False
            if (
                status == "passed"
                and self._body_status(discussion.body) == "passed"
                and not discussion.resolved
            ):
                # Preserve an unresolved same-SHA passed note. There is no
                # reliable GitLab field identifying whether a human reopened
                # it, so a direct retry must not silently close it again.
                return False

            same_final_report = self._body_status(
                discussion.body
            ) == status and self._normalized_report(discussion.body) == self._normalized_report(
                body
            )
            if not same_final_report:
                await self._archive_current_report(
                    project_id,
                    mr_iid,
                    discussion,
                    current_snapshot=current_snapshot,
                    expected_current_sha=head_sha,
                    lease_guard=lease_guard,
                )

            # GitLab exposes no compare-and-swap for Discussion notes.  Take a
            # fresh note snapshot immediately before the body write so a
            # human edit/resolve observed after the first read is never
            # overwritten by the bot.
            fresh_discussion = await self._find_review_discussion(project_id, mr_iid)
            if (
                fresh_discussion is None
                or fresh_discussion.discussion_id != discussion.discussion_id
                or fresh_discussion.note_id != discussion.note_id
                or fresh_discussion.body != discussion.body
                or fresh_discussion.resolved != discussion.resolved
                or fresh_discussion.resolved_by_id != discussion.resolved_by_id
            ):
                return False
            discussion = fresh_discussion

            human_override = discussion.resolved and (
                discussion.resolved_by_id != self._reviewer_user_id
            )
            body_attempted = False
            resolution_target: bool | None = None
            compensating = False
            try:
                if _CONTEXT_MARKER.search(body) is not None:
                    current_snapshot = await self.get_merge_request(project_id, mr_iid)
                    if not self._is_publishable_snapshot(
                        current_snapshot, head_sha
                    ) or not self._body_context_matches(body, current_snapshot):
                        return False
                self._require_active_lease(lease_guard)
                body_attempted = True
                await self._update_discussion_note(project_id, mr_iid, discussion, body)
                self._require_active_lease(lease_guard)

                current_snapshot = await self.get_merge_request(project_id, mr_iid)
                if not self._is_publishable_snapshot(
                    current_snapshot, head_sha
                ) or not self._body_context_matches(body, current_snapshot):
                    compensating = True
                    await self._restore_discussion_after_publish_failure(
                        project_id,
                        mr_iid,
                        discussion,
                        attempted_body=body,
                        attempted_resolution=None,
                        lease_guard=lease_guard,
                    )
                    return False

                if status == "passed" and not discussion.resolved:
                    resolution_target, resolution_safe = await self._prepare_resolution_target(
                        project_id,
                        mr_iid,
                        discussion,
                        body,
                        status,
                    )
                    if not resolution_safe:
                        compensating = True
                        await self._restore_discussion_after_publish_failure(
                            project_id,
                            mr_iid,
                            discussion,
                            attempted_body=body,
                            attempted_resolution=None,
                            lease_guard=lease_guard,
                        )
                        return False
                elif status != "passed" and discussion.resolved and not human_override:
                    resolution_target, resolution_safe = await self._prepare_resolution_target(
                        project_id,
                        mr_iid,
                        discussion,
                        body,
                        status,
                    )
                    if not resolution_safe:
                        compensating = True
                        await self._restore_discussion_after_publish_failure(
                            project_id,
                            mr_iid,
                            discussion,
                            attempted_body=body,
                            attempted_resolution=None,
                            lease_guard=lease_guard,
                        )
                        return False
                if resolution_target is not None:
                    self._require_active_lease(lease_guard)
                    await self._set_discussion_resolved(
                        project_id,
                        mr_iid,
                        discussion.discussion_id,
                        resolved=resolution_target,
                    )
                if resolution_target is not None:
                    self._require_active_lease(lease_guard)
                    current_snapshot = await self.get_merge_request(project_id, mr_iid)
                    if not self._is_publishable_snapshot(
                        current_snapshot, head_sha
                    ) or not self._body_context_matches(body, current_snapshot):
                        compensating = True
                        await self._restore_discussion_after_publish_failure(
                            project_id,
                            mr_iid,
                            discussion,
                            attempted_body=body,
                            attempted_resolution=resolution_target,
                            lease_guard=lease_guard,
                        )
                        return False

                return True
            except BaseException as error:
                if body_attempted and not compensating:
                    try:
                        await self._restore_discussion_after_publish_failure(
                            project_id,
                            mr_iid,
                            discussion,
                            attempted_body=body,
                            attempted_resolution=resolution_target,
                            lease_guard=lease_guard,
                        )
                    except Exception as compensation_error:
                        # Preserve the original failure so the worker can apply
                        # its normal retry policy; retain compensation evidence
                        # on the exception for operators and tests.
                        error.add_note(
                            "review discussion compensation failed: "
                            f"{type(compensation_error).__name__}: {compensation_error}"
                        )
                raise

    @staticmethod
    def _body_context_matches(body: str, snapshot: MergeRequestSnapshot) -> bool:
        marker = _CONTEXT_MARKER.search(body)
        # 旧报告没有需求指纹，保持旧幂等策略；新报告才能检测同 SHA 的需求变化。
        return marker is None or marker.group(1) == snapshot.review_context_identity

    async def _prepare_resolution_target(
        self,
        project_id: int,
        mr_iid: int,
        original: _Discussion,
        attempted_body: str,
        status: ReviewGateStatus,
    ) -> tuple[bool | None, bool]:
        """Re-read the note before changing resolution state.

        The body and resolution are separate GitLab writes.  A human can edit
        or resolve the note between them, so the second write must be based on
        a fresh snapshot and must never undo a human decision.
        """
        current = await self._find_review_discussion(project_id, mr_iid)
        if (
            current is None
            or current.discussion_id != original.discussion_id
            or current.note_id != original.note_id
            or current.body != attempted_body
        ):
            # The note disappeared or changed after our body write.  Keep the
            # externally visible state untouched and let reconciliation retry.
            return None, False

        human_override = current.resolved and (current.resolved_by_id != self._reviewer_user_id)
        if status == "passed":
            return (True if not current.resolved else None), True
        return (False if current.resolved and not human_override else None), True

    async def _restore_discussion_after_publish_failure(
        self,
        project_id: int,
        mr_iid: int,
        discussion: _Discussion,
        *,
        attempted_body: str,
        attempted_resolution: bool | None,
        lease_guard: Callable[[], None] | None = None,
    ) -> None:
        current = await self._find_review_discussion(project_id, mr_iid)
        if current is None or current.discussion_id != discussion.discussion_id:
            return
        resolution_changed = (
            current.resolved != discussion.resolved
            or current.resolved_by_id != discussion.resolved_by_id
        )
        bot_resolution_state = (
            attempted_resolution is True
            and current.resolved is True
            and current.resolved_by_id == self._reviewer_user_id
        )
        if (
            current.note_id == discussion.note_id
            and current.body == attempted_body
            and current.body != discussion.body
            and (not resolution_changed or bot_resolution_state)
        ):
            self._require_active_lease(lease_guard)
            await self._update_discussion_note(project_id, mr_iid, current, discussion.body)

        if attempted_resolution is None:
            return
        current = await self._find_review_discussion(project_id, mr_iid)
        if current is None or current.discussion_id != discussion.discussion_id:
            return
        if current.resolved != attempted_resolution:
            return
        if attempted_resolution:
            # Only a resolution explicitly attributed to this reviewer can be
            # identified as our write.  A missing or different actor is
            # treated as a human decision and is left untouched.
            if current.resolved_by_id != self._reviewer_user_id:
                return
        elif discussion.resolved:
            # GitLab does not reliably expose who performed an unresolve.  Do
            # not re-resolve a note during compensation, because that could
            # overwrite a human unresolve; leaving the gate blocked is safer.
            return
        if current.resolved == discussion.resolved:
            return
        self._require_active_lease(lease_guard)
        await self._set_discussion_resolved(
            project_id,
            mr_iid,
            current.discussion_id,
            resolved=discussion.resolved,
        )

    def _validate_review_body(
        self,
        body: str,
        head_sha: str,
        *,
        expected_status: ReviewGateStatus | None = None,
    ) -> None:
        if _SUMMARY_MARKER not in body or self._body_sha(body) != head_sha:
            raise ValueError("review discussion body has invalid markers")
        status = self._body_status(body)
        if status is None or (expected_status is not None and status != expected_status):
            raise ValueError("review discussion body has an invalid status")

    def _is_publishable_snapshot(
        self,
        snapshot: MergeRequestSnapshot,
        head_sha: str,
    ) -> bool:
        return (
            snapshot.sha == head_sha
            and snapshot.state == "opened"
            and not snapshot.draft
            and (
                self._allowed_target_branches is None
                or snapshot.target_branch in self._allowed_target_branches
            )
        )

    async def _target_is_current(self, project_id: int, mr_iid: int, head_sha: str) -> bool:
        snapshot = await self.get_merge_request(project_id, mr_iid)
        return self._is_publishable_snapshot(snapshot, head_sha)

    async def _begin_write_is_current(
        self,
        project_id: int,
        mr_iid: int,
        head_sha: str,
        *,
        lease_guard: Callable[[], None] | None,
    ) -> bool:
        """Fence a begin-review write before allowing model work to start.

        GitLab has no compare-and-swap for Discussions, so a SHA check before
        POST/PUT cannot be atomic with the remote write.  Rechecking both the
        lease and MR snapshot immediately afterwards narrows that window and
        prevents the coordinator from treating a stale pending note as a
        successful start.  A race that occurs after this check remains owned by
        reconciliation; this helper deliberately has no unsafe delete path.
        """

        self._require_active_lease(lease_guard)
        return await self._target_is_current(project_id, mr_iid, head_sha)

    @staticmethod
    def _require_active_lease(lease_guard: Callable[[], None] | None) -> None:
        if lease_guard is not None:
            lease_guard()

    @staticmethod
    def _body_sha(body: str) -> str | None:
        match = _SHA_MARKER.search(body)
        return match.group(1) if match else None

    @staticmethod
    def _body_status(body: str) -> str | None:
        match = _STATUS_MARKER.search(body)
        return match.group(1) if match else None

    async def _create_review_discussion(self, project_id: int, mr_iid: int, body: str) -> None:
        try:
            response = await self._request(
                "POST",
                f"/projects/{project_id}/merge_requests/{mr_iid}/discussions",
                json={"body": body},
            )
        except httpx.TransportError:
            reconciled = await self._find_review_discussion(project_id, mr_iid)
            if reconciled is not None and reconciled.body == body:
                return
            raise
        discussion = self._parse_review_discussion(response.json())
        if discussion is None or discussion.body != body:
            raise ValueError("GitLab returned an invalid reviewer discussion")

    async def _update_discussion_note(
        self,
        project_id: int,
        mr_iid: int,
        discussion: _Discussion,
        body: str,
    ) -> None:
        try:
            await self._request(
                "PUT",
                (
                    f"/projects/{project_id}/merge_requests/{mr_iid}/discussions/"
                    f"{discussion.discussion_id}/notes/{discussion.note_id}"
                ),
                json={"body": body},
            )
        except httpx.TransportError as error:
            try:
                current = await self._find_review_discussion(project_id, mr_iid)
            except Exception as reconciliation_error:
                error.add_note(
                    "discussion body write outcome could not be reconciled: "
                    f"{type(reconciliation_error).__name__}: {reconciliation_error}"
                )
                raise
            if (
                current is not None
                and current.discussion_id == discussion.discussion_id
                and current.note_id == discussion.note_id
                and current.body == body
            ):
                return
            raise

    async def _set_discussion_resolved(
        self,
        project_id: int,
        mr_iid: int,
        discussion_id: str,
        *,
        resolved: bool,
    ) -> None:
        try:
            await self._request(
                "PUT",
                f"/projects/{project_id}/merge_requests/{mr_iid}/discussions/{discussion_id}",
                json={"resolved": resolved},
            )
        except httpx.TransportError as error:
            try:
                current = await self._find_review_discussion(project_id, mr_iid)
            except Exception as reconciliation_error:
                error.add_note(
                    "discussion resolution write outcome could not be reconciled: "
                    f"{type(reconciliation_error).__name__}: {reconciliation_error}"
                )
                raise
            if (
                current is not None
                and current.discussion_id == discussion_id
                and current.resolved == resolved
            ):
                return
            raise

    async def _find_review_discussion(
        self,
        project_id: int,
        mr_iid: int,
    ) -> _Discussion | None:
        matches: list[_Discussion] = []
        page = 1
        pages_fetched = 0
        while True:
            pages_fetched += 1
            if pages_fetched > self._max_note_pages:
                raise GitLabCoverageError("discussion page limit exceeded")
            response = await self._request(
                "GET",
                f"/projects/{project_id}/merge_requests/{mr_iid}/discussions",
                params={"page": str(page), "per_page": "100"},
            )
            payload, next_page = _listed_page(response, page, label="MR discussions")
            for item in payload:
                discussion = self._parse_review_discussion(item)
                if discussion is not None:
                    matches.append(discussion)
            if next_page is None:
                break
            page = next_page

        if len(matches) > 1:
            raise RuntimeError("multiple reviewer discussions found")
        return matches[0] if matches else None

    async def _archive_current_report(
        self,
        project_id: int,
        mr_iid: int,
        discussion: _Discussion,
        *,
        current_snapshot: MergeRequestSnapshot,
        expected_current_sha: str,
        lease_guard: Callable[[], None] | None = None,
        queue_guard: Callable[[], bool] | None = None,
    ) -> None:
        status = self._body_status(discussion.body)
        sha = self._body_sha(discussion.body)
        if status not in {"passed", "conditional", "failed", "error"} or sha is None:
            return
        self._require_active_lease(lease_guard)
        await self._ensure_history_snapshot(
            project_id,
            mr_iid,
            sha,
            discussion.body,
            legacy_note_id=discussion.note_id,
            current_snapshot=current_snapshot,
            expected_current_sha=expected_current_sha,
            lease_guard=lease_guard,
            queue_guard=queue_guard,
        )

    async def _ensure_history_snapshot(
        self,
        project_id: int,
        mr_iid: int,
        head_sha: str,
        report_body: str,
        *,
        legacy_note_id: int | None,
        current_snapshot: MergeRequestSnapshot,
        expected_current_sha: str,
        lease_guard: Callable[[], None] | None = None,
        queue_guard: Callable[[], bool] | None = None,
    ) -> None:
        normalized = self._normalized_report(report_body)
        digest = hashlib.sha256(normalized.encode()).hexdigest()
        metadata = _REPORT_META.search(report_body)
        task_id = metadata.group(3) if metadata else None
        markers = {self._history_marker(head_sha, digest, legacy_note_id, task_id)}
        if legacy_note_id is not None and task_id is None:
            markers.add(self._history_marker(head_sha, digest, None))
        scan = await self._scan_history_notes(project_id, mr_iid, markers)
        if scan.found_markers:
            self._require_active_lease(lease_guard)
            if queue_guard is not None and not queue_guard():
                raise GitLabCoverageError("queued review changed before history confirmation")
            if not await self._target_is_current(project_id, mr_iid, expected_current_sha):
                raise GitLabCoverageError("merge request changed during history confirmation")
            return
        self._require_active_lease(lease_guard)
        if queue_guard is not None and not queue_guard():
            raise GitLabCoverageError("queued review changed before history write")
        if not self._is_publishable_snapshot(current_snapshot, expected_current_sha):
            raise GitLabCoverageError("merge request changed before history write")
        if not await self._target_is_current(project_id, mr_iid, expected_current_sha):
            raise GitLabCoverageError("merge request changed before history write")
        marker = self._history_marker(head_sha, digest, legacy_note_id, task_id)
        status = self._body_status(report_body) or "unknown"
        result_marker = re.search(r"<!-- gitlab-ai-review-result:v1 [^>]*-->", report_body)
        finding_match = (
            re.search(r"\bfindings=([0-9]+)\b", result_marker.group(0))
            if result_marker is not None
            else None
        )
        coverage = re.search(r"coverage=(complete|partial|none)", report_body)
        reason_match = (
            re.search(r"\breason=([a-z0-9_]+)\b", result_marker.group(0))
            if result_marker is not None
            else None
        )
        reason = reason_match.group(1) if reason_match else None
        mode = metadata.group(1) if metadata else "unknown"
        models = metadata.group(2).replace(",", "、") if metadata and metadata.group(2) else "未知"
        report_time = "未知"
        if metadata:
            try:
                parsed_time = datetime.fromisoformat(metadata.group(4).replace("Z", "+00:00"))
                if parsed_time.tzinfo is not None:
                    report_time = _beijing_timestamp(parsed_time)
            except ValueError:
                pass
        archived_at = _beijing_timestamp(datetime.now(UTC))
        link = self._history_link(current_snapshot.web_url, legacy_note_id)
        safe_report = _history_safe_markdown(report_body)
        if len(safe_report) > 200_000:
            raise GitLabCoverageError("review history snapshot exceeds size limit")
        finding_text = finding_match.group(1) if finding_match else "未知"
        if status == "passed":
            badge = "✅ 通过"
        elif status == "conditional":
            if finding_text.isdigit() and int(finding_text) > 0:
                badge = f"⚠️ {finding_text} 个问题"
            elif reason == "no_reviewable_diff":
                badge = "⚪ 跳过自动审查"
            else:
                badge = "⚠️ 部分文件未审"
        elif status == "failed":
            badge = (
                f"🚫 {finding_text} 个问题"
                if finding_text.isdigit() and int(finding_text) > 0
                else "🚫 未通过"
            )
        elif status == "error":
            badge = "⚠️ 存在未核实候选" if reason == "semantic_incomplete" else "❌ 审查中断"
        else:
            badge = status
        short_time = report_time.removesuffix(" (+08:00)")
        coverage_val = coverage.group(1) if coverage else "未知"
        metadata_line = (
            f"提交 `{head_sha}` · 归档时间 {archived_at} · 模式 `{mode}` · "
            f"模型 `{models}` · 覆盖 `{coverage_val}` · {link}"
        )
        entry = "\n\n".join(
            [
                marker,
                "<details>\n<summary>🕘 历史记录 · "
                + f"{head_sha[:8]} · {short_time} · {badge}"
                + "</summary>\n\n"
                + metadata_line
                + "\n\n---\n\n"
                + safe_report
                + "\n\n</details>",
            ]
        )
        if scan.log_note_id is not None:
            existing_entries, previously_truncated = _parse_history_log_entries(scan.log_note_body)
            body = _build_history_log_body(
                entry,
                existing_entries,
                previously_truncated=previously_truncated,
            )
            fresh_scan = await self._scan_history_notes(project_id, mr_iid, markers)
            if fresh_scan.found_markers:
                self._require_active_lease(lease_guard)
                if queue_guard is not None and not queue_guard():
                    raise GitLabCoverageError("queued review changed before history confirmation")
                if not await self._target_is_current(project_id, mr_iid, expected_current_sha):
                    raise GitLabCoverageError("merge request changed during history confirmation")
                return
            if (
                fresh_scan.log_note_id != scan.log_note_id
                or fresh_scan.log_note_body != scan.log_note_body
            ):
                raise GitLabCoverageError("review history log changed before update")
            self._require_active_lease(lease_guard)
            if queue_guard is not None and not queue_guard():
                raise GitLabCoverageError("queued review changed before history write")
            method = "PUT"
            path = f"/projects/{project_id}/merge_requests/{mr_iid}/notes/{scan.log_note_id}"
        else:
            body = _build_history_log_body(entry, ())
            method = "POST"
            path = f"/projects/{project_id}/merge_requests/{mr_iid}/notes"
        try:
            await self._request(
                method,
                path,
                json={"body": body},
            )
        except httpx.TransportError:
            # A lost POST/PUT response is reconciled by a complete note scan; never write twice.
            confirmed = await self._scan_history_notes(project_id, mr_iid, {marker})
            if marker in confirmed.found_markers:
                self._require_active_lease(lease_guard)
                if queue_guard is not None and not queue_guard():
                    raise GitLabCoverageError("queued review changed after history write") from None
                if not await self._target_is_current(project_id, mr_iid, expected_current_sha):
                    raise GitLabCoverageError("merge request changed after history write") from None
                return
            raise
        self._require_active_lease(lease_guard)
        if queue_guard is not None and not queue_guard():
            raise GitLabCoverageError("queued review changed after history write")
        confirmed = await self._scan_history_notes(project_id, mr_iid, {marker})
        if marker not in confirmed.found_markers:
            raise GitLabCoverageError("review history note write could not be confirmed")
        if not await self._target_is_current(project_id, mr_iid, expected_current_sha):
            raise GitLabCoverageError("merge request changed after history write")

    @staticmethod
    def _normalized_report(report_body: str) -> str:
        # Report creation time is metadata, not part of a retry's content identity.
        report_body = _REPORT_META.sub(
            lambda match: match.group(0).replace("time=" + match.group(4), "time=unknown"),
            report_body,
        )
        return "\n".join(
            line.rstrip() for line in report_body.replace("\r\n", "\n").split("\n")
        ).strip()

    @staticmethod
    def _history_marker(
        head_sha: str, digest: str, legacy_note_id: int | None, task_id: str | None = None
    ) -> str:
        identity_source = (
            f"task:{task_id}:{head_sha}:{digest}"
            if task_id is not None
            else f"legacy:{legacy_note_id}:{head_sha}:{digest}"
            if legacy_note_id is not None
            else f"report:{head_sha}:{digest}"
        )
        identity = hashlib.sha256(identity_source.encode()).hexdigest()
        return f"<!-- gitlab-ai-review-history:v1 id={identity} -->"

    def _history_link(self, web_url: str | None, note_id: int | None) -> str:
        if not isinstance(web_url, str) or any(ord(char) < 33 for char in web_url):
            return "未知"
        try:
            url = urlparse(web_url)
            trusted = urlparse(self._api_url)
            if (
                url.scheme != "https"
                or url.netloc != trusted.netloc
                or url.username is not None
                or url.password is not None
                or url.query
                or url.fragment
                or any(char in web_url for char in "[]()<>\\")
            ):
                return "未知"
        except ValueError:
            return "未知"
        path = quote(url.path, safe="/%:@-._~")
        link = f"https://{url.netloc}{path}"
        if note_id is not None:
            link += f"#note_{note_id}"
        return f"[原 Discussion]({link})"

    async def _scan_history_notes(
        self, project_id: int, mr_iid: int, markers: set[str]
    ) -> _HistoryScan:
        page = 1
        pages_fetched = 0
        found: set[str] = set()
        log_note_id: int | None = None
        log_note_body = ""
        while True:
            pages_fetched += 1
            if pages_fetched > self._max_note_pages:
                raise GitLabCoverageError("review history note page limit exceeded")
            response = await self._request(
                "GET",
                f"/projects/{project_id}/merge_requests/{mr_iid}/notes",
                params={
                    "page": str(page),
                    "per_page": "100",
                    "order_by": "created_at",
                    "sort": "asc",
                },
            )
            payload = response.json()
            if not isinstance(payload, list) or len(payload) > 100:
                raise GitLabCoverageError("invalid review history notes")
            for item in payload:
                if (
                    not isinstance(item, dict)
                    or type(item.get("id")) is not int
                    or item["id"] < 1
                    or not isinstance(item.get("body"), str)
                ):
                    raise GitLabCoverageError("invalid review history notes")
                author = item.get("author")
                if (
                    not isinstance(author, dict)
                    or type(author.get("id")) is not int
                    or author["id"] < 1
                ):
                    raise GitLabCoverageError("invalid review history note author")
                if author["id"] == self._reviewer_user_id:
                    body = item["body"]
                    found.update(marker for marker in markers if marker in body)
                    if (
                        log_note_id is None
                        and body.lstrip().startswith(_HISTORY_LOG_MARKER)
                        and _SUMMARY_MARKER not in body
                    ):
                        log_note_id = item["id"]
                        log_note_body = body
            cursor = response.headers.get("X-Next-Page")
            if cursor is None:
                next_page = page + 1 if len(payload) == 100 else None
            elif cursor == "":
                next_page = None
            elif re.fullmatch(r"[0-9]{1,8}", cursor) and int(cursor) == page + 1:
                next_page = int(cursor)
            else:
                raise GitLabCoverageError("invalid review history note pagination")
            if next_page is None:
                return _HistoryScan(found, log_note_id, log_note_body)
            page = next_page

    def _parse_review_discussion(self, payload: object) -> _Discussion | None:
        if not isinstance(payload, dict) or payload.get("individual_note") is not False:
            return None
        discussion_id = payload.get("id")
        notes = payload.get("notes")
        if not isinstance(discussion_id, str) or not isinstance(notes, list) or not notes:
            raise ValueError("GitLab returned invalid MR discussions")
        root = notes[0]
        if not isinstance(root, dict):
            raise ValueError("GitLab returned invalid MR discussions")
        author = root.get("author")
        body = root.get("body")
        note_id = root.get("id")
        if not isinstance(author, dict):
            raise ValueError("GitLab returned invalid MR discussions")
        if author.get("id") != self._reviewer_user_id or not isinstance(body, str):
            return None
        if (
            _SUMMARY_MARKER not in body
            or _HISTORY_MARKER.search(body)
            or _HISTORY_LOG_MARKER in body
        ):
            return None
        if not isinstance(note_id, int) or root.get("resolvable") is not True:
            raise ValueError("GitLab returned an invalid reviewer discussion")
        resolved = root.get("resolved")
        resolved_by = root.get("resolved_by")
        if not isinstance(resolved, bool):
            raise ValueError("GitLab returned an invalid reviewer discussion")
        resolved_by_id = None
        if resolved_by is not None:
            if not isinstance(resolved_by, dict) or not isinstance(resolved_by.get("id"), int):
                raise ValueError("GitLab returned an invalid reviewer discussion")
            resolved_by_id = resolved_by["id"]
        return _Discussion(
            discussion_id=discussion_id,
            note_id=note_id,
            body=body,
            resolved=resolved,
            resolved_by_id=resolved_by_id,
        )

    async def _request(
        self,
        method: str,
        path: str,
        *,
        byte_limit: int | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        token = _PRIVATE_REQUEST.set(True)
        try:
            return await self._bounded_request(method, path, byte_limit=byte_limit, **kwargs)
        finally:
            _PRIVATE_REQUEST.reset(token)

    async def _bounded_request(
        self,
        method: str,
        path: str,
        *,
        byte_limit: int | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        limit = min(self._max_response_bytes, byte_limit or self._max_response_bytes)
        request = self._http.build_request(
            method,
            self._api_url + path,
            headers={
                "PRIVATE-TOKEN": self._token,
                # Keep the bounded response path independent of intermediary
                # compression behavior.  A malformed compressed response must
                # not take the worker down before its retry policy can run.
                "Accept-Encoding": "identity",
            },
            **kwargs,
        )
        response = await self._http.send(request, stream=True, follow_redirects=False)
        try:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared_length = int(content_length)
                except ValueError:
                    declared_length = None
                if declared_length is not None and declared_length > limit:
                    raise GitLabResponseTooLargeError(
                        "GitLab response exceeds configured byte limit"
                    )

            chunks: list[bytes] = []
            total_bytes = 0
            async for chunk in response.aiter_bytes():
                total_bytes += len(chunk)
                if total_bytes > limit:
                    raise GitLabResponseTooLargeError(
                        "GitLab response exceeds configured byte limit"
                    )
                chunks.append(chunk)
            # ``aiter_bytes`` has already decoded the stream, so transport
            # headers that describe the encoded body would trigger a second
            # decoding pass when the bounded response is read.
            headers = response.headers.copy()
            for name in ("content-encoding", "content-length", "transfer-encoding"):
                headers.pop(name, None)
            return httpx.Response(
                response.status_code,
                headers=headers,
                content=b"".join(chunks),
                request=response.request,
                extensions=response.extensions,
            )
        finally:
            await response.aclose()
