import hashlib
import html
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath

from ai_reviewer.redaction import (
    _COMMON_SECRET_TOKENS,
    _HUNK_HEADER,
    _PATH_USERINFO,
    _PROMPT_CONTROL_TAG,
    _SENSITIVE_NAME_SUBSTRINGS,
    _SENSITIVE_PATH_VALUE,
    _SOURCE_CODE_SUFFIXES,
    _normalize_assignment_name,
    _redact_secrets,
)
from ai_reviewer.redaction import (
    redact_source as redact_source,
)

EXPECTED_EXCLUSION_REASONS = frozenset(
    {"binary_asset", "empty_file", "generated", "ignored_path", "execution_record"}
)

# Static assets that cannot execute as part of the reviewed application.  Keep
# this list intentionally narrow: SVG is text XML that can carry script, and
# archives, native libraries, bytecode, documents and opaque binaries still
# need the fail-closed ``non_text_diff`` coverage gap.
_BINARY_ASSET_SUFFIXES = frozenset(
    {
        ".mo",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".webp",
        ".bmp",
        ".avif",
        ".icns",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
    }
)

_IGNORED_NAMES = {
    "bun.lock",
    "composer.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "yarn.lock",
}
_IGNORED_DIRECTORIES = {"build", "coverage", "dist", "node_modules", "vendor"}
_SENSITIVE_DIRECTORIES = {"secret", "secrets"}
_SENSITIVE_NAMES = {"id_dsa", "id_ed25519", "id_rsa", ".netrc", "_netrc", ".pgpass", ".htpasswd"}
_SENSITIVE_SUFFIXES = {".key", ".p12", ".pem", ".pfx", ".jks", ".keystore"}
_BACKUP_FILE_SUFFIXES = frozenset({".bak", ".backup", ".old", ".orig", ".save", ".tmp"})
# File stems that name credential material directly.  Compared against the
# normalized stem, so `credentials.json`, `aws-credentials.yml` and
# `github_token` all match while `token_service.py` does not.
_SENSITIVE_FILE_STEMS = frozenset(
    {
        "credential",
        "credentials",
        "password",
        "passwords",
        "passwd",
        "secret",
        "secrets",
        "token",
        "tokens",
        "apikey",
        "keystore",
        "htpasswd",
        "netrc",
        "pgpass",
    }
)
# A credential word in one of these positions describes code about credentials
# rather than a credential store, so the file stays in review.
_SOURCE_FILE_STEM_PREFIXES = frozenset({"test", "tests", "spec", "mock", "fake", "example"})
_SOURCE_FILE_STEM_SUFFIXES = frozenset(
    {
        "test",
        "tests",
        "spec",
        "example",
        "sample",
        "template",
        "service",
        "client",
        "manager",
        "provider",
        "handler",
        "helper",
        "util",
        "utils",
        "policy",
        "validator",
        "middleware",
        "factory",
        "store",
        "repository",
        "controller",
        "serializer",
    }
)
_HUNK_HEADER_DETAILS = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@(?P<context>.*)$"
)


@dataclass(frozen=True, slots=True)
class DiffFile:
    path: str
    diff: str
    generated: bool = False
    too_large: bool = False
    old_path: str | None = None
    new_file: bool = False
    deleted_file: bool = False
    renamed_file: bool = False
    is_zero_byte: bool = False
    a_mode: str | None = None
    b_mode: str | None = None


@dataclass(frozen=True, slots=True)
class DiffLimits:
    max_files: int
    max_chars_per_file: int
    max_total_chars: int
    max_review_batches: int = 1
    max_review_model_calls: int = 24
    exclude_execution_records: bool = True


@dataclass(frozen=True, slots=True)
class FileCoverage:
    total: int = 0
    planned: int = 0
    complete: int = 0
    partial: int = 0
    unreviewed: int = 0
    excluded: int = 0
    sensitive: int = 0


def build_file_coverage(
    file_paths: Iterable[str],
    planned_paths: Iterable[str],
    successful_paths: Iterable[str],
    complete_paths: Iterable[str],
    skipped: Iterable[tuple[str, str]],
) -> FileCoverage:
    reasons: dict[str, set[str]] = {}
    for path, reason in skipped:
        reasons.setdefault(path, set()).add(reason)
    successful = set(successful_paths)
    complete = set(complete_paths)
    counts = dict(complete=0, partial=0, unreviewed=0, excluded=0, sensitive=0)
    all_paths = set(file_paths)
    for path in all_paths:
        skipped_reasons = reasons.get(path, set())
        if "sensitive_path" in skipped_reasons:
            state = "sensitive"
        elif path in complete:
            state = "complete"
        elif path in successful:
            state = "partial"
        elif skipped_reasons and skipped_reasons <= EXPECTED_EXCLUSION_REASONS:
            state = "excluded"
        else:
            state = "unreviewed"
        counts[state] += 1
    return FileCoverage(total=len(all_paths), planned=len(set(planned_paths)), **counts)


@dataclass(frozen=True, slots=True)
class ReviewInput:
    text: str
    included_paths: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]
    truncated: bool
    redacted_paths: tuple[str, ...]
    visible_added_lines: tuple[tuple[str, frozenset[int]], ...]
    visible_deleted_lines: tuple[tuple[str, frozenset[int]], ...] = ()
    chunk_ids: tuple[str, ...] = ()
    total_chunks: int = 0
    reviewed_chunks: int = 0
    failed_chunks: int = 0
    omitted_chunks: int = 0
    model_calls: int = 0
    findings_truncated: bool = False
    file_coverage: FileCoverage | None = None


@dataclass(frozen=True, slots=True)
class ReviewChunk:
    chunk_id: str
    path: str
    diff: str
    visible_added_lines: frozenset[int]
    visible_deleted_lines: frozenset[int] = frozenset()
    redacted: bool = False


@dataclass(frozen=True, slots=True)
class ReviewBatch:
    index: int
    chunks: tuple[ReviewChunk, ...]
    input: ReviewInput


@dataclass(frozen=True, slots=True)
class ReviewPlan:
    batches: tuple[ReviewBatch, ...]
    eligible_paths: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...]
    truncated: bool
    redacted_paths: tuple[str, ...]
    total_chunks: int
    total_chars: int
    all_chunk_ids: tuple[str, ...] = ()
    file_paths: tuple[str, ...] = ()
    policy_identity: str = ""

    @property
    def plan_hash(self) -> str:
        all_chunk_ids = self.all_chunk_ids or tuple(
            chunk.chunk_id for batch in self.batches for chunk in batch.chunks
        )
        payload = {
            "version": "review-plan-v4",
            "file_paths": self.file_paths,
            "policy_identity": self.policy_identity,
            "all_chunk_ids": all_chunk_ids,
            "batches": [
                {
                    "index": batch.index,
                    "chunk_ids": [chunk.chunk_id for chunk in batch.chunks],
                }
                for batch in self.batches
            ],
            "eligible_paths": self.eligible_paths,
            "skipped": self.skipped,
            "truncated": self.truncated,
            "redacted_paths": self.redacted_paths,
            "total_chunks": self.total_chunks,
            "total_chars": self.total_chars,
        }
        canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()


def _prompt_safe_diff(diff: str) -> str:
    """Neutralize only the tags that delimit the model prompt envelope."""

    return _PROMPT_CONTROL_TAG.sub(
        lambda match: "&lt;" + match.group(0)[1:],
        diff,
    )


def _prompt_safe_path(path: str) -> str:
    """Encode untrusted path metadata before placing it in prompt markup."""

    # ``json.dumps`` protects the JSON string value (including quotes and
    # control characters), while HTML escaping protects the surrounding
    # prompt envelope from a repository path containing ``</file>`` or any
    # other markup-looking sequence.  Keep quotes unchanged because they are
    # already escaped by JSON and are useful to the model when reading paths.
    return html.escape(json.dumps(path, ensure_ascii=False), quote=False)


def _render_chunk_block(path: str, diff: str) -> str:
    return f"<file path={_prompt_safe_path(path)}>\n{_prompt_safe_diff(diff)}\n</file>\n"


def _hunk_header(
    *,
    old_start: int,
    old_count: int,
    new_start: int,
    new_count: int,
    context: str,
) -> str:
    return f"@@ -{old_start},{old_count} +{new_start},{new_count} @@{context}"


def _split_hunk_block(
    prefix: str,
    block: list[str],
    max_chars: int,
) -> list[tuple[str, frozenset[int]]]:
    """Split one already-redacted hunk only at complete diff-line boundaries."""

    if not block:
        return []
    original_header = block[0].rstrip("\r\n")
    match = _HUNK_HEADER_DETAILS.fullmatch(original_header)
    if match is None:
        return _split_unstructured_diff(prefix + "".join(block), max_chars)

    complete = prefix + "".join(block)
    if len(complete) <= max_chars:
        return [(complete, changed_lines(complete))]

    old_cursor = int(match.group("old_start"))
    new_cursor = int(match.group("new_start"))
    context = match.group("context")
    header_has_newline = block[0].endswith(("\n", "\r"))
    body = block[1:]
    result: list[tuple[str, frozenset[int]]] = []
    segment: list[str] = []
    segment_old_start = old_cursor
    segment_new_start = new_cursor
    segment_old_count = 0
    segment_new_count = 0
    segment_added_lines: set[int] = set()

    def render_segment() -> str:
        segment_prefix = prefix if not result else ""
        header = _hunk_header(
            old_start=segment_old_start,
            old_count=segment_old_count,
            new_start=segment_new_start,
            new_count=segment_new_count,
            context=context,
        )
        return segment_prefix + header + ("\n" if header_has_newline else "") + "".join(segment)

    def flush() -> None:
        nonlocal segment, segment_old_count, segment_new_count, segment_added_lines
        if not segment:
            return
        result.append((render_segment(), frozenset(segment_added_lines)))
        segment = []
        segment_old_count = 0
        segment_new_count = 0
        segment_added_lines = set()

    for line in body:
        marker = line[:1]
        next_old_count = segment_old_count + (0 if marker in {"+", "\\"} else 1)
        next_new_count = segment_new_count + (0 if marker in {"-", "\\"} else 1)
        next_added_lines = set(segment_added_lines)
        if marker == "+":
            next_added_lines.add(new_cursor)
        candidate_header = _hunk_header(
            old_start=segment_old_start,
            old_count=next_old_count,
            new_start=segment_new_start,
            new_count=next_new_count,
            context=context,
        )
        candidate_prefix = prefix if not result else ""
        candidate = (
            candidate_prefix
            + candidate_header
            + ("\n" if header_has_newline else "")
            + "".join([*segment, line])
        )
        if segment and len(candidate) > max_chars:
            flush()
            segment_old_start = old_cursor
            segment_new_start = new_cursor
            next_old_count = 0 if marker in {"+", "\\"} else 1
            next_new_count = 0 if marker in {"-", "\\"} else 1
            next_added_lines = {new_cursor} if marker == "+" else set()
        segment.append(line)
        segment_old_count = next_old_count
        segment_new_count = next_new_count
        segment_added_lines = next_added_lines
        if marker != "+" and marker != "\\":
            old_cursor += 1
        if marker != "-" and marker != "\\":
            new_cursor += 1

    flush()
    return result


def _split_unstructured_diff(diff: str, max_chars: int) -> list[tuple[str, frozenset[int]]]:
    lines = diff.splitlines(keepends=True)
    if not lines:
        return []
    chunks: list[str] = []
    current: list[str] = []
    current_chars = 0
    for line in lines:
        if current and current_chars + len(line) > max_chars:
            chunks.append("".join(current))
            current = []
            current_chars = 0
        current.append(line)
        current_chars += len(line)
    if current:
        chunks.append("".join(current))
    return [(chunk, frozenset()) for chunk in chunks]


def _split_redacted_diff(diff: str, max_chars: int) -> list[tuple[str, frozenset[int]]]:
    lines = diff.splitlines(keepends=True)
    hunk_indexes = [index for index, line in enumerate(lines) if line.startswith("@@ ")]
    if not hunk_indexes:
        return _split_unstructured_diff(diff, max_chars)
    chunks: list[tuple[str, frozenset[int]]] = []
    for position, start in enumerate(hunk_indexes):
        end = hunk_indexes[position + 1] if position + 1 < len(hunk_indexes) else len(lines)
        # The enclosing <file path=...> supplies the file identity.  Git's
        # preamble (diff/index/---/+++) is therefore omitted from every
        # fragment; repeating it would consume the budget without adding
        # reviewable source lines, and a very long preamble could hide all
        # otherwise valid hunks behind the per-file limit.
        chunks.extend(_split_hunk_block("", lines[start:end], max_chars))
    return chunks


def _review_input_for_chunks(chunks: tuple[ReviewChunk, ...]) -> ReviewInput:
    visible: dict[str, set[int]] = {}
    deleted: dict[str, set[int]] = {}
    included: list[str] = []
    redacted: list[str] = []
    for chunk in chunks:
        if chunk.path not in included:
            included.append(chunk.path)
        visible.setdefault(chunk.path, set()).update(chunk.visible_added_lines)
        deleted.setdefault(chunk.path, set()).update(chunk.visible_deleted_lines)
        if chunk.redacted and chunk.path not in redacted:
            redacted.append(chunk.path)
    return ReviewInput(
        text="".join(_render_chunk_block(chunk.path, chunk.diff) for chunk in chunks),
        included_paths=tuple(included),
        skipped=(),
        truncated=False,
        redacted_paths=tuple(redacted),
        visible_added_lines=tuple((path, frozenset(lines)) for path, lines in visible.items()),
        visible_deleted_lines=tuple((path, frozenset(lines)) for path, lines in deleted.items()),
        chunk_ids=tuple(chunk.chunk_id for chunk in chunks),
    )


def _unique_skipped(items: list[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    seen: set[tuple[str, str]] = set()
    result: list[tuple[str, str]] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return tuple(result)


def is_execution_record(path: str) -> bool:
    # 精确匹配原始路径，避免把需求规范或相似目录名当作执行记录。
    if not is_repository_path(path):
        return False
    parts = path.split("/")
    return (len(parts) >= 3 and parts[:2] == [".trellis", "workspace"]) or (
        len(parts) >= 5 and parts[:2] == [".trellis", "tasks"] and parts[3] == "relay"
    )


def _file_review_priority(file: DiffFile) -> int:
    if is_execution_record(file.path):
        return 2
    if file.path.startswith(".trellis/") or PurePosixPath(file.path).suffix.lower() in {
        ".md",
        ".rst",
        ".txt",
        ".adoc",
    }:
        return 1
    return 0


_TEST_DIRECTORY_NAMES = frozenset({"tests", "__tests__", "test", "spec"})


def _is_test_file(path: PurePosixPath) -> bool:
    if any(part.lower() in _TEST_DIRECTORY_NAMES for part in path.parent.parts):
        return True
    name = path.name.lower()
    stem = path.stem.lower()
    return (
        stem.startswith("test_") or stem.endswith("_test") or ".test." in name or ".spec." in name
    )


def _module_dir(path: PurePosixPath) -> str:
    parent_parts = path.parent.parts
    for index, part in enumerate(parent_parts):
        if part.lower() in _TEST_DIRECTORY_NAMES:
            prefix = parent_parts[:index]
            return PurePosixPath(*prefix).as_posix() if prefix else ""
    return "" if path.parent == PurePosixPath(".") else path.parent.as_posix()


def _normalized_stem(path: PurePosixPath) -> str:
    stem = PurePosixPath(path.name.lower()).stem
    if stem.endswith((".test", ".spec")):
        stripped = stem[:-5]
        if stripped:
            stem = stripped
    if stem.startswith("test_"):
        stripped = stem[5:]
        if stripped:
            stem = stripped
    elif stem.endswith("_test"):
        stripped = stem[:-5]
        if stripped:
            stem = stripped
    return stem


def order_review_files(files: list[DiffFile], *, production_first: bool = False) -> list[DiffFile]:
    dirs_by_stem: dict[str, set[str]] = {}
    for file in files:
        if _file_review_priority(file) != 0:
            continue
        path = PurePosixPath(file.path)
        if _is_test_file(path):
            continue
        dirs_by_stem.setdefault(_normalized_stem(path), set()).add(_module_dir(path))
    production_dirs_by_stem = {stem: tuple(sorted(dirs)) for stem, dirs in dirs_by_stem.items()}

    def affinity_info(path: PurePosixPath) -> tuple[int, str]:
        parent_parts = path.parent.parts
        if parent_parts and parent_parts[0].lower() in _TEST_DIRECTORY_NAMES:
            candidates = production_dirs_by_stem.get(_normalized_stem(path), ())
            if len(candidates) == 1:
                return 0, candidates[0]
            sub_parts = parent_parts[1:]
            if len(candidates) > 1 and sub_parts:
                lowered = tuple(part.lower() for part in sub_parts)
                matches = [
                    candidate
                    for candidate in candidates
                    if len(PurePosixPath(candidate).parts) >= len(lowered)
                    and tuple(
                        part.lower() for part in PurePosixPath(candidate).parts[-len(lowered) :]
                    )
                    == lowered
                ]
                if len(matches) == 1:
                    return 0, matches[0]
            return 1, path.parent.as_posix()
        return 0, _module_dir(path)

    def sort_key(file: DiffFile) -> tuple[object, ...]:
        priority = _file_review_priority(file)
        if priority != 0:
            return (priority,)
        path = PurePosixPath(file.path)
        normalized_stem = _normalized_stem(path)
        is_test = _is_test_file(path)
        affinity_group, module_dir = affinity_info(path)
        if production_first:
            return (
                0,
                is_test,
                affinity_group,
                module_dir,
                normalized_stem,
                is_test,
                file.path,
            )
        return (0, affinity_group, module_dir, normalized_stem, is_test, file.path)

    # 稳定排序保留文档与执行记录的 GitLab 顺序；代码按目录亲和排列。
    return sorted(files, key=sort_key)


def is_sensitive_diff_file(file: DiffFile) -> bool:
    return is_sensitive_path(file.path) or bool(
        (file.renamed_file or file.deleted_file or file.old_path is not None)
        and file.old_path
        and is_sensitive_path(file.old_path)
    )


def is_binary_asset_diff_file(file: DiffFile) -> bool:
    if PurePosixPath(file.path).suffix.lower() not in _BINARY_ASSET_SUFFIXES:
        return False
    if file.new_file and file.deleted_file:
        return False
    if file.renamed_file and (file.new_file or file.deleted_file):
        return False
    if file.renamed_file:
        # 来源未确认或与目标同名的重命名不能借白名单绕过审查。
        if not isinstance(file.old_path, str) or not file.old_path or file.old_path == file.path:
            return False
        if PurePosixPath(file.old_path).suffix.lower() not in _BINARY_ASSET_SUFFIXES:
            return False
    elif file.old_path is not None:
        if not isinstance(file.old_path, str) or not file.old_path:
            return False
        if PurePosixPath(file.old_path).suffix.lower() not in _BINARY_ASSET_SUFFIXES:
            return False
    # 只有明确的文件生命周期与常规模式组合才是静态资产；缺失、null、
    # 非字符串、可执行位、symlink/submodule 和模式变更一律 fail-closed。
    if file.new_file:
        return file.a_mode == "0" and file.b_mode == "100644"
    if file.deleted_file:
        return file.a_mode == "100644" and file.b_mode == "0"
    return file.a_mode == "100644" and file.b_mode == "100644"


def _has_text_hunk(diff: str) -> bool:
    return any(_HUNK_HEADER.match(line) for line in diff.splitlines())


def _non_text_skip_reason(file: DiffFile) -> str:
    return "binary_asset" if is_binary_asset_diff_file(file) else "non_text_diff"


def build_review_plan(files: list[DiffFile], limits: DiffLimits) -> ReviewPlan:
    """Build deterministic, lossless model batches from a complete MR diff.

    Filtering and secret redaction happen once, before hunk splitting.  A
    budget can therefore create an explicit coverage gap, but never silently
    discards the tail of an otherwise eligible file.
    """
    plan = _build_review_plan(files, limits, production_first=False)
    if any(reason == "file_limit" for _, reason in plan.skipped) or (
        len(plan.batches) > limits.max_review_batches
    ):
        return _build_review_plan(files, limits, production_first=True)
    return plan


def _build_review_plan(
    files: list[DiffFile], limits: DiffLimits, *, production_first: bool
) -> ReviewPlan:

    eligible_paths: list[str] = []
    skipped: list[tuple[str, str]] = []
    redacted_paths: list[str] = []
    per_file_chunks: list[list[ReviewChunk]] = []
    all_chunk_ids: list[str] = []
    truncated = False

    for file in order_review_files(files, production_first=production_first):
        path = PurePosixPath(file.path)
        if is_sensitive_diff_file(file):
            skipped.append((file.path, "sensitive_path"))
            continue
        if limits.exclude_execution_records and is_execution_record(file.path):
            skipped.append((file.path, "execution_record"))
            continue
        if file.generated:
            skipped.append((file.path, "generated"))
            continue
        path_name = path.name.lower()
        path_parts = tuple(part.lower() for part in path.parts)
        if (
            path_name in _IGNORED_NAMES
            or path_name.endswith((".min.js", ".min.css", ".map"))
            or any(part in _IGNORED_DIRECTORIES for part in path_parts)
        ):
            skipped.append((file.path, "ignored_path"))
            continue
        if file.too_large:
            skipped.append((file.path, "too_large"))
            continue
        if file.is_zero_byte:
            skipped.append((file.path, "empty_file"))
            continue
        if not file.diff:
            skipped.append((file.path, _non_text_skip_reason(file)))
            continue
        if not _has_text_hunk(file.diff):
            # Classify before the file budget so an unstructured binary tail
            # cannot be reported as ``file_limit`` or consume a review slot.
            skipped.append((file.path, _non_text_skip_reason(file)))
            continue
        if len(eligible_paths) >= limits.max_files:
            skipped.append((file.path, "file_limit"))
            truncated = True
            continue

        redacted_diff, was_redacted = _redact_secrets(
            file.diff,
            path=path,
            max_line_chars=limits.max_chars_per_file,
        )
        if was_redacted:
            redacted_paths.append(file.path)
        pieces = _split_redacted_diff(redacted_diff, limits.max_chars_per_file)
        if not pieces or not any(piece.startswith("@@ ") for piece, _ in pieces):
            skipped.append((file.path, _non_text_skip_reason(file)))
            continue
        file_chunks: list[ReviewChunk] = []
        for ordinal, (piece, visible_lines) in enumerate(pieces):
            digest = hashlib.sha256(f"{file.path}\0{ordinal}\0{piece}".encode()).hexdigest()[:24]
            file_chunks.append(
                ReviewChunk(
                    chunk_id=digest,
                    path=file.path,
                    diff=piece,
                    visible_added_lines=visible_lines,
                    visible_deleted_lines=deleted_lines(piece),
                    redacted=was_redacted,
                )
            )
        all_chunk_ids.extend(chunk.chunk_id for chunk in file_chunks)
        if not any(visible_lines or deleted_lines(piece) for piece, visible_lines in pieces):
            skipped.append((file.path, "no_added_lines"))
            continue
        eligible_paths.append(file.path)
        per_file_chunks.append(file_chunks)

    # 普通文件整文件归入同一连续 segment；只有单文件自身超过批额度时
    # 才拆成多个连续 segment，避免批次边界把普通文件劈散。
    file_segments: list[list[list[tuple[ReviewChunk, int]]]] = []
    total_chunks = 0
    for chunks in per_file_chunks:
        available: list[tuple[ReviewChunk, int]] = []
        for chunk in chunks:
            total_chunks += 1
            if len(chunk.diff) > limits.max_chars_per_file:
                # A single diff line is indivisible: splitting its contents would
                # make the unified-diff location contract unverifiable.  Keep the
                # rest of the file reviewable and disclose this one chunk instead
                # of silently exceeding the per-file budget.
                skipped.append((chunk.path, "chunk_limit"))
                truncated = True
                continue
            rendered_chars = len(_render_chunk_block(chunk.path, chunk.diff))
            if rendered_chars > limits.max_total_chars:
                skipped.append((chunk.path, "chunk_limit"))
                truncated = True
                continue
            available.append((chunk, rendered_chars))
        segments: list[list[tuple[ReviewChunk, int]]] = []
        current_segment: list[tuple[ReviewChunk, int]] = []
        segment_chars = 0
        for entry in available:
            rendered_chars = entry[1]
            if current_segment and segment_chars + rendered_chars > limits.max_total_chars:
                segments.append(current_segment)
                current_segment = []
                segment_chars = 0
            current_segment.append(entry)
            segment_chars += rendered_chars
        if current_segment:
            segments.append(current_segment)
        file_segments.append(segments)

    # 按 segment 序号轮转所有文件：所有文件先排第 0 个 segment，超大文件
    # 的后续 segment 靠后，避免独占全部批次。
    ordered_segments: list[list[tuple[ReviewChunk, int]]] = []
    max_segments = max((len(segments) for segments in file_segments), default=0)
    for ordinal in range(max_segments):
        for segments in file_segments:
            if ordinal < len(segments):
                ordered_segments.append(segments[ordinal])

    batches: list[ReviewBatch] = []
    current: list[ReviewChunk] = []
    current_chars = 0
    total_chars = 0
    for segment in ordered_segments:
        segment_chars = sum(rendered_chars for _, rendered_chars in segment)
        if current and current_chars + segment_chars > limits.max_total_chars:
            batch_chunks = tuple(current)
            batches.append(
                ReviewBatch(
                    index=len(batches),
                    chunks=batch_chunks,
                    input=_review_input_for_chunks(batch_chunks),
                )
            )
            current = []
            current_chars = 0
        current.extend(chunk for chunk, _ in segment)
        current_chars += segment_chars
        total_chars += segment_chars
    if current:
        batch_chunks = tuple(current)
        batches.append(
            ReviewBatch(
                index=len(batches),
                chunks=batch_chunks,
                input=_review_input_for_chunks(batch_chunks),
            )
        )

    return ReviewPlan(
        batches=tuple(batches),
        eligible_paths=tuple(eligible_paths),
        skipped=_unique_skipped(skipped),
        truncated=truncated,
        redacted_paths=tuple(dict.fromkeys(redacted_paths)),
        total_chunks=total_chunks,
        total_chars=total_chars,
        all_chunk_ids=tuple(all_chunk_ids),
        file_paths=tuple(file.path for file in files),
        policy_identity=f"coverage-policy-v5:exclude-execution={limits.exclude_execution_records}",
    )


def changed_lines(diff: str) -> frozenset[int]:
    added_lines: set[int] = set()
    target_line: int | None = None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            target_line = None
            continue
        header = _HUNK_HEADER.match(line)
        if header:
            target_line = int(header.group(1))
            continue
        if target_line is None or line.startswith("\\"):
            continue
        if line.startswith("+"):
            added_lines.add(target_line)
            target_line += 1
        elif line.startswith("-"):
            continue
        else:
            target_line += 1
    return frozenset(added_lines)


def deleted_lines(diff: str) -> frozenset[int]:
    deleted: set[int] = set()
    old_line: int | None = None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            old_line = None
            continue
        header = _HUNK_HEADER_DETAILS.match(line)
        if header:
            old_line = int(header.group("old_start"))
            continue
        if old_line is None or line.startswith("\\"):
            continue
        if line.startswith("-"):
            deleted.add(old_line)
            old_line += 1
        elif line.startswith("+"):
            continue
        else:
            old_line += 1
    return frozenset(deleted)


def _is_sensitive_file_stem(name: str) -> bool:
    # A credential file is usually named for what it holds rather than placed in
    # a `secrets/` directory or given a `.pem` suffix.  Require the whole
    # normalized stem to be a credential word, optionally with a qualifier such
    # as `aws_credentials` or `github_token`: matching any single token would
    # also skip ordinary sources like `token_service.py` and shrink review
    # coverage instead of protecting a secret.
    candidate = name
    while True:
        suffix = PurePosixPath(candidate).suffix.lower()
        if suffix not in _BACKUP_FILE_SUFFIXES:
            break
        candidate = candidate[: -len(suffix)]
    suffix = PurePosixPath(candidate).suffix.lower()
    if suffix in _SENSITIVE_SUFFIXES:
        return True
    if suffix in _SOURCE_CODE_SUFFIXES:
        return False
    stem = candidate[: -len(suffix)] if suffix else candidate
    normalized = _normalize_assignment_name(stem)
    if not normalized:
        return False
    if normalized in _SENSITIVE_FILE_STEMS:
        return True
    tokens = normalized.split("_")
    if tokens[0] in _SOURCE_FILE_STEM_PREFIXES or tokens[-1] in _SOURCE_FILE_STEM_SUFFIXES:
        # `test_token.py` and `token_service.py` are code about credentials, not
        # credential stores; they must stay reviewable.
        return False
    if len(tokens) > 1 and tokens[-1] in _SENSITIVE_FILE_STEMS:
        return True
    # `api_key`/`access_token` name a credential as a whole even though their
    # final token is generic.
    return any(normalized.endswith(compound) for compound in _SENSITIVE_NAME_SUBSTRINGS)


def _is_sensitive(path: PurePosixPath) -> bool:
    name = path.name.lower()
    path_text = path.as_posix()
    return (
        name == ".env"
        or name.startswith(".env.")
        or name in _SENSITIVE_NAMES
        or path.suffix.lower() in _SENSITIVE_SUFFIXES
        or _is_sensitive_file_stem(name)
        or any(part.lower() in _SENSITIVE_DIRECTORIES for part in path.parts)
        or _SENSITIVE_PATH_VALUE.search(path_text) is not None
        or _PATH_USERINFO.search(path_text) is not None
        or any(pattern.search(path_text) is not None for pattern in _COMMON_SECRET_TOKENS)
    )


def is_sensitive_path(path: str) -> bool:
    return _is_sensitive(PurePosixPath(path))


def context_path_denial_reason(path: str, *, directory: bool = False) -> str | None:
    """返回固定的路径拒绝原因；原因不包含原始路径或片段。"""
    if directory and path == "":
        return None
    if not isinstance(path, str) or not path or len(path) > 500:
        return "unsafe_syntax"
    if any(ord(char) < 32 or ord(char) == 127 or 0xD800 <= ord(char) <= 0xDFFF for char in path):
        return "unsafe_syntax"
    if any(char in path for char in "\\:%"):
        return "unsafe_syntax"
    parts = path.split("/")
    # 先判定遍历，确保 ./../x、../x/ 一类写法不会被前导斜杠或点段掩盖。
    if ".." in parts:
        return "parent_traversal"
    if path.startswith("/"):
        return "leading_slash"
    if "//" in path:
        return "empty_segment"
    if "." in parts:
        return "dot_segment"
    if path.endswith("/"):
        return "trailing_slash"
    if is_sensitive_path(path):
        return "sensitive_path"
    value = PurePosixPath(path)
    if (
        value.name.lower() in _IGNORED_NAMES
        or value.name.lower().endswith((".min.js", ".min.css", ".map"))
        or any(part.lower() in _IGNORED_DIRECTORIES for part in value.parts)
    ):
        return "ignored_path"
    return None


def is_context_path_allowed(path: str, *, directory: bool = False) -> bool:
    """取证路径必须是仓库相对路径，不能借编码或规范化改变目标。"""
    return context_path_denial_reason(path, directory=directory) is None


def is_repository_path(path: str) -> bool:
    return not (
        not isinstance(path, str)
        or not path
        or len(path) > 500
        or any(ord(char) < 32 or ord(char) == 127 or 0xD800 <= ord(char) <= 0xDFFF for char in path)
        or any(char in path for char in "\\:%")
        or any(part in {"", ".", ".."} for part in path.split("/"))
    )


def recoverable_context_path_issue(path: str, *, directory: bool = False) -> tuple[str, str] | None:
    """识别无歧义可恢复写法；返回的候选仍须由调用方按完整策略复核。"""
    if not isinstance(path, str) or not path or len(path) > 500:
        return None
    if any(ord(char) < 32 or ord(char) == 127 or 0xD800 <= ord(char) <= 0xDFFF for char in path):
        return None
    if any(char in path for char in "\\:%"):
        return None
    parts = path.split("/")
    if ".." in parts or path.startswith("/") or "//" in path:
        return None
    if directory:
        if path in {".", "./"}:
            return ("dot_segment", "")
        candidate = path
        removed_leading = candidate.startswith("./")
        if removed_leading:
            candidate = candidate[2:]
        removed_trailing = candidate.endswith("/")
        if removed_trailing:
            candidate = candidate[:-1]
        if not (removed_leading or removed_trailing) or not is_repository_path(candidate):
            return None
        return ("dot_segment" if removed_leading else "trailing_slash", candidate)
    if not path.startswith("./"):
        return None
    candidate = path[2:]
    if not is_repository_path(candidate):
        return None
    return ("dot_segment", candidate)
