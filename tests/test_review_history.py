import json
import re
from collections.abc import Callable

import httpx
import pytest

from ai_reviewer.gitlab import (
    _REPORT_META,
    GitLabClient,
    GitLabCoverageError,
    _history_safe_markdown,
)

HEAD = "a" * 40
OLD_HEAD = "b" * 40
BASE_URL = "https://git.example.test"
HISTORY_LOG_MARKER = "<!-- gitlab-ai-review-history-log:v1 -->"
HISTORY_LOG_TRUNCATED_MARKER = "<!-- gitlab-ai-review-history-log:truncated -->"
HISTORY_LOG_TRUNCATED_FOOTER = (
    HISTORY_LOG_TRUNCATED_MARKER + "\n> 仅保留最近历史记录，更早记录已省略。"
)
_HISTORY_ENTRY = re.compile(r"(?m)^<!-- gitlab-ai-review-history:v1 id=[a-f0-9]{64} -->$")


def history_entries(body: str) -> list[str]:
    matches = list(_HISTORY_ENTRY.finditer(body))
    entries = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        entries.append(body[match.start() : end].strip())
    return entries


def report_body(
    sha: str,
    status: str,
    text: str = "审查报告正文。",
    *,
    reason: str | None = None,
) -> str:
    marker = f"<!-- gitlab-ai-review-result:v1 status={status}"
    if reason is not None:
        marker += f" reason={reason}"
    marker += " -->"
    return "\n".join(
        [
            "<!-- gitlab-ai-reviewer:v1 -->",
            marker,
            f"<!-- gitlab-ai-review sha:{sha} -->",
            text,
        ]
    )


def test_history_report_preserves_safe_markdown_and_existing_entities():
    report = "\n".join(
        [
            "<!-- gitlab-ai-reviewer:v1 -->",
            "## AI Review",
            "### Finding",
            "- **位置：** `apps/accounts/models/managed_account.py`:91",
            "- **说明：** &#96;snapshot&#95;changed&#96; 复用了 request&#95;id。",
            "/approve",
            "<script>alert(1)</script>",
        ]
    )

    assert _history_safe_markdown(report) == "\n".join(
        [
            "## AI Review",
            "### Finding",
            "- **位置：** `apps/accounts/models/managed_account.py`:91",
            "- **说明：** &#96;snapshot&#95;changed&#96; 复用了 request&#95;id。",
            "&#47;approve",
            "&lt;script&gt;alert(1)&lt;/script&gt;",
        ]
    )


def test_hybrid_mode_is_parsed_from_report_metadata():
    metadata = _REPORT_META.search(
        "<!-- gitlab-ai-review-meta:v2 mode=hybrid models=test-gpt-model task="
        + "a" * 64
        + " time=2026-01-02T03:04:05+00:00 -->"
    )
    assert metadata is not None
    assert metadata.group(1) == "hybrid"
    assert metadata.group(2) == "test-gpt-model"
    assert metadata.group(3) == "a" * 64


class HistoryHarness:
    def __init__(
        self,
        *,
        current_sha: str = HEAD,
        discussion_body: str,
        malformed_note_author: bool = False,
        lose_next_note_post_response: bool = False,
        lose_next_note_put_response: bool = False,
        discussion_created_at: str | None = None,
        change_sha_after_history_post: str | None = None,
        change_sha_after_history_put: str | None = None,
        web_url: str | None = None,
        paginate_notes: bool = False,
        extra_discussions: list[dict[str, object]] | None = None,
        on_merge_request_get: Callable[[], None] | None = None,
    ) -> None:
        self.current_sha = current_sha
        self.discussion = {
            "id": "discussion-1",
            "individual_note": False,
            "notes": [
                {
                    "id": 11,
                    "body": discussion_body,
                    "author": {"id": 42},
                    "resolvable": True,
                    "resolved": False,
                    "resolved_by": None,
                    "created_at": discussion_created_at,
                }
            ],
        }
        self.notes: list[dict[str, object]] = []
        self.requests: list[httpx.Request] = []
        self.malformed_note_author = malformed_note_author
        self.lose_next_note_post_response = lose_next_note_post_response
        self.lose_next_note_put_response = lose_next_note_put_response
        self.change_sha_after_history_post = change_sha_after_history_post
        self.change_sha_after_history_put = change_sha_after_history_put
        self.web_url = web_url or f"{BASE_URL}/group/project/-/merge_requests/3"
        self.paginate_notes = paginate_notes
        self.extra_discussions = extra_discussions or []
        self.on_merge_request_get = on_merge_request_get
        self._note_scans_since_hook = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.endswith("/merge_requests/3"):
            if self.on_merge_request_get is not None and self._note_scans_since_hook:
                hook = self.on_merge_request_get
                self.on_merge_request_get = None
                hook()
            return httpx.Response(
                200,
                json={
                    "sha": self.current_sha,
                    "state": "opened",
                    "draft": False,
                    "target_branch": "dev",
                    "web_url": self.web_url,
                },
            )
        if path.endswith("/merge_requests/3/discussions"):
            return httpx.Response(
                200,
                headers={"X-Next-Page": ""},
                json=[*self.extra_discussions, self.discussion],
            )
        if path.endswith("/merge_requests/3/notes"):
            if request.method == "GET":
                if self.on_merge_request_get is not None:
                    self._note_scans_since_hook += 1
                notes = list(self.notes)
                if self.malformed_note_author:
                    notes.append({"id": 91, "body": "unrelated note"})
                if self.paginate_notes:
                    page = request.url.params.get("page", "1")
                    if page == "1":
                        return httpx.Response(
                            200,
                            headers={"X-Next-Page": "2"},
                            json=notes[:100],
                        )
                    if page == "2":
                        return httpx.Response(
                            200,
                            headers={"X-Next-Page": ""},
                            json=notes[100:],
                        )
                    raise AssertionError(f"unexpected note page: {page}")
                return httpx.Response(200, headers={"X-Next-Page": ""}, json=notes)
            if request.method == "POST":
                body = json.loads(request.content)["body"]
                self.notes.append({"id": 91 + len(self.notes), "body": body, "author": {"id": 42}})
                if self.change_sha_after_history_post is not None:
                    self.current_sha = self.change_sha_after_history_post
                    self.change_sha_after_history_post = None
                if self.lose_next_note_post_response:
                    self.lose_next_note_post_response = False
                    raise httpx.ReadTimeout("response lost", request=request)
                return httpx.Response(
                    201,
                    json={"id": self.notes[-1]["id"], "body": body, "author": {"id": 42}},
                )
        if (
            request.method == "PUT"
            and re.fullmatch(r".*/merge_requests/3/notes/[0-9]+", path) is not None
        ):
            note_id = int(path.rsplit("/", 1)[1])
            note = next((item for item in self.notes if item.get("id") == note_id), None)
            if note is None:
                raise AssertionError(f"unexpected note update: {note_id}")
            body = json.loads(request.content)["body"]
            note["body"] = body
            if self.change_sha_after_history_put is not None:
                self.current_sha = self.change_sha_after_history_put
                self.change_sha_after_history_put = None
            if self.lose_next_note_put_response:
                self.lose_next_note_put_response = False
                raise httpx.ReadTimeout("response lost", request=request)
            return httpx.Response(
                200,
                json={"id": note_id, "body": body, "author": {"id": 42}},
            )
        if path.endswith("/discussions/discussion-1/notes/11"):
            self.discussion["notes"][0]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json={})
        if path.endswith("/discussions/discussion-1") and request.method == "PUT":
            self.discussion["notes"][0]["resolved"] = json.loads(request.content)["resolved"]
            return httpx.Response(200, json={})
        raise AssertionError(f"unexpected request: {request.method} {path}")

    def make_client(self, http_client: httpx.AsyncClient) -> GitLabClient:
        return GitLabClient(
            base_url=BASE_URL,
            token="token-value",
            reviewer_user_id=42,
            http_client=http_client,
        )

    @property
    def history_notes(self) -> list[dict[str, object]]:
        return [
            note
            for note in self.notes
            if isinstance(note.get("body"), str)
            and (
                "<!-- gitlab-ai-review-history:v1 id=" in note["body"]
                or HISTORY_LOG_MARKER in note["body"]
            )
        ]

    @property
    def history_log_notes(self) -> list[dict[str, object]]:
        return [
            note
            for note in self.history_notes
            if isinstance(note.get("body"), str)
            and note["body"].lstrip().startswith(HISTORY_LOG_MARKER)
        ]


@pytest.mark.asyncio
async def test_first_final_publish_updates_discussion_without_archiving():
    harness = HistoryHarness(discussion_body=report_body(HEAD, "pending"))
    final_body = report_body(HEAD, "conditional")

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.publish_review(7, 3, HEAD, "conditional", final_body)

    discussion_updates = [
        index
        for index, request in enumerate(harness.requests)
        if request.method == "PUT" and request.url.path.endswith("/notes/11")
    ]
    assert len(discussion_updates) == 1
    assert not harness.history_notes
    assert harness.discussion["notes"][0]["body"] == final_body


@pytest.mark.asyncio
async def test_republishing_the_same_final_report_does_not_archive_current_report():
    harness = HistoryHarness(discussion_body=report_body(HEAD, "pending"))
    final_body = report_body(HEAD, "conditional")

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.publish_review(7, 3, HEAD, "conditional", final_body)
        assert await client.publish_review(7, 3, HEAD, "conditional", final_body)

    assert not harness.history_notes


@pytest.mark.asyncio
async def test_hybrid_report_is_archived_with_mode_when_overwritten():
    old_report = (
        report_body(OLD_HEAD, "conditional")
        + "\n\n<!-- gitlab-ai-review-meta:v2 mode=hybrid models=test-claude-model task="
        + "a" * 64
        + " time=2026-01-02T03:04:05+00:00 -->"
    )
    harness = HistoryHarness(current_sha=HEAD, discussion_body=old_report)

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(7, 3, HEAD, report_body(HEAD, "pending"))

    assert len(harness.history_notes) == 1
    body = harness.history_notes[0]["body"]
    assert "模式 `hybrid`" in body
    assert "模型 `test-claude-model`" in body


@pytest.mark.asyncio
async def test_history_snapshot_on_later_notes_page_prevents_duplicate_post():
    old_report = report_body(OLD_HEAD, "failed")
    harness = HistoryHarness(current_sha=HEAD, discussion_body=old_report)
    pending = report_body(HEAD, "pending")

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(7, 3, HEAD, pending)
        existing_snapshot = harness.history_notes[0]
        unrelated_notes = [
            {"id": index + 100, "body": "unrelated review note", "author": {"id": 42}}
            for index in range(100)
        ]
        harness.notes = [*unrelated_notes, existing_snapshot]
        harness.paginate_notes = True
        harness.discussion["notes"][0]["body"] = old_report
        assert await client.begin_review(7, 3, HEAD, pending)

    page_requests = [
        request
        for request in harness.requests
        if request.method == "GET" and request.url.path.endswith("/merge_requests/3/notes")
    ]
    assert [request.url.params["page"] for request in page_requests[-1:]] == ["2"]
    assert len(harness.history_notes) == 1


@pytest.mark.asyncio
async def test_history_marked_entry_is_ignored_when_finding_gate_discussion():
    historical_discussion = {
        "id": "history-entry",
        "individual_note": False,
        "notes": [
            {
                "id": 90,
                "body": "\n".join(
                    [
                        "<!-- gitlab-ai-reviewer:v1 -->",
                        "<!-- gitlab-ai-review-history:v1 id=" + "c" * 64 + " -->",
                        "<!-- gitlab-ai-review-result:v1 status=failed -->",
                        "<!-- gitlab-ai-review sha:" + OLD_HEAD + " -->",
                    ]
                ),
                "author": {"id": 42},
                "resolvable": True,
                "resolved": False,
                "resolved_by": None,
            }
        ],
    }
    pending = report_body(HEAD, "pending")
    harness = HistoryHarness(
        discussion_body=pending,
        extra_discussions=[historical_discussion],
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        assert await harness.make_client(http).begin_review(7, 3, HEAD, pending)

    assert harness.discussion["notes"][0]["body"] == pending
    assert not any(request.method == "POST" for request in harness.requests)


@pytest.mark.asyncio
async def test_incomplete_history_author_metadata_fails_closed_before_gate_write():
    old_report = report_body(OLD_HEAD, "failed")
    harness = HistoryHarness(
        current_sha=HEAD,
        discussion_body=old_report,
        malformed_note_author=True,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        with pytest.raises(GitLabCoverageError, match="invalid review history note"):
            await client.begin_review(7, 3, HEAD, report_body(HEAD, "pending"))

    assert harness.discussion["notes"][0]["body"] == old_report
    assert not any(
        request.method == "POST" and request.url.path.endswith("/merge_requests/3/notes")
        for request in harness.requests
    )


@pytest.mark.asyncio
async def test_lost_history_post_response_is_reconciled_without_duplicate_note():
    harness = HistoryHarness(
        current_sha=HEAD,
        discussion_body=report_body(OLD_HEAD, "failed"),
        lose_next_note_post_response=True,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(7, 3, HEAD, report_body(HEAD, "pending"))

    assert len(harness.history_notes) == 1
    assert (
        sum(
            request.method == "POST" and request.url.path.endswith("/merge_requests/3/notes")
            for request in harness.requests
        )
        == 1
    )


@pytest.mark.asyncio
async def test_lost_lease_prevents_archiving_old_report_before_new_review():
    old_report = report_body(OLD_HEAD, "failed")
    harness = HistoryHarness(current_sha=HEAD, discussion_body=old_report)
    pending = report_body(HEAD, "pending")

    def lost_lease() -> None:
        raise RuntimeError("lease lost")

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        with pytest.raises(RuntimeError, match="lease lost"):
            await client.begin_review(7, 3, HEAD, pending, lease_guard=lost_lease)

    assert not harness.history_notes
    assert harness.discussion["notes"][0]["body"] == old_report


@pytest.mark.asyncio
async def test_old_discussion_creation_time_is_not_inferred_as_report_time():
    old_report = report_body(OLD_HEAD, "failed")
    harness = HistoryHarness(
        current_sha=HEAD,
        discussion_body=old_report,
        discussion_created_at="2026-10-08T04:05:06Z",
    )
    pending = report_body(HEAD, "pending")

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(7, 3, HEAD, pending)

    snapshot_body = harness.history_notes[0]["body"]
    assert (
        "<summary>🕘 历史记录 · " + OLD_HEAD[:8] + " · 未知 · 🚫 未通过</summary>" in snapshot_body
    )
    assert "提交 `" + OLD_HEAD + "` · 归档时间 " in snapshot_body
    assert "模式 `unknown` · 模型 `未知` · 覆盖 `未知`" in snapshot_body
    history_post = next(
        index
        for index, request in enumerate(harness.requests)
        if request.method == "POST" and request.url.path.endswith("/merge_requests/3/notes")
    )
    discussion_update = next(
        index
        for index, request in enumerate(harness.requests)
        if request.method == "PUT" and request.url.path.endswith("/notes/11")
    )
    assert history_post < discussion_update
    assert harness.discussion["notes"][0]["body"] == pending


@pytest.mark.asyncio
async def test_same_sha_error_is_archived_before_begin_review_overwrites_it():
    harness = HistoryHarness(discussion_body=report_body(HEAD, "error"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        assert await harness.make_client(http).begin_review(
            7, 3, HEAD, report_body(HEAD, "pending")
        )
    assert len(harness.history_notes) == 1
    assert "❌ 审查中断" in harness.history_notes[0]["body"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "expected_badge", "unexpected_badge"),
    [
        ("semantic_incomplete", "⚠️ 存在未核实候选", "❌ 审查中断"),
        (None, "❌ 审查中断", "⚠️ 存在未核实候选"),
        ("invalid_model_schema", "❌ 审查中断", "⚠️ 存在未核实候选"),
    ],
)
async def test_error_history_badge_distinguishes_semantic_incomplete(
    reason: str | None,
    expected_badge: str,
    unexpected_badge: str,
) -> None:
    harness = HistoryHarness(discussion_body=report_body(HEAD, "error", reason=reason))
    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        assert await harness.make_client(http).begin_review(
            7, 3, HEAD, report_body(HEAD, "pending")
        )

    assert len(harness.history_notes) == 1
    body = harness.history_notes[0]["body"]
    assert f"{expected_badge}</summary>" in body
    assert unexpected_badge not in body


@pytest.mark.asyncio
async def test_report_metadata_time_and_task_identity_survive_retry_and_archival():
    from ai_reviewer.review import ReviewRequest, _append_history_metadata

    harness = HistoryHarness(discussion_body=report_body(HEAD, "pending"))
    calls = [{"model": "test-gpt-model"}]
    request = ReviewRequest(7, 3, HEAD, checkpoint_delivery_id="private-task-identity")
    first = _append_history_metadata(report_body(HEAD, "error"), "agent", calls, request)
    assert "private-task-identity" not in first
    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.publish_review(7, 3, HEAD, "error", first)
        retry = _append_history_metadata(report_body(HEAD, "error"), "agent", calls, request)
        assert await client.publish_review(7, 3, HEAD, "error", retry)
        assert await client.begin_review(7, 3, HEAD, report_body(HEAD, "pending"))
        assert len(harness.history_notes) == 1
        first_marker = _HISTORY_ENTRY.search(harness.history_notes[0]["body"])
        assert first_marker is not None
        first_identity = first_marker.group(0)
        second_request = ReviewRequest(7, 3, HEAD, checkpoint_delivery_id="another-task")
        second = _append_history_metadata(
            report_body(HEAD, "error"), "agent", calls, second_request
        )
        assert await client.publish_review(7, 3, HEAD, "error", second)
        assert await client.begin_review(7, 3, HEAD, report_body(HEAD, "pending"))
    assert len(harness.history_notes) == 1
    archived = harness.history_notes[0]["body"]
    markers = _HISTORY_ENTRY.findall(archived)
    assert len(markers) == 2
    assert markers[0] != first_identity
    assert markers[1] == first_identity
    assert re.search(
        r"<summary>🕘 历史记录 · [0-9a-f]{8} · \d{4}-\d{2}-\d{2} \d{2}:\d{2} · "
        r"❌ 审查中断</summary>",
        archived,
    )
    assert "模型 `test-gpt-model`" in archived
    assert "private-task-identity" not in archived


@pytest.mark.asyncio
async def test_history_log_accumulates_entries_in_reverse_chronological_order():
    shas = ["1" * 40, "2" * 40, "3" * 40, "4" * 40]
    statuses = ["passed", "conditional", "error"]
    report_names = ["第一轮报告。", "第二轮报告。", "第三轮报告。"]
    harness = HistoryHarness(
        current_sha=shas[1],
        discussion_body=report_body(shas[0], statuses[0], report_names[0]),
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        for index in range(1, 4):
            harness.current_sha = shas[index]
            harness.discussion["notes"][0]["body"] = report_body(
                shas[index - 1], statuses[index - 1], report_names[index - 1]
            )
            assert await client.begin_review(
                7,
                3,
                shas[index],
                report_body(shas[index], "pending", f"第{index + 1}轮待审。"),
            )

    assert len(harness.history_notes) == 1
    body = harness.history_log_notes[0]["body"]
    entries = history_entries(body)
    assert len(entries) == 3
    assert "提交 `" + shas[2] + "`" in entries[0]
    assert "❌ 审查中断" in entries[0]
    assert report_names[2] in entries[0]
    assert "提交 `" + shas[1] + "`" in entries[1]
    assert "⚠️ 部分文件未审" in entries[1]
    assert report_names[1] in entries[1]
    assert "提交 `" + shas[0] + "`" in entries[2]
    assert "✅ 通过" in entries[2]
    assert report_names[0] in entries[2]
    history_posts = [
        request
        for request in harness.requests
        if request.method == "POST" and request.url.path.endswith("/merge_requests/3/notes")
    ]
    history_puts = [
        request
        for request in harness.requests
        if request.method == "PUT"
        and re.fullmatch(r".*/merge_requests/3/notes/[0-9]+", request.url.path)
    ]
    assert len(history_posts) == 1
    assert len(history_puts) == 2


@pytest.mark.asyncio
async def test_lost_history_put_response_is_reconciled_without_duplicate_entry():
    shas = ["1" * 40, "2" * 40, "3" * 40]
    harness = HistoryHarness(
        current_sha=shas[1],
        discussion_body=report_body(shas[0], "passed", "第一轮报告。"),
        lose_next_note_put_response=True,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(
            7, 3, shas[1], report_body(shas[1], "pending", "第二轮待审。")
        )
        harness.current_sha = shas[2]
        old_report = report_body(shas[1], "failed", "第二轮报告。")
        harness.discussion["notes"][0]["body"] = old_report
        assert await client.begin_review(
            7, 3, shas[2], report_body(shas[2], "pending", "第三轮待审。")
        )
        # A retry for the same snapshot must reuse the scan-confirmed entry.
        harness.discussion["notes"][0]["body"] = old_report
        assert await client.begin_review(
            7, 3, shas[2], report_body(shas[2], "pending", "第三轮待审。")
        )

    assert len(harness.history_log_notes) == 1
    entries = history_entries(harness.history_log_notes[0]["body"])
    assert len(entries) == 2
    assert "提交 `" + shas[1] + "`" in entries[0]
    assert "提交 `" + shas[0] + "`" in entries[1]
    assert (
        sum(
            request.method == "POST" and request.url.path.endswith("/merge_requests/3/notes")
            for request in harness.requests
        )
        == 1
    )
    assert (
        sum(
            request.method == "PUT"
            and re.fullmatch(r".*/merge_requests/3/notes/[0-9]+", request.url.path) is not None
            for request in harness.requests
        )
        == 1
    )


@pytest.mark.asyncio
async def test_sha_change_during_history_log_put_fails_before_gate_update():
    shas = ["1" * 40, "2" * 40, "3" * 40]
    harness = HistoryHarness(
        current_sha=shas[1],
        discussion_body=report_body(shas[0], "failed", "第一轮报告。"),
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(
            7, 3, shas[1], report_body(shas[1], "pending", "第二轮待审。")
        )
        old_report = report_body(shas[1], "error", "第二轮报告。")
        harness.current_sha = shas[2]
        harness.discussion["notes"][0]["body"] = old_report
        harness.change_sha_after_history_put = "c" * 40
        with pytest.raises(GitLabCoverageError, match="changed after history write"):
            await client.begin_review(
                7, 3, shas[2], report_body(shas[2], "pending", "第三轮待审。")
            )

    assert harness.discussion["notes"][0]["body"] == old_report
    entries = history_entries(harness.history_log_notes[0]["body"])
    assert len(entries) == 2
    assert "提交 `" + shas[1] + "`" in entries[0]
    assert "提交 `" + shas[0] + "`" in entries[1]


@pytest.mark.asyncio
async def test_legacy_history_note_stays_unchanged_and_new_log_takes_over():
    shas = ["1" * 40, "2" * 40, "3" * 40, "4" * 40]
    old_report = report_body(shas[0], "failed", "旧式独立历史报告。")
    seed = HistoryHarness(current_sha=shas[1], discussion_body=old_report)
    async with httpx.AsyncClient(transport=httpx.MockTransport(seed.handler)) as http:
        assert await seed.make_client(http).begin_review(
            7, 3, shas[1], report_body(shas[1], "pending")
        )
    legacy_body = history_entries(seed.history_log_notes[0]["body"])[0]
    assert HISTORY_LOG_MARKER not in legacy_body

    harness = HistoryHarness(current_sha=shas[1], discussion_body=old_report)
    harness.notes.append({"id": 50, "body": legacy_body, "author": {"id": 42}})
    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        # The legacy entry still deduplicates the same archived report.
        assert await client.begin_review(
            7, 3, shas[1], report_body(shas[1], "pending", "第二轮待审。")
        )
        harness.current_sha = shas[2]
        harness.discussion["notes"][0]["body"] = report_body(shas[1], "passed", "第二轮报告。")
        assert await client.begin_review(
            7, 3, shas[2], report_body(shas[2], "pending", "第三轮待审。")
        )
        harness.current_sha = shas[3]
        harness.discussion["notes"][0]["body"] = report_body(shas[2], "error", "第三轮报告。")
        assert await client.begin_review(
            7, 3, shas[3], report_body(shas[3], "pending", "第四轮待审。")
        )

    assert harness.notes[0]["body"] == legacy_body
    assert len(harness.history_log_notes) == 1
    entries = history_entries(harness.history_log_notes[0]["body"])
    assert len(entries) == 2
    assert "提交 `" + shas[2] + "`" in entries[0]
    assert "提交 `" + shas[1] + "`" in entries[1]
    assert "旧式独立历史报告。" not in harness.history_log_notes[0]["body"]
    assert (
        sum(
            request.method == "POST" and request.url.path.endswith("/merge_requests/3/notes")
            for request in harness.requests
        )
        == 1
    )
    assert (
        sum(
            request.method == "PUT"
            and re.fullmatch(r".*/merge_requests/3/notes/[0-9]+", request.url.path) is not None
            for request in harness.requests
        )
        == 1
    )


@pytest.mark.asyncio
async def test_history_log_entry_limit_keeps_newest_and_single_truncation(
    monkeypatch,
):
    monkeypatch.setattr(
        "ai_reviewer.gitlab._MAX_HISTORY_LOG_ENTRIES",
        3,
        raising=False,
    )
    shas = [f"{index:040x}" for index in range(6)]
    harness = HistoryHarness(
        current_sha=shas[1],
        discussion_body=report_body(shas[0], "failed", "归档报告 0。"),
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        for index in range(1, 5):
            harness.current_sha = shas[index]
            harness.discussion["notes"][0]["body"] = report_body(
                shas[index - 1], "failed", f"归档报告 {index - 1}。"
            )
            assert await client.begin_review(7, 3, shas[index], report_body(shas[index], "pending"))
        harness.current_sha = shas[5]
        harness.discussion["notes"][0]["body"] = report_body(shas[4], "passed", "归档报告 4。")
        assert await client.begin_review(7, 3, shas[5], report_body(shas[5], "pending"))

    assert len(harness.history_log_notes) == 1
    body = harness.history_log_notes[0]["body"]
    entries = history_entries(body)
    assert len(entries) == 3
    assert "提交 `" + shas[4] + "`" in entries[0]
    assert "提交 `" + shas[3] + "`" in entries[1]
    assert "提交 `" + shas[2] + "`" in entries[2]
    assert "提交 `" + shas[0] + "`" not in body
    assert "提交 `" + shas[1] + "`" not in body
    assert body.count(HISTORY_LOG_TRUNCATED_MARKER) == 1
    assert (
        sum(
            request.method == "POST" and request.url.path.endswith("/merge_requests/3/notes")
            for request in harness.requests
        )
        == 1
    )
    assert (
        sum(
            request.method == "PUT"
            and re.fullmatch(r".*/merge_requests/3/notes/[0-9]+", request.url.path) is not None
            for request in harness.requests
        )
        == 4
    )


@pytest.mark.asyncio
async def test_history_log_char_limit_preserves_latest_and_one_truncation(monkeypatch):
    monkeypatch.setattr(
        "ai_reviewer.gitlab._MAX_HISTORY_LOG_CHARS",
        1_600,
        raising=False,
    )
    shas = [f"{index:040x}" for index in range(5)]
    harness = HistoryHarness(
        current_sha=shas[1],
        discussion_body=report_body(shas[0], "failed", "0" + "长" * 200),
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        for index in range(1, 4):
            harness.current_sha = shas[index]
            harness.discussion["notes"][0]["body"] = report_body(
                shas[index - 1], "failed", f"{index - 1}" + "长" * 200
            )
            assert await client.begin_review(7, 3, shas[index], report_body(shas[index], "pending"))
        before_extra = harness.history_log_notes[0]["body"]
        assert len(before_extra) <= 1_600
        assert before_extra.count(HISTORY_LOG_TRUNCATED_MARKER) == 1
        harness.current_sha = shas[4]
        harness.discussion["notes"][0]["body"] = report_body(shas[3], "passed", "3" + "长" * 200)
        assert await client.begin_review(7, 3, shas[4], report_body(shas[4], "pending"))

    body = harness.history_log_notes[0]["body"]
    entries = history_entries(body)
    assert len(body) <= 1_600
    assert len(entries) == 2
    assert "提交 `" + shas[3] + "`" in entries[0]
    assert "提交 `" + shas[2] + "`" in entries[1]
    assert "提交 `" + shas[0] + "`" not in body
    assert "提交 `" + shas[1] + "`" not in body
    assert body.count(HISTORY_LOG_TRUNCATED_MARKER) == 1


@pytest.mark.asyncio
async def test_history_log_rejects_oversized_first_entry_before_post(monkeypatch):
    shas = ["1" * 40, "2" * 40]
    report = report_body(shas[0], "failed", "首轮" + "长" * 200)
    probe = HistoryHarness(current_sha=shas[1], discussion_body=report)
    async with httpx.AsyncClient(transport=httpx.MockTransport(probe.handler)) as http:
        assert await probe.make_client(http).begin_review(
            7, 3, shas[1], report_body(shas[1], "pending")
        )
    entry = history_entries(probe.history_log_notes[0]["body"])[0]
    monkeypatch.setattr("ai_reviewer.gitlab._MAX_HISTORY_LOG_CHARS", len(entry) - 1)

    harness = HistoryHarness(current_sha=shas[1], discussion_body=report)
    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        with pytest.raises(GitLabCoverageError, match="review history log exceeds size limit"):
            await harness.make_client(http).begin_review(
                7, 3, shas[1], report_body(shas[1], "pending")
            )

    assert harness.notes == []
    assert harness.discussion["notes"][0]["body"] == report


@pytest.mark.asyncio
async def test_history_log_rejects_footer_overflow_before_put(monkeypatch):
    shas = ["1" * 40, "2" * 40, "3" * 40]
    harness = HistoryHarness(
        current_sha=shas[1],
        discussion_body=report_body(shas[0], "failed", "旧" + "长" * 200),
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(7, 3, shas[1], report_body(shas[1], "pending"))
        entry = history_entries(harness.history_log_notes[0]["body"])[0]
        original_log_body = harness.history_log_notes[0]["body"]
        new_report = report_body(shas[1], "failed", "新" + "长" * 200)
        harness.current_sha = shas[2]
        harness.discussion["notes"][0]["body"] = new_report
        limit = (
            len(HISTORY_LOG_MARKER)
            + len("\n\n")
            + len(entry)
            + len("\n\n")
            + len(HISTORY_LOG_TRUNCATED_FOOTER)
            - 1
        )
        monkeypatch.setattr("ai_reviewer.gitlab._MAX_HISTORY_LOG_CHARS", limit)
        with pytest.raises(GitLabCoverageError, match="review history log exceeds size limit"):
            await client.begin_review(7, 3, shas[2], report_body(shas[2], "pending"))

    assert (
        sum(
            request.method == "PUT"
            and re.fullmatch(r".*/merge_requests/3/notes/[0-9]+", request.url.path) is not None
            for request in harness.requests
        )
        == 0
    )
    assert harness.discussion["notes"][0]["body"] == new_report
    assert harness.history_log_notes[0]["body"] == original_log_body


@pytest.mark.asyncio
async def test_concurrent_history_log_change_fails_before_put():
    shas = ["1" * 40, "2" * 40, "3" * 40]
    harness = HistoryHarness(
        current_sha=shas[1],
        discussion_body=report_body(shas[0], "failed", "第一轮报告。"),
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(7, 3, shas[1], report_body(shas[1], "pending"))
        log_note = harness.history_log_notes[0]
        concurrent_body = (
            str(log_note["body"])
            + "\n\n<!-- gitlab-ai-review-history:v1 id="
            + "d" * 64
            + " -->\n\n<details>\n<summary>并发归档</summary>\n\n并发写入。\n\n</details>"
        )
        new_report = report_body(shas[1], "failed", "第二轮报告。")
        harness.current_sha = shas[2]
        harness.discussion["notes"][0]["body"] = new_report

        def inject_concurrent_update() -> None:
            log_note["body"] = concurrent_body

        harness.on_merge_request_get = inject_concurrent_update
        with pytest.raises(GitLabCoverageError, match="review history log changed before update"):
            await client.begin_review(7, 3, shas[2], report_body(shas[2], "pending"))

    assert log_note["body"] == concurrent_body
    assert harness.discussion["notes"][0]["body"] == new_report
    assert (
        sum(
            request.method == "PUT"
            and re.fullmatch(r".*/merge_requests/3/notes/[0-9]+", request.url.path) is not None
            for request in harness.requests
        )
        == 0
    )


@pytest.mark.asyncio
async def test_concurrent_same_snapshot_archive_makes_put_idempotent():
    shas = ["1" * 40, "2" * 40, "3" * 40]
    harness = HistoryHarness(
        current_sha=shas[1],
        discussion_body=report_body(shas[0], "failed", "第一轮报告。"),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(7, 3, shas[1], report_body(shas[1], "pending"))

        probe = HistoryHarness(
            current_sha=shas[2],
            discussion_body=report_body(shas[1], "failed", "第二轮报告。"),
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(probe.handler)) as probe_http:
            assert await probe.make_client(probe_http).begin_review(
                7, 3, shas[2], report_body(shas[2], "pending")
            )
        concurrent_entry = history_entries(probe.history_log_notes[0]["body"])[0]

        log_note = harness.history_log_notes[0]
        concurrent_body = str(log_note["body"]) + "\n\n" + concurrent_entry
        old_report = report_body(shas[1], "failed", "第二轮报告。")
        harness.current_sha = shas[2]
        harness.discussion["notes"][0]["body"] = old_report

        def inject_same_archive() -> None:
            log_note["body"] = concurrent_body

        harness.on_merge_request_get = inject_same_archive
        pending = report_body(shas[2], "pending")
        assert await client.begin_review(7, 3, shas[2], pending)

    assert log_note["body"] == concurrent_body
    assert harness.discussion["notes"][0]["body"] == pending
    assert len(harness.history_log_notes) == 1
    assert (
        sum(
            request.method == "PUT"
            and re.fullmatch(r".*/merge_requests/3/notes/[0-9]+", request.url.path) is not None
            for request in harness.requests
        )
        == 0
    )


@pytest.mark.asyncio
async def test_history_log_marker_is_ignored_when_finding_review_gate():
    harness = HistoryHarness(discussion_body=report_body(HEAD, "pending"))
    payload = {
        "id": "history-log-entry",
        "individual_note": False,
        "notes": [
            {
                "id": 90,
                "body": "\n".join(
                    [
                        "<!-- gitlab-ai-reviewer:v1 -->",
                        HISTORY_LOG_MARKER,
                        "<!-- gitlab-ai-review-result:v1 status=failed -->",
                        "<!-- gitlab-ai-review sha:" + OLD_HEAD + " -->",
                    ]
                ),
                "author": {"id": 42},
                "resolvable": True,
                "resolved": False,
                "resolved_by": None,
            }
        ],
    }

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        assert harness.make_client(http)._parse_review_discussion(payload) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        BASE_URL + "/mr/3\n/merge",
        "https://evil.test/mr/3",
        BASE_URL + "/mr/3[click](https://evil.test)",
    ],
)
async def test_history_link_never_renders_untrusted_url_as_markdown_or_quick_action(url):
    old_report = report_body(OLD_HEAD, "conditional")
    harness = HistoryHarness(current_sha=HEAD, discussion_body=old_report, web_url=url)
    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        assert await harness.make_client(http).begin_review(
            7, 3, HEAD, report_body(HEAD, "pending")
        )
    body = harness.history_notes[0]["body"]
    assert "\n/merge" not in body
    assert "[click]" not in body
    assert "https://evil.test" not in body


@pytest.mark.asyncio
async def test_unresolved_passed_gate_is_not_snapshotted_or_changed():
    passed = report_body(HEAD, "passed")
    harness = HistoryHarness(discussion_body=passed)

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert not await client.publish_review(7, 3, HEAD, "passed", passed)

    assert not harness.history_notes
    assert harness.discussion["notes"][0]["body"] == passed
    assert harness.discussion["notes"][0]["resolved"] is False
    assert not any(
        request.method == "PUT" and request.url.path.endswith("/notes/11")
        for request in harness.requests
    )


@pytest.mark.asyncio
async def test_sha_change_during_history_post_fails_before_gate_update():
    old_report = report_body(OLD_HEAD, "failed")
    harness = HistoryHarness(
        current_sha=HEAD,
        discussion_body=old_report,
        change_sha_after_history_post="c" * 40,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        with pytest.raises(GitLabCoverageError, match="changed after history write"):
            await client.begin_review(7, 3, HEAD, report_body(HEAD, "pending"))

    assert len(harness.history_notes) == 1
    assert harness.discussion["notes"][0]["body"] == old_report


def test_history_safe_markdown_allows_only_reviewer_fixed_details_tags():
    report = "\n".join(
        [
            "<details>",
            "<summary>审查明细</summary>",
            "<summary>审查明细（2/3 文件）</summary>",  # noqa: RUF001
            "<summary>查看未审文件列表</summary>",
            "<summary>审查详情（覆盖、取证、模型调用）</summary>",  # noqa: RUF001
            "<summary>查看受影响文件</summary>",
            "<summary>恶意摘要</summary>",
            "<script>alert(1)</script>",
            "</details>",
        ]
    )

    safe = _history_safe_markdown(report)

    for allowed in (
        "<details>",
        "</details>",
        "<summary>审查明细</summary>",
        "<summary>审查明细（2/3 文件）</summary>",  # noqa: RUF001
        "<summary>查看未审文件列表</summary>",
    ):
        assert allowed in safe
    assert "&lt;summary&gt;审查详情（覆盖、取证、模型调用）&lt;/summary&gt;" in safe  # noqa: RUF001
    assert "&lt;summary&gt;查看受影响文件&lt;/summary&gt;" in safe
    assert "&lt;summary&gt;恶意摘要&lt;/summary&gt;" in safe
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in safe


@pytest.mark.asyncio
async def test_history_snapshot_uses_one_line_summary_and_nested_details():
    report = "\n".join(
        [
            "<!-- gitlab-ai-reviewer:v1 -->",
            "<!-- gitlab-ai-review-result:v1 status=error findings=0 coverage=partial -->",
            "<!-- gitlab-ai-review sha:" + HEAD + " -->",
            "## AI Review · ⚠️ 需要人工确认",
            "**发现问题：0**",
            "<details>",
            "<summary>审查明细</summary>",
            "",
            "### 覆盖范围不完整",
            "<details>",
            "<summary>查看未审文件列表</summary>",
            "",
            "- src/a.py",
            "",
            "</details>",
            "",
            "</details>",
            "<script>alert(1)</script>",
            "/merge",
            "@all",
        ]
    )
    harness = HistoryHarness(discussion_body=report)

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(7, 3, HEAD, report_body(HEAD, "pending"))

    body = harness.history_notes[0]["body"]
    summary_lines = [line for line in body.splitlines() if line.startswith("<summary>🕘 历史记录")]
    assert len(summary_lines) == 1
    assert HEAD[:8] in summary_lines[0]
    assert "❌ 审查中断" in summary_lines[0]
    metadata_line = next(line for line in body.splitlines() if line.startswith("提交 `"))
    assert "[原 Discussion](" in metadata_line
    assert metadata_line.startswith("提交 `" + HEAD + "` · 归档时间 ")
    assert "模式 `unknown` · 模型 `未知` · 覆盖 `partial`" in metadata_line
    # The outer wrapper and the inner disclosure both keep a blank line after
    # <summary> so GitLab renders Markdown inside the collapsed block.
    assert "<details>\n<summary>🕘 历史记录 · " in body
    assert "<details>\n<summary>审查明细</summary>\n\n" in body
    assert "<details>\n<summary>查看未审文件列表</summary>\n\n" in body
    assert "&lt;details&gt;" not in body
    assert body.count("<details>") == body.count("</details>")
    # Untrusted HTML, quick actions and mentions remain neutralized.
    assert "<script>" not in body
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body
    assert "\n/merge" not in body
    assert "&#47;merge" in body
    assert "@all" not in body
    assert "&#64;all" in body


@pytest.mark.asyncio
async def test_untrusted_fields_cannot_inject_details_or_summary_into_history():
    from test_review import FakeGitLab, FakeModel, build_coordinator

    from ai_reviewer.diffing import DiffFile
    from ai_reviewer.review import ReviewRequest

    tag = "</details>"
    summary_tag = "<summary>历史报告正文</summary>"
    backtick = "`evil`"
    entity = "&#95;"
    link = "[click](https://evil.example/x)"
    payload = f"{tag}\n{summary_tag} {backtick} {entity} /merge @all {link}"
    sensitive_path = f"secrets/token={tag}\n{summary_tag}{backtick}{entity}@all/merge{link}.txt"
    gitlab = FakeGitLab(
        current_sha=HEAD,
        diffs=[
            DiffFile(path="src/a.py", diff="@@ -0,0 +1 @@\n+safe\n"),
            DiffFile(path=sensitive_path, diff="@@ -0,0 +1 @@\n+secret\n"),
        ],
    )
    model = FakeModel(
        response=json.dumps(
            {
                "summary": f"恶意摘要 {payload}",
                "findings": [
                    {
                        "severity": "P2",
                        "path": "src/a.py",
                        "line": 1,
                        "line_type": "added",
                        "title": f"恶意标题 {payload}",
                        "body": f"恶意建议 {payload}",
                        "confidence": 0.95,
                    }
                ],
            }
        )
    )

    await build_coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))
    report = gitlab.notes[-1]

    assert "status=conditional findings=1 coverage=partial" in report
    assert "&lt;/details&gt;" in report
    assert "&lt;summary&gt;历史报告正文&lt;/summary&gt;" in report
    assert "\n<summary>历史报告正文</summary>" not in report
    assert "&amp;#95;" in report
    assert "@\u200ball" in report
    assert "@all" not in report
    assert "https://evil.example" not in report

    harness = HistoryHarness(current_sha="c" * 40, discussion_body=report)
    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(7, 3, "c" * 40, report_body("c" * 40, "pending"))

    note = next(item["body"] for item in harness.history_notes if "恶意摘要" in item["body"])
    lines = [line.strip() for line in note.splitlines()]
    assert [line for line in lines if line == "<details>"] == ["<details>", "<details>"]
    assert [line for line in lines if line == "</details>"] == ["</details>", "</details>"]
    summaries = [line for line in lines if line.startswith("<summary>")]
    assert summaries[0].startswith("<summary>🕘 历史记录 · ")
    assert summaries[1] == "<summary>审查明细（1/1 文件）</summary>"  # noqa: RUF001
    assert "&lt;/details&gt;" in note
    assert "&lt;summary&gt;历史报告正文&lt;/summary&gt;" in note
    assert "\n/merge" not in note
    assert "@all" not in note
    assert "https://evil.example" not in note
    assert "&#96;" not in note
    assert "&#95;" not in note
    assert "&amp;#95;" in note


@pytest.mark.asyncio
async def test_history_finding_count_comes_from_result_marker():
    report = "\n".join(
        [
            "<!-- gitlab-ai-reviewer:v1 -->",
            "<!-- gitlab-ai-review-result:v1 status=failed findings=3 coverage=complete -->",
            "<!-- gitlab-ai-review sha:" + HEAD + " -->",
            "历史报告正文。",
        ]
    )
    harness = HistoryHarness(current_sha="c" * 40, discussion_body=report)

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        assert await harness.make_client(http).begin_review(
            7, 3, "c" * 40, report_body("c" * 40, "pending")
        )

    summary = next(
        line
        for line in harness.history_notes[0]["body"].splitlines()
        if line.startswith("<summary>🕘 历史记录")
    )
    assert "🚫 3 个问题" in summary


@pytest.mark.asyncio
async def test_history_finding_count_ignores_legacy_report_line():
    report = "\n".join(
        [
            "<!-- gitlab-ai-reviewer:v1 -->",
            "<!-- gitlab-ai-review-result:v1 status=conditional -->",
            "<!-- gitlab-ai-review sha:" + HEAD + " -->",
            "**发现问题：2**",
            "历史报告正文。",
        ]
    )
    harness = HistoryHarness(current_sha="c" * 40, discussion_body=report)

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        assert await harness.make_client(http).begin_review(
            7, 3, "c" * 40, report_body("c" * 40, "pending")
        )

    summary = next(
        line
        for line in harness.history_notes[0]["body"].splitlines()
        if line.startswith("<summary>🕘 历史记录")
    )
    assert "⚠️ 部分文件未审" in summary
    assert "2 个问题" not in summary
    assert "历史报告正文。" in harness.history_notes[0]["body"]


@pytest.mark.asyncio
async def test_first_final_publish_does_not_create_a_history_note():
    harness = HistoryHarness(discussion_body=report_body(HEAD, "pending"))
    final = report_body(HEAD, "passed")

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        assert await harness.make_client(http).publish_review(7, 3, HEAD, "passed", final)

    assert harness.history_notes == []
    assert harness.discussion["notes"][0]["body"] == final


@pytest.mark.asyncio
async def test_new_commit_archives_existing_final_report_as_single_line_capsule():
    old_report = report_body(OLD_HEAD, "failed")
    harness = HistoryHarness(current_sha=HEAD, discussion_body=old_report)

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        assert await harness.make_client(http).begin_review(
            7, 3, HEAD, report_body(HEAD, "pending")
        )

    assert len(harness.history_notes) == 1
    body = harness.history_notes[0]["body"]
    assert "## AI Review 历史快照" not in body
    assert "当前门禁状态以主 Discussion 为准" not in body
    assert "<summary>🕘 历史记录 · " + OLD_HEAD[:8] + " · 未知 · 🚫 未通过</summary>" in body
    assert "提交 `" + OLD_HEAD + "` · 归档时间 " in body
    assert "模式 `unknown` · 模型 `未知` · 覆盖 `未知`" in body
    assert "\n\n---\n\n" in body


@pytest.mark.asyncio
async def test_no_reviewable_diff_history_badge_is_skip_not_partial():
    report = "\n".join(
        [
            "<!-- gitlab-ai-reviewer:v1 -->",
            "<!-- gitlab-ai-review-result:v1 status=conditional findings=0 coverage=none "
            "reason=no_reviewable_diff -->",
            "<!-- gitlab-ai-review sha:" + OLD_HEAD + " -->",
            "跳过自动审查。",
        ]
    )
    harness = HistoryHarness(discussion_body=report)

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        assert await harness.make_client(http).begin_review(
            7, 3, HEAD, report_body(HEAD, "pending")
        )

    assert "⚪ 跳过自动审查" in harness.history_notes[0]["body"]
    assert "⚠️ 部分文件未审" not in harness.history_notes[0]["body"]


def test_diff_mode_is_parsed_from_report_metadata():
    metadata = _REPORT_META.search(
        "<!-- gitlab-ai-review-meta:v2 mode=diff models=test-gpt-model task="
        + "b" * 64
        + " time=2026-01-02T03:04:05+00:00 -->"
    )
    assert metadata is not None
    assert metadata.group(1) == "diff"
    assert metadata.group(2) == "test-gpt-model"
    assert metadata.group(3) == "b" * 64


@pytest.mark.asyncio
async def test_diff_report_is_archived_with_identity_time_and_no_duplicate():
    metadata = (
        "<!-- gitlab-ai-review-meta:v2 mode=diff models=test-gpt-model task="
        + "b" * 64
        + " time=2026-01-02T03:04:05+00:00 -->"
    )
    old_report = report_body(OLD_HEAD, "failed") + "\n\n" + metadata
    harness = HistoryHarness(current_sha=HEAD, discussion_body=old_report)
    pending = report_body(HEAD, "pending")

    async with httpx.AsyncClient(transport=httpx.MockTransport(harness.handler)) as http:
        client = harness.make_client(http)
        assert await client.begin_review(7, 3, HEAD, pending)
        assert await client.begin_review(7, 3, HEAD, pending)

    assert len(harness.history_notes) == 1
    body = harness.history_notes[0]["body"]
    assert "<!-- gitlab-ai-review-history:v1 id=" in body
    assert "模式 `diff`" in body
    assert "模型 `test-gpt-model`" in body
    assert "2026-01-02" in body and "+08:00" in body
