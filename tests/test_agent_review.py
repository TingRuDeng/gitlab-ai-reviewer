import asyncio
import hashlib
import json
import logging
import sqlite3

import httpx
import pytest
from test_agent_model import tool_events
from test_claude_messages import Chunks, frame, reviewer, stream_events
from test_evidence import HEAD, client_for, file_payload
from test_review import FakeGitLab
from test_worker import event_payload

from ai_reviewer.diffing import DiffFile, DiffLimits
from ai_reviewer.evidence import EvidenceError
from ai_reviewer.gitlab import RepositoryFile, RepositoryPage
from ai_reviewer.model import AgentToolCall, AgentTurn
from ai_reviewer.queue import SQLiteQueue
from ai_reviewer.review import (
    AgentContextCheck,
    Finding,
    ReviewCoordinator,
    ReviewRequest,
    _absence_claim_type,
    _mark_last_call_error,
    _validate_absence_claim,
)
from ai_reviewer.worker import ReviewWorker

FINDING = {
    "severity": "P2",
    "path": "caller.ts",
    "line": 1,
    "line_type": "added",
    "title": "后台等待没有处理拒绝",
    "body": "服务会传播初始化异常；后台调用没有 catch，造成未处理拒绝。应处理调用失败。",
    "confidence": 0.95,
}
DIFF = DiffFile("caller.ts", "@@ -0,0 +1 @@\n+service.whenInitialized().then(render);\n")


class EvidenceGitLab(FakeGitLab):
    def __init__(self, http):
        super().__init__(HEAD, [DIFF])
        self.client = client_for(http)

    async def get_repository_file(self, project_id, path, ref):
        return await self.client.get_repository_file(project_id, path, ref)

    async def search_repository_code(self, project_id, query, ref, *, page):
        return RepositoryPage(
            (
                {"path": "src/service.py", "type": "blob"},
                {"path": "tests/contract.ts", "type": "blob"},
            ),
            None,
        )

    async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
        return RepositoryPage(
            (
                {"path": "src/service.py", "type": "blob"},
                {"path": "tests/contract.ts", "type": "blob"},
            ),
            None,
        )


def coordinator(gitlab, model, **options):
    return ReviewCoordinator(
        gitlab,
        model,
        options.pop("limits", DiffLimits(100, 20000, 120000, 10, 64)),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev"}),
        review_mode="agent",
        **options,
    )


def calls_for(paths):
    events = [stream_events()[0]]
    for index, path in enumerate(paths):
        events.extend(
            [
                frame(
                    "content_block_start",
                    index=index,
                    content_block={
                        "type": "tool_use",
                        "id": f"read-{index}",
                        "name": "read_file",
                        "input": {},
                    },
                ),
                frame(
                    "content_block_delta",
                    index=index,
                    delta={
                        "type": "input_json_delta",
                        "partial_json": json.dumps(
                            {
                                "side": "head",
                                "path": path,
                                "start_line": 1,
                                "end_line": 20,
                            }
                        ),
                    },
                ),
                frame("content_block_stop", index=index),
            ]
        )
    return [
        *events,
        frame("message_delta", delta={"stop_reason": "tool_use"}),
        frame("message_stop"),
    ]


def response(findings, evidence_ids):
    return stream_events(
        json.dumps(
            {
                "summary": "调整后台初始化等待。",
                "findings": [
                    {
                        **finding,
                        "evidence_ids": evidence_ids,
                        "context_check_ids": [],
                    }
                    for finding in findings
                ],
                "context_checks": [],
                "candidate_decisions": [],
            }
        )
    )


@pytest.mark.parametrize("tool_name", ["search_code", "list_files"])
async def test_agent_locator_without_source_read_is_evidence_incomplete(tool_name):
    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        if len(json.loads(request.content)["messages"]) == 1:
            args = {"side": "head", "page": 1}
            args["query" if tool_name == "search_code" else "path"] = "service"
            return httpx.Response(
                200,
                stream=Chunks(tool_events(name=tool_name, raw=json.dumps(args), thinking=False)),
            )
        return httpx.Response(200, stream=Chunks(response([], [])))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))
    assert result.gate_status == "error"
    assert "未能读全关联代码" in gitlab.published[-1][1]


async def test_agent_search_implementation_read_allows_ignoring_incidental_tests():
    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        messages = json.loads(request.content)["messages"]
        if len(messages) == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="search_code",
                        raw=json.dumps({"side": "head", "query": "service", "page": 1}),
                        thinking=False,
                    ),
                ),
            )
        if len(messages) == 3:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="read_file",
                        raw=json.dumps(
                            {
                                "side": "head",
                                "path": "src/service.py",
                                "start_line": 1,
                                "end_line": 5,
                            }
                        ),
                        thinking=False,
                        tool_id="read-service",
                    )
                ),
            )
        return httpx.Response(200, stream=Chunks(response([], [])))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))
    assert result.gate_status == "passed"
    report = gitlab.published[-1][1]
    assert "findings=0" in report
    # 偶然命中的测试路径只进入披露，不阻塞搜索定位的收尾。
    assert "evidence=partial" in report


async def test_agent_directory_with_same_sha_unrelated_read_is_partial():
    def handle(request):
        if request.method == "GET":
            path = request.url.path.split("/repository/files/", 1)[1]
            return httpx.Response(200, json=file_payload(path=path))
        messages = json.loads(request.content)["messages"]
        if len(messages) == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="list_files",
                        raw=json.dumps({"side": "head", "path": "src", "page": 1}),
                        thinking=False,
                    ),
                ),
            )
        if len(messages) == 3:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="read_file",
                        raw=json.dumps(
                            {
                                "side": "head",
                                "path": "caller.ts",
                                "start_line": 1,
                                "end_line": 5,
                            }
                        ),
                        thinking=False,
                        tool_id="read-service",
                    )
                ),
            )
        return httpx.Response(200, stream=Chunks(response([], [])))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))
    assert result.gate_status == "passed"
    report = gitlab.published[-1][1]
    assert "findings=0" in report
    assert "evidence=partial" in report
    assert "evidence_incomplete" not in report


async def test_agent_directory_without_source_read_remains_hard_blocking():
    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        messages = json.loads(request.content)["messages"]
        if len(messages) == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="list_files",
                        raw=json.dumps({"side": "head", "path": "src", "page": 1}),
                        thinking=False,
                    ),
                ),
            )
        return httpx.Response(200, stream=Chunks(response([], [])))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))
    assert result.gate_status == "error"
    assert "未能读全关联代码" in gitlab.published[-1][1]


class PagedDirectoryGitLab(EvidenceGitLab):
    def __init__(self, http):
        super().__init__(http)

    async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
        return RepositoryPage((), 2 if page == 1 else None)


def _tool_result_completion(request):
    messages = json.loads(request.content)["messages"]
    return json.loads(messages[-1]["content"][0]["content"])["evidence_completion"]


async def test_agent_pending_directory_page_can_continue_within_remaining_turns():
    turn_calls = 0
    pending_feedback = None

    def handle(request):
        nonlocal turn_calls, pending_feedback
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        turn_calls += 1
        if turn_calls == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="list_files",
                        raw=json.dumps({"side": "head", "path": "src", "page": 1}),
                        thinking=False,
                    ),
                ),
            )
        if turn_calls == 2:
            pending_feedback = _tool_result_completion(request)["pending_directory_pages"]
            return httpx.Response(200, stream=Chunks(response([], [])))
        if turn_calls == 3:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="list_files",
                        raw=json.dumps({"side": "head", "path": "src", "page": 2}),
                        thinking=False,
                        tool_id="list-page-2",
                    ),
                ),
            )
        return httpx.Response(200, stream=Chunks(response([], [])))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = PagedDirectoryGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))
    assert pending_feedback == [{"side": "head", "path": "src", "recursive": False, "page": 2}]
    assert result.gate_status == "passed"
    assert turn_calls == 4


async def test_agent_pending_directory_page_fails_closed_on_last_round():
    turn_calls = 0
    pending_feedback = None

    def handle(request):
        nonlocal turn_calls, pending_feedback
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        turn_calls += 1
        if turn_calls == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="list_files",
                        raw=json.dumps({"side": "head", "path": "src", "page": 1}),
                        thinking=False,
                    ),
                ),
            )
        if turn_calls == 2:
            pending_feedback = _tool_result_completion(request)["pending_directory_pages"]
        return httpx.Response(200, stream=Chunks(response([], [])))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = PagedDirectoryGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))
    assert pending_feedback == [{"side": "head", "path": "src", "recursive": False, "page": 2}]
    assert result.gate_status == "error"
    assert "evidence_page_incomplete" in gitlab.published[-1][1]
    assert turn_calls == 3


async def test_incomplete_terminal_can_finish_evidence_within_remaining_turns(tmp_path):
    calls = 0

    def handle(request):
        nonlocal calls
        if request.method == "GET":
            path = request.url.path.split("/repository/files/", 1)[1]
            return httpx.Response(200, json=file_payload(path=path))
        calls += 1
        if calls == 1:
            events = tool_events(
                name="search_code",
                raw=json.dumps({"side": "head", "query": "ready", "page": 1}),
            )
        elif calls == 3:
            messages = json.loads(request.content)["messages"]
            assert "evidence_incomplete" in messages[-1]["content"]
            feedback = json.loads(messages[-1]["content"])
            assert feedback["unread_groups"] == [
                {
                    "side": "head",
                    "kind": "search",
                    "paths": ["src/service.py", "tests/contract.ts"],
                },
            ]
            assert feedback["pending_directory_pages"] == []
            events = calls_for(["src/service.py", "tests/contract.ts"])
        else:
            events = response([], [])
        return httpx.Response(200, stream=Chunks(events))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        queue = SQLiteQueue(tmp_path / "completed-evidence.db")
        worker = ReviewWorker(
            queue,
            coordinator(gitlab, reviewer(http), checkpoint_store=queue),
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=1,
            max_review_model_calls=64,
        )
        for delivery in ("original", "recovered"):
            queue.enqueue(delivery, event_payload())
            assert await worker.run_once() == "processed"
            assert gitlab.published[-1][0] == "passed"
        with sqlite3.connect(tmp_path / "completed-evidence.db") as db:
            assert db.execute("SELECT model_calls FROM review_budgets").fetchone()[0] == 4
    assert calls == 4


@pytest.mark.parametrize("propagates", [False, True])
async def test_cross_file_contract_uses_repository_and_worker_ledger(tmp_path, caplog, propagates):
    model_calls, file_calls = [], []
    content = (
        b"whenInitialized() { return this.afterInited(); }\n"
        if propagates
        else b"whenInitialized() { return this.afterInited().catch(() => this.waitForRetry()); }\n"
    )

    def handle(request):
        if request.method == "GET":
            file_calls.append(request)
            path = request.url.path.split("/repository/files/", 1)[1]
            body = (
                content
                if path == "src/service.py"
                else b"it('handles retry contract', () => verifyContract());\n"
            )
            return httpx.Response(200, json=file_payload(path, HEAD, body))
        model_calls.append(json.loads(request.content))
        messages = model_calls[-1]["messages"]
        prompt = json.loads(messages[0]["content"])
        if len(messages) == 1:
            events = calls_for(
                ["src/service.py", "tests/contract.ts"]
                if prompt["stage"] == "initial"
                else ["tests/counter.ts"]
            )
        else:
            results = [json.loads(block["content"]) for block in messages[-1]["content"]]
            if prompt["stage"] == "initial":
                assert "whenInitialized" in results[0]["content"]
                assert "verifyContract" in results[1]["content"]
            ids = [result["evidence_id"] for result in results]
            if prompt["stage"] == "semantic":
                candidate_id = prompt["candidate_review"][0]["candidate_id"]
                events = stream_events(
                    json.dumps(
                        {
                            "summary": "语义复核完成。",
                            "findings": [],
                            "context_checks": [],
                            "candidate_decisions": [
                                {
                                    "candidate_id": candidate_id,
                                    "decision": "keep",
                                    "evidence_ids": ids,
                                    "context_check_ids": [],
                                }
                            ],
                        }
                    )
                )
            else:
                events = response([FINDING] if propagates else [], ids)
        return httpx.Response(200, stream=Chunks(events))

    queue = SQLiteQueue(tmp_path / "agent.db")
    queue.enqueue("agent-test", event_payload())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        runner = coordinator(gitlab, reviewer(http), checkpoint_store=queue)
        worker = ReviewWorker(
            queue,
            runner,
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=1,
            max_review_model_calls=64,
        )
        with caplog.at_level(logging.INFO):
            assert await worker.run_once() == "processed"
    assert gitlab.published[-1][0] == ("conditional" if propagates else "passed")
    assert f"findings={1 if propagates else 0}" in gitlab.published[-1][1]
    assert "coverage=complete" in gitlab.published[-1][1]
    assert len(model_calls) == (4 if propagates else 2)
    assert len(file_calls) == (3 if propagates else 2)
    with sqlite3.connect(tmp_path / "agent.db") as db:
        count = db.execute("SELECT model_calls FROM review_budgets").fetchone()[0]
        payloads = db.execute("SELECT result_json FROM review_checkpoints").fetchall()
    assert count == len(model_calls)
    assert payloads
    checkpoint = json.loads(payloads[0][0])
    assert checkpoint["evidence_metadata"]
    assert checkpoint["agent_calls"]["initial"] == 2
    assert checkpoint["channel_calls"][0]["model"] == "claude-opus-5"
    assert content.decode().strip() not in json.dumps(checkpoint)
    assert "verifyContract" not in caplog.text
    if propagates:
        semantic = json.loads(model_calls[2]["messages"][0]["content"])
        assert semantic["stage"] == "semantic"
        assert semantic["candidate_review"][0]["finding"] == FINDING


@pytest.mark.parametrize("corruption", ["missing", "count", "model"])
async def test_single_channel_agent_checkpoint_requires_valid_model_attribution(
    tmp_path, corruption
):
    model_calls = 0

    def handle(request):
        nonlocal model_calls
        model_calls += 1
        return httpx.Response(200, stream=Chunks(response([], [])))

    database = tmp_path / f"single-channel-{corruption}.db"
    queue = SQLiteQueue(database)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        runner = coordinator(gitlab, reviewer(http), checkpoint_store=queue)
        worker = ReviewWorker(
            queue,
            runner,
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=1,
            max_review_model_calls=64,
        )
        queue.enqueue("first", event_payload())
        assert await worker.run_once(now=100) == "processed"
        with sqlite3.connect(database) as db:
            checkpoint = json.loads(
                db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0]
            )
            if corruption == "missing":
                checkpoint.pop("channel_calls", None)
            elif corruption == "count":
                checkpoint["channel_calls"] = []
            else:
                checkpoint["channel_calls"] = [
                    {
                        "channel": "default",
                        "model": "private-corrupted-secret",
                        "fingerprint": "single-channel",
                        "stage": "initial",
                        "batch": 0,
                        "error_code": None,
                    }
                ]
            db.execute(
                "UPDATE review_checkpoints SET result_json = ?",
                (json.dumps(checkpoint),),
            )
        queue.enqueue("second", event_payload())
        assert await worker.run_once(now=101) == "processed"

    assert model_calls == 1
    assert gitlab.published[-1][0] == "error"
    assert "invalid_channel_checkpoint" in gitlab.published[-1][1]
    assert "private-corrupted-secret" not in gitlab.published[-1][1]
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT model_calls FROM review_budgets").fetchone()[0] == 1


@pytest.mark.parametrize("defect_present", [False, True])
async def test_cross_batch_implementation_tail_is_verified_before_absence_claim(defect_present):
    source = (
        b"def provision():\n    publish_task()\n    return request_id\n"
        if not defect_present
        else b"def provision():\n    publish_task()\n"
    )
    diff = "@@ -1,0 +1,12 @@\n" + "".join(f"+line{index}\n" for index in range(1, 13))
    model_requests = []

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=file_payload("src/service.py", HEAD, source))
        payload = json.loads(request.content)
        model_requests.append(payload)
        prompt = json.loads(payload["messages"][0]["content"])
        if prompt["stage"] == "initial" and len(payload["messages"]) == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        raw=json.dumps(
                            {
                                "side": "head",
                                "path": "src/service.py",
                                "start_line": 1,
                                "end_line": 20,
                            }
                        )
                    )
                ),
            )
        if prompt["stage"] == "initial" and isinstance(payload["messages"][-1]["content"], list):
            evidence = json.loads(payload["messages"][-1]["content"][0]["content"])
            finding = {
                **FINDING,
                "path": "src/service.py",
                "line": int(prompt["diff"].split("@@", 2)[1].split("+")[1].split(",", 1)[0]),
                "title": "预配没有返回请求 ID",
                "body": "代码没有返回请求 ID，调用方无法继续处理。",
                "evidence_ids": [evidence["evidence_id"]],
                "context_check_ids": ["check:0123456789ab"],
            }
            return httpx.Response(
                200,
                stream=Chunks(
                    stream_events(
                        json.dumps(
                            {
                                "summary": "检查预配实现。",
                                "findings": [finding],
                                "context_checks": [
                                    {
                                        "check_id": "check:0123456789ab",
                                        "check_type": "implementation",
                                        "scope": "src/service.py",
                                        "status": "complete",
                                        "evidence_ids": [evidence["evidence_id"]],
                                    }
                                ],
                                "candidate_decisions": [],
                            }
                        )
                    )
                ),
            )
        candidate = prompt["candidate_review"][0]["candidate_id"]
        source_evidence = next(
            item for item in prompt["source_evidence"] if item["evidence_id"].startswith("source:")
        )
        decision = "keep" if defect_present else "exclude"
        return httpx.Response(
            200,
            stream=Chunks(
                stream_events(
                    json.dumps(
                        {
                            "summary": "复核固定候选。",
                            "findings": [],
                            "context_checks": [
                                {
                                    "check_id": "check:abcdef012345",
                                    "check_type": "implementation",
                                    "scope": "src/service.py",
                                    "status": "complete",
                                    "evidence_ids": [source_evidence["evidence_id"]],
                                }
                            ],
                            "candidate_decisions": [
                                {
                                    "candidate_id": candidate,
                                    "decision": decision,
                                    "evidence_ids": [source_evidence["evidence_id"]],
                                    "context_check_ids": ["check:abcdef012345"],
                                }
                            ],
                        }
                    )
                )
            ),
        )

    limits = DiffLimits(10, 80, 120, max_review_batches=2, max_review_model_calls=64)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        gitlab.diffs = [DiffFile("src/service.py", diff)]
        result = await coordinator(gitlab, reviewer(http), limits=limits).review(
            ReviewRequest(7, 3, HEAD)
        )

    initial_prompts = [
        json.loads(item["messages"][0]["content"])
        for item in model_requests
        if json.loads(item["messages"][0]["content"])["stage"] == "initial"
    ]
    assert len(initial_prompts) == 4
    assert len({prompt["diff"] for prompt in initial_prompts}) == 2
    assert (
        len(
            [item for item in model_requests if "source_evidence" in item["messages"][0]["content"]]
        )
        == 2
    )
    assert result.gate_status == ("conditional" if defect_present else "passed")
    assert gitlab.published[-1][0] == result.gate_status


@pytest.mark.parametrize("migration_present", [False, True])
async def test_cross_batch_migration_absence_uses_complete_directory_evidence(migration_present):
    from ai_reviewer.model import AgentToolCall, AgentTurn

    base_sha = "b" * 40
    migration_root = "apps/users/migrations"
    model_path = "apps/users/models/oidc/identity.py"
    migration_path = f"{migration_root}/0011_oidc_identity.py"
    filler_path = "docs/release_notes.py"
    model_diff = '@@ -1,0 +1,1 @@\n+    constraints = [UniqueConstraint("subject", "provider")]\n'
    other_diff = "@@ -1,0 +1,1 @@\n" + (
        "+AddConstraint(name='identity_unique')\n" if migration_present else "+release marker\n"
    )
    changed_path = migration_path if migration_present else filler_path
    diffs = [
        DiffFile(model_path, model_diff),
        DiffFile(changed_path, other_diff, new_file=migration_present),
    ]
    base_migration = f"{migration_root}/0001_initial.py"
    source_files = {
        (HEAD, model_path): "class Identity:\n    constraints = []\n",
        (base_sha, model_path): "class Identity:\n    constraints = []\n",
        (HEAD, base_migration): "# initial schema\n",
        (base_sha, base_migration): "# initial schema\n",
    }
    if migration_present:
        source_files[(HEAD, migration_path)] = "AddConstraint(name='identity_unique')\n"

    class MigrationGitLab(FakeGitLab):
        def __init__(self):
            super().__init__(HEAD, diffs, base_sha=base_sha)
            self.directory_requests = []
            self.file_requests = []

        async def get_repository_file(self, project_id, path, ref):
            self.file_requests.append((ref, path))
            text = source_files.get((ref, path))
            return None if text is None else RepositoryFile(path, ref, text)

        async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
            self.directory_requests.append((ref, path, recursive, page))
            files = [base_migration]
            if migration_present and ref == HEAD:
                files.append(migration_path)
            return RepositoryPage(
                tuple({"path": item, "type": "blob"} for item in files),
                None,
            )

        async def search_repository_code(self, project_id, query, ref, *, page):
            return RepositoryPage((), None)

    class Model:
        def __init__(self):
            self.initial_diffs = []

        async def review_turn(self, messages, *, tools):
            del tools
            prompt = json.loads(messages[0]["content"])
            if prompt["stage"] == "initial":
                if len(messages) == 1:
                    self.initial_diffs.append(prompt["diff"])
                    if model_path not in prompt["diff"]:
                        return final_turn({"summary": "检查本批差异。", "findings": []})
                    requests = [
                        (
                            "list_files",
                            {
                                "side": "head",
                                "path": migration_root,
                                "page": 1,
                                "recursive": True,
                            },
                        ),
                        (
                            "list_files",
                            {
                                "side": "base",
                                "path": migration_root,
                                "page": 1,
                                "recursive": True,
                            },
                        ),
                        (
                            "read_file",
                            {"side": "head", "path": model_path, "start_line": 1, "end_line": 20},
                        ),
                        (
                            "read_file",
                            {
                                "side": "base",
                                "path": base_migration,
                                "start_line": 1,
                                "end_line": 20,
                            },
                        ),
                    ]
                    return tool_turn(requests)

                tool_results = [
                    item
                    for message in messages[1:]
                    if message["role"] == "user" and isinstance(message["content"], list)
                    for item in message["content"]
                ]
                results = [json.loads(item["content"]) for item in tool_results]
                next_reads = []
                if not any(
                    value.get("path") == base_migration
                    and value.get("sha") == HEAD
                    and value.get("status") == "ok"
                    for value in results
                ):
                    next_reads.append(
                        (
                            "read_file",
                            {
                                "side": "head",
                                "path": base_migration,
                                "start_line": 1,
                                "end_line": 20,
                            },
                        )
                    )
                if migration_present and not any(
                    value.get("path") == migration_path and value.get("status") == "ok"
                    for value in results
                ):
                    next_reads.append(
                        (
                            "read_file",
                            {
                                "side": "head",
                                "path": migration_path,
                                "start_line": 1,
                                "end_line": 20,
                            },
                        )
                    )
                if next_reads:
                    return tool_turn(next_reads)
                evidence_ids = [
                    value.get("evidence_id") or value.get("locator_id") for value in results
                ]
                evidence_ids = [identity for identity in evidence_ids if identity]
                check_id = "check:0123456789ab"
                finding = {
                    "severity": "P2",
                    "path": model_path,
                    "line": 1,
                    "line_type": "added",
                    "title": "OIDC 身份约束没有对应数据库迁移",
                    "body": "新增唯一约束没有对应数据库迁移。",
                    "confidence": 0.95,
                    "evidence_ids": [prompt["diff_evidence"][0]["evidence_id"]],
                    "context_check_ids": [check_id],
                }
                return final_turn(
                    {
                        "summary": "核对身份约束迁移。",
                        "findings": [finding],
                        "context_checks": [
                            {
                                "check_id": check_id,
                                "check_type": "migration",
                                "scope": f"migration:{migration_root}",
                                "status": "complete",
                                "evidence_ids": evidence_ids,
                            }
                        ],
                        "candidate_decisions": [],
                    }
                )

            evidence_ids = [item["evidence_id"] for item in prompt["source_evidence"]]
            check_id = "check:abcdef012345"
            candidate_id = prompt["candidate_review"][0]["candidate_id"]
            return final_turn(
                {
                    "summary": "按固定候选复核迁移证据。",
                    "findings": [],
                    "context_checks": [
                        {
                            "check_id": check_id,
                            "check_type": "migration",
                            "scope": f"migration:{migration_root}",
                            "status": "complete",
                            "evidence_ids": evidence_ids,
                        }
                    ],
                    "candidate_decisions": [
                        {
                            "candidate_id": candidate_id,
                            "decision": "exclude" if migration_present else "keep",
                            "evidence_ids": evidence_ids,
                            "context_check_ids": [check_id],
                        }
                    ],
                }
            )

    def final_turn(value):
        text = json.dumps(value, ensure_ascii=False)
        return AgentTurn(text, "end_turn", ({"type": "text", "text": text},))

    def tool_turn(requests):
        blocks = tuple(
            {
                "type": "tool_use",
                "id": f"migration-tool-{len(requests)}-{index}",
                "name": name,
                "input": arguments,
            }
            for index, (name, arguments) in enumerate(requests)
        )
        uses = tuple(AgentToolCall(block["id"], block["name"], block["input"]) for block in blocks)
        return AgentTurn("", "tool_use", blocks, uses)

    limits = DiffLimits(10, 300, 180, max_review_batches=2, max_review_model_calls=64)
    gitlab = MigrationGitLab()
    model = Model()
    result = await coordinator(gitlab, model, limits=limits).review(ReviewRequest(7, 3, HEAD))

    assert len(model.initial_diffs) == 2
    assert any(model_path in diff for diff in model.initial_diffs)
    assert any(changed_path in diff for diff in model.initial_diffs)
    assert gitlab.directory_requests == [
        (HEAD, migration_root, True, 1),
        (base_sha, migration_root, True, 1),
    ]
    assert (HEAD, model_path) in gitlab.file_requests
    assert ((HEAD, migration_path) in gitlab.file_requests) is migration_present
    assert result.gate_status == ("passed" if migration_present else "conditional")


async def test_agent_migration_absence_with_complete_directory_partial_read_fails_closed(tmp_path):
    base_sha = "b" * 40
    migration_root = "apps/users/migrations"
    model_path = "apps/users/models/oidc/identity.py"
    new_migration = f"{migration_root}/0011_oidc_identity.py"
    base_migration = f"{migration_root}/0001_initial.py"
    sources = {
        (HEAD, model_path): "class Identity:\n    constraints = []\n",
        (base_sha, model_path): "class Identity:\n    constraints = []\n",
        (HEAD, new_migration): "AddConstraint(name='identity_unique')\nnext line\n",
        (HEAD, base_migration): "# initial schema\n",
        (base_sha, base_migration): "# initial schema\n",
    }
    diffs = [
        DiffFile(
            model_path,
            '@@ -1,0 +1,1 @@\n+    constraints = [UniqueConstraint("subject", "provider")]\n',
        )
    ]

    class MigrationGitLab(FakeGitLab):
        def __init__(self):
            super().__init__(HEAD, diffs, base_sha=base_sha)
            self.published = []

        async def get_repository_file(self, project_id, path, ref):
            del project_id
            text = sources.get((ref, path))
            return None if text is None else RepositoryFile(path, ref, text)

        async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
            del project_id, path, page, recursive
            files = [base_migration]
            if ref == HEAD:
                files.append(new_migration)
            return RepositoryPage(
                tuple({"path": item, "type": "blob"} for item in files),
                None,
            )

        async def search_repository_code(self, project_id, query, ref, *, page):
            del project_id, query, ref, page
            return RepositoryPage((), None)

    def tool_turn(calls):
        blocks = tuple(
            {"type": "tool_use", "id": tool_id, "name": name, "input": arguments}
            for tool_id, name, arguments in calls
        )
        uses = tuple(AgentToolCall(tool_id, name, arguments) for tool_id, name, arguments in calls)
        return AgentTurn("", "tool_use", blocks, uses)

    class Model:
        def __init__(self):
            self.turn_calls = 0

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            prompt = json.loads(messages[0]["content"])
            if self.turn_calls == 1:
                return tool_turn(
                    [
                        (
                            "list-head",
                            "list_files",
                            {
                                "side": "head",
                                "path": migration_root,
                                "page": 1,
                                "recursive": True,
                            },
                        ),
                        (
                            "list-base",
                            "list_files",
                            {
                                "side": "base",
                                "path": migration_root,
                                "page": 1,
                                "recursive": True,
                            },
                        ),
                        (
                            "read-model",
                            "read_file",
                            {
                                "side": "head",
                                "path": model_path,
                                "start_line": 1,
                                "end_line": 20,
                            },
                        ),
                        (
                            "read-base-migration",
                            "read_file",
                            {
                                "side": "base",
                                "path": base_migration,
                                "start_line": 1,
                                "end_line": 20,
                            },
                        ),
                    ]
                )
            if self.turn_calls == 2:
                return tool_turn(
                    [
                        (
                            "read-new-partial",
                            "read_file",
                            {
                                "side": "head",
                                "path": new_migration,
                                "start_line": 1,
                                "end_line": 1,
                            },
                        )
                    ]
                )
            results = [
                json.loads(block["content"])
                for message in messages[1:]
                if message["role"] == "user" and isinstance(message["content"], list)
                for block in message["content"]
            ]
            evidence_ids = [item.get("evidence_id") or item.get("locator_id") for item in results]
            evidence_ids = [identity for identity in evidence_ids if identity]
            finding = {
                "severity": "P2",
                "path": model_path,
                "line": 1,
                "line_type": "added",
                "title": "OIDC 身份约束没有对应数据库迁移",
                "body": "新增唯一约束没有对应数据库迁移。",
                "confidence": 0.95,
                "evidence_ids": [prompt["diff_evidence"][0]["evidence_id"]],
                "context_check_ids": ["check:0123456789ab"],
            }
            text = json.dumps(
                {
                    "summary": "核对身份约束迁移。",
                    "findings": [finding],
                    "context_checks": [
                        {
                            "check_id": "check:0123456789ab",
                            "check_type": "migration",
                            "scope": f"migration:{migration_root}",
                            "status": "complete",
                            "evidence_ids": evidence_ids,
                        }
                    ],
                    "candidate_decisions": [],
                },
                ensure_ascii=False,
            )
            return AgentTurn(text, "end_turn", ({"type": "text", "text": text},))

    database = tmp_path / "migration-partial.db"
    queue = SQLiteQueue(database)
    gitlab = MigrationGitLab()
    model = Model()
    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="migration-partial")
    )

    assert result.gate_status == "error"
    assert model.turn_calls == 3
    assert "`evidence_incomplete`" in gitlab.published[-1][1]
    saved = _load_checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "evidence_incomplete"
    assert saved["evidence_diagnostics"] == {
        "source": "absence_claim_unverified",
        "check_type": "migration",
        "reason": "migration_scan_incomplete",
    }


async def test_semantic_reads_counterevidence_and_drops_candidate():
    seen = []

    def handle(request):
        if request.method == "GET":
            return httpx.Response(
                200, json=file_payload("src/service.py", HEAD, b"internal catch verified\n")
            )
        body = json.loads(request.content)
        seen.append(body)
        prompt = json.loads(body["messages"][0]["content"])
        if prompt["stage"] == "initial":
            events = response([FINDING], [prompt["diff_evidence"][0]["evidence_id"]])
        elif len(body["messages"]) == 1:
            events = tool_events()
        else:
            assert "internal catch verified" in body["messages"][-1]["content"][0]["content"]
            candidate_id = prompt["candidate_review"][0]["candidate_id"]
            source_result = json.loads(body["messages"][-1]["content"][0]["content"])
            events = stream_events(
                json.dumps(
                    {
                        "summary": "反证成立。",
                        "findings": [],
                        "context_checks": [],
                        "candidate_decisions": [
                            {
                                "candidate_id": candidate_id,
                                "decision": "exclude",
                                "evidence_ids": [source_result["evidence_id"]],
                                "context_check_ids": [],
                            }
                        ],
                    }
                )
            )
        return httpx.Response(200, stream=Chunks(events))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))
    assert result.gate_status == "passed"
    assert len(seen) == 3


@pytest.mark.parametrize("semantic_cites_complete_context", [False, True])
async def test_semantic_cannot_exclude_missing_implementation_without_source_evidence(
    semantic_cites_complete_context,
):
    finding = FINDING | {
        "title": "预配缺少实现",
        "body": "代码未实现请求 ID 返回，调用方无法继续处理。",
    }
    source = b"def provision():\n    return request_id\n"

    def handle(request):
        if request.method == "GET":
            return httpx.Response(
                200,
                json=file_payload("caller.ts", HEAD, source),
            )
        messages = json.loads(request.content)["messages"]
        prompt = json.loads(messages[0]["content"])
        if prompt["stage"] == "initial" and len(messages) == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        raw=json.dumps(
                            {
                                "side": "head",
                                "path": "caller.ts",
                                "start_line": 1,
                                "end_line": 2,
                            }
                        ),
                        thinking=False,
                    )
                ),
            )
        if prompt["stage"] == "initial":
            evidence = json.loads(messages[-1]["content"][0]["content"])
            evidence_id = evidence["evidence_id"]
            return httpx.Response(
                200,
                stream=Chunks(
                    stream_events(
                        json.dumps(
                            {
                                "summary": "检查预配实现。",
                                "findings": [
                                    {
                                        **finding,
                                        "evidence_ids": [evidence_id],
                                        "context_check_ids": ["check:0123456789ab"],
                                    }
                                ],
                                "context_checks": [
                                    {
                                        "check_id": "check:0123456789ab",
                                        "check_type": "implementation",
                                        "scope": finding["path"],
                                        "status": "complete",
                                        "evidence_ids": [evidence_id],
                                    }
                                ],
                                "candidate_decisions": [],
                            }
                        )
                    )
                ),
            )

        candidate_id = prompt["candidate_review"][0]["candidate_id"]
        source_ids = [item["evidence_id"] for item in prompt["source_evidence"]]
        decision = {
            "candidate_id": candidate_id,
            "decision": "exclude",
            "evidence_ids": (
                source_ids
                if semantic_cites_complete_context
                else [prompt["diff_evidence"][0]["evidence_id"]]
            ),
            "context_check_ids": (
                ["check:abcdef012345"] if semantic_cites_complete_context else []
            ),
        }
        checks = []
        if semantic_cites_complete_context:
            checks = [
                {
                    "check_id": "check:abcdef012345",
                    "check_type": "implementation",
                    "scope": finding["path"],
                    "status": "complete",
                    "evidence_ids": decision["evidence_ids"],
                }
            ]
        return httpx.Response(
            200,
            stream=Chunks(
                stream_events(
                    json.dumps(
                        {
                            "summary": "复核固定候选。",
                            "findings": [],
                            "context_checks": checks,
                            "candidate_decisions": [decision],
                        }
                    )
                )
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == ("passed" if semantic_cites_complete_context else "error")
    assert ("coverage=complete" in gitlab.published[-1][1]) is semantic_cites_complete_context


def test_migration_absence_requires_complete_nested_migration_candidate_read():
    finding = Finding(
        severity="P2",
        path="apps/users/models/oidc/identity.py",
        line=12,
        title="缺少迁移",
        body="本次模型约束变更缺少迁移文件。",
        confidence=0.95,
    )
    check = AgentContextCheck(
        check_id="check:0123456789ab",
        check_type="migration",
        scope="changed_files",
        status="complete",
        evidence_ids=["source:model", "source:migration"],
    )
    manifest = [
        {"side": "head", "path": "apps/users/models/oidc/identity.py"},
        {"side": "head", "path": "apps/users/migrations/0011_oidc_identity.py"},
    ]
    records = {
        "source:model": {
            "status": "ok",
            "sha": HEAD,
            "path": "apps/users/models/oidc/identity.py",
            "start_line": 1,
            "end_line": 1,
            "total_lines": 1,
            "complete_file": True,
            "truncated": False,
        },
        "source:migration": {
            "status": "ok",
            "sha": HEAD,
            "path": "apps/users/migrations/0011_oidc_identity.py",
            "start_line": 1,
            "end_line": 1,
            "total_lines": 2,
            "complete_file": False,
            "truncated": True,
        },
    }

    with pytest.raises(EvidenceError, match="incomplete") as error:
        _validate_absence_claim(
            finding,
            [check],
            records,
            manifest,
            head_sha=HEAD,
            base_sha="b" * 40,
            manifest_complete=True,
        )
    assert error.value.evidence_diagnostics == {
        "source": "absence_claim_unverified",
        "check_type": "migration",
        "reason": "migration_scan_incomplete",
    }


def test_complete_changed_manifest_can_confirm_no_migration_file_was_added():
    finding = Finding(
        severity="P2",
        path="apps/users/models/oidc/identity.py",
        line=12,
        title="缺少迁移",
        body="本次模型约束变更缺少迁移文件。",
        confidence=0.95,
    )
    check = AgentContextCheck(
        check_id="check:0123456789ab",
        check_type="migration",
        scope="migration:apps/users/migrations",
        status="complete",
        evidence_ids=["source:model"],
    )
    root = "apps/users/migrations"
    base_sha = "b" * 40
    base_locator = (
        "locator:"
        + hashlib.sha256(f"list_files\0{base_sha}\0{root}\0True".encode()).hexdigest()[:24]
    )
    head_locator = (
        "locator:" + hashlib.sha256(f"list_files\0{HEAD}\0{root}\0True".encode()).hexdigest()[:24]
    )
    records = {
        "source:model": {
            "status": "ok",
            "sha": HEAD,
            "path": "apps/users/models/oidc/identity.py",
            "start_line": 1,
            "end_line": 1,
            "total_lines": 1,
            "complete_file": True,
            "truncated": False,
        },
        base_locator: {
            "kind": "directory",
            "sha": base_sha,
            "path": root,
            "recursive": True,
            "complete": True,
            "paths": [root + "/0001_initial.py"],
        },
        head_locator: {
            "kind": "directory",
            "sha": HEAD,
            "path": root,
            "recursive": True,
            "complete": True,
            "paths": [root + "/0001_initial.py"],
        },
    }

    check = check.model_copy(update={"evidence_ids": ["source:model", base_locator, head_locator]})
    _validate_absence_claim(
        finding,
        [check],
        records,
        [{"side": "head", "path": "apps/users/models/oidc/identity.py"}],
        head_sha=HEAD,
        base_sha=base_sha,
        manifest_complete=True,
    )


def test_chinese_database_migration_absence_phrase_is_classified():
    finding = Finding(
        severity="P2",
        path="apps/users/models/oidc/identity.py",
        line=12,
        title="OIDC 身份约束没有对应数据库迁移",
        body="新增唯一约束没有对应数据库迁移。",
        confidence=0.95,
    )
    assert _absence_claim_type(finding) == "migration"


def test_mark_last_call_error_does_not_touch_history_before_start_index():
    request = ReviewRequest(7, 3, HEAD)
    request.channel_calls.extend(
        [
            {"stage": "initial", "batch": 0, "error_code": None},
            {"stage": "semantic", "batch": 0, "error_code": None},
        ]
    )

    _mark_last_call_error(request, "semantic", 0, "agent_stage_budget", start_index=2)

    assert all(call["error_code"] is None for call in request.channel_calls)


def test_mark_last_call_error_marks_only_current_attempt():
    request = ReviewRequest(7, 3, HEAD)
    request.channel_calls.extend(
        [
            {"stage": "semantic", "batch": 0, "error_code": None},
            {"stage": "semantic", "batch": 0, "error_code": None},
        ]
    )

    _mark_last_call_error(request, "semantic", 0, "agent_stage_budget", start_index=1)

    assert request.channel_calls[0]["error_code"] is None
    assert request.channel_calls[1]["error_code"] == "agent_stage_budget"


async def test_agent_initial_absence_check_fails_closed_without_stage_two_feedback(tmp_path):
    requests = 0

    def handle(request):
        nonlocal requests
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        requests += 1
        body = json.loads(request.content)
        prompt = json.loads(body["messages"][0]["content"])
        missing = {
            **FINDING,
            "title": "缺少实现",
            "body": "whenInitialized 没有返回初始化结果。",
        }
        events = response([missing], [prompt["diff_evidence"][0]["evidence_id"]])
        return httpx.Response(200, stream=Chunks(events))

    database = tmp_path / "agent-initial-absence.db"
    queue = SQLiteQueue(database)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http), checkpoint_store=queue).review(
            ReviewRequest(7, 3, HEAD, checkpoint_key="agent-initial-absence")
        )

    assert result.gate_status == "error"
    assert requests == 1
    assert "`context_check_required` × 1" in gitlab.published[-1][1]  # noqa: RUF001
    with sqlite3.connect(database) as db:
        saved = json.loads(db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0])
    marked = [
        call
        for call in saved["channel_calls"]
        if call.get("error_code") == "context_check_required"
    ]
    assert len(marked) == 1


def test_incomplete_changed_manifest_cannot_confirm_missing_migration():
    finding = Finding(
        severity="P2",
        path="apps/users/models/oidc/identity.py",
        line=12,
        title="缺少迁移",
        body="本次模型约束变更缺少迁移文件。",
        confidence=0.95,
    )
    check = AgentContextCheck(
        check_id="check:0123456789ab",
        check_type="migration",
        scope="changed_files",
        status="complete",
        evidence_ids=["source:model"],
    )
    records = {
        "source:model": {
            "status": "ok",
            "sha": HEAD,
            "path": "apps/users/models/oidc/identity.py",
            "start_line": 1,
            "end_line": 1,
            "total_lines": 1,
            "complete_file": True,
            "truncated": False,
        }
    }

    with pytest.raises(EvidenceError, match="incomplete") as error:
        _validate_absence_claim(
            finding,
            [check],
            records,
            [{"side": "head", "path": "apps/users/models/oidc/identity.py"}],
            head_sha=HEAD,
            base_sha="b" * 40,
            manifest_complete=False,
        )
    assert error.value.evidence_diagnostics == {
        "source": "absence_claim_unverified",
        "check_type": "migration",
        "reason": "migration_scan_incomplete",
    }


def _implementation_absence_finding():
    return Finding(
        severity="P2",
        path="caller.ts",
        line=1,
        title="缺少实现",
        body="whenInitialized 没有返回初始化结果。",
        confidence=0.95,
    )


@pytest.mark.parametrize(
    ("checks", "expected_code", "expected"),
    [
        (
            [],
            "context_check_required",
            {"source": "context_check_required", "check_type": "implementation"},
        ),
        (
            [
                AgentContextCheck(
                    check_id="check:0123456789ab",
                    check_type="implementation",
                    scope="caller.ts",
                    status="incomplete",
                    evidence_ids=["source:partial"],
                )
            ],
            "evidence_incomplete",
            {
                "source": "absence_claim_unverified",
                "check_type": "implementation",
                "reason": "check_status_incomplete",
            },
        ),
        (
            [
                AgentContextCheck(
                    check_id="check:0123456789ab",
                    check_type="implementation",
                    scope="caller.ts",
                    status="complete",
                    evidence_ids=["source:partial"],
                )
            ],
            "evidence_incomplete",
            {
                "source": "absence_claim_unverified",
                "check_type": "implementation",
                "reason": "complete_file_missing",
            },
        ),
    ],
)
def test_absence_claim_failures_carry_only_whitelisted_diagnostics(checks, expected_code, expected):
    records = {
        "source:partial": {
            "status": "ok",
            "sha": HEAD,
            "path": "caller.ts",
            "start_line": 1,
            "end_line": 1,
            "total_lines": 2,
            "complete_file": False,
            "truncated": True,
        }
    }

    with pytest.raises(EvidenceError) as error:
        _validate_absence_claim(
            _implementation_absence_finding(),
            checks,
            records,
            [],
            head_sha=HEAD,
            base_sha="b" * 40,
            manifest_complete=True,
        )

    assert error.value.error_code == expected_code
    assert error.value.evidence_diagnostics == expected


@pytest.mark.parametrize(
    "mutation,expected",
    [
        ({"path": "src/service.py"}, "invalid_location"),
        ({"evidence_ids": ["source:not-provided"]}, "invalid_evidence_reference"),
        ({"line": "not-int"}, "invalid_model_schema"),
    ],
)
async def test_agent_invalid_result_never_publishes_finding(mutation, expected, caplog):
    def handle(request):
        prompt = json.loads(json.loads(request.content)["messages"][0]["content"])
        finding = {
            **FINDING,
            "evidence_ids": [prompt["diff_evidence"][0]["evidence_id"]],
            **mutation,
        }
        return httpx.Response(
            200,
            stream=Chunks(stream_events(json.dumps({"summary": "范围", "findings": [finding]}))),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))
    assert result.gate_status != "passed"
    assert expected in caplog.text
    assert "findings=0" in gitlab.published[-1][1]
    if expected == "invalid_evidence_reference":
        # initial 阶段首次非法引用即失败关闭，不进行任何无工具纠偏。
        assert "candidate_decision_reference" not in caplog.text
        diagnostics = [
            record.review_diagnostic["evidence_diagnostics"]
            for record in caplog.records
            if getattr(record, "review_diagnostic", {}).get("error_code")
            == "invalid_evidence_reference"
        ]
        assert diagnostics
        assert all(item["source"] == "finding_reference" for item in diagnostics)
        assert "source:not-provided" not in caplog.text


async def test_agent_stage_budget_counts_tool_turns():
    count = 0

    def handle(request):
        nonlocal count
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        count += 1
        return httpx.Response(200, stream=Chunks(tool_events(tool_id=f"read-{count}")))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))
    assert result.gate_status != "passed"
    assert count == 4
    assert "agent_stage_budget" in gitlab.published[-1][1]


@pytest.mark.parametrize("change", ["head", "base", "close"])
async def test_agent_scope_change_after_tool_prevents_next_model_and_publish(change):
    count = 0
    gitlab = None

    def handle(request):
        nonlocal count
        if request.method == "GET":
            if change == "head":
                gitlab.current_sha = "c" * 40
            elif change == "base":
                gitlab.base_sha = "c" * 40
            else:
                gitlab.state = "closed"
            return httpx.Response(200, json=file_payload())
        count += 1
        return httpx.Response(200, stream=Chunks(tool_events()))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))
    assert result.status in {"stale", "out_of_scope"}
    assert count == 1 and not gitlab.published


async def test_agent_task_deadline_cancels_pending_request():
    cancelled = asyncio.Event()

    async def handle(request):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        from ai_reviewer.model import ModelResponseError

        with pytest.raises(ModelResponseError) as caught:
            await coordinator(gitlab, reviewer(http), agent_execution_timeout_seconds=0.01).review(
                ReviewRequest(7, 3, HEAD)
            )
    assert caught.value.error_code == "agent_task_timeout"
    assert cancelled.is_set() and not gitlab.published


async def test_checkpoint_reuse_contract_change_and_budget_survive_deliveries(tmp_path):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, stream=Chunks(response([], [])))

    database = tmp_path / "recovery.db"
    queue = SQLiteQueue(database)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        for index, context in enumerate(("model-a", "model-a", "model-b")):
            queue.enqueue(f"delivery-{index}", event_payload())
            runner = coordinator(
                gitlab, reviewer(http), checkpoint_store=queue, checkpoint_context=context
            )
            worker = ReviewWorker(
                queue,
                runner,
                allowed_projects=frozenset({7}),
                allowed_target_branches=frozenset({"dev"}),
                max_attempts=3,
                retry_delay_seconds=1,
                max_review_model_calls=64,
            )
            assert await worker.run_once() == "processed"
            assert len(calls) == (1 if index < 2 else 2)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT model_calls FROM review_budgets").fetchone()[0] == 2


async def test_previous_checkpoint_is_not_reused_under_v34_and_budget_is_retained(
    tmp_path, monkeypatch
):
    import ai_reviewer.review as review_module

    active_contract = review_module._CHECKPOINT_CONTEXT_VERSION
    assert active_contract == "review-contract-v34"
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, stream=Chunks(response([], [])))

    database = tmp_path / "redaction-contract.db"
    queue = SQLiteQueue(database)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        # Diff 本身不变，版本必须使旧的源码取证结论失效。
        for index, contract in enumerate(
            ("review-contract-v23", "review-contract-v33", active_contract)
        ):
            monkeypatch.setattr(review_module, "_CHECKPOINT_CONTEXT_VERSION", contract)
            queue.enqueue(f"delivery-{index}", event_payload())
            runner = coordinator(gitlab, reviewer(http), checkpoint_store=queue)
            worker = ReviewWorker(
                queue,
                runner,
                allowed_projects=frozenset({7}),
                allowed_target_branches=frozenset({"dev"}),
                max_attempts=3,
                retry_delay_seconds=1,
                max_review_model_calls=64,
            )
            assert await worker.run_once() == "processed"
        assert len(calls) == 3
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT model_calls FROM review_budgets").fetchone()[0] == 3


async def test_failed_tool_checkpoint_preserves_safe_error_and_retry_ledger(tmp_path, caplog):
    model_calls = 0
    file_calls = 0

    def handle(request):
        nonlocal model_calls, file_calls
        if request.method == "GET":
            file_calls += 1
            if file_calls == 1:
                return httpx.Response(503, text="private-exception-body")
            return httpx.Response(200, json=file_payload())
        model_calls += 1
        events = response([], []) if model_calls == 3 else tool_events()
        return httpx.Response(200, stream=Chunks(events))

    database = tmp_path / "retry.db"
    queue = SQLiteQueue(database)
    queue.enqueue("retry", event_payload())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        runner = coordinator(gitlab, reviewer(http), checkpoint_store=queue)
        worker = ReviewWorker(
            queue,
            runner,
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=1,
            max_review_model_calls=64,
        )
        assert await worker.run_once(now=100) == "retrying"
        with sqlite3.connect(database) as db:
            raw = db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0]
        checkpoint = json.loads(raw)
        assert checkpoint["error_code"] == "remote_http"
        assert checkpoint["stage"] == "initial" and checkpoint["model_calls"] == 1
        assert "private-exception-body" not in raw
        assert await worker.run_once(now=101) == "processed"
    with sqlite3.connect(database) as db:
        assert (
            db.execute("SELECT model_calls FROM review_budgets").fetchone()[0] == model_calls == 3
        )
        assert db.execute("SELECT attempts FROM deliveries").fetchone()[0] == 2
    assert "private-exception-body" not in caplog.text


async def test_stage_budget_is_cumulative_across_delivery_retries(tmp_path):
    calls = 0

    def handle(request):
        nonlocal calls
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        calls += 1
        if calls == 4:
            return httpx.Response(503, text="private-error")
        return httpx.Response(200, stream=Chunks(tool_events(tool_id=f"read-{calls}")))

    database = tmp_path / "stage-budget.db"
    queue = SQLiteQueue(database)
    queue.enqueue("retry", event_payload())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        worker = ReviewWorker(
            queue,
            coordinator(gitlab, reviewer(http), checkpoint_store=queue),
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=1,
            max_review_model_calls=64,
        )
        assert await worker.run_once(now=100) == "retrying"
        assert calls == 4
        assert await worker.run_once(now=101) == "processed"
    assert calls == 4
    assert "关联代码查证轮次超限" in gitlab.published[-1][1]
    with sqlite3.connect(database) as db:
        checkpoint = json.loads(
            db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0]
        )
        assert checkpoint["agent_calls"]["initial"] == 4
        assert db.execute("SELECT model_calls FROM review_budgets").fetchone()[0] == 4


async def test_locator_requirements_survive_http_failure_and_retry(tmp_path):
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            events = tool_events(
                name="search_code",
                raw=json.dumps({"side": "head", "query": "whenInitialized", "page": 1}),
            )
            return httpx.Response(200, stream=Chunks(events))
        if calls == 2:
            return httpx.Response(503, text="private-error")
        return httpx.Response(200, stream=Chunks(response([], [])))

    database = tmp_path / "locator-retry.db"
    queue = SQLiteQueue(database)
    queue.enqueue("retry", event_payload())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        worker = ReviewWorker(
            queue,
            coordinator(gitlab, reviewer(http), checkpoint_store=queue),
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=1,
            max_review_model_calls=64,
        )
        assert await worker.run_once(now=100) == "retrying"
        with sqlite3.connect(database) as db:
            checkpoint = json.loads(
                db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0]
            )
        assert checkpoint["evidence_completion"]["locator_calls"] == 1
        assert await worker.run_once(now=101) == "processed"
    assert gitlab.published[-1][0] == "error"
    assert "coverage=none" in gitlab.published[-1][1]


async def test_format_retry_keeps_unread_evidence_instructions_within_stage_budget(tmp_path):
    model_calls = 0
    feedback = None

    def handle(request):
        nonlocal model_calls, feedback
        if request.method == "GET":
            path = request.url.path.split("/files/", 1)[1]
            return httpx.Response(200, json=file_payload(path=path))
        model_calls += 1
        if model_calls == 1:
            events = tool_events(
                name="search_code",
                raw=json.dumps({"side": "head", "query": "whenInitialized", "page": 1}),
            )
        elif model_calls == 2:
            events = stream_events('{"summary": "尚未完成", "findings": [], "extra": true}')
        elif model_calls == 3:
            feedback = json.loads(json.loads(request.content)["messages"][-1]["content"])
            events = calls_for(["src/service.py", "tests/contract.ts"])
        else:
            events = response([], [])
        return httpx.Response(200, stream=Chunks(events))

    database = tmp_path / "format-evidence.db"
    queue = SQLiteQueue(database)
    queue.enqueue("format-evidence", event_payload())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        worker = ReviewWorker(
            queue,
            coordinator(gitlab, reviewer(http), checkpoint_store=queue),
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=1,
            max_review_model_calls=64,
        )
        assert await worker.run_once(now=100) == "processed"
    assert feedback["validation_error"] == "invalid_model_schema"
    assert feedback.get("unread_groups") == [
        {
            "side": "head",
            "kind": "search",
            "paths": ["src/service.py", "tests/contract.ts"],
        },
    ]
    assert feedback.get("pending_directory_pages") == []
    assert model_calls == 4
    assert gitlab.published[-1][0] == "passed"
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT model_calls FROM review_budgets").fetchone()[0] == 4


async def test_file_reservation_is_durable_before_http_and_counts_not_found(tmp_path, monkeypatch):
    import ai_reviewer.evidence as evidence_module

    monkeypatch.setattr(evidence_module, "MAX_FILES", 2)
    model_calls, reads = 0, []
    database = tmp_path / "file-budget.db"
    queue = SQLiteQueue(database)
    queue.enqueue("retry", event_payload())

    def handle(request):
        nonlocal model_calls
        if request.method == "GET":
            path = request.url.path.split("/repository/files/", 1)[1]
            reads.append(path)
            with sqlite3.connect(database) as db:
                checkpoint = json.loads(
                    db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0]
                )
            assert [HEAD, path] in checkpoint["evidence_files"]
            if path == "b.py":
                return httpx.Response(503)
            return httpx.Response(404)
        model_calls += 1
        paths = ["a.py", "b.py"] if model_calls == 1 else ["c.py"]
        return httpx.Response(200, stream=Chunks(calls_for(paths)))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        worker = ReviewWorker(
            queue,
            coordinator(gitlab, reviewer(http), checkpoint_store=queue),
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=1,
            max_review_model_calls=64,
        )
        assert await worker.run_once(now=100) == "retrying"
        assert await worker.run_once(now=101) == "processed"
    assert reads == ["a.py", "b.py"]
    assert "evidence_file_budget" in gitlab.published[-1][1]


async def test_source_character_budget_survives_delivery_retry(tmp_path):
    calls = 0

    def handle(request):
        nonlocal calls
        if request.method == "GET":
            return httpx.Response(200, json=file_payload(content=b"x" * 997 + b"\n"))
        calls += 1
        if calls == 2:
            return httpx.Response(503)
        return httpx.Response(200, stream=Chunks(tool_events(tool_id=f"read-{calls}")))

    database = tmp_path / "chars.db"
    queue = SQLiteQueue(database)
    queue.enqueue("retry", event_payload())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        worker = ReviewWorker(
            queue,
            coordinator(
                gitlab,
                reviewer(http),
                checkpoint_store=queue,
                max_context_chars=1_000,
            ),
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=1,
            max_review_model_calls=64,
        )
        assert await worker.run_once(now=100) == "retrying"
        assert await worker.run_once(now=101) == "processed"
    assert calls == 3
    assert "evidence_context_budget" in gitlab.published[-1][1]


async def test_global_budget_exhaustion_cannot_publish_candidate(tmp_path):
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        prompt = json.loads(json.loads(request.content)["messages"][0]["content"])
        return httpx.Response(
            200, stream=Chunks(response([FINDING], [prompt["diff_evidence"][0]["evidence_id"]]))
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        runner = coordinator(gitlab, reviewer(http), limits=DiffLimits(100, 20000, 120000, 10, 1))
        result = await runner.review(ReviewRequest(7, 3, HEAD))
    assert calls == 1
    assert result.gate_status != "passed"
    assert "findings=0" in gitlab.published[-1][1]


@pytest.mark.parametrize("value", ["rewritten", "extra"])
async def test_semantic_never_rewrites_or_adds_candidates(value, caplog):
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        prompt = json.loads(json.loads(request.content)["messages"][0]["content"])
        findings = [FINDING]
        if prompt["stage"] == "semantic":
            changed = {**FINDING, "title": "改写后的问题"}
            findings = [changed] if value == "rewritten" else [FINDING, changed]
        return httpx.Response(
            200, stream=Chunks(response(findings, [prompt["diff_evidence"][0]["evidence_id"]]))
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))
    assert result.gate_status == "error"
    assert "findings=0" in gitlab.published[-1][1]
    # 初审 1 次 + 复核首次违规 1 次 + 唯一 1 次无工具纠偏仍违规。
    assert calls == 3
    assert "semantic_verification_failed" in caplog.text


async def test_two_agent_mrs_keep_evidence_and_sessions_isolated():
    from ai_reviewer.gitlab import RepositoryFile
    from ai_reviewer.model import AgentToolCall, AgentTurn

    entered = [asyncio.Event(), asyncio.Event()]
    release = asyncio.Event()
    source_reads = []

    class GitLab(FakeGitLab):
        async def get_merge_request(self, project, iid):
            snapshot = await super().get_merge_request(project, iid)
            from dataclasses import replace

            return replace(snapshot, sha=f"{iid:040x}")

        async def get_repository_file(self, project, path, sha):
            source_reads.append((path, sha))
            return RepositoryFile(path, sha, "source_for_" + sha)

    class Model:
        async def review_turn(self, messages, *, tools):
            prompt = json.loads(messages[0]["content"])
            sha = prompt["diff_evidence"][0]["sha"]
            index = int(sha, 16) - 1
            if len(messages) == 1:
                entered[index].set()
                await release.wait()
                block = {
                    "type": "tool_use",
                    "id": "same-local-id",
                    "name": "read_file",
                    "input": {"side": "head", "path": "a.py", "start_line": 1, "end_line": 2},
                }
                return AgentTurn(
                    "",
                    "tool_use",
                    (block,),
                    (AgentToolCall(block["id"], block["name"], block["input"]),),
                )
            results = json.loads(messages[-1]["content"][0]["content"])
            assert results["sha"] == sha and "source_for_" + sha in results["content"]
            text = '{"summary":"完成","findings":[]}'
            return AgentTurn(text, "end_turn", ({"type": "text", "text": text},))

    gitlab = GitLab(HEAD, [DIFF])
    runner = coordinator(gitlab, Model())
    tasks = [
        asyncio.create_task(runner.review(ReviewRequest(7, iid, f"{iid:040x}"))) for iid in (1, 2)
    ]
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered)), 2)
        release.set()
        results = await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert all(result.gate_status == "passed" for result in results)
    assert len(source_reads) == 2 and source_reads[0][1] != source_reads[1][1]


async def test_cancelled_file_read_preserves_fenced_progress_and_recoverable_lease(tmp_path):
    entered, cancelled = asyncio.Event(), asyncio.Event()
    calls, reads = 0, 0
    database = tmp_path / "cancel.db"
    queue = SQLiteQueue(database, lease_seconds=1)
    queue.enqueue("cancel", event_payload())

    async def handle(request):
        nonlocal calls, reads
        if request.method == "GET":
            reads += 1
            if reads == 1:
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return httpx.Response(200, json=file_payload())
        calls += 1
        return httpx.Response(200, stream=Chunks(response([], []) if calls == 3 else tool_events()))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        worker = ReviewWorker(
            queue,
            coordinator(gitlab, reviewer(http), checkpoint_store=queue),
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=1,
            max_review_model_calls=64,
        )
        task = asyncio.create_task(worker.run_once(now=100))
        try:
            await asyncio.wait_for(entered.wait(), 2)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert cancelled.is_set() and not gitlab.published
        with sqlite3.connect(database) as db:
            assert db.execute("SELECT status FROM deliveries").fetchone()[0] == "running"
            checkpoint = json.loads(
                db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0]
            )
            assert checkpoint["evidence_files"] == [[HEAD, "src/service.py"]]
            assert checkpoint["agent_calls"]["initial"] == 1
        assert await worker.run_once(now=102) == "processed"
    assert calls == 3 and reads == 2
    assert gitlab.published[-1][0] == "passed"


@pytest.mark.parametrize(
    "mutation",
    [
        {"agent_calls": {"initial": -1}},
        {"agent_calls": {"initial": 0}},
        # 伪造的超限工具计数不能借恢复路径放大额度。
        {"agent_calls": {"initial": 1, "tool_read_file": 41}},
        {"context_chars": -1},
        {"evidence_files": [["c" * 40, "service.py"]]},
        {"evidence_files": [[HEAD, "../private"]]},
        {
            "evidence_completion": {
                "locator_calls": 1,
                "locator_paths": [[HEAD, "service.py"]],
                "locator_test_paths": [],
                "pending_pages": [],
                "seen_pages": [["d" * 64, 1]],
            },
        },
        {
            "evidence_completion": {
                "locator_calls": 1,
                "locator_paths": [],
                "locator_test_paths": [],
                "pending_pages": [["d" * 64, 2]],
                "seen_pages": [["d" * 64, 1]],
            },
        },
        {
            # v5 形状但目录续页定位哈希不自洽，同样 fail-closed。
            "evidence_completion": {
                "locator_calls": 1,
                "locator_paths": [[HEAD, "service.py"]],
                "locator_test_paths": [],
                "pending_pages": [],
                "seen_pages": [],
                "complete_read_paths": [],
                "search_locator_paths": [],
                "directory_locator_paths": [[HEAD, "service.py"]],
                "directory_pending_pages": [["d" * 64, 1, HEAD, "service.py", False]],
            },
        },
    ],
)
async def test_invalid_agent_checkpoint_never_resets_budget_or_calls_model(tmp_path, mutation):
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, stream=Chunks(response([], [])))

    database = tmp_path / "invalid-progress.db"
    queue = SQLiteQueue(database)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        worker = ReviewWorker(
            queue,
            coordinator(gitlab, reviewer(http), checkpoint_store=queue),
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=1,
            max_review_model_calls=64,
        )
        queue.enqueue("first", event_payload())
        assert await worker.run_once(now=100) == "processed"
        with sqlite3.connect(database) as db:
            checkpoint = json.loads(
                db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0]
            )
            db.execute(
                "UPDATE review_checkpoints SET result_json = ?",
                (json.dumps(checkpoint | mutation),),
            )
        queue.enqueue("second", event_payload())
        assert await worker.run_once(now=101) == "processed"
    assert calls == 1
    assert "invalid_agent_checkpoint" in gitlab.published[-1][1]
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT model_calls FROM review_budgets").fetchone()[0] == 1


class SinglePathDirectoryGitLab(EvidenceGitLab):
    def __init__(self, http, paths):
        super().__init__(http)
        self.paths = paths

    async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
        del project_id, path, ref, page, recursive
        return RepositoryPage(tuple({"path": item, "type": "blob"} for item in self.paths), None)


def _load_checkpoint(database):
    with sqlite3.connect(database) as db:
        return json.loads(db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0])


def _save_checkpoint(database, payload):
    with sqlite3.connect(database) as db:
        db.execute(
            "UPDATE review_checkpoints SET result_json = ?",
            (json.dumps(payload),),
        )


def _directory_model(*, root: bool):
    calls = 0

    def respond(request):
        nonlocal calls
        if request.method == "GET":
            path = request.url.path.split("/repository/files/", 1)[1]
            return httpx.Response(200, json=file_payload(path=path))
        calls += 1
        if calls == 1:
            arguments = {"side": "head", "path": "" if root else "src", "page": 1}
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="list_files",
                        raw=json.dumps(arguments),
                        thinking=False,
                    )
                ),
            )
        if calls == 2:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="read_file",
                        raw=json.dumps(
                            {
                                "side": "head",
                                "path": "service.py" if root else "src/service.py",
                                "start_line": 1,
                                "end_line": 1,
                            }
                        ),
                        thinking=False,
                        tool_id="read-service",
                    )
                ),
            )
        return httpx.Response(200, stream=Chunks(response([], [])))

    return respond, lambda: calls


@pytest.mark.parametrize("mutation", ["incomplete", "inconsistent"])
async def test_tampered_success_checkpoint_with_directory_metadata_is_rejected(tmp_path, mutation):
    database = tmp_path / f"tampered-directory-{mutation}.db"
    queue = SQLiteQueue(database)
    handler, calls = _directory_model(root=False)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        gitlab = SinglePathDirectoryGitLab(http, ["src/service.py"])
        runner = coordinator(gitlab, reviewer(http), checkpoint_store=queue)
        key = f"tampered-directory-{mutation}"
        first = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key=key))
        assert first.gate_status == "passed"
        assert calls() == 3

        payload = _load_checkpoint(database)
        identity = next(
            item for item in payload["evidence_metadata"] if item.startswith("locator:")
        )
        record = payload["evidence_metadata"][identity]
        if mutation == "incomplete":
            record["complete"] = False
            record["truncated"] = True
        else:
            record["paths"] = [*record["paths"], "src/other.py"]
        _save_checkpoint(database, payload)

        second = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key=key))

    assert second.gate_status == "error"
    assert "invalid_agent_checkpoint" in gitlab.published[-1][1]
    assert calls() == 3


@pytest.mark.parametrize("unsafe", [".env", "../secret.py"])
async def test_root_directory_checkpoint_reuses_and_rejects_unsafe_paths(tmp_path, unsafe):
    database = tmp_path / f"root-directory-{unsafe.replace('/', '_')}.db"
    queue = SQLiteQueue(database)
    handler, calls = _directory_model(root=True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        gitlab = SinglePathDirectoryGitLab(http, ["service.py"])
        runner = coordinator(gitlab, reviewer(http), checkpoint_store=queue)
        key = f"root-directory-{unsafe}"
        first = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key=key))
        assert first.gate_status == "passed"
        assert "evidence=complete" in gitlab.published[-1][1]
        assert calls() == 3

        reused = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key=key))
        assert reused.gate_status == "passed"
        assert "evidence=complete" in gitlab.published[-1][1]
        assert calls() == 3

        payload = _load_checkpoint(database)
        identity = next(
            item for item in payload["evidence_metadata"] if item.startswith("locator:")
        )
        payload["evidence_metadata"][identity]["paths"].append(unsafe)
        _save_checkpoint(database, payload)

        rejected = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key=key))

    assert rejected.gate_status == "error"
    assert "invalid_agent_checkpoint" in gitlab.published[-1][1]
    assert calls() == 3


def _load_checkpoint(database):
    with sqlite3.connect(database) as db:
        row = db.execute("SELECT result_json FROM review_checkpoints").fetchone()
    assert row is not None
    return json.loads(row[0])


def _multi_tool_events(tools):
    events = [stream_events()[0]]
    for index, (tool_id, name, arguments) in enumerate(tools):
        events.extend(
            [
                frame(
                    "content_block_start",
                    index=index,
                    content_block={"type": "tool_use", "id": tool_id, "name": name, "input": {}},
                ),
                frame(
                    "content_block_delta",
                    index=index,
                    delta={
                        "type": "input_json_delta",
                        "partial_json": json.dumps(arguments),
                    },
                ),
                frame("content_block_stop", index=index),
            ]
        )
    return [
        *events,
        frame("message_delta", delta={"stop_reason": "tool_use"}),
        frame("message_stop"),
    ]


@pytest.mark.parametrize(
    ("error_code", "tool_name", "arguments", "expected_issues"),
    [
        (
            "agent_invalid_tool_arguments",
            "read_file",
            {"side": "head", "path": "src/service.py", "start_line": 1},
            ["missing:end_line"],
        ),
        (
            "evidence_invalid_range",
            "read_file",
            {"side": "head", "path": "src/service.py", "start_line": 99, "end_line": 100},
            None,
        ),
        (
            "evidence_invalid_page",
            "search_code",
            {"side": "head", "query": "private-search-term", "page": 3},
            None,
        ),
    ],
)
async def test_recoverable_tool_argument_errors_self_correct_with_safe_feedback(
    error_code, tool_name, arguments, expected_issues, caplog
):
    turn_calls = 0
    feedback = None

    def handle(request):
        nonlocal turn_calls, feedback
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        turn_calls += 1
        if turn_calls == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name=tool_name,
                        raw=json.dumps(arguments),
                        tool_id="invalid-tool",
                        thinking=False,
                    )
                ),
            )
        if turn_calls == 2:
            messages = json.loads(request.content)["messages"]
            feedback = json.loads(messages[-1]["content"][0]["content"])
            return httpx.Response(200, stream=Chunks(calls_for(["src/service.py"])))
        return httpx.Response(200, stream=Chunks(response([], [])))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        request = ReviewRequest(7, 3, HEAD)
        result = await coordinator(gitlab, reviewer(http)).review(request)

    assert result.gate_status == "passed"
    assert turn_calls == 3
    assert feedback["status"] == "error"
    assert feedback["error_code"] == error_code
    assert feedback["instruction"]
    assert feedback["evidence_completion"]["remaining_turns"] >= 0
    if expected_issues is None:
        assert "schema_issues" not in feedback
    else:
        assert feedback["schema_issues"] == expected_issues
    assert "private-search-term" not in json.dumps(feedback)
    # 恢复成功时不得把工具参数错误写进终态 channel_call。
    assert all(call["error_code"] is None for call in request.channel_calls)
    diagnostics = [
        record.review_diagnostic
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == error_code
    ]
    assert diagnostics
    assert diagnostics[0]["tool"] == tool_name
    if expected_issues is not None:
        assert diagnostics[0]["schema_issues"] == expected_issues


async def test_same_turn_recoverable_error_and_success_keep_result_order(tmp_path, caplog):
    database = tmp_path / "two-tools.db"
    queue = SQLiteQueue(database)
    turn_calls = 0
    tool_results = []
    tool_use_ids = []

    bad = {
        "side": "head",
        "path": "src/service.py",
        "start_line": 1,
    }
    good = {
        "side": "head",
        "path": "src/other.py",
        "start_line": 1,
        "end_line": 2,
    }

    def handle(request):
        nonlocal turn_calls
        if request.method == "GET":
            path = request.url.path.split("/repository/files/", 1)[1]
            return httpx.Response(200, json=file_payload(path=path))
        turn_calls += 1
        if turn_calls == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    _multi_tool_events(
                        [
                            ("bad-read", "read_file", bad),
                            ("good-read", "read_file", good),
                        ]
                    )
                ),
            )
        messages = json.loads(request.content)["messages"]
        items = messages[-1]["content"]
        tool_use_ids.extend(item["tool_use_id"] for item in items)
        tool_results.extend(json.loads(item["content"]) for item in items)
        return httpx.Response(200, stream=Chunks(response([], [])))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        request = ReviewRequest(7, 3, HEAD, checkpoint_key="same-turn")
        result = await coordinator(gitlab, reviewer(http), checkpoint_store=queue).review(request)

    assert result.gate_status == "passed"
    assert turn_calls == 2
    assert tool_use_ids == ["bad-read", "good-read"]
    assert tool_results[0]["status"] == "error"
    assert tool_results[0]["error_code"] == "agent_invalid_tool_arguments"
    assert tool_results[0]["schema_issues"] == ["missing:end_line"]
    assert tool_results[1]["status"] == "ok"
    assert "evidence_completion" in tool_results[0]
    assert "evidence_completion" in tool_results[1]
    saved = _load_checkpoint(database)
    assert saved["agent_calls"]["tool_read_file"] == 2
    assert all(call["error_code"] is None for call in request.channel_calls)


@pytest.mark.parametrize(
    ("error_code", "tool_name", "arguments"),
    [
        ("evidence_path_denied", "list_files", {"side": "head", "path": "../secret", "page": 1}),
    ],
)
async def test_non_recoverable_tool_errors_mark_last_call_and_never_claim_complete(
    error_code, tool_name, arguments
):
    events = tool_events(name=tool_name, raw=json.dumps(arguments), thinking=False)

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        return httpx.Response(200, stream=Chunks(events))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        request = ReviewRequest(7, 3, HEAD)
        result = await coordinator(gitlab, reviewer(http)).review(request)

    assert result.gate_status == "error"
    assert request.channel_calls
    assert request.channel_calls[-1]["error_code"] == error_code
    assert "evidence=complete" not in gitlab.published[-1][1]
    assert (
        "evidence=partial" in gitlab.published[-1][1] or "evidence=none" in gitlab.published[-1][1]
    )


class EmptyListEvidenceGitLab(EvidenceGitLab):
    async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
        del project_id, path, ref, page, recursive
        return RepositoryPage((), None)


async def test_agent_pure_list_files_without_source_read_fails_source_less_locator(
    tmp_path, caplog
):
    database = tmp_path / "agent-source-less.db"
    queue = SQLiteQueue(database)
    calls = 0
    feedback = {}

    def handle(request):
        nonlocal calls
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        calls += 1
        messages = json.loads(request.content)["messages"]
        prompt = json.loads(messages[0]["content"])
        if calls == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="list_files",
                        raw=json.dumps({"side": "head", "path": "src", "page": 1}),
                        tool_id="list-empty",
                        thinking=False,
                    )
                ),
            )
        if calls == 3:
            feedback.update(json.loads(messages[-1]["content"]))
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        return httpx.Response(
            200,
            stream=Chunks(response([FINDING], [diff_id])),
        )

    request = ReviewRequest(7, 3, HEAD, checkpoint_key="agent-source-less")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EmptyListEvidenceGitLab(http)
        with caplog.at_level(logging.INFO):
            result = await coordinator(gitlab, reviewer(http), checkpoint_store=queue).review(
                request
            )

    assert result.gate_status == "error"
    assert calls == 3
    assert feedback["validation_error"] == "evidence_incomplete"
    assert (
        "须先调用 read_file 读取相关源码后再发布 Finding 或提交 keep/exclude"
        in (feedback["instruction"])
    )
    assert request.channel_calls[-1]["error_code"] == "evidence_incomplete"
    report = gitlab.published[-1][1]
    assert "未能读全关联代码" in report
    assert "evidence=none" in report
    saved = _load_checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "evidence_incomplete"
    assert saved["evidence_diagnostics"] == {
        "source": "source_less_locator",
        "reason": "no_source_read",
        "locator_calls": 1,
    }
    diagnostics = [
        record.review_diagnostic["evidence_diagnostics"]
        for record in caplog.records
        if "evidence_diagnostics" in getattr(record, "review_diagnostic", {})
        and record.review_diagnostic.get("error_code") == "evidence_incomplete"
    ]
    assert diagnostics
    assert diagnostics[-1] == {
        "source": "source_less_locator",
        "reason": "no_source_read",
        "locator_calls": 1,
    }


async def test_agent_early_list_files_path_recovery_uses_canonical_path(caplog):
    turn_calls = 0
    feedback = None
    success = None

    def handle(request):
        nonlocal turn_calls, feedback, success
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        turn_calls += 1
        if turn_calls == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="list_files",
                        raw=json.dumps({"side": "head", "path": "src/", "page": 1}),
                        tool_id="bad-list",
                        thinking=False,
                    )
                ),
            )
        messages = json.loads(request.content)["messages"]
        if turn_calls == 2:
            feedback = json.loads(messages[-1]["content"][0]["content"])
            return httpx.Response(
                200,
                stream=Chunks(
                    tool_events(
                        name="list_files",
                        raw=json.dumps({"side": "head", "path": "src", "page": 1}),
                        tool_id="good-list",
                        thinking=False,
                    )
                ),
            )
        success = json.loads(messages[-1]["content"][0]["content"])
        return httpx.Response(200, stream=Chunks(response([], [])))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EmptyListEvidenceGitLab(http)
        request = ReviewRequest(7, 3, HEAD)
        result = await coordinator(gitlab, reviewer(http)).review(request)

    assert result.gate_status == "passed"
    assert turn_calls == 3
    assert feedback["status"] == "error"
    assert feedback["error_code"] == "agent_invalid_tool_arguments"
    assert feedback["schema_issues"] == ["invalid_path:trailing_slash"]
    assert "规范的仓库相对路径" in feedback["instruction"]
    assert json.dumps("src/") not in json.dumps(feedback)
    assert success["status"] == "locator_only"
    assert "locator_id" in success
    completion_instruction = success["evidence_completion"]["instruction"]
    assert "完整目录中与当前候选无关的条目无需为消除未读组而强行打开" in completion_instruction
    assert "任何 Finding 或 keep/exclude 仍须先调用 read_file 读取实际源码证据" in (
        completion_instruction
    )
    assert all(call["error_code"] is None for call in request.channel_calls)
    diagnostics = [
        record.review_diagnostic
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code")
        == "agent_invalid_tool_arguments"
    ]
    assert diagnostics[-1]["evidence_diagnostics"] == {"reason": "trailing_slash"}


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("secrets/", "sensitive_path"),
        ("dist/", "ignored_path"),
        ("/etc", "leading_slash"),
        ("../x", "parent_traversal"),
    ],
)
async def test_agent_path_policy_denial_is_hard_and_reason_only(tmp_path, caplog, path, reason):
    database = tmp_path / f"agent-denied-{reason}.db"
    queue = SQLiteQueue(database)
    events = tool_events(
        name="list_files",
        raw=json.dumps({"side": "head", "path": path, "page": 1}),
        thinking=False,
    )

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        return httpx.Response(200, stream=Chunks(events))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        request = ReviewRequest(7, 3, HEAD, checkpoint_key=f"agent-denied-{reason}")
        result = await coordinator(gitlab, reviewer(http), checkpoint_store=queue).review(request)

    assert result.gate_status == "error"
    assert request.channel_calls[-1]["error_code"] == "evidence_path_denied"
    diagnostics = [
        record.review_diagnostic
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "evidence_path_denied"
    ]
    assert diagnostics
    assert diagnostics[-1]["evidence_diagnostics"] == {"reason": reason}
    saved = _load_checkpoint(database)
    assert saved["error_code"] == "evidence_path_denied"
    assert saved["evidence_diagnostics"] == {"reason": reason}
    assert json.dumps(path) not in json.dumps(saved)
    assert path not in caplog.text
    assert "evidence=complete" not in gitlab.published[-1][1]


async def test_unknown_tool_is_rejected_before_evidence_execution_and_marks_last_call():
    from ai_reviewer.model import ModelResponseError

    events = tool_events(name="exec_shell", raw=json.dumps({"side": "head"}), thinking=False)

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        return httpx.Response(200, stream=Chunks(events))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        request = ReviewRequest(7, 3, HEAD)
        with pytest.raises(ModelResponseError, match="unknown agent tool"):
            await coordinator(gitlab, reviewer(http)).review(request)

    assert request.channel_calls
    assert request.channel_calls[-1]["error_code"] == "agent_unknown_tool"


async def test_file_budget_marks_last_channel_call_and_reports_no_evidence(monkeypatch):
    import ai_reviewer.evidence as evidence_module

    monkeypatch.setattr(evidence_module, "MAX_FILES", 0)

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        return httpx.Response(200, stream=Chunks(tool_events(name="read_file", thinking=False)))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        request = ReviewRequest(7, 3, HEAD)
        result = await coordinator(gitlab, reviewer(http)).review(request)

    assert result.gate_status == "error"
    assert request.channel_calls[-1]["error_code"] == "evidence_file_budget"
    assert "evidence=none" in gitlab.published[-1][1]


async def test_context_budget_marks_last_channel_call_and_reports_partial():
    calls = 0

    def handle(request):
        nonlocal calls
        if request.method == "GET":
            return httpx.Response(200, json=file_payload(content=b"x" * 997 + b"\nsecond\n"))
        calls += 1
        line = 1 if calls == 1 else 2
        return httpx.Response(
            200,
            stream=Chunks(
                tool_events(
                    raw=json.dumps(
                        {
                            "side": "head",
                            "path": "src/service.py",
                            "start_line": line,
                            "end_line": line,
                        }
                    ),
                    tool_id=f"read-{line}",
                    thinking=False,
                )
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        request = ReviewRequest(7, 3, HEAD)
        result = await coordinator(gitlab, reviewer(http), max_context_chars=1_000).review(request)

    assert result.gate_status == "error"
    assert calls == 2
    assert request.channel_calls[-1]["error_code"] == "evidence_context_budget"
    assert "evidence=partial" in gitlab.published[-1][1]


def _agent_json_payload():
    return {
        "summary": "终态合法。",
        "findings": [],
        "context_checks": [],
        "candidate_decisions": [],
    }


@pytest.mark.parametrize("marker", ["```", "~~~"])
async def test_agent_terminal_json_accepts_single_json_fence_without_extra_call(marker):
    calls = 0
    body = json.dumps(_agent_json_payload())
    fenced = f"{marker}json\n{body}\n{marker}"

    def handle(request):
        nonlocal calls
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        calls += 1
        return httpx.Response(200, stream=Chunks(stream_events(fenced)))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "passed"
    assert calls == 1
    assert gitlab.published[-1][0] == "passed"


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        (f"Here is the review:\n{json.dumps(_agent_json_payload())}", "non_json"),
        (
            f"```json\n{json.dumps(_agent_json_payload())}\n```\ntrailing prose",
            "markdown_fence",
        ),
        (
            "```json\n"
            f"{json.dumps(_agent_json_payload())}\n```\n"
            "```json\n"
            f"{json.dumps(_agent_json_payload())}\n```",
            "trailing_content",
        ),
        ("not-json", "json_syntax"),
        ('```json\n{"summary": "unterminated\n```', "unterminated_string"),
        (json.dumps(_agent_json_payload()) + "\n{}", "trailing_content"),
        (
            '{"summary":"a","summary":"b","findings":[],"context_checks":[],"candidate_decisions":[]}',
            "schema",
        ),
        (
            '{"summary":"a","findings":[{"severity":"P2","path":"caller.ts","line":1,'
            '"line_type":"added","title":"t","body":"b","confidence":NaN,'
            '"evidence_ids":["diff:x"],"context_check_ids":[]}],'
            '"context_checks":[],"candidate_decisions":[]}',
            "schema",
        ),
    ],
)
async def test_agent_terminal_json_failures_are_strict_and_diagnostic(tmp_path, caplog, raw, kind):
    calls = 0

    def handle(request):
        nonlocal calls
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        calls += 1
        return httpx.Response(200, stream=Chunks(stream_events(raw)))

    database = tmp_path / "agent-json.db"
    queue = SQLiteQueue(database)
    caplog.set_level(logging.INFO, logger="ai_reviewer.review")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http), checkpoint_store=queue).review(
            ReviewRequest(7, 3, HEAD, checkpoint_key="agent-json")
        )

    assert result.gate_status == "error"
    assert calls == 2
    with sqlite3.connect(database) as db:
        failed = json.loads(db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0])
    assert failed["status"] == "failed"
    assert failed["error_code"] == "invalid_model_schema"
    assert failed["json_diagnostics"]["kind"] == kind
    assert failed["json_diagnostics"]["response_chars"] > 0
    logged = [
        record.review_diagnostic["json_diagnostics"]
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("json_diagnostics")
    ]
    assert logged
    assert all(diagnostics["kind"] == kind for diagnostics in logged)
    assert "Here is the review" not in caplog.text
    assert "not-json" not in caplog.text


async def test_agent_json_retry_feedback_includes_safe_diagnostics():
    model_calls = 0
    feedback = None

    def handle(request):
        nonlocal model_calls, feedback
        if request.method == "GET":
            return httpx.Response(200, json=file_payload())
        model_calls += 1
        if model_calls == 1:
            return httpx.Response(200, stream=Chunks(stream_events("not-json")))
        feedback = json.loads(json.loads(request.content)["messages"][-1]["content"])
        return httpx.Response(200, stream=Chunks(stream_events(json.dumps(_agent_json_payload()))))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "passed"
    assert model_calls == 2
    assert feedback["validation_error"] == "invalid_model_schema"
    assert feedback["json_diagnostics"]["response_chars"] == 8
    assert feedback["json_diagnostics"]["kind"] == "json_syntax"
    assert feedback["syntax_instruction"]


async def test_same_turn_context_budget_error_and_success_keep_result_order(tmp_path):
    database = tmp_path / "context-order.db"
    queue = SQLiteQueue(database)
    turn_calls = 0
    tool_results = []
    tool_use_ids = []

    oversized = {
        "side": "head",
        "path": "src/service.py",
        "start_line": 1,
        "end_line": 2,
    }
    fitting = {
        "side": "head",
        "path": "src/other.py",
        "start_line": 1,
        "end_line": 1,
    }

    def handle(request):
        nonlocal turn_calls
        if request.method == "GET":
            path = request.url.path.split("/repository/files/", 1)[1]
            content = (
                b"a" * 600 + b"\n" + b"b" * 600 + b"\n" if path == "src/service.py" else b"ok\n"
            )
            return httpx.Response(200, json=file_payload(path=path, content=content))
        turn_calls += 1
        if turn_calls == 1:
            return httpx.Response(
                200,
                stream=Chunks(
                    _multi_tool_events(
                        [
                            ("too-wide", "read_file", oversized),
                            ("fits", "read_file", fitting),
                        ]
                    )
                ),
            )
        messages = json.loads(request.content)["messages"]
        items = messages[-1]["content"]
        tool_use_ids.extend(item["tool_use_id"] for item in items)
        tool_results.extend(json.loads(item["content"]) for item in items)
        return httpx.Response(200, stream=Chunks(response([], [])))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        request = ReviewRequest(7, 3, HEAD, checkpoint_key="context-order")
        result = await coordinator(
            gitlab,
            reviewer(http),
            checkpoint_store=queue,
            max_context_chars=1_000,
        ).review(request)

    assert result.gate_status == "passed"
    assert tool_use_ids == ["too-wide", "fits"]
    assert tool_results[0] == {
        "status": "error",
        "error_code": "evidence_context_budget",
        "instruction": tool_results[0]["instruction"],
        "evidence_completion": tool_results[0]["evidence_completion"],
        "remaining_chars": 1_000,
        "requested_chars": tool_results[0]["requested_chars"],
        "file_total_lines": 2,
    }
    assert tool_results[0]["requested_chars"] > 1_000
    assert tool_results[1]["status"] == "ok"
    assert "evidence_id" in tool_results[1]
    saved = _load_checkpoint(database)
    assert saved["agent_calls"]["tool_read_file"] == 2
    assert all(call["error_code"] is None for call in request.channel_calls)


class _AgentFinalTurnModel:
    """Agent initial 第 4 轮交纯文本，第 5 轮无工具格式重试交合法 JSON。"""

    NON_JSON = "AGENT_FINAL_NON_JSON_SENTINEL_7c21"

    def __init__(self, *, final="success"):
        self.final = final
        self.turn_calls = 0
        self.tool_calls = 0
        self.allow_tools = []
        self.retry_feedback = None

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.turn_calls += 1
        allow_tools = model_call_context.get()["allow_tools"]
        self.allow_tools.append(allow_tools)
        prompt = json.loads(messages[0]["content"])
        if allow_tools:
            self.tool_calls += 1
            block = {
                "type": "tool_use",
                "id": f"read-{self.tool_calls}",
                "name": "read_file",
                "input": {
                    "side": "head",
                    "path": "caller.ts",
                    "start_line": 1,
                    "end_line": 2,
                },
            }
            return AgentTurn(
                "",
                "tool_use",
                (block,),
                (AgentToolCall(block["id"], block["name"], block["input"]),),
            )
        if isinstance(messages[-1]["content"], list):
            if self.final == "invalid_location":
                # 末轮直接交带越界行号的合法 JSON：应判 invalid_location 且不扩展重试。
                diff_id = prompt["diff_evidence"][0]["evidence_id"]
                return _agent_json(
                    {
                        "summary": "初审完成。",
                        "findings": [
                            {
                                **FINDING,
                                "line": 999,
                                "evidence_ids": [diff_id],
                                "context_check_ids": [],
                            }
                        ],
                        "context_checks": [],
                        "candidate_decisions": [],
                    }
                )
            return AgentTurn(self.NON_JSON, "end_turn", ({"type": "text", "text": self.NON_JSON},))
        if self.final == "non_json_again":
            self.retry_feedback = json.loads(messages[-1]["content"])
            return AgentTurn(self.NON_JSON, "end_turn", ({"type": "text", "text": self.NON_JSON},))
        self.retry_feedback = json.loads(messages[-1]["content"])
        return _agent_json({"summary": "初审完成。", "findings": []})


def _agent_json(payload):
    text = json.dumps(payload, ensure_ascii=False)
    return AgentTurn(text, "end_turn", ({"type": "text", "text": text},))


async def test_agent_initial_final_turn_non_json_retries_once_without_tools(tmp_path, caplog):
    database = tmp_path / "agent-final-turn.db"
    queue = SQLiteQueue(database)
    gitlab = FakeGitLab(HEAD, [DIFF])
    model = _AgentFinalTurnModel()
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="agent-final-turn")

    with caplog.at_level(logging.INFO):
        result = await runner.review(request)

    assert result.gate_status == "passed"
    assert model.turn_calls == 5
    assert model.allow_tools == [True, True, True, False, False]
    assert model.tool_calls == 3
    feedback = model.retry_feedback
    assert feedback["validation_error"] == "invalid_model_schema"
    assert feedback["json_diagnostics"]["kind"] == "non_json"
    assert "仍可调用只读工具" not in feedback["instruction"]
    assert "只输出单个合法纯 JSON 对象" in feedback["instruction"]
    assert model.NON_JSON not in caplog.text
    saved = _load_checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["agent_calls"] == {
        "initial": 5,
        "initial_format_retry": 1,
        "tool_read_file": 3,
    }
    assert [call["stage"] for call in saved["channel_calls"]] == ["initial"] * 5
    assert saved["model_calls"] == 5
    assert model.NON_JSON not in json.dumps(saved, ensure_ascii=False)

    # 成功 checkpoint 校验后可复用，不再发起模型调用。
    assert (await runner.review(request)).gate_status == "passed"
    assert model.turn_calls == 5


async def test_agent_initial_final_turn_invalid_location_does_not_extend(tmp_path):
    database = tmp_path / "agent-final-location.db"
    queue = SQLiteQueue(database)
    gitlab = FakeGitLab(HEAD, [DIFF])
    model = _AgentFinalTurnModel(final="invalid_location")
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="agent-final-location"))

    assert result.gate_status == "error"
    # 末轮位置错误不属于格式重试，不得扩展到第 5 轮。
    assert model.turn_calls == 4
    assert model.allow_tools == [True, True, True, False]
    assert "`invalid_location` × 1" in gitlab.published[-1][1]  # noqa: RUF001
    saved = _load_checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["agent_calls"]["initial"] == 4
    assert "initial_format_retry" not in saved["agent_calls"]


def _agent_tool_turn(calls):
    blocks = tuple(
        {"type": "tool_use", "id": tool_id, "name": name, "input": arguments}
        for tool_id, name, arguments in calls
    )
    uses = tuple(AgentToolCall(tool_id, name, arguments) for tool_id, name, arguments in calls)
    return AgentTurn("", "tool_use", blocks, uses)


class _CountingEvidenceGitLab(EvidenceGitLab):
    def __init__(self, http):
        super().__init__(http)
        self.file_requests = []

    async def get_repository_file(self, project_id, path, ref):
        self.file_requests.append((ref, path))
        return await super().get_repository_file(project_id, path, ref)


async def test_agent_turn_overflow_executes_first_four_and_recovers_with_new_ids(tmp_path, caplog):
    database = tmp_path / "overflow-recovery.db"
    queue = SQLiteQueue(database)
    captured = {}

    def handle(request):
        if request.method == "GET":
            path = request.url.path.split("/repository/files/", 1)[1]
            return httpx.Response(200, json=file_payload(path=path))
        pytest.fail("fake model should not issue HTTP model calls")

    class Model:
        def __init__(self):
            self.turn_calls = 0

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            if self.turn_calls == 1:
                return _agent_tool_turn(
                    [
                        ("t-list", "list_files", {"side": "head", "path": "src", "page": 1}),
                        (
                            "t-search",
                            "search_code",
                            {"side": "head", "query": "ready", "page": 1},
                        ),
                        (
                            "t-read-1",
                            "read_file",
                            {
                                "side": "head",
                                "path": "src/other.py",
                                "start_line": 1,
                                "end_line": 2,
                            },
                        ),
                        (
                            "t-read-2",
                            "read_file",
                            {
                                "side": "head",
                                "path": "src/third.py",
                                "start_line": 1,
                                "end_line": 2,
                            },
                        ),
                        (
                            "t-overflow-1",
                            "read_file",
                            {
                                "side": "head",
                                "path": "src/late.py",
                                "start_line": 1,
                                "end_line": 2,
                            },
                        ),
                        (
                            "t-overflow-2",
                            "read_file",
                            {
                                "side": "head",
                                "path": "src/later.py",
                                "start_line": 1,
                                "end_line": 2,
                            },
                        ),
                    ]
                )
            if self.turn_calls == 2:
                captured["checkpoint_after_first"] = _load_checkpoint(database)["agent_calls"]
                captured["first_results"] = list(messages[-1]["content"])
                return _agent_tool_turn(
                    [
                        (
                            "t-resume-1",
                            "read_file",
                            {
                                "side": "head",
                                "path": "src/service.py",
                                "start_line": 1,
                                "end_line": 2,
                            },
                        ),
                        (
                            "t-resume-2",
                            "read_file",
                            {
                                "side": "head",
                                "path": "tests/contract.ts",
                                "start_line": 1,
                                "end_line": 2,
                            },
                        ),
                    ]
                )
            return _agent_json(
                {
                    "summary": "溢出恢复完成。",
                    "findings": [],
                    "context_checks": [],
                    "candidate_decisions": [],
                }
            )

    model = Model()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = _CountingEvidenceGitLab(http)
        result = await coordinator(gitlab, model, checkpoint_store=queue).review(
            ReviewRequest(7, 3, HEAD, checkpoint_key="overflow-recovery")
        )

    assert result.gate_status == "passed"
    assert model.turn_calls == 3
    assert captured["checkpoint_after_first"] == {
        "initial": 1,
        "tool_list_files": 1,
        "tool_search_code": 1,
        "tool_read_file": 2,
    }
    items = captured["first_results"]
    assert [item["tool_use_id"] for item in items] == [
        "t-list",
        "t-search",
        "t-read-1",
        "t-read-2",
        "t-overflow-1",
        "t-overflow-2",
    ]
    values = [json.loads(item["content"]) for item in items]
    overflow = values[4:]
    assert overflow[0]["evidence_completion"] == overflow[1]["evidence_completion"]
    for value in overflow:
        assert set(value) == {
            "status",
            "error_code",
            "max_tools_per_turn",
            "instruction",
            "evidence_completion",
        }
        assert value["status"] == "error"
        assert value["error_code"] == "agent_tool_budget"
        assert value["max_tools_per_turn"] == 4
        assert "前 4 个" in value["instruction"]
        assert "延后" in value["instruction"]
        assert "下一轮" in value["instruction"]
        completion = value["evidence_completion"]
        assert completion["missing"] == ["search_unread"]
        assert completion["remaining_turns"] == 3
    for forbidden in ("src/late.py", "src/later.py", "def ready"):
        assert forbidden not in json.dumps(overflow, ensure_ascii=False)
    # 首轮溢出项不触发源码读取，也不计入工具调用计数。
    assert all(path not in {"src/late.py", "src/later.py"} for _, path in gitlab.file_requests)
    saved = _load_checkpoint(database)
    assert saved["agent_calls"] == {
        "initial": 3,
        "tool_list_files": 1,
        "tool_search_code": 1,
        "tool_read_file": 4,
    }
    diagnostics = [
        record.review_diagnostic
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "agent_tool_budget"
    ]
    assert len(diagnostics) == 2
    assert all(item["tool"] == "read_file" and item["round"] == 1 for item in diagnostics)
    for forbidden in ("t-overflow-1", "src/late.py", "src/later.py"):
        assert forbidden not in caplog.text


async def test_agent_penultimate_round_overflow_warns_no_tool_final_and_fails_closed(tmp_path):
    database = tmp_path / "overflow-penultimate.db"
    queue = SQLiteQueue(database)
    captured = {}

    def handle(request):
        if request.method == "GET":
            path = request.url.path.split("/repository/files/", 1)[1]
            return httpx.Response(200, json=file_payload(path=path))
        pytest.fail("fake model should not issue HTTP model calls")

    class Model:
        def __init__(self):
            self.turn_calls = 0
            self.allow_tools = []

        async def review_turn(self, messages, *, tools):
            del tools
            from ai_reviewer.model import model_call_context

            self.turn_calls += 1
            self.allow_tools.append(model_call_context.get()["allow_tools"])
            if self.turn_calls <= 2:
                return _agent_tool_turn(
                    [
                        (
                            f"warm-{self.turn_calls}",
                            "read_file",
                            {
                                "side": "head",
                                "path": "caller.ts",
                                "start_line": 1,
                                "end_line": 1,
                            },
                        )
                    ]
                )
            if self.turn_calls == 3:
                return _agent_tool_turn(
                    [
                        ("r3-list", "list_files", {"side": "base", "path": "src", "page": 1}),
                        (
                            "r3-read-1",
                            "read_file",
                            {
                                "side": "head",
                                "path": "caller.ts",
                                "start_line": 1,
                                "end_line": 1,
                            },
                        ),
                        (
                            "r3-read-2",
                            "read_file",
                            {
                                "side": "head",
                                "path": "src/other.py",
                                "start_line": 1,
                                "end_line": 1,
                            },
                        ),
                        (
                            "r3-read-3",
                            "read_file",
                            {
                                "side": "head",
                                "path": "src/third.py",
                                "start_line": 1,
                                "end_line": 1,
                            },
                        ),
                        (
                            "r3-overflow",
                            "read_file",
                            {
                                "side": "head",
                                "path": "src/deferred.py",
                                "start_line": 1,
                                "end_line": 1,
                            },
                        ),
                    ]
                )
            captured["final_tool_results"] = list(messages[-1]["content"])
            return _agent_json(
                {
                    "summary": "证据不足终态。",
                    "findings": [],
                    "context_checks": [],
                    "candidate_decisions": [],
                }
            )

    model = Model()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = _CountingEvidenceGitLab(http)
        result = await coordinator(gitlab, model, checkpoint_store=queue).review(
            ReviewRequest(7, 3, HEAD, checkpoint_key="overflow-penultimate")
        )

    assert result.gate_status == "error"
    assert model.turn_calls == 4
    assert model.allow_tools == [True, True, True, False]
    items = captured["final_tool_results"]
    assert [item["tool_use_id"] for item in items] == [
        "r3-list",
        "r3-read-1",
        "r3-read-2",
        "r3-read-3",
        "r3-overflow",
    ]
    overflow = json.loads(items[-1]["content"])
    assert overflow["status"] == "error"
    assert overflow["error_code"] == "agent_tool_budget"
    assert overflow["max_tools_per_turn"] == 4
    assert "下一轮" in overflow["instruction"]
    assert "不再允许调用工具" in overflow["instruction"]
    assert "单个合法纯 JSON" in overflow["instruction"]
    assert "前 4 个" in overflow["instruction"]
    assert "延后" in overflow["instruction"]
    assert "findings 必须为空数组 []" not in overflow["instruction"]
    assert "implementation_unread" in overflow["evidence_completion"]["missing"]
    assert all(path != "src/deferred.py" for _, path in gitlab.file_requests)
    saved = _load_checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "evidence_incomplete"
    assert saved["agent_calls"]["tool_list_files"] == 1
    assert saved["agent_calls"]["tool_read_file"] == 5


@pytest.mark.parametrize(
    "case",
    ["overflow_matches_first_four", "overflow_pair_duplicates", "matches_previous_round"],
)
async def test_agent_duplicate_tool_id_prevalidation_rejects_whole_turn(tmp_path, case):
    database = tmp_path / f"duplicate-{case}.db"
    queue = SQLiteQueue(database)

    def handle(request):
        if request.method == "GET":
            path = request.url.path.split("/repository/files/", 1)[1]
            return httpx.Response(200, json=file_payload(path=path))
        pytest.fail("fake model should not issue HTTP model calls")

    def read_call(tool_id, path):
        return (
            tool_id,
            "read_file",
            {"side": "head", "path": path, "start_line": 1, "end_line": 1},
        )

    class Model:
        def __init__(self):
            self.turn_calls = 0

        async def review_turn(self, messages, *, tools):
            del messages, tools
            self.turn_calls += 1
            if case == "matches_previous_round":
                if self.turn_calls == 1:
                    return _agent_tool_turn([read_call("prev-id", "caller.ts")])
                if self.turn_calls == 2:
                    return _agent_tool_turn(
                        [
                            read_call("new-1", "src/new1.py"),
                            read_call("new-2", "src/new2.py"),
                            read_call("new-3", "src/new3.py"),
                            read_call("new-4", "src/new4.py"),
                            read_call("prev-id", "src/new5.py"),
                        ]
                    )
            elif self.turn_calls == 1:
                overflow_id = "dup-first" if case == "overflow_matches_first_four" else "dup-id"
                return _agent_tool_turn(
                    [
                        read_call("dup-first", "src/first.py"),
                        read_call("first-2", "src/first2.py"),
                        read_call("first-3", "src/first3.py"),
                        read_call("first-4", "src/first4.py"),
                        read_call(overflow_id, "src/overflow1.py"),
                        read_call("dup-id", "src/overflow2.py"),
                    ]
                )
            pytest.fail("duplicate tool ids must fail before another model turn")

    model = Model()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = _CountingEvidenceGitLab(http)
        result = await coordinator(gitlab, model, checkpoint_store=queue).review(
            ReviewRequest(7, 3, HEAD, checkpoint_key=f"duplicate-{case}")
        )

    assert result.gate_status == "error"
    assert model.turn_calls == (2 if case == "matches_previous_round" else 1)
    expected_requests = 1 if case == "matches_previous_round" else 0
    assert len(gitlab.file_requests) == expected_requests
    saved = _load_checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "agent_duplicate_tool_id"
    if case == "matches_previous_round":
        assert saved["agent_calls"]["tool_read_file"] == 1
    else:
        assert "tool_read_file" not in saved["agent_calls"]


async def test_agent_unknown_tool_in_overflow_rejected_before_any_execution(tmp_path):
    database = tmp_path / "unknown-overflow.db"
    queue = SQLiteQueue(database)

    def handle(request):
        if request.method == "GET":
            path = request.url.path.split("/repository/files/", 1)[1]
            return httpx.Response(200, json=file_payload(path=path))
        pytest.fail("fake model should not issue HTTP model calls")

    class Model:
        def __init__(self):
            self.turn_calls = 0

        async def review_turn(self, messages, *, tools):
            del messages, tools
            self.turn_calls += 1
            return _agent_tool_turn(
                [
                    (
                        "ok-1",
                        "read_file",
                        {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
                    ),
                    (
                        "ok-2",
                        "read_file",
                        {"side": "head", "path": "src/two.py", "start_line": 1, "end_line": 1},
                    ),
                    (
                        "ok-3",
                        "read_file",
                        {"side": "head", "path": "src/three.py", "start_line": 1, "end_line": 1},
                    ),
                    (
                        "ok-4",
                        "read_file",
                        {"side": "head", "path": "src/four.py", "start_line": 1, "end_line": 1},
                    ),
                    ("bad-overflow", "exec_shell", {"side": "head"}),
                ]
            )

    model = Model()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = _CountingEvidenceGitLab(http)
        result = await coordinator(gitlab, model, checkpoint_store=queue).review(
            ReviewRequest(7, 3, HEAD, checkpoint_key="unknown-overflow")
        )

    assert result.gate_status == "error"
    assert model.turn_calls == 1
    assert gitlab.file_requests == []
    saved = _load_checkpoint(database)
    assert saved["error_code"] == "agent_unknown_tool"
    assert "tool_read_file" not in saved["agent_calls"]


async def test_agent_zero_tool_turn_fails_closed_with_tool_budget(tmp_path):
    database = tmp_path / "zero-tools.db"
    queue = SQLiteQueue(database)

    class Model:
        def __init__(self):
            self.turn_calls = 0

        async def review_turn(self, messages, *, tools):
            del messages, tools
            self.turn_calls += 1
            return AgentTurn("", "tool_use", (), ())

    model = Model()
    gitlab = FakeGitLab(HEAD, [DIFF])
    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="zero-tools")
    )

    assert result.gate_status == "error"
    assert model.turn_calls == 1
    saved = _load_checkpoint(database)
    assert saved["error_code"] == "agent_tool_budget"


async def test_agent_final_no_tool_turn_with_five_tools_is_stage_budget(tmp_path):
    database = tmp_path / "final-turn-tools.db"
    queue = SQLiteQueue(database)

    class Model:
        def __init__(self):
            self.turn_calls = 0
            self.allow_tools = []

        async def review_turn(self, messages, *, tools):
            del messages, tools
            from ai_reviewer.model import model_call_context

            self.turn_calls += 1
            self.allow_tools.append(model_call_context.get()["allow_tools"])
            if self.turn_calls == 4:
                return _agent_tool_turn(
                    [
                        (
                            f"late-{index}",
                            "read_file",
                            {
                                "side": "head",
                                "path": f"src/late{index}.py",
                                "start_line": 1,
                                "end_line": 1,
                            },
                        )
                        for index in range(5)
                    ]
                )
            return _agent_tool_turn(
                [
                    (
                        f"warm-{self.turn_calls}",
                        "read_file",
                        {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
                    )
                ]
            )

    model = Model()
    gitlab = FakeGitLab(HEAD, [DIFF])
    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="final-turn-tools")
    )

    assert result.gate_status == "error"
    assert model.allow_tools == [True, True, True, False]
    saved = _load_checkpoint(database)
    assert saved["error_code"] == "agent_stage_budget"
    assert saved["agent_calls"] == {"initial": 4, "tool_read_file": 3}


async def test_agent_hard_cap_17_tools_rejected_before_execution(tmp_path):
    database = tmp_path / "hard-cap.db"
    queue = SQLiteQueue(database)

    class Model:
        def __init__(self):
            self.turn_calls = 0

        async def review_turn(self, messages, *, tools):
            del messages, tools
            self.turn_calls += 1
            return _agent_tool_turn(
                [
                    (
                        f"too-many-{index}",
                        "read_file",
                        {
                            "side": "head",
                            "path": f"src/{index}.py",
                            "start_line": 1,
                            "end_line": 1,
                        },
                    )
                    for index in range(17)
                ]
            )

    model = Model()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=file_payload()))
    ) as http:
        gitlab = _CountingEvidenceGitLab(http)
        result = await coordinator(gitlab, model, checkpoint_store=queue).review(
            ReviewRequest(7, 3, HEAD, checkpoint_key="hard-cap")
        )

    assert result.gate_status == "error"
    assert model.turn_calls == 1
    assert gitlab.file_requests == []
    saved = _load_checkpoint(database)
    assert saved["error_code"] == "agent_tool_budget"
    assert "tool_read_file" not in saved["agent_calls"]


async def test_claude_six_tool_uses_yield_six_safe_matching_tool_results():
    turn_calls = 0
    captured_ids = []
    captured_results = []
    raw_arguments = {
        "side": "head",
        "path": "src/raw-secret-argument.py",
        "start_line": 1,
    }

    def handle(request):
        nonlocal turn_calls
        if request.method == "GET":
            pytest.fail("invalid arguments and overflow must not fetch source")
        turn_calls += 1
        if turn_calls == 1:
            tools = [(f"claude-{index}", "read_file", raw_arguments) for index in range(4)] + [
                (
                    "claude-4",
                    "read_file",
                    {
                        "side": "head",
                        "path": "src/overflow-secret-4.py",
                        "start_line": 1,
                        "end_line": 2,
                    },
                ),
                (
                    "claude-5",
                    "read_file",
                    {
                        "side": "head",
                        "path": "src/overflow-secret-5.py",
                        "start_line": 1,
                        "end_line": 2,
                    },
                ),
            ]
            return httpx.Response(200, stream=Chunks(_multi_tool_events(tools)))
        messages = json.loads(request.content)["messages"]
        items = messages[-1]["content"]
        captured_ids.extend(item["tool_use_id"] for item in items)
        captured_results.extend(json.loads(item["content"]) for item in items)
        return httpx.Response(200, stream=Chunks(response([], [])))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        gitlab = EvidenceGitLab(http)
        result = await coordinator(gitlab, reviewer(http)).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "passed"
    assert turn_calls == 2
    assert captured_ids == [f"claude-{index}" for index in range(6)]
    assert len(captured_results) == 6
    assert all(value["status"] == "error" for value in captured_results[:4])
    assert all(
        value["error_code"] == "agent_invalid_tool_arguments" for value in captured_results[:4]
    )
    assert all(value["error_code"] == "agent_tool_budget" for value in captured_results[4:])
    serialized = json.dumps(captured_results, ensure_ascii=False)
    for forbidden in ("raw-secret-argument", "overflow-secret", "def ready"):
        assert forbidden not in serialized


async def test_agent_session_bytes_limit_remains_enforced(tmp_path, monkeypatch):
    import ai_reviewer.review as review_module

    monkeypatch.setattr(review_module, "MAX_SESSION_BYTES", 32)
    database = tmp_path / "session-bytes.db"
    queue = SQLiteQueue(database)

    class Model:
        def __init__(self):
            self.turn_calls = 0

        async def review_turn(self, messages, *, tools):
            del messages, tools
            self.turn_calls += 1
            raise AssertionError("session budget must fail before model call")

    model = Model()
    gitlab = FakeGitLab(HEAD, [DIFF])
    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="session-bytes")
    )

    assert result.gate_status == "error"
    assert model.turn_calls == 0
    saved = _load_checkpoint(database)
    assert saved["error_code"] == "agent_session_budget"


def _session_budget_review_diagnostic(caplog):
    records = [
        record.review_diagnostic
        for record in caplog.records
        if getattr(record, "review_diagnostic", None)
        and record.review_diagnostic.get("error_code") == "agent_session_budget"
        and record.getMessage().startswith("review_stage ")
    ]
    assert len(records) == 1
    return records[0]


async def test_agent_session_budget_coordinator_before_turn_diagnostics(
    tmp_path, monkeypatch, caplog
):
    import ai_reviewer.review as review_module

    sentinel = "COORDINATOR-BEFORE-TURN-SECRET-SENTINEL"
    monkeypatch.setattr(review_module, "MAX_SESSION_BYTES", 32)
    database = tmp_path / "session-before-turn.db"
    queue = SQLiteQueue(database)

    class Model:
        async def review_turn(self, messages, *, tools):
            pytest.fail("session budget must fail before model call")

    gitlab = FakeGitLab(HEAD, [DiffFile("caller.ts", f"@@ -0,0 +1 @@\n+{sentinel}\n")])
    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, Model(), checkpoint_store=queue).review(
            ReviewRequest(7, 3, HEAD, checkpoint_key="session-before-turn")
        )

    assert result.gate_status == "error"
    saved = _load_checkpoint(database)
    assert saved["error_code"] == "agent_session_budget"
    diagnostics = saved["evidence_diagnostics"]
    assert set(diagnostics) == {
        "trigger",
        "bytes",
        "limit_bytes",
        "message_count",
        "round",
    }
    assert diagnostics["trigger"] == "coordinator_before_turn"
    assert diagnostics["limit_bytes"] == 32
    assert diagnostics["message_count"] == 1
    assert diagnostics["round"] == 1
    assert type(diagnostics["bytes"]) is int and diagnostics["bytes"] > 32
    for key, value in diagnostics.items():
        if key != "trigger":
            assert type(value) is int and value >= 0, key
    record = _session_budget_review_diagnostic(caplog)
    assert record["evidence_diagnostics"] == diagnostics
    assert sentinel not in caplog.text
    assert sentinel not in json.dumps(saved)


async def test_agent_session_budget_coordinator_after_turn_diagnostics(
    tmp_path, monkeypatch, caplog
):
    import ai_reviewer.review as review_module

    sentinel = "COORDINATOR-AFTER-TURN-SECRET-SENTINEL"
    monkeypatch.setattr(review_module, "MAX_SESSION_BYTES", review_module.MAX_SESSION_BYTES)
    database = tmp_path / "session-after-turn.db"
    queue = SQLiteQueue(database)

    class Model:
        def __init__(self):
            self.turn_calls = 0
            self.expected_bytes = 0
            self.expected_limit = 0

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            turn = AgentTurn("", "end_turn", ({"type": "text", "text": sentinel},))
            after = [*messages, {"role": "assistant", "content": list(turn.assistant_content)}]
            initial_bytes = len(json.dumps(messages, ensure_ascii=False).encode())
            after_bytes = len(json.dumps(after, ensure_ascii=False).encode())
            limit = initial_bytes + (after_bytes - initial_bytes) // 2
            assert initial_bytes <= limit < after_bytes
            review_module.MAX_SESSION_BYTES = limit
            self.expected_bytes = after_bytes
            self.expected_limit = limit
            return turn

    model = Model()
    gitlab = FakeGitLab(HEAD, [DIFF])
    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, model, checkpoint_store=queue).review(
            ReviewRequest(7, 3, HEAD, checkpoint_key="session-after-turn")
        )

    assert result.gate_status == "error"
    assert model.turn_calls == 1
    saved = _load_checkpoint(database)
    assert saved["error_code"] == "agent_session_budget"
    diagnostics = saved["evidence_diagnostics"]
    assert diagnostics == {
        "trigger": "coordinator_after_turn",
        "bytes": model.expected_bytes,
        "limit_bytes": model.expected_limit,
        "message_count": 2,
        "round": 1,
        "assistant_items": 1,
    }
    for key, value in diagnostics.items():
        if key != "trigger":
            assert type(value) is int and value >= 0, key
    record = _session_budget_review_diagnostic(caplog)
    assert record["evidence_diagnostics"] == diagnostics
    assert sentinel not in caplog.text
    assert sentinel not in json.dumps(saved)
