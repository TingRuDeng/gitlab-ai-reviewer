import asyncio
import json
import sqlite3
from contextlib import suppress

import httpx
import pytest

from ai_reviewer import cli
from ai_reviewer.config import WorkerSettings
from ai_reviewer.gitlab import GitLabClient
from ai_reviewer.notices import QueuedReviewNotifier
from ai_reviewer.queue import QueueUnavailableError, SQLiteQueue
from ai_reviewer.runtime import build_worker

SHA = "a" * 40


def event(iid):
    return json.dumps(
        {
            "object_kind": "merge_request",
            "project": {"id": 7},
            "object_attributes": {
                "iid": iid,
                "action": "open",
                "state": "opened",
                "draft": False,
                "target_branch": "dev",
                "last_commit": {"id": SHA},
            },
        }
    ).encode()


class GitLabHTTP:
    def __init__(self):
        self.notes = {}
        self.history_notes = {}
        self.writes = []
        self.queued = asyncio.Event()
        self.finished = asyncio.Event()

    def __call__(self, request):
        parts = request.url.path.split("/")
        iid = int(parts[6])
        body = json.loads(request.content) if request.content else {}
        if request.method == "GET":
            if parts[-1] == "notes":
                return httpx.Response(
                    200,
                    headers={"X-Next-Page": ""},
                    json=self.history_notes.get(iid, []),
                )
            if parts[-1] == "discussions":
                return httpx.Response(200, json=[self.notes[iid]] if iid in self.notes else [])
            if parts[-1] == "diffs":
                return httpx.Response(
                    200,
                    json=[
                        {
                            "old_path": "a.py",
                            "new_path": "a.py",
                            "diff": "@@ -1 +1 @@\n-old\n+new\n",
                            "new_file": False,
                            "deleted_file": False,
                            "renamed_file": False,
                        }
                    ],
                )
            return httpx.Response(
                200, json={"sha": SHA, "state": "opened", "draft": False, "target_branch": "dev"}
            )
        if parts[-1] == "notes" and request.method == "POST":
            note = {
                "id": len(self.history_notes.get(iid, [])) + 1,
                "body": body["body"],
                "author": {"id": 42},
            }
            self.history_notes.setdefault(iid, []).append(note)
            return httpx.Response(201, json=note)
        self.writes.append((iid, request.method, body))
        if request.method == "POST":
            self.notes[iid] = {
                "id": f"discussion-{iid}",
                "individual_note": False,
                "notes": [
                    {
                        "id": 11,
                        "body": body["body"],
                        "author": {"id": 42},
                        "resolvable": True,
                        "resolved": False,
                        "resolved_by": None,
                    }
                ],
            }
        elif "body" in body:
            self.notes[iid]["notes"][0]["body"] = body["body"]
        else:
            self.notes[iid]["notes"][0].update(
                resolved=body["resolved"], resolved_by={"id": 42} if body["resolved"] else None
            )
        if iid == 2 and "phase=queued" in self.notes[iid]["notes"][0]["body"]:
            self.queued.set()
        if iid == 2 and self.notes[iid]["notes"][0]["resolved"]:
            self.finished.set()
        return httpx.Response(201 if request.method == "POST" else 200, json=self.notes[iid])


@pytest.mark.asyncio
async def test_busy_worker_announces_next_mr_and_reuses_discussion(tmp_path, monkeypatch):
    settings = WorkerSettings(
        database_path=tmp_path / "queue.db",
        gitlab_base_url="https://git.test",
        gitlab_project_token="test",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        openai_base_url="https://relay.test",
        openai_api_key="test",
        openai_model="test",
    )
    gitlab = GitLabHTTP()
    entered, release = asyncio.Event(), asyncio.Event()

    class Model:
        calls = 0

        async def review(self, prompt):
            self.calls += 1
            if self.calls == 1:
                entered.set()
                await release.wait()
            return '{"summary":"ok","findings":[]}'

    async with httpx.AsyncClient(transport=httpx.MockTransport(gitlab)) as http:
        worker = build_worker(settings, http)
        worker._reconciler = None
        model = Model()
        worker._coordinator._model = model
        worker._queue.enqueue("first", event(1))
        monkeypatch.setattr(cli, "WorkerSettings", lambda: settings)
        monkeypatch.setattr(cli, "build_worker", lambda settings, client: worker)
        monkeypatch.setattr(cli, "QUEUED_NOTICE_INTERVAL_SECONDS", 0.01, raising=False)
        task = asyncio.create_task(cli._run_worker(once=False))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            worker._queue.enqueue("second", event(2))
            await asyncio.wait_for(gitlab.queued.wait(), 0.5)
            assert model.calls == 1
            with sqlite3.connect(settings.database_path) as c:
                assert c.execute(
                    "SELECT status,attempts,review_model_calls FROM deliveries WHERE delivery_id=?",
                    ("second",),
                ).fetchone() == ("queued", 0, 0)
                assert (
                    c.execute(
                        "SELECT model_calls FROM review_budgets WHERE review_key=?", (f"7:2:{SHA}",)
                    ).fetchone()
                    is None
                )
            release.set()
            await asyncio.wait_for(gitlab.finished.wait(), 3)
            assert model.calls == 2
            assert sum(iid == 2 and method == "POST" for iid, method, _ in gitlab.writes) == 1
            assert "status=passed" in gitlab.notes[2]["notes"][0]["body"]
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


def client_for(http):
    return GitLabClient(
        base_url="https://git.test",
        token="test",
        reviewer_user_id=42,
        http_client=http,
        allowed_target_branches=frozenset({"dev"}),
    )


def notifier_for(queue, client):
    return QueuedReviewNotifier(
        queue, client, allowed_projects=frozenset({7}), allowed_target_branches=frozenset({"dev"})
    )


def seed_note(gitlab, body, *, resolved=False, actor=None):
    gitlab(
        httpx.Request(
            "POST",
            "https://git.test/api/v4/projects/7/merge_requests/2/discussions",
            json={"body": body},
        )
    )
    gitlab.notes[2]["notes"][0].update(
        resolved=resolved, resolved_by={"id": actor} if actor else None
    )
    gitlab.writes.clear()


@pytest.mark.asyncio
async def test_notices_paginate_dedupe_restart_without_changing_queue(tmp_path):
    queue = SQLiteQueue(tmp_path / "queue.db")
    for iid in range(1, 106):
        queue.enqueue(f"delivery-{iid:03}", event(iid))
    with sqlite3.connect(tmp_path / "queue.db") as c:
        c.execute("UPDATE deliveries SET created_at=1")
        # 兼容历史遗留的同 SHA 多条记录；新 enqueue 已有活跃任务去重。
        c.execute(
            "INSERT INTO deliveries SELECT 'legacy-duplicate',payload,status,attempts,"
            "available_at,locked_at,lease_id,error_code,review_model_calls,created_at,updated_at "
            "FROM deliveries WHERE delivery_id='delivery-001'"
        )
        before = c.execute("SELECT * FROM deliveries ORDER BY delivery_id").fetchall()
    assert len(queue.list_queued()) == 100
    first = queue.list_queued()[-1]
    assert len(queue.list_queued(after=(first.created_at, first.delivery_id))) == 6
    gitlab = GitLabHTTP()
    async with httpx.AsyncClient(transport=httpx.MockTransport(gitlab)) as http:
        notifier = notifier_for(queue, client_for(http))
        await notifier.scan_once()
        await notifier.scan_once()
        await notifier_for(queue, client_for(http)).scan_once()
        assert len(gitlab.notes) == 105
        assert len(gitlab.writes) == 105
        claimed = queue.claim_next()
        assert claimed is not None
        await notifier.scan_once()
        assert all(item[0] != claimed.delivery_id for item in notifier._announced)
    with sqlite3.connect(tmp_path / "queue.db") as c:
        after = c.execute(
            "SELECT * FROM deliveries WHERE delivery_id != ? ORDER BY delivery_id",
            (claimed.delivery_id,),
        ).fetchall()
        assert after == [row for row in before if row[0] != claimed.delivery_id]
        assert c.execute("SELECT count(*) FROM review_budgets").fetchone() == (0,)


@pytest.mark.parametrize(
    "status,resolved,actor",
    [
        ("pending", False, None),
        ("passed", False, None),
        ("passed", True, 42),
        ("failed", False, None),
        ("conditional", True, 42),
        ("error", False, None),
        ("pending phase=queued", True, 99),
        ("passed", True, 99),
    ],
)
@pytest.mark.asyncio
async def test_queued_notice_preserves_current_review_and_human_decisions(status, resolved, actor):
    gitlab = GitLabHTTP()
    body = (
        f"<!-- gitlab-ai-reviewer:v1 -->\n<!-- gitlab-ai-review-result:v1 status={status} -->\n"
        f"<!-- gitlab-ai-review sha:{SHA} -->"
    )
    seed_note(gitlab, body, resolved=resolved, actor=actor)
    async with httpx.AsyncClient(transport=httpx.MockTransport(gitlab)) as http:
        assert not await client_for(http).announce_queued_review(
            7, 2, SHA, queue_guard=lambda: True
        )
    assert not gitlab.writes
    assert gitlab.notes[2]["notes"][0]["body"] == body
    assert gitlab.notes[2]["notes"][0]["resolved"] == resolved


@pytest.mark.parametrize(
    "change",
    [
        {"state": "closed"},
        {"draft": True},
        {"target_branch": "main"},
        {"sha": "b" * 40},
    ],
)
@pytest.mark.asyncio
async def test_queued_notice_checks_current_mr_scope(change):
    gitlab = GitLabHTTP()

    def handler(request):
        response = gitlab(request)
        if request.method == "GET" and request.url.path.endswith("/2"):
            return httpx.Response(200, json={**response.json(), **change})
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        assert not await client_for(http).announce_queued_review(
            7, 2, SHA, queue_guard=lambda: True
        )
    assert not gitlab.writes


@pytest.mark.asyncio
async def test_notifier_recovers_after_transport_error_and_lost_post_response(tmp_path, caplog):
    queue = SQLiteQueue(tmp_path / "queue.db")
    queue.enqueue("second", event(2))
    gitlab = GitLabHTTP()
    broken = True
    lost = True

    def handler(request):
        nonlocal lost
        if broken:
            raise httpx.ReadTimeout("secret-url-and-prompt", request=request)
        response = gitlab(request)
        if request.method == "POST" and lost:
            lost = False
            raise httpx.ReadTimeout("secret-lost-response", request=request)
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        notifier = notifier_for(queue, client_for(http))
        await notifier.scan_once()
        assert not notifier._announced
        broken = False
        await notifier.scan_once()
        await notifier.scan_once()
    assert len(gitlab.writes) == 1
    assert "gitlab_transport" in caplog.text
    assert "secret-" not in caplog.text
    assert queue.list_queued()[0].delivery_id == "second"


@pytest.mark.asyncio
async def test_claimed_delivery_waiting_for_note_lock_cannot_publish_queued(tmp_path):
    queue = SQLiteQueue(tmp_path / "queue.db")
    queue.enqueue("second", event(2))
    delivery = queue.list_queued()[0]
    gitlab = GitLabHTTP()
    async with httpx.AsyncClient(transport=httpx.MockTransport(gitlab)) as http:
        client = client_for(http)
        lock = client._note_locks.setdefault((7, 2), asyncio.Lock())
        await lock.acquire()
        task = asyncio.create_task(
            client.announce_queued_review(7, 2, SHA, queue_guard=lambda: queue.is_queued(delivery))
        )
        await asyncio.sleep(0)
        assert queue.claim_next() is not None
        lock.release()
        assert not await task
    assert not gitlab.writes


@pytest.mark.asyncio
async def test_queued_notice_does_not_overwrite_remote_final_during_preflight():
    gitlab = GitLabHTTP()
    checks = 0
    final = (
        "<!-- gitlab-ai-reviewer:v1 -->\n<!-- gitlab-ai-review-result:v1 status=passed -->\n"
        f"<!-- gitlab-ai-review sha:{SHA} -->"
    )

    def handler(request):
        nonlocal checks
        if request.method == "GET" and request.url.path.endswith("/2"):
            checks += 1
            if checks == 2:
                seed_note(gitlab, final, resolved=True, actor=99)
        return gitlab(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        assert not await client_for(http).announce_queued_review(
            7, 2, SHA, queue_guard=lambda: True
        )
    assert not gitlab.writes
    assert gitlab.notes[2]["notes"][0]["body"] == final


@pytest.mark.parametrize("status", [404, 429, 500, 503])
@pytest.mark.asyncio
async def test_http_failure_retries_without_mutating_delivery(tmp_path, caplog, status):
    queue = SQLiteQueue(tmp_path / "queue.db")
    queue.enqueue("second", event(2))
    before = queue.list_queued()
    gitlab = GitLabHTTP()
    failed = True

    def handler(request):
        if failed:
            return httpx.Response(status, text="secret-response")
        return gitlab(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        notifier = notifier_for(queue, client_for(http))
        await notifier.scan_once()
        assert not notifier._announced
        failed = False
        await notifier.scan_once()
        assert notifier._announced
    assert queue.list_queued() == before
    assert len(gitlab.writes) == 1
    assert f"gitlab_http_{status}" in caplog.text
    assert "secret-response" not in caplog.text


@pytest.mark.asyncio
async def test_queue_scan_failure_recovers_and_does_not_touch_budget(tmp_path, monkeypatch, caplog):
    queue = SQLiteQueue(tmp_path / "queue.db")
    queue.enqueue("second", event(2))
    original = queue.list_queued

    def unavailable(**kwargs):
        raise QueueUnavailableError("secret-path")

    gitlab = GitLabHTTP()
    async with httpx.AsyncClient(transport=httpx.MockTransport(gitlab)) as http:
        notifier = notifier_for(queue, client_for(http))
        monkeypatch.setattr(queue, "list_queued", unavailable)
        await notifier.scan_once()
        assert not notifier._announced
        monkeypatch.setattr(queue, "list_queued", original)
        await notifier.scan_once()
    with sqlite3.connect(tmp_path / "queue.db") as c:
        assert c.execute("SELECT attempts,review_model_calls FROM deliveries").fetchall() == [
            (0, 0)
        ]
        assert c.execute("SELECT count(*) FROM review_budgets").fetchone() == (0,)
    assert "queue_unavailable" in caplog.text
    assert "secret-path" not in caplog.text


@pytest.mark.asyncio
async def test_old_sha_queued_update_reuses_discussion_and_post_write_fence():
    gitlab = GitLabHTTP()
    old = (
        "<!-- gitlab-ai-reviewer:v1 -->\n<!-- gitlab-ai-review-result:v1 status=passed -->\n"
        "<!-- gitlab-ai-review sha:" + "b" * 40 + " -->"
    )
    seed_note(gitlab, old, resolved=True, actor=42)
    async with httpx.AsyncClient(transport=httpx.MockTransport(gitlab)) as http:
        assert await client_for(http).announce_queued_review(7, 2, SHA, queue_guard=lambda: True)
    assert all(method == "PUT" for _, method, _ in gitlab.writes)
    assert "phase=queued" in gitlab.notes[2]["notes"][0]["body"]
    assert not gitlab.notes[2]["notes"][0]["resolved"]

    gitlab = GitLabHTTP()

    def handler(request):
        response = gitlab(request)
        if gitlab.writes and request.method == "GET" and request.url.path.endswith("/2"):
            return httpx.Response(200, json={**response.json(), "sha": "b" * 40})
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        assert not await client_for(http).announce_queued_review(
            7, 2, SHA, queue_guard=lambda: True
        )
    assert len(gitlab.writes) == 1  # 写后发现竞态，不删除远端评论作为补偿。
