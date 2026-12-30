import asyncio
import copy
import json
import logging

import httpx
import pytest
from pydantic import ValidationError
from test_claude_messages import Chunks, frame, stream_events
from test_hybrid_review import HybridGitLab, coordinator, end_turn, finding, tool_turn
from test_model import _response, _sse_event, _successful_sse
from test_review import FakeGitLab

from ai_reviewer.channels import (
    Channel,
    ModelChannels,
    restore_single_channel_calls,
)
from ai_reviewer.config import WorkerSettings
from ai_reviewer.diffing import DiffFile
from ai_reviewer.evidence import MAX_SEMANTIC_STAGE_TURNS
from ai_reviewer.model_errors import ChannelFailure, retry_after_seconds
from ai_reviewer.review import ReviewRequest
from ai_reviewer.runtime import build_worker

CHANNELS = [
    {
        "id": "claude",
        "base_url": "https://claude.test/v1",
        "api_key_env": "TEST_CLAUDE_KEY",
        "model": "test-claude-model",
        "api_mode": "claude_messages",
        "reasoning_effort": "high",
        "max_output_tokens": 128000,
    },
    {
        "id": "gpt",
        "base_url": "https://gpt.test/v1",
        "api_key_env": "TEST_GPT_KEY",
        "model": "test-gpt-model",
        "api_mode": "responses_sse",
        "reasoning_effort": "high",
    },
]
RESULT = '{"summary":"调整执行状态展示。","findings":[]}'
DIFFS = [DiffFile("app.py", "@@ -1 +1 @@\n-old()\n+new()\n")]


def settings_for(tmp_path, monkeypatch, *, legacy=True, channels=None, **overrides):
    monkeypatch.setenv(
        "AI_REVIEW_MODEL_CHANNELS", json.dumps(CHANNELS if channels is None else channels)
    )
    monkeypatch.setenv("TEST_CLAUDE_KEY", "secret-claude-key")
    monkeypatch.setenv("TEST_GPT_KEY", "secret-gpt-key")
    values = {
        "database_path": tmp_path / "reviewer.db",
        "gitlab_base_url": "https://git.test",
        "gitlab_project_token": "secret-gitlab-token",
        "gitlab_reviewer_user_id": 1,
        "allowed_projects": {7},
    }
    if legacy:
        values.update(
            openai_base_url="https://claude.test/v1",
            openai_api_key="secret-claude-key",
            openai_model="test-claude-model",
            openai_api_mode="claude_messages",
            openai_max_output_tokens=128000,
        )
    values.update(overrides)
    return WorkerSettings(**values)


def event(iid=3, sha="a" * 40):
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
                "last_commit": {"id": sha},
            },
        }
    ).encode()


def successful(request, result=RESULT):
    if request.url.host == "claude.test":
        return httpx.Response(200, content=b"".join(stream_events(result)))
    return httpx.Response(200, content=_successful_sse(result))


def wire_worker(settings, client, gitlab=None):
    worker = build_worker(settings, client)
    gitlab = gitlab or FakeGitLab(current_sha="a" * 40, diffs=DIFFS)
    worker._coordinator._gitlab = gitlab
    worker._reconciler = None
    return worker, gitlab


def channel_pool(tmp_path, monkeypatch, clock):
    settings = settings_for(tmp_path, monkeypatch)
    return ModelChannels(
        tuple(Channel(channel, object()) for channel in settings.model_channels),
        clock=lambda: clock[0],
    )


async def test_worker_rotates_after_claude_failure_and_uses_backup_during_cooldown(
    tmp_path, monkeypatch, caplog
):
    settings = settings_for(tmp_path, monkeypatch)
    requests = []

    def handle(request):
        requests.append(request)
        if request.url.host == "claude.test":
            return httpx.Response(
                503, json={"error": {"type": "overloaded_error", "message": "private-response"}}
            )
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("first", event())
        with caplog.at_level(logging.INFO):
            assert await worker.run_once() == "processed"
            worker._queue.enqueue("second", event(iid=4))
            assert await worker.run_once() == "processed"
        with worker._queue._connect() as db:
            assert dict(db.execute("SELECT delivery_id,review_model_calls FROM deliveries")) == {
                "first": 2,
                "second": 1,
            }
        assert all(status == "passed" for status, _ in gitlab.published)
        assert "test-gpt-model" in gitlab.published[0][1]
        assert "test-claude-model" in gitlab.published[0][1]
    assert [r.url.host for r in requests] == ["claude.test", "gpt.test", "gpt.test"]
    claude_body, gpt_body = [json.loads(r.content) for r in requests[:2]]
    assert requests[0].headers["x-api-key"] == "secret-claude-key"
    assert requests[1].headers["authorization"] == "Bearer secret-gpt-key"
    assert claude_body["max_tokens"] == 128000
    assert claude_body["output_config"]["effort"] == "high"
    assert gpt_body["reasoning"] == {"effort": "high"}
    assert "max_output_tokens" not in gpt_body
    assert not any(
        text in caplog.text
        for text in ("secret-claude-key", "secret-gpt-key", "private-response", "+new()")
    )


async def test_agent_worker_rotates_from_claude_to_gpt_with_responses_turn(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, monkeypatch, review_mode="agent")
    requests = []
    output_text = '{"summary":"已核对变更。","findings":[]}'
    output_item = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": output_text}],
    }

    def handle(request):
        requests.append(request)
        if request.url.host == "claude.test":
            return httpx.Response(503, json={"error": {"type": "overloaded_error"}})
        events = [
            _sse_event("response.created", response=_response(status="in_progress")),
            _sse_event("response.output_item.added", output_index=0, item=output_item),
            _sse_event(
                "response.content_part.added",
                output_index=0,
                content_index=0,
                part={"type": "output_text", "text": ""},
            ),
            _sse_event(
                "response.output_text.delta",
                output_index=0,
                content_index=0,
                item_id="msg_1",
                delta=output_text,
            ),
            _sse_event(
                "response.output_text.done",
                output_index=0,
                content_index=0,
                item_id="msg_1",
                text=output_text,
            ),
            _sse_event(
                "response.content_part.done",
                output_index=0,
                content_index=0,
                part={"type": "output_text", "text": output_text},
            ),
            _sse_event("response.output_item.done", output_index=0, item=output_item),
            _sse_event(
                "response.completed",
                response={
                    **_response(status="completed"),
                    "output": [output_item],
                    "usage": {"input_tokens": 12, "output_tokens": 8},
                },
            ),
        ]
        return httpx.Response(200, content=b"".join(events))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("agent-failover", event())
        assert await worker.run_once() == "processed"

    assert [request.url.host for request in requests] == ["claude.test", "gpt.test"]
    assert gitlab.published[-1][0] == "passed"
    assert "test-gpt-model" in gitlab.published[-1][1]
    assert json.loads(requests[1].content)["store"] is False


def test_channels_do_not_require_legacy_model_configuration(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, monkeypatch, legacy=False)
    assert [channel.id for channel in settings.model_channels] == ["claude", "gpt"]
    assert "secret-claude-key" not in repr(settings)


@pytest.mark.parametrize(
    "change",
    [
        {"id": "claude"},
        {"api_key_env": "DOES_NOT_EXIST"},
        {"base_url": "https://user:private@relay.test"},
        {"base_url": "http://relay.test"},
        {"max_output_tokens": 0},
        {"max_output_tokens": True},
        {"reasoning_effort": "bad"},
        {"api_key": "private-key-inline"},
    ],
)
def test_invalid_channels_are_rejected_without_exposing_credentials(tmp_path, monkeypatch, change):
    channels = copy.deepcopy(CHANNELS)
    channels[1].update(change)
    with pytest.raises(ValidationError) as caught:
        settings_for(tmp_path, monkeypatch, channels=channels)
    assert "private-key-inline" not in str(caught.value)
    assert "secret-gitlab-token" not in str(caught.value)


def test_agent_rejects_chat_completions_channels(tmp_path, monkeypatch):
    channels = copy.deepcopy(CHANNELS)
    channels[0]["api_mode"] = "chat_completions"
    with pytest.raises(ValidationError):
        settings_for(tmp_path, monkeypatch, review_mode="agent", channels=channels)


async def test_primary_failure_falls_back_during_cooldown_and_returns_after_expiry(
    tmp_path, monkeypatch
):
    settings = settings_for(tmp_path, monkeypatch)
    failed_host = ["claude.test"]
    seen = []
    clock = [100.0]

    def handle(request):
        seen.append(request.url.host)
        if request.url.host == failed_host[0]:
            return httpx.Response(503)
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, _ = wire_worker(settings, client)
        channels = worker._coordinator._channels
        channels._clock = lambda: clock[0]
        worker._queue.enqueue("one", event(3))
        assert await worker.run_once(now=100) == "processed"
        assert channels._consecutive_failures == [1, 0]
        assert channels._unavailable_until == [160.0, 0.0]
        clock[0] = 130
        worker._queue.enqueue("two", event(4))
        assert await worker.run_once(now=130) == "processed"
        assert channels._consecutive_failures == [1, 0]
        clock[0] = 161
        failed_host[0] = None
        worker._queue.enqueue("three", event(5))
        assert await worker.run_once(now=161) == "processed"
        assert channels._consecutive_failures == [0, 0]
        assert channels._unavailable_until == [160.0, 0.0]
    assert seen == ["claude.test", "gpt.test", "gpt.test", "claude.test"]


@pytest.mark.parametrize(
    "status,error_type,delay",
    [(503, None, 60), (429, None, 180), (401, None, 300), (400, "insufficient_quota", 300)],
)
async def test_all_channels_down_defers_until_cooldown_without_extra_calls(
    tmp_path, monkeypatch, status, error_type, delay
):
    settings = settings_for(tmp_path, monkeypatch)
    sent = []
    clock = [100.0]

    def handle(request):
        sent.append(request)
        return httpx.Response(
            status,
            headers={"Retry-After": "180"} if status == 429 else {},
            json={"error": {"type": error_type, "message": "private-error"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._coordinator._channels._clock = lambda: clock[0]
        worker._queue.enqueue("one", event())
        assert await worker.run_once(now=100) == "retrying"
        with worker._queue._connect() as db:
            row = db.execute(
                "SELECT available_at,review_model_calls,error_code FROM deliveries"
            ).fetchone()
        assert tuple(row) == (100 + delay, 2, "model_channels_unavailable")
        assert await worker.run_once(now=100 + delay - 1) == "idle"
        assert len(sent) == 2
        assert gitlab.published == []


@pytest.mark.parametrize(
    "status,payload",
    [
        (400, {"type": "insufficient_quota"}),
        (402, {"type": "billing_error"}),
        (404, {"code": "model_not_found"}),
        (403, {"type": "permission_error"}),
    ],
)
async def test_explicit_channel_errors_allow_rotation(tmp_path, monkeypatch, status, payload):
    settings = settings_for(tmp_path, monkeypatch)
    hosts = []

    def handle(request):
        hosts.append(request.url.host)
        if request.url.host == "claude.test":
            return httpx.Response(status, json={"error": {**payload, "message": "private-error"}})
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, _ = wire_worker(settings, client)
        worker._queue.enqueue("one", event())
        assert await worker.run_once() == "processed"
    assert hosts == ["claude.test", "gpt.test"]


async def test_stage_one_responses_sse_non_2xx_rotates_and_honors_retry_after(
    tmp_path, monkeypatch
):
    channels = copy.deepcopy(CHANNELS)
    channels[0]["api_mode"] = "responses_sse"
    settings = settings_for(tmp_path, monkeypatch, channels=channels)
    seen = []
    clock = [100.0]

    def handle(request):
        seen.append((request.url.host, request.url.path))
        if request.url.host == "claude.test":
            return httpx.Response(
                400,
                headers={"Retry-After": "500"},
                json={"error": {"code": "insufficient_quota", "message": "private-error"}},
            )
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        pool = worker._coordinator._channels
        pool._clock = lambda: clock[0]
        worker._queue.enqueue("one", event())
        assert await worker.run_once(now=100) == "processed"
        assert pool._consecutive_failures == [1, 0]
        assert pool._unavailable_until == [600.0, 0.0]
    assert seen == [("claude.test", "/v1/responses"), ("gpt.test", "/v1/responses")]
    assert gitlab.published[-1][0] == "passed"
    assert "test-gpt-model" in gitlab.published[-1][1]
    assert "private-error" not in gitlab.published[-1][1]


async def test_stream_overload_discards_partial_text_before_rotation(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, monkeypatch)
    requests = []

    def handle(request):
        requests.append(request)
        if request.url.host == "claude.test":
            return httpx.Response(
                200,
                content=b"".join(
                    [
                        *stream_events("private-incomplete-result")[:3],
                        frame(
                            "error", error={"type": "overloaded_error", "message": "private-error"}
                        ),
                    ]
                ),
            )
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("one", event())
        assert await worker.run_once() == "processed"
        assert "private-incomplete-result" not in gitlab.published[-1][1]
    assert len(requests) == 2


@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(400, json={"error": {"message": "quota exhausted but unclassified"}}),
        httpx.Response(404, json={"error": {"type": "not_found_error"}}),
        httpx.Response(200, content=b"data: not-json\n\n"),
        httpx.Response(200, content=b"".join(stream_events("not-json"))),
        httpx.Response(
            200,
            content=b"".join(
                [
                    *stream_events()[:4],
                    frame("message_delta", delta={"stop_reason": "max_tokens"}),
                    frame("message_stop"),
                ]
            ),
        ),
        httpx.Response(
            200, content=frame("error", error={"type": "unknown", "message": "private"})
        ),
    ],
)
async def test_validation_and_unclassified_errors_never_rotate(tmp_path, monkeypatch, failure):
    settings = settings_for(tmp_path, monkeypatch)
    sent = []

    def handle(request):
        sent.append(request.url.host)
        return httpx.Response(failure.status_code, content=failure.content)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("one", event())
        await worker.run_once()
        assert not any(status == "passed" for status, _ in gitlab.published)
    assert sent and set(sent) == {"claude.test"}


async def test_cancellation_does_not_rotate_or_log_a_success(tmp_path, monkeypatch, caplog):
    settings = settings_for(tmp_path, monkeypatch)
    started = asyncio.Event()
    seen = []

    async def handle(request):
        seen.append(request.url.host)
        started.set()
        await asyncio.Event().wait()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("one", event())
        with caplog.at_level(logging.INFO):
            task = asyncio.create_task(worker.run_once())
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not gitlab.published
        records = [
            json.loads(r.message.split("channel_call ", 1)[1])
            for r in caplog.records
            if r.message.startswith("channel_call ")
        ]
        assert records[-1]["error_code"] == "cancelled"
        assert worker._coordinator._channels._unavailable_until == [0.0, 0.0]
        assert worker._coordinator._channels._consecutive_failures == [0, 0]
    assert seen == ["claude.test"]


def checkpoints(queue):
    with queue._connect() as db:
        return [
            json.loads(row[0])
            for row in db.execute("SELECT result_json FROM review_checkpoints ORDER BY batch_index")
        ]


async def test_restart_resumes_batches_with_original_channels_and_failed_attempts(
    tmp_path, monkeypatch
):
    settings = settings_for(
        tmp_path, monkeypatch, max_total_chars=1000, max_chars_per_file=1000, max_review_batches=4
    )
    gitlab = FakeGitLab(
        current_sha="a" * 40,
        diffs=[
            DiffFile(f"{name}.py", "@@ -1 +1 @@\n-" + "a" * 280 + "\n+" + "b" * 280 + "\n")
            for name in ("first", "second")
        ],
    )
    seen = []
    recovering = [False]

    def handle(request):
        seen.append(request.url.host)
        if len(seen) > 1 and not recovering[0]:
            return httpx.Response(503)
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, _ = wire_worker(settings, client, gitlab)
        worker._coordinator._channels._clock = lambda: 100
        worker._queue.enqueue("one", event())
        assert await worker.run_once(now=100) == "retrying"
        saved = checkpoints(worker._queue)
        assert [row["status"] for row in saved] == ["succeeded", "failed"]
        assert saved[0]["channel_calls"][0]["model"] == "test-claude-model"
        assert [call["error_code"] for call in saved[1]["channel_calls"]] == [
            "server_error",
            "server_error",
        ]
        recovering[0] = True
        restarted, _ = wire_worker(settings, client, gitlab)
        assert await restarted.run_once(now=200) == "processed"
        assert seen == ["claude.test", "claude.test", "gpt.test", "claude.test"]
        assert gitlab.published[-1][0] == "passed"
        assert "test-claude-model × 3" in gitlab.published[-1][1]  # noqa: RUF001
        assert "test-gpt-model × 1" in gitlab.published[-1][1]  # noqa: RUF001
        assert sum(row["model_calls"] for row in checkpoints(worker._queue)) == 4
        assert "secret-" not in json.dumps(checkpoints(worker._queue))


def agent_protocol_call(channel, *, error_code):
    return {
        "channel": channel.settings.id,
        "model": channel.settings.model,
        "fingerprint": channel.fingerprint,
        "stage": "initial",
        "batch": 0,
        "error_code": error_code,
    }


async def test_multichannel_restore_calls_enforces_optional_max_calls(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, monkeypatch)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200))
    ) as client:
        worker, _ = wire_worker(settings, client)
        channels = worker._coordinator._channels
        call = agent_protocol_call(channels.channels[0], error_code=None)
        payload = {"channel_calls": [call], "model_calls": 1}

        assert channels.restore_calls(payload, 0, max_calls=1) == (call,)
        assert channels.restore_calls(payload, 0, max_calls=0) is None
        assert channels.restore_calls({"model_calls": 0}, 0, max_calls=24) is None


@pytest.mark.parametrize(
    "error_code",
    [
        "agent_protocol_invalid",
        "agent_stage_budget",
        "agent_duplicate_tool_id",
        "agent_invalid_terminal",
        "agent_tool_budget",
        "agent_session_budget",
        "agent_invalid_tool_arguments",
        "agent_unknown_tool",
        "unknown_agent_error",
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
        "invalid_evidence_reference",
        "invalid_context_check",
        "context_check_required",
    ],
)
async def test_channel_checkpoint_restores_agent_protocol_invalid_calls(
    tmp_path, monkeypatch, error_code
):
    settings = settings_for(tmp_path, monkeypatch)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200))
    ) as client:
        worker, _ = wire_worker(settings, client)
        channel = worker._coordinator._channels.channels[0]
        call = agent_protocol_call(channel, error_code=error_code)
        restored = worker._coordinator._channels.restore_calls(
            {"channel_calls": [call], "model_calls": 1}, 0
        )

    if error_code in {
        "agent_protocol_invalid",
        "agent_stage_budget",
        "agent_duplicate_tool_id",
        "agent_invalid_terminal",
        "agent_tool_budget",
        "agent_session_budget",
        "agent_invalid_tool_arguments",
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
        "invalid_evidence_reference",
        "invalid_context_check",
        "context_check_required",
    }:
        assert restored == (call,)
    else:
        assert restored is None


@pytest.mark.parametrize(
    "error_code",
    [
        "agent_protocol_invalid",
        "agent_stage_budget",
        "agent_duplicate_tool_id",
        "agent_invalid_terminal",
        "agent_tool_budget",
        "agent_session_budget",
        "agent_invalid_tool_arguments",
        "agent_unknown_tool",
        "unknown_agent_error",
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
        "invalid_evidence_reference",
        "invalid_context_check",
        "context_check_required",
    ],
)
def test_single_channel_checkpoint_restores_agent_protocol_invalid_calls(error_code):
    call = {
        "channel": "default",
        "model": "review-model",
        "fingerprint": "single-channel",
        "stage": "initial",
        "batch": 0,
        "error_code": error_code,
    }

    restored = restore_single_channel_calls(
        {"channel_calls": [call], "model_calls": 1}, 0, "review-model"
    )

    if error_code in {
        "agent_protocol_invalid",
        "agent_stage_budget",
        "agent_duplicate_tool_id",
        "agent_invalid_terminal",
        "agent_tool_budget",
        "agent_session_budget",
        "agent_invalid_tool_arguments",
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
        "invalid_evidence_reference",
        "invalid_context_check",
        "context_check_required",
    }:
        assert restored == (call,)
    else:
        assert restored is None


def hybrid_call(stage, *, model="review-model", batch=0, error_code=None):
    return {
        "channel": "default",
        "model": model,
        "fingerprint": "single-channel",
        "stage": stage,
        "batch": batch,
        "error_code": error_code,
    }


@pytest.mark.parametrize(
    "stages",
    [
        ["initial"],
        ["initial", "initial", "format_retry", "location_retry"],
        ["initial", "semantic"],
        ["initial"] + ["semantic"] * 4,
        ["initial"] + ["semantic"] * 5,
    ],
)
def test_hybrid_single_channel_restores_stage_one_and_two(stages):
    calls = [hybrid_call(stage) for stage in stages]
    payload = {"channel_calls": calls, "model_calls": len(calls)}
    assert restore_single_channel_calls(
        payload, 0, "review-model", review_mode="hybrid", max_calls=24
    ) == tuple(calls)


@pytest.mark.parametrize(
    "payload",
    [
        {"channel_calls": [hybrid_call("initial")], "model_calls": 2},
        {
            "channel_calls": [hybrid_call("semantic")] * (MAX_SEMANTIC_STAGE_TURNS + 1),
            "model_calls": MAX_SEMANTIC_STAGE_TURNS + 1,
        },
        {
            "channel_calls": [hybrid_call("initial") for _ in range(25)],
            "model_calls": 25,
        },
        {"channel_calls": [hybrid_call("unknown")], "model_calls": 1},
        {
            "channel_calls": [
                hybrid_call("initial"),
                hybrid_call("format_retry"),
                hybrid_call("format_retry"),
            ],
            "model_calls": 3,
        },
        {
            "channel_calls": [hybrid_call("format_conversion")],
            "model_calls": 1,
        },
        {
            "channel_calls": [
                hybrid_call("initial"),
                hybrid_call("location_retry"),
                hybrid_call("location_retry"),
            ],
            "model_calls": 4,
        },
        {"channel_calls": [hybrid_call("initial", batch=1)], "model_calls": 1},
        {"channel_calls": [hybrid_call("initial", model="other")], "model_calls": 1},
    ],
)
def test_hybrid_single_channel_rejects_invalid_attribution(payload):
    assert (
        restore_single_channel_calls(payload, 0, "review-model", review_mode="hybrid", max_calls=24)
        is None
    )


def test_agent_single_channel_keeps_strict_stage_set():
    calls = [hybrid_call("format_retry")]
    assert (
        restore_single_channel_calls({"channel_calls": calls, "model_calls": 1}, 0, "review-model")
        is None
    )


@pytest.mark.parametrize("mode", ["hybrid", "agent"])
@pytest.mark.parametrize(
    "error_code",
    [
        "evidence_incomplete",
        "evidence_page_incomplete",
        "invalid_evidence_reference",
        "invalid_context_check",
        "context_check_required",
    ],
)
def test_single_channel_restores_max_semantic_turns_and_evidence_errors(mode, error_code):
    stages = ["initial"] + ["semantic"] * MAX_SEMANTIC_STAGE_TURNS
    calls = [hybrid_call(stage) for stage in stages]
    calls[-1]["error_code"] = error_code
    payload = {"channel_calls": calls, "model_calls": len(calls)}

    assert restore_single_channel_calls(
        payload, 0, "review-model", review_mode=mode, max_calls=24
    ) == tuple(calls)


@pytest.mark.parametrize("mode", ["hybrid", "agent"])
def test_single_channel_rejects_over_max_semantic_turns(mode):
    stages = ["initial"] + ["semantic"] * (MAX_SEMANTIC_STAGE_TURNS + 1)
    calls = [hybrid_call(stage) for stage in stages]
    payload = {"channel_calls": calls, "model_calls": len(calls)}

    assert (
        restore_single_channel_calls(payload, 0, "review-model", review_mode=mode, max_calls=24)
        is None
    )


def test_single_channel_extended_turns_require_recorded_format_retry():
    stages = ["initial"] + ["semantic"] * (MAX_SEMANTIC_STAGE_TURNS + 1)
    calls = [hybrid_call(stage) for stage in stages]
    payload = {
        "channel_calls": calls,
        "model_calls": len(calls),
        "agent_calls": {"semantic": MAX_SEMANTIC_STAGE_TURNS + 1},
    }

    # 未记录末轮格式重试时仍按原上限拒绝第 7 次 semantic 调用。
    assert (
        restore_single_channel_calls(payload, 0, "review-model", review_mode="hybrid", max_calls=24)
        is None
    )

    payload["agent_calls"]["semantic_format_retry"] = 1
    assert restore_single_channel_calls(
        payload, 0, "review-model", review_mode="hybrid", max_calls=24
    ) == tuple(calls)

    # 脏布尔不能被当作 1 放宽额度。
    payload["agent_calls"]["semantic_format_retry"] = True
    assert (
        restore_single_channel_calls(payload, 0, "review-model", review_mode="hybrid", max_calls=24)
        is None
    )


@pytest.mark.parametrize(
    ("initial_calls", "semantic_calls", "markers", "accepted"),
    [
        (5, 6, {"initial_format_retry": 1}, True),
        (5, 7, {"initial_format_retry": 1, "semantic_format_retry": 1}, True),
        (5, 6, {}, False),
        (5, 7, {"initial_format_retry": 1}, False),
        (5, 6, {"initial_format_retry": True}, False),
        (5, 7, {"initial_format_retry": True, "semantic_format_retry": True}, False),
    ],
)
def test_agent_single_channel_total_limit_counts_format_retry_extension(
    initial_calls, semantic_calls, markers, accepted
):
    stages = ["initial"] * initial_calls + ["semantic"] * semantic_calls
    calls = [hybrid_call(stage) for stage in stages]
    payload = {
        "channel_calls": calls,
        "model_calls": len(calls),
        "agent_calls": {"initial": initial_calls, "semantic": semantic_calls, **markers},
    }

    restored = restore_single_channel_calls(
        payload, 0, "review-model", review_mode="agent", max_calls=24
    )

    assert (restored is not None) is accepted
    if accepted:
        assert restored == tuple(calls)


@pytest.mark.parametrize("failure", ["disconnect", "connect", "timeout", "total_timeout"])
async def test_transport_failure_after_partial_response_is_not_accepted(
    tmp_path, monkeypatch, failure
):
    settings = settings_for(tmp_path, monkeypatch, openai_total_timeout_seconds=0.05)
    seen = []

    async def handle(request):
        seen.append(request.url.host)
        if request.url.host == "claude.test":
            if failure == "total_timeout":
                await asyncio.Event().wait()
            if failure == "connect":
                raise httpx.ConnectError("private-connect-error", request=request)
            error = (
                httpx.ReadTimeout("private-timeout")
                if failure == "timeout"
                else httpx.RemoteProtocolError("private-disconnect")
            )
            return httpx.Response(
                200, stream=Chunks(stream_events("private-partial")[:3], error=error)
            )
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("one", event())
        assert await worker.run_once() == "processed"
        assert gitlab.published[-1][0] == "passed"
        assert "private-" not in gitlab.published[-1][1]
    assert seen == ["claude.test", "gpt.test"]


@pytest.mark.parametrize(
    "change", ["model", "reasoning_effort", "max_output_tokens", "api_mode", "api_key_env"]
)
async def test_changed_config_invalidates_result_without_resetting_ledger(
    tmp_path, monkeypatch, change
):
    settings = settings_for(tmp_path, monkeypatch, max_review_model_calls=1)
    sent = []

    def handle(request):
        sent.append(request)
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("one", event())
        assert await worker.run_once() == "processed"
        channels = copy.deepcopy(CHANNELS)
        channels[0][change] = {
            "model": "claude-opus-5",
            "reasoning_effort": "medium",
            "max_output_tokens": 5000,
            "api_mode": "responses_sse",
            "api_key_env": "ANOTHER_CLAUDE_KEY",
        }[change]
        monkeypatch.setenv("ANOTHER_CLAUDE_KEY", "another-secret-key")
        settings = settings_for(tmp_path, monkeypatch, channels=channels, max_review_model_calls=1)
        restarted, _ = wire_worker(settings, client, gitlab)
        restarted._queue.enqueue("two", event())
        await restarted.run_once()
        assert len(sent) == 1
        assert gitlab.published[-1][0] != "passed"
        assert "超出模型调用预算" in gitlab.published[-1][1]


async def test_budget_exhausted_cannot_buy_fallback_call(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, monkeypatch, max_review_model_calls=1)
    seen = []

    def handle(request):
        seen.append(request.url.host)
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("one", event())
        await worker.run_once()
        assert seen == ["claude.test"]
        assert gitlab.published[-1][0] != "passed"
        assert "超出模型调用预算" in gitlab.published[-1][1]
        assert checkpoints(worker._queue)[0]["model_calls"] == 1


@pytest.mark.parametrize("invalid", [[], None])
def test_empty_or_null_channel_list_is_not_legacy_mode(tmp_path, monkeypatch, invalid):
    settings_for(tmp_path, monkeypatch)
    monkeypatch.setenv("AI_REVIEW_MODEL_CHANNELS", json.dumps(invalid))
    with pytest.raises(ValidationError):
        WorkerSettings(
            gitlab_base_url="https://git.test",
            gitlab_project_token="secret",
            gitlab_reviewer_user_id=1,
            allowed_projects={7},
            openai_base_url="https://claude.test",
            openai_api_key="secret",
            openai_model="legacy",
        )


@pytest.mark.parametrize(
    "header,expected",
    [("200", 200), ("-1", 0), ("1.5", 0), ("NaN", 0), ("inf", 0), ("private-secret", 0), (None, 0)],
)
def test_retry_after_only_accepts_valid_delays(header, expected):
    assert retry_after_seconds(header) == expected


def test_retry_after_http_date(monkeypatch):
    monkeypatch.setattr("ai_reviewer.model_errors.time.time", lambda: 0)
    assert retry_after_seconds("Thu, 01 Jan 1970 00:05:00 GMT") == 300


@pytest.mark.parametrize("late_success", [True, False])
async def test_concurrent_mrs_keep_own_results_and_late_claude_cannot_reset_or_escalate_failures(
    tmp_path, monkeypatch, late_success, caplog
):
    settings = settings_for(tmp_path, monkeypatch, worker_concurrency=2)
    started, release = asyncio.Event(), asyncio.Event()
    seen = []

    async def handle(request):
        seen.append(request)
        if len(seen) == 1:
            started.set()
            await release.wait()
            return successful(request) if late_success else httpx.Response(503)
        if request.url.host == "claude.test":
            return httpx.Response(503)
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("one", event(3))
        worker._queue.enqueue("two", event(4))
        with caplog.at_level(logging.INFO):
            first = asyncio.create_task(worker.run_once(max_running=2))
            try:
                await asyncio.wait_for(started.wait(), 2)
                assert await worker.run_once(max_running=2) == "processed"
                channels = worker._coordinator._channels
                assert channels._consecutive_failures == [1, 0]
                assert channels._unavailable_until[0] > channels._clock()
                assert channels._unavailable_until[1] == 0.0
            finally:
                release.set()
                await asyncio.wait_for(first, 10)
            assert channels._consecutive_failures == [1, 0]
            assert channels._epochs == [1, 0]
        with worker._queue._connect() as db:
            assert dict(db.execute("SELECT delivery_id,review_model_calls FROM deliveries")) == {
                "one": 1 if late_success else 2,
                "two": 2,
            }
        assert all(status == "passed" for status, _ in gitlab.published)
        metrics = [r.model_metrics for r in caplog.records if hasattr(r, "model_metrics")]
        assert {m["mr_iid"] for m in metrics} == {3, 4}
        assert all(m["stage"] == "initial" and m["batch"] == 0 for m in metrics)
        assert all(m["input_tokens"] is None for m in metrics if m["channel"] == "gpt")
        if late_success:
            assert any(m["input_tokens"] is not None for m in metrics)


@pytest.mark.parametrize("change", ["sha", "gitlab", "lease"])
async def test_scope_failures_do_not_change_channel_health(tmp_path, monkeypatch, change):
    settings = settings_for(tmp_path, monkeypatch)
    gitlab = FakeGitLab(current_sha="a" * 40, diffs=DIFFS)
    seen = []
    worker = None

    def handle(request):
        seen.append(request.url.host)
        if change == "sha":
            gitlab.current_sha = "c" * 40
        elif change == "gitlab":

            async def denied(*args):
                response = httpx.Response(429, request=httpx.Request("GET", "https://git.test/mr"))
                response.raise_for_status()

            gitlab.get_merge_request = denied
        else:
            with worker._queue._connect() as db:
                db.execute("UPDATE deliveries SET lease_id='other-owner' WHERE delivery_id='one'")
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, _ = wire_worker(settings, client, gitlab)
        worker._queue.enqueue("one", event())
        await worker.run_once()
        assert seen == ["claude.test"]
        assert worker._coordinator._channels._unavailable_until == [0, 0]
        assert worker._coordinator._channels._consecutive_failures == [0, 0]
        assert not gitlab.published


@pytest.mark.parametrize("change", ["sha", "gitlab", "lease"])
async def test_success_scope_failures_do_not_reset_channel_failures(tmp_path, monkeypatch, change):
    settings = settings_for(tmp_path, monkeypatch)
    gitlab = FakeGitLab(current_sha="a" * 40, diffs=DIFFS)
    clock = [100.0]
    seen = []
    worker = None

    def handle(request):
        seen.append(request.url.host)
        if len(seen) == 1:
            return httpx.Response(503)
        if len(seen) == 3:
            if change == "sha":
                gitlab.current_sha = "c" * 40
            elif change == "gitlab":

                async def denied(*args):
                    response = httpx.Response(
                        429, request=httpx.Request("GET", "https://git.test/mr")
                    )
                    response.raise_for_status()

                gitlab.get_merge_request = denied
            else:
                with worker._queue._connect() as db:
                    db.execute(
                        "UPDATE deliveries SET lease_id='other-owner' WHERE delivery_id='two'"
                    )
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, _ = wire_worker(settings, client, gitlab)
        channels = worker._coordinator._channels
        channels._clock = lambda: clock[0]
        worker._queue.enqueue("one", event(3))
        assert await worker.run_once(now=100) == "processed"
        assert channels._unavailable_until == [160.0, 0.0]
        assert channels._consecutive_failures == [1, 0]
        clock[0] = 200
        worker._queue.enqueue("two", event(4))
        await worker.run_once(now=200)
        assert seen == ["claude.test", "gpt.test", "claude.test"]
        assert channels._unavailable_until == [160.0, 0.0]
        assert channels._consecutive_failures == [1, 0]
        assert channels._epochs == [1, 0]


async def test_no_available_channel_retries_without_creating_an_invalid_checkpoint(
    tmp_path, monkeypatch
):
    settings = settings_for(tmp_path, monkeypatch)
    recovering = [False]
    seen = []

    def handle(request):
        seen.append(request.url.host)
        return successful(request) if recovering[0] else httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        clock = [100]
        worker._coordinator._channels._clock = lambda: clock[0]
        worker._queue.enqueue("one", event(3))
        worker._queue.enqueue("two", event(4))
        assert await worker.run_once(now=100) == "retrying"
        assert await worker.run_once(now=100) == "retrying"
        assert len(seen) == 2
        recovering[0], clock[0] = True, 200
        assert await worker.run_once(now=200) == "processed"
        assert await worker.run_once(now=200) == "processed"
        assert len(seen) == 4
        assert all(status == "passed" for status, _ in gitlab.published)


async def test_three_failed_attempts_keep_all_calls_and_end_in_error(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, monkeypatch)
    seen = []

    def handle(request):
        seen.append(request.url.host)
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("one", event())
        for now in (100, 500, 1000):
            worker._coordinator._channels._clock = lambda now=now: now
            result = await worker.run_once(now=now)
        assert result == "failed"
        assert len(seen) == 6
        assert gitlab.published[-1][0] == "error"
        assert "test-claude-model × 3" in gitlab.published[-1][1]  # noqa: RUF001
        assert "test-gpt-model × 3" in gitlab.published[-1][1]  # noqa: RUF001
        assert checkpoints(worker._queue)[0]["model_calls"] == 6


@pytest.mark.parametrize(
    "changed", ["unknown_model", "secret_error", "wrong_batch", "missing_trace"]
)
async def test_corrupt_checkpoint_attribution_cannot_be_reused_or_leaked(
    tmp_path, monkeypatch, changed
):
    settings = settings_for(tmp_path, monkeypatch)
    seen = []

    def handle(request):
        seen.append(request)
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("one", event())
        assert await worker.run_once() == "processed"
        saved = checkpoints(worker._queue)[0]
        if changed == "missing_trace":
            del saved["channel_calls"]
        else:
            key = {"unknown_model": "model", "secret_error": "error_code", "wrong_batch": "batch"}[
                changed
            ]
            saved["channel_calls"][0][key] = "private-corrupted-secret"
        with worker._queue._connect() as db:
            db.execute("UPDATE review_checkpoints SET result_json=?", (json.dumps(saved),))
        restarted, _ = wire_worker(settings, client, gitlab)
        restarted._queue.enqueue("two", event())
        assert await restarted.run_once() == "processed"
        assert gitlab.published[-1][0] != "passed"
        assert "private-corrupted-secret" not in gitlab.published[-1][1]
        assert len(seen) == 1


@pytest.mark.parametrize("bad_stage", ["format", "location"])
async def test_validation_failures_do_not_reset_retries_or_rotate(tmp_path, monkeypatch, bad_stage):
    settings = settings_for(tmp_path, monkeypatch)
    finding = {
        "severity": "P1",
        "path": "app.py",
        "line": 1,
        "line_type": "added",
        "title": "调用未处理异常",
        "body": "调用抛错会中断流程，应处理异常。",
        "confidence": 0.99,
    }
    seen = []

    def handle(request):
        seen.append(request.url.host)
        if bad_stage == "format":
            return successful(request, '{"findings": [], "summary": 123}')
        candidate = dict(finding)
        if bad_stage == "location":
            candidate["line"] = 999
        elif len(seen) > 1:
            candidate["title"] = "复核擅自改写的问题"
        return successful(
            request, json.dumps({"summary": "调整调用流程。", "findings": [candidate]})
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("one", event())
        await worker.run_once()
        assert seen == ["claude.test", "claude.test"]
        assert gitlab.published[-1][0] != "passed"
        assert "复核擅自改写的问题" not in gitlab.published[-1][1]
        assert checkpoints(worker._queue)[0]["status"] == "failed"


@pytest.mark.parametrize("stream_error", [True, False])
async def test_responses_channel_can_rotate_on_explicit_error(tmp_path, monkeypatch, stream_error):
    settings = settings_for(tmp_path, monkeypatch, channels=list(reversed(CHANNELS)))
    seen = []

    def handle(request):
        seen.append(request.url.host)
        if request.url.host == "gpt.test":
            if stream_error:
                return httpx.Response(
                    200,
                    content=b'event: error\ndata: {"type":"error","code":"server_error",'
                    b'"message":"private-error"}\n\n',
                )
            return httpx.Response(
                400, json={"error": {"code": "insufficient_quota", "message": "private-error"}}
            )
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._queue.enqueue("one", event())
        assert await worker.run_once() == "processed"
        assert gitlab.published[-1][0] == "passed"
        assert "private-error" not in gitlab.published[-1][1]
    assert seen == ["gpt.test", "claude.test"]


@pytest.mark.parametrize("status", [400, 404, 429])
@pytest.mark.parametrize("mode", ["claude_messages", "responses_sse"])
@pytest.mark.parametrize("total_timeout", [False, True])
async def test_error_body_disconnect_preserves_status_and_retry_after(
    tmp_path, monkeypatch, status, mode, total_timeout
):
    channels = copy.deepcopy(CHANNELS)
    channels[0]["api_mode"] = mode
    settings = settings_for(
        tmp_path, monkeypatch, channels=channels, openai_total_timeout_seconds=0.02
    )
    seen = []

    class HangingBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"error":'
            await asyncio.Event().wait()

    def handle(request):
        seen.append(request.url.host)
        stream = (
            HangingBody()
            if total_timeout
            else Chunks([b'{"error":'], error=httpx.ReadTimeout("private-error"))
        )
        return httpx.Response(status, headers={"Retry-After": "500"}, stream=stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, gitlab = wire_worker(settings, client)
        worker._coordinator._channels._clock = lambda: 100
        worker._queue.enqueue("one", event())
        await worker.run_once(now=100)
        if status == 429:
            assert worker._coordinator._channels._unavailable_until[0] == 600
        else:
            assert seen == ["claude.test"]
            assert gitlab.published[-1][0] == "error"


async def test_late_failure_after_rotations_cannot_reisolate_or_escalate_recovered_primary(
    tmp_path, monkeypatch
):
    settings = settings_for(tmp_path, monkeypatch)
    clock = [100.0]
    first_started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def handle(request):
        calls.append(request.url.host)
        if len(calls) == 1:
            first_started.set()
            await release.wait()
            return httpx.Response(503)
        if len(calls) == 2:
            return httpx.Response(503)
        return successful(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, _ = wire_worker(settings, client)
        pool = worker._coordinator._channels
        pool._clock = lambda: clock[0]
        for i in (3, 4, 5):
            worker._queue.enqueue(str(i), event(i))
        old = asyncio.create_task(worker.run_once(max_running=2))
        try:
            await asyncio.wait_for(first_started.wait(), 10)
            assert await worker.run_once(max_running=2) == "processed"
            assert pool._consecutive_failures == [1, 0]
            assert pool._unavailable_until[0] == 160.0
            clock[0] = 161
            assert await worker.run_once(max_running=2) == "processed"
            assert pool._consecutive_failures == [0, 0]
            assert pool._unavailable_until[0] == 160.0
            assert pool._epochs == [1, 0]
        finally:
            release.set()
            await asyncio.wait_for(old, 10)
        assert calls == [
            "claude.test",
            "claude.test",
            "gpt.test",
            "claude.test",
            "gpt.test",
        ]
        assert pool._unavailable_until == [160.0, 0.0]
        assert pool._consecutive_failures == [0, 0]
        assert pool._epochs == [1, 0]


async def test_lease_lost_during_scope_read_does_not_isolate_channel(tmp_path, monkeypatch):
    settings = settings_for(tmp_path, monkeypatch)
    gitlab = FakeGitLab(current_sha="a" * 40, diffs=DIFFS)
    model_failed = [False]
    worker = None
    original = gitlab.get_merge_request

    async def get_merge_request(*args):
        snapshot = await original(*args)
        if model_failed[0]:
            with worker._queue._connect() as db:
                db.execute("UPDATE deliveries SET lease_id='new-owner'")
        return snapshot

    def handle(request):
        model_failed[0] = True
        return httpx.Response(503)

    gitlab.get_merge_request = get_merge_request
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        worker, _ = wire_worker(settings, client, gitlab)
        worker._queue.enqueue("one", event())
        assert await worker.run_once() == "lease_lost"
        assert worker._coordinator._channels._unavailable_until == [0, 0]
        assert worker._coordinator._channels._consecutive_failures == [0, 0]


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (ChannelFailure("server_error", 60), (60, 300, 900, 900)),
        (ChannelFailure("authentication", 300), (300, 900, 900)),
        (ChannelFailure("quota", 300), (300, 900, 900)),
        (ChannelFailure("rate_limit", 1800), (1800, 1800, 1800)),
    ],
)
async def test_consecutive_failures_escalate_bounded_cooldown(
    tmp_path, monkeypatch, failure, expected
):
    clock = [100.0]
    channels = channel_pool(tmp_path, monkeypatch, clock)
    now = 100.0
    for attempt, delay in enumerate(expected, start=1):
        clock[0] = now
        selected = await channels.select(set())
        assert selected.index == 0
        await channels.failed(selected, failure)
        assert channels._consecutive_failures[0] == attempt
        assert channels._unavailable_until[0] == now + delay
        now += delay


async def test_success_resets_consecutive_failures_and_restores_base_cooldown(
    tmp_path, monkeypatch
):
    clock = [100.0]
    channels = channel_pool(tmp_path, monkeypatch, clock)
    selected = await channels.select(set())
    await channels.failed(selected, ChannelFailure("server_error", 60))
    assert channels._consecutive_failures[0] == 1
    assert channels._unavailable_until[0] == 160.0
    clock[0] = 160.0
    selected = await channels.select(set())
    assert selected.epoch == 1
    await channels.succeeded(selected)
    assert channels._consecutive_failures[0] == 0
    selected = await channels.select(set())
    await channels.failed(selected, ChannelFailure("server_error", 60))
    assert channels._consecutive_failures[0] == 1
    assert channels._unavailable_until[0] == 220.0


async def test_late_old_epoch_failure_does_not_reisolate_or_increment_recovered_channel(
    tmp_path, monkeypatch
):
    clock = [100.0]
    channels = channel_pool(tmp_path, monkeypatch, clock)
    old = await channels.select(set())
    await channels.failed(old, ChannelFailure("server_error", 60))
    clock[0] = 160.0
    recovered = await channels.select(set())
    assert recovered.epoch == 1
    await channels.succeeded(recovered)
    clock[0] = 170.0
    await channels.failed(old, ChannelFailure("authentication", 300))
    assert channels._epochs[0] == 1
    assert channels._unavailable_until[0] == 160.0
    assert channels._consecutive_failures[0] == 0
    selected = await channels.select(set())
    assert (selected.index, selected.epoch) == (0, 1)


async def test_late_old_epoch_success_cannot_clear_newer_failure_state(tmp_path, monkeypatch):
    clock = [100.0]
    channels = channel_pool(tmp_path, monkeypatch, clock)
    old = await channels.select(set())
    await channels.failed(old, ChannelFailure("server_error", 60))
    assert channels._unavailable_until[0] == 160.0
    assert channels._consecutive_failures[0] == 1
    clock[0] = 160.0
    newer = await channels.select(set())
    await channels.failed(newer, ChannelFailure("server_error", 60))
    assert channels._unavailable_until[0] == 460.0
    assert channels._consecutive_failures[0] == 2
    assert channels._epochs[0] == 2
    clock[0] = 170.0
    await channels.succeeded(old)
    await channels.succeeded(newer)
    assert channels._unavailable_until[0] == 460.0
    assert channels._consecutive_failures[0] == 2
    assert channels._epochs[0] == 2


async def test_bound_stage_two_session_stays_on_backup_after_primary_cooldown_expires(
    tmp_path, monkeypatch
):
    clock = [100.0]
    primary_turns = []
    backup_turns = []

    class Primary:
        def __init__(self):
            self.review_calls = 0

        async def review(self, prompt):
            self.review_calls += 1
            return json.dumps({"summary": "初审。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            primary_turns.append("primary")
            raise httpx.ConnectError("primary down")

    class Backup:
        async def review_turn(self, messages, *, tools):
            backup_turns.append("backup")
            prompt = json.loads(messages[0]["content"])
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            blocks = messages[-1].get("content")
            if isinstance(blocks, list) and any(
                block.get("type") == "tool_result" for block in blocks
            ):
                result = next(
                    json.loads(block["content"])
                    for block in blocks
                    if block.get("type") == "tool_result"
                )
                return end_turn(
                    {
                        "summary": "复核完成。",
                        "findings": [],
                        "context_checks": [],
                        "candidate_decisions": [
                            {
                                "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                                "decision": "keep",
                                "evidence_ids": [diff_id, result["evidence_id"]],
                                "context_check_ids": [],
                            }
                        ],
                    }
                )
            clock[0] = 200.0
            return tool_turn(
                "read-1",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 2},
            )

    settings = settings_for(tmp_path, monkeypatch)
    primary, backup = Primary(), Backup()
    channels = ModelChannels(
        tuple(
            Channel(channel_settings, reviewer)
            for channel_settings, reviewer in zip(
                settings.model_channels, (primary, backup), strict=True
            )
        ),
        clock=lambda: clock[0],
    )
    sources = {"caller.ts": "def caller():\n    return 1\n"}
    first = coordinator(HybridGitLab(sources=sources), object(), channels=channels)

    result = await first.review(ReviewRequest(7, 3, "a" * 40))

    assert result.gate_status == "conditional"
    assert primary.review_calls == 1
    assert primary_turns == ["primary"]
    assert backup_turns == ["backup", "backup"]
    assert channels._consecutive_failures == [1, 0]
    assert channels._unavailable_until == [160.0, 0.0]

    second = coordinator(HybridGitLab(sources=sources), object(), channels=channels)
    second_result = await second.review(ReviewRequest(7, 4, "a" * 40))

    assert second_result.gate_status == "conditional"
    assert primary.review_calls == 2
    assert primary_turns == ["primary", "primary"]
    assert backup_turns == ["backup"] * 4


def test_retired_semantic_format_retry_channel_stage_is_rejected():
    from ai_reviewer.channels import _STAGES

    assert "semantic_format_retry" not in _STAGES
    payload = {
        "channel_calls": [
            {
                "channel": "default",
                "model": "review-model",
                "fingerprint": "single-channel",
                "stage": "semantic_format_retry",
                "batch": 0,
                "error_code": None,
            }
        ],
        "model_calls": 1,
    }
    assert (
        restore_single_channel_calls(payload, 0, "review-model", review_mode="hybrid", max_calls=24)
        is None
    )


def test_safe_error_codes_cover_typed_channel_evidence_and_legacy_codes():
    from typing import get_args

    from ai_reviewer import channels, evidence, model, model_errors

    typed_codes = {failure.code for failure in model_errors._TYPED_FAILURES.values()}
    model_codes = set(get_args(model.ModelResponseErrorCode))

    assert typed_codes | {"transport"} == model_errors.CHANNEL_FAILURE_CODES
    assert typed_codes <= channels._SAFE_ERRORS
    assert model_errors.CHANNEL_FAILURE_CODES <= channels._SAFE_ERRORS
    assert model_codes <= channels._SAFE_ERRORS
    assert evidence.EVIDENCE_ERROR_CODES <= channels._SAFE_ERRORS
    assert channels._SAFE_ERRORS == (
        model_codes
        | model_errors.CHANNEL_FAILURE_CODES
        | evidence.EVIDENCE_ERROR_CODES
        | channels._REVIEW_STAGE_SAFE_ERRORS
    )

    legacy_safe_errors = {
        "agent_duplicate_tool_id",
        "agent_invalid_terminal",
        "agent_invalid_tool_arguments",
        "agent_protocol_invalid",
        "agent_session_budget",
        "agent_stage_budget",
        "agent_task_timeout",
        "agent_tool_budget",
        "agent_unknown_tool",
        "authentication",
        "cancelled",
        "context_check_required",
        "evidence_base_unavailable",
        "evidence_context_budget",
        "evidence_file_budget",
        "evidence_incomplete",
        "evidence_invalid_page",
        "evidence_invalid_range",
        "evidence_page_incomplete",
        "evidence_path_denied",
        "evidence_redaction_failed",
        "evidence_scope_mismatch",
        "evidence_unavailable",
        "invalid_context_check",
        "invalid_evidence_reference",
        "invalid_location",
        "invalid_model_api_response",
        "invalid_model_schema",
        "invalid_semantic_model_schema",
        "model_call_failed",
        "model_channels_unavailable",
        "model_response_empty",
        "model_response_failed",
        "model_response_incomplete",
        "model_response_too_large",
        "model_reasoning_too_large",
        "model_stream_error",
        "model_stream_idle_timeout",
        "model_stream_total_timeout",
        "model_unavailable",
        "overloaded",
        "permission",
        "quota",
        "rate_limit",
        "remote_http",
        "semantic_verification_failed",
        "server_error",
        "timeout",
        "transport",
    }
    assert channels._SAFE_ERRORS == legacy_safe_errors
