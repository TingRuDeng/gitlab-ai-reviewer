import asyncio
import copy
import json
import logging

import httpx
import pytest
from pydantic import ValidationError

from ai_reviewer.config import WorkerSettings
from ai_reviewer.model import _REVIEW_SCHEMA, ModelResponseError, OpenAIReviewer


def frame(kind, **fields):
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **fields})}\n\n".encode()


def stream_events(text='{"summary":"测试","findings":[]}'):
    return [
        frame(
            "message_start",
            message={
                "type": "message",
                "role": "assistant",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 12, "output_tokens": 1},
            },
        ),
        frame("content_block_start", index=0, content_block={"type": "text", "text": ""}),
        frame("content_block_delta", index=0, delta={"type": "text_delta", "text": text}),
        frame("content_block_stop", index=0),
        frame(
            "message_delta",
            delta={"stop_reason": "end_turn", "stop_sequence": None},
            usage={"output_tokens": 20},
        ),
        frame("message_stop"),
    ]


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks, error=None):
        self.chunks = chunks
        self.error = error

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.error:
            raise self.error


def reviewer(client, **options):
    return OpenAIReviewer(
        base_url="https://relay.test/v1/",
        api_key="secret-key",
        model="claude-opus-5",
        http_client=client,
        api_mode="claude_messages",
        reasoning_effort="high",
        max_output_tokens=128000,
        **options,
    )


async def test_native_request_schema_and_fragmented_stream(caplog):
    original = copy.deepcopy(_REVIEW_SCHEMA)

    async def handle(request):
        assert str(request.url) == "https://relay.test/v1/messages"
        assert request.headers["x-api-key"] == "secret-key"
        assert request.headers["anthropic-version"] == "2023-06-01"
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert set(body) == {
            "model",
            "system",
            "messages",
            "thinking",
            "output_config",
            "max_tokens",
            "stream",
        }
        assert body["messages"] == [{"role": "user", "content": "private-prompt"}]
        assert body["thinking"] == {"type": "adaptive"}
        assert body["max_tokens"] == 128000
        assert body["output_config"]["effort"] == "high"
        schema = body["output_config"]["format"]["schema"]
        finding = schema["properties"]["findings"]["items"]
        assert finding["properties"]["line"]["type"] == "integer"
        assert "minimum" not in finding["properties"]["line"]
        assert "minimum" in finding["properties"]["line"]["description"]
        assert "maxItems" not in schema["properties"]["findings"]
        assert finding["additionalProperties"] is False
        data = b"".join(stream_events())
        return httpx.Response(200, stream=Chunks([data[i : i + 7] for i in range(0, len(data), 7)]))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with caplog.at_level(logging.INFO):
            assert json.loads(await reviewer(client).review("private-prompt"))["findings"] == []
    assert _REVIEW_SCHEMA == original
    metrics = next(
        record.model_metrics for record in caplog.records if hasattr(record, "model_metrics")
    )
    assert metrics["input_tokens"] == 12
    assert metrics["output_tokens"] == 20
    assert metrics["reasoning_tokens"] is None
    assert metrics["cache_read_input_tokens"] is None
    assert "secret-key" not in caplog.text and "private-prompt" not in caplog.text


@pytest.mark.parametrize(
    "allow_tools, expected", [(True, {"type": "auto"}), (False, {"type": "none"})]
)
async def test_native_turn_tool_choice_follows_trusted_allow_tools(allow_tools, expected):
    from ai_reviewer.evidence import evidence_tools
    from ai_reviewer.model import model_call_context

    requests = []

    async def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        token = model_call_context.set({"allow_tools": allow_tools})
        try:
            with pytest.raises(httpx.HTTPStatusError):
                await reviewer(client).review_turn(
                    [{"role": "user", "content": "private-prompt"}], tools=evidence_tools()
                )
        finally:
            model_call_context.reset(token)
    body = requests[0]
    assert body["tool_choice"] == expected
    assert body["tools"]
    assert all(tool["name"] for tool in body["tools"])


@pytest.mark.parametrize("cap", [None, 0, -1, 1.5, True])
def test_native_requires_positive_integer_limit(cap):
    with pytest.raises((ValidationError, ValueError)):
        WorkerSettings(
            gitlab_base_url="https://git.test",
            gitlab_project_token="test",
            gitlab_reviewer_user_id=1,
            allowed_projects={1},
            openai_base_url="https://relay.test/v1",
            openai_api_key="test",
            openai_model="claude-opus-5",
            openai_api_mode="claude_messages",
            openai_max_output_tokens=cap,
        )


def test_native_environment(monkeypatch):
    monkeypatch.setenv("AI_REVIEW_OPENAI_API_MODE", "claude_messages")
    monkeypatch.setenv("AI_REVIEW_OPENAI_MAX_OUTPUT_TOKENS", "128000")
    settings = WorkerSettings(
        gitlab_base_url="https://git.test",
        gitlab_project_token="test",
        gitlab_reviewer_user_id=1,
        allowed_projects={1},
        openai_base_url="https://relay.test/v1",
        openai_api_key="test",
        openai_model="claude-opus-5",
    )
    assert settings.openai_api_mode == "claude_messages"
    assert settings.openai_max_output_tokens == 128000


@pytest.mark.parametrize(
    "mutation,code",
    [
        (lambda e: e[:-1], "invalid_model_api_response"),
        (lambda e: [*e, e[-1]], "invalid_model_api_response"),
        (lambda e: [e[0], e[0], *e[1:]], "invalid_model_api_response"),
        (lambda e: [e[0], b"data: {}\n\n", *e[1:]], "invalid_model_api_response"),
        (lambda e: e[:3] + e[4:], "invalid_model_api_response"),
        (
            lambda e: [*e[:4], frame("message_delta", delta={"stop_reason": "max_tokens"}), *e[5:]],
            "model_response_incomplete",
        ),
        (
            lambda e: [*e[:4], frame("message_delta", delta={"stop_reason": "refusal"}), *e[5:]],
            "model_response_incomplete",
        ),
        (
            lambda e: [*e[:4], frame("message_delta", delta={"stop_reason": "tool_use"}), *e[5:]],
            "model_response_incomplete",
        ),
        (
            lambda e: [
                frame("error", error={"type": "overloaded_error", "message": "secret-payload"})
            ],
            "model_stream_error",
        ),
        (lambda e: [b"event: message_start\ndata: nope\n\n"], "invalid_model_api_response"),
        (lambda e: [b"data: " + b"x" * 270000], "model_response_too_large"),
        (lambda e: stream_events(""), "model_response_empty"),
        (lambda e: stream_events("x" * 50001), "model_response_too_large"),
        (
            lambda e: [
                e[0],
                frame("content_block_start", index=0, content_block={"type": "tool_use"}),
                *e[2:],
            ],
            "invalid_model_api_response",
        ),
    ],
)
async def test_native_fails_closed(mutation, code, caplog):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, stream=Chunks(mutation(stream_events())))
        )
    ) as client:
        with caplog.at_level(logging.INFO), pytest.raises(ModelResponseError) as error:
            await reviewer(client).review("private-prompt")
    assert error.value.error_code == code
    assert "secret-payload" not in caplog.text and "private-prompt" not in caplog.text


@pytest.mark.parametrize("status", [404, 429, 500, 503])
async def test_native_http_errors_no_fallback(status):
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(status, text="secret-payload")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await reviewer(client).review("prompt")
    assert len(requests) == 1
    assert requests[0].url.path == "/v1/messages"


@pytest.mark.parametrize(
    "error,code",
    [(httpx.ReadTimeout("secret"), "model_stream_idle_timeout"), (asyncio.CancelledError(), None)],
)
async def test_native_timeout_and_cancel(error, code):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=Chunks([], error)))
    ) as client:
        with pytest.raises(ModelResponseError if code else asyncio.CancelledError) as caught:
            await reviewer(client).review("prompt")
        if code:
            assert caught.value.error_code == code


async def test_thinking_multiline_multiple_text_and_cumulative_usage(caplog):
    events = stream_events("first")
    events[0] = frame(
        "message_start",
        message={
            "type": "message",
            "role": "assistant",
            "content": [],
            "usage": {
                "input_tokens": 12,
                "cache_read_input_tokens": 5,
                "cache_creation_input_tokens": 3,
            },
        },
    )
    data = [
        *events[:1],
        b": keepalive\n\n",
        frame("ping"),
        frame("content_block_start", index=0, content_block={"type": "thinking", "thinking": ""}),
        frame(
            "content_block_delta",
            index=0,
            delta={"type": "thinking_delta", "thinking": "secret-thought"},
        ),
        frame(
            "content_block_delta",
            index=0,
            delta={"type": "signature_delta", "signature": "secret-signature"},
        ),
        frame("content_block_stop", index=0),
        frame("content_block_start", index=1, content_block={"type": "text", "text": "first"}),
        frame("content_block_stop", index=1),
        frame("content_block_start", index=2, content_block={"type": "text", "text": ""}),
        b'event: content_block_delta\ndata: {"type":"content_block_delta",\n'
        b'data: "index":2,"delta":{"type":"text_delta","text":"second"}}\n\n',
        frame("content_block_stop", index=2),
        frame("message_delta", delta={"stop_reason": None}, usage={"output_tokens": 10}),
        frame(
            "message_delta",
            delta={"stop_reason": "end_turn"},
            usage={"output_tokens": 20, "output_tokens_details": {"thinking_tokens": 8}},
        ),
        frame("message_stop"),
    ]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, stream=Chunks([b"".join(data).replace(b"\n", b"\r\n")]))
        )
    ) as client:
        with caplog.at_level(logging.INFO):
            assert await reviewer(client).review("prompt") == "firstsecond"
    metrics = next(r.model_metrics for r in caplog.records if hasattr(r, "model_metrics"))
    assert metrics["output_tokens"] == 20
    assert metrics["reasoning_tokens"] == 8
    assert metrics["cache_read_input_tokens"] == 5
    assert metrics["cache_creation_input_tokens"] == 3
    assert "secret-thought" not in caplog.text and "secret-signature" not in caplog.text


async def test_native_total_timeout():
    async def handle(request):
        await asyncio.sleep(1)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ModelResponseError) as error:
            await reviewer(client, total_timeout_seconds=0.01).review("prompt")
    assert error.value.error_code == "model_stream_total_timeout"


@pytest.mark.parametrize("tail", [b"\n", b"\r\n", b"\r"])
async def test_native_terminal_allows_trailing_empty_sse_lines(tail):
    data = [*stream_events("complete"), tail]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=Chunks(data)))
    ) as client:
        assert await reviewer(client).review("prompt") == "complete"


async def test_native_review_enforces_sse_stream_limit(caplog):
    caplog.set_level(logging.INFO, logger="ai_reviewer.model")
    chunk = b": " + b"x" * 262_000 + b"\n\n"
    chunks = [chunk] * 129

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=Chunks(chunks)))
    ) as client:
        with pytest.raises(ModelResponseError) as caught:
            await reviewer(client).review("secret-prompt")
    assert caught.value.error_code == "agent_session_budget"
    record = next(r for r in caplog.records if r.name == "ai_reviewer.model")
    assert record.model_metrics["session_budget"] == {
        "trigger": "claude_stream",
        "bytes": len(chunk) * len(chunks),
        "limit_bytes": 32 * 1024 * 1024,
        "chunk_bytes": len(chunk),
        "event_count": 0,
        "output_chars": 0,
        "thinking_chars": 0,
        "signature_chars": 0,
        "block_count": 0,
        "tool_calls": 0,
    }
    assert record.model_metrics["session_budget"]["bytes"] > 32 * 1024 * 1024
    assert "secret-" not in caplog.text


@pytest.mark.parametrize(
    "field,value",
    [
        ("line", 0),
        ("line", "not-an-integer"),
        ("confidence", 1.01),
        ("confidence", -0.1),
        ("title", "x" * 201),
        ("body", "x" * 2001),
    ],
)
def test_native_projection_does_not_weaken_local_validation(field, value):
    from ai_reviewer.review import ReviewValidationError, _parse_model_response

    finding = {
        "severity": "P1",
        "path": "a.py",
        "line": 1,
        "line_type": "added",
        "title": "问题",
        "body": "证据",
        "confidence": 0.9,
        field: value,
    }
    with pytest.raises(ReviewValidationError):
        _parse_model_response(json.dumps({"summary": "测试", "findings": [finding]}))


@pytest.mark.parametrize("batches", [1, 8])
@pytest.mark.parametrize(
    "failure,code,issue,stage",
    [
        ("int", "invalid_model_schema", "int_type", "format_retry"),
        ("json", "invalid_model_schema", "json_invalid", "format_retry"),
        ("location", "invalid_location", None, "location_retry"),
        ("multi_json", "invalid_model_schema", "json_invalid", "format_retry"),
    ],
)
async def test_native_worker_failure_diagnostics(
    tmp_path, caplog, batches, failure, code, issue, stage
):
    import sqlite3

    from test_review import FakeGitLab

    from ai_reviewer.diffing import DiffFile, DiffLimits
    from ai_reviewer.queue import SQLiteQueue
    from ai_reviewer.review import ReviewCoordinator
    from ai_reviewer.worker import ReviewWorker

    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        finding = {
            "severity": "P1",
            "path": "a.py",
            "line": 1,
            "line_type": "added",
            "title": "secret-finding",
            "body": "secret-evidence",
            "confidence": 0.95,
        }
        if failure == "int":
            finding["line"] = "secret-invalid-line"
        elif failure == "location":
            finding["line"] = 99
        elif failure == "semantic" and calls > 1:
            finding["title"] = "secret-rewritten-finding"
        raw = (
            "secret-invalid-json"
            if failure in ("json", "multi_json") or (failure == "semantic_json" and calls > 1)
            else json.dumps({"summary": "测试", "findings": [finding]})
        )
        return httpx.Response(200, stream=Chunks(stream_events(raw)))

    database = tmp_path / "queue.db"
    queue = SQLiteQueue(database)
    diffs = [DiffFile("a.py", "@@ -0,0 +1 @@\n+secret-source\n")]
    multiple = failure == "multi_json" and batches > 1
    if multiple:
        diffs.append(DiffFile("b.py", "@@ -0,0 +1 @@\n+second-source\n"))
    gitlab = FakeGitLab(current_sha="a" * 40, diffs=diffs)
    limits = DiffLimits(10, 1000, 80 if multiple else 5000, max_review_batches=batches)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        coordinator = ReviewCoordinator(
            gitlab,
            reviewer(client),
            limits,
            allowed_projects=frozenset({1}),
            allowed_target_branches=frozenset({"dev"}),
            checkpoint_store=queue,
        )
        worker = ReviewWorker(
            queue,
            coordinator,
            allowed_projects=frozenset({1}),
            allowed_target_branches=frozenset({"dev"}),
            max_attempts=3,
            retry_delay_seconds=30,
        )
        queue.enqueue(
            "test",
            json.dumps(
                {
                    "object_kind": "merge_request",
                    "project": {"id": 1},
                    "object_attributes": {
                        "iid": 1,
                        "action": "open",
                        "state": "opened",
                        "draft": False,
                        "target_branch": "dev",
                        "last_commit": {"id": "a" * 40},
                    },
                }
            ).encode(),
        )
        with caplog.at_level(logging.INFO):
            await worker.run_once()
    assert gitlab.published[-1][0] == "error"
    diagnostics = [r.review_diagnostic for r in caplog.records if hasattr(r, "review_diagnostic")]
    assert any(
        d["error_code"] == code
        and d["stage"] == stage
        and d["batch"] == 0
        and (not issue or issue in d["schema_issues"])
        for d in diagnostics
    )
    if batches > 1:
        with sqlite3.connect(database) as connection:
            checkpoints = [
                json.loads(raw)
                for (raw,) in connection.execute(
                    "SELECT result_json FROM review_checkpoints ORDER BY batch_index"
                )
            ]
        assert checkpoints[0]["error_code"] == code
        assert checkpoints[0]["stage"] == stage
        assert checkpoints[0]["schema_issues"] == ([issue] if issue else [])
        if multiple:
            assert len(checkpoints) == 2
            assert checkpoints[1]["stage"] == stage
            assert checkpoints[1]["schema_issues"] == [issue]
            assert any(d["batch"] == 1 and d["error_code"] == code for d in diagnostics)
    with sqlite3.connect(database) as connection:
        expected_calls = 4 if multiple else 2
        assert (
            connection.execute("SELECT model_calls FROM review_budgets").fetchone()[0]
            == calls
            == expected_calls
        )
    assert "secret-" not in caplog.text
