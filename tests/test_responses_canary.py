import importlib.util
import json
from pathlib import Path

import httpx
import pytest
from test_model import _response, _responses_message_events, _sse_event

from ai_reviewer.model import _REVIEW_SCHEMA


def _load_canary():
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_responses_sse.py"
    spec = importlib.util.spec_from_file_location("check_responses_sse", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


canary = _load_canary()
CONFIG = canary.CanaryConfig(
    base_url="https://relay.example.test/v1",
    api_key="canary-secret-value",
    model="deepseek-flash",
    reasoning_effort="high",
)
VALID_TEXT = '{"summary":"synthetic","findings":[]}'
INVALID_LOCATION = json.dumps(
    {
        "summary": "synthetic",
        "findings": [
            {
                "severity": "P2",
                "path": "src/synthetic/normalize.py",
                "line": 3,
                "line_type": "added",
                "title": "synthetic finding",
                "body": "synthetic body",
                "confidence": 0.9,
            }
        ],
    }
)


def _completed(output):
    return {**_response(status="completed"), "output": list(output)}


def _message_item(text):
    _, item = _responses_message_events(0, "item-1", text)
    return item


def _reasoning_events(*, explicit_parts=False):
    text = "private-reasoning-text"
    item = {"id": "reasoning-1", "type": "reasoning", "summary": []}
    added = {**item, "status": "in_progress"}
    events = [_sse_event("response.output_item.added", output_index=0, item=added)]
    if explicit_parts:
        item["content"] = [{"type": "reasoning_text", "text": text}]
        events.extend(
            [
                _sse_event(
                    "response.content_part.added",
                    item_id="reasoning-1",
                    output_index=0,
                    content_index=0,
                    part={"type": "reasoning_text", "text": ""},
                ),
                _sse_event(
                    "response.reasoning_text.delta",
                    item_id="reasoning-1",
                    output_index=0,
                    content_index=0,
                    delta=text,
                ),
                _sse_event(
                    "response.reasoning_text.done",
                    item_id="reasoning-1",
                    output_index=0,
                    content_index=0,
                    text=text,
                ),
                _sse_event(
                    "response.content_part.done",
                    item_id="reasoning-1",
                    output_index=0,
                    content_index=0,
                    part={"type": "reasoning_text", "text": text},
                ),
            ]
        )
    else:
        events.extend(
            [
                _sse_event(
                    "response.reasoning_text.delta",
                    item_id="reasoning-1",
                    output_index=0,
                    content_index=0,
                    delta=text,
                ),
                _sse_event(
                    "response.reasoning_text.done",
                    item_id="reasoning-1",
                    output_index=0,
                    content_index=0,
                    text=text,
                ),
            ]
        )
    events.append(_sse_event("response.output_item.done", output_index=0, item=item))
    return events, item


def _valid_body(
    text=VALID_TEXT,
    *,
    reasoning=False,
    reasoning_explicit_parts=False,
    keepalive=None,
    message_index=None,
):
    # 典型首批顺序：response.created -> response.in_progress -> output item。
    events = [
        _sse_event("response.created", response=_response(status="in_progress")),
        _sse_event("response.in_progress", response=_response(status="in_progress")),
    ]
    output = []
    index = 0
    if reasoning:
        reasoning_events, reasoning_item = _reasoning_events(
            explicit_parts=reasoning_explicit_parts
        )
        events.extend(reasoning_events)
        output.append(reasoning_item)
        index = 1
    if message_index is not None:
        index = message_index
    message_events, message_item = _responses_message_events(index, "item-1", text)
    events.extend(message_events)
    output.append(message_item)
    events.append(_sse_event("response.completed", response=_completed(output)))
    if keepalive is not None:
        events.insert(0, keepalive)
    return b"".join(events)


def _keepalive(**overrides):
    payload = {
        "SSE-Keep-Alive": True,
        "output_index": 0,
        "content_index": 0,
        "delta": "",
        "item_id": None,
    }
    payload.update(overrides)
    return _sse_event("response.output_text.delta", **payload)


def _recording_handler(body):
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=body(request),
        )

    return handler, requests


async def _run(body):
    handler, requests = _recording_handler(body)
    summary = await canary.execute_canary(
        CONFIG, inner_transport_factory=lambda: httpx.MockTransport(handler)
    )
    return summary, requests


def test_default_and_help_never_execute_the_model(monkeypatch, capsys):
    def fail(*_args, **_kwargs):
        raise AssertionError("the default canary path must not call the model")

    monkeypatch.setattr(canary, "run_canary", fail)
    monkeypatch.setattr(canary.asyncio, "run", fail)
    assert canary.main([]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["status"] == "not-run"
    assert plan["live"] is False
    assert plan["requestBudget"] == {"planned": 2, "observed": 0, "maxPerCase": 1}
    small_chars, large_chars = [case["inputChars"] for case in plan["cases"]]
    assert 0 < small_chars < 1_000
    assert 55_000 <= large_chars <= 65_000
    assert CONFIG.api_key not in json.dumps(plan)
    assert "AI_REVIEW_RESPONSES_CANARY_API_KEY" in json.dumps(plan)

    with pytest.raises(SystemExit) as captured:
        canary.main(["--help"])
    assert captured.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_live_requires_explicit_environment(monkeypatch, capsys):
    for variable in (
        canary._BASE_URL_VARIABLE,
        canary._CREDENTIAL_VARIABLE,
        canary._MODEL_VARIABLE,
        canary._EFFORT_VARIABLE,
        canary._OUTPUT_LIMIT_VARIABLE,
    ):
        monkeypatch.delenv(variable, raising=False)
    assert canary.main(["--live"]) == 2
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "failed"
    assert summary["errorCode"] == "missing_configuration"
    assert set(summary["fields"]) == {"baseUrl", "apiKey", "model"}


def test_live_rejects_invalid_credentials_without_echo(monkeypatch, capsys):
    monkeypatch.setenv(canary._BASE_URL_VARIABLE, "https://relay.example.test/v1")
    monkeypatch.setenv(canary._CREDENTIAL_VARIABLE, "secret with space")
    monkeypatch.setenv(canary._MODEL_VARIABLE, "deepseek-flash")
    assert canary.main(["--live"]) == 2
    output = capsys.readouterr().out
    summary = json.loads(output)
    assert summary["errorCode"] == "invalid_configuration"
    assert summary["fields"] == ["apiKey"]
    assert "secret with space" not in output


async def test_live_canary_passes_a_full_valid_lifecycle_through_responses_sse_transport():
    summary, requests = await _run(lambda request: _valid_body())
    assert summary["status"] == "passed"
    assert summary["requestBudget"] == {"planned": 2, "observed": 2, "maxPerCase": 1}
    assert [case["requestCount"] for case in summary["cases"]] == [1, 1]
    for case in summary["cases"]:
        assert case["request"] == "passed"
        assert case["protocol"] == "passed"
        assert case["structure"] == "passed"
        assert case["locations"] == "passed"
        assert case["keepaliveEvents"] == 0
        assert case["recoveredMessageContent"] == 0
        assert case["recoveredReasoningContent"] == 0
        assert case["eventStatistics"] == {"available": False, "eventCount": "unknown"}
        assert case["errorCode"] is None
        assert isinstance(case["elapsedMs"], int)
        assert case["elapsedMs"] >= 0
    assert 55_000 <= summary["cases"][1]["inputChars"] <= 65_000
    assert len(requests) == 2
    for payload in requests:
        assert payload["stream"] is True
        assert payload["store"] is False
        assert "tools" not in payload
        assert payload["text"]["format"] == {
            "type": "json_schema",
            "name": "ai_review",
            "strict": True,
            "schema": _REVIEW_SCHEMA,
        }
    dumped = json.dumps(summary)
    assert CONFIG.api_key not in dumped
    assert CONFIG.base_url not in dumped
    assert VALID_TEXT not in dumped
    for case in canary._synthetic_cases():
        assert case.prompt not in dumped


async def test_live_canary_rejects_semantically_invalid_review_structure():
    text = '{"summary":"leaked-model-text","findings":[{"severity":"P9"}]}'
    summary, _ = await _run(lambda request: _valid_body(text))
    assert summary["status"] == "failed"
    for case in summary["cases"]:
        assert case["request"] == "passed"
        assert case["protocol"] == "passed"
        assert case["structure"] == "failed"
        assert case["locations"] == "not-run"
        assert case["errorCode"] == "invalid_model_schema"
        assert case["schemaIssues"]
    dumped = json.dumps(summary)
    assert "leaked-model-text" not in dumped
    assert "P9" not in dumped


async def test_live_canary_rejects_findings_outside_the_synthetic_changed_lines():
    summary, _ = await _run(lambda request: _valid_body(INVALID_LOCATION))
    assert summary["status"] == "failed"
    for case in summary["cases"]:
        assert case["request"] == "passed"
        assert case["protocol"] == "passed"
        assert case["structure"] == "passed"
        assert case["locations"] == "failed"
        assert case["errorCode"] == "invalid_location"
    dumped = json.dumps(summary)
    assert INVALID_LOCATION not in dumped
    assert "synthetic finding" not in dumped


@pytest.mark.parametrize(
    ("event_type", "status", "error_code"),
    [
        ("response.failed", "failed", "model_response_failed"),
        ("response.incomplete", "incomplete", "model_response_incomplete"),
    ],
)
async def test_live_canary_rejects_terminal_failure_events(event_type, status, error_code):
    event = _sse_event(event_type, response=_response(status=status))
    body = _sse_event("response.created", response=_response(status="in_progress")) + event
    summary, _ = await _run(lambda request: body)
    assert summary["status"] == "failed"
    for case in summary["cases"]:
        assert case["request"] == "passed"
        assert case["protocol"] == "failed"
        assert case["structure"] == "not-run"
        assert case["errorCode"] == error_code
        assert case["eventStatistics"]["available"] is True
        assert case["eventStatistics"]["eventCount"] == 2


async def test_live_canary_rejects_unknown_business_events():
    body = _sse_event("response.created", response=_response(status="in_progress")) + _sse_event(
        "response.business_event", response_id="response-1"
    )
    summary, _ = await _run(lambda request: body)
    for case in summary["cases"]:
        assert case["protocol"] == "failed"
        assert case["errorCode"] == "invalid_model_api_response"
        assert case["eventStatistics"]["available"] is True
        assert case["eventStatistics"]["reason"] == "unknown_event_type"
        assert "response.created" in case["eventStatistics"]["eventTypes"]
        assert "unknown" in case["eventStatistics"]["eventTypes"]


@pytest.mark.parametrize(
    "body",
    [
        _sse_event(
            "response.output_text.delta",
            item_id="item-1",
            output_index=0,
            content_index=0,
            delta="orphan",
        ),
        _sse_event("response.created", response=_response(status="in_progress"))
        + _sse_event(
            "response.completed",
            response=_completed([_message_item(VALID_TEXT)]),
        ),
    ],
)
async def test_live_canary_rejects_orphan_or_out_of_order_output(body):
    summary, _ = await _run(lambda request: body)
    for case in summary["cases"]:
        assert case["protocol"] == "failed"
        assert case["errorCode"] == "invalid_model_api_response"


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (
            _sse_event("response.in_progress", response=_response(status="in_progress")),
            "in_progress_before_created",
        ),
        (
            _sse_event(
                "response.output_item.added",
                output_index=0,
                item={"id": "item-1", "type": "message", "content": []},
            ),
            "item_before_created",
        ),
    ],
)
async def test_live_canary_requires_created_before_the_first_batch(body, reason):
    summary, _ = await _run(lambda request: body)
    for case in summary["cases"]:
        assert case["request"] == "passed"
        assert case["protocol"] == "failed"
        assert case["errorCode"] == "invalid_model_api_response"
        assert case["eventStatistics"]["available"] is True
        assert case["eventStatistics"]["reason"] == reason
    assert "item-1" not in json.dumps(summary)


async def test_live_canary_rejects_malformed_sse_without_exposing_the_body():
    body = b"event: response.output_text.delta\ndata: {secret-invalid-json}\n\n"
    summary, _ = await _run(lambda request: body)
    for case in summary["cases"]:
        assert case["protocol"] == "failed"
        assert case["errorCode"] == "invalid_model_api_response"
    assert "secret-invalid-json" not in json.dumps(summary)


@pytest.mark.parametrize("item_id", [None, ""])
async def test_live_canary_accepts_the_exact_empty_keepalive_sentinel(item_id):
    summary, _ = await _run(lambda request: _valid_body(keepalive=_keepalive(item_id=item_id)))
    assert summary["status"] == "passed"
    for case in summary["cases"]:
        assert case["protocol"] == "passed"
        assert case["keepaliveEvents"] == 1
        assert case["errorCode"] is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"item_id": "item-1"},
        {"delta": "not-empty"},
        {"SSE-Keep-Alive": False},
        {"output_index": 1},
        {"content_index": 1},
    ],
)
async def test_live_canary_rejects_non_sentinel_empty_deltas(overrides):
    body = _valid_body(keepalive=_keepalive(**overrides))
    summary, _ = await _run(lambda request: body)
    assert summary["status"] == "failed"
    for case in summary["cases"]:
        assert case["request"] == "passed"
        assert case["protocol"] == "failed"
        assert case["errorCode"] == "invalid_model_api_response"
        assert case["keepaliveEvents"] == 0
    assert "not-empty" not in json.dumps(summary)


async def test_live_canary_accepts_the_reasoning_text_lifecycle_through_responses_sse_transport():
    summary, _ = await _run(lambda request: _valid_body(reasoning=True))
    assert summary["status"] == "passed"
    for case in summary["cases"]:
        assert case["protocol"] == "passed"
        assert case["structure"] == "passed"
        assert case["keepaliveEvents"] == 0
    assert "private-reasoning-text" not in json.dumps(summary)


async def test_live_canary_accepts_explicit_reasoning_text_content_parts():
    summary, _ = await _run(
        lambda request: _valid_body(reasoning=True, reasoning_explicit_parts=True)
    )
    assert summary["status"] == "passed"
    for case in summary["cases"]:
        assert case["request"] == "passed"
        assert case["protocol"] == "passed"
        assert case["structure"] == "passed"
        assert case["locations"] == "passed"
        assert case["recoveredReasoningContent"] == 0
        assert case["errorCode"] is None
    assert "private-reasoning-text" not in json.dumps(summary)


async def test_live_canary_rejects_orphan_reasoning_text_delta():
    body = _sse_event("response.created", response=_response(status="in_progress")) + _sse_event(
        "response.reasoning_text.delta",
        item_id="reasoning-1",
        output_index=0,
        content_index=0,
        delta="private-reasoning-text",
    )
    summary, _ = await _run(lambda request: body)
    for case in summary["cases"]:
        assert case["protocol"] == "failed"
        assert case["errorCode"] == "invalid_model_api_response"
    assert "private-reasoning-text" not in json.dumps(summary)


async def test_live_canary_rejects_completed_output_that_drops_a_reasoning_item():
    reasoning_events, reasoning_item = _reasoning_events()
    message_events, message_item = _responses_message_events(1, "item-1", VALID_TEXT)
    body = b"".join(
        [
            _sse_event("response.created", response=_response(status="in_progress")),
            *reasoning_events,
            *message_events,
            _sse_event("response.completed", response=_completed([message_item])),
        ]
    )
    summary, _ = await _run(lambda request: body)
    for case in summary["cases"]:
        assert case["protocol"] == "failed"
        assert case["errorCode"] == "invalid_model_api_response"
    assert reasoning_item["id"] not in json.dumps(summary)


async def test_http_failures_are_not_retried_and_shapes_are_bounded():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(500, json={"error": {"message": "temporary"}})

    summary = await canary.execute_canary(
        CONFIG, inner_transport_factory=lambda: httpx.MockTransport(handler)
    )
    assert summary["status"] == "failed"
    assert summary["requestBudget"] == {"planned": 2, "observed": 2, "maxPerCase": 1}
    for case in summary["cases"]:
        assert case["request"] == "passed"
        assert case["protocol"] == "failed"
        assert case["requestCount"] == 1
        assert case["errorCode"] == "http_500"
    assert calls == 2
    assert "temporary" not in json.dumps(summary)


def _expected_request(**overrides):
    values = {
        "model": "deepseek-flash",
        "prompt": "expected prompt",
        "reasoning_effort": "high",
        "max_output_tokens": None,
    }
    values.update(overrides)
    return canary._ExpectedRequest(**values)


async def test_request_budget_is_enforced_before_forwarding():
    forwarded = []

    def handler(request):
        forwarded.append(request)
        return httpx.Response(200, content=b"")

    transport = canary._ObservedTransport(
        httpx.MockTransport(handler),
        expected=_expected_request(),
        credential="canary-secret-value",
        max_requests=0,
    )
    request = httpx.Request("POST", "https://relay.example.test/v1/responses", json={})
    with pytest.raises(canary._CanaryError) as captured:
        await transport.handle_async_request(request)
    assert captured.value.code == "request_budget_exceeded"
    assert forwarded == []


async def test_request_contract_mismatch_is_rejected_before_forwarding():
    forwarded = []

    def handler(request):
        forwarded.append(request)
        return httpx.Response(200, content=b"")

    transport = canary._ObservedTransport(
        httpx.MockTransport(handler),
        expected=_expected_request(),
        credential="canary-secret-value",
    )
    request = httpx.Request(
        "POST",
        "https://relay.example.test/v1/responses",
        json={"stream": True, "input": "another prompt"},
    )
    with pytest.raises(canary._CanaryError) as captured:
        await transport.handle_async_request(request)
    assert captured.value.code == "request_contract_mismatch"
    assert "input" in captured.value.fields
    assert forwarded == []


def test_live_main_wires_explicit_environment_configuration(monkeypatch, capsys):
    monkeypatch.setenv(canary._BASE_URL_VARIABLE, "https://relay.example.test/v1")
    monkeypatch.setenv(canary._CREDENTIAL_VARIABLE, "canary-secret-value")
    monkeypatch.setenv(canary._MODEL_VARIABLE, "deepseek-flash")
    monkeypatch.setenv(canary._EFFORT_VARIABLE, "high")
    captured = []

    def fake_run(config):
        captured.append(config)
        return {"schemaVersion": 1, "kind": "responses-sse-canary", "status": "passed"}

    monkeypatch.setattr(canary, "run_canary", fake_run)
    assert canary.main(["--live"]) == 0
    output = capsys.readouterr().out
    assert json.loads(output)["status"] == "passed"
    assert captured[0].model == "deepseek-flash"
    assert captured[0].reasoning_effort == "high"
    assert captured[0].api_key == "canary-secret-value"
    assert "canary-secret-value" not in output
