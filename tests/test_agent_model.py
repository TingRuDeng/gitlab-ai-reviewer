import asyncio
import copy
import json
import logging

import httpx
import pytest
from pydantic import ValidationError
from test_claude_messages import Chunks, frame, reviewer, stream_events
from test_model import (
    _explicit_reasoning_stream,
    _response,
    _responses_message_events,
    _sse_event,
)

from ai_reviewer.config import WorkerSettings
from ai_reviewer.diffing import DiffLimits
from ai_reviewer.evidence import evidence_tools
from ai_reviewer.model import (
    _REVIEW_SCHEMA,
    ModelResponseError,
    OpenAIReviewer,
    _is_third_party_responses_keepalive,
    _responses_agent_input,
)
from ai_reviewer.review import ReviewCoordinator


def settings(**kwargs):
    return WorkerSettings(
        gitlab_base_url="https://git.test",
        gitlab_project_token="fixture",
        gitlab_reviewer_user_id=1,
        allowed_projects={1},
        openai_base_url="https://relay.test/v1",
        openai_api_key="fixture",
        openai_model="claude-opus-5",
        **kwargs,
    )


def nested_schema_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from nested_schema_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from nested_schema_keys(child)


def test_agent_config_defaults_and_environment(monkeypatch):
    assert getattr(settings(), "review_mode", None) == "hybrid"
    monkeypatch.setenv("AI_REVIEW_REVIEW_MODE", "agent")
    value = settings(openai_api_mode="claude_messages", openai_max_output_tokens=128000)
    assert value.review_mode == "agent"
    assert value.agent_execution_timeout_seconds == 1800
    assert value.max_review_model_calls == 24


@pytest.mark.parametrize(
    "options",
    [
        {"review_mode": "other"},
        {"agent_execution_timeout_seconds": 0},
    ],
)
def test_agent_rejects_incompatible_configuration(options):
    with pytest.raises(ValidationError):
        settings(**options)


def test_agent_accepts_multiple_responses_and_claude_channels(monkeypatch):
    channels = [
        {
            "id": "gpt",
            "base_url": "https://gpt.test/v1",
            "api_key_env": "AGENT_GPT_KEY",
            "model": "test-gpt-model",
            "api_mode": "responses_sse",
            "reasoning_effort": "high",
        },
        {
            "id": "claude",
            "base_url": "https://claude.test/v1",
            "api_key_env": "AGENT_CLAUDE_KEY",
            "model": "test-claude-model",
            "api_mode": "claude_messages",
            "reasoning_effort": "high",
            "max_output_tokens": 128000,
        },
    ]
    monkeypatch.setenv("AGENT_GPT_KEY", "gpt-secret")
    monkeypatch.setenv("AGENT_CLAUDE_KEY", "claude-secret")
    value = WorkerSettings(
        gitlab_base_url="https://git.test",
        gitlab_project_token="fixture",
        gitlab_reviewer_user_id=1,
        allowed_projects={1},
        model_channels=channels,
        review_mode="agent",
    )
    assert [channel.api_mode for channel in value.model_channels] == [
        "responses_sse",
        "claude_messages",
    ]


@pytest.mark.parametrize("mode", ["agent", "hybrid"])
def test_streaming_modes_reject_single_chat_completions(mode):
    with pytest.raises(ValidationError):
        settings(review_mode=mode, openai_api_mode="chat_completions")


@pytest.mark.parametrize("mode", ["agent", "hybrid"])
def test_streaming_modes_reject_chat_completions_channel(monkeypatch, mode):
    channels = [
        {
            "id": "chat",
            "base_url": "https://chat.test/v1",
            "api_key_env": "AGENT_CHAT_KEY",
            "model": "chat-model",
            "api_mode": "chat_completions",
        }
    ]
    monkeypatch.setenv("AGENT_CHAT_KEY", "chat-secret")
    with pytest.raises(ValidationError):
        WorkerSettings(
            gitlab_base_url="https://git.test",
            gitlab_project_token="fixture",
            gitlab_reviewer_user_id=1,
            allowed_projects={1},
            model_channels=channels,
            review_mode=mode,
        )


def test_hybrid_accepts_streaming_channels(monkeypatch):
    monkeypatch.setenv("AGENT_GPT_KEY", "gpt-secret")
    value = WorkerSettings(
        gitlab_base_url="https://git.test",
        gitlab_project_token="fixture",
        gitlab_reviewer_user_id=1,
        allowed_projects={1},
        model_channels=[
            {
                "id": "gpt",
                "base_url": "https://gpt.test/v1",
                "api_key_env": "AGENT_GPT_KEY",
                "model": "test-gpt-model",
                "api_mode": "responses_sse",
            }
        ],
        review_mode="hybrid",
    )
    assert value.review_mode == "hybrid"


@pytest.mark.parametrize("mode", ["agent", "hybrid"])
def test_coordinator_rejects_chat_completions_channel_for_streaming_modes(mode):
    class GitLab:
        pass

    channels = type(
        "Channels",
        (),
        {
            "channels": (
                type(
                    "Channel",
                    (),
                    {"settings": type("Settings", (), {"api_mode": "chat_completions"})()},
                )(),
            )
        },
    )()
    with pytest.raises(ValueError, match="supported streaming protocol"):
        ReviewCoordinator(
            GitLab(),
            object(),
            DiffLimits(1, 1, 1),
            allowed_projects=frozenset({1}),
            allowed_target_branches=frozenset({"dev"}),
            review_mode=mode,
            channels=channels,
        )


def test_agent_rejects_chat_completions_channel(monkeypatch):
    channels = [
        {
            "id": "chat",
            "base_url": "https://chat.test/v1",
            "api_key_env": "AGENT_CHAT_KEY",
            "model": "chat-model",
            "api_mode": "chat_completions",
        }
    ]
    monkeypatch.setenv("AGENT_CHAT_KEY", "chat-secret")
    with pytest.raises(ValidationError):
        WorkerSettings(
            gitlab_base_url="https://git.test",
            gitlab_project_token="fixture",
            gitlab_reviewer_user_id=1,
            allowed_projects={1},
            model_channels=channels,
            review_mode="agent",
        )


def tool_events(
    *, name="read_file", raw=None, stop="tool_use", duplicate=False, thinking=True, tool_id="tool-1"
):
    raw = (
        raw
        if raw is not None
        else json.dumps(
            {
                "side": "head",
                "path": "src/service.py",
                "start_line": 1,
                "end_line": 10,
            }
        )
    )
    events = [stream_events()[0]]
    index = 0
    if thinking:
        events += [
            frame(
                "content_block_start",
                index=index,
                content_block={"type": "thinking", "thinking": ""},
            ),
            frame(
                "content_block_delta",
                index=index,
                delta={"type": "thinking_delta", "thinking": "private-thinking"},
            ),
            frame(
                "content_block_delta",
                index=index,
                delta={"type": "signature_delta", "signature": "opaque-signature"},
            ),
            frame("content_block_stop", index=index),
            frame(
                "content_block_start",
                index=index + 1,
                content_block={"type": "redacted_thinking", "data": "opaque-redacted"},
            ),
            frame("content_block_stop", index=index + 1),
        ]
        index += 2
    for offset in range(2 if duplicate else 1):
        events.append(
            frame(
                "content_block_start",
                index=index + offset,
                content_block={"type": "tool_use", "id": tool_id, "name": name, "input": {}},
            )
        )
        for partial in (raw[:13], raw[13:]):
            events.append(
                frame(
                    "content_block_delta",
                    index=index + offset,
                    delta={"type": "input_json_delta", "partial_json": partial},
                )
            )
        events.append(frame("content_block_stop", index=index + offset))
    return [*events, frame("message_delta", delta={"stop_reason": stop}), frame("message_stop")]


async def single_turn(model, messages):
    method = getattr(model, "review_turn", None)
    assert callable(method), "需要显式的单次模型请求接口"
    return await method(messages, tools=evidence_tools())


async def test_agent_native_turn_replays_opaque_blocks_without_hidden_calls(caplog):
    requests = []
    schema = copy.deepcopy(_REVIEW_SCHEMA)

    def handle(request):
        requests.append(json.loads(request.content))
        data = b"".join(tool_events() if len(requests) == 1 else stream_events())
        return httpx.Response(200, stream=Chunks([data[i : i + 7] for i in range(0, len(data), 7)]))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        model = reviewer(client)
        messages = [{"role": "user", "content": "private-prompt"}]
        with caplog.at_level(logging.INFO):
            turn = await single_turn(model, messages)
            assert len(requests) == 1
            assert turn.stop_reason == "tool_use" and turn.text == ""
            assert turn.tool_uses[0].arguments["side"] == "head"
            assert turn.assistant_content[:2] == (
                {
                    "type": "thinking",
                    "thinking": "private-thinking",
                    "signature": "opaque-signature",
                },
                {"type": "redacted_thinking", "data": "opaque-redacted"},
            )
            messages += [
                {"role": "assistant", "content": list(turn.assistant_content)},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tool-1", "content": "safe"}
                    ],
                },
            ]
            final = await single_turn(model, messages)
    assert final.stop_reason == "end_turn" and not final.tool_uses
    assert len(requests) == 2
    assert requests[1]["messages"] == messages
    assert requests[0]["tool_choice"] == {"type": "auto"}
    assert all(tool["strict"] for tool in requests[0]["tools"])
    assert (
        "evidence_ids"
        in requests[0]["output_config"]["format"]["schema"]["properties"]["findings"]["items"][
            "required"
        ]
    )
    assert schema == _REVIEW_SCHEMA
    for secret in (
        "private-thinking",
        "opaque-signature",
        "opaque-redacted",
        "private-prompt",
        "secret-key",
    ):
        assert secret not in caplog.text


@pytest.mark.parametrize("caller", [None, {"type": "direct"}])
async def test_native_tool_preserves_optional_direct_caller(caller):
    events = tool_events(thinking=False)
    events[1] = frame(
        "content_block_start",
        index=0,
        content_block={
            "type": "tool_use",
            "id": "tool-1",
            "name": "read_file",
            "input": {},
            "caller": caller,
        },
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks(events)))
    ) as http:
        turn = await single_turn(reviewer(http), [{"role": "user", "content": "prompt"}])
    assert turn.assistant_content[0]["caller"] == caller
    assert len(turn.tool_uses) == 1


@pytest.mark.parametrize(
    "caller",
    [
        {"type": "code_execution_20260120", "tool_id": "server-1"},
        {"type": "direct", "extra": True},
        "direct",
    ],
)
async def test_native_tool_rejects_non_direct_caller(caller):
    events = tool_events(thinking=False)
    events[1] = frame(
        "content_block_start",
        index=0,
        content_block={
            "type": "tool_use",
            "id": "tool-1",
            "name": "read_file",
            "input": {},
            "caller": caller,
        },
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks(events)))
    ) as http:
        with pytest.raises(ModelResponseError):
            await single_turn(reviewer(http), [{"role": "user", "content": "prompt"}])


@pytest.mark.parametrize(
    "options,code",
    [
        ({"name": "shell"}, "agent_unknown_tool"),
        ({"raw": "[]"}, "agent_invalid_tool_arguments"),
        ({"raw": '{"side":'}, "agent_invalid_tool_arguments"),
        ({"raw": '{"side":', "stop": "max_tokens"}, "model_response_incomplete"),
        ({"duplicate": True}, "invalid_model_api_response"),
        ({"stop": "end_turn"}, "invalid_model_api_response"),
        ({"stop": "refusal"}, "model_response_incomplete"),
    ],
)
async def test_agent_turn_fails_closed(options, code):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, stream=Chunks(tool_events(**options)))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ModelResponseError) as caught:
            await single_turn(reviewer(client), [{"role": "user", "content": "prompt"}])
    assert caught.value.error_code == code
    assert len(calls) == 1


@pytest.mark.parametrize(
    "mutation,code",
    [
        (lambda events: events[:-1], "invalid_model_api_response"),
        (lambda events: [*events, events[-1]], "invalid_model_api_response"),
        (
            lambda events: [event for event in events if b"signature_delta" not in event],
            "invalid_model_api_response",
        ),
        (lambda events: [b"data: " + b"x" * 262145], "model_response_too_large"),
        (
            lambda events: [
                frame("error", error={"type": "overloaded_error", "message": "private-failure"})
            ],
            "model_stream_error",
        ),
    ],
)
async def test_agent_incomplete_stream_never_returns_tools(mutation, code, caplog):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=Chunks(mutation(tool_events())))
        )
    ) as http:
        with pytest.raises(ModelResponseError) as caught:
            await single_turn(reviewer(http), [{"role": "user", "content": "prompt"}])
    assert caught.value.error_code == code
    assert "private-failure" not in caplog.text


async def test_agent_bounded_replay_and_stream_total(monkeypatch):
    import ai_reviewer.model as model_module

    monkeypatch.setattr(model_module, "_MAX_AGENT_SESSION_BYTES", 1024)
    stream_limit = len(b"".join(tool_events())) - 1
    monkeypatch.setattr(model_module, "_MAX_SSE_STREAM_BYTES", stream_limit)
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, stream=Chunks(tool_events()))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        with pytest.raises(ModelResponseError, match="session budget"):
            await single_turn(reviewer(http), [{"role": "user", "content": "x" * 1024}])
        assert not calls
        with pytest.raises(ModelResponseError, match="session budget"):
            await single_turn(reviewer(http), [{"role": "user", "content": "short"}])
    assert len(calls) == 1


@pytest.mark.parametrize(
    "error,code",
    [
        (httpx.ReadTimeout("private-error"), "model_stream_idle_timeout"),
        (asyncio.CancelledError(), None),
    ],
)
async def test_agent_timeout_and_cancel_dont_retry(error, code):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=Chunks(tool_events()[:4], error))
        )
    ) as http:
        with pytest.raises(ModelResponseError if code else asyncio.CancelledError) as caught:
            await single_turn(reviewer(http), [{"role": "user", "content": "prompt"}])
        if code:
            assert caught.value.error_code == code


@pytest.mark.parametrize(
    "initial,final",
    [("", "signed-final"), ("signed-in-start", None), ("signed-in-start", "signed-final")],
)
async def test_native_thinking_start_signature_is_preserved_and_delta_updates(initial, final):
    events = tool_events(thinking=False)
    thinking = [
        frame(
            "content_block_start",
            index=0,
            content_block={"type": "thinking", "thinking": "opaque-thought", "signature": initial},
        ),
    ]
    if final is not None:
        thinking.append(
            frame(
                "content_block_delta",
                index=0,
                delta={"type": "signature_delta", "signature": final},
            )
        )
    thinking.append(frame("content_block_stop", index=0))
    shifted = [event.replace(b'"index": 0', b'"index": 1') for event in events[1:]]
    data = [events[0], *thinking, *shifted]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks(data)))
    ) as http:
        turn = await single_turn(reviewer(http), [{"role": "user", "content": "prompt"}])
    assert turn.assistant_content[0] == {
        "type": "thinking",
        "thinking": "opaque-thought",
        "signature": final if final is not None else initial,
    }


async def test_responses_agent_turn_preserves_function_items_for_one_explicit_next_call():
    request_bodies = []
    arguments = json.dumps(
        {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 10}
    )
    function_item = {
        "id": "fc_item_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "read_file",
        "arguments": arguments,
    }
    final_output = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": '{"summary":"ok","findings":[]}'}],
    }

    def handle(request):
        body = json.loads(request.content)
        request_bodies.append(body)
        if len(request_bodies) == 1:
            events = [
                _sse_event("response.created", response=_response(status="in_progress")),
                _sse_event(
                    "response.output_item.added",
                    output_index=0,
                    item={**function_item, "arguments": ""},
                ),
                _sse_event(
                    "response.function_call_arguments.delta",
                    item_id="fc_item_1",
                    output_index=0,
                    delta=arguments[:17],
                ),
                _sse_event(
                    "response.function_call_arguments.delta",
                    item_id="fc_item_1",
                    output_index=0,
                    delta=arguments[17:],
                ),
                _sse_event(
                    "response.function_call_arguments.done",
                    item_id="fc_item_1",
                    output_index=0,
                    arguments=arguments,
                ),
                _sse_event("response.output_item.done", output_index=0, item=function_item),
                _sse_event(
                    "response.completed",
                    response={
                        **_response(status="completed"),
                        "output": [function_item],
                        "usage": {"input_tokens": 12, "output_tokens": 3},
                    },
                ),
            ]
        else:
            events = [
                _sse_event("response.created", response=_response(status="in_progress")),
                _sse_event("response.output_item.added", output_index=0, item=final_output),
                _sse_event(
                    "response.content_part.added",
                    output_index=0,
                    content_index=0,
                    part={"type": "output_text", "text": ""},
                ),
                _sse_event(
                    "response.output_text.delta",
                    item_id="msg_1",
                    output_index=0,
                    content_index=0,
                    delta='{"summary":"ok","findings":[]}',
                ),
                _sse_event(
                    "response.output_text.done",
                    item_id="msg_1",
                    output_index=0,
                    content_index=0,
                    text='{"summary":"ok","findings":[]}',
                ),
                _sse_event(
                    "response.content_part.done",
                    output_index=0,
                    content_index=0,
                    part={"type": "output_text", "text": '{"summary":"ok","findings":[]}'},
                ),
                _sse_event("response.output_item.done", output_index=0, item=final_output),
                _sse_event(
                    "response.completed",
                    response={
                        **_response(status="completed"),
                        "output": [final_output],
                        "usage": {"input_tokens": 20, "output_tokens": 8},
                    },
                ),
            ]
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=b"".join(events),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        model = OpenAIReviewer(
            base_url="https://relay.test/v1",
            api_key="secret-key",
            model="test-gpt-model",
            http_client=http,
            api_mode="responses_sse",
            reasoning_effort="high",
        )
        tools = evidence_tools()
        tools_snapshot = copy.deepcopy(tools)
        messages = [{"role": "user", "content": "private-prompt"}]
        turn = await model.review_turn(messages, tools=tools)
        assert len(request_bodies) == 1
        assert turn.stop_reason == "tool_use"
        assert turn.tool_uses[0].arguments["path"] == "src/service.py"
        assert turn.assistant_content == (function_item,)
        messages.extend(
            [
                {"role": "assistant", "content": list(turn.assistant_content)},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": "safe evidence",
                        }
                    ],
                },
            ]
        )
        final = await model.review_turn(messages, tools=tools)

    assert final.stop_reason == "end_turn"
    assert final.text == '{"summary":"ok","findings":[]}'
    assert len(request_bodies) == 2
    first, second = request_bodies
    assert first["store"] is False and second["store"] is False
    assert first["input"] == [
        {"role": "user", "content": [{"type": "input_text", "text": "private-prompt"}]}
    ]
    assert second["input"][-2:] == [
        function_item,
        {"type": "function_call_output", "call_id": "call_1", "output": "safe evidence"},
    ]
    assert first["tools"][0]["strict"] is True
    assert all(tool["strict"] is True for tool in first["tools"])
    assert set(nested_schema_keys([tool["parameters"] for tool in first["tools"]])).isdisjoint(
        {"minLength", "maxLength", "minItems", "maxItems"}
    )
    assert tools == tools_snapshot
    assert tools[1]["input_schema"]["properties"]["query"]["maxLength"] == 200
    assert tools[2]["input_schema"]["properties"]["path"]["maxLength"] == 500
    assert first["text"]["format"]["strict"] is True
    assert "max_reasoning_chars" not in first


def _responses_tool_turn_with_message(phase, *, text="working on evidence"):
    arguments = json.dumps(
        {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 2}
    )
    function_item = {
        "id": "fc_item_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "read_file",
        "arguments": arguments,
    }
    reasoning_events, reasoning_item = _explicit_reasoning_stream(
        0, "reasoning-1", "opaque-reasoning"
    )
    message_events, message_item = _responses_message_events(1, "msg_1", text, phase=phase)
    function_events = [
        _sse_event(
            "response.output_item.added",
            output_index=2,
            item={**function_item, "arguments": ""},
        ),
        _sse_event(
            "response.function_call_arguments.delta",
            item_id="fc_item_1",
            output_index=2,
            delta=arguments,
        ),
        _sse_event(
            "response.function_call_arguments.done",
            item_id="fc_item_1",
            output_index=2,
            arguments=arguments,
        ),
        _sse_event("response.output_item.done", output_index=2, item=function_item),
    ]
    events = [
        _sse_event("response.created", response=_response(status="in_progress")),
        *reasoning_events,
        *message_events,
        *function_events,
        _sse_event(
            "response.completed",
            response={
                **_response(status="completed"),
                "output": [reasoning_item, message_item, function_item],
            },
        ),
    ]
    return events, (reasoning_item, message_item, function_item), function_item


@pytest.mark.parametrize("phase", [None, "commentary"])
async def test_responses_agent_tool_turn_allows_commentary_without_phase(phase):
    request_bodies = []
    tool_events, tool_items, function_item = _responses_tool_turn_with_message(
        phase, text="working on evidence"
    )
    final = '{"summary":"ok","findings":[]}'
    final_events, final_item = _responses_message_events(0, "msg_final", final)

    def handle(request):
        request_bodies.append(json.loads(request.content))
        if len(request_bodies) == 1:
            events = tool_events
        else:
            events = [
                _sse_event("response.created", response=_response(status="in_progress")),
                *final_events,
                _sse_event(
                    "response.completed",
                    response={
                        **_response(status="completed"),
                        "output": [final_item],
                    },
                ),
            ]
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=b"".join(events),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        model = OpenAIReviewer(
            base_url="https://relay.test/v1",
            api_key="secret-key",
            model="test-gpt-model",
            http_client=http,
            api_mode="responses_sse",
            reasoning_effort="high",
        )
        messages = [{"role": "user", "content": "private-prompt"}]
        turn = await model.review_turn(messages, tools=evidence_tools())
        assert turn.stop_reason == "tool_use"
        assert turn.text == "working on evidence"
        assert turn.assistant_content == tool_items
        messages.extend(
            [
                {"role": "assistant", "content": list(turn.assistant_content)},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": "safe evidence",
                        }
                    ],
                },
            ]
        )
        final_turn = await model.review_turn(messages, tools=evidence_tools())

    assert final_turn.stop_reason == "end_turn"
    assert final_turn.text == final
    assert request_bodies[1]["input"][-3:-1] == [tool_items[1], function_item]
    assert request_bodies[1]["input"][-2:] == [
        function_item,
        {"type": "function_call_output", "call_id": "call_1", "output": "safe evidence"},
    ]


@pytest.mark.parametrize(
    ("phase", "expected_phases", "forbidden"),
    [
        ("final_answer", ["final_answer"], None),
        ("secret-custom-phase", ["other"], "secret-custom-phase"),
        (["secret-list"], ["other"], "secret-list"),
        ({"secret-dict": "dict-secret"}, ["other"], "dict-secret"),
    ],
)
async def test_responses_agent_tool_turn_rejects_disallowed_message_phase_safely(
    caplog, phase, expected_phases, forbidden
):
    caplog.set_level(logging.INFO, logger="ai_reviewer.model")
    text = "TOP-SECRET-COMMENTARY"
    events, _, _ = _responses_tool_turn_with_message(phase, text=text)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b"".join(events),
            )
        )
    ) as http:
        model = OpenAIReviewer(
            base_url="https://relay.test/v1",
            api_key="secret-key",
            model="test-gpt-model",
            http_client=http,
            api_mode="responses_sse",
            reasoning_effort="high",
        )
        with pytest.raises(ModelResponseError) as captured:
            await model.review_turn(
                [{"role": "user", "content": "private-prompt"}],
                tools=evidence_tools(),
            )

    assert captured.value.error_code == "invalid_model_api_response"
    record = next(record for record in caplog.records if record.name == "ai_reviewer.model")
    diagnostic = record.model_metrics["responses_diagnostic"]
    assert diagnostic["origin"] == "finish"
    assert diagnostic["reason"] == "tool_turn_disallowed_message_phase"
    assert diagnostic["message_phases"] == expected_phases
    assert text not in caplog.text
    assert text not in json.dumps(record.model_metrics)
    if forbidden is not None:
        assert forbidden not in caplog.text
        assert forbidden not in json.dumps(record.model_metrics)


async def test_responses_agent_end_turn_tolerates_non_scalar_message_phase():
    final = '{"summary":"ok","findings":[]}'
    message_events, message_item = _responses_message_events(
        0, "msg_final", final, phase=["ignored"]
    )
    events = [
        _sse_event("response.created", response=_response(status="in_progress")),
        *message_events,
        _sse_event(
            "response.completed",
            response={
                **_response(status="completed"),
                "output": [message_item],
            },
        ),
    ]

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b"".join(events),
            )
        )
    ) as http:
        turn = await OpenAIReviewer(
            base_url="https://relay.test/v1",
            api_key="secret-key",
            model="test-gpt-model",
            http_client=http,
            api_mode="responses_sse",
            reasoning_effort="high",
        ).review_turn(
            [{"role": "user", "content": "private-prompt"}],
            tools=evidence_tools(),
        )

    assert turn.stop_reason == "end_turn"
    assert turn.text == final
    assert turn.assistant_content == (message_item,)


async def test_responses_agent_tool_turn_commentary_still_obeys_text_budget():
    events, _, _ = _responses_tool_turn_with_message(
        "commentary", text="commentary exceeds the text budget"
    )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b"".join(events),
            )
        )
    ) as http:
        model = OpenAIReviewer(
            base_url="https://relay.test/v1",
            api_key="secret-key",
            model="test-gpt-model",
            http_client=http,
            api_mode="responses_sse",
            reasoning_effort="high",
            max_response_chars=10,
        )
        with pytest.raises(ModelResponseError) as captured:
            await model.review_turn(
                [{"role": "user", "content": "private-prompt"}],
                tools=evidence_tools(),
            )

    assert captured.value.error_code == "model_response_too_large"


async def test_responses_agent_long_explicit_reasoning_does_not_consume_final_text_budget():
    final = '{"summary":"ok","findings":[]}'
    reasoning_text = "r" * 50_050
    reasoning_events, reasoning_item = _explicit_reasoning_stream(0, "reasoning-1", reasoning_text)
    message_events, message_item = _responses_message_events(1, "item-1", final)
    events = [
        _sse_event("response.created", response=_response(status="in_progress")),
        *reasoning_events,
        *message_events,
        _sse_event(
            "response.completed",
            response={
                **_response(status="completed"),
                "output": [reasoning_item, message_item],
            },
        ),
    ]

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b"".join(events),
            )
        )
    ) as http:
        model = OpenAIReviewer(
            base_url="https://relay.test/v1",
            api_key="secret-key",
            model="deepseek-flash",
            http_client=http,
            api_mode="responses_sse",
            reasoning_effort="high",
        )
        turn = await model.review_turn(
            [{"role": "user", "content": "private-prompt"}], tools=evidence_tools()
        )

    assert turn.stop_reason == "end_turn"
    assert turn.text == final
    assert turn.assistant_content[0] == reasoning_item


async def test_responses_agent_rejects_reasoning_text_over_its_own_budget():
    reasoning_events, reasoning_item = _explicit_reasoning_stream(0, "reasoning-1", "x" * 101)
    message_events, message_item = _responses_message_events(
        1, "item-1", '{"summary":"ok","findings":[]}'
    )
    events = [
        _sse_event("response.created", response=_response(status="in_progress")),
        *reasoning_events,
        *message_events,
        _sse_event(
            "response.completed",
            response={
                **_response(status="completed"),
                "output": [reasoning_item, message_item],
            },
        ),
    ]

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b"".join(events),
            )
        )
    ) as http:
        model = OpenAIReviewer(
            base_url="https://relay.test/v1",
            api_key="secret-key",
            model="deepseek-flash",
            http_client=http,
            api_mode="responses_sse",
            reasoning_effort="high",
            max_reasoning_chars=100,
        )
        with pytest.raises(ModelResponseError) as captured:
            await model.review_turn(
                [{"role": "user", "content": "private-prompt"}], tools=evidence_tools()
            )

    assert captured.value.error_code == "model_reasoning_too_large"


async def test_responses_agent_accepts_explicit_reasoning_text_content_parts():
    final = '{"summary":"ok","findings":[]}'
    reasoning_events, reasoning_item = _explicit_reasoning_stream(
        0, "reasoning-1", "private-reasoning-text"
    )
    message_events, message_item = _responses_message_events(1, "item-1", final)
    events = [
        _sse_event("response.created", response=_response(status="in_progress")),
        *reasoning_events,
        *message_events,
        _sse_event(
            "response.completed",
            response={
                **_response(status="completed"),
                "output": [reasoning_item, message_item],
            },
        ),
    ]

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b"".join(events),
            )
        )
    ) as http:
        model = OpenAIReviewer(
            base_url="https://relay.test/v1",
            api_key="secret-key",
            model="deepseek-flash",
            http_client=http,
            api_mode="responses_sse",
            reasoning_effort="high",
        )
        turn = await model.review_turn(
            [{"role": "user", "content": "private-prompt"}], tools=evidence_tools()
        )

    assert turn.stop_reason == "end_turn"
    assert turn.text == final
    assert turn.assistant_content[0] == reasoning_item
    assert "private-reasoning-text" not in turn.text


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_function_arguments_done",
        "missing_message_content_part",
        "mismatched_text_item_id",
        "mismatched_text_content_index",
    ],
)
async def test_responses_agent_rejects_unclosed_or_mismatched_content(mutation):
    arguments = json.dumps(
        {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 2}
    )
    function_item = {
        "id": "fc_item_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "read_file",
        "arguments": arguments,
    }
    message_item = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "{}"}],
    }

    def handle(request):
        if mutation == "missing_function_arguments_done":
            events = [
                _sse_event("response.created", response=_response(status="in_progress")),
                _sse_event(
                    "response.output_item.added",
                    output_index=0,
                    item={**function_item, "arguments": ""},
                ),
                _sse_event(
                    "response.function_call_arguments.delta",
                    item_id="fc_item_1",
                    output_index=0,
                    delta=arguments,
                ),
                _sse_event("response.output_item.done", output_index=0, item=function_item),
                _sse_event(
                    "response.completed",
                    response={**_response(status="completed"), "output": [function_item]},
                ),
            ]
        else:
            events = [
                _sse_event("response.created", response=_response(status="in_progress")),
                _sse_event("response.output_item.added", output_index=0, item=message_item),
            ]
            if mutation != "missing_message_content_part":
                events.append(
                    _sse_event(
                        "response.content_part.added",
                        output_index=0,
                        content_index=0,
                        part={"type": "output_text", "text": ""},
                    )
                )
            events.extend(
                [
                    _sse_event(
                        "response.output_text.delta",
                        item_id="wrong" if mutation == "mismatched_text_item_id" else "msg_1",
                        output_index=0,
                        content_index=1 if mutation == "mismatched_text_content_index" else 0,
                        delta="{}",
                    ),
                    _sse_event(
                        "response.output_text.done",
                        item_id="msg_1",
                        output_index=0,
                        content_index=0,
                        text="{}",
                    ),
                    _sse_event(
                        "response.content_part.done",
                        output_index=0,
                        content_index=0,
                        part={"type": "output_text", "text": "{}"},
                    ),
                    _sse_event("response.output_item.done", output_index=0, item=message_item),
                    _sse_event(
                        "response.completed",
                        response={**_response(status="completed"), "output": [message_item]},
                    ),
                ]
            )
        return httpx.Response(200, stream=Chunks(events))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        with pytest.raises(ModelResponseError, match="invalid Responses"):
            await OpenAIReviewer(
                base_url="https://relay.test/v1",
                api_key="secret-key",
                model="test-gpt-model",
                http_client=http,
                api_mode="responses_sse",
                reasoning_effort="high",
            ).review_turn([{"role": "user", "content": "prompt"}], tools=evidence_tools())


async def test_responses_agent_ignores_third_party_empty_keepalive_before_response_created():
    final_output = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": '{"summary":"ok","findings":[]}'}],
    }
    keepalive = _sse_event(
        "response.output_text.delta",
        **{
            "SSE-Keep-Alive": True,
            "output_index": 0,
            "content_index": 0,
            "delta": "",
        },
    )
    events = [
        keepalive,
        _sse_event("response.created", response=_response(status="in_progress")),
        _sse_event("response.output_item.added", output_index=0, item=final_output),
        _sse_event(
            "response.content_part.added",
            output_index=0,
            content_index=0,
            part={"type": "output_text", "text": ""},
        ),
        _sse_event(
            "response.output_text.delta",
            item_id="msg_1",
            output_index=0,
            content_index=0,
            delta='{"summary":"ok","findings":[]}',
        ),
        _sse_event(
            "response.output_text.done",
            item_id="msg_1",
            output_index=0,
            content_index=0,
            text='{"summary":"ok","findings":[]}',
        ),
        _sse_event(
            "response.content_part.done",
            output_index=0,
            content_index=0,
            part={"type": "output_text", "text": '{"summary":"ok","findings":[]}'},
        ),
        _sse_event("response.output_item.done", output_index=0, item=final_output),
        _sse_event(
            "response.completed",
            response={**_response(status="completed"), "output": [final_output]},
        ),
    ]

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks(events)))
    ) as http:
        turn = await OpenAIReviewer(
            base_url="https://relay.test/v1",
            api_key="secret-key",
            model="test-gpt-model",
            http_client=http,
            api_mode="responses_sse",
            reasoning_effort="high",
        ).review_turn([{"role": "user", "content": "prompt"}], tools=evidence_tools())

    assert turn.text == '{"summary":"ok","findings":[]}'


@pytest.mark.parametrize("item_id", [None, ""])
def test_third_party_empty_keepalive_accepts_empty_item_id(item_id):
    event = {
        "type": "response.output_text.delta",
        "SSE-Keep-Alive": True,
        "output_index": 0,
        "content_index": 0,
        "delta": "",
        "item_id": item_id,
    }

    assert _is_third_party_responses_keepalive(event)


async def test_responses_agent_rejects_non_sentinel_delta_before_response_created():
    event = _sse_event(
        "response.output_text.delta",
        item_id="msg_1",
        output_index=0,
        content_index=0,
        delta="",
    )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks([event])))
    ) as http:
        with pytest.raises(ModelResponseError) as captured:
            await OpenAIReviewer(
                base_url="https://relay.test/v1",
                api_key="secret-key",
                model="test-gpt-model",
                http_client=http,
                api_mode="responses_sse",
                reasoning_effort="high",
            ).review_turn([{"role": "user", "content": "prompt"}], tools=evidence_tools())

    assert captured.value.error_code == "invalid_model_api_response"


def _native_multi_tool_events(count):
    events = [stream_events()[0]]
    for index in range(count):
        raw = json.dumps(
            {
                "side": "head",
                "path": f"src/file{index}.py",
                "start_line": 1,
                "end_line": 2,
            }
        )
        events.extend(
            [
                frame(
                    "content_block_start",
                    index=index,
                    content_block={
                        "type": "tool_use",
                        "id": f"tool-{index}",
                        "name": "read_file",
                        "input": {},
                    },
                ),
                frame(
                    "content_block_delta",
                    index=index,
                    delta={"type": "input_json_delta", "partial_json": raw},
                ),
                frame("content_block_stop", index=index),
            ]
        )
    return [
        *events,
        frame("message_delta", delta={"stop_reason": "tool_use"}),
        frame("message_stop"),
    ]


def _responses_multi_tool_events(count):
    items = []
    events = [_sse_event("response.created", response=_response(status="in_progress"))]
    for index in range(count):
        arguments = json.dumps(
            {
                "side": "head",
                "path": f"src/file{index}.py",
                "start_line": 1,
                "end_line": 2,
            }
        )
        item = {
            "id": f"fc_item_{index}",
            "type": "function_call",
            "call_id": f"call_{index}",
            "name": "read_file",
            "arguments": arguments,
        }
        items.append(item)
        events.extend(
            [
                _sse_event(
                    "response.output_item.added",
                    output_index=index,
                    item={**item, "arguments": ""},
                ),
                _sse_event(
                    "response.function_call_arguments.delta",
                    item_id=item["id"],
                    output_index=index,
                    delta=arguments,
                ),
                _sse_event(
                    "response.function_call_arguments.done",
                    item_id=item["id"],
                    output_index=index,
                    arguments=arguments,
                ),
                _sse_event("response.output_item.done", output_index=index, item=item),
            ]
        )
    events.append(
        _sse_event(
            "response.completed",
            response={**_response(status="completed"), "output": items},
        )
    )
    return events


def _responses_reviewer(http):
    return OpenAIReviewer(
        base_url="https://relay.test/v1",
        api_key="secret-key",
        model="test-gpt-model",
        http_client=http,
        api_mode="responses_sse",
        reasoning_effort="high",
    )


@pytest.mark.parametrize("count", [16, 17])
async def test_responses_agent_tool_hard_cap_is_16(count):
    events = _responses_multi_tool_events(count)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks(events)))
    ) as http:
        model = _responses_reviewer(http)
        if count == 17:
            with pytest.raises(ModelResponseError) as captured:
                await model.review_turn(
                    [{"role": "user", "content": "prompt"}], tools=evidence_tools()
                )
            assert captured.value.error_code == "agent_tool_budget"
            return
        turn = await model.review_turn(
            [{"role": "user", "content": "prompt"}], tools=evidence_tools()
        )
    assert turn.stop_reason == "tool_use"
    assert len(turn.tool_uses) == 16
    assert [item.id for item in turn.tool_uses] == [f"call_{index}" for index in range(16)]


@pytest.mark.parametrize("count", [16, 17])
async def test_native_agent_tool_hard_cap_is_16(count):
    events = _native_multi_tool_events(count)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks(events)))
    ) as http:
        model = reviewer(http)
        if count == 17:
            with pytest.raises(ModelResponseError) as captured:
                await model.review_turn(
                    [{"role": "user", "content": "prompt"}], tools=evidence_tools()
                )
            assert captured.value.error_code == "agent_tool_budget"
            return
        turn = await model.review_turn(
            [{"role": "user", "content": "prompt"}], tools=evidence_tools()
        )
    assert turn.stop_reason == "tool_use"
    assert len(turn.tool_uses) == 16
    assert [item.id for item in turn.tool_uses] == [f"tool-{index}" for index in range(16)]


async def test_responses_six_function_calls_encode_six_matching_outputs():
    events = _responses_multi_tool_events(6)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks(events)))
    ) as http:
        turn = await _responses_reviewer(http).review_turn(
            [{"role": "user", "content": "prompt"}], tools=evidence_tools()
        )
    call_ids = [item.id for item in turn.tool_uses]
    assert call_ids == [f"call_{index}" for index in range(6)]
    messages = [
        {"role": "user", "content": "prompt"},
        {"role": "assistant", "content": list(turn.assistant_content)},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": json.dumps({"status": "error", "error_code": "agent_tool_budget"}),
                }
                for call_id in call_ids
            ],
        },
    ]

    encoded = _responses_agent_input(messages)
    outputs = [item for item in encoded if item.get("type") == "function_call_output"]
    assert len(outputs) == 6
    assert [item["call_id"] for item in outputs] == call_ids
    assert all(json.loads(item["output"])["error_code"] == "agent_tool_budget" for item in outputs)


def _model_metrics(caplog):
    records = [record for record in caplog.records if hasattr(record, "model_metrics")]
    assert len(records) == 1
    return records[0].model_metrics


def _assert_safe_session_budget(budget):
    assert isinstance(budget, dict)
    assert isinstance(budget.get("trigger"), str)
    for key, value in budget.items():
        if key != "trigger":
            assert type(value) is int and value >= 0, key


def test_sse_stream_budget_defaults_are_decoupled():
    import ai_reviewer.model as model_module

    assert model_module._MAX_AGENT_SESSION_BYTES == 8 * 1024 * 1024
    assert model_module._MAX_SSE_STREAM_BYTES == 32 * 1024 * 1024


def _pad_sse_comments(stream: bytes, minimum_bytes: int) -> bytes:
    if len(stream) >= minimum_bytes:
        return stream
    return stream + b": " + b"x" * (minimum_bytes - len(stream) - 4) + b"\n\n"


def _sse_completion_fixture(api_mode, text):
    messages = [{"role": "user", "content": "short"}]
    if api_mode == "responses_sse":
        events, item = _responses_message_events(0, "item-1", text)
        events = [
            _sse_event("response.created", response=_response(status="in_progress")),
            *events,
            _sse_event(
                "response.completed",
                response={**_response(status="completed"), "output": [item]},
            ),
        ]
        input_bytes = len(json.dumps(_responses_agent_input(messages), ensure_ascii=False).encode())
        output_bytes = len(json.dumps([item], ensure_ascii=False).encode())
    else:
        events = stream_events(text=text)
        input_bytes = len(json.dumps(messages, ensure_ascii=False).encode())
        output_bytes = len(
            json.dumps([{"type": "text", "text": text}], ensure_ascii=False).encode()
        )
    return messages, events, input_bytes, output_bytes


@pytest.mark.parametrize("api_mode", ["responses_sse", "claude_messages"])
async def test_raw_sse_stream_over_session_limit_completes(monkeypatch, caplog, api_mode):
    import ai_reviewer.model as model_module

    messages, events, input_bytes, output_bytes = _sse_completion_fixture(api_mode, "ok")
    session_limit = max(input_bytes, output_bytes) + 16
    raw_stream = _pad_sse_comments(b"".join(events), session_limit + 64)
    stream_limit = len(raw_stream) + 64
    assert input_bytes < session_limit
    assert output_bytes < session_limit < len(raw_stream) < stream_limit
    monkeypatch.setattr(model_module, "_MAX_AGENT_SESSION_BYTES", session_limit)
    monkeypatch.setattr(model_module, "_MAX_SSE_STREAM_BYTES", stream_limit)
    chunks = [raw_stream[i : i + 32] for i in range(0, len(raw_stream), 32)]

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks(chunks)))
    ) as http:
        model = _responses_reviewer(http) if api_mode == "responses_sse" else reviewer(http)
        with caplog.at_level(logging.INFO, logger="ai_reviewer.model"):
            turn = await single_turn(model, messages)
    assert turn.stop_reason == "end_turn"
    assert turn.text == "ok"
    metrics = _model_metrics(caplog)
    assert "session_budget" not in metrics
    assert "agent_session_budget" not in caplog.text


@pytest.mark.parametrize(
    "api_mode,expected_trigger",
    [
        ("responses_sse", "responses_output"),
        ("claude_messages", "claude_output"),
    ],
)
async def test_structured_output_still_uses_agent_session_budget(
    monkeypatch, caplog, api_mode, expected_trigger
):
    import ai_reviewer.model as model_module

    messages, events, input_bytes, output_bytes = _sse_completion_fixture(api_mode, "x" * 512)
    session_limit = output_bytes - 1
    raw_stream = b"".join(events)
    stream_limit = len(raw_stream) + 64
    assert input_bytes < session_limit < len(raw_stream) < stream_limit
    monkeypatch.setattr(model_module, "_MAX_AGENT_SESSION_BYTES", session_limit)
    monkeypatch.setattr(model_module, "_MAX_SSE_STREAM_BYTES", stream_limit)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks(events)))
    ) as http:
        model = _responses_reviewer(http) if api_mode == "responses_sse" else reviewer(http)
        with caplog.at_level(logging.INFO, logger="ai_reviewer.model"):
            with pytest.raises(ModelResponseError) as caught:
                await single_turn(model, messages)
    assert caught.value.error_code == "agent_session_budget"
    budget = _model_metrics(caplog)["session_budget"]
    assert budget["trigger"] == expected_trigger
    assert budget["bytes"] == output_bytes
    assert budget["limit_bytes"] == session_limit
    _assert_safe_session_budget(budget)


class _SwitchLimitChunks(Chunks):
    def __init__(self, chunks, module, limit):
        super().__init__(chunks)
        self.module = module
        self.limit = limit

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        self.module._MAX_AGENT_SESSION_BYTES = self.limit


async def test_agent_session_budget_logs_messages_input_diagnostics(monkeypatch, caplog):
    import ai_reviewer.model as model_module

    sentinel = "MESSAGES-INPUT-SECRET-SENTINEL"
    messages = [
        {"role": "user", "content": f"{sentinel}-one"},
        {"role": "assistant", "content": [{"type": "text", "text": f"{sentinel}-two"}]},
    ]
    encoded_bytes = len(json.dumps(messages, ensure_ascii=False).encode())
    limit = encoded_bytes - 1
    monkeypatch.setattr(model_module, "_MAX_AGENT_SESSION_BYTES", limit)

    def handle(request):
        pytest.fail("session budget must fail before HTTP call")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        with caplog.at_level(logging.INFO, logger="ai_reviewer.model"):
            with pytest.raises(ModelResponseError) as caught:
                await single_turn(reviewer(http), messages)
    assert caught.value.error_code == "agent_session_budget"
    budget = _model_metrics(caplog)["session_budget"]
    assert budget == {
        "trigger": "messages_input",
        "bytes": encoded_bytes,
        "limit_bytes": limit,
        "message_count": 2,
    }
    _assert_safe_session_budget(budget)
    assert sentinel not in caplog.text


async def test_agent_session_budget_logs_responses_input_diagnostics(monkeypatch, caplog):
    import ai_reviewer.model as model_module

    sentinel = "RESPONSES-INPUT-SECRET-SENTINEL"
    messages = [{"role": "user", "content": sentinel}]
    original_bytes = len(json.dumps(messages, ensure_ascii=False).encode())
    converted_bytes = len(
        json.dumps(
            [{"role": "user", "content": [{"type": "input_text", "text": sentinel}]}],
            ensure_ascii=False,
        ).encode()
    )
    assert converted_bytes > original_bytes
    monkeypatch.setattr(model_module, "_MAX_AGENT_SESSION_BYTES", original_bytes)

    def handle(request):
        pytest.fail("responses input budget must fail before HTTP call")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        with caplog.at_level(logging.INFO, logger="ai_reviewer.model"):
            with pytest.raises(ModelResponseError) as caught:
                await _responses_reviewer(http).review_turn(messages, tools=evidence_tools())
    assert caught.value.error_code == "agent_session_budget"
    budget = _model_metrics(caplog)["session_budget"]
    assert budget == {
        "trigger": "responses_input",
        "bytes": converted_bytes,
        "limit_bytes": original_bytes,
        "message_count": 1,
        "item_count": 1,
    }
    _assert_safe_session_budget(budget)
    assert sentinel not in caplog.text


async def test_agent_session_budget_logs_responses_stream_diagnostics(monkeypatch, caplog):
    import ai_reviewer.model as model_module

    sentinel = "RESPONSES-STREAM-SECRET-SENTINEL"
    events = [
        _sse_event("response.created", response=_response(status="in_progress")),
        _sse_event(
            "response.output_item.added",
            output_index=0,
            item={
                "id": "msg-1",
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": [],
            },
        ),
        _sse_event(
            "response.content_part.added",
            output_index=0,
            content_index=0,
            part={"type": "output_text", "text": ""},
        ),
        _sse_event(
            "response.output_text.delta",
            item_id="msg-1",
            output_index=0,
            content_index=0,
            delta=sentinel,
            logprobs=[],
        ),
        _sse_event(
            "response.output_item.added",
            output_index=1,
            item={
                "id": "fc-1",
                "type": "function_call",
                "call_id": "call-1",
                "name": "read_file",
                "arguments": "",
            },
        ),
        _sse_event("response.output_item.done", output_index=1, item={}),
    ]
    limit = sum(len(event) for event in events[:5])
    overflow = events[5]
    monkeypatch.setattr(model_module, "_MAX_SSE_STREAM_BYTES", limit)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks(events)))
    ) as http:
        with caplog.at_level(logging.INFO, logger="ai_reviewer.model"):
            with pytest.raises(ModelResponseError) as caught:
                await _responses_reviewer(http).review_turn(
                    [{"role": "user", "content": f"PROMPT-{sentinel}"}],
                    tools=evidence_tools(),
                )
    assert caught.value.error_code == "agent_session_budget"
    budget = _model_metrics(caplog)["session_budget"]
    assert budget == {
        "trigger": "responses_stream",
        "bytes": limit + len(overflow),
        "limit_bytes": limit,
        "chunk_bytes": len(overflow),
        "event_count": 5,
        "output_chars": len(sentinel),
        "reasoning_chars": 0,
        "item_count": 2,
        "tool_calls": 1,
    }
    _assert_safe_session_budget(budget)
    assert sentinel not in caplog.text


async def test_agent_session_budget_logs_responses_output_diagnostics(monkeypatch, caplog):
    import ai_reviewer.model as model_module

    reasoning_sentinel = "RESPONSES-OUTPUT-REASONING-SENTINEL"
    output_sentinel = "RESPONSES-OUTPUT-SECRET-SENTINEL"
    reasoning_events, reasoning_item = _explicit_reasoning_stream(
        0, "reasoning-1", reasoning_sentinel
    )
    message_events, message_item = _responses_message_events(1, "item-1", output_sentinel)
    events = [
        _sse_event("response.created", response=_response(status="in_progress")),
        *reasoning_events,
        *message_events,
        _sse_event(
            "response.completed",
            response={
                **_response(status="completed"),
                "output": [reasoning_item, message_item],
            },
        ),
    ]
    expected_bytes = len(json.dumps([reasoning_item, message_item], ensure_ascii=False).encode())
    limit = expected_bytes - 1
    monkeypatch.setattr(
        model_module, "_MAX_AGENT_SESSION_BYTES", model_module._MAX_AGENT_SESSION_BYTES
    )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, stream=_SwitchLimitChunks(events, model_module, limit)
            )
        )
    ) as http:
        with caplog.at_level(logging.INFO, logger="ai_reviewer.model"):
            with pytest.raises(ModelResponseError) as caught:
                await _responses_reviewer(http).review_turn(
                    [{"role": "user", "content": f"PROMPT-{output_sentinel}"}],
                    tools=evidence_tools(),
                )
    assert caught.value.error_code == "agent_session_budget"
    budget = _model_metrics(caplog)["session_budget"]
    assert budget == {
        "trigger": "responses_output",
        "bytes": expected_bytes,
        "limit_bytes": limit,
        "event_count": len(events),
        "output_chars": len(output_sentinel),
        "reasoning_chars": len(reasoning_sentinel),
        "item_count": 2,
        "tool_calls": 0,
    }
    _assert_safe_session_budget(budget)
    assert reasoning_sentinel not in caplog.text
    assert output_sentinel not in caplog.text


async def test_agent_session_budget_logs_claude_stream_diagnostics(monkeypatch, caplog):
    import ai_reviewer.model as model_module

    output_sentinel = "CLAUDE-STREAM-OUTPUT-SENTINEL"
    thinking_start = "CLAUDE-STREAM-THINKING-START-SENTINEL"
    thinking_delta = "-DELTA-SENTINEL"
    signature_replaced = "CLAUDE-STREAM-SIGNATURE-REPLACED-SENTINEL"
    redacted_data = "CLAUDE-STREAM-REDACTED-SIGNATURE-SENTINEL"
    arguments = {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 2}
    events = [
        stream_events()[0],
        frame("content_block_start", index=0, content_block={"type": "text", "text": ""}),
        frame(
            "content_block_delta",
            index=0,
            delta={"type": "text_delta", "text": output_sentinel},
        ),
        frame("content_block_stop", index=0),
        frame(
            "content_block_start",
            index=1,
            content_block={
                "type": "thinking",
                "thinking": thinking_start,
                "signature": "sig-start",
            },
        ),
        frame(
            "content_block_delta",
            index=1,
            delta={"type": "thinking_delta", "thinking": thinking_delta},
        ),
        frame(
            "content_block_delta",
            index=1,
            delta={"type": "signature_delta", "signature": signature_replaced},
        ),
        frame("content_block_stop", index=1),
        frame(
            "content_block_start",
            index=2,
            content_block={"type": "redacted_thinking", "data": redacted_data},
        ),
        frame("content_block_stop", index=2),
        frame(
            "content_block_start",
            index=3,
            content_block={"type": "tool_use", "id": "tool-1", "name": "read_file", "input": {}},
        ),
        frame(
            "content_block_delta",
            index=3,
            delta={"type": "input_json_delta", "partial_json": json.dumps(arguments)},
        ),
        frame("content_block_stop", index=3),
    ]
    limit = sum(len(event) for event in events[:12])
    overflow = events[12]
    monkeypatch.setattr(model_module, "_MAX_SSE_STREAM_BYTES", limit)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, stream=Chunks(events)))
    ) as http:
        with caplog.at_level(logging.INFO, logger="ai_reviewer.model"):
            with pytest.raises(ModelResponseError) as caught:
                await single_turn(
                    reviewer(http),
                    [{"role": "user", "content": f"PROMPT-{output_sentinel}"}],
                )
    assert caught.value.error_code == "agent_session_budget"
    budget = _model_metrics(caplog)["session_budget"]
    assert budget == {
        "trigger": "claude_stream",
        "bytes": limit + len(overflow),
        "limit_bytes": limit,
        "chunk_bytes": len(overflow),
        "event_count": 12,
        "output_chars": len(output_sentinel),
        "thinking_chars": len(thinking_start) + len(thinking_delta),
        "signature_chars": len(signature_replaced) + len(redacted_data),
        "block_count": 4,
        "tool_calls": 1,
    }
    _assert_safe_session_budget(budget)
    for sentinel in (
        output_sentinel,
        thinking_start,
        thinking_delta,
        signature_replaced,
        redacted_data,
    ):
        assert sentinel not in caplog.text


async def test_agent_session_budget_logs_claude_output_diagnostics(monkeypatch, caplog):
    import ai_reviewer.model as model_module

    thinking_sentinel = "CLAUDE-OUTPUT-THINKING-SENTINEL"
    signature_sentinel = "CLAUDE-OUTPUT-SIGNATURE-SENTINEL"
    redacted_sentinel = "CLAUDE-OUTPUT-REDACTED-SIGNATURE-SENTINEL"
    arguments = {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 2}
    events = [
        stream_events()[0],
        frame(
            "content_block_start",
            index=0,
            content_block={"type": "thinking", "thinking": thinking_sentinel, "signature": ""},
        ),
        frame(
            "content_block_delta",
            index=0,
            delta={"type": "signature_delta", "signature": signature_sentinel},
        ),
        frame("content_block_stop", index=0),
        frame(
            "content_block_start",
            index=1,
            content_block={"type": "redacted_thinking", "data": redacted_sentinel},
        ),
        frame("content_block_stop", index=1),
        frame(
            "content_block_start",
            index=2,
            content_block={"type": "tool_use", "id": "tool-1", "name": "read_file", "input": {}},
        ),
        frame(
            "content_block_delta",
            index=2,
            delta={"type": "input_json_delta", "partial_json": json.dumps(arguments)},
        ),
        frame("content_block_stop", index=2),
        frame("message_delta", delta={"stop_reason": "tool_use"}),
        frame("message_stop"),
    ]
    expected_blocks = [
        {
            "type": "thinking",
            "thinking": thinking_sentinel,
            "signature": signature_sentinel,
        },
        {"type": "redacted_thinking", "data": redacted_sentinel},
        {"type": "tool_use", "id": "tool-1", "name": "read_file", "input": arguments},
    ]
    expected_bytes = len(json.dumps(expected_blocks, ensure_ascii=False).encode())
    limit = expected_bytes - 1
    monkeypatch.setattr(
        model_module, "_MAX_AGENT_SESSION_BYTES", model_module._MAX_AGENT_SESSION_BYTES
    )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, stream=_SwitchLimitChunks(events, model_module, limit)
            )
        )
    ) as http:
        with caplog.at_level(logging.INFO, logger="ai_reviewer.model"):
            with pytest.raises(ModelResponseError) as caught:
                await single_turn(
                    reviewer(http),
                    [{"role": "user", "content": f"PROMPT-{thinking_sentinel}"}],
                )
    assert caught.value.error_code == "agent_session_budget"
    budget = _model_metrics(caplog)["session_budget"]
    assert budget == {
        "trigger": "claude_output",
        "bytes": expected_bytes,
        "limit_bytes": limit,
        "event_count": len(events),
        "output_chars": 0,
        "thinking_chars": len(thinking_sentinel),
        "signature_chars": len(signature_sentinel) + len(redacted_sentinel),
        "block_count": 3,
        "tool_calls": 1,
    }
    _assert_safe_session_budget(budget)
    for sentinel in (thinking_sentinel, signature_sentinel, redacted_sentinel):
        assert sentinel not in caplog.text


async def test_agent_normal_turn_omits_session_budget_metrics(caplog):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=Chunks(tool_events()))
        )
    ) as http:
        with caplog.at_level(logging.INFO, logger="ai_reviewer.model"):
            turn = await single_turn(reviewer(http), [{"role": "user", "content": "prompt"}])
    assert turn.stop_reason == "tool_use"
    metrics = _model_metrics(caplog)
    assert "session_budget" not in metrics
    assert "session_budget" not in caplog.text
