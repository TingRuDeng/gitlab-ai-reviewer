"""Bound, opt-in canary for the Reviewer Responses SSE transport.

The default invocation only prints the plan.  A live run requires ``--live``
plus explicit environment configuration and issues exactly two sequential
requests through the Reviewer Responses SSE transport: one small synthetic diff
and one roughly 60k-character synthetic multi-file change.  No real merge
request, source tree, or environment file is read.

Live configuration comes only from these environment variables:

- ``AI_REVIEW_RESPONSES_CANARY_BASE_URL``
- ``AI_REVIEW_RESPONSES_CANARY_API_KEY``
- ``AI_REVIEW_RESPONSES_CANARY_MODEL``
- ``AI_REVIEW_RESPONSES_CANARY_REASONING_EFFORT`` (optional, defaults to high)
- ``AI_REVIEW_RESPONSES_CANARY_MAX_OUTPUT_TOKENS`` (optional)

The output is a bounded JSON summary.  Credentials, prompts, source text, raw
SSE frames, model text, and exception bodies are never printed or saved.
"""

import argparse
import asyncio
import difflib
import json
import logging
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import httpx

from ai_reviewer.diffing import DiffFile, DiffLimits, ReviewInput, build_review_plan
from ai_reviewer.model import (
    _REVIEW_SCHEMA,
    ModelResponseError,
    OpenAIReviewer,
    model_call_context,
)
from ai_reviewer.review import ReviewValidationError, _invalid_locations, _parse_model_response

_BASE_URL_VARIABLE = "AI_REVIEW_RESPONSES_CANARY_BASE_URL"
_CREDENTIAL_VARIABLE = "AI_REVIEW_RESPONSES_CANARY_API_KEY"
_MODEL_VARIABLE = "AI_REVIEW_RESPONSES_CANARY_MODEL"
_EFFORT_VARIABLE = "AI_REVIEW_RESPONSES_CANARY_REASONING_EFFORT"
_OUTPUT_LIMIT_VARIABLE = "AI_REVIEW_RESPONSES_CANARY_MAX_OUTPUT_TOKENS"

_REASONING_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
_CASE_NAMES = ("small", "large")
_MAX_REQUESTS_PER_CASE = 1
_REQUEST_BUDGET = len(_CASE_NAMES) * _MAX_REQUESTS_PER_CASE
_LARGE_INPUT_MIN_CHARS = 55_000
_LARGE_INPUT_MAX_CHARS = 65_000
_SAFE_TOKEN = re.compile(r"[a-z][a-z0-9_]{0,63}")
_SAFE_EVENT_TYPE = re.compile(r"[a-z][a-z0-9_.]{0,127}")
_SAFE_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}")


class _CanaryError(Exception):
    """Fixed local failure that carries no untrusted text."""

    def __init__(self, code: str, fields: Sequence[str] = ()) -> None:
        super().__init__(code)
        self.code = code
        self.fields = tuple(fields)


class _CanaryConfigurationError(_CanaryError):
    pass


@dataclass(frozen=True, slots=True)
class CanaryConfig:
    base_url: str
    api_key: str = field(repr=False)
    model: str
    reasoning_effort: str = "high"
    max_output_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class _CanaryCase:
    name: str
    prompt: str
    review_input: ReviewInput


@dataclass(frozen=True, slots=True)
class _ExpectedRequest:
    model: str
    prompt: str
    reasoning_effort: str
    max_output_tokens: int | None


def _build_case(name: str, files: Sequence[tuple[str, str, str]]) -> _CanaryCase:
    diff_files = []
    for path, before, after in files:
        diff = "".join(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
                n=3,
            )
        )
        diff_files.append(DiffFile(path, diff))
    plan = build_review_plan(
        diff_files,
        DiffLimits(
            max_files=100,
            max_chars_per_file=20_000,
            max_total_chars=120_000,
            max_review_batches=1,
        ),
    )
    if len(plan.batches) != 1 or plan.skipped:
        raise _CanaryError("synthetic_input_rejected")
    review_input = plan.batches[0].input
    if review_input.included_paths != tuple(path for path, _before, _after in files) or (
        review_input.skipped
    ):
        raise _CanaryError("synthetic_input_rejected")
    if not any(lines for _path, lines in review_input.visible_added_lines):
        raise _CanaryError("synthetic_input_without_added_line")
    return _CanaryCase(name, review_input.text, review_input)


def _large_synthetic_module(variant: int, offset: int) -> str:
    lines = [
        '"""Synthetic review fixture; no production source."""',
        "",
        "from synthetic.pipeline import current, legacy",
        "",
    ]
    for index in range(offset, offset + 58):
        lines.append(f"def transform_{index:03d}(records):")
        if variant == 0:
            lines.append(
                f"    selected = [record for record in records if record.bucket == {index % 17}]"
            )
            lines.append(f"    return legacy(selected, limit={index})")
        else:
            lines.append(
                "    selected = [record for record in records "
                f"if record.bucket in {{{index % 17}, {(index + 1) % 17}}}]"
            )
            lines.append(f"    return current(selected, limit={index})")
        lines.append("")
    return "\n".join(lines) + "\n"


def _synthetic_cases() -> tuple[_CanaryCase, ...]:
    small = _build_case(
        "small",
        [
            (
                "src/synthetic/normalize.py",
                "def normalize(value):\n    return value.strip()\n",
                "def normalize(value):\n    return value.strip().lower()\n",
            )
        ],
    )
    large = _build_case(
        "large",
        [
            (
                f"src/synthetic/service_{number}.py",
                _large_synthetic_module(0, 1 + number * 58),
                _large_synthetic_module(1, 1 + number * 58),
            )
            for number in range(4)
        ],
    )
    if not _LARGE_INPUT_MIN_CHARS <= len(large.prompt) <= _LARGE_INPUT_MAX_CHARS:
        raise _CanaryError("synthetic_input_size_mismatch")
    return small, large


def _load_configuration(env: Mapping[str, str] | None = None) -> CanaryConfig:
    values = os.environ if env is None else env
    missing = tuple(
        label
        for label, variable in (
            ("baseUrl", _BASE_URL_VARIABLE),
            ("apiKey", _CREDENTIAL_VARIABLE),
            ("model", _MODEL_VARIABLE),
        )
        if not values.get(variable, "").strip()
    )
    if missing:
        raise _CanaryConfigurationError("missing_configuration", missing)

    credential = values.get(_CREDENTIAL_VARIABLE, "")
    if any(ord(char) < 33 or ord(char) > 126 for char in credential):
        raise _CanaryConfigurationError("invalid_configuration", ("apiKey",))

    model = values.get(_MODEL_VARIABLE, "").strip()
    if _SAFE_MODEL.fullmatch(model) is None:
        raise _CanaryConfigurationError("invalid_configuration", ("model",))

    effort = values.get(_EFFORT_VARIABLE, "").strip() or "high"
    if effort not in _REASONING_EFFORTS:
        raise _CanaryConfigurationError("invalid_configuration", ("reasoningEffort",))

    raw_limit = values.get(_OUTPUT_LIMIT_VARIABLE, "").strip()
    limit = None
    if raw_limit:
        if not raw_limit.isdecimal() or int(raw_limit) <= 0:
            raise _CanaryConfigurationError("invalid_configuration", ("maxOutputTokens",))
        limit = int(raw_limit)

    return CanaryConfig(
        base_url=values.get(_BASE_URL_VARIABLE, "").strip(),
        api_key=credential,
        model=model,
        reasoning_effort=effort,
        max_output_tokens=limit,
    )


class _ObservedTransport(httpx.AsyncBaseTransport):
    """Enforce the fixed request budget and observe only safe request facts."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport,
        *,
        expected: _ExpectedRequest,
        credential: str,
        max_requests: int = _MAX_REQUESTS_PER_CASE,
    ) -> None:
        self.inner = inner
        self.expected = expected
        self.credential = credential
        self.max_requests = max_requests
        self.request_count = 0
        self.contract_passed = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.request_count += 1
        if self.request_count > self.max_requests:
            raise _CanaryError("request_budget_exceeded")
        checks = self._request_checks(request)
        self.contract_passed = all(checks.values())
        if not self.contract_passed:
            raise _CanaryError(
                "request_contract_mismatch",
                tuple(name for name, passed in checks.items() if not passed),
            )
        return await self.inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self.inner.aclose()

    def _request_checks(self, request: httpx.Request) -> dict[str, bool]:
        try:
            payload = json.loads(request.content)
        except (AttributeError, TypeError, ValueError, RuntimeError, RecursionError):
            return {"jsonBody": False}
        if not isinstance(payload, dict):
            return {"jsonBody": False}
        expected_format = {
            "type": "json_schema",
            "name": "ai_review",
            "strict": True,
            "schema": _REVIEW_SCHEMA,
        }
        text = payload.get("text")
        text_format = text.get("format") if isinstance(text, dict) else None
        reasoning = payload.get("reasoning")
        if self.expected.reasoning_effort:
            reasoning_matches = reasoning == {"effort": self.expected.reasoning_effort}
        else:
            reasoning_matches = "reasoning" not in payload
        expected_limit = self.expected.max_output_tokens
        if expected_limit is None:
            limit_matches = "max_output_tokens" not in payload
        else:
            limit_matches = payload.get("max_output_tokens") == expected_limit
        authorization = request.headers.get("authorization", "")
        return {
            "method": request.method == "POST",
            "path": request.url.path.endswith("/responses"),
            "authorization": authorization == f"Bearer {self.credential}",
            "stream": payload.get("stream") is True,
            "store": payload.get("store") is False,
            "toolsAbsent": "tools" not in payload,
            "instructions": isinstance(payload.get("instructions"), str)
            and bool(payload["instructions"]),
            "input": payload.get("input") == self.expected.prompt,
            "model": payload.get("model") == self.expected.model,
            "reasoning": reasoning_matches,
            "maxOutputTokens": limit_matches,
            "textFormat": text_format == expected_format,
        }


_SAFE_METRIC_KEYS = (
    "status",
    "elapsed_seconds",
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "http_status",
    "http_content_type",
)


def _safe_token(value: object) -> str:
    if isinstance(value, str) and _SAFE_TOKEN.fullmatch(value):
        return value
    return "unknown"


def _safe_event_statistics(diagnostic: object) -> dict:
    if not isinstance(diagnostic, dict):
        return {"available": False, "eventCount": "unknown"}
    event_count = diagnostic.get("event_count")
    events = diagnostic.get("events")
    event_types: list[str] = []
    if isinstance(events, list):
        for value in events[:12]:
            kind = value.get("type") if isinstance(value, dict) else None
            event_types.append(
                kind if isinstance(kind, str) and _SAFE_EVENT_TYPE.fullmatch(kind) else "unknown"
            )
    return {
        "available": True,
        "origin": _safe_token(diagnostic.get("origin")),
        "reason": _safe_token(diagnostic.get("reason")),
        "eventCount": event_count if type(event_count) is int and event_count >= 0 else "unknown",
        "created": diagnostic.get("created") is True,
        "terminal": diagnostic.get("terminal") is True,
        "completed": diagnostic.get("completed") is True,
        "eventTypes": event_types,
    }


def _safe_metrics(metrics: dict) -> dict:
    snapshot: dict = {
        key: metrics[key] for key in _SAFE_METRIC_KEYS if metrics.get(key) is not None
    }
    snapshot["keepaliveEvents"] = int(metrics.get("relay_keepalive_events", 0) or 0)
    snapshot["recoveredMessageContent"] = int(
        metrics.get("relay_recovered_message_content", 0) or 0
    )
    snapshot["recoveredReasoningContent"] = int(
        metrics.get("relay_recovered_reasoning_content", 0) or 0
    )
    snapshot["eventStatistics"] = _safe_event_statistics(metrics.get("responses_diagnostic"))
    return snapshot


class _MetricsCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.snapshots: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        metrics = getattr(record, "model_metrics", None)
        if isinstance(metrics, dict):
            self.snapshots.append(_safe_metrics(metrics))


def _safe_failure(error: Exception) -> dict:
    if isinstance(error, _CanaryError):
        return {"errorCode": error.code, "fields": list(error.fields)}
    if isinstance(error, ReviewValidationError):
        return {
            "errorCode": error.error_code,
            "schemaIssues": list(error.schema_issues),
            "jsonDiagnostics": error.json_diagnostics,
        }
    if isinstance(error, ModelResponseError):
        return {"errorCode": error.error_code}
    if isinstance(error, httpx.HTTPStatusError):
        return {"errorCode": f"http_{error.response.status_code}"}
    if isinstance(error, httpx.TimeoutException):
        return {"errorCode": "transport_timeout"}
    if isinstance(error, httpx.HTTPError):
        return {"errorCode": "transport_error"}
    if isinstance(error, ValueError):
        return {"errorCode": "invalid_configuration"}
    name = type(error).__name__
    return {
        "errorCode": "unexpected_error",
        "errorType": name if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name) else "unknown",
    }


async def _run_case(
    config: CanaryConfig,
    case: _CanaryCase,
    *,
    inner_transport_factory: Callable[[], httpx.AsyncBaseTransport],
) -> dict:
    observed = _ObservedTransport(
        inner_transport_factory(),
        expected=_ExpectedRequest(
            model=config.model,
            prompt=case.prompt,
            reasoning_effort=config.reasoning_effort,
            max_output_tokens=config.max_output_tokens,
        ),
        credential=config.api_key,
    )
    capture = _MetricsCapture()
    logger = logging.getLogger("ai_reviewer.model")
    previous_level, previous_propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(capture)
    started = time.monotonic()
    result: dict = {
        "name": case.name,
        "inputChars": len(case.prompt),
        "request": "not-run",
        "protocol": "not-run",
        "structure": "not-run",
        "locations": "not-run",
        "requestCount": 0,
        "keepaliveEvents": "unknown",
        "recoveredMessageContent": "unknown",
        "recoveredReasoningContent": "unknown",
        "eventStatistics": {"available": False, "eventCount": "unknown"},
        "errorCode": None,
    }
    context_token = model_call_context.set({"stage": "initial"})
    try:
        async with httpx.AsyncClient(
            transport=observed, follow_redirects=False, trust_env=False
        ) as http_client:
            reviewer = OpenAIReviewer(
                base_url=config.base_url,
                api_key=config.api_key,
                model=config.model,
                http_client=http_client,
                api_mode="responses_sse",
                reasoning_effort=config.reasoning_effort,
                max_output_tokens=config.max_output_tokens,
                connect_timeout_seconds=10,
                write_timeout_seconds=60,
                idle_timeout_seconds=180,
                total_timeout_seconds=600,
            )
            raw_response = await reviewer.review(case.prompt)
        result["protocol"] = "passed"
        try:
            parsed = _parse_model_response(raw_response)
        except ReviewValidationError as error:
            result["structure"] = "failed"
            result["errorCode"] = error.error_code
            result["schemaIssues"] = list(error.schema_issues)
            result["jsonDiagnostics"] = error.json_diagnostics
        else:
            result["structure"] = "passed"
            if _invalid_locations(parsed, case.review_input):
                result["locations"] = "failed"
                result["errorCode"] = "invalid_location"
            else:
                result["locations"] = "passed"
    except _CanaryError as error:
        result["request"] = "failed"
        result["errorCode"] = error.code
        if error.fields:
            result["fields"] = list(error.fields)
    except ModelResponseError as error:
        result["protocol"] = "failed"
        result["errorCode"] = error.error_code
    except Exception as error:
        result["protocol"] = "failed" if observed.request_count else "not-run"
        result.update(_safe_failure(error))
    finally:
        model_call_context.reset(context_token)
        if result["request"] == "not-run":
            if observed.request_count == 0:
                result["request"] = "not-run"
            elif observed.contract_passed:
                result["request"] = "passed"
            else:
                result["request"] = "failed"
        result["requestCount"] = observed.request_count
        result["elapsedMs"] = round((time.monotonic() - started) * 1000)
        if capture.snapshots:
            snapshot = capture.snapshots[-1]
            result["keepaliveEvents"] = snapshot["keepaliveEvents"]
            result["recoveredMessageContent"] = snapshot["recoveredMessageContent"]
            result["recoveredReasoningContent"] = snapshot["recoveredReasoningContent"]
            result["eventStatistics"] = snapshot["eventStatistics"]
            result["metrics"] = {
                key: value for key, value in snapshot.items() if key not in {"eventStatistics"}
            }
        logger.removeHandler(capture)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
    return result


async def execute_canary(
    config: CanaryConfig,
    *,
    inner_transport_factory: Callable[[], httpx.AsyncBaseTransport] | None = None,
) -> dict:
    cases = _synthetic_cases()
    factory = inner_transport_factory or httpx.AsyncHTTPTransport
    results = [await _run_case(config, case, inner_transport_factory=factory) for case in cases]
    observed_requests = sum(result["requestCount"] for result in results)
    passed = observed_requests == _REQUEST_BUDGET and all(
        result["request"] == "passed"
        and result["protocol"] == "passed"
        and result["structure"] == "passed"
        and result["locations"] == "passed"
        for result in results
    )
    return {
        "schemaVersion": 1,
        "kind": "responses-sse-canary",
        "live": True,
        "status": "passed" if passed else "failed",
        "requestBudget": {
            "planned": _REQUEST_BUDGET,
            "observed": observed_requests,
            "maxPerCase": _MAX_REQUESTS_PER_CASE,
        },
        "configuration": {
            "baseUrlConfigured": True,
            "credentialConfigured": True,
            "model": config.model,
            "reasoningEffort": config.reasoning_effort,
            "maxOutputTokens": config.max_output_tokens
            if config.max_output_tokens is not None
            else "not-configured",
        },
        "cases": results,
        "limitations": [
            "Exercises the Reviewer Responses SSE transport and strict review structure; "
            "it does not publish to GitLab, run semantic verification, or judge review quality.",
            "No real merge request, repository source, or environment file is read.",
        ],
    }


def run_canary(
    config: CanaryConfig,
    *,
    inner_transport_factory: Callable[[], httpx.AsyncBaseTransport] | None = None,
) -> dict:
    return asyncio.run(execute_canary(config, inner_transport_factory=inner_transport_factory))


def _plan_summary() -> dict:
    cases = _synthetic_cases()
    return {
        "schemaVersion": 1,
        "kind": "responses-sse-canary",
        "live": False,
        "status": "not-run",
        "requestBudget": {
            "planned": _REQUEST_BUDGET,
            "observed": 0,
            "maxPerCase": _MAX_REQUESTS_PER_CASE,
        },
        "configuration": {
            "state": "not-inspected",
            "requiredEnvironmentVariables": [
                _BASE_URL_VARIABLE,
                _CREDENTIAL_VARIABLE,
                _MODEL_VARIABLE,
            ],
            "optionalEnvironmentVariables": [_EFFORT_VARIABLE, _OUTPUT_LIMIT_VARIABLE],
        },
        "cases": [
            {
                "name": case.name,
                "inputChars": len(case.prompt),
                "request": "not-run",
                "protocol": "not-run",
                "structure": "not-run",
                "locations": "not-run",
            }
            for case in cases
        ],
        "limitations": [
            "The default invocation never contacts a model endpoint; pass --live to execute.",
            "No real merge request, repository source, or environment file is read.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="issue the two bounded synthetic requests using explicit environment configuration",
    )
    arguments = parser.parse_args(argv)
    if not arguments.live:
        print(json.dumps(_plan_summary(), ensure_ascii=False, sort_keys=True))
        return 0
    try:
        config = _load_configuration()
    except _CanaryConfigurationError as error:
        print(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "kind": "responses-sse-canary",
                    "live": True,
                    "status": "failed",
                    "errorCode": error.code,
                    "fields": list(error.fields),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 2
    try:
        summary = run_canary(config)
    except Exception as error:
        print(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "kind": "responses-sse-canary",
                    "live": True,
                    "status": "failed",
                    **_safe_failure(error),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 1
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
