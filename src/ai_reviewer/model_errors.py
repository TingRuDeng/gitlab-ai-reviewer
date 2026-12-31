"""仅从状态码和明确的错误字段提取可轮换故障，不保留响应正文。"""

import asyncio
import hashlib
import json
import math
import time
from contextvars import ContextVar
from dataclasses import dataclass, replace
from email.utils import parsedate_to_datetime
from typing import Any, cast

import httpx

model_http_metrics: ContextVar[dict | None] = ContextVar("model_http_metrics", default=None)


def record_model_http_response(response: httpx.Response) -> None:
    metrics = model_http_metrics.get()
    if metrics is None:
        return
    metrics["http_status"] = response.status_code
    media = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    metrics["http_content_type"] = {
        "text/event-stream": "sse",
        "application/json": "json",
    }.get(media, "other")
    # 任意第三方 header 都是不可信文本；仅保留摘要供渠道侧关联，不记录原值。
    request_id = response.headers.get("x-request-id")
    if request_id and len(request_id) <= 512:
        metrics["http_request_id_sha256"] = hashlib.sha256(request_id.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class ChannelFailure:
    code: str
    cooldown: float = 60


_TYPED_FAILURES = {
    "authentication_error": ChannelFailure("authentication", 300),
    "invalid_api_key": ChannelFailure("authentication", 300),
    "permission_error": ChannelFailure("permission", 300),
    "insufficient_quota": ChannelFailure("quota", 300),
    "billing_error": ChannelFailure("quota", 300),
    "model_not_found": ChannelFailure("model_unavailable"),
    "model_not_available": ChannelFailure("model_unavailable"),
    "rate_limit_error": ChannelFailure("rate_limit"),
    "rate_limit_exceeded": ChannelFailure("rate_limit"),
    "overloaded_error": ChannelFailure("overloaded"),
    "server_error": ChannelFailure("server_error"),
    "api_error": ChannelFailure("server_error"),
    "timeout_error": ChannelFailure("timeout"),
}
CHANNEL_FAILURE_CODES: frozenset[str] = frozenset(
    {"transport"} | {failure.code for failure in _TYPED_FAILURES.values()}
)
MAX_ERROR_BYTES = 262_144


def typed_failure(value: object) -> ChannelFailure | None:
    def read(name):
        return value.get(name) if isinstance(value, dict) else getattr(value, name, None)

    # code 通常比通用 type 更具体，例如 invalid_request_error + model_not_found。
    for name in ("code", "type"):
        field = read(name)
        if isinstance(field, str) and field in _TYPED_FAILURES:
            return _TYPED_FAILURES[field]
    return None


def retry_after_seconds(value: str | None) -> float:
    if value is None:
        return 0
    try:
        if value.strip().isascii() and value.strip().isdecimal():
            delay = float(value)
        else:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        return max(0, delay) if math.isfinite(delay) else 0
    except (ValueError, TypeError, OverflowError):
        return 0


def http_failure(response: httpx.Response, body: bytes = b"") -> ChannelFailure | None:
    failure = None
    if len(body) <= MAX_ERROR_BYTES:
        try:
            payload = json.loads(body)
            if isinstance(payload, dict):
                failure = typed_failure(payload.get("error"))
        except (ValueError, RecursionError):
            pass
    status = response.status_code
    if status in (401, 403):
        failure = ChannelFailure("authentication" if status == 401 else "permission", 300)
    elif failure is None and status == 429:
        failure = ChannelFailure("rate_limit")
    elif failure is None and status >= 500:
        failure = ChannelFailure("server_error")
    if failure is not None:
        return replace(
            failure,
            cooldown=max(
                failure.cooldown, retry_after_seconds(response.headers.get("retry-after"))
            ),
        )
    return None


async def check_model_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    # 流式错误正文也受限；超大/无法解析正文只按 HTTP 状态分类。
    error = httpx.HTTPStatusError(
        "model endpoint rejected request", request=response.request, response=response
    )
    cast(Any, error).channel_failure = http_failure(response)
    body = bytearray()
    try:
        async for chunk in response.aiter_bytes():
            body.extend(chunk[: MAX_ERROR_BYTES + 1 - len(body)])
            if len(body) > MAX_ERROR_BYTES:
                break
    except httpx.RequestError:
        # 已知状态不能因为诊断正文断流而退化为可轮换的通用网络错误。
        raise error from None
    except asyncio.CancelledError as cancelled:
        # 原样传播用户取消；仅当外层调用总时限将其转换为 TimeoutError 时，恢复状态。
        cast(Any, cancelled).model_http_status_error = error
        raise
    cast(Any, error).channel_failure = http_failure(response, bytes(body))
    raise error


def preserve_http_timeout(error: TimeoutError) -> None:
    status_error = getattr(error.__cause__, "model_http_status_error", None)
    if isinstance(status_error, httpx.HTTPStatusError):
        raise status_error from error
