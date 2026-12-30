"""渠道选择只管理进程内状态；模型调用和额度预留仍由 Coordinator 执行。"""

import asyncio
import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import get_args

import httpx

from ai_reviewer.config import ModelChannelSettings
from ai_reviewer.evidence import MAX_SEMANTIC_STAGE_TURNS, MAX_STAGE_TURNS
from ai_reviewer.model import ModelResponseError, ModelResponseErrorCode, OpenAIReviewer
from ai_reviewer.model_errors import ChannelFailure, http_failure

CHANNEL_POLICY = "channel-rotation-v3"
_COOLDOWN_MULTIPLIERS = (1, 5, 15)
_MAX_ESCALATED_COOLDOWN_SECONDS = 900.0
_STAGES = {
    "initial",
    "format_retry",
    "location_retry",
    "semantic",
}
_SAFE_ERRORS = set(get_args(ModelResponseErrorCode)) | {
    "authentication",
    "permission",
    "quota",
    "model_unavailable",
    "rate_limit",
    "overloaded",
    "server_error",
    "timeout",
    "transport",
    "remote_http",
    "cancelled",
    "model_call_failed",
    "invalid_model_schema",
    "invalid_semantic_model_schema",
    "invalid_location",
    "semantic_verification_failed",
    "agent_stage_budget",
    "agent_tool_budget",
    "agent_session_budget",
    "agent_duplicate_tool_id",
    "agent_invalid_terminal",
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
}


def channel_failure(error: Exception) -> ChannelFailure | None:
    tagged = getattr(error, "channel_failure", None)
    if isinstance(tagged, ChannelFailure):
        return tagged
    if isinstance(error, httpx.HTTPStatusError):
        try:
            body = error.response.content
        except httpx.ResponseNotRead:
            body = b""
        return http_failure(error.response, body)
    if isinstance(error, httpx.TransportError):
        return ChannelFailure("transport")
    if isinstance(error, ModelResponseError) and error.error_code in {
        "model_stream_idle_timeout",
        "model_stream_total_timeout",
    }:
        return ChannelFailure("timeout")
    return None


class ModelChannelsUnavailable(ModelResponseError):
    def __init__(self, retry_after: float) -> None:
        super().__init__("model_channels_unavailable", "all model channels are unavailable")
        self.retry_after = retry_after


@dataclass(frozen=True, slots=True)
class Channel:
    settings: ModelChannelSettings
    reviewer: OpenAIReviewer = field(repr=False)

    @property
    def fingerprint(self) -> str:
        content = json.dumps(self.settings.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(content.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class SelectedChannel:
    channel: Channel
    index: int
    epoch: int


class ModelChannels:
    def __init__(
        self, channels: tuple[Channel, ...], *, clock: Callable[[], float] = time.monotonic
    ):
        if not channels:
            raise ValueError("at least one model channel is required")
        self.channels = channels
        self._clock = clock
        self._epochs = [0] * len(channels)
        self._unavailable_until = [0.0] * len(channels)
        self._consecutive_failures = [0] * len(channels)
        self._lock = asyncio.Lock()

    @property
    def fingerprint(self) -> str:
        content = CHANNEL_POLICY + "|" + "|".join(c.fingerprint for c in self.channels)
        return hashlib.sha256(content.encode()).hexdigest()

    async def select(
        self, attempted: set[str], *, lease_guard: Callable[[], None] | None = None
    ) -> SelectedChannel:
        async with self._lock:
            if lease_guard is not None:
                lease_guard()
            now = self._clock()
            for index, channel in enumerate(self.channels):
                if channel.settings.id in attempted or self._unavailable_until[index] > now:
                    continue
                return SelectedChannel(channel, index, self._epochs[index])
            raise ModelChannelsUnavailable(max(0, min(self._unavailable_until) - now))

    async def is_bound_session_available(self, selected: SelectedChannel) -> bool:
        """A session must restart if its channel was cooled down by any request."""
        async with self._lock:
            return (
                selected.epoch == self._epochs[selected.index]
                and self._unavailable_until[selected.index] <= self._clock()
            )

    async def failed(
        self,
        selected: SelectedChannel,
        failure: ChannelFailure,
        *,
        lease_guard: Callable[[], None] | None = None,
    ) -> None:
        async with self._lock:
            if lease_guard is not None:
                lease_guard()
            # 旧请求的迟到结果不能重新隔离已经由新一代请求接管的渠道。
            if selected.epoch == self._epochs[selected.index]:
                self._epochs[selected.index] += 1
                self._consecutive_failures[selected.index] += 1
                failures = self._consecutive_failures[selected.index]
                factor = _COOLDOWN_MULTIPLIERS[min(failures - 1, len(_COOLDOWN_MULTIPLIERS) - 1)]
                escalated = min(_MAX_ESCALATED_COOLDOWN_SECONDS, failure.cooldown * factor)
                cooldown = max(failure.cooldown, escalated)
                self._unavailable_until[selected.index] = self._clock() + cooldown

    async def succeeded(
        self, selected: SelectedChannel, *, lease_guard: Callable[[], None] | None = None
    ) -> None:
        async with self._lock:
            if lease_guard is not None:
                lease_guard()
            if (
                selected.epoch == self._epochs[selected.index]
                and self._unavailable_until[selected.index] <= self._clock()
            ):
                self._consecutive_failures[selected.index] = 0

    def restore_calls(
        self,
        payload: dict | None,
        batch_index: int,
        *,
        max_calls: int | None = None,
    ) -> tuple[dict, ...] | None:
        if payload is None:
            return ()
        calls = payload.get("channel_calls")
        count = payload.get("model_calls")
        if (
            not isinstance(calls, list)
            or type(count) is not int
            or count < 0
            or len(calls) != count
            or (max_calls is not None and count > max_calls)
        ):
            return None
        expected = {channel.settings.id: channel for channel in self.channels}
        result = []
        for call in calls:
            if not isinstance(call, dict) or set(call) != {
                "channel",
                "model",
                "fingerprint",
                "stage",
                "batch",
                "error_code",
            }:
                return None
            if not isinstance(call["channel"], str) or call["channel"] not in expected:
                return None
            channel = expected[call["channel"]]
            if (
                call["model"] != channel.settings.model
                or call["fingerprint"] != channel.fingerprint
                or type(call["batch"]) is not int
                or call["batch"] != batch_index
                or not isinstance(call["stage"], str)
                or call["stage"] not in _STAGES
                or (
                    call["error_code"] is not None
                    and (
                        not isinstance(call["error_code"], str)
                        or call["error_code"] not in _SAFE_ERRORS
                    )
                )
            ):
                return None
            result.append(dict(call))
        return tuple(result)


def restore_single_channel_calls(
    payload: dict | None,
    batch_index: int,
    model_name: str,
    *,
    review_mode: str = "agent",
    max_calls: int = MAX_STAGE_TURNS + MAX_SEMANTIC_STAGE_TURNS,
) -> tuple[dict, ...] | None:
    """Validate Agent or Hybrid request attribution when single-channel mode is active."""
    if payload is None:
        return ()
    calls = payload.get("channel_calls")
    count = payload.get("model_calls")
    # 末轮无工具格式重试会以同一 stage 多记 1 次调用；只有该批 checkpoint
    # 的 agent_calls 明确记录对应 format_retry 时才放宽上限，阶段集合不变。
    agent_calls = payload.get("agent_calls")
    agent_calls = agent_calls if isinstance(agent_calls, dict) else {}
    retry_extra = {
        stage: 1
        if type(agent_calls.get(stage + "_format_retry")) is int
        and agent_calls.get(stage + "_format_retry") == 1
        else 0
        for stage in ("initial", "semantic")
    }
    total_limit = (
        max_calls
        if review_mode == "hybrid"
        else MAX_STAGE_TURNS
        + MAX_SEMANTIC_STAGE_TURNS
        + retry_extra["initial"]
        + retry_extra["semantic"]
    )
    if (
        not isinstance(calls, list)
        or type(count) is not int
        or not 0 <= count <= total_limit
        or len(calls) != count
    ):
        return None
    if review_mode == "hybrid":
        stage_limits = {
            "initial": max_calls,
            "format_retry": max_calls,
            "location_retry": max_calls,
            "semantic": MAX_SEMANTIC_STAGE_TURNS + retry_extra["semantic"],
        }
    else:
        stage_limits = {
            "initial": MAX_STAGE_TURNS + retry_extra["initial"],
            "semantic": MAX_SEMANTIC_STAGE_TURNS + retry_extra["semantic"],
        }
    result = []
    stage_counts = dict.fromkeys(stage_limits, 0)
    for call in calls:
        if not isinstance(call, dict) or set(call) != {
            "channel",
            "model",
            "fingerprint",
            "stage",
            "batch",
            "error_code",
        }:
            return None
        if (
            call["channel"] != "default"
            or call["model"] != model_name
            or call["fingerprint"] != "single-channel"
            or call["stage"] not in stage_counts
            or type(call["batch"]) is not int
            or call["batch"] != batch_index
            or (
                call["error_code"] is not None
                and (
                    not isinstance(call["error_code"], str)
                    or call["error_code"] not in _SAFE_ERRORS
                )
            )
        ):
            return None
        stage_counts[call["stage"]] += 1
        if stage_counts[call["stage"]] > stage_limits[call["stage"]]:
            return None
        result.append(dict(call))
    if review_mode == "hybrid" and (
        stage_counts["format_retry"] > stage_counts["initial"]
        or stage_counts["location_retry"] > stage_counts["initial"]
    ):
        return None
    return tuple(result)
