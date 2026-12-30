import base64
import binascii
import json
import os
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _validate_status_file_path(value: object, *, message: str) -> object:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or Path(stripped) == Path("."):
            raise ValueError(message)
    if isinstance(value, Path) and value == Path("."):
        raise ValueError(message)
    return value


class WebhookSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AI_REVIEW_", extra="forbid", hide_input_in_errors=True
    )

    database_path: Path = Path("/var/lib/gitlab-ai-reviewer/reviewer.db")
    webhook_signing_tokens: tuple[SecretStr, ...]
    allowed_projects: frozenset[int]
    allowed_target_branches: frozenset[str] = frozenset({"dev", "main"})
    timestamp_tolerance_seconds: int = Field(default=300, ge=30, le=900)
    max_body_bytes: int = Field(default=1_000_000, ge=1_024, le=10_000_000)
    host: str = "0.0.0.0"  # noqa: S104 - container ingress is restricted by deployment policy.
    port: int = Field(default=8080, ge=1, le=65_535)
    worker_consumption_status_path: Path | None = None
    worker_consumption_max_age_seconds: int = Field(default=180, ge=30, le=3_600)
    worker_queue_unavailable_grace_seconds: int = Field(default=60, ge=1, le=3_600)

    @field_validator("worker_consumption_status_path", mode="before")
    @classmethod
    def validate_worker_consumption_status_path(cls, value: object) -> object:
        return _validate_status_file_path(
            value, message="worker consumption status path must name a file"
        )

    @field_validator("webhook_signing_tokens")
    @classmethod
    def validate_signing_tokens(cls, tokens: tuple[SecretStr, ...]) -> tuple[SecretStr, ...]:
        if not tokens:
            raise ValueError("at least one webhook signing token is required")
        for secret in tokens:
            token = secret.get_secret_value()
            if not token.startswith("whsec_"):
                raise ValueError("webhook signing token must start with whsec_")
            try:
                key = base64.b64decode(token.removeprefix("whsec_"), validate=True)
            except (binascii.Error, ValueError) as error:
                raise ValueError("webhook signing token is not valid base64") from error
            if len(key) != 32:
                raise ValueError("webhook signing token must contain a 32-byte key")
        return tokens

    @field_validator("allowed_projects", "allowed_target_branches")
    @classmethod
    def validate_allowlist(cls, values: frozenset[object]) -> frozenset[object]:
        if not values:
            raise ValueError("allowlist must not be empty")
        return values


class ModelChannelSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    base_url: str
    api_key_env: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,127}$")
    model: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")
    api_mode: Literal["responses_sse", "claude_messages"]
    reasoning_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    max_output_tokens: int | None = Field(default=None, gt=0, strict=True)
    _api_key: SecretStr = PrivateAttr()

    @field_validator("base_url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        # 新渠道只接受 HTTPS，不继承旧单渠道的 HTTP 环境例外。
        return WorkerSettings.validate_https_url(value)

    @model_validator(mode="after")
    def validate_credentials(self) -> "ModelChannelSettings":
        if self.api_mode == "claude_messages" and self.max_output_tokens is None:
            raise ValueError("claude_messages requires an explicit positive output token limit")
        key = os.environ.get(self.api_key_env, "")
        if not key.strip() or any(ord(char) < 33 or ord(char) > 126 for char in key):
            raise ValueError("channel key environment variable is missing or invalid")
        self._api_key = SecretStr(key)
        return self

    def secret_key(self) -> SecretStr:
        return self._api_key


class WorkerSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AI_REVIEW_", extra="forbid", hide_input_in_errors=True
    )

    database_path: Path = Path("/var/lib/gitlab-ai-reviewer/reviewer.db")
    gitlab_base_url: str
    gitlab_project_token: SecretStr
    gitlab_reviewer_user_id: int = Field(gt=0)
    allowed_projects: frozenset[int]
    allowed_target_branches: frozenset[str] = frozenset({"dev", "main"})
    openai_allow_insecure_http: bool = False
    model_channels: Annotated[tuple[ModelChannelSettings, ...] | None, NoDecode] = None
    openai_base_url: str | None = None
    openai_api_key: SecretStr | None = None
    openai_model: str | None = Field(default=None, min_length=1)
    openai_api_mode: Literal["responses_sse", "claude_messages"] = "responses_sse"
    openai_reasoning_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    openai_max_output_tokens: int | None = Field(default=None, gt=0)
    openai_reasoning_max_chars: int = Field(default=200_000, ge=1, le=1_000_000)
    openai_connect_timeout_seconds: float = Field(default=10, gt=0, le=300)
    openai_write_timeout_seconds: float = Field(default=60, gt=0, le=600)
    openai_idle_timeout_seconds: float = Field(default=180, gt=0, le=1_800)
    openai_total_timeout_seconds: float = Field(default=600, gt=0, le=3_600)
    max_diff_pages: int = Field(default=20, ge=1, le=100)
    max_merge_request_pages: int = Field(default=20, ge=1, le=100)
    gitlab_max_response_bytes: int = Field(default=4_000_000, ge=65_536, le=50_000_000)
    gitlab_max_diff_bytes: int = Field(default=20_000_000, ge=1_000_000, le=200_000_000)
    max_files: int = Field(default=200, ge=1, le=1_000)
    exclude_execution_records: bool = True
    release_max_files: int = Field(default=300, ge=1, le=1_000)
    release_max_review_batches: int = Field(default=8, ge=1, le=100)
    max_chars_per_file: int = Field(default=20_000, ge=1_000, le=200_000)
    max_total_chars: int = Field(default=120_000, ge=1_000, le=1_000_000)
    max_context_chars: int = Field(default=300_000, ge=1_000, le=1_000_000)
    max_review_batches: int = Field(default=4, ge=1, le=100)
    max_review_model_calls: int = Field(default=24, ge=1, le=300)
    review_mode: Literal["hybrid", "agent"] = "hybrid"
    agent_execution_timeout_seconds: float = Field(default=1800, gt=0, le=1800)
    max_attempts: int = Field(default=3, ge=1, le=10)
    retry_delay_seconds: int = Field(default=30, ge=1, le=3_600)
    queue_lease_seconds: int = Field(default=300, ge=30, le=3_600)
    queue_poll_seconds: float = Field(default=2, ge=0.1, le=60)
    worker_concurrency: int = Field(default=1, ge=1, le=2)
    reconciliation_interval_seconds: int = Field(default=300, ge=30, le=86_400)
    http_timeout_seconds: float = Field(default=30, ge=1, le=300)
    worker_heartbeat_path: Path | None = None
    worker_heartbeat_max_age_seconds: int = Field(default=180, ge=30, le=3_600)
    worker_consumption_status_path: Path | None = None
    worker_consumption_max_age_seconds: int = Field(default=180, ge=30, le=3_600)
    worker_queue_unavailable_grace_seconds: int = Field(default=60, ge=1, le=3_600)

    @model_validator(mode="before")
    @classmethod
    def channel_configuration_replaces_legacy(cls, values: object) -> object:
        if isinstance(values, dict) and "model_channels" in values:
            values = dict(values)
            channels = values["model_channels"]
            if isinstance(channels, str):
                try:
                    channels = json.loads(channels)
                except (ValueError, RecursionError):
                    raise ValueError("model channels must be a nonempty JSON list") from None
            if not isinstance(channels, (tuple, list)) or not channels:
                raise ValueError("model channels must be a nonempty JSON list")
            values["model_channels"] = channels
            for name in (
                "openai_base_url",
                "openai_api_key",
                "openai_model",
                "openai_api_mode",
                "openai_reasoning_effort",
                "openai_max_output_tokens",
            ):
                values.pop(name, None)
        return values

    @field_validator("worker_concurrency", mode="before")
    @classmethod
    def validate_worker_concurrency(cls, value: object) -> object:
        if type(value) is int and value in (1, 2):
            return value
        if isinstance(value, str) and value.strip() in {"1", "2"}:
            return int(value.strip())
        raise ValueError("worker concurrency must be 1 or 2")

    @field_validator("openai_max_output_tokens", mode="before")
    @classmethod
    def reject_boolean_output_limit(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("output token limit must be a positive integer")
        return value

    @field_validator("openai_reasoning_max_chars", mode="before")
    @classmethod
    def reject_boolean_reasoning_limit(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("reasoning character budget must be a positive integer")
        return value

    @field_validator("max_context_chars", mode="before")
    @classmethod
    def reject_boolean_context_limit(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("source context character budget must be a positive integer")
        return value

    @model_validator(mode="after")
    def validate_native_output_limit(self) -> "WorkerSettings":
        if self.model_channels is not None:
            if not self.model_channels:
                raise ValueError("model channels must not be empty")
            if len({channel.id for channel in self.model_channels}) != len(self.model_channels):
                raise ValueError("model channel ids must be unique")
            if len({channel.api_key_env for channel in self.model_channels}) != len(
                self.model_channels
            ):
                raise ValueError("model channels require independent key environment variables")
            return self
        if self.openai_base_url is None or self.openai_api_key is None or self.openai_model is None:
            raise ValueError(
                "single model configuration is required when channels are not configured"
            )
        if self.openai_api_mode == "claude_messages" and self.openai_max_output_tokens is None:
            raise ValueError("claude_messages requires an explicit positive output token limit")
        return self

    @field_validator("gitlab_base_url")
    @classmethod
    def validate_https_url(cls, value: str) -> str:
        try:
            parsed = urlparse(value)
            hostname = parsed.hostname
            _port = parsed.port
        except ValueError as error:
            raise ValueError("external endpoint must use HTTPS") from error
        if (
            parsed.scheme != "https"
            or not hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("external endpoint must use HTTPS")
        return value.rstrip("/")

    @field_validator("openai_base_url")
    @classmethod
    def validate_openai_url(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        try:
            parsed = urlparse(value)
            hostname = parsed.hostname
            _port = parsed.port
        except ValueError as error:
            raise ValueError(
                "model endpoint must use HTTPS unless insecure HTTP is enabled"
            ) from error
        allow_insecure_http = info.data.get("openai_allow_insecure_http", False)
        if (
            not hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or (parsed.scheme != "https" and not (parsed.scheme == "http" and allow_insecure_http))
        ):
            raise ValueError("model endpoint must use HTTPS unless insecure HTTP is enabled")
        return value.rstrip("/")

    @field_validator("worker_heartbeat_path", "worker_consumption_status_path", mode="before")
    @classmethod
    def validate_worker_status_path(cls, value: object) -> object:
        return _validate_status_file_path(value, message="worker status path must name a file")

    @field_validator("allowed_projects", "allowed_target_branches")
    @classmethod
    def validate_allowlist(cls, values: frozenset[object]) -> frozenset[object]:
        if not values:
            raise ValueError("allowlist must not be empty")
        return values
