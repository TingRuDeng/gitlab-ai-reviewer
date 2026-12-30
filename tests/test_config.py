import base64

import pytest
from pydantic import ValidationError

from ai_reviewer.config import WebhookSettings, WorkerSettings

SIGNING_TOKEN = "whsec_" + base64.b64encode(b"k" * 32).decode()


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_model_reasoning_environment(monkeypatch, effort):
    monkeypatch.setenv("AI_REVIEW_OPENAI_REASONING_EFFORT", effort)
    monkeypatch.setenv("AI_REVIEW_OPENAI_MAX_OUTPUT_TOKENS", "16000")
    settings = WorkerSettings(
        gitlab_base_url="https://git.test",
        gitlab_project_token="test",
        gitlab_reviewer_user_id=1,
        allowed_projects={1},
        openai_base_url="https://relay.test",
        openai_api_key="test",
        openai_model="test-gpt-model",
    )
    assert settings.openai_reasoning_effort == effort
    assert settings.openai_max_output_tokens == 16000


@pytest.mark.parametrize(
    "key,value",
    [
        ("AI_REVIEW_OPENAI_REASONING_EFFORT", "none"),
        ("AI_REVIEW_OPENAI_REASONING_EFFORT", "unknown"),
        ("AI_REVIEW_OPENAI_MAX_OUTPUT_TOKENS", "0"),
        ("AI_REVIEW_OPENAI_MAX_OUTPUT_TOKENS", "-1"),
        ("AI_REVIEW_OPENAI_MAX_OUTPUT_TOKENS", "1.5"),
    ],
)
def test_invalid_reasoning_environment_rejected(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError):
        WorkerSettings(
            gitlab_base_url="https://git.test",
            gitlab_project_token="test",
            gitlab_reviewer_user_id=1,
            allowed_projects={1},
            openai_base_url="https://relay.test",
            openai_api_key="test",
            openai_model="test-gpt-model",
        )


def test_responses_reasoning_character_budget_defaults_and_override(monkeypatch):
    def build() -> WorkerSettings:
        return WorkerSettings(
            gitlab_base_url="https://git.test",
            gitlab_project_token="test",
            gitlab_reviewer_user_id=1,
            allowed_projects={1},
            openai_base_url="https://relay.test",
            openai_api_key="test",
            openai_model="test-gpt-model",
        )

    assert build().openai_reasoning_max_chars == 200_000
    monkeypatch.setenv("AI_REVIEW_OPENAI_REASONING_MAX_CHARS", "350000")
    assert build().openai_reasoning_max_chars == 350_000


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "1000001", "1.5", "true", ""],
)
def test_invalid_reasoning_character_budget_rejected(monkeypatch, value):
    monkeypatch.setenv("AI_REVIEW_OPENAI_REASONING_MAX_CHARS", value)
    with pytest.raises(ValidationError):
        WorkerSettings(
            gitlab_base_url="https://git.test",
            gitlab_project_token="test",
            gitlab_reviewer_user_id=1,
            allowed_projects={1},
            openai_base_url="https://relay.test",
            openai_api_key="test",
            openai_model="test-gpt-model",
        )


def test_boolean_reasoning_character_budget_rejected():
    with pytest.raises(ValidationError):
        WorkerSettings(
            gitlab_base_url="https://git.test",
            gitlab_project_token="test",
            gitlab_reviewer_user_id=1,
            allowed_projects={1},
            openai_base_url="https://relay.test",
            openai_api_key="test",
            openai_model="test-gpt-model",
            openai_reasoning_max_chars=True,
        )


def test_source_context_character_budget_defaults_and_override(monkeypatch):
    def build() -> WorkerSettings:
        return WorkerSettings(
            gitlab_base_url="https://git.test",
            gitlab_project_token="test",
            gitlab_reviewer_user_id=1,
            allowed_projects={1},
            openai_base_url="https://relay.test",
            openai_api_key="test",
            openai_model="test-gpt-model",
        )

    assert build().max_context_chars == 300_000
    monkeypatch.setenv("AI_REVIEW_MAX_CONTEXT_CHARS", "450000")
    assert build().max_context_chars == 450_000


@pytest.mark.parametrize(
    "value",
    ["0", "999", "1000001", "1.5", "true", ""],
)
def test_invalid_source_context_character_budget_rejected(monkeypatch, value):
    monkeypatch.setenv("AI_REVIEW_MAX_CONTEXT_CHARS", value)
    with pytest.raises(ValidationError):
        WorkerSettings(
            gitlab_base_url="https://git.test",
            gitlab_project_token="test",
            gitlab_reviewer_user_id=1,
            allowed_projects={1},
            openai_base_url="https://relay.test",
            openai_api_key="test",
            openai_model="test-gpt-model",
        )


@pytest.mark.parametrize("value", [True, False])
def test_boolean_source_context_character_budget_rejected(value):
    with pytest.raises(ValidationError):
        WorkerSettings(
            gitlab_base_url="https://git.test",
            gitlab_project_token="test",
            gitlab_reviewer_user_id=1,
            allowed_projects={1},
            openai_base_url="https://relay.test",
            openai_api_key="test",
            openai_model="test-gpt-model",
            max_context_chars=value,
        )


def test_webhook_settings_require_a_valid_32_byte_signing_token(tmp_path) -> None:
    with pytest.raises(ValidationError):
        WebhookSettings(
            database_path=tmp_path / "reviewer.db",
            webhook_signing_tokens=["plain-secret"],
            allowed_projects={7},
        )


def test_webhook_validation_error_does_not_echo_signing_token(tmp_path) -> None:
    marker = "whsec_SECRET_MARKER_123"
    with pytest.raises(ValidationError) as captured:
        WebhookSettings(
            database_path=tmp_path / "reviewer.db",
            webhook_signing_tokens=[marker],
            allowed_projects={7},
        )
    assert marker not in str(captured.value)


def test_worker_settings_reject_non_https_external_endpoints(tmp_path) -> None:
    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="http://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url="https://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
        )


@pytest.mark.parametrize(
    "gitlab_url",
    [
        "https://user:password@git.example.test",
        "https://git.example.test?token=secret",
        "https://git.example.test/#fragment",
    ],
)
def test_worker_settings_reject_gitlab_urls_with_embedded_credentials_or_query(
    tmp_path, gitlab_url
) -> None:
    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url=gitlab_url,
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url="https://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
        )


@pytest.mark.parametrize(
    "gitlab_url",
    [
        "https://git.example.test:invalid",
        "https://git.example.test:65536",
    ],
)
def test_worker_settings_reject_gitlab_urls_with_invalid_ports(tmp_path, gitlab_url) -> None:
    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url=gitlab_url,
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url="https://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
        )


@pytest.mark.parametrize(
    "openai_url",
    [
        "https://user:password@relay.example.test/v1",
        "https://relay.example.test/v1?token=secret",
        "https://relay.example.test/v1#fragment",
    ],
)
def test_worker_settings_reject_model_urls_with_embedded_credentials_or_query(
    tmp_path, openai_url
) -> None:
    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="https://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url=openai_url,
            openai_api_key="model-key",
            openai_model="review-model",
        )


@pytest.mark.parametrize(
    "openai_url",
    [
        "https://relay.example.test:invalid/v1",
        "https://relay.example.test:65536/v1",
    ],
)
def test_worker_settings_reject_model_urls_with_invalid_ports(tmp_path, openai_url) -> None:
    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="https://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url=openai_url,
            openai_api_key="model-key",
            openai_model="review-model",
        )


def test_worker_settings_reject_http_model_endpoint_by_default(tmp_path) -> None:
    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="https://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url="http://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
        )


def test_worker_settings_allow_http_model_endpoint_when_explicitly_enabled(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("AI_REVIEW_OPENAI_ALLOW_INSECURE_HTTP", "true")

    worker = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        allowed_target_branches={"dev", "main"},
        openai_base_url="http://relay.example.test/v1/",
        openai_api_key="model-key",
        openai_model="review-model",
    )

    assert worker.openai_base_url == "http://relay.example.test/v1"
    assert worker.openai_allow_insecure_http is True


def test_model_http_opt_in_does_not_allow_http_gitlab_endpoint(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AI_REVIEW_OPENAI_ALLOW_INSECURE_HTTP", "true")

    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="http://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url="http://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
        )


def test_secret_values_are_masked_in_settings_repr(tmp_path) -> None:
    webhook = WebhookSettings(
        database_path=tmp_path / "reviewer.db",
        webhook_signing_tokens=[SIGNING_TOKEN],
        allowed_projects={7},
    )
    worker = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        allowed_target_branches={"dev", "main"},
        openai_base_url="https://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
    )

    representation = repr(webhook) + repr(worker)
    assert SIGNING_TOKEN not in representation
    assert "gitlab-token" not in representation
    assert "model-key" not in representation


def test_worker_model_transport_defaults_are_explicit_and_bounded(tmp_path) -> None:
    worker = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        allowed_target_branches={"dev", "main"},
        openai_base_url="https://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
    )

    assert worker.openai_api_mode == "responses_sse"
    assert worker.openai_connect_timeout_seconds == 10
    assert worker.openai_write_timeout_seconds == 60
    assert worker.openai_idle_timeout_seconds == 180
    assert worker.openai_total_timeout_seconds == 600


def test_execution_record_filter_environment_override(monkeypatch):
    monkeypatch.setenv("AI_REVIEW_EXCLUDE_EXECUTION_RECORDS", "false")
    settings = WorkerSettings(
        gitlab_base_url="https://git.test",
        gitlab_project_token="test",
        gitlab_reviewer_user_id=1,
        allowed_projects={1},
        openai_base_url="https://relay.test",
        openai_api_key="test",
        openai_model="test-gpt-model",
    )
    assert settings.exclude_execution_records is False


def test_worker_review_batch_limits_are_explicit_and_bounded(tmp_path) -> None:
    worker = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        allowed_target_branches={"dev", "main"},
        openai_base_url="https://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
    )

    assert worker.max_review_batches == 4
    assert worker.max_files == 200
    assert worker.exclude_execution_records is True
    assert worker.max_review_model_calls == 24

    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="https://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            openai_base_url="https://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
            max_review_batches=0,
        )

    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="https://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            openai_base_url="https://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
            max_review_model_calls=0,
        )


def test_worker_review_mode_and_call_budget_prefer_explicit_values(tmp_path) -> None:
    defaults = WorkerSettings(
        database_path=tmp_path / "defaults.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        openai_base_url="https://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
    )
    assert defaults.review_mode == "hybrid"
    assert defaults.max_review_model_calls == 24

    hybrid = WorkerSettings(
        database_path=tmp_path / "hybrid.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        openai_base_url="https://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
        openai_api_mode="responses_sse",
        review_mode="hybrid",
        max_review_model_calls=7,
    )
    assert hybrid.review_mode == "hybrid"
    assert hybrid.max_review_model_calls == 7


def test_worker_merge_request_page_cap_is_explicit(tmp_path) -> None:
    worker = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        allowed_target_branches={"dev", "main"},
        openai_base_url="https://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
    )

    assert worker.max_merge_request_pages == 20


def test_worker_gitlab_response_limit_is_explicit_and_bounded(tmp_path) -> None:
    worker = WorkerSettings(
        database_path=tmp_path / "reviewer.db",
        gitlab_base_url="https://git.example.test",
        gitlab_project_token="gitlab-token",
        gitlab_reviewer_user_id=42,
        allowed_projects={7},
        allowed_target_branches={"dev", "main"},
        openai_base_url="https://relay.example.test/v1",
        openai_api_key="model-key",
        openai_model="review-model",
    )

    assert worker.gitlab_max_response_bytes == 4_000_000
    assert worker.gitlab_max_diff_bytes == 20_000_000

    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="https://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url="https://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
            gitlab_max_response_bytes=65_535,
        )

    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="https://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url="https://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
            gitlab_max_diff_bytes=999_999,
        )


@pytest.mark.parametrize("heartbeat_path", ["", ".", "   "])
def test_worker_rejects_an_empty_heartbeat_path(tmp_path, heartbeat_path) -> None:
    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="https://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url="https://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
            worker_heartbeat_path=heartbeat_path,
        )


@pytest.mark.parametrize("status_path", ["", ".", "   "])
def test_worker_rejects_an_empty_consumption_status_path(tmp_path, status_path) -> None:
    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="https://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url="https://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
            worker_consumption_status_path=status_path,
        )


@pytest.mark.parametrize("status_path", ["", ".", "   "])
def test_webhook_rejects_an_empty_consumption_status_path(tmp_path, status_path) -> None:
    with pytest.raises(ValidationError):
        WebhookSettings(
            database_path=tmp_path / "reviewer.db",
            webhook_signing_tokens=[SIGNING_TOKEN],
            allowed_projects={7},
            worker_consumption_status_path=status_path,
        )


def test_worker_rejects_an_unknown_model_api_mode(tmp_path) -> None:
    with pytest.raises(ValidationError):
        WorkerSettings(
            database_path=tmp_path / "reviewer.db",
            gitlab_base_url="https://git.example.test",
            gitlab_project_token="gitlab-token",
            gitlab_reviewer_user_id=42,
            allowed_projects={7},
            allowed_target_branches={"dev", "main"},
            openai_base_url="https://relay.example.test/v1",
            openai_api_key="model-key",
            openai_model="review-model",
            openai_api_mode="automatic_fallback",
        )


def test_worker_defaults_and_rejects_retired_review_protocol_modes(tmp_path):
    from ai_reviewer.config import ModelChannelSettings

    base = {
        "database_path": tmp_path / "reviewer.db",
        "gitlab_base_url": "https://git.example.test",
        "gitlab_project_token": "gitlab-token",
        "gitlab_reviewer_user_id": 42,
        "allowed_projects": {7},
        "openai_base_url": "https://relay.example.test/v1",
        "openai_api_key": "model-key",
        "openai_model": "review-model",
    }
    defaults = WorkerSettings(**base)
    assert defaults.review_mode == "hybrid"
    assert defaults.openai_api_mode == "responses_sse"

    with pytest.raises(ValidationError):
        WorkerSettings(**base, review_mode="diff")
    with pytest.raises(ValidationError):
        WorkerSettings(**base, openai_api_mode="chat_completions")
    with pytest.raises(ValidationError):
        ModelChannelSettings(
            id="legacy",
            base_url="https://relay.example.test/v1",
            api_key_env="MODEL_KEY",
            model="review-model",
            api_mode="chat_completions",
        )
