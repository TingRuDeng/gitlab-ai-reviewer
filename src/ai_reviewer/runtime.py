from typing import cast

import httpx
from fastapi import FastAPI
from pydantic import SecretStr

from ai_reviewer.app import WebhookPolicy, create_app
from ai_reviewer.channels import Channel, ModelChannels
from ai_reviewer.config import WebhookSettings, WorkerSettings
from ai_reviewer.diffing import DiffLimits
from ai_reviewer.gitlab import GitLabClient
from ai_reviewer.health import WorkerHealthPolicy
from ai_reviewer.model import OpenAIReviewer
from ai_reviewer.notices import QueuedReviewNotifier
from ai_reviewer.queue import SQLiteQueue
from ai_reviewer.reconcile import OpenMergeRequestReconciler
from ai_reviewer.review import _CHECKPOINT_CONTEXT_VERSION, ReviewCoordinator
from ai_reviewer.worker import ReviewWorker


def build_webhook_app(settings: WebhookSettings) -> FastAPI:
    queue = SQLiteQueue(settings.database_path)
    policy = WebhookPolicy(
        signing_tokens=tuple(token.get_secret_value() for token in settings.webhook_signing_tokens),
        allowed_projects=settings.allowed_projects,
        allowed_target_branches=settings.allowed_target_branches,
        timestamp_tolerance_seconds=settings.timestamp_tolerance_seconds,
        max_body_bytes=settings.max_body_bytes,
    )
    worker_health_policy = None
    if settings.worker_consumption_status_path is not None:
        worker_health_policy = WorkerHealthPolicy(
            consumption_status_path=settings.worker_consumption_status_path,
            consumption_max_age_seconds=settings.worker_consumption_max_age_seconds,
            queue_unavailable_grace_seconds=settings.worker_queue_unavailable_grace_seconds,
        )
    return create_app(queue, policy, worker_health_policy=worker_health_policy)


def build_worker(settings: WorkerSettings, http_client: httpx.AsyncClient) -> ReviewWorker:
    queue = SQLiteQueue(settings.database_path, lease_seconds=settings.queue_lease_seconds)
    gitlab = GitLabClient(
        base_url=settings.gitlab_base_url,
        token=settings.gitlab_project_token.get_secret_value(),
        reviewer_user_id=settings.gitlab_reviewer_user_id,
        http_client=http_client,
        max_diff_pages=settings.max_diff_pages,
        max_merge_request_pages=settings.max_merge_request_pages,
        max_response_bytes=settings.gitlab_max_response_bytes,
        max_diff_bytes=settings.gitlab_max_diff_bytes,
        allowed_target_branches=settings.allowed_target_branches,
    )
    channel_pool = None
    if settings.model_channels is not None:
        channel_pool = ModelChannels(
            tuple(
                Channel(
                    channel,
                    OpenAIReviewer(
                        base_url=channel.base_url,
                        api_key=channel.secret_key().get_secret_value(),
                        model=channel.model,
                        api_mode=channel.api_mode,
                        reasoning_effort=channel.reasoning_effort,
                        max_output_tokens=channel.max_output_tokens,
                        max_reasoning_chars=settings.openai_reasoning_max_chars,
                        http_client=http_client,
                        connect_timeout_seconds=settings.openai_connect_timeout_seconds,
                        write_timeout_seconds=settings.openai_write_timeout_seconds,
                        idle_timeout_seconds=settings.openai_idle_timeout_seconds,
                        total_timeout_seconds=settings.openai_total_timeout_seconds,
                    ),
                )
                for channel in settings.model_channels
            )
        )
        model = channel_pool.channels[0].reviewer
        checkpoint_context = (
            f"{channel_pool.fingerprint}|reasoning-budget-v1:{settings.openai_reasoning_max_chars}"
        )
    else:
        model = _single_model(settings, http_client)
        checkpoint_context = "|".join(
            (
                _CHECKPOINT_CONTEXT_VERSION,
                cast(str, settings.openai_base_url),
                cast(str, settings.openai_model),
                settings.openai_api_mode,
                settings.openai_reasoning_effort or "default",
                str(settings.openai_max_output_tokens),
                "format-recovery-v2",
                f"reasoning-budget-v1:{settings.openai_reasoning_max_chars}",
            )
        )
    coordinator = ReviewCoordinator(
        gitlab,
        model,
        DiffLimits(
            max_files=settings.max_files,
            max_chars_per_file=settings.max_chars_per_file,
            max_total_chars=settings.max_total_chars,
            max_review_batches=settings.max_review_batches,
            max_review_model_calls=settings.max_review_model_calls,
            exclude_execution_records=settings.exclude_execution_records,
        ),
        allowed_projects=settings.allowed_projects,
        allowed_target_branches=settings.allowed_target_branches,
        checkpoint_store=queue,
        review_mode=settings.review_mode,
        agent_execution_timeout_seconds=settings.agent_execution_timeout_seconds,
        checkpoint_context=checkpoint_context,
        channels=channel_pool,
        max_context_chars=settings.max_context_chars,
        release_limits=DiffLimits(
            max_files=settings.release_max_files,
            max_chars_per_file=settings.max_chars_per_file,
            max_total_chars=settings.max_total_chars,
            max_review_batches=settings.release_max_review_batches,
            max_review_model_calls=settings.max_review_model_calls,
            exclude_execution_records=settings.exclude_execution_records,
        ),
    )
    reconciler = OpenMergeRequestReconciler(
        queue,
        gitlab,
        allowed_projects=settings.allowed_projects,
        allowed_target_branches=settings.allowed_target_branches,
    )
    heartbeat_seconds = max(
        5,
        min(
            60,
            settings.queue_lease_seconds / 3,
            settings.worker_heartbeat_max_age_seconds / 3,
            settings.worker_consumption_max_age_seconds / 3,
        ),
    )
    return ReviewWorker(
        queue,
        coordinator,
        allowed_projects=settings.allowed_projects,
        allowed_target_branches=settings.allowed_target_branches,
        max_attempts=settings.max_attempts,
        retry_delay_seconds=settings.retry_delay_seconds,
        max_review_model_calls=settings.max_review_model_calls,
        heartbeat_seconds=heartbeat_seconds,
        heartbeat_path=settings.worker_heartbeat_path
        or settings.database_path.with_name("worker.heartbeat"),
        consumption_status_path=settings.worker_consumption_status_path,
        reconciler=reconciler,
        reconciliation_interval_seconds=settings.reconciliation_interval_seconds,
        queued_notifier=QueuedReviewNotifier(
            queue,
            gitlab,
            allowed_projects=settings.allowed_projects,
            allowed_target_branches=settings.allowed_target_branches,
        ),
    )


def _single_model(settings: WorkerSettings, http_client: httpx.AsyncClient) -> OpenAIReviewer:
    return OpenAIReviewer(
        base_url=cast(str, settings.openai_base_url),
        api_key=cast(SecretStr, settings.openai_api_key).get_secret_value(),
        model=cast(str, settings.openai_model),
        http_client=http_client,
        allow_insecure_http=settings.openai_allow_insecure_http,
        api_mode=settings.openai_api_mode,
        reasoning_effort=settings.openai_reasoning_effort,
        max_output_tokens=settings.openai_max_output_tokens,
        max_reasoning_chars=settings.openai_reasoning_max_chars,
        connect_timeout_seconds=settings.openai_connect_timeout_seconds,
        write_timeout_seconds=settings.openai_write_timeout_seconds,
        idle_timeout_seconds=settings.openai_idle_timeout_seconds,
        total_timeout_seconds=settings.openai_total_timeout_seconds,
    )
