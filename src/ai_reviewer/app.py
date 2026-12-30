import json
from collections.abc import Callable
from dataclasses import dataclass
from time import time
from typing import Protocol

from fastapi import FastAPI, Header, HTTPException, Request, Response, status
from pydantic import ValidationError
from starlette.responses import JSONResponse

from ai_reviewer.events import MergeRequestPayload
from ai_reviewer.health import WorkerHealthPolicy, service_health
from ai_reviewer.queue import QueueHealthSnapshot, QueueUnavailableError
from ai_reviewer.signing import valid_signature


@dataclass(frozen=True, slots=True)
class WebhookPolicy:
    signing_tokens: tuple[str, ...]
    allowed_projects: frozenset[int]
    allowed_target_branches: frozenset[str]
    timestamp_tolerance_seconds: int = 300
    max_body_bytes: int = 1_000_000


class QueuePort(Protocol):
    def enqueue(self, delivery_id: str, payload: bytes) -> bool: ...

    def ready(self) -> bool: ...

    def health_snapshot(self, *, now: float | None = None) -> QueueHealthSnapshot: ...


def create_app(
    queue: QueuePort,
    policy: WebhookPolicy,
    *,
    worker_health_policy: WorkerHealthPolicy | None = None,
    now: Callable[[], float] = time,
) -> FastAPI:
    app = FastAPI(title="GitLab AI Reviewer", docs_url=None, redoc_url=None)

    @app.get("/healthz")
    async def healthz() -> Response:
        if worker_health_policy is not None:
            report = service_health(queue, worker_health_policy, now=now())
            if not report.healthy:
                return JSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    content=report.payload,
                )
            return JSONResponse(content=report.payload)
        if not queue.ready():
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE)
        return JSONResponse(content={"status": "ok"})

    @app.post("/webhooks/gitlab", status_code=status.HTTP_202_ACCEPTED)
    async def gitlab_webhook(
        request: Request,
        response: Response,
        x_gitlab_event: str = Header(default=""),
        webhook_id: str = Header(default=""),
        webhook_timestamp: str = Header(default=""),
        webhook_signature: str = Header(default=""),
        content_length: int | None = Header(default=None),
    ) -> dict[str, str]:
        if content_length is not None and content_length > policy.max_body_bytes:
            raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > policy.max_body_bytes:
                raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE)
            body.extend(chunk)
        raw_body = bytes(body)
        if not valid_signature(
            signing_tokens=policy.signing_tokens,
            message_id=webhook_id,
            timestamp=webhook_timestamp,
            body=raw_body,
            received_signatures=webhook_signature,
        ):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)
        try:
            timestamp = int(webhook_timestamp)
            # A timestamp too large to compare is out of the freshness window
            # by definition; it must be rejected, not raise OverflowError.
            skew = abs(now() - timestamp)
        except (ValueError, OverflowError) as error:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED) from error
        if skew > policy.timestamp_tolerance_seconds:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)
        if x_gitlab_event != "Merge Request Hook":
            return {"status": "ignored"}

        try:
            # Deeply nested JSON raises RecursionError, which is not a
            # ValueError, so it must be named explicitly to keep a malformed
            # body a 422 rather than an unhandled error.
            event = MergeRequestPayload.model_validate(json.loads(raw_body))
        except (json.JSONDecodeError, ValidationError, RecursionError) as error:
            # Starlette 1.6.0 in uv.lock defines this canonical name; its older
            # HTTP_422_UNPROCESSABLE_ENTITY alias is deprecated.
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT) from error
        if event.project.id not in policy.allowed_projects:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN)

        attributes = event.object_attributes
        if attributes.state != "opened" or attributes.draft:
            return {"status": "ignored"}
        if attributes.action not in {"open", "reopen", "update"}:
            return {"status": "ignored"}
        if attributes.target_branch not in policy.allowed_target_branches:
            return {"status": "ignored"}

        response.status_code = status.HTTP_202_ACCEPTED
        try:
            queued = queue.enqueue(webhook_id, raw_body)
        except QueueUnavailableError as error:
            # A transient SQLite lock should make GitLab retry the webhook,
            # rather than look like an application/schema failure (500).
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                headers={"Retry-After": "5"},
            ) from error
        return {"status": "queued" if queued else "duplicate"}

    return app
