import base64
import hashlib
import hmac
import json
from dataclasses import dataclass, field

import httpx
import pytest

from ai_reviewer.app import WebhookPolicy, create_app
from ai_reviewer.queue import QueueUnavailableError

NOW = 1_700_000_000
SIGNING_KEY = b"k" * 32
SIGNING_TOKEN = "whsec_" + base64.b64encode(SIGNING_KEY).decode()


class ChunkedBody(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.sent_chunks = 0

    async def __aiter__(self):
        for chunk in self.chunks:
            self.sent_chunks += 1
            yield chunk


@dataclass
class FakeQueue:
    deliveries: dict[str, bytes] = field(default_factory=dict)
    enqueue_error: Exception | None = None

    def ready(self) -> bool:
        return True

    def enqueue(self, delivery_id: str, payload: bytes) -> bool:
        if self.enqueue_error is not None:
            raise self.enqueue_error
        if delivery_id in self.deliveries:
            return False
        self.deliveries[delivery_id] = payload
        return True


def merge_request_payload(
    *,
    action: str = "open",
    project_id: int = 7,
    target_branch: str = "dev",
    head_sha: str = "a" * 40,
    oldrev: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "object_kind": "merge_request",
        "project": {"id": project_id},
        "object_attributes": {
            "iid": 3,
            "action": action,
            "state": "opened",
            "draft": False,
            "target_branch": target_branch,
            "last_commit": {"id": head_sha},
        },
    }
    if oldrev is not None:
        payload["object_attributes"]["oldrev"] = oldrev
    return payload


def build_app(queue: FakeQueue):
    return create_app(
        queue,
        WebhookPolicy(
            signing_tokens=(SIGNING_TOKEN,),
            allowed_projects=frozenset({7}),
            allowed_target_branches=frozenset({"dev", "main"}),
            timestamp_tolerance_seconds=300,
            max_body_bytes=100_000,
        ),
        now=lambda: NOW,
    )


async def signed_request(
    queue: FakeQueue,
    payload: dict[str, object],
    *,
    delivery_id: str = "delivery-1",
    event: str = "Merge Request Hook",
    timestamp: int = NOW,
    signing_key: bytes = SIGNING_KEY,
) -> httpx.Response:
    body = json.dumps(payload, separators=(",", ":")).encode()
    message = f"{delivery_id}.{timestamp}.".encode() + body
    signature = (
        "v1," + base64.b64encode(hmac.new(signing_key, message, hashlib.sha256).digest()).decode()
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_app(queue)),
        base_url="http://reviewer.test",
    ) as client:
        return await client.post(
            "/webhooks/gitlab",
            headers={
                "Content-Type": "application/json",
                "X-Gitlab-Event": event,
                "webhook-id": delivery_id,
                "webhook-timestamp": str(timestamp),
                "webhook-signature": signature,
            },
            content=body,
        )


@pytest.mark.asyncio
async def test_health_endpoint_does_not_require_a_signature() -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_app(FakeQueue())),
        base_url="http://reviewer.test",
    ) as client:
        response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_wrong_signature_is_rejected() -> None:
    queue = FakeQueue()

    response = await signed_request(queue, merge_request_payload(), signing_key=b"x" * 32)

    assert response.status_code == 401
    assert queue.deliveries == {}


@pytest.mark.asyncio
async def test_expired_timestamp_is_rejected_as_replay() -> None:
    queue = FakeQueue()

    response = await signed_request(queue, merge_request_payload(), timestamp=NOW - 301)

    assert response.status_code == 401
    assert queue.deliveries == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "signature",
    [b"v1,\xff", "\u9886\u57df".encode(), b"v1," + b"\x80" * 44],
)
async def test_non_ascii_signature_is_rejected_without_an_unhandled_error(signature) -> None:
    queue = FakeQueue()
    body = json.dumps(merge_request_payload(), separators=(",", ":")).encode()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_app(queue)),
        base_url="http://reviewer.test",
    ) as client:
        response = await client.post(
            "/webhooks/gitlab",
            headers=[
                (b"content-type", b"application/json"),
                (b"x-gitlab-event", b"Merge Request Hook"),
                (b"webhook-id", b"delivery-1"),
                (b"webhook-timestamp", str(NOW).encode()),
                (b"webhook-signature", signature),
            ],
            content=body,
        )

    assert response.status_code == 401
    assert queue.deliveries == {}


@pytest.mark.asyncio
async def test_out_of_range_timestamp_is_rejected_without_an_unhandled_error() -> None:
    queue = FakeQueue()
    body = json.dumps(merge_request_payload(), separators=(",", ":")).encode()
    timestamp = "9" * 400
    message = f"delivery-1.{timestamp}.".encode() + body
    signature = (
        "v1," + base64.b64encode(hmac.new(SIGNING_KEY, message, hashlib.sha256).digest()).decode()
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_app(queue)),
        base_url="http://reviewer.test",
    ) as client:
        response = await client.post(
            "/webhooks/gitlab",
            headers={
                "Content-Type": "application/json",
                "X-Gitlab-Event": "Merge Request Hook",
                "webhook-id": "delivery-1",
                "webhook-timestamp": timestamp,
                "webhook-signature": signature,
            },
            content=body,
        )

    assert response.status_code == 401
    assert queue.deliveries == {}


@pytest.mark.asyncio
async def test_deeply_nested_json_is_rejected_as_unprocessable() -> None:
    queue = FakeQueue()
    body = b"[" * 10_000 + b"]" * 10_000
    message = f"delivery-1.{NOW}.".encode() + body
    signature = (
        "v1," + base64.b64encode(hmac.new(SIGNING_KEY, message, hashlib.sha256).digest()).decode()
    )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_app(queue)),
        base_url="http://reviewer.test",
    ) as client:
        response = await client.post(
            "/webhooks/gitlab",
            headers={
                "Content-Type": "application/json",
                "X-Gitlab-Event": "Merge Request Hook",
                "webhook-id": "delivery-1",
                "webhook-timestamp": str(NOW),
                "webhook-signature": signature,
            },
            content=body,
        )

    assert response.status_code == 422
    assert queue.deliveries == {}


@pytest.mark.asyncio
async def test_a_message_id_containing_the_signature_separator_is_rejected() -> None:
    queue = FakeQueue()

    # The signed message is "{id}.{timestamp}.{body}".  A dot inside the id
    # makes that framing ambiguous, so one signature could authenticate a
    # different split of the same bytes.
    response = await signed_request(
        queue,
        merge_request_payload(),
        delivery_id="delivery.1",
    )

    assert response.status_code == 401
    assert queue.deliveries == {}


@pytest.mark.asyncio
async def test_non_positive_merge_request_iid_is_rejected() -> None:
    queue = FakeQueue()
    payload = merge_request_payload()
    attributes = payload["object_attributes"]
    assert isinstance(attributes, dict)
    attributes["iid"] = -1

    response = await signed_request(queue, payload)

    assert response.status_code == 422
    assert queue.deliveries == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("section", "field"),
    (("project", "id"), ("object_attributes", "iid")),
)
async def test_out_of_range_gitlab_ids_are_rejected(section: str, field: str) -> None:
    queue = FakeQueue()
    payload = merge_request_payload()
    target = payload[section]
    assert isinstance(target, dict)
    target[field] = 1 << 63

    response = await signed_request(queue, payload)

    assert response.status_code == 422
    assert queue.deliveries == {}


@pytest.mark.asyncio
async def test_non_merge_request_event_is_ignored() -> None:
    queue = FakeQueue()

    response = await signed_request(queue, {"object_kind": "push"}, event="Push Hook")

    assert response.status_code == 202
    assert response.json() == {"status": "ignored"}
    assert queue.deliveries == {}


@pytest.mark.asyncio
async def test_untrusted_project_is_rejected_before_enqueue() -> None:
    queue = FakeQueue()

    response = await signed_request(queue, merge_request_payload(project_id=8))

    assert response.status_code == 403
    assert queue.deliveries == {}


@pytest.mark.asyncio
async def test_update_without_a_new_commit_is_ignored() -> None:
    queue = FakeQueue()

    response = await signed_request(queue, merge_request_payload(action="update"))

    assert response.status_code == 202
    assert response.json() == {"status": "queued"}
    assert list(queue.deliveries) == ["delivery-1"]


@pytest.mark.asyncio
async def test_update_with_official_nested_oldrev_is_queued() -> None:
    queue = FakeQueue()

    response = await signed_request(
        queue,
        merge_request_payload(action="update", oldrev="b" * 40),
    )

    assert response.status_code == 202
    assert response.json() == {"status": "queued"}


@pytest.mark.asyncio
async def test_update_with_empty_oldrev_is_queued() -> None:
    queue = FakeQueue()

    response = await signed_request(
        queue,
        merge_request_payload(action="update", oldrev=""),
    )

    assert response.status_code == 202
    assert response.json() == {"status": "queued"}
    assert list(queue.deliveries) == ["delivery-1"]


@pytest.mark.asyncio
async def test_open_merge_request_is_persisted_for_a_worker() -> None:
    queue = FakeQueue()
    payload = merge_request_payload()

    response = await signed_request(queue, payload)

    assert response.status_code == 202
    assert response.json() == {"status": "queued"}
    assert json.loads(queue.deliveries["delivery-1"]) == payload


@pytest.mark.asyncio
async def test_duplicate_delivery_is_acknowledged_without_a_second_queue_item() -> None:
    queue = FakeQueue()
    payload = merge_request_payload()

    first = await signed_request(queue, payload)
    second = await signed_request(queue, payload)

    assert first.json() == {"status": "queued"}
    assert second.json() == {"status": "duplicate"}
    assert list(queue.deliveries) == ["delivery-1"]


@pytest.mark.asyncio
async def test_busy_queue_returns_retryable_service_unavailable() -> None:
    queue = FakeQueue(enqueue_error=QueueUnavailableError("queue database is busy"))

    response = await signed_request(queue, merge_request_payload())

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    assert queue.deliveries == {}


@pytest.mark.asyncio
async def test_oversized_signed_payload_is_rejected_before_enqueue() -> None:
    queue = FakeQueue()
    payload = merge_request_payload()
    payload["padding"] = "x" * 100_000

    response = await signed_request(queue, payload)

    assert response.status_code == 413
    assert queue.deliveries == {}


@pytest.mark.asyncio
async def test_chunked_payload_stops_reading_as_soon_as_body_limit_is_exceeded() -> None:
    queue = FakeQueue()
    body = b"x" * 200_000
    stream = ChunkedBody([body[index : index + 10_000] for index in range(0, len(body), 10_000)])
    message = f"delivery-stream.{NOW}.".encode() + body
    signature = (
        "v1," + base64.b64encode(hmac.new(SIGNING_KEY, message, hashlib.sha256).digest()).decode()
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_app(queue)),
        base_url="http://reviewer.test",
    ) as client:
        response = await client.post(
            "/webhooks/gitlab",
            headers={
                "Content-Type": "application/json",
                "X-Gitlab-Event": "Merge Request Hook",
                "webhook-id": "delivery-stream",
                "webhook-timestamp": str(NOW),
                "webhook-signature": signature,
            },
            content=stream,
        )

    assert response.status_code == 413
    assert stream.sent_chunks < len(stream.chunks)
    assert queue.deliveries == {}
