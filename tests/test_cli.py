import asyncio
import json
import logging

import pytest

from ai_reviewer import cli
from ai_reviewer.cli import build_parser, once_exit_code
from ai_reviewer.health import HeartbeatError


def test_cli_exposes_separate_webhook_and_worker_processes() -> None:
    parser = build_parser()

    assert parser.parse_args(["serve"]).command == "serve"
    assert parser.parse_args(["worker"]).command == "worker"
    assert parser.parse_args(["once"]).command == "once"


@pytest.mark.parametrize("status", ["idle", "reconciled", "processed", "ignored"])
def test_once_returns_success_for_completed_statuses(status: str) -> None:
    assert once_exit_code(status) == 0


@pytest.mark.parametrize(
    "status",
    ["failed", "retrying", "lease_lost", "reconciliation_failed", "error_report_failed"],
)
def test_once_returns_failure_for_incomplete_or_failed_statuses(status: str) -> None:
    assert once_exit_code(status) == 1


def test_once_fails_closed_for_unknown_status() -> None:
    assert once_exit_code("new-unclassified-status") == 1


@pytest.mark.asyncio
async def test_worker_idle_wait_does_not_outlive_heartbeat_interval(monkeypatch) -> None:
    class Settings:
        http_timeout_seconds = 30
        queue_poll_seconds = 60
        worker_concurrency = 1

    class Worker:
        heartbeat_interval_seconds = 10

        async def notify_queued_reviews(self) -> None:
            pass

        async def run_once(self) -> str:
            return "idle"

        async def aclose(self) -> None:
            pass

    class StopAfterSleep(Exception):
        pass

    observed_sleeps: list[float] = []

    async def stop_after_sleep(seconds: float) -> None:
        observed_sleeps.append(seconds)
        raise StopAfterSleep

    monkeypatch.setattr(cli, "WorkerSettings", Settings)
    monkeypatch.setattr(cli, "build_worker", lambda settings, client: Worker())
    monkeypatch.setattr(cli.asyncio, "sleep", stop_after_sleep)

    with pytest.raises(StopAfterSleep):
        await cli._run_worker(once=False)

    assert observed_sleeps == [10]


@pytest.mark.asyncio
async def test_resident_worker_logs_idle_at_debug_only(monkeypatch, caplog) -> None:
    class Settings:
        queue_poll_seconds = 60
        worker_concurrency = 1

    statuses = ["idle", "reconciled", "processed", "retrying"]

    class Worker:
        heartbeat_interval_seconds = 10

        def __init__(self) -> None:
            self.index = 0

        async def run_once(self) -> str:
            status = statuses[self.index]
            self.index += 1
            return status

    class StopLoop(Exception):
        pass

    sleep_calls = 0

    async def stop_after_expected_waits(seconds: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls == 2:
            raise StopLoop

    monkeypatch.setattr(cli.asyncio, "sleep", stop_after_expected_waits)

    caplog.set_level(logging.DEBUG)
    with pytest.raises(StopLoop):
        await cli._consume_worker(Worker(), Settings(), once=False)

    status_records = [
        record
        for record in caplog.records
        if record.getMessage().startswith("review worker status=")
    ]
    assert {
        record.getMessage().removeprefix("review worker status="): record.levelno
        for record in status_records
    } == {
        "idle": logging.DEBUG,
        "reconciled": logging.INFO,
        "processed": logging.INFO,
        "retrying": logging.INFO,
    }
    assert all(
        record.getMessage() != "review worker status=idle"
        for record in status_records
        if record.levelno >= logging.INFO
    )


@pytest.mark.asyncio
async def test_concurrent_worker_logs_idle_at_debug_only(caplog) -> None:
    class Settings:
        queue_poll_seconds = 0
        worker_concurrency = 2

    statuses = ["idle", "reconciled", "processed", "retrying"]

    class Worker:
        heartbeat_interval_seconds = 10

        def __init__(self) -> None:
            self.calls = 0

        async def run_once(self, *, max_running: int = 1) -> str:
            index = self.calls
            self.calls += 1
            if index < len(statuses):
                return statuses[index]
            await asyncio.Event().wait()
            return "idle"

    caplog.set_level(logging.DEBUG)
    task = asyncio.create_task(cli._consume_worker(Worker(), Settings(), once=False))
    try:
        for _ in range(100):
            await asyncio.sleep(0)
            if sum(
                record.getMessage().startswith("review worker status=") for record in caplog.records
            ) >= len(statuses):
                break
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    status_records = [
        record
        for record in caplog.records
        if record.getMessage().startswith("review worker status=")
    ]
    assert {
        record.getMessage().removeprefix("review worker status="): record.levelno
        for record in status_records
    } == {
        "idle": logging.DEBUG,
        "reconciled": logging.INFO,
        "processed": logging.INFO,
        "retrying": logging.INFO,
    }
    assert all(
        record.getMessage() != "review worker status=idle"
        for record in status_records
        if record.levelno >= logging.INFO
    )


@pytest.mark.asyncio
async def test_once_worker_logs_idle_at_info(caplog) -> None:
    class Settings:
        queue_poll_seconds = 60
        worker_concurrency = 1

    class Worker:
        async def run_once(self) -> str:
            return "idle"

    caplog.set_level(logging.DEBUG)
    assert await cli._consume_worker(Worker(), Settings(), once=True) == 0

    status_records = [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.getMessage().startswith("review worker status=")
    ]
    assert status_records == [(logging.INFO, "review worker status=idle")]


@pytest.mark.asyncio
async def test_worker_loop_continues_after_unexpected_error_but_not_heartbeat_failure(
    monkeypatch,
    caplog,
) -> None:
    class Settings:
        http_timeout_seconds = 30
        queue_poll_seconds = 60
        worker_concurrency = 1

    class Worker:
        heartbeat_interval_seconds = 10

        async def notify_queued_reviews(self) -> None:
            pass

        def __init__(self) -> None:
            self.calls = 0

        async def run_once(self) -> str:
            self.calls += 1
            if self.calls == 1:
                raise AttributeError("secret-worker-output")
            raise HeartbeatError("heartbeat unavailable")

        async def aclose(self) -> None:
            pass

    worker = Worker()
    observed_sleeps: list[float] = []

    async def record_sleep(seconds: float) -> None:
        observed_sleeps.append(seconds)

    monkeypatch.setattr(cli, "WorkerSettings", Settings)
    monkeypatch.setattr(cli, "build_worker", lambda settings, client: worker)
    monkeypatch.setattr(cli.asyncio, "sleep", record_sleep)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(HeartbeatError, match="heartbeat unavailable"):
            await cli._run_worker(once=False)

    assert worker.calls == 2
    assert observed_sleeps == [10]
    assert "AttributeError" in caplog.text
    assert "secret-worker-output" not in caplog.text


@pytest.mark.asyncio
async def test_once_scans_notifications_once_before_consuming(monkeypatch):
    calls = []

    class Worker:
        async def notify_queued_reviews(self):
            calls.append("notify")

        async def run_once(self):
            calls.append("consume")
            return "idle"

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(
        cli,
        "WorkerSettings",
        lambda: type("Settings", (), {"http_timeout_seconds": 30, "worker_concurrency": 1})(),
    )
    monkeypatch.setattr(cli, "build_worker", lambda settings, client: Worker())
    assert await cli._run_worker(once=True) == 0
    assert calls == ["notify", "consume"]


@pytest.mark.asyncio
async def test_shutdown_joins_notifier_before_closing_http_client(monkeypatch):
    started = asyncio.Event()
    stopped = asyncio.Event()
    clients = []
    events = []

    class Worker:
        async def notify_queued_reviews(self):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                assert not clients[0].is_closed
                stopped.set()
                events.append("notifier_stopped")

        async def run_once(self):
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            assert not clients[0].is_closed
            events.append("worker_closed")

    worker = Worker()

    def build(settings, client):
        clients.append(client)
        return worker

    monkeypatch.setattr(
        cli,
        "WorkerSettings",
        lambda: type("Settings", (), {"http_timeout_seconds": 30, "worker_concurrency": 1})(),
    )
    monkeypatch.setattr(cli, "build_worker", build)
    task = asyncio.create_task(cli._run_worker(once=False))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stopped.is_set()
    assert events == ["notifier_stopped", "worker_closed"]
    assert clients[0].is_closed


@pytest.mark.asyncio
async def test_once_closes_worker_before_shared_http_client(monkeypatch) -> None:
    clients = []
    events = []

    class Worker:
        async def notify_queued_reviews(self) -> None:
            pass

        async def run_once(self) -> str:
            return "idle"

        async def aclose(self) -> None:
            assert not clients[0].is_closed
            events.append("worker_closed")

    def build(settings, client):
        clients.append(client)
        return Worker()

    monkeypatch.setattr(
        cli,
        "WorkerSettings",
        lambda: type(
            "Settings",
            (),
            {"http_timeout_seconds": 30, "worker_concurrency": 1},
        )(),
    )
    monkeypatch.setattr(cli, "build_worker", build)

    assert await cli._run_worker(once=True) == 0
    assert events == ["worker_closed"]
    assert clients[0].is_closed


@pytest.mark.asyncio
async def test_worker_loop_exception_closes_worker_before_shared_http_client(monkeypatch) -> None:
    clients = []
    events = []

    class Worker:
        heartbeat_interval_seconds = 10

        async def notify_queued_reviews(self) -> None:
            pass

        async def run_once(self) -> str:
            raise HeartbeatError("heartbeat unavailable")

        async def aclose(self) -> None:
            assert not clients[0].is_closed
            events.append("worker_closed")

    def build(settings, client):
        clients.append(client)
        return Worker()

    monkeypatch.setattr(
        cli,
        "WorkerSettings",
        lambda: type(
            "Settings",
            (),
            {
                "http_timeout_seconds": 30,
                "queue_poll_seconds": 60,
                "worker_concurrency": 1,
            },
        )(),
    )
    monkeypatch.setattr(cli, "build_worker", build)

    with pytest.raises(HeartbeatError, match="heartbeat unavailable"):
        await cli._run_worker(once=False)

    assert events == ["worker_closed"]
    assert clients[0].is_closed


@pytest.mark.asyncio
async def test_heartbeat_failure_preserves_primary_error_when_close_fails(
    monkeypatch,
    caplog,
) -> None:
    clients = []

    class Worker:
        heartbeat_interval_seconds = 10

        async def notify_queued_reviews(self) -> None:
            pass

        async def run_once(self) -> str:
            raise HeartbeatError("heartbeat unavailable")

        async def aclose(self) -> None:
            assert not clients[0].is_closed
            raise RuntimeError("private-close-detail")

    def build(settings, client):
        clients.append(client)
        return Worker()

    monkeypatch.setattr(
        cli,
        "WorkerSettings",
        lambda: type(
            "Settings",
            (),
            {
                "http_timeout_seconds": 30,
                "queue_poll_seconds": 60,
                "worker_concurrency": 1,
            },
        )(),
    )
    monkeypatch.setattr(cli, "build_worker", build)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(HeartbeatError, match="heartbeat unavailable"):
            await cli._run_worker(once=False)

    assert "review worker close failed during exit error_type=RuntimeError" in caplog.text
    assert "private-close-detail" not in caplog.text
    assert clients[0].is_closed


@pytest.mark.asyncio
async def test_cancelled_worker_preserves_cancellation_when_close_fails(
    monkeypatch,
    caplog,
) -> None:
    started = asyncio.Event()
    clients = []
    closed = []

    class Worker:
        async def notify_queued_reviews(self) -> None:
            started.set()
            await asyncio.Event().wait()

        async def run_once(self) -> str:
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            closed.append(True)
            raise RuntimeError("private-close-detail")

    def build(settings, client):
        clients.append(client)
        return Worker()

    monkeypatch.setattr(
        cli,
        "WorkerSettings",
        lambda: type(
            "Settings",
            (),
            {"http_timeout_seconds": 30, "worker_concurrency": 1},
        )(),
    )
    monkeypatch.setattr(cli, "build_worker", build)

    task = asyncio.create_task(cli._run_worker(once=False))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with caplog.at_level(logging.ERROR):
        with pytest.raises(asyncio.CancelledError):
            await task

    assert closed == [True]
    assert "review worker close failed during exit error_type=RuntimeError" in caplog.text
    assert "private-close-detail" not in caplog.text
    assert clients[0].is_closed


@pytest.mark.asyncio
async def test_normal_exit_propagates_worker_close_error(monkeypatch) -> None:
    clients = []

    class Worker:
        async def notify_queued_reviews(self) -> None:
            pass

        async def run_once(self) -> str:
            return "idle"

        async def aclose(self) -> None:
            raise RuntimeError("close failed")

    def build(settings, client):
        clients.append(client)
        return Worker()

    monkeypatch.setattr(
        cli,
        "WorkerSettings",
        lambda: type(
            "Settings",
            (),
            {"http_timeout_seconds": 30, "worker_concurrency": 1},
        )(),
    )
    monkeypatch.setattr(cli, "build_worker", build)

    with pytest.raises(RuntimeError, match="close failed"):
        await cli._run_worker(once=True)

    assert clients[0].is_closed


@pytest.mark.asyncio
async def test_once_fails_closed_on_unexpected_worker_error(monkeypatch, caplog) -> None:
    class Settings:
        http_timeout_seconds = 30

    class Worker:
        async def notify_queued_reviews(self) -> None:
            pass

        async def run_once(self) -> str:
            raise KeyError("secret-worker-output")

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(cli, "WorkerSettings", Settings)
    monkeypatch.setattr(cli, "build_worker", lambda settings, client: Worker())

    with caplog.at_level(logging.ERROR):
        result = await cli._run_worker(once=True)

    assert result == 1
    assert "KeyError" in caplog.text
    assert "secret-worker-output" not in caplog.text


def test_serve_configuration_error_reports_fixed_text_without_signing_token(
    monkeypatch, capsys
) -> None:
    marker = "whsec_SECRET_MARKER_123"
    monkeypatch.setenv("AI_REVIEW_WEBHOOK_SIGNING_TOKENS", json.dumps([marker]))
    monkeypatch.setenv("AI_REVIEW_ALLOWED_PROJECTS", json.dumps([7]))

    exit_code = cli.main(["serve"])

    captured = capsys.readouterr()
    assert exit_code != 0
    assert marker not in captured.out
    assert marker not in captured.err
    assert "Traceback" not in captured.err
    assert captured.err.strip().splitlines() == [
        "invalid configuration error_type=ValidationError field=webhook_signing_tokens"
    ]


def test_worker_configuration_error_reports_fixed_text_without_gitlab_token(
    monkeypatch, capsys
) -> None:
    marker = "gitlab-secret-marker"
    monkeypatch.setenv("AI_REVIEW_GITLAB_BASE_URL", "https://git.test")
    monkeypatch.setenv("AI_REVIEW_GITLAB_PROJECT_TOKEN", marker)
    monkeypatch.setenv("AI_REVIEW_GITLAB_REVIEWER_USER_ID", "0")
    monkeypatch.setenv("AI_REVIEW_ALLOWED_PROJECTS", json.dumps([7]))
    monkeypatch.setenv("AI_REVIEW_OPENAI_BASE_URL", "https://relay.test/v1")
    monkeypatch.setenv("AI_REVIEW_OPENAI_API_KEY", "model-key")
    monkeypatch.setenv("AI_REVIEW_OPENAI_MODEL", "review-model")

    exit_code = cli.main(["worker"])

    captured = capsys.readouterr()
    assert exit_code != 0
    assert marker not in captured.out
    assert marker not in captured.err
    assert "Traceback" not in captured.err
    assert captured.err.strip().splitlines() == [
        "invalid configuration error_type=ValidationError field=gitlab_reviewer_user_id"
    ]


def test_worker_nested_extra_channel_key_is_replaced_with_placeholder(monkeypatch, capsys) -> None:
    marker = "whsec_SECRET_MARKER_123"
    channel = {
        "id": "default",
        "base_url": "https://relay.test/v1",
        "api_key_env": "TEST_CHANNEL_KEY",
        "model": "review-model",
        "api_mode": "responses_sse",
        marker: "x",
    }
    monkeypatch.setenv("TEST_CHANNEL_KEY", "channel-secret")
    monkeypatch.setenv("AI_REVIEW_MODEL_CHANNELS", json.dumps([channel]))
    monkeypatch.setenv("AI_REVIEW_GITLAB_BASE_URL", "https://git.test")
    monkeypatch.setenv("AI_REVIEW_GITLAB_PROJECT_TOKEN", "gitlab-token")
    monkeypatch.setenv("AI_REVIEW_GITLAB_REVIEWER_USER_ID", "1")
    monkeypatch.setenv("AI_REVIEW_ALLOWED_PROJECTS", json.dumps([7]))

    exit_code = cli.main(["worker"])

    captured = capsys.readouterr()
    assert exit_code != 0
    assert marker not in captured.out
    assert marker not in captured.err
    assert "Traceback" not in captured.err
    assert captured.err.strip().splitlines() == [
        "invalid configuration error_type=ValidationError field=model_channels.0.<extra>"
    ]
