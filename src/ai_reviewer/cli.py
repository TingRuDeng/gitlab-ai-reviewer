import argparse
import asyncio
import logging
import sys
from contextlib import suppress

import httpx
import uvicorn
from pydantic import BaseModel, ValidationError

from ai_reviewer.config import ModelChannelSettings, WebhookSettings, WorkerSettings
from ai_reviewer.health import HeartbeatError
from ai_reviewer.runtime import build_webhook_app, build_worker
from ai_reviewer.worker import ReviewWorker

_ONCE_SUCCESS_STATUSES = frozenset({"idle", "reconciled", "processed", "ignored"})
QUEUED_NOTICE_INTERVAL_SECONDS = 5
_INVALID_CONFIGURATION_STATUS = 2


def once_exit_code(status: str) -> int:
    """Return a fail-closed exit code for the single-delivery worker mode."""
    return 0 if status in _ONCE_SUCCESS_STATUSES else 1


def _log_worker_status(status: str, *, once: bool) -> None:
    if not once and status == "idle":
        logging.debug("review worker status=%s", status)
        return
    logging.info("review worker status=%s", status)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gitlab-ai-reviewer")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("serve", help="run the signed GitLab webhook ingress")
    subparsers.add_parser("worker", help="run the durable review worker")
    subparsers.add_parser("once", help="process at most one queued delivery")
    return parser


def _safe_location(
    loc: tuple[object, ...], root_model: type[WebhookSettings] | type[WorkerSettings]
) -> str:
    """只保留整数索引和模型已声明的字段名；任意字典键统一降级为占位符。"""
    model: type[BaseModel] = root_model
    parts: list[str] = []
    for component in loc:
        if isinstance(component, int):
            parts.append(str(component))
        elif isinstance(component, str) and component in model.model_fields:
            parts.append(component)
            if model is WorkerSettings and component == "model_channels":
                model = ModelChannelSettings
        else:
            parts.append("<extra>")
    return ".".join(parts) or "<model>"


def _report_invalid_configuration(
    error: ValidationError, root_model: type[WebhookSettings] | type[WorkerSettings]
) -> int:
    """只输出固定文本和安全字段路径，避免校验输入中的 Secret 进入日志。"""
    locations = " ".join(
        _safe_location(item["loc"], root_model) for item in error.errors(include_input=False)
    )
    print(
        f"invalid configuration error_type=ValidationError field={locations}",
        file=sys.stderr,
    )
    return _INVALID_CONFIGURATION_STATUS


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "serve":
            settings = WebhookSettings()  # type: ignore[call-arg]
            uvicorn.run(
                build_webhook_app(settings),
                host=settings.host,
                port=settings.port,
                access_log=False,
            )
            return 0
        return asyncio.run(_run_worker(once=args.command == "once"))
    except ValidationError as error:
        return _report_invalid_configuration(
            error, WebhookSettings if args.command == "serve" else WorkerSettings
        )


async def _run_worker(*, once: bool) -> int:
    settings = WorkerSettings()  # type: ignore[call-arg]
    timeout = httpx.Timeout(settings.http_timeout_seconds)
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=False,
        trust_env=False,
    ) as http_client:
        worker = build_worker(settings, http_client)
        primary_error: BaseException | None = None
        try:
            if once:
                await worker.notify_queued_reviews()
                return await _consume_worker(worker, settings, once=True)
            notifier = asyncio.create_task(_queued_notice_loop(worker))
            try:
                return await _consume_worker(worker, settings, once=False)
            finally:
                notifier.cancel()
                with suppress(asyncio.CancelledError):
                    await notifier
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                await worker.aclose()
            except BaseException as close_error:
                if primary_error is None:
                    raise
                logging.error(
                    "review worker close failed during exit error_type=%s",
                    type(close_error).__name__,
                )


async def _queued_notice_loop(worker: ReviewWorker) -> None:
    while True:
        await worker.notify_queued_reviews()
        await asyncio.sleep(QUEUED_NOTICE_INTERVAL_SECONDS)


async def _consume_worker(worker: ReviewWorker, settings: WorkerSettings, *, once: bool) -> int:
    if not once and settings.worker_concurrency == 2:
        return await _consume_concurrent_worker(worker, settings)
    while True:
        try:
            status = await worker.run_once()
        except HeartbeatError:
            raise
        except Exception as error:
            logging.error(
                "review worker cycle failed error_type=%s",
                type(error).__name__,
            )
            if once:
                return 1
            await asyncio.sleep(min(settings.queue_poll_seconds, worker.heartbeat_interval_seconds))
            continue
        _log_worker_status(status, once=once)
        if once:
            return once_exit_code(status)
        if status in {"idle", "retrying", "queue_unavailable"}:
            await asyncio.sleep(min(settings.queue_poll_seconds, worker.heartbeat_interval_seconds))


async def _consume_concurrent_worker(worker: ReviewWorker, settings: WorkerSettings) -> int:
    active: set[asyncio.Task[str]] = set()
    loop = asyncio.get_running_loop()
    next_poll = 0.0
    poll_seconds = min(settings.queue_poll_seconds, worker.heartbeat_interval_seconds)
    try:
        while True:
            if loop.time() >= next_poll:
                while len(active) < settings.worker_concurrency:
                    active.add(
                        asyncio.create_task(
                            worker.run_once(max_running=settings.worker_concurrency)
                        )
                    )
            if not active:
                await asyncio.sleep(max(0, next_poll - loop.time()))
                continue
            timeout = (
                max(0, next_poll - loop.time())
                if len(active) < settings.worker_concurrency
                else None
            )
            done, _ = await asyncio.wait(
                active, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                active.remove(task)
                try:
                    status = task.result()
                except HeartbeatError:
                    raise
                except Exception as error:
                    logging.error("review worker cycle failed error_type=%s", type(error).__name__)
                    next_poll = loop.time() + poll_seconds
                    continue
                _log_worker_status(status, once=False)
                next_poll = (
                    loop.time() + poll_seconds
                    if status in {"idle", "retrying", "queue_unavailable"}
                    else 0.0
                )
    finally:
        for task in active:
            task.cancel()
        await asyncio.gather(*active, return_exceptions=True)
