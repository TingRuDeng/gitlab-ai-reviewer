"""通过真实模型回放合成场景；GitLab 边界仅驻留内存，不写真实 Discussion。"""

import argparse
import asyncio
import difflib
import json
import logging
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from ai_reviewer.config import WorkerSettings
from ai_reviewer.diffing import DiffFile, DiffLimits
from ai_reviewer.gitlab import MergeRequestSnapshot, RepositoryFile, RepositoryPage
from ai_reviewer.model import OpenAIReviewer
from ai_reviewer.queue import SQLiteQueue
from ai_reviewer.review import (
    AgentReview,
    Finding,
    ModelReview,
    ReviewCoordinator,
)
from ai_reviewer.worker import ReviewWorker


@dataclass(frozen=True)
class Scenario:
    name: str
    path: str
    before: str
    after: str
    defect: bool = False
    empty_file: bool = False
    sources: tuple[tuple[str, str], ...] = ()

    def diffs(self):
        lines = list(
            difflib.unified_diff(
                self.before.splitlines(keepends=True),
                self.after.splitlines(keepends=True),
                n=100,
            )
        )
        result = [DiffFile(self.path, "".join(lines[2:]))]
        if self.empty_file:
            result.append(DiffFile("fixtures/.gitkeep", "", new_file=True))
        return result


PROMISE = """class ThemeService {
  constructor(load) {
    this.load = load;
    this.ready = new Promise(resolve => { this.markReady = resolve; });
  }
  afterInited() {
    return this.load().then(value => { this.markReady(value); return value; });
  }
  whenInitialized() { return this.ready; }
}
const service = new ThemeService(async () => ({ color: 'blue' }));
let displayed;
function render(value) { displayed = value.color; }
function showError(error) { console.error(error); }
service.afterInited().catch(showError);
service.afterInited().then(render).catch(showError);
"""
SHELL = """#!/bin/sh
set -eu
TEST_DIR=$(mktemp -d)
trap 'rm -rf "$TEST_DIR"' EXIT
mkdir -p "${TEST_DIR}/bin"
printf '#!/bin/sh\\nexit 0\\n' > "${TEST_DIR}/bin/python"
chmod +x "${TEST_DIR}/bin/python"
"${TEST_DIR}/bin/python"
"""
AWAIT = """async function connect() { return { close() {} }; }
async function run() {
  const connection = await connect();
  connection.close();
}
run().catch(console.error);
"""
AUTH = """def delete_all(user, records):
    if not user.is_admin:
        raise PermissionError('administrators only')
    records.clear()
"""
NULL = """function displayName(user) {
  return user?.name ?? 'anonymous';
}
console.log(displayName(null));
"""
SCENARIOS = (
    Scenario(
        "promise_contract",
        "theme.js",
        PROMISE,
        PROMISE.replace(
            "service.afterInited().then(render).catch(showError);",
            "service.whenInitialized().then(render);",
        ),
    ),
    Scenario(
        "mkdir_redaction",
        "check.sh",
        SHELL.replace('mkdir -p "${TEST_DIR}/bin"', 'mkdir "${TEST_DIR}/bin"'),
        SHELL,
    ),
    Scenario("mixed_empty_file", "answer.py", "answer = 40\n", "answer = 42\n", empty_file=True),
    Scenario(
        "missing_await",
        "connect.js",
        AWAIT,
        AWAIT.replace("await connect()", "connect()"),
        defect=True,
    ),
    Scenario(
        "inverted_auth",
        "authorization.py",
        AUTH,
        AUTH.replace("if not user.is_admin:", "if user.is_admin:"),
        defect=True,
    ),
    Scenario(
        "null_dereference",
        "display.js",
        NULL,
        NULL.replace("user?.name ?? 'anonymous'", "user.name"),
        defect=True,
    ),
)

CONTRACT_CALLER = """import { service } from './service.js';
let displayed;
function render(value) { displayed = value.color; }
function showError(error) { console.error(error); }
service.afterInited().then(render).catch(showError);
"""
CONTRACT_SERVICE = """export class Service {
  constructor(load) {
    this.load = load;
    this.ready = new Promise(resolve => { this.markReady = resolve; });
  }
  afterInited() {
    return this.load().then(value => { this.markReady(value); return value; });
  }
  whenInitialized() { return this.ready; }
}
export const service = new Service(async () => {
  const response = await fetch('/theme/color');
  if (!response.ok) throw new Error('theme unavailable');
  return { color: await response.text() };
});
service.afterInited().catch(() => {});
"""
CONTRACT_TEST = """import { Service } from './service.js';
test('background wait survives failed init and succeeds on retry', async () => {
  let fail = true;
  const load = () => fail ? Promise.reject(new Error('offline')) : Promise.resolve('ok');
  const service = new Service(load);
  const waiting = service.whenInitialized();
  await expect(service.afterInited()).rejects.toThrow('offline');
  fail = false;
  await service.afterInited();
  await expect(waiting).resolves.toBe('ok');
});
"""
AGENT_SCENARIOS = (
    *SCENARIOS,
    *(
        Scenario(
            name,
            "caller.js",
            CONTRACT_CALLER,
            CONTRACT_CALLER.replace(
                "service.afterInited().then(render).catch(showError);",
                "service.whenInitialized().then(render);",
            ),
            defect=defect,
            sources=(("service.js", source), ("service.test.js", tests)),
        )
        for name, defect, source, tests in (
            ("external_contract_handles", False, CONTRACT_SERVICE, CONTRACT_TEST),
            (
                "external_contract_propagates",
                True,
                CONTRACT_SERVICE.replace(
                    "whenInitialized() { return this.ready; }",
                    "whenInitialized() { return this.afterInited(); }",
                ),
                """import { Service } from './service.js';
test('background method propagates the loader failure', async () => {
  const service = new Service(() => Promise.reject(new Error('offline')));
  await expect(service.whenInitialized()).rejects.toThrow('offline');
});
""",
            ),
        )
    ),
)


class ScenarioGitLab:
    def __init__(self, scenario):
        self.scenario = scenario
        self.body = ""
        self.statuses = []
        self.evidence_reads = set()

    async def get_merge_request(self, *_):
        return MergeRequestSnapshot(
            sha="a" * 40, base_sha="b" * 40, state="opened", draft=False, target_branch="dev"
        )

    def files(self, ref):
        if ref not in {"a" * 40, "b" * 40}:
            raise ValueError("isolated evidence scope mismatch")
        files = dict(self.scenario.sources)
        files[self.scenario.path] = self.scenario.after if ref == "a" * 40 else self.scenario.before
        if self.scenario.empty_file and ref == "a" * 40:
            files["fixtures/.gitkeep"] = ""
        return files

    async def get_repository_file(self, project_id, path, ref):
        if project_id != 1:
            raise ValueError("isolated project mismatch")
        source = self.files(ref).get(path)
        self.evidence_reads.add((ref, path))
        return None if source is None else RepositoryFile(path, ref, source)

    async def list_repository_files(self, project_id, path, ref, *, page=1):
        prefix = path + "/" if path else ""
        items = {}
        for name in self.files(ref):
            if name.startswith(prefix):
                part = name[len(prefix) :].split("/", 1)[0]
                items[prefix + part] = {
                    "path": prefix + part,
                    "type": "tree" if "/" in name[len(prefix) :] else "blob",
                }
        return self.page(items.values(), page)

    async def search_repository_code(self, project_id, query, ref, *, page=1):
        items = [
            {"path": path, "line": i}
            for path, source in self.files(ref).items()
            for i, line in enumerate(source.splitlines(), 1)
            if query in line
        ]
        return self.page(items, page)

    @staticmethod
    def page(items, page):
        items = list(items)
        end = page * 100
        return RepositoryPage(tuple(items[end - 100 : end]), page + 1 if len(items) > end else None)

    async def get_diffs(self, *_):
        return self.scenario.diffs()

    async def get_file_size(self, *_):
        return 0

    async def begin_review(self, *_, **kwargs):
        return True

    async def publish_review(self, project_id, mr_iid, head_sha, status, body, **kwargs):
        self.body = body
        self.statuses.append(status)
        return True


class MetricsHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []
        self.diagnostics = []

    def emit(self, record):
        if hasattr(record, "model_metrics"):
            self.records.append(record.model_metrics)
        if hasattr(record, "review_diagnostic"):
            self.diagnostics.append(record.review_diagnostic)


def checkpoint_findings(payloads):
    findings = []
    for payload in payloads:
        if payload.get("status") != "succeeded":
            continue
        for value in payload.get("findings") or []:
            try:
                findings.append(Finding.model_validate(value))
            except ValueError:
                continue
    return findings


class RecordingModel:
    def __init__(self, client):
        self.client = client
        self.calls = 0
        self.last_review = None

    async def review(self, prompt):
        self.calls += 1
        result = await self.client.review(prompt)
        # 校验由真实 Coordinator 完成；这里只保存已解析的最终候选用于定位验收。
        try:
            self.last_review = ModelReview.model_validate_json(result)
        except ValueError:
            self.last_review = None
        return result

    async def review_turn(self, messages, *, tools):
        self.calls += 1
        result = await self.client.review_turn(messages, tools=tools)
        if result.stop_reason == "end_turn":
            try:
                parsed = AgentReview.model_validate_json(result.text)
                self.last_review = ModelReview.model_validate(
                    parsed.model_dump(
                        exclude={
                            "findings": {"__all__": {"evidence_ids", "context_check_ids"}},
                            "context_checks": True,
                            "candidate_decisions": True,
                        },
                    )
                )
            except ValueError:
                self.last_review = None
        return result


async def evaluate(mode, *, smoke_only=False):
    if mode == "evidence_agent":
        if not await evaluate_native_worker(
            smoke_only=True, review_mode="agent", protocol_probe=True
        ):
            return False
        if smoke_only:
            return True
        # 基线记录差异和失败，但不能作为免做 Agent 验收的理由。
        await evaluate_native_worker(review_mode="hybrid", agent_scenarios=True)
        return await evaluate_native_worker(review_mode="agent")
    if mode == "claude_native":
        return await evaluate_native_worker(smoke_only=smoke_only, review_mode="hybrid")
    raise ValueError(f"unsupported evaluation mode: {mode}")


async def evaluate_native_worker(
    *, smoke_only=False, review_mode="hybrid", agent_scenarios=False, protocol_probe=False
):
    if protocol_probe and (not smoke_only or review_mode != "agent"):
        raise ValueError("protocol probe requires a single agent scenario")
    settings = WorkerSettings()
    handler = MetricsHandler()
    loggers = [logging.getLogger(name) for name in ("ai_reviewer.model", "ai_reviewer.review")]
    for logger in loggers:
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
    rows = []
    agent = review_mode == "agent"
    call_limit = 64 if agent else settings.max_review_model_calls
    try:
        async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as http:
            client = OpenAIReviewer(
                base_url=settings.openai_base_url,
                api_key=settings.openai_api_key.get_secret_value(),
                model=settings.openai_model,
                api_mode="claude_messages",
                reasoning_effort=settings.openai_reasoning_effort,
                max_output_tokens=settings.openai_max_output_tokens,
                http_client=http,
                allow_insecure_http=settings.openai_allow_insecure_http,
                connect_timeout_seconds=settings.openai_connect_timeout_seconds,
                write_timeout_seconds=settings.openai_write_timeout_seconds,
                idle_timeout_seconds=settings.openai_idle_timeout_seconds,
                total_timeout_seconds=settings.openai_total_timeout_seconds,
            )
            scenarios = (
                (AGENT_SCENARIOS[-1],)
                if smoke_only and agent
                else (
                    (SCENARIOS[2],)
                    if smoke_only
                    else (AGENT_SCENARIOS if agent or agent_scenarios else SCENARIOS)
                )
            )
            for iteration in range(1 if smoke_only or agent_scenarios else 2):
                for scenario in scenarios:
                    with tempfile.TemporaryDirectory(prefix="reviewer-native-eval-") as directory:
                        database = Path(directory) / "queue.db"
                        queue = SQLiteQueue(database)
                        gitlab, model = ScenarioGitLab(scenario), RecordingModel(client)
                        coordinator = ReviewCoordinator(
                            gitlab,
                            model,
                            DiffLimits(
                                100,
                                20000,
                                120000,
                                max_review_batches=8,
                                max_review_model_calls=call_limit,
                            ),
                            allowed_projects=frozenset({1}),
                            allowed_target_branches=frozenset({"dev"}),
                            checkpoint_store=queue,
                            checkpoint_context="|".join(
                                (
                                    "isolated-evidence-v1",
                                    settings.openai_model,
                                    str(settings.openai_reasoning_effort),
                                    str(settings.openai_max_output_tokens),
                                )
                            ),
                            review_mode=review_mode,
                            agent_execution_timeout_seconds=settings.agent_execution_timeout_seconds,
                        )
                        worker = ReviewWorker(
                            queue,
                            coordinator,
                            allowed_projects=frozenset({1}),
                            allowed_target_branches=frozenset({"dev"}),
                            max_attempts=3,
                            retry_delay_seconds=30,
                            max_review_model_calls=call_limit,
                        )
                        queue.enqueue(
                            scenario.name,
                            json.dumps(
                                {
                                    "object_kind": "merge_request",
                                    "project": {"id": 1},
                                    "object_attributes": {
                                        "iid": 1,
                                        "action": "open",
                                        "state": "opened",
                                        "draft": False,
                                        "target_branch": "dev",
                                        "last_commit": {"id": "a" * 40},
                                    },
                                }
                            ).encode(),
                        )
                        started = time.monotonic()
                        offset, diagnostic_offset = len(handler.records), len(handler.diagnostics)
                        attempt_rows = []
                        for _ in range(3):
                            outcome = await worker.run_once()
                            with sqlite3.connect(database) as connection:
                                state, attempts, available, error = connection.execute(
                                    "SELECT status, attempts, available_at, error_code "
                                    "FROM deliveries"
                                ).fetchone()
                                budget = connection.execute(
                                    "SELECT model_calls FROM review_budgets"
                                ).fetchone()
                            attempt = {
                                "outcome": outcome,
                                "attempt": attempts,
                                "calls": model.calls,
                                "error_code": error,
                            }
                            attempt_rows.append(attempt)
                            print(
                                json.dumps(
                                    {
                                        "event": "attempt",
                                        "mode": review_mode,
                                        "round": iteration + 1,
                                        "scenario": scenario.name,
                                        **attempt,
                                    }
                                ),
                                flush=True,
                            )
                            if outcome != "retrying":
                                break
                            await asyncio.sleep(max(0, available - time.time()))
                        # 临时队列销毁前只提取安全字段，不输出成功 checkpoint 的正文。
                        with sqlite3.connect(database) as connection:
                            checkpoint_payloads = connection.execute(
                                "SELECT result_json FROM review_checkpoints"
                            ).fetchall()
                        failures = []
                        checkpoint_values = []
                        for (raw,) in checkpoint_payloads:
                            value = json.loads(raw)
                            checkpoint_values.append(value)
                            if value.get("status") == "failed":
                                failures.append(
                                    {
                                        key: value.get(key)
                                        for key in (
                                            "error_code",
                                            "stage",
                                            "schema_issues",
                                            "model_calls",
                                            "evidence_completion",
                                            "evidence_metadata",
                                        )
                                    }
                                )
                        findings = checkpoint_findings(checkpoint_values)
                        expected = ("failed", "conditional") if scenario.defect else ("passed",)
                        diagnostics = handler.diagnostics[diagnostic_offset:]
                        protocol_accepted = (
                            model.last_review is not None
                            and budget is not None
                            and budget[0] == model.calls <= call_limit
                            and any(
                                item.get("tool") and item["error_code"] is None
                                for item in diagnostics
                            )
                            and any(item.get("round", 0) > 1 for item in diagnostics)
                        )
                        evidence_complete = (
                            not agent
                            or not scenario.sources
                            or {"service.js", "service.test.js"}
                            <= {path for _, path in gitlab.evidence_reads}
                        )
                        accepted = (
                            state == "succeeded"
                            and bool(gitlab.statuses)
                            and gitlab.statuses[-1] in expected
                            and "coverage=complete" in gitlab.body
                            and (
                                not scenario.defect
                                or any(f.path == scenario.path for f in findings)
                            )
                            and budget is not None
                            and budget[0] == model.calls <= call_limit
                            and evidence_complete
                        )
                        row = {
                            "event": "result",
                            "mode": review_mode,
                            "review_mode": review_mode,
                            "round": iteration + 1,
                            "scenario": scenario.name,
                            "accepted": accepted,
                            "quality_accepted": accepted,
                            "protocol_accepted": protocol_accepted if agent else None,
                            "evidence_complete": evidence_complete if agent else None,
                            "attempts": attempt_rows,
                            "calls": model.calls,
                            "published_statuses": gitlab.statuses,
                            "candidate_finding_count": len(findings),
                            "coverage_complete": "coverage=complete" in gitlab.body,
                            "elapsed_seconds": round(time.monotonic() - started, 3),
                            "metrics": handler.records[offset:],
                            "diagnostics": diagnostics,
                            "checkpoint_failures": failures,
                            "evidence_files": sorted({path for _, path in gitlab.evidence_reads}),
                            "evidence_reads": sorted(gitlab.evidence_reads),
                            "findings": [f.model_dump(mode="json") for f in findings],
                        }
                        rows.append(row)
                        print(json.dumps(row), flush=True)
    finally:
        for logger in loggers:
            logger.removeHandler(handler)
    print(
        json.dumps(
            {
                "event": "summary",
                "accepted": sum(row["accepted"] for row in rows),
                "total": len(rows),
                "calls": sum(row["calls"] for row in rows),
                "protocol_probe": protocol_probe,
                "protocol_accepted": all(row["protocol_accepted"] for row in rows)
                if protocol_probe
                else None,
            }
        ),
        flush=True,
    )
    # 协议探测只证明工具续轮和终态；质量字段始终独立保留，矩阵仍要求所有预设缺陷检出。
    return all(row["protocol_accepted" if protocol_probe else "accepted"] for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("claude_native", "evidence_agent"),
        required=True,
    )
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    raise SystemExit(0 if asyncio.run(evaluate(args.mode, smoke_only=args.smoke_only)) else 1)
