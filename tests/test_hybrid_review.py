import asyncio
import hashlib
import json
import logging
import sqlite3
from types import SimpleNamespace

import httpx
import pytest
from test_review import FakeGitLab

from ai_reviewer.channels import Channel, ModelChannels, ModelChannelsUnavailable
from ai_reviewer.config import ModelChannelSettings
from ai_reviewer.diffing import DiffFile, DiffLimits
from ai_reviewer.evidence import MAX_CONTEXT_CHARS, MAX_SEMANTIC_STAGE_TURNS, EvidenceError
from ai_reviewer.gitlab import RepositoryFile, RepositoryPage
from ai_reviewer.model import (
    _AGENT_SYSTEM_PROMPT,
    AgentToolCall,
    AgentTurn,
    ModelResponseError,
)
from ai_reviewer.queue import SQLiteQueue
from ai_reviewer.review import (
    AgentCandidateDecision,
    Finding,
    ReviewCoordinator,
    ReviewRequest,
    _absence_claim_type,
    _validate_absence_claim,
)

HEAD = "a" * 40
DIFF = DiffFile("caller.ts", "@@ -0,0 +1 @@\n+service.whenInitialized().then(render);\n")


def finding(
    confidence=0.95,
    title="后台等待没有处理拒绝",
    body="服务会传播初始化异常；后台调用没有 catch，造成未处理拒绝。应处理调用失败。",
):
    return {
        "severity": "P2",
        "path": "caller.ts",
        "line": 1,
        "line_type": "added",
        "title": title,
        "body": body,
        "confidence": confidence,
    }


class HybridGitLab(FakeGitLab):
    def __init__(self, *, diffs=None, sources=None, source="def f():\n    return 1\n"):
        super().__init__(current_sha=HEAD, diffs=[DIFF] if diffs is None else diffs)
        self.sources = dict(sources or {})
        self.source = source

    async def get_repository_file(self, project_id, path, ref):
        return RepositoryFile(path, ref, self.sources.get(path, self.source))

    async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
        return RepositoryPage((), None)


def coordinator(gitlab, model, *, mode="hybrid", limits=None, **options):
    return ReviewCoordinator(
        gitlab,
        model,
        limits or DiffLimits(100, 200_000, 120_000, 10, 24),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev"}),
        review_mode=mode,
        **options,
    )


def end_turn(payload):
    text = json.dumps(payload)
    return AgentTurn(text, "end_turn", ({"type": "text", "text": text},))


def tool_turn(tool_id, name, arguments):
    return AgentTurn(
        "",
        "tool_use",
        ({"type": "tool_use", "id": tool_id, "name": name, "input": arguments},),
        (AgentToolCall(tool_id, name, arguments),),
    )


def tool_result_ids(messages):
    content = messages[-1].get("content")
    if not isinstance(content, list):
        return []
    return [
        json.loads(block["content"])["evidence_id"]
        for block in content
        if block.get("type") == "tool_result"
    ]


def source_of_read_length(target: int, line_count: int) -> tuple[str, int]:
    """构造读取 1..line_count 后精确消费 target 字符的多行源码。"""
    contents = ["x" * 19_999 for _ in range(line_count)]

    def rendered() -> str:
        return "\n".join(f"{index}: {line}" for index, line in enumerate(contents, 1))

    excess = len(rendered()) - target
    assert excess >= 0, "target is larger than the initial source"
    index = len(contents) - 1
    while excess > 0:
        cut = min(excess, len(contents[index]) - 1)
        contents[index] = contents[index][: len(contents[index]) - cut]
        excess -= cut
        index -= 1
    assert all(contents)
    assert len(rendered()) == target
    return "\n".join(contents) + "\n", line_count


def checkpoint(database):
    with sqlite3.connect(database) as db:
        row = db.execute("SELECT result_json FROM review_checkpoints").fetchone()
    assert row is not None
    return json.loads(row[0])


def checkpoints_by_batch(database):
    with sqlite3.connect(database) as db:
        rows = db.execute(
            "SELECT batch_index, result_json FROM review_checkpoints ORDER BY batch_index"
        ).fetchall()
    return {index: json.loads(payload) for index, payload in rows}


def assert_terminal_evidence_diagnostic(caplog, expected, *, error_code="evidence_incomplete"):
    records = [
        record
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == error_code
        and "round" not in record.review_diagnostic
    ]
    assert len(records) == 1
    assert records[0].review_diagnostic["evidence_diagnostics"] == expected
    for forbidden in ("caller.ts", "candidate:", "source:", "check:", "def f()"):
        assert forbidden not in caplog.text


class InitialOnlyModel:
    def __init__(self, findings):
        self.findings = findings
        self.review_calls = 0
        self.turn_calls = 0

    async def review(self, prompt):
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": self.findings})

    async def review_turn(self, messages, *, tools):
        self.turn_calls += 1
        raise AssertionError("no candidate review expected")


class StageTwoModel:
    def __init__(self, findings, finalize, *, read_path=None, read_lines=(1, 2)):
        self.findings = findings
        self.finalize = finalize
        self.read_path = read_path
        self.read_lines = read_lines
        self.review_calls = 0
        self.turn_calls = 0

    async def review(self, prompt):
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": self.findings})

    async def review_turn(self, messages, *, tools):
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        if self.read_path is not None and len(messages) == 1:
            return tool_turn(
                "read-source",
                "read_file",
                {
                    "side": "head",
                    "path": self.read_path,
                    "start_line": self.read_lines[0],
                    "end_line": self.read_lines[1],
                },
            )
        return self.finalize(prompt, messages)


def keep_with_evidence(check=None):
    def finalize(prompt, messages):
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        source_ids = tool_result_ids(messages) if len(messages) > 1 else []
        checks = [] if check is None else [check(source_ids[0])]
        context_ids = [item["check_id"] for item in checks]
        text_payload = {
            "summary": "复核完成。",
            "findings": [],
            "context_checks": checks,
            "candidate_decisions": [
                {
                    "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                    "decision": "keep",
                    "evidence_ids": [diff_id, *source_ids],
                    "context_check_ids": context_ids,
                }
            ],
        }
        return end_turn(text_payload)

    return finalize


@pytest.mark.parametrize("findings", [[], [finding(confidence=0.59)]])
async def test_hybrid_single_batch_writes_checkpoint_without_stage_two(tmp_path, findings):
    database = tmp_path / "hybrid.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = InitialOnlyModel(findings)
    runner = coordinator(
        gitlab,
        model,
        limits=DiffLimits(100, 20_000, 120_000, 1, 24),
        checkpoint_store=queue,
    )
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-key")

    result = await runner.review(request)

    assert result.gate_status == "passed"
    assert model.review_calls == 1
    assert model.turn_calls == 0
    report = gitlab.published[-1][1]
    assert "findings=0" in report
    assert "evidence=not_applicable" in report
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["model_calls"] == 1
    assert saved["agent_calls"] == {}
    assert saved["channel_calls"][0]["stage"] == "initial"
    assert saved["evidence_refs"] == []
    assert len(saved["evidence_metadata"]) == 1

    # 成功批次恢复不发起任何模型请求。
    assert (await runner.review(request)).gate_status == "passed"
    assert model.review_calls == 1
    assert model.turn_calls == 0


def _exclude_all(prompt, messages):
    del messages
    return end_turn(
        {
            "summary": "复核完成。",
            "findings": [],
            "context_checks": [],
            "candidate_decisions": [
                {
                    "candidate_id": item["candidate_id"],
                    "decision": "exclude",
                    "evidence_ids": [prompt["diff_evidence"][0]["evidence_id"]],
                    "context_check_ids": [],
                }
                for item in prompt["candidate_review"]
            ],
        }
    )


@pytest.mark.parametrize("confidence", [0.6, 0.65, 0.79])
async def test_hybrid_stage_two_accepts_candidates_at_or_above_decoupled_threshold(confidence):
    gitlab = HybridGitLab()
    model = StageTwoModel([finding(confidence=confidence)], _exclude_all)

    result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "passed"
    assert model.review_calls == 1
    assert model.turn_calls == 1
    assert "findings=0" in gitlab.published[-1][1]


async def test_hybrid_low_confidence_candidate_promoted_after_partial_source_read(tmp_path):
    database = tmp_path / "hybrid-promote.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab(source="line1\nline2\nline3\nline4\n")
    model = StageTwoModel(
        [finding(confidence=0.65)],
        keep_with_evidence(),
        read_path="caller.ts",
        read_lines=(1, 2),
    )

    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-key")
    )

    assert result.gate_status == "conditional"
    report = gitlab.published[-1][1]
    assert "后台等待没有处理拒绝" in report
    saved = checkpoint(database)
    assert [item["confidence"] for item in saved["findings"]] == [0.8]
    source_records = [
        value
        for identity, value in saved["evidence_metadata"].items()
        if identity.startswith("source:")
    ]
    assert source_records
    assert all(not record["complete_file"] for record in source_records)
    assert "semantic_incomplete" not in saved


async def test_hybrid_low_confidence_candidate_without_source_evidence_is_incomplete():
    gitlab = HybridGitLab()
    model = StageTwoModel([finding(confidence=0.65)], keep_with_evidence())

    result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    report = gitlab.published[-1][1]
    assert result.gate_status == "error"
    assert "## AI Review · ⚠️ 存在未核实候选" in report
    assert "审查中断" not in report
    assert "reason=semantic_incomplete" in report
    assert "本次结果仍阻断合并" in report
    assert "候选未核实" in report
    assert "findings=0" in report
    assert "后台等待没有处理拒绝" not in report


async def test_hybrid_stage_one_logs_only_safe_candidate_counts(caplog):
    caplog.set_level(logging.INFO, logger="ai_reviewer.review")
    gitlab = HybridGitLab()
    model = StageTwoModel(
        [
            finding(confidence=0.95),
            finding(confidence=0.65),
            finding(confidence=0.59),
        ],
        _exclude_all,
    )

    await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    records = [
        record
        for record in caplog.records
        if hasattr(record, "review_diagnostic")
        and "stage1_raw_findings" in record.review_diagnostic
    ]
    assert len(records) == 1
    diagnostic = records[0].review_diagnostic
    assert diagnostic["stage1_raw_findings"] == 3
    assert diagnostic["stage1_candidates"] == 2
    assert diagnostic["stage1_filtered_below_threshold"] == 1
    message = records[0].getMessage()
    for unsafe in ("后台等待没有处理拒绝", "caller.ts", "candidate:"):
        assert unsafe not in message


async def test_stage_two_final_round_disables_tools_and_marks_budget_failure(tmp_path):
    from ai_reviewer.model import model_call_context

    class FinalRoundModel:
        def __init__(self):
            self.turn_calls = 0
            self.allow_tools = []
            self.messages = []

        async def review(self, prompt):
            del prompt
            return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            self.allow_tools.append(model_call_context.get()["allow_tools"])
            self.messages.append(json.loads(json.dumps(messages)))
            return tool_turn(
                f"read-{self.turn_calls}",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
            )

    database = tmp_path / "stage-two-budget.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = FinalRoundModel()
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="stage-two-budget"))

    assert result.gate_status == "error"
    assert model.turn_calls == 6
    assert model.allow_tools == [True, True, True, True, True, False]
    last_result = json.loads(model.messages[5][-1]["content"][0]["content"])
    completion = last_result["evidence_completion"]
    assert completion["remaining_turns"] == 1
    assert "下一轮为最后 1 轮，不再允许调用工具" in completion["instruction"]
    report = gitlab.published[-1][1]
    assert "agent_stage_budget" in report
    assert "`agent_stage_budget` × 1" in report  # noqa: RUF001
    assert "语义复核首次通过" not in report
    assert "渠道请求失败" not in report
    assert "| 异常记录 |" in report
    saved = checkpoint(database)
    budget_errors = [
        call
        for call in saved["channel_calls"]
        if call.get("stage") == "semantic"
        and call.get("batch") == 0
        and call.get("error_code") == "agent_stage_budget"
    ]
    assert len(budget_errors) == 1


async def test_inner_evidence_error_marks_last_call_once(tmp_path):
    source_ids: list[str] = []

    def finalize(prompt, messages):
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        ids = tool_result_ids(messages)
        if ids:
            source_ids.append(ids[0])
        source_id = source_ids[0]
        check_id = "check:" + "f" * 12
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [
                    {
                        "check_id": check_id,
                        "check_type": "implementation",
                        "scope": "caller.ts",
                        "status": "incomplete",
                        "evidence_ids": [source_id],
                    }
                ],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id, source_id],
                        "context_check_ids": [check_id],
                    }
                ],
            }
        )

    database = tmp_path / "inner-evidence-once.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = StageTwoModel([finding()], finalize, read_path="caller.ts", read_lines=(1, 2))
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="inner-evidence-once"))

    assert result.gate_status == "error"
    # 第 2 轮关系纠偏后仍违规，终态失败只标记最后一次模型调用。
    assert model.turn_calls == 3
    report = gitlab.published[-1][1]
    assert "`evidence_incomplete` × 1" in report  # noqa: RUF001
    saved = checkpoint(database)
    marked = [
        call
        for call in saved["channel_calls"]
        if call.get("stage") == "semantic"
        and call.get("batch") == 0
        and call.get("error_code") == "evidence_incomplete"
    ]
    assert len(marked) == 1


async def test_retry_without_new_semantic_calls_keeps_restored_channel_calls(tmp_path):
    class AlwaysToolModel:
        def __init__(self):
            self.review_calls = 0
            self.turn_calls = 0

        async def review(self, prompt):
            del prompt
            self.review_calls += 1
            return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            del messages, tools
            self.turn_calls += 1
            return tool_turn(
                f"read-{self.turn_calls}",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
            )

    database = tmp_path / "no-new-semantic.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = AlwaysToolModel()
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    first = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="no-new-semantic"))

    assert first.gate_status == "error"
    assert model.turn_calls == 6
    before = checkpoint(database)
    assert before["agent_calls"]["semantic"] == 6
    semantic_before = [
        json.loads(json.dumps(call))
        for call in before["channel_calls"]
        if call.get("stage") == "semantic"
    ]
    assert len(semantic_before) == 6
    assert sum(call.get("error_code") == "agent_stage_budget" for call in semantic_before) == 1

    second = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="no-new-semantic"))

    assert second.gate_status == "error"
    assert model.review_calls == 2
    assert model.turn_calls == 6
    after = checkpoint(database)
    semantic_after = [call for call in after["channel_calls"] if call.get("stage") == "semantic"]
    assert semantic_after == semantic_before
    assert sum(call.get("error_code") == "agent_stage_budget" for call in semantic_after) == 1


async def test_hybrid_stage_two_keep_cites_diff_and_read_source(tmp_path):
    database = tmp_path / "hybrid-keep.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = StageTwoModel([finding()], keep_with_evidence(), read_path="caller.ts")
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-key"))

    assert result.gate_status == "conditional"
    assert model.review_calls == 1
    assert model.turn_calls == 2
    report = gitlab.published[-1][1]
    assert "不构成全仓库正确性证明" not in report
    assert "evidence=complete" in report
    assert "补读 1 个关联文件" in report
    saved = checkpoint(database)
    assert saved["agent_calls"] == {"semantic": 2, "tool_read_file": 1}
    assert saved["evidence_files"] == [[HEAD, "caller.ts"]]
    assert [call["stage"] for call in saved["channel_calls"]] == [
        "initial",
        "semantic",
        "semantic",
    ]
    assert any(identity.startswith("source:") for identity in saved["evidence_metadata"])
    assert "def f()" not in json.dumps(saved)

    request = ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-key")
    assert (await runner.review(request)).gate_status == "conditional"
    assert (model.review_calls, model.turn_calls) == (1, 2)


@pytest.mark.parametrize(
    ("decision", "expected_status", "expected_report"),
    [
        ("exclude", "passed", "findings=0"),
        ("incomplete", "error", "候选未核实"),
    ],
)
async def test_hybrid_stage_two_exclude_and_incomplete_decisions(
    decision, expected_status, expected_report
):
    def finalize(prompt, messages):
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": decision,
                        "evidence_ids": [prompt["diff_evidence"][0]["evidence_id"]],
                        "context_check_ids": [],
                    }
                ],
            }
        )

    gitlab = HybridGitLab()
    result = await coordinator(gitlab, StageTwoModel([finding()], finalize)).review(
        ReviewRequest(7, 3, HEAD)
    )

    assert result.gate_status == expected_status
    assert expected_report in gitlab.published[-1][1]


@pytest.mark.parametrize(
    ("read_source", "expected_evidence"),
    [(False, "none"), (True, "partial")],
)
async def test_hybrid_incomplete_candidate_evidence_status_survives_restore(
    tmp_path, read_source, expected_evidence
):
    def finalize(prompt, messages):
        source_ids = tool_result_ids(messages) if len(messages) > 1 else []
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "incomplete",
                        "evidence_ids": [
                            prompt["diff_evidence"][0]["evidence_id"],
                            *source_ids,
                        ],
                        "context_check_ids": [],
                    }
                ],
            }
        )

    database = tmp_path / f"hybrid-incomplete-{read_source}.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = StageTwoModel(
        [finding()],
        finalize,
        read_path="caller.ts" if read_source else None,
    )
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-key")

    assert (await runner.review(request)).gate_status == "error"
    assert f"evidence={expected_evidence}" in gitlab.published[-1][1]
    assert model.review_calls == 1
    turn_calls = model.turn_calls

    assert (await runner.review(request)).gate_status == "error"
    assert f"evidence={expected_evidence}" in gitlab.published[-1][1]
    assert model.review_calls == 1
    assert model.turn_calls == turn_calls


@pytest.mark.parametrize("defect", ["findings", "unknown", "missing"])
async def test_hybrid_stage_two_rejects_nonempty_or_mismatched_candidates(defect):
    def finalize(prompt, messages):
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        findings = []
        decisions = []
        if defect == "findings":
            findings = [{**finding(), "evidence_ids": [diff_id], "context_check_ids": []}]
        elif defect == "unknown":
            decisions = [
                {
                    "candidate_id": "candidate:" + "f" * 24,
                    "decision": "keep",
                    "evidence_ids": [diff_id],
                    "context_check_ids": [],
                }
            ]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": findings,
                "context_checks": [],
                "candidate_decisions": decisions,
            }
        )

    gitlab = HybridGitLab()
    result = await coordinator(gitlab, StageTwoModel([finding()], finalize)).review(
        ReviewRequest(7, 3, HEAD)
    )

    assert result.gate_status == "error"
    assert "模型复核结果校验未通过" in gitlab.published[-1][1]


@pytest.mark.parametrize("with_check", [True, False])
async def test_hybrid_absence_claim_requires_complete_implementation_check(tmp_path, with_check):
    def implementation_check(source_id):
        return {
            "check_id": "check:" + "a" * 12,
            "check_type": "implementation",
            "scope": "caller.ts",
            "status": "complete",
            "evidence_ids": [source_id],
        }

    database = tmp_path / f"absence-implementation-{with_check}.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab(source="def f():\n    return 1\n")
    model = StageTwoModel(
        [finding(title="缺少实现", body="whenInitialized 没有返回初始化结果。")],
        keep_with_evidence(implementation_check if with_check else None),
        read_path="caller.ts",
        read_lines=(1, 3),
    )
    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="absence-implementation")
    )

    saved = checkpoint(database)
    marked = [
        call
        for call in saved["channel_calls"]
        if call.get("error_code") == "context_check_required"
    ]
    if with_check:
        assert result.gate_status == "conditional"
        assert saved["status"] == "succeeded"
        assert marked == []
    else:
        assert result.gate_status == "error"
        assert "候选未核实" in gitlab.published[-1][1]
        assert saved["status"] == "succeeded"
        assert saved["semantic_incomplete"]
        assert marked == []


async def test_hybrid_incomplete_candidate_exclusively_owns_incomplete_context_check(caplog):
    check_id = "check:" + "a" * 12
    isolated = finding(title="候选 A 仍需核对", body="该候选仍需核对调用方实现。")
    reviewed = finding(title="后台等待没有处理拒绝")

    def finalize(prompt, messages):
        del messages
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        decisions = []
        for item in prompt["candidate_review"]:
            if item["finding"]["title"] == isolated["title"]:
                decisions.append(
                    {
                        "candidate_id": item["candidate_id"],
                        "decision": "incomplete",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [check_id],
                    }
                )
            else:
                decisions.append(
                    {
                        "candidate_id": item["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                )
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [
                    {
                        "check_id": check_id,
                        "check_type": "implementation",
                        "scope": "caller.ts",
                        "status": "incomplete",
                        "evidence_ids": [diff_id],
                    }
                ],
                "candidate_decisions": decisions,
            }
        )

    gitlab = HybridGitLab()
    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, StageTwoModel([isolated, reviewed], finalize)).review(
            ReviewRequest(7, 3, HEAD)
        )

    assert result.gate_status == "error"
    report = gitlab.published[-1][1]
    assert "候选未核实" in report
    assert "findings=1" in report
    assert reviewed["title"] in report
    assert isolated["title"] not in report
    assert not [
        record
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "evidence_incomplete"
    ]


@pytest.mark.parametrize("decision", ["keep", "exclude"])
async def test_hybrid_reviewed_candidate_cannot_cite_incomplete_context_check(decision, caplog):
    check_id = "check:" + "b" * 12

    def finalize(prompt, messages):
        del messages
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [
                    {
                        "check_id": check_id,
                        "check_type": "implementation",
                        "scope": "caller.ts",
                        "status": "incomplete",
                        "evidence_ids": [diff_id],
                    }
                ],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": decision,
                        "evidence_ids": [diff_id],
                        "context_check_ids": [check_id],
                    }
                ],
            }
        )

    gitlab = HybridGitLab()
    model = StageTwoModel([finding()], finalize)
    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "error"
    # 关系违规只纠偏 1 次：第 1 次违规回传安全反馈，第 2 次仍违规则立刻失败关闭。
    assert model.turn_calls == 2
    assert_terminal_evidence_diagnostic(
        caplog,
        {
            "source": "context_check_status",
            "incomplete_check_count": 1,
            "unreferenced_incomplete_count": 0,
            "non_incomplete_reference_count": 1,
        },
    )


async def test_hybrid_unreferenced_incomplete_context_check_fails_closed(caplog):
    check_id = "check:" + "c" * 12

    def finalize(prompt, messages):
        del messages
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [
                    {
                        "check_id": check_id,
                        "check_type": "implementation",
                        "scope": "caller.ts",
                        "status": "incomplete",
                        "evidence_ids": [diff_id],
                    }
                ],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                ],
            }
        )

    gitlab = HybridGitLab()
    model = StageTwoModel([finding()], finalize)
    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "error"
    assert model.turn_calls == 2
    assert_terminal_evidence_diagnostic(
        caplog,
        {
            "source": "context_check_status",
            "incomplete_check_count": 1,
            "unreferenced_incomplete_count": 1,
            "non_incomplete_reference_count": 0,
        },
    )


async def test_hybrid_incomplete_context_check_relationship_recovers_in_early_round(caplog):
    check_id = "check:" + "e" * 12
    isolated = finding(title="候选 A 仍需核对", body="该候选仍需核对调用方实现。")
    reviewed = finding(title="后台等待没有处理拒绝")
    feedback = {}

    def finalize(prompt, messages):
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        retried = len(messages) > 1
        if retried:
            feedback.update(json.loads(messages[-1]["content"]))
        decisions = []
        for item in prompt["candidate_review"]:
            if item["finding"]["title"] == isolated["title"]:
                decisions.append(
                    {
                        "candidate_id": item["candidate_id"],
                        "decision": "incomplete",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [check_id] if retried else [],
                    }
                )
            else:
                decisions.append(
                    {
                        "candidate_id": item["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                )
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [
                    {
                        "check_id": check_id,
                        "check_type": "implementation",
                        "scope": "caller.ts",
                        "status": "incomplete",
                        "evidence_ids": [diff_id],
                    }
                ],
                "candidate_decisions": decisions,
            }
        )

    gitlab = HybridGitLab()
    model = StageTwoModel([isolated, reviewed], finalize)
    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert model.turn_calls == 2
    assert result.gate_status == "error"
    report = gitlab.published[-1][1]
    assert "候选未核实" in report
    assert reviewed["title"] in report
    assert isolated["title"] not in report
    assert set(feedback) == {
        "validation_error",
        "evidence_diagnostics",
        "missing",
        "unread_groups",
        "pending_directory_pages",
        "instruction",
    }
    assert feedback["validation_error"] == "evidence_incomplete"
    assert feedback["evidence_diagnostics"] == {
        "source": "context_check_status",
        "incomplete_check_count": 1,
        "unreferenced_incomplete_count": 1,
        "non_incomplete_reference_count": 0,
    }
    instruction = feedback["instruction"]
    assert 'status="incomplete"' in instruction
    assert 'decision="incomplete"' in instruction
    assert "keep/exclude" in instruction
    assert "仍可调用只读工具" in instruction
    assert "不再允许调用工具" not in instruction
    assert not [
        record
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "evidence_incomplete"
        and "round" not in record.review_diagnostic
    ]


class ContextCheckStatusFifthRoundModel:
    def __init__(self):
        self.turn_calls = 0
        self.allow_tools = []
        self.feedback = None

    async def review(self, prompt):
        del prompt
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.allow_tools.append(model_call_context.get()["allow_tools"])
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        if self.turn_calls <= 4:
            return tool_turn(
                f"read-{self.turn_calls}",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 2},
            )
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        decisions = [
            {
                "candidate_id": item["candidate_id"],
                "decision": "exclude",
                "evidence_ids": [diff_id],
                "context_check_ids": [],
            }
            for item in prompt["candidate_review"]
        ]
        if self.turn_calls == 5:
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [],
                    "context_checks": [
                        {
                            "check_id": "check:" + "e" * 12,
                            "check_type": "implementation",
                            "scope": "caller.ts",
                            "status": "incomplete",
                            "evidence_ids": [diff_id],
                        }
                    ],
                    "candidate_decisions": decisions,
                }
            )
        self.feedback = json.loads(messages[-1]["content"])
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": decisions,
            }
        )


async def test_hybrid_fifth_round_incomplete_context_check_recovers_into_final_round(caplog):
    gitlab = HybridGitLab()
    model = ContextCheckStatusFifthRoundModel()
    request = ReviewRequest(7, 3, HEAD)
    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, model).review(request)

    assert result.gate_status == "passed"
    assert model.turn_calls == 6
    assert model.allow_tools == [True, True, True, True, True, False]
    assert sum(1 for call in request.channel_calls if call["stage"] == "semantic") == 6
    assert all(call["error_code"] is None for call in request.channel_calls)
    feedback = model.feedback
    assert feedback["validation_error"] == "evidence_incomplete"
    assert feedback["evidence_diagnostics"] == {
        "source": "context_check_status",
        "incomplete_check_count": 1,
        "unreferenced_incomplete_count": 1,
        "non_incomplete_reference_count": 0,
    }
    instruction = feedback["instruction"]
    assert "下一轮为最后 1 轮" in instruction
    assert "不再允许调用工具" in instruction
    assert "纯 JSON 对象" in instruction
    assert "Markdown 代码块" in instruction
    assert 'status="incomplete"' in instruction
    assert "findings 必须为空数组 []" in instruction
    assert "candidate_decisions" in instruction
    assert "仍可调用只读工具" not in instruction
    assert not [
        record
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "evidence_incomplete"
        and "round" not in record.review_diagnostic
    ]


async def test_hybrid_context_check_unknown_evidence_id_fails_closed(caplog):
    check_id = "check:" + "d" * 12

    def finalize(prompt, messages):
        del messages
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [
                    {
                        "check_id": check_id,
                        "check_type": "implementation",
                        "scope": "caller.ts",
                        "status": "complete",
                        "evidence_ids": ["source:" + "f" * 24],
                    }
                ],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [check_id],
                    }
                ],
            }
        )

    gitlab = HybridGitLab()
    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, StageTwoModel([finding()], finalize)).review(
            ReviewRequest(7, 3, HEAD)
        )

    assert result.gate_status == "error"
    assert_terminal_evidence_diagnostic(
        caplog,
        {
            "source": "context_check_reference",
            "invalid_check_count": 1,
            "invalid_count": 1,
            "unknown_count": 1,
            "format_invalid_count": 0,
            "prefix_counts": {"diff": 0, "source": 1, "locator": 0, "other": 0},
        },
    )


async def test_hybrid_pending_pages_fails_closed_with_safe_diagnostic(caplog):
    class PendingPageGitLab(HybridGitLab):
        async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
            del project_id, path, ref, recursive
            return RepositoryPage((), 2 if page == 1 else None)

    class PendingPageModel:
        def __init__(self):
            self.turn_calls = 0

        async def review(self, prompt):
            del prompt
            return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            if self.turn_calls < 4:
                return tool_turn(
                    f"read-{self.turn_calls}",
                    "read_file",
                    {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
                )
            if self.turn_calls == 4:
                return tool_turn(
                    "list-page",
                    "list_files",
                    {"side": "head", "path": "src", "page": 1},
                )
            prompt = json.loads(messages[0]["content"])
            return _exclude_all(prompt, messages)

    gitlab = PendingPageGitLab()
    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, PendingPageModel()).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "error"
    assert_terminal_evidence_diagnostic(
        caplog,
        {
            "source": "pending_pages",
            "reasons": ["locator_pages_incomplete"],
            "unread_groups": [],
            "pending_pages": True,
        },
        error_code="evidence_page_incomplete",
    )


@pytest.mark.parametrize("decision", ["keep", "exclude"])
async def test_hybrid_missing_claim_without_context_check_fails_closed(decision, caplog):
    def finalize(prompt, messages):
        del messages
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": decision,
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                ],
            }
        )

    missing = finding(
        title="缺少实现",
        body="whenInitialized 没有返回初始化结果。",
    )
    gitlab = HybridGitLab()
    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, StageTwoModel([missing], finalize)).review(
            ReviewRequest(7, 3, HEAD)
        )

    assert result.gate_status == "error"
    expected_code = "context_check_required" if decision == "keep" else "evidence_incomplete"
    expected_diagnostics = (
        {"source": "context_check_required", "check_type": "implementation"}
        if decision == "keep"
        else {
            "source": "absence_claim_unverified",
            "check_type": "implementation",
            "reason": "source_evidence_missing",
        }
    )
    records = [
        record.review_diagnostic
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == expected_code
        and record.review_diagnostic.get("round") == MAX_SEMANTIC_STAGE_TURNS
    ]
    assert len(records) == 1
    assert records[0]["evidence_diagnostics"] == expected_diagnostics
    assert "候选未核实" in gitlab.published[-1][1]


@pytest.mark.parametrize("decision", ["keep", "exclude"])
async def test_hybrid_missing_claim_without_complete_file_fails_closed(tmp_path, decision, caplog):
    check_id = "check:" + "e" * 12

    def finalize(prompt, messages):
        del messages
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [
                    {
                        "check_id": check_id,
                        "check_type": "implementation",
                        "scope": "caller.ts",
                        "status": "complete",
                        "evidence_ids": [diff_id],
                    }
                ],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": decision,
                        "evidence_ids": [diff_id],
                        "context_check_ids": [check_id],
                    }
                ],
            }
        )

    missing = finding(
        title="缺少实现",
        body="whenInitialized 没有返回初始化结果。",
    )
    database = tmp_path / f"missing-complete-file-{decision}.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    with caplog.at_level(logging.INFO):
        result = await coordinator(
            gitlab, StageTwoModel([missing], finalize), checkpoint_store=queue
        ).review(ReviewRequest(7, 3, HEAD, checkpoint_key="missing-complete-file"))

    assert result.gate_status == "error"
    expected_reason = "complete_file_missing" if decision == "keep" else "source_evidence_missing"
    records = [
        record.review_diagnostic
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "evidence_incomplete"
        and record.review_diagnostic.get("round") == MAX_SEMANTIC_STAGE_TURNS
    ]
    assert len(records) == 1
    assert records[0]["evidence_diagnostics"] == {
        "source": "absence_claim_unverified",
        "check_type": "implementation",
        "reason": expected_reason,
    }
    assert "候选未核实" in gitlab.published[-1][1]
    saved = checkpoint(database)
    marked = [
        call
        for call in saved["channel_calls"]
        if call.get("stage") == "semantic"
        and call.get("batch") == 0
        and call.get("error_code") == "evidence_incomplete"
    ]
    assert marked == []


async def test_hybrid_complete_directory_without_complete_read_still_fails_absence_claim(
    tmp_path, caplog
):
    class DirectoryCallerGitLab(HybridGitLab):
        async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
            del project_id, path, ref, page, recursive
            return RepositoryPage(({"path": "caller.ts", "type": "blob"},), None)

    check_id = "check:" + "c" * 12

    class PartialReadModel:
        def __init__(self):
            self.turn_calls = 0
            self.source_id = None

        async def review(self, prompt):
            del prompt
            return json.dumps(
                {
                    "summary": "初审摘要。",
                    "findings": [
                        finding(
                            title="缺少实现",
                            body="whenInitialized 没有返回初始化结果。",
                        )
                    ],
                }
            )

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            prompt = json.loads(messages[0]["content"])
            if self.turn_calls == 1:
                return multi_tool_turn(
                    [
                        (
                            "list-src",
                            "list_files",
                            {"side": "head", "path": "src", "page": 1},
                        ),
                        (
                            "partial-read",
                            "read_file",
                            {
                                "side": "head",
                                "path": "caller.ts",
                                "start_line": 1,
                                "end_line": 1,
                            },
                        ),
                    ]
                )
            if self.source_id is None:
                results = [json.loads(block["content"]) for block in messages[-1]["content"]]
                self.source_id = next(
                    item["evidence_id"] for item in results if "complete_file" in item
                )
            source_id = self.source_id
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [],
                    "context_checks": [
                        {
                            "check_id": check_id,
                            "check_type": "implementation",
                            "scope": "caller.ts",
                            "status": "complete",
                            "evidence_ids": [source_id],
                        }
                    ],
                    "candidate_decisions": [
                        {
                            "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                            "decision": "keep",
                            "evidence_ids": [diff_id, source_id],
                            "context_check_ids": [check_id],
                        }
                    ],
                }
            )

    gitlab = DirectoryCallerGitLab(sources={"caller.ts": "value = 1\nreturn value\n"})
    model = PartialReadModel()
    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "error"
    assert model.turn_calls == MAX_SEMANTIC_STAGE_TURNS
    records = [
        record.review_diagnostic
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "evidence_incomplete"
        and record.review_diagnostic.get("round") == MAX_SEMANTIC_STAGE_TURNS
    ]
    assert len(records) == 1
    assert records[0]["evidence_diagnostics"] == {
        "source": "absence_claim_unverified",
        "check_type": "implementation",
        "reason": "complete_file_missing",
    }
    assert "候选未核实" in gitlab.published[-1][1]


async def test_hybrid_implementation_exclude_accepts_partial_cross_file_same_sha_source(
    tmp_path,
):
    class ExcludeModel:
        def __init__(self):
            self.turn_calls = 0

        async def review(self, prompt):
            del prompt
            return json.dumps(
                {
                    "summary": "初审摘要。",
                    "findings": [
                        finding(
                            title="缺少实现",
                            body="whenInitialized 没有返回初始化结果。",
                        )
                    ],
                }
            )

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            prompt = json.loads(messages[0]["content"])
            if self.turn_calls == 1:
                return tool_turn(
                    "read-counter",
                    "read_file",
                    {
                        "side": "head",
                        "path": "src/helper.ts",
                        "start_line": 1,
                        "end_line": 1,
                    },
                )
            source_id = tool_result_ids(messages)[0]
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [],
                    "context_checks": [],
                    "candidate_decisions": [
                        {
                            "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                            "decision": "exclude",
                            "evidence_ids": [diff_id, source_id],
                            "context_check_ids": [],
                        }
                    ],
                }
            )

    database = tmp_path / "cross-file-exclude.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab(sources={"src/helper.ts": "def helper():\n    return 1\n"})
    result = await coordinator(gitlab, ExcludeModel(), checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="cross-file-exclude")
    )

    assert result.gate_status == "passed"
    assert "findings=0" in gitlab.published[-1][1]
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert "semantic_incomplete" not in saved
    source_records = [
        value
        for identity, value in saved["evidence_metadata"].items()
        if identity.startswith("source:")
    ]
    assert len(source_records) == 1
    assert source_records[0]["path"] == "src/helper.ts"
    assert source_records[0]["sha"] == HEAD
    assert source_records[0]["complete_file"] is False


def test_hybrid_implementation_exclude_requires_same_sha_source_counterevidence():
    finding = Finding(
        severity="P2",
        path="caller.ts",
        line=1,
        line_type="deleted",
        title="缺少实现",
        body="whenInitialized 缺少实现。",
        confidence=0.95,
    )
    decision = AgentCandidateDecision(
        candidate_id="candidate:" + "a" * 24,
        decision="exclude",
        evidence_ids=["source:x"],
        context_check_ids=[],
    )
    records = {
        "source:x": {
            "status": "ok",
            "sha": HEAD,
            "path": "caller.ts",
            "start_line": 1,
            "end_line": 1,
            "total_lines": 2,
            "complete_file": False,
            "truncated": True,
        }
    }

    with pytest.raises(EvidenceError) as error:
        _validate_absence_claim(
            finding,
            [],
            records,
            [],
            head_sha=HEAD,
            base_sha="b" * 40,
            manifest_complete=True,
            decision=decision,
        )

    assert error.value.error_code == "evidence_incomplete"
    assert error.value.evidence_diagnostics == {
        "source": "absence_claim_unverified",
        "check_type": "implementation",
        "reason": "source_evidence_missing",
    }


class AbsentCandidateIsolationModel:
    def __init__(self):
        self.turn_calls = 0
        self.source_id = None
        self.feedbacks = []

    async def review(self, prompt):
        del prompt
        return json.dumps(
            {
                "summary": "初审摘要。",
                "findings": [
                    finding(title="缺少实现", body="whenInitialized 缺少实现。"),
                    finding(),
                ],
            }
        )

    async def review_turn(self, messages, *, tools):
        del tools
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        if self.turn_calls == 1:
            return tool_turn(
                "read-source",
                "read_file",
                {
                    "side": "head",
                    "path": "caller.ts",
                    "start_line": 1,
                    "end_line": 2,
                },
            )
        content = messages[-1].get("content")
        if isinstance(content, list):
            for block in content:
                if block.get("type") != "tool_result":
                    continue
                result = json.loads(block["content"])
                if isinstance(result.get("evidence_id"), str):
                    self.source_id = result["evidence_id"]
        elif isinstance(content, str):
            feedback = json.loads(content)
            if "instruction" in feedback:
                self.feedbacks.append(feedback)
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        decisions = []
        for item in prompt["candidate_review"]:
            if item["finding"]["title"] == "缺少实现":
                decisions.append(
                    {
                        "candidate_id": item["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                )
            else:
                decisions.append(
                    {
                        "candidate_id": item["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id, self.source_id],
                        "context_check_ids": [],
                    }
                )
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": decisions,
            }
        )


async def test_hybrid_final_round_isolation_delivers_verified_candidates_and_reuses_checkpoint(
    tmp_path, caplog
):
    database = tmp_path / "final-isolation.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = AbsentCandidateIsolationModel()
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="final-isolation")

    with caplog.at_level(logging.INFO):
        result = await runner.review(request)

    assert result.gate_status == "error"
    report = gitlab.published[-1][1]
    assert "候选未核实" in report
    assert "findings=1" in report
    assert finding()["title"] in report
    assert "缺少实现" not in report
    assert model.turn_calls == MAX_SEMANTIC_STAGE_TURNS
    assert model.feedbacks
    assert "可单次读完或分多段连续/重叠读取" in model.feedbacks[0]["instruction"]
    final_instruction = model.feedbacks[-1]["instruction"]
    assert "下一轮禁止调用工具" in final_instruction
    assert "context_checks" in final_instruction
    assert "incomplete" in final_instruction
    assert "纯 JSON" in final_instruction
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert len(saved["semantic_incomplete"]) == 1
    assert saved["semantic_incomplete"][0]["path"] == "caller.ts"
    assert saved["evidence_completion"]["complete_read_paths"] == [[HEAD, "caller.ts"]]
    isolation_records = [
        record.review_diagnostic
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "context_check_required"
        and record.review_diagnostic.get("round") == MAX_SEMANTIC_STAGE_TURNS
    ]
    assert len(isolation_records) == 1

    reused = await runner.review(request)

    assert reused.gate_status == "error"
    assert "候选未核实" in gitlab.published[-1][1]
    assert "findings=1" in gitlab.published[-1][1]
    assert model.turn_calls == MAX_SEMANTIC_STAGE_TURNS


async def test_hybrid_final_isolation_does_not_bypass_pending_directory_gate(tmp_path, caplog):
    class PendingDirectoryGitLab(HybridGitLab):
        async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
            del project_id, path, ref, recursive
            return RepositoryPage(
                ({"path": "caller.ts", "type": "blob"},), 2 if page == 1 else None
            )

    class PendingModel:
        def __init__(self):
            self.turn_calls = 0

        async def review(self, prompt):
            del prompt
            return json.dumps(
                {
                    "summary": "初审摘要。",
                    "findings": [finding(title="缺少实现", body="whenInitialized 缺少实现。")],
                }
            )

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            prompt = json.loads(messages[0]["content"])
            if self.turn_calls == 1:
                return multi_tool_turn(
                    [
                        ("list-src", "list_files", {"side": "head", "path": "src", "page": 1}),
                        (
                            "read-source",
                            "read_file",
                            {
                                "side": "head",
                                "path": "caller.ts",
                                "start_line": 1,
                                "end_line": 2,
                            },
                        ),
                    ]
                )
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [],
                    "context_checks": [],
                    "candidate_decisions": [
                        {
                            "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                            "decision": "keep",
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                    ],
                }
            )

    database = tmp_path / "isolation-pending-pages.db"
    queue = SQLiteQueue(database)
    model = PendingModel()
    gitlab = PendingDirectoryGitLab()
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    with caplog.at_level(logging.INFO):
        result = await runner.review(
            ReviewRequest(7, 3, HEAD, checkpoint_key="isolation-pending-pages")
        )

    assert result.gate_status == "error"
    assert model.turn_calls == MAX_SEMANTIC_STAGE_TURNS
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "evidence_page_incomplete"
    assert "`evidence_page_incomplete`" in gitlab.published[-1][1]


@pytest.mark.parametrize(
    ("title", "body", "expected"),
    [
        ("缺少实现", "", "implementation"),
        ("", "没有实现对应逻辑", "implementation"),
        ("", "未实现校验", "implementation"),
        ("缺少定义", "", "implementation"),
        ("", "没有定义字段", "implementation"),
        ("", "该符号未定义", "implementation"),
        ("缺少注册", "", "implementation"),
        ("", "没有注册路由", "implementation"),
        ("", "未注册处理器", "implementation"),
        ("", "Missing Implementation for handler", "implementation"),
        ("", "not implemented in this module", "implementation"),
        ("", "handler remains unimplemented", "implementation"),
        ("", "missing definition of policy", "implementation"),
        ("", "field is not defined here", "implementation"),
        ("", "missing registration in registry", "implementation"),
        ("", "route is not registered", "implementation"),
        ("缺少返回", "没有返回请求 ID", None),
        ("", "未调用初始化函数", None),
        ("", "does not return request id", None),
        ("", "doesn't return request id", None),
        ("", "fails to return request id", None),
        ("", "value is not returned", None),
        ("", "never returns a value", None),
        ("", "函数返回 undefined", None),
        ("缺少迁移并缺少实现", "迁移未添加且未实现", "migration"),
    ],
)
def test_absence_claim_type_vocabulary(title, body, expected):
    candidate = Finding(
        severity="P2",
        path="caller.ts",
        line=1,
        line_type="added",
        title=title or "候选",
        body=body or "候选描述",
        confidence=0.95,
    )
    assert _absence_claim_type(candidate) == expected


def multi_tool_turn(tool_calls):
    blocks = []
    uses = []
    for tool_id, name, arguments in tool_calls:
        blocks.append({"type": "tool_use", "id": tool_id, "name": name, "input": arguments})
        uses.append(AgentToolCall(tool_id, name, arguments))
    return AgentTurn("", "tool_use", tuple(blocks), tuple(uses))


class MigrationModel:
    def __init__(self):
        self.turn_calls = 0

    async def review(self, prompt):
        return json.dumps(
            {
                "summary": "初审摘要。",
                "findings": [
                    {
                        **finding(
                            title="缺少迁移",
                            body="新增字段没有对应数据库迁移。",
                        ),
                        "path": "apps/core/models.py",
                    }
                ],
            }
        )

    async def review_turn(self, messages, *, tools):
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        if len(messages) == 1:
            # 初审 Finding 的 evidence_ids 在复核提示中并非必需；这里补齐
            # diff 证据引用后再发起工具调用。
            return multi_tool_turn(
                [
                    (
                        "read-model",
                        "read_file",
                        {
                            "side": "head",
                            "path": "apps/core/models.py",
                            "start_line": 1,
                            "end_line": 3,
                        },
                    ),
                    (
                        "list-head",
                        "list_files",
                        {
                            "side": "head",
                            "path": "apps/core/migrations",
                            "page": 1,
                            "recursive": True,
                        },
                    ),
                    (
                        "list-base",
                        "list_files",
                        {
                            "side": "base",
                            "path": "apps/core/migrations",
                            "page": 1,
                            "recursive": True,
                        },
                    ),
                ]
            )
        values = [
            json.loads(block["content"])
            for block in messages[-1]["content"]
            if block.get("type") == "tool_result"
        ]
        source_id = values[0]["evidence_id"]
        head_locator = values[1]["locator_id"]
        base_locator = values[2]["locator_id"]
        check_id = "check:" + "b" * 12
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [
                    {
                        "check_id": check_id,
                        "check_type": "migration",
                        "scope": "migration:apps/core/migrations",
                        "status": "complete",
                        "evidence_ids": [source_id, head_locator, base_locator],
                    }
                ],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [
                            prompt["diff_evidence"][0]["evidence_id"],
                            source_id,
                        ],
                        "context_check_ids": [check_id],
                    }
                ],
            }
        )


async def test_hybrid_migration_absence_requires_head_and_base_scans():
    diff = DiffFile("apps/core/models.py", "@@ -0,0 +1 @@\n+field = models.TextField()\n")
    gitlab = HybridGitLab(diffs=[diff], source="class Model:\n    field = None\n")
    model = MigrationModel()
    result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "conditional"
    assert model.turn_calls == 2
    assert "evidence=complete" in gitlab.published[-1][1]


async def test_stage_two_candidate_prompt_carries_absence_context_requirements():
    class CandidatePromptModel:
        def __init__(self):
            self.prompt = None

        async def review(self, prompt):
            del prompt
            return json.dumps(
                {
                    "summary": "初审摘要。",
                    "findings": [
                        finding(title="缺少实现", body="whenInitialized 没有返回初始化结果。"),
                        finding(title="缺少迁移", body="新增字段没有对应数据库迁移。"),
                        finding(),
                    ],
                }
            )

        async def review_turn(self, messages, *, tools):
            del tools
            self.prompt = json.loads(messages[0]["content"])
            diff_id = self.prompt["diff_evidence"][0]["evidence_id"]
            decisions = []
            for item in self.prompt["candidate_review"]:
                decision = "incomplete" if item["required_context_check"] is not None else "exclude"
                decisions.append(
                    {
                        "candidate_id": item["candidate_id"],
                        "decision": decision,
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                )
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [],
                    "context_checks": [],
                    "candidate_decisions": decisions,
                }
            )

    model = CandidatePromptModel()
    gitlab = HybridGitLab()
    result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "error"
    assert "候选未核实" in gitlab.published[-1][1]
    prompt = model.prompt
    required = {
        item["finding"]["title"]: item["required_context_check"]
        for item in prompt["candidate_review"]
    }
    assert required["缺少实现"] == "implementation"
    assert required["缺少迁移"] == "migration"
    assert required["后台等待没有处理拒绝"] is None
    task = prompt["task"]
    for fragment in (
        "required_context_check",
        "start_line=1",
        "end_line 覆盖到文件末尾",
        "不要传未定义的 complete_file 参数",
        "可单次读完或分多段连续/重叠读取",
        "合并覆盖完整行号区间",
        "complete_file=true 仅表示单次读完",
        "若裁定 exclude，不要求 context_check 或完整文件覆盖",
        "同候选文件所在侧 SHA 的真实 source: 反证",
        "跨文件符号定义",
        "新增行读 head",
        "删除行读 base",
        'scope="migration:<目录>"',
        "候选文件完整源码",
        "head/base 两侧完整递归目录扫描",
        "相关变更迁移文件全文",
        "翻完所有分页",
        'status="incomplete"',
        'decision="incomplete"',
        "keep 与 exclude 候选不得引用",
        "不得残留未被任何候选引用",
    ):
        assert fragment in task
    for fragment in (
        'status="incomplete"',
        'decision="incomplete"',
        "keep 与 exclude 不得引用未完成检查项",
        "不得残留未被任何候选引用的未完成检查项",
    ):
        assert fragment in _AGENT_SYSTEM_PROMPT
    assert "使用 complete_file=true" not in task
    assert "完整 read_file（complete_file=true）" not in task  # noqa: RUF001


class AbsenceRecoveryModel:
    def __init__(self):
        self.semantic_calls = 0
        self.feedback = []

    async def review(self, prompt):
        del prompt
        return json.dumps(
            {
                "summary": "初审摘要。",
                "findings": [
                    finding(title="缺少实现", body="whenInitialized 没有返回初始化结果。")
                ],
            }
        )

    async def review_turn(self, messages, *, tools):
        del tools
        self.semantic_calls += 1
        prompt = json.loads(messages[0]["content"])
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        if self.semantic_calls in {2, 3}:
            self.feedback.append(json.loads(messages[-1]["content"]))
        if self.semantic_calls <= 2:
            check_id = "check:" + "c" * 12
            checks = []
            if self.semantic_calls == 2:
                checks = [
                    {
                        "check_id": check_id,
                        "check_type": "implementation",
                        "scope": "caller.ts",
                        "status": "complete",
                        "evidence_ids": [diff_id],
                    }
                ]
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [],
                    "context_checks": checks,
                    "candidate_decisions": [
                        {
                            "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                            "decision": "keep",
                            "evidence_ids": [diff_id],
                            "context_check_ids": [check_id] if checks else [],
                        }
                    ],
                }
            )
        if self.semantic_calls == 3:
            return tool_turn(
                "read-complete",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 100},
            )
        check_id = "check:" + "d" * 12
        source_id = tool_result_ids(messages)[0]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [
                    {
                        "check_id": check_id,
                        "check_type": "implementation",
                        "scope": "caller.ts",
                        "status": "complete",
                        "evidence_ids": [source_id],
                    }
                ],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id, source_id],
                        "context_check_ids": [check_id],
                    }
                ],
            }
        )


async def test_stage_two_absence_feedback_recovers_with_complete_read(tmp_path):
    database = tmp_path / "absence-recovery.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = AbsenceRecoveryModel()
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="absence-recovery")

    result = await runner.review(request)

    assert result.gate_status == "conditional"
    assert model.semantic_calls == 4
    assert len(model.feedback) == 2
    first, second = model.feedback
    assert first["validation_error"] == "context_check_required"
    assert first["evidence_diagnostics"] == {
        "source": "context_check_required",
        "check_type": "implementation",
    }
    assert second["validation_error"] == "evidence_incomplete"
    assert second["evidence_diagnostics"] == {
        "source": "absence_claim_unverified",
        "check_type": "implementation",
        "reason": "complete_file_missing",
    }
    for feedback in model.feedback:
        assert {
            "validation_error",
            "evidence_diagnostics",
            "missing",
            "unread_groups",
            "pending_directory_pages",
            "instruction",
        } <= feedback.keys()
        instruction = feedback["instruction"]
        assert "start_line=1" in instruction
        assert "end_line 覆盖到文件末尾" in instruction
        assert "不要传未定义的 complete_file 参数" in instruction
        assert "可单次读完或分多段连续/重叠读取" in instruction
        assert "complete_file=true 仅表示单次读完" in instruction
        assert "若裁定 exclude，不要求 context_check 或完整文件覆盖" in instruction
        assert "同候选文件所在侧 SHA 的真实 source: 反证" in instruction
        assert "migration" in instruction
        assert "候选文件完整源码" in instruction
        assert 'scope="migration:<目录>"' in instruction
        assert "使用 complete_file=true" not in instruction
    assert all(call.get("error_code") is None for call in request.channel_calls)
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert all(call.get("error_code") is None for call in saved["channel_calls"])
    assert "evidence=complete" in gitlab.published[-1][1]


class AgentBudgetModel:
    def __init__(self, big1, big2, big1_lines, big2_lines):
        self.big1 = big1
        self.big2 = big2
        self.big1_lines = big1_lines
        self.big2_lines = big2_lines
        self.review_calls = 0
        self.turn_calls = 0

    async def review_turn(self, messages, *, tools):
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        if prompt["stage"] == "initial":
            if len(messages) == 1:
                return tool_turn(
                    "read-initial",
                    "read_file",
                    {
                        "side": "head",
                        "path": self.big1,
                        "start_line": 1,
                        "end_line": self.big1_lines,
                    },
                )
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            return end_turn(
                {
                    "summary": "初审。",
                    "findings": [{**finding(), "evidence_ids": [diff_id], "context_check_ids": []}],
                    "context_checks": [],
                    "candidate_decisions": [],
                }
            )
        if len(messages) == 1:
            return tool_turn(
                "read-semantic",
                "read_file",
                {
                    "side": "head",
                    "path": self.big2,
                    "start_line": 1,
                    "end_line": self.big2_lines,
                },
            )
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        source_id = tool_result_ids(messages)[0]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id, source_id],
                        "context_check_ids": [],
                    }
                ],
            }
        )


async def test_agent_initial_and_semantic_source_budget_reaches_exactly_120k(tmp_path):
    database = tmp_path / "agent-budget.db"
    queue = SQLiteQueue(database)
    big1, big2 = "big1.py", "big2.py"
    source1, lines1 = source_of_read_length(70_000, 4)
    source2, lines2 = source_of_read_length(50_000, 3)
    gitlab = HybridGitLab(sources={big1: source1, big2: source2})
    model = AgentBudgetModel(big1, big2, lines1, lines2)
    runner = coordinator(
        gitlab,
        model,
        mode="agent",
        limits=DiffLimits(100, 200_000, 120_000, 1, 24),
        checkpoint_store=queue,
    )
    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="agent-key"))

    assert result.gate_status == "conditional"
    assert model.turn_calls == 4
    saved = checkpoint(database)
    assert saved["context_chars"] == 120_000
    assert saved["evidence_files"] == [[HEAD, big1], [HEAD, big2]]


class FakeChannels:
    def __init__(self, reviewers):
        self.fingerprint = "fake-channel-policy"
        self.channels = [
            SimpleNamespace(
                settings=SimpleNamespace(
                    id=identity,
                    model=f"model-{identity}",
                    api_mode="claude_messages",
                ),
                reviewer=reviewer,
                fingerprint=f"fingerprint-{identity}",
            )
            for identity, reviewer in reviewers
        ]
        self.failures = []

    async def select(self, attempted, *, lease_guard=None):
        if lease_guard is not None:
            lease_guard()
        for index, channel in enumerate(self.channels):
            if channel.settings.id not in attempted:
                return SimpleNamespace(channel=channel, index=index, epoch=0)
        raise ModelChannelsUnavailable(0)

    async def is_bound_session_available(self, selected):
        return True

    def restore_calls(self, payload, batch_index, *, max_calls=None):
        return () if payload is None else None

    async def failed(self, selected, failure, *, lease_guard=None):
        if lease_guard is not None:
            lease_guard()
        self.failures.append((selected.channel.settings.id, failure.code))

    async def succeeded(self, selected, *, lease_guard=None):
        if lease_guard is not None:
            lease_guard()


class RotatingPrimary:
    def __init__(self, source_lines):
        self.source_lines = source_lines
        self.review_calls = 0
        self.calls = 0

    async def review(self, prompt):
        self.review_calls += 1
        return json.dumps({"summary": "初审。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        self.calls += 1
        prompt = json.loads(messages[0]["content"])
        if prompt["stage"] == "initial":
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            return end_turn(
                {
                    "summary": "初审。",
                    "findings": [{**finding(), "evidence_ids": [diff_id], "context_check_ids": []}],
                    "context_checks": [],
                    "candidate_decisions": [],
                }
            )
        if len(messages) == 1:
            return tool_turn(
                "read-big",
                "read_file",
                {
                    "side": "head",
                    "path": "big.py",
                    "start_line": 1,
                    "end_line": self.source_lines,
                },
            )
        raise httpx.ConnectError("channel down")


class RotatingSecondary:
    def __init__(self):
        self.calls = 0

    async def review_turn(self, messages, *, tools):
        self.calls += 1
        prompt = json.loads(messages[0]["content"])
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        source_id = prompt["source_evidence"][0]["evidence_id"]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id, source_id],
                        "context_check_ids": [],
                    }
                ],
            }
        )


async def test_channel_rotation_replays_source_evidence_without_double_counting():
    source, source_lines = source_of_read_length(70_000, 4)
    primary, secondary = RotatingPrimary(source_lines), RotatingSecondary()
    channels = FakeChannels((("primary", primary), ("backup", secondary)))
    gitlab = HybridGitLab(sources={"big.py": source})
    runner = coordinator(
        gitlab,
        object(),
        mode="agent",
        channels=channels,
    )

    result = await runner.review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "conditional"
    assert (primary.calls, secondary.calls) == (3, 1)
    assert channels.failures == [("primary", "transport")]
    report = gitlab.published[-1][1]
    assert "渠道轮换 1 次" in report
    assert "峰值" not in report


async def test_hybrid_context_budget_recovers_with_narrower_read_and_registers_source():
    source, source_lines = source_of_read_length(300_001, 16)
    gitlab = HybridGitLab(sources={"big.py": source})
    results = []

    class ShrinkBudgetModel:
        def __init__(self):
            self.turns = 0

        async def review(self, prompt):
            del prompt
            return json.dumps({"summary": "初审摘要。", "findings": [finding(confidence=0.75)]})

        async def review_turn(self, messages, *, tools):
            del tools
            self.turns += 1
            prompt = json.loads(messages[0]["content"])
            if self.turns == 1:
                return tool_turn(
                    "read-big",
                    "read_file",
                    {"side": "head", "path": "big.py", "start_line": 1, "end_line": source_lines},
                )
            result = json.loads(messages[-1]["content"][0]["content"])
            results.append(result)
            if result["status"] == "error":
                assert result["error_code"] == "evidence_context_budget"
                assert result["remaining_chars"] == MAX_CONTEXT_CHARS
                assert result["requested_chars"] > MAX_CONTEXT_CHARS
                assert result["file_total_lines"] == source_lines
                assert "content" not in result
                assert "evidence_id" not in result
                return tool_turn(
                    "read-small",
                    "read_file",
                    {"side": "head", "path": "big.py", "start_line": 1, "end_line": 5},
                )
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            decision = {
                "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                "decision": "keep",
                "evidence_ids": [diff_id, result["evidence_id"]],
            }
            return end_turn(
                {"summary": "复核完成。", "findings": [], "candidate_decisions": [decision]}
            )

    result = await coordinator(gitlab, ShrinkBudgetModel()).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "conditional"
    assert results[0]["status"] == "error"
    assert results[1]["status"] == "ok"
    assert results[1]["complete_file"] is False
    assert "evidence=complete" in gitlab.published[-1][1]


class RetryModel:
    def __init__(self, *, fail_semantic):
        self.fail_semantic = fail_semantic
        self.review_calls = 0
        self.turn_calls = 0

    async def review(self, prompt):
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        if self.fail_semantic and len(messages) == 1:
            return tool_turn(
                "read-source",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 2},
            )
        if self.fail_semantic:
            raise httpx.ConnectError("stage two transport failure")
        return keep_with_evidence()(prompt, messages)


async def test_hybrid_stage_two_transport_failure_retry_keeps_budget_and_files(tmp_path):
    database = tmp_path / "hybrid-retry.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    failing = RetryModel(fail_semantic=True)
    runner = coordinator(gitlab, failing, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-key")

    with pytest.raises(httpx.ConnectError):
        await runner.review(request)

    failed = checkpoint(database)
    assert failed["status"] == "failed"
    assert failed["model_calls"] == 3
    assert failed["agent_calls"] == {"semantic": 2, "tool_read_file": 1}
    assert failed["evidence_files"] == [[HEAD, "caller.ts"]]

    recovered = RetryModel(fail_semantic=False)
    result = await coordinator(gitlab, recovered, checkpoint_store=queue).review(request)

    assert result.gate_status == "conditional"
    assert (recovered.review_calls, recovered.turn_calls) == (1, 1)
    succeeded = checkpoint(database)
    assert succeeded["status"] == "succeeded"
    assert succeeded["model_calls"] == 5
    assert succeeded["evidence_files"] == [[HEAD, "caller.ts"]]


class FormatRetryModel:
    def __init__(self):
        self.calls = 0

    async def review(self, prompt):
        self.calls += 1
        if self.calls in {1, 3}:
            return "not-json"
        if self.calls == 2:
            raise httpx.ConnectError("first retry failed")
        if self.calls == 4:
            return json.dumps({"summary": "格式重试后通过。", "findings": []})
        raise AssertionError("unexpected model call")


async def test_hybrid_cross_retry_format_retry_checkpoint_restores(tmp_path):
    database = tmp_path / "hybrid-format-retry.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = FormatRetryModel()
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-key")

    with pytest.raises(httpx.ConnectError):
        await runner.review(request)

    failed = checkpoint(database)
    assert failed["status"] == "failed"
    assert failed["model_calls"] == 2
    assert [call["stage"] for call in failed["channel_calls"]] == [
        "initial",
        "format_retry",
    ]

    assert (await runner.review(request)).gate_status == "passed"
    succeeded = checkpoint(database)
    assert succeeded["status"] == "succeeded"
    assert succeeded["model_calls"] == 4
    assert [call["stage"] for call in succeeded["channel_calls"]] == [
        "initial",
        "format_retry",
        "initial",
        "format_retry",
    ]
    assert model.calls == 4

    assert (await runner.review(request)).gate_status == "passed"
    assert model.calls == 4


def channel_settings(monkeypatch, identity):
    env_name = identity.upper() + "_KEY"
    monkeypatch.setenv(env_name, "secret")
    return ModelChannelSettings(
        id=identity,
        base_url="https://relay.test/v1",
        api_key_env=env_name,
        model=f"model-{identity}",
        api_mode="claude_messages",
        max_output_tokens=1_000,
    )


class NoCandidateReviewer:
    def __init__(self):
        self.review_calls = 0

    async def review(self, prompt):
        self.review_calls += 1
        return json.dumps({"summary": "初审通过。", "findings": []})

    async def review_turn(self, messages, *, tools):
        raise AssertionError("no candidate review expected")


async def test_multichannel_hybrid_rotation_success_checkpoint_restores(tmp_path, monkeypatch):
    database = tmp_path / "hybrid-multichannel.db"
    queue = SQLiteQueue(database)
    source, source_lines = source_of_read_length(70_000, 4)
    primary = RotatingPrimary(source_lines)
    secondary = RotatingSecondary()
    channels = ModelChannels(
        (
            Channel(channel_settings(monkeypatch, "primary"), primary),
            Channel(channel_settings(monkeypatch, "backup"), secondary),
        )
    )
    gitlab = HybridGitLab(sources={"big.py": source})
    runner = coordinator(gitlab, object(), channels=channels, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-key")

    assert (await runner.review(request)).gate_status == "conditional"
    saved = checkpoint(database)
    assert saved["model_calls"] == 4
    assert [call["stage"] for call in saved["channel_calls"]] == [
        "initial",
        "semantic",
        "semantic",
        "semantic",
    ]

    assert (await runner.review(request)).gate_status == "conditional"
    assert (primary.review_calls, primary.calls, secondary.calls) == (1, 2, 1)


class MultichannelHybridCheckpoint:
    def __init__(self, database, queue, runner, gitlab, reviewer):
        self.database = database
        self.queue = queue
        self.runner = runner
        self.gitlab = gitlab
        self.reviewer = reviewer
        self.request = ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-key")

    async def create(self):
        if not self.gitlab.published:
            assert (await self.runner.review(self.request)).gate_status == "passed"
        return checkpoint(self.database)

    def mutate(self, mutate):
        with sqlite3.connect(self.database) as db:
            saved = json.loads(
                db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0]
            )
            mutate(saved)
            db.execute("UPDATE review_checkpoints SET result_json = ?", (json.dumps(saved),))

    async def review(self):
        return await self.runner.review(self.request)


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda saved: saved.pop("channel_calls"), "invalid_agent_checkpoint"),
        (
            lambda saved: (
                saved.__setitem__("model_calls", 4),
                saved["channel_calls"].extend(
                    [{**saved["channel_calls"][0], "stage": "format_retry"} for _ in range(3)]
                ),
            ),
            "invalid_agent_checkpoint",
        ),
        (
            lambda saved: saved["channel_calls"][0].__setitem__("error_code", "transport"),
            "invalid_agent_checkpoint",
        ),
        (
            lambda saved: (
                saved.__setitem__("model_calls", 25),
                saved["channel_calls"].extend([{**saved["channel_calls"][0]} for _ in range(24)]),
            ),
            "invalid_agent_checkpoint",
        ),
    ],
)
async def test_multichannel_hybrid_corrupted_checkpoint_is_rejected(
    tmp_path, monkeypatch, mutate, reason
):
    database = tmp_path / "hybrid-multichannel-corrupt.db"
    queue = SQLiteQueue(database)
    primary = NoCandidateReviewer()
    channels = ModelChannels(
        (
            Channel(channel_settings(monkeypatch, "primary"), primary),
            Channel(channel_settings(monkeypatch, "backup"), NoCandidateReviewer()),
        )
    )
    gitlab = HybridGitLab()
    runner = coordinator(gitlab, object(), channels=channels, checkpoint_store=queue)
    holder = MultichannelHybridCheckpoint(database, queue, runner, gitlab, primary)
    await holder.create()
    holder.mutate(mutate)

    result = await holder.review()

    assert result.gate_status == "error"
    assert "本次未审完" in gitlab.published[-1][1]
    assert primary.review_calls == 1


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ({"agent_calls": {"initial": 1}}, "invalid_agent_checkpoint"),
        ({"channel_calls[0].model": "other"}, "invalid_channel_checkpoint"),
        (
            {
                "model_calls": 2,
                "agent_calls": {"semantic": 0},
                "append_semantic": True,
            },
            "invalid_agent_checkpoint",
        ),
        ({"drop_channel_calls": True}, "invalid_agent_checkpoint"),
        ({"append_format_retries": 2}, "invalid_agent_checkpoint"),
        ({"fail_success_terminal": True}, "invalid_agent_checkpoint"),
        ({"append_extra_initial": 24}, "invalid_agent_checkpoint"),
    ],
)
async def test_hybrid_corrupted_checkpoint_is_rejected_without_model_calls(
    tmp_path, mutation, reason
):
    database = tmp_path / "hybrid-corrupt.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = InitialOnlyModel([])
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-key")
    assert (await runner.review(request)).gate_status == "passed"
    assert model.review_calls == 1

    with sqlite3.connect(database) as db:
        saved = json.loads(db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0])
        if "append_semantic" in mutation:
            saved["channel_calls"].append(
                {
                    **saved["channel_calls"][0],
                    "stage": "semantic",
                }
            )
            del mutation["append_semantic"]
        if "channel_calls[0].model" in mutation:
            saved["channel_calls"][0]["model"] = mutation["channel_calls[0].model"]
            del mutation["channel_calls[0].model"]
        if mutation.pop("drop_channel_calls", False):
            saved.pop("channel_calls", None)
        if count := mutation.pop("append_format_retries", 0):
            saved["channel_calls"].extend(
                {**saved["channel_calls"][0], "stage": "format_retry"} for _ in range(count)
            )
            saved["model_calls"] += count
        if mutation.pop("fail_success_terminal", False):
            saved["channel_calls"][-1]["error_code"] = "transport"
        if count := mutation.pop("append_extra_initial", 0):
            saved["channel_calls"].extend(
                {**saved["channel_calls"][0], "stage": "initial"} for _ in range(count)
            )
            saved["model_calls"] += count
        saved.update(mutation)
        db.execute("UPDATE review_checkpoints SET result_json = ?", (json.dumps(saved),))

    result = await runner.review(request)

    assert result.gate_status == "error"
    assert model.review_calls == 1


class SearchGitLab(HybridGitLab):
    async def search_repository_code(self, project_id, query, ref, *, page):
        return RepositoryPage(({"path": "src/service.py", "type": "blob"},), 2)


class StageTwoFailureThenEmptyModel:
    def __init__(self):
        self.a_initial_calls = 0
        self.a_semantic_calls = 0
        self.b_initial_calls = 0

    async def review(self, prompt):
        if '<file path="b.py">' in prompt:
            self.b_initial_calls += 1
            if self.b_initial_calls == 1:
                raise httpx.ConnectError("batch one down")
            return json.dumps({"summary": "批次 1。", "findings": []})
        self.a_initial_calls += 1
        if self.a_initial_calls == 1:
            return json.dumps(
                {
                    "summary": "批次 0 初审。",
                    "findings": [{**finding(), "path": "a.py"}],
                }
            )
        return json.dumps({"summary": "批次 0 空候选。", "findings": []})

    async def review_turn(self, messages, *, tools):
        self.a_semantic_calls += 1
        if self.a_semantic_calls == 1:
            return multi_tool_turn(
                [
                    (
                        "search-service",
                        "search_code",
                        {
                            "side": "head",
                            "query": "whenInitialized",
                            "page": 1,
                        },
                    ),
                    (
                        "read-service",
                        "read_file",
                        {
                            "side": "head",
                            "path": "src/service.py",
                            "start_line": 1,
                            "end_line": 2,
                        },
                    ),
                ]
            )
        raise httpx.ConnectError("stage two down")


class PeakCharsFailureModel:
    def __init__(self, paths):
        self.paths = paths
        self.retry = False
        self.turn_calls = 0
        self.review_calls = 0

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del messages, tools
        self.turn_calls += 1
        if not self.retry:
            if self.turn_calls == 1:
                return multi_tool_turn(
                    [
                        (
                            f"read-{index}",
                            "read_file",
                            {
                                "side": "head",
                                "path": path,
                                "start_line": 1,
                                "end_line": 1,
                            },
                        )
                        for index, path in enumerate(self.paths)
                    ]
                )
            raise httpx.ConnectError("stage two down")
        return tool_turn(
            f"invalid-{self.turn_calls}",
            "read_file",
            {"side": "head", "path": self.paths[0], "start_line": 2, "end_line": 1},
        )


async def test_failed_checkpoint_keeps_evidence_char_peak_on_retry(tmp_path):
    paths = [f"src/peak_{index}.py" for index in range(4)]
    sources = {path: source_of_read_length(5513, 1)[0] for path in paths}
    database = tmp_path / "peak-chars.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab(sources=sources)
    model = PeakCharsFailureModel(paths)
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="peak-chars")

    with pytest.raises(httpx.ConnectError):
        await runner.review(request)
    failed = checkpoint(database)
    assert failed["status"] == "failed"
    assert failed["evidence_files"] == [[HEAD, path] for path in paths]
    assert failed["context_chars"] == 22052

    model.retry = True
    result = await runner.review(request)

    assert result.gate_status == "error"
    report = gitlab.published[-1][1]
    assert "未能读全关联代码" in report
    assert "未能读全关联代码（已读 4 个文件）" in report  # noqa: RUF001
    assert "峰值" not in report
    assert "峰值 0 字符" not in report
    saved = checkpoint(database)
    assert saved["evidence_files"] == [[HEAD, path] for path in paths]
    assert saved["context_chars"] == 22052


async def test_hybrid_failed_stage_two_then_empty_candidates_restores_cleanly(tmp_path):
    database = tmp_path / "hybrid-empty-after-failure.db"
    queue = SQLiteQueue(database)
    model = StageTwoFailureThenEmptyModel()
    gitlab = SearchGitLab()
    runner = coordinator(
        gitlab,
        model,
        limits=DiffLimits(10, 20_000, 1_000, 2, 24),
        checkpoint_store=queue,
    )
    diffs = [
        DiffFile("a.py", "@@ -0,0 +1 @@\n+" + "a" * 800 + "\n"),
        DiffFile("b.py", "@@ -0,0 +1 @@\n+" + "b" * 800 + "\n"),
    ]
    gitlab.diffs = diffs
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-key")

    with pytest.raises(httpx.ConnectError):
        await runner.review(request)
    with pytest.raises(httpx.ConnectError):
        await runner.review(request)

    after_failure = checkpoints_by_batch(database)
    succeeded = after_failure[0]
    assert succeeded["status"] == "succeeded"
    assert after_failure[1]["status"] == "failed"
    assert succeeded["evidence_completion"]["locator_paths"] == []
    assert succeeded["evidence_completion"]["pending_pages"] == []
    assert [HEAD, "src/service.py"] in succeeded["evidence_files"]
    assert succeeded["context_chars"] > 0
    assert succeeded["agent_calls"]["semantic"] == 2
    calls_before_recovery = succeeded["model_calls"]
    initial_before_recovery = model.a_initial_calls
    semantic_before_recovery = model.a_semantic_calls

    result = await runner.review(request)

    assert result.gate_status == "passed"
    assert (model.a_initial_calls, model.a_semantic_calls) == (
        initial_before_recovery,
        semantic_before_recovery,
    )
    after_recovery = checkpoints_by_batch(database)
    assert after_recovery[0] == succeeded
    assert after_recovery[0]["model_calls"] == calls_before_recovery
    assert after_recovery[0]["evidence_files"] == succeeded["evidence_files"]
    assert "invalid_agent_checkpoint" not in gitlab.published[-1][1]


@pytest.mark.parametrize("mode", ["hybrid", "agent"])
async def test_scope_change_during_failed_batch_is_returned_without_leaking_stop(tmp_path, mode):
    class MovingFailureModel:
        def __init__(self, gitlab):
            self.gitlab = gitlab

        async def review(self, prompt):
            self.gitlab.current_sha = "b" * 40
            raise httpx.ConnectError("moved")

        async def review_turn(self, messages, *, tools):
            self.gitlab.current_sha = "b" * 40
            raise httpx.ConnectError("moved")

    queue = SQLiteQueue(tmp_path / f"scope-{mode}.db")
    gitlab = HybridGitLab()
    runner = coordinator(
        gitlab,
        MovingFailureModel(gitlab),
        mode=mode,
        limits=DiffLimits(100, 20_000, 120_000, 2, 24),
        checkpoint_store=queue,
    )

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key=f"scope-{mode}"))

    assert result.status == "stale"
    assert gitlab.published == []


async def test_hybrid_execution_timeout_uses_agent_deadline():
    class SlowModel:
        async def review(self, prompt):
            await asyncio.sleep(30)

    runner = coordinator(
        HybridGitLab(),
        SlowModel(),
        agent_execution_timeout_seconds=0.01,
    )
    with pytest.raises(ModelResponseError) as raised:
        await runner.review(ReviewRequest(7, 3, HEAD))
    assert raised.value.error_code == "agent_task_timeout"


class FiveTurnEvidenceGitLab(HybridGitLab):
    """Directory listing returns both implementation and test locators at fixed HEAD."""

    def __init__(self, sources):
        super().__init__(sources=sources)

    async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
        del project_id, path, ref, page, recursive
        return RepositoryPage(
            (
                {"path": "src/service.py", "type": "blob"},
                {"path": "src/other.py", "type": "blob"},
                {"path": "src/tests/contract.ts", "type": "blob"},
            ),
            None,
        )


def semantic_decision_with_diff(prompt):
    diff_id = prompt["diff_evidence"][0]["evidence_id"]
    return end_turn(
        {
            "summary": "复核完成。",
            "findings": [],
            "context_checks": [],
            "candidate_decisions": [
                {
                    "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                    "decision": "keep",
                    "evidence_ids": [diff_id],
                    "context_check_ids": [],
                }
            ],
        }
    )


class FiveTurnStageTwoModel:
    """Drives Stage 2 through read/list/read/read/finalize.

    ``premature_submit`` submits a valid JSON after the directory listing
    instead of reading the remaining sources; the next submission is terminal.
    """

    def __init__(self, mode, *, premature_submit=False, recover_premature=False):
        self.mode = mode
        self.premature_submit = premature_submit
        self.recover_premature = recover_premature
        self.review_calls = 0
        self.semantic_calls = 0

    async def review(self, prompt):
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        prompt = json.loads(messages[0]["content"])
        if prompt["stage"] == "initial":
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            return end_turn(
                {
                    "summary": "初审摘要。",
                    "findings": [
                        {
                            **finding(),
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                    ],
                    "context_checks": [],
                    "candidate_decisions": [],
                }
            )
        self.semantic_calls += 1
        if self.semantic_calls == 1:
            return tool_turn(
                "read-service-1",
                "read_file",
                {
                    "side": "head",
                    "path": "src/service.py",
                    "start_line": 1,
                    "end_line": 2,
                },
            )
        if self.semantic_calls == 2:
            return tool_turn(
                "list-both",
                "list_files",
                {"side": "head", "path": "src", "page": 1},
            )
        if self.semantic_calls == 3 and self.premature_submit:
            return semantic_decision_with_diff(prompt)
        if self.semantic_calls == 3:
            return tool_turn(
                "read-service-2",
                "read_file",
                {
                    "side": "head",
                    "path": "src/other.py",
                    "start_line": 1,
                    "end_line": 2,
                },
            )
        if self.semantic_calls >= 4 and self.premature_submit and not self.recover_premature:
            return semantic_decision_with_diff(prompt)
        if self.semantic_calls == 4:
            return tool_turn(
                "read-tests",
                "read_file",
                {
                    "side": "head",
                    "path": "src/tests/contract.ts",
                    "start_line": 1,
                    "end_line": 2,
                },
            )
        return keep_with_evidence()(prompt, messages)


@pytest.mark.parametrize("mode", ["hybrid", "agent"])
async def test_stage_two_uses_five_turns_to_complete_evidence(tmp_path, mode):
    database = tmp_path / f"five-turn-{mode}.db"
    queue = SQLiteQueue(database)
    gitlab = FiveTurnEvidenceGitLab(
        sources={
            "src/service.py": "export function run() { return 1; }\n",
            "src/other.py": "export function other() { return 2; }\n",
            "src/tests/contract.ts": "it('contract', () => verify());\n",
        }
    )
    model = FiveTurnStageTwoModel(mode)
    runner = coordinator(gitlab, model, mode=mode, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key=f"five-{mode}")

    result = await runner.review(request)

    assert result.gate_status == "conditional"
    assert model.semantic_calls == 5
    assert model.review_calls == (1 if mode == "hybrid" else 0)
    saved = checkpoint(database)
    assert saved["agent_calls"]["semantic"] == 5
    assert [call["stage"] for call in saved["channel_calls"]] == ["initial"] + ["semantic"] * 5
    report = gitlab.published[-1][1]
    assert "复核 5 次" in report
    assert "首次通过" not in report

    assert (await runner.review(request)).gate_status == "conditional"
    assert model.semantic_calls == 5


async def test_stage_two_premature_submit_with_same_sha_read_is_partial_and_allowed(tmp_path):
    database = tmp_path / "five-turn-recovered.db"
    queue = SQLiteQueue(database)
    gitlab = FiveTurnEvidenceGitLab(
        sources={
            "src/service.py": "export function run() { return 1; }\n",
            "src/other.py": "export function other() { return 2; }\n",
            "src/tests/contract.ts": "it('contract', () => verify());\n",
        }
    )
    model = FiveTurnStageTwoModel("hybrid", premature_submit=True)
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="recovered"))

    assert result.gate_status == "conditional"
    assert model.semantic_calls == 3
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["agent_calls"]["semantic"] == 3
    report = gitlab.published[-1][1]
    assert "evidence=partial" in report
    assert "evidence_incomplete" not in report


async def test_stage_two_zero_source_directory_fails_closed_with_safe_diagnostics(tmp_path, caplog):
    class DirectoryOnlyModel:
        def __init__(self):
            self.semantic_calls = 0

        async def review(self, prompt):
            del prompt
            return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            del tools
            self.semantic_calls += 1
            prompt = json.loads(messages[0]["content"])
            if self.semantic_calls == 1:
                return tool_turn(
                    "list-source",
                    "list_files",
                    {"side": "head", "path": "src", "page": 1},
                )
            return semantic_decision_with_diff(prompt)

    database = tmp_path / "five-turn-premature.db"
    queue = SQLiteQueue(database)
    gitlab = FiveTurnEvidenceGitLab(
        sources={
            "src/service.py": "export function run() { return 1; }\n",
            "src/other.py": "export function other() { return 2; }\n",
            "src/tests/contract.ts": "it('contract', () => verify());\n",
        }
    )
    model = DirectoryOnlyModel()
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    with caplog.at_level(logging.INFO):
        result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="premature"))

    assert result.gate_status == "error"
    assert model.semantic_calls == 5
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["channel_calls"][-1]["stage"] == "semantic"
    assert saved["channel_calls"][-1]["error_code"] == "evidence_incomplete"
    report = gitlab.published[-1][1]
    assert "语义复核首次通过" not in report
    assert "语义复核未通过，未尝试恢复" not in report
    assert "| 异常记录 |" in report
    assert "渠道请求失败" not in report
    assert "`evidence_incomplete`" in report
    assert "`evidence_incomplete` × 1" in report  # noqa: RUF001
    diagnostics = [
        record.review_diagnostic["evidence_diagnostics"]
        for record in caplog.records
        if "evidence_diagnostics" in getattr(record, "review_diagnostic", {})
    ]
    assert diagnostics
    assert diagnostics[-1] == {
        "source": "unread_groups",
        "reasons": ["implementation_unread", "tests_unread"],
        "unread_groups": [
            {"side": "head", "kind": "implementation", "path_count": 2},
            {"side": "head", "kind": "tests", "path_count": 1},
        ],
        "pending_pages": False,
    }
    terminal = [
        record
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "evidence_incomplete"
        and "round" not in record.review_diagnostic
    ]
    assert len(terminal) == 1
    assert all(record.review_diagnostic["evidence_diagnostics"] for record in terminal)
    assert "tests/contract.ts" not in caplog.text
    assert "whenInitialized" not in caplog.text


class PagedSearchGitLab(HybridGitLab):
    async def search_repository_code(self, project_id, query, ref, *, page):
        del project_id, query, ref
        if page == 1:
            return RepositoryPage(
                (
                    {"path": "src/service.py", "type": "blob"},
                    {"path": "src/other.py", "type": "blob"},
                    {"path": "src/tests/contract.ts", "type": "blob"},
                ),
                2,
            )
        return RepositoryPage(({"path": "src/page_two.py", "type": "blob"},), None)


class SearchPageModel:
    """Searches then optionally pages, and never reads unrelated tests."""

    def __init__(self, *, fetch_second_page, jump_to=None):
        self.fetch_second_page = fetch_second_page
        self.jump_to = jump_to
        self.turn_calls = 0

    async def review(self, prompt):
        del prompt
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        if self.turn_calls == 1:
            return tool_turn(
                "search-page-1",
                "search_code",
                {"side": "head", "query": "whenInitialized", "page": 1},
            )
        if self.jump_to is not None and self.turn_calls == 2:
            return tool_turn(
                "search-jump",
                "search_code",
                {"side": "head", "query": "whenInitialized", "page": self.jump_to},
            )
        if self.fetch_second_page and self.turn_calls == 2:
            return tool_turn(
                "search-page-2",
                "search_code",
                {"side": "head", "query": "whenInitialized", "page": 2},
            )
        if self.jump_to is not None and self.turn_calls == 3:
            return tool_turn(
                "read-service",
                "read_file",
                {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 1},
            )
        if self.turn_calls == 2:
            return tool_turn(
                "read-service",
                "read_file",
                {"side": "head", "path": "src/service.py", "start_line": 1, "end_line": 1},
            )
        if self.fetch_second_page and self.turn_calls == 3:
            return tool_turn(
                "read-page-two",
                "read_file",
                {"side": "head", "path": "src/page_two.py", "start_line": 1, "end_line": 1},
            )
        return _exclude_all(prompt, messages)


async def test_hybrid_search_code_can_stop_after_reading_a_hit():
    gitlab = PagedSearchGitLab()
    model = SearchPageModel(fetch_second_page=False)
    result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "passed"
    assert model.turn_calls == 3
    report = gitlab.published[-1][1]
    assert "findings=0" in report
    # 未翻的搜索续页只影响披露，不再阻塞交卷。
    assert "evidence=partial" in report


async def test_hybrid_search_code_can_fetch_second_page():
    gitlab = PagedSearchGitLab()
    model = SearchPageModel(fetch_second_page=True)
    result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "passed"
    assert model.turn_calls == 4
    assert "findings=0" in gitlab.published[-1][1]


async def test_hybrid_search_code_illegal_page_jump_is_recoverable():
    gitlab = PagedSearchGitLab()
    model = SearchPageModel(fetch_second_page=False, jump_to=3)
    result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    # evidence_invalid_page 属于可恢复参数错误：模型获得安全 tool_result 后
    # 在后续轮次自行收尾，不再中止整轮。
    assert result.gate_status == "passed"
    assert model.turn_calls == 4
    assert "evidence_invalid_page" not in gitlab.published[-1][1]


class JassetAdminGitLab(HybridGitLab):
    """jasset-admin !77 同形：13 个变更文件、多个搜索页与 27 个测试命中。"""

    IMPLEMENTATIONS = tuple(f"src/impl_{index}.ts" for index in range(9))
    TESTS = tuple(f"src/tests/test_{index}.ts" for index in range(27))

    def __init__(self):
        super().__init__(
            diffs=[
                DiffFile(
                    f"app/models/model_{index}.py",
                    "@@ -0,0 +1 @@\n+field = models.CharField(max_length=32)\n",
                )
                for index in range(13)
            ]
        )

    async def search_repository_code(self, project_id, query, ref, *, page):
        del project_id, ref
        index = int(query.removeprefix("q"))
        if page != 1:
            return RepositoryPage((), None)
        tests = self.TESTS[index * 3 : index * 3 + 3]
        return RepositoryPage(
            (
                {"path": self.IMPLEMENTATIONS[index], "type": "blob"},
                *({"path": path, "type": "blob"} for path in tests),
            ),
            2,
        )


class JassetAdminModel:
    SEARCH_QUERIES = tuple(f"q{index}" for index in range(9))
    READS = tuple(f"src/impl_{index}.ts" for index in range(6))

    def __init__(self, *, confidence, keep):
        self.confidence = confidence
        self.keep = keep
        self.review_calls = 0
        self.turn_calls = 0
        self.allow_tools: list[bool] = []

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps(
            {
                "summary": "初审摘要。",
                "findings": [
                    {
                        **finding(confidence=self.confidence),
                        "path": "app/models/model_0.py",
                    }
                ],
            }
        )

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.allow_tools.append(model_call_context.get()["allow_tools"])
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        if self.turn_calls == 1:
            return multi_tool_turn(
                [
                    (
                        f"search-{index}",
                        "search_code",
                        {"side": "head", "query": query, "page": 1},
                    )
                    for index, query in enumerate(self.SEARCH_QUERIES[:4])
                ]
            )
        if self.turn_calls == 2:
            return multi_tool_turn(
                [
                    (
                        f"search-{index}",
                        "search_code",
                        {"side": "head", "query": query, "page": 1},
                    )
                    for index, query in enumerate(self.SEARCH_QUERIES[4:8], start=4)
                ]
            )
        if self.turn_calls == 3:
            return multi_tool_turn(
                [
                    (
                        "search-8",
                        "search_code",
                        {"side": "head", "query": self.SEARCH_QUERIES[8], "page": 1},
                    ),
                    *[
                        (
                            f"read-{index}",
                            "read_file",
                            {
                                "side": "head",
                                "path": path,
                                "start_line": 1,
                                "end_line": 1,
                            },
                        )
                        for index, path in enumerate(self.READS[:3])
                    ],
                ]
            )
        if self.turn_calls == 4:
            return multi_tool_turn(
                [
                    (
                        f"read-{index}",
                        "read_file",
                        {
                            "side": "head",
                            "path": path,
                            "start_line": 1,
                            "end_line": 1,
                        },
                    )
                    for index, path in enumerate(self.READS[3:], start=3)
                ]
            )
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        source_ids = []
        for message in messages:
            if message["role"] != "user" or not isinstance(message["content"], list):
                continue
            for item in message["content"]:
                if item.get("type") != "tool_result":
                    continue
                value = json.loads(item["content"])
                identity = value.get("evidence_id")
                if isinstance(identity, str) and identity.startswith("source:"):
                    source_ids.append(identity)
        evidence_ids = [diff_id]
        if self.keep:
            assert source_ids
            evidence_ids.append(source_ids[0])
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "keep" if self.keep else "exclude",
                        "evidence_ids": evidence_ids,
                        "context_check_ids": [],
                    }
                ],
            }
        )


@pytest.mark.parametrize(
    ("confidence", "keep", "expected_status", "expected_findings"),
    [
        (0.95, False, "passed", "findings=0"),
        (0.65, True, "conditional", "findings=1"),
    ],
)
async def test_jasset_admin_77_shaped_search_regression_and_checkpoint_reuse(
    tmp_path, confidence, keep, expected_status, expected_findings
):
    database = tmp_path / f"jasset-77-{confidence}.db"
    queue = SQLiteQueue(database)
    gitlab = JassetAdminGitLab()
    model = JassetAdminModel(confidence=confidence, keep=keep)
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key=f"jasset-77-{confidence}")

    result = await runner.review(request)

    assert result.gate_status == expected_status
    assert expected_findings in gitlab.published[-1][1]
    assert "coverage=complete" in gitlab.published[-1][1]
    assert "evidence=partial" in gitlab.published[-1][1]
    assert model.review_calls == 1
    assert model.turn_calls == 5
    assert model.allow_tools == [True, True, True, True, True]

    saved = checkpoint(database)
    if keep:
        assert [item["confidence"] for item in saved["findings"]] == [0.8]
    else:
        assert saved["findings"] == []
    completion = saved["evidence_completion"]
    assert len(completion["pending_pages"]) == 9
    assert completion["directory_pending_pages"] == []
    assert len(completion["directory_locator_paths"]) == 0
    assert len(completion["search_locator_paths"]) == 9 + 27
    assert len(completion["locator_test_paths"]) == 27

    reused = await runner.review(
        ReviewRequest(7, 3, HEAD, checkpoint_key=f"jasset-77-{confidence}")
    )

    assert reused.gate_status == expected_status
    reused_report = gitlab.published[-1][1]
    assert expected_findings in reused_report
    assert "coverage=complete" in reused_report
    assert "evidence=partial" in reused_report
    assert "6 次调用" in reused_report
    assert (model.review_calls, model.turn_calls) == (1, 5)


class NoIntersectionSearchGitLab(HybridGitLab):
    """jasset-admin !105 同形：搜索命中与同侧已读源码完全无交集。"""

    SEARCH_PATHS = tuple(f"src/search_{index}.ts" for index in range(9))
    OTHER_PATHS = tuple(f"src/other_{index}.ts" for index in range(5))

    def __init__(self, *, directory_paths=None, directory_next_page=None):
        super().__init__(
            diffs=[
                DiffFile(
                    "app/models/model_0.py",
                    "@@ -0,0 +1 @@\n+field = models.CharField(max_length=32)\n",
                )
            ]
        )
        self.directory_paths = (
            self.OTHER_PATHS if directory_paths is None else tuple(directory_paths)
        )
        self.directory_next_page = directory_next_page
        self.search_calls = 0
        self.list_calls = 0
        self.read_calls = 0

    async def search_repository_code(self, project_id, query, ref, *, page):
        del project_id, query, ref, page
        self.search_calls += 1
        return RepositoryPage(
            tuple({"path": path, "type": "blob"} for path in self.SEARCH_PATHS),
            None,
        )

    async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
        del project_id, path, ref, recursive
        self.list_calls += 1
        if page != 1:
            return RepositoryPage((), None)
        return RepositoryPage(
            tuple({"path": item, "type": "blob"} for item in self.directory_paths),
            self.directory_next_page,
        )

    async def get_repository_file(self, project_id, path, ref):
        self.read_calls += 1
        return await super().get_repository_file(project_id, path, ref)


class NoIntersectionSearchModel:
    def __init__(
        self,
        tool_turns,
        finalize,
        *,
        confidence=0.95,
        finding_kwargs=None,
    ):
        self.tool_turns = tool_turns
        self.finalize = finalize
        self.confidence = confidence
        self.finding_kwargs = dict(finding_kwargs or {})
        self.review_calls = 0
        self.turn_calls = 0

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps(
            {
                "summary": "初审摘要。",
                "findings": [
                    {
                        **finding(confidence=self.confidence, **self.finding_kwargs),
                        "path": "app/models/model_0.py",
                    }
                ],
            }
        )

    async def review_turn(self, messages, *, tools):
        del tools
        self.turn_calls += 1
        if self.turn_calls <= len(self.tool_turns):
            return multi_tool_turn(self.tool_turns[self.turn_calls - 1])
        return self.finalize(json.loads(messages[0]["content"]), messages)


def _no_intersection_tool_turns():
    searches = [
        (
            f"search-{index}",
            "search_code",
            {"side": "head", "query": f"q{index}", "page": 1},
        )
        for index in range(6)
    ]
    reads = [
        (
            f"read-{index}",
            "read_file",
            {"side": "head", "path": path, "start_line": 1, "end_line": 1},
        )
        for index, path in enumerate(NoIntersectionSearchGitLab.OTHER_PATHS)
    ]
    return [
        searches[:4],
        [
            *searches[4:],
            (
                "list-source",
                "list_files",
                {"side": "head", "path": "src", "page": 1},
            ),
        ],
        reads[:4],
        reads[4:],
    ]


async def test_jasset_admin_105_shaped_unread_search_is_disclosure_and_checkpoint_reusable(
    tmp_path,
):
    database = tmp_path / "jasset-105.db"
    queue = SQLiteQueue(database)
    gitlab = NoIntersectionSearchGitLab()
    model = NoIntersectionSearchModel(_no_intersection_tool_turns(), _exclude_all)
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="jasset-105")

    result = await runner.review(request)

    assert result.gate_status == "passed"
    report = gitlab.published[-1][1]
    assert "findings=0" in report
    assert "coverage=complete" in report
    assert "evidence=partial" in report
    assert model.review_calls == 1
    assert model.turn_calls == 5
    assert (gitlab.search_calls, gitlab.list_calls, gitlab.read_calls) == (6, 1, 5)

    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["agent_calls"]["tool_search_code"] == 6
    assert saved["agent_calls"]["tool_list_files"] == 1
    assert saved["agent_calls"]["tool_read_file"] == 5
    completion = saved["evidence_completion"]
    assert len(completion["search_locator_paths"]) == len(gitlab.SEARCH_PATHS)
    assert len(completion["directory_locator_paths"]) == len(gitlab.OTHER_PATHS)

    reused = await runner.review(request)

    assert reused.gate_status == "passed"
    reused_report = gitlab.published[-1][1]
    assert "findings=0" in reused_report
    assert "coverage=complete" in reused_report
    assert "evidence=partial" in reused_report
    assert (model.review_calls, model.turn_calls) == (1, 5)
    assert (gitlab.search_calls, gitlab.list_calls, gitlab.read_calls) == (6, 1, 5)


async def test_hybrid_pure_search_without_reads_fails_source_less_locator(tmp_path, caplog):
    database = tmp_path / "pure-search.db"
    queue = SQLiteQueue(database)
    gitlab = NoIntersectionSearchGitLab()
    model = NoIntersectionSearchModel(
        [
            [
                (
                    "search-only",
                    "search_code",
                    {
                        "side": "head",
                        "query": "q0",
                        "page": 1,
                    },
                )
            ]
        ],
        _exclude_all,
    )
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="pure-search")
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    with caplog.at_level(logging.INFO):
        result = await runner.review(request)

    assert result.gate_status == "error"
    report = gitlab.published[-1][1]
    assert "findings=0" in report
    assert "evidence=none" in report
    assert "evidence=not_applicable" not in report
    assert "evidence=complete" not in report
    assert "`evidence_incomplete`" in report
    assert (gitlab.search_calls, gitlab.read_calls) == (1, 0)
    assert (model.review_calls, model.turn_calls) == (1, 5)
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "evidence_incomplete"
    assert saved["evidence_diagnostics"] == {
        "source": "source_less_locator",
        "reason": "no_source_read",
        "locator_calls": 1,
    }
    assert_terminal_evidence_diagnostic(
        caplog,
        {
            "source": "source_less_locator",
            "reason": "no_source_read",
            "locator_calls": 1,
        },
    )


class DirectoryShape179DirectoryGitLab(HybridGitLab):
    DIRECTORY_PATHS = tuple(f"src/impl_{index}.py" for index in range(22))

    async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
        del project_id, path, ref, page, recursive
        return RepositoryPage(
            tuple({"path": item, "type": "blob"} for item in self.DIRECTORY_PATHS),
            None,
        )


class DirectoryShape179Model:
    def __init__(self):
        self.semantic_calls = 0

    async def review(self, prompt):
        del prompt
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        self.semantic_calls += 1
        prompt = json.loads(messages[0]["content"])
        if self.semantic_calls == 1:
            return multi_tool_turn(
                [
                    (
                        f"read-{index}",
                        "read_file",
                        {
                            "side": "head",
                            "path": f"src/changed_{index}.py",
                            "start_line": 1,
                            "end_line": 1,
                        },
                    )
                    for index in range(4)
                ]
            )
        if self.semantic_calls == 2:
            return multi_tool_turn(
                [
                    (
                        f"read-{index}",
                        "read_file",
                        {
                            "side": "head",
                            "path": f"src/changed_{index}.py",
                            "start_line": 1,
                            "end_line": 1,
                        },
                    )
                    for index in range(4, 7)
                ]
            )
        if self.semantic_calls == 3:
            return tool_turn(
                "list-complete",
                "list_files",
                {"side": "head", "path": "src", "page": 1},
            )
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                ],
            }
        )


async def test_directory_shape_complete_directory_with_source_reads_is_partial(tmp_path):
    database = tmp_path / "directory-shape-179.db"
    queue = SQLiteQueue(database)
    gitlab = DirectoryShape179DirectoryGitLab()
    model = DirectoryShape179Model()
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="directory-shape-179"))

    assert result.gate_status == "conditional"
    report = gitlab.published[-1][1]
    assert "findings=1" in report
    assert finding()["title"] in report
    assert "evidence=partial" in report
    assert "evidence_incomplete" not in report
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["evidence_completion"]["pending_pages"] == []
    assert len(saved["evidence_completion"]["directory_locator_paths"]) == 22
    assert len(saved["evidence_files"]) == 7


async def test_hybrid_pure_search_all_incomplete_candidates_are_delivered(tmp_path, caplog):
    database = tmp_path / "pure-search-incomplete.db"
    queue = SQLiteQueue(database)
    gitlab = NoIntersectionSearchGitLab()
    candidate = finding(title="需要核实的候选", body="该候选仍需继续核实调用方实现。")

    def finalize_incomplete(prompt, messages):
        del messages
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "incomplete",
                        "evidence_ids": [prompt["diff_evidence"][0]["evidence_id"]],
                        "context_check_ids": [],
                    }
                ],
            }
        )

    model = NoIntersectionSearchModel(
        [[("search-only", "search_code", {"side": "head", "query": "q0", "page": 1})]],
        finalize_incomplete,
        finding_kwargs={"title": candidate["title"], "body": candidate["body"]},
    )
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    with caplog.at_level(logging.INFO):
        result = await runner.review(
            ReviewRequest(7, 3, HEAD, checkpoint_key="pure-search-incomplete")
        )

    assert result.gate_status == "error"
    report = gitlab.published[-1][1]
    assert "候选未核实" in report
    assert "findings=0" in report
    assert candidate["title"] not in report
    assert "`evidence_incomplete`" not in report
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["semantic_incomplete"]
    assert all(call.get("error_code") is None for call in saved["channel_calls"])
    assert not [
        record
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "evidence_incomplete"
    ]
    assert (gitlab.search_calls, gitlab.read_calls) == (1, 0)


class TwoBatchCrossMaskGitLab(HybridGitLab):
    def __init__(self):
        super().__init__(
            diffs=[
                DiffFile("batch_a.py", "@@ -0,0 +1 @@\n+" + "a" * 800 + "\n"),
                DiffFile("batch_b.py", "@@ -0,0 +1 @@\n+" + "b" * 800 + "\n"),
            ]
        )

    async def search_repository_code(self, project_id, query, ref, *, page):
        del project_id, ref, page
        path = "src/search_unread.ts" if query == "unread" else "src/search_read.ts"
        return RepositoryPage(({"path": path, "type": "blob"},), None)


class TwoBatchCrossMaskModel:
    def __init__(self):
        self.review_calls = 0
        self.turn_calls = 0

    async def review(self, prompt):
        self.review_calls += 1
        path = "batch_a.py" if '<file path="batch_a.py">' in prompt else "batch_b.py"
        return json.dumps(
            {
                "summary": f"{path} 初审。",
                "findings": [{**finding(), "path": path}],
            }
        )

    async def review_turn(self, messages, *, tools):
        del tools
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        path = prompt["candidate_review"][0]["finding"]["path"]
        if path == "batch_a.py":
            if len(messages) == 1:
                return tool_turn(
                    "search-unread",
                    "search_code",
                    {"side": "head", "query": "unread", "page": 1},
                )
            if len(messages) == 3:
                return tool_turn(
                    "read-unrelated-a",
                    "read_file",
                    {
                        "side": "head",
                        "path": "src/read_a.ts",
                        "start_line": 1,
                        "end_line": 1,
                    },
                )
            return _exclude_all(prompt, messages)
        if len(messages) == 1:
            return tool_turn(
                "search-read",
                "search_code",
                {"side": "head", "query": "read", "page": 1},
            )
        if len(messages) == 3:
            return tool_turn(
                "read-search-hit",
                "read_file",
                {
                    "side": "head",
                    "path": "src/search_read.ts",
                    "start_line": 1,
                    "end_line": 1,
                },
            )
        return _exclude_all(prompt, messages)


async def test_two_batch_unread_search_is_not_masked_by_other_batch_reads(tmp_path):
    database = tmp_path / "two-batch-cross-mask.db"
    queue = SQLiteQueue(database)
    limits = DiffLimits(10, 20_000, 1_000, 2, 24)
    gitlab = TwoBatchCrossMaskGitLab()
    model = TwoBatchCrossMaskModel()
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="two-batch-cross-mask")
    runner = coordinator(gitlab, model, limits=limits, checkpoint_store=queue)

    result = await runner.review(request)

    assert result.gate_status == "passed"
    report = gitlab.published[-1][1]
    assert "findings=0" in report
    assert "coverage=complete" in report
    assert "evidence=partial" in report
    assert "evidence=complete" not in report
    saved = checkpoints_by_batch(database)
    assert set(saved) == {0, 1}
    assert all(payload["status"] == "succeeded" for payload in saved.values())

    calls_before = (model.review_calls, model.turn_calls)
    reused = await coordinator(gitlab, model, limits=limits, checkpoint_store=queue).review(request)

    assert reused.gate_status == "passed"
    reused_report = gitlab.published[-1][1]
    assert "coverage=complete" in reused_report
    assert "evidence=partial" in reused_report
    assert "evidence=complete" not in reused_report
    assert (model.review_calls, model.turn_calls) == calls_before


@pytest.mark.parametrize(
    ("defect", "expected_code"),
    [
        ("missing_implementation", "context_check_required"),
        ("forged_evidence", "invalid_evidence_reference"),
        ("low_confidence_keep", None),
        ("directory_pending", "evidence_page_incomplete"),
    ],
)
async def test_no_intersection_search_does_not_weaken_existing_safety_gates(
    tmp_path, caplog, defect, expected_code
):
    database = tmp_path / f"no-intersection-{defect}.db"
    queue = SQLiteQueue(database)
    if defect == "directory_pending":
        gitlab = NoIntersectionSearchGitLab(
            directory_paths=(NoIntersectionSearchGitLab.OTHER_PATHS[0],),
            directory_next_page=2,
        )
        read_path = NoIntersectionSearchGitLab.OTHER_PATHS[0]
    else:
        gitlab = NoIntersectionSearchGitLab()
        read_path = NoIntersectionSearchGitLab.OTHER_PATHS[0]

    finding_kwargs = {}
    confidence = 0.65 if defect == "low_confidence_keep" else 0.95
    if defect == "missing_implementation":
        finding_kwargs = {
            "title": "缺少实现",
            "body": "whenInitialized 没有返回初始化结果。",
        }

    def finalize(prompt, messages):
        del messages
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        candidate_id = prompt["candidate_review"][0]["candidate_id"]
        if defect == "forged_evidence":
            decision = "exclude"
            evidence_ids = ["source:" + "f" * 24]
        elif defect == "low_confidence_keep":
            decision = "keep"
            evidence_ids = [diff_id]
        else:
            decision = "keep" if defect == "missing_implementation" else "exclude"
            evidence_ids = [diff_id]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": candidate_id,
                        "decision": decision,
                        "evidence_ids": evidence_ids,
                        "context_check_ids": [],
                    }
                ],
            }
        )

    tool_turns = [
        [
            (
                "search-0",
                "search_code",
                {"side": "head", "query": "q0", "page": 1},
            ),
            (
                "list-source",
                "list_files",
                {"side": "head", "path": "src", "page": 1},
            ),
        ],
        [
            (
                "read-source",
                "read_file",
                {"side": "head", "path": read_path, "start_line": 1, "end_line": 1},
            )
        ],
    ]
    model = NoIntersectionSearchModel(
        tool_turns,
        finalize,
        confidence=confidence,
        finding_kwargs=finding_kwargs,
    )
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    with caplog.at_level(logging.INFO):
        result = await runner.review(
            ReviewRequest(7, 3, HEAD, checkpoint_key=f"no-intersection-{defect}")
        )

    assert result.gate_status == "error"
    report = gitlab.published[-1][1]
    saved = checkpoint(database)
    if defect == "low_confidence_keep":
        assert "候选未核实" in report
        assert saved["semantic_incomplete"]
    elif defect == "missing_implementation":
        assert "候选未核实" in report
        assert saved["semantic_incomplete"]
    else:
        assert expected_code is not None
        assert saved["error_code"] == expected_code
        assert f"`{expected_code}`" in report
    if defect == "forged_evidence":
        # 持续提交伪造证据时只纠偏 1 次，第二轮立即失败关闭且不发布 Finding。
        assert "findings=0" in report
        assert saved["evidence_diagnostics"] == {
            "source": "candidate_decision_reference",
            "invalid_count": 1,
            "unknown_count": 1,
            "format_invalid_count": 0,
            "prefix_counts": {"diff": 0, "source": 1, "locator": 0, "other": 0},
        }
        assert saved["agent_calls"]["semantic_format_retry"] == 1


async def test_directory_unread_with_same_sha_read_is_partial_not_blocking(tmp_path):
    database = tmp_path / "directory-unread-partial.db"
    queue = SQLiteQueue(database)
    gitlab = NoIntersectionSearchGitLab(directory_paths=("src/unread.ts",))
    model = NoIntersectionSearchModel(
        [
            [
                ("search-0", "search_code", {"side": "head", "query": "q0", "page": 1}),
                ("list-source", "list_files", {"side": "head", "path": "src", "page": 1}),
            ],
            [
                (
                    "read-source",
                    "read_file",
                    {
                        "side": "head",
                        "path": "src/read_other.ts",
                        "start_line": 1,
                        "end_line": 1,
                    },
                )
            ],
        ],
        _exclude_all,
    )
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="directory-partial"))

    assert result.gate_status == "passed"
    report = gitlab.published[-1][1]
    assert "findings=0" in report
    assert "coverage=complete" in report
    assert "evidence=partial" in report
    assert "evidence_incomplete" not in report
    assert checkpoint(database)["status"] == "succeeded"


async def test_directory_unread_with_zero_source_read_remains_hard_blocking(tmp_path, caplog):
    database = tmp_path / "directory-unread-blocked.db"
    queue = SQLiteQueue(database)
    gitlab = NoIntersectionSearchGitLab(directory_paths=("src/unread.ts",))
    model = NoIntersectionSearchModel(
        [[("list-source", "list_files", {"side": "head", "path": "src", "page": 1})]],
        _exclude_all,
    )
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    with caplog.at_level(logging.INFO):
        result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="directory-blocked"))

    assert result.gate_status == "error"
    assert "`evidence_incomplete`" in gitlab.published[-1][1]
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "evidence_incomplete"
    assert saved["evidence_diagnostics"] == {
        "source": "unread_groups",
        "reasons": ["implementation_unread"],
        "unread_groups": [{"side": "head", "kind": "implementation", "path_count": 1}],
        "pending_pages": False,
    }
    assert_terminal_evidence_diagnostic(
        caplog,
        {
            "source": "unread_groups",
            "reasons": ["implementation_unread"],
            "unread_groups": [{"side": "head", "kind": "implementation", "path_count": 1}],
            "pending_pages": False,
        },
    )
    assert (gitlab.list_calls, gitlab.read_calls) == (1, 0)


async def test_hybrid_stage_two_mixed_tool_text_on_final_round_is_budget_rejected(tmp_path):
    from ai_reviewer.model import model_call_context

    class MixedToolTextModel:
        def __init__(self):
            self.turn_calls = 0
            self.allow_tools = []

        async def review(self, prompt):
            del prompt
            return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            del messages, tools
            self.turn_calls += 1
            self.allow_tools.append(model_call_context.get()["allow_tools"])
            turn = tool_turn(
                f"read-{self.turn_calls}",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
            )
            return AgentTurn(
                "commentary progress",
                turn.stop_reason,
                turn.assistant_content,
                turn.tool_uses,
            )

    database = tmp_path / "mixed-tool-text-budget.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = MixedToolTextModel()
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="mixed-tool-text-budget"))

    assert result.gate_status == "error"
    assert model.turn_calls == 6
    assert model.allow_tools == [True, True, True, True, True, False]
    report = gitlab.published[-1][1]
    assert "agent_stage_budget" in report
    assert "`agent_stage_budget` × 1" in report  # noqa: RUF001
    saved = checkpoint(database)
    assert saved["error_code"] == "agent_stage_budget"


class ResumedDirectoryGitLab(HybridGitLab):
    async def list_repository_files(self, project_id, path, ref, *, page, recursive=False):
        del project_id, path, ref, recursive
        return RepositoryPage((), 2 if page == 1 else None)


class ResumedDirectoryModel:
    """首次会话留下目录 checkpoint，重试会话可直接命中已见/待续页。"""

    def __init__(self, *, first_tools, recover):
        self.first_tools = first_tools
        self.recover = recover
        self.retry = False
        self.semantic_calls = 0
        self.tool_feedback = None
        self.gate_feedback = None

    async def review(self, prompt):
        del prompt
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        prompt = json.loads(messages[0]["content"])
        if not self.retry:
            return multi_tool_turn(self.first_tools)
        self.semantic_calls += 1
        if self.semantic_calls == 1:
            return tool_turn(
                "resume-page-2",
                "list_files",
                {"side": "head", "path": "src", "page": 2},
            )
        if self.semantic_calls == 2:
            self.tool_feedback = json.loads(messages[-1]["content"][0]["content"])[
                "evidence_completion"
            ]
            return _exclude_all(prompt, messages)
        if self.semantic_calls == 3:
            self.gate_feedback = json.loads(messages[-1]["content"])
            if not self.recover:
                return _exclude_all(prompt, messages)
            return multi_tool_turn(
                [
                    (
                        "recover-page-1",
                        "list_files",
                        {"side": "head", "path": "src", "page": 1},
                    ),
                    (
                        "recover-page-2",
                        "list_files",
                        {"side": "head", "path": "src", "page": 2},
                    ),
                ]
            )
        if self.recover and self.semantic_calls == 4:
            return tool_turn(
                "recover-read",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
            )
        return _exclude_all(prompt, messages)


PENDING_PAGE_SETUP = [
    ("setup-page-1", "list_files", {"side": "head", "path": "src", "page": 1}),
    ("setup-denied", "list_files", {"side": "head", "path": "../secret", "page": 1}),
]
COMPLETE_PAGE_SETUP = [
    *PENDING_PAGE_SETUP[:1],
    ("setup-page-2", "list_files", {"side": "head", "path": "src", "page": 2}),
    PENDING_PAGE_SETUP[1],
]


@pytest.mark.parametrize(
    ("first_tools", "recover", "expected_status"),
    [
        (PENDING_PAGE_SETUP, True, "passed"),
        (PENDING_PAGE_SETUP, False, "error"),
        (COMPLETE_PAGE_SETUP, True, "passed"),
        (COMPLETE_PAGE_SETUP, False, "error"),
    ],
    ids=["pending-recovered", "pending-fail-closed", "complete-recovered", "complete-fail-closed"],
)
async def test_resumed_directory_checkpoint_requires_contiguous_recovery(
    tmp_path, first_tools, recover, expected_status
):
    database = tmp_path / f"resumed-directory-{recover}-{len(first_tools)}.db"
    queue = SQLiteQueue(database)
    gitlab = ResumedDirectoryGitLab()
    model = ResumedDirectoryModel(first_tools=first_tools, recover=recover)
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="resumed-directory")

    first = await runner.review(request)
    assert first.gate_status == "error"
    failed = checkpoint(database)
    assert failed["status"] == "failed"
    completion = failed["evidence_completion"]
    if first_tools is PENDING_PAGE_SETUP:
        assert completion["directory_pending_pages"] == [
            [completion["pending_pages"][0][0], 2, HEAD, "src", False]
        ]
    else:
        assert completion["directory_pending_pages"] == []
        assert len(completion["seen_pages"]) == 2

    model.retry = True
    second = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="resumed-directory"))

    assert model.tool_feedback["pending_directory_pages"] == [
        {"side": "head", "path": "src", "recursive": False, "page": 1}
    ]
    assert "locator_pages_incomplete" in model.tool_feedback["missing"]
    if recover:
        assert second.gate_status == expected_status
        assert model.gate_feedback["validation_error"] == "evidence_page_incomplete"
        assert model.gate_feedback["pending_directory_pages"] == [
            {"side": "head", "path": "src", "recursive": False, "page": 1}
        ]
    else:
        assert second.gate_status == expected_status
        assert "evidence_page_incomplete" in gitlab.published[-1][1]


class HybridToolRecoveryModel:
    def __init__(self, bad_tool):
        self.bad_tool = bad_tool
        self.turn_calls = 0
        self.feedback = None

    async def review(self, prompt):
        del prompt
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        if self.turn_calls == 1:
            name, arguments = self.bad_tool
            return tool_turn("invalid-tool", name, arguments)
        if self.turn_calls == 2:
            self.feedback = json.loads(messages[-1]["content"][0]["content"])
            return tool_turn(
                "good-read",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
            )
        return _exclude_all(prompt, messages)


@pytest.mark.parametrize(
    ("error_code", "bad_tool", "expected_issues"),
    [
        (
            "agent_invalid_tool_arguments",
            ("read_file", {"side": "head", "path": "caller.ts", "start_line": 1}),
            ["missing:end_line"],
        ),
        (
            "evidence_invalid_range",
            (
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 99, "end_line": 100},
            ),
            None,
        ),
        (
            "evidence_invalid_page",
            ("list_files", {"side": "head", "path": "src", "page": 3}),
            None,
        ),
    ],
)
async def test_hybrid_stage_two_recovers_tool_argument_errors(
    error_code, bad_tool, expected_issues
):
    gitlab = HybridGitLab(diffs=[DIFF], sources={"caller.ts": "value = 1\n"})
    model = HybridToolRecoveryModel(bad_tool)
    request = ReviewRequest(7, 3, HEAD)
    result = await coordinator(gitlab, model).review(request)

    assert result.gate_status == "passed"
    assert model.turn_calls == 3
    assert model.feedback["status"] == "error"
    assert model.feedback["error_code"] == error_code
    if expected_issues is None:
        assert "schema_issues" not in model.feedback
    else:
        assert model.feedback["schema_issues"] == expected_issues
    assert all(call["error_code"] is None for call in request.channel_calls)
    assert "evidence=complete" in gitlab.published[-1][1]


class HybridPathRecoveryModel:
    def __init__(self, *, fifth_round=False, incomplete_final=False):
        self.fifth_round = fifth_round
        self.incomplete_final = incomplete_final
        self.turn_calls = 0
        self.allow_tools = []
        self.feedback = None
        self.success = None

    async def review(self, prompt):
        del prompt
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.allow_tools.append(model_call_context.get()["allow_tools"])
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        if not self.fifth_round and self.turn_calls == 1:
            return tool_turn("bad-list", "list_files", {"side": "head", "path": "src/", "page": 1})
        if not self.fifth_round and self.turn_calls == 2:
            self.feedback = json.loads(messages[-1]["content"][0]["content"])
            return multi_tool_turn(
                [
                    (
                        "good-list",
                        "list_files",
                        {"side": "head", "path": "src", "page": 1},
                    ),
                    (
                        "good-read",
                        "read_file",
                        {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
                    ),
                ]
            )
        if not self.fifth_round:
            self.success = json.loads(messages[-1]["content"][0]["content"])
            return _exclude_all(prompt, messages)
        if self.turn_calls < 5:
            return tool_turn(
                f"read-{self.turn_calls}",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
            )
        if self.turn_calls == 5:
            return tool_turn("bad-list", "list_files", {"side": "head", "path": "src/", "page": 1})
        self.feedback = json.loads(messages[-1]["content"][0]["content"])
        if not self.incomplete_final:
            return _exclude_all(prompt, messages)
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "incomplete",
                        "evidence_ids": [prompt["diff_evidence"][0]["evidence_id"]],
                        "context_check_ids": [],
                    }
                ],
            }
        )


def assert_recoverable_path_feedback(feedback, reason="trailing_slash", *, final_round=False):
    assert feedback["status"] == "error"
    assert feedback["error_code"] == "agent_invalid_tool_arguments"
    assert feedback["schema_issues"] == [f"invalid_path:{reason}"]
    instruction = feedback["instruction"]
    completion_instruction = feedback["evidence_completion"]["instruction"]
    if final_round:
        assert "下一轮为最后 1 轮" in instruction
        assert "不再允许调用工具" in instruction
        assert "纯 JSON 对象" in instruction
        assert "Markdown 代码块" in instruction
        assert "incomplete" in instruction
        assert "findings 必须为空数组 []" in instruction
        assert "candidate_decisions" in instruction
        assert "重试" not in instruction
        assert "规范的仓库相对路径" not in instruction
        assert "不再允许调用工具" in completion_instruction
        assert "纯 JSON 对象" in completion_instruction
    else:
        assert "规范的仓库相对路径" in instruction
        assert "重试" in instruction
    # instruction 中的规范示例 "src/app.py" 不构成原始路径回显；失败回包中
    # 不得出现被拒路径本身的 JSON 值。
    assert json.dumps("src/") not in json.dumps(feedback)


async def test_hybrid_early_list_files_path_recovery_uses_canonical_path():
    gitlab = HybridGitLab()
    model = HybridPathRecoveryModel()
    request = ReviewRequest(7, 3, HEAD)

    result = await coordinator(gitlab, model).review(request)

    assert result.gate_status == "passed"
    assert model.turn_calls == 3
    assert_recoverable_path_feedback(model.feedback)
    assert model.success["status"] == "locator_only"
    assert "locator_id" in model.success
    completion_instruction = model.success["evidence_completion"]["instruction"]
    assert "完整目录中与当前候选无关的条目无需为消除未读组而强行打开" in completion_instruction
    assert "将如实披露为 evidence=partial" in completion_instruction
    assert "任何 Finding 或 keep/exclude 仍须先调用 read_file 读取实际源码证据" in (
        completion_instruction
    )
    assert all(call["error_code"] is None for call in request.channel_calls)


async def test_hybrid_fifth_round_path_recovery_reaches_final_round():
    gitlab = HybridGitLab()
    model = HybridPathRecoveryModel(fifth_round=True)

    result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "passed"
    assert model.turn_calls == 6
    assert model.allow_tools == [True, True, True, True, True, False]
    assert_recoverable_path_feedback(model.feedback, final_round=True)


async def test_hybrid_fifth_round_path_recovery_can_still_fail_closed():
    gitlab = HybridGitLab()
    model = HybridPathRecoveryModel(fifth_round=True, incomplete_final=True)

    result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "error"
    assert model.turn_calls == 6
    assert model.allow_tools == [True, True, True, True, True, False]
    assert_recoverable_path_feedback(model.feedback, final_round=True)
    assert "候选未核实" in gitlab.published[-1][1]


class HybridOverflowModel:
    def __init__(self):
        self.turn_calls = 0
        self.allow_tools = []
        self.overflow = None

    async def review(self, prompt):
        del prompt
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.turn_calls += 1
        self.allow_tools.append(model_call_context.get()["allow_tools"])
        prompt = json.loads(messages[0]["content"])
        if self.turn_calls <= 4:
            return tool_turn(
                f"pre-{self.turn_calls}",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
            )
        if self.turn_calls == 5:
            return multi_tool_turn(
                [
                    (
                        f"round-five-{index}",
                        "read_file",
                        {
                            "side": "head",
                            "path": "caller.ts",
                            "start_line": 1,
                            "end_line": 1,
                        },
                    )
                    for index in range(4)
                ]
                + [
                    (
                        "round-five-overflow",
                        "read_file",
                        {
                            "side": "head",
                            "path": "src/secret-overflow.py",
                            "start_line": 1,
                            "end_line": 1,
                        },
                    )
                ]
            )
        results = [json.loads(block["content"]) for block in messages[-1]["content"]]
        self.overflow = results[-1]
        return _exclude_all(prompt, messages)


async def test_hybrid_semantic_penultimate_overflow_includes_final_envelope_reminder(tmp_path):
    database = tmp_path / "hybrid-overflow.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = HybridOverflowModel()
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-overflow"))

    assert result.gate_status == "passed"
    assert model.turn_calls == 6
    assert model.allow_tools == [True, True, True, True, True, False]
    overflow = model.overflow
    assert overflow["status"] == "error"
    assert overflow["error_code"] == "agent_tool_budget"
    assert overflow["max_tools_per_turn"] == 4
    assert "前 4 个" in overflow["instruction"]
    assert "延后" in overflow["instruction"]
    assert "下一轮" in overflow["instruction"]
    assert "不再允许调用工具" in overflow["instruction"]
    assert "findings 必须为空数组 []" in overflow["instruction"]
    assert "candidate_decisions" in overflow["instruction"]
    assert "secret-overflow.py" not in json.dumps(overflow, ensure_ascii=False)
    saved = checkpoint(database)
    assert saved["agent_calls"] == {
        "semantic": 6,
        "tool_read_file": 8,
    }


class HybridDeniedPathModel:
    def __init__(self, path):
        self.path = path
        self.turn_calls = 0

    async def review(self, prompt):
        del prompt
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del messages, tools
        self.turn_calls += 1
        if self.turn_calls > 1:
            pytest.fail("策略拒绝必须硬中断，不得回传可恢复 tool_result")
        return tool_turn(
            "denied-list", "list_files", {"side": "head", "path": self.path, "page": 1}
        )


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        ("secrets/", "sensitive_path"),
        ("dist/", "ignored_path"),
        ("/etc", "leading_slash"),
        ("../x", "parent_traversal"),
    ],
)
async def test_hybrid_path_policy_denial_is_hard_and_reason_only(tmp_path, caplog, path, reason):
    database = tmp_path / f"denied-{reason}.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = HybridDeniedPathModel(path)
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key=f"denied-{reason}")

    result = await runner.review(request)

    assert result.gate_status == "error"
    assert model.turn_calls == 1
    assert request.channel_calls[-1]["error_code"] == "evidence_path_denied"
    diagnostics = [
        record.review_diagnostic
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "evidence_path_denied"
    ]
    assert diagnostics
    assert diagnostics[-1]["evidence_diagnostics"] == {"reason": reason}
    saved = checkpoint(database)
    assert saved["error_code"] == "evidence_path_denied"
    assert saved["evidence_diagnostics"] == {"reason": reason}
    assert path not in json.dumps(saved)
    assert path not in caplog.text


async def test_hybrid_same_turn_error_and_success_keep_order_and_tool_ledger(tmp_path):
    class Model:
        def __init__(self):
            self.turn_calls = 0
            self.tool_results = []
            self.tool_ids = []

        async def review(self, prompt):
            del prompt
            return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            prompt = json.loads(messages[0]["content"])
            if self.turn_calls == 1:
                calls = (
                    AgentToolCall(
                        "bad-read",
                        "read_file",
                        {"side": "head", "path": "caller.ts", "start_line": 1},
                    ),
                    AgentToolCall(
                        "good-read",
                        "read_file",
                        {
                            "side": "head",
                            "path": "caller.ts",
                            "start_line": 1,
                            "end_line": 1,
                        },
                    ),
                )
                return AgentTurn(
                    "",
                    "tool_use",
                    tuple(
                        {
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": call.arguments,
                        }
                        for call in calls
                    ),
                    calls,
                )
            items = messages[-1]["content"]
            self.tool_ids.extend(item["tool_use_id"] for item in items)
            self.tool_results.extend(json.loads(item["content"]) for item in items)
            return _exclude_all(prompt, messages)

    database = tmp_path / "hybrid-two-tools.db"
    queue = SQLiteQueue(database)
    model = Model()
    result = await coordinator(gitlab=HybridGitLab(), model=model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-two-tools")
    )

    assert result.gate_status == "passed"
    assert model.tool_ids == ["bad-read", "good-read"]
    assert model.tool_results[0]["status"] == "error"
    assert model.tool_results[0]["error_code"] == "agent_invalid_tool_arguments"
    assert model.tool_results[0]["schema_issues"] == ["missing:end_line"]
    assert model.tool_results[1]["status"] == "ok"
    with sqlite3.connect(database) as db:
        saved = json.loads(db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0])
    assert saved["agent_calls"]["tool_read_file"] == 2


def _fenced_turn(text, marker):
    fenced = f"{marker}json\n{text}\n{marker}"
    return AgentTurn(fenced, "end_turn", ({"type": "text", "text": fenced},))


def _semantic_json_text():
    return json.dumps(
        {"summary": "复核完成。", "findings": [], "context_checks": [], "candidate_decisions": []}
    )


@pytest.mark.parametrize("marker", ["```", "~~~"])
async def test_hybrid_stage_two_terminal_json_accepts_single_json_fence(marker):
    class Model:
        def __init__(self):
            self.review_calls = 0
            self.turn_calls = 0

        async def review(self, prompt):
            del prompt
            self.review_calls += 1
            return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            prompt = json.loads(messages[0]["content"])
            turn = keep_with_evidence()(prompt, messages)
            return _fenced_turn(turn.text, marker)

    model = Model()
    gitlab = HybridGitLab()
    result = await coordinator(gitlab, model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "conditional"
    assert (model.review_calls, model.turn_calls) == (1, 1)


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        (f"Here is the review:\n{_semantic_json_text()}", "non_json"),
        (
            f"```json\n{_semantic_json_text()}\n```\ntrailing prose",
            "markdown_fence",
        ),
        (
            f"```json\n{_semantic_json_text()}\n```\n```json\n{_semantic_json_text()}\n```",
            "trailing_content",
        ),
        ("not-json", "json_syntax"),
        ('```json\n{"summary": "unterminated\n```', "unterminated_string"),
        (_semantic_json_text() + "\n{}", "trailing_content"),
        (
            '{"summary":"a","summary":"b","findings":[],"context_checks":[],'
            '"candidate_decisions":[]}',
            "schema",
        ),
        (
            '{"summary":"a","findings":[{"severity":"P2","path":"caller.ts","line":1,'
            '"line_type":"added","title":"t","body":"b","confidence":NaN,'
            '"evidence_ids":["diff:x"],"context_check_ids":[]}],'
            '"context_checks":[],"candidate_decisions":[]}',
            "schema",
        ),
    ],
)
async def test_hybrid_stage_two_terminal_json_failures_are_strict_and_diagnostic(
    tmp_path, caplog, raw, kind
):
    class Model:
        def __init__(self):
            self.turn_calls = 0

        async def review(self, prompt):
            del prompt
            return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            del messages, tools
            self.turn_calls += 1
            return AgentTurn(raw, "end_turn", ({"type": "text", "text": raw},))

    database = tmp_path / "hybrid-json.db"
    queue = SQLiteQueue(database)
    model = Model()
    caplog.set_level(logging.INFO, logger="ai_reviewer.review")
    result = await coordinator(HybridGitLab(), model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="hybrid-json")
    )

    assert result.gate_status == "error"
    assert model.turn_calls == 2
    failed = checkpoint(database)
    assert failed["status"] == "failed"
    assert failed["error_code"] == "invalid_semantic_model_schema"
    assert failed["json_diagnostics"]["kind"] == kind
    assert failed["json_diagnostics"]["response_chars"] > 0
    logged = [
        record.review_diagnostic["json_diagnostics"]
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("json_diagnostics")
    ]
    assert logged
    assert all(diagnostics["kind"] == kind for diagnostics in logged)
    assert "Here is the review" not in caplog.text
    assert "not-json" not in caplog.text


async def test_hybrid_semantic_empty_json_retry_feedback_does_not_request_findings():
    class Model:
        def __init__(self):
            self.turn_calls = 0
            self.feedback = None

        async def review(self, prompt):
            del prompt
            return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            prompt = json.loads(messages[0]["content"])
            if self.turn_calls == 1:
                return AgentTurn("", "end_turn", ({"type": "text", "text": ""},))
            self.feedback = json.loads(messages[-1]["content"])
            return keep_with_evidence()(prompt, messages)

    model = Model()
    result = await coordinator(HybridGitLab(), model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "conditional"
    assert model.turn_calls == 2
    assert model.feedback["json_diagnostics"] == {"response_chars": 0, "kind": "empty"}
    assert model.feedback["syntax_instruction"]
    assert "return findings" not in model.feedback["syntax_instruction"].lower()
    assert "candidate_decisions" in model.feedback["syntax_instruction"]


@pytest.mark.parametrize(
    "reads",
    [
        ((1, 2), (2, 3)),
        ((1, 1), (2, 2), (3, 3)),
    ],
)
async def test_hybrid_split_slices_satisfy_complete_file_absence_check(tmp_path, caplog, reads):
    check_id = "check:" + "a" * 12
    source = "def f():\n    return 1\n    return 2\n"

    class SplitReadModel:
        def __init__(self):
            self.turn_calls = 0

        async def review(self, prompt):
            del prompt
            return json.dumps(
                {
                    "summary": "初审摘要。",
                    "findings": [
                        finding(
                            title="缺少实现",
                            body="whenInitialized 没有返回初始化结果。",
                        )
                    ],
                }
            )

        async def review_turn(self, messages, *, tools):
            del tools
            self.turn_calls += 1
            prompt = json.loads(messages[0]["content"])
            if self.turn_calls == 1:
                return multi_tool_turn(
                    [
                        (
                            f"slice-{index}",
                            "read_file",
                            {
                                "side": "head",
                                "path": "caller.ts",
                                "start_line": start,
                                "end_line": end,
                            },
                        )
                        for index, (start, end) in enumerate(reads)
                    ]
                )
            source_ids = tool_result_ids(messages)
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [],
                    "context_checks": [
                        {
                            "check_id": check_id,
                            "check_type": "implementation",
                            "scope": "caller.ts",
                            "status": "complete",
                            "evidence_ids": source_ids,
                        }
                    ],
                    "candidate_decisions": [
                        {
                            "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                            "decision": "keep",
                            "evidence_ids": [diff_id, *source_ids],
                            "context_check_ids": [check_id],
                        }
                    ],
                }
            )

    gitlab = HybridGitLab(source=source)
    database = tmp_path / "split-slices.db"
    queue = SQLiteQueue(database)
    model = SplitReadModel()
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="split-slices")
    with caplog.at_level(logging.INFO):
        result = await runner.review(request)

    assert result.gate_status == "conditional"
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["evidence_completion"]["complete_read_paths"] == [[HEAD, "caller.ts"]]
    source_records = [
        value
        for identity, value in saved["evidence_metadata"].items()
        if identity.startswith("source:")
    ]
    assert len(source_records) == len(reads)
    assert all(record["complete_file"] is False for record in source_records)
    assert not [
        record
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == "evidence_incomplete"
    ]
    turns = model.turn_calls
    reused = await runner.review(request)
    assert reused.gate_status == "conditional"
    assert model.turn_calls == turns
    with sqlite3.connect(database) as db:
        stored = json.loads(db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0])
        source_identity = next(
            identity for identity in stored["evidence_metadata"] if identity.startswith("source:")
        )
        stored["evidence_metadata"][source_identity]["total_lines"] += 1
        db.execute(
            "UPDATE review_checkpoints SET result_json = ?",
            (json.dumps(stored),),
        )
    tampered = await runner.review(request)
    assert tampered.gate_status == "error"
    assert "invalid_agent_checkpoint" in gitlab.published[-1][1]
    assert model.turn_calls == turns


async def test_checkpoint_rejects_zero_start_nonempty_source_record(tmp_path):
    database = tmp_path / "zero-start-checkpoint.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = StageTwoModel(
        [finding()],
        keep_with_evidence(),
        read_path="caller.ts",
        read_lines=(1, 2),
    )
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="zero-start-checkpoint")

    result = await runner.review(request)

    assert result.gate_status == "conditional"
    turns = model.turn_calls
    with sqlite3.connect(database) as db:
        stored = json.loads(db.execute("SELECT result_json FROM review_checkpoints").fetchone()[0])
    metadata = stored["evidence_metadata"]
    old_identity = next(identity for identity in metadata if identity.startswith("source:"))
    record = metadata.pop(old_identity)
    assert record["total_lines"] > 0
    record.update(
        start_line=0,
        end_line=record["total_lines"],
        complete_file=True,
        truncated=False,
    )
    raw = "\0".join(
        str(record[key]) for key in ("sha", "path", "start_line", "end_line", "content_hash")
    )
    new_identity = "source:" + hashlib.sha256(raw.encode()).hexdigest()[:24]
    metadata[new_identity] = record
    stored["evidence_refs"] = [
        [new_identity if item == old_identity else item for item in ref]
        for ref in stored["evidence_refs"]
    ]
    stored["evidence_completion"]["complete_read_paths"] = []
    with sqlite3.connect(database) as db:
        db.execute(
            "UPDATE review_checkpoints SET result_json = ?",
            (json.dumps(stored),),
        )

    rejected = await runner.review(request)

    assert rejected.gate_status == "error"
    assert "invalid_agent_checkpoint" in gitlab.published[-1][1]
    assert model.turn_calls == turns


class FinalTurnRetryModel:
    """复核第 6 轮交纯文本，第 7 轮无工具格式重试交合法语义 JSON。"""

    NON_JSON = "FINAL_ROUND_NON_JSON_SENTINEL_9f3a"

    def __init__(self, *, final="success"):
        self.final = final
        self.review_calls = 0
        self.turn_calls = 0
        self.tool_calls = 0
        self.allow_tools = []
        self.retry_feedback = None

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.turn_calls += 1
        allow_tools = model_call_context.get()["allow_tools"]
        self.allow_tools.append(allow_tools)
        prompt = json.loads(messages[0]["content"])
        if allow_tools:
            self.tool_calls += 1
            return tool_turn(
                f"read-{self.tool_calls}",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 2},
            )
        if isinstance(messages[-1]["content"], list) or self.final == "non_json_again":
            # 第 6 轮末工具轮之后，以及再次交纯文本的第 7 轮。
            if not isinstance(messages[-1]["content"], list):
                self.retry_feedback = json.loads(messages[-1]["content"])
            return AgentTurn(self.NON_JSON, "end_turn", ({"type": "text", "text": self.NON_JSON},))
        # 第 7 轮：必须收到安全格式反馈，且不得再提示可用工具。
        self.retry_feedback = json.loads(messages[-1]["content"])
        if self.final == "tool_use":
            return tool_turn(
                "late-tool",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 2},
            )
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "keep",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                ],
            }
        )


async def test_hybrid_final_turn_non_json_retries_once_without_tools(tmp_path, caplog):
    from test_worker import event_payload

    from ai_reviewer.worker import ReviewWorker

    database = tmp_path / "final-turn-retry.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = FinalTurnRetryModel()
    worker = ReviewWorker(
        queue,
        coordinator(gitlab, model, checkpoint_store=queue),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev"}),
        max_attempts=3,
        retry_delay_seconds=1,
        max_review_model_calls=64,
    )

    with caplog.at_level(logging.INFO):
        queue.enqueue("final-turn-retry", event_payload())
        assert await worker.run_once() == "processed"

    assert gitlab.published[-1][0] == "conditional"
    assert model.review_calls == 1
    assert model.turn_calls == 7
    assert model.allow_tools == [True] * 5 + [False, False]
    assert model.tool_calls == 5
    feedback = model.retry_feedback
    assert feedback["validation_error"] == "invalid_semantic_model_schema"
    assert feedback["json_diagnostics"]["kind"] == "non_json"
    assert feedback["syntax_instruction"]
    assert "仍可调用只读工具" not in feedback["instruction"]
    assert "不得包含任何解释文字或 Markdown 代码块" in feedback["instruction"]
    assert "只输出单个合法纯 JSON 对象" in feedback["instruction"]
    assert "findings 必须为空数组 []" in feedback["instruction"]
    assert "candidate_decisions" in feedback["instruction"]
    # 原始非 JSON 文本不进入日志或 checkpoint。
    assert model.NON_JSON not in caplog.text
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["agent_calls"] == {
        "semantic": 7,
        "semantic_format_retry": 1,
        "tool_read_file": 5,
    }
    assert [call["stage"] for call in saved["channel_calls"]] == ["initial"] + ["semantic"] * 7
    assert saved["model_calls"] == 8
    assert model.NON_JSON not in json.dumps(saved, ensure_ascii=False)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT model_calls FROM review_budgets").fetchone()[0] == 8

    # 成功 checkpoint 校验后可复用，不再发起模型调用。
    queue.enqueue("final-turn-reuse", event_payload())
    assert await worker.run_once() == "processed"
    assert gitlab.published[-1][0] == "conditional"
    assert (model.review_calls, model.turn_calls) == (1, 7)


async def test_hybrid_final_turn_retry_still_non_json_fails_closed(tmp_path):
    database = tmp_path / "final-turn-fail.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = FinalTurnRetryModel(final="non_json_again")
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="final-turn-fail"))

    assert result.gate_status == "error"
    assert model.turn_calls == 7
    assert model.allow_tools == [True] * 5 + [False, False]
    report = gitlab.published[-1][1]
    assert "`invalid_semantic_model_schema` × 1" in report  # noqa: RUF001
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["agent_calls"]["semantic"] == 7
    assert saved["agent_calls"]["semantic_format_retry"] == 1
    semantic_errors = [
        call
        for call in saved["channel_calls"]
        if call.get("error_code") == "invalid_semantic_model_schema"
    ]
    assert len(semantic_errors) == 1


async def test_hybrid_final_turn_retry_tool_use_fails_closed(tmp_path):
    database = tmp_path / "final-turn-tool.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = FinalTurnRetryModel(final="tool_use")
    runner = coordinator(gitlab, model, checkpoint_store=queue)

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="final-turn-tool"))

    assert result.gate_status == "error"
    assert model.turn_calls == 7
    assert "`agent_stage_budget` × 1" in gitlab.published[-1][1]  # noqa: RUF001
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["agent_calls"]["semantic"] == 7
    assert saved["channel_calls"][-1]["error_code"] == "agent_stage_budget"
    assert len(saved["channel_calls"]) == 8


async def test_hybrid_final_turn_retry_budget_exhausted(tmp_path):
    database = tmp_path / "final-turn-budget.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = FinalTurnRetryModel()
    runner = coordinator(
        gitlab,
        model,
        checkpoint_store=queue,
        limits=DiffLimits(100, 200_000, 120_000, 10, 7),
    )

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="final-turn-budget"))

    # 初审 1 次 + 复核 6 次已耗尽显式预算，第 7 轮不得暗增额度。
    assert result.gate_status == "conditional"
    assert model.turn_calls == 6
    report = gitlab.published[-1][1]
    assert "超出模型调用预算" in report
    assert "`model_call_budget`" not in report
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "model_call_budget"
    assert saved["agent_calls"]["semantic"] == 6
    assert saved["agent_calls"]["semantic_format_retry"] == 1


class _CompletionStub:
    def restore_completion(self, payload, *, mirror=False):
        del payload, mirror


class _CheckpointRepositoryStub:
    head_sha = HEAD
    base_sha = "b" * 40
    excluded_paths = frozenset()
    max_context_chars = MAX_CONTEXT_CHARS

    def new_batch(self):
        return _CompletionStub()


def _failed_checkpoint_payload(*, mode, semantic_calls, format_retry):
    if mode == "hybrid":
        agent_calls = {"semantic": semantic_calls}
    else:
        agent_calls = {"initial": 1, "semantic": semantic_calls}
    stages = ["initial"] + ["semantic"] * semantic_calls
    if format_retry is not None:
        agent_calls["semantic_format_retry"] = format_retry
    channel_calls = [
        {
            "channel": "default",
            "model": "review-model",
            "fingerprint": "single-channel",
            "stage": stage,
            "batch": 0,
            "error_code": None,
        }
        for stage in stages
    ]
    return {
        "status": "failed",
        "chunk_ids": ["chunk-1"],
        "channel_calls": channel_calls,
        "model_calls": len(channel_calls),
        "agent_calls": agent_calls,
        "evidence_files": [],
        "context_chars": 0,
        "evidence_completion": {},
        "error_code": "invalid_semantic_model_schema",
        "stage": "semantic",
        "schema_issues": ["json_invalid"],
    }


@pytest.mark.parametrize("mode", ["hybrid", "agent"])
@pytest.mark.parametrize(
    ("format_retry", "accepted"),
    [(1, True), (0, False), (None, False), (True, False)],
)
def test_extended_turn_checkpoint_requires_recorded_format_retry(mode, format_retry, accepted):
    from ai_reviewer.review import _agent_checkpoint_state

    batch = SimpleNamespace(input=SimpleNamespace(chunk_ids=("chunk-1",)))
    payload = _failed_checkpoint_payload(
        mode=mode,
        semantic_calls=MAX_SEMANTIC_STAGE_TURNS + 1,
        format_retry=format_retry,
    )

    state = _agent_checkpoint_state(
        batch,
        payload,
        _CheckpointRepositoryStub(),
        review_mode=mode,
        max_calls=24,
        channel_count=1,
    )

    assert (state is not None) is accepted
    if accepted:
        assert state[0]["semantic"] == MAX_SEMANTIC_STAGE_TURNS + 1


async def test_multichannel_hybrid_final_turn_retry_does_not_rotate(tmp_path):
    class Primary:
        NON_JSON = "MULTICHANNEL_FINAL_NON_JSON_SENTINEL"

        def __init__(self):
            self.review_calls = 0
            self.turn_calls = 0
            self.allow_tools = []

        async def review(self, prompt):
            del prompt
            self.review_calls += 1
            return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            del tools
            from ai_reviewer.model import model_call_context

            self.turn_calls += 1
            allow_tools = model_call_context.get()["allow_tools"]
            self.allow_tools.append(allow_tools)
            prompt = json.loads(messages[0]["content"])
            if allow_tools:
                return tool_turn(
                    f"read-{self.turn_calls}",
                    "read_file",
                    {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 2},
                )
            if isinstance(messages[-1]["content"], list):
                return AgentTurn(
                    self.NON_JSON,
                    "end_turn",
                    ({"type": "text", "text": self.NON_JSON},),
                )
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [],
                    "context_checks": [],
                    "candidate_decisions": [
                        {
                            "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                            "decision": "keep",
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                    ],
                }
            )

    class Backup:
        def __init__(self):
            self.review_calls = 0
            self.turn_calls = 0

        async def review(self, prompt):
            del prompt
            self.review_calls += 1
            raise AssertionError("备份渠道不应被使用")

        async def review_turn(self, messages, *, tools):
            del messages, tools
            self.turn_calls += 1
            raise AssertionError("备份渠道不应被使用")

    primary, backup = Primary(), Backup()
    channels = FakeChannels((("primary", primary), ("backup", backup)))
    runner = coordinator(
        gitlab=HybridGitLab(),
        model=object(),
        channels=channels,
        checkpoint_store=SQLiteQueue(tmp_path / "multichannel-final.db"),
    )

    result = await runner.review(ReviewRequest(7, 3, HEAD, checkpoint_key="multichannel-final"))

    assert result.gate_status == "conditional"
    assert primary.allow_tools == [True] * 5 + [False, False]
    assert primary.turn_calls == 7
    assert (backup.review_calls, backup.turn_calls) == (0, 0)
    assert channels.failures == []


class _EnvelopeViolationModel:
    RAW_SENTINEL = "SEMANTIC_RAW_RESPONSE_SENTINEL_5c1d"
    CANDIDATE_TITLE = "SEMANTIC_CANDIDATE_TITLE_SENTINEL_77a0"
    CANDIDATE_BODY = "SEMANTIC_CANDIDATE_BODY_SENTINEL_91ef"

    def __init__(self, case):
        self.case = case
        self.review_calls = 0
        self.turn_calls = 0

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps(
            {
                "summary": "初审摘要。",
                "findings": [finding(title=self.CANDIDATE_TITLE, body=self.CANDIDATE_BODY)],
            }
        )

    async def review_turn(self, messages, *, tools):
        del tools
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        candidate_id = prompt["candidate_review"][0]["candidate_id"]
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        decision = {
            "candidate_id": candidate_id,
            "decision": "keep",
            "evidence_ids": [diff_id],
            "context_check_ids": [],
        }
        payload = {
            "summary": self.RAW_SENTINEL,
            "findings": [],
            "context_checks": [],
            "candidate_decisions": [],
        }
        if self.case in {"findings_present", "findings_present_and_missing"}:
            payload["findings"] = [
                {
                    **finding(title=self.CANDIDATE_TITLE, body=self.CANDIDATE_BODY),
                    "evidence_ids": [diff_id],
                    "context_check_ids": [],
                }
            ]
        if self.case in {
            "findings_present",
            "candidate_decisions_unexpected",
            "candidate_decisions_duplicate",
        }:
            payload["candidate_decisions"] = [decision]
        if self.case == "candidate_decisions_unexpected":
            payload["candidate_decisions"].append(
                {
                    "candidate_id": "candidate:" + "f" * 24,
                    "decision": "exclude",
                    "evidence_ids": [diff_id],
                    "context_check_ids": [],
                }
            )
        if self.case == "candidate_decisions_duplicate":
            payload["candidate_decisions"].append({**decision, "decision": "exclude"})
        return end_turn(payload)


_ENVELOPE_DIAGNOSTICS = {
    "findings_present": (
        ["findings_present"],
        {
            "findings_count": 1,
            "expected_candidate_count": 1,
            "decision_count": 1,
            "missing_count": 0,
            "unexpected_count": 0,
            "duplicate_count": 0,
        },
    ),
    "candidate_decisions_missing": (
        ["candidate_decisions_missing"],
        {
            "findings_count": 0,
            "expected_candidate_count": 1,
            "decision_count": 0,
            "missing_count": 1,
            "unexpected_count": 0,
            "duplicate_count": 0,
        },
    ),
    "candidate_decisions_unexpected": (
        ["candidate_decisions_unexpected"],
        {
            "findings_count": 0,
            "expected_candidate_count": 1,
            "decision_count": 2,
            "missing_count": 0,
            "unexpected_count": 1,
            "duplicate_count": 0,
        },
    ),
    "candidate_decisions_duplicate": (
        ["candidate_decisions_duplicate"],
        {
            "findings_count": 0,
            "expected_candidate_count": 1,
            "decision_count": 2,
            "missing_count": 0,
            "unexpected_count": 0,
            "duplicate_count": 1,
        },
    ),
    "findings_present_and_missing": (
        ["findings_present", "candidate_decisions_missing"],
        {
            "findings_count": 1,
            "expected_candidate_count": 1,
            "decision_count": 0,
            "missing_count": 1,
            "unexpected_count": 0,
            "duplicate_count": 0,
        },
    ),
}


@pytest.mark.parametrize(
    ("case", "expected_issues", "expected_diagnostics"),
    [(case, *values) for case, values in _ENVELOPE_DIAGNOSTICS.items()],
)
async def test_hybrid_semantic_verification_diagnostics_are_safe(
    tmp_path, caplog, case, expected_issues, expected_diagnostics
):
    database = tmp_path / f"semantic-diagnostics-{case}.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = _EnvelopeViolationModel(case)
    caplog.set_level(logging.INFO, logger="ai_reviewer.review")

    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key=f"semantic-diagnostics-{case}")
    )

    assert result.gate_status == "error"
    assert "findings=0" in gitlab.published[-1][1]
    assert model.review_calls == 1
    # 首次违规 + 唯一 1 次无工具纠偏仍违规。
    assert model.turn_calls == 2
    records = [
        record.review_diagnostic
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code")
        == "semantic_verification_failed"
    ]
    assert len(records) == 3
    assert all(record["schema_issues"] == expected_issues for record in records)
    assert all(record["semantic_diagnostics"] == expected_diagnostics for record in records)
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "semantic_verification_failed"
    assert saved["schema_issues"] == expected_issues
    assert saved["semantic_diagnostics"] == expected_diagnostics
    assert saved["agent_calls"] == {"semantic": 2, "semantic_format_retry": 1}
    for forbidden in (
        model.RAW_SENTINEL,
        model.CANDIDATE_TITLE,
        model.CANDIDATE_BODY,
        "def f()",
    ):
        assert forbidden not in caplog.text
        assert forbidden not in json.dumps(saved, ensure_ascii=False)


class _EnvelopeRoundSevenModel:
    ROUND_SIX_SENTINEL = "ROUND_SIX_INVALID_ENVELOPE_SENTINEL_3b9e"

    def __init__(self):
        self.review_calls = 0
        self.turn_calls = 0
        self.tool_calls = 0
        self.allow_tools = []
        self.fifth_tool_instruction = None
        self.round_seven_feedback = None
        self.candidate_id = None

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.turn_calls += 1
        allow_tools = model_call_context.get()["allow_tools"]
        self.allow_tools.append(allow_tools)
        prompt = json.loads(messages[0]["content"])
        self.candidate_id = prompt["candidate_review"][0]["candidate_id"]
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        if allow_tools:
            self.tool_calls += 1
            return tool_turn(
                f"read-{self.tool_calls}",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 2},
            )
        if self.turn_calls == 6:
            # 第 6 轮基于第 5 轮工具回包交卷，但误把候选复制进 findings。
            tool_result = json.loads(messages[-1]["content"][-1]["content"])
            self.fifth_tool_instruction = tool_result["evidence_completion"]["instruction"]
            return end_turn(
                {
                    "summary": self.ROUND_SIX_SENTINEL,
                    "findings": [
                        {
                            **finding(title=self.ROUND_SIX_SENTINEL),
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                    ],
                    "context_checks": [],
                    "candidate_decisions": [
                        {
                            "candidate_id": self.candidate_id,
                            "decision": "keep",
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                    ],
                }
            )
        self.round_seven_feedback = json.loads(messages[-1]["content"])
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": self.candidate_id,
                        "decision": "keep",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                ],
            }
        )


async def test_hybrid_round_six_semantic_violation_recovers_in_no_tool_round_seven(
    tmp_path, caplog
):
    from test_worker import event_payload

    from ai_reviewer.worker import ReviewWorker

    database = tmp_path / "semantic-round-seven.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = _EnvelopeRoundSevenModel()
    worker = ReviewWorker(
        queue,
        coordinator(gitlab, model, checkpoint_store=queue),
        allowed_projects=frozenset({7}),
        allowed_target_branches=frozenset({"dev"}),
        max_attempts=3,
        retry_delay_seconds=1,
        max_review_model_calls=64,
    )

    with caplog.at_level(logging.INFO):
        queue.enqueue("semantic-round-seven", event_payload())
        assert await worker.run_once() == "processed"

    assert gitlab.published[-1][0] == "conditional"
    assert model.review_calls == 1
    assert model.turn_calls == 7
    assert model.allow_tools == [True] * 5 + [False, False]
    assert model.tool_calls == 5
    instruction = model.fifth_tool_instruction
    assert "findings 必须为空数组 []" in instruction
    assert "candidate_decisions" in instruction
    assert "恰好返回一条裁决" in instruction
    feedback = model.round_seven_feedback
    assert feedback["validation_error"] == "semantic_verification_failed"
    assert feedback["schema_issues"] == ["findings_present"]
    assert feedback["semantic_diagnostics"] == {
        "findings_count": 1,
        "expected_candidate_count": 1,
        "decision_count": 1,
        "missing_count": 0,
        "unexpected_count": 0,
        "duplicate_count": 0,
    }
    assert feedback["expected_candidate_ids"] == [model.candidate_id]
    assert "禁止调用任何工具" in feedback["instruction"]
    assert "findings 必须为空数组 []" in feedback["instruction"]
    assert "candidate_decisions" in feedback["instruction"]
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["agent_calls"] == {
        "semantic": 7,
        "semantic_format_retry": 1,
        "tool_read_file": 5,
    }
    assert saved["model_calls"] == 8
    assert [call["stage"] for call in saved["channel_calls"]] == ["initial"] + ["semantic"] * 7
    assert model.ROUND_SIX_SENTINEL not in caplog.text
    assert model.ROUND_SIX_SENTINEL not in json.dumps(saved, ensure_ascii=False)
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT model_calls FROM review_budgets").fetchone()[0] == 8


class _EarlyEnvelopeRetryModel:
    def __init__(self):
        self.review_calls = 0
        self.turn_calls = 0
        self.allow_tools = []
        self.feedback = None

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.turn_calls += 1
        self.allow_tools.append(model_call_context.get()["allow_tools"])
        prompt = json.loads(messages[0]["content"])
        candidate_id = prompt["candidate_review"][0]["candidate_id"]
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        if self.turn_calls == 1:
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [
                        {
                            **finding(),
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                    ],
                    "context_checks": [],
                    "candidate_decisions": [
                        {
                            "candidate_id": candidate_id,
                            "decision": "keep",
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                    ],
                }
            )
        self.feedback = json.loads(messages[-1]["content"])
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": candidate_id,
                        "decision": "keep",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                ],
            }
        )


async def test_hybrid_early_semantic_violation_correction_is_single_no_tool_turn(tmp_path):
    database = tmp_path / "semantic-early-correction.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = _EarlyEnvelopeRetryModel()

    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="semantic-early-correction")
    )

    assert result.gate_status == "conditional"
    assert model.turn_calls == 2
    assert model.allow_tools == [True, False]
    assert model.feedback["validation_error"] == "semantic_verification_failed"
    assert model.feedback["expected_candidate_ids"]
    assert "findings 必须为空数组 []" in model.feedback["instruction"]
    assert "禁止调用任何工具" in model.feedback["instruction"]
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["agent_calls"] == {"semantic": 2, "semantic_format_retry": 1}


class _ConsumedFormatRetryModel:
    def __init__(self):
        self.review_calls = 0
        self.turn_calls = 0
        self.tool_calls = 0
        self.allow_tools = []

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.turn_calls += 1
        allow_tools = model_call_context.get()["allow_tools"]
        self.allow_tools.append(allow_tools)
        prompt = json.loads(messages[0]["content"])
        candidate_id = prompt["candidate_review"][0]["candidate_id"]
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        if self.turn_calls == 1:
            return AgentTurn("not-json", "end_turn", ({"type": "text", "text": "not-json"},))
        if allow_tools:
            self.tool_calls += 1
            return tool_turn(
                f"read-{self.tool_calls}",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 2},
            )
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [
                    {
                        **finding(),
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                ],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": candidate_id,
                        "decision": "keep",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                ],
            }
        )


async def test_hybrid_consumed_format_retry_fails_closed_on_semantic_violation(tmp_path):
    database = tmp_path / "semantic-consumed-format-retry.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = _ConsumedFormatRetryModel()

    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="semantic-consumed-format-retry")
    )

    assert result.gate_status == "error"
    assert "findings=0" in gitlab.published[-1][1]
    # 早轮 invalid_semantic_model_schema 已消耗唯一格式重试；第 6 轮
    # semantic_verification_failed 必须立即失败，不进入第 7/8 轮。
    assert model.turn_calls == 6
    assert model.allow_tools == [True] * 5 + [False]
    assert model.tool_calls == 4
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "semantic_verification_failed"
    assert saved["schema_issues"] == ["findings_present"]
    assert saved["agent_calls"]["semantic"] == 6
    assert saved["agent_calls"]["semantic_format_retry"] == 1


class _CorrectionEvidenceGateModel:
    def __init__(self, *, forged_evidence):
        self.forged_evidence = forged_evidence
        self.review_calls = 0
        self.turn_calls = 0
        self.allow_tools = []

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.turn_calls += 1
        self.allow_tools.append(model_call_context.get()["allow_tools"])
        prompt = json.loads(messages[0]["content"])
        candidate_id = prompt["candidate_review"][0]["candidate_id"]
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        if self.turn_calls == 1:
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [
                        {
                            **finding(),
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                    ],
                    "context_checks": [],
                    "candidate_decisions": [
                        {
                            "candidate_id": candidate_id,
                            "decision": "keep",
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                    ],
                }
            )
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": candidate_id,
                        "decision": "keep",
                        "evidence_ids": (
                            ["source:" + "0" * 64] if self.forged_evidence else [diff_id]
                        ),
                        "context_check_ids": [],
                    }
                ],
            }
        )


async def test_hybrid_semantic_correction_cannot_bypass_evidence_gate(tmp_path):
    database = tmp_path / "semantic-correction-evidence.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = _CorrectionEvidenceGateModel(forged_evidence=True)

    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="semantic-correction-evidence")
    )

    assert result.gate_status == "error"
    assert "findings=0" in gitlab.published[-1][1]
    assert model.turn_calls == 2
    assert model.allow_tools == [True, False]
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "invalid_evidence_reference"
    assert saved["agent_calls"]["semantic_format_retry"] == 1


class _AgentAbsenceCorrectionGateModel:
    CHECK_ID = "check:" + "a" * 12

    def __init__(self):
        self.semantic_calls = 0
        self.allow_tools = []

    async def review(self, prompt):
        del prompt
        raise AssertionError("agent mode does not use the no-tool review entrypoint")

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.allow_tools.append(model_call_context.get()["allow_tools"])
        prompt = json.loads(messages[0]["content"])
        if prompt["stage"] == "initial":
            if len(messages) == 1:
                return tool_turn(
                    "initial-read",
                    "read_file",
                    {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 2},
                )
            source_id = tool_result_ids(messages)[0]
            candidate = {
                **finding(title="缺少实现", body="代码未实现请求 ID 返回，调用方无法继续处理。"),
                "evidence_ids": [source_id],
                "context_check_ids": [self.CHECK_ID],
            }
            return end_turn(
                {
                    "summary": "初审完成。",
                    "findings": [candidate],
                    "context_checks": [
                        {
                            "check_id": self.CHECK_ID,
                            "check_type": "implementation",
                            "scope": "caller.ts",
                            "status": "complete",
                            "evidence_ids": [source_id],
                        }
                    ],
                    "candidate_decisions": [],
                }
            )
        self.semantic_calls += 1
        candidate_id = prompt["candidate_review"][0]["candidate_id"]
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        if self.semantic_calls == 1:
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [
                        {
                            **finding(
                                title="缺少实现",
                                body="代码未实现请求 ID 返回，调用方无法继续处理。",
                            ),
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                    ],
                    "context_checks": [],
                    "candidate_decisions": [
                        {
                            "candidate_id": candidate_id,
                            "decision": "keep",
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                    ],
                }
            )
        # 后续无工具纠偏已把 findings 固定为 []，但仍遗漏缺失类核查。
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": candidate_id,
                        "decision": "keep",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                ],
            }
        )


async def test_agent_semantic_correction_cannot_bypass_absence_gate(tmp_path):
    database = tmp_path / "agent-semantic-absence-gate.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab(source="def provision():\n    return request_id\n")
    model = _AgentAbsenceCorrectionGateModel()

    result = await coordinator(gitlab, model, mode="agent", checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="agent-semantic-absence-gate")
    )

    assert result.gate_status == "error"
    assert "findings=0" in gitlab.published[-1][1]
    # 初审 2 轮(读源码 + 交卷)，复核第 1 轮信封违规、第 2 轮无工具纠偏，
    # 之后持续遗漏缺失核查，最终在第 5 轮上限内失败关闭。
    assert model.semantic_calls == MAX_SEMANTIC_STAGE_TURNS - 1
    assert model.allow_tools[-5:] == [True, False, True, True, True]
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "context_check_required"
    assert saved["agent_calls"]["semantic_format_retry"] == 1


class _ScriptedSemanticModel:
    """按轮次返回语义交卷内容，供引用诊断与纠偏行为测试复用。"""

    def __init__(self, findings, submissions):
        self.findings = findings
        self.submissions = submissions
        self.review_calls = 0
        self.turn_calls = 0
        self.allow_tools = []
        self.feedbacks = []

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": self.findings})

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.turn_calls += 1
        self.allow_tools.append(model_call_context.get()["allow_tools"])
        prompt = json.loads(messages[0]["content"])
        if self.turn_calls > 1:
            self.feedbacks.append(json.loads(messages[-1]["content"]))
        submit = self.submissions[min(self.turn_calls - 1, len(self.submissions) - 1)]
        return submit(prompt)


def _reject_with_evidence(prompt, evidence_ids):
    return end_turn(
        {
            "summary": "复核完成。",
            "findings": [],
            "context_checks": [],
            "candidate_decisions": [
                {
                    "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                    "decision": "exclude",
                    "evidence_ids": evidence_ids,
                    "context_check_ids": [],
                }
            ],
        }
    )


def _classify(prefix_counts):
    return {
        "diff": 0,
        "source": 0,
        "locator": 0,
        "other": 0,
        **prefix_counts,
    }


@pytest.mark.parametrize(
    ("invalid_ids", "expected"),
    [
        (
            ["source:" + "b" * 64],
            {
                "invalid_count": 1,
                "unknown_count": 0,
                "format_invalid_count": 1,
                "prefix_counts": _classify({"source": 1}),
            },
        ),
        (
            ["source:" + "b" * 12],
            {
                "invalid_count": 1,
                "unknown_count": 0,
                "format_invalid_count": 1,
                "prefix_counts": _classify({"source": 1}),
            },
        ),
        (
            ["src/secret_path.py"],
            {
                "invalid_count": 1,
                "unknown_count": 0,
                "format_invalid_count": 1,
                "prefix_counts": _classify({"other": 1}),
            },
        ),
        (
            ["source:" + "b" * 24],
            {
                "invalid_count": 1,
                "unknown_count": 1,
                "format_invalid_count": 0,
                "prefix_counts": _classify({"source": 1}),
            },
        ),
        (
            ["diff:" + "c" * 24],
            {
                "invalid_count": 1,
                "unknown_count": 1,
                "format_invalid_count": 0,
                "prefix_counts": _classify({"diff": 1}),
            },
        ),
    ],
    ids=["source-64", "source-truncated", "file-path", "unknown-source", "unknown-diff"],
)
async def test_hybrid_reference_diagnostics_classify_safely(
    tmp_path, caplog, request, invalid_ids, expected
):
    database = tmp_path / f"reference-classify-{request.node.callspec.id}.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = _ScriptedSemanticModel(
        [finding()],
        [lambda prompt: _reject_with_evidence(prompt, list(invalid_ids))],
    )

    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, model, checkpoint_store=queue).review(
            ReviewRequest(7, 3, HEAD, checkpoint_key="reference-classify")
        )

    assert result.gate_status == "error"
    # 首次非法引用触发唯一 1 次无工具纠偏，第二次仍非法则立即失败关闭。
    assert model.turn_calls == 2
    assert model.allow_tools == [True, False]
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "invalid_evidence_reference"
    assert saved["schema_issues"] == []
    assert saved["evidence_diagnostics"] == {
        "source": "candidate_decision_reference",
        **expected,
    }
    terminal = [
        record.review_diagnostic["evidence_diagnostics"]
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code")
        == "invalid_evidence_reference"
        and "round" not in record.review_diagnostic
    ]
    assert terminal == [saved["evidence_diagnostics"]]
    rendered = json.dumps(saved, ensure_ascii=False)
    for forbidden in invalid_ids:
        assert forbidden not in caplog.text
        assert forbidden not in rendered


async def test_hybrid_reference_diagnostics_cover_every_candidate(tmp_path):
    first = finding()
    second = finding(title="第二处同路径候选", body="另一个需要独立复核的变更行问题。")
    database = tmp_path / "reference-multi-candidate.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()

    def submit(prompt):
        decisions = []
        for index, item in enumerate(prompt["candidate_review"]):
            evidence_ids = ["source:" + "1" * 64] if index == 0 else ["src/secret_path.py"]
            decisions.append(
                {
                    "candidate_id": item["candidate_id"],
                    "decision": "exclude",
                    "evidence_ids": evidence_ids,
                    "context_check_ids": [],
                }
            )
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": decisions,
            }
        )

    model = _ScriptedSemanticModel([first, second], [submit])
    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="reference-multi-candidate")
    )

    assert result.gate_status == "error"
    saved = checkpoint(database)
    assert saved["error_code"] == "invalid_evidence_reference"
    assert saved["evidence_diagnostics"] == {
        "source": "candidate_decision_reference",
        "invalid_count": 2,
        "unknown_count": 0,
        "format_invalid_count": 2,
        "prefix_counts": _classify({"source": 1, "other": 1}),
    }
    rendered = json.dumps(saved, ensure_ascii=False)
    assert "src/secret_path.py" not in rendered
    assert "source:" + "1" * 64 not in rendered


async def test_hybrid_duplicate_context_check_id_diagnostics_are_safe(tmp_path):
    check = {
        "check_id": "check:" + "d" * 12,
        "check_type": "implementation",
        "scope": "caller.ts",
        "status": "complete",
        "evidence_ids": [],
    }

    def submit(prompt):
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        check["evidence_ids"] = [diff_id]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [dict(check), dict(check)],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "exclude",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [],
                    }
                ],
            }
        )

    database = tmp_path / "reference-duplicate-check.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = _ScriptedSemanticModel([finding()], [submit])

    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="reference-duplicate-check")
    )

    assert result.gate_status == "error"
    assert model.turn_calls == 2
    saved = checkpoint(database)
    assert saved["error_code"] == "invalid_context_check"
    assert saved["evidence_diagnostics"] == {
        "source": "context_check_id",
        "duplicate_check_count": 1,
        "missing_check_count": 0,
    }
    assert "check:" not in json.dumps(saved, ensure_ascii=False)


async def test_hybrid_unknown_candidate_context_check_diagnostics_are_safe(tmp_path):
    missing_check = "check:" + "f" * 12

    def submit(prompt):
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": prompt["candidate_review"][0]["candidate_id"],
                        "decision": "exclude",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [missing_check],
                    }
                ],
            }
        )

    database = tmp_path / "reference-missing-check.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = _ScriptedSemanticModel([finding()], [submit])

    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="reference-missing-check")
    )

    assert result.gate_status == "error"
    assert model.turn_calls == 2
    saved = checkpoint(database)
    assert saved["error_code"] == "invalid_context_check"
    assert saved["evidence_diagnostics"] == {
        "source": "candidate_context_check",
        "duplicate_check_count": 0,
        "missing_check_count": 1,
    }
    assert missing_check not in json.dumps(saved, ensure_ascii=False)


class _RoundSixReferenceRetryModel:
    """前 5 轮取证，第 6 轮抄错 24 位证据 ID，第 7 轮按安全纠偏反馈修正。"""

    def __init__(self):
        self.review_calls = 0
        self.turn_calls = 0
        self.tool_calls = 0
        self.allow_tools = []
        self.feedback = None
        self.source_ids = []
        self.candidate_id = None

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.turn_calls += 1
        self.allow_tools.append(model_call_context.get()["allow_tools"])
        prompt = json.loads(messages[0]["content"])
        candidate_id = prompt["candidate_review"][0]["candidate_id"]
        self.candidate_id = candidate_id
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        if model_call_context.get()["allow_tools"]:
            self.tool_calls += 1
            return tool_turn(
                f"read-{self.tool_calls}",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 2},
            )
        if self.turn_calls == 6:
            self.source_ids = [
                identity
                for block in messages[-1]["content"]
                if block.get("type") == "tool_result"
                for identity in [json.loads(block["content"]).get("evidence_id")]
                if identity
            ]
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [],
                    "context_checks": [],
                    "candidate_decisions": [
                        {
                            "candidate_id": candidate_id,
                            "decision": "keep",
                            "evidence_ids": [diff_id, "source:" + "0" * 24],
                            "context_check_ids": [],
                        }
                    ],
                }
            )
        self.feedback = json.loads(messages[-1]["content"])
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": candidate_id,
                        "decision": "keep",
                        "evidence_ids": [diff_id, *self.source_ids],
                        "context_check_ids": [],
                    }
                ],
            }
        )


async def test_hybrid_round_six_reference_error_recovers_in_no_tool_round_seven(tmp_path, caplog):
    database = tmp_path / "semantic-reference-round-seven.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab(source="line1\nline2\nline3\nline4\n")
    model = _RoundSixReferenceRetryModel()
    runner = coordinator(gitlab, model, checkpoint_store=queue)
    request = ReviewRequest(7, 3, HEAD, checkpoint_key="semantic-reference-round-seven")

    with caplog.at_level(logging.INFO):
        result = await runner.review(request)

    assert result.gate_status == "conditional"
    assert model.review_calls == 1
    assert model.turn_calls == 7
    assert model.allow_tools == [True] * 5 + [False, False]
    assert model.tool_calls == 5
    feedback = model.feedback
    assert feedback["validation_error"] == "invalid_evidence_reference"
    assert feedback["evidence_diagnostics"] == {
        "source": "candidate_decision_reference",
        "invalid_count": 1,
        "unknown_count": 1,
        "format_invalid_count": 0,
        "prefix_counts": _classify({"source": 1}),
    }
    assert set(feedback["candidate_diff_evidence_ids"]) == {model.candidate_id}
    rendered_feedback = json.dumps(feedback, ensure_ascii=False)
    # 纠偏反馈只提供候选变更行的 diff: ID，绝不回传全局 source:/locator: 清单。
    assert model.source_ids
    for identity in model.source_ids:
        assert identity not in rendered_feedback
    assert "source_evidence" not in feedback
    assert all(
        identity.startswith("diff:")
        for ids in feedback["candidate_diff_evidence_ids"].values()
        for identity in ids
    )
    instruction = feedback["instruction"]
    assert "禁止调用任何工具" in instruction
    assert "findings 必须为空数组 []" in instruction
    assert "candidate_decisions" in instruction
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["agent_calls"] == {
        "semantic": 7,
        "semantic_format_retry": 1,
        "tool_read_file": 5,
    }
    assert [call["stage"] for call in saved["channel_calls"]] == ["initial"] + ["semantic"] * 7
    assert sum(1 for call in saved["channel_calls"] if call["stage"] == "semantic") == 7

    # 成功 checkpoint 可零新增调用复用。
    reused = await runner.review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="semantic-reference-round-seven")
    )
    assert reused.gate_status == "conditional"
    assert model.turn_calls == 7
    assert model.review_calls == 1


def _invalid_reference_submission(kind, prompt):
    diff_id = prompt["diff_evidence"][0]["evidence_id"]
    candidate_id = prompt["candidate_review"][0]["candidate_id"]
    check_id = "check:" + "a" * 12
    if kind == "invalid_evidence_reference":
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": candidate_id,
                        "decision": "exclude",
                        "evidence_ids": ["source:" + "9" * 24],
                        "context_check_ids": [],
                    }
                ],
            }
        )
    if kind == "invalid_context_check":
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": candidate_id,
                        "decision": "exclude",
                        "evidence_ids": [diff_id],
                        "context_check_ids": [check_id],
                    }
                ],
            }
        )
    return end_turn(
        {
            "summary": "复核完成。",
            "findings": [],
            "context_checks": [
                {
                    "check_id": check_id,
                    "check_type": "implementation",
                    "scope": "caller.ts",
                    "status": "complete",
                    "evidence_ids": ["locator:" + "8" * 24],
                }
            ],
            "candidate_decisions": [
                {
                    "candidate_id": candidate_id,
                    "decision": "exclude",
                    "evidence_ids": [diff_id],
                    "context_check_ids": [check_id],
                }
            ],
        }
    )


@pytest.mark.parametrize(
    ("kind", "expected_code", "expected_source"),
    [
        (
            "invalid_evidence_reference",
            "invalid_evidence_reference",
            "candidate_decision_reference",
        ),
        ("invalid_context_check", "invalid_context_check", "candidate_context_check"),
        ("context_check_reference", "evidence_incomplete", "context_check_reference"),
    ],
)
async def test_hybrid_early_reference_error_recovers_with_forced_no_tool_round(
    tmp_path, kind, expected_code, expected_source
):
    database = tmp_path / f"reference-early-{kind}.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()

    def recover(prompt):
        return _exclude_all(prompt, [])

    model = _ScriptedSemanticModel(
        [finding()],
        [lambda prompt: _invalid_reference_submission(kind, prompt), recover],
    )

    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key=f"reference-early-{kind}")
    )

    assert result.gate_status == "passed"
    assert model.turn_calls == 2
    # 早轮纠偏同样强制下一轮无工具。
    assert model.allow_tools == [True, False]
    feedback = model.feedbacks[0]
    assert feedback["validation_error"] == expected_code
    assert feedback["evidence_diagnostics"]["source"] == expected_source
    assert "禁止调用任何工具" in feedback["instruction"]
    saved = checkpoint(database)
    assert saved["status"] == "succeeded"
    assert saved["agent_calls"] == {"semantic": 2, "semantic_format_retry": 1}


class _ConsumedRetryThenReferenceModel:
    """早轮已消耗唯一 format_retry，第 6 轮再引用非法证据必须立即失败关闭。"""

    def __init__(self):
        self.review_calls = 0
        self.turn_calls = 0
        self.tool_calls = 0
        self.allow_tools = []

    async def review(self, prompt):
        del prompt
        self.review_calls += 1
        return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

    async def review_turn(self, messages, *, tools):
        del tools
        from ai_reviewer.model import model_call_context

        self.turn_calls += 1
        allow_tools = model_call_context.get()["allow_tools"]
        self.allow_tools.append(allow_tools)
        if self.turn_calls == 1:
            return AgentTurn("not-json", "end_turn", ({"type": "text", "text": "not-json"},))
        prompt = json.loads(messages[0]["content"])
        candidate_id = prompt["candidate_review"][0]["candidate_id"]
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        if allow_tools:
            self.tool_calls += 1
            return tool_turn(
                f"read-{self.tool_calls}",
                "read_file",
                {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 2},
            )
        return end_turn(
            {
                "summary": "复核完成。",
                "findings": [],
                "context_checks": [],
                "candidate_decisions": [
                    {
                        "candidate_id": candidate_id,
                        "decision": "keep",
                        "evidence_ids": [diff_id, "source:" + "7" * 24],
                        "context_check_ids": [],
                    }
                ],
            }
        )


async def test_hybrid_consumed_format_retry_rejects_reference_error_without_retry(tmp_path):
    database = tmp_path / "reference-consumed-retry.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = _ConsumedRetryThenReferenceModel()

    result = await coordinator(gitlab, model, checkpoint_store=queue).review(
        ReviewRequest(7, 3, HEAD, checkpoint_key="reference-consumed-retry")
    )

    assert result.gate_status == "error"
    assert "findings=0" in gitlab.published[-1][1]
    # 早轮格式重试已占用唯一槽位；第 6 轮引用非法必须立即失败，不得进入第 7/8 轮。
    assert model.turn_calls == 6
    assert model.allow_tools == [True] * 5 + [False]
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == "invalid_evidence_reference"
    assert saved["agent_calls"]["semantic"] == 6
    assert saved["agent_calls"]["semantic_format_retry"] == 1
    assert saved["evidence_diagnostics"] == {
        "source": "candidate_decision_reference",
        "invalid_count": 1,
        "unknown_count": 1,
        "format_invalid_count": 0,
        "prefix_counts": _classify({"source": 1}),
    }


class _AgentInitialInvalidReferenceModel:
    def __init__(self, kind):
        self.kind = kind
        self.turn_calls = 0

    async def review(self, prompt):
        del prompt
        raise AssertionError("agent mode does not use the no-tool review entrypoint")

    async def review_turn(self, messages, *, tools):
        del tools
        self.turn_calls += 1
        prompt = json.loads(messages[0]["content"])
        diff_id = prompt["diff_evidence"][0]["evidence_id"]
        check_id = "check:" + "b" * 12
        evidence_ids = [diff_id] if self.kind else ["diff:" + "6" * 24]
        context_check_ids = [check_id] if self.kind else []
        return end_turn(
            {
                "summary": "初审摘要。",
                "findings": [
                    {
                        **finding(),
                        "evidence_ids": evidence_ids,
                        "context_check_ids": context_check_ids,
                    }
                ],
                "context_checks": [],
                "candidate_decisions": [],
            }
        )


@pytest.mark.parametrize(
    ("kind", "expected_code", "expected_source", "expected_diagnostics"),
    [
        (
            False,
            "invalid_evidence_reference",
            "finding_reference",
            {
                "source": "finding_reference",
                "invalid_count": 1,
                "unknown_count": 1,
                "format_invalid_count": 0,
                "prefix_counts": _classify({"diff": 1}),
            },
        ),
        (
            True,
            "invalid_context_check",
            "finding_context_check",
            {
                "source": "finding_context_check",
                "duplicate_check_count": 0,
                "missing_check_count": 1,
            },
        ),
    ],
)
async def test_agent_initial_reference_error_fails_closed_without_retry(
    tmp_path, caplog, kind, expected_code, expected_source, expected_diagnostics
):
    database = tmp_path / f"agent-initial-reference-{expected_source}.db"
    queue = SQLiteQueue(database)
    gitlab = HybridGitLab()
    model = _AgentInitialInvalidReferenceModel(kind)

    with caplog.at_level(logging.INFO):
        result = await coordinator(gitlab, model, mode="agent", checkpoint_store=queue).review(
            ReviewRequest(7, 3, HEAD, checkpoint_key=f"agent-initial-{expected_source}")
        )

    assert result.gate_status == "error"
    assert "findings=0" in gitlab.published[-1][1]
    # initial 阶段保持首次即失败关闭，不进入任何纠偏轮。
    assert model.turn_calls == 1
    saved = checkpoint(database)
    assert saved["status"] == "failed"
    assert saved["error_code"] == expected_code
    assert saved["evidence_diagnostics"] == expected_diagnostics
    assert saved["agent_calls"].get("semantic_format_retry", 0) == 0
    assert saved["agent_calls"].get("initial_format_retry", 0) == 0
    terminal = [
        record.review_diagnostic["evidence_diagnostics"]
        for record in caplog.records
        if getattr(record, "review_diagnostic", {}).get("error_code") == expected_code
        and "round" not in record.review_diagnostic
    ]
    assert terminal == [expected_diagnostics]
    assert "check:" not in caplog.text


async def test_hybrid_initial_and_retry_calls_use_batch_rule_profiles():
    from ai_reviewer.model import model_call_context

    class StagedModel:
        def __init__(self):
            self.calls = []

        async def review(self, prompt):
            del prompt
            context = model_call_context.get() or {}
            stage = context.get("stage")
            self.calls.append((stage, context.get("rule_profiles")))
            if stage == "initial":
                return "not-json"
            if stage == "format_retry":
                return json.dumps(
                    {"summary": "初审摘要。", "findings": [{**finding(), "line": 999}]}
                )
            return json.dumps({"summary": "初审摘要。", "findings": []})

        async def review_turn(self, messages, *, tools):
            raise AssertionError("no candidate review expected")

    diffs = [
        DiffFile("caller.ts", "@@ -0,0 +1 @@\n+service.whenInitialized().then(render);\n"),
        DiffFile("src/service.py", "@@ -0,0 +1 @@\n+return True\n"),
    ]
    model = StagedModel()
    result = await coordinator(HybridGitLab(diffs=diffs), model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "passed"
    assert model.calls == [
        ("initial", ["python", "frontend"]),
        ("format_retry", ["python", "frontend"]),
        ("location_retry", ["python", "frontend"]),
    ]


async def test_hybrid_semantic_stage_receives_no_rule_profiles():
    from ai_reviewer.model import model_call_context

    class SemanticModel:
        def __init__(self):
            self.calls = []

        async def review(self, prompt):
            del prompt
            context = model_call_context.get() or {}
            self.calls.append((context.get("stage"), context.get("rule_profiles")))
            return json.dumps({"summary": "初审摘要。", "findings": [finding()]})

        async def review_turn(self, messages, *, tools):
            del tools
            context = model_call_context.get() or {}
            self.calls.append((context.get("stage"), context.get("rule_profiles")))
            prompt = json.loads(messages[0]["content"])
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [],
                    "context_checks": [],
                    "candidate_decisions": [
                        {
                            "candidate_id": candidate["candidate_id"],
                            "decision": "keep",
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                        for candidate in prompt["candidate_review"]
                    ],
                }
            )

    model = SemanticModel()
    result = await coordinator(HybridGitLab(), model).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "conditional"
    assert model.calls == [("initial", ["frontend"]), ("semantic", [])]


async def test_agent_initial_tool_turns_receive_rule_profiles_and_semantic_does_not():
    from ai_reviewer.model import model_call_context

    class AgentModel:
        def __init__(self):
            self.calls = []

        async def review_turn(self, messages, *, tools):
            del tools
            context = model_call_context.get() or {}
            stage = context.get("stage")
            self.calls.append((stage, context.get("rule_profiles")))
            prompt = json.loads(messages[0]["content"])
            if stage == "initial" and len(messages) == 1:
                return tool_turn(
                    "read-caller",
                    "read_file",
                    {"side": "head", "path": "caller.ts", "start_line": 1, "end_line": 1},
                )
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            if stage == "initial":
                return end_turn(
                    {
                        "summary": "初审摘要。",
                        "findings": [
                            {
                                **finding(),
                                "evidence_ids": [diff_id],
                                "context_check_ids": [],
                            }
                        ],
                        "context_checks": [],
                        "candidate_decisions": [],
                    }
                )
            return end_turn(
                {
                    "summary": "复核完成。",
                    "findings": [],
                    "context_checks": [],
                    "candidate_decisions": [
                        {
                            "candidate_id": candidate["candidate_id"],
                            "decision": "keep",
                            "evidence_ids": [diff_id],
                            "context_check_ids": [],
                        }
                        for candidate in prompt["candidate_review"]
                    ],
                }
            )

    model = AgentModel()
    result = await coordinator(
        HybridGitLab(sources={"caller.ts": "service.whenInitialized().then(render);\n"}),
        model,
        mode="agent",
    ).review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "conditional"
    assert model.calls == [
        ("initial", ["frontend"]),
        ("initial", ["frontend"]),
        ("semantic", []),
    ]


async def test_channel_rotation_retains_batch_rule_profiles(monkeypatch):
    from ai_reviewer.model import model_call_context

    class Primary:
        def __init__(self):
            self.profiles = []

        async def review(self, prompt):
            del prompt
            self.profiles.append((model_call_context.get() or {}).get("rule_profiles"))
            raise httpx.ConnectError("primary down")

        async def review_turn(self, messages, *, tools):
            raise AssertionError("no agent turn expected")

    class Backup:
        def __init__(self):
            self.profiles = []

        async def review(self, prompt):
            del prompt
            self.profiles.append((model_call_context.get() or {}).get("rule_profiles"))
            return json.dumps({"summary": "初审通过。", "findings": []})

        async def review_turn(self, messages, *, tools):
            raise AssertionError("no agent turn expected")

    primary, backup = Primary(), Backup()
    channels = ModelChannels(
        (
            Channel(channel_settings(monkeypatch, "primary"), primary),
            Channel(channel_settings(monkeypatch, "backup"), backup),
        )
    )
    runner = coordinator(
        HybridGitLab(),
        object(),
        channels=channels,
    )

    result = await runner.review(ReviewRequest(7, 3, HEAD))

    assert result.gate_status == "passed"
    assert primary.profiles == backup.profiles == [["frontend"]]
