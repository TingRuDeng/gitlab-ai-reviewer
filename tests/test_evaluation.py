import importlib
import json
from pathlib import Path

import pytest
from test_agent_model import settings

from ai_reviewer.model import AgentToolCall, AgentTurn

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.parametrize("valid_json", [True, False])
async def test_protocol_probe_does_not_turn_missed_defect_into_quality_success(
    monkeypatch, capsys, valid_json
):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    evaluation = importlib.import_module("evaluate_reasoning")
    monkeypatch.setattr(
        evaluation,
        "WorkerSettings",
        lambda: settings(
            openai_api_mode="claude_messages",
            openai_max_output_tokens=128000,
        ),
    )

    class LocatorOnlyModel:
        async def review_turn(self, messages, *, tools):
            if len(messages) == 1:
                arguments = {"side": "head", "query": "whenInitialized", "page": 1}
                block = {
                    "type": "tool_use",
                    "id": "lookup",
                    "name": "search_code",
                    "input": arguments,
                }
                return AgentTurn(
                    "", "tool_use", (block,), (AgentToolCall("lookup", "search_code", arguments),)
                )
            text = '{"summary":"切换后台等待接口。","findings":[]}' if valid_json else "invalid"
            return AgentTurn(text, "end_turn", ({"type": "text", "text": text},))

    monkeypatch.setattr(evaluation, "OpenAIReviewer", lambda **kwargs: LocatorOnlyModel())
    accepted = await evaluation.evaluate_native_worker(
        smoke_only=True,
        review_mode="agent",
        protocol_probe=True,
    )
    assert accepted is valid_json
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    result = next(row for row in rows if row["event"] == "result")
    assert result["protocol_accepted"] is valid_json
    assert result["accepted"] is False
    assert result["evidence_complete"] is False
    assert result["calls"] >= 2 and result["evidence_files"] == []
    failure = result["checkpoint_failures"][0]
    assert failure["evidence_completion"]["locator_paths"]
    assert failure["evidence_metadata"]
    assert all("content" not in item for item in failure["evidence_metadata"].values())
    assert not await evaluation.evaluate_native_worker(smoke_only=True, review_mode="agent")


@pytest.mark.asyncio
async def test_hybrid_stage_two_keep_reads_final_checkpoint_findings(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    evaluation = importlib.import_module("evaluate_reasoning")
    monkeypatch.setattr(
        evaluation,
        "WorkerSettings",
        lambda: settings(
            openai_api_mode="claude_messages",
            openai_max_output_tokens=128000,
        ),
    )

    class HybridModel:
        async def review(self, prompt):
            del prompt
            return json.dumps(
                {
                    "summary": "候选。",
                    "findings": [
                        {
                            "severity": "P2",
                            "path": "answer.py",
                            "line": 1,
                            "line_type": "added",
                            "title": "候选问题",
                            "body": "需要 Stage 2 复核。",
                            "confidence": 0.95,
                        }
                    ],
                }
            )

        async def review_turn(self, messages, *, tools):
            del tools
            prompt = json.loads(messages[0]["content"])
            diff_id = prompt["diff_evidence"][0]["evidence_id"]
            decisions = [
                {
                    "candidate_id": candidate["candidate_id"],
                    "decision": "keep",
                    "evidence_ids": [diff_id],
                }
                for candidate in prompt["candidate_review"]
            ]
            text = json.dumps(
                {"summary": "复核保留。", "findings": [], "candidate_decisions": decisions}
            )
            return AgentTurn(text, "end_turn", ())

    monkeypatch.setattr(evaluation, "OpenAIReviewer", lambda **kwargs: HybridModel())
    await evaluation.evaluate("claude_native", smoke_only=True)

    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    result = next(row for row in rows if row["event"] == "result")
    # Stage 2 返回空 findings；最终保留候选由真实 Coordinator 成功 checkpoint 提供。
    assert result["review_mode"] == "hybrid"
    assert result["candidate_finding_count"] == 1
    assert result["findings"][0]["path"] == "answer.py"


@pytest.mark.asyncio
async def test_evaluate_rejects_retired_mode(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    evaluation = importlib.import_module("evaluate_reasoning")

    with pytest.raises(ValueError, match="unsupported evaluation mode"):
        await evaluation.evaluate("baseline")
