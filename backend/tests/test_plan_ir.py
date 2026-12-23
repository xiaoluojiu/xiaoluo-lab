"""计划 IR：多意图合并、独立校验、可编辑任务表与审批闭环。

这一层是 Agent 重构的主干：LLM / 规则只产出计划，执行交给引擎。
这里锁住三条行为边界：

1. 多意图不再「只执行一个还不吭声」；
2. 编排出错的计划（不存在的工具 / 依赖成环）在执行前被挡住；
3. 计划可以先给用户看、改完再执行，且批准后只跑一次。
"""

from __future__ import annotations

import time

from app.agent.engine import AgentEngine
from app.agent.intents import route
from app.agent.ir import AnalysisPlan, PlanStep, StepStatus
from app.agent.llm import LLMResponse
from app.agent.llm_planner import build_llm_plan, should_try_llm_plan
from app.agent.planner import build_plan, plan_from_dict
from app.agent.store import AgentStore
from app.agent.validator import has_blocking_issue, validate_plan
from app.tools.registry import TOOL_REGISTRY


def _tool_map() -> dict:
    return {name: TOOL_REGISTRY.get(name) for name in TOOL_REGISTRY.names()}


# ---------------------------------------------------------------- 构建


def test_build_plan_is_deterministic_and_has_ids():
    result = route("看看这个数据集的质量")
    plan = build_plan("看看这个数据集的质量", result, tools=_tool_map())
    assert [s.tool for s in plan.steps] == ["dataset.quality"]
    assert plan.steps[0].id == "s1"
    assert plan.steps[0].status is StepStatus.PENDING
    # 同一输入必须得到同一份计划（可复现）
    again = build_plan("看看这个数据集的质量", route("看看这个数据集的质量"), tools=_tool_map())
    assert [s.to_dict() for s in again.steps] == [s.to_dict() for s in plan.steps]


def test_multi_intent_merges_secondary_chain():
    """「关系探索 + 机器学习」不能只做前半截。"""
    text = "看看这两个数据集有什么联系，并做机器学习分析"
    result = route(text)
    assert result.secondary, "该句应同时识别到第二个意图"
    plan = build_plan(text, result, tools=_tool_map())
    tools = [s.tool for s in plan.steps]
    assert "ml.train" in tools, f"从属建模链没有并入计划：{tools}"


def test_multi_intent_dedupes_shared_tools():
    plan = build_plan("看看这两个数据集有什么联系，并做机器学习分析", route("看看这两个数据集有什么联系，并做机器学习分析"), tools=_tool_map())
    tools = [s.tool for s in plan.steps]
    assert len(tools) == len(set(tools)), f"计划里出现重复工具：{tools}"


def test_report_and_workflow_intents_are_deferred():
    """编排 / 产出类意图不自动执行，但必须如实记进计划。"""
    text = "创建工作流：先做描述性统计再生成报告"
    plan = build_plan(text, route(text), tools=_tool_map())
    tools = [s.tool for s in plan.steps]
    assert "report.generate" not in tools
    deferred = {d["intent"] for d in plan.deferred_intents}
    assert deferred, "推迟的意图必须写进计划，否则用户以为都做了"


def test_plan_recall_returns_relevant_tools():
    plan = build_plan("算一下各字段的相关性", route("算一下各字段的相关性"), tools=_tool_map())
    names = [item["name"] for item in plan.retrieved_tools]
    assert "eda.correlation" in names


# ---------------------------------------------------------------- 校验


def _plan(*steps: PlanStep, goal: str = "测试计划") -> AnalysisPlan:
    return AnalysisPlan(goal=goal, intent="test", steps=list(steps))


def test_validator_blocks_unknown_tool():
    plan = _plan(PlanStep(id="s1", tool="not.exists", title="不存在的工具"))
    issues = validate_plan(plan, tools=_tool_map())
    assert has_blocking_issue(issues)
    assert any(i["code"] == "step.tool_unknown" for i in issues)


def test_validator_blocks_cycle_and_missing_dependency():
    plan = _plan(
        PlanStep(id="s1", tool="dataset.list", title="A", depends_on=["s2"]),
        PlanStep(id="s2", tool="dataset.inspect", title="B", depends_on=["s1"]),
    )
    issues = validate_plan(plan, tools=_tool_map())
    codes = {i["code"] for i in issues}
    assert "plan.cycle" in codes

    broken = _plan(PlanStep(id="s1", tool="dataset.list", title="A", depends_on=["s9"]))
    assert has_blocking_issue(validate_plan(broken, tools=_tool_map()))


def test_validator_warns_unbound_dataset_but_does_not_block():
    plan = _plan(PlanStep(id="s1", tool="dataset.quality", title="质量检查"))
    issues = validate_plan(plan, tools=_tool_map(), has_dataset=False)
    assert not has_blocking_issue(issues)
    assert any(i["code"] == "step.dataset_unbound" for i in issues)


# ---------------------------------------------------------------- 模型规划


class _FakePlannerProvider:
    """只返回一段固定 JSON 的假 Provider（不联网、不消耗额度）。"""

    name = "fake"
    model = "fake"

    def chat(self, messages, **kwargs):  # noqa: ANN001, ANN003
        return LLMResponse(
            content=(
                '{"goal": "看看字段关系", "steps": ['
                '{"tool": "eda.correlation", "title": "计算相关性"},'
                '{"tool": "not.exists", "title": "编造的工具"}'
                "]}"
            ),
            model="fake",
        )


def test_llm_plan_filters_unregistered_tools():
    """模型编造的工具必须被丢弃，不能进入可执行计划。"""
    plan = build_llm_plan("统计各字段相关性", provider=_FakePlannerProvider(), tool_map=_tool_map())
    assert plan is not None
    assert [s.tool for s in plan.steps] == ["eda.correlation"]
    assert plan.strategy == "llm"
    assert plan.steps[0].engine_step is not None


def test_llm_plan_only_for_analysis_like_requests():
    assert should_try_llm_plan("你好") is False
    assert should_try_llm_plan("谢谢！") is False
    assert should_try_llm_plan("这个数据表的结构对我有用吗") is True


# ---------------------------------------------------------------- 引擎


def test_engine_writes_step_status_into_plan(engine: AgentEngine, store: AgentStore, session):
    run = store.create_run(session.id, "有哪些数据集")
    engine.run(run, session)

    assert run.status.value == "completed"
    step = run.plan["steps"][0]
    assert step["status"] == "success"
    assert step["tool"] == "dataset.list"
    assert run.plan["issues"] is not None


def test_engine_marks_blocked_steps_when_chain_stops(engine: AgentEngine, store: AgentStore, bound_session):
    """一条链在中途失败时，后面的步骤必须标成 blocked，而不是假装执行了。"""
    run = store.create_run(bound_session.id, "全面分析一下这份数据")
    engine.run(run, bound_session)

    statuses = [s["status"] for s in run.plan["steps"]]
    if run.status.value == "failed":
        assert "failed" in statuses
        assert "blocked" in statuses, statuses
        assert "未执行的步骤" in run.final_answer
    else:
        assert all(status in ("success", "failed") for status in statuses), statuses


def test_plan_mode_review_suspends_before_any_tool(engine: AgentEngine, store: AgentStore, session):
    run = store.create_run(session.id, "有哪些数据集", plan_mode="review")
    engine.run(run, session)

    assert run.status.value == "waiting_confirmation"
    assert run.pending_confirmation is not None
    assert run.pending_confirmation.tool == "__plan__"
    assert run.tool_calls == []
    assert run.plan["awaiting_approval"] is True

    # 批准计划后只跑一次：把 approved 写回并恢复
    run.plan = {**run.plan, "approved": True, "awaiting_approval": False}
    run.pending_confirmation = None
    run.status = run.status.__class__.RUNNING
    engine.run(run, session)

    assert run.status.value == "completed"
    assert [c.tool for c in run.tool_calls] == ["dataset.list"]
    assert run.plan["approved"] is True


# ---------------------------------------------------------------- API


def _ok(resp):
    assert resp.status_code == 200, resp.text
    return resp.json()["data"]


def _wait_terminal(client, run_id: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    data: dict = {}
    while time.time() < deadline:
        data = _ok(client.get(f"/api/v1/agent/runs/{run_id}"))
        if data["status"] not in ("pending", "planning", "running"):
            return data
        time.sleep(0.05)
    return data


def test_plan_preview_endpoint(client):
    data = _ok(client.post("/api/v1/agent/plan", json={"content": "算一下各字段的相关性", "dataset_ids": [1]}))
    assert data["mode"] == "agent"
    assert data["plan"]["steps"]
    assert data["plan"]["steps"][0]["tool"] == "eda.correlation"
    assert isinstance(data["issues"], list)


def test_plan_review_edit_and_execute(client, api_session):
    run = _ok(client.post(
        f"/api/v1/agent/sessions/{api_session}/messages",
        json={"content": "有哪些数据集", "stream": False, "plan_mode": "review"},
    ))
    assert run["status"] == "waiting_confirmation"
    assert run["pending_confirmation"]["tool"] == "__plan__"
    assert run["tool_calls"] == []

    edited = [
        {"id": "s1", "tool": "dataset.list", "title": "列出数据集", "enabled": True},
    ]
    approved = _ok(client.post(f"/api/v1/agent/runs/{run['id']}/plan", json={"steps": edited}))
    assert approved["plan"]["approved"] is True
    assert approved["plan"]["strategy"] == "edited"

    final = _wait_terminal(client, run["id"])
    assert final["status"] in ("completed", "failed")
    assert final["tool_calls"], "批准计划后必须真的执行"


def test_plan_update_rejects_unknown_tool(client, api_session):
    run = _ok(client.post(
        f"/api/v1/agent/sessions/{api_session}/messages",
        json={"content": "有哪些数据集", "stream": False, "plan_mode": "review"},
    ))
    resp = client.post(
        f"/api/v1/agent/runs/{run['id']}/plan",
        json={"steps": [{"id": "s1", "tool": "not.exists", "title": "坏步骤"}]},
    )
    assert resp.status_code == 400


def test_plan_roundtrip_preserves_disabled_steps():
    plan = _plan(
        PlanStep(id="s1", tool="dataset.quality", title="质量检查", enabled=False),
        PlanStep(id="s2", tool="eda.describe", title="描述统计"),
    )
    restored = plan_from_dict(plan.to_dict(), tools=_tool_map())
    assert restored is not None
    assert [s.tool for s in restored.active_steps()] == ["eda.describe"]
