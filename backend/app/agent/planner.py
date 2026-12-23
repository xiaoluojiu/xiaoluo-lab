"""计划构建器：意图 + 工具知识 → 结构化计划 IR。

三条构建路径，产出**同一份** :class:`AnalysisPlan`：

1. **规则路径（默认，零 Token）**：主意图 playbook + 可合并的从属意图。
2. **编辑路径**：用户在前端任务表里改完回传的步骤。
3. **LLM 路径（可选）**：把「召回的工具卡 + 结构化输出要求」交给模型，
   这里只负责把它的输出规整成 IR，与规则路径共用校验与执行。

执行引擎不关心计划怎么来的 —— 它只读 ``steps``，逐条翻译成 ``PlaybookStep``。
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from app.agent.intents import Intent, RouteResult
from app.agent.ir import AnalysisPlan, PlanStep
from app.agent.limits import max_steps
from app.agent.playbooks import PLAYBOOKS, PlaybookStep, get_playbook
from app.agent.tool_knowledge import recall

logger = logging.getLogger(__name__)

#: 这些意图**不自动并入**多意图计划：
#: 它们本身就是「编排 / 产出」类动作（建工作流、出报告、接数据库），
#: 自动执行会在用户没确认的情况下改文件、跑一整条流程。
#: 正确做法是记进 ``deferred_intents``，在最终回答里明确说「本次未执行」。
_DEFER_INTENTS = frozenset(
    {
        Intent.CHAT,
        Intent.WORKFLOW,
        Intent.WORKFLOW_CREATE,
        Intent.REPORT,
        Intent.CONNECTOR,
    }
)

#: 不依赖具体数据集的工具（会话没绑数据集时也不会卡住）
_DATASET_FREE_TOOLS = frozenset({"dataset.list", "workflow.list", "connector.list"})

#: 工具名 → 全量 playbook 步骤索引（用于把编辑过的计划还原成可执行步骤）
_STEP_INDEX: dict[str, PlaybookStep] = {}


def _tool_step(tool: str) -> PlaybookStep | None:
    global _STEP_INDEX
    if not _STEP_INDEX:
        for playbook in PLAYBOOKS.values():
            for step in playbook.steps:
                _STEP_INDEX.setdefault(step.tool, step)
    return _STEP_INDEX.get(tool)


def lookup_engine_step(tool: str, title: str = "", args: dict[str, Any] | None = None) -> PlaybookStep:
    """把计划步骤还原成引擎能执行的 ``PlaybookStep``。

    找得到同名工具时沿用它的槽位 / 可跳过 / fallback 等元数据，
    但**默认参数以计划里的 args 为准** —— 用户在计划表里选了热力图，
    恢复后不能又变回直方图。
    """
    found = _tool_step(tool)
    if found is None:
        return PlaybookStep(tool=tool, title=title or tool, defaults=dict(args or {}))
    defaults = dict(found.defaults or {})
    defaults.update(args or {})
    return replace(found, title=title or found.title, defaults=defaults)


def _risk_of(tools: dict[str, Any] | None, name: str) -> tuple[str, bool]:
    tool = (tools or {}).get(name)
    if tool is None:
        return "low", False
    risk = str(getattr(tool, "risk_level", "low") or "low")
    try:
        needs = bool(tool.needs_confirmation)
    except Exception:  # noqa: BLE001 - 自描述异常不该阻断规划
        needs = False
    return risk, needs


def build_plan(
    text: str,
    route_result: RouteResult,
    *,
    tools: dict[str, Any] | None = None,
    enable_recall: bool = True,
) -> AnalysisPlan:
    """由路由结果构建计划（确定性、零 Token）。"""
    playbook = get_playbook(route_result.intent)
    limit = max_steps()

    plan_steps: list[PlanStep] = []

    def _append(step: PlaybookStep, intent: Intent) -> bool:
        if not step.tool:
            return False
        existing = next((s for s in plan_steps if s.tool == step.tool), None)
        if existing is not None:
            # 同一个工具在主意图与从属意图里各有一份配置时，保留**信息量更大**的
            # 那份（required / tuned 槽位更多）。典型场景：关系探索里的
            # ml.detect_task 只是 skippable 的探测，而训练链里的那份带
            # tuned_slots=("target",) —— 丢掉后者，用户点名的目标列就传不进去。
            old_step = existing.engine_step
            old_score = (
                len(old_step.required_slots) + len(old_step.tuned_slots) if old_step else 0
            )
            new_score = len(step.required_slots) + len(step.tuned_slots)
            if new_score > old_score:
                existing.engine_step = step
                existing.title = step.title
                existing.optional = bool(step.skippable)
                existing.args = dict(step.defaults or {})
            return False
        if len(plan_steps) >= limit:
            return False
        index = len(plan_steps)
        risk, needs = _risk_of(tools, step.tool)
        plan_steps.append(
            PlanStep(
                id=f"s{index + 1}",
                tool=step.tool,
                title=step.title,
                args=dict(step.defaults or {}),
                depends_on=[f"s{index}"] if index else [],
                optional=bool(step.skippable),
                reason=step.title,
                intent=intent.value,
                risk=risk,
                requires_confirmation=needs,
                engine_step=step,
            )
        )
        return True

    deferred: list[dict[str, Any]] = []
    for step in playbook.steps:
        _append(step, route_result.intent)

    merged_intents: list[str] = []
    for intent in route_result.secondary:
        if intent in _DEFER_INTENTS:
            deferred.append(
                {
                    "intent": intent.value,
                    "title": get_playbook(intent).title,
                    "reason": "属于编排 / 产出类动作，未自动并入本次执行",
                }
            )
            continue
        secondary_playbook = get_playbook(intent)
        if secondary_playbook.chat_only:
            continue
        added = 0
        for step in secondary_playbook.steps:
            if _append(step, intent):
                added += 1
        if added:
            merged_intents.append(intent.value)
        else:
            deferred.append(
                {
                    "intent": intent.value,
                    "title": secondary_playbook.title,
                    "reason": "与主任务步骤重复或超出步数上限",
                }
            )

    goal = playbook.title
    if merged_intents:
        extras = "、".join(get_playbook(Intent(i)).title for i in merged_intents)
        goal = f"{playbook.title}（同时包含 {extras}）"

    retrieved: list[dict[str, Any]] = []
    if enable_recall:
        try:
            retrieved = [item.to_dict() for item in recall(text, limit=8)]
        except Exception:  # noqa: BLE001 - 召回只是辅助，失败不影响计划
            logger.debug("工具召回失败", exc_info=True)

    return AnalysisPlan(
        goal=goal,
        intent=route_result.intent.value,
        steps=plan_steps,
        notes=route_result.reason,
        deferred_intents=deferred,
        retrieved_tools=retrieved,
        strategy="rules",
    )


def plan_from_dict(data: dict[str, Any] | None, *, tools: dict[str, Any] | None = None) -> AnalysisPlan | None:
    """还原计划（持久化恢复 / 前端编辑回传）。

    编辑回传的步骤只有 ``id / tool / title / enabled``，这里统一补齐
    engine_step、依赖与风险信息，避免「用户改完就跑不动」。
    """
    plan = AnalysisPlan.from_dict(data)
    if plan is None:
        return None
    plan.steps = [s for s in plan.steps if s.tool]
    if not plan.steps:
        return None
    for index, step in enumerate(plan.steps):
        if not step.id:
            step.id = f"s{index + 1}"
        if not step.title:
            step.title = step.tool
        step.depends_on = [dep for dep in step.depends_on if dep and dep != step.id]
        step.engine_step = lookup_engine_step(step.tool, step.title, step.args)
        risk, needs = _risk_of(tools, step.tool)
        step.risk = step.risk or risk
        step.requires_confirmation = bool(step.requires_confirmation or needs)
    return plan


def engine_steps(plan: AnalysisPlan) -> list[PlaybookStep]:
    """计划 → 可执行步骤（只包含启用的条目，顺序即执行顺序）。"""
    steps: list[PlaybookStep] = []
    for step in plan.active_steps():
        if step.engine_step is None or str(getattr(step.engine_step, "tool", "")) != step.tool:
            step.engine_step = lookup_engine_step(step.tool, step.title, step.args)
        steps.append(step.engine_step)
    return steps


def dataset_free(tool: str) -> bool:
    """该工具在会话未绑定数据集时也能执行。"""
    return tool in _DATASET_FREE_TOOLS
