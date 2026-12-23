"""独立计划校验器。

为什么必须独立
--------------
执行引擎可以在「参数不全」时反问用户，但它**不该**是判断「计划本身是否成立」
的地方 —— 工具是否存在、依赖是否成环、步数是否超限，这些是计划的性质，
与数据、权限、槽位无关。放在独立层有三点收益：

1. 前端在**执行前**就能拿到错误（例如用户手动删掉了前置步骤）；
2. LLM 规划器把脏输出交进来时，在这里被挡住，而不是撞进工具内部报 KeyError；
3. 校验逻辑可以被单测直接覆盖，不需要起数据库 / 工具。

校验只产出问题清单，不修改计划、不执行副作用。
"""

from __future__ import annotations

from typing import Any

from app.agent.ir import AnalysisPlan, StepStatus
from app.agent.planner import dataset_free

#: 严重级别：error 阻断执行；warning 提示风险；info 仅说明。
ERROR = "error"
WARNING = "warning"
INFO = "info"


def _issue(severity: str, code: str, message: str, step_id: str = "") -> dict[str, Any]:
    return {"severity": severity, "code": code, "message": message, "step_id": step_id}


def _has_cycle(plan: AnalysisPlan) -> list[str]:
    """返回成环涉及到的 step id（DFS 三色标记）。"""
    graph = {step.id: [d for d in step.depends_on if d] for step in plan.steps}
    white, grey, black = 0, 1, 2
    color = {sid: white for sid in graph}
    cycle: set[str] = set()

    def visit(node: str, stack: list[str]) -> None:
        color[node] = grey
        stack.append(node)
        for dep in graph.get(node, []):
            if dep not in color:
                continue
            if color[dep] == grey:
                cycle.update(stack[stack.index(dep):])
            elif color[dep] == white:
                visit(dep, stack)
        stack.pop()
        color[node] = black

    for node in graph:
        if color[node] == white:
            visit(node, [])
    return sorted(cycle)


def validate_plan(
    plan: AnalysisPlan,
    *,
    tools: dict[str, Any] | None = None,
    has_dataset: bool = False,
    step_limit: int | None = None,
) -> list[dict[str, Any]]:
    """校验计划，返回问题清单（空列表 = 可以执行）。

    ``tools`` 为 ``{name: Tool}``；缺省时只做结构性校验（工具是否存在无法判断）。
    """
    issues: list[dict[str, Any]] = []
    active = plan.active_steps()

    if not active:
        issues.append(_issue(ERROR, "plan.empty", "计划里没有可执行的步骤"))
        return issues

    ids = [step.id for step in plan.steps]
    duplicates = {sid for sid in ids if ids.count(sid) > 1}
    for sid in sorted(duplicates):
        issues.append(_issue(ERROR, "plan.duplicate_id", f"步骤 id 重复：{sid}", sid))

    known_ids = set(ids)
    for step in plan.steps:
        if not step.tool:
            issues.append(_issue(ERROR, "step.tool_missing", f"步骤「{step.title}」没有指定工具", step.id))
            continue
        if tools is not None and step.tool not in tools:
            issues.append(
                _issue(ERROR, "step.tool_unknown", f"工具 {step.tool} 未注册，无法执行", step.id)
            )
        for dep in step.depends_on:
            if dep not in known_ids:
                issues.append(
                    _issue(ERROR, "step.dep_missing", f"步骤 {step.id} 依赖了不存在的步骤 {dep}", step.id)
                )
        if not step.title:
            issues.append(_issue(WARNING, "step.title_missing", f"步骤 {step.id} 缺少可读标题", step.id))
        if step.requires_confirmation:
            issues.append(
                _issue(
                    INFO,
                    "step.needs_confirmation",
                    f"「{step.title}」属于高风险操作，执行前会请求你确认",
                    step.id,
                )
            )
        if not has_dataset and tools is not None and not dataset_free(step.tool):
            issues.append(
                _issue(
                    WARNING,
                    "step.dataset_unbound",
                    f"「{step.title}」需要数据集，但当前会话还没有绑定数据集",
                    step.id,
                )
            )

    cycle = _has_cycle(plan)
    if cycle:
        issues.append(
            _issue(ERROR, "plan.cycle", f"步骤依赖成环：{' → '.join(cycle)}", cycle[0])
        )

    if step_limit is not None and len(active) > step_limit:
        issues.append(
            _issue(ERROR, "plan.too_many_steps", f"步骤数 {len(active)} 超过上限 {step_limit}")
        )

    # 依赖被禁用的前置步骤：不是错误，但后续步骤多半拿不到数据，必须提示。
    enabled_ids = {step.id for step in active}
    for step in active:
        blocked = [dep for dep in step.depends_on if dep not in enabled_ids]
        if blocked:
            issues.append(
                _issue(
                    WARNING,
                    "step.dep_disabled",
                    f"步骤 {step.id} 依赖的 {'、'.join(blocked)} 已被禁用，可能缺少输入",
                    step.id,
                )
            )

    return issues


def has_blocking_issue(issues: list[dict[str, Any]]) -> bool:
    return any(str(i.get("severity")) == ERROR for i in issues or [])


def apply_issue_summary(plan: AnalysisPlan, issues: list[dict[str, Any]]) -> None:
    """把校验结果写回计划（持久化后前端可读），并标记不可执行步骤。"""
    plan.issues = issues
    errors_by_step = {
        str(i.get("step_id")) for i in issues if str(i.get("severity")) == ERROR and i.get("step_id")
    }
    for step in plan.steps:
        if step.id in errors_by_step and step.status is StepStatus.PENDING:
            # 只做展示标记，不真正改成 blocked（用户还可能把它改好）
            step.error = step.error or "该步骤未通过计划校验"
