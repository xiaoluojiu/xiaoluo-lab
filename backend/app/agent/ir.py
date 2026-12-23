"""结构化计划 IR（Intermediate Representation）。

为什么要单独一层「计划」
------------------------
旧链路是「意图 → 写死的 playbook → 直接执行」：报告给用户的计划只是
``{"goal", "steps": [{"title", "tool"}]}`` 这种只能看、不能改的字符串列表，
校验器、前端任务表、多意图合并都没有落脚点。

这一层把「要做什么」与「怎么执行」拆开：

- LLM / 规则只产出 :class:`AnalysisPlan`（纯数据，可序列化、可编辑、可校验）
- 独立校验器 :mod:`app.agent.validator` 只认这份数据，不碰执行
- 执行引擎把每个 :class:`PlanStep` 翻译成 ``PlaybookStep`` 再跑

好处是三个能力同时成立：
1. **可编辑**：前端拿到 ``to_dict()`` 就能渲染成任务表，改完原样回传；
2. **可追溯**：每一步的 status / error 都落在计划里，随 run 持久化；
3. **零 Token**：规则构建的 IR 与 LLM 构建的 IR 结构完全一致，
   不接大模型时整条链路照样成立。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StepStatus(str, Enum):
    """计划步骤状态。前端 ``AgentPlanStep.status`` 逐字对齐。"""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    #: 前序步骤失败/中止，导致该步骤**根本没有开始**
    BLOCKED = "blocked"

    def __str__(self) -> str:
        return self.value


#: 允许编辑 / 审批的状态：只有还没跑过的步骤才可改
EDITABLE_STATUSES = frozenset({StepStatus.PENDING, StepStatus.BLOCKED})


@dataclass
class PlanStep:
    """计划中的一步。

    ``tool`` 是唯一执行入口；``args`` 只存**静态默认值**（如
    ``{"chart": "histogram"}``），运行期参数仍由引擎的槽位抽取补齐 ——
    计划只描述「做什么」，不替引擎决定「用什么列」。
    """

    id: str
    tool: str
    title: str
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    #: True 表示该步失败可以跳过，不影响后续步骤
    optional: bool = False
    reason: str = ""
    status: StepStatus = StepStatus.PENDING
    error: str = ""
    #: 来源于哪个意图（多意图合并后用来区分主线与附加分析）
    intent: str = ""
    #: 工具声明的高风险标记（执行前仍需用户确认，这里只用于展示）
    risk: str = "low"
    requires_confirmation: bool = False
    enabled: bool = True
    #: 运行期才有的 playbook 步骤对象（不序列化）
    engine_step: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "tool": self.tool,
            "title": self.title,
            "args": dict(self.args or {}),
            "depends_on": list(self.depends_on or []),
            "optional": bool(self.optional),
            "reason": self.reason,
            "status": str(self.status),
            "error": self.error,
            "intent": self.intent,
            "risk": self.risk or "low",
            "requires_confirmation": bool(self.requires_confirmation),
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> PlanStep:
        raw_status = str(data.get("status") or StepStatus.PENDING.value)
        try:
            status = StepStatus(raw_status)
        except ValueError:
            status = StepStatus.PENDING
        return cls(
            id=str(data.get("id") or f"s{index + 1}"),
            tool=str(data.get("tool") or ""),
            title=str(data.get("title") or data.get("tool") or ""),
            args=dict(data.get("args") or {}),
            depends_on=[str(d) for d in (data.get("depends_on") or [])],
            optional=bool(data.get("optional")),
            reason=str(data.get("reason") or ""),
            status=status,
            error=str(data.get("error") or ""),
            intent=str(data.get("intent") or ""),
            risk=str(data.get("risk") or ""),
            requires_confirmation=bool(data.get("requires_confirmation")),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass
class AnalysisPlan:
    """一份完整的分析计划。"""

    goal: str
    intent: str = ""
    steps: list[PlanStep] = field(default_factory=list)
    notes: str = ""
    #: 识别到但没有并入本次执行的意图（如「创建工作流：…统计…报告」里的报告）
    deferred_intents: list[dict[str, Any]] = field(default_factory=list)
    #: 工具知识库召回结果（RAG for tools 的产物，只做规划辅助）
    retrieved_tools: list[dict[str, Any]] = field(default_factory=list)
    #: 校验器结论
    issues: list[dict[str, Any]] = field(default_factory=list)
    #: 计划是否在等用户确认后执行
    awaiting_approval: bool = False
    approved: bool = False
    #: rules | edited | llm
    strategy: str = "rules"
    version: int = 1

    @property
    def has_errors(self) -> bool:
        return any(str(i.get("severity")) == "error" for i in self.issues or [])

    def active_steps(self) -> list[PlanStep]:
        return [s for s in self.steps if s.enabled]

    def step_index(self, step_id: str) -> int:
        for i, step in enumerate(self.steps):
            if step.id == step_id:
                return i
        return -1

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "intent": self.intent,
            "steps": [s.to_dict() for s in self.steps],
            "notes": self.notes,
            "deferred_intents": list(self.deferred_intents or []),
            "retrieved_tools": list(self.retrieved_tools or []),
            "issues": list(self.issues or []),
            "awaiting_approval": bool(self.awaiting_approval),
            "approved": bool(self.approved),
            "strategy": self.strategy,
            "version": int(self.version),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AnalysisPlan | None:
        """从持久化 / 前端回传的 dict 还原。结构不合法时返回 None。"""
        if not isinstance(data, dict):
            return None
        raw_steps = data.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            return None
        steps: list[PlanStep] = []
        for i, item in enumerate(raw_steps):
            if isinstance(item, str):
                # 历史形态：steps 是纯字符串列表
                steps.append(PlanStep(id=f"s{i + 1}", tool="", title=item))
            elif isinstance(item, dict):
                steps.append(PlanStep.from_dict(item, i))
        if not steps:
            return None
        return cls(
            goal=str(data.get("goal") or ""),
            intent=str(data.get("intent") or ""),
            steps=steps,
            notes=str(data.get("notes") or ""),
            deferred_intents=list(data.get("deferred_intents") or []),
            retrieved_tools=list(data.get("retrieved_tools") or []),
            issues=list(data.get("issues") or []),
            awaiting_approval=bool(data.get("awaiting_approval")),
            approved=bool(data.get("approved")),
            strategy=str(data.get("strategy") or "rules"),
            version=int(data.get("version") or 1),
        )
