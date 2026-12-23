"""可选的大模型规划器：自然语言 → 结构化计划 IR。

在整条链路里的位置
------------------
**默认不启用**（没有配置模型、或本次运行预算已用尽时直接跳过，零 Token）。
它只负责一件事：把一句话翻译成「工具 + 依赖 + 参数」的计划 JSON，
不执行、不解释、不直接调用工具。执行与校验仍由本地的引擎与校验器负责，
因此模型输出再离谱，最坏也只是「计划校验失败 → 退回对话或规则链路」。

为什么只接「路由未命中」的场景
------------------------------
命中关键词的请求已经有确定性 playbook，正确率与成本都优于模型；
真正「呆」的是**关键词表覆盖不到、但确实是数据分析诉求**的说法。
这里用一组分析名词做一次保守判断，只把这些请求交给模型规划。

工具上下文只给「召回结果」：避免每次把 30+ 工具全塞进 prompt。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.agent.ir import AnalysisPlan, PlanStep, StepStatus
from app.agent.planner import lookup_engine_step
from app.agent.tool_knowledge import TOOL_CARDS, recall

logger = logging.getLogger(__name__)

#: 出现这些词才认为「可能是一个数据分析诉求」，避免把寒暄/闲聊送去规划。
_ANALYSIS_HINT_RE = re.compile(
    r"数据表|表结构|数据|字段|列|行|统计|分布|相关|质量|缺失|重复|异常|清洗|筛选|过滤|分组|聚合|汇总"
    r"|画|图|可视化|模型|训练|预测|分类|回归|聚类|评估|报告|工作流|流程|合并|关联|画像|概览"
)

#: 纯寒暄 / 致谢：即使包含分析词也不值得调用模型
_SMALL_TALK_RE = re.compile(r"^(你好|您好|hi|hello|在吗|谢谢|多谢|好的|ok|嗯|收到)[!！。.～~ ]*$", re.IGNORECASE)

#: 无论召回结果如何都带上这几个「入口型」工具，保证模型有基本抓手
_BASE_TOOLS = ("dataset.inspect", "dataset.schema", "dataset.quality", "dataset.preview")

_MAX_LLM_STEPS = 6


def should_try_llm_plan(text: str) -> bool:
    """这句话是否值得交给模型规划（保守判断，宁缺毋滥）。"""
    query = (text or "").strip()
    if len(query) < 6 or len(query) > 400:
        return False
    if _SMALL_TALK_RE.match(query):
        return False
    return bool(_ANALYSIS_HINT_RE.search(query))


def _tool_catalog(text: str) -> str:
    """只把召回到的工具卡交给模型，附几个入口工具。"""
    names: list[str] = []
    for item in recall(text, limit=10):
        names.append(item.name)
    for name in _BASE_TOOLS:
        if name not in names:
            names.append(name)
    lines: list[str] = []
    for name in names:
        card = TOOL_CARDS.get(name)
        if card is None:
            continue
        requires = f"；需要：{'、'.join(card.requires)}" if card.requires else ""
        lines.append(f"- {name}: {card.when_to_use}{requires}")
    return "\n".join(lines)


def _parse_json(raw: str) -> dict[str, Any] | None:
    """宽松解析：厂商不一定支持 JSON 模式，从文本里截出第一个 JSON 对象。"""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def build_llm_plan(
    text: str,
    *,
    provider: Any,
    dataset_brief: str = "",
    tool_map: dict[str, Any] | None = None,
    step_limit: int = _MAX_LLM_STEPS,
) -> AnalysisPlan | None:
    """调用模型生成计划；任何失败都返回 None（调用方退回规则链路）。"""
    if provider is None:
        return None
    catalog = _tool_catalog(text)
    if not catalog:
        return None
    system = (
        "你是数据分析任务规划器。把用户需求翻译成一份可执行计划，"
        "只能使用下面列出的工具，禁止臆造工具名。\n"
        "只输出一个 JSON 对象，不要输出解释或 Markdown。格式：\n"
        '{"goal": "一句话目标", "steps": [{"tool": "工具名", "title": "中文步骤名", "args": {}}]}\n'
        "规则：1~6 步；步骤按执行顺序排列；不确定的参数留空对象；"
        "不要编造数据集 id；无法完成时返回 steps 为空数组。\n\n"
        f"可用工具：\n{catalog}"
    )
    user = f"数据集情况：{dataset_brief or '未绑定数据集'}\n用户需求：{text}"
    try:
        response = provider.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=800,
            response_format={"type": "json_object"},
        )
    except Exception:  # noqa: BLE001 - 模型不可用一律降级，不影响主链路
        logger.warning("LLM 规划失败，退回规则链路", exc_info=True)
        return None

    data = _parse_json(getattr(response, "content", "") or "")
    if not data:
        return None
    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list):
        return None

    steps: list[PlanStep] = []
    for item in raw_steps[:step_limit]:
        if not isinstance(item, dict):
            continue
        tool = str(item.get("tool") or "").strip()
        if not tool:
            continue
        # 只接受已注册工具：模型编出来的名字在这里被直接丢弃
        if tool_map is not None and tool not in tool_map:
            logger.info("LLM 计划引用了未注册工具 %s，已丢弃该步骤", tool)
            continue
        index = len(steps)
        args = item.get("args") if isinstance(item.get("args"), dict) else {}
        risk = "low"
        needs = False
        if tool_map and tool in tool_map:
            risk = str(getattr(tool_map[tool], "risk_level", "low") or "low")
            needs = bool(tool_map[tool].needs_confirmation)
        steps.append(
            PlanStep(
                id=f"s{index + 1}",
                tool=tool,
                title=str(item.get("title") or tool),
                args=dict(args),
                depends_on=[f"s{index}"] if index else [],
                status=StepStatus.PENDING,
                intent="llm_planned",
                risk=risk,
                requires_confirmation=needs,
                engine_step=lookup_engine_step(tool, str(item.get("title") or ""), dict(args)),
            )
        )
    if not steps:
        return None

    return AnalysisPlan(
        goal=str(data.get("goal") or "根据你的描述制定的分析计划"),
        intent="llm_planned",
        steps=steps,
        notes=str(data.get("notes") or "由大模型根据你的描述生成，已通过本地校验"),
        retrieved_tools=[item.to_dict() for item in recall(text, limit=8)],
        strategy="llm",
    )
