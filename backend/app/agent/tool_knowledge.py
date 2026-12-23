"""工具知识工程 + 检索式工具召回（RAG for tools 的轻量版）。

为什么不让模型看全部工具
------------------------
平台有 30+ 工具，把每个工具的完整 schema 塞进 prompt，一次规划就吃掉几千
Token，而且模型仍然会在相似工具之间乱选（``eda.distribution`` 与
``eda.distribution_overview``、``data.aggregate`` 与 ``eda.describe``）。

这里给每个工具写一张**知识卡**：什么时候该用、产出什么、需要哪些前置条件、
真实用户会怎么说。召回时只把「当前请求最相关的少数几张卡」交给规划器 /
模型，既省 Token，也让选择更稳定。

定位
----
**不是主方案**。计划仍由确定性路由 + playbook 构建；知识卡只用于：
1. 在计划里标注「本次参考了哪些工具」；
2. 校验时提示「你可能想用的是更合适的那个工具」；
3. 未来接 LLM 规划器时，作为检索增强的前置输入。

零 Token：召回是纯字符串打分，不调用任何模型。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ToolCard:
    """一个工具的知识卡。"""

    name: str
    when_to_use: str
    produces: str = ""
    #: 真实用户说法（中文短语），召回时按子串命中计分
    triggers: tuple[str, ...] = ()
    #: 前置条件（展示 / 校验用）
    requires: tuple[str, ...] = ()
    #: 容易与它混淆的工具
    confusable_with: tuple[str, ...] = field(default_factory=tuple)


TOOL_CARDS: dict[str, ToolCard] = {
    # ---------------- 数据集 ----------------
    "dataset.list": ToolCard(
        "dataset.list", "列出当前可用的数据集", "数据集清单（id / 名称 / 规模）",
        triggers=("有哪些数据集", "数据集列表", "列出数据集", "我的数据集"),
    ),
    "dataset.inspect": ToolCard(
        "dataset.inspect", "查看数据集概况（行列数、版本、字段类型汇总）", "数据规模与版本信息",
        triggers=("多少行", "多少列", "多少条", "数据量", "数据规模", "数据集信息", "数据集概况"),
    ),
    "dataset.preview": ToolCard(
        "dataset.preview", "预览前若干行，确认数据长什么样", "表格样例行",
        triggers=("预览", "前几行", "看几行", "样例数据", "样本数据"),
    ),
    "dataset.schema": ToolCard(
        "dataset.schema", "读取字段名与类型", "字段结构",
        triggers=("有哪些列", "字段名", "列名", "字段类型", "表结构", "schema"),
    ),
    "dataset.profile": ToolCard(
        "dataset.profile", "为每一列生成统计画像（缺失、唯一值、分布摘要）", "列级画像",
        triggers=("数据画像", "画像", "整体概览", "数据概览", "总览"),
    ),
    "dataset.quality": ToolCard(
        "dataset.quality", "检查数据质量：缺失、重复、异常、字段可用性", "质量体检结论",
        triggers=("数据质量", "缺失值", "重复值", "空值", "完整度", "一致性", "质量问题"),
    ),
    "dataset.relation": ToolCard(
        "dataset.relation", "探索两个数据集之间的共同字段与可关联键（不改数据）", "关联键建议与重叠度",
        triggers=("数据集间的联系", "数据集之间的关系", "跨数据集", "两个数据集有什么联系"),
        requires=("两个数据集",),
        confusable_with=("data.merge",),
    ),
    # ---------------- 数据处理 ----------------
    "data.filter": ToolCard(
        "data.filter", "按条件筛选行，产出新版本", "筛选后的新数据集版本",
        triggers=("筛选", "过滤", "只保留", "筛出", "大于", "小于", "条件查询"),
        requires=("筛选条件",),
    ),
    "data.clean": ToolCard(
        "data.clean", "处理缺失值与重复行（高风险，需确认）", "清洗后的新版本",
        triggers=("清洗", "去重", "填充缺失", "删除重复", "清理数据"),
        requires=("清洗策略",),
    ),
    "data.transform": ToolCard(
        "data.transform", "新增派生列（表达式计算）", "含新列的新版本",
        triggers=("新增列", "派生列", "计算列", "添加一列", "新增字段"),
        requires=("新列名", "表达式"),
    ),
    "data.aggregate": ToolCard(
        "data.aggregate", "按维度分组聚合（求和 / 均值 / 计数等）", "聚合结果表（另存新版本）",
        triggers=("分组", "聚合", "求和", "平均值", "均值", "计数", "透视", "汇总"),
        requires=("分组列",),
        confusable_with=("eda.describe",),
    ),
    "data.merge": ToolCard(
        "data.merge", "按关联键合并两个数据集（高风险，需确认）", "合并后的新版本",
        triggers=("合并", "join", "merge", "连接两个", "关联两个"),
        requires=("两个数据集", "关联键"),
        confusable_with=("dataset.relation",),
    ),
    # ---------------- EDA ----------------
    "eda.describe": ToolCard(
        "eda.describe", "全表或指定列的描述性统计（均值、分位数、标准差）", "统计摘要表",
        triggers=("描述统计", "描述性统计", "统计摘要", "基本统计", "describe"),
        confusable_with=("data.aggregate",),
    ),
    "eda.distribution": ToolCard(
        "eda.distribution", "分析指定列的取值分布 / 频次", "分布统计与图",
        triggers=("分布", "频次", "取值分布", "某一列的分布"),
        requires=("列名",),
    ),
    "eda.distribution_overview": ToolCard(
        "eda.distribution_overview", "不知道看哪一列时的全表分布概览", "各列分布摘要",
        triggers=("数据分布", "分布概览", "整体分布"),
    ),
    "eda.correlation": ToolCard(
        "eda.correlation", "计算数值列之间的相关系数矩阵", "相关系数矩阵",
        triggers=("相关性", "相关系数", "相关分析", "共线性", "spearman", "pearson"),
        requires=("至少两个数值列",),
        confusable_with=("eda.visualize",),
    ),
    "eda.outlier": ToolCard(
        "eda.outlier", "检测数值列的异常值 / 离群点", "异常值清单",
        triggers=("异常值", "离群", "异常点", "anomaly", "outlier"),
    ),
    "eda.visualize": ToolCard(
        "eda.visualize", "生成图表（直方图 / 散点 / 折线 / 箱线 / 热力图等）", "内联 SVG 图表",
        triggers=("画图", "可视化", "图表", "直方图", "散点图", "折线图", "箱线图", "热力图", "饼图"),
        requires=("图表类型",),
    ),
    # ---------------- 建模 ----------------
    "ml.detect_task": ToolCard(
        "ml.detect_task", "判断数据集适合回归 / 分类 / 聚类，并给出候选目标列", "任务类型与目标列候选",
        triggers=("建个模型", "机器学习", "预测", "聚类", "任务类型", "目标列"),
    ),
    "ml.train": ToolCard(
        "ml.train", "训练模型（自动选模型或指定算法与超参）", "训练运行与指标",
        triggers=("训练模型", "建模", "随机森林", "逻辑回归", "kmeans", "训练一个"),
        requires=("目标列",),
        confusable_with=("ml.detect_task",),
    ),
    "ml.evaluate": ToolCard(
        "ml.evaluate", "读取某次训练运行的评估指标", "指标详情",
        triggers=("评估模型", "模型评估", "效果如何", "看看效果"),
    ),
    "ml.compare": ToolCard(
        "ml.compare", "对比多次训练运行的指标", "对比表",
        triggers=("对比模型", "比较模型", "模型对比", "对比实验"),
    ),
    "ml.explain": ToolCard(
        "ml.explain", "输出特征重要性 / 模型解释", "特征重要性",
        triggers=("特征重要性", "解释模型", "可解释", "feature importance"),
    ),
    # ---------------- 编排与产出 ----------------
    "workflow.list": ToolCard(
        "workflow.list", "列出已保存的工作流", "工作流清单",
        triggers=("有哪些工作流", "工作流列表", "看看流程"),
    ),
    "workflow.recommend": ToolCard(
        "workflow.recommend", "基于真实字段自动设计 1~3 个可执行工作流方案", "候选方案",
        triggers=("设计工作流", "创建工作流", "搭建流程", "自动化流程"),
    ),
    "workflow.build_and_run": ToolCard(
        "workflow.build_and_run", "创建并执行选中的工作流方案", "工作流运行结果",
        triggers=("运行工作流", "执行流程", "跑一个工作流"),
    ),
    "report.generate": ToolCard(
        "report.generate", "生成可交付的中文分析报告（含质量、EDA、建模结论）", "报告文件",
        triggers=("生成报告", "分析报告", "导出报告", "写报告", "质量报告"),
    ),
    "connector.list": ToolCard(
        "connector.list", "列出已配置的外部数据库连接器", "连接器清单",
        triggers=("连接器", "外部数据源", "数据库接入"),
    ),
}


@dataclass(frozen=True)
class ToolRecall:
    """一次召回结果。"""

    name: str
    score: int
    matched: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {"name": self.name, "score": self.score, "matched": list(self.matched)}


def card(name: str) -> ToolCard | None:
    return TOOL_CARDS.get(name)


def _name_tokens(name: str) -> list[str]:
    """``eda.distribution_overview`` → ["eda", "distribution", "overview"]。"""
    return [t for t in name.replace(".", "_").split("_") if t]


def recall(text: str, *, limit: int = 8, min_score: int = 2) -> list[ToolRecall]:
    """按用户原话召回最相关的工具（纯字符串打分，零 Token）。

    打分口径刻意简单可解释：
    - 命中一个 ``triggers`` 短语：+3
    - 命中工具名片段（如 ``correlation``）：+2
    - 只命中工具名里的通用段（``data`` / ``eda`` / ``ml`` 等）：不计分

    返回按分数降序、截断到 ``limit``。分数低于 ``min_score`` 的一律不返回 ——
    「召回了一堆无关工具」比「什么都没召回」更干扰判断。
    """
    query = (text or "").strip().lower()
    if not query:
        return []
    results: list[ToolRecall] = []
    for name, tool_card in TOOL_CARDS.items():
        score = 0
        matched: list[str] = []
        for trigger in tool_card.triggers:
            if trigger and trigger.lower() in query:
                score += 3
                matched.append(trigger)
        # 英文片段：只在用户输入里以独立片段出现时计分
        for token in _name_tokens(name):
            if len(token) <= 3 or token in ("data", "eda"):
                continue
            if token in query:
                score += 2
                matched.append(token)
        if score >= min_score:
            results.append(ToolRecall(name=name, score=score, matched=tuple(dict.fromkeys(matched))))
    results.sort(key=lambda r: (-r.score, r.name))
    return results[: max(0, limit)]
