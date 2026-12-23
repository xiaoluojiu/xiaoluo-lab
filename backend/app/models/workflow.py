"""WorkflowDefinition：节点式工作流的持久化定义。

为什么必须落库
--------------
Workflow 曾经只存在 ``WorkflowService`` 的进程内字典里：服务一重启，
用户搭好的所有流程全部消失（前端只剩 localStorage 草稿）。
节点配置是**用户资产**，必须与数据集、实验一样可长期保存。

为什么不用 ``metadata`` 作列名
------------------------------
``metadata`` 是 SQLAlchemy Declarative 的保留属性（指向 MetaData），
直接用会与 ORM 冲突，因此列名取 ``extra_json``，对外仍叫 ``metadata``。
"""

from __future__ import annotations

from sqlalchemy import JSON, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import BaseModel


class WorkflowDefinition(BaseModel):
    """一条工作流定义（节点 / 边 / 元信息）。"""

    __tablename__ = "workflows"

    name: Mapped[str] = mapped_column(String(255), index=True)
    nodes: Mapped[list] = mapped_column(JSON, default=list)
    edges: Mapped[list] = mapped_column(JSON, default=list)
    # 工作流元信息（含 id、画布坐标等）；id 也单独作为主键存在
    extra_json: Mapped[dict] = mapped_column(JSON, default=dict)

    def to_workflow_dict(self) -> dict:
        """转成 ``Workflow.from_dict`` 可直接消费的结构。"""
        metadata = dict(self.extra_json or {})
        metadata["id"] = self.id
        return {
            "name": self.name,
            "nodes": list(self.nodes or []),
            "edges": list(self.edges or []),
            "metadata": metadata,
        }


class WorkflowRunRecord(BaseModel):
    """一次工作流运行的历史记录。

    为什么只存日志与状态、不存节点输出
    ----------------------------------
    节点输出里可能是完整的 DataFrame、训练好的模型或 sklearn Pipeline，
    既无法安全 JSON 序列化，也不应该重复占用数据库体积。运行产物已经落
    在存储层（数据集版本 / 模型文件），这里保留足以还原「跑了什么、哪一步
    失败、耗时多少」的信息即可。

    ``workflow_snapshot`` 保存运行当时的节点与边：工作流随后被编辑或删除，
    历史仍然能解释当时到底执行了什么（科研复现的关键）。
    """

    __tablename__ = "workflow_runs"

    #: 对外运行 id（字符串，跨重启唯一）
    run_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    workflow_id: Mapped[int] = mapped_column(Integer, index=True)
    #: 运行当时的名称快照（工作流改名后历史仍可读）
    workflow_name: Mapped[str] = mapped_column(String(255), default="")
    status: Mapped[str] = mapped_column(String(16), index=True, default="running")
    started_at: Mapped[float] = mapped_column(Float, default=0.0)
    finished_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    error: Mapped[str] = mapped_column(Text, default="")
    node_states: Mapped[dict] = mapped_column(JSON, default=dict)
    logs: Mapped[list] = mapped_column(JSON, default=list)
    workflow_snapshot: Mapped[dict] = mapped_column(JSON, default=dict)
