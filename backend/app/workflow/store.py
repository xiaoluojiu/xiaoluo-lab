"""Workflow 定义持久化。

设计取舍
--------
- 每次操作开一个**短会话**，不把 Session 挂到进程级单例上：Workflow 会在
  请求线程与后台线程里被执行，长生命周期 Session 不是线程安全的。
- 存储失败必须让调用方知道：不能出现「界面显示保存成功、重启后消失」。
  因此 :meth:`save` 直接上抛，由 ``WorkflowService`` 回滚内存状态并报错。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import delete, select

from app.core.database import SessionLocal
from app.core.logging import get_logger
from app.models.workflow import WorkflowDefinition, WorkflowRunRecord
from app.workflow.models import Workflow

logger = get_logger(__name__)


@dataclass
class StoredRun:
    """从数据库读出的运行快照（不含节点运行时输出）。"""

    run_id: str
    workflow_id: int
    workflow_name: str
    status: str
    started_at: float
    finished_at: float | None = None
    duration_ms: float | None = None
    error: str = ""
    node_states: dict[str, str] = field(default_factory=dict)
    logs: list[dict[str, Any]] = field(default_factory=list)
    workflow_snapshot: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "workflow_id": self.workflow_id,
            "workflow_name": self.workflow_name,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "node_states": dict(self.node_states),
            "failed_nodes": [
                str(item.get("node_id"))
                for item in self.logs
                if item.get("status") == "failed"
            ],
        }


class WorkflowStore:
    """工作流定义的读写（SQLite / PostgreSQL 通用）。"""

    def __init__(self, session_factory: Callable[[], Any] | None = None) -> None:
        self._session_factory = session_factory or SessionLocal

    def load_all(self) -> list[Workflow]:
        """启动时加载全部定义。读失败只告警，不让整个服务起不来。"""
        try:
            with self._session_factory() as db:
                rows = db.scalars(
                    select(WorkflowDefinition).order_by(WorkflowDefinition.id)
                ).all()
                return [Workflow.from_dict(row.to_workflow_dict()) for row in rows]
        except Exception:  # noqa: BLE001 - 存储暂时不可用不应阻断进程启动
            logger.exception("加载工作流定义失败，本次以空仓库启动")
            return []

    def save(self, workflow: Workflow) -> None:
        """新增或更新一条定义。``id`` 不在 metadata 里视为编程错误。"""
        raw_id = (workflow.metadata or {}).get("id")
        if raw_id is None:
            raise ValueError("workflow.metadata['id'] 缺失，拒绝持久化")
        workflow_id = int(raw_id)

        with self._session_factory() as db:
            row = db.get(WorkflowDefinition, workflow_id)
            if row is None:
                row = WorkflowDefinition(
                    id=workflow_id,
                    name=workflow.name,
                    nodes=[n.to_dict() for n in workflow.nodes],
                    edges=[e.to_dict() for e in workflow.edges],
                    extra_json=dict(workflow.metadata),
                )
                db.add(row)
            else:
                row.name = workflow.name
                row.nodes = [n.to_dict() for n in workflow.nodes]
                row.edges = [e.to_dict() for e in workflow.edges]
                row.extra_json = dict(workflow.metadata)
            db.commit()

    def delete(self, workflow_id: int) -> None:
        with self._session_factory() as db:
            row = db.get(WorkflowDefinition, int(workflow_id))
            if row is not None:
                db.delete(row)
                db.commit()


class WorkflowRunStore:
    """工作流运行历史仓储。

    写入失败**不阻断运行**：历史是审计与复现能力，不能因为一次磁盘/数据库
    抖动让用户正在跑的分析失败；但必须留下明确日志，避免静默丢失。
    """

    def __init__(self, session_factory: Callable[[], Any] | None = None) -> None:
        self._session_factory = session_factory or SessionLocal

    def start(
        self,
        *,
        run_id: str,
        workflow: Workflow,
        started_at: float,
    ) -> None:
        """登记一次运行（状态 running）。"""
        try:
            with self._session_factory() as db:
                db.add(
                    WorkflowRunRecord(
                        run_id=run_id,
                        workflow_id=int((workflow.metadata or {}).get("id") or 0),
                        workflow_name=workflow.name,
                        status="running",
                        started_at=started_at,
                        node_states={},
                        logs=[],
                        workflow_snapshot=workflow.to_dict(),
                    )
                )
                db.commit()
        except Exception:  # noqa: BLE001 - 历史写入失败不影响实际运行
            logger.exception("写入工作流运行记录失败：%s", run_id)

    def finish(
        self,
        *,
        run_id: str,
        workflow_id: int,
        status: str,
        node_states: dict[str, str],
        logs: list[dict[str, Any]],
        error: str = "",
        started_at: float = 0.0,
        finished_at: float | None = None,
    ) -> None:
        """运行结束落库（登录 / 更新同一行）。"""
        ended = finished_at if finished_at is not None else time.time()
        duration_ms = max(0.0, (ended - started_at) * 1000.0) if started_at else None
        try:
            with self._session_factory() as db:
                row = db.scalar(
                    select(WorkflowRunRecord).where(WorkflowRunRecord.run_id == run_id)
                )
                if row is None:
                    # start 写入失败时兜底补一条，保证终态不丢
                    row = WorkflowRunRecord(
                        run_id=run_id,
                        workflow_id=int(workflow_id),
                        started_at=started_at,
                    )
                    db.add(row)
                row.status = status
                row.finished_at = ended
                row.duration_ms = duration_ms
                row.error = error
                row.node_states = dict(node_states)
                row.logs = list(logs)
                db.commit()
        except Exception:  # noqa: BLE001
            logger.exception("更新工作流运行记录失败：%s", run_id)

    def get(self, run_id: str) -> StoredRun | None:
        with self._session_factory() as db:
            row = db.scalar(
                select(WorkflowRunRecord).where(WorkflowRunRecord.run_id == run_id)
            )
            if row is None:
                return None
            return StoredRun(
                run_id=row.run_id,
                workflow_id=int(row.workflow_id or 0),
                workflow_name=str(row.workflow_name or ""),
                status=str(row.status or "failed"),
                started_at=float(row.started_at or 0.0),
                finished_at=row.finished_at,
                duration_ms=row.duration_ms,
                error=str(row.error or ""),
                node_states=dict(row.node_states or {}),
                logs=list(row.logs or []),
                workflow_snapshot=dict(row.workflow_snapshot or {}),
            )

    def list_for_workflow(
        self, workflow_id: int, *, limit: int = 20
    ) -> list[StoredRun]:
        safe_limit = max(1, min(int(limit), 200))
        with self._session_factory() as db:
            rows = db.scalars(
                select(WorkflowRunRecord)
                .where(WorkflowRunRecord.workflow_id == int(workflow_id))
                .order_by(WorkflowRunRecord.started_at.desc())
                .limit(safe_limit)
            ).all()
            return [
                StoredRun(
                    run_id=row.run_id,
                    workflow_id=int(row.workflow_id or 0),
                    workflow_name=str(row.workflow_name or ""),
                    status=str(row.status or "failed"),
                    started_at=float(row.started_at or 0.0),
                    finished_at=row.finished_at,
                    duration_ms=row.duration_ms,
                    error=str(row.error or ""),
                    node_states=dict(row.node_states or {}),
                    logs=list(row.logs or []),
                    workflow_snapshot=dict(row.workflow_snapshot or {}),
                )
                for row in rows
            ]

    def delete_for_workflow(self, workflow_id: int) -> None:
        with self._session_factory() as db:
            db.execute(
                delete(WorkflowRunRecord).where(
                    WorkflowRunRecord.workflow_id == int(workflow_id)
                )
            )
            db.commit()

    def mark_interrupted(self) -> int:
        """启动时把上次进程遗留的 running 记录标记为失败。

        否则历史里会永远挂着一条「运行中」，用户无法判断它是不是还在跑。
        """
        now = time.time()
        try:
            with self._session_factory() as db:
                rows = db.scalars(
                    select(WorkflowRunRecord).where(
                        WorkflowRunRecord.status.in_(("pending", "running"))
                    )
                ).all()
                for row in rows:
                    row.status = "failed"
                    row.finished_at = now
                    if row.started_at:
                        row.duration_ms = max(0.0, (now - float(row.started_at)) * 1000.0)
                    row.error = "服务重启，运行被中断（历史记录已保留）"
                db.commit()
                return len(rows)
        except Exception:  # noqa: BLE001
            logger.exception("标记中断的工作流运行失败")
            return 0

    def prune(self, workflow_id: int, *, keep: int = 50) -> None:
        """只保留最近 ``keep`` 条已结束记录，避免历史无限增长。"""
        safe_keep = max(1, int(keep))
        try:
            with self._session_factory() as db:
                stale_ids = db.scalars(
                    select(WorkflowRunRecord.id)
                    .where(
                        WorkflowRunRecord.workflow_id == int(workflow_id),
                        WorkflowRunRecord.status != "running",
                    )
                    .order_by(WorkflowRunRecord.started_at.desc())
                    .offset(safe_keep)
                ).all()
                if stale_ids:
                    db.execute(
                        delete(WorkflowRunRecord).where(
                            WorkflowRunRecord.id.in_(stale_ids)
                        )
                    )
                    db.commit()
        except Exception:  # noqa: BLE001
            logger.exception("清理工作流运行历史失败：%s", workflow_id)
