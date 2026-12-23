"""Workflow 运行历史持久化。

覆盖三件事：
1. 运行结束后历史可被**新的服务实例**读到（等价于进程重启）；
2. 详情能从数据库还原状态与节点日志；
3. 上次进程遗留的 running 记录在启动时被标记为中断，而不是永远挂着。
"""

from __future__ import annotations

import time
import uuid

from app.workflow.service import WorkflowService
from app.workflow.state import NodeStatus
from app.workflow.store import WorkflowRunStore, WorkflowStore


def _service() -> WorkflowService:
    return WorkflowService(
        node_runners={"echo": lambda node, upstream, context: {"node": node.id}},
        store=WorkflowStore(),
        run_store=WorkflowRunStore(),
    )


def _create(service: WorkflowService) -> int:
    workflow = service.create(
        name=f"run-history-{uuid.uuid4().hex[:8]}",
        nodes=[{"id": "n1", "type": "echo", "config": {}}],
        edges=[],
    )
    return int(workflow.metadata["id"])


def test_run_history_survives_new_service() -> None:
    first = _service()
    workflow_id = _create(first)
    handle = first.run(workflow_id)

    # 新实例没有内存句柄，只能从数据库读
    second = _service()
    rows = second.list_runs(workflow_id)
    assert [row["run_id"] for row in rows] == [handle.run_id]
    assert rows[0]["status"] == NodeStatus.SUCCESS.value

    loaded = second.get_run(handle.run_id)
    assert loaded.status == NodeStatus.SUCCESS
    assert loaded.error == ""
    assert [log.node_id for log in loaded.result.logs] == ["n1"]
    assert loaded.result.logs[0].status == NodeStatus.SUCCESS.value

    second.delete(workflow_id)
    assert WorkflowRunStore().list_for_workflow(workflow_id) == []


def test_stale_running_run_is_marked_interrupted() -> None:
    service = _service()
    workflow_id = _create(service)
    run_id = f"wf_stale_{uuid.uuid4().hex[:8]}"
    # 模拟「进程在运行中崩溃」：只有 start，没有 finish
    WorkflowRunStore().start(
        run_id=run_id,
        workflow=service.get(workflow_id),
        started_at=time.time(),
    )

    restarted = _service()  # 构造时执行中断修复
    loaded = restarted.get_run(run_id)
    assert loaded.status == NodeStatus.FAILED
    assert "中断" in loaded.error
    assert loaded.done.is_set()
    assert restarted.list_runs(workflow_id)[0]["status"] == NodeStatus.FAILED.value

    restarted.delete(workflow_id)
