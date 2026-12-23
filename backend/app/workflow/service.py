"""WorkflowService：定义管理 + 运行编排。

- 定义可注入 ``WorkflowStore`` 落库（服务重启后仍在）；不注入时为纯内存模式。
- ``start`` 登记句柄后立刻返回，执行放后台线程；``run`` 内部等待完成，
  供 Agent 工具 / 单测保持同步语义。
- ``cancel`` 通过线程安全事件在下一个节点边界生效。

create / get / list / update / start / run / cancel / clone。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.core.exceptions import NotFoundException, ValidationException
from app.core.logging import get_logger
from app.workflow.executor import NodeLog, NodeRunner, WorkflowExecutor, WorkflowRunResult
from app.workflow.models import Workflow
from app.workflow.state import NodeStatus
from app.workflow.store import WorkflowRunStore, WorkflowStore
from app.workflow.validator import validate_workflow

logger = get_logger(__name__)


@dataclass
class WorkflowRunHandle:
    """一次工作流运行的句柄（保存状态与取消标记）。"""

    run_id: str
    workflow_id: int
    status: NodeStatus = NodeStatus.PENDING
    result: WorkflowRunResult | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    #: 完成信号。异步运行时调用方靠它等待终态；同步运行时 ``run()`` 内部也用它。
    done: threading.Event = field(default_factory=threading.Event)
    #: 执行线程里抛出的原始异常（保留类型，同步调用方按旧行为原样上抛）。
    exc: BaseException | None = None
    #: 失败原因摘要，随 ``GET /workflow/runs/{id}`` 返回给前端展示。
    error: str = ""
    #: 开始时间（用于计算耗时与历史排序）
    started_at: float = field(default_factory=time.time)
    #: 结束时间（进行中为 None）
    finished_at: float | None = None


class WorkflowService:
    """工作流全生命周期管理（进程内仓库）。"""

    # 运行句柄保留上限。handle.result 会持有节点输出，其中包含 _df/_model/_pipeline
    # 这些运行时对象（完整数据集与训练好的模型），不设上限会让长驻进程把所有历史
    # 运行的内存一直占着。超限时按插入顺序淘汰最旧的「已结束」句柄。
    _MAX_RUNS = 200

    def __init__(
        self,
        node_runners: dict[str, NodeRunner] | None = None,
        required_config_keys: dict[str, set[str]] | None = None,
        *,
        store: WorkflowStore | None = None,
        run_store: WorkflowRunStore | None = None,
    ) -> None:
        self._workflows: dict[int, Workflow] = {}
        self._next_id = 1
        self._runs: dict[str, WorkflowRunHandle] = {}
        # 持久化仓库。``None`` 表示纯内存模式（单测 / 临时编排），行为与旧版一致。
        self._store = store
        self._loaded = store is None
        # 运行历史仓储（与定义分开：历史写入失败不应该影响定义管理）
        self._run_store = run_store
        self._runs_reconciled = False
        # 进程一启动就修复上次遗留的 running 记录：否则历史里会永远挂着
        # 一条「运行中」，用户无法判断它是否还在跑。
        self._reconcile_runs()
        # run_id 序号必须独立于 _runs 的长度：用 len(_runs) 推导会在淘汰/清理后
        # 重号，新句柄直接覆盖掉同名活句柄（cancel 随即失效）。
        self._run_seq = 0
        self._run_lock = threading.Lock()
        # 工作流仓库锁：_next_id 自增与 _workflows 写入此前完全无锁（_run_lock 只保护 _runs），
        # 并发 create 会产生重复 id 并互相覆盖。共享单例下必须串行化。
        self._wf_lock = threading.RLock()
        self.node_runners: dict[str, NodeRunner] = dict(node_runners or {})
        # 必需参数规格（来自 runners.NODE_REQUIRED_CONFIG）。只在 run() 前的预检里用，
        # **刻意不参与 create/update 校验**：画布允许「先搭图、后填参数」的草稿，
        # 前端「流程体检」也把缺参数判为 warning 而非 error。若在创建时就拦截，
        # 用户将无法保存半成品流程。
        self.required_config_keys: dict[str, set[str]] = dict(required_config_keys or {})
        self._executor = WorkflowExecutor()

    # create / get / list / update
    def _ensure_loaded(self) -> None:
        """首次访问时从持久化仓库回填内存索引（只执行一次）。"""
        self._reconcile_runs()
        if self._loaded:
            return
        with self._wf_lock:
            if self._loaded:
                return
            for workflow in self._store.load_all():
                raw_id = (workflow.metadata or {}).get("id")
                try:
                    workflow_id = int(raw_id)
                except (TypeError, ValueError):
                    logger.warning("跳过缺少 id 的工作流定义：%s", workflow.name)
                    continue
                self._workflows[workflow_id] = workflow
                self._next_id = max(self._next_id, workflow_id + 1)
            self._loaded = True

    def _reconcile_runs(self) -> None:
        """把上次进程遗留的「运行中」记录标记为中断（只做一次）。"""
        if self._runs_reconciled or self._run_store is None:
            return
        self._runs_reconciled = True
        try:
            count = self._run_store.mark_interrupted()
            if count:
                logger.warning("已将 %d 条遗留的工作流运行标记为中断", count)
        except Exception:  # noqa: BLE001 - 历史修复失败不影响服务启动
            logger.exception("标记遗留工作流运行失败")

    def _persist(self, workflow: Workflow) -> None:
        """落库；失败必须上抛，避免「界面成功、重启丢失」。"""
        if self._store is None:
            return
        try:
            self._store.save(workflow)
        except Exception as exc:  # noqa: BLE001 - 统一翻译成业务异常
            logger.exception("工作流保存失败：%s", workflow.name)
            raise ValidationException(
                "工作流保存失败，请稍后重试",
                details={"error": str(exc)},
            ) from exc

    def create(
        self,
        *,
        name: str,
        nodes: list[dict[str, Any]] | list | None = None,
        edges: list[dict[str, Any]] | list | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Workflow:
        self._ensure_loaded()
        workflow = self._build_workflow(name, nodes, edges, metadata)
        self._ensure_valid(workflow)
        with self._wf_lock:
            workflow_id = self._next_id
            self._next_id += 1
            # id 通过 metadata 回传（保持 Workflow 为纯数据结构）。写入必须和入库
            # 处于同一个临界区：否则仓库里会短暂存在一个「没有 id」的工作流，而
            # 并发的 get()/to_dict() 恰好读到它时就会漏掉 id 字段。
            workflow.metadata["id"] = workflow_id
            self._workflows[workflow_id] = workflow
        try:
            self._persist(workflow)
        except Exception:
            with self._wf_lock:
                self._workflows.pop(workflow_id, None)
            raise
        return workflow

    def get(self, workflow_id: int) -> Workflow:
        self._ensure_loaded()
        workflow = self._workflows.get(workflow_id)
        if workflow is None:
            raise NotFoundException(
                "workflow not found", details={"workflow_id": workflow_id}
            )
        return workflow

    def list(self) -> list[dict[str, Any]]:
        self._ensure_loaded()
        with self._wf_lock:
            items = list(self._workflows.items())
        return [
            {"id": wid, "name": w.name, "nodes": len(w.nodes), "edges": len(w.edges)}
            for wid, w in sorted(items)
        ]

    def update(
        self,
        workflow_id: int,
        *,
        name: str | None = None,
        nodes: list | None = None,
        edges: list | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Workflow:
        workflow = self.get(workflow_id)
        new_name = name if name is not None else workflow.name
        new_nodes = (
            nodes
            if nodes is not None
            else [n.to_dict() for n in workflow.nodes]
        )
        new_edges = (
            edges if edges is not None else [e.to_dict() for e in workflow.edges]
        )
        new_metadata = dict(metadata if metadata is not None else workflow.metadata)
        updated = self._build_workflow(new_name, new_nodes, new_edges, new_metadata)
        self._ensure_valid(updated)
        updated.metadata["id"] = workflow_id
        with self._wf_lock:
            self._workflows[workflow_id] = updated
        try:
            self._persist(updated)
        except Exception:
            # 落库失败时恢复旧定义，保持内存与磁盘一致
            with self._wf_lock:
                self._workflows[workflow_id] = workflow
            raise
        return updated

    def delete(self, workflow_id: int) -> None:
        self.get(workflow_id)
        if self._store is not None:
            try:
                self._store.delete(workflow_id)
            except Exception as exc:  # noqa: BLE001
                logger.exception("删除工作流定义失败：%s", workflow_id)
                raise ValidationException(
                    "工作流删除失败，请稍后重试",
                    details={"error": str(exc)},
                ) from exc
        with self._wf_lock:
            self._workflows.pop(workflow_id, None)
        # 删除工作流时一并清理运行历史，避免留下无法访问的孤儿记录。
        if self._run_store is not None:
            try:
                self._run_store.delete_for_workflow(workflow_id)
            except Exception:  # noqa: BLE001 - 定义已删除，历史清理失败不应回滚
                logger.exception("清理工作流运行历史失败：%s", workflow_id)

    # run / cancel / clone
    def _register_run(self, workflow: Workflow) -> WorkflowRunHandle:
        """在临界区内分配 run_id、登记句柄并写入运行历史。

        run_id 带毫秒时间戳：只靠进程内自增序号的话，服务重启后序号归零，
        会与数据库里已有的 ``wf_1_1`` 冲突。
        """
        workflow_id = int((workflow.metadata or {}).get("id") or 0)
        with self._run_lock:
            self._run_seq += 1
            handle = WorkflowRunHandle(
                run_id=f"wf_{workflow_id}_{int(time.time() * 1000)}_{self._run_seq}",
                workflow_id=workflow_id,
                status=NodeStatus.RUNNING,
            )
            self._runs[handle.run_id] = handle
            self._evict_runs_locked()
        if self._run_store is not None:
            self._run_store.start(
                run_id=handle.run_id,
                workflow=workflow,
                started_at=handle.started_at,
            )
        return handle

    def _persist_run_finish(self, handle: WorkflowRunHandle) -> None:
        """把终态、节点状态与日志落到运行历史。"""
        if self._run_store is None:
            return
        result = handle.result
        self._run_store.finish(
            run_id=handle.run_id,
            workflow_id=handle.workflow_id,
            status=str(handle.status.value),
            node_states=dict(result.node_states) if result else {},
            logs=[log.to_dict() for log in result.logs] if result else [],
            error=handle.error,
            started_at=handle.started_at,
            finished_at=handle.finished_at,
        )
        # 历史保留上限：只留最近 50 条，避免日志无限增长。
        self._run_store.prune(handle.workflow_id, keep=50)

    def _execute_handle(
        self,
        handle: WorkflowRunHandle,
        workflow: Workflow,
        runners: dict[str, NodeRunner],
        context: dict[str, Any] | None,
        *,
        on_cleanup: Callable[[dict[str, Any]], None] | None = None,
        on_finish: Callable[[WorkflowRunHandle], None] | None = None,
    ) -> None:
        """真正执行一个已登记的句柄。

        不自己开线程：同步调用方（Agent 工具）必须留在**当前线程**执行，
        否则上下文里的 DB Session 会跨线程使用（SQLite 默认禁止）。
        """
        try:
            handle.result = self._executor.execute(
                workflow,
                runners,
                context=context,
                is_cancelled=handle.cancel_event.is_set,
            )
            handle.status = handle.result.status
        except BaseException as exc:  # noqa: BLE001 - 异常必须落到句柄，供同步/异步两路读取
            handle.status = NodeStatus.FAILED
            handle.exc = exc
            handle.error = str(exc)
            logger.exception("工作流运行失败：%s", handle.run_id)
        finally:
            handle.finished_at = time.time()
            # 先落历史再唤醒等待者：轮询到终态时历史已经可查。
            self._persist_run_finish(handle)
            if on_cleanup is not None and context is not None:
                try:
                    on_cleanup(context)
                except Exception:  # noqa: BLE001
                    logger.exception("工作流上下文清理失败：%s", handle.run_id)
            handle.done.set()
            if on_finish is not None:
                try:
                    on_finish(handle)
                except Exception:  # noqa: BLE001 - 回调失败不影响运行结论
                    logger.exception("工作流完成回调失败：%s", handle.run_id)

    def run(
        self,
        workflow_id: int,
        *,
        context: dict[str, Any] | None = None,
        node_runners: dict[str, NodeRunner] | None = None,
    ) -> WorkflowRunHandle:
        """同步执行工作流（Agent 工具 / 单测使用）。

        保持「在调用线程执行」的旧语义：Agent 引擎本身已在后台线程跑，
        再套一层线程会让请求级 DB Session 跨线程使用。
        """
        workflow = self.get(workflow_id)
        # 运行前预检：把「必需参数缺失」一次性全部报出来。
        # 不这样做的话，缺 dataset_id 的节点要等前面节点都跑完才报错——对 ml.train
        # 这类节点意味着白白先做一遍昂贵的数据加工。此检查只挡 run，不挡 create/update。
        self._ensure_runnable(workflow)
        runners = {**self.node_runners, **(node_runners or {})}
        handle = self._register_run(workflow)
        self._execute_handle(handle, workflow, runners, context)
        if handle.exc is not None:
            raise handle.exc
        return handle

    def start(
        self,
        workflow_id: int,
        *,
        context: dict[str, Any] | None = None,
        node_runners: dict[str, NodeRunner] | None = None,
        on_finish: Callable[[WorkflowRunHandle], None] | None = None,
        context_factory: Callable[[], dict[str, Any]] | None = None,
        on_cleanup: Callable[[dict[str, Any]], None] | None = None,
    ) -> WorkflowRunHandle:
        """登记并**立即返回**运行句柄，实际执行放到后台线程。

        HTTP 接口必须走这条路径：否则 ``run_id`` 要等全部节点跑完才返回，
        前端既拿不到进度，也没有机会点「取消」——长任务还会把请求拖到网关超时。
        运行前的参数预检仍在当前线程同步完成，缺参依旧会立刻报给调用方。

        ``context_factory`` / ``on_cleanup`` 用于异步场景：请求级依赖（DB Session）
        会在响应返回时关闭，后台线程必须自己建一套资源并在结束时释放。
        """
        workflow = self.get(workflow_id)
        self._ensure_runnable(workflow)
        runners = {**self.node_runners, **(node_runners or {})}
        handle = self._register_run(workflow)

        def _worker() -> None:
            run_context = context
            try:
                if context_factory is not None:
                    run_context = context_factory()
                self._execute_handle(
                    handle,
                    workflow,
                    runners,
                    run_context,
                    on_cleanup=on_cleanup,
                    on_finish=on_finish,
                )
            except BaseException as exc:  # noqa: BLE001 - 资源构建失败同样要落到句柄
                handle.status = NodeStatus.FAILED
                handle.exc = exc
                handle.error = str(exc)
                logger.exception("工作流启动失败：%s", handle.run_id)
                handle.done.set()
                if on_finish is not None:
                    try:
                        on_finish(handle)
                    except Exception:  # noqa: BLE001
                        logger.exception("工作流完成回调失败：%s", handle.run_id)

        threading.Thread(
            target=_worker,
            name=f"workflow-run-{handle.run_id}",
            daemon=True,
        ).start()
        return handle

    def cancel(self, run_id: str) -> bool:
        """请求取消运行（下一个节点边界生效）。"""
        handle = self._runs.get(run_id)
        if handle is None:
            raise NotFoundException("workflow run not found", details={"run_id": run_id})
        if handle.status in (NodeStatus.PENDING, NodeStatus.RUNNING):
            handle.cancel_event.set()
            return True
        return False

    def get_run(self, run_id: str) -> WorkflowRunHandle:
        handle = self._runs.get(run_id)
        if handle is not None:
            return handle
        # 内存句柄会被淘汰、进程重启也会清空：回退到数据库里的历史记录。
        record = self._run_store.get(run_id) if self._run_store is not None else None
        if record is None:
            raise NotFoundException("workflow run not found", details={"run_id": run_id})
        try:
            status = NodeStatus(record.status)
        except ValueError:
            status = NodeStatus.FAILED
        logs = [
            NodeLog(
                node_id=str(item.get("node_id") or ""),
                status=str(item.get("status") or ""),
                started_at=item.get("started_at"),
                finished_at=item.get("finished_at"),
                duration_ms=item.get("duration_ms"),
                error=item.get("error"),
            )
            for item in record.logs
            if isinstance(item, dict)
        ]
        handle = WorkflowRunHandle(
            run_id=record.run_id,
            workflow_id=record.workflow_id,
            status=status,
            result=WorkflowRunResult(
                status=status,
                node_states=dict(record.node_states),
                outputs={},  # 运行时产物不落库，见 WorkflowRunRecord 的说明
                logs=logs,
            ),
            error=record.error,
            started_at=record.started_at,
            finished_at=record.finished_at,
        )
        handle.done.set()
        return handle

    def list_runs(self, workflow_id: int, *, limit: int = 20) -> list[dict[str, Any]]:
        """列出某个工作流的运行历史（数据库优先，纯内存模式回退句柄）。"""
        self.get(workflow_id)  # 校验工作流存在，避免返回孤儿历史
        if self._run_store is not None:
            return [
                record.summary()
                for record in self._run_store.list_for_workflow(workflow_id, limit=limit)
            ]
        with self._run_lock:
            handles = [
                h for h in self._runs.values() if h.workflow_id == int(workflow_id)
            ]
        handles.sort(key=lambda h: h.started_at, reverse=True)
        return [
            {
                "run_id": h.run_id,
                "workflow_id": h.workflow_id,
                "workflow_name": "",
                "status": str(h.status.value),
                "started_at": h.started_at,
                "finished_at": h.finished_at,
                "duration_ms": (
                    max(0.0, (h.finished_at - h.started_at) * 1000.0)
                    if h.finished_at
                    else None
                ),
                "error": h.error,
                "node_states": {},
                "failed_nodes": [
                    log.node_id
                    for log in (h.result.logs if h.result else [])
                    if log.status == "failed"
                ],
            }
            for h in handles[: max(1, min(limit, 200))]
        ]

    def _evict_runs_locked(self) -> None:
        """淘汰最旧的已结束运行句柄（调用方必须已持有 _run_lock）。

        只淘汰终态句柄：仍在 PENDING/RUNNING 的运行一旦被移除，cancel(run_id)
        就会报 404，用户将永远无法取消它。
        """
        if len(self._runs) <= self._MAX_RUNS:
            return
        # dict 保持插入顺序 ⇒ 从最旧的一条开始尝试淘汰。
        for run_id in list(self._runs):
            if len(self._runs) <= self._MAX_RUNS:
                break
            handle = self._runs.get(run_id)
            if handle is None:
                continue
            if handle.status in (NodeStatus.PENDING, NodeStatus.RUNNING):
                continue
            self._runs.pop(run_id, None)

    def clone(self, workflow_id: int, *, new_name: str | None = None) -> Workflow:
        """深拷贝工作流为新工作流（名称缺省加 (copy) 后缀）。"""
        source = self.get(workflow_id)
        copy = Workflow.from_dict(source.to_dict())
        copy.name = new_name or f"{source.name} (copy)"
        copy.metadata = dict(copy.metadata)
        copy.metadata.pop("id", None)
        self._ensure_valid(copy)
        with self._wf_lock:
            workflow_id_new = self._next_id
            self._next_id += 1
            copy.metadata["id"] = workflow_id_new
            self._workflows[workflow_id_new] = copy
        try:
            self._persist(copy)
        except Exception:
            with self._wf_lock:
                self._workflows.pop(workflow_id_new, None)
            raise
        return copy

    @staticmethod
    def _build_workflow(
        name: str,
        nodes: list | None,
        edges: list | None,
        metadata: dict[str, Any] | None,
    ) -> Workflow:
        if not name:
            raise ValidationException("workflow name 不能为空")
        return Workflow.from_dict(
            {
                "name": name,
                "nodes": nodes or [],
                "edges": edges or [],
                "metadata": metadata or {},
            }
        )

    def _ensure_valid(self, workflow: Workflow) -> None:
        validation = validate_workflow(workflow, known_types=set(self.node_runners))
        if not validation.ok:
            raise ValidationException(
                "工作流校验失败",
                details={"errors": validation.errors, "warnings": validation.warnings},
            )

    def _ensure_runnable(self, workflow: Workflow) -> None:
        """运行前预检：结构 + 必需参数。

        与 _ensure_valid 分开是有意的：创建/更新只做结构校验（允许保存草稿），
        运行才要求参数齐全。未配置规格时退化为「不检查」，保持旧行为。
        """
        if not self.required_config_keys:
            return
        validation = validate_workflow(
            workflow,
            known_types=set(self.node_runners),
            required_config_keys=self.required_config_keys,
        )
        if not validation.ok:
            raise ValidationException(
                "工作流无法执行：配置不完整",
                details={"errors": validation.errors, "warnings": validation.warnings},
            )
