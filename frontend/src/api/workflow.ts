/** Workflow API（Prompt 201 对应前端）。 */
import { client, unwrap } from "./client";
import type {
  Workflow,
  WorkflowRun,
  WorkflowRunSummary,
  WorkflowSummary,
} from "../types/workflow";

export function createWorkflow(body: {
  name: string;
  nodes: Workflow["nodes"];
  edges: Workflow["edges"];
  metadata?: Record<string, unknown>;
}) {
  return unwrap<Workflow>(client.post("/workflows", body));
}

export function listWorkflows() {
  return unwrap<WorkflowSummary[]>(client.get("/workflows"));
}

export function getWorkflow(id: number) {
  return unwrap<Workflow>(client.get(`/workflows/${id}`));
}

export function updateWorkflow(
  id: number,
  body: { name: string; nodes: Workflow["nodes"]; edges: Workflow["edges"] },
) {
  return unwrap<Workflow>(client.put(`/workflows/${id}`, body));
}

export function deleteWorkflow(id: number) {
  return unwrap<{ deleted: boolean }>(client.delete(`/workflows/${id}`));
}

export function runWorkflow(id: number, context: Record<string, unknown> = {}) {
  return unwrap<WorkflowRun>(client.post(`/workflows/${id}/run`, { context }));
}

/**
 * 工作流运行的说明文案。
 *
 * `POST /workflows/{id}/run` 现在**立即返回** run_id（节点在后台执行），
 * 页面据此展示执行记录与取消入口，并通过轮询拿到终态与各节点日志。
 */
export const WORKFLOW_RUN_ESTIMATE = "已提交运行，正在后台执行…";

/** 单次查询运行状态。 */
export function getWorkflowRun(runId: string) {
  return unwrap<WorkflowRun>(client.get(`/workflows/runs/${runId}`));
}

/** 运行历史（后端持久化，重启后仍可查）。 */
export function listWorkflowRuns(workflowId: number, limit = 20) {
  return unwrap<WorkflowRunSummary[]>(
    client.get(`/workflows/${workflowId}/runs`, { params: { limit } }),
  );
}

export function isWorkflowRunTerminal(run: WorkflowRun): boolean {
  return run.status === "success" || run.status === "failed" || run.status === "cancelled";
}

/**
 * 轮询运行直到终态。
 *
 * - 网络瞬断不终止轮询：已经提交的任务不应因为一次查询失败就“消失”。
 * - `onUpdate` 每拿到一次新状态就回调，页面可用它实时刷新进度与取消按钮。
 */
export async function waitForWorkflowRun(
  initial: WorkflowRun,
  options: {
    onUpdate?: (run: WorkflowRun) => void;
    signal?: AbortSignal;
    intervalMs?: number;
    /** 最长等待时间，默认 30 分钟；超时返回最后一次状态，避免页面无限轮询。 */
    timeoutMs?: number;
  } = {},
): Promise<WorkflowRun> {
  let current = initial;
  const interval = options.intervalMs ?? 800;
  const deadline = Date.now() + (options.timeoutMs ?? 30 * 60 * 1000);
  while (!isWorkflowRunTerminal(current)) {
    if (options.signal?.aborted || Date.now() >= deadline) return current;
    await new Promise((resolve) => setTimeout(resolve, interval));
    if (options.signal?.aborted || Date.now() >= deadline) return current;
    try {
      current = await getWorkflowRun(current.run_id);
    } catch (error) {
      // 后端重启后运行句柄会丢失（404）：继续轮询没有意义，直接结束。
      const status = (error as { response?: { status?: number } })?.response?.status;
      if (status === 404) return current;
      // 其它错误（网络抖动）下一轮继续，已提交的任务不应因此“消失”。
      continue;
    }
    options.onUpdate?.(current);
  }
  return current;
}

/** 从运行结果里提取失败节点，供页面展示“哪一步没通过”。 */
export function workflowRunErrors(run: WorkflowRun): string[] {
  const logs = run.result?.logs ?? [];
  return logs
    .filter((log) => log.status === "failed")
    .map((log) => `${log.node_id}：${log.error || "执行失败"}`);
}

export function cancelWorkflowRun(runId: string) {
  return unwrap<{ cancelled: boolean }>(
    client.post(`/workflows/runs/${runId}/cancel`),
  );
}

export function cloneWorkflow(id: number) {
  return unwrap<Workflow>(client.post(`/workflows/${id}/clone`));
}
