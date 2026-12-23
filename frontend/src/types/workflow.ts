export interface WorkflowNode {
  id: string;
  type: string;
  config: Record<string, unknown>;
}

export interface WorkflowEdge {
  source: string;
  target: string;
}

export interface Workflow {
  id: number | null;
  name: string;
  nodes: WorkflowNode[];
  edges: WorkflowEdge[];
  metadata: Record<string, unknown>;
}

export interface WorkflowSummary {
  id: number;
  name: string;
  nodes: number;
  edges: number;
}

export interface NodeLog {
  node_id: string;
  status: string;
  started_at: number | null;
  finished_at: number | null;
  duration_ms: number | null;
  error: string | null;
}

export interface WorkflowRunResult {
  status: string;
  node_states: Record<string, string>;
  outputs: Record<string, unknown>;
  logs: NodeLog[];
}

export interface WorkflowRun {
  run_id: string;
  workflow_id: number;
  status: string;
  result: WorkflowRunResult | null;
  /** 执行线程异常摘要（status=failed 时由后端返回）。 */
  error?: string;
}

/** 运行历史列表项（不含节点输出，只有状态/耗时/失败信息）。 */
export interface WorkflowRunSummary {
  run_id: string;
  workflow_id: number;
  workflow_name: string;
  status: string;
  /** Unix 秒 */
  started_at: number;
  /** Unix 秒 */
  finished_at: number | null;
  duration_ms: number | null;
  error: string;
  node_states: Record<string, string>;
  failed_nodes: string[];
}
