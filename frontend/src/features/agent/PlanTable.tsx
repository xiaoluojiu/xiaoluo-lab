/**
 * 可编辑任务表（计划 IR 的可视化）。
 *
 * 设计要点
 * --------
 * - **只读态**：执行中 / 结束后展示每一步的工具、依赖、状态、耗时错误；
 * - **编辑态**（计划待确认）：可以切换工具、改标题、禁用或删除步骤，
 *   确认后把整张表回传后端，由独立校验器再校验一遍才执行；
 * - 组件本身**不发请求**：`onApply / onCancel` 由页面注入，保持展示与执行分离。
 */
import { useEffect, useMemo, useState } from "react";
import type { AgentPlan, AgentPlanStep } from "../../types/agent";
import type { AgentToolInfo, PlanEditStep } from "../../api/agent";
import { toolDisplayName } from "../../store/aiLab";

const STATUS_LABEL: Record<string, string> = {
  pending: "待执行",
  running: "执行中",
  success: "完成",
  failed: "失败",
  skipped: "已跳过",
  blocked: "未执行",
};

const STATUS_CLASS: Record<string, string> = {
  pending: "",
  running: "running",
  success: "success",
  failed: "failed",
  skipped: "muted",
  blocked: "warning",
};

const RISK_LABEL: Record<string, string> = { low: "低", medium: "中", high: "高" };

function toRows(plan: AgentPlan | null): PlanEditStep[] {
  return (plan?.steps ?? []).map((step: AgentPlanStep, index) => ({
    id: step.id || `s${index + 1}`,
    tool: step.tool,
    title: step.title || step.tool,
    enabled: step.enabled !== false,
  }));
}

export function PlanTable({
  plan,
  tools,
  busy = false,
  onApply,
  onCancel,
}: {
  plan: AgentPlan | null;
  tools: AgentToolInfo[];
  busy?: boolean;
  onApply?: (steps: PlanEditStep[]) => void;
  onCancel?: () => void;
}) {
  const editable = Boolean(plan?.awaiting_approval) && Boolean(onApply);
  const [rows, setRows] = useState<PlanEditStep[]>(() => toRows(plan));

  // 计划版本变化（首次下发 / 被后端改写）时重置编辑态；执行中的状态变化不重置，
  // 否则用户正在改的表会被一次轮询刷掉。
  useEffect(() => {
    setRows(toRows(plan));
  }, [plan?.version, plan?.awaiting_approval, plan?.goal]);

  const toolOptions = useMemo(
    () => [...tools].sort((a, b) => a.name.localeCompare(b.name)),
    [tools],
  );

  if (!plan?.steps?.length) {
    return <div className="muted">AI 尚未返回结构化执行计划。</div>;
  }

  const issues = plan.issues ?? [];
  const errors = issues.filter((i) => i.severity === "error");
  const warnings = issues.filter((i) => i.severity !== "error");
  const enabledCount = rows.filter((r) => r.enabled).length;

  function patch(index: number, changes: Partial<PlanEditStep>) {
    setRows((prev) => prev.map((row, i) => (i === index ? { ...row, ...changes } : row)));
  }

  function remove(index: number) {
    setRows((prev) => prev.filter((_, i) => i !== index));
  }

  function add() {
    const fallback = toolOptions[0]?.name ?? "dataset.inspect";
    setRows((prev) => [
      ...prev,
      { id: `s${prev.length + 1}-${Date.now().toString(36)}`, tool: fallback, title: "新增步骤", enabled: true },
    ]);
  }

  return (
    <div className={`ai-plan${editable ? " editable" : ""}`}>
      <div className="ai-plan-head">
        <div>
          <div className="ai-section-kicker">执行计划</div>
          <strong>{plan.goal || "当前分析"}</strong>
          {plan.strategy === "edited" && <span className="ai-plan-tag">已按你的编辑</span>}
        </div>
        {plan.awaiting_approval && <span className="ai-chip warn">待确认</span>}
      </div>

      <div className="ai-plan-table" role="table" aria-label="执行计划">
        <div className="ai-plan-row head" role="row">
          <span>#</span>
          <span>步骤</span>
          <span>工具</span>
          <span>状态</span>
          {editable && <span>操作</span>}
        </div>
        {(editable ? rows : (plan.steps ?? [])).map((raw, index) => {
          const step = raw as AgentPlanStep;
          const editing = editable;
          const status = step.status ?? "pending";
          return (
            <div className={`ai-plan-row${step.enabled === false ? " disabled" : ""}`} role="row" key={editing ? (raw as PlanEditStep).id : step.id || index}>
              <span className="ai-plan-index">{index + 1}</span>
              {editing ? (
                <input
                  className="ai-plan-input"
                  value={(raw as PlanEditStep).title}
                  aria-label={`第 ${index + 1} 步标题`}
                  onChange={(e) => patch(index, { title: e.target.value })}
                />
              ) : (
                <span className="ai-plan-title">
                  {step.title}
                  {step.optional && <em className="ai-plan-optional" title="失败可跳过">可跳过</em>}
                </span>
              )}
              {editing ? (
                <select
                  className="ai-plan-select"
                  value={(raw as PlanEditStep).tool}
                  aria-label={`第 ${index + 1} 步工具`}
                  onChange={(e) => patch(index, { tool: e.target.value })}
                >
                  {toolOptions.map((tool) => (
                    <option key={tool.name} value={tool.name}>
                      {toolDisplayName(tool.name, tools)}
                    </option>
                  ))}
                  {/* 工具清单没加载到时也要能显示当前值，避免 select 空白 */}
                  {!toolOptions.some((t) => t.name === (raw as PlanEditStep).tool) && (
                    <option value={(raw as PlanEditStep).tool}>{(raw as PlanEditStep).tool}</option>
                  )}
                </select>
              ) : (
                <span className="ai-plan-tool" title={step.tool}>
                  {toolDisplayName(step.tool, tools)}
                  {step.risk && step.risk !== "low" && (
                    <em className={`ai-plan-risk ${step.risk}`}>{RISK_LABEL[step.risk] ?? step.risk}风险</em>
                  )}
                </span>
              )}
              <span className={`ai-plan-status ${STATUS_CLASS[status] ?? ""}`} title={step.error || ""}>
                {editing ? ((raw as PlanEditStep).enabled ? "启用" : "已禁用") : STATUS_LABEL[status] ?? status}
              </span>
              {editable && (
                <span className="ai-plan-actions">
                  <label className="ai-plan-toggle">
                    <input
                      type="checkbox"
                      checked={(raw as PlanEditStep).enabled}
                      onChange={(e) => patch(index, { enabled: e.target.checked })}
                    />
                    启用
                  </label>
                  <button className="btn" type="button" onClick={() => remove(index)} title="从计划中删除这一步">
                    删除
                  </button>
                </span>
              )}
            </div>
          );
        })}
      </div>

      {editable && (
        <div className="ai-plan-add">
          <button className="btn" type="button" onClick={add}>＋ 添加步骤</button>
          <span className="muted">共 {enabledCount} 步将被执行</span>
        </div>
      )}

      {!!issues.length && (
        <ul className="ai-plan-issues">
          {[...errors, ...warnings].slice(0, 6).map((issue, i) => (
            <li key={`${issue.code}-${i}`} className={`ai-plan-issue ${issue.severity}`}>
              {issue.message}
            </li>
          ))}
        </ul>
      )}

      {!!plan.deferred_intents?.length && (
        <div className="ai-plan-deferred">
          本次未执行的意图：
          {plan.deferred_intents.map((item) => item.title || item.intent).join("、")}
        </div>
      )}

      {editable && (
        <div className="ai-plan-footer">
          <button className="btn" type="button" disabled={busy} onClick={onCancel}>
            取消执行
          </button>
          <button
            className="btn primary"
            type="button"
            disabled={busy || enabledCount === 0 || errors.length > 0}
            title={errors.length ? "计划存在错误，请先修正" : "按当前任务表执行"}
            onClick={() => onApply?.(rows.filter((row) => row.enabled))}
          >
            {busy ? "提交中…" : "按此计划执行"}
          </button>
        </div>
      )}
    </div>
  );
}
