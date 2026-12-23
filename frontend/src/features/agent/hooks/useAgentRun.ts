/**
 * Agent 运行的全部状态与流程：发送、SSE、轮询、授权、取消。
 *
 * 页面不再持有这些状态，只负责布局；本 Hook 对外的契约是
 * 「给一组状态 + 几个动作」，不含任何 JSX。
 *
 * 与旧版相比的关键收敛：
 * - `activeRunId` 改为派生值（最后一个事件的 run_id ?? run.id），不再是需要在
 *   切会话时手工清空的 state —— 旧版漏清就会出现「对新会话点了旧 run 的允许」。
 * - 切会话的去重从 `switchSeqRef`（每个 await 后手工比对）改成 effect 的
 *   `cancelled` 闭包，少一类「忘了比对」的隐患。
 * - 进度 / 阶段的计算从 3 处各写一遍收敛为 `progressOfRun` / `stageOfRun`。
 *
 * ★ 会话镜像 Effect 的依赖纪律（本轮修的两个 P0 都出在这里）：
 * - 依赖数组里**只允许出现 `switchToken`**。页面传进来的 `onRunRestored` 是内联箭头
 *   函数，每次 render 都是新引用；一旦进依赖数组，effect 就会在每次 render 重跑，
 *   执行 `stopPolling() / abortStream() / clear() / setRun(null) / setInspectorTab("overview")`
 *   —— 表现为「AI 不回应、运行消失、SSE 被自己掐断、Inspector 页签锁死在概览」。
 * - 因此回调一律走 ref（`onRunRestoredRef` / `lastRunIdRef`），「会话切换」与
 *   「恢复完成后通知页面」两件事拆开：前者由 effect 负责，后者只是成功后的一次调用。
 * - `abortStream()` 只允许出现在三处：会话切换、组件卸载、新请求顶替旧请求。
 *   SSE 收到事件 / usage / progress / stage / busy 变化 / 普通 rerender 都不得中断它。
 */
import { useCallback, useEffect, useRef, useState } from "react";
import {
  cancelRun,
  confirmRun,
  denyRun,
  getRun,
  replyClarification,
  sendMessage,
  updateRunPlan,
  type AgentToolInfo,
  type PlanEditStep,
} from "../../../api/agent";
import { shouldAutoConfirm } from "../../../lib/toolPermissions";
import { toolDisplayName } from "../../../store/aiLab";
import type { AgentRun, ChatMessage, ClarificationRequest, InspectorTab, PermissionRequest } from "../../../types/agent";
import { useAgentEvents, type EventEffects } from "./useAgentEvents";
import { useAgentUsage } from "./useAgentUsage";

const STATUS_LABEL: Record<string, string> = {
  pending: "待运行",
  planning: "规划中",
  running: "执行中",
  waiting_confirmation: "等待确认",
  // ★ 后端 RunStatus 里有这个状态（runtime/models.py），前端曾长期缺它：
  // ① 标签缺失 ⇒ 界面直接回显原始字符串；② 轮询把它当终态立刻停止；
  // ③ 没有任何 UI 渲染待澄清问题 ⇒ 表现为「进度停在 8% 永久不动」。
  waiting_clarification: "等待补充信息",
  completed: "已完成",
  failed: "失败",
};

/** 轮询失败上限：后端不可达 / run 被删除（404）时不能 2s 一次无限重试。 */
const MAX_POLL_FAILURES = 8;
/**
 * 轮询的墙钟上限。
 *
 * `document.hidden` 时轮询会跳过本次请求（省后台资源），若标签页长期不回到前台，
 * 定时器既不推进也不计失败 ⇒ 无限期挂起。给一条总时长上限兜住这种情况。
 */
const POLL_MAX_MS = 600_000;
/** 需要用户介入的状态：轮询到这里必须停（继续轮询没有意义，答案在用户那里）。 */
const AWAITING_USER_STATUSES = new Set(["waiting_confirmation", "waiting_clarification"]);

/**
 * SSE 的两条超时，各管一件事 —— 只留一条必然出错。
 *
 * 1. **空闲上限**：`STREAM_IDLE_TIMEOUT_MS` 内一条事件都没有 ⇒ 后端大概率卡住了，
 *    必须放弃等待并给提示。它**每收到一条事件就重置**。
 * 2. **硬上限**：`STREAM_HARD_TIMEOUT_MS`。后端 `WALL_CLOCK_SECONDS` 是 600s，
 *    超过它引擎自己会终止运行；这里多留 20s 收尾余量。
 *
 * 为什么不能只有一条墙钟：早先只有一个 120s 的墙钟，而 ml.train 在大数据上
 * 跑两三百秒是常态、期间事件一直在推。于是界面在 120s 硬生生 abort，
 * 弹出「Agent 120 秒未响应」—— 用户明明看着进度条在走，却被告知没响应。
 * 反过来说只有空闲上限也不行：后端真的挂死时一条事件都不来，能一直等到天亮。
 */
const STREAM_IDLE_TIMEOUT_MS = 120_000;
const STREAM_HARD_TIMEOUT_MS = 620_000;

/** 仍在进行中的状态（轮询需要继续）。与 AWAITING_USER_STATUSES 互补。 */
function isInFlight(status: string): boolean {
  return !AWAITING_USER_STATUSES.has(status) && ["pending", "planning", "running"].includes(status);
}

function stageOfRun(full: AgentRun): string {
  if (full.status === "completed") return "任务完成";
  if (full.status === "failed") return "任务失败";
  return STATUS_LABEL[full.status] ?? full.status;
}

function progressOfRun(full: AgentRun): number {
  if (full.status === "completed" || full.status === "failed") return 100;
  const total = full.plan?.steps?.length || 0;
  const done = full.tool_call_count || 0;
  if (total) return Math.min(95, Math.round((done / total) * 100));
  // 等待用户补充信息时给一个稳定的中间值，避免用「事件数 ×5」算出随事件数漂移的
  // 数字 —— 那会让「等待回答」看起来像「还在跑」。
  if (full.status === "waiting_clarification") return 30;
  return Math.min(90, 10 + (full.events?.length ?? 0) * 5);
}

function errText(e: unknown, fallback: string): string {
  return e instanceof Error ? e.message : fallback;
}

export interface UseAgentRunOptions {
  sessionId: string | null;
  /** 当前会话最后一次运行的 id；切会话时用它在面板里回填上一次执行。 */
  lastRunId: string | null;
  /** 会话切换计数（由 useAiSession 提供）：只有显式切换 / 新建 / 删除回退才 +1。 */
  switchToken: number;
  datasetIds: number[];
  tools: AgentToolInfo[];
  /** 没有会话时自动建一个，返回会话 id；失败返回 null。 */
  ensureSession: (title: string) => Promise<string | null>;
  appendMessage: (message: ChatMessage) => void;
  onError: (message: string | null) => void;
  onNotice: (message: string | null) => void;
  /** 切会话时成功回填了上一次运行——页面据此自动展开运行面板。 */
  onRunRestored?: () => void;
  /** 运行进入终态（completed / failed）后触发——会话域据此回拉列表，刷新标题/消息数/run_ids。 */
  onRunFinished?: () => void;
}

export function useAgentRun(opts: UseAgentRunOptions) {
  const { sessionId, lastRunId, switchToken, datasetIds, tools, ensureSession, appendMessage, onError, onNotice, onRunRestored, onRunFinished } = opts;

  const [run, setRun] = useState<AgentRun | null>(null);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0);
  const [stage, setStage] = useState("等待任务");
  const [permission, setPermission] = useState<PermissionRequest | null>(null);
  /** 后端下发的待澄清问题（存在即表示运行停在「等你补充信息」）。 */
  const [clarification, setClarification] = useState<ClarificationRequest | null>(null);
  /** 澄清回答提交中。 */
  const [clarifying, setClarifying] = useState(false);
  const [confirming, setConfirming] = useState(false);
  /** 计划审批模式：review = 执行前先给可编辑任务表；auto 跟随服务端配置。 */
  const [planMode, setPlanMode] = useState<"auto" | "review" | "execute">("auto");
  /** 正在提交「按此计划执行」。 */
  const [applyingPlan, setApplyingPlan] = useState(false);
  const [inspectorTab, setInspectorTabState] = useState<InspectorTab>("overview");
  /**
   * 用户是否**手动**切过 Inspector 页签。
   *
   * 历史缺陷：`tool_call` 事件（切到「活动」）与 `refreshRun()`（按有无工具调用切到
   * 「工具链 / 活动」）都会在用户不知情时改写页签。用户切到「Token」看用量，
   * 下一个工具调用就把他弹回「活动」—— 页签永远停不住。
   * 现在：用户点过一次之后，自动切换一律让位，直到新一轮任务 / 切会话才复位。
   */
  const tabPinnedRef = useRef(false);

  const { events, setEvents, push, clear } = useAgentEvents(tools);
  const { usage, live, history, resetHistory } = useAgentUsage(events, run, busy);

  const pollRef = useRef<number | null>(null);
  /** SSE 流的取消句柄：离开页面 / 切会话时主动中断，避免后端 tail 线程挂到超时上限。 */
  const abortRef = useRef<AbortController | null>(null);
  const sendingRef = useRef(false);
  /** 已自动放行过的授权请求（run_id:step_index:tool），避免同一请求被无限自动确认。 */
  const autoAllowedRef = useRef<Set<string>>(new Set());
  /** 会话代次：任何 await 之后比对，不是最新一代就丢弃结果。 */
  const seqRef = useRef(0);

  // ★ 页面传进来的回调每次 render 都是新引用。放进 effect 依赖数组就会让
  // 「会话镜像 effect」每次 render 重跑（= 掐断 SSE + 清空面板），
  // 所以这里一律用 ref 持有最新值，依赖数组里只留真正的变化源。
  const onRunRestoredRef = useRef(onRunRestored);
  onRunRestoredRef.current = onRunRestored;
  const lastRunIdRef = useRef(lastRunId);
  lastRunIdRef.current = lastRunId;
  // send() 的守卫要读最新值，但 clarification 不能进 send 的依赖数组
  // （否则每次收到澄清事件都会重建 send → 触发页面侧的重渲染链）。
  const clarificationRef = useRef<ClarificationRequest | null>(null);
  clarificationRef.current = clarification;
  /** 本轮 SSE 是否因超时被中断（用于把「超时」与「用户主动中断」区分开）。 */
  const timedOutRef = useRef(false);
  /** 本次超时是空闲超时还是硬上限：提示文案要能说清是哪一种。 */
  const idleReasonRef = useRef("");

  /** 用户手动切页签：置上「用户已选择」标记，之后不再被自动切换覆盖。 */
  const setInspectorTab = useCallback((tab: InspectorTab) => {
    tabPinnedRef.current = true;
    setInspectorTabState(tab);
  }, []);

  /** 自动切页签（`tool_call` 事件 / 刷新运行详情）：用户没手动选过时才生效。 */
  const autoInspectorTab = useCallback((tab: InspectorTab) => {
    if (tabPinnedRef.current) return;
    setInspectorTabState(tab);
  }, []);

  /**
   * 由**轮询 / 详情回拉**驱动的进度更新，只前进不回退。
   *
   * 进度有两套口径：事件侧按「每个 tool_call +8」推，轮询侧按
   * `已完成步数 / 计划总步数` 算。两者不一致，直接覆盖会在 4 步计划刚跑完第 1 步时
   * 把事件推上去的 89% 打回 25% —— 用户看到进度条**倒着走**。
   * 真正的回退只有一处（重新规划时显式回退），那走的是事件侧。
   */
  const bumpProgress = useCallback((next: number) => {
    setProgress((prev) => (next >= prev ? next : prev));
  }, []);

  // 运行中 SSE 事件已经带 run_id；流结束后才有 run 对象。二者取其一即可，
  // 不再单独维护一个需要在切会话时清空的 activeRunId。
  const activeRunId = events.length ? events[events.length - 1].run_id : (run?.id ?? null);

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  const abortStream = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
  }, []);

  /**
   * 把运行详情里的澄清载荷同步到界面。
   *
   * 轮询 / 刷新 / 会话恢复都要走同一份逻辑：状态是 `waiting_clarification`
   * 却没有载荷（已被别的请求领走）时，问题面板必须撤掉，否则会留下一个永远
   * 点不动的死面板。
   */
  const syncClarification = useCallback((full: AgentRun) => {
    const pending = full.pending_clarification ?? null;
    if (pending && full.status === "waiting_clarification") {
      setClarification(pending);
      return;
    }
    setClarification((prev) => (prev && full.status === "waiting_clarification" ? prev : null));
  }, []);

  /**
   * 把运行详情里的待授权载荷同步到界面。
   *
   * 计划审批（``__plan__``）不是工具授权：它不该弹出工具授权框，
   * 任务表在运行面板里编辑。这里统一过滤，避免「刷新页面后又冒出一个
   * 工具名是 __plan__ 的授权弹窗」。
   */
  const syncPermission = useCallback((full: AgentRun) => {
    const pending = full.pending_confirmation;
    setPermission(pending && pending.tool !== "__plan__" ? pending : null);
  }, []);

  const startPolling = useCallback(
    (runId: string) => {
      if (pollRef.current) window.clearInterval(pollRef.current);
      const seq = seqRef.current;
      let failures = 0;
      const startedAt = Date.now();
      // 后台标签页暂停轮询：`document.hidden` 为 true 时跳过本次请求，回到前台自动恢复。
      pollRef.current = window.setInterval(async () => {
        // 墙钟兜底：长期处于后台标签页时定时器既不推进也不计失败，必须有个上限。
        if (Date.now() - startedAt > POLL_MAX_MS) {
          stopPolling();
          onError("运行状态同步已超时停止，可刷新页面查看最新结果。");
          return;
        }
        if (document.hidden) return;
        try {
          const full = await getRun(runId);
          // ★ 轮询跨越了 await：这期间可能已经切了会话。把旧会话的结果写回界面
          // 会把「新会话 + 旧运行」混在一起（`activeRunId` 也会跟着指向旧 run）。
          if (seq !== seqRef.current) {
            stopPolling();
            return;
          }
          failures = 0;
          setRun(full);
          setEvents(full.events ?? []);
          bumpProgress(progressOfRun(full));
          setStage(stageOfRun(full));
          syncPermission(full);
          syncClarification(full);
          // 终止判断用**黑名单**表达「仍在进行」，等价于「不在进行态就停」；
          // 写成集合是为了让「等待用户」这一类语义显形 —— 它们同样要停轮询，
          // 但停止的原因不同（答案在用户那里，继续轮询永远等不到）。
          if (!isInFlight(full.status)) stopPolling();
        } catch (e) {
          failures += 1;
          if (failures >= MAX_POLL_FAILURES) {
            stopPolling();
            setStage("状态获取失败");
            onError(`无法获取运行状态（${errText(e, "网络错误")}），请刷新页面后重试。`);
          }
        }
      }, 2000);
    },
    // syncClarification 只依赖 setter，行为稳定；显式列出以免 lint 报缺失依赖。
    [setEvents, onError, stopPolling, syncClarification, syncPermission, bumpProgress],
  );

  /** 拉取单次运行详情并落到面板（SSE onDone 之后使用）。 */
  const refreshRun = useCallback(
    async (runId: string) => {
      const seq = seqRef.current;
      try {
        const full = await getRun(runId);
        if (seq !== seqRef.current) return;
        setRun(full);
        setEvents(full.events ?? []);
        bumpProgress(progressOfRun(full));
        setStage(stageOfRun(full));
        syncPermission(full);
        syncClarification(full);
        // ★ 只做「用户没手动选过」时的自动定位，绝不把用户正在看的页签打回去。
        //   计划待确认时任务表在「概览」，必须定位过去，否则用户看不到可编辑的计划。
        autoInspectorTab(
          full.plan?.awaiting_approval ? "overview" : full.tool_calls.length ? "chain" : "activity",
        );
        // 运行进入终态：通知会话域回拉列表，刷新侧栏标题/消息数/run_ids（切回可恢复最后 run）。
        if (full.status === "completed" || full.status === "failed") onRunFinished?.();
      } catch {
        // ★ 详情没拉到时**必须**也要把页签定位走。
        //   否则面板停在切会话时被重置的「概览」：用户看到的是「任务跑完了，
        //   但状态面板从头到尾没动过」—— 这正是「运行面板锁死在概览」的直接成因。
        autoInspectorTab("activity");
      }
    },
    [setEvents, autoInspectorTab, syncClarification, syncPermission, bumpProgress, onRunFinished],
  );

  /** 把一条事件的增量应用到界面。授权请求在这里触发自动放行判定。 */
  const applyEffects = useCallback(
    (fx: EventEffects, runId: string) => {
      if (fx.stage) setStage(fx.stage);
      if (fx.progress !== undefined) setProgress(fx.progress);
      if (fx.notice) onNotice(fx.notice);
      // ★ 收到 SSE 事件**不得**打断流，也不得把用户手动选中的页签改写掉。
      if (fx.tab) autoInspectorTab(fx.tab);
      if (fx.append) appendMessage(fx.append);
      // 三态：`undefined` 不动、`null` 撤面板、对象则展示问题。
      if (fx.clarification !== undefined) setClarification(fx.clarification);
      if (!fx.permission) return;
      const req = fx.permission;
      // 计划审批不是「高风险工具授权」：它批准的是整份计划，不该弹工具授权框。
      // 任务表在运行面板里编辑，这里只把状态与运行详情同步过来。
      if (req.tool === "__plan__") {
        setStage("计划待确认");
        setProgress(25);
        void refreshRun(runId);
        return;
      }
      const autoKey = `${runId}:${req.step_index}:${req.tool}`;
      // 设置页把该工具设为「自动放行」时直接替用户确认；仍失败则回退为手动弹窗。
      if (shouldAutoConfirm(req.tool, tools) && !autoAllowedRef.current.has(autoKey)) {
        autoAllowedRef.current.add(autoKey);
        void autoAllow(runId, req);
        return;
      }
      setPermission(req);
      setStage("等待确认");
      setProgress(95);
    },
    // autoAllow 在下方定义，此处读取的是最近一次渲染的闭包；它只用 ref 与 setter，行为稳定。
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [tools, appendMessage, onNotice, autoInspectorTab, refreshRun],
  );

  /**
   * 回答待澄清问题。
   *
   * 后端收到后从 Pre-flight / 原步骤继续（同步跑完），所以这里拿到的是**已推进**的
   * 运行对象；若又产生了新的反问，继续展示，不要把它当成「回答失败」。
   */
  const answerClarification = useCallback(
    async (answer: string) => {
      const target = activeRunId;
      const trimmed = (answer ?? "").trim();
      if (!target || !trimmed || clarifying) return;
      const seq = seqRef.current;
      setClarifying(true);
      onError(null);
      // 回答澄清等于**开启新一轮执行**：上一轮用户手动选过的页签不该继续锁住本轮，
      // 否则续跑过程中的工具调用完全不会反映到面板上。
      tabPinnedRef.current = false;
      try {
        appendMessage({ role: "user", content: trimmed });
        const resumed = await replyClarification(target, trimmed);
        if (seq !== seqRef.current) return;
        setClarification(null);
        bumpProgress(progressOfRun(resumed));
        setStage(stageOfRun(resumed));
        // summary() 不带事件列表，回拉一次全量，保证时间线与工具链同步。
        const full = await getRun(target);
        if (seq !== seqRef.current) return;
        setRun(full);
        setEvents(full.events ?? []);
        syncPermission(full);
        syncClarification(full);
        if (full.final_answer) {
          appendMessage({
            role: "assistant",
            content: full.final_answer,
            source: full.answer_source ?? null,
          });
        }
        if (isInFlight(full.status)) startPolling(target);
      } catch (e) {
        if (seq === seqRef.current) onError(errText(e, "提交回答失败"));
      } finally {
        if (seq === seqRef.current) setClarifying(false);
      }
    },
    [activeRunId, clarifying, appendMessage, onError, setEvents, syncClarification, syncPermission, startPolling, bumpProgress],
  );

  /** 设置页已把该工具设为「自动放行」时的免确认路径。失败回退为手动授权弹窗。 */
  const autoAllow = useCallback(
    async (runId: string, req: PermissionRequest) => {
      const seq = seqRef.current;
      try {
        const resumed = await confirmRun(runId);
        if (seq !== seqRef.current) return;
        setRun(resumed);
        setEvents(resumed.events ?? []);
        setPermission(null);
        onNotice(`已按设置自动放行「${toolDisplayName(req.tool, tools)}」。`);
        // ★ 与手动 confirm 同理：completed 事件由 SSE 补发（唯一出口），此处不再追加。
        if (resumed.status === "waiting_confirmation" && resumed.pending_confirmation) {
          syncPermission(resumed);
        }
        startPolling(runId);
      } catch (e) {
        if (seq !== seqRef.current) return;
        setPermission(req);
        onError(errText(e, "自动放行失败，请手动确认"));
      }
    },
    [tools, onNotice, onError, setEvents, syncPermission, startPolling],
  );

  /**
   * 按用户编辑后的任务表执行。
   *
   * 后端只在「计划待确认」状态接受它：此时一行工具都还没跑过，改步骤没有歧义。
   * 提交后由后端从第 0 步恢复，进度与事件继续经同一条 SSE 流 / 轮询同步。
   */
  const applyPlan = useCallback(
    async (steps: PlanEditStep[]) => {
      const target = activeRunId;
      if (!target || applyingPlan || !steps.length) return;
      const seq = seqRef.current;
      setApplyingPlan(true);
      onError(null);
      tabPinnedRef.current = false;
      try {
        const resumed = await updateRunPlan(target, steps, true);
        if (seq !== seqRef.current) return;
        setRun(resumed);
        setEvents(resumed.events ?? []);
        setPermission(null);
        setStage(stageOfRun(resumed));
        startPolling(target);
      } catch (e) {
        if (seq === seqRef.current) onError(errText(e, "按计划执行失败"));
      } finally {
        if (seq === seqRef.current) setApplyingPlan(false);
      }
    },
    [activeRunId, applyingPlan, onError, setEvents, startPolling],
  );

  const send = useCallback(
    async (content: string) => {
      // 运行停在等待补充信息时，后端会拒绝新消息（会话存在活动 Turn → 409）。
      // 与其让用户点一次发送收到一条看不懂的 409，不如在这里直接说清楚。
      if (clarificationRef.current) {
        onError("请先回答上面的补充问题，或点「停止」放弃本次运行后再发新消息。");
        return;
      }
      if (!content.trim() || sendingRef.current) return;
      sendingRef.current = true;
      // 先建会话再动运行状态：ensureSession 会写入 sessionId，
      // 若把 setProgress(5) 放在它之前，切会话 effect 有可能在之后把进度清零。
      setBusy(true);
      onError(null);
      // 新一轮任务：上一轮的「用户手动选过页签」只属于上一轮，这里复位，
      // 让本轮的工具调用能自动定位到「活动 / 工具链」。
      tabPinnedRef.current = false;
      let sid = sessionId;
      if (!sid) {
        sid = await ensureSession(content.slice(0, 30) || "数据分析会话");
        if (!sid) {
          setBusy(false);
          sendingRef.current = false;
          return;
        }
      }
      // 发送即开启一条新 SSE 流：先中断上一条（正常情况下 busy 会挡住并发，这里是防御性兜底）。
      abortStream();
      const controller = new AbortController();
      abortRef.current = controller;
      // 超时复用**同一个** controller：多建一个 controller 会让「一次中断」变成
      // 两次 abort 调用，也让「谁中断的」变得难以区分。
      timedOutRef.current = false;
      idleReasonRef.current = "";
      const fire = (reason: string) => {
        timedOutRef.current = true;
        idleReasonRef.current = reason;
        controller.abort();
      };
      let idleTimer = window.setTimeout(
        () => fire(`Agent ${Math.round(STREAM_IDLE_TIMEOUT_MS / 1000)} 秒内没有任何进展`),
        STREAM_IDLE_TIMEOUT_MS,
      );
      const hardTimer = window.setTimeout(
        () => fire(`已等待 ${Math.round(STREAM_HARD_TIMEOUT_MS / 1000)} 秒`),
        STREAM_HARD_TIMEOUT_MS,
      );
      appendMessage({ role: "user", content });
      setProgress(5);
      setStage("理解任务");
      clear();
      onNotice(null);
      setPermission(null);
      let runId: string | null = null;
      try {
        await sendMessage(sid, {
          content,
          stream: true,
          datasetIds,
          planMode,
          signal: controller.signal,
          onEvent: (ev) => {
            runId = ev.run_id;
            applyEffects(push(ev), ev.run_id);
            // 计划待确认：事件里的 run 还没有工具调用，面板需要拿到完整计划才能
            // 渲染可编辑任务表。这里回拉一次详情（只 GET，不触发任何执行）。
            const payload = ev.payload as { awaiting_approval?: unknown; stage?: unknown } | undefined;
            if (
              ev.type === "planning" &&
              (payload?.awaiting_approval === true || payload?.stage === "plan_awaiting_approval")
            ) {
              void refreshRun(ev.run_id);
            }
            // ★ 有事件就说明后端还活着：空闲计时器必须重置。
            //   否则一条跑了 200 秒、全程在推事件的长任务会被 120 秒墙钟掐断。
            window.clearTimeout(idleTimer);
            idleTimer = window.setTimeout(
              () => fire(`Agent ${Math.round(STREAM_IDLE_TIMEOUT_MS / 1000)} 秒内没有任何进展`),
              STREAM_IDLE_TIMEOUT_MS,
            );
          },
          onDone: () => {
            setBusy(false);
            sendingRef.current = false;
            if (runId) {
              void refreshRun(runId);
              startPolling(runId);
              return;
            }
            // ★ 一条事件都没收到就结束了（后端在建立运行对象之前就失败、
            //   或 SSE 只推了 bootstrap failed）。此时既没有 run 也没有轮询，
            //   界面会停在「理解任务 / 5%」不动 —— 表现为「任务永远没结束」。
            //   这里是唯一的收尾点，必须显式给出终态。
            setStage("任务未产生运行记录");
            setProgress(100);
            autoInspectorTab("activity");
          },
        });
      } catch (e) {
        // ★ 判定顺序：先超时、再外部中断、最后才是真失败。
        //   超时也是通过 abort 实现的，但它**必须**告诉用户——否则一次 900s 的
        //   后端挂起会表现成「点了发送，什么都没发生」。
        const timedOut = timedOutRef.current;
        timedOutRef.current = false;
        const aborted = controller.signal.aborted || (e instanceof DOMException && e.name === "AbortError");
        if (timedOut) {
          const why = idleReasonRef.current || "超时";
          onError(`${why}，已停止等待。任务可能仍在后台运行，可稍后查看该会话的运行记录。`);
        } else if (!aborted) {
          onError(errText(e, "发送失败"));
        }
        setBusy(false);
        sendingRef.current = false;
        if (runId) {
          startPolling(runId);
        } else {
          // 连 run_id 都没收到就断了：没有轮询兜底，必须自己收尾，
          // 否则界面停在「理解任务 / 5%」，看起来像任务永远没结束。
          setStage("任务未产生运行记录");
          setProgress(100);
          autoInspectorTab("activity");
        }
      } finally {
        window.clearTimeout(idleTimer);
        window.clearTimeout(hardTimer);
      }
    },
    [
      sessionId,
      datasetIds,
      planMode,
      ensureSession,
      appendMessage,
      onError,
      onNotice,
      abortStream,
      clear,
      push,
      applyEffects,
      refreshRun,
      startPolling,
      autoInspectorTab,
    ],
  );

  /**
   * 确认授权。
   *
   * 历史缺陷：这里原来是 `if (!run || busy) return;` —— SSE 流还没结束时 run 仍为 null、
   * busy 为 true，于是点击「允许」必然静默 return：不发请求、不报错、弹窗也不关，
   * 而「拒绝」用的是事件里已经赋值的 activeRunId，所以看起来只有拒绝能点。
   * 现在与 deny / stop 统一取 `activeRunId`，并且不再用发送锁阻塞授权请求。
   */
  const allow = useCallback(async () => {
    const target = activeRunId;
    if (!target || confirming) return;
    const seq = seqRef.current;
    setConfirming(true);
    onError(null);
    try {
      const resumed = await confirmRun(target);
      if (seq !== seqRef.current) return; // 授权期间已切会话，丢弃结果
      setRun(resumed);
      setEvents(resumed.events ?? []);
      setPermission(null);
      onNotice(null);
      setStage(stageOfRun(resumed));
      // ★ 助手回答不再从这里追加：confirm 时 SSE 保持打开，resume 后的 completed 事件
      //   会经同一条流补发（唯一追加出口），这里再 append 一次就会重复上屏。
      if (resumed.status === "waiting_confirmation" && resumed.pending_confirmation) {
        syncPermission(resumed);
      }
      startPolling(target);
    } catch (e) {
      // 失败时保留弹窗，让用户可以重试或直接拒绝，而不是把授权请求丢掉。
      if (seq === seqRef.current) onError(errText(e, "确认失败"));
    } finally {
      setConfirming(false);
    }
  }, [activeRunId, confirming, onError, onNotice, setEvents, syncPermission, startPolling]);

  const deny = useCallback(() => {
    // 拒绝必须通知后端终止 run，否则 run 卡在 WAITING_CONFIRMATION，会话被 409 锁死。
    setPermission(null);
    setClarification(null);
    appendMessage({ role: "assistant", content: "已拒绝该高风险操作的授权，对应步骤不会执行。" });
    const target = activeRunId;
    if (!target) return;
    const seq = seqRef.current;
    void denyRun(target)
      .then((denied) => {
        if (seq !== seqRef.current) return;
        setRun(denied);
        setEvents(denied.events ?? []);
      })
      .catch(() => {
        /* 后端不可达时保留本地提示，轮询会兜底同步 */
      });
  }, [activeRunId, appendMessage, setEvents]);

  /**
   * 请求取消当前运行。
   *
   * 两种结果，界面要分别处理：
   * - **运行中**：后端只在步骤边界检查标记，长步骤（训练 / 报告 / 大模型响应）不会
   *   立刻停，这里只能提示「将在当前步骤结束后停止」，并靠轮询反映真实进度。
   * - **挂起中（等确认 / 等补充信息）**：后端会当场把运行收成终态。此时再显示
   *   「将在当前步骤结束后停止」是错的，而且等待期间 SSE 还开着 —— 最终话术由
   *   SSE 的 completed 事件补发（唯一出口）；只有在没有活动流时（例如切回一个
   *   历史挂起运行后点停止）才需要自己补一条消息。
   */
  const stop = useCallback(async () => {
    const target = activeRunId;
    if (!target) return;
    setStage("正在取消…");
    onError(null);
    // 取消同时撤回待澄清面板：等待态已终止，再显示问题会误导用户。
    setClarification(null);
    try {
      const cancelled = await cancelRun(target);
      if (isInFlight(cancelled.status)) {
        setStage("已请求取消，将在当前步骤结束后停止");
        startPolling(target);
        return;
      }
      setRun(cancelled);
      setEvents(cancelled.events ?? []);
      setPermission(null);
      setClarification(null);
      setStage(stageOfRun(cancelled));
      setProgress(100);
      setBusy(false);
      sendingRef.current = false;
      if (!busy && cancelled.final_answer) {
        appendMessage({ role: "assistant", content: cancelled.final_answer });
      }
    } catch (e) {
      onError(errText(e, "取消失败"));
      setStage("取消失败");
    }
  }, [activeRunId, busy, onError, startPolling, appendMessage, setEvents]);

  /**
   * 会话镜像：切会话 / 新建 / 删除后回退时，中断上一条流与轮询、清空本轮状态，
   * 再按会话最后一次运行回填面板。
   *
   * ★★ 依赖数组里**只有 `switchToken`**，这是本轮 P0 修复的关键。
   *
   * 历史缺陷（两个独立成因，表现都是「AI 不回应 / 运行消失 / SSE 中断 / 页签锁死」）：
   * 1. `onRunRestored` 是页面传进来的**内联箭头函数**，每次 render 都是新引用。
   *    它在依赖数组里 ⇒ effect 每次 render 重跑 ⇒ 每次都 `abortStream()`。
   *    SSE 刚建立就在下一次 rerender（收到第一条事件就会触发）被自己掐断。
   * 2. `lastRunId` 也在依赖数组里：它派生自 `activeSession.run_ids[-1]`，
   *    会话列表刷新 / 新 run 写入都会让它变化 ⇒ 同样触发一整轮清理。
   *
   * 现在：
   * - 回调与 `lastRunId` 都走 ref，effect 只在**会话真正切换**时执行；
   * - 「会话切换」与「恢复完成后通知页面」拆开：通知只是恢复成功分支里的一次调用；
   * - `switchToken` 的语义保持不变（只有显式切换 / 新建 / 删除回退才 +1），
   *   `send()` 内部自动建会话依旧不算切换，不会打断刚收到的事件。
   */
  useEffect(() => {
    let cancelled = false;
    seqRef.current += 1;
    stopPolling();
    abortStream();
    autoAllowedRef.current.clear();
    clear();
    setRun(null);
    setPermission(null);
    setClarification(null);
    setProgress(0);
    setStage("等待任务");
    tabPinnedRef.current = false;
    setInspectorTabState("overview");
    resetHistory();
    const runId = lastRunIdRef.current;
    if (!runId) {
      return () => {
        cancelled = true;
        stopPolling();
        abortStream();
      };
    }
    void (async () => {
      try {
        const full = await getRun(runId);
        if (cancelled) return;
        setRun(full);
        setEvents(full.events ?? []);
        bumpProgress(progressOfRun(full));
        setStage(stageOfRun(full));
        syncPermission(full);
        syncClarification(full);
        // 恢复的是**上一次运行**，页签直接按内容定位（不用 autoInspectorTab）：
        // 这里不存在「用户正在看某个页签」的前提，刚切完会话一切都是新的。
        setInspectorTabState(
          full.plan?.awaiting_approval ? "overview" : full.tool_calls.length ? "chain" : "activity",
        );
        // 恢复成功才通知页面（展开面板）。这是「通知」，不是「切换」——
        // 它不参与任何清理逻辑，也不会反过来让 effect 再跑一次。
        onRunRestoredRef.current?.();
      } catch {
        if (!cancelled) {
          clear();
          setRun(null);
        }
      }
    })();
    return () => {
      cancelled = true;
      stopPolling();
      abortStream();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- 见上方说明：依赖只允许 switchToken
  }, [switchToken]);

  // 卸载时收尾：中断 SSE，避免后端 tail 线程挂到超时上限。
  useEffect(
    () => () => {
      stopPolling();
      abortStream();
    },
    [stopPolling, abortStream],
  );

  return {
    run,
    events,
    busy,
    progress,
    stage,
    permission,
    confirming,
    /** 后端等待用户补充信息的问题（非空时应渲染成可回答的面板）。 */
    clarification,
    clarifying,
    inspectorTab,
    setInspectorTab,
    activeRunId,
    usage,
    live,
    history,
    send,
    allow,
    deny,
    stop,
    answerClarification,
    /** 计划审批模式（页面上的「先看计划」开关）。 */
    planMode,
    setPlanMode,
    /** 正在提交编辑后的计划。 */
    applyingPlan,
    /** 按编辑后的任务表执行。 */
    applyPlan,
  };
}
