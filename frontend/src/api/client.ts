/** 统一 HTTP Client。
 *
 * - 开发环境默认走 Vite 同源代理 /api/v1，避免本地 API 地址配置导致请求悬挂。
 * - 生产环境可通过 VITE_API_BASE_URL 配置主机地址或完整 API 前缀。
 * - 统一超时 / 统一错误提取（ApiResponse 包装）
 * - 请求/响应拦截：附带 request_id 透传（后端返回头）
 */
import axios from "axios";
import type { ApiResponse } from "../types/common";

function normalizeBaseURL(raw: unknown): string {
  const value = String(raw ?? "").trim().replace(/\/+$/, "");

  if (!value) {
    return "/api/v1";
  }

  // 允许直接填写完整 API 前缀，例如 http://localhost:8000/api/v1。
  if (/\/api\/v1$/i.test(value)) {
    return value;
  }

  return `${value}/api/v1`;
}

// 本地开发时优先使用 Vite proxy。
// 这样即使本机 .env.local 中残留了旧的 API 地址，也不会导致页面一直 Pending。
const baseURL = import.meta.env.DEV
  ? "/api/v1"
  : normalizeBaseURL(import.meta.env.VITE_API_BASE_URL);

export const client = axios.create({
  baseURL,
  // 普通同步请求的兜底超时。真正的长耗时操作（Agent 对话、ML 训练）走流式接口
  // （fetch + ReadableStream，不受此超时限制）；这里只覆盖同步短请求，放宽到 60s，
  // 避免 MB 级数据集的推理 / 对比等被 15s 误杀。
  timeout: 60_000,
});

/** 长耗时操作的超时：入库 / 数据库抽取 / 大文件上传。
 *
 * 这类请求的服务端工作量由**文件体积**决定，不是「卡住」：
 * 实测一个 385 MB / 1000 万行的 ARFF 入库要数秒，而不可流式的 XLSX
 * 或更大的文件可能是分钟级。用 60s 兜底会把「正在正常处理」误报成失败，
 * 用户看到 timeout 后往往立刻重试 —— 于是产生重复数据集。
 * 因此这几个端点单独放到 30 分钟。
 */
export const LONG_OPERATION_TIMEOUT_MS = 30 * 60_000;

client.interceptors.response.use(
  (resp) => {
    const body = resp.data as ApiResponse<unknown>;
    if (body && typeof body === "object" && "success" in body) {
      if (!body.success) {
        const err = new Error(body.error?.message ?? "请求失败") as Error & {
          code?: string;
          details?: unknown;
        };
        err.code = body.error?.code;
        err.details = body.error?.details;
        return Promise.reject(err);
      }
      resp.data = body.data;
    }
    return resp;
  },
  (error) => {
    const status = error.response?.status;
    // 超时要单独说话：否则用户只看到一句英文 "timeout of 60000ms exceeded"，
    // 会以为是上传失败并立刻重试 —— 而服务端其实可能已经成功、
    // 重试只会再建一份重复数据。
    const isTimeout =
      error.code === "ECONNABORTED" ||
      (typeof error.message === "string" && error.message.includes("timeout"));
    // 统一识别三种错误体（详见 normalizeErrorBody 注释），保证后端写明的
    // 中文 message / code / details 不再被丢弃。
    const normalized = normalizeErrorBody(error.response?.data);
    const message =
      normalized.message ??
      (isTimeout
        ? "请求超时：服务端可能仍在处理（大文件入库较慢）。请稍后刷新列表确认结果，" +
          "不要立即重试，以免生成重复数据集。"
        : undefined) ??
      (status ? `请求失败（HTTP ${status}）` : undefined) ??
      (axios.isCancel(error) ? "请求已取消" : undefined) ??
      error.message ??
      "网络错误";
    // 把后端结构化错误的 code / details / status 一并挂到 Error 上：
    // 之前只留 message，导致业务原因（缺哪些列、为什么不可用）在 UI 层全丢了
    // —— 用户只看到「请求失败（HTTP 422）」。
    const wrapped = new Error(String(message)) as Error & {
      code?: string;
      details?: unknown;
      status?: number;
    };
    wrapped.code = normalized.code;
    wrapped.details = normalized.details;
    wrapped.status = status;
    return Promise.reject(wrapped);
  },
);

export async function unwrap<T>(promise: Promise<{ data: T }>): Promise<T> {
  const resp = await promise;
  return resp.data;
}

/** 归一化后的错误信息（字段缺失时为 undefined）。 */
export interface NormalizedError {
  message?: string;
  code?: string;
  details?: unknown;
}

/**
 * 把后端错误响应体归一化为 {message, code, details}。
 *
 * 后端实际存在三种形态，必须全部识别，否则业务原因会在 UI 层丢失：
 * 1. ApiResponse 信封（成功接口的失败返回）：`{success:false, error:{code,message,details}}`；
 * 2. 业务异常（core/middleware.py 输出）：**顶层** `{code,message,details,request_id}`；
 * 3. FastAPI 原生请求校验失败：`{detail: string | Array<{loc,msg,type}>}`。
 *
 * 优先级：信封 error → 顶层 message（顶层 message 与 detail 同时存在时 message 优先）。
 */
export function normalizeErrorBody(body: unknown): NormalizedError {
  if (!body || typeof body !== "object") return {};
  const data = body as Record<string, unknown>;
  const envelopeError = data.error;
  if (envelopeError && typeof envelopeError === "object") {
    const e = envelopeError as Record<string, unknown>;
    return {
      message: typeof e.message === "string" ? e.message : undefined,
      code: typeof e.code === "string" ? e.code : undefined,
      details: e.details,
    };
  }
  return {
    message: typeof data.message === "string" ? data.message : detailToMessage(data.detail),
    code: typeof data.code === "string" ? data.code : undefined,
    details: data.details,
  };
}

/** FastAPI detail 转文案：数组时把各项 msg 用 "; " 拼起来（杜绝 [object Object]）。 */
function detailToMessage(detail: unknown): string | undefined {
  if (typeof detail === "string") return detail;
  if (!Array.isArray(detail)) return undefined;
  const parts = detail
    .map((item) => {
      if (typeof item === "string") return item;
      if (item && typeof item === "object") {
        const msg = (item as Record<string, unknown>).msg;
        return typeof msg === "string" ? msg : "";
      }
      return "";
    })
    .filter(Boolean);
  return parts.length > 0 ? parts.join("; ") : undefined;
}
