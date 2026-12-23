import { test } from "node:test";
import assert from "node:assert/strict";
import { normalizeBaseUrl } from "../src/lib/browserLlm.ts";

test("去掉 Anthropic 兼容入口后缀", () => {
  assert.equal(normalizeBaseUrl("https://api.deepseek.com/anthropic"), "https://api.deepseek.com");
  assert.equal(normalizeBaseUrl("https://api.deepseek.com/anthropic/v1/"), "https://api.deepseek.com");
});

test("粘贴整条端点或多余斜杠时回落为根地址", () => {
  assert.equal(normalizeBaseUrl("https://api.deepseek.com/v1/chat/completions"), "https://api.deepseek.com/v1");
  assert.equal(normalizeBaseUrl("https://api.deepseek.com/"), "https://api.deepseek.com");
});

test("补全协议与 OpenAI 的 /v1", () => {
  assert.equal(normalizeBaseUrl("api.deepseek.com"), "https://api.deepseek.com");
  assert.equal(normalizeBaseUrl("localhost:8000"), "http://localhost:8000");
  assert.equal(normalizeBaseUrl("api.openai.com"), "https://api.openai.com/v1");
});

test("空值保持为空", () => {
  assert.equal(normalizeBaseUrl("   "), "");
});
