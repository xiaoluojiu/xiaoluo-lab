/**
 * R1 错误契约对齐回归：client 必须识别后端全部三种错误体形态，
 * 把真实 message/code/details 透传出来，禁止退化成「请求失败（HTTP x）」
 * 或把 422 detail 数组显示成 [object Object]。
 */
import assert from "node:assert/strict";
import { test } from "node:test";

import { normalizeErrorBody } from "../src/api/client.ts";

test("信封式错误：读 error 内 message/code/details", () => {
  const r = normalizeErrorBody({
    success: false,
    data: null,
    error: { code: "VALIDATION_ERROR", message: "信封内中文原因", details: { a: 1 } },
    request_id: "r1",
  });
  assert.equal(r.message, "信封内中文原因");
  assert.equal(r.code, "VALIDATION_ERROR");
  assert.deepEqual(r.details, { a: 1 });
});

test("顶层业务异常（middleware 形态）：读顶层 message/code/details", () => {
  const r = normalizeErrorBody({
    code: "MERGE_KEY_INVALID",
    message: "连接键基数不匹配：左表存在右表没有的值",
    details: { left_only: ["x"] },
    request_id: "r2",
  });
  assert.equal(r.message, "连接键基数不匹配：左表存在右表没有的值");
  assert.equal(r.code, "MERGE_KEY_INVALID");
  assert.deepEqual(r.details, { left_only: ["x"] });
});

test("FastAPI 422 detail 数组：拼接各项 msg，不出现 [object Object]", () => {
  const r = normalizeErrorBody({
    detail: [
      { loc: ["body", "dataset_id"], msg: "字段必填", type: "missing" },
      { loc: ["body", "test_size"], msg: "取值必须大于 0", type: "value_error" },
    ],
  });
  assert.equal(r.message, "字段必填; 取值必须大于 0");
  assert.ok(!r.message.includes("[object Object]"));
});

test("字符串 detail 原样使用", () => {
  assert.equal(normalizeErrorBody({ detail: "Not Found" }).message, "Not Found");
});

test("顶层 message 与 detail 同时存在时 message 优先", () => {
  const r = normalizeErrorBody({ message: "业务原因", detail: [{ msg: "校验原因" }] });
  assert.equal(r.message, "业务原因");
});

test("信封 error 优先级高于顶层同名字段", () => {
  const r = normalizeErrorBody({
    message: "顶层原因",
    error: { code: "E", message: "信封原因" },
  });
  assert.equal(r.message, "信封原因");
});

test("畸形/空输入不抛异常且 message 为 undefined", () => {
  for (const b of [null, undefined, {}, "", 0, { detail: [] }, { detail: [{ msg: "" }] }]) {
    const r = normalizeErrorBody(b);
    assert.equal(r.message, undefined, `输入 ${JSON.stringify(b)}`);
    assert.equal(r.code, undefined);
  }
});
