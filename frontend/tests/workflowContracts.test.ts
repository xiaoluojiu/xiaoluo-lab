/**
 * R3 契约对齐回归：节点参数规格与后端真实实现一一对应，
 * 表单产出的结构必须能被后端接受（transform 结构化、pivot 单选、
 * string 嵌套 params），preflight 能识别空串与占位行。
 */
import assert from "node:assert/strict";
import test from "node:test";
import type { WorkflowNode } from "../src/types/workflow.ts";
import { runPreflight, flattenConfig } from "../src/features/workflow/configView.ts";
import { specOf } from "../src/features/workflow/nodeSpecs.ts";
import { isValidExpression } from "../src/features/processing/OperationPanel.tsx";

function node(id: string, type: string, config: Record<string, unknown> = {}): WorkflowNode {
  return { id, type, config };
}
function paramSpec(type: string, key: string) {
  const p = specOf(type)!.params.find((item) => item.key === key);
  assert.ok(p, `${type}.${key}`);
  return p;
}

/* ---- data.transform：expression 必须是结构化 JSON ---- */

test("data.transform expression 为 json 结构化控件，不再接受自由文本", () => {
  const expression = paramSpec("data.transform", "expression");
  assert.equal(expression.kind, "json");
});

test("结构化 math 表达式通过校验：左列右值", () => {
  assert.equal(
    isValidExpression({
      type: "math", op: "mul",
      left: { type: "column", column: "DepDelay" },
      right: { type: "value", value: 2 },
    }),
    true,
  );
});

test("表达式校验拒绝旧形态与缺列", () => {
  assert.equal(isValidExpression({ type: "binary", left: "a", operator: "*", right: 1 }), false);
  assert.equal(
    isValidExpression({
      type: "math", op: "mul",
      left: { type: "column", column: "  " },
      right: { type: "value", value: 2 },
    }),
    false,
  );
  assert.equal(isValidExpression("DepDelay * 2"), false);
  assert.equal(isValidExpression({ type: "value", value: 0 }), true);
});

/* ---- data.pivot：columns/values 单选；aggregation 8 值默认 first ---- */

test("data.pivot 的 columns/values 为单选，aggregation 与后端 8 值对齐且默认 first", () => {
  assert.equal(paramSpec("data.pivot", "columns").multi, false);
  assert.equal(paramSpec("data.pivot", "values").multi, false);
  const aggregation = paramSpec("data.pivot", "aggregation");
  assert.deepEqual(
    aggregation.options!.map((o) => o.value),
    ["first", "sum", "mean", "min", "max", "count", "median", "last"],
  );
  assert.equal(aggregation.default, "first");
});

/* ---- data.string：params 是真实嵌套字段，flatten 不得展开 ---- */

test("data.string 嵌套 params 在 flatten 后保持嵌套", () => {
  const flat = flattenConfig(
    { column: "Name", op: "replace", params: { old: "a", new: "b" } },
    true,
  );
  assert.deepEqual(flat.params, { old: "a", new: "b" });
  assert.equal(flat.old, undefined);
});

/* ---- preflight：空串与占位行被闸住 ---- */

test("preflight：纯空白目标列、占位条件行被视为缺失", () => {
  assert.ok(
    runPreflight("我的流程", [
      node("load", "data.load", { dataset_id: 1 }),
      node("filter", "data.filter", { conditions: [{ column: "  ", op: "eq", value: "x" }] }),
    ]),
  );
  assert.ok(
    runPreflight("我的流程", [
      node("load", "data.load", { dataset_id: 1 }),
      node("train", "ml.train", { model: "rf", target_column: "  " }),
    ]),
  );
});

test("preflight：count 聚合允许列留空，其余不行", () => {
  assert.equal(
    runPreflight("我的流程", [
      node("load", "data.load", { dataset_id: 1 }),
      node("agg", "data.aggregate", {
        group_by: ["job"],
        aggregations: [{ column: "", func: "count" }],
      }),
    ]),
    null,
  );
  assert.ok(
    runPreflight("我的流程", [
      node("load", "data.load", { dataset_id: 1 }),
      node("agg", "data.aggregate", {
        group_by: ["job"],
        aggregations: [{ column: "", func: "sum" }],
      }),
    ]),
  );
});
