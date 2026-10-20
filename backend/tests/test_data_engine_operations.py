"""数据处理模块 P0 回归测试。

覆盖五类历史 Bug：

1. ``handle_missing`` 常量填充在前端字符串 value + 数值/布尔/时间列上触发 Polars 类型错误。
2. ``aggregate`` 的 ``count`` 在前端默认 ``column=""`` 时被误判为「显式列」并报
   "aggregation columns not found: ''"。
3. ``service._validate_operation_params`` 对 ``string`` 操作缺 column/op、
   ``cast`` 操作缺/空 types 没有前置拦截，错误信息误导用户。
4. ``apply_string_op`` 缺 column 时报 "string column not found: ''"（由 #3 修复后改为
   "string operation requires 'column'"）。
5. ``cast_columns`` 在 types=None 时 AttributeError、types={} 时静默无操作
   （由 #3 修复后统一抛 TransformError）。

前端 ``FilterForm`` / ``AggregateForm`` 的对应改动属于 UI 层，不在本文件覆盖范围；
后端先保证契约正确，前端再依赖后端错误信息做引导。
"""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from app.data_engine.exceptions import TransformError
from app.data_engine.operations import (
    aggregate,
    handle_missing,
)
from app.data_engine.service import DataEngineService


# =========================================================
# Bug #1: handle_missing constant 分支按列 dtype 转换 value
# =========================================================

def test_handle_missing_constant_fill_int_column_accepts_string_value():
    """前端 CleanForm 永远传字符串；Int64 列上的 fill_null("0") 旧实现会抛 Polars 类型错误。"""
    df = pl.DataFrame({"x": pl.Series([1, 2, None], dtype=pl.Int64)})
    out = handle_missing(df, strategy="constant", columns=["x"], value="0")
    assert out["x"].to_list() == [1, 2, 0]


def test_handle_missing_constant_fill_float_column_accepts_string_value():
    """Float64 列同上。"""
    df = pl.DataFrame({"x": pl.Series([1.5, None], dtype=pl.Float64)})
    out = handle_missing(df, strategy="constant", columns=["x"], value="0")
    assert out["x"].to_list() == [1.5, 0.0]


def test_handle_missing_constant_fill_boolean_column_accepts_string_value():
    """Boolean 列上 fill_null("true") 旧实现会抛类型错误。"""
    df = pl.DataFrame({"flag": pl.Series([True, None], dtype=pl.Boolean)})
    out = handle_missing(df, strategy="constant", columns=["flag"], value="true")
    assert out["flag"].to_list() == [True, True]


def test_handle_missing_constant_fill_date_column_accepts_string_value():
    """Date 列上 fill_null("2024-01-01") 旧实现会抛类型错误。"""
    df = pl.DataFrame(
        {"d": pl.Series([date(2024, 1, 1), None], dtype=pl.Date)},
    )
    out = handle_missing(
        df,
        strategy="constant",
        columns=["d"],
        value="2024-01-01",
    )
    assert out["d"].to_list() == [date(2024, 1, 1), date(2024, 1, 1)]


def test_handle_missing_constant_fill_int_column_rejects_decimal_string():
    """整数列不接受小数字符串，应抛 TransformError 而非 Polars 内部异常。"""
    df = pl.DataFrame({"x": pl.Series([1, None], dtype=pl.Int64)})
    with pytest.raises(TransformError) as exc:
        handle_missing(df, strategy="constant", columns=["x"], value="1.5")
    assert "常量填充值" in exc.value.message


def test_handle_missing_constant_fill_boolean_column_rejects_garbage_string():
    """布尔列收到无法解析的字符串时应抛 TransformError。"""
    df = pl.DataFrame({"flag": pl.Series([True, None], dtype=pl.Boolean)})
    with pytest.raises(TransformError):
        handle_missing(df, strategy="constant", columns=["flag"], value="maybe")


# =========================================================
# Bug #3: aggregate count 在 column="" 时按行计数
# =========================================================

def test_aggregate_count_with_empty_string_column_uses_pl_len():
    """前端 AggregateForm 默认 column=""，count 应按行计数（pl.len()），而非报「列未找到」。"""
    df = pl.DataFrame(
        {
            "g": ["a", "a", "b"],
            "v": [1, 2, 3],
        }
    )
    out = aggregate(
        df,
        group_by=["g"],
        aggregations=[{"column": "", "func": "count", "alias": "n"}],
    )
    rows = {row["g"]: row["n"] for row in out.to_dicts()}
    assert rows == {"a": 2, "b": 1}


def test_aggregate_count_with_none_column_uses_pl_len():
    """column is None 与 column="" 等价（兼容两种前端入参形态）。"""
    df = pl.DataFrame({"g": ["a", "a", "b"]})
    out = aggregate(
        df,
        group_by=["g"],
        aggregations=[{"column": None, "func": "count"}],
    )
    rows = {row["g"]: row["count"] for row in out.to_dicts()}
    assert rows == {"a": 2, "b": 1}


def test_aggregate_non_count_func_rejects_empty_column():
    """sum/mean 等非计数聚合必须选择字段；column="" 应抛 TransformError。"""
    df = pl.DataFrame({"g": ["a", "a"], "v": [1, 2]})
    with pytest.raises(TransformError) as exc:
        aggregate(
            df,
            group_by=["g"],
            aggregations=[{"column": "", "func": "sum"}],
        )
    assert "requires 'column'" in exc.value.message


# =========================================================
# Bug #4: service._validate_operation_params 对 string/cast 前置拦截
# =========================================================

@pytest.fixture()
def service() -> DataEngineService:
    return DataEngineService()


def test_service_validate_string_op_rejects_empty_column(service: DataEngineService):
    """string 操作缺 column 时应报可读错误，而非透传到 _require_string_column 报 "column not found: ''"。"""
    df = pl.DataFrame({"name": pl.Series(["a"], dtype=pl.Utf8)})
    with pytest.raises(TransformError) as exc:
        service.apply_operation(
            df,
            "string",
            {"column": "", "op": "trim", "params": {}},
        )
    assert "string operation requires 'column'" in exc.value.message


def test_service_validate_string_op_rejects_missing_op(service: DataEngineService):
    """string 操作缺 op 时应前置拦截。"""
    df = pl.DataFrame({"name": pl.Series(["a"], dtype=pl.Utf8)})
    with pytest.raises(TransformError) as exc:
        service.apply_operation(
            df,
            "string",
            {"column": "name", "op": "", "params": {}},
        )
    assert "string operation requires 'op'" in exc.value.message


def test_service_validate_cast_op_rejects_none_types(service: DataEngineService):
    """cast 操作缺 types 时应报可读错误，而非在 cast_columns 内 AttributeError。"""
    df = pl.DataFrame({"x": [1, 2]})
    with pytest.raises(TransformError) as exc:
        service.apply_operation(df, "cast", {"types": None})
    assert "non-empty 'types'" in exc.value.message


def test_service_validate_cast_op_rejects_empty_types_dict(service: DataEngineService):
    """cast 操作空字典 types 应前置拦截，而非静默无操作。"""
    df = pl.DataFrame({"x": [1, 2]})
    with pytest.raises(TransformError) as exc:
        service.apply_operation(df, "cast", {"types": {}})
    assert "non-empty 'types'" in exc.value.message


# =========================================================
# 正向回归：修复不应破坏既有 happy path
# =========================================================

def test_handle_missing_constant_fill_string_column_still_works():
    """字符串列的常量填充应保持原有行为（value 直接当作字符串使用）。"""
    df = pl.DataFrame({"name": pl.Series(["a", None], dtype=pl.Utf8)})
    out = handle_missing(df, strategy="constant", columns=["name"], value="unknown")
    assert out["name"].to_list() == ["a", "unknown"]


def test_aggregate_count_with_explicit_column_counts_non_null():
    """显式指定列的 count 仍按列非空计数（与 column="" 按行计数语义不同）。"""
    df = pl.DataFrame(
        {
            "g": ["a", "a", "a"],
            "v": [1, None, 3],
        }
    )
    out = aggregate(
        df,
        group_by=["g"],
        aggregations=[{"column": "v", "func": "count", "alias": "non_null"}],
    )
    rows = {row["g"]: row["non_null"] for row in out.to_dicts()}
    # a 组 3 行中 v 有 2 个非空
    assert rows == {"a": 2}


def test_service_validate_string_op_passes_with_valid_params(service: DataEngineService):
    """合法 string 参数应正常执行，不再被前置校验拦截。"""
    df = pl.DataFrame({"name": pl.Series(["  a  "], dtype=pl.Utf8)})
    out = service.apply_operation(
        df,
        "string",
        {"column": "name", "op": "trim", "params": {}},
    )
    assert out["name"].to_list() == ["a"]


def test_service_validate_cast_op_passes_with_valid_types(service: DataEngineService):
    """合法 cast 参数应正常执行。"""
    df = pl.DataFrame({"x": pl.Series(["1", "2"], dtype=pl.Utf8)})
    out = service.apply_operation(df, "cast", {"types": {"x": "int"}})
    assert out["x"].dtype == pl.Int64
    assert out["x"].to_list() == [1, 2]
