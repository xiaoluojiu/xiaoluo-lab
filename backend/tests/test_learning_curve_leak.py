"""R4：学习曲线小规模点的预处理只拟合该子集，不偷看全量训练集统计量。"""

from __future__ import annotations

import polars as pl
from sklearn.linear_model import LogisticRegression

from app.ml_engine.evaluation import learning_curve_scores


# 固定留出测试集（两份训练数据共用）
X_TEST = pl.DataFrame({"x": [5.0, 15.0]})
Y_TEST = pl.Series("y", [0, 1])

# 标准化预处理
PP_CONFIG = {
    "missing": None,
    "encoding": None,
    "scaling": {"method": "standard", "columns": ["x"]},
}


def _curve(tail_x: list[float]):
    # 前两行固定为 [0,10]；其余行由 tail_x 决定
    values = [0.0, 10.0, *tail_x]
    X_train = pl.DataFrame({"x": values})
    y_train = pl.Series("y", [0, 1, *([1] * len(tail_x))])
    result = learning_curve_scores(
        X_train, y_train, X_TEST, Y_TEST,
        LogisticRegression(), task="classification",
        pipeline_config=PP_CONFIG,
        fractions=(0.1, 0.25, 0.5, 0.75, 1.0),
    )
    return result["points"][0]  # 10% → n=2，只含前两行


def test_small_point_ignores_rows_outside_subset():
    """若预处理在折内拟合，最小点只看前两行；尾部极端值不影响该点分数。

    反例（旧实现，全量 fit scaler）：尾部 100.0 会改变 scaler 的 mean/std，
    最小点的测试分数随之变化 —— 即发生了数据泄漏。
    """
    point_normal = _curve([10.0] * 8)
    point_extreme = _curve([100.0] * 8)
    assert point_normal["rows"] == 2
    assert point_extreme["rows"] == 2
    assert point_normal["test_score"] == point_extreme["test_score"]


def test_note_declares_fold_internal_preprocessing():
    x_values = [0.0, 10.0, *([10.0] * 8)]
    result = learning_curve_scores(
        pl.DataFrame({"x": x_values}),
        pl.Series("y", [0, 1, *([1] * 8)]),
        X_TEST, Y_TEST, LogisticRegression(),
        task="classification", pipeline_config=PP_CONFIG,
    )
    assert "子集内独立拟合" in result["note"]
