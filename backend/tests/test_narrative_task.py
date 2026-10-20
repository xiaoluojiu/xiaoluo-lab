"""R4：build_narrative 的任务类型取自 experiment.task（不是不存在的 task_type）。"""

from __future__ import annotations

from types import SimpleNamespace

from app.experiments.structured import build_narrative


def _experiment() -> SimpleNamespace:
    return SimpleNamespace(id=7, task="classification", target_column="y")


def _run(status: str = "success") -> SimpleNamespace:
    return SimpleNamespace(id=1, status=status, error="")


def test_narrative_reads_task_field():
    narrative = build_narrative(_experiment(), [_run()])
    assert narrative.task_type == "classification"
    # 任务类型存在时，假设不应再误报「未标注任务类型」
    assert "未标注" not in narrative.hypothesis
    assert "y" in narrative.hypothesis


def test_narrative_still_flags_missing_task():
    exp = _experiment()
    exp.task = ""
    narrative = build_narrative(exp, [_run()])
    assert narrative.task_type == ""
    assert "未标注" in narrative.hypothesis


def test_failed_run_diagnosis_uses_real_task():
    narrative = build_narrative(_experiment(), [_run(status="failed")])
    # 失败时仍应保留正确任务类型，并给出修复建议而非空白
    assert narrative.task_type == "classification"
    assert narrative.next_action
