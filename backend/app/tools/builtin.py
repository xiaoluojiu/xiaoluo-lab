"""内置 Agent 工具注册。

工具清单是 Agent 的全部能力边界：引擎只能调用这里注册过的工具，
没有任何 shell / eval / exec 通道。新增工具只需在这里追加一个类。
"""

from __future__ import annotations

from app.tools.connector_tools import ConnectorListTool
from app.tools.data_tools import DataAggregateTool, DataCleanTool, DataFilterTool, DataMergeTool, DataTransformTool
from app.tools.dataset_tools import DatasetInspectTool, DatasetListTool, DatasetPreviewTool, DatasetProfileTool, DatasetQualityTool, DatasetRelationTool, DatasetSchemaTool
from app.tools.eda_tools import EdaCorrelationTool, EdaDescribeTool, EdaDistributionTool, EdaDistributionOverviewTool, EdaOutlierTool, EdaVisualizeTool
from app.tools.ml_tools import MlCompareTool, MlDetectTaskTool, MlEvaluateTool, MlExplainTool, MlTrainTool
from app.tools.workflow_tools import WorkflowBuildAndRunTool, WorkflowListTool, WorkflowRecommendTool
from app.tools.report_tools import ReportGenerateTool
from app.tools.registry import TOOL_REGISTRY

_BUILTIN_TOOLS = (
    DatasetListTool, DatasetInspectTool, DatasetPreviewTool, DatasetSchemaTool, DatasetProfileTool, DatasetQualityTool,
    DatasetRelationTool,
    DataFilterTool, DataCleanTool, DataTransformTool, DataAggregateTool, DataMergeTool,
    EdaDescribeTool, EdaDistributionTool, EdaDistributionOverviewTool, EdaCorrelationTool, EdaOutlierTool, EdaVisualizeTool,
    MlDetectTaskTool, MlTrainTool, MlEvaluateTool, MlCompareTool, MlExplainTool,
    WorkflowListTool, WorkflowBuildAndRunTool,
    WorkflowRecommendTool,
    ReportGenerateTool,
    # 拓展功能 · 数据库连接器
    ConnectorListTool,
)

_REGISTERED = False

def register_builtin_tools() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    for tool_cls in _BUILTIN_TOOLS:
        TOOL_REGISTRY.register(tool_cls())
    _REGISTERED = True

register_builtin_tools()
