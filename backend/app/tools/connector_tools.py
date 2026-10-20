"""数据库连接器 Agent 工具。

把「查看外部数据库接入情况」变成 Agent 可用的能力。
连接器的试连 / 内省 / 预览 / 导入走 HTTP 接口（拓展中心 ConnectorPanel），
不经 Agent 工具。

风险分级：connector.list 只读，LOW。
"""

from __future__ import annotations

from typing import Any

from app.tools.base import Tool, ToolServices
from app.tools.context import ToolExecutionContext
from app.tools.result import ToolResult


class ConnectorListTool(Tool):
    """列出已配置的外部数据库连接器。"""

    name = "connector.list"
    description = "列出已配置的数据库连接器（外部数据源），查看其类型与最近一次连接状态。"
    category = "connector"
    input_schema = {
        "type": "object",
        "properties": {"page": {"type": "integer", "default": 1}, "page_size": {"type": "integer", "default": 20}},
    }
    output_schema = {"type": "object", "properties": {"items": {"type": "array"}, "total": {"type": "integer"}}}
    permission = "read_data"

    def execute(self, params: dict[str, Any], context: ToolExecutionContext, services: ToolServices) -> ToolResult:
        svc = services.require("connector_service")
        page = int(params.get("page", 1))
        page_size = int(params.get("page_size", 20))
        items, total = svc.list(page=page, page_size=page_size)

        data = {
            "items": [
                {
                    "id": item.id,
                    "name": item.name,
                    "dialect": item.dialect,
                    "database": item.database,
                    "last_status": item.last_status,
                    "dataset_id": item.dataset_id,
                }
                for item in items
            ],
            "total": total,
        }
        return ToolResult.ok(data, summary=f"共 {total} 个数据库连接器")
