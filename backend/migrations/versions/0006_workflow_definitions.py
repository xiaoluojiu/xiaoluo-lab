"""workflows: 工作流定义持久化

Revision ID: 0006_workflow_definitions
Revises: 0005_dataset_version_unique
Create Date: 2026-12-22

背景
----
Workflow 定义此前只存在 ``WorkflowService`` 的进程内字典里，服务重启即全部丢失。
本迁移把「用户资产」落到数据库：节点 / 边 / 元信息均为 JSON，读写走短会话。

``extra_json`` 而不是 ``metadata``
---------------------------------
``metadata`` 是 SQLAlchemy Declarative 的保留属性，不能作为列名。
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006_workflow_definitions"
down_revision: str | None = "0005_dataset_version_unique"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "workflows",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("nodes", sa.JSON(), nullable=False),
        sa.Column("edges", sa.JSON(), nullable=False),
        sa.Column("extra_json", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_workflows_name", "workflows", ["name"])


def downgrade() -> None:
    op.drop_index("ix_workflows_name", table_name="workflows")
    op.drop_table("workflows")
