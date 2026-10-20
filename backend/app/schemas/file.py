"""File 相关 Schema。"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class FileResponse(BaseModel):
    model_config = ConfigDict(
        from_attributes=True
    )

    id: int
    name: str
    original_name: str
    path: str
    size: int
    format: str
    checksum: str
    created_at: datetime
