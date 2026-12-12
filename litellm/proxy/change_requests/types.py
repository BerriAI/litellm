from collections.abc import Mapping
from typing import TypeAlias

from pydantic import BaseModel, ConfigDict, JsonValue

SnapshotConfig: TypeAlias = Mapping[str, JsonValue]


class Refusal(BaseModel):
    model_config = ConfigDict(frozen=True)

    status_code: int
    detail: str
