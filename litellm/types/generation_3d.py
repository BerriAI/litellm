import base64
import binascii
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, ValidationError

OutputFormat3D: TypeAlias = Literal["glb", "obj", "usd", "usdz", "stl", "fbx"]
Detail3D: TypeAlias = Literal["low", "medium", "high"]
Provider3D: TypeAlias = Literal["volcengine", "byteplus"]
Status3D: TypeAlias = Literal["queued", "in_progress", "completed", "failed", "cancelled"]

_ID_PREFIX: Final = "3dgen_"
GENERATION_3D_SETTLEMENT_ID: Final = "generation_3d_settlement_id"
GENERATION_3D_OUTPUT_RATE: Final = "generation_3d_output_rate"
GENERATION_3D_COST_SUFFIX: Final = "_3d_generation_cost"


class Generation3DError(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    message: str


class Generation3DUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class Generation3D(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    object: Literal["3d.generation"] = "3d.generation"
    status: Status3D
    model: str
    output_format: OutputFormat3D
    created_at: int
    error: Generation3DError | None = None
    usage: Generation3DUsage | None = None


class Generation3DId(BaseModel):
    model_config = ConfigDict(frozen=True)

    upstream_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$", max_length=256)
    provider: Provider3D
    model: str = Field(min_length=1)
    output_format: OutputFormat3D
    created_at: int

    def encode(self) -> str:
        return _ID_PREFIX + base64.urlsafe_b64encode(self.model_dump_json().encode()).decode().rstrip("=")

    @classmethod
    def decode(cls, value: str) -> "Generation3DId":
        if not value.startswith(_ID_PREFIX) or len(value) > 4096:
            raise ValueError("Invalid 3D generation ID")
        encoded: Final = value.removeprefix(_ID_PREFIX)
        try:
            raw: Final = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
            return cls.model_validate_json(raw)
        except (binascii.Error, ValidationError, ValueError) as exc:
            raise ValueError("Invalid 3D generation ID") from exc
