"""
Used for /vertex_ai/ pass through endpoints
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.llms.base import LiteLLMBaseModel

from ..llms.vertex_ai import VERTEX_CREDENTIALS_TYPES


@dataclass(frozen=True, slots=True)
class VertexDeploymentMetadata:
    model_info: Mapping[str, object]
    model_name: str | None

    @classmethod
    def from_row(cls, row: Mapping[str, object]) -> VertexDeploymentMetadata | None:
        info: Final = as_str_mapping(row.get("model_info"))
        name: Final = row.get("model_name")
        return cls(info, name if isinstance(name, str) else None) if info else None


class VertexPassThroughCredentials(LiteLLMBaseModel):
    # Example: vertex_project = "my-project-123"
    vertex_project: str | None = None

    # Example: vertex_location = "us-central1"
    vertex_location: str | None = None

    # Example: vertex_credentials = "/path/to/credentials.json" or "os.environ/GOOGLE_CREDS"
    vertex_credentials: VERTEX_CREDENTIALS_TYPES | None = None
