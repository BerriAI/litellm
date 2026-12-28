from typing import Literal

from pydantic import BaseModel, Field

from .base import GuardrailConfigModel


class OpamiProtectConfigModel(GuardrailConfigModel[BaseModel]):
    api_key: str | None = Field(
        default=None,
        description="Opami Protect API key. If not provided, the `OPAMI_API_KEY` environment variable is used.",
    )
    api_base: str | None = Field(
        default=None,
        description=(
            "Opami Protect API base URL. If not provided, the `OPAMI_BASE_URL` environment variable is checked, "
            "then `https://api-protect.opami.ai`."
        ),
    )
    opami_model: str | None = Field(
        default=None,
        description="Opami Protect detection model. Defaults to `protect-v1`.",
    )
    restore_system_values: bool = Field(
        default=True,
        description=(
            "Put values that stand only in the system prompt or a tool definition back into the answer. "
            "Set to false to leave their labels."
        ),
    )

    unprotected_route_types: (  # mutable-ok: a YAML list, which the dashboard offers as a multiselect
        list[Literal["audio", "embeddings", "images", "moderations", "rerank"]] | None
    ) = Field(
        default=None,
        description=(
            "Routes that pass to the model provider without any check or labels. "
            "Every other route the guardrail does not check stays refused."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Opami Protect"
