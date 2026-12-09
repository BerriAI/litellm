from typing import Literal

from pydantic import ConfigDict, Field

from .base import GuardrailConfigModel


class SemanticGuardConfigModel(GuardrailConfigModel):  # pyright: ignore[reportMissingTypeArgument]  # parameterizing adds an optional_params field to the UI form
    model_config = ConfigDict(frozen=True)

    embedding_model: str | None = Field(
        default=None,
        description="Router embedding model name used to embed prompts for semantic route matching.",
    )
    similarity_threshold: float | None = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Cosine similarity threshold between 0 and 1 for triggering a semantic route match.",
    )
    on_flagged_action: Literal["block", "passthrough"] | None = Field(
        default="block",
        description=(
            "Action when a prompt matches a semantic guard route: "
            "'block' rejects the request and 'passthrough' logs only."
        ),
    )
    route_templates: tuple[str, ...] | None = Field(
        default=("prompt_injection",),
        description=(
            "Built-in semantic route templates to enable "
            "(comma-separated in the dashboard form, e.g. prompt_injection, sql_injection)."
        ),
    )
    custom_routes_file: str | None = Field(
        default=None,
        description="Optional path to a YAML or JSON file defining custom semantic guard routes.",
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Semantic Guard"
