"""The models in `launch_models.json` and the deployment each provider route needs."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Final, Literal

from e2e_metadata import Provider
from models import LiteLLMParamsBody
from pydantic import BaseModel, ConfigDict, Field

type LaunchRoute = Literal["anthropic", "vertex_ai", "azure_ai", "bedrock", "bedrock_converse", "openai", "gemini"]
type Family = Literal["anthropic", "gemini", "openai"]

LAUNCH_MODELS_PATH: Final = Path(__file__).resolve().parent / "launch_models.json"


class LaunchModels(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    models: dict[str, Annotated[tuple[LaunchRoute, ...], Field(min_length=1)]]
    not_launched_here: dict[str, Annotated[str, Field(min_length=1)]]

    def launches(self, only: frozenset[LaunchRoute] | None = None) -> Iterator[tuple[str, LaunchRoute]]:
        for model, routes in self.models.items():
            for route in routes:
                if only is None or route in only:
                    yield model, route

    def family(self, model: str) -> Family:
        """The API the model's own maker serves it on, read from the first-party route the model is listed on.
        bedrock counts as Anthropic's, since `deployment_params` sends every bedrock launch to `us.anthropic.`"""
        routes: Final = frozenset(self.models[model])
        if routes & {"anthropic", "bedrock"}:
            return "anthropic"
        if "gemini" in routes:
            return "gemini"
        if "openai" in routes:
            return "openai"
        raise ValueError(f"{model} is listed on no first-party route, so its family is unknown: {sorted(routes)}")


LAUNCH_MODELS: Final = LaunchModels.model_validate_json(LAUNCH_MODELS_PATH.read_text())


def provider_for(route: LaunchRoute) -> Provider:
    return Provider.BEDROCK if route == "bedrock_converse" else Provider(route)


def deployment_params(model: str, route: LaunchRoute) -> LiteLLMParamsBody:
    match route:
        case "anthropic":
            return LiteLLMParamsBody(model=f"anthropic/{model}", api_key="os.environ/ANTHROPIC_API_KEY")
        case "openai":
            return LiteLLMParamsBody(model=f"openai/{model}", api_key="os.environ/OPENAI_API_KEY")
        case "gemini":
            return LiteLLMParamsBody(model=f"gemini/{model}", api_key="os.environ/GEMINI_API_KEY")
        case "vertex_ai":
            return LiteLLMParamsBody(
                model=f"vertex_ai/{model}", vertex_project="os.environ/VERTEXAI_PROJECT", vertex_location="global"
            )
        case "azure_ai":
            return LiteLLMParamsBody(
                model=f"azure_ai/{model}",
                api_base="os.environ/AZURE_AI_API_BASE",
                api_key="os.environ/AZURE_AI_API_KEY",
            )
        case "bedrock":
            return LiteLLMParamsBody(model=f"bedrock/us.anthropic.{model}", aws_region_name="us-east-1")
        case "bedrock_converse":
            return LiteLLMParamsBody(model=f"bedrock/converse/us.anthropic.{model}", aws_region_name="us-east-1")
