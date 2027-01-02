"""The models in `launch_models.json` and the deployment each provider route needs."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final, Literal, Self

from e2e_metadata import Provider
from models import LiteLLMParamsBody
from pydantic import BaseModel, ConfigDict, Field, model_validator

type LaunchRoute = Literal["anthropic", "vertex_ai", "azure_ai", "bedrock", "openai", "gemini"]

LAUNCH_MODELS_PATH: Final = Path(__file__).resolve().parent / "launch_models.json"

STORES_RESPONSES: Final = frozenset[LaunchRoute]({"openai"})
ROUTER_FALLBACK_ROUTES: Final = MappingProxyType[LaunchRoute, LaunchRoute](
    {"anthropic": "bedrock", "gemini": "vertex_ai"}
)


def launch_id(model: str, route: LaunchRoute) -> str:
    return f"{model}-{route}"


@dataclass(frozen=True, slots=True)
class Switch:
    """A conversation that `writer` starts on `writer_route` and `reader` continues on `reader_route`."""

    writer: str
    writer_route: LaunchRoute
    reader: str
    reader_route: LaunchRoute

    @property
    def id(self) -> str:
        return f"{launch_id(self.writer, self.writer_route)}-then-{launch_id(self.reader, self.reader_route)}"

    @property
    def launch_ids(self) -> frozenset[str]:
        """The ids of the launches on both sides, which a launch build selects with `-k '[<launch id>]'`."""
        return frozenset({launch_id(self.writer, self.writer_route), launch_id(self.reader, self.reader_route)})


class PreviousModel(BaseModel):
    """The newest older model of the family, the launch routes that still serve it, and why it cannot continue a
    conversation the launch model wrote, when its provider refuses that."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: Annotated[str, Field(min_length=1)]
    routes: Annotated[tuple[LaunchRoute, ...], Field(min_length=1)]
    refuses_launch_history: Annotated[str, Field(min_length=1)] | None = None


class LaunchModels(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    models: dict[str, Annotated[tuple[LaunchRoute, ...], Field(min_length=1)]]
    not_launched_here: dict[str, Annotated[str, Field(min_length=1)]]
    previous_in_family: dict[str, PreviousModel]
    cross_family_switches: tuple[tuple[str, str], ...]
    thinks_after_text: frozenset[str]

    @model_validator(mode="after")
    def _switches_name_launch_models(self) -> Self:
        missing_previous: Final = sorted(self.models.keys() - self.previous_in_family.keys())
        assert not missing_previous, f"previous_in_family needs the model each of {missing_previous} replaced"
        stray_routes: Final = sorted(
            model
            for model, previous in self.previous_in_family.items()
            if not set(previous.routes) <= set(self.models.get(model, ()))
        )
        assert not stray_routes, f"previous_in_family lists routes that do not serve {stray_routes}"
        unknown: Final = sorted({name for pair in self.cross_family_switches for name in pair} - self.models.keys())
        assert not unknown, f"cross_family_switches names {unknown}, which are not in models"
        stray: Final = sorted(self.thinks_after_text - self.models.keys())
        assert not stray, f"thinks_after_text names {stray}, which are not in models"
        return self

    def launches(self, only: frozenset[LaunchRoute] | None = None) -> Iterator[tuple[str, LaunchRoute]]:
        for model, routes in self.models.items():
            for route in routes:
                if only is None or route in only:
                    yield model, route

    def home_route(self, model: str) -> LaunchRoute:
        return self.models[model][0]

    def is_claude(self, model: str) -> bool:
        launch: Final = next((name for name, older in self.previous_in_family.items() if older.model == model), model)
        return "anthropic" in self.models[launch]

    def switches(self) -> tuple[Switch, ...]:
        return tuple(self._switches())

    def _switches(self) -> Iterator[Switch]:
        for model, previous in self.previous_in_family.items():
            for route in previous.routes:
                yield Switch(previous.model, route, model, route)
                if previous.refuses_launch_history is None:
                    yield Switch(model, route, previous.model, route)
        for model, routes in self.models.items():
            fallback = ROUTER_FALLBACK_ROUTES.get(self.home_route(model))
            if fallback in routes:
                yield Switch(model, self.home_route(model), model, fallback)
                yield Switch(model, fallback, model, self.home_route(model))
        for writer, reader in self.cross_family_switches:
            for route in self.models[reader]:
                yield Switch(writer, self.home_route(writer), reader, route)


LAUNCH_MODELS: Final = LaunchModels.model_validate_json(LAUNCH_MODELS_PATH.read_text())
LAUNCH_ROUTES: Final = frozenset[LaunchRoute](route for _, route in LAUNCH_MODELS.launches())
BRIDGED_ROUTES: Final = LAUNCH_ROUTES - STORES_RESPONSES


def provider_for(route: LaunchRoute) -> Provider:
    return Provider(route)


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
