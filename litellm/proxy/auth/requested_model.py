"""
Which model a request asks for, read from its route: ``ROUTE_MODELS`` is the whole policy, and everything here is pure.

This is the rule the Rust auth core will own. It takes the router as ``RouterGroups`` and the setting as an argument,
so it never reads a request, a router or process state itself.
"""

import re
from collections.abc import Callable, Collection
from dataclasses import dataclass
from enum import Enum
from typing import Final, Protocol

from typing_extensions import assert_never

from litellm.cost.image.providers.fal_ai import fal_ai_job_endpoint
from litellm.llms.azure.passthrough.transformation import AZURE_DEPLOYMENT_SEGMENT, azure_router_model_in_endpoint
from litellm.llms.bedrock.passthrough.transformation import (
    extract_model_from_bedrock_endpoint,
    is_bedrock_count_tokens_endpoint,
)
from litellm.llms.nvidia_nim.passthrough.transformation import nvidia_nim_router_model_in_endpoint
from litellm.proxy.auth.route_checks import GEMINI_V1_ACTION_ROUTE, RouteChecks
from litellm.types.utils import LlmProviders


class ModelSource(Enum):
    REQUEST = "request"
    """The body, headers, query and managed ids, which the caller reads and passes in."""
    MODEL_URL = "model_url"
    """An OpenAI deployment, Vertex or Google ``:action`` URL."""
    BEDROCK_PATH = "bedrock_path"
    AZURE_PATH = "azure_path"
    """The model group a path names, relayed with that group's credentials when Azure serves it."""
    AZURE_GROUP_OR_DEPLOYMENT_PATH = "azure_group_or_deployment_path"
    """Also names a deployment that is no model group, which the proxy forwards with its own Azure key."""
    NVIDIA_NIM_PATH = "nvidia_nim_path"
    FAL_AI_PATH = "fal_ai_path"
    GEMINI_PATH = "gemini_path"
    """Names a tuned or dynamic model by its resource name, ``tunedModels/{id}`` or ``dynamic/{id}``."""
    VERTEX_PATH = "vertex_path"
    """Names an endpoint by its resource name, ``endpoints/{id}``. The shared ``openapi`` one leaves it to the body."""


@dataclass(frozen=True, slots=True)
class RouteModels:
    prefix: str
    sources: tuple[ModelSource, ...]
    """In order. The first that names a model decides."""
    is_url_model_check: bool = False
    """Applies only while ``litellm.check_url_model_against_key_models`` is on. The next match applies otherwise."""


ROUTE_MODELS: Final = (
    RouteModels("/bedrock", (ModelSource.BEDROCK_PATH, ModelSource.REQUEST, ModelSource.MODEL_URL)),
    RouteModels(
        "/azure/",
        (ModelSource.AZURE_GROUP_OR_DEPLOYMENT_PATH, ModelSource.REQUEST, ModelSource.MODEL_URL),
        is_url_model_check=True,
    ),
    RouteModels(
        "/azure_ai/",
        (ModelSource.AZURE_GROUP_OR_DEPLOYMENT_PATH, ModelSource.REQUEST, ModelSource.MODEL_URL),
        is_url_model_check=True,
    ),
    RouteModels("/azure/", (ModelSource.AZURE_PATH, ModelSource.REQUEST, ModelSource.MODEL_URL)),
    RouteModels("/azure_ai/", (ModelSource.AZURE_PATH, ModelSource.REQUEST, ModelSource.MODEL_URL)),
    RouteModels("/nvidia_nim/", (ModelSource.NVIDIA_NIM_PATH, ModelSource.REQUEST, ModelSource.MODEL_URL)),
    RouteModels("/fal_ai/", (ModelSource.FAL_AI_PATH,), is_url_model_check=True),
    RouteModels("/gemini/", (ModelSource.GEMINI_PATH, ModelSource.REQUEST), is_url_model_check=True),
    RouteModels("/vertex", (ModelSource.VERTEX_PATH, ModelSource.REQUEST), is_url_model_check=True),
)
_ANY_OTHER_ROUTE: Final = RouteModels("", (ModelSource.REQUEST, ModelSource.MODEL_URL))


class RouterGroups(Protocol):
    """The model groups a proxy serves, as far as a pass-through path can name one."""

    def names(self) -> Collection[str]: ...

    def azure_among(self, names: Collection[str]) -> Collection[str]: ...

    def nvidia_nim(self) -> Collection[str]: ...


def requested_models(
    route: str, in_request: tuple[str, ...], groups: RouterGroups, *, checks_url_model: bool
) -> tuple[str, ...]:
    """The models ``route`` asks for, every one of which the caller must be allowed. Empty when nothing names one."""
    lowered: Final = route.lower()
    rule: Final = next(
        (
            rule
            for rule in ROUTE_MODELS
            if lowered.startswith(rule.prefix) and (checks_url_model or not rule.is_url_model_check)
        ),
        _ANY_OTHER_ROUTE,
    )
    named: Final = (_models_from(source, route, in_request, groups) for source in rule.sources)
    return next((models for models in named if models), ())


def _models_from(source: ModelSource, route: str, in_request: tuple[str, ...], groups: RouterGroups) -> tuple[str, ...]:
    match source:
        case ModelSource.REQUEST:
            return in_request
        case ModelSource.MODEL_URL:
            return _named(model_in_url(route))
        case ModelSource.BEDROCK_PATH:
            return _named(_bedrock_model(_endpoint(route, "/bedrock/")))
        case ModelSource.AZURE_PATH:
            return _named(_azure_group(route, groups))
        case ModelSource.AZURE_GROUP_OR_DEPLOYMENT_PATH:
            relayed_group: Final = _azure_relayed_group(route, groups)
            if relayed_group is not None:
                return (relayed_group,)
            return _named_in_forwarded_paths(route, lambda path: _first_group(_AZURE_DEPLOYMENT, path))
        case ModelSource.NVIDIA_NIM_PATH:
            return _named(nvidia_nim_router_model_in_endpoint(_endpoint(route, "/nvidia_nim/"), groups.nvidia_nim()))
        case ModelSource.FAL_AI_PATH:
            return fal_ai_models_in_route(route)
        case ModelSource.GEMINI_PATH:
            return _named_in_forwarded_paths(route, lambda path: _first_group(_GEMINI_ACTION_TARGET, path))
        case ModelSource.VERTEX_PATH:
            return _named_in_forwarded_paths(route, lambda path: _first_group(_VERTEX_TARGET, path))
    return assert_never(source)


def _named(model: str | None) -> tuple[str, ...]:
    return () if model is None else (model,)


def _endpoint(route: str, *prefixes: str) -> str:
    """``route`` after whichever of ``prefixes`` it starts with, in any case."""
    matched: Final = next((prefix for prefix in prefixes if route.lower().startswith(prefix)), "")
    return route[len(matched) :]


_GEMINI_ACTION_TARGET: Final = re.compile(r"/(?:models/(.+)|((?:tunedModels|dynamic)/.+)):")
_VERTEX_MODEL: Final = re.compile(r"/models/([^:]+)")
_VERTEX_TARGET: Final = re.compile(r"/(?:models/([^:]+)|endpoints/(?:openapi|google/science)/|(endpoints/[^/:]+))")


def _first_group(pattern: re.Pattern[str], path: str) -> str | None:
    """The group ``pattern`` captured at its first match, or None when it matched without capturing one."""
    match: Final = pattern.search(path)
    return None if match is None or match.lastindex is None else match.group(match.lastindex)


def _named_in_forwarded_paths(route: str, model_in: Callable[[str], str | None]) -> tuple[str, ...]:
    """What ``model_in`` finds in each path the upstream may resolve or decode ``route`` to."""
    paths: Final = dict.fromkeys(RouteChecks.routes_forwarded_under(f"/{route.split('/', 2)[1]}", route))
    named: Final = (model_in(path) for path in paths)
    return tuple(dict.fromkeys(model for model in named if model is not None))


def model_in_url(route: str) -> str | None:
    """
    Google generateContent-style routes allow "/" inside the model id, e.g.
    /v1beta/models/bedrock/claude-sonnet-3.7:generateContent
    """
    azure_deployment: Final = re.match(r"/openai/deployments/([^/]+)", route)
    if azure_deployment:
        return azure_deployment.group(1)
    if route.lower().startswith("/vertex"):
        return _first_group(_VERTEX_MODEL, route)
    gemini_v1_model: Final = GEMINI_V1_ACTION_ROUTE.match(route)
    if gemini_v1_model:
        return gemini_v1_model.group(1) or None
    google_model: Final = re.search(r"/(?:v1beta|beta)/models/(.+):[A-Za-z]+$", route) or re.search(
        r"^/models/(.+):[A-Za-z]+$", route
    )
    return google_model.group(1) if google_model else None


def _bedrock_model(endpoint: str) -> str | None:
    if is_bedrock_count_tokens_endpoint(endpoint):
        return None
    try:
        return extract_model_from_bedrock_endpoint(endpoint)
    except ValueError:
        return None


_AZURE_DEPLOYMENT: Final = re.compile(r"/deployments/([^/]+)", re.IGNORECASE)


def _azure_relayed_group(route: str, groups: RouterGroups) -> str | None:
    endpoint: Final = _endpoint(route, "/azure/", "/azure_ai/")
    return azure_router_model_in_endpoint(endpoint, groups.azure_among(endpoint.split("/")))


def _azure_group(route: str, groups: RouterGroups) -> str | None:
    group: Final = _azure_relayed_group(route, groups)
    if group is not None:
        return group
    deployment: Final = AZURE_DEPLOYMENT_SEGMENT.search(route)
    return deployment.group(1) if deployment is not None and deployment.group(1) in groups.names() else None


def fal_ai_models_in_route(route: str) -> tuple[str, ...]:
    """
    The ``fal_ai/...`` cost map name of the endpoint a ``/fal_ai`` route submits to, read from the path fal receives.
    There is more than one when that path still holds an escape, since fal decodes it once more.

    Empty for a queued job's status, result and cancel URLs. Fal leaves the endpoint's subpath out of them and serves
    a job under any app's URL, so they do not say which model the job ran.
    """
    endpoints: Final = dict.fromkeys(
        _endpoint(forwarded, "/fal_ai/").strip("/")
        for forwarded in RouteChecks.proxy_credential_forwarded_routes(route)
    )
    return tuple(
        f"{LlmProviders.FAL_AI.value}/{endpoint}" for endpoint in endpoints if fal_ai_job_endpoint(endpoint) is None
    )
