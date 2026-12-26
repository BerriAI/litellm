"""
Which models a request asks for. ``identify`` is the one answer, and ``ROUTE_MODELS`` and ``REQUEST_MODELS`` are the
whole policy. ``LOGGED_MODELS`` lists more places a forwarded body names a model, which are only logged.

This is the rule the Rust auth core will own. ``ModelRequest`` holds every fact it needs as plain data, so it never reads
a request, a router or process state itself.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache, reduce
from itertools import chain, islice
from types import MappingProxyType
from typing import Final, TypeAlias

from typing_extensions import assert_never

from litellm.constants import EMPTY_MAPPING
from litellm.cost.image.providers.fal_ai import fal_ai_job_endpoint
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.llms.azure.passthrough.transformation import AZURE_DEPLOYMENT_SEGMENT, azure_router_model_in_endpoint
from litellm.llms.bedrock.passthrough.transformation import (
    extract_model_from_bedrock_endpoint,
    is_bedrock_count_tokens_endpoint,
)
from litellm.llms.eu_jev.common_utils import eu_jev_registry_model
from litellm.llms.nvidia_nim.passthrough.transformation import nvidia_nim_router_model_in_endpoint
from litellm.llms.oss_decision import OssDecisionProvider, validate_oss_model
from litellm.proxy.auth.route_checks import GEMINI_V1_ACTION_ROUTE, RouteChecks
from litellm.proxy.common_utils.http_parsing_utils import DispatchedUrlModel, ResolvedModelTarget
from litellm.types.utils import LlmProviders


class ModelSource(Enum):
    REQUEST = "request"
    """The body, headers, query and managed ids, read as ``REQUEST_MODELS`` says."""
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
    VERTEX_PATH = "vertex_path"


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


class RequestPart(Enum):
    BODY = "body"
    QUERY = "query"
    HEADERS = "headers"
    MANAGED_IDS = "managed_ids"
    """The models behind the ids in ``MANAGED_ID_FIELDS``."""


@dataclass(frozen=True, slots=True)
class RequestModels:
    part: RequestPart
    field: tuple[str, ...]
    """The path of keys to the value inside ``part``."""
    markers: tuple[str, ...] = ("",)
    """Applies to a route that contains one of these."""
    without_body_model: bool = False
    """Applies to every other route too while the body names no ``model``."""
    may_be_deployment_id: bool = False


MODEL_ROUTING_HEADER_NAME: Final = "x-litellm-model"
CACHE_PREDICTION_ROUTE: Final = "/cost/predict-cache"
MANAGED_ID_FIELDS: Final = (
    "file_id",
    "input_file_id",
    "output_file_id",
    "error_file_id",
    "batch_id",
    "fine_tuning_job_id",
    "training_file",
    "validation_file",
    "vector_store_id",
    "video_id",
    "character_id",
)
_MODEL_SELECTOR_MARKERS: Final = ("/files", "/batches", "/skills", "/evals", "/interactions/")
REQUEST_MODELS: Final = (
    RequestModels(RequestPart.BODY, ("model",), may_be_deployment_id=True),
    RequestModels(
        RequestPart.BODY,
        ("target_model_names",),
        markers=("/files", "/batches", "/vector_stores"),
        without_body_model=True,
    ),
    RequestModels(
        RequestPart.BODY,
        ("session", "model"),
        markers=(
            "/realtime/client_secrets",
            "/realtime/translations/client_secrets",
            "/realtime/calls",
            "/live/sessions",
        ),
    ),
    RequestModels(RequestPart.BODY, ("completion", "model"), markers=("/evals",)),
    RequestModels(RequestPart.QUERY, ("model",), markers=_MODEL_SELECTOR_MARKERS, may_be_deployment_id=True),
    RequestModels(
        RequestPart.HEADERS, (MODEL_ROUTING_HEADER_NAME,), markers=_MODEL_SELECTOR_MARKERS, may_be_deployment_id=True
    ),
    RequestModels(RequestPart.QUERY, ("target_model_names",), markers=("/files", "/batches", "/fine_tuning")),
    RequestModels(
        RequestPart.MANAGED_IDS,
        (),
        markers=(
            "/files",
            "/batches",
            "/vector_stores",
            "/skills",
            "/evals",
            "/fine_tuning",
            "/videos",
            "/interactions/",
        ),
    ),
)
_OSS_DECISION_ROUTES: Final[Mapping[str, OssDecisionProvider]] = MappingProxyType(
    {"/laya/v1/systemone": "laya", "/bespoke/v1/systemone": "bespoke"}
)


EACH: Final = "*"


@dataclass(frozen=True, slots=True)
class LoggedModels:
    """A place a forwarded body names a model that ``identify`` does not answer with."""

    provider: LlmProviders
    prefixes: tuple[str, ...]
    endpoint: str
    """What the path the upstream receives ends with."""
    field: tuple[str, ...]
    """The path of keys to the name, where one ``EACH`` stands for every entry of a list."""


_OPENAI_PREFIXES: Final = ("/openai/", "/openai_passthrough/")
LOGGED_MODELS: Final = (
    LoggedModels(LlmProviders.ANTHROPIC, ("/anthropic/",), "/messages/batches", ("requests", EACH, "params", "model")),
    LoggedModels(LlmProviders.OPENROUTER, ("/openrouter/",), "/completions", ("models", EACH)),
    LoggedModels(LlmProviders.OPENROUTER, ("/openrouter/",), "/responses", ("models", EACH)),
    LoggedModels(LlmProviders.OPENROUTER, ("/openrouter/",), "/messages", ("models", EACH)),
    LoggedModels(LlmProviders.ASSEMBLYAI, ("/assemblyai/", "/eu.assemblyai/"), "/transcript", ("speech_models", EACH)),
    LoggedModels(LlmProviders.WATSONX, ("/watsonx/ml/v1/",), "", ("model_id",)),
    LoggedModels(LlmProviders.OPENAI, _OPENAI_PREFIXES, "/images/generations", ("svg", "model")),
    LoggedModels(LlmProviders.OPENAI, _OPENAI_PREFIXES, "/responses", ("tools", EACH, "model")),
    LoggedModels(LlmProviders.OPENAI, _OPENAI_PREFIXES, "/responses", ("tools", EACH, "svg", "model")),
)
MAX_LOGGED_ENTRIES: Final = 10_000
MAX_LOGGED_MODELS: Final = 20
MAX_LOGGED_MODEL_LENGTH: Final = 256


@dataclass(frozen=True, slots=True)
class LoggedModel:
    provider: str
    name: str
    """As the body spells it."""


SentModels: TypeAlias = Callable[[str, Mapping[str, object]], tuple[LoggedModel, ...]]
"""The models to check in the body sent upstream for a route."""


@dataclass(frozen=True, slots=True)
class RouterGroups:
    """The model groups a proxy serves, as far as a pass-through path can name one."""

    names: frozenset[str] = frozenset()
    azure: frozenset[str] = frozenset()
    nvidia_nim: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ModelRequest:
    route: str
    body: Mapping[str, object]
    headers: Mapping[str, object] | None = None
    query: Mapping[str, object] | None = None
    handler_model: str | None = None
    """The model the native handler of ``route`` runs whatever else the request names."""
    url_model: DispatchedUrlModel | None = None
    """The model the native handler of ``route`` takes from the URL."""
    managed_models: tuple[str, ...] = ()
    """The models behind the managed or deployment ids in the body."""
    deployment_groups: Mapping[str, str] = field(default_factory=lambda: EMPTY_MAPPING)
    """The model group of each deployment id the request selects."""
    groups: RouterGroups = RouterGroups()
    is_eu_jev_decision: bool = False
    checks_url_model: bool = True


@dataclass(frozen=True, slots=True)
class RequestedModels:
    models: tuple[str, ...]
    """The caller must be allowed every one of them. Empty when nothing names one."""


@dataclass(frozen=True, slots=True)
class InvalidModel:
    detail: str


def identify(asked: ModelRequest) -> RequestedModels | InvalidModel:
    if asked.handler_model is not None:
        return RequestedModels(_handler_models(asked.handler_model, asked.url_model))
    in_request: Final = _in_request(asked)
    if isinstance(in_request, InvalidModel):
        return in_request
    if asked.url_model is not None:
        return RequestedModels(unique_models(model_names((*in_request, asked.url_model.target))))
    return RequestedModels(_by_route(asked, in_request))


def logged_models(route: str, body: Mapping[str, object]) -> tuple[LoggedModel, ...]:
    """The first distinct models the body names in the places ``LOGGED_MODELS`` lists for ``route``."""
    named: Final = chain.from_iterable(
        models_named_at(row.provider, row.field, body) for row in _logged_rows(route, body)
    )
    return tuple(islice(dict.fromkeys(named), MAX_LOGGED_MODELS))


def models_named_at(
    provider: LlmProviders, field: tuple[str, ...], body: Mapping[str, object]
) -> Iterable[LoggedModel]:
    """The distinct models at ``field``, a path of keys where one ``EACH`` stands for every entry of a list."""
    values: Final = _values_at(body, field)
    names: Final = (value[:MAX_LOGGED_MODEL_LENGTH] for value in values if isinstance(value, str) and value)
    return (LoggedModel(provider.value, name) for name in dict.fromkeys(names))


def _logged_rows(route: str, body: Mapping[str, object]) -> tuple[LoggedModels, ...]:
    mount: Final = f"/{route.split('/', 2)[1].lower()}"
    rows: Final = tuple(
        row
        for row in LOGGED_MODELS
        if row.field[0] in body and any(prefix.startswith(f"{mount}/") for prefix in row.prefixes)
    )
    if not rows:
        return ()
    paths: Final = frozenset(path.lower().rstrip("/") for path in RouteChecks.routes_forwarded_under(mount, route))
    return tuple(
        row for row in rows if any(path.startswith(row.prefixes) and path.endswith(row.endpoint) for path in paths)
    )


def reads_part(route: str, part: RequestPart) -> bool:
    return any(row.part is part for row in _rows(route, names_body_model=True))


def model_names(value: object) -> tuple[str, ...]:
    """The names in ``value``, one or a list of them, each of which may itself be a comma-separated list."""
    return tuple(chain.from_iterable(_split_names(item) for item in _items(value) if item is not None))


def _items(value: object) -> Iterable[object]:
    return value if isinstance(value, (list, tuple, set)) else (value,)


def unique_models(models: Iterable[str]) -> tuple[str, ...]:
    listed: Final = tuple(models)
    resolved: Final[Mapping[str, str]] = {model: model for model in listed if isinstance(model, ResolvedModelTarget)}
    return tuple(resolved.get(model, model) for model in dict.fromkeys(listed))


def case_insensitive_value(mapping: Mapping[str, object] | None, key: str) -> object:
    if not mapping:
        return None
    if key in mapping:
        return mapping[key]
    return next((value for name, value in mapping.items() if str(name).lower() == key.lower()), None)


def _split_names(item: object) -> tuple[str, ...]:
    parts: Final = item.split(",") if isinstance(item, str) else (str(item),)
    wrap: Final = ResolvedModelTarget if isinstance(item, ResolvedModelTarget) else str
    return tuple(wrap(name) for part in parts if (name := part.strip()))


def _handler_models(handler_model: str, url_model: DispatchedUrlModel | None) -> tuple[str, ...]:
    if url_model is None:
        return (handler_model,)
    if handler_model == url_model.name:
        return (url_model.target,)
    return unique_models(model_names((handler_model, url_model.target)))


def _in_request(asked: ModelRequest) -> tuple[str, ...] | InvalidModel:
    oss_provider: Final = _OSS_DECISION_ROUTES.get(asked.route.rstrip("/"))
    if oss_provider is not None:
        try:
            return (f"{oss_provider}/{validate_oss_model(oss_provider, asked.body.get('model'))}",)
        except ValueError as exc:
            return InvalidModel(str(exc))
    if asked.is_eu_jev_decision:
        eu_jev_model: Final = asked.body.get("model")
        if eu_jev_model is not None and not isinstance(eu_jev_model, str):
            return InvalidModel("eu_jev model must be a string")
        return (f"eu_jev/{eu_jev_registry_model(eu_jev_model)}",)
    if asked.route == CACHE_PREDICTION_ROUTE:
        return unique_models(asked.managed_models)
    rows: Final = _rows(asked.route, names_body_model=bool(asked.body.get("model")))
    return unique_models(chain.from_iterable(model_names(_value_of(row, asked)) for row in rows))


@lru_cache(maxsize=1024)
def _rows(route: str, *, names_body_model: bool) -> tuple[RequestModels, ...]:
    lowered: Final = route.lower()
    return tuple(
        row
        for row in REQUEST_MODELS
        if (row.without_body_model and not names_body_model) or any(marker in lowered for marker in row.markers)
    )


def _value_of(row: RequestModels, asked: ModelRequest) -> object:
    value: Final = _value_in_part(row, asked)
    if row.may_be_deployment_id and isinstance(value, str):
        return asked.deployment_groups.get(value, value)
    return value


def _value_in_part(row: RequestModels, asked: ModelRequest) -> object:
    match row.part:
        case RequestPart.BODY:
            return _value_at(asked.body, row.field)
        case RequestPart.QUERY:
            return case_insensitive_value(asked.query, *row.field)
        case RequestPart.HEADERS:
            return case_insensitive_value(asked.headers, *row.field)
        case RequestPart.MANAGED_IDS:
            return asked.managed_models
    return assert_never(row.part)


def _value_at(value: object, path: tuple[str, ...]) -> object:
    return reduce(_child, path, value)


def _child(value: object, key: str) -> object:
    fields: Final = as_str_mapping(value)
    return None if fields is None else fields.get(key)


def _values_at(body: Mapping[str, object], path: tuple[str, ...]) -> Iterable[object]:
    if EACH not in path:
        return (_value_at(body, path),)
    before: Final = path.index(EACH)
    entries: Final = as_object_list(_value_at(body, path[:before])) or ()
    return (_value_at(entry, path[before + 1 :]) for entry in islice(entries, MAX_LOGGED_ENTRIES))


def _by_route(asked: ModelRequest, in_request: tuple[str, ...]) -> tuple[str, ...]:
    lowered: Final = asked.route.lower()
    rule: Final = next(
        (
            rule
            for rule in ROUTE_MODELS
            if lowered.startswith(rule.prefix) and (asked.checks_url_model or not rule.is_url_model_check)
        ),
        _ANY_OTHER_ROUTE,
    )
    named: Final = (_models_from(source, asked.route, in_request, asked.groups) for source in rule.sources)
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
            return _named(nvidia_nim_router_model_in_endpoint(_endpoint(route, "/nvidia_nim/"), groups.nvidia_nim))
        case ModelSource.FAL_AI_PATH:
            return fal_ai_models_in_route(route)
        case ModelSource.GEMINI_PATH:
            return _named_in_forwarded_paths(route, lambda path: _first_group(_GEMINI_ACTION_MODEL, path))
        case ModelSource.VERTEX_PATH:
            return _named_in_forwarded_paths(route, lambda path: _first_group(_VERTEX_MODEL, path))
    return assert_never(source)


def _named(model: str | None) -> tuple[str, ...]:
    return () if model is None else (model,)


def _endpoint(route: str, *prefixes: str) -> str:
    """``route`` after whichever of ``prefixes`` it starts with, in any case."""
    matched: Final = next((prefix for prefix in prefixes if route.lower().startswith(prefix)), "")
    return route[len(matched) :]


_GEMINI_ACTION_MODEL: Final = re.compile(r"/models/(.+):")
_VERTEX_MODEL: Final = re.compile(r"/models/([^:]+)")


def _first_group(pattern: re.Pattern[str], path: str) -> str | None:
    match: Final = pattern.search(path)
    return None if match is None else match.group(1)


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
    return azure_router_model_in_endpoint(endpoint, groups.azure)


def _azure_group(route: str, groups: RouterGroups) -> str | None:
    group: Final = _azure_relayed_group(route, groups)
    if group is not None:
        return group
    deployment: Final = AZURE_DEPLOYMENT_SEGMENT.search(route)
    return deployment.group(1) if deployment is not None and deployment.group(1) in groups.names else None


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
