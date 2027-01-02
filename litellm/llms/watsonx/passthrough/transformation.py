import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import reduce
from itertools import chain
from typing import TYPE_CHECKING, Final, TypeAlias
from urllib.parse import unquote
from weakref import WeakKeyDictionary

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.pattern_match_deployments import PatternMatchRouter
from litellm.llms.base_llm.passthrough.transformation import BasePassthroughConfig
from litellm.llms.watsonx.common_utils import IBMWatsonXMixin
from litellm.types.router import DeploymentTypedDict
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from httpx2 import URL

    from litellm.router import Router


EffectiveParams: TypeAlias = Callable[[Mapping[str, object]], Mapping[str, object]]


@dataclass(frozen=True, slots=True)
class WatsonxSelector:
    model_id: str | None
    project_id: str | None
    space_id: str | None


@dataclass(frozen=True, slots=True)
class NoWatsonxPassThroughDeployment:
    selector: WatsonxSelector


@dataclass(frozen=True, slots=True)
class NoMatchingWatsonxPassThroughDeployment:
    selector: WatsonxSelector


@dataclass(frozen=True, slots=True)
class MatchedWatsonxPassThroughDeployment:
    deployment: DeploymentTypedDict
    model_group: str


@dataclass(frozen=True, slots=True)
class UnsafeWatsonxPassThroughPath:
    endpoint: str


@dataclass(frozen=True, slots=True)
class MalformedWatsonxPassThroughRequest:
    reason: str


@dataclass(frozen=True, slots=True)
class WatsonxPassThroughAuth:
    api_key: str | None
    api_base: str | None
    token: str | None
    zen_api_key: str | None


WatsonxPassThroughSelection: TypeAlias = (
    NoWatsonxPassThroughDeployment
    | NoMatchingWatsonxPassThroughDeployment
    | MatchedWatsonxPassThroughDeployment
    | UnsafeWatsonxPassThroughPath
    | MalformedWatsonxPassThroughRequest
)
_EXACT_SCOPE: Final = 0
_UNSCOPED: Final = 1
_EXACT_MODEL: Final = 0
_WILDCARD_MODEL: Final = 1
_WILDCARDS: Final = PatternMatchRouter()
_DEPLOYMENT_CALL: Final = re.compile(r"^ml/v\d+/deployments/([^/]+)(?:/|$)")
_PassThroughCandidates: TypeAlias = tuple[tuple[DeploymentTypedDict, str], ...]
_CANDIDATES_BY_ROUTER: Final["WeakKeyDictionary[Router, tuple[int, _PassThroughCandidates]]"] = WeakKeyDictionary()
_DOT_SEGMENTS: Final = frozenset({".", ".."})
_MAX_PATH_DECODES: Final = 8
_MODEL_FIELDS: Final = ("model_id", "model", "base_model_id")
_SELECTOR_FIELDS: Final = (*_MODEL_FIELDS, "project_id", "space_id")
_PASS_THROUGH_WRAPPERS: Final = ("custom_body", "query_params")
_TUNING_BASE_MODEL_PATHS: Final = (
    ("parameters", "base_model", "model_id"),
    ("prompt_tuning", "base_model", "model_id"),
)


def _str_field(values: Mapping[str, object], key: str) -> str | None:
    value: Final = values.get(key)
    return value if isinstance(value, str) else None


def _pass_through_upstream_model(litellm_params: Mapping[str, object]) -> str | None:
    model: Final = _str_field(litellm_params, "model")
    if litellm_params.get("use_in_pass_through") is not True or model is None:
        return None
    try:
        upstream_model, provider, _, _ = get_llm_provider(
            model=model, custom_llm_provider=_str_field(litellm_params, "custom_llm_provider")
        )
    except BadRequestError:
        return None
    return upstream_model if provider == LlmProviders.WATSONX.value else None


def _scope_rank(
    litellm_params: Mapping[str, object], selector: WatsonxSelector, effective_params: EffectiveParams
) -> int | None:
    effective: Final = effective_params(litellm_params)
    scope: Final = (
        _str_field(effective, "project_id") or _str_field(effective, "watsonx_project"),
        _str_field(effective, "space_id"),
    )
    wanted: Final = (selector.project_id, selector.space_id)
    if scope == (None, None):
        return _UNSCOPED
    if any(want is not None and want != have for want, have in zip(wanted, scope)):
        return None
    return _UNSCOPED if wanted == (None, None) else _EXACT_SCOPE


def _model_match(model_name: str, upstream_model: str, model_id: str | None) -> tuple[int, str] | None:
    if model_id is None or model_id == upstream_model:
        return _EXACT_MODEL, model_name
    wildcard: Final = (
        re.fullmatch(_WILDCARDS.pattern_to_regex(upstream_model), model_id) if "*" in upstream_model else None
    )
    if wildcard is None:
        return None
    return _WILDCARD_MODEL, PatternMatchRouter.set_deployment_model_name(wildcard, model_name)


def _is_team_deployment(deployment: Mapping[str, object]) -> bool:
    return bool((as_str_mapping(deployment.get("model_info")) or {}).get("team_id"))


def _pass_through_candidates(llm_router: "Router | None") -> _PassThroughCandidates:
    if llm_router is None:
        return ()
    registry: Final = llm_router.registry()
    version: Final = registry.version
    cached: Final = _CANDIDATES_BY_ROUTER.get(llm_router)
    if cached is not None and cached[0] == version:
        return cached[1]
    candidates: Final = tuple(
        (deployment, upstream_model)
        for deployment in registry.deployments() or ()
        if (upstream_model := _pass_through_upstream_model(deployment["litellm_params"])) is not None
        and not _is_team_deployment(deployment)
    )
    _CANDIDATES_BY_ROUTER[llm_router] = (version, candidates)
    return candidates


def _ranked_match(
    deployment: DeploymentTypedDict, upstream_model: str, selector: WatsonxSelector, effective_params: EffectiveParams
) -> tuple[tuple[int, int], MatchedWatsonxPassThroughDeployment] | None:
    model_match: Final = _model_match(deployment["model_name"], upstream_model, selector.model_id)
    if model_match is None:
        return None
    model_rank, model_group = model_match
    scope_rank: Final = _scope_rank(deployment["litellm_params"], selector, effective_params)
    if scope_rank is None:
        return None
    return (scope_rank, model_rank), MatchedWatsonxPassThroughDeployment(deployment=deployment, model_group=model_group)


def _decoded_path(endpoint: str) -> str:
    return reduce(lambda path, _: unquote(path), range(_MAX_PATH_DECODES), endpoint)


def _has_unsafe_segment(decoded_path: str) -> bool:
    return (
        decoded_path != unquote(decoded_path)
        or "//" in decoded_path.strip("/")
        or any(segment in _DOT_SEGMENTS for segment in decoded_path.split("/"))
    )


def _field(value: object, key: str) -> object:
    mapping: Final = as_str_mapping(value)
    return None if mapping is None else mapping.get(key)


def _named_models(values: Mapping[str, object], keys: Iterable[str]) -> Iterator[str]:
    return (value for key in keys if isinstance(value := values.get(key), str))


def _tuning_base_models(request_body: Mapping[str, object]) -> Iterator[str]:
    base_models: Final = (reduce(_field, path, request_body) for path in _TUNING_BASE_MODEL_PATHS)
    return (model for model in base_models if isinstance(model, str))


def _is_absent_or_named(value: object) -> bool:
    return value is None or (isinstance(value, str) and bool(value.strip()))


def _malformed_fields(request_fields: Mapping[str, object], request_body: Mapping[str, object]) -> tuple[str, ...]:
    top_level: Final = (field for field in _SELECTOR_FIELDS if not _is_absent_or_named(request_fields.get(field)))
    tuning: Final = (
        ".".join(path)
        for path in _TUNING_BASE_MODEL_PATHS
        if not _is_absent_or_named(reduce(_field, path, request_body))
    )
    return tuple(chain(top_level, tuning))


def _has_pass_through_wrapper(fields: Mapping[str, object]) -> bool:
    return any(fields.get(wrapper) is not None for wrapper in _PASS_THROUGH_WRAPPERS)


def _selector(
    request_body: Mapping[str, object], query_params: Mapping[str, object], endpoint: str
) -> WatsonxSelector | MalformedWatsonxPassThroughRequest:
    if _has_pass_through_wrapper(request_body) or _has_pass_through_wrapper(query_params):
        return MalformedWatsonxPassThroughRequest(
            reason="custom_body and query_params are not supported here, send the IBM request body itself"
        )
    conflicting: Final = tuple(
        field
        for field in _SELECTOR_FIELDS
        if field in query_params and field in request_body and query_params[field] != request_body[field]
    )
    if conflicting:
        return MalformedWatsonxPassThroughRequest(
            reason=f"the query string and body send different values for {', '.join(conflicting)}"
        )
    request_fields: Final = {**query_params, **request_body}
    malformed: Final = _malformed_fields(request_fields, request_body)
    if malformed:
        return MalformedWatsonxPassThroughRequest(reason=f"{', '.join(malformed)} must be a non-empty string")
    deployment_call: Final = _DEPLOYMENT_CALL.match(endpoint.lstrip("/"))
    models: Final = tuple(
        dict.fromkeys(
            chain(
                _named_models(request_fields, _MODEL_FIELDS),
                _tuning_base_models(request_body),
            )
        )
    )
    if deployment_call is None and len(models) > 1:
        return MalformedWatsonxPassThroughRequest(reason=f"the request names more than one model: {', '.join(models)}")
    return WatsonxSelector(
        model_id=f"deployment/{deployment_call.group(1)}" if deployment_call is not None else next(iter(models), None),
        project_id=_str_field(request_fields, "project_id"),
        space_id=_str_field(request_fields, "space_id"),
    )


def _equal_best_matches(
    llm_router: "Router | None",
    request_body: Mapping[str, object],
    query_params: Mapping[str, object],
    endpoint: str,
    effective_params: EffectiveParams,
) -> WatsonxPassThroughSelection | tuple[MatchedWatsonxPassThroughDeployment, ...]:
    decoded_path: Final = _decoded_path(endpoint)
    if _has_unsafe_segment(decoded_path):
        return UnsafeWatsonxPassThroughPath(endpoint=endpoint)
    selector: Final = _selector(request_body, query_params, decoded_path)
    if isinstance(selector, MalformedWatsonxPassThroughRequest):
        return selector
    usable: Final = _pass_through_candidates(llm_router)
    if not usable:
        return NoWatsonxPassThroughDeployment(selector=selector)
    ranked: Final = tuple(
        match
        for deployment, upstream_model in usable
        if (match := _ranked_match(deployment, upstream_model, selector, effective_params)) is not None
    )
    if not ranked:
        return NoMatchingWatsonxPassThroughDeployment(selector=selector)
    best_rank: Final = min(rank for rank, _ in ranked)
    return tuple(match for rank, match in ranked if rank == best_rank)


def watsonx_pass_through_equal_model_groups(
    llm_router: "Router | None",
    request_body: Mapping[str, object],
    query_params: Mapping[str, object],
    endpoint: str,
    effective_params: EffectiveParams,
) -> tuple[str, ...]:
    """The model groups of every deployment that matches the request as well as the picked one, in
    ``model_list`` order. More than one only when the request does not tell them apart, such as a
    catalog GET with two flagged deployments in one project.
    """
    matches: Final = _equal_best_matches(llm_router, request_body, query_params, endpoint, effective_params)
    if not isinstance(matches, tuple):
        return ()
    return tuple(dict.fromkeys(match.model_group for match in matches))


def select_watsonx_pass_through_deployment(
    llm_router: "Router | None",
    request_body: Mapping[str, object],
    query_params: Mapping[str, object],
    endpoint: str,
    effective_params: EffectiveParams,
    preferred_model_group: str | None = None,
) -> WatsonxPassThroughSelection:
    """Pick the flagged deployment that serves the request. When several match equally the first in
    ``model_list`` wins, unless ``preferred_model_group`` names one of them.
    """
    matches: Final = _equal_best_matches(llm_router, request_body, query_params, endpoint, effective_params)
    if not isinstance(matches, tuple):
        return matches
    return next((match for match in matches if match.model_group == preferred_model_group), matches[0])


def watsonx_pass_through_model_group(selection: WatsonxPassThroughSelection) -> str | None:
    match selection:
        case MatchedWatsonxPassThroughDeployment(model_group=model_group):
            return model_group
        case NoWatsonxPassThroughDeployment(selector=WatsonxSelector(model_id=str() as requested)) if requested:
            return f"{LlmProviders.WATSONX.value}/{requested}"
        case (
            NoWatsonxPassThroughDeployment()
            | NoMatchingWatsonxPassThroughDeployment()
            | UnsafeWatsonxPassThroughPath()
            | MalformedWatsonxPassThroughRequest()
        ):
            return None


class WatsonxPassthroughConfig(IBMWatsonXMixin, BasePassthroughConfig):
    """
    Watsonx-specific passthrough configuration.
    """

    def is_streaming_request(self, endpoint: str, request_data: dict) -> bool:
        """Check if request should be streamed"""
        return request_data.get("stream", False)

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        endpoint: str,
        request_query_params: Mapping[str, object] | None,
        litellm_params: Mapping[str, object],
    ) -> tuple["URL", str]:
        """
        Construct complete Watsonx URL with version parameter.

        This ensures the version parameter is ALWAYS included in the URL,
        solving the query parameter issue.
        """
        base_target_url: Final = str(self.get_api_base(api_base))

        # Use the format_url helper to construct URL with query params
        complete_url: Final = self.format_url(
            endpoint=endpoint,
            base_target_url=base_target_url,
            request_query_params=request_query_params,
        )

        return (complete_url, base_target_url)

    @staticmethod
    def get_api_base(
        api_base: str | None = None,
    ) -> str | None:
        return api_base or IBMWatsonXMixin()._get_base_url(api_base=api_base)

    @staticmethod
    def get_api_key(
        api_key: str | None = None,
    ) -> str | None:
        return (
            api_key
            or IBMWatsonXMixin.get_watsonx_credentials(optional_params=dict(), api_base=None, api_key=api_key)[
                "api_key"
            ]
        )

    @staticmethod
    def get_base_model(model: str) -> str | None:
        return model

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        return super().get_models(api_key, api_base)
