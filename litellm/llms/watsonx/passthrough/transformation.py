import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import reduce
from itertools import accumulate, chain, repeat, takewhile
from operator import itemgetter
from typing import TYPE_CHECKING, Final, TypeAlias
from urllib.parse import unquote

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.pattern_match_deployments import PatternMatchRouter
from litellm.llms.base_llm.passthrough.transformation import BasePassthroughConfig
from litellm.llms.watsonx.common_utils import IBMWatsonXMixin
from litellm.types.router import DeploymentTypedDict
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from httpx import URL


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
_DOT_SEGMENTS: Final = frozenset({".", ".."})
_MAX_PATH_DECODES: Final = 8
_SELECTOR_FIELDS: Final = ("model_id", "model", "project_id", "space_id")
_NESTED_MODEL_KEYS: Final = ("model_id", "base_model_id")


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


def _child_values(value: object) -> tuple[object, ...]:
    mapping: Final = as_str_mapping(value)
    if mapping is not None:
        return tuple(mapping.values())
    return tuple(as_object_list(value) or ())


def _nested_values(request_body: Mapping[str, object]) -> Iterator[object]:
    levels: Final = accumulate(
        repeat(None),
        lambda level, _: tuple(chain.from_iterable(map(_child_values, level))),
        initial=tuple(request_body.values()),
    )
    return chain.from_iterable(takewhile(bool, levels))


def _named_models(values: Mapping[str, object], keys: Iterable[str]) -> Iterator[str]:
    return (value for key in keys if isinstance(value := values.get(key), str) and value.strip())


def _nested_models(request_body: Mapping[str, object]) -> Iterator[str]:
    nested_mappings: Final = (
        mapping for value in _nested_values(request_body) if (mapping := as_str_mapping(value)) is not None
    )
    return chain.from_iterable(_named_models(mapping, _NESTED_MODEL_KEYS) for mapping in nested_mappings)


def _is_absent_or_named(value: object) -> bool:
    return value is None or (isinstance(value, str) and bool(value.strip()))


def _selector(
    request_body: Mapping[str, object], query_params: Mapping[str, object], endpoint: str
) -> WatsonxSelector | MalformedWatsonxPassThroughRequest:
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
    malformed: Final = tuple(field for field in _SELECTOR_FIELDS if not _is_absent_or_named(request_fields.get(field)))
    if malformed:
        return MalformedWatsonxPassThroughRequest(reason=f"{', '.join(malformed)} must be a non-empty string")
    deployment_call: Final = _DEPLOYMENT_CALL.match(endpoint.lstrip("/"))
    models: Final = tuple(
        dict.fromkeys(
            chain(
                _named_models(request_fields, ("model_id", "model", "base_model_id")),
                _nested_models(request_body),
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


def select_watsonx_pass_through_deployment(
    deployments: Iterable[DeploymentTypedDict] | None,
    request_body: Mapping[str, object],
    query_params: Mapping[str, object],
    endpoint: str,
    effective_params: EffectiveParams,
) -> WatsonxPassThroughSelection:
    decoded_path: Final = _decoded_path(endpoint)
    if _has_unsafe_segment(decoded_path):
        return UnsafeWatsonxPassThroughPath(endpoint=endpoint)
    selector: Final = _selector(request_body, query_params, decoded_path)
    if isinstance(selector, MalformedWatsonxPassThroughRequest):
        return selector
    usable: Final = tuple(
        (deployment, upstream_model)
        for deployment in deployments or ()
        if (upstream_model := _pass_through_upstream_model(deployment["litellm_params"])) is not None
        and not _is_team_deployment(deployment)
    )
    if not usable:
        return NoWatsonxPassThroughDeployment(selector=selector)
    ranked: Final = tuple(
        match
        for deployment, upstream_model in usable
        if (match := _ranked_match(deployment, upstream_model, selector, effective_params)) is not None
    )
    if not ranked:
        return NoMatchingWatsonxPassThroughDeployment(selector=selector)
    return min(ranked, key=itemgetter(0))[1]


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
