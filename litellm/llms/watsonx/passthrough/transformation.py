import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from operator import itemgetter
from typing import TYPE_CHECKING, Final, TypeAlias
from urllib.parse import unquote

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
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
    model_id: object
    project_id: object
    space_id: object


@dataclass(frozen=True, slots=True)
class NoWatsonxPassThroughDeployment:
    selector: WatsonxSelector


@dataclass(frozen=True, slots=True)
class NoMatchingWatsonxPassThroughDeployment:
    selector: WatsonxSelector


@dataclass(frozen=True, slots=True)
class MatchedWatsonxPassThroughDeployment:
    deployment: DeploymentTypedDict


@dataclass(frozen=True, slots=True)
class UnsafeWatsonxPassThroughPath:
    endpoint: str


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
)
_EXACT_SCOPE: Final = 0
_UNSCOPED: Final = 1
_EXACT_MODEL: Final = 0
_WILDCARD_MODEL: Final = 1
_WILDCARDS: Final = PatternMatchRouter()
_DEPLOYMENT_CALL: Final = re.compile(r"^ml/v1/deployments/([^/]+)/.")
_DOT_SEGMENTS: Final = frozenset({".", ".."})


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


def _model_rank(upstream_model: str, model_id: object) -> int | None:
    if model_id is None or model_id == upstream_model:
        return _EXACT_MODEL
    if (
        "*" in upstream_model
        and isinstance(model_id, str)
        and re.fullmatch(_WILDCARDS.pattern_to_regex(upstream_model), model_id)
    ):
        return _WILDCARD_MODEL
    return None


def _is_team_deployment(deployment: Mapping[str, object]) -> bool:
    return bool((as_str_mapping(deployment.get("model_info")) or {}).get("team_id"))


def _match_rank(
    deployment: DeploymentTypedDict, upstream_model: str, selector: WatsonxSelector, effective_params: EffectiveParams
) -> tuple[int, int] | None:
    model_rank: Final = _model_rank(upstream_model, selector.model_id)
    if model_rank is None:
        return None
    scope_rank: Final = _scope_rank(deployment["litellm_params"], selector, effective_params)
    return None if scope_rank is None else (scope_rank, model_rank)


def _has_malformed_value(selector: WatsonxSelector) -> bool:
    return any(
        not isinstance(value, str | None) for value in (selector.model_id, selector.project_id, selector.space_id)
    )


def _has_unsafe_segment(endpoint: str) -> bool:
    return "//" in endpoint.strip("/") or any(unquote(segment) in _DOT_SEGMENTS for segment in endpoint.split("/"))


def _requested_model(request_fields: Mapping[str, object], endpoint: str) -> object:
    deployment_call: Final = _DEPLOYMENT_CALL.match(endpoint.lstrip("/"))
    if deployment_call is not None:
        return f"deployment/{deployment_call.group(1)}"
    model_id: Final = request_fields.get("model_id")
    return request_fields.get("model") if model_id is None else model_id


def _selector(request_body: Mapping[str, object], query_params: Mapping[str, object], endpoint: str) -> WatsonxSelector:
    request_fields: Final = {**query_params, **request_body}
    return WatsonxSelector(
        model_id=_requested_model(request_fields, endpoint),
        project_id=request_fields.get("project_id"),
        space_id=request_fields.get("space_id"),
    )


def select_watsonx_pass_through_deployment(
    deployments: Iterable[DeploymentTypedDict] | None,
    request_body: Mapping[str, object],
    query_params: Mapping[str, object],
    endpoint: str,
    effective_params: EffectiveParams,
) -> WatsonxPassThroughSelection:
    if _has_unsafe_segment(endpoint):
        return UnsafeWatsonxPassThroughPath(endpoint=endpoint)
    selector: Final = _selector(request_body, query_params, endpoint)
    usable: Final = tuple(
        (deployment, upstream_model)
        for deployment in deployments or ()
        if (upstream_model := _pass_through_upstream_model(deployment["litellm_params"])) is not None
        and not _is_team_deployment(deployment)
    )
    if not usable:
        return NoWatsonxPassThroughDeployment(selector=selector)
    if _has_malformed_value(selector):
        return NoMatchingWatsonxPassThroughDeployment(selector=selector)
    ranked: Final = tuple(
        (rank, deployment)
        for deployment, upstream_model in usable
        if (rank := _match_rank(deployment, upstream_model, selector, effective_params)) is not None
    )
    if not ranked:
        return NoMatchingWatsonxPassThroughDeployment(selector=selector)
    return MatchedWatsonxPassThroughDeployment(deployment=min(ranked, key=itemgetter(0))[1])


def watsonx_pass_through_model_group(selection: WatsonxPassThroughSelection) -> str | None:
    match selection:
        case MatchedWatsonxPassThroughDeployment(deployment=matched):
            return matched["model_name"]
        case NoWatsonxPassThroughDeployment(selector=WatsonxSelector(model_id=str() as requested)) if requested:
            return f"{LlmProviders.WATSONX.value}/{requested}"
        case (
            NoWatsonxPassThroughDeployment() | NoMatchingWatsonxPassThroughDeployment() | UnsafeWatsonxPassThroughPath()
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
