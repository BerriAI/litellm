from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from operator import itemgetter
from typing import TYPE_CHECKING, Final, TypeAlias

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.routing_common_utils import team_may_use_deployment
from litellm.llms.base_llm.passthrough.transformation import BasePassthroughConfig
from litellm.llms.watsonx.common_utils import IBMWatsonXMixin
from litellm.types.router import DeploymentTypedDict
from litellm.types.utils import LlmProviders

if TYPE_CHECKING:
    from httpx import URL


@dataclass(frozen=True, slots=True)
class WatsonxSelector:
    model_id: str | None
    project_id: str | None
    space_id: str | None


@dataclass(frozen=True, slots=True)
class NoWatsonxPassThroughDeployment:
    pass


@dataclass(frozen=True, slots=True)
class NoMatchingWatsonxPassThroughDeployment:
    selector: WatsonxSelector


@dataclass(frozen=True, slots=True)
class MatchedWatsonxPassThroughDeployment:
    deployment: DeploymentTypedDict


WatsonxPassThroughSelection: TypeAlias = (
    NoWatsonxPassThroughDeployment | NoMatchingWatsonxPassThroughDeployment | MatchedWatsonxPassThroughDeployment
)
_EXACT_SCOPE: Final = 0
_UNSCOPED: Final = 1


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


def _scope_rank(litellm_params: Mapping[str, object], selector: WatsonxSelector) -> int | None:
    scope: Final = (
        _str_field(litellm_params, "project_id") or _str_field(litellm_params, "watsonx_project"),
        _str_field(litellm_params, "space_id"),
    )
    wanted: Final = (selector.project_id, selector.space_id)
    if scope == (None, None):
        return _UNSCOPED
    if any(want is not None and want != have for want, have in zip(wanted, scope)):
        return None
    return _UNSCOPED if wanted == (None, None) else _EXACT_SCOPE


def _owner_team_id(deployment: Mapping[str, object]) -> object:
    return (as_str_mapping(deployment.get("model_info")) or {}).get("team_id")


def _match_rank(
    deployment: DeploymentTypedDict, upstream_model: str, selector: WatsonxSelector, team_id: str | None
) -> int | None:
    if not team_may_use_deployment(_owner_team_id(deployment), team_id):
        return None
    if selector.model_id is not None and selector.model_id != upstream_model:
        return None
    return _scope_rank(deployment["litellm_params"], selector)


def select_watsonx_pass_through_deployment(
    deployments: Iterable[DeploymentTypedDict] | None,
    request_body: Mapping[str, object],
    query_params: Mapping[str, object],
    team_id: str | None,
) -> WatsonxPassThroughSelection:
    flagged: Final = tuple(
        (deployment, upstream_model)
        for deployment in deployments or ()
        if (upstream_model := _pass_through_upstream_model(deployment["litellm_params"])) is not None
    )
    if not flagged:
        return NoWatsonxPassThroughDeployment()
    request_fields: Final = {**query_params, **request_body}
    selector: Final = WatsonxSelector(
        model_id=_str_field(request_fields, "model_id"),
        project_id=_str_field(request_fields, "project_id"),
        space_id=_str_field(request_fields, "space_id"),
    )
    ranked: Final = tuple(
        (rank, deployment)
        for deployment, upstream_model in flagged
        if (rank := _match_rank(deployment, upstream_model, selector, team_id)) is not None
    )
    if not ranked:
        return NoMatchingWatsonxPassThroughDeployment(selector=selector)
    return MatchedWatsonxPassThroughDeployment(deployment=min(ranked, key=itemgetter(0))[1])


def watsonx_pass_through_model_group(
    deployments: Iterable[DeploymentTypedDict] | None,
    request_body: Mapping[str, object],
    query_params: Mapping[str, object],
    team_id: str | None,
) -> str | None:
    match select_watsonx_pass_through_deployment(deployments, request_body, query_params, team_id):
        case MatchedWatsonxPassThroughDeployment(deployment=matched):
            return matched["model_name"]
        case NoWatsonxPassThroughDeployment() | NoMatchingWatsonxPassThroughDeployment():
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
