import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final
from urllib.parse import urlparse

from fastapi import HTTPException

import litellm
from litellm._logging import verbose_router_logger
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.llms.azure.ptu_capacity import is_str_keyed_mapping
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.llms.watsonx.passthrough.transformation import (
    WatsonxPassThroughAuth,
    WatsonxPassThroughSelection,
    select_watsonx_pass_through_deployment,
)
from litellm.secret_managers.main import (
    GOOGLE_OIDC_SECRET_PREFIX,
    UnresolvableSecretReference,
    get_secret_str,
    resolve_local_oidc_reference,
)
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES
from litellm.types.passthrough_endpoints.vertex_ai import VertexPassThroughCredentials
from litellm.types.router import DeploymentTypedDict, LiteLLMParamsTypedDict
from litellm.types.utils import DEPLOYMENT_SCOPED_PRICING_FIELDS, CustomPricingLiteLLMParams
from litellm.utils import with_named_credential

if TYPE_CHECKING:
    from litellm.router import Router


@dataclass(frozen=True, slots=True)
class VertexCooldown:
    retry_after: float


@dataclass(frozen=True, slots=True)
class _PassThroughCredentials:
    api_key: str
    api_base: str | None


def _get_proxy_llm_router() -> "Router | None":
    from litellm.proxy.proxy_server import llm_router

    return llm_router


def _unpaused_deployment_id(row: Mapping[str, object]) -> str | None:
    info: Final = row.get("model_info")
    if not is_str_keyed_mapping(info) or info.get("blocked") is True:
        return None
    key: Final = info.get("id")
    return key if isinstance(key, str) else None


def _is_team_deployment(deployment: Mapping[str, object]) -> bool:
    model_info: Final = deployment.get("model_info")
    return is_str_keyed_mapping(model_info) and bool(model_info.get("team_id"))


_DEPLOYMENT_PRICING_FIELDS: Final = (
    frozenset(CustomPricingLiteLLMParams.model_fields) | DEPLOYMENT_SCOPED_PRICING_FIELDS
)


def _str_keyed(value: object) -> Mapping[str, object]:
    return value if is_str_keyed_mapping(value) else {}


def _declared_pricing(deployment: Mapping[str, object]) -> frozenset[tuple[str, str]]:
    declared: Final = {**_str_keyed(deployment.get("model_info")), **_str_keyed(deployment.get("litellm_params"))}
    return frozenset(
        (field, json.dumps(declared[field], sort_keys=True, default=str))
        for field in _DEPLOYMENT_PRICING_FIELDS
        if declared.get(field) is not None
    )


def _deployment_id(deployment: Mapping[str, object]) -> str | None:
    model_id: Final = _str_keyed(deployment.get("model_info")).get("id")
    return model_id if isinstance(model_id, str) else None


def _is_under_api_base(called_url: str, api_base: str) -> bool:
    called: Final = urlparse(called_url)
    base: Final = urlparse(api_base)
    return (called.scheme, called.netloc.lower()) == (base.scheme, base.netloc.lower()) and (
        f"{called.path}/".startswith(f"{base.path.rstrip('/')}/")
    )


def _get_str_value(values: Mapping[str, object] | None, key: str) -> str | None:
    value: Final = values.get(key) if values is not None else None
    return value if isinstance(value, str) else None


def _credential_identity(credentials: VERTEX_CREDENTIALS_TYPES | None) -> str | None:
    """
    A hashable stand-in for a credential, so two deployments can be compared for holding the same one
    """
    if isinstance(credentials, dict):
        return json.dumps(credentials, sort_keys=True)
    return credentials


def _resolve_oidc_reference(credential: str | None) -> str | None:
    if credential is None:
        return None
    if credential.startswith(GOOGLE_OIDC_SECRET_PREFIX):
        raise HTTPException(
            status_code=401,
            detail=(
                "pass-through credential oidc/google secret reference could not be resolved: pass-through routes "
                "do not fetch Google ID tokens. Use a static key, oidc/file/<absolute path> or oidc/env/<VARIABLE_NAME>."
            ),
        )
    match resolve_local_oidc_reference(credential):
        case UnresolvableSecretReference(kind=kind, reason=reason):
            raise HTTPException(
                status_code=401,
                detail=f"pass-through credential {kind} secret reference could not be resolved: {reason}",
            )
        case str() as resolved:
            return resolved


def _locally_resolved(credential: str) -> str | None:
    resolved: Final = resolve_local_oidc_reference(credential)
    return resolved if isinstance(resolved, str) else None


class PassthroughEndpointRouter:
    """
    Use this class to Get credentials for pass-through endpoints
    """

    def __init__(
        self,
        llm_router_getter: "Callable[[], Router | None]" = _get_proxy_llm_router,
    ):
        self.llm_router_getter: Final = llm_router_getter
        self.deployment_key_to_vertex_credentials: dict[str, VertexPassThroughCredentials] = {}
        self.default_vertex_config: VertexPassThroughCredentials | None = None

    def get_credentials(
        self,
        custom_llm_provider: str,
        region_name: str | None,
    ) -> str | None:
        deployment_credentials: Final = self._get_deployment_credentials(
            custom_llm_provider=custom_llm_provider,
            region_name=region_name,
            include_team_deployments=True,
        )
        if deployment_credentials is not None:
            return _resolve_oidc_reference(deployment_credentials.api_key)
        verbose_router_logger.debug(
            "No pass-through deployment credentials found for %s, looking for env variable", custom_llm_provider
        )
        _env_variable_name: Final = self._get_default_env_variable_name_passthrough_endpoint(
            custom_llm_provider=custom_llm_provider,
        )
        return _resolve_oidc_reference(get_secret_str(_env_variable_name))

    def get_proxy_wide_credentials(self, custom_llm_provider: str) -> _PassThroughCredentials | None:
        deployment_credentials: Final = self._get_deployment_credentials(
            custom_llm_provider=custom_llm_provider,
            region_name=None,
            include_team_deployments=False,
        )
        api_key: Final = _resolve_oidc_reference(
            deployment_credentials.api_key
            if deployment_credentials is not None
            else get_secret_str(
                self._get_default_env_variable_name_passthrough_endpoint(custom_llm_provider=custom_llm_provider)
            )
        )
        if not api_key:
            return None
        return _PassThroughCredentials(
            api_key=api_key,
            api_base=deployment_credentials.api_base if deployment_credentials is not None else None,
        )

    def select_watsonx_deployment(
        self,
        request_body: Mapping[str, object],
        query_params: Mapping[str, object],
        endpoint: str,
        preferred_model_group: str | None = None,
    ) -> WatsonxPassThroughSelection:
        return select_watsonx_pass_through_deployment(
            self.llm_router_getter(),
            request_body,
            query_params,
            endpoint,
            with_named_credential,
            preferred_model_group,
        )

    @staticmethod
    def get_watsonx_deployment_auth(deployment: DeploymentTypedDict) -> WatsonxPassThroughAuth:
        effective_params: Final = with_named_credential(_str_keyed(deployment["litellm_params"]))
        api_key, api_base, token, zen_api_key = (
            _get_str_value(effective_params, field) for field in ("api_key", "api_base", "token", "zen_api_key")
        )
        return WatsonxPassThroughAuth(
            api_key=_resolve_oidc_reference(api_key),
            api_base=api_base,
            token=_resolve_oidc_reference(token),
            zen_api_key=_resolve_oidc_reference(zen_api_key),
        )

    def has_credentials(self, custom_llm_provider: str) -> bool:
        if (
            self._get_deployment_credentials(
                custom_llm_provider=custom_llm_provider, region_name=None, include_team_deployments=True
            )
            is not None
        ):
            return True
        env_variable_name: Final = self._get_default_env_variable_name_passthrough_endpoint(
            custom_llm_provider=custom_llm_provider,
        )
        return bool(os.environ.get(env_variable_name))

    def _get_deployment_credentials(
        self,
        custom_llm_provider: str,
        region_name: str | None,
        include_team_deployments: bool,
    ) -> _PassThroughCredentials | None:
        llm_router: Final = self.llm_router_getter()
        if llm_router is None:
            return None
        deployments: Final = llm_router.registry().deployments() or ()
        return next(
            (
                credentials
                for deployment in deployments
                if (include_team_deployments or not _is_team_deployment(deployment))
                and (
                    credentials := self._resolve_matching_deployment_credentials(
                        litellm_params=deployment["litellm_params"],
                        custom_llm_provider=custom_llm_provider,
                        region_name=region_name,
                    )
                )
                is not None
            ),
            None,
        )

    def _resolve_matching_deployment_credentials(
        self,
        litellm_params: LiteLLMParamsTypedDict,
        custom_llm_provider: str,
        region_name: str | None,
    ) -> _PassThroughCredentials | None:
        if litellm_params.get("use_in_pass_through") is not True:
            return None
        if self._get_deployment_provider(litellm_params) != custom_llm_provider:
            return None
        api_key, api_base = self._get_deployment_api_key_and_base(litellm_params)
        deployment_region: Final = self._get_region_name_from_api_base(
            custom_llm_provider=custom_llm_provider,
            api_base=api_base,
        )
        if deployment_region != region_name:
            return None
        return _PassThroughCredentials(api_key=api_key, api_base=api_base) if api_key is not None else None

    def _get_deployment_provider(self, litellm_params: LiteLLMParamsTypedDict) -> str | None:
        provider_model: Final = self._get_deployment_provider_model(litellm_params)
        return provider_model[0] if provider_model is not None else None

    def _get_deployment_provider_model(self, litellm_params: LiteLLMParamsTypedDict) -> tuple[str, str] | None:
        model: Final = litellm_params.get("model")
        if model is None:
            return None
        try:
            provider_model, provider, _, _ = litellm.get_llm_provider(
                model=model,
                custom_llm_provider=litellm_params.get("custom_llm_provider"),
            )
        except litellm.exceptions.BadRequestError:
            return None
        return provider, provider_model

    def get_openai_pricing_deployment_id(self, model: str, called_url: str) -> str | None:
        """
        A pass-through call is never routed, so its deployment is inferred from the upstream model, api base
        and key it used. Deployments that disagree on price leave the call on the cost map
        """
        llm_router: Final = self.llm_router_getter()
        if llm_router is None:
            return None
        provider: Final = litellm.LlmProviders.OPENAI.value
        pass_through_api_key: Final = self._get_sent_api_key(provider)
        if pass_through_api_key is None:
            return None
        default_api_key: Final = get_secret_str(self._get_default_env_variable_name_passthrough_endpoint(provider))
        default_api_base: Final = OpenAIGPTConfig.get_api_base()
        if default_api_base is None:
            return None
        candidates: Final = tuple(
            deployment
            for deployment in (llm_router.registry().deployments() or ())
            if not _is_team_deployment(deployment)
            and self._get_deployment_provider_model(deployment["litellm_params"]) == (provider, model)
            and (credentials := self._get_deployment_api_key_and_base(deployment["litellm_params"]))
            and _locally_resolved(credentials[0] or default_api_key or "") == pass_through_api_key
            and _is_under_api_base(called_url, credentials[1] or default_api_base)
        )
        prices: Final = frozenset(_declared_pricing(deployment) for deployment in candidates)
        if len(prices) != 1 or not next(iter(prices)):
            return None
        return _deployment_id(candidates[0])

    def _get_sent_api_key(self, custom_llm_provider: str) -> str | None:
        try:
            return self.get_credentials(custom_llm_provider=custom_llm_provider, region_name=None)
        except HTTPException:
            return None

    @staticmethod
    def _get_deployment_api_key_and_base(litellm_params: LiteLLMParamsTypedDict) -> tuple[str | None, str | None]:
        credential_name: Final = litellm_params.get("litellm_credential_name")
        credential_values: Final = (
            CredentialAccessor.get_credential_values(credential_name) if credential_name is not None else None
        )
        return (
            _get_str_value(credential_values, "api_key") or litellm_params.get("api_key"),
            _get_str_value(credential_values, "api_base") or litellm_params.get("api_base"),
        )

    def get_vertex_deployment_from_router(
        self, model: str | None
    ) -> tuple[DeploymentTypedDict, VertexPassThroughCredentials] | None:
        """
        Resolve vertex pass-through credentials from the live router deployments flagged ``use_in_pass_through``.

        ``deployment_key_to_vertex_credentials`` is only reachable when the caller names a project and location,
        which WebSocket clients never do, so DB-stored deployments need this lookup to be usable at all.

        With no model to go on, only deployments that agree on a project, a location, and a credential answer:
        guessing between two Vertex projects would mint a token for one and later send the other one's model name
        """
        llm_router: Final = self.llm_router_getter()
        if llm_router is None:
            return None
        resolved: Final = tuple(
            (deployment, credentials)
            for deployment in (llm_router.registry().deployments() or ())
            if (credentials := self._resolve_vertex_deployment_credentials(deployment["litellm_params"])) is not None
        )
        matched: Final = next(
            (
                (deployment, credentials)
                for deployment, credentials in resolved
                if model is not None and self._deployment_matches_model(deployment, model)
            ),
            None,
        )
        if matched is not None:
            return matched
        targets: Final = frozenset(
            (
                credentials.vertex_project,
                credentials.vertex_location,
                _credential_identity(credentials.vertex_credentials),
            )
            for _, credentials in resolved
        )
        if len(targets) != 1:
            return None
        return resolved[0]

    def _resolve_vertex_deployment_credentials(
        self, litellm_params: LiteLLMParamsTypedDict
    ) -> VertexPassThroughCredentials | None:
        if litellm_params.get("use_in_pass_through") is not True:
            return None
        if self._get_deployment_provider(litellm_params) != "vertex_ai":
            return None
        credential_name: Final = litellm_params.get("litellm_credential_name")
        credential_values: Final = (
            CredentialAccessor.get_credential_values(credential_name) if credential_name is not None else None
        )
        vertex_project: Final = _get_str_value(credential_values, "vertex_project") or litellm_params.get(
            "vertex_project"
        )
        vertex_location: Final = _get_str_value(credential_values, "vertex_location") or litellm_params.get(
            "vertex_location"
        )
        stored_credentials: Final = (
            credential_values.get("vertex_credentials") if credential_values is not None else None
        )
        vertex_credentials: Final = (
            stored_credentials if isinstance(stored_credentials, (str, dict)) else None
        ) or litellm_params.get("vertex_credentials")
        if vertex_project is None or vertex_location is None:
            return None
        return VertexPassThroughCredentials(
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            vertex_credentials=vertex_credentials,
        )

    @staticmethod
    def _deployment_matches_model(deployment: DeploymentTypedDict, model: str) -> bool:
        upstream_model: Final = deployment["litellm_params"].get("model")
        return model in (
            deployment.get("model_name"),
            upstream_model,
            upstream_model.split("/", 1)[-1] if upstream_model is not None else None,
        )

    def _get_vertex_env_vars(self) -> VertexPassThroughCredentials:
        """
        Helper to get vertex pass through config from environment variables

        The following environment variables are used:
        - DEFAULT_VERTEXAI_PROJECT (project id)
        - DEFAULT_VERTEXAI_LOCATION (location)
        - DEFAULT_GOOGLE_APPLICATION_CREDENTIALS (path to credentials file)
        """
        return VertexPassThroughCredentials(
            vertex_project=get_secret_str("DEFAULT_VERTEXAI_PROJECT"),
            vertex_location=get_secret_str("DEFAULT_VERTEXAI_LOCATION"),
            vertex_credentials=get_secret_str("DEFAULT_GOOGLE_APPLICATION_CREDENTIALS"),
        )

    def set_default_vertex_config(self, config: dict | None = None):
        """Sets vertex configuration from provided config and/or environment variables

        Args:
            config (Optional[dict]): Configuration dictionary
            Example: {
                "vertex_project": "my-project-123",
                "vertex_location": "us-central1",
                "vertex_credentials": "os.environ/GOOGLE_CREDS"
            }
        """
        # Initialize config dictionary if None
        if config is None:
            self.default_vertex_config = self._get_vertex_env_vars()
            return

        if isinstance(config, dict):
            for key, value in config.items():
                if isinstance(value, str) and value.startswith("os.environ/"):
                    config[key] = get_secret_str(value)

        self.default_vertex_config = VertexPassThroughCredentials(**config)

    def add_vertex_credentials(
        self,
        project_id: str,
        location: str,
        vertex_credentials: VERTEX_CREDENTIALS_TYPES | None,
    ):
        """
        Add the vertex credentials for the given project-id, location
        """

        deployment_key: Final = self._get_deployment_key(
            project_id=project_id,
            location=location,
        )
        if deployment_key is None:
            verbose_router_logger.debug("No deployment key found for project-id, location")
            return
        vertex_pass_through_credentials: Final = VertexPassThroughCredentials(
            vertex_project=project_id,
            vertex_location=location,
            vertex_credentials=vertex_credentials,
        )
        self.deployment_key_to_vertex_credentials[deployment_key] = vertex_pass_through_credentials

    def _get_deployment_key(self, project_id: str | None, location: str | None) -> str | None:
        """
        Get the deployment key for the given project-id, location
        """
        if project_id is None or location is None:
            return None
        return f"{project_id}-{location}"

    def get_vertex_credentials(
        self, project_id: str | None, location: str | None
    ) -> VertexPassThroughCredentials | None:
        """
        Get the vertex credentials for the given project-id, location
        """
        deployment_key: Final = self._get_deployment_key(
            project_id=project_id,
            location=location,
        )

        if deployment_key is None:
            return self.default_vertex_config
        if deployment_key in self.deployment_key_to_vertex_credentials:
            return self.deployment_key_to_vertex_credentials[deployment_key]
        else:
            return self.default_vertex_config

    async def get_vertex_interaction_credentials(
        self, project_id: str | None, location: str | None, team_id: str | None
    ) -> VertexPassThroughCredentials | VertexCooldown | None:
        router: Final = self.llm_router_getter()
        if router is None or not project_id or not location:
            return self.default_vertex_config
        registry: Final = router.registry()
        candidates: Final = tuple(
            (deployment_id, row["model_name"], credentials)
            for row in registry.deployments() or ()
            if registry.includes(row, team_id=team_id)
            and (deployment_id := _unpaused_deployment_id(row)) is not None
            and (credentials := self._resolve_vertex_deployment_credentials(row["litellm_params"])) is not None
            and credentials.vertex_project == project_id
            and credentials.vertex_location == location
        )
        if not candidates:
            return self.default_vertex_config
        health: Final = router.health()
        settings: Final = router.settings()
        groups: Final = settings.background_health_check_model_groups
        unhealthy: Final = (
            await health.health_checks.async_get_unhealthy_deployment_ids()
            if settings.enable_health_check_routing and (settings.allowed_fails_policy is None or groups is not None)
            else frozenset[str]()
        )
        healthy: Final = tuple(
            candidate
            for candidate in candidates
            if candidate[0] not in unhealthy or (groups is not None and candidate[1] not in groups)
        )
        eligible: Final = healthy or candidates
        ids: Final = tuple(key for key, _, _ in eligible)
        cooling: Final = await health.cooldowns.async_get_active_cooldowns(ids, parent_otel_span=None)
        unavailable: Final = frozenset(key for key, _ in cooling)
        for key, _, credentials in eligible:
            if key not in unavailable:
                return credentials
        default: Final = self.default_vertex_config
        if default and default.vertex_project == project_id and default.vertex_location in (None, location):
            return default
        earliest: Final = min(entry["timestamp"] + entry["cooldown_time"] for _, entry in cooling)
        return VertexCooldown(max(1.0, earliest - time.time()))

    def _get_region_name_from_api_base(
        self,
        custom_llm_provider: str,
        api_base: str | None,
    ) -> str | None:
        """
        Get the region name from the API base.

        Each provider might have a different way of specifying the region in the API base - this is where you can use conditional logic to handle that.
        """
        if custom_llm_provider == "assemblyai":
            if api_base and "eu" in api_base:
                return "eu"
        return None

    @staticmethod
    def _get_default_env_variable_name_passthrough_endpoint(
        custom_llm_provider: str,
    ) -> str:
        return f"{custom_llm_provider.upper()}_API_KEY"
