import asyncio
import os
import re
from collections.abc import Callable, Mapping
from functools import partial
from types import MappingProxyType
from typing import Final, Literal
from urllib.parse import urlparse

import httpx

import litellm
from litellm.litellm_core_utils.core_helpers import SupportsGet
from litellm.llms.azure.common_utils import has_explicit_azure_entra_credentials, str_param
from litellm.llms.base_llm.base_utils import BaseLLMModelInfo, BaseTokenCounter
from litellm.llms.openai.chat.gpt_reasoning_transformation import OpenAIGPT5Config
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.router import GenericLiteLLMParams

AzureAIApiKeyHeader = Literal["Authorization", "api-key", "Api-Key", "Ocp-Apim-Subscription-Key"]
FOUNDRY_HOST_SUFFIX: Final = ".services.ai.azure.com"
AZURE_OPENAI_V1_HOST_SUFFIXES: Final = (FOUNDRY_HOST_SUFFIX, ".openai.azure.com")


def is_foundry_model_inference_base(api_base: str) -> bool:
    parsed: Final = urlparse(api_base)
    host: Final = parsed.hostname
    if host is None or not host.endswith(FOUNDRY_HOST_SUFFIX):
        return False
    return "/openai/deployments" not in parsed.path


def is_azure_openai_v1_host(api_base: str | None) -> bool:
    host: Final = urlparse(api_base).hostname if api_base else None
    return host is not None and host.endswith(AZURE_OPENAI_V1_HOST_SUFFIXES)


def api_key_header_for_base(api_base: str | None) -> AzureAIApiKeyHeader:
    return "api-key" if is_azure_openai_v1_host(api_base) else "Authorization"


def get_azure_ai_entra_token(litellm_params: Mapping[str, object] | None = None) -> str | None:
    """
    Resolve an Entra ID / OAuth access token for an Azure AI Foundry deployment.

    Accepts the same credential set as the `azure` provider: service principal
    (`tenant_id` / `client_id` / `client_secret`), a pre-fetched `azure_ad_token`, an OIDC
    federated token, username/password, or `DefaultAzureCredential` / managed identity.
    """
    from litellm.llms.azure.common_utils import get_azure_ad_token

    params = GenericLiteLLMParams.model_validate(litellm_params) if litellm_params else GenericLiteLLMParams()

    return get_azure_ad_token(params)


AZURE_AI_AGENTS_SCOPE: Final = "https://ai.azure.com/.default"
AZURE_OPENAI_RESOURCE_HOST_SUFFIXES: Final = (".openai.azure.com", ".cognitiveservices.azure.com")
FOUNDRY_PROJECT_PATH_PREFIX: Final = ("api", "projects")
OPENAI_V1_PATH: Final = ("openai", "v1")
CHAT_COMPLETIONS_PATH: Final = ("chat", "completions")
_OPENAI_V1_ROUTES: Final = (CHAT_COMPLETIONS_PATH, ("responses",), ("responses", "compact"))
FOUNDRY_PROJECT_NEXT_SEGMENTS: Final = ((), ("openai",), ("models",), ("v1",))
FOUNDRY_ROUTE_SUFFIX: Final = re.compile(r"(/api/projects/[^/]+)?(/openai/v1|/openai|/models|/v1)?$")


def is_azure_openai_host(api_base: str) -> bool:
    host: Final = urlparse(api_base).hostname
    return host is not None and host.endswith((*AZURE_OPENAI_V1_HOST_SUFFIXES, *AZURE_OPENAI_RESOURCE_HOST_SUFFIXES))


def is_openai_v1_resource_base(base_url: httpx.URL) -> bool:
    path: Final = base_url.path.rstrip("/")
    if path == "/openai":
        return base_url.host.endswith((*AZURE_OPENAI_V1_HOST_SUFFIXES, *AZURE_OPENAI_RESOURCE_HOST_SUFFIXES))
    return path == "" and base_url.host.endswith(AZURE_OPENAI_RESOURCE_HOST_SUFFIXES)


def _path_segments(base_url: httpx.URL) -> tuple[str, ...]:
    return tuple(segment for segment in base_url.path.split("/") if segment)


def foundry_project_root(base_url: httpx.URL) -> tuple[str, ...]:
    segments: Final = _path_segments(base_url)
    project_ends: Final = (
        index + 3
        for index in range(len(segments) - 2)
        if segments[index : index + 2] == FOUNDRY_PROJECT_PATH_PREFIX
        and segments[index + 3 : index + 4] in FOUNDRY_PROJECT_NEXT_SEGMENTS
    )
    project_end: Final = next(project_ends, None)
    return () if project_end is None else segments[:project_end]


def without_api_version(base_url: httpx.URL) -> httpx.QueryParams:
    return base_url.params.remove("api-version")


def foundry_v1_root(base_url: httpx.URL) -> tuple[str, ...] | None:
    project_root: Final = foundry_project_root(base_url)
    if project_root:
        return (*project_root, *OPENAI_V1_PATH)
    segments: Final = _path_segments(base_url)
    route_free: Final = next(
        (segments[: -len(route)] for route in _OPENAI_V1_ROUTES if segments[-len(route) :] == route), segments
    )
    return route_free if route_free[-2:] == OPENAI_V1_PATH else None


def foundry_resource_path(base_url: httpx.URL) -> str:
    return FOUNDRY_ROUTE_SUFFIX.sub("", base_url.path.rstrip("/"))


def _server_scope_off_azure_hosts(api_base: str | None) -> str | None:
    """Foundry project URLs on Azure hosts accept only the https://ai.azure.com audience, whatever AZURE_SCOPE says."""
    server_scope: Final = os.getenv("AZURE_SCOPE")
    return None if not server_scope or (api_base is not None and is_azure_openai_host(api_base)) else server_scope


def with_foundry_project_scope(params: GenericLiteLLMParams, api_base: str | None) -> GenericLiteLLMParams:
    if api_base is None or not foundry_project_root(httpx.URL(api_base)):
        return params
    server_scope: Final = _server_scope_off_azure_hosts(api_base)
    return params.model_copy(update={"azure_scope": params.azure_scope or server_scope or AZURE_AI_AGENTS_SCOPE})


def with_foundry_agent_scope(params: GenericLiteLLMParams, api_base: str | None) -> GenericLiteLLMParams:
    """For an agent's own login. A server AZURE_SCOPE set for Azure OpenAI gets a token Foundry agents refuse."""
    server_scope: Final = _server_scope_off_azure_hosts(api_base)
    usable_scope: Final = server_scope if server_scope and "cognitiveservices." not in server_scope.lower() else None
    return params.model_copy(update={"azure_scope": params.azure_scope or usable_scope or AZURE_AI_AGENTS_SCOPE})


AZURE_ENTRA_CREDENTIAL_PARAM_KEYS: Final = frozenset({"azure_ad_token", "client_secret", "azure_password"})
AZURE_ENTRA_LITELLM_PARAM_KEYS: Final = AZURE_ENTRA_CREDENTIAL_PARAM_KEYS | frozenset(
    {"tenant_id", "client_id", "azure_username", "azure_scope"}
)
AZURE_DEFAULT_SCOPE: Final = "https://cognitiveservices.azure.com/.default"
_AZURE_ENTRA_ENVIRONMENT_VARIABLES: Final = MappingProxyType(
    {
        "tenant_id": "AZURE_TENANT_ID",
        "client_id": "AZURE_CLIENT_ID",
        "client_secret": "AZURE_CLIENT_SECRET",
        "azure_username": "AZURE_USERNAME",
        "azure_password": "AZURE_PASSWORD",
        "azure_ad_token": "AZURE_AD_TOKEN",
    }
)


def azure_entra_environment_defaults() -> Mapping[str, object]:
    return MappingProxyType(
        {
            **{key: os.getenv(variable) for key, variable in _AZURE_ENTRA_ENVIRONMENT_VARIABLES.items()},
            "azure_scope": os.getenv("AZURE_SCOPE", AZURE_DEFAULT_SCOPE),
        }
    )


AZURE_ENTRA_CREDENTIAL_HELP: Final = (
    "Set `tenant_id` + `client_id` + `client_secret`, `azure_ad_token` (an `oidc/` token also needs "
    "`tenant_id` + `client_id`), or `client_id` + `azure_username` + `azure_password` in the agent's `litellm_params`"
)


def has_azure_entra_params(litellm_params: Mapping[str, object] | None) -> bool:
    if not litellm_params:
        return False
    return any(litellm_params.get(key) for key in AZURE_ENTRA_CREDENTIAL_PARAM_KEYS)


def _resolve_config_secret(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return get_secret_str(value) if value.startswith("os.environ/") else value


def _agent_entra_token(provider: Callable[[], str], model: str) -> str:
    from litellm.llms.azure.common_utils import EntraRejectionError, entra_token

    try:
        return entra_token(provider)
    except EntraRejectionError as rejection:
        raise litellm.AuthenticationError(
            message=rejection.message, llm_provider="azure_ai", model=model
        ) from rejection


def get_azure_ai_agent_entra_token(litellm_params: Mapping[str, object]) -> str:
    """Mints the Entra bearer from the agent's own litellm_params, never from process-wide AZURE_* env vars."""
    from litellm.llms.azure.common_utils import (
        get_azure_ad_token_from_entra_id,
        get_azure_ad_token_from_oidc,
        get_azure_ad_token_from_username_password,
    )

    resolved: Final = MappingProxyType(
        {key: _resolve_config_secret(litellm_params.get(key)) for key in AZURE_ENTRA_LITELLM_PARAM_KEYS}
    )
    scope: Final = resolved["azure_scope"] or AZURE_AI_AGENTS_SCOPE
    tenant_id: Final = resolved["tenant_id"]
    client_id: Final = resolved["client_id"]
    client_secret: Final = resolved["client_secret"]
    azure_username: Final = resolved["azure_username"]
    azure_password: Final = resolved["azure_password"]
    azure_ad_token: Final = resolved["azure_ad_token"]
    model: Final = str(litellm_params.get("model") or "")
    if tenant_id and client_id and client_secret:
        return _agent_entra_token(
            get_azure_ad_token_from_entra_id(
                tenant_id=tenant_id, client_id=client_id, client_secret=client_secret, scope=scope
            ),
            model,
        )
    if client_id and azure_username and azure_password:
        return _agent_entra_token(
            get_azure_ad_token_from_username_password(
                client_id=client_id, azure_username=azure_username, azure_password=azure_password, scope=scope
            ),
            model,
        )
    federated: Final = azure_ad_token is not None and azure_ad_token.startswith("oidc/")
    if azure_ad_token and federated and tenant_id and client_id:
        return _agent_entra_token(
            partial(
                get_azure_ad_token_from_oidc,
                azure_ad_token=azure_ad_token,
                azure_client_id=client_id,
                azure_tenant_id=tenant_id,
                scope=scope,
            ),
            model,
        )
    if azure_ad_token and not federated:
        return azure_ad_token
    raise ValueError(f"Azure AI agent Entra ID credentials did not resolve to a token. {AZURE_ENTRA_CREDENTIAL_HELP}")


async def resolve_azure_ai_agent_auth_header(litellm_params: Mapping[str, object]) -> Mapping[str, str]:
    token: Final = await asyncio.to_thread(get_azure_ai_agent_entra_token, litellm_params)
    return MappingProxyType({"Authorization": f"Bearer {token}"})


def agent_own_azure_ad_token(params: SupportsGet) -> str | None:
    """
    The bearer for an agent that logs in with `azure_ad_token`, so the server's AZURE_* env vars cannot replace it.
    None when the agent has no token, or has a provider or service principal that already wins.
    """
    token: Final = str_param(params, "azure_ad_token")
    tenant_id: Final = str_param(params, "tenant_id")
    client_id: Final = str_param(params, "client_id")
    if not token or params.get("azure_ad_token_provider") is not None:
        return None
    if tenant_id and client_id and str_param(params, "client_secret"):
        return None
    if not token.startswith("oidc/"):
        return token
    if not (tenant_id and client_id):
        return None
    from litellm.llms.azure.common_utils import get_azure_ad_token_from_oidc

    return get_azure_ad_token_from_oidc(
        azure_ad_token=token,
        azure_client_id=client_id,
        azure_tenant_id=tenant_id,
        scope=str_param(params, "azure_scope") or AZURE_AI_AGENTS_SCOPE,
    )


def get_azure_ai_auth_headers(
    api_key: str | None,
    litellm_params: Mapping[str, object] | None = None,
    api_key_header: AzureAIApiKeyHeader = "Authorization",
    api_key_env_var: str = "AZURE_AI_API_KEY",
) -> Mapping[str, str]:
    """
    Build the auth headers for an Azure AI Foundry route.

    Prefers the API key when one is configured, and otherwise falls back to Entra ID / OAuth,
    sending the access token as a bearer token.
    """
    if api_key:
        return {api_key_header: f"Bearer {api_key}" if api_key_header == "Authorization" else api_key}

    azure_ad_token = get_azure_ai_entra_token(litellm_params=litellm_params)
    if azure_ad_token:
        return {"Authorization": f"Bearer {azure_ad_token}"}

    raise ValueError(
        f"Missing Azure AI credentials - set an API key (`api_key` or {api_key_env_var}), or Entra ID / OAuth "
        "credentials (`tenant_id` + `client_id` + `client_secret`, `azure_ad_token`, an OIDC token, or a managed "
        "identity with `litellm.enable_azure_ad_token_refresh = True`)"
    )


AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY: Final = "azure_model_router_selected_model"


FOUNDRY_CLASSIC_AGENT_ID_PREFIX: Final = "asst_"


def is_foundry_project_agent(model: str | None) -> bool:
    if model is None or AzureFoundryModelInfo.get_azure_ai_route(model) != "agents":
        return False
    return not model.split("agents/", 1)[1].startswith(FOUNDRY_CLASSIC_AGENT_ID_PREFIX)


def _serves_openai_v1(api_base: str) -> bool:
    return is_azure_openai_v1_host(api_base) or bool(foundry_project_root(httpx.URL(api_base)))


def azure_ai_supports_native_responses(model: str | None, api_base: str | None) -> bool:
    resolved_base: Final = AzureFoundryModelInfo.get_api_base(api_base)
    if resolved_base is not None and not _serves_openai_v1(resolved_base):
        return False
    if model is None:
        return True
    if "claude" in model.lower():
        return False
    return AzureFoundryModelInfo.get_azure_ai_route(model) == "default"


def _is_foundry_v1_base(api_base: str) -> bool:
    base_url: Final = httpx.URL(api_base)
    if not base_url.host.endswith(FOUNDRY_HOST_SUFFIX):
        return False
    return bool(foundry_project_root(base_url)) or foundry_v1_root(base_url) is not None


def is_foundry_v1_model_router(model: str | None, api_base: str | None) -> bool:
    resolved_base: Final = AzureFoundryModelInfo.get_api_base(api_base)
    if model is None or resolved_base is None or not _is_foundry_v1_base(resolved_base):
        return False
    return AzureFoundryModelInfo.get_azure_ai_route(model) == "model_router"


def foundry_chat_rejects_function_tools_while_reasoning(
    model: str, reasoning_effort: str | Mapping[str, object] | None
) -> bool:
    if reasoning_effort is None:
        return OpenAIGPT5Config.is_model_gpt_6_plus_model(model)
    return OpenAIGPT5Config.is_model_gpt_5_6_plus_model(model)


class AzureFoundryModelInfo(BaseLLMModelInfo):
    """Model info for Azure AI / Azure Foundry models."""

    def __init__(self, model: str | None = None):
        self._model = model

    @staticmethod
    def get_azure_ai_route(model: str) -> Literal["agents", "model_router", "default"]:
        """
        Get the Azure AI route for the given model.

        Similar to BedrockModelInfo.get_bedrock_route().

        Supported routes:
        - agents: azure_ai/agents/<agent_id>
        - model_router: azure_ai/model_router/<actual-model-name> or models with "model-router"/"model_router" in name
        - default: standard models
        """
        if "agents/" in model:
            return "agents"
        # Detect model router by prefix (model_router/<name>) or by name containing "model-router"/"model_router"
        model_lower: Final = model.lower()
        if (
            "model_router/" in model_lower
            or "model-router/" in model_lower
            or "model-router" in model_lower
            or "model_router" in model_lower
        ):
            return "model_router"
        return "default"

    @staticmethod
    def get_model_router_selected_model(hidden_params: Mapping[str, object] | None) -> str | None:
        """The model Azure Model Router actually served, stamped by ``AzureModelRouterConfig``.

        Reading this beats re-deriving the route from a model string: the stamp is set on the
        code path that was actually taken, so it holds no matter what the caller named the model.
        """
        if not hidden_params:
            return None
        selected: Final = hidden_params.get(AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY)
        if isinstance(selected, str) and selected:
            return selected
        return None

    @staticmethod
    def is_model_router_call(
        model: str | None = None,
        hidden_params: Mapping[str, object] | None = None,
    ) -> bool:
        """Whether a request went down the Azure Model Router route.

        Prefers the response stamp, then the deployment's litellm model path, and only then the
        caller-supplied name. The last two go through ``get_azure_ai_route`` so the model-router
        name heuristic lives in exactly one place.
        """
        if AzureFoundryModelInfo.get_model_router_selected_model(hidden_params) is not None:
            return True
        deployment_model: Final = (
            hidden_params.get("litellm_model_name") or hidden_params.get("model") if hidden_params is not None else None
        )
        return any(
            isinstance(candidate, str) and AzureFoundryModelInfo.get_azure_ai_route(candidate) == "model_router"
            for candidate in (deployment_model, model)
        )

    @staticmethod
    def get_api_base(api_base: str | None = None) -> str | None:
        return api_base or litellm.api_base or get_secret_str("AZURE_AI_API_BASE")

    @staticmethod
    def get_api_key(
        api_key: str | None = None,
        litellm_params: SupportsGet | None = None,
    ) -> str | None:
        if api_key:
            return api_key
        if has_explicit_azure_entra_credentials(litellm_params):
            return None
        return litellm.api_key or get_secret_str("AZURE_AI_API_KEY")

    @staticmethod
    def get_api_version(api_version: str | None = None) -> str | None:
        return api_version or litellm.api_version or get_secret_str("AZURE_API_VERSION")

    @property
    def api_version(self) -> str | None:
        return AzureFoundryModelInfo.get_api_version()

    def get_token_counter(self) -> BaseTokenCounter | None:
        """
        Factory method to create a token counter for Azure AI.

        Returns:
            AzureAIAnthropicTokenCounter for Claude models, None otherwise.
        """
        # Only return token counter for Claude models
        if self._model and "claude" in self._model.lower():
            from litellm.llms.azure_ai.anthropic.count_tokens.token_counter import (
                AzureAIAnthropicTokenCounter,
            )

            return AzureAIAnthropicTokenCounter()
        return None

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        """
        Returns a list of models supported by Azure AI.

        Azure AI doesn't have a standard model listing endpoint,
        so this returns an empty list.
        """
        return []

    #########################################################
    # Not implemented methods
    #########################################################

    @staticmethod
    def strip_model_router_prefix(model: str) -> str:
        """
        Strip the model_router prefix from model name.

        Examples:
        - "model_router/gpt-4o" -> "gpt-4o"
        - "model-router/gpt-4o" -> "gpt-4o"
        - "gpt-4o" -> "gpt-4o"

        Args:
            model: Model name potentially with model_router prefix

        Returns:
            Model name without the prefix
        """
        if "model_router/" in model:
            return model.split("model_router/", 1)[1]
        if "model-router/" in model:
            return model.split("model-router/", 1)[1]
        return model

    @staticmethod
    def get_base_model(model: str) -> str:
        """
        Get the base model name, stripping any Azure AI routing prefixes.

        Args:
            model: Model name potentially with routing prefixes

        Returns:
            Base model name
        """
        # Strip model_router prefix if present
        model = AzureFoundryModelInfo.strip_model_router_prefix(model)
        return model

    @staticmethod
    def get_azure_ai_config_for_model(model: str):
        """
        Get the appropriate Azure AI config class for the given model.

        Routes to specialized configs based on model type:
        - Model Router: AzureModelRouterConfig
        - Claude models: AzureAnthropicConfig
        - Default: AzureAIStudioConfig

        Args:
            model: The model name

        Returns:
            The appropriate config instance
        """
        azure_ai_route: Final = AzureFoundryModelInfo.get_azure_ai_route(model)

        if azure_ai_route == "model_router":
            from litellm.llms.azure_ai.azure_model_router.transformation import (
                AzureModelRouterConfig,
            )

            return AzureModelRouterConfig()
        elif "claude" in model.lower():
            from litellm.llms.azure_ai.anthropic.transformation import (
                AzureAnthropicConfig,
            )

            return AzureAnthropicConfig()
        else:
            from litellm.llms.azure_ai.chat.transformation import AzureAIStudioConfig

            return AzureAIStudioConfig()

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        """Azure Foundry sends api key in query params"""
        raise NotImplementedError("Azure Foundry does not support environment validation")
