from collections.abc import Mapping
from typing import Final, NamedTuple

from typing_extensions import TypedDict

import litellm
from litellm import verbose_logger
from litellm.exceptions import BadRequestError

from ...litellm_core_utils.core_helpers import json_contains, keyword_arguments
from ...litellm_core_utils.credential_accessor import CredentialAccessor
from ...litellm_core_utils.get_llm_provider_logic import (
    declared_authenticating_provider,
    get_llm_provider,
)
from ...types.router import LiteLLM_Params


class _LiteLLMParamsFields(TypedDict, total=False, extra_items=object):
    pass


def _github_app_api_base(params: LiteLLM_Params) -> str | None:
    from litellm.llms.github_copilot.app_auth import app_config

    try:
        github_app: Final = app_config(params)
    except BadRequestError:
        return None
    return github_app.api_base if github_app is not None else None


def api_base_or_base_url(params: Mapping[str, object]) -> str | None:
    return next(
        (host for host in (params.get("api_base"), params.get("base_url")) if isinstance(host, str) and host), None
    )


def with_base_url_as_api_base(params: Mapping[str, object]) -> Mapping[str, object]:
    host: Final = api_base_or_base_url(params)
    return params if host is None else {**params, "api_base": host}


def configured_api_base(params: LiteLLM_Params) -> str | None:
    if params.api_base:
        return params.api_base
    extra_params: Final = params.model_extra
    base_url_alias: Final = extra_params.get("base_url") if extra_params is not None else None
    return base_url_alias if isinstance(base_url_alias, str) and base_url_alias else params.api_base


class ModelServer(NamedTuple):
    api_base: str | None = None
    api_key: str | None = None


def deployment_server(litellm_params: Mapping[str, object]) -> ModelServer:
    """The server a deployment is served from and its key, or neither when it names no server of its own.
    A stored credential the deployment names fills in whichever of the two it leaves unset."""
    named: Final = litellm_params.get("litellm_credential_name")
    credential: Final = CredentialAccessor.get_credential_values(named) if isinstance(named, str) else {}
    api_base: Final = (
        litellm_params.get("api_base")
        or litellm_params.get("base_url")
        or credential.get("api_base")
        or credential.get("base_url")
    )
    api_key: Final = litellm_params.get("api_key") or credential.get("api_key")
    if not isinstance(api_base, str) or not api_base:
        return ModelServer()
    return ModelServer(api_base, api_key if isinstance(api_key, str) else None)


def _api_base_without_login(provider: str) -> str | None:
    if provider == "github_copilot":
        return litellm.GithubCopilotConfig().api_base_without_login()
    if provider == "chatgpt":
        return litellm.ChatGPTConfig().api_base_without_login()
    return None


def _provider_default_api_base(model: str, custom_llm_provider: str | None, stream: bool) -> str | None:
    if custom_llm_provider == "gemini":
        action: Final = "streamGenerateContent" if stream else "generateContent"
        return f"https://generativelanguage.googleapis.com/v1beta/models/{model}:{action}"
    if custom_llm_provider == "openai":
        return "https://api.openai.com"
    return None


def get_api_base(model: str, optional_params: object) -> str | None:
    """
    Returns the api base used for calling the model.

    Parameters:
    - model: str - the model passed to litellm.completion()
    - optional_params - the 'litellm_params' in router.completion *OR* additional params passed to litellm.completion - eg. api_base, api_key, etc. See `LiteLLM_Params` - https://github.com/BerriAI/litellm/blob/f09e6ba98d65e035a79f73bc069145002ceafd36/litellm/router.py#L67

    Returns:
    - string (api_base) or None

    Example:
    ```
    from litellm import get_api_base

    get_api_base(model="gemini/gemini-pro")
    ```
    """

    try:
        if isinstance(optional_params, LiteLLM_Params):
            _optional_params = optional_params
        elif json_contains(optional_params, "model"):
            _optional_params = LiteLLM_Params.model_validate(
                _LiteLLMParamsFields(**keyword_arguments(optional_params, LiteLLM_Params))
            )
        else:  # prevent needing to copy and pop the dict
            _optional_params = LiteLLM_Params(
                model=model, **keyword_arguments(optional_params, LiteLLM_Params)
            )  # convert to pydantic object
    except Exception:
        return None
    # get llm provider

    if litellm.model_alias_map and model in litellm.model_alias_map:
        model = litellm.model_alias_map[model]
    declared: Final = declared_authenticating_provider(model, _optional_params.custom_llm_provider)
    github_app_api_base: Final = _github_app_api_base(_optional_params) if declared == "github_copilot" else None
    if github_app_api_base is not None:
        return github_app_api_base
    deployment_api_base: Final = configured_api_base(_optional_params)
    if deployment_api_base is not None:
        return deployment_api_base

    if declared is not None:
        return _api_base_without_login(declared)
    try:
        (
            model,
            custom_llm_provider,
            dynamic_api_key,
            dynamic_api_base,
        ) = get_llm_provider(
            model=model,
            custom_llm_provider=_optional_params.custom_llm_provider,
            api_base=_optional_params.api_base,
            api_key=_optional_params.api_key,
        )
    except Exception as e:
        verbose_logger.debug("Error occurred in getting api base - %s", e)
        custom_llm_provider = None
        dynamic_api_base = None

    if dynamic_api_base is not None:
        return dynamic_api_base

    stream: Final[bool] = getattr(optional_params, "stream", False)

    if _optional_params.vertex_location is not None and _optional_params.vertex_project is not None:
        from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
        from litellm.types.llms.vertex_ai import VertexPartnerProvider

        if "claude" in model:
            _api_base = VertexBase.create_vertex_url(
                vertex_location=_optional_params.vertex_location,
                vertex_project=_optional_params.vertex_project,
                model=model,
                stream=stream,
                partner=VertexPartnerProvider.claude,
            )
        else:
            if stream:
                _api_base = f"{_optional_params.vertex_location}-aiplatform.googleapis.com/v1/projects/{_optional_params.vertex_project}/locations/{_optional_params.vertex_location}/publishers/google/models/{model}:streamGenerateContent"
            else:
                _api_base = f"{_optional_params.vertex_location}-aiplatform.googleapis.com/v1/projects/{_optional_params.vertex_project}/locations/{_optional_params.vertex_location}/publishers/google/models/{model}:generateContent"
        return _api_base

    return _provider_default_api_base(model, custom_llm_provider, stream)
