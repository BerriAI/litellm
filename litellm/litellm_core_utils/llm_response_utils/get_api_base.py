from typing import Final

from typing_extensions import TypedDict

import litellm
from litellm import verbose_logger
from litellm.exceptions import BadRequestError

from ...litellm_core_utils.core_helpers import json_contains, keyword_arguments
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


def configured_api_base(params: LiteLLM_Params) -> str | None:
    if params.api_base:
        return params.api_base
    extra_params: Final = params.model_extra
    base_url_alias: Final = extra_params.get("base_url") if extra_params is not None else None
    return base_url_alias if isinstance(base_url_alias, str) and base_url_alias else params.api_base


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


def deployment_params(model: str, optional_params: object) -> LiteLLM_Params | None:
    try:
        if isinstance(optional_params, LiteLLM_Params):
            return optional_params
        if json_contains(optional_params, "model"):
            return LiteLLM_Params.model_validate(
                _LiteLLMParamsFields(**keyword_arguments(optional_params, LiteLLM_Params))
            )
        return LiteLLM_Params(model=model, **keyword_arguments(optional_params, LiteLLM_Params))
    except Exception:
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

    _optional_params: Final = deployment_params(model, optional_params)
    if _optional_params is None:
        return None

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
