from collections.abc import Awaitable, Callable, Mapping
from typing import Final, cast

import httpx
from pydantic import TypeAdapter

import litellm
from litellm import verbose_logger
from litellm.caching import InMemoryCache
from litellm.litellm_core_utils.core_helpers import subscript
from litellm.litellm_core_utils.prompt_templates import factory as ptf
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues
from litellm.types.llms.watsonx import WatsonXAPIParams, WatsonXCredentials


class WatsonXAIError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        headers: dict | httpx.Headers | None = None,
    ):
        super().__init__(status_code=status_code, message=message, headers=headers)


iam_token_cache: Final = InMemoryCache()
_IAM_TOKEN_RESPONSE: Final = TypeAdapter(object)


def _ttl_with_buffer(expires_in: object) -> float:
    if isinstance(expires_in, (int, float)):
        return expires_in - 10
    raise TypeError(f"unsupported operand type(s) for -: '{type(expires_in).__name__}' and 'int'")


def get_watsonx_iam_url():
    return get_secret_str("WATSONX_IAM_URL") or "https://iam.cloud.ibm.com/identity/token"


def generate_iam_token(api_key: str | None = None, **params: object) -> str:
    result: object = iam_token_cache.get_cache(api_key)

    if result is None:
        headers: Final[dict[str, str]] = {}
        headers["Content-Type"] = "application/x-www-form-urlencoded"
        if api_key is None:
            api_key = (
                get_secret_str("WX_API_KEY")
                or get_secret_str("WATSONX_API_KEY")
                or get_secret_str("WATSONX_APIKEY")
                or get_secret_str("WATSONX_ZENAPIKEY")
            )
        if api_key is None:
            raise ValueError("API key is required")
        headers["Accept"] = "application/json"
        data: Final = {
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
            "apikey": api_key,
        }
        iam_token_url: Final = get_watsonx_iam_url()
        verbose_logger.debug(
            "calling ibm `/identity/token` to retrieve IAM token.\nURL=%s\nheaders=%s\ndata=%s",
            iam_token_url,
            headers,
            data,
        )
        response: Final = litellm.module_level_client.post(url=iam_token_url, data=data, headers=headers)
        response.raise_for_status()
        json_data: Final = _IAM_TOKEN_RESPONSE.validate_python(response.json())

        result = subscript(json_data, "access_token")
        iam_token_cache.set_cache(
            key=api_key,
            value=result,
            ttl=_ttl_with_buffer(subscript(json_data, "expires_in")),
        )

    return cast(str, result)


def generate_watsonx_token(api_key: str | None, token: str | None) -> str:
    if token is not None:
        return token
    token = generate_iam_token(api_key)
    return token


_generate_watsonx_token = generate_watsonx_token

_HOST_API_KEY_ENV_VARS: Final = ("WX_API_KEY", "WATSONX_API_KEY", "WATSONX_APIKEY", "WATSONX_ZENAPIKEY")


def reject_url_param(params: Mapping[str, object]) -> None:
    if params.get("url") is not None:
        raise WatsonXAIError(
            status_code=400,
            message="Error: watsonx does not take its endpoint from 'url'. Pass it as 'api_base=' or set WATSONX_URL.",
        )


def optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _is_host_api_key(api_key: str | None) -> bool:
    return not api_key or api_key in frozenset(get_secret_str(name) for name in _HOST_API_KEY_ENV_VARS)


def watsonx_authorization_header(token: str | None, zen_api_key: str | None, api_key: str | None) -> str:
    if token:
        return f"Bearer {token}"
    if zen_api_key:
        return f"ZenApiKey {zen_api_key}"
    if not _is_host_api_key(api_key):
        return f"Bearer {generate_watsonx_token(api_key=api_key, token=None)}"
    env_token: Final = get_secret_str("WATSONX_TOKEN")
    if env_token:
        return f"Bearer {env_token}"
    env_zen_api_key: Final = get_secret_str("WATSONX_ZENAPIKEY")
    if env_zen_api_key:
        return f"ZenApiKey {env_zen_api_key}"
    return f"Bearer {generate_watsonx_token(api_key=api_key, token=None)}"


def get_api_params(params: dict, model: str | None = None) -> WatsonXAPIParams:
    """
    Find watsonx.ai credentials in the params or environment variables and return the headers for authentication.
    """
    # Load auth variables from params
    project_id = params.pop(
        "project_id", params.pop("watsonx_project", None)
    )  # watsonx.ai project_id - allow 'watsonx_project' to be consistent with how vertex project implementation works -> reduce provider-specific params
    space_id = params.pop("space_id", None)  # watsonx.ai deployment space_id
    region_name = params.pop("region_name", params.pop("region", None))
    if region_name is None:
        region_name = params.pop(
            "watsonx_region_name", params.pop("watsonx_region", None)
        )  # consistent with how vertex ai + aws regions are accepted

    # Load auth variables from environment variables
    if project_id is None:
        project_id = (
            get_secret_str("WATSONX_PROJECT_ID") or get_secret_str("WX_PROJECT_ID") or get_secret_str("PROJECT_ID")
        )
    if region_name is None:
        region_name = get_secret_str("WATSONX_REGION") or get_secret_str("WX_REGION") or get_secret_str("REGION")
    if space_id is None:
        space_id = (
            get_secret_str("WATSONX_DEPLOYMENT_SPACE_ID")
            or get_secret_str("WATSONX_SPACE_ID")
            or get_secret_str("WX_SPACE_ID")
            or get_secret_str("SPACE_ID")
        )

    if project_id is None and space_id is None and model is not None and not model.startswith("deployment/"):
        raise WatsonXAIError(
            status_code=401,
            message="Error: Watsonx project_id and space_id not set. Set WX_PROJECT_ID or WX_SPACE_ID in environment variables or pass in as a parameter.",
        )

    return WatsonXAPIParams(
        project_id=project_id,
        space_id=space_id,
        region_name=region_name,
    )


_get_api_params = get_api_params


async def _aconvert_watsonx_messages_core(
    model: str,
    messages: list[AllMessageValues],
    provider: str,
    custom_prompt_dict: dict,
    apply_template_fn: Callable[..., Awaitable[str | None]],
) -> str:
    """Async core logic for converting watsonx messages to prompt"""
    from litellm.types.llms.watsonx import WatsonXModelPattern

    # handle anthropic prompts and amazon titan prompts
    if model in custom_prompt_dict:
        model_prompt_dict: Final = custom_prompt_dict[model]
        return ptf.custom_prompt(
            messages=messages,
            role_dict=model_prompt_dict.get("role_dict", model_prompt_dict.get("roles", {})),
            initial_prompt_value=model_prompt_dict.get("initial_prompt_value", ""),
            final_prompt_value=model_prompt_dict.get("final_prompt_value", ""),
            bos_token=model_prompt_dict.get("bos_token", ""),
            eos_token=model_prompt_dict.get("eos_token", ""),
        )
    elif provider == WatsonXModelPattern.IBM_MISTRALAI.value:
        return ptf.mistral_instruct_pt(messages=messages)
    else:
        # Try applying specific template first
        result: Final = await apply_template_fn(model=model, messages=messages)
        if result:
            return result
        # Fallback to default
        return ptf.prompt_factory(model=model, messages=messages, custom_llm_provider="watsonx")


def _convert_watsonx_messages_core(
    model: str,
    messages: list[AllMessageValues],
    provider: str,
    custom_prompt_dict: dict,
    apply_template_fn: Callable[..., str | None],
) -> str:
    """Sync core logic for converting watsonx messages to prompt"""
    from litellm.types.llms.watsonx import WatsonXModelPattern

    # handle anthropic prompts and amazon titan prompts
    if model in custom_prompt_dict:
        model_prompt_dict: Final = custom_prompt_dict[model]
        return ptf.custom_prompt(
            messages=messages,
            role_dict=model_prompt_dict.get("role_dict", model_prompt_dict.get("roles", {})),
            initial_prompt_value=model_prompt_dict.get("initial_prompt_value", ""),
            final_prompt_value=model_prompt_dict.get("final_prompt_value", ""),
            bos_token=model_prompt_dict.get("bos_token", ""),
            eos_token=model_prompt_dict.get("eos_token", ""),
        )
    elif provider == WatsonXModelPattern.IBM_MISTRALAI.value:
        return ptf.mistral_instruct_pt(messages=messages)
    else:
        # Try applying specific template first
        result: Final = apply_template_fn(model=model, messages=messages)
        if result:
            return result
        # Fallback to default
        return ptf.prompt_factory(model=model, messages=messages, custom_llm_provider="watsonx")


async def aconvert_watsonx_messages_to_prompt(
    model: str,
    messages: list[AllMessageValues],
    provider: str,
    custom_prompt_dict: dict[str, object],
) -> str:
    """Async version of convert_watsonx_messages_to_prompt"""
    from litellm.llms.watsonx.chat.transformation import IBMWatsonXChatConfig

    return await _aconvert_watsonx_messages_core(
        model=model,
        messages=messages,
        provider=provider,
        custom_prompt_dict=custom_prompt_dict,
        apply_template_fn=IBMWatsonXChatConfig.aapply_prompt_template,
    )


def convert_watsonx_messages_to_prompt(
    model: str,
    messages: list[AllMessageValues],
    provider: str,
    custom_prompt_dict: dict[str, object],
) -> str:
    """Sync version of convert_watsonx_messages_to_prompt"""
    from litellm.llms.watsonx.chat.transformation import IBMWatsonXChatConfig

    return _convert_watsonx_messages_core(
        model=model,
        messages=messages,
        provider=provider,
        custom_prompt_dict=custom_prompt_dict,
        apply_template_fn=IBMWatsonXChatConfig.apply_prompt_template,
    )


# Mixin class for shared IBM Watson X functionality
class IBMWatsonXMixin:
    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        default_headers: Final = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        token: Final = optional_str(optional_params.pop("token", None))
        zen_api_key: Final = optional_str(optional_params.pop("zen_api_key", None))
        if "Authorization" in headers:
            return {**default_headers, **headers}
        headers["Authorization"] = watsonx_authorization_header(token, zen_api_key, api_key)
        return {**default_headers, **headers}

    def _get_base_url(self, api_base: str | None) -> str:
        url: Final = (
            api_base
            or get_secret_str("WATSONX_API_BASE")  # consistent with 'AZURE_API_BASE'
            or get_secret_str("WATSONX_URL")
            or get_secret_str("WX_URL")
            or get_secret_str("WML_URL")
        )

        if url is None:
            raise WatsonXAIError(
                status_code=401,
                message="Error: Watsonx URL not set. Set WATSONX_API_BASE in environment variables or pass in as parameter - 'api_base='.",
            )
        return url

    def _add_api_version_to_url(self, url: str, api_version: str | None) -> str:
        api_version = api_version or litellm.WATSONX_DEFAULT_API_VERSION
        url = url + f"?version={api_version}"

        return url

    def get_error_class(self, error_message: str, status_code: int, headers: dict | httpx.Headers) -> BaseLLMException:
        return WatsonXAIError(status_code=status_code, message=error_message, headers=headers)

    @staticmethod
    def get_watsonx_credentials(optional_params: dict, api_key: str | None, api_base: str | None) -> WatsonXCredentials:
        api_key = (
            api_key
            or optional_params.pop("apikey", None)
            or get_secret_str("WATSONX_APIKEY")
            or get_secret_str("WATSONX_API_KEY")
            or get_secret_str("WX_API_KEY")
            or get_secret_str("WATSONX_ZENAPIKEY")
        )

        call_params: Final = cast(  # cast-ok: the caller's optional_params dict is untyped, read here as plain values
            "Mapping[str, object]", optional_params
        )
        reject_url_param(call_params)
        api_base = (
            api_base
            or optional_params.pop("api_base", optional_params.pop("base_url", None))
            or get_secret_str("WATSONX_API_BASE")
            or get_secret_str("WATSONX_URL")
            or get_secret_str("WX_URL")
            or get_secret_str("WML_URL")
        )

        wx_credentials: Final = optional_params.pop(
            "wx_credentials",
            optional_params.pop("watsonx_credentials", None),  # follow {provider}_credentials, same as vertex ai
        )

        call_token: Final = optional_str(call_params.get("token"))
        call_zen_api_key: Final = optional_str(call_params.get("zen_api_key"))
        token: str | None = call_token

        if wx_credentials is not None:
            api_base = wx_credentials.get("url", api_base)
            api_key = wx_credentials.get("apikey", wx_credentials.get("api_key", api_key))
            token = wx_credentials.get(
                "token",
                wx_credentials.get(
                    "watsonx_token", call_token
                ),  # follow format of {provider}_token, same as azure - e.g. 'azure_ad_token=..'
            )
        if not isinstance(api_key, str) and not token and call_zen_api_key is None:
            raise WatsonXAIError(
                status_code=401,
                message="Error: Watsonx API key not set. Set WATSONX_API_KEY in environment variables or pass in as parameter - 'api_key='.",
            )
        if api_base is None or not isinstance(api_base, str):
            raise WatsonXAIError(
                status_code=401,
                message="Error: Watsonx API base not set. Set WATSONX_API_BASE in environment variables or pass in as parameter - 'api_base='.",
            )
        return WatsonXCredentials(
            api_key=api_key if isinstance(api_key, str) else None, api_base=api_base, token=cast(str | None, token)
        )

    def _prepare_payload(self, model: str, api_params: WatsonXAPIParams) -> dict[str, object]:
        payload: Final[dict[str, object]] = {}
        if model.startswith("deployment/"):
            return {}  # Deployment models do not support 'space_id' or 'project_id' in their payload
        payload["model_id"] = model
        if api_params["project_id"] is not None:
            payload["project_id"] = api_params["project_id"]
        else:
            payload["space_id"] = api_params["space_id"]
        return payload

    def prepare_payload(
        self,
        model: str,
        api_params: WatsonXAPIParams,
    ) -> dict[str, object]:  # mutable-ok: mirrors override contract
        return self._prepare_payload(model, api_params)
