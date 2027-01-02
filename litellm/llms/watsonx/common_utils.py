from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Final, cast

import httpx
from pydantic import TypeAdapter

import litellm
from litellm import verbose_logger
from litellm.caching import InMemoryCache
from litellm.litellm_core_utils.clientside_credential_handler import credentials_param_fields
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


def reject_url_param(url: object, api_base: str | None) -> None:
    if url and not api_base:
        raise WatsonXAIError(
            status_code=400,
            message=(
                "Error: watsonx does not take its endpoint from 'url'. Pass it as 'api_base=', or drop 'url' to use "
                "WATSONX_URL."
            ),
        )


def optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def credential_str(value: object) -> str | None:
    if value is None or isinstance(value, str):
        return value or None
    raise WatsonXAIError(status_code=400, message="Error: a watsonx api key, token, or zen_api_key must be a string.")


@dataclass(frozen=True, slots=True)
class WatsonXCallAuth:
    api_key: str | None
    api_base: str | None
    token: str | None
    zen_api_key: str | None


def with_watsonx_credentials(credentials: object, call: WatsonXCallAuth) -> WatsonXCallAuth:
    fields: Final = credentials_param_fields(credentials)
    api_base: Final = optional_str(fields.get("url")) or call.api_base
    own: Final = WatsonXCallAuth(
        api_key=credential_str(fields.get("apikey")) or credential_str(fields.get("api_key")),
        api_base=api_base,
        token=credential_str(fields.get("token")) or credential_str(fields.get("watsonx_token")),
        zen_api_key=credential_str(fields.get("zen_api_key")),
    )
    if own.api_key is None and own.token is None and own.zen_api_key is None:
        return replace(call, api_base=api_base)
    return own


def _is_host_api_key(api_key: str | None) -> bool:
    return not api_key or any(get_secret_str(name) == api_key for name in _HOST_API_KEY_ENV_VARS)


def _host_authorization() -> str | None:
    env_token: Final = get_secret_str("WATSONX_TOKEN")
    if env_token:
        return f"Bearer {env_token}"
    env_zen_api_key: Final = get_secret_str("WATSONX_ZENAPIKEY")
    return f"ZenApiKey {env_zen_api_key}" if env_zen_api_key else None


def watsonx_authorization_header(token: str | None, zen_api_key: str | None, api_key: str | None) -> str:
    if token:
        return f"Bearer {token}"
    if zen_api_key:
        return f"ZenApiKey {zen_api_key}"
    host: Final = _host_authorization()
    if host is not None and _is_host_api_key(api_key):
        return host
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

        token: Final = credential_str(optional_params.pop("token", None))
        zen_api_key: Final = credential_str(optional_params.pop("zen_api_key", None))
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
        call_params: Final = cast(  # cast-ok: the caller's optional_params dict is untyped, popped here as plain values
            "dict[str, object]", optional_params
        )
        key: Final = (
            api_key
            or optional_str(call_params.pop("apikey", None))
            or get_secret_str("WATSONX_APIKEY")
            or get_secret_str("WATSONX_API_KEY")
            or get_secret_str("WX_API_KEY")
            or get_secret_str("WATSONX_ZENAPIKEY")
        )
        reject_url_param(call_params.pop("url", None), api_base)
        base: Final = (
            api_base
            or optional_str(call_params.pop("api_base", call_params.pop("base_url", None)))
            or get_secret_str("WATSONX_API_BASE")
            or get_secret_str("WATSONX_URL")
            or get_secret_str("WX_URL")
            or get_secret_str("WML_URL")
        )
        auth: Final = with_watsonx_credentials(
            call_params.pop("wx_credentials", call_params.pop("watsonx_credentials", None)),
            WatsonXCallAuth(
                api_key=key,
                api_base=base,
                token=credential_str(call_params.get("token")),
                zen_api_key=credential_str(call_params.get("zen_api_key")),
            ),
        )
        if auth.api_key is None and auth.token is None and auth.zen_api_key is None:
            raise WatsonXAIError(
                status_code=401,
                message="Error: Watsonx API key not set. Set WATSONX_API_KEY in environment variables or pass in as parameter - 'api_key='.",
            )
        if auth.api_base is None:
            raise WatsonXAIError(
                status_code=401,
                message="Error: Watsonx API base not set. Set WATSONX_API_BASE in environment variables or pass in as parameter - 'api_base='.",
            )
        return WatsonXCredentials(
            api_key=auth.api_key, api_base=auth.api_base, token=auth.token, zen_api_key=auth.zen_api_key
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
