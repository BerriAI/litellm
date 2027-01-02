import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import openai

from litellm.exceptions import AuthenticationError, BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.base_llm.auth.provider_oauth import oauth_credential_free_headers, provider_oauth_token

_OAUTH_PROVIDERS: Final = frozenset({"openai", "custom_openai", "text-completion-openai"})
_UNRESOLVED_PROVIDER: Final = "openai"
_HEADER_PARAMS: Final = ("extra_headers", "headers")
_EMPTY: Final[Mapping[str, object]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class _OAuthTarget:
    provider: str
    model: str
    api_base: str | None


def openai_sdk_client_with_provider_bearer(
    client: openai.OpenAI | openai.AsyncOpenAI,
    api_base: str | None,
    token: str,
    model: str,
) -> openai.OpenAI | openai.AsyncOpenAI:
    if getattr(client, "workload_identity", None) is not None:
        raise AuthenticationError(
            message="OAuth client credentials cannot be combined with OpenAI SDK workload identity.",
            llm_provider="openai",
            model=model,
        )
    return client.with_options(
        api_key=token,
        base_url=api_base,
        set_default_headers={
            name: value
            for name, value in oauth_credential_free_headers(client.default_headers).items()
            if isinstance(value, str)
        },
    )


def _api_base(params: Mapping[str, object]) -> str | None:
    api_base: Final = params.get("api_base") or params.get("base_url")
    return api_base if isinstance(api_base, str) else None


def _provider(params: Mapping[str, object], model: str, api_base: str | None) -> str:
    declared: Final = params.get("custom_llm_provider")
    if isinstance(declared, str) and declared:
        return declared
    try:
        return get_llm_provider(model=model, custom_llm_provider=None, api_base=api_base)[1]
    except BadRequestError:
        return _UNRESOLVED_PROVIDER


def _oauth_target(params: Mapping[str, object], model: object) -> _OAuthTarget | None:
    if params.get("oauth_client_credentials") is not True:
        return None
    call_model: Final = params.get("model") if model is None else model
    model_name: Final = call_model if isinstance(call_model, str) else ""
    api_base: Final = _api_base(params)
    provider: Final = _provider(params, model_name, api_base)
    return _OAuthTarget(provider, model_name, api_base) if provider in _OAUTH_PROVIDERS else None


def _token(params: Mapping[str, object], target: _OAuthTarget) -> str | None:
    return provider_oauth_token(params, api_base=target.api_base, provider=target.provider, model=target.model)


def _credential_free_headers(params: Mapping[str, object]) -> Mapping[str, object]:
    return {
        name: oauth_credential_free_headers(headers)
        for name in _HEADER_PARAMS
        if (headers := as_str_mapping(params.get(name))) is not None
    }


def _bearer_client(params: Mapping[str, object], target: _OAuthTarget, token: str) -> Mapping[str, object]:
    client: Final = params.get("client")
    if not isinstance(client, (openai.OpenAI, openai.AsyncOpenAI)):
        return _EMPTY
    return {"client": openai_sdk_client_with_provider_bearer(client, target.api_base, token, target.model)}


def _bearer_updates(params: Mapping[str, object], target: _OAuthTarget, token: str | None) -> Mapping[str, object]:
    return (
        _EMPTY
        if token is None
        else MappingProxyType(
            {"api_key": token, **_credential_free_headers(params), **_bearer_client(params, target, token)}
        )
    )


def openai_oauth_credential_updates(params: Mapping[str, object], model: object = None) -> Mapping[str, object]:
    target: Final = _oauth_target(params, model)
    return _EMPTY if target is None else _bearer_updates(params, target, _token(params, target))


async def aopenai_oauth_credential_updates(params: Mapping[str, object], model: object = None) -> Mapping[str, object]:
    target: Final = _oauth_target(params, model)
    if target is None:
        return _EMPTY
    return _bearer_updates(params, target, await asyncio.to_thread(_token, params, target))
