"""Abstraction function for OpenAI's realtime API"""

import asyncio
import os
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, NoReturn, cast

import httpx
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict, assert_never

import litellm
from litellm.constants import (
    AZURE_OPENAI_AUDIO_PROVIDERS,
    REALTIME_CREDENTIAL_RESOLUTION_TIMEOUT_SECONDS,
    REALTIME_SESSION_FAILURE_LOGGED_KEY,
    REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
    ZOOM_AI_BYOL_LLM_KEY,
    ZOOM_AI_VOICE_AGENT_URL,
    request_timeout,
)
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.call_kwargs import http_client_of, logging_obj_of, optional_str
from litellm.litellm_core_utils.core_helpers import as_str_mapping, has_attributes, keyword_arguments, str_param
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.llms.base_llm.realtime.http_transformation import BaseRealtimeHTTPConfig
from litellm.llms.base_llm.realtime.transformation import BaseRealtimeConfig
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.llms.openai.common_utils import resolve_openai_compatible_api_key
from litellm.llms.openai.data_residency import infer_openai_data_residency
from litellm.llms.xai.common_utils import XAIModelInfo
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES, VertexAccessTokenResolver
from litellm.types.realtime import (
    RealtimeClientSecretRequest,
    RealtimeExpiresAfter,
    RealtimeQueryParams,
    RealtimeSessionConfig,
    RealtimeTranscriptionSessionRequest,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import CallTypes, LlmProviders
from litellm.utils import (
    ModelInfoLookupMiss,
    ProviderConfigManager,
    acredential_updates,
    aresolve_api_key_secret_reference,
    get_base_model_from_metadata,
    lookup_model_info_for_registration,
)

from ..litellm_core_utils.core_helpers import normalize_drop_params
from ..litellm_core_utils.credential_accessor import CredentialAccessor
from ..litellm_core_utils.get_litellm_params import get_litellm_params
from ..litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from ..litellm_core_utils.realtime_errors import realtime_error_event, websocket_close_reason
from ..litellm_core_utils.realtime_streaming import (
    TRANSLATION_GUARDRAILS_UNSUPPORTED_MESSAGE,
    client_sent_openai_beta_realtime_header,
    client_websocket_scope,
    translation_guardrails_apply,
)
from ..llms.azure.common_utils import get_azure_ad_token, get_azure_credentials
from ..llms.azure.live.handler import AzureLiveApiBaseMissing, azure_live_upstream
from ..llms.azure.realtime.handler import AzureOpenAIRealtime, azure_realtime_protocol_for_client
from ..llms.bedrock.realtime.handler import BedrockRealtime, raise_if_session_committed
from ..llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler, realtime_ssl_for_url
from ..llms.openai.common_utils import is_openai_backed_api_base
from ..llms.openai.live.handler import (
    LiveAttach,
    LiveProviderFrameGate,
    LiveRelayedFrame,
    LiveUpstream,
    OpenAILiveSessions,
)
from ..llms.openai.realtime.handler import (
    OpenAIRealtime,
    confirm_gateway_session_started,
    confirm_session_started,
)
from ..llms.openai.realtime.http_transformation import OpenAIRealtimeHTTPConfig
from ..llms.openai.workload_identity import openai_static_api_key, resolve_openai_bearer_token_async
from ..llms.openai_like.common_utils import missing_json_provider_key_error, with_canonical_authorization
from ..llms.openai_like.json_loader import JSONProviderRegistry
from ..llms.soniox.realtime.transformation import SonioxRealtimeOptions, soniox_realtime_health_check
from ..llms.vertex_ai.audio_transcription.realtime_transformation import is_vertex_speech_to_text_model
from ..llms.vertex_ai.common_utils import VertexAIError
from ..llms.vertex_ai.realtime.transformation import (
    VertexAIRealtimeConfig,
    confirm_live_setup_completed,
    vertex_realtime_config,
)
from ..llms.vertex_ai.vertex_llm_base import VertexBase
from ..llms.xai.realtime.handler import XAIRealtime
from ..llms.zoom_ai.realtime.handler import ZoomAIRealtime
from ..llms.zoom_ai.realtime.transformation import (
    ZOOM_AI_GA_ONLY_MESSAGE,
    ZOOM_AI_NO_TRANSCRIPTION_INTENT_MESSAGE,
    ZOOM_AI_REALTIME_MODELS,
    zoom_ai_think_provider,
    zoom_ai_unsupported_realtime_model_message,
)
from ..utils import client as wrapper_client

if TYPE_CHECKING:
    from fastapi import WebSocket

azure_realtime: Final = AzureOpenAIRealtime()
openai_realtime: Final = OpenAIRealtime()
openai_live_sessions: Final = OpenAILiveSessions()
bedrock_realtime: Final = BedrockRealtime()
xai_realtime: Final = XAIRealtime()
vertex_llm_base: Final = VertexBase()
base_llm_http_handler: Final = BaseLLMHTTPHandler()
_EMPTY_MODEL_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})
_EMPTY_AUTH_HEADERS: Final[Mapping[str, str]] = MappingProxyType({})
_OBJECT_MAPPING: Final = TypeAdapter(Mapping[str, object])


def _model_params_with_stored_credentials(model_params: Mapping[str, object]) -> Mapping[str, object]:
    credential_name: Final = model_params.get("litellm_credential_name")
    credential_values: Final = (
        CredentialAccessor.get_credential_values(credential_name)
        if isinstance(credential_name, str)
        else _EMPTY_MODEL_PARAMS
    )
    return MappingProxyType({**credential_values, **model_params})


def _transcription_model_overrides(session: Mapping[str, object], model_name: str) -> Mapping[str, object]:
    flat_transcription: Final = as_str_mapping(session.get("input_audio_transcription"))
    audio: Final = as_str_mapping(session.get("audio")) or {}
    audio_input: Final = as_str_mapping(audio.get("input")) or {}
    nested_transcription: Final = as_str_mapping(audio_input.get("transcription"))
    flat_part: Final = (
        {} if flat_transcription is None else {"input_audio_transcription": {**flat_transcription, "model": model_name}}
    )
    nested_part: Final = (
        {}
        if nested_transcription is None and flat_transcription is not None
        else {
            "audio": {
                **audio,
                "input": {**audio_input, "transcription": {**(nested_transcription or {}), "model": model_name}},
            }
        }
    )
    return MappingProxyType({**flat_part, **nested_part})


def with_resolved_session_model(session: Mapping[str, object], model_name: str) -> dict[str, object]:
    top_level_model: Final = {} if "model" not in session else {"model": model_name}
    transcription_models: Final = (
        _transcription_model_overrides(session, model_name)
        if session.get("type") == "transcription"
        else _EMPTY_MODEL_PARAMS
    )
    return {**session, **top_level_model, **transcription_models}


def _without_top_level_nulls(fields: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in fields.items() if value is not None}


_POLICY_PIPELINE_METADATA_KEYS: Final = ("_guardrail_pipelines", "_pipeline_managed_guardrails")


def _build_litellm_metadata(kwargs: Mapping[str, object]) -> dict[str, object]:
    request_metadata: Final = _OBJECT_MAPPING.validate_python(kwargs.get("metadata") or {})
    internal_metadata: Final = _OBJECT_MAPPING.validate_python(kwargs.get("litellm_metadata") or {})
    policy_pipeline_state: Final = {
        key: request_metadata[key] for key in _POLICY_PIPELINE_METADATA_KEYS if key in request_metadata
    }
    caller_identity: Final = {
        key: value
        for key, value in request_metadata.items()
        if key.startswith("user_api_key_") and isinstance(value, str)
    }
    guardrails: Final = request_metadata.get("guardrails") or kwargs.get("guardrails")
    return {
        **caller_identity,
        **policy_pipeline_state,
        **{key: value for key, value in internal_metadata.items() if key != "user_api_key_team_id"},
        **({"guardrails": guardrails} if guardrails else {}),
    }


_GUARDRAIL_OPT_OUT_METADATA_KEYS: Final = ("user_api_key_metadata", "user_api_key_team_metadata")


def _query_params_with_provider_model(
    query_params: RealtimeQueryParams | None, model: str
) -> RealtimeQueryParams | None:
    """A client `model` becomes the provider's model name, never a proxy alias. A missing one stays missing,
    since transcription-only sessions like OpenAI's `?intent=transcription` omit it"""
    if query_params is None or "model" not in query_params:
        return query_params
    return {**query_params, "model": model}


def _session_litellm_metadata(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    request_metadata: Final = _OBJECT_MAPPING.validate_python(kwargs.get("metadata") or {})
    guardrail_opt_outs: Final = {
        key: request_metadata[key] for key in _GUARDRAIL_OPT_OUT_METADATA_KEYS if key in request_metadata
    }
    return MappingProxyType({**guardrail_opt_outs, **_build_litellm_metadata(kwargs)})


_HTTP_TRANSLATION_PROVIDERS: Final = frozenset({LlmProviders.OPENAI.value, LlmProviders.AZURE.value})
_WEBSOCKET_TRANSLATION_PROVIDERS: Final = frozenset({LlmProviders.OPENAI.value, *AZURE_OPENAI_AUDIO_PROVIDERS})


@dataclass(frozen=True, slots=True)
class _TranslationProviderUnsupported:
    provider: str
    supported_providers: frozenset[str]


@dataclass(frozen=True, slots=True)
class _TranslationGuardrailsUnsupported:
    pass


_TranslationRejection = _TranslationProviderUnsupported | _TranslationGuardrailsUnsupported


def _translation_rejection(
    custom_llm_provider: str, supported_providers: frozenset[str], litellm_metadata: Mapping[str, object]
) -> _TranslationRejection | None:
    if custom_llm_provider not in supported_providers:
        return _TranslationProviderUnsupported(provider=custom_llm_provider, supported_providers=supported_providers)
    if translation_guardrails_apply({"litellm_metadata": dict(litellm_metadata)}):
        return _TranslationGuardrailsUnsupported()
    return None


def _translation_rejection_message(rejection: _TranslationRejection) -> str:
    match rejection:
        case _TranslationProviderUnsupported(provider=provider, supported_providers=supported_providers):
            return (
                f"Realtime translation supports only the {', '.join(sorted(supported_providers))} providers, "
                f"got {provider}"
            )
        case _TranslationGuardrailsUnsupported():
            return TRANSLATION_GUARDRAILS_UNSUPPORTED_MESSAGE
        case _:
            assert_never(rejection)


def _translation_rejection_error_type(rejection: _TranslationRejection) -> str:
    match rejection:
        case _TranslationProviderUnsupported():
            return "invalid_request_error"
        case _TranslationGuardrailsUnsupported():
            return "guardrail_error"
        case _:
            assert_never(rejection)


def _translation_rejection_error(
    rejection: _TranslationRejection, model: str, custom_llm_provider: str
) -> BadRequestError:
    return BadRequestError(
        message=_translation_rejection_message(rejection), model=model, llm_provider=custom_llm_provider
    )


def _raise_if_http_translation_rejected(custom_llm_provider: str, model: str, kwargs: Mapping[str, object]) -> None:
    rejection: Final = _translation_rejection(
        custom_llm_provider, _HTTP_TRANSLATION_PROVIDERS, _session_litellm_metadata(kwargs)
    )
    if rejection is None:
        return
    raise _translation_rejection_error(rejection, model, custom_llm_provider)


async def _refuse_session(
    websocket: "WebSocket",
    logging_obj: LiteLLMLogging,
    message: str,
    error: BadRequestError,
    *,
    error_type: str,
    fallback_reason: str,
) -> None:
    await websocket.send_text(realtime_error_event(message, error_type=error_type))
    await websocket.close(code=1008, reason=websocket_close_reason(message, fallback=fallback_reason))
    await logging_obj.dispatch_failure_handlers(
        error, "".join(traceback.format_exception(error)), prefer_async_handlers=True
    )
    logging_obj.model_call_details[REALTIME_SESSION_FAILURE_LOGGED_KEY] = True


async def _refuse_transcription_intent(
    websocket: "WebSocket", logging_obj: LiteLLMLogging, model: str, custom_llm_provider: str
) -> None:
    message: Final = f"{model} does not support intent=transcription. Connect without the intent query parameter"
    await _refuse_session(
        websocket,
        logging_obj,
        message,
        BadRequestError(message=message, model=model, llm_provider=custom_llm_provider),
        error_type="invalid_request_error",
        fallback_reason="intent=transcription is not supported for this model",
    )


async def _refuse_translation_session(
    websocket: "WebSocket",
    rejection: _TranslationRejection,
    logging_obj: LiteLLMLogging,
    model: str,
    custom_llm_provider: str,
) -> None:
    await _refuse_session(
        websocket,
        logging_obj,
        _translation_rejection_message(rejection),
        _translation_rejection_error(rejection, model, custom_llm_provider),
        error_type=_translation_rejection_error_type(rejection),
        fallback_reason="Translation session refused",
    )


def _get_realtime_http_provider_config(
    custom_llm_provider: str,
    dynamic_api_base: str | None,
    dynamic_api_key: str | None,
    litellm_params: GenericLiteLLMParams,
) -> tuple["BaseRealtimeHTTPConfig | None", str, str]:
    """
    Return (provider_config, resolved_api_base, resolved_api_key) for the
    realtime HTTP endpoints (client_secrets / realtime_calls).

    Uses ProviderConfigManager so each provider keeps its credential-resolution
    and URL-construction logic in its own transformation class.
    """
    provider_config: BaseRealtimeHTTPConfig | None = None
    if custom_llm_provider in LlmProviders._member_map_.values():
        provider_config = ProviderConfigManager.get_provider_realtime_http_config(
            model="",
            provider=LlmProviders(custom_llm_provider),
        )

    raw_api_base: Final = dynamic_api_base or litellm_params.api_base
    raw_api_key: Final = dynamic_api_key or litellm_params.api_key

    resolved_api_key: Final = (
        provider_config.get_api_key(api_key=raw_api_key, litellm_params=litellm_params)
        if provider_config is not None
        else (resolve_openai_compatible_api_key(raw_api_key, custom_llm_provider, raw_api_base, get_secret_str) or "")
    )
    resolved_api_base: Final = (
        provider_config.get_api_base(api_base=raw_api_base)
        if provider_config is not None
        else (raw_api_base or litellm.api_base or "https://api.openai.com")
    )

    return provider_config, resolved_api_base.rstrip("/"), resolved_api_key


async def _realtime_http_bearer_token(
    custom_llm_provider: str, api_key: str, api_base: str, litellm_params: GenericLiteLLMParams
) -> str:
    if custom_llm_provider != LlmProviders.OPENAI.value:
        return api_key
    bearer_token: Final = await resolve_openai_bearer_token_async(
        static_api_key=api_key or None, api_base=api_base, litellm_params=litellm_params.model_dump(exclude_none=True)
    )
    return bearer_token or ""


def _caller_extra_headers(custom_llm_provider: str, kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    extra_headers: Final = as_str_mapping(kwargs.get("extra_headers"))
    if extra_headers is None or not JSONProviderRegistry.exists(custom_llm_provider):
        return extra_headers
    return with_canonical_authorization(custom_llm_provider, None, dict(extra_headers))


async def _get_realtime_http_extra_headers(
    provider_config: BaseRealtimeHTTPConfig | None,
    litellm_params: GenericLiteLLMParams,
    resolved_api_key: str,
    extra_headers: Mapping[str, object] | None,
) -> Mapping[str, object] | None:
    if provider_config is None:
        return extra_headers
    return await asyncio.to_thread(
        provider_config.get_extra_headers,
        litellm_params=litellm_params,
        api_key=resolved_api_key,
        extra_headers=extra_headers,
    )


def _client_secret_session_body(req: RealtimeClientSecretRequest, model_name: str) -> Mapping[str, object] | None:
    if req.session is not None:
        return with_resolved_session_model(
            _without_top_level_nulls(req.session.model_dump(exclude_unset=True)), model_name
        )
    if req.model is not None:
        return {"type": "realtime", "model": model_name}
    return None


@wrapper_client
async def acreate_realtime_client_secret(
    model: str | None = None,
    session: Mapping[str, object] | None = None,
    expires_after: Mapping[str, object] | None = None,
    timeout: float | None = None,
    **kwargs: object,
):
    req: Final = RealtimeClientSecretRequest(
        model=model,
        session=RealtimeSessionConfig.model_validate(session) if session else None,
        expires_after=RealtimeExpiresAfter.model_validate(expires_after) if expires_after else None,
    )
    transcription_model: Final = (
        req.session.audio.input.transcription.model
        if req.session is not None
        and req.session.type == "transcription"
        and req.session.audio is not None
        and req.session.audio.input is not None
        and req.session.audio.input.transcription is not None
        else None
    )
    requested_model_name: Final = (
        transcription_model
        or (req.session.model if req.session is not None else None)
        or req.model
        or "gpt-4o-realtime-preview"
    )
    raw_logging_obj: Final = kwargs.get("litellm_logging_obj")
    litellm_params: Final = GenericLiteLLMParams(**kwargs)

    model_name, custom_llm_provider, dynamic_api_key, dynamic_api_base = get_llm_provider(
        model=requested_model_name,
        custom_llm_provider=litellm_params.custom_llm_provider,
        api_base=litellm_params.api_base,
        api_key=litellm_params.api_key,
    )
    caller_extra_headers: Final = _caller_extra_headers(custom_llm_provider, kwargs)
    if missing_key_error := missing_json_provider_key_error(
        custom_llm_provider, model_name, dynamic_api_key or litellm_params.api_key, False, caller_extra_headers
    ):
        raise missing_key_error
    provider_config, resolved_api_base, resolved_api_key = _get_realtime_http_provider_config(
        custom_llm_provider=custom_llm_provider,
        dynamic_api_base=dynamic_api_base,
        dynamic_api_key=dynamic_api_key,
        litellm_params=litellm_params,
    )
    resolved_extra_headers: Final = await _get_realtime_http_extra_headers(
        provider_config=provider_config,
        litellm_params=litellm_params,
        resolved_api_key=resolved_api_key,
        extra_headers=caller_extra_headers,
    )
    litellm_logging_obj: Final = logging_obj_of(raw_logging_obj)
    litellm_logging_obj.update_from_kwargs(
        kwargs=kwargs,
        model=model_name,
        optional_params={"expires_after": expires_after, "session": session},
        litellm_params={"api_base": resolved_api_base},
        custom_llm_provider=custom_llm_provider,
    )
    session_body: Final = _client_secret_session_body(req, model_name)
    return await base_llm_http_handler.async_realtime_client_secret_handler(
        api_base=resolved_api_base,
        api_key=await _realtime_http_bearer_token(
            custom_llm_provider, resolved_api_key, resolved_api_base, litellm_params
        ),
        request_data={
            **req.model_dump(exclude_none=True, exclude={"model", "session"}),
            **({} if session_body is None else {"session": session_body}),
        },
        logging_obj=litellm_logging_obj,
        timeout=timeout or request_timeout,
        provider_config=provider_config,
        model=model_name,
        extra_headers=resolved_extra_headers,
        client=http_client_of(kwargs.get("client")),
        api_version=litellm_params.api_version,
    )


@wrapper_client
async def acreate_realtime_translation_client_secret(
    model: str | None = None,
    session: Mapping[str, Any] | None = None,
    expires_after: Mapping[str, object] | None = None,
    timeout: float | None = None,
    **kwargs: object,  # kwargs-ok: public API preserves provider-specific request options
) -> httpx.Response:
    requested_model_name: Final = model or (session or {}).get("model") or "gpt-realtime-translate"
    session_config: Final = RealtimeSessionConfig.model_validate(
        {
            **(session or {}),
            "type": "translation",
            "model": requested_model_name,
        }
    )
    req: Final = RealtimeClientSecretRequest(
        model=requested_model_name,
        session=session_config,
        expires_after=RealtimeExpiresAfter(
            **_ExpiresAfterFields(**keyword_arguments(expires_after, RealtimeExpiresAfter))
        )
        if expires_after
        else None,
    )
    litellm_logging_obj: Final = kwargs.get("litellm_logging_obj")
    if not isinstance(litellm_logging_obj, LiteLLMLogging):
        raise TypeError("litellm_logging_obj must be a LiteLLM Logging instance")
    litellm_params: Final = GenericLiteLLMParams.model_validate(kwargs)

    model_name, custom_llm_provider, dynamic_api_key, dynamic_api_base = get_llm_provider(
        model=requested_model_name,
        custom_llm_provider=litellm_params.custom_llm_provider,
        api_base=litellm_params.api_base,
        api_key=litellm_params.api_key,
    )
    _raise_if_http_translation_rejected(custom_llm_provider, model_name, kwargs)
    provider_config, resolved_api_base, resolved_api_key = _get_realtime_http_provider_config(
        custom_llm_provider=custom_llm_provider,
        dynamic_api_base=dynamic_api_base,
        dynamic_api_key=dynamic_api_key,
        litellm_params=litellm_params,
    )
    resolved_extra_headers: Final = await _get_realtime_http_extra_headers(
        provider_config=provider_config,
        litellm_params=litellm_params,
        resolved_api_key=resolved_api_key,
        extra_headers=as_str_mapping(kwargs.get("extra_headers")),
    )
    litellm_logging_obj.update_from_kwargs(
        kwargs=kwargs,
        model=model_name,
        optional_params={
            "expires_after": expires_after,
            "session": session,
        },
        litellm_params={"api_base": resolved_api_base},
        custom_llm_provider=custom_llm_provider,
    )
    translation_session: Final = with_resolved_session_model(
        _without_top_level_nulls(session_config.model_dump(exclude_unset=True)), model_name
    )
    return await base_llm_http_handler.async_realtime_translation_client_secret_handler(
        api_base=resolved_api_base,
        api_key=await _realtime_http_bearer_token(
            custom_llm_provider, resolved_api_key, resolved_api_base, litellm_params
        ),
        request_data={
            **req.model_dump(exclude_none=True, exclude={"model", "session"}),
            "session": {key: value for key, value in translation_session.items() if key != "type"},
        },
        logging_obj=litellm_logging_obj,
        timeout=timeout or request_timeout,
        provider_config=provider_config,
        model=model_name,
        extra_headers=resolved_extra_headers,
        client=client if isinstance(client := kwargs.get("client"), (HTTPHandler, AsyncHTTPHandler)) else None,
        api_version=litellm_params.api_version,
    )


def _with_upstream_transcription_model(request_data: Mapping[str, object], model_name: str) -> dict[str, object]:
    flat: Final = as_str_mapping(request_data.get("input_audio_transcription"))
    audio: Final = as_str_mapping(request_data.get("audio")) or {}
    audio_input: Final = as_str_mapping(audio.get("input")) or {}
    nested: Final = as_str_mapping(audio_input.get("transcription"))
    return {
        **request_data,
        **({} if flat is None else {"input_audio_transcription": {**flat, "model": model_name}}),
        **(
            {}
            if nested is None
            else {"audio": {**audio, "input": {**audio_input, "transcription": {**nested, "model": model_name}}}}
        ),
    }


def _deployment_base_model(kwargs: Mapping[str, object], custom_llm_provider: str) -> str | None:
    base_model: Final = get_base_model_from_metadata(model_call_details={"litellm_params": kwargs})
    return None if base_model is None else base_model.removeprefix(f"{custom_llm_provider}/")


class _ExpiresAfterFields(TypedDict, total=False, extra_items=object):
    pass


class _TranscriptionSessionFields(TypedDict, total=False, extra_items=object):
    pass


@wrapper_client
async def acreate_realtime_transcription_session(
    model: str | None = None,
    transcription_session: Mapping[str, object] | None = None,
    timeout: float | None = None,
    **kwargs: object,
):
    """
    Create an ephemeral transcription session via POST
    /v1/realtime/transcription_sessions.

    ``transcription_session`` is the upstream request body (input_audio_format,
    input_audio_transcription, turn_detection, …). ``model`` is a LiteLLM-only
    routing hint; the provider model lives in
    ``transcription_session.input_audio_transcription.model``.
    """
    req: Final = RealtimeTranscriptionSessionRequest(
        model=model,
        **_TranscriptionSessionFields(
            **keyword_arguments(transcription_session or {}, RealtimeTranscriptionSessionRequest)
        ),
    )
    model_name = req.resolved_model() or "gpt-realtime-whisper"
    raw_logging_obj: Final = kwargs.get("litellm_logging_obj")
    litellm_params: Final = GenericLiteLLMParams(**kwargs)

    (
        model_name,
        custom_llm_provider,
        dynamic_api_key,
        dynamic_api_base,
    ) = get_llm_provider(
        model=model_name,
        custom_llm_provider=litellm_params.custom_llm_provider,
        api_base=litellm_params.api_base,
        api_key=litellm_params.api_key,
    )
    caller_extra_headers: Final = _caller_extra_headers(custom_llm_provider, kwargs)
    if missing_key_error := missing_json_provider_key_error(
        custom_llm_provider, model_name, dynamic_api_key or litellm_params.api_key, False, caller_extra_headers
    ):
        raise missing_key_error
    (
        provider_config,
        resolved_api_base,
        resolved_api_key,
    ) = _get_realtime_http_provider_config(
        custom_llm_provider=custom_llm_provider,
        dynamic_api_base=dynamic_api_base,
        dynamic_api_key=dynamic_api_key,
        litellm_params=litellm_params,
    )
    resolved_extra_headers: Final = await _get_realtime_http_extra_headers(
        provider_config=provider_config,
        litellm_params=litellm_params,
        resolved_api_key=resolved_api_key,
        extra_headers=caller_extra_headers,
    )
    litellm_logging_obj: Final = logging_obj_of(raw_logging_obj)
    litellm_logging_obj.update_from_kwargs(
        kwargs=kwargs,
        model=model_name,
        optional_params={"transcription_session": transcription_session},
        litellm_params={"api_base": resolved_api_base},
        custom_llm_provider=custom_llm_provider,
    )
    # The upstream transcription model must match the authorized routing model, so a
    # caller cannot pass auth with an allowed top-level model and forward a different one.
    request_data: Final = _with_upstream_transcription_model(
        _without_top_level_nulls(req.model_dump(exclude_unset=True, exclude={"model"})), model_name
    )
    return await base_llm_http_handler.async_realtime_transcription_session_handler(
        api_base=resolved_api_base,
        api_key=await _realtime_http_bearer_token(
            custom_llm_provider, resolved_api_key, resolved_api_base, litellm_params
        ),
        request_data=request_data,
        logging_obj=litellm_logging_obj,
        timeout=timeout or request_timeout,
        provider_config=provider_config,
        model=model_name,
        extra_headers=resolved_extra_headers,
        client=http_client_of(kwargs.get("client")),
        api_version=litellm_params.api_version,
    )


@wrapper_client
async def arealtime_calls(
    openai_ephemeral_key: str,
    sdp_body: bytes,
    model: str | None = None,
    session: dict[str, object] | None = None,
    timeout: float | None = None,
    **kwargs: object,
):
    model_name = model or "gpt-4o-realtime-preview"
    raw_logging_obj: Final = kwargs.get("litellm_logging_obj")
    litellm_params: Final = GenericLiteLLMParams(**kwargs)

    (
        model_name,
        custom_llm_provider,
        dynamic_api_key,
        dynamic_api_base,
    ) = get_llm_provider(
        model=model_name,
        custom_llm_provider=litellm_params.custom_llm_provider,
        api_base=litellm_params.api_base,
        api_key=litellm_params.api_key,
    )
    provider_config, resolved_api_base, _ = _get_realtime_http_provider_config(
        custom_llm_provider=custom_llm_provider,
        dynamic_api_base=dynamic_api_base,
        dynamic_api_key=dynamic_api_key,
        litellm_params=litellm_params,
    )
    if session is not None:
        session = with_resolved_session_model(session, model_name)
    litellm_logging_obj: Final = logging_obj_of(raw_logging_obj)
    litellm_logging_obj.update_from_kwargs(
        kwargs=kwargs,
        model=model_name,
        optional_params={"realtime_calls": True, "session": session},
        litellm_params={"api_base": resolved_api_base},
        custom_llm_provider=custom_llm_provider,
    )
    return await base_llm_http_handler.async_realtime_calls_handler(
        api_base=resolved_api_base,
        openai_ephemeral_key=openai_ephemeral_key,
        sdp_body=sdp_body,
        logging_obj=litellm_logging_obj,
        timeout=timeout or request_timeout,
        provider_config=provider_config,
        model=model_name,
        session_config=session,
        extra_headers=as_str_mapping(kwargs.get("extra_headers")),
        client=http_client_of(kwargs.get("client")),
        api_version=litellm_params.api_version,
    )


@wrapper_client
async def arealtime_translation_calls(
    openai_ephemeral_key: str,
    sdp_body: bytes,
    model: str | None = None,
    session: Mapping[str, object] | None = None,
    timeout: float | None = None,
    **kwargs: object,  # kwargs-ok: public API preserves provider-specific request options
) -> httpx.Response:
    requested_model_name: Final = model or "gpt-realtime-translate"
    litellm_logging_obj: Final = kwargs.get("litellm_logging_obj")
    if not isinstance(litellm_logging_obj, LiteLLMLogging):
        raise TypeError("litellm_logging_obj must be a LiteLLM Logging instance")
    litellm_params: Final = GenericLiteLLMParams.model_validate(kwargs)

    model_name, custom_llm_provider, dynamic_api_key, dynamic_api_base = get_llm_provider(
        model=requested_model_name,
        custom_llm_provider=litellm_params.custom_llm_provider,
        api_base=litellm_params.api_base,
        api_key=litellm_params.api_key,
    )
    _raise_if_http_translation_rejected(custom_llm_provider, model_name, kwargs)
    provider_config, resolved_api_base, _ = _get_realtime_http_provider_config(
        custom_llm_provider=custom_llm_provider,
        dynamic_api_base=dynamic_api_base,
        dynamic_api_key=dynamic_api_key,
        litellm_params=litellm_params,
    )
    session_config: Final = with_resolved_session_model(
        {
            **(session or {}),
            "type": "translation",
            "model": model_name,
        },
        model_name,
    )
    litellm_logging_obj.update_from_kwargs(
        kwargs=kwargs,
        model=model_name,
        optional_params={
            "realtime_translation_calls": True,
            "session": session_config,
        },
        litellm_params={"api_base": resolved_api_base},
        custom_llm_provider=custom_llm_provider,
    )
    return await base_llm_http_handler.async_realtime_calls_handler(
        api_base=resolved_api_base,
        openai_ephemeral_key=openai_ephemeral_key,
        sdp_body=sdp_body,
        logging_obj=litellm_logging_obj,
        timeout=timeout or request_timeout,
        provider_config=provider_config,
        model=model_name,
        session_config=session_config,
        extra_headers=as_str_mapping(kwargs.get("extra_headers")),
        client=client if isinstance(client := kwargs.get("client"), (HTTPHandler, AsyncHTTPHandler)) else None,
        api_version=litellm_params.api_version,
        translation=True,
    )


async def vertex_access_token_resolver(
    credentials: VERTEX_CREDENTIALS_TYPES | None,
    project_id: str | None,
    custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
) -> tuple[str, str]:
    return await vertex_llm_base.ensure_access_token_async(
        credentials=credentials,
        project_id=project_id,
        custom_llm_provider=custom_llm_provider,
    )


def _vertex_credentials_of(value: object) -> VERTEX_CREDENTIALS_TYPES | None:
    if isinstance(value, str):
        return value
    return value if has_attributes(value, dict[str, str], "keys") else None


async def _resolve_vertex_access_token_bounded(
    credentials: VERTEX_CREDENTIALS_TYPES | None,
    project_id: str | None,
    resolver: VertexAccessTokenResolver,
    timeout_seconds: float,
) -> tuple[str, str]:
    try:
        return await asyncio.wait_for(
            resolver(
                credentials=credentials,
                project_id=project_id,
                custom_llm_provider="vertex_ai",
            ),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError as e:
        raise ValueError(
            "Vertex AI realtime: timed out fetching Google OAuth access token after "
            f"{timeout_seconds}s; check network egress from the proxy "
            "to the OAuth token endpoint (oauth2.googleapis.com)"
        ) from e


class _RealtimeGuardrailRequestData(TypedDict):
    litellm_metadata: ReadOnly[Mapping[str, object]]
    stream: ReadOnly[Literal[True]]


def _realtime_guardrail_configured(litellm_metadata: Mapping[str, object]) -> bool:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import GuardrailEventHooks

    event_hooks: Final = (
        GuardrailEventHooks.realtime_input_transcription,
        GuardrailEventHooks.pre_call,
        GuardrailEventHooks.post_call,
    )
    request_data: Final[_RealtimeGuardrailRequestData] = {"litellm_metadata": litellm_metadata, "stream": True}
    return any(
        isinstance(callback, CustomGuardrail)
        and any(callback.should_run_guardrail(data=request_data, event_type=hook) for hook in event_hooks)
        for callback in litellm.callbacks
    )


def live_guardrails_configured(request_data: Mapping[str, object]) -> bool:
    """Whether a guardrail would run on this request. Live sessions cannot run guardrails, so they are refused."""
    return _realtime_guardrail_configured(_session_litellm_metadata(request_data))


@dataclass(frozen=True, slots=True)
class _LiveProviderUnsupported:
    provider: str


@dataclass(frozen=True, slots=True)
class _LiveGuardrailsUnsupported:
    pass


_LiveSessionRejection = _LiveProviderUnsupported | _LiveGuardrailsUnsupported


def _live_session_rejection(
    custom_llm_provider: str, litellm_metadata: Mapping[str, object], guardrails_apply: bool
) -> _LiveSessionRejection | None:
    if custom_llm_provider != "openai" and custom_llm_provider not in AZURE_OPENAI_AUDIO_PROVIDERS:
        return _LiveProviderUnsupported(provider=custom_llm_provider)
    if guardrails_apply and _realtime_guardrail_configured(litellm_metadata):
        return _LiveGuardrailsUnsupported()
    return None


def _raise_live_session_rejection(rejection: _LiveSessionRejection) -> NoReturn:
    match rejection:
        case _LiveProviderUnsupported(provider=provider):
            raise ValueError(f"Live sessions require the openai or azure provider, got {provider}")
        case _LiveGuardrailsUnsupported():
            raise ValueError("Guardrails are not supported on OpenAI Live sessions")
        case _:
            assert_never(rejection)


async def _azure_live_upstream(
    api_base: str | None, api_key: str | None, azure_ad_token: str | None, litellm_params: Mapping[str, object]
) -> LiveUpstream:
    credentials: Final = get_azure_credentials(
        api_base=api_base,
        api_key=api_key,
        litellm_params={**litellm_params, "azure_ad_token": azure_ad_token},
    )
    upstream: Final = azure_live_upstream(
        api_base=credentials.api_base or "",
        api_key=credentials.api_key,
        azure_ad_token=(
            None
            if credentials.api_key
            else await asyncio.to_thread(
                get_azure_ad_token, GenericLiteLLMParams(**{**litellm_params, "azure_ad_token": azure_ad_token})
            )
        ),
    )
    match upstream:
        case AzureLiveApiBaseMissing():
            raise ValueError("api_base is required for Azure Live session calls")
        case LiveUpstream():
            return upstream
        case _:
            assert_never(upstream)


@dataclass(frozen=True, slots=True)
class _RelayedUnchanged:
    frame: str
    denial: str | None = None


async def _alive_session(
    model: str,
    websocket: "WebSocket",
    custom_llm_provider: str,
    litellm_logging_obj: LiteLLMLogging,
    session_start: Mapping[str, object],
    api_base: str | None,
    api_key: str | None,
    azure_ad_token: str | None,
    litellm_metadata: Mapping[str, object],
    litellm_params: Mapping[str, object],
    attach: LiveAttach | None = None,
    client_frame_gate: LiveProviderFrameGate | None = None,
    upstream: LiveUpstream | None = None,
) -> None:
    meters_a_passthrough_session: Final = upstream is not None and attach is not None and attach.metered
    rejection: Final = _live_session_rejection(
        custom_llm_provider, litellm_metadata, guardrails_apply=not meters_a_passthrough_session
    )
    if rejection is not None:
        _raise_live_session_rejection(rejection)
    provider_frame_gate: Final = client_frame_gate

    async def _gated(client_frame: str) -> LiveRelayedFrame:
        if provider_frame_gate is None:
            return _RelayedUnchanged(frame=client_frame)
        return await provider_frame_gate(client_frame, custom_llm_provider)

    if upstream is not None:
        await openai_live_sessions.async_live_session(
            model=model,
            websocket=websocket,
            logging_obj=litellm_logging_obj,
            session_start=session_start,
            api_base=upstream.url,
            api_key=None,
            upstream=upstream,
            attach=attach,
            client_frame_gate=None if provider_frame_gate is None else _gated,
        )
        return
    if custom_llm_provider in AZURE_OPENAI_AUDIO_PROVIDERS:
        azure_upstream: Final = await _azure_live_upstream(api_base, api_key, azure_ad_token, litellm_params)
        await openai_live_sessions.async_live_session(
            model=model,
            websocket=websocket,
            logging_obj=litellm_logging_obj,
            session_start=session_start,
            api_base=azure_upstream.url,
            api_key=api_key,
            upstream=azure_upstream,
            attach=attach,
            client_frame_gate=None if provider_frame_gate is None else _gated,
        )
        return
    resolved_api_base: Final = api_base or litellm.api_base or "https://api.openai.com/"
    await openai_live_sessions.async_live_session(
        model=model,
        websocket=websocket,
        logging_obj=litellm_logging_obj,
        session_start=session_start,
        api_base=resolved_api_base,
        api_key=await resolve_openai_bearer_token_async(
            static_api_key=openai_static_api_key(api_key), api_base=resolved_api_base, litellm_params=litellm_params
        ),
        attach=attach,
        client_frame_gate=None if provider_frame_gate is None else _gated,
    )


async def live_session_upstream(deployment_params: Mapping[str, object]) -> tuple[str, LiveUpstream] | None:
    """Resolve a deployment to its provider model and Live endpoint, or None when the provider has no Live API."""
    litellm_params: Final = {**deployment_params, **await acredential_updates(deployment_params)}
    params: Final = GenericLiteLLMParams.model_validate(litellm_params)
    model, custom_llm_provider, dynamic_api_key, dynamic_api_base = get_llm_provider(
        model=str(litellm_params.get("model") or ""),
        custom_llm_provider=params.custom_llm_provider,
        api_base=params.api_base,
        api_key=params.api_key,
    )
    api_base: Final = dynamic_api_base or params.api_base
    if custom_llm_provider in AZURE_OPENAI_AUDIO_PROVIDERS:
        azure_ad_token: Final = litellm_params.get("azure_ad_token")
        return model, await _azure_live_upstream(
            api_base, dynamic_api_key, azure_ad_token if isinstance(azure_ad_token, str) else None, litellm_params
        )
    if custom_llm_provider != "openai":
        return None
    resolved_api_base: Final = api_base or litellm.api_base or "https://api.openai.com/"
    return model, openai_live_sessions.openai_upstream(
        resolved_api_base,
        await resolve_openai_bearer_token_async(
            static_api_key=openai_static_api_key(dynamic_api_key),
            api_base=resolved_api_base,
            litellm_params=litellm_params,
        ),
    )


def _zoom_ai_supports_realtime(model: str) -> bool:
    model_info: Final = lookup_model_info_for_registration(model, "zoom_ai")
    endpoints: Final = (
        () if isinstance(model_info, ModelInfoLookupMiss) else model_info.get("supported_endpoints") or ()
    )
    if isinstance(model_info, ModelInfoLookupMiss) or not endpoints:
        return model in ZOOM_AI_REALTIME_MODELS
    return model_info["key"].removeprefix("zoom_ai/") == model and "/v1/realtime" in endpoints


async def _zoom_ai_realtime(
    websocket: "WebSocket",
    logging_obj: LiteLLMLogging,
    model: str,
    deployment_params: Mapping[str, object],
    *,
    api_base: str | None,
    api_key: str | None,
    timeout: float | None,
    query_params: RealtimeQueryParams | None,
    user_api_key_dict: object | None,
    litellm_metadata: Mapping[str, object],
    drop_params: bool,
) -> None:
    if not _zoom_ai_supports_realtime(model):
        unsupported_model: Final = zoom_ai_unsupported_realtime_model_message(model)
        await _refuse_session(
            websocket,
            logging_obj,
            unsupported_model,
            BadRequestError(message=unsupported_model, model=model, llm_provider="zoom_ai"),
            error_type="invalid_request_error",
            fallback_reason="This Zoom AI model does not support /v1/realtime",
        )
        return
    if client_sent_openai_beta_realtime_header(websocket):
        await _refuse_session(
            websocket,
            logging_obj,
            ZOOM_AI_GA_ONLY_MESSAGE,
            BadRequestError(message=ZOOM_AI_GA_ONLY_MESSAGE, model=model, llm_provider="zoom_ai"),
            error_type="invalid_request_error",
            fallback_reason="Zoom AI Voice Agent supports only the GA realtime protocol",
        )
        return
    if (query_params or {}).get("intent") == "transcription":
        await _refuse_session(
            websocket,
            logging_obj,
            ZOOM_AI_NO_TRANSCRIPTION_INTENT_MESSAGE,
            BadRequestError(message=ZOOM_AI_NO_TRANSCRIPTION_INTENT_MESSAGE, model=model, llm_provider="zoom_ai"),
            error_type="invalid_request_error",
            fallback_reason="Zoom AI Voice Agent does not support intent=transcription",
        )
        return
    think_provider: Final = zoom_ai_think_provider(model, deployment_params)
    logging_obj.model_call_details[ZOOM_AI_BYOL_LLM_KEY] = (
        None if think_provider is None else think_provider.cost_map_name()
    )
    await ZoomAIRealtime(think_provider=think_provider).async_realtime(
        model=model,
        websocket=websocket,
        logging_obj=logging_obj,
        api_base=api_base or ZOOM_AI_VOICE_AGENT_URL,
        api_key=api_key,
        client=None,
        timeout=timeout,
        query_params=query_params,
        user_api_key_dict=user_api_key_dict,
        litellm_metadata=litellm_metadata,
        drop_params=drop_params,
    )


@wrapper_client
async def _arealtime(
    model: str,
    websocket: "WebSocket",  # fastapi websocket
    api_base: str | None = None,
    api_key: str | None = None,
    api_version: str | None = None,
    azure_ad_token: str | None = None,
    client: object | None = None,
    timeout: float | None = None,
    query_params: RealtimeQueryParams | None = None,
    live_session_start: Mapping[str, object] | None = None,
    realtime_mode: str = "realtime",
    live_attach: LiveAttach | None = None,
    live_client_frame_gate: LiveProviderFrameGate | None = None,
    live_upstream: LiveUpstream | None = None,
    **kwargs: object,
) -> None:
    """
    Handle the realtime API call.

    For PROXY use only.
    """
    raise_if_session_committed(client_websocket_scope(websocket))
    headers = cast(dict | None, kwargs.get("headers"))
    extra_headers: Final = cast(dict | None, kwargs.get("extra_headers"))
    if headers is None:
        headers = {}
    if extra_headers is not None:
        headers.update(extra_headers)
    raw_logging_obj: Final = kwargs.get("litellm_logging_obj")
    user: Final = kwargs.get("user", None)
    litellm_params: Final = GenericLiteLLMParams(**kwargs)

    model, _custom_llm_provider, dynamic_api_key, dynamic_api_base = get_llm_provider(
        model=model,
        custom_llm_provider=litellm_params.custom_llm_provider,
        api_base=api_base,
        api_key=api_key,
    )
    deployment_api_base: Final = dynamic_api_base or litellm_params.api_base
    openai_websocket_api_base: Final = (
        OpenAIRealtimeHTTPConfig().get_api_base(deployment_api_base)
        if _custom_llm_provider == "openai" and (query_params or {}).get("call_id")
        else deployment_api_base or litellm.api_base or "https://api.openai.com/"
    )

    litellm_params_dict: Final[dict[str, object]] = {  # mutable-ok: update_from_kwargs pops from it
        **get_litellm_params(**kwargs),
        "data_residency": infer_openai_data_residency(_custom_llm_provider, openai_websocket_api_base),
        CallTypes.arealtime.value: True,
    }

    upstream_query_params: Final = _query_params_with_provider_model(query_params, model)

    litellm_logging_obj: Final = logging_obj_of(raw_logging_obj)
    litellm_logging_obj.update_from_kwargs(
        kwargs=kwargs,
        model=model,
        user=user,
        optional_params={},
        litellm_params=litellm_params_dict,
        custom_llm_provider=_custom_llm_provider,
    )

    session_litellm_metadata: Final = (
        _build_litellm_metadata(kwargs) if live_session_start is not None else dict(_session_litellm_metadata(kwargs))
    )
    translation_rejection: Final = (
        _translation_rejection(_custom_llm_provider, _WEBSOCKET_TRANSLATION_PROVIDERS, session_litellm_metadata)
        if realtime_mode == "translation"
        else None
    )
    if translation_rejection is not None:
        await _refuse_translation_session(
            websocket, translation_rejection, litellm_logging_obj, model, _custom_llm_provider
        )
        return

    deployment_params: Final = _OBJECT_MAPPING.validate_python(kwargs)
    if live_session_start is not None:
        await _alive_session(
            model=model,
            websocket=websocket,
            custom_llm_provider=_custom_llm_provider,
            litellm_logging_obj=litellm_logging_obj,
            session_start=live_session_start,
            api_base=dynamic_api_base or litellm_params.api_base,
            api_key=dynamic_api_key,
            azure_ad_token=azure_ad_token,
            litellm_metadata=session_litellm_metadata,
            litellm_params=deployment_params,
            attach=live_attach,
            client_frame_gate=live_client_frame_gate,
            upstream=live_upstream,
        )
        return

    drop_params: Final = litellm.drop_params is True or normalize_drop_params(kwargs.get("drop_params")) is True
    provider_config: BaseRealtimeConfig | None = None
    if _custom_llm_provider in LlmProviders._member_map_.values():
        provider_config = ProviderConfigManager.get_provider_realtime_config(
            model=model,
            provider=LlmProviders(_custom_llm_provider),
            drop_params=drop_params,
            litellm_params=deployment_params,
        )
    if (
        provider_config is not None
        and (upstream_query_params or {}).get("intent") == "transcription"
        and not provider_config.accepts_transcription_intent()
    ):
        await _refuse_transcription_intent(websocket, litellm_logging_obj, model, _custom_llm_provider)
        return
    if provider_config is not None:
        await base_llm_http_handler.async_realtime(
            model=model,
            websocket=websocket,
            logging_obj=litellm_logging_obj,
            provider_config=provider_config,
            api_base=api_base,
            api_key=api_key,
            client=client,
            timeout=timeout,
            headers=headers,
            user_api_key_dict=kwargs.get("user_api_key_dict"),
            litellm_metadata=session_litellm_metadata,
            query_params=upstream_query_params,
        )
    elif _custom_llm_provider in AZURE_OPENAI_AUDIO_PROVIDERS:
        from litellm.llms.azure.common_utils import has_explicit_azure_entra_credentials

        api_base = dynamic_api_base or litellm_params.api_base or litellm.api_base or get_secret_str("AZURE_API_BASE")
        # set API KEY
        has_explicit_entra: Final = bool(
            azure_ad_token
            or has_explicit_azure_entra_credentials(litellm_params)
            or has_explicit_azure_entra_credentials(kwargs)
        )
        api_key = (
            dynamic_api_key
            if dynamic_api_key or has_explicit_entra
            else (litellm.api_key or litellm.openai_key or get_secret_str("AZURE_API_KEY"))
        )

        api_version = api_version or litellm_params.api_version or "2024-10-01-preview"

        configured_realtime_protocol: Final = (
            kwargs.get("realtime_protocol")
            or litellm_params.get("realtime_protocol")
            or os.environ.get("LITELLM_AZURE_REALTIME_PROTOCOL")
        )
        resolved_azure_ad_token: Final = (
            None
            if api_key
            else await asyncio.to_thread(
                get_azure_ad_token,
                GenericLiteLLMParams(**kwargs, azure_ad_token=azure_ad_token),
            )
        )
        realtime_protocol: Final = azure_realtime_protocol_for_client(
            configured_realtime_protocol,
            model=model,
            base_model=_deployment_base_model(kwargs, _custom_llm_provider),
            query_params=upstream_query_params,
            realtime_mode=realtime_mode,
            websocket=websocket,
        )
        await azure_realtime.async_realtime(
            model=model,
            websocket=websocket,
            api_base=api_base,
            api_key=api_key,
            api_version=api_version,
            azure_ad_token=resolved_azure_ad_token,
            client=None,
            timeout=timeout,
            logging_obj=litellm_logging_obj,
            realtime_protocol=realtime_protocol.name,
            query_params=upstream_query_params,
            realtime_mode=realtime_mode,
            user_api_key_dict=kwargs.get("user_api_key_dict"),
            litellm_metadata=session_litellm_metadata,
            bridges_beta_client_to_ga=realtime_protocol.bridges_beta_client_to_ga,
            drop_params=drop_params,
        )
    elif _custom_llm_provider == "openai":
        api_base = openai_websocket_api_base
        api_key = await resolve_openai_bearer_token_async(
            static_api_key=openai_static_api_key(dynamic_api_key), api_base=api_base, litellm_params=kwargs
        )

        await openai_realtime.async_realtime(
            model=model,
            websocket=websocket,
            logging_obj=litellm_logging_obj,
            api_base=api_base,
            api_key=api_key,
            client=None,
            timeout=timeout,
            query_params=upstream_query_params,
            realtime_mode=realtime_mode,
            user_api_key_dict=kwargs.get("user_api_key_dict"),
            litellm_metadata=session_litellm_metadata,
            drop_params=drop_params,
        )
    elif _custom_llm_provider == "bedrock":
        # Extract AWS parameters from kwargs
        aws_region_name: Final = str_param(kwargs, "aws_region_name")
        aws_access_key_id: Final = str_param(kwargs, "aws_access_key_id")
        aws_secret_access_key: Final = str_param(kwargs, "aws_secret_access_key")
        aws_session_token: Final = str_param(kwargs, "aws_session_token")
        aws_role_name: Final = str_param(kwargs, "aws_role_name")
        aws_session_name: Final = str_param(kwargs, "aws_session_name")
        aws_profile_name: Final = str_param(kwargs, "aws_profile_name")
        aws_web_identity_token: Final = str_param(kwargs, "aws_web_identity_token")
        aws_sts_endpoint: Final = str_param(kwargs, "aws_sts_endpoint")
        aws_bedrock_runtime_endpoint: Final = str_param(kwargs, "aws_bedrock_runtime_endpoint")
        aws_external_id: Final = str_param(kwargs, "aws_external_id")
        aws_session_tags: Final = kwargs.get("aws_session_tags")

        await bedrock_realtime.async_realtime(
            model=model,
            websocket=websocket,
            logging_obj=litellm_logging_obj,
            api_base=dynamic_api_base or api_base,
            api_key=dynamic_api_key or api_key,
            timeout=timeout,
            aws_region_name=aws_region_name,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            aws_role_name=aws_role_name,
            aws_session_name=aws_session_name,
            aws_profile_name=aws_profile_name,
            aws_web_identity_token=aws_web_identity_token,
            aws_sts_endpoint=aws_sts_endpoint,
            aws_bedrock_runtime_endpoint=aws_bedrock_runtime_endpoint,
            aws_external_id=aws_external_id,
            aws_session_tags=aws_session_tags,
            drop_params=drop_params,
            user_api_key_dict=kwargs.get("user_api_key_dict"),
            litellm_metadata=session_litellm_metadata,
        )
    elif _custom_llm_provider == "xai":
        api_base = (
            dynamic_api_base or litellm_params.api_base or get_secret_str("XAI_API_BASE") or "https://api.x.ai/v1"
        )
        # set API KEY
        api_key = XAIModelInfo.get_api_key(dynamic_api_key, legacy_generic_before_env=True)

        await xai_realtime.async_realtime(
            model=model,
            websocket=websocket,
            logging_obj=litellm_logging_obj,
            api_base=api_base,
            api_key=api_key,
            client=None,
            timeout=timeout,
            query_params=upstream_query_params,
            user_api_key_dict=kwargs.get("user_api_key_dict"),
            litellm_metadata=session_litellm_metadata,
        )
    elif _custom_llm_provider == "zoom_ai":
        await _zoom_ai_realtime(
            websocket,
            litellm_logging_obj,
            model,
            deployment_params,
            api_base=api_base,
            api_key=dynamic_api_key,
            timeout=timeout,
            query_params=upstream_query_params,
            user_api_key_dict=kwargs.get("user_api_key_dict"),
            litellm_metadata=session_litellm_metadata,
            drop_params=drop_params,
        )
    elif _custom_llm_provider == "vertex_ai":
        vertex_credentials: Final = _vertex_credentials_of(
            kwargs.get("vertex_credentials")
            or kwargs.get("vertex_ai_credentials")
            or get_secret_str("VERTEXAI_CREDENTIALS")
        )
        vertex_project: Final = optional_str(
            kwargs.get("vertex_project")
            or kwargs.get("vertex_ai_project")
            or litellm.vertex_project
            or get_secret_str("VERTEXAI_PROJECT")
        )
        vertex_location: Final = optional_str(
            kwargs.get("vertex_location")
            or kwargs.get("vertex_ai_location")
            or litellm.vertex_location
            or get_secret_str("VERTEXAI_LOCATION")
        )

        (
            access_token,
            resolved_project,
        ) = await _resolve_vertex_access_token_bounded(
            credentials=vertex_credentials,
            project_id=vertex_project,
            resolver=vertex_access_token_resolver,
            timeout_seconds=REALTIME_CREDENTIAL_RESOLUTION_TIMEOUT_SECONDS,
        )

        async def resolve_vertex_access_token() -> str:
            refreshed_token, _ = await _resolve_vertex_access_token_bounded(
                credentials=vertex_credentials,
                project_id=resolved_project,
                resolver=vertex_access_token_resolver,
                timeout_seconds=REALTIME_CREDENTIAL_RESOLUTION_TIMEOUT_SECONDS,
            )
            return refreshed_token

        vertex_provider_config: Final = vertex_realtime_config(
            model,
            access_token=access_token,
            resolve_access_token=resolve_vertex_access_token,
            project=resolved_project,
            location=vertex_location,
            drop_params=drop_params,
        )

        await base_llm_http_handler.async_realtime(
            model=model,
            websocket=websocket,
            logging_obj=litellm_logging_obj,
            provider_config=vertex_provider_config,
            api_base=dynamic_api_base or litellm_params.api_base,
            api_key=None,
            client=client,
            timeout=timeout,
            headers=headers,
            user_api_key_dict=kwargs.get("user_api_key_dict"),
            litellm_metadata=session_litellm_metadata,
            query_params=upstream_query_params,
        )
    else:
        raise ValueError(f"Unsupported model: {model}")


def _is_transcription_only_realtime_model(model: str, custom_llm_provider: str) -> bool:
    try:
        model_info: Final = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:  # noqa: BLE001  # get_model_info raises bare Exception for unmapped models
        return False
    if model_info.get("mode") == "audio_transcription":
        return True
    return "/v1/realtime/transcription_sessions" in (model_info.get("supported_endpoints") or ())


_REALTIME_SERVED_ENDPOINTS: Final = ("/v1/realtime", "/v1/audio/transcriptions", "/v1/live")
_GATEWAY_FIRST_EVENT_WAIT_SECONDS: Final = 3.0
_VERTEX_LIVE_SETUP_REPLY_WAIT_SECONDS: Final = 10.0
_ZOOM_SESSION_REPLY_WAIT_SECONDS: Final = 10.0


def _cost_map_lists_outside_realtime(model: str) -> bool:
    model_info: Final = lookup_model_info_for_registration(model, "openai")
    endpoints: Final = (
        () if isinstance(model_info, ModelInfoLookupMiss) else model_info.get("supported_endpoints") or ()
    )
    return bool(endpoints) and not any(endpoint.startswith(_REALTIME_SERVED_ENDPOINTS) for endpoint in endpoints)


_TRANSCRIPTION_QUERY_PARAMS: Final[RealtimeQueryParams] = {"intent": "transcription"}


def _azure_realtime_health_protocol(
    model: str, realtime_protocol: str | None, model_params: Mapping[str, object]
) -> tuple[str, RealtimeQueryParams | None]:
    query_params: Final = _TRANSCRIPTION_QUERY_PARAMS if _is_transcription_only_realtime_model(model, "azure") else None
    configured_raw: Final = (
        realtime_protocol or model_params.get("realtime_protocol") or os.environ.get("LITELLM_AZURE_REALTIME_PROTOCOL")
    )
    configured: Final = configured_raw if isinstance(configured_raw, str) else None
    if configured is not None:
        return configured, query_params
    return "GA", query_params


async def _realtime_health_check_auth_headers(
    custom_llm_provider: str, api_key: str | None, model_params: Mapping[str, object]
) -> Mapping[str, str]:
    if custom_llm_provider == "azure":
        azure_ad_token: Final = (
            None
            if api_key
            else await asyncio.to_thread(
                get_azure_ad_token,
                GenericLiteLLMParams.model_validate(dict(model_params)),
            )
        )
        return azure_realtime.get_auth_headers(
            api_key=api_key,
            azure_ad_token=azure_ad_token,
        )
    if api_key is None:
        return _EMPTY_AUTH_HEADERS
    return MappingProxyType({"Authorization": f"Bearer {api_key}"})


async def realtime_health_check(
    model: str,
    custom_llm_provider: str,
    api_key: str | None,
    api_base: str | None = None,
    api_version: str | None = None,
    realtime_protocol: str | None = None,
    model_params: Mapping[str, object] | None = None,
    gateway_first_event_wait_seconds: float = _GATEWAY_FIRST_EVENT_WAIT_SECONDS,
    vertex_setup_reply_wait_seconds: float = _VERTEX_LIVE_SETUP_REPLY_WAIT_SECONDS,
    zoom_session_reply_wait_seconds: float = _ZOOM_SESSION_REPLY_WAIT_SECONDS,
) -> bool:
    """
    Health check for realtime API - tries connection to the realtime API websocket

    Args:
        model: str - model name
        api_base: str - api base
        api_version: Optional[str] - api version
        api_key: str - api key
        custom_llm_provider: str - custom llm provider
        realtime_protocol: Optional[str] - protocol version ("GA"/"v1" for GA path, "beta" for beta path);
            None resolves it for Azure from model_params/env and otherwise probes GA, the upstream a client
            without the OpenAI-Beta header is bridged to, with transcription-only models adding intent=transcription

    Returns:
        bool - True once the connection is open, on Vertex AI once Live answers the session's setup frame with
            setupComplete within `vertex_setup_reply_wait_seconds`, and on OpenAI's own hosts once the first server event is not an
            error, since OpenAI accepts the websocket handshake with missing or invalid credentials and only reports
            the failure in its first server event. Behind any other OpenAI api_base the first event is read for
            `gateway_first_event_wait_seconds` only, and a gateway that stays silent that long counts as healthy.
            An `invalid_model` error also counts as healthy unless litellm's
            cost map lists only endpoints realtime never serves for the model: OpenAI checks the key first, and Live
            and transcription models are served through other endpoints. The listed `mode` is not read, since a
            deployment's own `mode: realtime` replaces it when the router registers the deployment
    Raises:
        Exception - if the connection is not successful or if OpenAI's first server event is any other error
    """
    import websockets

    resolved_params: Final = _model_params_with_stored_credentials(model_params or _EMPTY_MODEL_PARAMS)
    resolved_api_base: Final = cast(  # cast-ok: provider parameters expose optional string endpoints
        str | None, api_base or resolved_params.get("api_base")
    )
    resolved_api_key: Final = await aresolve_api_key_secret_reference(
        cast(  # cast-ok: provider parameters expose optional string credentials
            str | None, api_key or resolved_params.get("api_key")
        ),
        model=model,
        llm_provider=custom_llm_provider,
        upstream=MappingProxyType({**resolved_params, "api_base": resolved_api_base}),
    )
    resolved_api_version: Final = cast(  # cast-ok: provider parameters expose optional string versions
        str | None, api_version or resolved_params.get("api_version")
    )
    url: str | None = None
    openai_api_base: Final = resolved_api_base or litellm.api_base or "https://api.openai.com/"
    health_check_api_key: Final = (
        await resolve_openai_bearer_token_async(
            static_api_key=openai_static_api_key(resolved_api_key),
            api_base=openai_api_base,
            litellm_params=resolved_params,
        )
        if custom_llm_provider == LlmProviders.OPENAI.value
        else resolved_api_key
    )
    auth_headers: Final = await _realtime_health_check_auth_headers(
        custom_llm_provider=custom_llm_provider,
        api_key=health_check_api_key,
        model_params=resolved_params,
    )
    if custom_llm_provider == "azure":
        resolved_protocol, azure_query_params = _azure_realtime_health_protocol(
            model=model,
            realtime_protocol=realtime_protocol,
            model_params=resolved_params,
        )
        url = azure_realtime.construct_url(
            api_base=resolved_api_base or "",
            model=model,
            api_version=resolved_api_version or "2024-10-01-preview",
            realtime_protocol=resolved_protocol,
            query_params=azure_query_params,
        )
    elif custom_llm_provider == "openai":
        url = openai_realtime.construct_url(api_base=openai_api_base, query_params={"model": model})
    elif custom_llm_provider == "elevenlabs":
        from ..llms.elevenlabs.realtime.transformation import elevenlabs_realtime_config

        config: Final = elevenlabs_realtime_config(resolved_params, model=model, drop_params=False)
        return await config.health_check(model, resolved_api_base, health_check_api_key)
    elif custom_llm_provider == "soniox":
        return await soniox_realtime_health_check(
            model=model,
            api_base=resolved_api_base,
            api_key=health_check_api_key,
            options=SonioxRealtimeOptions.model_validate(dict(resolved_params)),
        )
    elif custom_llm_provider == "xai":
        url = xai_realtime.construct_url(
            api_base=resolved_api_base or "https://api.x.ai/v1", query_params={"model": model}
        )
    elif custom_llm_provider == "zoom_ai":
        if not _zoom_ai_supports_realtime(model):
            raise ValueError(zoom_ai_unsupported_realtime_model_message(model))
        return await ZoomAIRealtime(think_provider=zoom_ai_think_provider(model, resolved_params)).health_check(
            api_base=resolved_api_base,
            api_key=health_check_api_key,
            session_reply_wait_seconds=zoom_session_reply_wait_seconds,
        )
    elif custom_llm_provider == "vertex_ai":
        if is_vertex_speech_to_text_model(model):
            raise ValueError(
                f"Realtime health checks are not supported for Speech-to-Text streaming model {model};"
                " health check it with mode audio_transcription"
            )
        vertex_model_params: Final = dict(resolved_params)
        resolved_location: Final = vertex_llm_base.get_vertex_region(
            vertex_region=VertexBase.safe_get_vertex_ai_location(vertex_model_params),
            model=model,
        )
        (
            access_token,
            resolved_project,
        ) = await _resolve_vertex_access_token_bounded(
            credentials=VertexBase.safe_get_vertex_ai_credentials(vertex_model_params),
            project_id=VertexBase.safe_get_vertex_ai_project(vertex_model_params),
            resolver=vertex_access_token_resolver,
            timeout_seconds=REALTIME_CREDENTIAL_RESOLUTION_TIMEOUT_SECONDS,
        )
        vertex_realtime_config: Final = VertexAIRealtimeConfig(
            access_token=access_token,
            project=resolved_project,
            location=resolved_location,
        )
        url = vertex_realtime_config.get_complete_url(api_base=resolved_api_base, model=model)
        headers: Final = vertex_realtime_config.validate_environment(headers={}, model=model, api_key=None)
        async with websockets.connect(
            url,
            additional_headers=headers,
            max_size=REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
            ssl=realtime_ssl_for_url(url),
        ) as vertex_connection:
            await vertex_connection.send(vertex_realtime_config.session_configuration_request(model))
            try:
                setup_reply: Final = await asyncio.wait_for(vertex_connection.recv(), vertex_setup_reply_wait_seconds)
            except asyncio.TimeoutError:
                raise VertexAIError(
                    status_code=504,
                    message=f"Vertex AI Live did not answer the session setup within {vertex_setup_reply_wait_seconds}s",
                ) from None
            return confirm_live_setup_completed(setup_reply)
    else:
        raise ValueError(f"Unsupported model: {model}")
    async with websockets.connect(
        url,
        additional_headers=auth_headers,
        max_size=REALTIME_WEBSOCKET_MAX_MESSAGE_SIZE_BYTES,
        ssl=realtime_ssl_for_url(url),
    ) as connection:
        if custom_llm_provider != "openai":
            return True
        if not is_openai_backed_api_base(url):
            return await confirm_gateway_session_started(
                connection,
                model,
                sent_credentials=bool(auth_headers),
                model_listed_outside_realtime=_cost_map_lists_outside_realtime(model),
                first_event_wait_seconds=gateway_first_event_wait_seconds,
            )
        return await confirm_session_started(
            connection,
            model,
            sent_credentials=bool(auth_headers),
            model_listed_outside_realtime=_cost_map_lists_outside_realtime(model),
        )


_realtime_health_check = realtime_health_check
