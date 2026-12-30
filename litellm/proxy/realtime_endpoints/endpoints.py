#### Realtime WebRTC Endpoints #####

import json
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, Protocol

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi import status as http_status
from fastapi.responses import PlainTextResponse
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    keyword_arguments,
    require_attributes,
    require_get,
)
from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import can_key_call_resolved_model, get_key_object
from litellm.proxy.auth.auth_utils import bearer_credential, enforce_request_key_ip_allowlist
from litellm.proxy.auth.team_grants import in_loaded_team_organization
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.custom_openapi_spec import inline_request_body
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_value_helper,
    encrypt_value_helper,
)
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)
from litellm.proxy.common_utils.openai_error_payload import (
    error_status_code,
    openai_error_param,
    openai_error_type,
    relayable_raised_headers,
)
from litellm.proxy.hooks.parallel_request_limiter_v3 import pass_parallel_slot_to_realtime_session
from litellm.proxy.management_endpoints.common_utils import strict_org_membership_enabled
from litellm.proxy.realtime_endpoints.sideband import (
    join_sideband,
    realtime_call_id,
    webrtc_calls_are_metered,
)
from litellm.router_rust.invoke.endpoints import PINNED_DEPLOYMENT_KEY
from litellm.types.realtime import (
    RealtimeClientSecretRequest,
    RealtimeClientSecretResponse,
    RealtimeTranscriptionSessionRequest,
    RealtimeTranscriptionSessionResponse,
)
from litellm.types.utils import CallTypes

if TYPE_CHECKING:
    from litellm.router import Router

router: Final = APIRouter()

_REALTIME_TOKEN_VERSION: Final = "realtime_v1"
_DEFAULT_REALTIME_MODEL: Final = "gpt-4o-realtime-preview"
_DEFAULT_TRANSCRIPTION_MODEL: Final = "gpt-realtime-whisper"
_ALLOWED_SESSION_TYPES: Final = ("realtime", "transcription", "translation")


@contextmanager
def _invalid_request_body_answers_400() -> Generator[None, None, None]:
    try:
        yield
    except ValidationError as error:
        raise ProxyException(message=str(error), type="invalid_request_error", param=None, code=400) from error


_TRANSLATION_SECRET_BODY: Final = {
    "requestBody": inline_request_body(
        RealtimeClientSecretRequest,
        {"model": "gpt-realtime-translate", "session": {"type": "translation", "model": "gpt-realtime-translate"}},
    )
}
_TRANSLATION_SDP_BODY: Final = {
    "requestBody": {"required": True, "content": {"application/sdp": {"schema": {"type": "string"}}}}
}


@with_config(ConfigDict(strict=True, extra="allow"))
class _RealtimeTokenPayload(TypedDict, total=False):
    v: NotRequired[ReadOnly[object]]
    ephemeral_key: NotRequired[ReadOnly[str]]
    model_id: NotRequired[ReadOnly[str]]
    user_id: NotRequired[ReadOnly[str | None]]
    team_id: NotRequired[ReadOnly[str | None]]
    expires_at: NotRequired[ReadOnly[object]]
    session_type: NotRequired[ReadOnly[str | None]]
    deployment_id: NotRequired[ReadOnly[str | None]]


_REALTIME_TOKEN_PAYLOAD_ADAPTER: Final = TypeAdapter(_RealtimeTokenPayload)
_UPSTREAM_JSON: Final = TypeAdapter(object)
_UPSTREAM_REPLY: Final = TypeAdapter(object)


class _UpstreamResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def text(self) -> str: ...

    @property
    def content(self) -> bytes: ...

    @property
    def headers(self) -> Mapping[str, str]: ...

    def json(self) -> object: ...


def _coerce_realtime_session_type(session_type: str | None) -> str:
    if session_type in _ALLOWED_SESSION_TYPES:
        return session_type
    return "realtime"


def _append_model_candidate(candidates: list[str], model: object) -> None:
    if isinstance(model, str) and model and model not in candidates:
        candidates.append(model)


def _dict_or_none(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, dict) else None


def _transcription_model_candidates_from_session(session: Mapping[str, object]) -> list[str]:
    candidates: Final[list[str]] = []

    audio: Final = _dict_or_none(session.get("audio"))
    if audio is not None:
        audio_input: Final = _dict_or_none(audio.get("input"))
        if audio_input is not None:
            nested_transcription: Final = _dict_or_none(audio_input.get("transcription"))
            if nested_transcription is not None:
                _append_model_candidate(
                    candidates,
                    nested_transcription.get("model"),
                )

    flat_transcription: Final = _dict_or_none(session.get("input_audio_transcription"))
    if flat_transcription is not None:
        _append_model_candidate(candidates, flat_transcription.get("model"))

    return candidates


def _set_transcription_model_on_session(
    session: dict[str, object],
    model: str,
    create_if_missing: bool = False,
) -> None:
    updated_existing_config = False

    flat_transcription: Final = _dict_or_none(session.get("input_audio_transcription"))
    if flat_transcription is not None:
        session["input_audio_transcription"] = {
            **flat_transcription,
            "model": model,
        }
        updated_existing_config = True

    audio = _dict_or_none(session.get("audio"))
    if audio is not None:
        audio_input = _dict_or_none(audio.get("input"))
        if audio_input is not None:
            nested_transcription: Final = _dict_or_none(audio_input.get("transcription"))
            if nested_transcription is not None:
                session["audio"] = {
                    **audio,
                    "input": {
                        **audio_input,
                        "transcription": {
                            **nested_transcription,
                            "model": model,
                        },
                    },
                }
                updated_existing_config = True

    if updated_existing_config or not create_if_missing:
        return

    audio = audio if audio is not None else dict[str, object]()
    audio_input = _dict_or_none(audio.get("input"))
    audio_input = audio_input if audio_input is not None else dict[str, object]()
    session["audio"] = {
        **audio,
        "input": {
            **audio_input,
            "transcription": {"model": model},
        },
    }


def nested_transcription_upstream_model(model: str, team_id: str | None, llm_router: "Router | None") -> str:
    deployment_model: Final = (
        llm_router.registry().resolve(model, kind="upstream", team_id=team_id) if llm_router is not None else None
    )
    if deployment_model is None:
        return model
    try:
        return litellm.get_llm_provider(model=deployment_model)[0]
    except litellm.BadRequestError:
        return deployment_model


async def _authorize_and_bind_nested_transcription_models(
    session_data: dict[str, object],  # mutable-ok: session payload is rewritten in place for provider serialization
    user_api_key_dict: UserAPIKeyAuth,
    llm_model_list: list[object] | None,  # mutable-ok: inherited auth helper accepts the proxy model list
    llm_router: "Router | None",
) -> None:
    nested_models: Final = tuple(_transcription_model_candidates_from_session(session_data))
    for nested_model in nested_models:
        await can_key_call_resolved_model(
            model=nested_model,
            valid_token=user_api_key_dict,
            llm_model_list=llm_model_list,
            llm_router=llm_router,
        )
    if nested_models:
        _set_transcription_model_on_session(
            session=session_data,
            model=nested_transcription_upstream_model(nested_models[0], user_api_key_dict.team_id, llm_router),
        )


async def _prepare_client_secret_session(
    req: RealtimeClientSecretRequest,
    user_api_key_dict: UserAPIKeyAuth,
    llm_model_list: list[object] | None,
    llm_router: "Router | None",
    forced_session_type: str | None = None,
) -> tuple[str, dict[str, object] | None, str]:
    requested_session_type: Final = req.session.type if req.session else None
    if forced_session_type is None and requested_session_type == "translation":
        raise HTTPException(status_code=400, detail="Translation sessions require the translations endpoint")
    session_type: Final = forced_session_type or _coerce_realtime_session_type(requested_session_type)
    session_data: Final[dict[str, object] | None] = (
        req.session.model_dump(exclude_unset=True) if req.session else ({} if session_type == "translation" else None)
    )
    if session_data is not None:
        session_data["type"] = session_type

    session_model: Final = req.session.model if req.session else None
    requested_model: Final = session_model or req.model
    default_model: Final = "gpt-realtime-translate" if session_type == "translation" else _DEFAULT_REALTIME_MODEL
    model: str = requested_model or default_model
    if session_type != "transcription":
        await can_key_call_resolved_model(
            model=model,
            valid_token=user_api_key_dict,
            llm_model_list=llm_model_list,
            llm_router=llm_router,
        )
        if session_data is not None and (requested_model or session_type == "translation"):
            session_data["model"] = model
            if session_type == "translation":
                await _authorize_and_bind_nested_transcription_models(
                    session_data=session_data,
                    user_api_key_dict=user_api_key_dict,
                    llm_model_list=llm_model_list,
                    llm_router=llm_router,
                )
        return model, session_data, session_type

    transcription_model_candidates: Final = _transcription_model_candidates_from_session(session_data or {})
    if not transcription_model_candidates:
        _append_model_candidate(transcription_model_candidates, session_model)
        _append_model_candidate(transcription_model_candidates, req.model)
    if not transcription_model_candidates:
        transcription_model_candidates.append(_DEFAULT_TRANSCRIPTION_MODEL)

    model = transcription_model_candidates[0]
    for transcription_model in transcription_model_candidates:
        await can_key_call_resolved_model(
            model=transcription_model,
            valid_token=user_api_key_dict,
            llm_model_list=llm_model_list,
            llm_router=llm_router,
        )
    if session_data is not None:
        _set_transcription_model_on_session(
            session=session_data,
            model=model,
            create_if_missing=True,
        )
        session_data.pop("model", None)
    return model, session_data, session_type


def _encode_realtime_token_payload(
    ephemeral_key: object,
    model_id: str,
    user_id: str | None,
    team_id: str | None,
    expires_at: int | None,
    session_type: str = "realtime",
    caller_auth: Mapping[str, object] | None = None,
    deployment_id: str | None = None,
    key: str | None = None,
) -> str:
    """
    Encode metadata with the upstream ephemeral key so /realtime/calls can
    route without requiring model as a query param.
    """
    payload: Final[Mapping[str, object]] = {
        "v": _REALTIME_TOKEN_VERSION,
        "ephemeral_key": ephemeral_key,
        "model_id": model_id,
        "user_id": user_id or "",
        "team_id": team_id or "",
        "expires_at": expires_at,
        "session_type": session_type,
        **({} if caller_auth is None else {"caller_auth": caller_auth}),
        **({} if key is None else {"key": key}),
        **({} if deployment_id is None else {"deployment_id": deployment_id}),
    }
    return json.dumps(payload, separators=(",", ":"))


_NOT_CARRIED_IN_TOKEN: Final = frozenset({"api_key", "parent_otel_span"})
_REVOKED_KEY_REFUSAL: Final = json.dumps({"error": "The key that created this token can no longer be used"})


async def _stored_key(key_hash: str | None) -> UserAPIKeyAuth | None:
    """The key as the proxy authenticates it now, from the key cache before the database, or None when it is gone."""
    from litellm.proxy.proxy_server import master_key, prisma_client, proxy_logging_obj, user_api_key_cache
    from litellm.proxy.utils import hash_token

    never_stored: Final = (
        None if master_key is None else hash_token(master_key),
        LITELLM_PROXY_MASTER_KEY_ALIAS,
        hash_token(LITELLM_PROXY_MASTER_KEY_ALIAS),
    )
    if not key_hash or prisma_client is None or key_hash in never_stored:
        return None
    try:
        return await get_key_object(
            hashed_token=key_hash,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    except ProxyException as e:
        if e.type == ProxyErrorTypes.token_not_found_in_db:
            return None
        raise


def _caller_auth_for_token(
    user_api_key_dict: UserAPIKeyAuth, stored_key: UserAPIKeyAuth | None = None
) -> Mapping[str, object]:
    """What the token must carry to rebuild the caller: all of it, or only what differs from the stored key.

    Under strict organization membership a team key's token also names the organization it was made in, so a call
    after the team moved drops that organization's limits with it."""
    if stored_key is None:
        user_parallel: Final = user_api_key_dict.user_max_parallel_requests
        return {
            **user_api_key_dict.model_dump(mode="json", exclude_none=True, exclude=set(_NOT_CARRIED_IN_TOKEN)),
            **({} if user_parallel is None else {"user_max_parallel_requests": user_parallel}),
        }
    stored: Final = _carried_fields(stored_key)
    names_organization: Final = user_api_key_dict.team_id is not None and strict_org_membership_enabled()
    return {
        **{name: value for name, value in _carried_fields(user_api_key_dict).items() if stored.get(name) != value},
        **({"org_id": user_api_key_dict.org_id} if names_organization else {}),
    }


def _carried_fields(key: UserAPIKeyAuth) -> Mapping[str, object]:
    return {
        **key.model_dump(mode="json", exclude=set(_NOT_CARRIED_IN_TOKEN)),
        "user_max_parallel_requests": key.user_max_parallel_requests,
    }


def _is_usable(stored_key: UserAPIKeyAuth) -> bool:
    expires: Final = stored_key.expires
    if stored_key.blocked or expires is None:
        return not stored_key.blocked
    expiry: Final = expires if isinstance(expires, datetime) else datetime.fromisoformat(expires)
    return (expiry if expiry.tzinfo is not None else expiry.replace(tzinfo=timezone.utc)) >= datetime.now(timezone.utc)


async def _caller_auth_from_token(
    decoded_payload: Mapping[str, object] | None, user_id: str | None, team_id: str | None, request: Request
) -> UserAPIKeyAuth | None:
    """The caller that minted the token, read from its stored key as it is now, or None when that key is gone."""
    caller_auth: Final = None if decoded_payload is None else as_str_mapping(decoded_payload.get("caller_auth"))
    key: Final = None if decoded_payload is None else decoded_payload.get("key")
    if isinstance(key, str) and key:
        stored_key: Final = await _stored_key(key)
        if stored_key is None or not _is_usable(stored_key):
            return None
        enforce_request_key_ip_allowlist(stored_key.allowed_ips, request)
        return await in_loaded_team_organization(
            UserAPIKeyAuth.model_validate(
                {
                    **_carried_fields(stored_key),
                    **(caller_auth or {}),
                    "api_key": key,
                }
            )
        )
    if caller_auth is None:
        return UserAPIKeyAuth(user_id=user_id, team_id=team_id)
    rebuilt_caller: Final = UserAPIKeyAuth.model_validate({**caller_auth, "api_key": caller_auth.get("token")})
    enforce_request_key_ip_allowlist(rebuilt_caller.allowed_ips, request)
    return rebuilt_caller


def _header_value(headers: Mapping[str, str], name: str, default: str) -> str:
    return headers.get(name, default)


def _decode_realtime_token_payload(
    decrypted_value: str,
) -> _RealtimeTokenPayload | None:
    """
    Decode realtime token payload; returns None for legacy/raw ephemeral tokens.
    """
    try:
        decoded: Final = _REALTIME_TOKEN_PAYLOAD_ADAPTER.validate_python(json.loads(decrypted_value))
    except Exception:
        return None
    if decoded.get("v") != _REALTIME_TOKEN_VERSION:
        return None
    if not isinstance(decoded.get("ephemeral_key"), str):
        return None
    if not isinstance(decoded.get("model_id"), str):
        return None
    return decoded


async def _serving_deployment_id(llm_router: "Router | None", model: str, data: object) -> str | None:
    """Pick the deployment for a WebRTC call up front. The call lives on that deployment's account,
    so the token names it for the SDP exchange and for the sideband that meters the call."""
    request: Final = as_str_mapping(data)
    if llm_router is None or request is None:
        return None
    try:
        deployment: Final = as_str_mapping(await llm_router.select(model, dict(request)))
    except Exception:  # noqa: BLE001  # the routed call that follows reports why no deployment serves the model
        return None
    model_info: Final = None if deployment is None else as_str_mapping(deployment.get("model_info"))
    deployment_id: Final = None if model_info is None else model_info.get("id")
    return deployment_id if isinstance(deployment_id, str) and deployment_id else None


async def _start_realtime_billing_sideband(
    call_id: str, model: str, caller_auth: UserAPIKeyAuth, deployment_id: str | None, is_translation: bool = False
) -> bool:
    """Meter a WebRTC call from the proxy's own sideband, since its audio and usage bypass the proxy.
    False when the sideband could not join the call."""
    from litellm.proxy.proxy_server import (
        _route_realtime_websocket_session,  # pyright: ignore[reportPrivateUsage]  # the WebSocket session route owns realtime metering
    )

    pass_parallel_slot_to_realtime_session()
    path: Final = "/v1/realtime/translations" if is_translation else "/v1/realtime"
    return await join_sideband(
        path,
        call_id,
        lambda client, _metered_seconds: _route_realtime_websocket_session(
            client,  # pyright: ignore[reportArgumentType]  # only the socket surface the session route reads
            caller_auth.model_copy(),
            route_model=model,
            model=None,
            intent=None,
            guardrails=None,
            request_path=path,
            is_translation=is_translation,
            sideband_call_id=call_id,
            pinned_deployment_id=deployment_id,
        ),
    )


_UNMETERED_CALL_REFUSAL: Final = json.dumps(
    {
        "error": {
            "message": "The proxy could not join this call to meter it, so the call was not started",
            "type": "service_unavailable_error",
        }
    }
)


@router.post(
    "/v1/realtime/client_secrets",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
@router.post(
    "/realtime/client_secrets",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
@router.post(
    "/openai/v1/realtime/client_secrets",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
@router.post(
    "/v1/realtime/translations/client_secrets",
    openapi_extra=_TRANSLATION_SECRET_BODY,
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
@router.post(
    "/realtime/translations/client_secrets",
    openapi_extra=_TRANSLATION_SECRET_BODY,
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
async def create_realtime_client_secret(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> RealtimeClientSecretResponse:
    """Create a short-lived client token for a Realtime conversation, transcription, or translation session"""
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        llm_model_list,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        route_request,
        user_model,
        version,
    )

    is_translation_request: Final = "/realtime/translations/client_secrets" in request.url.path
    call_type: Final = (
        "acreate_realtime_translation_client_secret" if is_translation_request else "acreate_realtime_client_secret"
    )
    data: dict[str, object] = {}
    try:
        body: Final = await read_request_body(request=request)
        with _invalid_request_body_answers_400():
            req: Final = RealtimeClientSecretRequest.model_validate(body)

        model, session_data, session_type = await _prepare_client_secret_session(
            req=req,
            user_api_key_dict=user_api_key_dict,
            llm_model_list=llm_model_list,
            llm_router=llm_router,
            forced_session_type="translation" if is_translation_request else None,
        )

        data = {"model": model}

        # If session is provided, use it; otherwise create one from model
        if session_data is not None:
            data["session"] = session_data
        elif req.model:
            # User provided model at root level, convert to session format
            data["session"] = {"type": "realtime", "model": model}

        if req.expires_after:
            data["expires_after"] = req.expires_after.model_dump(exclude_none=True)

        data = await add_litellm_data_to_request(
            data=data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
        )

        data = await proxy_logging_obj.pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            data=data,
            call_type=call_type,
        )

        deployment_id: Final = await _serving_deployment_id(
            llm_router,
            model,
            data,  # pyright: ignore[reportUnknownArgumentType]  # untyped request dict
        )
        if deployment_id is not None:
            data[PINNED_DEPLOYMENT_KEY] = deployment_id

        verbose_proxy_logger.debug("WebRTC: /v1/realtime/client_secrets (model=%s)", model)

        llm_call: Final = await route_request(
            data=data,
            route_type=call_type,
            llm_router=llm_router,
            user_model=user_model,
        )
        upstream_reply: Final = _UPSTREAM_REPLY.validate_python(await llm_call)

    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=data,
            dispatched_call_type=call_type,
        )
        verbose_proxy_logger.error(
            "litellm.proxy.realtime_endpoints.webrtc.create_realtime_client_secret(): Exception - %s",
            str(e),
        )
        if isinstance(e, ProxyException):
            raise e
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "message", str(e)),
                type=openai_error_type(e, error_status_code(e, http_status.HTTP_400_BAD_REQUEST)),
                param=openai_error_param(e),
                headers=relayable_raised_headers(e),
                code=error_status_code(e, http_status.HTTP_400_BAD_REQUEST),
            )
        raise ProxyException(
            message=getattr(e, "message", str(e)),
            type=openai_error_type(e, error_status_code(e, 500)),
            param=openai_error_param(e),
            code=error_status_code(e, 500),
        )

    upstream_resp: Final = require_attributes(upstream_reply, _UpstreamResponse, "status_code")
    if upstream_resp.status_code != 200:
        verbose_proxy_logger.error(
            "WebRTC client_secrets upstream error %s: %s",
            upstream_resp.status_code,
            upstream_resp.text,
        )
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type="application/json",
        )

    upstream_json: Final = require_get(_UPSTREAM_JSON.validate_python(upstream_resp.json()))

    # Encrypt upstream ephemeral key with routing metadata so /realtime/calls
    # can recover model without requiring query params.
    raw_value: Final = upstream_json.get("value", "")
    expires_at: Final = upstream_json.get("expires_at")
    stored_key: Final = await _stored_key(user_api_key_dict.token)
    token_payload: Final = _encode_realtime_token_payload(
        ephemeral_key=raw_value if isinstance(raw_value, str) else "",
        model_id=model,
        user_id=getattr(user_api_key_dict, "user_id", None),
        team_id=getattr(user_api_key_dict, "team_id", None),
        expires_at=expires_at if isinstance(expires_at, int) else None,
        session_type=session_type,
        caller_auth=_caller_auth_for_token(user_api_key_dict, stored_key),
        deployment_id=deployment_id,
        key=None if stored_key is None else user_api_key_dict.token,
    )
    encrypted_token: Final[str] = encrypt_value_helper(token_payload)

    session_obj: Final = as_str_mapping(upstream_json.get("session"))
    session_secret: Final = None if session_obj is None else as_str_mapping(session_obj.get("client_secret"))
    if session_obj is None or session_secret is None or "value" not in session_secret:
        return RealtimeClientSecretResponse.model_validate(
            {**keyword_arguments(upstream_json, RealtimeClientSecretResponse), "value": encrypted_token}
        )
    return RealtimeClientSecretResponse.model_validate(
        {
            **keyword_arguments(upstream_json, RealtimeClientSecretResponse),
            "value": encrypted_token,
            "session": {**session_obj, "client_secret": {**session_secret, "value": encrypted_token}},
        }
    )


@router.post(
    "/v1/realtime/calls",
    tags=["realtime"],
)
@router.post(
    "/realtime/calls",
    tags=["realtime"],
)
@router.post(
    "/openai/v1/realtime/calls",
    tags=["realtime"],
)
@router.post(
    "/v1/realtime/translations/calls",
    status_code=http_status.HTTP_201_CREATED,
    response_class=PlainTextResponse,
    response_description="WebRTC SDP answer",
    openapi_extra=_TRANSLATION_SDP_BODY,
    tags=["realtime"],
)
@router.post(
    "/realtime/translations/calls",
    status_code=http_status.HTTP_201_CREATED,
    response_class=PlainTextResponse,
    response_description="WebRTC SDP answer",
    openapi_extra=_TRANSLATION_SDP_BODY,
    tags=["realtime"],
)
async def proxy_realtime_calls(
    request: Request,
    fastapi_response: Response,
) -> Response:
    """Exchange a WebRTC SDP offer for an answer using the ephemeral token from client_secrets"""
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        route_request,
        user_model,
        version,
    )

    # Auth: the Bearer token is the encrypted ephemeral key issued by
    # /realtime/client_secrets, not a standard proxy API key.
    auth_header: Final[str | None] = request.headers.get("Authorization")
    encrypted_token: Final = bearer_credential(auth_header) if auth_header else None
    if encrypted_token is None:
        return Response(
            content=json.dumps({"error": "Missing or invalid Authorization header"}),
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            media_type="application/json",
        )

    is_translation_request: Final = "/realtime/translations/calls" in request.url.path
    decrypted_token_value: Final = decrypt_value_helper(
        value=encrypted_token,
        key="realtime_calls_auth",
    )
    if not decrypted_token_value:
        return Response(
            content=json.dumps({"error": "Invalid or expired token"}),
            status_code=http_status.HTTP_401_UNAUTHORIZED,
            media_type="application/json",
        )

    sdp_body: Final[bytes] = await request.body()
    decoded_payload: Final = _decode_realtime_token_payload(decrypted_token_value)
    if decoded_payload is not None:
        # Check token expiry
        expires_at: Final = decoded_payload.get("expires_at")
        if isinstance(expires_at, int) and time.time() > expires_at:
            return Response(
                content=json.dumps({"error": "Token has expired"}),
                status_code=http_status.HTTP_401_UNAUTHORIZED,
                media_type="application/json",
            )

        openai_ephemeral_key = decoded_payload.get("ephemeral_key", "")
        model = decoded_payload.get("model_id") or request.query_params.get("model") or _DEFAULT_REALTIME_MODEL
        user_id = decoded_payload.get("user_id") or None
        team_id = decoded_payload.get("team_id") or None
        raw_session_type: Final = decoded_payload.get("session_type")
        session_type = _coerce_realtime_session_type(raw_session_type)
        if is_translation_request != (raw_session_type == "translation"):
            return Response(
                content=json.dumps({"error": "Token is not valid for this Realtime endpoint"}),
                status_code=http_status.HTTP_401_UNAUTHORIZED,
                media_type="application/json",
            )
    else:
        if is_translation_request:
            return Response(
                content=json.dumps({"error": "Token is not valid for this Realtime endpoint"}),
                status_code=http_status.HTTP_401_UNAUTHORIZED,
                media_type="application/json",
            )
        openai_ephemeral_key = decrypted_token_value
        model = request.query_params.get("model", _DEFAULT_REALTIME_MODEL)
        user_id = None
        team_id = None
        session_type = "realtime"

    token_caller_auth: Final = await _caller_auth_from_token(decoded_payload, user_id, team_id, request)
    if token_caller_auth is None:
        return Response(
            content=_REVOKED_KEY_REFUSAL, status_code=http_status.HTTP_401_UNAUTHORIZED, media_type="application/json"
        )
    raw_deployment_id: Final = None if decoded_payload is None else decoded_payload.get("deployment_id")
    token_deployment_id: Final = raw_deployment_id if isinstance(raw_deployment_id, str) else None

    call_type: Final = "arealtime_translation_calls" if is_translation_request else "arealtime_calls"
    data: dict[str, object] = {}
    try:
        session_config: Final[dict[str, object]] = {
            "type": session_type,
        }
        if session_type == "transcription":
            _set_transcription_model_on_session(
                session=session_config,
                model=model,
                create_if_missing=True,
            )
        else:
            session_config["model"] = model

        data = {
            "model": model,
            "openai_ephemeral_key": openai_ephemeral_key,
            "sdp_body": sdp_body,
            "session": session_config,
        }

        data = await add_litellm_data_to_request(
            data=data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=token_caller_auth,
            version=version,
            proxy_config=proxy_config,
        )

        if token_deployment_id:
            data[PINNED_DEPLOYMENT_KEY] = token_deployment_id
        data = await proxy_logging_obj.pre_call_hook(
            user_api_key_dict=token_caller_auth,
            data=data,
            call_type=call_type,
        )

        verbose_proxy_logger.debug("WebRTC: /v1/realtime/calls (model=%s)", model)

        llm_call: Final = await route_request(
            data=data,
            route_type=call_type,
            llm_router=llm_router,
            user_model=user_model,
        )
        upstream_reply: Final = _UPSTREAM_REPLY.validate_python(await llm_call)

    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=token_caller_auth,
            original_exception=e,
            request_data=data,
            dispatched_call_type=call_type,
        )
        verbose_proxy_logger.error(
            "litellm.proxy.realtime_endpoints.webrtc.proxy_realtime_calls(): Exception - %s",
            str(e),
        )
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "message", str(e)),
                type=openai_error_type(e, error_status_code(e, http_status.HTTP_400_BAD_REQUEST)),
                param=openai_error_param(e),
                headers=relayable_raised_headers(e),
                code=error_status_code(e, http_status.HTTP_400_BAD_REQUEST),
            )
        raise ProxyException(
            message=getattr(e, "message", str(e)),
            type=openai_error_type(e, error_status_code(e, 500)),
            param=openai_error_param(e),
            code=error_status_code(e, 500),
        )

    upstream_resp: Final = require_attributes(upstream_reply, _UpstreamResponse, "content")
    location: Final = upstream_resp.headers.get("location")
    answered: Final = 200 <= upstream_resp.status_code < 300
    call_id: Final = realtime_call_id(location) if answered else None
    calls_are_metered: Final = webrtc_calls_are_metered(general_settings)  # pyright: ignore[reportUnknownArgumentType]  # untyped proxy settings dict
    if call_id is not None and token_caller_auth.token and calls_are_metered:
        metered: Final = await _start_realtime_billing_sideband(
            call_id=call_id,
            model=model,
            caller_auth=token_caller_auth,
            deployment_id=token_deployment_id,
            is_translation=is_translation_request,
        )
        if not metered:
            return Response(
                content=_UNMETERED_CALL_REFUSAL,
                status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                media_type="application/json",
            )
    return Response(
        content=upstream_resp.content,
        status_code=upstream_resp.status_code,
        media_type=_header_value(upstream_resp.headers, "content-type", "application/sdp"),
        headers=None if location is None else {"Location": location},
    )


@router.post(
    "/v1/realtime/transcription_sessions",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
@router.post(
    "/realtime/transcription_sessions",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
@router.post(
    "/openai/v1/realtime/transcription_sessions",
    dependencies=[Depends(user_api_key_auth)],
    tags=["realtime"],
)
async def create_realtime_transcription_session(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> RealtimeTranscriptionSessionResponse:
    """
    Create an ephemeral Realtime transcription session
    (POST /v1/realtime/transcription_sessions) for the WebRTC/WebSocket flow.

    Mirrors the client_secrets route but targets the transcription_sessions
    endpoint and encrypts the ephemeral key returned under `client_secret.value`.
    """
    from litellm.proxy.proxy_server import (
        add_litellm_data_to_request,
        general_settings,
        llm_model_list,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        route_request,
        user_model,
        version,
    )

    data: dict[str, object] = {}
    try:
        body: Final = await read_request_body(request=request)
        with _invalid_request_body_answers_400():
            req: Final = RealtimeTranscriptionSessionRequest.model_validate(body)

        requested_model: Final = req.resolved_model()
        model: Final[str] = requested_model or _DEFAULT_TRANSCRIPTION_MODEL
        try:
            await can_key_call_resolved_model(
                model=model,
                valid_token=user_api_key_dict,
                llm_model_list=llm_model_list,
                llm_router=llm_router,
            )
        except ProxyException as default_model_denied:
            if requested_model:
                raise
            raise ProxyException(
                message=(
                    "model is required. Set model, input_audio_transcription.model, or audio.input.transcription.model "
                    "at the top level of the request body. No model was read from this request, and the caller does not "
                    f"have access to the default '{_DEFAULT_TRANSCRIPTION_MODEL}'."
                ),
                type="invalid_request_error",
                param="model",
                code=400,
            ) from default_model_denied

        transcription_session: Final = {k: v for k, v in body.items() if k != "model"}
        _set_transcription_model_on_session(session=transcription_session, model=model, create_if_missing=True)
        data = {"model": model, "transcription_session": transcription_session}

        data = await add_litellm_data_to_request(
            data=data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
        )

        data = await proxy_logging_obj.pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            data=data,
            call_type="acreate_realtime_transcription_session",
        )

        verbose_proxy_logger.debug("Realtime: /v1/realtime/transcription_sessions (model=%s)", model)

        llm_call: Final = await route_request(
            data=data,
            route_type="acreate_realtime_transcription_session",
            llm_router=llm_router,
            user_model=user_model,
        )
        upstream_reply: Final = _UPSTREAM_REPLY.validate_python(await llm_call)

    except Exception as e:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=data,
            dispatched_call_type=CallTypes.acreate_realtime_transcription_session.value,
        )
        verbose_proxy_logger.error(
            "litellm.proxy.realtime_endpoints.create_realtime_transcription_session(): Exception - %s",
            str(e),
        )
        if isinstance(e, ProxyException):
            raise e
        if isinstance(e, HTTPException):
            raise ProxyException(
                message=getattr(e, "detail", getattr(e, "message", str(e))),
                type=openai_error_type(e, error_status_code(e, http_status.HTTP_400_BAD_REQUEST)),
                param=openai_error_param(e),
                headers=relayable_raised_headers(e),
                code=error_status_code(e, http_status.HTTP_400_BAD_REQUEST),
            )
        raise ProxyException(
            message=getattr(e, "message", str(e)),
            type=openai_error_type(e, error_status_code(e, 500)),
            param=openai_error_param(e),
            code=error_status_code(e, 500),
        )

    upstream_resp: Final = require_attributes(upstream_reply, _UpstreamResponse, "status_code")
    if upstream_resp.status_code != 200:
        verbose_proxy_logger.error(
            "Realtime transcription_sessions upstream error %s: %s",
            upstream_resp.status_code,
            upstream_resp.text,
        )
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type="application/json",
        )

    upstream_json: Final = require_get(_UPSTREAM_JSON.validate_python(upstream_resp.json()))

    # Encrypt the ephemeral key (returned under client_secret.value) with routing
    # metadata so the follow-up /realtime/calls request can recover the model.
    client_secret: Final = as_str_mapping(upstream_json.get("client_secret"))
    if client_secret is None or "value" not in client_secret:
        return RealtimeTranscriptionSessionResponse.model_validate(
            keyword_arguments(upstream_json, RealtimeTranscriptionSessionResponse)
        )
    raw_value: Final = client_secret.get("value", "")
    expires_at: Final = client_secret.get("expires_at")
    token_payload: Final = _encode_realtime_token_payload(
        ephemeral_key=raw_value,
        model_id=model,
        user_id=getattr(user_api_key_dict, "user_id", None),
        team_id=getattr(user_api_key_dict, "team_id", None),
        expires_at=expires_at if isinstance(expires_at, int) else None,
        session_type="transcription",
    )
    return RealtimeTranscriptionSessionResponse.model_validate(
        {
            **keyword_arguments(upstream_json, RealtimeTranscriptionSessionResponse),
            "client_secret": {**client_secret, "value": encrypt_value_helper(token_payload)},
        }
    )
