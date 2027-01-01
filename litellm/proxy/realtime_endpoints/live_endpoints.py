"""GPT-Live sessions over WebRTC: the HTTP route that creates one and the sideband that joins it."""

import json
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Annotated, Final, TypeAlias
from urllib.parse import quote

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response, WebSocket
from fastapi import status as http_status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import INTERNAL_CALL_ORIGIN_METADATA_KEY
from litellm.litellm_core_utils.core_helpers import as_str_mapping, json_loaded
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # untyped dict params
    header_value,
)
from litellm.llms.openai.live.handler import LIVE_WEBSOCKET_SCHEMES, LiveAttach, LiveUpstream
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import can_key_call_resolved_model
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth, user_api_key_auth_live_websocket
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.proxy.common_utils.http_parsing_utils import form_labelled_body_error
from litellm.proxy.realtime_endpoints.live_delegation import (
    authorize_live_delegation,
    deployment_delegation,
    live_client_frame,
)
from litellm.proxy.realtime_endpoints.sideband import (
    SIDEBAND_ATTACH_TIMEOUT_SECONDS,
    SidebandClientWebSocket,
    end_call,
    join_sideband,
    run_detached,
    webrtc_calls_are_metered,
)
from litellm.realtime_api.main import live_guardrails_configured, live_session_upstream
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.utils import LIVE_PASSTHROUGH_METER_CALL_ORIGIN

router: Final = APIRouter()

_LIVE_SESSION_TOKEN_VERSION: Final = "live_v1"
_LIVE_SESSION_TOKEN_TTL_SECONDS: Final = 24 * 60 * 60
_LIVE_SESSIONS_PATH: Final = "/v1/live/sessions"
_HTTP_SCHEMES: Final[Mapping[str, str]] = {"wss": "https", "ws": "http"}
_DECODED_JSON: Final = TypeAdapter(object)
_UNMETERED_SESSION_DETAIL: Final = "The proxy could not join this session to meter it, so the session was not started"
_UNPRICED_METADATA_FIELDS: Final = frozenset({"model_info"})
_ATTRIBUTION_BODY_FIELDS: Final = frozenset({"user", "metadata"})
_SIDEBAND_REQUEST_SCOPE: Final[Mapping[str, object]] = MappingProxyType(
    {"type": "http", "method": "POST", "path": _LIVE_SESSIONS_PATH, "query_string": b"", "headers": ()}
)

OpenAICredential: TypeAlias = Callable[[], Awaitable[str | None]]


@dataclass(frozen=True, slots=True)
class _LiveSession:
    """A session that runs upstream: its provider id, the model group asked for, and the deployment that serves it."""

    session_id: str
    model: str
    deployment_id: str


def _session_token(session: _LiveSession, user_api_key_dict: UserAPIKeyAuth) -> str:
    return encrypt_value_helper(
        json.dumps(
            {
                "v": _LIVE_SESSION_TOKEN_VERSION,
                "session_id": session.session_id,
                "model": session.model,
                "deployment_id": session.deployment_id,
                "key": user_api_key_dict.token or "",
                "expires_at": int(time.time()) + _LIVE_SESSION_TOKEN_TTL_SECONDS,
            },
            separators=(",", ":"),
        )
    )


def _attachable_session(session_token: str, user_api_key_dict: UserAPIKeyAuth) -> _LiveSession | None:
    """The session behind a session token, when this caller may join it."""
    decrypted: Final = decrypt_value_helper(value=session_token, key="live_session_id", exception_type="debug")
    if decrypted is None:
        return None
    try:
        payload: Final = as_str_mapping(json_loaded(decrypted))
    except ValueError:
        return None
    if payload is None or payload.get("v") != _LIVE_SESSION_TOKEN_VERSION:
        return None
    session_id: Final = payload.get("session_id")
    model: Final = payload.get("model")
    deployment_id: Final = payload.get("deployment_id")
    expires_at: Final = payload.get("expires_at")
    if not isinstance(session_id, str) or not isinstance(model, str) or not isinstance(expires_at, int):
        return None
    if not isinstance(deployment_id, str):
        return None
    if expires_at < time.time():
        return None
    if not payload.get("key") or payload.get("key") != user_api_key_dict.token:
        return None
    return _LiveSession(session_id=session_id, model=model, deployment_id=deployment_id)


async def _meter(
    client: SidebandClientWebSocket,
    session: _LiveSession,
    user_api_key_dict: UserAPIKeyAuth,
    attach: LiveAttach,
    *,
    limits_apply: bool = True,
) -> None:
    from litellm.proxy.proxy_server import (
        _route_realtime_websocket_session,  # pyright: ignore[reportPrivateUsage]  # the WebSocket session route owns live metering
    )

    await _route_realtime_websocket_session(
        client,  # pyright: ignore[reportArgumentType]  # only the socket surface the session route reads
        user_api_key_dict.model_copy(),
        route_model=session.model,
        model=None,
        intent=None,
        guardrails=None,
        request_path=_LIVE_SESSIONS_PATH,
        live_session_start={"type": "session.start", "session": {"model": session.model}},
        live_attach=attach,
        pinned_deployment_id=session.deployment_id,
        limits_apply=limits_apply,
    )


async def _start_live_billing_sideband(session: _LiveSession, user_api_key_dict: UserAPIKeyAuth) -> bool:
    """Meter a WebRTC session from the proxy's own sideband, since its audio and usage bypass the proxy.
    False when the sideband could not join the session."""
    return await join_sideband(
        _LIVE_SESSIONS_PATH,
        session.session_id,
        lambda client, metered_seconds: _meter(
            client,
            session,
            user_api_key_dict,
            LiveAttach(
                session_id=session.session_id,
                metered=True,
                metered_seconds=metered_seconds,
                on_metered=client.bill_seconds,
            ),
        ),
    )


async def _requested_session(request: Request) -> tuple[Mapping[str, object], Mapping[str, object], str] | None:
    """The request body, its session, and the model the session asks for."""
    try:
        body: Final = as_str_mapping(_DECODED_JSON.validate_python(await request.json()))
    except ValueError:
        return None
    except RuntimeError as error:
        raise form_labelled_body_error(request, error) from None
    session: Final = None if body is None else as_str_mapping(body.get("session"))
    model: Final = None if session is None else session.get("model")
    if body is None or session is None:
        return None
    return (body, session, model) if isinstance(model, str) and model else None


def _created_session(content: bytes) -> tuple[Mapping[str, object], Mapping[str, object], str] | None:
    """The provider's answer, its session, and the session id, or None when the answer names no session."""
    try:
        created: Final = as_str_mapping(_DECODED_JSON.validate_json(content))
    except ValueError:
        return None
    session: Final = None if created is None else as_str_mapping(created.get("session"))
    session_id: Final = None if session is None else session.get("id")
    if created is None or session is None:
        return None
    return (created, session, session_id) if isinstance(session_id, str) else None


def _http_url(upstream: LiveUpstream, path: str = "") -> str:
    scheme, _, rest = upstream.url.partition("://")
    return f"{_HTTP_SCHEMES.get(scheme, scheme)}://{rest}{path}"


async def _post_session(upstream: LiveUpstream, body: Mapping[str, object]) -> httpx.Response:
    """Create the session on the provider. A provider error comes back as its response, for the caller to read."""
    http_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.PassThroughEndpoint)
    try:
        return await http_client.post(  # pyright: ignore[reportUnknownMemberType]  # untyped dict params
            _http_url(upstream),
            headers={**upstream.headers, "Content-Type": "application/json"},
            json=dict(body),
        )
    except httpx.HTTPStatusError as error:
        return error.response


async def _closed_and_billed(session: _LiveSession, user_api_key_dict: UserAPIKeyAuth) -> bool:
    """End a session the proxy could not meter from a sideband that bills what the provider reports for it.
    The session already runs and bills upstream, so the key's own limits do not turn this sideband away."""
    return await end_call(
        _LIVE_SESSIONS_PATH,
        lambda client, _metered_seconds: _meter(
            client,
            session,
            user_api_key_dict,
            LiveAttach(session_id=session.session_id, metered=True, closes_session=True),
            limits_apply=False,
        ),
    )


async def _hung_up(upstream: LiveUpstream, session_id: str) -> bool:
    http_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.PassThroughEndpoint)
    try:
        response: Final = await http_client.post(  # pyright: ignore[reportUnknownMemberType]  # untyped dict params
            _http_url(upstream, f"/{quote(session_id, safe='')}/hangup"),
            headers=dict(upstream.headers),
            timeout=SIDEBAND_ATTACH_TIMEOUT_SECONDS,
        )
    except Exception:  # noqa: BLE001  # a hangup that fails in any way, a timeout included, leaves the error log below
        return False
    return response.is_success


async def _end_unmetered(
    session_id: str,
    served_by: str,
    closed_and_billed: Callable[[], Awaitable[bool]],
    hung_up: Callable[[], Awaitable[bool]],
) -> None:
    if await closed_and_billed():
        return
    if await hung_up():
        verbose_proxy_logger.warning(
            "The proxy hung up Live session %s on %s, which it could not meter, so what the provider "
            "billed for it is on no key",
            session_id,
            served_by,
        )
        return
    verbose_proxy_logger.error(
        "The proxy could neither meter nor end Live session %s on %s, so it may still be running "
        "and what the provider bills for it is on no key",
        session_id,
        served_by,
    )


async def _end_unmetered_session(
    session: _LiveSession, upstream: LiveUpstream, user_api_key_dict: UserAPIKeyAuth
) -> None:
    await _end_unmetered(
        session.session_id,
        f"deployment {session.deployment_id}",
        lambda: _closed_and_billed(session, user_api_key_dict),
        lambda: _hung_up(upstream, session.session_id),
    )


@router.post("/v1/live/sessions", tags=["realtime"])
@router.post("/live/sessions", tags=["realtime"], include_in_schema=False)
@router.post("/openai/v1/live/sessions", tags=["realtime"], include_in_schema=False)
async def create_live_session(
    request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    """
    Create a GPT-Live session over WebRTC. The body carries the session and the browser's SDP offer,
    and the response carries the SDP answer. The returned `session.id` attaches a sideband on
    `/v1/live/sessions/{session_id}/attach`.
    """
    from litellm.proxy.litellm_pre_call_utils import (
        add_litellm_data_to_request,  # pyright: ignore[reportUnknownVariableType]  # untyped dict params
    )
    from litellm.proxy.proxy_server import (
        general_settings,  # pyright: ignore[reportUnknownVariableType]  # untyped proxy settings dict
        llm_model_list,  # pyright: ignore[reportUnknownVariableType]  # untyped proxy model list
        llm_router,
        proxy_config,
        version,
    )

    requested: Final = await _requested_session(request)
    if requested is None:
        raise HTTPException(status_code=http_status.HTTP_400_BAD_REQUEST, detail="session.model is required")
    body, session, model = requested
    transport: Final = as_str_mapping(body.get("transport"))
    if transport is None or transport.get("type") != "webrtc":
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST, detail="Only the webrtc transport is supported"
        )
    if llm_router is None:
        raise HTTPException(status_code=http_status.HTTP_500_INTERNAL_SERVER_ERROR, detail="No router is configured")
    await can_key_call_resolved_model(
        model=model,
        valid_token=user_api_key_dict,
        llm_model_list=llm_model_list,  # pyright: ignore[reportUnknownArgumentType]  # untyped proxy model list
        llm_router=llm_router,
    )
    await authorize_live_delegation(session, user_api_key_dict)
    request_data: Final = as_str_mapping(
        await add_litellm_data_to_request(  # pyright: ignore[reportUnknownArgumentType]  # returns an untyped dict
            data={"model": model},
            request=request,
            general_settings=general_settings,  # pyright: ignore[reportUnknownArgumentType]  # untyped proxy settings dict
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
        )
    )
    if request_data is None or live_guardrails_configured(request_data):
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST, detail="Guardrails are not supported on OpenAI Live sessions"
        )

    deployment: Final = as_str_mapping(await llm_router.select(model, dict(request_data)))
    litellm_params: Final = None if deployment is None else as_str_mapping(deployment.get("litellm_params"))
    resolved: Final = None if litellm_params is None else await live_session_upstream(litellm_params)
    if resolved is None:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail="Live sessions over WebRTC require an OpenAI or Azure deployment",
        )
    provider_model, upstream = resolved
    provider_session: Final = deployment_delegation(session, litellm_params or {}, user_api_key_dict)
    upstream_response: Final = await _post_session(
        upstream, {**body, "session": {**provider_session, "model": provider_model}}
    )
    created_parts: Final = _created_session(upstream_response.content) if upstream_response.is_success else None
    if created_parts is None:
        upstream_content_type: Final = header_value(upstream_response.headers, "content-type")
        return Response(
            content=upstream_response.content,
            status_code=upstream_response.status_code,
            media_type="application/json" if upstream_content_type is None else upstream_content_type,
        )
    created, created_session, upstream_session_id = created_parts
    model_info: Final = None if deployment is None else as_str_mapping(deployment.get("model_info"))
    deployment_id: Final = None if model_info is None else model_info.get("id")
    live_session: Final = _LiveSession(
        session_id=upstream_session_id,
        model=model,
        deployment_id=deployment_id if isinstance(deployment_id, str) else "",
    )
    metered: Final = webrtc_calls_are_metered(general_settings)  # pyright: ignore[reportUnknownArgumentType]  # untyped proxy settings dict
    if metered and not await _start_live_billing_sideband(live_session, user_api_key_dict):
        run_detached(_end_unmetered_session(live_session, upstream, user_api_key_dict))
        raise HTTPException(status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE, detail=_UNMETERED_SESSION_DETAIL)
    return JSONResponse(
        status_code=upstream_response.status_code,
        content={
            **created,
            "session": {
                **created_session,
                "id": _session_token(live_session, user_api_key_dict),
                "model": model,
            },
        },
    )


@dataclass(frozen=True, slots=True)
class PassThroughLiveUpstream:
    sessions_url: str
    api_base: str
    credential: OpenAICredential


@dataclass(frozen=True, slots=True)
class ForwardedLiveCreate:
    body: Mapping[str, object]
    litellm_params: Mapping[str, object]
    headers: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class _PassThroughLiveSession:
    session_id: str
    model: str
    upstream: PassThroughLiveUpstream
    attribution: Mapping[str, object]


async def _passthrough_upstream(upstream: PassThroughLiveUpstream) -> LiveUpstream | None:
    api_key: Final = await upstream.credential()
    if api_key is None:
        return None
    scheme, _, rest = upstream.sessions_url.partition("://")
    return LiveUpstream(
        url=f"{LIVE_WEBSOCKET_SCHEMES.get(scheme, scheme)}://{rest.rstrip('/')}",
        headers=MappingProxyType({"Authorization": f"Bearer {api_key}"}),
    )


def _sideband_request(create: ForwardedLiveCreate) -> Request:
    from litellm.proxy.litellm_pre_call_utils import without_credential_headers

    headers: Final = tuple(
        (name.encode("latin-1"), value.encode("latin-1"))
        for name, value in without_credential_headers(create.headers).items()
    )
    return Request({**_SIDEBAND_REQUEST_SCOPE, "headers": headers})


def _create_metadata(create: ForwardedLiveCreate) -> Mapping[str, object]:
    metadata: Final = as_str_mapping(create.litellm_params.get("metadata")) or {}
    return {key: value for key, value in metadata.items() if key not in _UNPRICED_METADATA_FIELDS}


async def _meter_attribution(
    create: ForwardedLiveCreate, model: str, user_api_key_dict: UserAPIKeyAuth
) -> Mapping[str, object]:
    from litellm.proxy.litellm_pre_call_utils import (
        add_litellm_data_to_request,  # pyright: ignore[reportUnknownVariableType]  # untyped dict params
    )
    from litellm.proxy.proxy_server import (
        general_settings,  # pyright: ignore[reportUnknownVariableType]  # untyped proxy settings dict
        proxy_config,
        version,
    )

    tags: Final = create.litellm_params.get("tags")
    attribution: Final = (
        as_str_mapping(
            await add_litellm_data_to_request(  # pyright: ignore[reportUnknownArgumentType]  # returns an untyped dict
                data={
                    **create.body,
                    **({} if tags is None else {"tags": tags}),
                    "metadata": dict(_create_metadata(create)),
                    "model": model,
                    "litellm_call_id": str(uuid.uuid4()),
                },
                request=_sideband_request(create),
                general_settings=general_settings,  # pyright: ignore[reportUnknownArgumentType]  # untyped proxy settings dict
                user_api_key_dict=user_api_key_dict.model_copy(update={"budget_reservation": None}),
                version=version,
                proxy_config=proxy_config,
                route_type="_arealtime",
                checks_enforced_params=False,
            )
        )
        or {}
    )
    return {
        key: value
        for key, value in attribution.items()
        if key in _ATTRIBUTION_BODY_FIELDS or (key not in create.body and key != "tags")
    }


def _caused_by_the_caller(error: Exception) -> bool:
    match error:
        case HTTPException(status_code=status_code):
            return 400 <= status_code < 500
        case ProxyException(code=code):
            return code.startswith("4")
        case ValueError():
            return True
        case _:
            return False


async def _meter_passthrough(
    client: SidebandClientWebSocket, session: _PassThroughLiveSession, attach: LiveAttach
) -> None:
    """The create already passed the pass-through's own checks, so no guardrail or limit turns this sideband away."""
    import litellm
    from litellm.proxy.proxy_server import (
        _mark_realtime_session_holding_no_slot,  # pyright: ignore[reportPrivateUsage]  # the slot marker Live sidebands set
    )

    upstream: Final = await _passthrough_upstream(session.upstream)
    if upstream is None:
        await client.close(code=1011, reason="The OpenAI pass-through has no credential to join this session with")
        return
    try:
        logging_obj, call_data = litellm.utils.function_setup(
            "_arealtime",
            litellm.utils.Rules(),
            datetime.now(),  # noqa: DTZ005  # naive to match the logging pipeline start_time
            is_async_call=True,
            **{
                **session.attribution,
                "litellm_call_id": str(uuid.uuid4()),
                "metadata": {
                    **(as_str_mapping(session.attribution.get("metadata")) or {}),
                    "model_group": session.model,
                    "deployment": f"openai/{session.model}",
                    INTERNAL_CALL_ORIGIN_METADATA_KEY: LIVE_PASSTHROUGH_METER_CALL_ORIGIN,
                },
            },
        )
        _mark_realtime_session_holding_no_slot(logging_obj, holds=False)
        await litellm._arealtime(  # pyright: ignore[reportPrivateUsage]  # the realtime entry point every Live sideband calls
            **{  # pyright: ignore[reportArgumentType]  # the attribution fields go through to the call's kwargs
                **call_data,
                "custom_llm_provider": "openai",
                "api_base": session.upstream.api_base,
                "websocket": client,
                "live_session_start": {"type": "session.start", "session": {"model": session.model}},
                "live_attach": attach,
                "live_upstream": upstream,
                "litellm_logging_obj": logging_obj,
            }
        )
    except Exception:  # noqa: BLE001  # a sideband that cannot start must still settle its client
        verbose_proxy_logger.exception("The proxy's sideband could not start on Live session %s", session.session_id)
        await client.close(code=1011, reason="The proxy could not start its sideband")


def _passthrough_session_model(request_body: Mapping[str, object], created_session: Mapping[str, object]) -> str | None:
    requested_session: Final = as_str_mapping(request_body.get("session"))
    candidates: Final = (
        None if requested_session is None else requested_session.get("model"),
        created_session.get("model"),
    )
    return next((model for model in candidates if isinstance(model, str) and model), None)


async def _passthrough_hung_up(upstream: PassThroughLiveUpstream, session_id: str) -> bool:
    live_upstream: Final = await _passthrough_upstream(upstream)
    return live_upstream is not None and await _hung_up(live_upstream, session_id)


async def _unpriceable() -> bool:
    return False


async def _end_unmetered_passthrough_session(session_id: str, upstream: PassThroughLiveUpstream) -> None:
    await _end_unmetered(
        session_id, "the OpenAI pass-through", _unpriceable, lambda: _passthrough_hung_up(upstream, session_id)
    )


def _left_running(response: Response, session_id: str) -> Response:
    verbose_proxy_logger.warning(
        "The proxy could not join Live session %s, created through the OpenAI pass-through, to meter it, so the "
        "session runs and its seconds are on no key",
        session_id,
    )
    return response


async def metered_passthrough_live_session(
    response: Response,
    create: ForwardedLiveCreate,
    user_api_key_dict: UserAPIKeyAuth,
    upstream: PassThroughLiveUpstream,
) -> Response:
    from litellm.proxy.proxy_server import (
        general_settings,  # pyright: ignore[reportUnknownVariableType]  # untyped proxy settings dict
    )

    if isinstance(response, StreamingResponse) or not 200 <= response.status_code < 300:
        return response
    if not webrtc_calls_are_metered(general_settings):  # pyright: ignore[reportUnknownArgumentType]  # untyped proxy settings dict
        return response
    created: Final = _created_session(bytes(response.body))
    if created is None:
        return response
    model: Final = _passthrough_session_model(create.body, created[1])
    if model is None:
        run_detached(_end_unmetered_passthrough_session(created[2], upstream))
        raise HTTPException(status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE, detail=_UNMETERED_SESSION_DETAIL)
    try:
        attribution: Final = await _meter_attribution(create, model, user_api_key_dict)
    except Exception as error:  # noqa: BLE001  # any refusal of the create's own data ends the session below
        if not _caused_by_the_caller(error):
            verbose_proxy_logger.exception("The proxy could not attribute Live session %s to its caller", created[2])
            return _left_running(response, created[2])
        verbose_proxy_logger.warning(
            "The proxy refused to meter Live session %s for the caller's own request data: %s", created[2], error
        )
        run_detached(_end_unmetered_passthrough_session(created[2], upstream))
        raise HTTPException(
            status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE, detail=_UNMETERED_SESSION_DETAIL
        ) from None
    session: Final = _PassThroughLiveSession(
        session_id=created[2], model=model, upstream=upstream, attribution=attribution
    )
    if await join_sideband(
        _LIVE_SESSIONS_PATH,
        session.session_id,
        lambda client, metered_seconds: _meter_passthrough(
            client,
            session,
            LiveAttach(
                session_id=session.session_id,
                metered=True,
                metered_seconds=metered_seconds,
                on_metered=client.bill_seconds,
                joins_on_session_event=True,
            ),
        ),
        joins_on_session_event=True,
    ):
        return response
    return _left_running(response, session.session_id)


@router.websocket("/v1/live/sessions/{session_id}/attach")
@router.websocket("/live/sessions/{session_id}/attach")
@router.websocket("/openai/v1/live/sessions/{session_id}/attach")
async def attach_live_session(
    websocket: WebSocket,
    session_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth_live_websocket)],
) -> None:
    """Join a WebRTC session as a sideband. Usage is billed once, by the proxy's own sideband."""
    from litellm.proxy.proxy_server import (
        _authorize_live_session_model,  # pyright: ignore[reportPrivateUsage]  # the same model check a Live WebSocket session gets
        _reject_realtime_session,  # pyright: ignore[reportPrivateUsage]  # closes the socket and releases its holds
        _release_realtime_budget_reservation,  # pyright: ignore[reportPrivateUsage]  # the upgrade auth reserved budget for this socket
        _release_realtime_max_parallel_slot,  # pyright: ignore[reportPrivateUsage]  # the upgrade auth took a parallel slot for this socket
        _route_realtime_websocket_session,  # pyright: ignore[reportPrivateUsage]  # the WebSocket session route relays live sessions
        live_session_model_authorizer,
    )

    attachable: Final = _attachable_session(session_id, user_api_key_dict)
    try:
        await websocket.accept()
        if attachable is None:
            await websocket.close(code=1008, reason="Unknown session")
    except BaseException:
        await _release_realtime_budget_reservation(user_api_key_dict)
        await _release_realtime_max_parallel_slot(user_api_key_dict)
        raise
    if attachable is None:
        await _release_realtime_budget_reservation(user_api_key_dict)
        await _release_realtime_max_parallel_slot(user_api_key_dict)
        return
    upgrade_auth: Final = user_api_key_dict.model_copy()
    await _release_realtime_budget_reservation(upgrade_auth)
    try:
        session_auth: Final = await _authorize_live_session_model(
            live_session_model_authorizer(), websocket, attachable.model, None
        )
    except (ProxyException, HTTPException):
        await _reject_realtime_session(websocket, upgrade_auth, code=1008, reason="Session not allowed")
        return
    except BaseException:
        await _release_realtime_max_parallel_slot(upgrade_auth)
        raise
    await _route_realtime_websocket_session(
        websocket,
        session_auth,
        route_model=attachable.model,
        model=None,
        intent=None,
        guardrails=None,
        request_path=websocket.url.path,
        live_session_start={"type": "session.start", "session": {"model": attachable.model}},
        live_attach=LiveAttach(session_id=attachable.session_id, metered=False),
        live_client_frame_gate=lambda client_frame, provider: live_client_frame(client_frame, provider, session_auth),
        pinned_deployment_id=attachable.deployment_id,
    )
