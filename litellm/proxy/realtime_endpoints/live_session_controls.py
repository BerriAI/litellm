"""Controls on one GPT-Live session: inbound accept and reject, call control, fork, recording, and sideband attach."""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from typing import Annotated, Final

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, WebSocket
from fastapi import status as http_status
from starlette.datastructures import URL, Headers
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send
from starlette.websockets import WebSocketDisconnect

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, loads_json_object
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # untyped dict params
)
from litellm.llms.openai.live.handler import LiveAttach, LiveBackendWebSocket
from litellm.proxy._types import LitellmUserRoles, ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth, user_api_key_auth_live_websocket
from litellm.proxy.common_utils.custom_openapi_spec import inline_request_body
from litellm.proxy.realtime_endpoints.live_delegation import (
    authorize_live_delegation,
    authorize_reported_delegation,
    delegation_provider,
    deployment_delegation,
    live_client_frame,
    refuse_model_over_budget,
)
from litellm.proxy.realtime_endpoints.live_endpoints import (
    _DO_NOT_RETRY_HEADERS,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _admit_session,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _attachable_session,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _authorize_session_model,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _created_session,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _http_url,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _hung_up,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _LiveSession,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _post_session,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _provider_answer,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _provider_content_type,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _refusal_unless_metered,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _requested_session,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _resolved_deployment,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _ResolvedDeployment,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _routing_data,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _session_action_path,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _session_token,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _tokenized_answer,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _unguarded_routing_data,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
    _usable_session,  # pyright: ignore[reportPrivateUsage]  # one Live feature split across two modules
)
from litellm.proxy.route_priority import yields_to_configured_pass_through
from litellm.realtime_api import main as realtime_main
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.realtime import (
    LIVE_SESSION_ID_HEADER,
    LiveSessionAcceptRequest,
    LiveSessionForkRequest,
    LiveSessionForkResponse,
    LiveSessionReferRequest,
    LiveSessionRejectRequest,
)

router: Final = APIRouter()
attach_router: Final = APIRouter()

_RAW_SESSION_ID: Final = re.compile(r"live_[A-Za-z0-9_-]+")
_UNKNOWN_SESSION_DETAIL: Final = "Session not found"
_UNKNOWN_SESSION_REASON: Final = "Unknown session"
_FORK_MODEL_QUERY_MISMATCH: Final = (
    "A fork runs on its source session's model, so the model query parameter must name that model or be left out"
)
_FORK_UNREADABLE: Final = "The proxy could not read the forked session's delegation, so it ended the fork"
_FORK_READ_SECONDS: Final = 10.0
_SESSION_CLOSE_FRAME: Final = '{"type": "session.close"}'
_RAW_ID_NEEDS_MODEL: Final = "A raw session id needs the model query parameter"
_INBOUND_CONTROL_GRANTS: Final = frozenset({"/live/sessions/*", "/v1/live/sessions/*"})
_INBOUND_GRANT_NEEDED: Final = (
    "Only a proxy admin or a key whose allowed_routes include /v1/live/sessions/* can accept or reject an inbound call"
)
_INBOUND_NEEDS_ONE_DEPLOYMENT: Final = "An inbound call needs a model group with exactly one OpenAI or Azure deployment"
_INBOUND_MODEL_QUERY: Final = "The model group whose one deployment received the inbound call"
LIVE_SESSION_ID_FIELD: Final = "litellm_session_id"
_INVALID_FORK_START: Final = (
    "First message must be a session.start JSON object whose session.model, if set, is the source session's model"
)
_CALL_CONTROL_ANSWER: Final = {
    "description": "The provider applied the action. OpenAI answers with an empty body.",
    "content": {"application/json": {"schema": {"type": "object"}}},
}
_ACCEPT_BODY: Final = {
    "requestBody": inline_request_body(LiveSessionAcceptRequest, {"session": {"type": "live", "model": "gpt-live-1.1"}})
}
_REJECT_BODY: Final = {"requestBody": inline_request_body(LiveSessionRejectRequest, {"status_code": 486})}
_REFER_BODY: Final = {"requestBody": inline_request_body(LiveSessionReferRequest, {"target_uri": "tel:+14155550123"})}
_HANGUP_BODY: Final = {
    "requestBody": {
        "required": False,
        "content": {"application/json": {"schema": {"type": "object", "maxProperties": 0}}},
    }
}
_FORK_BODY: Final = {
    "requestBody": inline_request_body(
        LiveSessionForkRequest, {"transport": {"type": "webrtc", "sdp": "v=0..."}, "session": {}}
    )
}


@dataclass(frozen=True, slots=True)
class _ControlTarget:
    session: _LiveSession
    deployment: _ResolvedDeployment
    stored: bool


def _unknown_session() -> HTTPException:
    return HTTPException(status_code=http_status.HTTP_404_NOT_FOUND, detail=_UNKNOWN_SESSION_DETAIL)


def _names_inbound_grant(allowed_routes: object) -> bool:
    return any(
        isinstance(route, str) and route in _INBOUND_CONTROL_GRANTS for route in as_object_list(allowed_routes) or ()
    )


def _require_inbound_grant(session_id: str, caller: UserAPIKeyAuth) -> None:
    """Only a raw `live_...` id, from a proxy admin or a key granted inbound control by name. A broad route wildcard
    such as `/v1/*` grants no inbound control, so a key gets the grant only when an admin names it."""
    if _RAW_SESSION_ID.fullmatch(session_id) is None:
        raise _unknown_session()
    if caller.user_role == LitellmUserRoles.PROXY_ADMIN or _names_inbound_grant(
        caller.allowed_routes  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # bare list field
    ):
        return
    raise ProxyException(
        message=_INBOUND_GRANT_NEEDED,
        type=ProxyErrorTypes.auth_error,
        param=None,
        code=http_status.HTTP_401_UNAUTHORIZED,
    )


def _pinned_router_deployment(session: _LiveSession, team_id: str | None) -> Mapping[str, object] | None:
    from litellm.proxy.proxy_server import llm_router

    if llm_router is None or not session.deployment_id:
        return None
    deployments: Final = llm_router.registry().deployments(session.model, team_id=team_id) or ()
    candidates: Final = (as_str_mapping(deployment) for deployment in deployments)
    return next(
        (
            deployment
            for deployment in candidates
            if deployment is not None
            and (as_str_mapping(deployment.get("model_info")) or {}).get("id") == session.deployment_id
        ),
        None,
    )


async def _owned_target(
    session_id: str,
    caller: UserAPIKeyAuth,
    *,
    retained: bool,
    needs_model_access: bool = True,
    any_owner: bool = False,
) -> _ControlTarget | None:
    owned: Final = _usable_session(session_id, caller, retained=retained, any_owner=any_owner)
    if owned is None:
        return None
    if needs_model_access:
        await _authorize_session_model(owned.session.model, caller)
    team_id: Final = owned.team_id if any_owner else caller.team_id
    deployment: Final = await _resolved_deployment(
        _pinned_router_deployment(owned.session, team_id) or _sole_deployment(owned.session.model, team_id)
    )
    if deployment is None:
        raise _unknown_session()
    return _ControlTarget(
        session=replace(owned.session, deployment_id=deployment.deployment_id),
        deployment=deployment,
        stored=owned.retained_until is not None,
    )


def _sole_deployment(model: str, team_id: str | None) -> Mapping[str, object] | None:
    """The model group's only deployment. An inbound call's raw id needs one, since only its provider project knows
    the id, and a token whose own deployment was edited away falls back to it."""
    from litellm.proxy.proxy_server import llm_router

    deployments: Final = () if llm_router is None else llm_router.registry().deployments(model, team_id=team_id) or ()
    return as_str_mapping(deployments[0]) if len(deployments) == 1 else None


async def _resolved_inbound_deployment(model: str, caller: UserAPIKeyAuth) -> _ResolvedDeployment:
    resolved: Final = await _resolved_deployment(_sole_deployment(model, caller.team_id))
    if resolved is None:
        raise HTTPException(status_code=http_status.HTTP_400_BAD_REQUEST, detail=_INBOUND_NEEDS_ONE_DEPLOYMENT)
    return resolved


async def _inbound_target(session_id: str, model: str | None, caller: UserAPIKeyAuth) -> _ControlTarget:
    _require_inbound_grant(session_id, caller)
    if not model:
        raise HTTPException(status_code=http_status.HTTP_400_BAD_REQUEST, detail=_RAW_ID_NEEDS_MODEL)
    await _authorize_session_model(model, caller)
    deployment: Final = await _resolved_inbound_deployment(model, caller)
    return _ControlTarget(
        session=_LiveSession(session_id=session_id, model=model, deployment_id=deployment.deployment_id),
        deployment=deployment,
        stored=False,
    )


async def _call_target(session_id: str, caller: UserAPIKeyAuth, action: str) -> _ControlTarget:
    hangup: Final = action == "hangup"
    owned: Final = await _owned_target(
        session_id,
        caller,
        retained=False,
        needs_model_access=not hangup,
        any_owner=hangup and caller.user_role == LitellmUserRoles.PROXY_ADMIN,
    )
    if owned is None:
        raise _unknown_session()
    return owned


async def _stored_target(session_id: str, caller: UserAPIKeyAuth) -> _ControlTarget:
    owned: Final = await _owned_target(session_id, caller, retained=True)
    if owned is None:
        raise _unknown_session()
    return owned


async def _optional_json_body(request: Request) -> Mapping[str, object] | None:
    raw_body: Final = await request.body()
    if not raw_body.strip():
        return None
    body: Final = loads_json_object(raw_body)
    if body is None:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST, detail="The request body must be a JSON object"
        )
    return body


async def _forward_call_control(request: Request, target: _ControlTarget, action: str) -> Response:
    body: Final = await _optional_json_body(request)
    answer: Final = await _post_session(
        target.deployment.upstream, body, _session_action_path(target.session.session_id, action)
    )
    return _provider_answer(answer, body)


def _fork_overrides(body: Mapping[str, object], source_model: str) -> Mapping[str, object]:
    if "session" not in body:
        return {}
    overrides: Final = as_str_mapping(body.get("session"))
    if overrides is None:
        raise HTTPException(status_code=http_status.HTTP_400_BAD_REQUEST, detail="session must be an object")
    if overrides.get("model", source_model) != source_model:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail="A fork cannot change session.model to another model group",
        )
    return {name: value for name, value in overrides.items() if name != "model"}


class _UpstreamRecording(StreamingResponse):
    def __init__(self, upstream: httpx.Response) -> None:
        super().__init__(
            content=upstream.aiter_bytes(),
            status_code=upstream.status_code,
            media_type=_provider_content_type(upstream.headers, "application/octet-stream"),
        )
        self._upstream: Final = upstream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._upstream.aclose()


def _with_session_token(frame: str, mint_token: Callable[[str], str]) -> str | None:
    """The `session.started` frame with the proxy's session token added beside the provider's own id, else None."""
    event: Final = loads_json_object(frame)
    if event is None or event.get("type") != "session.started":
        return None
    session: Final = as_str_mapping(event.get("session"))
    session_id: Final = None if session is None else session.get("id")
    if session is None or not isinstance(session_id, str) or not session_id:
        return None
    return json.dumps({**event, "session": {**session, LIVE_SESSION_ID_FIELD: mint_token(session_id)}})


async def _refuse_a_fork_beyond_its_delegation(
    deployment: _ResolvedDeployment, forked_id: str, caller: UserAPIKeyAuth
) -> None:
    """A fork keeps whatever its source delegated, including a later `session.update`, and a fork's own partial
    delegation merges into it. Only the provider knows the result, so the proxy reads it from a sideband on the fork
    and ends there a fork the caller may not run. Its billing sideband is already on, so the caller pays for the
    provider's charge for it."""
    try:
        async with realtime_main.openai_live_sessions.attach_socket(deployment.upstream, forked_id) as sideband:
            started: Final = _started_session(await asyncio.wait_for(sideband.recv(), _FORK_READ_SECONDS))
            await _admitted_or_closed(
                sideband,
                started,
                delegation_provider(deployment.litellm_params),
                caller,
                hang_up=lambda: _hung_up(deployment.upstream, forked_id),
            )
    except (ProxyException, HTTPException) as refused:
        raise _not_to_be_retried(refused) from refused
    except Exception as unreadable:  # noqa: BLE001  # no sideband on the fork, so it is ended by hangup and refused
        await _hung_up(deployment.upstream, forked_id)
        raise HTTPException(
            status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE, detail=_FORK_UNREADABLE, headers=_DO_NOT_RETRY_HEADERS
        ) from unreadable


def _not_to_be_retried(refused: ProxyException | HTTPException) -> ProxyException | HTTPException:
    match refused:
        case HTTPException():
            return HTTPException(
                status_code=refused.status_code,
                detail=refused.detail,
                headers={**(refused.headers or {}), **_DO_NOT_RETRY_HEADERS},
            )
        case ProxyException():
            return ProxyException(
                message=refused.message,
                type=refused.type,
                param=refused.param,
                code=refused.code,
                headers={**refused.headers, **_DO_NOT_RETRY_HEADERS},
                openai_code=None if refused.openai_code is None else str(refused.openai_code),
                provider_specific_fields=refused.provider_specific_fields,
                keep_status=True,
            )


async def _admitted_or_closed(
    sideband: LiveBackendWebSocket,
    started: Mapping[str, object] | None,
    provider: str | None,
    caller: UserAPIKeyAuth,
    *,
    hang_up: Callable[[], Awaitable[bool]],
) -> None:
    try:
        if started is None:
            raise HTTPException(
                status_code=http_status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_FORK_UNREADABLE,
                headers=_DO_NOT_RETRY_HEADERS,
            )
        await authorize_reported_delegation(started, provider, caller)
    except (ProxyException, HTTPException):
        if not await _closed(sideband):
            await hang_up()
        raise


async def _closed(sideband: LiveBackendWebSocket) -> bool:
    try:
        await sideband.send(_SESSION_CLOSE_FRAME)
        await asyncio.wait_for(_until_session_closed(sideband), _FORK_READ_SECONDS)
    except Exception:  # noqa: BLE001  # a close the provider never confirms leaves the fork to the hangup
        return False
    return True


async def _until_session_closed(sideband: LiveBackendWebSocket) -> None:
    while _event_type(await sideband.recv()) != "session.closed":
        pass


def _event_type(frame: str | bytes) -> object:
    event: Final = loads_json_object(frame) if isinstance(frame, str) else None
    return None if event is None else event.get("type")


def _started_session(frame: str | bytes) -> Mapping[str, object] | None:
    event: Final = loads_json_object(frame) if isinstance(frame, str) else None
    if event is None or event.get("type") != "session.started":
        return None
    return as_str_mapping(event.get("session")) or {}


class _DelegationCheckedFork:
    """A WebSocket fork's client, held back from the provider's `session.started` until the caller may run what
    the fork delegates to."""

    def __init__(
        self, client: "WebSocket | _StoredSessionSocket", caller: UserAPIKeyAuth, provider: str | None
    ) -> None:
        self._client: Final = client
        self._caller: Final = caller
        self._provider: Final = provider
        self._checked = False

    @property
    def scope(self) -> Scope:
        return self._client.scope

    @property
    def headers(self) -> Headers:
        return self._client.headers

    @property
    def url(self) -> URL:
        return self._client.url

    async def receive_text(self) -> str:
        return await self._client.receive_text()

    async def send_text(self, data: str) -> None:
        started: Final = None if self._checked else _started_session(data)
        if started is not None:
            self._checked = True
            try:
                await authorize_reported_delegation(started, self._provider, self._caller)
            except (ProxyException, HTTPException) as refused:
                await self._client.close(code=1008, reason="Session not allowed")
                raise WebSocketDisconnect(code=1008, reason="Session not allowed") from refused
        await self._client.send_text(data)

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        await self._client.close(code=code, reason=reason)


class _StoredSessionSocket:
    def __init__(self, client: WebSocket, mint_token: Callable[[str], str]) -> None:
        self._client: Final = client
        self._mint_token: Final = mint_token
        self._token_sent = False

    @property
    def scope(self) -> Scope:
        return self._client.scope

    @property
    def headers(self) -> Headers:
        return self._client.headers

    @property
    def url(self) -> URL:
        return self._client.url

    async def receive_text(self) -> str:
        return await self._client.receive_text()

    async def send_text(self, data: str) -> None:
        tokened: Final = None if self._token_sent else _with_session_token(data, self._mint_token)
        if tokened is not None:
            self._token_sent = True
        await self._client.send_text(data if tokened is None else tokened)

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        await self._client.close(code=code, reason=reason)


@dataclass(frozen=True, slots=True)
class StoredSessionRelay:
    client: _StoredSessionSocket
    deployment_id: str


def _stored_session_socket(
    websocket: WebSocket, model: str, deployment_id: str, caller: UserAPIKeyAuth
) -> _StoredSessionSocket:
    return _StoredSessionSocket(
        websocket,
        lambda session_id: _session_token(
            _LiveSession(session_id=session_id, model=model, deployment_id=deployment_id), caller, stored=True
        ),
    )


async def stored_session_relay(
    websocket: WebSocket, session_start: Mapping[str, object], model: str, caller: UserAPIKeyAuth
) -> StoredSessionRelay | None:
    from litellm.proxy.proxy_server import llm_router
    from litellm.proxy.realtime_endpoints.endpoints import (
        _serving_deployment_id,  # pyright: ignore[reportPrivateUsage]  # the same up-front deployment pick a WebRTC call gets
    )

    session: Final = as_str_mapping(session_start.get("session"))
    if session is None or session.get("store") is not True:
        return None
    try:
        routing: Final = await _routing_data(
            Request(scope={**websocket.scope, "type": "http", "method": "GET"}), caller, model
        )
    except Exception:  # noqa: BLE001  # the session route that follows refuses the same request and releases its holds
        return None
    routed_model: Final = routing.get("model")
    group: Final = routed_model if isinstance(routed_model, str) and routed_model else model
    deployment_id: Final = await _serving_deployment_id(llm_router, group, routing)
    if deployment_id is None:
        return None
    return StoredSessionRelay(
        client=_stored_session_socket(websocket, group, deployment_id, caller), deployment_id=deployment_id
    )


async def _accept_or_refuse(websocket: WebSocket, caller: UserAPIKeyAuth, refusal: str | None) -> bool:
    from litellm.proxy.proxy_server import (
        _release_realtime_budget_reservation,  # pyright: ignore[reportPrivateUsage]  # the upgrade auth reserved budget for this socket
        _release_realtime_max_parallel_slot,  # pyright: ignore[reportPrivateUsage]  # the upgrade auth took a parallel slot for this socket
    )

    try:
        await websocket.accept()
        if refusal is not None:
            await websocket.close(code=1008, reason=refusal)
    except BaseException:
        await _release_realtime_budget_reservation(caller)
        await _release_realtime_max_parallel_slot(caller)
        raise
    if refusal is None:
        return True
    await _release_realtime_budget_reservation(caller)
    await _release_realtime_max_parallel_slot(caller)
    return False


def _attach_target(session_id: str, caller: UserAPIKeyAuth) -> _LiveSession | str:
    owned: Final = _attachable_session(session_id, caller)
    return owned if owned is not None else _UNKNOWN_SESSION_REASON


def _fork_session_start(first_message: str, source_model: str) -> Mapping[str, object] | None:
    frame: Final = loads_json_object(first_message)
    if frame is None or frame.get("type") != "session.start":
        return None
    overrides: Final = as_str_mapping(frame.get("session", {}))
    if overrides is None or overrides.get("model", source_model) != source_model:
        return None
    return {**frame, "session": {**overrides, "model": source_model}}


@router.post(
    "/v1/live/sessions/{session_id}/accept",
    tags=["realtime"],
    responses={200: _CALL_CONTROL_ANSWER},
    openapi_extra=_ACCEPT_BODY,
)
@router.post("/live/sessions/{session_id}/accept", tags=["realtime"], include_in_schema=False)
@yields_to_configured_pass_through
async def accept_live_session(
    session_id: str,
    request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    """Accept an inbound call by its raw `live_...` id. Needs a proxy admin or a key granted inbound control.
    The `x-litellm-live-session-id` response header carries the session token the call's other controls take."""
    _require_inbound_grant(session_id, user_api_key_dict)
    requested: Final = await _requested_session(request)
    if requested is None:
        raise HTTPException(status_code=http_status.HTTP_400_BAD_REQUEST, detail="session.model is required")
    body, session, model = requested
    admitted: Final = await _admit_session(
        request,
        user_api_key_dict,
        session,
        model,
        deployment_for=lambda group, _routing: _resolved_inbound_deployment(group, user_api_key_dict),
    )
    deployment: Final = admitted.deployment
    answer: Final = await _post_session(
        deployment.upstream,
        {**body, "session": {**admitted.provider_session, "model": deployment.provider_model}},
        _session_action_path(session_id, "accept"),
    )
    if not answer.is_success:
        return _provider_answer(answer, body)
    accepted: Final = _LiveSession(session_id=session_id, model=model, deployment_id=deployment.deployment_id)
    stored: Final = session.get("store") is True
    refusal: Final = await _refusal_unless_metered(
        accepted, deployment.upstream, user_api_key_dict, call_is_live=True, stored=stored
    )
    if refusal is not None:
        return refusal
    return _provider_answer(
        answer, body, {LIVE_SESSION_ID_HEADER: _session_token(accepted, user_api_key_dict, stored=stored)}
    )


@router.post(
    "/v1/live/sessions/{session_id}/reject",
    tags=["realtime"],
    responses={200: _CALL_CONTROL_ANSWER},
    openapi_extra=_REJECT_BODY,
)
@router.post("/live/sessions/{session_id}/reject", tags=["realtime"], include_in_schema=False)
@yields_to_configured_pass_through
async def reject_live_session(
    session_id: str,
    request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    model: Annotated[str | None, Query(description=_INBOUND_MODEL_QUERY)] = None,
) -> Response:
    """Reject an inbound call by its raw `live_...` id. Needs a proxy admin or a key granted inbound control."""
    target: Final = await _inbound_target(session_id, model, user_api_key_dict)
    return await _forward_call_control(request, target, "reject")


@router.post(
    "/v1/live/sessions/{session_id}/refer",
    tags=["realtime"],
    responses={200: _CALL_CONTROL_ANSWER},
    openapi_extra=_REFER_BODY,
)
@router.post("/live/sessions/{session_id}/refer", tags=["realtime"], include_in_schema=False)
@yields_to_configured_pass_through
async def refer_live_session(
    session_id: str,
    request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    """Transfer a SIP call by its proxy session token."""
    return await _forward_call_control(request, await _call_target(session_id, user_api_key_dict, "refer"), "refer")


@router.post(
    "/v1/live/sessions/{session_id}/hangup",
    tags=["realtime"],
    responses={200: _CALL_CONTROL_ANSWER},
    openapi_extra=_HANGUP_BODY,
)
@router.post("/live/sessions/{session_id}/hangup", tags=["realtime"], include_in_schema=False)
@yields_to_configured_pass_through
async def hangup_live_session(
    session_id: str,
    request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    """End a call by its proxy session token."""
    return await _forward_call_control(request, await _call_target(session_id, user_api_key_dict, "hangup"), "hangup")


@router.post(
    "/v1/live/sessions/{session_id}/fork",
    tags=["realtime"],
    status_code=http_status.HTTP_201_CREATED,
    responses={201: {"model": LiveSessionForkResponse}},
    openapi_extra=_FORK_BODY,
)
@router.post("/live/sessions/{session_id}/fork", tags=["realtime"], include_in_schema=False)
@yields_to_configured_pass_through
async def fork_live_session(
    session_id: str,
    request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    """Start a new session from a stored one over WebRTC. The answer carries a new session token and is metered."""
    target: Final = await _stored_target(session_id, user_api_key_dict)
    named_model: Final = request.query_params.get("model")
    if named_model is not None and named_model != target.session.model:
        raise HTTPException(status_code=http_status.HTTP_400_BAD_REQUEST, detail=_FORK_MODEL_QUERY_MISMATCH)
    await refuse_model_over_budget(target.session.model, user_api_key_dict, refusal="this session cannot be forked")
    body: Final = await _optional_json_body(request) or {}
    transport: Final = as_str_mapping(body.get("transport"))
    if transport is None:
        raise HTTPException(status_code=http_status.HTTP_400_BAD_REQUEST, detail="transport must be an object")
    overrides: Final = _fork_overrides(body, target.session.model)
    await authorize_live_delegation(overrides, user_api_key_dict)
    await _unguarded_routing_data(request, user_api_key_dict, target.session.model)
    provider_overrides: Final = deployment_delegation(overrides, target.deployment.litellm_params, user_api_key_dict)
    forwarded: Final = {**body, "session": provider_overrides} if "session" in body else body
    answer: Final = await _post_session(
        target.deployment.upstream, forwarded, _session_action_path(target.session.session_id, "fork")
    )
    created_parts: Final = _created_session(answer) if answer.is_success else None
    if created_parts is None:
        return _provider_answer(answer, body)
    created, created_session, forked_id = created_parts
    forked: Final = _LiveSession(
        session_id=forked_id, model=target.session.model, deployment_id=target.session.deployment_id
    )
    store_override: Final = overrides.get("store")
    stored: Final = store_override if isinstance(store_override, bool) else target.stored
    refusal: Final = await _refusal_unless_metered(
        forked,
        target.deployment.upstream,
        user_api_key_dict,
        call_is_live=transport.get("type") == "sip",
        stored=stored,
    )
    if refusal is not None:
        return refusal
    await _refuse_a_fork_beyond_its_delegation(target.deployment, forked_id, user_api_key_dict)
    return _tokenized_answer(answer, created, created_session, forked, user_api_key_dict, stored=stored)


@router.get("/v1/live/sessions/{session_id}/content", tags=["realtime"])
@router.get("/live/sessions/{session_id}/content", tags=["realtime"], include_in_schema=False)
@yields_to_configured_pass_through
async def download_live_session_content(
    session_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    """Stream a stored session's recording by its proxy session token."""
    target: Final = await _stored_target(session_id, user_api_key_dict)
    upstream: Final = target.deployment.upstream
    http_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.PassThroughEndpoint)
    try:
        recording: Final = await http_client.get(  # pyright: ignore[reportUnknownMemberType]  # untyped dict params
            _http_url(upstream, _session_action_path(target.session.session_id, "content")),
            headers=dict(upstream.headers),
            stream=True,
        )
    except httpx.HTTPStatusError as error:
        return _provider_answer(error.response, None)
    return _UpstreamRecording(recording)


@router.websocket("/v1/live/sessions/{session_id}/fork")
@router.websocket("/live/sessions/{session_id}/fork")
async def fork_live_session_socket(
    websocket: WebSocket,
    session_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth_live_websocket)],
) -> None:
    """Start a new session from a stored one over a WebSocket. Its relay bills it like a primary session."""
    from litellm.proxy.proxy_server import (
        _authorize_live_session_model,  # pyright: ignore[reportPrivateUsage]  # the same model check a Live WebSocket session gets
        _receive_live_session_start,  # pyright: ignore[reportPrivateUsage]  # the first-frame wait a Live WebSocket session gets
        _reject_realtime_session,  # pyright: ignore[reportPrivateUsage]  # closes the socket and releases its holds
        _release_realtime_budget_reservation,  # pyright: ignore[reportPrivateUsage]  # the upgrade auth reserved budget for this socket
        _release_realtime_max_parallel_slot,  # pyright: ignore[reportPrivateUsage]  # the upgrade auth took a parallel slot for this socket
        _route_realtime_websocket_session,  # pyright: ignore[reportPrivateUsage]  # the WebSocket session route relays live sessions
        live_session_model_authorizer,
    )

    owned: Final = _usable_session(session_id, user_api_key_dict, retained=True)
    serving: Final = (
        None
        if owned is None
        else _pinned_router_deployment(owned.session, user_api_key_dict.team_id)
        or _sole_deployment(owned.session.model, user_api_key_dict.team_id)
    )
    serving_info: Final = None if serving is None else as_str_mapping(serving.get("model_info"))
    serving_id: Final = None if serving_info is None else serving_info.get("id")
    source: Final = (
        replace(owned.session, deployment_id=serving_id)
        if owned is not None and isinstance(serving_id, str) and serving_id
        else _UNKNOWN_SESSION_REASON
    )
    if not await _accept_or_refuse(websocket, user_api_key_dict, source if isinstance(source, str) else None):
        return
    if isinstance(source, str):
        return
    first_message: Final = await _receive_live_session_start(websocket, user_api_key_dict)
    if first_message is None:
        return
    model: Final = source.model
    session_start: Final = _fork_session_start(first_message, model)
    if session_start is None:
        await _reject_realtime_session(
            websocket,
            user_api_key_dict,
            code=1008,
            reason="Invalid session.start frame",
            error_message=_INVALID_FORK_START,
            error_type="invalid_request_error",
            error_code="invalid_session_start",
        )
        return
    upgrade_auth: Final = user_api_key_dict.model_copy()
    await _release_realtime_budget_reservation(upgrade_auth)
    try:
        session_auth: Final = await _authorize_live_session_model(
            live_session_model_authorizer(), websocket, model, session_start.get("session")
        )
    except (ProxyException, HTTPException):
        await _reject_realtime_session(websocket, upgrade_auth, code=1008, reason="Session not allowed")
        return
    except BaseException:
        await _release_realtime_max_parallel_slot(upgrade_auth)
        raise
    overrides: Final = as_str_mapping(session_start.get("session")) or {}
    store_override: Final = overrides.get("store")
    source_stored: Final = owned is not None and owned.retained_until is not None
    stored: Final = store_override if isinstance(store_override, bool) else source_stored
    await _route_realtime_websocket_session(
        _DelegationCheckedFork(  # pyright: ignore[reportArgumentType]  # only the socket surface the session route reads
            _stored_session_socket(websocket, model, source.deployment_id, session_auth) if stored else websocket,
            session_auth,
            delegation_provider(as_str_mapping(serving.get("litellm_params")) if serving is not None else None),
        ),
        session_auth,
        route_model=model,
        model=None,
        intent=None,
        guardrails=None,
        request_path=websocket.url.path,
        live_session_start=session_start,
        live_fork_of=source.session_id,
        live_client_frame_gate=lambda client_frame, provider: live_client_frame(client_frame, provider, session_auth),
        pinned_deployment_id=source.deployment_id,
    )


@attach_router.websocket("/v1/live/sessions/{session_id}/attach")
@attach_router.websocket("/live/sessions/{session_id}/attach")
@attach_router.websocket("/openai/v1/live/sessions/{session_id}/attach")
async def attach_live_session(
    websocket: WebSocket,
    session_id: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth_live_websocket)],
) -> None:
    """Join a running session as a sideband. Usage is billed once, by the proxy's own sideband."""
    from litellm.proxy.proxy_server import (
        _authorize_live_session_model,  # pyright: ignore[reportPrivateUsage]  # the same model check a Live WebSocket session gets
        _reject_realtime_session,  # pyright: ignore[reportPrivateUsage]  # closes the socket and releases its holds
        _release_realtime_budget_reservation,  # pyright: ignore[reportPrivateUsage]  # the upgrade auth reserved budget for this socket
        _release_realtime_max_parallel_slot,  # pyright: ignore[reportPrivateUsage]  # the upgrade auth took a parallel slot for this socket
        _route_realtime_websocket_session,  # pyright: ignore[reportPrivateUsage]  # the WebSocket session route relays live sessions
        live_session_model_authorizer,
    )

    target: Final = _attach_target(session_id, user_api_key_dict)
    if not await _accept_or_refuse(websocket, user_api_key_dict, target if isinstance(target, str) else None):
        return
    if isinstance(target, str):
        return
    upgrade_auth: Final = user_api_key_dict.model_copy()
    await _release_realtime_budget_reservation(upgrade_auth)
    try:
        session_auth: Final = await _authorize_live_session_model(
            live_session_model_authorizer(), websocket, target.model, None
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
        route_model=target.model,
        model=None,
        intent=None,
        guardrails=None,
        request_path=websocket.url.path,
        live_session_start={"type": "session.start", "session": {"model": target.model}},
        live_attach=LiveAttach(session_id=target.session_id, metered=False),
        live_client_frame_gate=lambda client_frame, provider: live_client_frame(client_frame, provider, session_auth),
        pinned_deployment_id=target.deployment_id or None,
    )
