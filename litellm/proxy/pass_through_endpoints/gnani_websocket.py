from __future__ import annotations

import asyncio
import json
import logging
import math
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final, Protocol

import httpx
from fastapi import APIRouter, HTTPException, Request, WebSocket
from pydantic import TypeAdapter
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping, error_status_code
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import realtime_ssl_for_url
from litellm.llms.gnani.text_to_speech.websocket import (
    GNANI_TTS_WEBSOCKET_ROUTE,
    MAX_PROVIDER_FRAME_BYTES,
    ProtocolError,
    SynthesisRequest,
    SynthesisState,
    provider_event,
    synthesis_request,
    websocket_target,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth_websocket_for_model
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    HttpPassThroughEndpointHelpers,
    resolve_team_callback_wiring,
)
from litellm.proxy.pass_through_endpoints.success_handler import (
    PassThroughEndpointLogging,
    complete_despite_cancellation,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.passthrough_endpoints.pass_through_endpoints import PassthroughStandardLoggingPayload
from litellm.utils import get_model_info

router: Final = APIRouter()
_FIELDS: Final = TypeAdapter(Mapping[str, object])
_SUCCESS: Final = PassThroughEndpointLogging()
_UPSTREAM_LOGGER: Final = logging.Logger("litellm.gnani.websocket", level=logging.WARNING)


@dataclass(frozen=True, slots=True)
class GnaniDeployment:
    model: str
    target: str
    api_key: str = field(repr=False)
    character_rate: float
    timeout: float
    configured: Mapping[str, object] = field(repr=False)


def configured_deployment(
    model: str, llm_router: litellm.Router | None, team_id: str | None = None
) -> GnaniDeployment | ProtocolError:
    if llm_router is None:
        return ProtocolError("Configure a Gnani Timbre deployment before using WebSocket TTS", 503)
    deployments: Final = llm_router.registry().deployments(model, source="all", team_id=team_id)
    if len(deployments) != 1:
        return ProtocolError("WebSocket TTS requires an alias with exactly one configured deployment", 400)
    configured: Final = _FIELDS.validate_python(deployments[0])
    params: Final = as_str_mapping(configured.get("litellm_params")) or {}
    model_info: Final = as_str_mapping(configured.get("model_info")) or {}
    backend: Final = params.get("model")
    if not isinstance(backend, str) or not backend.startswith("gnani/"):
        return ProtocolError("The selected deployment is not a Gnani model", 400)
    try:
        catalog: Final = get_model_info(model=backend.removeprefix("gnani/"), custom_llm_provider="gnani")
    except Exception:  # noqa: BLE001  # model lookup raises plain exceptions for missing metadata
        return ProtocolError("The selected model has no Gnani WebSocket TTS capability metadata", 400)
    if (catalog.get("provider_specific_entry") or {}).get("gnani_supports_websocket_tts") != 1:
        return ProtocolError("The selected model does not support native WebSocket TTS", 400)
    price: Final = _nonnegative_finite(
        next(
            (
                source.get("input_cost_per_character")
                for source in (params, model_info, catalog)
                if source.get("input_cost_per_character") is not None
            ),
            None,
        )
    )
    if price is None:
        return ProtocolError("Configure input_cost_per_character in USD for this Gnani deployment", 400)
    key: Final = params.get("api_key") or get_secret_str("GNANI_API_KEY")
    if not isinstance(key, str) or not key:
        return ProtocolError("Configure GNANI_API_KEY for this deployment", 503)
    api_base: Final = params.get("api_base")
    target: Final = websocket_target(api_base if isinstance(api_base, str) else None)
    if isinstance(target, ProtocolError):
        return target
    timeout: Final = _nonnegative_finite(params.get("timeout", litellm.request_timeout))
    if timeout is None or timeout == 0:
        return ProtocolError("Configure a positive timeout for this deployment", 503)
    return GnaniDeployment(backend, target, key, float(price), float(timeout), configured)


def _nonnegative_finite(value: object) -> float | None:
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def request_cost(body: Mapping[str, object], llm_router: litellm.Router | None, team_id: str | None = None) -> float:
    text: Final = body.get("text")
    model: Final = body.get("model")
    if not isinstance(text, str) or not isinstance(model, str):
        return 0.0
    deployment: Final = configured_deployment(model, llm_router, team_id)
    if isinstance(deployment, ProtocolError):
        raise HTTPException(deployment.status, deployment.message)
    return len(text) * deployment.character_rate


class _GnaniConnect(connect):
    def process_redirect(self, exc: Exception) -> Exception:
        return exc


class UpstreamSocket(Protocol):
    async def send(self, message: str) -> None: ...

    async def recv(self) -> str | bytes: ...


@asynccontextmanager
async def connect_gnani(deployment: GnaniDeployment) -> AsyncGenerator[UpstreamSocket]:
    async with _GnaniConnect(
        deployment.target,
        additional_headers={"X-API-Key-ID": deployment.api_key},
        ssl=realtime_ssl_for_url(deployment.target),
        open_timeout=min(deployment.timeout, 10),
        close_timeout=5,
        max_size=MAX_PROVIDER_FRAME_BYTES,
        max_queue=1,
        compression=None,
        logger=_UPSTREAM_LOGGER,
    ) as upstream:
        try:
            yield upstream
        finally:
            drain: Final = asyncio.create_task(_discard_remaining_events(upstream))
            try:
                await upstream.close()
            finally:
                drain.cancel()
                _ = await asyncio.gather(drain, return_exceptions=True)


async def _discard_remaining_events(upstream: UpstreamSocket) -> None:
    with suppress(ConnectionClosed):
        while True:
            _ = await upstream.recv()


@dataclass(frozen=True, slots=True)
class TurnResult:
    frames: tuple[str, ...]
    close: bool = False


def _http_request(websocket: WebSocket) -> Request:
    return Request({**websocket.scope, "type": "http", "method": "POST", "state": {}})


class TurnAccounting:
    def __init__(
        self,
        websocket: WebSocket,
        alias: str,
        deployment: GnaniDeployment,
        auth: UserAPIKeyAuth,
        request: SynthesisRequest,
    ) -> None:
        from litellm.proxy.proxy_server import proxy_config

        callbacks: Final = resolve_team_callback_wiring(auth, proxy_config, "gnani_websocket_tts")
        self.auth = auth
        self.deployment = deployment
        self.request = request
        self.started = datetime.now()  # noqa: DTZ005  # shared logging uses naive timestamps
        self.call_id = str(uuid.uuid4())
        self.logging = Logging(
            model=deployment.model,
            messages=[{"role": "user", "content": request.text}],
            stream=False,
            call_type="pass_through_endpoint",
            start_time=self.started,
            litellm_call_id=self.call_id,
            function_id="gnani_websocket_tts",
            dynamic_success_callbacks=callbacks.success_callbacks,
            dynamic_failure_callbacks=callbacks.failure_callbacks,
            kwargs=callbacks.logging_kwargs,
        )
        self.payload: PassthroughStandardLoggingPayload = {
            "url": deployment.target,
            "request_body": dict(request.upstream(deployment.model)),
            "request_method": "WEBSOCKET",
        }
        self.kwargs = _FIELDS.validate_python(
            HttpPassThroughEndpointHelpers.init_kwargs_for_pass_through_endpoint(  # pyright: ignore[reportUnknownMemberType]  # legacy logging helper returns an untyped dictionary
                request=_http_request(websocket),
                user_api_key_dict=auth,
                passthrough_logging_payload=self.payload,
                logging_obj=self.logging,
                _parsed_body={"model": alias, "input": request.text},
                litellm_call_id=self.call_id,
            )
        )
        base_params: Final = as_str_mapping(self.kwargs.get("litellm_params")) or {}
        self.metadata = {
            **(as_str_mapping(base_params.get("metadata")) or {}),
            "model_group": alias,
            "model_info": dict(as_str_mapping(deployment.configured.get("model_info")) or {}),
            "deployment": deployment.model,
        }
        self.params = {
            **base_params,
            "metadata": self.metadata,
            "model_info": dict(as_str_mapping(deployment.configured.get("model_info")) or {}),
            "custom_llm_provider": "gnani",
            "deployment": deployment.model,
        }
        self.data = {
            **self.kwargs,
            "litellm_params": self.params,
            "model": alias,
            "input": request.text,
            "litellm_logging_obj": self.logging,
        }
        self.logging.update_environment_variables(  # pyright: ignore[reportUnknownMemberType]  # logging accepts untyped parameter dictionaries
            model=deployment.model,
            user=auth.user_id or "",
            optional_params={},
            litellm_params=self.params,
            call_type="pass_through_endpoint",
        )

    async def finish(self, state: SynthesisState) -> None:
        from litellm.proxy.proxy_server import llm_router, proxy_logging_obj
        from litellm.proxy.spend_tracking.budget_reservation import (
            release_budget_reservation_on_cancel,
            release_or_invalidate_budget_reservation,
        )

        cost: Final = (
            len(self.request.text) * self.deployment.character_rate if state.sent and not state.refused else 0.0
        )
        try:
            if not state.sent or state.refused:
                await proxy_logging_obj.post_call_failure_hook(  # pyright: ignore[reportUnknownMemberType]  # proxy hooks accept untyped request dictionaries
                    user_api_key_dict=self.auth,
                    original_exception=HTTPException(
                        state.failure.status if state.failure else 400,
                        state.failure.message if state.failure else "Gnani refused synthesis",
                    ),
                    request_data=self.data,
                )
                return
            if llm_router is not None:
                _ = await llm_router.increment_deployment_usage_before_callbacks(
                    self.metadata, str(self.data["model"]), 0, None
                )
            summary: Final[Mapping[str, object]] = {
                "characters": len(self.request.text),
                "audio_bytes": state.audio_bytes,
                "audio_chunks": state.chunks,
                "cost_basis": "configured_character_rate",
                "outcome": "complete" if state.finished and state.failure is None else "incomplete_estimate",
            }
            await _SUCCESS.pass_through_async_success_handler(
                httpx_response=httpx.Response(200, json=summary, request=httpx.Request("GET", self.deployment.target)),
                response_body=dict(summary),
                logging_obj=self.logging,
                url_route=GNANI_TTS_WEBSOCKET_ROUTE,
                result="gnani_websocket_synthesis",
                start_time=self.started,
                end_time=datetime.now(),  # noqa: DTZ005  # shared logging uses naive timestamps
                cache_hit=False,
                request_body=dict(self.request.upstream(self.deployment.model)),
                passthrough_logging_payload={**self.payload, "response_body": summary, "cost_per_request": cost},
                custom_llm_provider="gnani",
                finalize_before_dispatch=True,
                **{
                    key: value
                    for key, value in self.kwargs.items()
                    if key not in ("passthrough_logging_payload", "litellm_params")
                },
                litellm_params=self.params,
            )
        finally:
            try:
                if state.sent and not state.refused:
                    await release_budget_reservation_on_cancel(self.auth.budget_reservation)
                else:
                    await release_or_invalidate_budget_reservation(self.auth.budget_reservation)
            finally:
                await proxy_logging_obj.arelease_max_parallel_requests(self.auth)


async def _stream_turn(
    send: Callable[[str], Awaitable[None]],
    request: SynthesisRequest,
    deployment: GnaniDeployment,
    state: SynthesisState,
    dial: Callable[[GnaniDeployment], AbstractAsyncContextManager[UpstreamSocket]] = connect_gnani,
) -> TurnResult:
    async with dial(deployment) as upstream:
        state.dispatched()
        await upstream.send(json.dumps(request.upstream(deployment.model)))
        while (result := await _relay_event(upstream, send, deployment.api_key, state)) is None:
            pass
        return result


async def _relay_event(
    upstream: UpstreamSocket,
    send: Callable[[str], Awaitable[None]],
    api_key: str,
    state: SynthesisState,
) -> TurnResult | None:
    event: Final = provider_event(await upstream.recv(), api_key)
    if isinstance(event, ProtocolError):
        state.fail(event)
        return TurnResult((event.frame(),), close=True)
    failure: Final = state.receive(event)
    if failure is not None:
        state.fail(failure)
        return TurnResult((failure.frame(),), close=True)
    if state.finished:
        return TurnResult((event.frame,) if state.final_chunk is None else (state.final_chunk, event.frame))
    if not event.chunk_complete:
        await send(event.frame)
    return None


async def _turn(websocket: WebSocket, alias: str, request: SynthesisRequest, deployment: GnaniDeployment) -> TurnResult:
    from litellm.proxy.proxy_server import llm_router

    auth: Final = await user_api_key_auth_websocket_for_model(
        websocket, alias, close_on_auth_error=False, request_body={"text": request.text}
    )
    from litellm.proxy.spend_tracking.budget_reservation import release_unbound_budget_reservation

    try:
        current: Final = configured_deployment(alias, llm_router, auth.team_id)
        if current != deployment:
            return TurnResult((ProtocolError("Deployment changed. Reconnect the WebSocket", 409).frame(),), close=True)
        return await _admitted_turn(websocket, alias, request, deployment, auth)
    finally:
        await complete_despite_cancellation(release_unbound_budget_reservation(auth.budget_reservation or {}))


async def _admitted_turn(
    websocket: WebSocket, alias: str, request: SynthesisRequest, deployment: GnaniDeployment, auth: UserAPIKeyAuth
) -> TurnResult:
    from litellm.proxy.proxy_server import llm_router, proxy_logging_obj

    accounting: Final = TurnAccounting(websocket, alias, deployment, auth, request)
    state: Final = SynthesisState()
    try:
        prepared: Final = _FIELDS.validate_python(
            await proxy_logging_obj.pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # proxy hooks accept untyped request dictionaries
                user_api_key_dict=auth, data=accounting.data, call_type="pass_through_endpoint"
            )
        )
        if prepared.get("input") != request.text or prepared.get("model") != alias:
            raise HTTPException(400, "WebSocket TTS does not support hooks that rewrite the model or text")
        if llm_router is None:
            raise HTTPException(503, "The model router is unavailable")
        selected: Final = _FIELDS.validate_python(await llm_router.select(alias, dict(prepared), input=request.text))
        if selected.get("model_info") != deployment.configured.get("model_info"):
            raise HTTPException(409, "The configured deployment changed. Reconnect the WebSocket")
        _ = await llm_router.async_admit_deployment_turn(
            alias, deployment.configured, prepared, {"input": request.text}
        )
        result: Final = await asyncio.wait_for(
            _stream_turn(websocket.send_text, request, deployment, state), timeout=deployment.timeout
        )
    except asyncio.CancelledError:
        state.failure = ProtocolError("Client disconnected", 499)
        raise
    except Exception as error:  # noqa: BLE001  # normalize provider and proxy failures without exposing credentials
        status: Final = (
            error.response.status_code
            if isinstance(error, InvalidStatus)
            else error_status_code(error, 504 if isinstance(error, TimeoutError) else 502)
        )
        state.failure = ProtocolError(
            "Synthesis refused by LiteLLM or Gnani" if status < 500 else "Gnani WebSocket synthesis failed", status
        )
        return TurnResult((state.failure.frame(),), close=status >= 500 or isinstance(error, InvalidStatus))
    else:
        return result
    finally:
        await complete_despite_cancellation(accounting.finish(state))


async def _receive(websocket: WebSocket) -> str | None:
    message: Final = await websocket.receive()
    if message["type"] == "websocket.disconnect":
        return None
    text: Final = message.get("text")
    return text if isinstance(text, str) else ""


async def _one_turn(
    websocket: WebSocket, alias: str, request: SynthesisRequest, deployment: GnaniDeployment
) -> TurnResult | None:
    synthesis: Final = asyncio.create_task(_turn(websocket, alias, request, deployment))
    client: Final = asyncio.create_task(_receive(websocket))
    try:
        _ = await asyncio.wait((synthesis, client), return_when=asyncio.FIRST_COMPLETED)
        if client.done():
            synthesis.cancel()
            _ = await asyncio.gather(synthesis, return_exceptions=True)
            return (
                None
                if client.result() is None
                else TurnResult(
                    (ProtocolError("Wait for completion before sending another synthesis").frame(),), close=True
                )
            )
        client.cancel()
        _ = await asyncio.gather(client, return_exceptions=True)
        try:
            return synthesis.result()
        except Exception as error:  # noqa: BLE001  # admission and accounting failures must close the client safely
            return TurnResult(
                (ProtocolError("Synthesis admission failed", error_status_code(error, 503)).frame(),), close=True
            )
    finally:
        client.cancel()
        synthesis.cancel()
        _ = await asyncio.gather(client, synthesis, return_exceptions=True)


@router.websocket(GNANI_TTS_WEBSOCKET_ROUTE)
async def gnani_tts_websocket(websocket: WebSocket, model: str) -> None:
    from litellm.proxy.proxy_server import llm_router

    auth: Final = await user_api_key_auth_websocket_for_model(websocket, model)
    await websocket.accept()
    deployment: Final = configured_deployment(model, llm_router, auth.team_id)
    if isinstance(deployment, ProtocolError):
        await websocket.send_text(deployment.frame())
        await websocket.close(code=1008)
        return
    try:
        while await _serve_next_turn(websocket, model, deployment):
            pass
    except (WebSocketDisconnect, ConnectionClosed):
        return
    except TimeoutError:
        with suppress(WebSocketDisconnect, RuntimeError):
            await websocket.close(code=1001, reason="Idle timeout")


async def _serve_next_turn(websocket: WebSocket, model: str, deployment: GnaniDeployment) -> bool:
    frame: Final = await asyncio.wait_for(_receive(websocket), timeout=deployment.timeout)
    if frame is None:
        return False
    request: Final = synthesis_request(frame, model, deployment.model)
    if isinstance(request, ProtocolError):
        await websocket.send_text(request.frame())
        return True
    result: Final = await _one_turn(websocket, model, request, deployment)
    if result is None:
        return False
    for terminal in result.frames:
        await websocket.send_text(terminal)
    if result.close:
        await websocket.close(code=1011)
        return False
    return True
