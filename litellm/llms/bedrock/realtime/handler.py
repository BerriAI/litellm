"""
This file contains the handler for AWS Bedrock Nova Sonic realtime API.

This uses aws_sdk_bedrock_runtime for bidirectional streaming with Nova Sonic.
"""

import asyncio
import contextlib
import functools
import importlib.metadata
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, NoReturn, Protocol, runtime_checkable

from pydantic import JsonValue, TypeAdapter

import litellm
from litellm._logging import redact_string, verbose_proxy_logger
from litellm.constants import (
    BEDROCK_REALTIME_CLOSE_TIMEOUT_SECONDS,
    BEDROCK_REALTIME_COMMITTED_FAILURE_SCOPE_KEY,
    BEDROCK_REALTIME_PENDING_OPENING_MESSAGE_SCOPE_KEY,
    BEDROCK_REALTIME_SDK_DISTRIBUTION,
    BEDROCK_REALTIME_SDK_SUPPORTED_RANGE,
    BEDROCK_REALTIME_SESSION_COMMITTED_SCOPE_KEY,
    REALTIME_OVER_LIMIT_USAGE_WAIT_SECONDS,
    REALTIME_OVER_TOKEN_LIMIT_CLOSE_CODE,
    REALTIME_SESSION_ENDED_ABNORMALLY_KEY,
    REALTIME_SESSION_SUCCESS_LOGGED_KEY,
)
from litellm.litellm_core_utils.aws_partition import get_aws_dns_suffix
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.realtime_errors import close_after_guardrail_outage
from litellm.litellm_core_utils.realtime_guardrails import (
    RealtimeGuardedItem,
    RealtimeGuardrailBlock,
    RealtimeGuardrailPicks,
    RealtimeGuardrailRewrite,
    RealtimeGuardrailUnavailable,
    RealtimeGuardrailVerdict,
    RealtimeInstructions,
    RealtimeMessageText,
    RealtimeToolOutput,
    guardrail_violation_error_event,
    guardrail_voice_prompt_events,
    realtime_guarded_item,
    realtime_guardrail_verdict,
    realtime_instructions_verdict,
    realtime_session_callbacks,
    realtime_verdict_or_unavailable,
    rewritten_event,
)
from litellm.litellm_core_utils.realtime_streaming import DefaultLoggedRealTimeEventTypes
from litellm.litellm_core_utils.realtime_turn_limits import (
    RealtimeTurnLimits,
    realtime_turn_limits,
    registered_realtime_turn_limiters,
)
from litellm.llms.base_llm.realtime.transformation import RealtimeSessionUpdateRejection
from litellm.types.llms.bedrock import AwsAuthParams
from litellm.types.llms.openai import OpenAIRealtimeEvents
from litellm.types.realtime import RealtimeResponseTransformInput
from litellm.types.utils import StandardLoggingPayloadErrorInformation

from ..base_aws_llm import BaseAWSLLM, run_aws_signing
from ..common_utils import BedrockError
from ..web_identity_session_policy import BEDROCK_REALTIME_SESSION_POLICY, WebIdentitySessionPolicy
from .transformation import BedrockRealtimeConfig, requested_modalities

if TYPE_CHECKING:
    from litellm.types.guardrails import GuardrailEventHooks

_CLIENT_MESSAGE_ADAPTER: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_REQUEST_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)
_SPEND_LOG_METADATA_KEYS: Final = ("litellm_metadata", "metadata")

_EMPTY_JSON_OBJECT: Final[Mapping[str, JsonValue]] = MappingProxyType({})

_BEDROCK_STREAM_ERROR_STATUS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "AccessDeniedException": 403,
        "ConflictException": 400,
        "InternalServerException": 500,
        "ModelErrorException": 424,
        "ModelNotReadyException": 429,
        "ModelStreamErrorException": 424,
        "ModelTimeoutException": 408,
        "ResourceNotFoundException": 404,
        "ServiceQuotaExceededException": 400,
        "ServiceUnavailableException": 503,
        "ThrottlingException": 429,
        "ValidationException": 400,
    }
)


def _stream_ended_before_session_closed() -> BedrockError:
    return BedrockError(status_code=503, message="Bedrock realtime stream ended before the session closed")


def _as_bedrock_error(error: BaseException) -> BaseException:
    status_code: Final = _BEDROCK_STREAM_ERROR_STATUS.get(type(error).__name__)
    if status_code is None:
        return error
    return BedrockError(status_code=status_code, message=f"{type(error).__name__}: {error}")


def _json_dict(value: JsonValue) -> dict[str, JsonValue]:
    return value if isinstance(value, dict) else {}


def _json_str(value: JsonValue) -> str | None:
    return value if isinstance(value, str) else None


def _should_log_event(openai_message: Mapping[str, object]) -> bool:
    logged_types: Final = (
        litellm.logged_real_time_event_types
        if litellm.logged_real_time_event_types is not None
        else DefaultLoggedRealTimeEventTypes
    )
    if logged_types == "*":
        return True
    return openai_message.get("type") in logged_types


class RealtimeClientWebSocket(Protocol):
    """The client-facing websocket surface the realtime bridge talks to."""

    scope: MutableMapping[str, object]  # mutable-ok: the ASGI scope is the per-connection state store

    async def receive_text(self) -> str: ...

    async def send_text(self, data: str) -> None: ...

    async def close(self, code: int = 1000, reason: str | None = None) -> None: ...


class BedrockInputStream(Protocol):
    async def send(self, event: object) -> None: ...

    async def close(self) -> None: ...


class BedrockPayloadPart(Protocol):
    @property
    def bytes_(self) -> bytes | None: ...


class BedrockOutputChunk(Protocol):
    @property
    def value(self) -> BedrockPayloadPart | None: ...


class BedrockOutputStream(Protocol):
    async def receive(self) -> BedrockOutputChunk | None: ...


class BedrockBidirectionalStream(Protocol):
    @property
    def input_stream(self) -> BedrockInputStream: ...

    async def await_output(self) -> tuple[object, BedrockOutputStream]: ...


@runtime_checkable
class ClosableBedrockRuntimeClient(Protocol):
    async def close(self) -> None: ...


def _installed_sdk_version() -> str | None:
    try:
        return importlib.metadata.version(BEDROCK_REALTIME_SDK_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sdk_import_error(installed_version: str | None, cause: ImportError) -> ImportError:
    install_hint: Final = "pip install 'litellm[bedrock-realtime]'"
    requirement: Final = f"{BEDROCK_REALTIME_SDK_DISTRIBUTION}[awscrt]{BEDROCK_REALTIME_SDK_SUPPORTED_RANGE}"
    verbose_proxy_logger.error("Bedrock Realtime: SDK import failed (installed=%s): %s", installed_version, cause)
    if installed_version is None:
        return ImportError(f"Missing aws_sdk_bedrock_runtime: {install_hint} ({requirement})")
    return ImportError(
        f"{BEDROCK_REALTIME_SDK_DISTRIBUTION} {installed_version} is installed but Bedrock realtime needs "
        f"[awscrt]{BEDROCK_REALTIME_SDK_SUPPORTED_RANGE}: {install_hint}"
    )


async def _close_bedrock_client(bedrock_client: object) -> None:
    if not isinstance(bedrock_client, ClosableBedrockRuntimeClient):
        return
    with contextlib.suppress(Exception):
        await bedrock_client.close()
        verbose_proxy_logger.debug("Bedrock Realtime: closed SDK client")


@dataclass(frozen=True, slots=True)
class _BridgeOutcome:
    logged_events: tuple[OpenAIRealtimeEvents, ...]
    provider_failure: BaseException | None
    client_disconnected: bool


@dataclass(frozen=True, slots=True)
class SessionEndSignals:
    input_closing: asyncio.Event = field(default_factory=asyncio.Event)
    output_failed: asyncio.Event = field(default_factory=asyncio.Event)
    ended_over_limit: asyncio.Event = field(default_factory=asyncio.Event)


async def _client_messages(client_ws: RealtimeClientWebSocket, initial_message: str | None) -> AsyncIterator[str]:
    if initial_message is not None:
        yield initial_message
    while True:
        try:
            yield await client_ws.receive_text()
        except Exception as e:  # noqa: BLE001  # any receive failure means the client is gone
            verbose_proxy_logger.debug("Client to Bedrock forwarding ended: %s", e, exc_info=True)
            return


def _is_session_committed(scope: Mapping[str, object]) -> bool:
    return scope.get(BEDROCK_REALTIME_SESSION_COMMITTED_SCOPE_KEY) is True


def raise_if_session_committed(scope: Mapping[str, object] | None) -> None:
    """A fallback attempt on a websocket whose Bedrock stream already took input would silently start over."""
    if scope is None or not _is_session_committed(scope):
        return
    committed_failure: Final = scope.get(BEDROCK_REALTIME_COMMITTED_FAILURE_SCOPE_KEY)
    raise BedrockError(
        status_code=400,
        message=(
            (f"{committed_failure}. " if committed_failure else "")
            + "Bedrock realtime session already committed to a provider stream; it cannot be replayed"
        ),
    )


def _pending_opening_message(scope: Mapping[str, object]) -> str | None:
    """A fallback attempt on the same websocket replays the opening message Bedrock never accepted a stream for."""
    raise_if_session_committed(scope)
    pending: Final = scope.get(BEDROCK_REALTIME_PENDING_OPENING_MESSAGE_SCOPE_KEY)
    return pending if isinstance(pending, str) else None


def _spend_log_metadata(litellm_params: Mapping[str, object]) -> tuple[str, Mapping[str, object]] | None:
    return next(
        (
            (key, metadata)
            for key in _SPEND_LOG_METADATA_KEYS
            if (metadata := _REQUEST_MAPPING_ADAPTER.validate_python(litellm_params.get(key)))
        ),
        None,
    )


def _record_failure_on_spend_log(logging_obj: LiteLLMLogging, error: BaseException) -> None:
    """The spend row of a session the provider ended reads failure while it still bills the forwarded events."""
    litellm_params: Final = _REQUEST_MAPPING_ADAPTER.validate_python(
        logging_obj.model_call_details.get("litellm_params")
    )
    if litellm_params is None:
        return
    spend_log_metadata: Final = _spend_log_metadata(litellm_params)
    if spend_log_metadata is None:
        return
    status_code: Final[object] = getattr(error, "status_code", None)
    error_information: Final[StandardLoggingPayloadErrorInformation] = {
        "error_code": "" if status_code is None else str(status_code),
        "error_class": type(error).__name__,
        "error_message": redact_string(str(error)),
        "llm_provider": "bedrock",
    }
    metadata_key, metadata = spend_log_metadata
    logging_obj.model_call_details["litellm_params"] = {  # rebind-ok: the spend row reads the logging object
        **litellm_params,
        metadata_key: {**metadata, "status": "failure", "error_information": error_information},
    }


def _raise_provider_failure(scope: MutableMapping[str, object], failure: BaseException) -> NoReturn:
    error: Final = _as_bedrock_error(failure)
    verbose_proxy_logger.error("Bedrock Realtime: provider stream failed: %s", redact_string(str(error)))
    if _is_session_committed(scope):
        scope[BEDROCK_REALTIME_COMMITTED_FAILURE_SCOPE_KEY] = redact_string(str(error))
    if error is failure:
        raise failure
    raise error from failure


async def _refused_turn(turn_limits: RealtimeTurnLimits | None, client_ws: RealtimeClientWebSocket) -> bool:
    refusal: Final = None if turn_limits is None else await turn_limits.refuse_turn()
    if refusal is None:
        return False
    await client_ws.send_text(refusal.event)
    return True


async def _refused_response_create(
    turn_limits: RealtimeTurnLimits | None, client_event: Mapping[str, JsonValue], client_ws: RealtimeClientWebSocket
) -> bool:
    return client_event.get("type") == "response.create" and await _refused_turn(turn_limits, client_ws)


async def _ended_turn_over_limit(
    turn_limits: RealtimeTurnLimits | None,
    provider_event: Mapping[str, object],
    client_ws: RealtimeClientWebSocket,
    ended_over_limit: asyncio.Event,
) -> bool:
    if turn_limits is None or provider_event.get("type") != "response.created":
        return False
    refusal: Final = await turn_limits.refusal()
    if refusal is None or not refusal.stops_started_turn:
        return False
    ended_over_limit.set()
    if not turn_limits.turn_refused:
        with contextlib.suppress(Exception):
            await client_ws.send_text(refusal.event)
    with contextlib.suppress(Exception):
        await client_ws.close(code=REALTIME_OVER_TOKEN_LIMIT_CLOSE_CODE, reason="session ended at its token rate limit")
    return True


async def _next_event_before(
    events: AsyncIterator[OpenAIRealtimeEvents], deadline: float
) -> OpenAIRealtimeEvents | None:
    try:
        return await asyncio.wait_for(anext(events), max(0.0, deadline - time.monotonic()))
    except (TimeoutError, StopAsyncIteration):
        return None


async def _refused_turn_usage(
    events: AsyncIterator[OpenAIRealtimeEvents], turn_limits: RealtimeTurnLimits | None
) -> AsyncIterator[OpenAIRealtimeEvents]:
    deadline: Final = time.monotonic() + REALTIME_OVER_LIMIT_USAGE_WAIT_SECONDS
    while (event := await _next_event_before(events, deadline)) is not None:
        if turn_limits is not None:
            await turn_limits.charge(event)
        if _should_log_event(event):
            yield event
        if event.get("type") == "response.done":
            return


def _openai_events(
    chunk: BedrockOutputChunk,
    transformation_config: BedrockRealtimeConfig,
    model: str,
    logging_obj: LiteLLMLogging,
    session_state: RealtimeResponseTransformInput,
) -> Sequence[OpenAIRealtimeEvents]:
    payload_bytes: Final = chunk.value.bytes_ if chunk.value else None
    if not payload_bytes:
        return ()
    bedrock_response: Final = payload_bytes.decode("utf-8")
    verbose_proxy_logger.debug("Bedrock Realtime: Received from Bedrock: %s", bedrock_response[:200])
    transform_input: Final[RealtimeResponseTransformInput] = {
        "current_output_item_id": session_state.get("current_output_item_id"),
        "current_response_id": session_state.get("current_response_id"),
        "current_conversation_id": session_state.get("current_conversation_id"),
        "current_delta_chunks": session_state.get("current_delta_chunks"),
        "current_item_chunks": session_state.get("current_item_chunks"),
        "current_delta_type": session_state.get("current_delta_type"),
        "session_configuration_request": session_state.get("session_configuration_request"),
    }
    transformed_response: Final = transformation_config.transform_realtime_response(
        message=bedrock_response,
        model=model,
        logging_obj=logging_obj,
        realtime_response_transform_input=transform_input,
    )
    session_state.update(
        {
            "current_output_item_id": transformed_response.get("current_output_item_id"),
            "current_response_id": transformed_response.get("current_response_id"),
            "current_conversation_id": transformed_response.get("current_conversation_id"),
            "current_delta_chunks": transformed_response.get("current_delta_chunks"),
            "current_item_chunks": transformed_response.get("current_item_chunks"),
            "current_delta_type": transformed_response.get("current_delta_type"),
            "session_configuration_request": transformed_response.get("session_configuration_request"),
        }
    )
    response_value: Final = transformed_response["response"]
    return response_value if isinstance(response_value, list) else (response_value,)


async def _bedrock_events(
    receiver: BedrockOutputStream,
    transformation_config: BedrockRealtimeConfig,
    model: str,
    logging_obj: LiteLLMLogging,
    session_state: RealtimeResponseTransformInput,
) -> AsyncIterator[OpenAIRealtimeEvents]:
    while (chunk := await receiver.receive()) is not None:
        for event in _openai_events(chunk, transformation_config, model, logging_obj, session_state):
            yield event


def _parse_client_message(message: str) -> Mapping[str, JsonValue] | None:
    try:
        return _json_dict(_CLIENT_MESSAGE_ADAPTER.validate_json(message))
    except ValueError:
        return None


async def _send_opening_message(
    client_ws: RealtimeClientWebSocket,
    bedrock_stream: BedrockBidirectionalStream,
    message: str,
    bedrock_messages: Sequence[str],
    send_to_bedrock: Callable[[str], Awaitable[None]],
) -> None:
    """Keep the opening message for a fallback to replay until Bedrock accepts the stream it opened."""
    client_ws.scope[BEDROCK_REALTIME_PENDING_OPENING_MESSAGE_SCOPE_KEY] = message  # rebind-ok: scope outlives attempts
    for bedrock_message in bedrock_messages:
        await send_to_bedrock(bedrock_message)
    await bedrock_stream.await_output()
    client_ws.scope.pop(BEDROCK_REALTIME_PENDING_OPENING_MESSAGE_SCOPE_KEY, None)
    client_ws.scope[BEDROCK_REALTIME_SESSION_COMMITTED_SCOPE_KEY] = True  # rebind-ok: scope outlives the attempt


async def _forward_client_message(
    client_ws: RealtimeClientWebSocket,
    bedrock_stream: BedrockBidirectionalStream,
    transformation_config: BedrockRealtimeConfig,
    model: str,
    session_state: RealtimeResponseTransformInput,
    send_to_bedrock: Callable[[str], Awaitable[None]],
    client_message: str,
) -> None:
    transformed_messages: Final = transformation_config.transform_realtime_request(
        message=client_message,
        model=model,
        session_configuration_request=session_state.get("session_configuration_request"),
    )
    if transformed_messages and not _is_session_committed(client_ws.scope):
        await _send_opening_message(client_ws, bedrock_stream, client_message, transformed_messages, send_to_bedrock)
        return
    for bedrock_message in transformed_messages:
        await send_to_bedrock(bedrock_message)


async def _ack_session_update(
    client_ws: RealtimeClientWebSocket,
    transformation_config: BedrockRealtimeConfig,
    model: str,
    logging_obj: LiteLLMLogging | None,
    parsed_client_message: Mapping[str, JsonValue],
) -> bool:
    """Ack the client's session.update; False means the client is gone."""
    if logging_obj is None:
        return True
    modalities: Final = requested_modalities(_json_dict(parsed_client_message.get("session")))
    try:
        await client_ws.send_text(
            json.dumps(transformation_config.session_updated_event(model, logging_obj, modalities))
        )
    except Exception as e:  # noqa: BLE001  # any send failure means the client is gone
        verbose_proxy_logger.debug("Client to Bedrock forwarding ended: %s", e, exc_info=True)
        return False
    return True


async def _reject_session_update(
    client_ws: RealtimeClientWebSocket,
    parsed_client_message: Mapping[str, JsonValue],
    rejection: RealtimeSessionUpdateRejection,
) -> bool:
    """Send an error event for a session.update Bedrock cannot apply; False means the client is gone."""
    try:
        await client_ws.send_text(json.dumps(rejection.error_event(parsed_client_message.get("event_id"))))
    except Exception as e:  # noqa: BLE001  # any send failure means the client is gone
        verbose_proxy_logger.debug("Client to Bedrock forwarding ended: %s", e, exc_info=True)
        return False
    return True


async def _send_guardrail_violation(client_ws: RealtimeClientWebSocket, block: RealtimeGuardrailBlock) -> bool:
    try:
        await client_ws.send_text(guardrail_violation_error_event(block.message))
    except Exception as e:  # noqa: BLE001  # any send failure means the client is gone
        verbose_proxy_logger.debug("Bedrock Realtime: guardrail error not delivered: %s", e, exc_info=True)
        return False
    return True


async def _end_guarded_session(client_ws: RealtimeClientWebSocket) -> None:
    verbose_proxy_logger.warning("Bedrock Realtime: ending session after a guardrail violation")
    with contextlib.suppress(Exception):
        await client_ws.close()


def _registered_callbacks() -> Iterable[object]:
    return litellm.callbacks


class _ClientEventRoute(Enum):
    DROP = auto()
    END_SESSION = auto()


def _locked_settings_rejection(
    transformation_config: BedrockRealtimeConfig, client_event: Mapping[str, JsonValue]
) -> RealtimeSessionUpdateRejection | None:
    if client_event.get("type") != "session.update":
        return None
    return transformation_config.locked_settings_rejection(client_event)


async def _rejection_route(
    client_ws: RealtimeClientWebSocket,
    parsed_client_message: Mapping[str, JsonValue],
    rejection: RealtimeSessionUpdateRejection,
) -> _ClientEventRoute:
    if await _reject_session_update(client_ws, parsed_client_message, rejection):
        return _ClientEventRoute.DROP
    return _ClientEventRoute.END_SESSION


async def _refused_session_update(
    client_ws: RealtimeClientWebSocket,
    transformation_config: BedrockRealtimeConfig,
    parsed_client_message: Mapping[str, JsonValue],
) -> _ClientEventRoute | None:
    """DROP for a session.update Bedrock Nova Sonic cannot take, END_SESSION once the client is gone, else None."""
    rejection: Final = transformation_config.session_update_rejection(parsed_client_message)
    if rejection is None:
        return None
    return await _rejection_route(client_ws, parsed_client_message, rejection)


@dataclass(frozen=True, slots=True)
class _ForwardClientEvent:
    message: str
    event: Mapping[str, JsonValue]


async def _apply_session_update(
    client_ws: RealtimeClientWebSocket,
    transformation_config: BedrockRealtimeConfig,
    model: str,
    logging_obj: LiteLLMLogging | None,
    screened: _ForwardClientEvent,
    forward_to_bedrock: Callable[[str], Awaitable[None]],
) -> bool:
    """Apply a screened session.update, or refuse one the started prompt cannot take; False means the client is gone."""
    rejection: Final = transformation_config.locked_settings_rejection(screened.event)
    if rejection is not None:
        return await _reject_session_update(client_ws, screened.event, rejection)
    await forward_to_bedrock(screened.message)
    return await _ack_session_update(client_ws, transformation_config, model, logging_obj, screened.event)


class BedrockRealtimeGuardrails:
    """One Bedrock realtime session's guardrail checks, shared by both bridge directions.

    Nova Sonic has no way to cancel a response or remove a turn, so a blocked user transcript ends
    the session before that turn's answer reaches the client.
    """

    def __init__(
        self,
        request_data: Mapping[str, object] = _EMPTY_JSON_OBJECT,
        user_api_key_dict: object | None = None,
        callbacks: Callable[[], Iterable[object]] = _registered_callbacks,
    ) -> None:
        self._request_data: Final = request_data
        self._user_api_key_dict: Final = user_api_key_dict
        self._callbacks: Final = callbacks
        self._guardrail_picks: Final = RealtimeGuardrailPicks()
        self._violation_count = 0
        self._drop_next_response_create = False
        self._failed = False

    @property
    def failed(self) -> bool:
        return self._failed

    async def _end_after_outage(self, client_ws: RealtimeClientWebSocket) -> None:
        self._failed = True
        await close_after_guardrail_outage(client_ws)

    async def _texts_verdict(
        self, texts: tuple[str, ...], role: str, hook: "GuardrailEventHooks"
    ) -> RealtimeGuardrailVerdict:
        return await realtime_guardrail_verdict(
            texts, role, (hook,), self._request_data, self._user_api_key_dict, self._session_callbacks((hook,), role)
        )

    def _session_callbacks(self, event_hooks: Sequence["GuardrailEventHooks"], role: str) -> tuple[object, ...]:
        return realtime_session_callbacks(
            self._callbacks(), self._request_data, event_hooks, role, self._guardrail_picks
        )

    async def _client_item_verdict(self, guarded_item: RealtimeGuardedItem) -> RealtimeGuardrailVerdict:
        from litellm.types.guardrails import GuardrailEventHooks

        pre_call: Final = (GuardrailEventHooks.pre_call,)
        match guarded_item:
            case RealtimeInstructions(texts=texts):
                return await realtime_instructions_verdict(
                    texts,
                    pre_call,
                    self._request_data,
                    self._user_api_key_dict,
                    self._session_callbacks(pre_call, "system"),
                )
            case RealtimeToolOutput(texts=texts):
                return await self._texts_verdict(texts, "tool", GuardrailEventHooks.pre_call)
            case RealtimeMessageText(texts=texts):
                return await self._texts_verdict(texts, "user", GuardrailEventHooks.pre_call)

    def _ends_session(self, block: RealtimeGuardrailBlock) -> bool:
        self._violation_count += 1
        return block.ends_session(self._violation_count)

    async def screen_client_event(
        self,
        message: str,
        client_event: Mapping[str, JsonValue],
        client_ws: RealtimeClientWebSocket,
        forward_to_bedrock: Callable[[str], Awaitable[None]],
        transformation_config: BedrockRealtimeConfig,
        turn_limits: RealtimeTurnLimits | None = None,
    ) -> _ForwardClientEvent | _ClientEventRoute:
        event_type: Final = client_event.get("type")
        if event_type == "response.create" and self._drop_next_response_create:
            self._drop_next_response_create = False
            return _ClientEventRoute.DROP
        if event_type == "conversation.item.create":
            self._drop_next_response_create = False
        guarded_item: Final = realtime_guarded_item(
            client_event,
            transformation_config.forwards_response_instructions(),
            forwards_prompt_variables=transformation_config.forwards_prompt_variables(),
        )
        if guarded_item is None:
            return _ForwardClientEvent(message, client_event)
        held: Final = json.dumps(client_event)
        client_ws.scope[BEDROCK_REALTIME_PENDING_OPENING_MESSAGE_SCOPE_KEY] = held  # rebind-ok: replayed on fallback
        match await realtime_verdict_or_unavailable(self._client_item_verdict(guarded_item)):
            case None:
                return _ForwardClientEvent(message, client_event)
            case RealtimeGuardrailRewrite(texts=texts):
                rewritten: Final = _json_dict(
                    _CLIENT_MESSAGE_ADAPTER.validate_python(
                        rewritten_event(
                            client_event, texts, prompt_variables=transformation_config.forwards_prompt_variables()
                        )
                    )
                )
                return _ForwardClientEvent(json.dumps(rewritten), rewritten)
            case RealtimeGuardrailBlock() | RealtimeGuardrailUnavailable() if (
                locked := _locked_settings_rejection(transformation_config, client_event)
            ) is not None:
                return await _rejection_route(client_ws, client_event, locked)
            case RealtimeGuardrailBlock() as block:
                return await self._route_blocked_item(block, guarded_item, client_ws, forward_to_bedrock, turn_limits)
            case RealtimeGuardrailUnavailable():
                await self._end_after_outage(client_ws)
                return _ClientEventRoute.END_SESSION

    async def _route_blocked_item(
        self,
        block: RealtimeGuardrailBlock,
        guarded_item: RealtimeGuardedItem,
        client_ws: RealtimeClientWebSocket,
        forward_to_bedrock: Callable[[str], Awaitable[None]],
        turn_limits: RealtimeTurnLimits | None,
    ) -> _ClientEventRoute:
        if isinstance(guarded_item, RealtimeToolOutput):
            await forward_to_bedrock(guarded_item.sanitized_event)
        if not await _send_guardrail_violation(client_ws, block):
            return _ClientEventRoute.END_SESSION
        if self._ends_session(block):
            await _end_guarded_session(client_ws)
            return _ClientEventRoute.END_SESSION
        if not isinstance(guarded_item, RealtimeMessageText):
            return _ClientEventRoute.DROP
        self._drop_next_response_create = True
        if await _refused_turn(turn_limits, client_ws):
            return _ClientEventRoute.DROP
        for voice_prompt_event in guardrail_voice_prompt_events(f'"{block.message}"'):
            await forward_to_bedrock(voice_prompt_event)
        return _ClientEventRoute.DROP

    async def continues_after(
        self, provider_event: Mapping[str, object], client_ws: RealtimeClientWebSocket, client_audio_streamed: bool
    ) -> bool:
        from litellm.types.guardrails import GuardrailEventHooks

        transcript: Final = provider_event.get("transcript")
        if (
            not client_audio_streamed
            or provider_event.get("type") != "conversation.item.input_audio_transcription.completed"
            or not isinstance(transcript, str)
            or not transcript
        ):
            return True
        match await realtime_verdict_or_unavailable(
            self._texts_verdict((transcript,), "user", GuardrailEventHooks.realtime_input_transcription)
        ):
            case RealtimeGuardrailBlock() as block:
                if await _send_guardrail_violation(client_ws, block):
                    await _end_guarded_session(client_ws)
                return False
            case RealtimeGuardrailUnavailable():
                await self._end_after_outage(client_ws)
                return False
            case None | RealtimeGuardrailRewrite():
                return True


async def _close_bedrock_input(
    bedrock_stream: BedrockBidirectionalStream,
    close_messages: Sequence[str],
    send_to_bedrock: Callable[[str], Awaitable[None]],
    timeout: float,
) -> None:
    async def flush_and_close() -> None:
        for close_message in close_messages:
            with contextlib.suppress(Exception):
                await send_to_bedrock(close_message)
        with contextlib.suppress(Exception):
            await bedrock_stream.input_stream.close()

    try:
        await asyncio.wait_for(flush_and_close(), timeout)
    except (asyncio.TimeoutError, TimeoutError):
        verbose_proxy_logger.debug("Bedrock Realtime: timed out closing Bedrock input stream after %.1fs", timeout)


class BedrockRealtime(BaseAWSLLM):
    """Handler for Bedrock Nova Sonic realtime speech-to-speech API."""

    _web_identity_session_policy: ClassVar[WebIdentitySessionPolicy] = BEDROCK_REALTIME_SESSION_POLICY

    def __init__(
        self,
        sdk_version_lookup: Callable[[], str | None] = _installed_sdk_version,
        close_timeout: float = BEDROCK_REALTIME_CLOSE_TIMEOUT_SECONDS,
    ):
        super().__init__()
        self._sdk_version_lookup: Final = sdk_version_lookup
        self._close_timeout: Final = close_timeout
        self._failed_input_closes: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: strong refs to running closes

    def _close_failed_input_in_background(
        self,
        bedrock_stream: BedrockBidirectionalStream,
        send_to_bedrock: Callable[[str], Awaitable[None]],
    ) -> None:
        close_task: Final = asyncio.create_task(
            _close_bedrock_input(bedrock_stream, (), send_to_bedrock, self._close_timeout)
        )
        self._failed_input_closes.add(close_task)
        close_task.add_done_callback(self._failed_input_closes.discard)

    async def async_realtime(
        self,
        model: str,
        websocket: RealtimeClientWebSocket,
        logging_obj: LiteLLMLogging,
        api_base: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        aws_region_name: str | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        aws_role_name: str | None = None,
        aws_session_name: str | None = None,
        aws_profile_name: str | None = None,
        aws_web_identity_token: str | None = None,
        aws_sts_endpoint: str | None = None,
        aws_bedrock_runtime_endpoint: str | None = None,
        aws_external_id: str | None = None,
        aws_session_tags: object = None,
        drop_params: bool = False,
        user_api_key_dict: object | None = None,
        litellm_metadata: Mapping[str, object] | None = None,
        **kwargs: object,
    ):
        """
        Establish bidirectional streaming connection with Bedrock Nova Sonic.

        Args:
            model: Model ID (e.g., 'amazon.nova-sonic-v1:0')
            websocket: Client WebSocket connection
            logging_obj: LiteLLM logging object
            aws_region_name: AWS region
            Various AWS authentication parameters
        """
        try:
            from aws_sdk_bedrock_runtime.client import AsyncBedrockRuntimeClient
            from aws_sdk_bedrock_runtime.config import AsyncBedrockRuntimeConfig
            from aws_sdk_bedrock_runtime.models import InvokeModelWithBidirectionalStreamOperationInput
            from smithy_aws_core.identity import AWSCredentialsIdentity, StaticCredentialsResolver
            from smithy_http.aio.crt import AWSCRTHTTPClient
        except ImportError as e:
            raise _sdk_import_error(self._sdk_version_lookup(), e) from e

        pending_opening_message: Final = _pending_opening_message(websocket.scope)

        # Get AWS region
        if aws_region_name is None:
            aws_region_name = await run_aws_signing(self.get_aws_region_name, {}, model)

        endpoint_uri: Final = (
            api_base
            or aws_bedrock_runtime_endpoint
            or f"https://bedrock-runtime.{aws_region_name}.{get_aws_dns_suffix(aws_region_name)}"
        )

        verbose_proxy_logger.debug("Bedrock Realtime: Connecting to %s with model %s", endpoint_uri, model)

        auth_params: Final = AwsAuthParams(
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            aws_session_name=aws_session_name,
            aws_profile_name=aws_profile_name,
            aws_role_name=aws_role_name,
            aws_web_identity_token=aws_web_identity_token,
            aws_sts_endpoint=aws_sts_endpoint,
            aws_external_id=aws_external_id,
            aws_session_tags=aws_session_tags,
        )
        credentials: Final = await run_aws_signing(
            self.resolve_credentials, auth_params, aws_region_name, {"litellm_metadata": litellm_metadata}
        )
        if credentials is None:  # pyright: ignore[reportUnnecessaryComparison]  # boto3.Session() env fallback yields None
            raise BedrockError(
                status_code=401,
                message=(
                    "No AWS credentials found for Bedrock realtime. Set aws_* params in litellm_params "
                    "or configure credentials in the environment"
                ),
            )
        frozen_credentials: Final = await run_aws_signing(credentials.get_frozen_credentials)

        credentials_identity: Final = AWSCredentialsIdentity(
            access_key_id=frozen_credentials.access_key,
            secret_access_key=frozen_credentials.secret_key,
            session_token=frozen_credentials.token,
        )
        config: Final = await AsyncBedrockRuntimeConfig.resolve(
            endpoint_uri=endpoint_uri,
            region=aws_region_name,
            aws_credentials_identity_resolver=StaticCredentialsResolver(identity=credentials_identity),
            transport=AWSCRTHTTPClient(),
        )
        bedrock_client: Final = AsyncBedrockRuntimeClient(config=config)

        async def open_bidirectional_stream() -> BedrockBidirectionalStream:
            return await bedrock_client.invoke_model_with_bidirectional_stream(
                InvokeModelWithBidirectionalStreamOperationInput(model_id=model)
            )

        try:
            await self._run_session(
                websocket,
                open_bidirectional_stream,
                model,
                logging_obj,
                pending_opening_message,
                drop_params,
                BedrockRealtimeGuardrails(
                    request_data={"litellm_metadata": litellm_metadata or {}}, user_api_key_dict=user_api_key_dict
                ),
                realtime_turn_limits(
                    registered_realtime_turn_limiters, user_api_key_dict, logging_obj.model_call_details, model
                ),
            )
        finally:
            await _close_bedrock_client(bedrock_client)

    async def _run_session(
        self,
        websocket: RealtimeClientWebSocket,
        open_bidirectional_stream: Callable[[], Awaitable[BedrockBidirectionalStream]],
        model: str,
        logging_obj: LiteLLMLogging,
        pending_opening_message: str | None,
        drop_params: bool = False,
        guardrails: BedrockRealtimeGuardrails | None = None,
        turn_limits: RealtimeTurnLimits | None = None,
    ) -> None:
        transformation_config: Final = BedrockRealtimeConfig(drop_params=drop_params)

        bedrock_stream: Final = await open_bidirectional_stream()

        verbose_proxy_logger.debug("Bedrock Realtime: Bidirectional stream established")

        if pending_opening_message is None:
            await websocket.send_text(json.dumps(transformation_config.session_created_event(model, logging_obj)))
            verbose_proxy_logger.debug("Bedrock Realtime: sent session.created to client on connect")

        # Track state for transformation
        session_state: Final[RealtimeResponseTransformInput] = {
            "current_output_item_id": None,
            "current_response_id": None,
            "current_conversation_id": None,
            "current_delta_chunks": None,
            "current_item_chunks": None,
            "current_delta_type": None,
            "session_configuration_request": None,
        }

        session_guardrails: Final = guardrails if guardrails is not None else BedrockRealtimeGuardrails()
        outcome: Final = await self._bridge(
            websocket,
            bedrock_stream,
            transformation_config,
            model,
            session_state,
            logging_obj,
            initial_message=pending_opening_message,
            guardrails=session_guardrails,
            turn_limits=turn_limits,
        )
        if session_guardrails.failed:
            logging_obj.model_call_details[REALTIME_SESSION_ENDED_ABNORMALLY_KEY] = True

        leftover_usage_events: Final = tuple(transformation_config.leftover_usage_done_events())
        if turn_limits is not None:
            for leftover_event in leftover_usage_events:
                await turn_limits.charge(leftover_event)
        logged_events: Final = (
            *outcome.logged_events,
            *(leftover_event for leftover_event in leftover_usage_events if _should_log_event(leftover_event)),
        )
        if outcome.provider_failure is not None and outcome.client_disconnected:
            verbose_proxy_logger.debug(
                "Bedrock Realtime: stream failed after the client disconnected: %s", outcome.provider_failure
            )
        provider_failure: Final = None if outcome.client_disconnected else outcome.provider_failure
        if logged_events:
            if provider_failure is not None:
                _record_failure_on_spend_log(logging_obj, _as_bedrock_error(provider_failure))
            usage_logging_obj: Final = logging_obj if provider_failure is None else logging_obj.attempt_scoped_copy()
            GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
                usage_logging_obj.dispatch_success_handlers(
                    list(logged_events),
                    prefer_async_handlers=True,
                )
            )
            logging_obj.model_call_details[REALTIME_SESSION_SUCCESS_LOGGED_KEY] = True

        if provider_failure is None:
            return
        _raise_provider_failure(websocket.scope, provider_failure)

    async def _bridge(
        self,
        websocket: RealtimeClientWebSocket,
        bedrock_stream: BedrockBidirectionalStream,
        transformation_config: BedrockRealtimeConfig,
        model: str,
        session_state: RealtimeResponseTransformInput,
        logging_obj: LiteLLMLogging,
        initial_message: str | None,
        guardrails: BedrockRealtimeGuardrails | None = None,
        turn_limits: RealtimeTurnLimits | None = None,
    ) -> _BridgeOutcome:
        """Run both forwarding directions until the client leaves or either side fails."""
        logged: Final[list[OpenAIRealtimeEvents]] = []  # mutable-ok: events forwarded before a failure are still spend
        signals: Final = SessionEndSignals()
        session_guardrails: Final = guardrails if guardrails is not None else BedrockRealtimeGuardrails()

        async def collect_logged_events() -> None:
            try:
                async for event in self._forward_bedrock_to_client(
                    bedrock_stream,
                    websocket,
                    transformation_config,
                    model,
                    logging_obj,
                    session_state,
                    signals=signals,
                    guardrails=session_guardrails,
                    turn_limits=turn_limits,
                ):
                    logged.append(event)
            except Exception:
                signals.output_failed.set()
                raise

        client_task: Final = asyncio.create_task(
            self._forward_client_to_bedrock(
                websocket,
                bedrock_stream,
                transformation_config,
                model,
                session_state,
                logging_obj,
                initial_message,
                signals=signals,
                guardrails=session_guardrails,
                turn_limits=turn_limits,
            )
        )
        bedrock_task: Final = asyncio.create_task(collect_logged_events())

        await asyncio.wait((client_task, bedrock_task), return_when=asyncio.FIRST_COMPLETED)
        if signals.ended_over_limit.is_set():
            await asyncio.wait((bedrock_task,))
        client_disconnected: Final = (
            client_task.done() and not client_task.cancelled() and client_task.exception() is None
        )
        client_task.cancel()
        bedrock_task.cancel()
        client_outcome, bedrock_outcome = await asyncio.gather(client_task, bedrock_task, return_exceptions=True)

        return _BridgeOutcome(
            logged_events=tuple(logged),
            provider_failure=(
                client_outcome
                if isinstance(client_outcome, Exception)
                else bedrock_outcome
                if isinstance(bedrock_outcome, Exception)
                else None
            ),
            client_disconnected=client_disconnected,
        )

    async def _forward_client_to_bedrock(
        self,
        client_ws: RealtimeClientWebSocket,
        bedrock_stream: BedrockBidirectionalStream,
        transformation_config: BedrockRealtimeConfig,
        model: str,
        session_state: RealtimeResponseTransformInput,
        logging_obj: LiteLLMLogging | None = None,
        initial_message: str | None = None,
        *,
        signals: SessionEndSignals,
        guardrails: BedrockRealtimeGuardrails | None = None,
        turn_limits: RealtimeTurnLimits | None = None,
    ) -> None:
        """Forward messages from client WebSocket to Bedrock stream.

        Returns once the client is gone; provider failures (input stream or readiness) propagate to the caller.
        """
        from aws_sdk_bedrock_runtime.models import (
            BidirectionalInputPayloadPart,
            InvokeModelWithBidirectionalStreamInputChunk,
        )

        def build_input_chunk(payload: bytes) -> object:
            return InvokeModelWithBidirectionalStreamInputChunk(value=BidirectionalInputPayloadPart(bytes_=payload))

        async def send_to_bedrock(bedrock_message: str) -> None:
            event: Final = build_input_chunk(bedrock_message.encode("utf-8"))
            try:
                await bedrock_stream.input_stream.send(event)
            except Exception as e:
                raise _stream_ended_before_session_closed() from e
            verbose_proxy_logger.debug("Bedrock Realtime: Sent to Bedrock: %s", bedrock_message[:200])

        forward_to_bedrock: Final = functools.partial(
            _forward_client_message,
            client_ws,
            bedrock_stream,
            transformation_config,
            model,
            session_state,
            send_to_bedrock,
        )
        session_guardrails: Final = guardrails if guardrails is not None else BedrockRealtimeGuardrails()
        try:
            async for message in _client_messages(client_ws, initial_message):
                verbose_proxy_logger.debug("Bedrock Realtime: Received from client: %s", message[:200])
                parsed_client_message = _parse_client_message(message)
                if parsed_client_message is None:
                    verbose_proxy_logger.warning("Bedrock Realtime: dropped a client message that is not valid JSON")
                    continue
                is_session_update = _json_str(parsed_client_message.get("type")) == "session.update"
                refusal = (
                    await _refused_session_update(client_ws, transformation_config, parsed_client_message)
                    if is_session_update
                    else None
                )
                match refusal or await session_guardrails.screen_client_event(
                    message, parsed_client_message, client_ws, forward_to_bedrock, transformation_config, turn_limits
                ):
                    case _ClientEventRoute.END_SESSION:
                        break
                    case _ClientEventRoute.DROP:
                        continue
                    case _ForwardClientEvent() as screened if is_session_update:
                        if not await _apply_session_update(
                            client_ws, transformation_config, model, logging_obj, screened, forward_to_bedrock
                        ):
                            break
                    case _ForwardClientEvent(message=forwarded):
                        if not await _refused_response_create(turn_limits, parsed_client_message, client_ws):
                            await forward_to_bedrock(forwarded)
            signals.input_closing.set()
        finally:
            if signals.output_failed.is_set():
                self._close_failed_input_in_background(bedrock_stream, send_to_bedrock)
            else:
                await _close_bedrock_input(
                    bedrock_stream, transformation_config.session_close_messages(), send_to_bedrock, self._close_timeout
                )

    async def _forward_bedrock_to_client(
        self,
        bedrock_stream: BedrockBidirectionalStream,
        client_ws: RealtimeClientWebSocket,
        transformation_config: BedrockRealtimeConfig,
        model: str,
        logging_obj: LiteLLMLogging,
        session_state: RealtimeResponseTransformInput,
        *,
        signals: SessionEndSignals,
        guardrails: BedrockRealtimeGuardrails | None = None,
        turn_limits: RealtimeTurnLimits | None = None,
    ) -> AsyncIterator[OpenAIRealtimeEvents]:
        """Forward messages from Bedrock to the client, yielding the ones to record for spend logging.

        Provider failures propagate to the caller; the client websocket is only closed on a normal stream end.
        """

        async def send_to_client(message_json: str) -> bool:
            try:
                await client_ws.send_text(message_json)
            except Exception as e:  # noqa: BLE001  # any send failure means the client is gone
                verbose_proxy_logger.debug("Bedrock to client forwarding ended: %s", e, exc_info=True)
                return False
            verbose_proxy_logger.debug("Bedrock Realtime: Sent to client: %s", message_json[:200])
            return True

        session_guardrails: Final = guardrails if guardrails is not None else BedrockRealtimeGuardrails()
        output: Final = await bedrock_stream.await_output()
        events: Final = _bedrock_events(output[1], transformation_config, model, logging_obj, session_state)
        async for openai_message in events:
            if turn_limits is not None:
                await turn_limits.charge(openai_message)
            if await _ended_turn_over_limit(turn_limits, openai_message, client_ws, signals.ended_over_limit):
                async for usage_event in _refused_turn_usage(events, turn_limits):
                    yield usage_event
                return
            if not await send_to_client(json.dumps(openai_message)):
                return
            if _should_log_event(openai_message):
                yield openai_message
            if not await session_guardrails.continues_after(
                openai_message, client_ws, transformation_config.client_audio_streamed
            ):
                return
        if not signals.input_closing.is_set():
            raise _stream_ended_before_session_closed()
        verbose_proxy_logger.debug("Bedrock Realtime: Bedrock stream ended")
        with contextlib.suppress(Exception):
            await client_ws.close()
