from __future__ import annotations

import asyncio
import inspect
import os
import re
from collections.abc import Callable, Mapping
from datetime import datetime
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from weakref import WeakValueDictionary

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.lens.collection import message_capture, saved_collection, without_quoted_content
from litellm.integrations.lens.policy import (
    LensLoggingPolicy,
    lens_auth_for_call,
    lens_export_allowed,
    lens_policy_for_auth,
    lens_policy_for_call,
)
from litellm.integrations.lens.remote import LensConnection
from litellm.integrations.opentelemetry import (
    CAPTURE_MODE_NO_CONTENT,
    CAPTURE_MODE_SPAN_AND_EVENT,
    OpenTelemetry,
    OpenTelemetryConfig,
)
from litellm.integrations.otel.model.metadata import caller_session_id, caller_trace_controls
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, hash_token
from litellm.types.utils import LLMResponseTypes, StandardLoggingPayloadErrorInformation

if TYPE_CHECKING:
    from opentelemetry.context import Context
    from opentelemetry.trace import Span

    from litellm.integrations.opentelemetry import (
        _FailureKwargsView,  # pyright: ignore[reportPrivateUsage]  # the override names the base parameter type
    )


_IDENTITY: Final = MappingProxyType(
    {
        "litellm.api_key.hash": "user_api_key_hash",
        "litellm.team.id": "user_api_key_team_id",
        "litellm.metadata.user_api_key_user_id": "user_api_key_user_id",
        "litellm.metadata.user_api_key_org_id": "user_api_key_org_id",
    }
)


def build_lens_logger(settings: Mapping[str, object]) -> LensLogger | None:
    try:
        service = LensConnection.from_env()
    except ValueError:
        service = None
    if service is not None:
        return LensLogger(service.url, service.token, settings, sends_as_gateway=True)
    url: Final = os.getenv("LENS_URL", "").rstrip("/")
    key: Final = os.getenv("LENS_TRACING_KEY")
    if not url or not key:
        verbose_logger.warning("Set LENS_URL and LENS_TRACING_KEY to use the Lens callback")
        return None
    return LensLogger(url, key, settings)


class LensLogger(OpenTelemetry):
    """sends_as_gateway marks the logger the gateway registers itself, which posts straight to the Lens service."""

    def __init__(
        self,
        url: str,
        key: str,
        settings: Mapping[str, object] = MappingProxyType({}),
        *,
        sends_as_gateway: bool = False,
    ) -> None:
        self._span_locks: Final[WeakValueDictionary[tuple[asyncio.AbstractEventLoop, int, int], asyncio.Lock]] = (
            WeakValueDictionary()
        )
        self.sends_as_gateway: Final = sends_as_gateway
        endpoint: Final = f"{url.removesuffix('/v1/traces')}/v1/traces"
        message_logging: Final = settings.get("message_logging") is not False
        turn_off_message_logging: Final = settings.get("turn_off_message_logging") is True
        config: Final = OpenTelemetryConfig(
            exporter="otlp_http",
            endpoint=endpoint,
            headers=f"Authorization=Bearer {key}",
            ignore_context_propagation=False,
            skip_set_global=True,
            always_create_request_span=True,
            capture_message_content="false" if turn_off_message_logging or not message_logging else None,
        )
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # Legacy base has untyped optional kwargs.
            config=config,
            callback_name="lens",
            message_logging=message_logging,
            turn_off_message_logging=turn_off_message_logging,
            baggage_team_metadata_keys=settings.get("baggage_team_metadata_keys"),
            baggage_metadata_keys=settings.get("baggage_metadata_keys"),
            attributes=settings.get("attributes"),
        )

    def _init_otel_logger_on_litellm_proxy(self) -> None:
        return None

    def _resolve_capture_mode(self) -> str:
        saved: Final = saved_collection()
        capture: Final = message_capture(saved) if saved is not None else None
        if capture is None:
            return super()._resolve_capture_mode()
        return CAPTURE_MODE_SPAN_AND_EVENT if capture else CAPTURE_MODE_NO_CONTENT

    def _capture_proxy_failure_exception_text(self) -> bool:
        return not self.sends_as_gateway or self._resolve_capture_mode() != CAPTURE_MODE_NO_CONTENT

    def _record_exception_on_span(self, span: Span, kwargs: _FailureKwargsView) -> str | None:
        """With message capture off a gateway trace keeps an error's class, status code, and provider, and leaves out
        the text that can quote the request: the message, the stack trace, and the exception itself."""
        if self._capture_proxy_failure_exception_text():
            return super()._record_exception_on_span(span, kwargs)
        payload: Final = kwargs.get("standard_logging_object") or {}
        information: Final = payload.get("error_information") or {}
        named: Final = StandardLoggingPayloadErrorInformation(
            error_code=information.get("error_code"),
            error_class=information.get("error_class"),
            llm_provider=information.get("llm_provider"),
        )
        return super()._record_exception_on_span(span, {"standard_logging_object": {"error_information": named}})

    def _maybe_log_raw_request(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime | float | None,
        end_time: datetime | float | None,
        parent_span: Span | None,
    ) -> None:
        """The gateway sends one span per request: Lens files each span under its request's owner and conversation,
        and a child span sent in a later batch would arrive without either."""
        if not self.sends_as_gateway:
            super()._maybe_log_raw_request(kwargs, response_obj, start_time, end_time, parent_span)  # pyright: ignore[reportUnknownMemberType]  # Legacy base is untyped.

    def _create_guardrail_span(
        self,
        kwargs: dict[str, object] | None,  # mutable-ok: the OTel base declares a dict
        context: Context | None,
    ) -> None:
        if not self.sends_as_gateway:
            super()._create_guardrail_span(kwargs, context)  # pyright: ignore[reportUnknownMemberType]  # Legacy base is untyped.

    def set_attributes(self, span: Span, kwargs: Mapping[str, object], response_obj: object) -> None:
        """With message capture off a gateway trace also leaves out the request metadata that quotes the conversation."""
        payload: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        metadata: Final = as_str_mapping(payload.get("metadata")) or {}
        unquoted: Final = self.sends_as_gateway and self._resolve_capture_mode() == CAPTURE_MODE_NO_CONTENT
        shown: Final = (
            {**kwargs, "standard_logging_object": {**payload, "metadata": without_quoted_content(metadata)}}
            if unquoted and payload
            else kwargs
        )
        super().set_attributes(span, shown, response_obj)  # pyright: ignore[reportUnknownMemberType]  # Legacy base is untyped.
        if self.sends_as_gateway and not litellm.redact_user_api_key_info:
            for attribute, field in _IDENTITY.items():
                if isinstance(value := metadata.get(field), str) and value:
                    span.set_attribute(attribute, value)
            session: Final = caller_session_id(kwargs, caller_trace_controls(kwargs))
            if session:
                span.set_attribute("session.id", session)
        self._set_prompt_attributes(span, kwargs)

    def _set_prompt_attributes(self, span: Span, kwargs: Mapping[str, object]) -> None:
        params: Final = as_str_mapping(kwargs.get("litellm_params")) or {}
        request: Final = as_str_mapping(params.get("proxy_server_request")) or {}
        headers: Final = as_str_mapping(request.get("headers")) or {}
        header_version: Final = headers.get("x-litellm-lens-config-version")
        version_from_header: Final = (
            int(header_version)
            if isinstance(header_version, str)
            and 0 < len(header_version) <= 10
            and header_version.isascii()
            and header_version.isdecimal()
            else None
        )
        for field in ("litellm_metadata", "metadata"):
            metadata = as_str_mapping(params.get(field)) or {}
            config_id = metadata.get("lens.config.id")
            version = metadata.get("lens.config.version")
            if (
                isinstance(config_id, str)
                and 0 < len(config_id) <= 1024
                and type(version) is int
                and 0 < version < 2**32
            ):
                span.set_attribute("lens.config.id", config_id)
                span.set_attribute("lens.config.version", version)
                if self.sends_as_gateway and litellm.redact_user_api_key_info is not True:
                    auth = lens_auth_for_call(kwargs)
                    if auth is not None and auth.api_key and auth.team_id:
                        key_hash = (
                            auth.api_key
                            if re.fullmatch(r"(?:hashed-jwt-)?[0-9a-f]{64}", auth.api_key)
                            else hash_token(auth.api_key)
                        )
                        span.set_attribute("litellm.api_key.hash", key_hash)
                        span.set_attribute("litellm.team.id", auth.team_id)
                return
        header_id: Final = headers.get("x-litellm-lens-config-id")
        if (
            isinstance(header_id, str)
            and 0 < len(header_id) <= 1024
            and version_from_header is not None
            and 0 < version_from_header < 2**32
        ):
            span.set_attribute("lens.config.id", header_id)
            span.set_attribute("lens.config.version", version_from_header)

    def _queue_owner_export(self, policy: LensLoggingPolicy, export: Callable[[], object], parent: Span | None) -> None:
        from litellm.proxy.proxy_server import app

        async def export_if_allowed() -> None:
            if await lens_export_allowed(policy):
                result: Final = export()
                if inspect.isawaitable(result):
                    await result

        async def checked_export() -> None:
            context: Final = parent.get_span_context() if parent is not None else None
            if context is None or not context.is_valid:
                await export_if_allowed()
                return
            key: Final = (asyncio.get_running_loop(), context.trace_id, context.span_id)
            async with self._span_locks.setdefault(key, asyncio.Lock()):
                await export_if_allowed()

        def enqueue() -> None:
            GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(checked_export())

        loop: Final = getattr(app.state, "lens_callback_loop", None)
        try:
            current: Final = asyncio.get_running_loop()
        except RuntimeError:
            if isinstance(loop, asyncio.AbstractEventLoop) and loop.is_running():
                loop.call_soon_threadsafe(enqueue)
            else:
                asyncio.run(checked_export())
            return
        if isinstance(loop, asyncio.AbstractEventLoop) and loop is not current and loop.is_running():
            loop.call_soon_threadsafe(enqueue)
        else:
            enqueue()

    def _emit_event(self, kwargs: Mapping[str, object], export: Callable[[], None]) -> None:
        from opentelemetry import trace

        policy: Final = lens_policy_for_call(kwargs)
        if not policy.enabled or self._stands_down():
            return
        if policy.owner_id:
            context, span = self._get_span_context(kwargs)  # pyright: ignore[reportUnknownMemberType]  # OTel leaves context untyped.
            self._queue_owner_export(policy, export, span or trace.get_current_span(context))
        else:
            export()

    def flush(self) -> None:
        """Send what is still buffered. Called once, when the gateway shuts down."""
        self._tracer_provider.shutdown()  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]  # Legacy base is untyped.

    def _stands_down(self) -> bool:
        """Once collection is managed by the gateway, its own logger sends the traces and a configured one stops."""
        return not self.sends_as_gateway and saved_collection() is not None

    def _handle_success(
        self,
        kwargs: dict[str, object],  # mutable-ok: OTel writes request-local dedupe state
        response_obj: object,
        start_time: datetime | float | None,
        end_time: datetime | float | None,
    ) -> None:
        self._emit_event(
            kwargs,
            partial(
                super()._handle_success,  # pyright: ignore[reportUnknownMemberType]  # OTel leaves times untyped.
                kwargs,
                response_obj,
                start_time,
                end_time,
            ),
        )

    def _handle_failure(
        self,
        kwargs: dict[str, object],  # mutable-ok: OTel writes request-local dedupe state
        response_obj: object,
        start_time: datetime | float | None,
        end_time: datetime | float | None,
    ) -> None:
        self._emit_event(
            kwargs,
            partial(
                super()._handle_failure,  # pyright: ignore[reportUnknownMemberType]  # OTel leaves times untyped.
                kwargs,
                response_obj,
                start_time,
                end_time,
            ),
        )

    async def async_post_call_success_hook(
        self,
        data: dict[str, object],  # mutable-ok: matches the OTel proxy hook contract
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponseTypes,
    ) -> LLMResponseTypes:
        if data.get("litellm_logging_obj") is None:
            return response
        policy: Final = lens_policy_for_auth(user_api_key_dict)
        if policy.enabled and not self._stands_down():
            export: Final = partial(super().async_post_call_success_hook, data, user_api_key_dict, response)
            if policy.owner_id:
                self._queue_owner_export(policy, export, user_api_key_dict.parent_otel_span)
            else:
                await export()
        return response

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],  # mutable-ok: matches the OTel proxy hook contract
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        if user_api_key_dict.parent_otel_span is None:
            return
        policy: Final = lens_policy_for_auth(user_api_key_dict)
        if policy.enabled and not self._stands_down():
            export: Final = partial(
                super().async_post_call_failure_hook, request_data, original_exception, user_api_key_dict, traceback_str
            )
            if policy.owner_id:
                self._queue_owner_export(policy, export, user_api_key_dict.parent_otel_span)
            else:
                await export()
