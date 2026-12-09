from __future__ import annotations

import asyncio
import inspect
import os
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from datetime import datetime
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from weakref import WeakValueDictionary

from litellm._logging import verbose_logger
from litellm.integrations.lens.policy import (
    LensLoggingPolicy,
    lens_export_allowed,
    lens_policy_for_auth,
    lens_policy_for_call,
)
from litellm.integrations.opentelemetry import CAPTURE_MODE_NO_CONTENT, OpenTelemetry, OpenTelemetryConfig
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import LLMResponseTypes

if TYPE_CHECKING:
    from opentelemetry.trace import Span

_suppress_config_content: Final = ContextVar("lens_suppress_config_content", default=False)


def build_lens_logger(settings: Mapping[str, object]) -> LensLogger | None:
    url: Final = os.getenv("LENS_URL", "").rstrip("/")
    key: Final = os.getenv("LENS_TRACING_KEY")
    if not url or not key:
        verbose_logger.warning("Set LENS_URL and LENS_TRACING_KEY to use the Lens callback")
        return None
    return LensLogger(url, key, settings)


class LensLogger(OpenTelemetry):
    def __init__(self, url: str, key: str, settings: Mapping[str, object] = MappingProxyType({})) -> None:
        self._span_locks: Final[WeakValueDictionary[tuple[asyncio.AbstractEventLoop, int, int], asyncio.Lock]] = (
            WeakValueDictionary()
        )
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
        return CAPTURE_MODE_NO_CONTENT if _suppress_config_content.get() else super()._resolve_capture_mode()

    @staticmethod
    def _config_revision(kwargs: Mapping[str, object]) -> tuple[str, int] | None:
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
                return config_id, version
        header_id: Final = headers.get("x-litellm-lens-config-id")
        if (
            isinstance(header_id, str)
            and 0 < len(header_id) <= 1024
            and version_from_header is not None
            and 0 < version_from_header < 2**32
        ):
            return header_id, version_from_header
        return None

    def set_attributes(self, span: Span, kwargs: Mapping[str, object], response_obj: object) -> None:
        revision = self._config_revision(kwargs)
        token = _suppress_config_content.set(revision is not None)
        try:
            super().set_attributes(span, kwargs, response_obj)  # pyright: ignore[reportUnknownMemberType]
        finally:
            _suppress_config_content.reset(token)
        if revision is not None:
            span.set_attribute("lens.config.id", revision[0])
            span.set_attribute("lens.config.version", revision[1])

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
        if not policy.enabled:
            return
        restricted = self._config_revision(kwargs) is not None

        def export_with_capture_policy() -> None:
            token = _suppress_config_content.set(restricted)
            try:
                export()
            finally:
                _suppress_config_content.reset(token)

        if policy.owner_id:
            context, span = self._get_span_context(kwargs)  # pyright: ignore[reportUnknownMemberType]  # OTel leaves context untyped.
            self._queue_owner_export(policy, export_with_capture_policy, span or trace.get_current_span(context))
        else:
            export_with_capture_policy()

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
        if policy.enabled:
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
        if policy.enabled:
            export: Final = partial(
                super().async_post_call_failure_hook, request_data, original_exception, user_api_key_dict, traceback_str
            )
            if policy.owner_id:
                self._queue_owner_export(policy, export, user_api_key_dict.parent_otel_span)
            else:
                await export()
