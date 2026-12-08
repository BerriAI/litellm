from __future__ import annotations

import asyncio
import inspect
import os
from collections.abc import Callable, Mapping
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
    managed_collection_active,
)
from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import LLMResponseTypes

if TYPE_CHECKING:
    from opentelemetry.trace import Span


def build_lens_logger(settings: Mapping[str, object]) -> LensLogger | None:
    url: Final = os.getenv("LENS_URL", "").rstrip("/")
    key: Final = os.getenv("LENS_TRACING_KEY")
    if not url or not key:
        verbose_logger.warning("Set LENS_URL and LENS_TRACING_KEY to use the Lens callback")
        return None
    return LensLogger(url, key, settings)


class LensLogger(OpenTelemetry):
    def __init__(
        self,
        url: str,
        key: str,
        settings: Mapping[str, object] = MappingProxyType({}),
        *,
        service_name: str | None = None,
    ) -> None:
        self._span_locks: Final[WeakValueDictionary[tuple[asyncio.AbstractEventLoop, int, int], asyncio.Lock]] = (
            WeakValueDictionary()
        )
        self._lens_base_url: Final = url.rstrip("/").removesuffix("/v1/traces")
        endpoint: Final = self._lens_base_url + "/v1/traces"
        message_logging: Final = settings.get("message_logging") is not False
        turn_off_message_logging: Final = settings.get("turn_off_message_logging") is True
        config: Final = OpenTelemetryConfig(
            exporter="otlp_http",
            endpoint=endpoint,
            headers=f"Authorization=Bearer {key}",
            ignore_context_propagation=False,
            skip_set_global=True,
            service_name=service_name,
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

    def close(self) -> None:
        self._tracer_provider.shutdown()

    def _init_otel_logger_on_litellm_proxy(self) -> None:
        return None

    def _queue_owner_export(self, policy: LensLoggingPolicy, export: Callable[[], object], parent: Span | None) -> None:
        from litellm.proxy.proxy_server import app

        if (
            policy.admission is not None
            and policy.admission.configured
            and self._lens_base_url == os.getenv("LITELLM_LENS_URL", "").rstrip("/")
        ):
            return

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
        if not policy.enabled and not managed_collection_active():
            return
        if policy.owner_id or managed_collection_active():
            context, span = self._get_span_context(kwargs)  # pyright: ignore[reportUnknownMemberType]  # OTel leaves context untyped.
            self._queue_owner_export(policy, export, span or trace.get_current_span(context))
        else:
            export()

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
        checked: Final = lens_policy_for_call({"litellm_params": data})
        policy: Final = checked if checked.subject is not None else lens_policy_for_auth(user_api_key_dict)
        if policy.enabled or managed_collection_active():
            export: Final = partial(super().async_post_call_success_hook, data, user_api_key_dict, response)
            if policy.owner_id or managed_collection_active():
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
        checked: Final = lens_policy_for_call({"litellm_params": request_data})
        policy: Final = checked if checked.subject is not None else lens_policy_for_auth(user_api_key_dict)
        if policy.enabled or managed_collection_active():
            export: Final = partial(
                super().async_post_call_failure_hook, request_data, original_exception, user_api_key_dict, traceback_str
            )
            if policy.owner_id or managed_collection_active():
                self._queue_owner_export(policy, export, user_api_key_dict.parent_otel_span)
            else:
                await export()
