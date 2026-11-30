from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Final

from litellm._logging import verbose_logger
from litellm.integrations.lens.policy import lens_logging_enabled, lens_logging_enabled_for_call
from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import LLMResponseTypes


def build_lens_logger(settings: Mapping[str, object]) -> LensLogger | None:
    url: Final = os.getenv("LENS_URL", "").rstrip("/")
    key: Final = os.getenv("LENS_TRACING_KEY")
    if not url or not key:
        verbose_logger.warning("Set LENS_URL and LENS_TRACING_KEY to use the Lens callback")
        return None
    return LensLogger(url, key, settings)


class LensLogger(OpenTelemetry):
    def __init__(self, url: str, key: str, settings: Mapping[str, object] = MappingProxyType({})) -> None:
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

    def _handle_success(
        self,
        kwargs: dict[str, object],  # mutable-ok: OTel writes request-local dedupe state
        response_obj: object,
        start_time: datetime | float | None,
        end_time: datetime | float | None,
    ) -> None:
        if lens_logging_enabled_for_call(kwargs):
            super()._handle_success(  # pyright: ignore[reportUnknownMemberType]  # Legacy base leaves times untyped.
                kwargs, response_obj, start_time, end_time
            )

    def _handle_failure(
        self,
        kwargs: dict[str, object],  # mutable-ok: OTel writes request-local dedupe state
        response_obj: object,
        start_time: datetime | float | None,
        end_time: datetime | float | None,
    ) -> None:
        if lens_logging_enabled_for_call(kwargs):
            super()._handle_failure(  # pyright: ignore[reportUnknownMemberType]  # Legacy base leaves times untyped.
                kwargs, response_obj, start_time, end_time
            )

    async def async_post_call_success_hook(
        self,
        data: dict[str, object],  # mutable-ok: matches the OTel proxy hook contract
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponseTypes,
    ) -> LLMResponseTypes:
        if not lens_logging_enabled(user_api_key_dict):
            return response
        return await super().async_post_call_success_hook(data, user_api_key_dict, response)

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],  # mutable-ok: matches the OTel proxy hook contract
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        if lens_logging_enabled(user_api_key_dict):
            await super().async_post_call_failure_hook(
                request_data, original_exception, user_api_key_dict, traceback_str
            )
