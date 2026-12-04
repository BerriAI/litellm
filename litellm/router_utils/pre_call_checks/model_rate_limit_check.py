"""The itpm/otpm half of ``enforce_model_rate_limits``. router-core enforces tpm, rpm, tpd and rpd."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_router_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.gemini.empty_image_response import billed_deployment_tokens, is_answer_without_an_image
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET, RouterUsage
from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import (
    async_io_token_pre_call_check,
    async_io_token_reconcile_success,
    async_io_token_refund_failure,
    async_socket_turn_misses_itpm_room,
    deployment_has_io_token_limits,
    io_token_pre_call_check,
    io_token_reconcile_success,
    io_token_refund_failure,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.responses.streaming_websocket import ResponsesClientWebSocket
from litellm.utils import get_utc_datetime

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    Span = _Span
else:
    Span = Any


class ModelRateLimitingCheck(CustomLogger):
    """Reserves a deployment's itpm/otpm before each attempt and settles the reservation once the
    attempt succeeds or fails. `enforce_model_rate_limits` registers it, and router-core enforces
    the tpm/rpm/tpd/rpd half of that check."""

    def __init__(self, usage: RouterUsage, clock: Callable[[], datetime] = get_utc_datetime) -> None:
        self.usage = usage
        self.clock = clock

    def filters_deployments_for(self, request_kwargs: Mapping[str, object]) -> bool:
        return (
            isinstance(request_kwargs.get("websocket"), ResponsesClientWebSocket)
            and isinstance(request_kwargs.get("first_message"), str)
            and not request_kwargs.get("previous_response_id")
        )

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list[dict[str, object]],  # mutable-ok: CustomLogger deployment-list contract
        messages: list[AllMessageValues] | None,  # mutable-ok: CustomLogger deployment-list contract
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: CustomLogger deployment-list contract
        parent_otel_span: Span | None = None,
    ) -> list[dict[str, object]]:  # mutable-ok: CustomLogger deployment-list contract
        if not request_kwargs or not self.filters_deployments_for(request_kwargs):
            return healthy_deployments
        now: Final = self.clock()
        misses: Final = await asyncio.gather(
            *(
                async_socket_turn_misses_itpm_room(self.usage, deployment, now, request_kwargs)
                for deployment in healthy_deployments
            )
        )
        with_room: Final = [
            deployment for deployment, missed in zip(healthy_deployments, misses, strict=True) if not missed
        ]
        return with_room or healthy_deployments

    @with_service_target(ROUTER_USAGE_TARGET)
    def pre_call_check(
        self,
        deployment: dict[str, object],  # mutable-ok: CustomLogger pre-call contract
    ) -> dict[str, object] | None:  # mutable-ok: CustomLogger pre-call contract
        if not deployment_has_io_token_limits(deployment):
            return deployment
        try:
            io_token_pre_call_check(self.usage, deployment)
        except litellm.RateLimitError:
            raise
        except Exception as e:  # noqa: BLE001  # a cache failure never refuses the attempt
            verbose_router_logger.debug("Error in ModelRateLimitingCheck.pre_call_check: %s", e)
        return deployment

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_pre_call_check(
        self,
        deployment: dict[str, object],  # mutable-ok: CustomLogger pre-call contract
        parent_otel_span: Span | None = None,
    ) -> dict[str, object] | None:  # mutable-ok: CustomLogger pre-call contract
        if not deployment_has_io_token_limits(deployment):
            return deployment
        try:
            await async_io_token_pre_call_check(self.usage, deployment)
        except litellm.RateLimitError:
            raise
        except Exception as e:  # noqa: BLE001  # a cache failure never refuses the attempt
            verbose_router_logger.debug("Error in ModelRateLimitingCheck.async_pre_call_check: %s", e)
        return deployment

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        try:
            await async_io_token_reconcile_success(self.usage, kwargs, response_obj)
        except Exception as e:  # noqa: BLE001  # never fail the logging pipeline over a reconcile
            verbose_router_logger.debug("Error in ModelRateLimitingCheck.async_log_success_event: %s", e)

    @with_service_target(ROUTER_USAGE_TARGET)
    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        try:
            io_token_reconcile_success(self.usage, kwargs, response_obj)
        except Exception as e:  # noqa: BLE001  # never fail the logging pipeline over a reconcile
            verbose_router_logger.debug("Error in ModelRateLimitingCheck.log_success_event: %s", e)

    def logs_failed_attempt(self, exception: BaseException) -> bool:
        return is_answer_without_an_image(exception)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        with contextlib.suppress(Exception):
            if billed_deployment_tokens(kwargs) is None:
                await async_io_token_refund_failure(self.usage, kwargs)
                return
            await async_io_token_reconcile_success(self.usage, kwargs, None)

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        with contextlib.suppress(Exception):
            if billed_deployment_tokens(kwargs) is None:
                io_token_refund_failure(self.usage, kwargs)
                return
            io_token_reconcile_success(self.usage, kwargs, None)
