"""Logging shared by the endpoints that run guardrails without an LLM call behind them."""

import traceback
from collections.abc import Awaitable, Callable
from typing import Final, Protocol

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    _append_slg_to_litellm_params,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]  # share the guardrail logging bridge, which takes a bare list
    _sync_guardrail_info_to_logging_obj,  # pyright: ignore[reportPrivateUsage, reportUnknownVariableType]  # share the guardrail logging bridge, which takes a bare dict
)
from litellm.litellm_core_utils import thread_pool_executor
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth


class GuardrailLoggingObj(Protocol):
    call_type: str
    model_call_details: dict[str, object]

    @property
    def update_messages(self) -> "Callable[..., object]": ...

    @property
    def async_success_handler(self) -> "Callable[..., Awaitable[object]]": ...

    @property
    def async_failure_handler(self) -> "Callable[..., Awaitable[object]]": ...

    @property
    def failure_handler(self) -> "Callable[..., object]": ...


class _FailureHooks(Protocol):
    @property
    def post_call_failure_hook(self) -> "Callable[..., Awaitable[object]]": ...


def log_as_pass_through(litellm_logging_obj: GuardrailLoggingObj) -> None:
    litellm_logging_obj.call_type = "pass_through_endpoint"
    litellm_logging_obj.model_call_details["call_type"] = "pass_through_endpoint"


def record_verdict_for_logging(
    request_data: dict[str, object],  # mutable-ok: the logging bridge takes the request dict itself
    data: dict[str, object],  # mutable-ok: the logged request receives the guardrail's verdict
    litellm_logging_obj: object,
) -> None:
    metadata: Final = as_str_mapping(request_data.get("metadata")) or {}
    records: Final = as_object_list(metadata.get("standard_logging_guardrail_information"))
    if not records:
        return
    _append_slg_to_litellm_params(data, list(records))
    _sync_guardrail_info_to_logging_obj(request_data, litellm_logging_obj)


async def log_failure(
    error: Exception,
    data: dict[str, object],  # mutable-ok: marks the logged request as a guardrail endpoint's failure
    litellm_logging_obj: GuardrailLoggingObj | None,
    proxy_logging_obj: _FailureHooks,
    user_api_key_dict: UserAPIKeyAuth,
) -> Exception:
    """Log a failed guardrail call and return the error the caller gets, which a failure hook may have replaced."""
    from litellm.proxy.utils import GUARDRAIL_ENDPOINT_FAILURE, GUARDRAIL_ENDPOINT_FAILURE_KEY

    if litellm_logging_obj is not None:
        trace: Final = "".join(traceback.format_exception(error))
        data[GUARDRAIL_ENDPOINT_FAILURE_KEY] = GUARDRAIL_ENDPOINT_FAILURE  # rebind-ok: marks the caller's request
        try:
            await litellm_logging_obj.async_failure_handler(
                exception=error,
                traceback_exception=trace,
            )
        except Exception:
            verbose_proxy_logger.exception("apply_guardrail: async_failure_handler failed")
        try:
            thread_pool_executor.executor.submit(litellm_logging_obj.failure_handler, error, trace)
        except Exception:
            verbose_proxy_logger.exception("apply_guardrail: failure_handler submit failed")
    try:
        transformed: Final = await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=error,
            request_data=data,
        )
    except Exception:
        verbose_proxy_logger.exception("apply_guardrail: post_call_failure_hook failed")
        return error
    return transformed if isinstance(transformed, Exception) else error
