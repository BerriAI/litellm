"""
Base class for Additional Logging Utils for CustomLoggers

- Health Check for the logging util
- Get Request / Response Payload for the logging util
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import datetime
from typing import Final, Protocol, runtime_checkable

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.integrations.base_health_check import IntegrationHealthCheckStatus
from litellm.types.utils import Usage


def billed_stream_failure_usage(kwargs: Mapping[str, object]) -> Usage | None:
    if kwargs.get("stream_guardrail_refused") is not True:
        return None
    if kwargs.get("cache_hit") is True:
        return None
    cost: Final = kwargs.get("response_cost")
    usage: Final = kwargs.get("combined_usage_object")
    if not isinstance(usage, Usage):
        return None
    if not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost <= 0:
        return None
    return usage


def billed_stream_failure_total_cost(kwargs: Mapping[str, object]) -> float | None:
    payload: Final = as_str_mapping(kwargs.get("standard_logging_object"))
    cost: Final = payload.get("response_cost") if payload is not None else None
    return cost if isinstance(cost, (int, float)) and math.isfinite(cost) else None


@runtime_checkable
class SupportsBillingEventGet(Protocol):
    def get(self, key: str, default: object = None, /) -> object: ...


def billing_event_usage(kwargs: Mapping[str, object], response_obj: object) -> Mapping[str, object]:
    billed_usage: Final = billed_stream_failure_usage(kwargs)
    if billed_usage is not None:
        return {
            "prompt_tokens": billed_usage.prompt_tokens,
            "completion_tokens": billed_usage.completion_tokens,
            "total_tokens": billed_usage.total_tokens,
        }
    if not isinstance(response_obj, (litellm.ModelResponse, litellm.EmbeddingResponse)):
        return {}
    response_usage: Final[object] = getattr(response_obj, "usage", None)
    if not isinstance(response_usage, SupportsBillingEventGet):
        return {}
    return {
        "prompt_tokens": response_usage.get("prompt_tokens", 0),
        "completion_tokens": response_usage.get("completion_tokens", 0),
        "total_tokens": response_usage.get("total_tokens"),
    }


class AdditionalLoggingUtils(ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    async def async_health_check(self) -> IntegrationHealthCheckStatus:
        """
        Check if the service is healthy
        """

    @abstractmethod
    async def get_request_response_payload(
        self,
        request_id: str,
        start_time_utc: datetime | None,
        end_time_utc: datetime | None,
    ) -> dict | None:
        """
        Get the request and response payload for a given `request_id`
        """
        return None
