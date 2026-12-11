"""
Base class for Additional Logging Utils for CustomLoggers

- Health Check for the logging util
- Get Request / Response Payload for the logging util
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import datetime
from typing import Final, Protocol

from litellm.litellm_core_utils.core_helpers import as_str_mapping, finite_cost, has_attributes, require_get
from litellm.types.integrations.base_health_check import IntegrationHealthCheckStatus
from litellm.types.utils import EmbeddingResponse, ModelResponse, Usage


def billed_stream_failure_usage(kwargs: Mapping[str, object]) -> Usage | None:
    if kwargs.get("stream_guardrail_refused") is not True:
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
    return finite_cost(payload.get("response_cost")) if payload is not None else None


class _HasUsage(Protocol):
    @property
    def usage(self) -> object: ...


def billing_event_usage(kwargs: Mapping[str, object], response_obj: object) -> Mapping[str, object]:
    billed_usage: Final = billed_stream_failure_usage(kwargs)
    if billed_usage is not None:
        return {
            "prompt_tokens": billed_usage.prompt_tokens,
            "completion_tokens": billed_usage.completion_tokens,
            "total_tokens": billed_usage.total_tokens,
        }
    if isinstance(response_obj, (ModelResponse, EmbeddingResponse)) and has_attributes(
        response_obj, _HasUsage, "usage"
    ):
        response_usage: Final = require_get(response_obj.usage)
        return {
            "prompt_tokens": response_usage.get("prompt_tokens", 0),
            "completion_tokens": response_usage.get("completion_tokens", 0),
            "total_tokens": response_usage.get("total_tokens"),
        }
    return {}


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
    ) -> dict[str, object] | None:
        """
        Get the request and response payload for a given `request_id`
        """
        return None
