"""
Base class for Additional Logging Utils for CustomLoggers

- Health Check for the logging util
- Get Request / Response Payload for the logging util
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import datetime
from typing import Final

from litellm.types.integrations.base_health_check import IntegrationHealthCheckStatus
from litellm.types.utils import Usage


def billed_stream_failure_usage(kwargs: Mapping[str, object]) -> Usage | None:
    if kwargs.get("stream_success_refused") is not True:
        return None
    cost: Final = kwargs.get("response_cost")
    usage: Final = kwargs.get("combined_usage_object")
    if isinstance(usage, Usage) and isinstance(cost, (int, float)) and math.isfinite(cost) and cost > 0:
        return usage
    return None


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
