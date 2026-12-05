"""
Base class for Additional Logging Utils for CustomLoggers

- Health Check for the logging util
- Get Request / Response Payload for the logging util
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import ClassVar

from litellm.types.integrations.base_health_check import IntegrationHealthCheckStatus


class AdditionalLoggingUtils(ABC):
    reads_only_rows_without_stored_bodies: ClassVar[bool] = False
    """When True, the Logs page asks this logger after the others, and only for a spend log row whose request and
    response are not in Postgres or in a cold storage object the row names. It passes that row's own start time as
    `start_time_utc` and returns only the `messages` and `response` of the payload it gets back. A payload that
    records no owner is authorized by the row the caller was already allowed to open"""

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
