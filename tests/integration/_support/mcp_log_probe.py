import json
import os
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import httpx2 as httpx

from litellm.integrations.custom_logger import CustomLogger


def _event(name: str, kwargs: Mapping[str, object], outcome: str) -> str:
    """The parts of a logged MCP tool call that can carry the tool's content."""
    params: Final = kwargs.get("litellm_params")
    return json.dumps(
        {
            "logger": name,
            "outcome": outcome,
            "tool_call": kwargs.get("mcp_tool_call_metadata"),
            "request": params.get("proxy_server_request") if isinstance(params, Mapping) else None,
            "payload": kwargs.get("standard_logging_object"),
        },
        default=str,
    )


class McpLogProbe(CustomLogger):
    """Sends every logged MCP tool call to the test's sink."""

    def __init__(self, name: str, *, turn_off_message_logging: bool = False, message_logging: bool = True) -> None:
        super().__init__(turn_off_message_logging=turn_off_message_logging, message_logging=message_logging)
        self.name: Final = name

    async def _send(self, kwargs: Mapping[str, object], outcome: str) -> None:
        async with httpx.AsyncClient(trust_env=False) as client:
            response: Final = await client.post(
                os.environ["MCP_LOG_PROBE_URL"], content=_event(self.name, kwargs, outcome)
            )
            response.raise_for_status()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        if kwargs.get("call_type") == "call_mcp_tool":
            await self._send(kwargs, "success")

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        if kwargs.get("call_type") == "call_mcp_tool":
            await self._send(kwargs, "failure")


class McpSyncFailureProbe(CustomLogger):
    """Sends every failed MCP tool call to the test's sink from the sync failure event, the only one it has."""

    def __init__(self, name: str, *, turn_off_message_logging: bool = False, message_logging: bool = True) -> None:
        super().__init__(turn_off_message_logging=turn_off_message_logging, message_logging=message_logging)
        self.name: Final = name

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        if kwargs.get("call_type") == "call_mcp_tool":
            httpx.post(
                os.environ["MCP_LOG_PROBE_URL"], content=_event(self.name, kwargs, "failure"), trust_env=False
            ).raise_for_status()


plain_first: Final = McpLogProbe("plain_first")
turned_off: Final = McpLogProbe("turned_off", turn_off_message_logging=True)
opted_out: Final = McpLogProbe("opted_out", message_logging=False)
plain_last: Final = McpLogProbe("plain_last")
sync_plain: Final = McpSyncFailureProbe("sync_plain")
sync_turned_off: Final = McpSyncFailureProbe("sync_turned_off", turn_off_message_logging=True)
sync_opted_out: Final = McpSyncFailureProbe("sync_opted_out", message_logging=False)
