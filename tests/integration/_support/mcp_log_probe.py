import json
import os
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import httpx

from litellm.integrations.custom_logger import CustomLogger


class McpLogProbe(CustomLogger):
    """Sends every logged MCP tool call to the test's sink, with each part of it that can carry the tool's content."""

    def __init__(self, name: str, *, turn_off_message_logging: bool = False, message_logging: bool = True) -> None:
        super().__init__(turn_off_message_logging=turn_off_message_logging, message_logging=message_logging)
        self.name: Final = name

    async def _send(self, kwargs: Mapping[str, object], outcome: str) -> None:
        params: Final = kwargs.get("litellm_params")
        async with httpx.AsyncClient(trust_env=False) as client:
            response: Final = await client.post(
                os.environ["MCP_LOG_PROBE_URL"],
                content=json.dumps(
                    {
                        "logger": self.name,
                        "outcome": outcome,
                        "tool_call": kwargs.get("mcp_tool_call_metadata"),
                        "request": params.get("proxy_server_request") if isinstance(params, Mapping) else None,
                        "payload": kwargs.get("standard_logging_object"),
                    },
                    default=str,
                ),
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


plain_first: Final = McpLogProbe("plain_first")
turned_off: Final = McpLogProbe("turned_off", turn_off_message_logging=True)
opted_out: Final = McpLogProbe("opted_out", message_logging=False)
plain_last: Final = McpLogProbe("plain_last")
