"""A logging callback that relays the standard logging payload's messages to `SHARED_PAYLOAD_PROBE_URL`.

Each relay carries the messages of the current request and the messages of the payloads this worker was
handed earlier and still holds by reference, read again at relay time."""

import json
import os
from collections import deque
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import httpx2 as httpx

from litellm.integrations.custom_logger import CustomLogger


def _messages(payload: Mapping[str, object]) -> dict[str, object]:
    return {"id": payload.get("id"), "messages": payload.get("messages")}


class SharedPayloadProbe(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.held: Final[deque[Mapping[str, object]]] = deque(maxlen=16)

    async def _relay(self, kwargs: Mapping[str, object], hook: str) -> None:
        standard: Final = kwargs.get("standard_logging_object")
        if not isinstance(standard, Mapping):
            return
        body: Final = json.dumps(
            {
                "hook": hook,
                "pid": os.getpid(),
                "current": _messages(standard),
                "held": [_messages(payload) for payload in self.held],
            },
            default=str,
        )
        self.held.append(standard)
        async with httpx.AsyncClient(trust_env=False) as client:
            response: Final = await client.post(os.environ["SHARED_PAYLOAD_PROBE_URL"], content=body)
            response.raise_for_status()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        await self._relay(kwargs, "success")

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        await self._relay(kwargs, "failure")


probe: Final = SharedPayloadProbe()
