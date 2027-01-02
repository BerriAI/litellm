"""A logging callback that relays recovered provider errors and request bodies to `RECOVERED_ERROR_PROBE_URL`."""

import json
import os
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import httpx2 as httpx

from litellm.integrations.custom_logger import CustomLogger


def _payload(event: str, kwargs: Mapping[str, object]) -> Mapping[str, object]:
    additional_args: Final[object] = kwargs.get("additional_args")
    complete_input: Final[object] = (
        additional_args.get("complete_input_dict") if isinstance(additional_args, Mapping) else None
    )
    return {
        "event": event,
        "call_id": kwargs.get("litellm_call_id"),
        "recovered_provider_errors": kwargs.get("recovered_provider_errors"),
        "retried_request_body": kwargs.get("retried_request_body"),
        "complete_input_dict": complete_input,
    }


class RecoveredErrorProbe(CustomLogger):
    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        url: Final = os.environ.get("RECOVERED_ERROR_PROBE_URL")
        if not url:
            return
        async with httpx.AsyncClient(trust_env=False) as client:
            response: Final = await client.post(url, content=json.dumps(_payload("success", kwargs), default=str))
            response.raise_for_status()

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        url: Final = os.environ.get("RECOVERED_ERROR_PROBE_URL")
        if not url:
            return
        async with httpx.AsyncClient(trust_env=False) as client:
            response: Final = await client.post(url, content=json.dumps(_payload("failure", kwargs), default=str))
            response.raise_for_status()


probe: Final = RecoveredErrorProbe()
