"""Logging callback that relays recovered provider error fields from kwargs to RECOVERED_ERRORS_PROBE_URL."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import datetime
from typing import Final

import httpx2 as httpx

from litellm.integrations.custom_logger import CustomLogger


class RecoveredErrorsProbe(CustomLogger):
    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        await self._deliver("success", kwargs)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        await self._deliver("failure", kwargs)

    async def _deliver(self, event: str, kwargs: Mapping[str, object]) -> None:
        url: Final = os.environ.get("RECOVERED_ERRORS_PROBE_URL")
        if not url:
            return
        additional_args: Final = kwargs.get("additional_args")
        complete_input_dict: Final = (
            additional_args.get("complete_input_dict") if isinstance(additional_args, Mapping) else None
        )
        raw_request_typed_dict: Final = kwargs.get("raw_request_typed_dict")
        raw_request_body: Final = (
            raw_request_typed_dict.get("raw_request_body") if isinstance(raw_request_typed_dict, Mapping) else None
        )
        standard_logging: Final = kwargs.get("standard_logging_object")
        standard_recovered: Final = (
            standard_logging.get("recovered_provider_errors") if isinstance(standard_logging, Mapping) else None
        )
        standard_id: Final = standard_logging.get("id") if isinstance(standard_logging, Mapping) else None
        payload: Final = json.dumps(
            {
                "event": event,
                "litellm_call_id": kwargs.get("litellm_call_id"),
                "standard_logging_id": standard_id,
                "recovered_provider_errors": kwargs.get("recovered_provider_errors"),
                "standard_logging_recovered_provider_errors": standard_recovered,
                "retried_request_body": kwargs.get("retried_request_body"),
                "raw_request_body": raw_request_body,
                "messages": kwargs.get("messages"),
                "input": kwargs.get("input"),
                "complete_input_dict": complete_input_dict,
            },
            default=str,
        )
        async with httpx.AsyncClient(trust_env=False, timeout=15) as client:
            response: Final = await client.post(url, content=payload)
            response.raise_for_status()


probe: Final = RecoveredErrorsProbe()
