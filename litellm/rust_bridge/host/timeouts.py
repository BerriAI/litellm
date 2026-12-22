from __future__ import annotations

import datetime
from collections.abc import Mapping
from typing import Final

import httpx

import litellm
from litellm.rust_bridge import public_call


def timeout_to_seconds(timeout: float | httpx.Timeout | None) -> float | None:
    return public_call.timeout_to_seconds(timeout)


def timeout_text(phase: str, request: Mapping[str, object]) -> str:
    return str(timeout_failure(phase, request))


def timeout_failure(phase: str, request: Mapping[str, object]) -> litellm.Timeout:
    """The `litellm.Timeout` Python's HTTP client raises for the same timeout."""
    seconds: Final = request.get("timeout")
    logging_obj: Final = request.get("litellm_logging_obj")
    start_time: Final = getattr(logging_obj, "start_time", None)
    time_taken: Final = (
        round(
            (datetime.datetime.now() - start_time).total_seconds(),  # noqa: DTZ005  # the logger's start_time is naive local time
            3,
        )
        if isinstance(start_time, datetime.datetime)
        else None
    )
    return litellm.Timeout(
        message=f"{phase} timed out. Timeout passed={seconds}, time taken={time_taken} seconds",
        model="default-model-name",
        llm_provider="litellm-httpx-handler",
    )
