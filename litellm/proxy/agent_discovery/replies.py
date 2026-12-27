import math
import time
from collections.abc import Mapping
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Final

import httpx2 as httpx
from pydantic import TypeAdapter

from .contracts import MAX_WAIT, UNKNOWN_WAIT

# A full page of 100 agents fits while their definitions average 80 KB.
LIMIT: Final = 8 * 1024 * 1024
RECORD: Final = TypeAdapter(Mapping[str, object])


class Retryable(OSError):
    def __init__(self, wait: int) -> None:
        self.retry_after = wait


class Throttled(Retryable): ...


def retry_seconds(header: str, absent: int) -> int:
    if not header:
        return absent
    delay: Final = header.strip()
    if delay.isascii() and delay.isdigit():
        digits: Final = delay.lstrip("0") or "0"
        # int() refuses thousands of digits.
        return min(int(digits), MAX_WAIT) if len(digits) <= 12 else MAX_WAIT
    try:
        parsed: Final = parsedate_to_datetime(delay)
        deadline: Final = parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        return min(MAX_WAIT, max(0, math.ceil(deadline.timestamp() - time.time())))
    except (ValueError, TypeError, OverflowError, OSError):
        return UNKNOWN_WAIT


class TooLarge(ValueError): ...


def response_payload(response: httpx.Response) -> bytes:
    if response.status_code in (401, 403):
        raise PermissionError
    if response.status_code == 429:
        raise Throttled(retry_seconds(", ".join(response.headers.get_list("Retry-After")), UNKNOWN_WAIT))
    if response.status_code == 408 or response.status_code >= 500:
        raise Retryable(retry_seconds(", ".join(response.headers.get_list("Retry-After")), 0))
    if response.status_code != 200:
        raise ValueError("unexpected listing response")
    payload: Final = bytearray()
    for chunk in response.iter_bytes(65536):
        if len(payload) + len(chunk) > LIMIT:
            raise TooLarge("discovery response too large")
        payload.extend(chunk)
    return bytes(payload)
