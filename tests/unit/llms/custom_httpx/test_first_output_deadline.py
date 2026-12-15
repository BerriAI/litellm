import queue
import time
from collections.abc import Callable, Iterator
from typing import Final

import httpx
import pytest
from pydantic import TypeAdapter

from litellm.llms.custom_httpx.first_output_deadline import call_due_by, first_output_deadline_hooks

_CALLERS_TIMEOUTS: Final = httpx.Timeout(connect=5, read=None, write=2000, pool=None)
_FAR_OFF: Final = 1000.0
_TIMEOUTS: Final = TypeAdapter(dict[str, float | None])

type _Timeouts = dict[str, float | None]


def _timeouts_of(request: httpx.Request) -> _Timeouts:
    timeouts: Final[object] = request.extensions.get("timeout")
    return _TIMEOUTS.validate_python(timeouts)


def _send_and_read(seen: "queue.SimpleQueue[_Timeouts]") -> Callable[[], None]:
    def body(request: httpx.Request) -> Iterator[bytes]:
        seen.put(_timeouts_of(request))
        yield b"answer"

    def answer(request: httpx.Request) -> httpx.Response:
        seen.put(_timeouts_of(request))
        return httpx.Response(200, content=body(request))

    client: Final = httpx.Client(
        transport=httpx.MockTransport(answer), timeout=_CALLERS_TIMEOUTS, event_hooks=first_output_deadline_hooks()
    )

    def send_and_read() -> None:
        with client.stream("POST", "http://provider.test/v1/chat/completions") as response:
            _ = response.read()

    return send_and_read


def _timeouts_in_effect(due_at: float | None) -> tuple[_Timeouts, _Timeouts]:
    seen: Final = queue.SimpleQueue[_Timeouts]()
    send_and_read: Final = _send_and_read(seen)
    if due_at is None:
        send_and_read()
    else:
        call_due_by(due_at, send_and_read)
    return seen.get_nowait(), seen.get_nowait()


def test_a_request_sent_before_its_first_output_deadline_waits_for_its_headers_no_longer_than_the_time_left() -> None:
    sent, _ = _timeouts_in_effect(time.monotonic() + _FAR_OFF)
    time_left: Final = sent["read"]
    assert time_left is not None and 0 < time_left <= _FAR_OFF
    assert sent == {"connect": 5, "read": time_left, "write": time_left, "pool": time_left}


def test_a_request_sent_before_its_first_output_deadline_reads_its_body_under_the_callers_own_timeouts() -> None:
    _, body_read = _timeouts_in_effect(time.monotonic() + _FAR_OFF)
    assert body_read == _CALLERS_TIMEOUTS.as_dict()


def test_a_request_outside_any_first_output_deadline_keeps_the_callers_own_timeouts() -> None:
    assert _timeouts_in_effect(None) == (_CALLERS_TIMEOUTS.as_dict(), _CALLERS_TIMEOUTS.as_dict())


def test_a_request_made_after_its_first_output_deadline_times_out_without_being_sent() -> None:
    seen: Final = queue.SimpleQueue[_Timeouts]()
    with pytest.raises(httpx.TimeoutException):
        call_due_by(time.monotonic() - 1, _send_and_read(seen))
    assert seen.empty()


def test_a_first_output_deadline_stops_applying_once_the_call_it_bounds_returns() -> None:
    assert call_due_by(time.monotonic() - 1, lambda: "answered") == "answered"
    assert _timeouts_in_effect(None) == (_CALLERS_TIMEOUTS.as_dict(), _CALLERS_TIMEOUTS.as_dict())
