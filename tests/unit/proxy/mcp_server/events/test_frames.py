from typing import Final

import anyio
import pytest
from mcp.shared.exceptions import MCPError

from litellm.proxy.mcp_server.events.frames import Overflow, StreamFrame, StreamRoute


def _frame(cursor: str) -> StreamFrame:
    return StreamFrame("notifications/events/event", {"cursor": cursor})


def _drain(route: StreamRoute) -> tuple[StreamFrame | Overflow, ...]:
    def items():  # noqa: ANN202  # local generator
        while True:
            try:
                yield route.receive.receive_nowait()
            except (anyio.EndOfStream, anyio.WouldBlock):
                return

    return tuple(items())


def test_a_full_route_reports_dropped_frames_as_one_overflow_before_the_next_frame() -> None:
    route: Final = StreamRoute()
    for index in range(259):
        route.deliver(_frame(str(index)))
    assert route.receive.receive_nowait() == _frame("0")
    route.deliver(_frame("next"))
    drained: Final = _drain(route)
    assert drained[-1] == Overflow(cursor="258")
    assert _frame("next") not in drained and _frame("257") not in drained
    route.deliver(_frame("after"))
    assert _drain(route) == (Overflow(cursor="next"), _frame("after"))


def test_an_overflow_still_pending_at_the_end_is_flushed_when_the_route_finishes() -> None:
    route: Final = StreamRoute()
    for index in range(257):
        route.deliver(_frame(str(index)))
    route.receive.receive_nowait()
    route.finish(None)
    assert _drain(route)[-1] == Overflow(cursor="256")


@pytest.mark.asyncio
async def test_an_overflow_that_cannot_fit_at_the_end_is_still_read_after_the_last_frame() -> None:
    route: Final = StreamRoute()
    for index in range(257):
        route.deliver(_frame(str(index)))
    route.finish(None)
    reader: Final = route.reader()
    received: Final = [await reader.receive() for _ in range(257)]
    assert received[-2:] == [_frame("255"), Overflow(cursor="256")]
    with pytest.raises(anyio.EndOfStream):
        await reader.receive()


@pytest.mark.asyncio
async def test_a_terminated_notice_survives_a_full_buffer_and_arrives_after_the_overflow() -> None:
    route: Final = StreamRoute()
    for index in range(257):
        route.deliver(_frame(str(index)))
    terminated: Final = StreamFrame(
        "notifications/events/terminated", {"error": {"code": -32024, "message": "Forbidden"}}
    )
    route.deliver(terminated)
    route.finish(None)
    reader: Final = route.reader()
    received: Final = [await reader.receive() for _ in range(258)]
    assert received[-2:] == [Overflow(cursor="256"), terminated]
    with pytest.raises(anyio.EndOfStream):
        await reader.receive()


@pytest.mark.asyncio
async def test_draining_a_full_buffer_releases_the_overflow_without_new_upstream_frames() -> None:
    route: Final = StreamRoute()
    for index in range(257):
        route.deliver(_frame(str(index)))
    reader: Final = route.reader()
    received: Final = [await reader.receive() for _ in range(257)]
    assert received[-1] == Overflow(cursor="256")


@pytest.mark.asyncio
async def test_a_reader_that_falls_too_far_behind_is_terminated_with_bounded_memory() -> None:
    route: Final = StreamRoute()
    for index in range(256):
        route.deliver(StreamFrame("notifications/events/event", {"cursor": str(index)}))
    for index in range(500):
        route.deliver(StreamFrame("notifications/events/error", {"error": {"code": -32603, "message": str(index)}}))
    route.finish(None)
    methods: Final = [frame.method if isinstance(frame, StreamFrame) else "overflow" async for frame in route.reader()]
    assert len(methods) == 256 + 32 + 1
    assert methods[-1] == "notifications/events/terminated"


def test_a_new_overflow_with_no_cursor_does_not_reuse_a_previous_overflow_cursor() -> None:
    route: Final = StreamRoute()
    for index in range(257):
        route.deliver(_frame(str(index)))
    route.receive.receive_nowait()
    route.deliver(StreamFrame("notifications/events/heartbeat", {}))
    assert _drain(route)[-1] == Overflow(cursor="256")
    route.finish(None)
    assert _drain(route) == (Overflow(cursor=None),)


@pytest.mark.asyncio
async def test_dropped_events_do_not_starve_a_held_control_frame() -> None:
    route: Final = StreamRoute()
    for index in range(256):
        route.deliver(_frame(str(index)))
    route.deliver(_frame("before-control"))
    control: Final = StreamFrame("notifications/events/error", {"error": {"code": -32603, "message": "failed"}})
    route.deliver(control)

    reader: Final = route.reader()
    received: Final[list[StreamFrame | Overflow]] = []
    for index in range(600):
        received.append(await reader.receive())
        route.deliver(_frame(f"load-{index}"))

    first_overflow: Final = received.index(Overflow(cursor="before-control"))
    assert received[first_overflow : first_overflow + 3] == [
        Overflow(cursor="before-control"),
        control,
        Overflow(cursor="load-1"),
    ]


@pytest.mark.parametrize("with_failure", [False, True])
@pytest.mark.asyncio
async def test_finishing_one_interleaved_route_leaves_the_other_open(with_failure: bool) -> None:
    first: Final = StreamRoute()
    second: Final = StreamRoute()
    failure: Final = MCPError(code=-32000, message="stream failed") if with_failure else None

    async def deliver_frames(route: StreamRoute, cursors: tuple[str, ...]) -> None:
        for cursor in cursors:
            route.deliver(_frame(cursor))
            await anyio.lowlevel.checkpoint()

    async with anyio.create_task_group() as task_group:
        task_group.start_soon(deliver_frames, first, ("first-0", "first-1"))
        task_group.start_soon(deliver_frames, second, ("second-0", "second-1"))

    first.finish(failure)
    assert first.failure is failure
    second.deliver(_frame("second-2"))
    second.deliver(_frame("second-3"))

    second_reader: Final = second.reader()
    assert await second_reader.receive() == _frame("second-0")
    assert await second_reader.receive() == _frame("second-1")
    assert await second_reader.receive() == _frame("second-2")
    assert await second_reader.receive() == _frame("second-3")

    first_reader: Final = first.reader()
    assert await first_reader.receive() == _frame("first-0")
    assert await first_reader.receive() == _frame("first-1")
    with pytest.raises(anyio.EndOfStream):
        await first_reader.receive()

    second.finish(None)
    with pytest.raises(anyio.EndOfStream):
        await second_reader.receive()
