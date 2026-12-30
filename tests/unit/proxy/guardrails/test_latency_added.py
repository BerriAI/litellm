import asyncio
import copy
import types
from collections.abc import Awaitable, Callable, Generator
from typing import Final

import pytest

from litellm.cost.shared.guardrail_cost import distinct_guardrail_entries, new_guardrail_entries
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    _append_slg_to_litellm_params,  # pyright: ignore[reportPrivateUsage]  # the logging object's merge of request records
)
from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import CustomCodeGuardrail
from litellm.proxy.guardrails.latency_added import CallBeside, GuardrailRun
from litellm.types.guardrails import GuardrailEventHooks, Mode

_CALL_END: Final = 4_000_000_000.0
_SHIPPED: Final = CustomGuardrail(guardrail_name="scan")
_Hooks = GuardrailEventHooks | list[GuardrailEventHooks] | Mode


def _log(
    request: dict[str, object],
    mode: _Hooks,
    end_time: float | None,
    start_time: float | None = None,
    duration: float | None = None,
) -> None:
    CustomGuardrail(guardrail_name="scan", event_hook=mode).add_standard_logging_guardrail_information_to_request_data(
        guardrail_json_response={},
        request_data=request,
        guardrail_status="success",
        start_time=start_time,
        end_time=end_time,
        duration=duration,
    )


def _runs(request: dict[str, object]) -> list[dict[str, object]]:
    metadata: Final = request["metadata"]
    assert isinstance(metadata, dict)
    return metadata["standard_logging_guardrail_information"]


def _ended_call() -> CallBeside:
    beside: Final = CallBeside()
    beside.ended_at = _CALL_END
    return beside


async def _during(beside: CallBeside, *logs: Callable[[], None]) -> None:
    async def checks() -> None:
        await asyncio.sleep(0)
        for log in logs:
            log()

    async def hook() -> None:
        await GuardrailRun(beside, lambda: 0.0).timed(checks())

    await beside.start_during(hook())


@pytest.mark.asyncio
async def test_a_during_run_that_outlasts_the_call_records_only_the_wait_past_its_end() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()

    await _during(
        beside,
        lambda: _log(request, GuardrailEventHooks.during_call, _CALL_END + 0.375, duration=1.625),
        lambda: _log(request, GuardrailEventHooks.during_mcp_call, _CALL_END + 1.0, duration=1.625),
    )
    beside.record_latency_added()

    assert [run["latency_added"] for run in _runs(request)] == [0.375, 1.0]
    assert [run["duration"] for run in _runs(request)] == [1.625, 1.625]


@pytest.mark.asyncio
async def test_a_during_run_that_ends_before_the_call_adds_nothing() -> None:
    early: Final[dict[str, object]] = {}
    unfinished: Final[dict[str, object]] = {}
    ended: Final = _ended_call()
    running: Final = CallBeside()

    await _during(ended, lambda: _log(early, GuardrailEventHooks.during_call, _CALL_END - 1.0))
    await _during(running, lambda: _log(unfinished, GuardrailEventHooks.during_mcp_call, _CALL_END - 1.0))
    ended.record_latency_added()
    running.record_latency_added()

    assert _runs(early)[0]["latency_added"] == 0.0
    assert _runs(unfinished)[0]["latency_added"] == 0.0


@pytest.mark.asyncio
async def test_a_during_run_that_starts_after_the_call_ended_counts_only_its_own_run() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()

    await _during(
        beside,
        lambda: _log(request, GuardrailEventHooks.during_call, _CALL_END + 0.25, start_time=_CALL_END - 1.0),
        lambda: _log(request, GuardrailEventHooks.during_call, _CALL_END + 0.3125, start_time=_CALL_END + 0.25),
    )
    beside.record_latency_added()

    assert [run["latency_added"] for run in _runs(request)] == [0.25, 0.0625]


@pytest.mark.asyncio
async def test_a_list_or_tag_mode_that_names_a_during_hook_counts_as_a_during_run() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    tagged: Final = Mode(tags={"beta": [GuardrailEventHooks.during_call]}, default=GuardrailEventHooks.pre_call)

    await _during(
        beside,
        lambda: _log(request, [GuardrailEventHooks.during_call], _CALL_END + 0.5),
        lambda: _log(
            request, [GuardrailEventHooks.pre_mcp_call, GuardrailEventHooks.during_mcp_call], _CALL_END + 0.25
        ),
        lambda: _log(request, tagged, _CALL_END + 0.75),
    )
    beside.record_latency_added()

    assert [run["latency_added"] for run in _runs(request)] == [0.5, 0.25, 0.75]


@pytest.mark.asyncio
async def test_runs_the_caller_waited_out_in_full_are_left_unstamped() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    tagged: Final = Mode(tags={"beta": GuardrailEventHooks.pre_call}, default=GuardrailEventHooks.post_call)

    await _during(
        beside,
        lambda: _log(request, GuardrailEventHooks.pre_call, _CALL_END + 1.0),
        lambda: _log(request, GuardrailEventHooks.post_mcp_call, _CALL_END + 1.0),
        lambda: _log(request, [GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call], _CALL_END + 1.0),
        lambda: _log(request, tagged, _CALL_END + 1.0),
        lambda: _log(request, GuardrailEventHooks.during_call, None),
        lambda: _log(request, GuardrailEventHooks.during_call, 813.75, start_time=812.5, duration=1.25),
    )
    beside.record_latency_added()

    assert [run.get("latency_added") for run in _runs(request)] == [None] * 6


@pytest.mark.asyncio
async def test_runs_logged_outside_the_during_hook_task_are_left_unstamped() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    both: Final = [GuardrailEventHooks.during_call, GuardrailEventHooks.post_call]

    async def call() -> None:
        _log(request, both, _CALL_END - 0.5)

    _log(request, both, _CALL_END - 2.0)
    await _during(beside, lambda: _log(request, both, _CALL_END + 0.5))
    await beside.watch(asyncio.create_task(call()))
    beside.ended_at = _CALL_END
    beside.record_latency_added()

    assert [run.get("latency_added") for run in _runs(request)] == [None, 0.5, None]


@pytest.mark.asyncio
async def test_a_task_the_during_hook_left_running_adds_nothing_once_the_runs_are_stamped() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    stamped: Final = asyncio.Event()

    async def left_running() -> None:
        await stamped.wait()
        _log(request, GuardrailEventHooks.during_call, _CALL_END + 0.5)

    tasks: Final[list[asyncio.Task[None]]] = []
    await _during(beside, lambda: tasks.append(asyncio.create_task(left_running())))
    beside.record_latency_added()
    stamped.set()
    await asyncio.gather(*tasks)
    beside.record_latency_added()

    assert _runs(request)[0].get("latency_added") is None


class _Clock:
    """Moves only when the test says so: inside a guardrail step for work that holds the event loop, or from another
    task while the guardrail waits on its vendor."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


async def _timed(beside: CallBeside, guardrail: Callable[[], Awaitable[None]], clock: _Clock | None = None) -> None:
    async def hook() -> None:
        run: Final = GuardrailRun.beside_a_call(_SHIPPED)
        assert run is not None
        await (run.timed(guardrail()) if clock is None else GuardrailRun(beside, clock).timed(guardrail()))

    await beside.start_during(hook())


async def _vendor_reply(clock: _Clock, seconds: float) -> None:
    replied: Final = asyncio.Event()

    def reply() -> None:
        clock.now += seconds
        replied.set()

    _ = asyncio.get_running_loop().call_soon(reply)
    await replied.wait()


@pytest.mark.asyncio
async def test_a_run_that_never_yields_counts_its_whole_run() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()

    async def guardrail() -> None:
        _log(request, GuardrailEventHooks.during_call, _CALL_END - 1.0, duration=0.8)

    await _timed(beside, guardrail)
    beside.record_latency_added()

    assert _runs(request)[0]["latency_added"] == 0.8


@pytest.mark.asyncio
async def test_a_run_that_pauses_then_holds_the_loop_counts_the_time_it_held_it() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(_CALL_END - 2.0)

    async def guardrail() -> None:
        started: Final = clock.now
        await _vendor_reply(clock, 0.5)
        clock.now += 0.25
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=started, duration=0.75)

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert _runs(request)[0]["latency_added"] == 0.25


@pytest.mark.asyncio
async def test_a_run_that_only_waits_on_its_vendor_counts_nothing() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(_CALL_END - 2.0)

    async def guardrail() -> None:
        started: Final = clock.now
        await _vendor_reply(clock, 0.5)
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=started, duration=0.5)

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert _runs(request)[0]["latency_added"] == 0.0


class _SocketFuture(asyncio.Future[None]):
    """The kind of future uvloop hands back while a socket read or write waits."""


async def _socket_reply(clock: _Clock, seconds: float) -> None:
    sent: Final = _SocketFuture()

    def reply() -> None:
        clock.now += seconds
        sent.set_result(None)

    _ = asyncio.get_running_loop().call_soon(reply)
    await sent


@pytest.mark.asyncio
async def test_a_run_waiting_on_a_socket_future_of_its_event_loop_counts_nothing() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(_CALL_END - 2.0)

    async def guardrail() -> None:
        started: Final = clock.now
        await _socket_reply(clock, 0.5)
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=started, duration=0.5)

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert _runs(request)[0]["latency_added"] == 0.0


@pytest.mark.asyncio
async def test_each_record_of_one_run_counts_only_the_loop_time_inside_it() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(_CALL_END - 4.0)

    async def guardrail() -> None:
        document_started: Final = clock.now
        clock.now += 0.25
        await _vendor_reply(clock, 0.5)
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=document_started, duration=0.75)
        text_started: Final = clock.now
        await _vendor_reply(clock, 0.5)
        clock.now += 0.125
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=text_started, duration=0.625)

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert [run["latency_added"] for run in _runs(request)] == [0.25, 0.125]


@pytest.mark.asyncio
async def test_a_run_that_outlasts_the_call_counts_the_wait_when_it_held_the_loop_less() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(_CALL_END - 1.0)

    async def guardrail() -> None:
        started: Final = clock.now
        await _vendor_reply(clock, 1.375)
        clock.now += 0.125
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=started, duration=1.5)

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert _runs(request)[0]["latency_added"] == 0.5


async def _hold_the_loop(clock: _Clock, seconds: float) -> None:
    clock.now += seconds


async def _gathered(clock: _Clock) -> None:
    await asyncio.gather(_hold_the_loop(clock, 0.5))


async def _awaited_task(clock: _Clock) -> None:
    await asyncio.create_task(_hold_the_loop(clock, 0.5))


@pytest.mark.asyncio
@pytest.mark.parametrize("hand_off", [_gathered, _awaited_task], ids=["gathered tasks", "a task it awaits"])
async def test_a_run_that_hands_its_work_to_other_tasks_counts_its_whole_run(
    hand_off: Callable[[_Clock], Awaitable[None]],
) -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(_CALL_END - 1.0)

    async def guardrail() -> None:
        started: Final = clock.now
        await hand_off(clock)
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=started, duration=0.5)

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert _runs(request)[0]["latency_added"] is None


@pytest.mark.asyncio
async def test_stamping_a_record_never_changes_which_fields_it_has_once_logged() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(_CALL_END - 1.0)
    fields_when_logged: Final[list[frozenset[str]]] = []

    async def guardrail() -> None:
        started: Final = clock.now
        await _vendor_reply(clock, 1.25)
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=started, duration=1.25)
        fields_when_logged.append(frozenset(_runs(request)[0]))

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert _runs(request)[0]["latency_added"] == 0.25
    assert fields_when_logged == [frozenset(_runs(request)[0])]


@pytest.mark.asyncio
async def test_a_run_that_holds_the_loop_before_the_call_ends_and_outlasts_it_counts_both() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(_CALL_END - 1.375)

    async def guardrail() -> None:
        started: Final = clock.now
        clock.now += 0.375
        await _vendor_reply(clock, 1.625)
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=started, duration=2.0)

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert _runs(request)[0]["latency_added"] == 1.0


@pytest.mark.asyncio
async def test_the_first_record_of_a_run_counts_the_loop_time_its_run_held_before_it_started() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(_CALL_END - 2.0)

    async def guardrail() -> None:
        clock.now += 0.25
        scan_started: Final = clock.now
        clock.now += 0.125
        await _vendor_reply(clock, 0.5)
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=scan_started, duration=0.625)

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert _runs(request)[0]["latency_added"] == 0.375


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_starts", "added"),
    [(_CALL_END - 2.0, 0.25), (_CALL_END - 0.5, 0.25)],
    ids=["before the call ends", "past the call's end"],
)
async def test_the_last_record_of_a_run_counts_the_work_its_run_did_after_that_record_ended(
    run_starts: float, added: float
) -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(run_starts)

    async def guardrail() -> None:
        await _vendor_reply(clock, 0.5)
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=run_starts, duration=0.5)
        clock.now += 0.25

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert _runs(request)[0]["latency_added"] == added


@pytest.mark.asyncio
async def test_a_record_of_a_run_counts_the_work_its_run_did_until_the_next_record_started() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(_CALL_END - 4.0)

    async def guardrail() -> None:
        first_started: Final = clock.now
        await _vendor_reply(clock, 0.5)
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=first_started, duration=0.5)
        clock.now += 0.125
        second_started: Final = clock.now
        await _vendor_reply(clock, 0.5)
        _log(request, GuardrailEventHooks.during_call, clock.now, start_time=second_started, duration=0.5)

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert [run["latency_added"] for run in _runs(request)] == [0.125, 0.0]


@pytest.mark.asyncio
async def test_each_of_many_records_of_one_run_counts_its_work_from_its_start_until_the_next_record_starts() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    clock: Final = _Clock(_CALL_END - 1000.0)

    async def guardrail() -> None:
        for _ in range(200):
            started = clock.now
            await _vendor_reply(clock, 0.5)
            clock.now += 0.125
            _log(request, GuardrailEventHooks.during_call, clock.now, start_time=started, duration=0.625)
            clock.now += 0.25

    await _timed(beside, guardrail, clock)
    beside.record_latency_added()

    assert [run["latency_added"] for run in _runs(request)] == [0.375] * 200


@pytest.mark.asyncio
async def test_a_run_that_never_yields_and_logs_no_duration_is_left_unstamped() -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()

    async def guardrail() -> None:
        _log(request, GuardrailEventHooks.during_call, _CALL_END - 1.0)

    await _timed(beside, guardrail)
    beside.record_latency_added()

    assert _runs(request)[0]["latency_added"] is None


@pytest.mark.asyncio
async def test_a_timed_run_returns_what_the_guardrail_returns_and_raises_what_it_raises() -> None:
    beside: Final = CallBeside()
    outcomes: Final[list[object]] = []

    async def answers() -> str:
        await asyncio.sleep(0)
        return "checked"

    async def refuses() -> None:
        await asyncio.sleep(0)
        raise ValueError("blocked by the guardrail")

    async def hook() -> None:
        run: Final = GuardrailRun.beside_a_call(_SHIPPED)
        assert run is not None
        outcomes.append(await run.timed(answers()))
        with pytest.raises(ValueError, match="blocked by the guardrail"):
            await GuardrailRun(beside).timed(refuses())

    await beside.start_during(hook())

    assert outcomes == ["checked"]


@types.coroutine
def _generator_hook() -> Generator[None, None, str]:
    yield
    return "checked"


@pytest.mark.asyncio
async def test_a_hook_that_is_not_a_native_coroutine_runs_untimed() -> None:
    beside: Final = CallBeside()
    outcomes: Final[list[object]] = []

    async def hook() -> None:
        outcomes.append(await GuardrailRun(beside).timed(_generator_hook()))

    await beside.start_during(hook())

    assert outcomes == ["checked"]


@pytest.mark.asyncio
async def test_a_timed_run_is_cancelled_with_the_task_running_it() -> None:
    beside: Final = CallBeside()
    started: Final = asyncio.Event()

    async def waits() -> None:
        started.set()
        await asyncio.Event().wait()

    async def hook() -> None:
        await GuardrailRun(beside).timed(waits())

    task: Final = beside.start_during(hook())
    await started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


class _GuardrailOfYourOwn(CustomGuardrail):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guardrail",
    [
        _GuardrailOfYourOwn(guardrail_name="mine"),
        CustomCodeGuardrail(
            custom_code="def apply_guardrail(inputs, request_data, input_type):\n    return allow()\n",
            guardrail_name="code",
        ),
    ],
    ids=["a guardrail class of your own", "custom code"],
)
async def test_a_guardrail_whose_work_may_run_in_tasks_of_its_own_counts_its_whole_run(
    guardrail: CustomGuardrail,
) -> None:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()

    async def checks() -> None:
        await asyncio.sleep(0)
        _log(request, GuardrailEventHooks.during_call, _CALL_END + 0.25, duration=1.5)

    async def hook() -> None:
        run: Final = GuardrailRun.beside_a_call(guardrail)
        await (checks() if run is None else run.timed(checks()))

    await beside.start_during(hook())
    beside.record_latency_added()

    assert "latency_added" not in _runs(request)[0]


def test_a_guardrail_run_outside_a_during_hook_task_is_not_timed() -> None:
    assert GuardrailRun.beside_a_call(_SHIPPED) is None


@pytest.mark.asyncio
async def test_the_watched_call_marks_when_it_ended() -> None:
    beside: Final = CallBeside()
    release: Final = asyncio.Event()
    call: Final = beside.watch(asyncio.create_task(release.wait()))
    assert beside.ended_at is None

    release.set()
    await asyncio.gather(call)

    assert beside.ended_at is not None


async def _stamped_and_a_copy_taken_before() -> tuple[dict[str, object], dict[str, object]]:
    request: Final[dict[str, object]] = {}
    beside: Final = _ended_call()
    await _during(beside, lambda: _log(request, GuardrailEventHooks.during_call, _CALL_END + 0.375, duration=1.625))
    copied: Final = copy.deepcopy(request)
    beside.record_latency_added()
    (stamped,) = _runs(request)
    (copied_run,) = _runs(copied)
    return stamped, copied_run


@pytest.mark.asyncio
async def test_a_copy_a_fallback_took_before_the_run_was_stamped_is_the_same_run() -> None:
    stamped, copied = await _stamped_and_a_copy_taken_before()
    other_run: Final = {**copied, "end_time": _CALL_END + 0.5}

    assert (stamped["latency_added"], copied["latency_added"]) == (0.375, None)
    assert distinct_guardrail_entries((stamped, copied, other_run)) == (stamped, other_run)
    assert new_guardrail_entries((stamped,), (copied, other_run)) == (other_run,)
    assert new_guardrail_entries((copied,), (stamped,)) == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", ["copy logged first", "stamped logged first", "both synced"])
async def test_the_logged_call_keeps_one_stamped_record_of_a_run_and_its_copy(sync: str) -> None:
    stamped, copied = await _stamped_and_a_copy_taken_before()
    logged, synced = {
        "copy logged first": ([copied], [stamped]),
        "stamped logged first": ([stamped], [copied]),
        "both synced": ([stamped], [stamped, copied]),
    }[sync]

    _append_slg_to_litellm_params({"metadata": {"standard_logging_guardrail_information": logged}}, synced)

    assert len(logged) == 1
    assert logged[0] is stamped
