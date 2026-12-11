from typing import Final

from litellm.integrations.custom_logger_v3.capabilities import CapabilityFailed, CapabilityHost, Kv
from tests.unit.integrations.custom_logger_v3.capabilities.conftest import FakeClock, bind, memory_backends

STATE: Final = {"state": Kv()}


async def test_set_then_get_and_get_many_report_missing_keys_as_none(host: CapabilityHost) -> None:
    write_round: Final = host.round()
    written: Final = bind(write_round, "router", STATE).state.set("model", "gpt")
    await write_round.flush()

    read_round: Final = host.round()
    caps: Final = bind(read_round, "router", STATE)
    single: Final = caps.state.get("model")
    many: Final = caps.state.get_many(["model", "missing"])
    empty: Final = caps.state.get_many([])
    await read_round.flush()

    assert (written.outcome, single.outcome, many.outcome, empty.outcome) == (None, "gpt", ("gpt", None), ())


async def test_a_set_and_a_get_queued_in_the_same_round_apply_in_queue_order(host: CapabilityHost) -> None:
    round_: Final = host.round()
    caps: Final = bind(round_, "router", STATE)
    caps.state.set("model", "first")
    caps.state.set("model", "second")
    read: Final = caps.state.get("model")
    await round_.flush()

    assert read.outcome == "second"


async def test_an_op_is_unresolved_until_its_round_flushes(host: CapabilityHost) -> None:
    round_: Final = host.round()
    read: Final = bind(round_, "router", STATE).state.get("model")

    assert read.outcome == CapabilityFailed(reason="unresolved", timed_out=False)
    await round_.flush()
    assert read.outcome is None


async def test_set_with_ttl_expires_the_value(clock: FakeClock) -> None:
    host: Final = CapabilityHost(memory_backends(clock), clock=clock)
    write_round: Final = host.round()
    bind(write_round, "router", STATE).state.set("model", "gpt", ttl_s=10)
    await write_round.flush()

    async def read() -> str | None | CapabilityFailed:
        round_: Final = host.round()
        pending: Final = bind(round_, "router", STATE).state.get("model")
        await round_.flush()
        return pending.outcome

    clock.advance(9)
    assert await read() == "gpt"
    clock.advance(1)
    assert await read() is None
