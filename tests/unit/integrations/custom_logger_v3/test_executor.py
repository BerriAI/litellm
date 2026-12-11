import asyncio
from collections.abc import Mapping
from types import MappingProxyType

import pytest

from litellm.integrations.custom_logger_v3.authoring import CallbackV3, hook
from litellm.integrations.custom_logger_v3.capabilities import (
    BoundCapabilities,
    CapabilityBackends,
    CapabilityHost,
    Counters,
    InMemoryCounterBackend,
    InMemoryKvBackend,
    InMemoryStore,
)
from litellm.integrations.custom_logger_v3.contract import FailPolicy, Hook, Surface
from litellm.integrations.custom_logger_v3.executor import Participant, run_hook
from litellm.integrations.custom_logger_v3.keys import OutputKey, SurfaceKey
from litellm.integrations.custom_logger_v3.manifest import OutputDecl
from litellm.integrations.custom_logger_v3.outcomes import Abort, Ask, Patch
from litellm.integrations.custom_logger_v3.plan import HookPlan
from litellm.integrations.custom_logger_v3.view import MappingSource, View

MESSAGES = SurfaceKey(Surface.request_messages)
METADATA = SurfaceKey(Surface.metadata)
SOURCE = MappingSource(
    MappingProxyType({MESSAGES: ({"role": "user", "content": "hi"},), METADATA: MappingProxyType({"tier": "free"})})
)


def _host() -> CapabilityHost:
    store = InMemoryStore()
    return CapabilityHost(CapabilityBackends(counters=InMemoryCounterBackend(store), kv=InMemoryKvBackend(store)))


def _participants(*callbacks: CallbackV3) -> Mapping[int, Participant]:
    return {
        position: participant
        for position, callback in enumerate(callbacks)
        if (participant := callback.participant(Hook.pre_call)) is not None
    }


async def _counter(host: CapabilityHost, callback: str, key: str) -> object:
    capability_round = host.round()
    caps = capability_round.bind(callback, {"counters": Counters().decl("counters")})
    read = caps.counters.get_many((key,))
    await capability_round.flush()
    return read.outcome


class Steps(CallbackV3):
    def __init__(self) -> None:
        self.steps: list[str] = []


class TwoRounds(Steps):
    name = "two_rounds"
    counters = Counters()
    outputs = (OutputDecl("total", "tuple"),)

    @hook("pre_call", writes=("two_rounds.total",))
    def first(self, view: View, caps: BoundCapabilities) -> Ask:
        self.steps.append("ask")
        return Ask(caps.counters.incr("hits", 5))

    @first.decide
    async def then(self, view: View, caps: BoundCapabilities, asked: Ask) -> Ask | Patch:
        self.steps.append("decide")
        if asked.state == "read":
            return Patch().set(OutputKey("two_rounds", "total"), asked.outcomes[0])
        return Ask(caps.counters.get_many(("hits",)), state="read")


class OneRound(Steps):
    name = "one_round"
    counters = Counters()

    @hook("pre_call", writes=("one_round.done",))
    def first(self, view: View, caps: BoundCapabilities) -> Ask:
        self.steps.append("ask")
        return Ask(caps.counters.incr("hits"))

    @first.decide
    def then(self, view: View, caps: BoundCapabilities, asked: Ask) -> None:
        self.steps.append("decide")


class AsksForever(CallbackV3):
    name = "forever"
    counters = Counters()

    @hook("pre_call", writes=("forever.done",))
    def first(self, view: View, caps: BoundCapabilities) -> Ask:
        return Ask(caps.counters.incr("hits"))

    @first.decide
    def again(self, view: View, caps: BoundCapabilities, asked: Ask) -> Ask:
        return Ask(caps.counters.incr("hits"))


async def test_a_handler_finishes_after_two_capability_rounds_with_the_second_rounds_results():
    callback = TwoRounds()

    outcome = await run_hook(
        Hook.pre_call, HookPlan(writer_stages=((0,),)), _participants(callback), SOURCE, _host(), max_rounds=2
    )

    assert outcome.terminal is None
    assert outcome.outputs == {OutputKey("two_rounds", "total"): (5,)}
    assert callback.steps == ["ask", "decide", "decide"]


async def test_only_the_handler_that_asks_again_runs_another_round():
    twice, once = TwoRounds(), OneRound()

    outcome = await run_hook(
        Hook.pre_call, HookPlan(writer_stages=((0, 1),)), _participants(twice, once), SOURCE, _host()
    )

    assert outcome.terminal is None
    assert twice.steps == ["ask", "decide", "decide"]
    assert once.steps == ["ask", "decide"]


async def test_a_handler_asking_past_max_rounds_fails_closed():
    outcome = await run_hook(
        Hook.pre_call, HookPlan(writer_stages=((0,),)), _participants(AsksForever()), SOURCE, _host(), max_rounds=3
    )

    assert isinstance(outcome.terminal, Abort)
    assert outcome.terminal.status == 500
    assert "more than 3 capability rounds" in outcome.terminal.message


class Reserver(CallbackV3):
    counters = Counters()

    @hook("pre_call")
    def reserve(self, view: View, caps: BoundCapabilities) -> Ask:
        return Ask(caps.counters.reserve("slot", 1, 10))

    @reserve.decide
    def reserved(self, view: View, caps: BoundCapabilities, asked: Ask) -> None:
        return None


class EarlyReserver(Reserver):
    name = "early"


class PeerReserver(Reserver):
    name = "peer"


class Blocker(CallbackV3):
    name = "blocker"

    @hook("pre_call", may_abort=True)
    async def check(self, view: View, caps: BoundCapabilities) -> Abort:
        return Abort(status=429, message="over budget")


async def test_an_abort_releases_reservations_of_its_stage_peers_but_keeps_earlier_stages():
    host = _host()
    plan = HookPlan(writer_stages=((0,), (1, 2)))

    outcome = await run_hook(
        Hook.pre_call, plan, _participants(EarlyReserver(), PeerReserver(), Blocker()), SOURCE, host
    )

    assert outcome.terminal == Abort(status=429, message="over budget")
    assert await _counter(host, "early", "slot") == (1,)
    assert await _counter(host, "peer", "slot") == (0,)


async def test_reservations_are_kept_when_no_handler_aborts():
    host = _host()

    outcome = await run_hook(
        Hook.pre_call, HookPlan(writer_stages=((0, 1),)), _participants(EarlyReserver(), PeerReserver()), SOURCE, host
    )

    assert outcome.terminal is None
    assert await _counter(host, "peer", "slot") == (1,)
    assert tuple(reservation.callback for reservation in outcome.reservations) == ("early", "peer")


class SetsTier(CallbackV3):
    name = "sets_tier"

    @hook("pre_call", reads=(), writes=("metadata",))
    def tier(self, view: View, caps: BoundCapabilities) -> Patch:
        return Patch().merge(METADATA, {"tier": "gold"})


class SeesTierEarly(CallbackV3):
    name = "early_reader"

    @hook("pre_call", reads=("metadata",), writes=("early_reader.seen",))
    def see(self, view: View, caps: BoundCapabilities) -> Patch:
        return Patch().set(OutputKey("early_reader", "seen"), view[METADATA])


class SeesTierLate(CallbackV3):
    name = "late_reader"

    @hook("pre_call", reads=("metadata",), writes=("late_reader.seen",))
    def see(self, view: View, caps: BoundCapabilities) -> Patch:
        return Patch().set(OutputKey("late_reader", "seen"), view[METADATA])


async def test_a_stage_patch_is_hidden_from_its_peers_and_visible_to_the_next_stage():
    plan = HookPlan(writer_stages=((0, 1), (2,)))

    outcome = await run_hook(
        Hook.pre_call, plan, _participants(SetsTier(), SeesTierEarly(), SeesTierLate()), SOURCE, _host()
    )

    assert outcome.changed[OutputKey("early_reader", "seen")] == {"tier": "free"}
    assert outcome.changed[OutputKey("late_reader", "seen")] == {"tier": "gold"}
    assert outcome.changed[METADATA] == {"tier": "gold"}


class ReadsDeclared(CallbackV3):
    name = "declared"

    @hook("pre_call", reads=("metadata",), writes=("declared.seen",))
    def see(self, view: View, caps: BoundCapabilities) -> Patch:
        return Patch().set(OutputKey("declared", "seen"), view[METADATA])


class ReadsLazily(CallbackV3):
    name = "lazy"

    @hook("pre_call", writes=("lazy.seen",))
    def see(self, view: View, caps: BoundCapabilities) -> Patch:
        return Patch().set(OutputKey("lazy", "seen"), view[METADATA])


class ReadsUndeclared(CallbackV3):
    name = "undeclared"

    @hook("pre_call", reads=("request.messages",), writes=("undeclared.seen",))
    def see(self, view: View, caps: BoundCapabilities) -> Patch:
        return Patch().set(OutputKey("undeclared", "seen"), view[METADATA])


@pytest.mark.parametrize("callback", [ReadsDeclared(), ReadsLazily()], ids=["declared", "lazy"])
async def test_declared_and_lazy_reads_see_the_value(callback: CallbackV3):
    outcome = await run_hook(Hook.pre_call, HookPlan(writer_stages=((0,),)), _participants(callback), SOURCE, _host())

    assert outcome.changed[OutputKey(callback.name, "seen")] == {"tier": "free"}


async def test_an_undeclared_read_fails_the_handler_at_run_time():
    outcome = await run_hook(
        Hook.pre_call, HookPlan(writer_stages=((0,),)), _participants(ReadsUndeclared()), SOURCE, _host()
    )

    assert isinstance(outcome.terminal, Abort)
    assert "without declaring it" in outcome.terminal.message
    assert outcome.changed == {}


class PatchesUndeclared(CallbackV3):
    name = "sneaky"

    @hook("pre_call", writes=("metadata",))
    def rewrite(self, view: View, caps: BoundCapabilities) -> Patch:
        return Patch().set(MESSAGES, ())


async def test_a_patch_outside_declared_writes_is_rejected():
    outcome = await run_hook(
        Hook.pre_call, HookPlan(writer_stages=((0,),)), _participants(PatchesUndeclared()), SOURCE, _host()
    )

    assert isinstance(outcome.terminal, Abort)
    assert "outside its declared writes" in outcome.terminal.message
    assert MESSAGES not in outcome.changed


class AbortsWithoutDeclaring(CallbackV3):
    name = "rogue"

    @hook("pre_call", writes=("metadata",))
    def rewrite(self, view: View, caps: BoundCapabilities) -> Abort:
        return Abort(status=418, message="no")


async def test_an_outcome_without_may_abort_is_a_contract_violation():
    outcome = await run_hook(
        Hook.pre_call, HookPlan(writer_stages=((0,),)), _participants(AbortsWithoutDeclaring()), SOURCE, _host()
    )

    assert isinstance(outcome.terminal, Abort)
    assert outcome.terminal.status == 500
    assert "without may_abort" in outcome.terminal.message


def _raising(policy: FailPolicy) -> CallbackV3:
    class Raises(CallbackV3):
        name = "raises"

        @hook("pre_call", writes=("metadata",), fail_policy=policy)
        async def explode(self, view: View, caps: BoundCapabilities) -> Patch:
            raise RuntimeError("boom")

    return Raises()


async def test_a_fail_closed_handler_exception_aborts_the_call():
    outcome = await run_hook(
        Hook.pre_call,
        HookPlan(writer_stages=((0,), (1,))),
        _participants(_raising(FailPolicy.fail_closed), SetsTier()),
        SOURCE,
        _host(),
    )

    assert isinstance(outcome.terminal, Abort)
    assert outcome.terminal.status == 500
    assert "boom" in outcome.terminal.message
    assert METADATA not in outcome.changed


async def test_a_fail_open_handler_exception_is_recorded_and_the_call_continues():
    outcome = await run_hook(
        Hook.pre_call,
        HookPlan(writer_stages=((0,), (1,))),
        _participants(_raising(FailPolicy.fail_open), SetsTier()),
        SOURCE,
        _host(),
    )

    assert outcome.terminal is None
    assert tuple(failure.callback for failure in outcome.failures) == ("raises",)
    assert outcome.changed[METADATA] == {"tier": "gold"}


class OffPathRecorder(Steps):
    name = "recorder"

    @hook("pre_call", reads=("metadata",))
    async def record(self, view: View, caps: BoundCapabilities) -> None:
        self.steps.append(str(view[METADATA]))


async def test_off_path_readers_run_in_the_background_on_the_final_values():
    recorder = OffPathRecorder()
    plan = HookPlan(writer_stages=((0,),), off_path=(1,))

    outcome = await run_hook(Hook.pre_call, plan, _participants(SetsTier(), recorder), SOURCE, _host())
    await asyncio.gather(*outcome.background)

    assert recorder.steps == [str({"tier": "gold"})]
