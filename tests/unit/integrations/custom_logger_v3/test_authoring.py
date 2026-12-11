import pytest

from litellm.integrations.custom_logger_v3.authoring import CallbackV3, InvalidDeclarationError, hook
from litellm.integrations.custom_logger_v3.capabilities import BoundCapabilities, Counters, Kv
from litellm.integrations.custom_logger_v3.contract import CapabilityKind, FailPolicy, Hook, Surface
from litellm.integrations.custom_logger_v3.keys import OutputKey, SurfaceKey
from litellm.integrations.custom_logger_v3.manifest import CapabilityDecl, OutputDecl, Subscription
from litellm.integrations.custom_logger_v3.outcomes import Ask
from litellm.integrations.custom_logger_v3.view import View


class TeamBudget(CallbackV3):
    name = "team_budget"
    counters = Counters(namespace="team_daily", fail_policy=FailPolicy.fail_closed, deadline_ms=50)
    cache = Kv(fail_policy=FailPolicy.fail_open)
    outputs = (OutputDecl("reservation", "Reservation"),)

    @hook("pre_call", writes=("team_budget.reservation",), may_abort=True)
    def check(self, view: View, caps: BoundCapabilities) -> Ask:
        return Ask(caps.counters.reserve("team", 1, 10))

    @check.decide
    def check_decided(self, view: View, caps: BoundCapabilities, asked: Ask) -> None:
        return None

    @hook("post_call", reads=("response.body",), may_abort=True)
    async def validate(self, view: View, caps: BoundCapabilities) -> None:
        return None

    @hook("lifecycle_event", reads=())
    def observe(self, view: View, caps: BoundCapabilities) -> None:
        return None


def test_manifest_is_built_from_the_class_declarations():
    manifest = TeamBudget.manifest()

    assert manifest.selection.name == "team_budget"
    assert manifest.outputs == (OutputDecl("reservation", "Reservation"),)
    assert set(manifest.capabilities) == {
        CapabilityDecl(CapabilityKind.counters, "counters", "team_daily", FailPolicy.fail_closed, 50),
        Kv(fail_policy=FailPolicy.fail_open).decl("cache"),
    }
    assert set(manifest.subscriptions) == {
        Subscription(
            hook=Hook.pre_call,
            handler="check",
            reads=None,
            writes=(OutputKey("team_budget", "reservation"),),
            may_abort=True,
            parallel=False,
        ),
        Subscription(
            hook=Hook.post_call,
            handler="validate",
            reads=(SurfaceKey(Surface.response_body),),
            writes=(),
            may_abort=True,
            parallel=True,
        ),
        Subscription(hook=Hook.lifecycle_event, handler="observe", reads=(), writes=()),
    }


@pytest.mark.parametrize(
    ("hook_name", "policy"),
    [
        (Hook.pre_call, FailPolicy.fail_closed),
        (Hook.post_call, FailPolicy.fail_closed),
        (Hook.lifecycle_event, FailPolicy.fail_open),
    ],
    ids=["writer", "validator", "reader"],
)
def test_blocking_subscriptions_fail_closed_and_readers_fail_open_by_default(hook_name: Hook, policy: FailPolicy):
    participant = TeamBudget().participant(hook_name)

    assert participant is not None
    assert participant.fail_policy is policy


def test_a_decide_step_is_attached_to_its_ask_step():
    participant = TeamBudget().participant(Hook.pre_call)

    assert participant is not None
    assert participant.decide is not None
    assert TeamBudget().participant(Hook.list_models) is None


def test_a_participant_may_read_its_declared_reads_and_own_writes():
    participant = TeamBudget().participant(Hook.post_call)

    assert participant is not None
    assert participant.readable == frozenset({SurfaceKey(Surface.response_body)})


def test_a_subclass_override_replaces_the_inherited_handler():
    class Stricter(TeamBudget):
        name = "stricter"

        @hook("pre_call", writes=("metadata",))
        def check(self, view: View, caps: BoundCapabilities) -> None:
            return None

    pre_call = next(sub for sub in Stricter.manifest().subscriptions if sub.hook is Hook.pre_call)

    assert pre_call.writes == (SurfaceKey(Surface.metadata),)


def test_two_handlers_for_one_hook_are_rejected():
    with pytest.raises(InvalidDeclarationError, match="more than one handler for pre_call"):

        class Twice(CallbackV3):
            @hook("pre_call")
            def first(self, view: View, caps: BoundCapabilities) -> None:
                return None

            @hook("pre_call")
            def second(self, view: View, caps: BoundCapabilities) -> None:
                return None


def test_an_unknown_key_is_rejected_at_declaration():
    with pytest.raises(InvalidDeclarationError, match="not a v3 key"):
        _ = hook("pre_call", writes=("no_such_key",))
