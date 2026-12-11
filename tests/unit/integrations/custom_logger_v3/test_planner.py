from typing import Final

import pytest

from litellm.integrations.custom_logger_v3.contract import CapabilityKind, FailPolicy, Hook, Surface
from litellm.integrations.custom_logger_v3.keys import Key, SurfaceKey
from litellm.integrations.custom_logger_v3.manifest import (
    CapabilityDecl,
    Grants,
    Manifest,
    Selection,
    Subscription,
)
from litellm.integrations.custom_logger_v3.plan import HookPlan
from litellm.integrations.custom_logger_v3.planner import InvalidManifest, PlanSet, plan_callbacks

MESSAGES: Final = SurfaceKey(Surface.request_messages)


def _callback(name: str, *, writes: tuple[Key, ...] = (), may_abort: bool = False) -> Manifest:
    subscription: Final = Subscription(
        hook=Hook.pre_call,
        handler="check",
        reads=(),
        writes=writes,
        may_abort=may_abort,
        parallel=may_abort and not writes,
    )
    return Manifest(selection=Selection(name), subscriptions=(subscription,))


def _pre_call(manifests: tuple[Manifest, ...]) -> HookPlan:
    planned: Final = plan_callbacks(manifests, Grants())
    assert isinstance(planned, PlanSet), planned
    return planned.plans[Hook.pre_call]


def test_validators_share_one_stage_after_the_writers_wherever_they_are_listed():
    plan: Final = _pre_call(
        (
            _callback("first_guard", may_abort=True),
            _callback("redactor", writes=(MESSAGES,)),
            _callback("second_guard", may_abort=True),
        )
    )
    assert plan == HookPlan(writer_stages=((1,),), validators=(0, 2))


def test_conflicting_writers_run_in_list_order():
    plan: Final = _pre_call(
        (
            _callback("redactor", writes=(MESSAGES,)),
            _callback("tagger", writes=(SurfaceKey(Surface.metadata),)),
            _callback("rewriter", writes=(MESSAGES,)),
        )
    )
    assert plan.writer_stages == ((0, 1), (2,))


def test_every_hook_is_planned_even_without_subscribers():
    planned: Final = plan_callbacks((_callback("redactor", writes=(MESSAGES,)),), Grants())
    assert isinstance(planned, PlanSet)
    assert set(planned.plans) == set(Hook)
    assert planned.plans[Hook.post_call] == HookPlan()


@pytest.mark.parametrize(
    "manifest",
    [
        pytest.param(
            Manifest(
                selection=Selection("limiter"),
                subscriptions=(Subscription(hook=Hook.pre_call, handler="check", reads=(), writes=()),),
                capabilities=(
                    CapabilityDecl(
                        kind=CapabilityKind.counters,
                        name="counters",
                        namespace="team_daily",
                        fail_policy=FailPolicy.fail_closed,
                        deadline_ms=50,
                    ),
                ),
            ),
            id="ungranted_capability",
        ),
        pytest.param(
            _callback("limiter", writes=(SurfaceKey(Surface.provider_response),)),
            id="read_only_surface_written",
        ),
    ],
)
def test_an_invalid_manifest_comes_back_as_a_value_naming_the_callback(manifest: Manifest):
    planned: Final = plan_callbacks((_callback("redactor", writes=(MESSAGES,)), manifest), Grants())
    assert isinstance(planned, InvalidManifest)
    assert "limiter" in planned.message
