import json
from pathlib import Path
from typing import Final

from litellm.integrations.custom_logger_v3.contract import Activation, CapabilityKind, FailPolicy, Hook, Record, Surface
from litellm.integrations.custom_logger_v3.keys import HookValueKey, OutputKey, RecordKey, SurfaceKey
from litellm.integrations.custom_logger_v3.manifest import (
    CapabilityDecl,
    Grant,
    Grants,
    Manifest,
    OutputDecl,
    Selection,
    Subscription,
    grants_to_wire,
    manifest_to_wire,
)

FIXTURE: Final = Path(__file__).parents[4] / "litellm/rust/crates/callbacks-v3/tests/fixtures/manifest_wire.json"

MANIFEST: Final = Manifest(
    selection=Selection("budgets", Activation.required),
    subscriptions=(
        Subscription(
            hook=Hook.pre_call,
            handler="reserve",
            reads=(SurfaceKey(Surface.request_params), RecordKey(Record.key_limits), OutputKey("auth", "tier")),
            writes=(SurfaceKey(Surface.metadata), OutputKey("budgets", "reservation")),
            may_abort=True,
        ),
        Subscription(hook=Hook.stream_chunk, handler="redact", reads=None, writes=(HookValueKey("stream_chunk"),)),
        Subscription(
            hook=Hook.post_call,
            handler="settle",
            reads=(HookValueKey("call_result"),),
            writes=(),
            awaited=True,
        ),
    ),
    outputs=(OutputDecl("reservation", "BudgetReservation"),),
    capabilities=(
        CapabilityDecl(CapabilityKind.counters, "counters", "team_daily", FailPolicy.fail_closed, 50),
        CapabilityDecl(CapabilityKind.http, "billing", None, FailPolicy.fail_open, 200, ("billing.internal",)),
    ),
)
GRANTS: Final = Grants(
    (Grant("budgets", CapabilityKind.counters, "team_daily"), Grant("budgets", CapabilityKind.http, None))
)


def test_the_manifest_and_grants_serialize_to_the_json_the_rust_planner_reads():
    pinned: Final = json.loads(FIXTURE.read_text())
    assert json.loads(manifest_to_wire(MANIFEST)) == pinned["manifest"]
    assert json.loads(grants_to_wire(GRANTS)) == pinned["grants"]
