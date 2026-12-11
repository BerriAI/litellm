from litellm.integrations.custom_logger_v3.capabilities import CapabilityFailed, Pending
from litellm.integrations.custom_logger_v3.contract import Surface
from litellm.integrations.custom_logger_v3.keys import OutputKey, SurfaceKey
from litellm.integrations.custom_logger_v3.outcomes import Ask, MergeValue, Patch, SetValue

METADATA = SurfaceKey(Surface.metadata)
SEEN = OutputKey("guard", "seen")


def test_patch_builders_return_a_new_patch_and_leave_the_original_unchanged():
    base = Patch().set(SEEN, 1)

    extended = base.merge(METADATA, {"tier": "gold"})

    assert base.ops == (SetValue(SEEN, 1),)
    assert extended.ops == (SetValue(SEEN, 1), MergeValue(METADATA, {"tier": "gold"}))
    assert extended.keys == frozenset({SEEN, METADATA})


def test_merge_entries_are_frozen_at_build_time():
    entries = {"tier": "gold"}

    patch = Patch().merge(METADATA, entries)
    entries["tier"] = "free"

    assert patch.ops == (MergeValue(METADATA, {"tier": "gold"}),)


def test_ask_exposes_each_pending_outcome_in_order():
    first, second = Pending[int](), Pending[int]()
    _ = first.resolve(3)
    _ = second.resolve(CapabilityFailed(reason="down"))

    asked = Ask(first, second, state="step")

    assert asked.outcomes == (3, CapabilityFailed(reason="down"))
    assert asked.state == "step"
