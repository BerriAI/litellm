import dataclasses
import json
from functools import reduce
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from litellm.proxy.agent_endpoints.agent_snapshot import (
    MAX_NESTING_DEPTH,
    AgentSnapshot,
    canonical_json_bytes,
    same_configuration,
)

JSON_VALUES: Final = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False) | st.text(),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(), inner, max_size=3),
    max_leaves=8,
)
SNAPSHOTS: Final = st.builds(
    AgentSnapshot,
    agent_name=st.text(),
    agent_card_params=st.none() | st.dictionaries(st.text(), JSON_VALUES, max_size=3),
    litellm_params=st.none() | st.dictionaries(st.text(), JSON_VALUES, max_size=3),
    static_headers=st.none() | st.dictionaries(st.text(), st.text(), max_size=3),
    extra_headers=st.none() | st.lists(st.text(), max_size=3),
    enabled=st.booleans(),
    tpm_limit=st.none() | st.integers(),
)


@given(SNAPSHOTS)
def test_key_order_never_changes_the_canonical_form(snapshot: AgentSnapshot) -> None:
    reordered: Final = dict(reversed(json.loads(canonical_json_bytes(snapshot)).items()))
    assert canonical_json_bytes(AgentSnapshot.from_mapping(reordered)) == canonical_json_bytes(snapshot)


def test_the_canonical_form_is_compact_sorted_utf8() -> None:
    snapshot: Final = AgentSnapshot("café", litellm_params={"z": 1, "a": {"d": 1.0, "b": [0, "", None, True]}})
    assert canonical_json_bytes(snapshot).decode() == (
        '{"agent_card_params":null,"agent_name":"café","enabled":true,"execution_mode":"autonomous",'
        '"extra_headers":null,"kill_switch":null,"litellm_params":{"a":{"b":[0,"",null,true],"d":1.0},"z":1},'
        '"rpm_limit":null,"session_rpm_limit":null,"session_tpm_limit":null,"static_headers":null,"tpm_limit":null}'
    )


@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        ({"litellm_params": {"a": 1}}, {"litellm_params": {"a": 1}}, True),
        ({"litellm_params": {"a": 1}}, {"litellm_params": {"a": True}}, False),
        ({"litellm_params": {"a": 1}}, {"litellm_params": {"a": 1.0}}, False),
        ({"static_headers": {}, "extra_headers": []}, {"static_headers": None, "extra_headers": None}, True),
    ],
)
def test_configurations_compare_by_json_type_and_ignore_empty_headers(
    left: dict[str, object], right: dict[str, object], same: bool
) -> None:
    pair: Final = tuple(AgentSnapshot.from_mapping({"agent_name": "a", **given}) for given in (left, right))
    assert same_configuration(*pair) is same
    assert (pair[0] == pair[1]) is same
    assert (len(set(pair)) == 1) is same


def test_a_snapshot_rejects_a_numeric_enabled_flag_even_when_constructed_directly() -> None:
    with pytest.raises(TypeError, match="enabled"):
        AgentSnapshot("a", enabled=1)  # pyright: ignore[reportArgumentType]  # invalid input under test


def test_a_snapshot_cannot_be_changed_through_itself_or_its_source() -> None:
    items: Final = ["one", {"inner": "original"}]
    headers: Final = {"x-custom": "initial"}
    snapshot: Final = AgentSnapshot.from_mapping(
        {"agent_name": "a", "litellm_params": {"items": items}, "static_headers": headers}
    )
    items.append("late")
    headers["x-custom"] = "late"
    assert snapshot.litellm_params == {"items": ("one", {"inner": "original"})}
    assert snapshot.static_headers == {"x-custom": "initial"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(snapshot, "agent_name", "other")
    frozen: Final = snapshot.static_headers or {}
    with pytest.raises(TypeError):
        frozen["x-custom"] = "changed"  # pyright: ignore[reportIndexIssue]  # the write under test


@pytest.mark.parametrize(
    "columns",
    [
        {},
        {"agent_name": 3},
        {"agent_name": "a", "enabled": 1},
        {"agent_name": "a", "tpm_limit": True},
        {"agent_name": "a", "session_rpm_limit": False},
        {"agent_name": "a", "litellm_params": {"bad": float("nan")}},
        {"agent_name": "a", "litellm_params": {"bad": float("inf")}},
        {"agent_name": "a", "litellm_params": ["not a mapping"]},
        {"agent_name": "a", "extra_headers": "x-not-a-list"},
        {"agent_name": "a", "static_headers": {"k": 123}},
        {"agent_name": "\ud800"},
        {"agent_name": "a", "litellm_params": {"k": "\ud800"}},
    ],
)
def test_values_that_cannot_be_recorded_are_refused(columns: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        AgentSnapshot.from_mapping(columns)


def test_printing_a_snapshot_shows_no_stored_values() -> None:
    snapshot: Final = AgentSnapshot.from_mapping(
        {"agent_name": "a", "static_headers": {"x-team": "header-value"}, "litellm_params": {"model": "model-value"}}
    )
    assert "-value" not in f"{snapshot} {snapshot!r}"


@pytest.mark.parametrize(("levels", "accepted"), [(MAX_NESTING_DEPTH, True), (MAX_NESTING_DEPTH + 1, False)])
def test_nesting_is_bounded_without_a_recursion_error(levels: int, accepted: bool) -> None:
    nested: Final = reduce(lambda inner, _: {"n": inner}, range(levels), "leaf")
    if not accepted:
        with pytest.raises(ValueError, match="maximum depth"):
            AgentSnapshot.from_mapping({"agent_name": "a", "litellm_params": {"root": nested}})
        return
    snapshot: Final = AgentSnapshot.from_mapping({"agent_name": "a", "litellm_params": {"root": nested}})
    assert json.loads(canonical_json_bytes(snapshot))["litellm_params"] == {"root": nested}
