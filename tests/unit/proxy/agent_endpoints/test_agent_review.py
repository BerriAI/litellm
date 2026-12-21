import json
from collections.abc import Mapping
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_fields import PARAMS, is_public, leaves, name_of
from litellm.proxy.agent_endpoints.agent_review import (
    displayed,
    displayed_to_author,
    restored,
    review_diff,
    suggested_change,
)
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, canonical_json_bytes, same_configuration
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.proposal_config import created
from tests.unit.proxy.agent_endpoints.agent_examples import SECRET, agent, agents, card, edited, strings

MARKER: Final = REDACTED_BY_LITELM_STRING


@given(st.none() | agents, agents)
def test_no_hidden_value_is_ever_shown(base: AgentSnapshot | None, proposed: AgentSnapshot) -> None:
    for output in (
        displayed(proposed),
        displayed_to_author(base, proposed),
        review_diff(base, proposed),
        suggested_change(base, proposed),
    ):
        assert [text for text in strings(output) if SECRET in text] == []


@given(st.none() | agents, agents)
def test_every_change_reaches_the_reviewer(base: AgentSnapshot | None, proposed: AgentSnapshot) -> None:
    """An empty hidden setting holds nothing, and an empty section that was filled is named by its settings."""
    old, new = ({} if base is None else leaves(base)), leaves(proposed)
    paths: Final = old.keys() | new.keys()
    changed: Final = {
        name_of(path)
        for path in paths
        if not (
            any(inside[: len(path)] == path for inside in paths - {path})
            and all(side[path].value in (None, {}) for side in (old, new) if path in side)
        )
        and (is_public(path) or any(side[path].hides_something for side in (old, new) if path in side))
        and (
            path not in old
            or path not in new
            or canonical_json_bytes(old[path].value) != canonical_json_bytes(new[path].value)
        )
    }
    diff: Final = json.loads(canonical_json_bytes(review_diff(base, proposed)))
    assert {*diff["changed_public_fields"], *(change["path"] for change in diff["protected_changes"])} == changed


@given(agents)
def test_an_unchanged_agent_has_an_empty_review(snapshot: AgentSnapshot) -> None:
    diff: Final = review_diff(snapshot, snapshot)
    assert (diff["changed_public_fields"], diff["protected_changes"]) == ({}, ())
    assert suggested_change(snapshot, snapshot) == {}


@given(agents, agents)
def test_a_restore_returns_the_old_card_and_parameters_without_any_old_credential(
    live: AgentSnapshot, source: AgentSnapshot
) -> None:
    result: Final = restored(live, source)
    if isinstance(result, Refused):
        assert result.code in ("review_required", "invalid_field")
        return
    before, earlier, after = leaves(live), leaves(source), leaves(result)
    sealed: Final = {path: leaf.value for path, leaf in before.items() if leaf.hides_something}
    assert {path: leaf.value for path, leaf in after.items() if leaf.hides_something} == sealed
    described: Final = {
        path for path in earlier if path[0] == "agent_card_params" and not earlier[path].hides_something
    }
    assert {path: after[path].value for path in described} == {path: earlier[path].value for path in described}
    for column in ("agent_name", "static_headers", "extra_headers", "kill_switch", "tpm_limit", "enabled"):
        assert getattr(result, column) == getattr(live.normalized(), column)


@given(agents)
def test_restoring_the_current_version_changes_nothing(live: AgentSnapshot) -> None:
    result: Final = restored(live, live)
    assert isinstance(result, AgentSnapshot)
    assert canonical_json_bytes(result.litellm_params or {}) == canonical_json_bytes(live.litellm_params or {})
    assert canonical_json_bytes(result.agent_card_params or {}) == canonical_json_bytes(live.agent_card_params or {})


def test_filling_an_empty_section_is_not_shown_as_removing_it() -> None:
    empty, filled = agent(litellm_params={}), agent(litellm_params={"model": "m"})
    for base, proposed, old, new in ((empty, filled, None, '"m"'), (filled, empty, '"m"', None)):
        assert review_diff(base, proposed)["changed_public_fields"] == {
            "litellm_params.model": {"old_json": old, "proposed_json": new}
        }


def test_a_list_that_replaces_a_section_is_shown() -> None:
    base, proposed = (agent(litellm_params={"extra_body": value}) for value in ({"a": {}}, [1]))
    assert json.loads(canonical_json_bytes(review_diff(base, proposed)))["protected_changes"] == [
        {"path": "litellm_params.extra_body", "change": "added"}
    ]


@pytest.mark.parametrize(("old", "new"), [(False, 0), (1, True), (1, 1.0), (10**20, 10**20 + 1)])
def test_a_reviewer_sees_changes_a_browser_would_round_away(old: object, new: object) -> None:
    diff: Final = review_diff(agent(litellm_params={"timeout": old}), agent(litellm_params={"timeout": new}))
    assert diff["changed_public_fields"] == {
        "litellm_params.timeout": {"old_json": json.dumps(old), "proposed_json": json.dumps(new)}
    }


def test_a_review_names_hidden_changes_headers_and_destinations() -> None:
    base: Final = agent(
        litellm_params={"model": "gpt-4o", "api_key": "k1", "extra_headers": {"X-A": "1", "X-B": "1"}},
        agent_card_params=card("https://a.example.com/v1"),
        static_headers={"X-Static": "1"},
        extra_headers=["X-User"],
        tpm_limit=1000,
    )
    proposed: Final = agent(
        litellm_params={"model": "gpt-4.1", "api_key": "k2", "extra_headers": {"X-A": "2", "X-C": "1"}},
        agent_card_params=card("https://a.example.com/v2?token=t"),
        extra_headers=["X-User", "X-Tenant"],
        tpm_limit=2000,
    )
    diff: Final = json.loads(canonical_json_bytes(review_diff(base, proposed)))
    assert diff == {
        "changed_public_fields": {
            "agent_card_params.url": {
                "old_json": '"https://a.example.com/v1"',
                "proposed_json": f'"https://a.example.com/v2?{MARKER}"',
            },
            "extra_headers": {"old_json": '["X-User"]', "proposed_json": '["X-User","X-Tenant"]'},
            "litellm_params.model": {"old_json": '"gpt-4o"', "proposed_json": '"gpt-4.1"'},
            "tpm_limit": {"old_json": "1000", "proposed_json": "2000"},
        },
        "protected_changes": [
            {"path": "agent_card_params.url", "change": "added"},
            {"path": "litellm_params.api_key", "change": "modified"},
            {"path": "litellm_params.extra_headers.X-A", "change": "modified"},
            {"path": "litellm_params.extra_headers.X-B", "change": "removed"},
            {"path": "litellm_params.extra_headers.X-C", "change": "added"},
            {"path": "static_headers.X-Static", "change": "removed"},
        ],
        "destinations": {
            "agent_card_params.url": {
                "old": "https://a.example.com/v1",
                "proposed": f"https://a.example.com/v2?{MARKER}",
                "changed": True,
            }
        },
        "header_names": {
            "static_headers": {"added": [], "removed": ["X-Static"], "changed": []},
            "extra_headers": {"added": ["X-Tenant"], "removed": [], "changed": []},
            "litellm_extra_headers": {"added": ["X-C"], "removed": ["X-B"], "changed": ["X-A"]},
        },
    }


def test_a_suggestion_resubmits_to_the_same_visible_change() -> None:
    base: Final = agent(agent_card_params=card(), litellm_params={"model": "m", "timeout": 5, "api_key": "k"})
    change: Final = {
        "agent_card_params": {"description": "New"},
        "litellm_params": {"timeout": None, "max_tokens": 9, "api_key": "k2"},
        "extra_headers": ["X-Tenant"],
    }
    proposed: Final = edited(base, change)
    assert isinstance(proposed, AgentSnapshot)
    suggestion: Final = json.loads(canonical_json_bytes(suggested_change(base, proposed)))
    assert suggestion == {
        "agent_card_params": {"description": "New"},
        "litellm_params": {"timeout": None, "max_tokens": 9},
        "extra_headers": ["X-Tenant"],
    }
    again: Final = edited(base, {**suggestion, "litellm_params": {**suggestion["litellm_params"], "api_key": "k2"}})
    assert isinstance(again, AgentSnapshot) and same_configuration(again, proposed)


def test_a_suggestion_still_removes_the_credential_its_author_removed() -> None:
    base: Final = agent(
        litellm_params={"model": "m", "api_key": "k", "extra_headers": {"X-Key": "v"}},
        static_headers={"security": "v", "X-Kept": "v"},
    )
    proposed: Final = edited(base, {"litellm_params": None, "static_headers": {"security": None}})
    assert isinstance(proposed, AgentSnapshot)
    suggestion: Final = json.loads(canonical_json_bytes(suggested_change(base, proposed)))
    assert suggestion == {
        "litellm_params": {"model": None, "api_key": None, "extra_headers": None},
        "static_headers": {"security": None},
    }
    again: Final = edited(base, suggestion)
    assert isinstance(again, AgentSnapshot) and again.static_headers == {"X-Kept": "v"}
    assert not again.litellm_params


@given(agents, st.data())
def test_a_suggestion_removes_exactly_what_its_author_removed(base: AgentSnapshot, data: st.DataObject) -> None:
    params: Final = {name: value for name, value in (base.litellm_params or {}).items() if name in PARAMS}
    names: Final = data.draw(st.sets(st.sampled_from(sorted(params)) if params else st.nothing()))
    oauth: Final = params.get("databricks_oauth")
    inner: Final = sorted(oauth) if isinstance(oauth, Mapping) else []
    half: Final = data.draw(st.sets(st.sampled_from(inner) if inner else st.nothing()))
    change: Final = {**({"databricks_oauth": dict.fromkeys(half)} if half else {}), **dict.fromkeys(names)}
    proposed: Final = edited(base, {"litellm_params": change}) if change else base
    if isinstance(proposed, Refused) or same_configuration(base, proposed):
        return
    again: Final = edited(base, json.loads(canonical_json_bytes(suggested_change(base, proposed))))
    assert isinstance(again, AgentSnapshot) and same_configuration(again, proposed)


@pytest.mark.parametrize(
    ("before", "after", "suggested"),
    [
        ([], {"a": 1}, {}),
        ({"a": {"b": 1}}, {"a": [1]}, {}),
        ({"a": 1}, {}, {"litellm_params": {"custom_inputs": {"a": None}}}),
        ({"a": {"b": 1}, "c": 2}, {"c": 2}, {"litellm_params": {"custom_inputs": {"a": None}}}),
    ],
)
def test_a_suggestion_removes_nothing_that_was_only_replaced(before: object, after: object, suggested: object) -> None:
    base: Final = agent(litellm_params={"custom_inputs": before})
    assert suggested_change(base, agent(litellm_params={"custom_inputs": after})) == suggested


def test_a_suggestion_does_not_clear_settings_because_a_hidden_one_was_added() -> None:
    base: Final = agent(litellm_params=None)
    proposed: Final = edited(base, {"litellm_params": {"api_key": "k"}})
    assert isinstance(proposed, AgentSnapshot)
    assert suggested_change(base, proposed) == {}


def test_a_suggestion_leaves_out_a_removal_its_author_could_not_propose() -> None:
    base: Final = agent(litellm_params={"model": "m", "a_setting_nobody_has_listed": "v"})
    assert suggested_change(base, agent(litellm_params={})) == {"litellm_params": {"model": None}}


@pytest.mark.parametrize("capabilities", [{}, {"streaming": True}])
def test_the_suggestion_for_a_rejected_new_agent_can_be_sent_again(capabilities: dict[str, object]) -> None:
    def create(change: dict[str, object]) -> AgentSnapshot | Refused:
        return created(change, agent_id="new-id", proxy_url="https://proxy.example.com")

    proposed: Final = create({"agent_name": "a", "agent_card_params": card(capabilities=capabilities)})
    assert isinstance(proposed, AgentSnapshot)
    again: Final = create(json.loads(canonical_json_bytes(suggested_change(None, proposed))))
    assert isinstance(again, AgentSnapshot) and same_configuration(again, proposed)


def test_a_mixed_case_host_does_not_hide_a_public_path_change() -> None:
    live: Final = agent(litellm_params={"api_base": "https://example.com/v2"})
    source: Final = agent(litellm_params={"api_base": "https://Example.com/v1"})
    result: Final = restored(live, source)
    assert isinstance(result, AgentSnapshot)
    assert result.litellm_params == source.litellm_params
    assert suggested_change(live, source) == {"litellm_params": source.litellm_params}


def test_a_restore_keeps_the_account_a_live_credential_belongs_to() -> None:
    live: Final = agent(
        agent_card_params=card(description="now"),
        litellm_params={
            "model": "new",
            "api_key": "live",
            "client_id": "live-id",
            "tenant_id": "live-tenant",
            "make_public": True,
            "databricks_oauth": {"client_id": "live-oauth", "client_secret": "live"},
        },
        rpm_limit=9,
    )
    source: Final = agent(
        agent_card_params=card(description="then"),
        litellm_params={
            "model": "old",
            "timeout": 3,
            "api_key": "old",
            "client_id": "old-id",
            "tenant_id": "old-tenant",
            "make_public": False,
            "extra_body": {"k": "old"},
            "databricks_oauth": {"client_id": "old-oauth", "client_secret": "old", "scope": "all"},
        },
        rpm_limit=1,
    )
    result: Final = restored(live, source)
    assert isinstance(result, AgentSnapshot)
    assert json.loads(canonical_json_bytes(result)) == {
        **json.loads(canonical_json_bytes(live)),
        "agent_card_params": card(description="then"),
        "litellm_params": {
            "model": "old",
            "timeout": 3,
            "api_key": "live",
            "client_id": "live-id",
            "tenant_id": "live-tenant",
            "make_public": True,
            "databricks_oauth": {"client_id": "live-oauth", "client_secret": "live", "scope": "all"},
        },
    }


_OAUTH: Final[Mapping[str, object]] = {
    "databricks_oauth": {"client_id": "id", "client_secret": "s", "workspace_url": "https://dbc.example.com"}
}


@pytest.mark.parametrize(("now", "then"), [(_OAUTH, {}), ({}, _OAUTH)])
def test_a_restore_takes_a_section_only_one_version_signs_in_with_whole_from_the_live_agent(
    now: Mapping[str, object], then: Mapping[str, object]
) -> None:
    result: Final = restored(
        agent(litellm_params={"model": "new", **now}), agent(litellm_params={"model": "old", **then})
    )
    assert isinstance(result, AgentSnapshot)
    assert json.loads(canonical_json_bytes(result))["litellm_params"] == {"model": "old", **now}


@pytest.mark.parametrize(
    ("live", "source"),
    [
        ({"api_base": "https://new.example.com", "api_key": "k"}, {"api_base": "https://old.example.com"}),
        ({"api_base": "https://a.example.com/v1"}, {"api_base": "https://a.example.com/v1?token=t"}),
        ({"api_base": "https://a.example.com/v1?token=t"}, {"api_base": "https://a.example.com/v1"}),
        ({"api_base": "https://a.example.com/v1"}, {"api_base": "http://127.0.0.1/v1"}),
    ],
)
def test_a_restore_that_would_misplace_a_credential_is_refused(
    live: dict[str, object], source: dict[str, object]
) -> None:
    assert isinstance(restored(agent(litellm_params=live), agent(litellm_params=source)), Refused)


@pytest.mark.parametrize(("earlier_key", "refused"), [({"api_key": "k"}, True), ({}, False)])
def test_a_restore_sends_the_proxys_key_only_where_one_of_the_versions_sent_it(
    earlier_key: dict[str, object], refused: bool
) -> None:
    def served_by(url: str, **params: object) -> AgentSnapshot:
        return agent(litellm_params={"custom_llm_provider": "langgraph", "api_base": url, **params})

    result: Final = restored(served_by("https://a.example.com"), served_by("https://b.example.com", **earlier_key))
    assert isinstance(result, Refused) is refused


def test_an_author_sees_their_own_changes_but_not_what_the_agents_api_keeps_from_members() -> None:
    live: Final = agent(
        agent_card_params=card(
            "https://upstream.example.com/a",
            additionalInterfaces=[{"url": "https://upstream.example.com/b"}],
            supportedInterfaces=[{"url": "https://upstream.example.com/c"}],
        ),
        litellm_params={"model": "m", "api_key": "k"},
        static_headers={"X-Internal": "v"},
        extra_headers=["X-Forwarded"],
        kill_switch={"url": "https://stop.example.com"},
    )
    described: Final = edited(live, {"agent_card_params": {"description": "New"}})
    assert isinstance(described, AgentSnapshot)
    seen: Final = json.loads(canonical_json_bytes(displayed_to_author(live, described)))
    assert seen["agent_card_params"] == {
        name: value for name, value in card(description="New").items() if name != "url"
    }
    assert seen["litellm_params"] == {"model": "m", "api_key": MARKER}
    assert not {"static_headers", "extra_headers", "kill_switch"} & seen.keys()

    moved: Final = edited(
        live,
        {
            "agent_card_params": {"url": "https://new.example.com/a"},
            "litellm_params": {"api_key": "new"},
            "static_headers": {"X-Internal": None, "X-Mine": "v"},
            "extra_headers": ["X-Mine-Too"],
        },
    )
    assert isinstance(moved, AgentSnapshot)
    own: Final = json.loads(canonical_json_bytes(displayed_to_author(live, moved)))
    assert own["agent_card_params"]["url"] == "https://new.example.com/a"
    assert (own["static_headers"], own["extra_headers"]) == ({"X-Mine": MARKER}, ["X-Mine-Too"])


def test_restoring_an_agentcore_qualifier_uses_the_previous_endpoint_with_the_current_aws_identity() -> None:
    from litellm.llms.bedrock.chat.agentcore.transformation import AmazonAgentCoreConfig

    model: Final = "agentcore/arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/test"
    target: Final = {"custom_llm_provider": "bedrock", "model": model}
    live: Final = {**target, "qualifier": "green", "aws_role_name": "current", "aws_access_key_id": "live"}
    prior: Final = {**target, "qualifier": "blue", "aws_role_name": "previous", "aws_access_key_id": "old"}
    result: Final = restored(agent(litellm_params=live), agent(litellm_params=prior))
    assert isinstance(result, AgentSnapshot)
    assert result.litellm_params == {**live, "qualifier": "blue"}
    endpoint: Final = AmazonAgentCoreConfig().get_complete_url(None, None, model, result.litellm_params, {})
    assert endpoint.endswith("/invocations?qualifier=blue")


@pytest.mark.parametrize("nested_now", [False, True])
def test_restore_keeps_the_live_databricks_sign_in_when_oauth_changes_shape(nested_now: bool) -> None:
    target: Final = {"custom_llm_provider": "databricks_agent", "api_base": "https://app.example.com"}
    flat: Final = {"client_id": "flat", "client_secret": "current", "workspace_url": "https://dbc.example.com"}
    now, then = (_OAUTH, flat) if nested_now else (flat, _OAUTH)
    result: Final = restored(
        agent(litellm_params={**target, **now, "timeout": 5}),
        agent(litellm_params={**target, **then, "timeout": 15}),
    )
    assert isinstance(result, AgentSnapshot)
    assert result.litellm_params == {**target, **now, "timeout": 15}
