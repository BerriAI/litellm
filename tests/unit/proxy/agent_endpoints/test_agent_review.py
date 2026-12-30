import json
from collections.abc import Mapping
from typing import Final

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_destinations import refused_address
from litellm.proxy.agent_endpoints.agent_fields import leaves, name_of
from litellm.proxy.agent_endpoints.agent_review import (
    displayed,
    displayed_to_author,
    restored,
    review_diff,
    suggested_change,
)
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, canonical_json_bytes
from litellm.proxy.agent_endpoints.change_refusal import Refused
from tests.unit.proxy.agent_endpoints.agent_examples import SECRET, agent, agents, card, strings

MARKER: Final = REDACTED_BY_LITELM_STRING
# Generating two whole agents is slow on a loaded machine.
_SLOW_EXAMPLES: Final = settings(suppress_health_check=[HealthCheck.too_slow])


@_SLOW_EXAMPLES
@given(st.none() | agents, agents)
def test_no_hidden_value_is_ever_shown(base: AgentSnapshot | None, proposed: AgentSnapshot) -> None:
    for output in (
        displayed(proposed),
        displayed_to_author(base, proposed),
        review_diff(base, proposed),
        suggested_change(base, proposed),
    ):
        assert [text for text in strings(output) if SECRET in text] == []


@_SLOW_EXAMPLES
@given(st.none() | agents, agents)
def test_every_change_reaches_the_reviewer(base: AgentSnapshot | None, proposed: AgentSnapshot) -> None:
    """A section that was filled is named by its settings, unless it is left as an empty block.

    Empty headers are the same as absent ones, which the agents table cannot tell apart. A new agent has every column,
    and one it does not use is no change.
    """
    old, new = ({} if base is None else leaves(base.normalized())), leaves(proposed.normalized())
    paths: Final = old.keys() | new.keys()

    def named_by_its_settings(path: tuple[str, ...]) -> bool:
        is_section: Final = any(inside[: len(path)] == path for inside in paths - {path})
        left_empty: Final = len(path) > 1 and path in new and new[path].value == {}
        return is_section and not left_empty and all(s[path].value in (None, {}) for s in (old, new) if path in s)

    changed: Final = {
        name_of(path)
        for path in paths
        if not named_by_its_settings(path)
        and not (base is None and len(path) == 1 and new[path].value is None)
        and (
            path not in old
            or path not in new
            or canonical_json_bytes(old[path].value) != canonical_json_bytes(new[path].value)
        )
    }
    diff: Final = json.loads(canonical_json_bytes(review_diff(base, proposed)))
    assert {*diff["changed_public_fields"], *(change["path"] for change in diff["protected_changes"])} == changed


@_SLOW_EXAMPLES
@given(agents)
def test_an_unchanged_agent_has_an_empty_review(snapshot: AgentSnapshot) -> None:
    diff: Final = review_diff(snapshot, snapshot)
    assert (diff["changed_public_fields"], diff["protected_changes"]) == ({}, ())
    assert suggested_change(snapshot, snapshot) == {}


def test_filling_an_empty_section_is_not_shown_as_removing_it() -> None:
    empty, filled = agent(litellm_params={}), agent(litellm_params={"model": "m"})
    for base, proposed, old, new in ((empty, filled, None, '"m"'), (filled, empty, '"m"', None)):
        assert review_diff(base, proposed)["changed_public_fields"] == {
            "litellm_params.model": {"old_json": old, "proposed_json": new}
        }


def test_a_list_that_replaces_a_section_is_shown() -> None:
    base, proposed = (agent(litellm_params={"extra_body": value}) for value in ({"a": {}}, [1]))
    assert json.loads(canonical_json_bytes(review_diff(base, proposed)))["protected_changes"] == [
        {"path": "litellm_params.extra_body", "change": "added"},
        {"path": "litellm_params.extra_body.a", "change": "removed"},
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


def test_a_suggestion_leaves_out_a_removal_its_author_could_not_propose() -> None:
    base: Final = agent(litellm_params={"model": "m", "a_setting_nobody_has_listed": "v"})
    assert suggested_change(base, agent(litellm_params={})) == {"litellm_params": {"model": None}}


@pytest.mark.parametrize(
    ("before", "after", "change"),
    [
        ({"api_key": "k"}, {"api_key": ""}, "removed"),
        ({"api_key": "k"}, {"api_key": None}, "removed"),
        ({"api_key": "k"}, {}, "removed"),
        ({"api_key": ""}, {"api_key": "k"}, "added"),
        ({}, {"api_key": None}, "added"),
        ({"api_key": "k"}, {"api_key": "new"}, "modified"),
    ],
)
def test_an_emptied_or_filled_secret_is_named_without_its_value(
    before: dict[str, object], after: dict[str, object], change: str
) -> None:
    diff: Final = review_diff(agent(litellm_params=before), agent(litellm_params=after))
    assert diff["protected_changes"] == ({"path": "litellm_params.api_key", "change": change},)
    assert diff["changed_public_fields"] == {}


@pytest.mark.parametrize(
    ("column", "before", "after", "path"),
    [
        ("litellm_params", {"model": "m"}, {"model": ""}, "litellm_params.model"),
        ("litellm_params", {"guardrails": ["g"]}, {"guardrails": []}, "litellm_params.guardrails"),
        ("extra_headers", ["X-User"], [], "extra_headers"),
        ("agent_card_params", card(), card(skills=[]), "agent_card_params.skills"),
        (
            "litellm_params",
            {"databricks_oauth": {"scope": "all"}},
            {"databricks_oauth": {}},
            "litellm_params.databricks_oauth",
        ),
    ],
)
def test_an_emptied_setting_is_shown(column: str, before: object, after: object, path: str) -> None:
    diff: Final = review_diff(agent(**{column: before}), agent(**{column: after}))
    assert path in diff["changed_public_fields"]


def test_a_setting_added_to_an_empty_block_with_no_value_is_still_named() -> None:
    base, proposed = (agent(litellm_params={"extra_body": value}) for value in ({}, {"seed": None}))
    assert review_diff(base, proposed)["protected_changes"] == (
        {"path": "litellm_params.extra_body.seed", "change": "added"},
    )


def test_a_suggestion_holds_what_may_be_read_and_sent_again() -> None:
    base: Final = agent(agent_card_params=card(), litellm_params={"model": "m", "timeout": 5, "api_key": "k"})
    proposed: Final = agent(
        agent_card_params=card(description="New"),
        litellm_params={"model": "m", "max_tokens": 9, "api_key": "k2"},
        extra_headers=["X-Tenant"],
    )
    assert json.loads(canonical_json_bytes(suggested_change(base, proposed))) == {
        "agent_card_params": {"description": "New"},
        "litellm_params": {"timeout": None, "max_tokens": 9},
        "extra_headers": ["X-Tenant"],
    }


def test_an_author_sees_their_own_changes_but_not_what_the_agents_api_keeps_from_members() -> None:
    columns: Final = {
        "agent_card_params": card("https://upstream.example.com/a"),
        "litellm_params": {"model": "m", "api_key": "k"},
        "static_headers": {"X-Internal": "v"},
        "extra_headers": ["X-Forwarded"],
        "kill_switch": {"url": "https://stop.example.com"},
    }
    described: Final = agent(**{**columns, "agent_card_params": card("https://upstream.example.com/a", name="New")})
    seen: Final = json.loads(canonical_json_bytes(displayed_to_author(agent(**columns), described)))
    assert seen["agent_card_params"] == {name: value for name, value in card(name="New").items() if name != "url"}
    assert seen["litellm_params"] == {"model": "m", "api_key": MARKER}
    assert not {"static_headers", "extra_headers", "kill_switch"} & seen.keys()

    moved: Final = agent(
        **{**columns, "static_headers": {"X-Mine": "v"}, "agent_card_params": card("https://new.example.com/a")}
    )
    own: Final = json.loads(canonical_json_bytes(displayed_to_author(agent(**columns), moved)))
    assert own["agent_card_params"]["url"] == "https://new.example.com/a"
    assert own["static_headers"] == {"X-Mine": MARKER}


def test_empty_headers_and_absent_ones_are_no_change() -> None:
    empty, absent = agent(static_headers={}, extra_headers=()), agent(static_headers=None, extra_headers=None)
    for base, proposed in ((empty, absent), (absent, empty)):
        diff: Final = review_diff(base, proposed)
        assert (diff["changed_public_fields"], diff["protected_changes"]) == ({}, ())
        assert suggested_change(base, proposed) == {}


def test_a_new_agent_reports_only_what_it_sets() -> None:
    new: Final = agent(litellm_params={"model": "m"}, static_headers=None, extra_headers=None, kill_switch=None)
    diff: Final = review_diff(None, new)
    assert diff["protected_changes"] == ()
    assert "rpm_limit" not in diff["changed_public_fields"]
    assert "litellm_params.model" in diff["changed_public_fields"]


def test_clearing_every_header_does_not_name_them_to_the_author() -> None:
    base: Final = agent(static_headers={"X-One": "a", "X-Two": "b"}, extra_headers=["X-Three"])
    for cleared in (agent(static_headers=None, extra_headers=None), agent(static_headers={}, extra_headers=())):
        assert suggested_change(base, cleared) == {"static_headers": None, "extra_headers": None}
    one_left: Final = agent(static_headers={"X-Two": "b"}, extra_headers=["X-Three"])
    assert suggested_change(base, one_left) == {"static_headers": {"X-One": None}}


def test_clearing_every_provider_setting_is_suggested_as_a_whole() -> None:
    base: Final = agent(litellm_params={"max_retries": 1, "api_key": SECRET})
    assert suggested_change(base, agent(litellm_params=None)) == {"litellm_params": None}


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
    # No card at all has no settings to bring back.
    described: Final = {
        path: leaf.value
        for path, leaf in earlier.items()
        if path[0] == "agent_card_params" and not leaf.hides_something and leaf.value is not None
    }
    assert {path: after[path].value for path in described} == described
    for column in ("agent_name", "static_headers", "extra_headers", "kill_switch", "tpm_limit", "enabled"):
        assert getattr(result, column) == getattr(live.normalized(), column)


def test_a_restore_brings_back_the_earlier_session_limits_and_trace_rule() -> None:
    earlier: Final = {"max_iterations": 2, "max_budget_per_session": 0.5, "require_trace_id_on_calls_to_agent": True}
    raised: Final = {"max_iterations": 100, "max_budget_per_session": 50.0, "require_trace_id_on_calls_to_agent": False}
    live: Final = agent(litellm_params={"model": "m", "api_key": SECRET, **raised})
    source: Final = agent(litellm_params={"model": "m", "api_key": "an earlier key", **earlier})
    result: Final = restored(live, source)
    assert isinstance(result, AgentSnapshot), result
    assert result.litellm_params == {"model": "m", "api_key": SECRET, **earlier}


@pytest.mark.parametrize("name", ["max_iterations", "max_budget_per_session"])
@pytest.mark.parametrize("number", ["+5", ".5", "5.", "+.5", "1e+2"])
def test_a_restore_brings_back_a_session_limit_however_its_number_is_written(name: str, number: str) -> None:
    written, plain = agent(litellm_params={"model": "m", name: number}), agent(litellm_params={"model": "m", name: 7})
    for live, source in ((written, plain), (plain, written)):
        result: Final = restored(live, source)
        assert isinstance(result, AgentSnapshot), result
        assert result.litellm_params == source.litellm_params


@pytest.mark.parametrize("name", ["max_iterations", "max_budget_per_session"])
@pytest.mark.parametrize("odd", ["os.environ/X", "hello", ["a"], {"a": 1}])
@pytest.mark.parametrize("other", [{"set": 7}, {}])
def test_a_session_limit_that_is_no_number_does_not_block_the_rest_of_a_restore(
    name: str, odd: object, other: Mapping[str, object]
) -> None:
    limit: Final = {name: other["set"]} if other else {}
    for now, then in (({name: odd}, limit), (limit, {name: odd})):
        live: Final = agent(
            agent_card_params=card(description="new"), litellm_params={"model": "new", "api_key": SECRET, **now}
        )
        source: Final = agent(
            agent_card_params=card(description="old"), litellm_params={"model": "old", "api_key": "old", **then}
        )
        result: Final = restored(live, source)
        assert isinstance(result, AgentSnapshot), result
        assert result == agent(
            agent_card_params=card(description="old"), litellm_params={"model": "old", "api_key": SECRET, **now}
        )


@given(agents)
def test_restoring_the_current_version_changes_nothing(live: AgentSnapshot) -> None:
    result: Final = restored(live, live)
    assert isinstance(result, AgentSnapshot)
    assert canonical_json_bytes(result.litellm_params or {}) == canonical_json_bytes(live.litellm_params or {})
    assert canonical_json_bytes(result.agent_card_params or {}) == canonical_json_bytes(live.agent_card_params or {})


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
@pytest.mark.asyncio
async def test_a_restore_that_would_misplace_a_credential_is_refused(
    live: dict[str, object], source: dict[str, object]
) -> None:
    now, earlier = agent(litellm_params=live), agent(litellm_params=source)
    result: Final = restored(now, earlier)
    assert isinstance(result, Refused) or isinstance(await refused_address(now, result, earlier), Refused)


@pytest.mark.parametrize(("earlier_key", "refused"), [({"api_key": "k"}, True), ({}, False)])
@pytest.mark.asyncio
async def test_a_restore_sends_the_proxys_key_only_where_one_of_the_versions_sent_it(
    earlier_key: dict[str, object], refused: bool
) -> None:
    def served_by(url: str, **params: object) -> AgentSnapshot:
        return agent(litellm_params={"custom_llm_provider": "langgraph", "api_base": url, **params})

    now: Final = served_by("https://1.1.1.1")
    earlier: Final = served_by("https://8.8.8.8", **earlier_key)
    result: Final = restored(now, earlier)
    assert isinstance(result, AgentSnapshot)
    assert isinstance(await refused_address(now, result, earlier), Refused) is refused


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
