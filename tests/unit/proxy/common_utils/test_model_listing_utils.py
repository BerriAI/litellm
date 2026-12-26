"""Model identity survives Claude Code presentation, filtering and configured alias precedence."""

import logging

import pytest

import litellm
from litellm import Router
from litellm.router_api import ChangeSet
from litellm.types.router import Deployment
from litellm.proxy.common_utils.model_listing_utils import (
    CallerAliases,
    ClaudeCodeRoutingNames,
    alias_listing_entries,
    alias_target,
    caller_alias_maps,
    claude_code_requested_group,
    claude_code_view_ids,
)


def _encoded(name):
    return "claude-router-" + name.encode().hex()


def _marked(name):
    return f"{_encoded(name)}[1m]"


def _caller(team: object = None, key: object = None) -> CallerAliases:
    return CallerAliases(team, key)


def _row(name, limit=1000000):
    return {"id": name, "object": "model", "created": 0, "owned_by": "openai", "max_input_tokens": limit}


def _router(*names, aliases=None):
    return Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-fake"}} for name in names
        ],
        model_group_alias=aliases,
    )


@pytest.mark.parametrize(
    "headers,enabled",
    [
        ({"user-agent": "claude-code/2.1.267"}, True),
        ({"user-agent": "claude-cli/2.1.267 (external, sdk-cli)"}, True),
        ({"x-gateway-client": "Claude-Code"}, True),
        ({"user-agent": "anthropic-sdk-python/0.40"}, False),
        ({}, False),
    ],
)
def test_only_claude_code_gets_the_view(headers, enabled):
    rows = (_row("foo"), _row("claude-opus-5"))
    view = claude_code_view_ids(rows, headers, frozenset(row["id"] for row in rows))
    assert dict(view) == ({"foo": _encoded("foo") + "[1m]", "claude-opus-5": "claude-opus-5[1m]"} if enabled else {})


@pytest.mark.parametrize("layer", ["literal", "global", "router", "key", "team", "wildcard"])
def test_configured_names_outrank_generated_ids_even_when_hidden_from_listing(monkeypatch, layer):
    encoded = _encoded("foo")
    alias = {encoded: "other"}
    monkeypatch.setattr(litellm, "model_alias_map", alias if layer == "global" else {})
    router = _router(
        "foo",
        "other",
        *((encoded,) if layer == "literal" else ("*",) if layer == "wildcard" else ()),
        aliases=alias if layer == "router" else None,
    )
    maps = (alias,) if layer in ("key", "team") else ()
    names = ClaudeCodeRoutingNames(router, None, maps)
    assert claude_code_requested_group(encoded, router, None, maps) is None
    assert claude_code_view_ids((_row("foo", None),), {"x-gateway-client": "claude-code"}, names)["foo"] == "foo"


@pytest.mark.parametrize("source", ["foo", "foo[1m]", "世界"])
def test_mutation_breaking_the_hex_name_cannot_route_to_the_source(source):
    router = _router(source)
    encoded = _encoded(source)
    malformed = encoded[:-1] + ("0" if encoded[-1] != "0" else "1")
    assert claude_code_requested_group(malformed, router, None) is None
    assert claude_code_requested_group(_marked(source), router, None) == source


def test_team_alias_is_listed_under_its_target_metadata_and_only_when_the_target_is_accessible() -> None:
    entries = [("gpt-4.1-mini", "gpt-4.1-mini"), ("team-public", "model_name_team_1_abc")]
    aliases = _caller(
        {"gpt-4.1-mini": "team-public"},
        {"claude-sonnet-4-5": "gpt-4.1-mini", "via-public": "team-public", "not-granted": "gpt-4.1"},
    )
    deployed = frozenset({"gpt-4.1-mini", "model_name_team_1_abc", "gpt-4.1"})
    assert alias_listing_entries(entries, aliases, deployed) == (
        *entries,
        ("claude-sonnet-4-5", "gpt-4.1-mini"),
        ("via-public", "model_name_team_1_abc"),
    )
    assert alias_listing_entries(entries, _caller(None, {}), deployed) == tuple(entries)


def test_alias_target_resolves_the_requested_alias_across_key_and_team_maps() -> None:
    maps = _caller({"o": "gpt-4.1"}, {"claude-sonnet-4-5": "gpt-4.1-mini"})
    assert alias_target("claude-sonnet-4-5", maps, (), frozenset()) == "gpt-4.1-mini"
    assert alias_target("gpt-4.1-mini", _caller(None, {"claude-sonnet-4-5": "gpt-4.1-mini"}), (), frozenset()) is None


@pytest.mark.parametrize("layer", ["team", "key", "global"])
def test_alias_colliding_with_a_deployed_listed_model_keeps_that_model_at_list_and_retrieval(
    monkeypatch: pytest.MonkeyPatch, layer: str
) -> None:
    alias = {"fast": "gpt-4.1-mini"}
    monkeypatch.setattr(litellm, "model_alias_map", alias if layer == "global" else {})
    maps = _caller(alias if layer == "team" else None, alias if layer == "key" else None)
    entries = [("fast", "fast"), ("gpt-4.1-mini", "gpt-4.1-mini")]
    deployed = frozenset({"fast", "gpt-4.1-mini"})

    assert alias_listing_entries(entries, maps, deployed) == tuple(entries)
    assert alias_target("fast", maps, entries, deployed) is None
    assert alias_target("fast", maps, (), deployed) == "gpt-4.1-mini"


def test_listed_alias_is_looked_up_under_the_listed_model_it_rewrites_to_at_list_and_retrieval() -> None:
    entries = [
        ("fast", "fast"),
        ("gpt-4.1-mini", "gpt-4.1-mini"),
        ("chat", "chat"),
        ("internal", "internal"),
        ("team-public", "model_name_team_1_abc"),
    ]
    maps = _caller({"fast": "gpt-4.1-mini", "chat": "team-public", "internal": "model_name_team_1_abc"})
    deployed = frozenset({"gpt-4.1-mini", "model_name_team_1_abc"})
    listing = alias_listing_entries(entries, maps, deployed)

    assert listing == (
        ("fast", "gpt-4.1-mini"),
        ("gpt-4.1-mini", "gpt-4.1-mini"),
        ("chat", "model_name_team_1_abc"),
        ("internal", "model_name_team_1_abc"),
        ("team-public", "model_name_team_1_abc"),
    )
    assert all(
        (alias_target(response_id, maps, entries, deployed) or dict(entries)[response_id]) == lookup_id
        for response_id, lookup_id in listing
    )


def test_listed_team_alias_reports_its_deployed_target_unless_a_key_alias_needs_the_caller_to_list_it() -> None:
    entries = [("fast", "fast"), ("gpt-4.1-mini", "gpt-4.1-mini")]
    deployed = frozenset({"gpt-4.1-mini", "gpt-4.1"})
    through_team = _caller({"fast": "gpt-4.1"})
    through_key = _caller(None, {"fast": "gpt-4.1"})
    to_nothing_deployed = _caller({"fast": "restricted"})

    assert alias_listing_entries(entries, through_team, deployed) == (("fast", "gpt-4.1"), entries[1])
    assert alias_target("fast", through_team, entries, deployed) == "gpt-4.1"
    for maps in (through_key, to_nothing_deployed):
        assert alias_listing_entries(entries, maps, deployed) == tuple(entries)
        assert alias_target("fast", maps, entries, deployed) is None


def test_alias_maps_apply_in_the_order_chat_completions_applies_them() -> None:
    team_then_key = _caller({"fast": "gpt-4.1-mini", "hop": "mid"}, {"fast": "gpt-4.1", "mid": "gpt-4.1"})
    entries = [("gpt-4.1-mini", "gpt-4.1-mini"), ("gpt-4.1", "gpt-4.1")]
    deployed = frozenset({"gpt-4.1-mini", "gpt-4.1"})

    assert alias_target("fast", team_then_key, (), deployed) == "gpt-4.1-mini"
    assert alias_target("hop", team_then_key, (), deployed) == "gpt-4.1"
    assert alias_listing_entries(entries, team_then_key, deployed) == (
        *entries,
        ("fast", "gpt-4.1-mini"),
        ("hop", "gpt-4.1"),
        ("mid", "gpt-4.1"),
    )


def test_one_bad_alias_entry_hides_only_itself() -> None:
    aliases = {"fast": "gpt-4.1-mini", "broken": 5, 7: "gpt-4.1-mini"}
    entries = [("gpt-4.1-mini", "gpt-4.1-mini")]
    deployed = frozenset({"gpt-4.1-mini"})

    assert alias_listing_entries(entries, _caller(aliases), deployed) == (*entries, ("fast", "gpt-4.1-mini"))
    assert alias_target("fast", _caller(aliases), (), deployed) == "gpt-4.1-mini"


def test_chained_key_alias_is_listed_only_when_its_final_target_is_listable() -> None:
    key_aliases = {"a": "b", "b": "hidden"}
    entries = [("b", "b")]
    maps = caller_alias_maps(key_aliases, None, "team-a", None)
    deployed = frozenset({"b", "hidden"})

    assert alias_listing_entries(entries, maps, deployed) == (*entries,)
    assert alias_target("a", maps, (), deployed) == "hidden"


def test_team_aliases_only_apply_when_listing_the_team_the_key_authenticated_as(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_aliases, team_aliases, global_aliases = {"k": "gpt-4.1"}, {"t": "gpt-4.1-mini"}, {"g": "gpt-4.1"}
    monkeypatch.setattr(litellm, "model_alias_map", global_aliases)
    own_team = caller_alias_maps(key_aliases, team_aliases, "team-a", None)
    assert own_team.rewrite == (team_aliases, key_aliases, global_aliases, key_aliases)
    assert caller_alias_maps(key_aliases, team_aliases, "team-a", "team-a") == own_team
    assert caller_alias_maps(key_aliases, team_aliases, "team-a", "team-b") == CallerAliases(None, key_aliases)


def test_global_alias_rewrites_between_the_two_key_passes_like_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_alias_map", {"b": "d"})
    key_aliases = {"a": "b", "b": "c"}
    entries = [("c", "c"), ("d", "d")]
    maps = caller_alias_maps(key_aliases, None, "team-a", None)
    deployed = frozenset({"c", "d"})

    assert alias_target("a", maps, (), deployed) == "d"
    assert alias_listing_entries(entries, maps, deployed) == (*entries, ("a", "d"), ("b", "c"))


def test_global_aliases_rewrite_but_are_not_listed_as_caller_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_alias_map", {"g": "gpt-4.1-mini"})
    entries = [("gpt-4.1-mini", "gpt-4.1-mini")]
    maps = caller_alias_maps({"k": "g"}, None, "team-a", None)
    deployed = frozenset({"gpt-4.1-mini"})

    assert alias_listing_entries(entries, maps, deployed) == (*entries, ("k", "gpt-4.1-mini"))
    assert alias_target("g", maps, (), deployed) == "gpt-4.1-mini"


def test_team_public_name_uses_the_same_scope_at_list_and_request():
    router = Router(
        model_list=[
            {
                "model_name": "model_name_team-a_id",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-fake"},
                "model_info": {"team_id": "team-a", "team_public_model_name": "shared"},
            }
        ]
    )
    shown = claude_code_view_ids(
        (_row("shared"),), {"user-agent": "claude-code/2.1.267"}, ClaudeCodeRoutingNames(router, "team-a")
    )["shared"]
    assert claude_code_requested_group(shown, router, "team-a") == "shared"
    assert claude_code_requested_group(shown, router, "team-b") is None


SONNET_EU = "Claude Sonnet 5.6 – EU"
CLAUDE_CODE = {"user-agent": "claude-code/2.1.358"}


def _deployment(name, anthropic_name=None, model="openai/gpt-4o", **model_info):
    named = {} if anthropic_name is None else {"anthropic_model_name": anthropic_name}
    return {
        "model_name": name,
        "litellm_params": {"model": model, "api_key": "sk-fake"},
        "model_info": {**named, **model_info},
    }


@pytest.mark.parametrize(
    "anthropic_name,shown",
    [("claude-sonnet-5-6-eu", "claude-sonnet-5-6-eu[1m]"), ("sonnet-eu", _marked("sonnet-eu"))],
    ids=["claude_named", "other_name"],
)
def test_claude_code_lists_the_anthropic_name_and_every_spelling_reads_back_to_its_group(anthropic_name, shown):
    router = Router(model_list=[_deployment(SONNET_EU, anthropic_name), _deployment("gpt-plain")])
    names = ClaudeCodeRoutingNames(router)
    entries = ((SONNET_EU, SONNET_EU), ("gpt-plain", "gpt-plain"))
    anthropic_names = names.listed_anthropic_names(entries)
    view = claude_code_view_ids(tuple(_row(name) for name, _ in entries), CLAUDE_CODE, names, anthropic_names)

    assert dict(anthropic_names) == {SONNET_EU: anthropic_name}
    assert dict(view) == {SONNET_EU: shown, "gpt-plain": _marked("gpt-plain")}
    assert [claude_code_requested_group(spelling, router, None) for spelling in (anthropic_name, shown)] == [
        SONNET_EU,
        SONNET_EU,
    ]
    assert claude_code_requested_group(view["gpt-plain"], router, None) == "gpt-plain"


def test_a_team_anthropic_name_resolves_only_for_that_team():
    router = Router(
        model_list=[
            _deployment(
                "model_name_team-a_sonnet", "claude-team-sonnet", team_id="team-a", team_public_model_name="team-sonnet"
            )
        ]
    )
    names = ClaudeCodeRoutingNames(router, "team-a")

    assert dict(names.listed_anthropic_names((("team-sonnet", "model_name_team-a_sonnet"),))) == {
        "team-sonnet": "claude-team-sonnet"
    }
    assert dict(names.listed_anthropic_names((("team-sonnet", "team-sonnet"),))) == {
        "team-sonnet": "claude-team-sonnet"
    }
    assert (
        dict(ClaudeCodeRoutingNames(router, "team-b").listed_anthropic_names((("team-sonnet", "team-sonnet"),))) == {}
    )
    assert claude_code_requested_group("claude-team-sonnet", router, "team-a") == "team-sonnet"
    assert claude_code_requested_group("claude-team-sonnet", router, "team-b") is None
    assert claude_code_requested_group("claude-team-sonnet", router, None) is None


@pytest.mark.parametrize(
    "owner", ["deployment", "deployment_id", "router_alias", "hidden_router_alias", "key_alias", "global"]
)
def test_a_name_another_route_owns_is_never_reinterpreted_and_the_row_keeps_its_public_id(monkeypatch, owner):
    taken = "claude-sonnet-5-6-eu"
    alias = {taken: "other"}
    monkeypatch.setattr(litellm, "model_alias_map", alias if owner == "global" else {})
    owners = {
        "deployment": (_deployment(taken),),
        "deployment_id": (_deployment("other-id-owner", id=taken),),
    }
    router_aliases = {"router_alias": alias, "hidden_router_alias": {taken: {"model": "other", "hidden": True}}}
    router = Router(
        model_list=[_deployment(SONNET_EU, taken), _deployment("other"), *owners.get(owner, ())],
        model_group_alias=router_aliases.get(owner),
    )
    maps = (alias,) if owner == "key_alias" else ()

    assert claude_code_requested_group(taken, router, None, maps) is None
    assert ClaudeCodeRoutingNames(router, None, maps).listed_anthropic_names(((SONNET_EU, SONNET_EU),)) == {}


@pytest.mark.parametrize("pattern", ["*", "claude-*"])
def test_a_wildcard_route_that_matches_an_anthropic_name_does_not_take_it(pattern):
    router = Router(
        model_list=[_deployment(SONNET_EU, "claude-sonnet-5-6-eu"), _deployment(pattern, model="anthropic/*")]
    )
    names = ClaudeCodeRoutingNames(router)
    anthropic_names = names.listed_anthropic_names(((SONNET_EU, SONNET_EU),))
    view = claude_code_view_ids((_row(SONNET_EU),), CLAUDE_CODE, names, anthropic_names)

    assert dict(anthropic_names) == {SONNET_EU: "claude-sonnet-5-6-eu"}
    assert view[SONNET_EU] == "claude-sonnet-5-6-eu[1m]"
    assert claude_code_requested_group("claude-sonnet-5-6-eu", router, None) == SONNET_EU
    assert claude_code_requested_group(view[SONNET_EU], router, None) == SONNET_EU


def _known_claude_model() -> str:
    return next(
        name
        for name, row in litellm.model_cost.items()
        if name.startswith("claude-") and row.get("litellm_provider") == "anthropic"
    )


def test_an_anthropic_name_a_wildcard_route_serves_as_a_known_model_stays_with_that_route(caplog):
    known = _known_claude_model()
    router = Router(
        model_list=[_deployment(SONNET_EU, known), _deployment("claude-*", model="anthropic/claude-*")]
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        listed = ClaudeCodeRoutingNames(router).listed_anthropic_names(((SONNET_EU, SONNET_EU),))
        router.apply(ChangeSet(upsert=[Deployment(**_deployment("other", "claude-other-eu"))]))
        relisted = ClaudeCodeRoutingNames(router).listed_anthropic_names(((SONNET_EU, SONNET_EU),))

    assert listed == relisted == {}
    assert claude_code_requested_group(known, router, None) != SONNET_EU
    assert claude_code_requested_group(known + "[1m]", router, None) != SONNET_EU
    assert sum(known in record.getMessage() for record in caplog.records) == 1


def test_a_claude_code_spelling_no_model_configures_logs_no_ignored_name_warning(caplog):
    router = Router(model_list=[_deployment("claude-*", model="anthropic/claude-*")])

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        claude_code_requested_group(_known_claude_model() + "[1m]", router, None)

    assert not any("is ignored" in record.getMessage() for record in caplog.records)


def test_a_cost_map_reload_moves_an_anthropic_name_between_its_model_and_a_wildcard(monkeypatch):
    name = "claude-haiku-the-cost-map-lacks-eu"
    router = Router(model_list=[_deployment(SONNET_EU, name), _deployment("claude-*", model="anthropic/claude-*")])
    assert claude_code_requested_group(name, router, None) == SONNET_EU

    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, name: litellm.model_cost[_known_claude_model()]})
    assert claude_code_requested_group(name, router, None) != SONNET_EU

    monkeypatch.undo()
    assert claude_code_requested_group(name, router, None) == SONNET_EU


def test_an_anthropic_name_on_a_team_wildcard_route_is_ignored():
    router = Router(
        model_list=[
            _deployment(
                "model_name_team-a_wild",
                "any-claude",
                model="anthropic/claude-*",
                team_id="team-a",
                team_public_model_name="claude-*",
            )
        ]
    )

    assert claude_code_requested_group("any-claude", router, "team-a") is None
    assert ClaudeCodeRoutingNames(router, "team-a").listed_anthropic_names((("claude-*", "model_name_team-a_wild"),)) == {}


def test_a_wildcard_route_does_not_take_the_claude_code_spelling_of_a_non_claude_anthropic_name():
    router = Router(model_list=[_deployment("GPT EU", "gpt-eu"), _deployment("*", model="openai/*")])

    assert claude_code_requested_group("claude-router-" + "gpt-eu".encode().hex(), router, None) == "GPT EU"
    assert claude_code_requested_group("claude-router-" + "gpt-eu".encode().hex() + "[1m]", router, None) == "GPT EU"


def test_a_caller_with_no_team_never_reads_a_team_public_name_back_from_its_claude_code_spelling():
    router = Router(
        model_list=[_deployment("model_name_team-a_sonnet", team_id="team-a", team_public_model_name="team-sonnet")]
    )

    assert claude_code_requested_group("claude-router-" + "team-sonnet".encode().hex(), router, None) is None


@pytest.mark.parametrize("target", [SONNET_EU, {"model": SONNET_EU, "hidden": True}], ids=["visible", "hidden"])
def test_a_same_named_alias_to_the_same_group_keeps_the_anthropic_listing(target):
    router = Router(
        model_list=[_deployment(SONNET_EU, "claude-sonnet-5-6-eu")],
        model_group_alias={"claude-sonnet-5-6-eu": target},
    )
    names = ClaudeCodeRoutingNames(router)
    anthropic_names = names.listed_anthropic_names(((SONNET_EU, SONNET_EU),))
    view = claude_code_view_ids((_row(SONNET_EU),), CLAUDE_CODE, names, anthropic_names)

    assert dict(anthropic_names) == {SONNET_EU: "claude-sonnet-5-6-eu"}
    assert view[SONNET_EU] == "claude-sonnet-5-6-eu[1m]"
    assert claude_code_requested_group(view[SONNET_EU], router, None) == "claude-sonnet-5-6-eu"


def test_a_visible_alias_of_another_name_neither_takes_the_anthropic_name_nor_stops_its_listing():
    router = Router(
        model_list=[_deployment(SONNET_EU, "claude-sonnet-5-6-eu")], model_group_alias={"sonnet-eu": SONNET_EU}
    )
    entries = ((SONNET_EU, SONNET_EU), ("sonnet-eu", SONNET_EU))

    assert dict(ClaudeCodeRoutingNames(router).listed_anthropic_names(entries)) == {SONNET_EU: "claude-sonnet-5-6-eu"}
    assert claude_code_requested_group("claude-sonnet-5-6-eu", router, None) == SONNET_EU


def test_a_routing_group_member_keeps_its_own_anthropic_name():
    router = Router(
        model_list=[_deployment("haiku-a", "claude-haiku-a"), _deployment("haiku-b", "claude-haiku-b")],
        routing_groups=[
            {"group_name": "haiku-pool", "models": ["haiku-a", "haiku-b"], "routing_strategy": "simple-shuffle"}
        ],
    )
    entries = (("haiku-pool", "haiku-pool"), ("haiku-a", "haiku-a"), ("haiku-b", "haiku-b"))

    assert dict(ClaudeCodeRoutingNames(router).listed_anthropic_names(entries)) == {
        "haiku-a": "claude-haiku-a",
        "haiku-b": "claude-haiku-b",
    }
    assert claude_code_requested_group("claude-haiku-a", router, None) == "haiku-a"


def test_an_anthropic_name_is_no_route_an_alias_can_send_a_request_to():
    router = Router(model_list=[_deployment(SONNET_EU, "claude-sonnet-5-6-eu")])
    names = ClaudeCodeRoutingNames(router, None, ({"plain-sonnet": "claude-sonnet-5-6-eu"},))

    assert "claude-sonnet-5-6-eu" not in names
    assert SONNET_EU in names
    assert claude_code_requested_group("claude-sonnet-5-6-eu", router, None) == SONNET_EU


def test_two_groups_sharing_an_anthropic_name_resolve_to_the_first_deployment_at_list_and_request():
    router = Router(model_list=[_deployment("first", "claude-shared"), _deployment("second", "claude-shared")])
    entries = (("second", "second"), ("first", "first"))

    assert dict(ClaudeCodeRoutingNames(router).listed_anthropic_names(entries)) == {"first": "claude-shared"}
    assert claude_code_requested_group("claude-shared", router, None) == "first"


@pytest.mark.parametrize("configured", [None, "", 5, ["claude-x"]])
def test_an_anthropic_name_that_is_not_a_non_empty_string_is_ignored(configured):
    router = Router(model_list=[_deployment("gpt-plain", configured)])

    assert ClaudeCodeRoutingNames(router).listed_anthropic_names((("gpt-plain", "gpt-plain"),)) == {}


@pytest.mark.parametrize("pattern", ["*", "anthropic/*"])
def test_an_anthropic_name_on_a_wildcard_route_is_ignored(pattern):
    router = Router(model_list=[_deployment(pattern, "any-claude", model="anthropic/*")])

    assert claude_code_requested_group("any-claude", router, None) is None
    assert ClaudeCodeRoutingNames(router).listed_anthropic_names(((pattern, pattern),)) == {}


def test_an_anthropic_name_added_after_a_lookup_resolves():
    router = Router(model_list=[_deployment("first", "claude-first")])
    assert claude_code_requested_group("claude-later", router, None) is None

    router.apply(ChangeSet(upsert=[Deployment(**_deployment("later", "claude-later"))]))

    assert claude_code_requested_group("claude-later", router, None) == "later"
    assert claude_code_requested_group("claude-first", router, None) == "first"
