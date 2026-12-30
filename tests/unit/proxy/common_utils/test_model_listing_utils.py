"""Model identity survives Claude Code presentation, filtering and configured alias precedence."""

import asyncio
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Final

import pytest

import litellm
from litellm import Router
from litellm.proxy.common_utils.model_listing_utils import (
    CallerAliases,
    ClaudeCodeRoutingNames,
    alias_listing_entries,
    alias_target,
    caller_alias_maps,
    claude_code_requested_group,
    claude_code_view_ids,
    configured_descriptions,
    configured_descriptions_in_batches,
)
from litellm.router_api import ChangeSet
from litellm.types.router import Deployment, LiteLLM_Params
from litellm.types.router import ModelInfo as RouterModelInfo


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


def test_a_wildcard_route_keeps_its_description_and_the_names_it_expands_to_do_not_repeat_it() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*"},
                "model_info": {"description": "Any OpenAI model through the gateway"},
            },
            {
                "model_name": "in-house-coder",
                "litellm_params": {"model": "openai/gpt-5.4-mini"},
                "model_info": {"description": "Fast default for code review"},
            },
        ]
    )

    assert dict(
        configured_descriptions(
            (("openai/*", "openai/*"), ("openai/gpt-5.4-nano", "openai/gpt-5.4-nano"), ("in-house-coder", "in-house-coder")),
            router,
            team_id=None,
        )
    ) == {"openai/*": "Any OpenAI model through the gateway", "in-house-coder": "Fast default for code review"}


def test_a_teams_own_wildcard_route_keeps_its_description_off_the_models_it_expands_to() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "model_name_team-1_route",
                "litellm_params": {"model": "anthropic/*"},
                "model_info": {
                    "team_id": "team-1",
                    "team_public_model_name": "anthropic/*",
                    "description": "Team Anthropic route",
                },
            },
        ]
    )

    assert (
        dict(
            configured_descriptions(
                (("anthropic/claude-opus-4-7", "anthropic/claude-opus-4-7"),), router, team_id="team-1"
            )
        )
        == {}
    )


def test_a_paused_deployments_description_is_not_shown_for_its_model_name() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "balanced",
                "litellm_params": {"model": "openai/gpt-5.4-mini"},
                "model_info": {"blocked": True, "description": "Old paused text"},
            },
            {
                "model_name": "balanced",
                "litellm_params": {"model": "openai/gpt-5.4-nano"},
                "model_info": {"description": "Live text"},
            },
        ]
    )

    assert dict(configured_descriptions((("balanced", "balanced"),), router, team_id=None)) == {
        "balanced": "Live text"
    }


def _db_deployment(model_id: str, model: str, description: str, blocked: bool) -> Deployment:
    return Deployment(
        model_name="balanced",
        litellm_params=LiteLLM_Params(model=model),
        model_info=RouterModelInfo(id=model_id, db_model=True, blocked=blocked, description=description),
    )


def test_a_deployment_paused_after_the_router_was_built_loses_its_description_while_listed_first() -> None:
    paused: Final = ("paused-copy", "openai/gpt-5.4-mini", "Old paused text")
    live: Final = ("live-copy", "openai/gpt-5.4-nano", "Live text")
    router: Final = Router(
        model_list=[
            _db_deployment(*paused, blocked=False).to_json(exclude_none=True),
            _db_deployment(*live, blocked=False).to_json(exclude_none=True),
        ]
    )
    for change in (
        _db_deployment(*paused, blocked=True),
        _db_deployment(*live, blocked=True),
        _db_deployment(*live, blocked=False),
    ):
        _ = router.apply(ChangeSet(upsert=[change]))

    assert dict(configured_descriptions((("balanced", "balanced"),), router, team_id=None)) == {
        "balanced": "Live text"
    }


def test_a_team_keys_descriptions_come_from_its_own_rows_when_a_model_group_alias_is_configured() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "in-house-coder",
                "litellm_params": {"model": "openai/gpt-5.4-mini"},
                "model_info": {"description": "Shared coder"},
            },
            {
                "model_name": "model_name_team-1_copy",
                "litellm_params": {"model": "openai/gpt-5.4-mini"},
                "model_info": {
                    "team_id": "team-1",
                    "team_public_model_name": "in-house-coder",
                    "description": "Team copy of the coder",
                },
            },
            {
                "model_name": "model_name_team-1_sql",
                "litellm_params": {"model": "openai/gpt-5.4-nano"},
                "model_info": {
                    "team_id": "team-1",
                    "team_public_model_name": "team-sql-helper",
                    "description": "Team SQL helper",
                },
            },
            {
                "model_name": "model_name_team-1_fast",
                "litellm_params": {"model": "openai/gpt-5.4-nano"},
                "model_info": {
                    "team_id": "team-1",
                    "team_public_model_name": "fast",
                    "description": "Team row the alias hides",
                },
            },
        ],
        model_group_alias={"fast": "in-house-coder"},
    )

    assert dict(
        configured_descriptions(
            (("in-house-coder", "in-house-coder"), ("team-sql-helper", "team-sql-helper"), ("fast", "fast")),
            router,
            team_id="team-1",
        )
    ) == {
        "in-house-coder": "Team copy of the coder",
        "team-sql-helper": "Team SQL helper",
        "fast": "Team copy of the coder",
    }
    assert dict(configured_descriptions((("fast", "fast"),), router, team_id="team-2")) == {"fast": "Shared coder"}


@pytest.mark.parametrize(
    "team_copy_info",
    [
        pytest.param({}, id="no_description"),
        pytest.param({"description": ""}, id="cleared_description"),
        pytest.param({"blocked": True, "description": "Paused team copy"}, id="only_copy_paused"),
    ],
)
def test_a_team_copy_that_describes_nothing_hides_the_shared_description_its_requests_never_reach(
    team_copy_info: dict[str, object],
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "in-house-coder",
                "litellm_params": {"model": "openai/gpt-5.4-mini"},
                "model_info": {"description": "Shared coder"},
            },
            {
                "model_name": "model_name_team-1_copy",
                "litellm_params": {"model": "openai/gpt-5.4-mini"},
                "model_info": {"team_id": "team-1", "team_public_model_name": "in-house-coder", **team_copy_info},
            },
        ]
    )
    entries: Final = (("in-house-coder", "in-house-coder"),)

    assert dict(configured_descriptions(entries, router, team_id="team-1")) == {}
    assert dict(configured_descriptions(entries, router, team_id="team-2")) == {"in-house-coder": "Shared coder"}



class _NoWorkerThreads(ThreadPoolExecutor):
    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        raise AssertionError("descriptions were read on a worker thread")


async def _turns(count: int) -> None:
    for _ in range(count):
        await asyncio.sleep(0)


def test_a_large_listing_reads_descriptions_on_the_event_loop_and_lets_other_tasks_run_between_batches() -> None:
    names: Final = tuple(f"model-{index}" for index in range(600))
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "openai/gpt-5.4-mini"},
                "model_info": {"description": f"About {name}"},
            }
            for name in names
        ]
    )
    entries: Final = tuple((name, name) for name in names)

    async def read() -> tuple[Mapping[str, str], bool]:
        asyncio.get_running_loop().set_default_executor(_NoWorkerThreads())
        other: Final = asyncio.create_task(_turns(2))
        descriptions: Final = await configured_descriptions_in_batches(entries, router, team_id=None)
        finished_first: Final = other.done()
        await other
        return descriptions, finished_first

    descriptions, other_task_finished_first = asyncio.run(read())

    assert dict(descriptions) == dict(configured_descriptions(entries, router, team_id=None))
    assert len(descriptions) == len(names)
    assert other_task_finished_first
