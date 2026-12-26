"""
Deployment selection on a router core: which deployment ``select`` picks and which one an endpoint
call reaches, across groups, aliases, wildcard routes, deployment ids, teams, weights, order,
routing strategies and cooldowns.
"""

import re
from collections.abc import Callable, Mapping
from typing import Final

import openai
import pytest

import litellm
from litellm.router_core import RouterCore
from litellm.types.router import RouterRateLimitError
from tests.unit.test_router.core.scripted_host import (
    ScriptedHost,
    auth_error,
    bad_request,
    context_window,
    deployment,
    rate_limit,
    server_error,
    timeout,
)
from tests.unit.test_router.core.selection_helpers import ids_of

MESSAGES: Final = [{"role": "user", "content": "hello there, router"}]
PICKS: Final = 60  # a shuffle misses a deployment in 20 picks about once in a thousand runs

MakeCore = Callable[..., RouterCore]


async def _picked_ids(
    core: RouterCore, model: str, times: int = PICKS, **select_arguments: object
) -> set[str]:  # kwargs-ok: select's keyword arguments
    picked: Final[set[str]] = set()
    for _ in range(times):
        chosen = await core.select(model, **select_arguments)  # pyright: ignore[reportCallIssue]  # PythonCore's select takes keyword options
        assert isinstance(chosen, Mapping)
        picked.add(str(chosen["model_info"]["id"]))
    return picked


async def _fail_through(core: RouterCore, deployment_id: str, times: int = 1) -> None:
    for _ in range(times):
        with pytest.raises(openai.APIError):
            await core.acompletion(model=deployment_id, messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method


# --- picking within a model group ----------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "expected"), [("g1", "a"), ("g2", "b"), ("g3", "c")])
async def test_select_returns_the_only_deployment_of_the_requested_group(
    make_core: MakeCore, model: str, expected: str
) -> None:
    core: Final = make_core(model_list=[deployment("g1", "a"), deployment("g2", "b"), deployment("g3", "c")])
    chosen: Final = await core.select(model)
    assert chosen["model_info"]["id"] == expected  # pyright: ignore[reportIndexIssue]
    assert chosen["model_name"] == model  # pyright: ignore[reportIndexIssue]
    assert chosen["litellm_params"]["model"] == f"openai/{expected}"  # pyright: ignore[reportIndexIssue]


@pytest.mark.asyncio
async def test_select_only_picks_deployments_of_the_requested_group(make_core: MakeCore) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("g", "b"), deployment("other", "c"), deployment("other", "d")]
    )
    assert await _picked_ids(core, "g") <= {"a", "b"}
    assert await _picked_ids(core, "other") <= {"c", "d"}


@pytest.mark.asyncio
async def test_select_does_not_call_the_provider(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(model_list=[deployment("g", "a")])
    await core.select("g")
    assert host.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("op", "request_payload"),
    [
        ("acompletion", {"messages": MESSAGES}),
        ("atext_completion", {"prompt": "hi"}),
        ("aembedding", {"input": "hi"}),
    ],
)
async def test_async_endpoint_calls_the_deployment_of_the_requested_group(
    make_core: MakeCore, host: ScriptedHost, op: str, request_payload: dict[str, object]
) -> None:
    core: Final = make_core(model_list=[deployment("g1", "a"), deployment("g2", "b")])
    await core.call(op, {"model": "g2", **request_payload})
    assert host.deployments_called(op) == ["b"]
    assert host.calls[-1].model == "openai/b"


@pytest.mark.parametrize(
    ("op", "request_payload"), [("completion", {"messages": MESSAGES}), ("embedding", {"input": "hi"})]
)
def test_sync_endpoint_calls_the_deployment_of_the_requested_group(
    make_core: MakeCore, host: ScriptedHost, op: str, request_payload: dict[str, object]
) -> None:
    core: Final = make_core(model_list=[deployment("g1", "a"), deployment("g2", "b")])
    getattr(core, op)(model="g1", **request_payload)
    assert host.deployments_called(op) == ["a"]


@pytest.mark.asyncio
async def test_completion_reports_the_requested_group_in_its_headers(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(model_list=[deployment("g1", "a"), deployment("g2", "b")])
    response: Final = await core.acompletion(model="g2", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]
    assert response._hidden_params["additional_headers"]["x-litellm-model-group"] == "g2"
    assert host.calls[-1].model_group == "g2"


# --- model_group_alias ---------------------------------------------------------------------

ALIASES: Final = {
    "plain": "g",
    "visible": {"model": "g", "hidden": False},
    "hidden": {"model": "g", "hidden": True},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("alias", sorted(ALIASES))
async def test_select_resolves_an_alias_to_its_target_group(make_core: MakeCore, alias: str) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("other", "b")], model_group_alias=dict(ALIASES)
    )
    chosen: Final = await core.select(alias)
    assert chosen["model_info"]["id"] == "a"  # pyright: ignore[reportIndexIssue]
    assert chosen["model_name"] == "g"  # pyright: ignore[reportIndexIssue]


@pytest.mark.asyncio
@pytest.mark.parametrize("alias", sorted(ALIASES))
async def test_completion_through_an_alias_calls_the_target_group(
    make_core: MakeCore, host: ScriptedHost, alias: str
) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("other", "b")], model_group_alias=dict(ALIASES)
    )
    await core.acompletion(model=alias, messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]
    assert host.deployments_called("acompletion") == ["a"]


@pytest.mark.parametrize(("alias", "target"), [("plain", "g"), ("visible", "g"), ("hidden", "g"), ("g", None)])
def test_registry_resolves_alias_targets(make_core: MakeCore, alias: str, target: str | None) -> None:
    core: Final = make_core(model_list=[deployment("g", "a")], model_group_alias=dict(ALIASES))
    assert core.registry().resolve(alias, kind="alias") == target


def test_hidden_alias_is_left_out_of_the_routable_names(make_core: MakeCore) -> None:
    core: Final = make_core(model_list=[deployment("g", "a")], model_group_alias=dict(ALIASES))
    assert sorted(core.registry().names(kind="groups")) == ["g", "plain", "visible"]


@pytest.mark.asyncio
async def test_alias_to_an_unknown_group_fails_naming_the_target(make_core: MakeCore) -> None:
    core: Final = make_core(model_list=[deployment("g", "a")], model_group_alias={"dangling": "missing"})
    with pytest.raises(
        litellm.BadRequestError, match=re.escape("You passed in model=missing. There are no healthy deployments")
    ):
        await core.select("dangling")


# --- wildcard / pattern groups ---------------------------------------------------------------

WILDCARD_MODEL_LIST: Final = [
    deployment("*", "catch_all", model="openai/*"),
    deployment("anthropic/*", "anthropic_any", model="anthropic/*"),
    deployment("openai/gpt-4o", "exact"),
    deployment("openai/gpt-*", "gpt_any", model="openai/gpt-*"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "expected_id", "expected_group", "expected_model"),
    [
        ("openai/gpt-4o", "exact", "openai/gpt-4o", "openai/exact"),
        ("openai/gpt-4o-mini", "gpt_any", "openai/gpt-*", "openai/gpt-4o-mini"),
        ("anthropic/claude-x", "anthropic_any", "anthropic/*", "anthropic/claude-x"),
        ("gpt-5", "catch_all", "*", "openai/gpt-5"),
        ("whatever/foo", "catch_all", "*", "openai/whatever/foo"),
    ],
)
async def test_select_prefers_an_exact_group_then_the_most_specific_pattern(
    make_core: MakeCore, requested: str, expected_id: str, expected_group: str, expected_model: str
) -> None:
    core: Final = make_core(model_list=list(WILDCARD_MODEL_LIST))
    chosen: Final = await core.select(requested)
    assert chosen["model_info"]["id"] == expected_id  # pyright: ignore[reportIndexIssue]
    assert chosen["model_name"] == expected_group  # pyright: ignore[reportIndexIssue]
    assert chosen["litellm_params"]["model"] == expected_model  # pyright: ignore[reportIndexIssue]


@pytest.mark.asyncio
async def test_completion_through_a_wildcard_calls_the_requested_model(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(model_list=[deployment("openai/*", "wild", model="openai/*")])
    response: Final = await core.acompletion(model="openai/gpt-x", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]
    assert host.deployments_called("acompletion") == ["wild"]
    assert host.calls[-1].model == "openai/gpt-x"
    assert response._hidden_params["additional_headers"]["x-litellm-model-group"] == "openai/gpt-x"


@pytest.mark.asyncio
async def test_a_pattern_that_does_not_match_is_an_unknown_model(make_core: MakeCore) -> None:
    core: Final = make_core(model_list=[deployment("anthropic/*", "anthropic_any", model="anthropic/*")])
    with pytest.raises(litellm.BadRequestError, match="model=openai/gpt-4o"):
        await core.select("openai/gpt-4o")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pattern", "target_model", "requested", "expected_upstream"),
    [
        ("openai/*", "openai/*", "openai/a*b", "openai/a*b"),
        ("team-a/*", "azure/*", "team-a/x*y", "azure/x*y"),
        ("openai/*", "openai/*", "openai/*/*", "openai/*/*"),
        ("p/*/s/*", "openai/*/s/*", "p/a*b/s/c", "openai/a*b/s/c"),
        ("openai/*", "openai/*", "openai/gpt-4o\nfoo", "openai/gpt-4o"),
        ("team-a/*", "azure/*", "team-a/gpt-4o\r\nX-Inject: 1", "azure/gpt-4o\r"),
    ],
)
async def test_wildcard_substitutes_asterisks_once_and_stops_at_newline(
    make_core: MakeCore,
    host: ScriptedHost,
    pattern: str,
    target_model: str,
    requested: str,
    expected_upstream: str,
) -> None:
    core: Final = make_core(model_list=[deployment(pattern, "wild", model=target_model)])
    chosen: Final = await core.select(requested)
    assert isinstance(chosen, Mapping)
    chosen_params: Final = chosen["litellm_params"]
    assert chosen_params["model"] == expected_upstream  # pyright: ignore[reportIndexIssue]  # Deployment params
    healthy: Final = await core.select(requested, kind="healthy")
    assert isinstance(healthy, list) and len(healthy) == 1
    healthy_params: Final = healthy[0]["litellm_params"]
    assert healthy_params["model"] == expected_upstream  # pyright: ignore[reportIndexIssue]  # Deployment params
    for op in ("acompletion", "completion"):
        await core.call(op, {"model": requested, "messages": MESSAGES})
        assert host.calls[-1].model == expected_upstream


@pytest.mark.asyncio
async def test_wildcard_pattern_does_not_match_across_newline(make_core: MakeCore) -> None:
    core: Final = make_core(model_list=[deployment("*-mini", "wild", model="openai/*")])
    with pytest.raises(litellm.BadRequestError):
        await core.select("a\nb-mini")
    with pytest.raises(litellm.BadRequestError):
        await core.call("acompletion", {"model": "a\nb-mini", "messages": MESSAGES})


# --- selecting by deployment id or litellm model --------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("deployment_id", ["a", "b", "c"])
async def test_select_by_deployment_id_returns_that_deployment(make_core: MakeCore, deployment_id: str) -> None:
    core: Final = make_core(model_list=[deployment("g", "a"), deployment("g", "b"), deployment("h", "c")])
    assert await _picked_ids(core, deployment_id) == {deployment_id}


@pytest.mark.asyncio
@pytest.mark.parametrize("deployment_id", ["a", "b"])
async def test_completion_by_deployment_id_calls_that_deployment(
    make_core: MakeCore, host: ScriptedHost, deployment_id: str
) -> None:
    core: Final = make_core(model_list=[deployment("g", "a"), deployment("g", "b")])
    for _ in range(5):
        await core.acompletion(model=deployment_id, messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]
    assert host.deployments_called("acompletion") == [deployment_id] * 5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry", "team_id", "expected_upstream"),
    [
        (deployment("openai/*", "openai/myid", model="openai/az-*"), None, "openai/az-myid"),
        (deployment("openai/*", "gpt-4o-mini", model="openai/*"), None, "openai/gpt-4o-mini"),
        (
            deployment(
                "model_name_T_1",
                "team-a/x*y",
                model="azure/*",
                model_info={"team_id": "T", "team_public_model_name": "team-a/*"},
            ),
            "T",
            "azure/x*y",
        ),
        (
            deployment(
                "gpt-*",
                "gpt-4o-mini",
                model="azure/*",
                model_info={"team_id": "T", "team_public_model_name": "openai/*"},
            ),
            "T",
            "azure/gpt-4o-mini",
        ),
    ],
)
async def test_a_wildcard_deployment_named_by_its_id_is_filled_from_its_own_pattern(
    make_core: MakeCore, host: ScriptedHost, entry: dict[str, object], team_id: str | None, expected_upstream: str
) -> None:
    core: Final = make_core(model_list=[entry])
    requested: Final = str(entry["model_info"]["id"])  # pyright: ignore[reportIndexIssue]  # a model_list entry
    metadata: Final = {"user_api_key_team_id": team_id}
    chosen: Final = await core.select(requested, {"metadata": metadata})
    assert isinstance(chosen, Mapping)
    assert chosen["litellm_params"]["model"] == expected_upstream  # pyright: ignore[reportIndexIssue]  # Deployment params
    for op in ("acompletion", "completion"):
        await core.call(op, {"model": requested, "messages": MESSAGES, "metadata": metadata})
        assert host.calls[-1].model == expected_upstream


OWN_CACHE_FLAGS: Final = {"supports_prompt_caching": False, "supports_openai_prompt_cache_breakpoint": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "aliases", "expected_upstream", "expected_flags"),
    [
        ("openai/luna", {}, "openai/luna", OWN_CACHE_FLAGS),
        ("gpt-4o-mini", {}, "openai/gpt-4o-mini", OWN_CACHE_FLAGS),
        ("gpt-4o", {"gpt-4o": "openai/*"}, "openai/gpt-4o", OWN_CACHE_FLAGS),
        ("nano", {"nano": "openai/gpt-4o"}, "openai/gpt-4o", dict.fromkeys(OWN_CACHE_FLAGS)),
    ],
    ids=["by-id-as-spelled", "by-id-under-its-provider", "by-an-alias-to-its-group", "by-an-alias-to-a-name"],
)
async def test_a_wildcard_served_under_another_name_is_filled_and_keeps_its_own_cache_flags(
    make_core: MakeCore,
    host: ScriptedHost,
    requested: str,
    aliases: dict[str, str],
    expected_upstream: str,
    expected_flags: Mapping[str, object],
) -> None:
    core: Final = make_core(
        model_list=[
            deployment("openai/*", "openai/luna", model="openai/*", model_info=dict(OWN_CACHE_FLAGS)),
            deployment("openai/*", "gpt-4o-mini", model="openai/*", model_info=dict(OWN_CACHE_FLAGS)),
        ],
        model_group_alias=aliases,
        num_retries=0,
    )
    await core.call("acompletion", {"model": requested, "messages": MESSAGES})
    call: Final = host.calls[-1]
    model_info: Final = call.kwargs["model_info"]
    assert call.model == expected_upstream
    assert isinstance(model_info, Mapping)
    assert {flag: model_info.get(flag) for flag in OWN_CACHE_FLAGS} == expected_flags  # pyright: ignore[reportUnknownMemberType]  # the call's model_info


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "aliases", "group_name", "team_id", "expected_upstream"),
    [
        ("gpt-4o", {}, "gpt-4o", None, "openai/gpt-4o"),
        ("gpt-4o", {"gpt-4o": "rg"}, "rg", None, "openai/gpt-4o"),
        ("team-a/fast-alias", {"team-a/fast-alias": "team-a/*"}, "rg", "T", "azure/fast-alias"),
    ],
    ids=["a-routing-group", "an-alias-to-a-routing-group", "an-alias-to-a-team-wildcard"],
)
async def test_a_wildcard_reached_through_a_group_is_filled_from_the_requested_name(
    make_core: MakeCore,
    host: ScriptedHost,
    requested: str,
    aliases: dict[str, str],
    group_name: str,
    team_id: str | None,
    expected_upstream: str,
) -> None:
    core: Final = make_core(
        model_list=[
            deployment("openai/*", "w", model="openai/*"),
            deployment(
                "model_name_T_1",
                "tw",
                model="azure/*",
                model_info={"team_id": "T", "team_public_model_name": "team-a/*"},
            ),
        ],
        routing_groups=[{"group_name": group_name, "models": ["openai/*"], "routing_strategy": "simple-shuffle"}],
        model_group_alias=aliases,
        num_retries=0,
    )
    metadata: Final = {"user_api_key_team_id": team_id}
    await core.call("acompletion", {"model": requested, "messages": MESSAGES, "metadata": metadata})
    assert host.calls[-1].model == expected_upstream


@pytest.mark.asyncio
async def test_select_by_litellm_model_name_finds_the_deployment(make_core: MakeCore) -> None:
    core: Final = make_core(model_list=[deployment("g", "a"), deployment("g", "b")])
    assert await _picked_ids(core, "openai/b") == {"b"}


@pytest.mark.asyncio
async def test_specific_deployment_picks_by_litellm_model_across_groups(make_core: MakeCore) -> None:
    core: Final = make_core(
        model_list=[
            deployment("g1", "c", model="openai/shared"),
            deployment("g2", "d", model="openai/shared"),
            deployment("g3", "e"),
        ]
    )
    assert await _picked_ids(core, "openai/shared", specific_deployment=True) <= {"c", "d"}
    assert await _picked_ids(core, "openai/e", specific_deployment=True) == {"e"}


@pytest.mark.asyncio
async def test_completion_with_specific_deployment_calls_the_named_litellm_model(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    core: Final = make_core(model_list=[deployment("g", "a"), deployment("g", "b")])
    for _ in range(5):
        await core.acompletion(model="openai/b", messages=MESSAGES, specific_deployment=True)  # pyright: ignore[reportAttributeAccessIssue]
    assert host.deployments_called("acompletion") == ["b"] * 5


# --- unknown models ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("op", "request_payload"),
    [
        ("acompletion", {"messages": MESSAGES}),
        ("aembedding", {"input": "hi"}),
        ("atext_completion", {"prompt": "hi"}),
        ("completion", {"messages": MESSAGES}),
        ("embedding", {"input": "hi"}),
    ],
)
async def test_unknown_model_raises_bad_request_naming_the_model(
    make_core: MakeCore, host: ScriptedHost, op: str, request_payload: dict[str, object]
) -> None:
    core: Final = make_core(model_list=[deployment("g", "a")])
    with pytest.raises(litellm.BadRequestError) as raised:
        await core.call(op, {"model": "nope", **request_payload})
    assert (
        str(raised.value)
        == "litellm.BadRequestError: You passed in model=nope. There are no healthy deployments for this model"
    )
    assert raised.value.status_code == 400
    assert host.calls == []


@pytest.mark.asyncio
async def test_select_of_an_unknown_model_raises_bad_request(make_core: MakeCore) -> None:
    core: Final = make_core(model_list=[deployment("g", "a")])
    with pytest.raises(litellm.BadRequestError) as raised:
        await core.select("nope")
    assert raised.value.status_code == 400
    assert raised.value.model == "nope"
    assert "There are no healthy deployments for this model" in str(raised.value)


# --- team-scoped deployments --------------------------------------------------------------------

TEAM_MODEL_LIST: Final = [
    deployment("g", "public"),
    deployment("team-x-group", "team_x", model_info={"team_id": "tx", "team_public_model_name": "g"}),
    deployment("team-y-group", "team_y", model_info={"team_id": "ty", "team_public_model_name": "g"}),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({}, "public"),
        ({"user_api_key_team_id": "tx"}, "team_x"),
        ({"user_api_key_team_id": "ty"}, "team_y"),
        ({"user_api_key_team_id": "unknown-team"}, "public"),
    ],
)
async def test_select_serves_a_team_its_own_deployment_under_the_public_name(
    make_core: MakeCore, metadata: dict[str, str], expected: str
) -> None:
    core: Final = make_core(model_list=list(TEAM_MODEL_LIST))
    assert await _picked_ids(core, "g", request_kwargs={"metadata": metadata}) == {expected}


@pytest.mark.asyncio
@pytest.mark.parametrize(("team_id", "expected"), [("tx", "team_x"), ("ty", "team_y"), ("tz", "public")])
async def test_completion_for_a_team_calls_its_deployment_under_the_public_group(
    make_core: MakeCore, host: ScriptedHost, team_id: str, expected: str
) -> None:
    core: Final = make_core(model_list=list(TEAM_MODEL_LIST))
    await core.acompletion(model="g", messages=MESSAGES, metadata={"user_api_key_team_id": team_id})  # pyright: ignore[reportAttributeAccessIssue]
    assert host.deployments_called("acompletion") == [expected]
    assert host.calls[-1].model_group == "g"


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", [{}, {"user_api_key_team_id": "other"}])
async def test_team_only_public_name_is_unknown_to_other_callers(make_core: MakeCore, metadata: dict[str, str]) -> None:
    core: Final = make_core(
        model_list=[deployment("team-x-group", "team_x", model_info={"team_id": "tx", "team_public_model_name": "pub"})]
    )
    with pytest.raises(litellm.BadRequestError, match="model=pub"):
        await core.select("pub", {"metadata": metadata})
    assert await _picked_ids(core, "pub", request_kwargs={"metadata": {"user_api_key_team_id": "tx"}}) == {"team_x"}


@pytest.mark.parametrize(("team_id", "names"), [(None, []), ("tx", ["pub"])])
def test_team_public_names_are_routable_only_for_their_team(
    make_core: MakeCore, team_id: str | None, names: list[str]
) -> None:
    core: Final = make_core(
        model_list=[deployment("team-x-group", "team_x", model_info={"team_id": "tx", "team_public_model_name": "pub"})]
    )
    assert list(core.registry().names(kind="groups", team_id=team_id)) == names


# --- weights, rpm and tpm under simple-shuffle -----------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("metric", ["weight", "rpm", "tpm"])
async def test_simple_shuffle_never_picks_a_zero_weighted_deployment_beside_a_positive_one(
    make_core: MakeCore, metric: str
) -> None:
    core: Final = make_core(
        model_list=[
            deployment("g", "unset"),
            deployment("g", "positive", **{metric: 5}),
            deployment("g", "zero", **{metric: 0}),
        ]
    )
    assert await _picked_ids(core, "g") == {"positive"}


@pytest.mark.asyncio
async def test_weight_takes_precedence_over_rpm_and_tpm(make_core: MakeCore) -> None:
    core: Final = make_core(
        model_list=[
            deployment("g", "weighted", weight=1, rpm=0, tpm=0),
            deployment("g", "by_limits", weight=0, rpm=100, tpm=100),
        ]
    )
    assert await _picked_ids(core, "g") == {"weighted"}


@pytest.mark.asyncio
async def test_completion_calls_only_the_weighted_deployment(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(model_list=[deployment("g", "a", weight=0), deployment("g", "b", weight=3)])
    for _ in range(10):
        await core.acompletion(model="g", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]
    assert set(host.deployments_called("acompletion")) == {"b"}


@pytest.mark.asyncio
@pytest.mark.parametrize("favoured", ["a", "b"])
async def test_request_router_weights_override_deployment_weights(make_core: MakeCore, favoured: str) -> None:
    core: Final = make_core(model_list=[deployment("g", "a", weight=1), deployment("g", "b", weight=1)])
    picked: Final = await _picked_ids(core, "g", request_kwargs={"_router_weights": {"g": {favoured: 1.0}}})
    assert picked == {favoured}


# --- order --------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_select_picks_only_the_lowest_order(make_core: MakeCore) -> None:
    core: Final = make_core(
        model_list=[
            deployment("g", "second", order=2),
            deployment("g", "first_a", order=1),
            deployment("g", "first_b", order=1),
            deployment("g", "third", order=3),
        ]
    )
    assert await _picked_ids(core, "g") <= {"first_a", "first_b"}


@pytest.mark.asyncio
async def test_completion_calls_only_the_lowest_order(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(model_list=[deployment("g", "second", order=2), deployment("g", "first", order=1)])
    for _ in range(5):
        await core.acompletion(model="g", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]
    assert host.deployments_called("acompletion") == ["first"] * 5


@pytest.mark.asyncio
async def test_next_order_serves_while_the_lowest_order_cools_down(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "second", order=2), deployment("g", "first", order=1)],
        allowed_fails=0,
        num_retries=0,
        cooldown_time=60,
    )
    host.answer("openai/first", rate_limit())
    await _fail_through(core, "first")
    assert await _picked_ids(core, "g") == {"second"}


# --- routing strategies ----------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("routing_strategy", ["least-busy", "usage-based-routing"])
@pytest.mark.parametrize("ids", [("a", "b"), ("b", "a")])
async def test_strategy_without_traffic_picks_the_first_configured_deployment(
    make_core: MakeCore, routing_strategy: str, ids: tuple[str, str]
) -> None:
    core: Final = make_core(
        model_list=[deployment("g", deployment_id) for deployment_id in ids], routing_strategy=routing_strategy
    )
    assert await _picked_ids(core, "g", messages=MESSAGES) == {ids[0]}


@pytest.mark.asyncio
@pytest.mark.parametrize("cheap_first", [True, False])
async def test_cost_based_routing_picks_the_cheapest_deployment(make_core: MakeCore, cheap_first: bool) -> None:
    cheap: Final = deployment("g", "cheap", input_cost_per_token=0.000001, output_cost_per_token=0.000002)
    pricey: Final = deployment("g", "pricey", input_cost_per_token=0.00001, output_cost_per_token=0.00002)
    core: Final = make_core(
        model_list=[cheap, pricey] if cheap_first else [pricey, cheap], routing_strategy="cost-based-routing"
    )
    assert await _picked_ids(core, "g", messages=MESSAGES) == {"cheap"}


@pytest.mark.parametrize("cheap_first", [True, False])
def test_sync_cost_based_routing_picks_the_cheapest_deployment(
    make_core: MakeCore, host: ScriptedHost, cheap_first: bool
) -> None:
    cheap: Final = deployment("g", "cheap", input_cost_per_token=0.000001, output_cost_per_token=0.000002)
    pricey: Final = deployment("g", "pricey", input_cost_per_token=0.00001, output_cost_per_token=0.00002)
    core: Final = make_core(
        model_list=[cheap, pricey] if cheap_first else [pricey, cheap], routing_strategy="cost-based-routing"
    )
    for _ in range(PICKS):
        core.completion(model="g", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]
    assert host.deployments_called() == ["cheap"] * PICKS


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [("tight", "roomy"), ("roomy", "tight")])
async def test_usage_based_v2_skips_a_deployment_whose_tpm_the_request_exceeds(
    make_core: MakeCore, ids: tuple[str, str]
) -> None:
    limits: Final = {"tight": 1, "roomy": 100_000}
    core: Final = make_core(
        model_list=[deployment("g", deployment_id, tpm=limits[deployment_id]) for deployment_id in ids],
        routing_strategy="usage-based-routing-v2",
    )
    assert await _picked_ids(core, "g", messages=MESSAGES) == {"roomy"}


@pytest.mark.asyncio
async def test_usage_based_v2_rate_limits_when_the_request_exceeds_every_tpm(make_core: MakeCore) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a", tpm=1), deployment("g", "b", tpm=1)],
        routing_strategy="usage-based-routing-v2",
    )
    with pytest.raises(
        litellm.RateLimitError, match=re.escape("No deployments available for selected model. Passed model=g")
    ):
        await core.select("g", messages=MESSAGES)  # pyright: ignore[reportCallIssue]


# --- cooldowns ----------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [rate_limit, auth_error, server_error, timeout], ids=lambda e: e.__name__)
async def test_a_deployment_that_failed_past_allowed_fails_is_not_picked(
    make_core: MakeCore, host: ScriptedHost, error: Callable[[], Exception]
) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("g", "b")], allowed_fails=0, num_retries=0, cooldown_time=60
    )
    host.answer("openai/a", error())
    await _fail_through(core, "a")
    assert await _picked_ids(core, "g") == {"b"}


@pytest.mark.asyncio
async def test_completion_avoids_a_cooling_deployment(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("g", "b")], allowed_fails=0, num_retries=0, cooldown_time=60
    )
    host.answer("openai/a", rate_limit())
    await _fail_through(core, "a")
    for _ in range(5):
        await core.acompletion(model="g", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]
    assert host.deployments_called("acompletion") == ["a", "b", "b", "b", "b", "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [bad_request, context_window], ids=lambda e: e.__name__)
async def test_client_errors_do_not_cool_a_deployment_down(
    make_core: MakeCore, host: ScriptedHost, error: Callable[[], Exception]
) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("g", "b")], allowed_fails=0, num_retries=0, cooldown_time=60
    )
    host.answer("openai/a", error())
    await _fail_through(core, "a", times=3)
    assert await core.select("a") is not None
    assert "a" in await _picked_ids(core, "g", times=60)


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed_fails", [1, 2, 3])
async def test_a_deployment_stays_pickable_until_it_fails_more_than_allowed_fails(
    make_core: MakeCore, host: ScriptedHost, allowed_fails: int
) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("g", "b")],
        allowed_fails=allowed_fails,
        num_retries=0,
        cooldown_time=60,
    )
    host.answer("openai/a", rate_limit())
    await _fail_through(core, "a", times=allowed_fails)
    assert "a" in await _picked_ids(core, "g", times=60)
    await _fail_through(core, "a")
    assert await _picked_ids(core, "g") == {"b"}


@pytest.mark.asyncio
async def test_a_single_deployment_group_is_never_cooled_down(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(model_list=[deployment("g", "a")], allowed_fails=0, num_retries=0, cooldown_time=60)
    host.answer("openai/a", rate_limit())
    await _fail_through(core, "a", times=3)
    assert await _picked_ids(core, "g") == {"a"}


@pytest.mark.asyncio
async def test_selecting_a_cooling_deployment_by_id_still_returns_it(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("g", "b")], allowed_fails=0, num_retries=0, cooldown_time=60
    )
    host.answer("openai/a", rate_limit())
    await _fail_through(core, "a")
    assert await _picked_ids(core, "g") == {"b"}
    assert await _picked_ids(core, "a") == {"a"}


async def _all_cooling_core(make_core: MakeCore, host: ScriptedHost) -> RouterCore:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("g", "b")], allowed_fails=0, num_retries=0, cooldown_time=60
    )
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", rate_limit())
    await _fail_through(core, "a")
    await _fail_through(core, "b")
    return core


ALL_COOLING_MESSAGE: Final = (
    "No deployments available for selected model, Try again in 60 seconds. All deployments for selected "
    "model are in cooldown. Passed model=g. pre-call-checks=False, cooldown_list=['a', 'b']"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["select", "acompletion", "completion"])
async def test_every_deployment_cooling_raises_router_rate_limit_error(
    make_core: MakeCore, host: ScriptedHost, entry: str
) -> None:
    core: Final = await _all_cooling_core(make_core, host)
    calls_before: Final = len(host.calls)
    call: Final = core.select("g") if entry == "select" else core.call(entry, {"model": "g", "messages": MESSAGES})
    with pytest.raises(RouterRateLimitError) as raised:
        await call
    assert str(raised.value) == ALL_COOLING_MESSAGE
    assert raised.value.model == "g"
    assert raised.value.cooldown_time == 60
    assert sorted(raised.value.cooldown_list) == ["a", "b"]
    assert len(host.calls) == calls_before


@pytest.mark.asyncio
async def test_cooling_down_one_group_leaves_other_groups_pickable(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("g", "b"), deployment("h", "c"), deployment("h", "d")],
        allowed_fails=0,
        num_retries=0,
        cooldown_time=60,
    )
    host.answer("openai/a", rate_limit())
    host.answer("openai/b", rate_limit())
    await _fail_through(core, "a")
    await _fail_through(core, "b")
    with pytest.raises(RouterRateLimitError):
        await core.select("g")
    assert await _picked_ids(core, "h") <= {"c", "d"}


# --- custom strategies ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_registered_strategy_picks_every_deployment_an_endpoint_call_reaches(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    from litellm.types.router import CustomRoutingStrategyBase

    core: Final = make_core(model_list=[deployment("g", "a"), deployment("g", "b"), deployment("g", "c")])
    seen: Final[list[Mapping[str, object]]] = []  # mutable-ok: the request each pick was asked for

    class HighestId(CustomRoutingStrategyBase):
        async def async_get_available_deployment(
            self,
            model: str,
            messages: list[dict[str, str]] | None = None,  # mutable-ok: the strategy interface's own type
            input: str | list | None = None,  # mutable-ok: the strategy interface's own type
            specific_deployment: bool | None = False,
            request_kwargs: dict | None = None,  # mutable-ok: the strategy interface's own type
        ) -> dict:  # mutable-ok: the strategy interface's own type
            seen.append(dict(request_kwargs or {}))
            deployments: Final = core.get_model_list(model_name=model)  # pyright: ignore[reportAttributeAccessIssue]  # both cores serve the Python core's lookup
            return max(deployments, key=lambda d: d["model_info"]["id"])

        def get_available_deployment(self, model: str) -> dict:  # mutable-ok: the strategy interface's own type
            raise NotImplementedError

    core.register_plugin(HighestId())
    for _ in range(PICKS):
        await core.acompletion(model="g", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    assert set(host.deployments_called("acompletion")) == {"c"}
    # The strategy picks from the whole group: no other core narrowed the pick before it.
    assert len(seen) == PICKS
    assert not any("_retry_skipped_deployment_ids" in request for request in seen)


COLLISION_CHECK_ENV: Final = "LITELLM_ENABLE_CROSS_MODEL_GROUP_COLLISION_CHECK"
SHARED_LITELLM_MODEL_LIST: Final = [
    deployment("chain-a", "a", model="openai/shared"),
    deployment("chain-b", "b", model="openai/shared"),
    deployment("solo", "s1", model="openai/solo"),
    deployment("solo", "s2", model="openai/solo"),
    deployment("backup", "backup", model="openai/backup"),
]


def _collision_core(
    make_core: MakeCore,
    monkeypatch: pytest.MonkeyPatch,
    env: str | None,
    flag: bool | None,
    **arguments: object,  # kwargs-ok: further router constructor arguments
) -> RouterCore:
    if env is None:
        monkeypatch.delenv(COLLISION_CHECK_ENV, raising=False)
    else:
        monkeypatch.setenv(COLLISION_CHECK_ENV, env)
    flag_argument: Final = {} if flag is None else {"enable_cross_model_group_collision_check": flag}
    return make_core(
        model_list=SHARED_LITELLM_MODEL_LIST, model_group_alias={"alias-a": "chain-a"}, **flag_argument, **arguments
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("specific_deployment", [False, True])
@pytest.mark.parametrize(
    ("env", "flag"),
    [(None, None), (None, False), ("false", None), ("not-a-flag", None), ("true", False)],
)
async def test_a_litellm_model_shared_across_groups_spans_them_while_the_check_is_off(
    make_core: MakeCore,
    monkeypatch: pytest.MonkeyPatch,
    env: str | None,
    flag: bool | None,
    specific_deployment: bool,
) -> None:
    core: Final = _collision_core(make_core, monkeypatch, env, flag)
    healthy: Final = await core.select("openai/shared", kind="healthy", specific_deployment=specific_deployment)  # pyright: ignore[reportCallIssue]  # PythonCore's select takes keyword options
    assert ids_of(healthy) == ["a", "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("specific_deployment", [False, True])
@pytest.mark.parametrize(("env", "flag"), [(None, True), ("true", None), ("TRUE", None), ("false", True)])
async def test_a_litellm_model_shared_across_groups_is_refused_while_the_check_is_on(
    make_core: MakeCore,
    monkeypatch: pytest.MonkeyPatch,
    env: str | None,
    flag: bool | None,
    specific_deployment: bool,
) -> None:
    core: Final = _collision_core(make_core, monkeypatch, env, flag)
    with pytest.raises(litellm.BadRequestError) as raised:
        await core.select("openai/shared", specific_deployment=specific_deployment)  # pyright: ignore[reportCallIssue]  # PythonCore's select takes keyword options
    assert raised.value.status_code == 400
    assert raised.value.model == "openai/shared"
    assert "multiple model groups" in str(raised.value)
    assert "chain-" not in str(raised.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "specific_deployment", "expected"),
    [
        ("openai/solo", False, ["s1", "s2"]),
        ("openai/solo", True, ["s1", "s2"]),
        ("chain-a", False, ["a"]),
        ("b", False, ["b"]),
        ("alias-a", False, ["a"]),
    ],
)
async def test_the_collision_check_keeps_unambiguous_requests(
    make_core: MakeCore,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    specific_deployment: bool,
    expected: list[str],
) -> None:
    core: Final = _collision_core(make_core, monkeypatch, None, True)
    healthy: Final = await core.select(name, kind="healthy", specific_deployment=specific_deployment)  # pyright: ignore[reportCallIssue]  # PythonCore's select takes keyword options
    assert ids_of(healthy) == expected


@pytest.mark.asyncio
async def test_the_collision_check_leaves_an_unknown_model_unknown(
    make_core: MakeCore, monkeypatch: pytest.MonkeyPatch
) -> None:
    core: Final = _collision_core(make_core, monkeypatch, None, True)
    with pytest.raises(litellm.BadRequestError) as raised:
        await core.select("openai/none")
    assert "There are no healthy deployments for this model" in str(raised.value)


@pytest.mark.asyncio
async def test_a_completion_naming_a_shared_litellm_model_reaches_no_deployment_while_the_check_is_on(
    make_core: MakeCore, monkeypatch: pytest.MonkeyPatch, host: ScriptedHost
) -> None:
    core: Final = _collision_core(make_core, monkeypatch, None, True)
    with pytest.raises(litellm.BadRequestError):
        await core.acompletion(model="openai/shared", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    assert host.calls == []
    await core.acompletion(model="chain-a", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    assert host.deployments_called("acompletion") == ["a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["acompletion", "completion"])
@pytest.mark.parametrize(
    ("fallback_arguments", "expected"),
    [
        ({"fallbacks": [{"openai/shared": ["backup"]}]}, "backup"),
        ({"default_fallbacks": ["backup"]}, "backup"),
    ],
)
async def test_a_refused_shared_litellm_model_reaches_only_its_configured_fallback(
    make_core: MakeCore,
    monkeypatch: pytest.MonkeyPatch,
    host: ScriptedHost,
    op: str,
    fallback_arguments: dict[str, object],
    expected: str,
) -> None:
    core: Final = _collision_core(make_core, monkeypatch, None, True, **fallback_arguments)
    await core.call(op, {"model": "openai/shared", "messages": MESSAGES})
    assert host.deployments_called(op) == [expected]


def _serving_only(
    endpoint: str,
) -> dict[str, object]:  # mutable-ok: deployment() reads model_info only when it is a dict
    return {"enforce_supported_endpoints": True, "supported_endpoints": [endpoint]}


def _chat_and_embedding_core(make_core: MakeCore, monkeypatch: pytest.MonkeyPatch, flag: bool) -> RouterCore:
    monkeypatch.delenv(COLLISION_CHECK_ENV, raising=False)
    return make_core(
        model_list=[
            deployment("chat-g", "c-1", model="openai/shared", model_info=_serving_only("/v1/chat/completions")),
            deployment("emb-g", "e-1", model="openai/shared", model_info=_serving_only("/v1/embeddings")),
        ],
        num_retries=2,
        retry_after=0,
        disable_cooldowns=True,
        enable_cross_model_group_collision_check=flag,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [False, True])
async def test_a_litellm_model_one_endpoint_serves_retries_a_transient_failure(
    make_core: MakeCore, monkeypatch: pytest.MonkeyPatch, host: ScriptedHost, flag: bool
) -> None:
    core: Final = _chat_and_embedding_core(make_core, monkeypatch, flag)
    host.answer("openai/shared", server_error(), None)
    await core.acompletion(model="openai/shared", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    assert host.deployments_called("acompletion") == ["c-1", "c-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [False, True])
async def test_a_litellm_model_one_endpoint_serves_spends_every_retry(
    make_core: MakeCore, monkeypatch: pytest.MonkeyPatch, host: ScriptedHost, flag: bool
) -> None:
    core: Final = _chat_and_embedding_core(make_core, monkeypatch, flag)
    host.answer("openai/shared", server_error())
    with pytest.raises(litellm.InternalServerError):
        await core.acompletion(model="openai/shared", messages=MESSAGES)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
    assert host.deployments_called("acompletion") == ["c-1", "c-1", "c-1"]
