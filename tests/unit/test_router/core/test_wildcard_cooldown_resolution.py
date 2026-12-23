import httpx
import litellm
import pytest
import respx
from litellm.proxy._types import UserAPIKeyAuth

from litellm.router_utils.pre_call_checks.deployment_affinity_check import DeploymentAffinityCheck
from litellm.types.router import RouterRateLimitError
from tests.unit.router_utils.test_embedding_batch_size_check import _call_embedding, _vllm_embedding_response
from tests.unit.test_router.core.retries_health_helpers import MESSAGES, model_scope
from tests.unit.test_router.core.scripted_host import completion_response, deployment, rate_limit
from tests.unit.test_router.core.test_selection_characterization_session_repin import _affinity_check

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("team", [False, True], ids=["global", "team-only"])
async def test_wildcard_cooldown_scopes_are_used_for_error(make_core, host, team):
    info = {"team_id": "T", "team_public_model_name": "public/*"} if team else {}
    name = "private" if team else "public/*"
    rows = [deployment(name, id, "openai/*", weight=weight, model_info=info) for id, weight in [("w1", 1), ("w2", 0)]]
    core = make_core(model_list=rows, num_retries=0, cooldown_time=5)
    metadata = {"user_api_key_team_id": "T" if team else None}
    host.answer(
        "openai/x",
        *(
            litellm.RateLimitError(
                message="limit",
                llm_provider="openai",
                model="x",
                response=httpx.Response(429, headers={"retry-after": "120"}),
            )
            for _ in range(2)
        ),
    )
    for _ in range(2):
        with pytest.raises(litellm.RateLimitError):
            await core.acompletion(model="public/x", messages=MESSAGES, metadata=metadata)
    assert {(call.deployment_id, call.model) for call in host.calls} == {
        ("w1", "openai/x"),
        ("w2", "openai/x"),
    }
    with pytest.raises(RouterRateLimitError) as refused:
        await core.select("public/x", {"metadata": metadata})
    error = refused.value
    assert (error.cooldown_time, sorted(error.cooldown_list), error.all_deployments_in_cooldown) == (
        120,
        ["w1", "w2"],
        True,
    )


async def test_retry_after_waits_for_the_deployment_that_clears_every_cooldown_first(make_core):
    # A deployment is routable again only once every cooldown it carries has cleared: w1 cools 12s as a
    # whole and 120s for the model, w2 60s for the model, so the model is next tried in 60s, neither
    # w1's shorter cooldown nor its longer one.
    core = make_core(
        model_list=[deployment("public/*", "w1", "openai/*"), deployment("public/*", "w2", "openai/*")],
        num_retries=0,
    )
    cooldowns = core.health().cooldowns
    cooldowns.add_deployment_to_cooldown("w1", Exception("deployment-wide"), 500, 12.0)
    cooldowns.add_deployment_to_cooldown(model_scope("w1", "openai/x"), Exception("model"), 429, 120.0)
    cooldowns.add_deployment_to_cooldown(model_scope("w2", "openai/x"), Exception("model"), 429, 60.0)
    with pytest.raises(RouterRateLimitError) as refused:
        await core.select("public/x", {})
    assert (refused.value.cooldown_time, refused.value.all_deployments_in_cooldown) == (60, True)


@pytest.mark.parametrize("team", [False, True], ids=["global", "team-only"])
async def test_wildcard_cooldown_scopes_are_prefetched(make_core, team):
    info = {"team_id": "T", "team_public_model_name": "public/*"} if team else {}
    name = "private" if team else "public/*"
    rows = [deployment(name, id, "openai/*", model_info=info) for id in ("w1", "w2")]
    core = make_core(model_list=rows)
    assert core.registry().cooldown_ids("public/x", team_id="T" if team else None) == frozenset(
        {"w1", "w2", model_scope("w1", "openai/x"), model_scope("w2", "openai/x")}
    )


async def test_team_wildcard_beats_matching_global_wildcard(make_core, host):
    rows = [
        deployment("public/*", "global", "openai/*"),
        deployment(
            "private", "team-a", "openai/*", weight=1, model_info={"team_id": "T", "team_public_model_name": "public/*"}
        ),
        deployment(
            "private", "team-b", "openai/*", weight=0, model_info={"team_id": "T", "team_public_model_name": "public/*"}
        ),
    ]
    core = make_core(model_list=rows, num_retries=0)
    host.answer("openai/x", rate_limit(), completion_response())
    metadata = {"user_api_key_team_id": "T"}
    with pytest.raises(litellm.RateLimitError):
        await core.acompletion(model="public/x", messages=MESSAGES, metadata=metadata)
    await core.acompletion(model="public/x", messages=MESSAGES, metadata=metadata)
    assert host.deployments_called() == ["team-a", "team-b"]
    assert core.registry().cooldown_ids("public/x", team_id="T") == frozenset(
        {"team-a", "team-b", model_scope("team-a", "openai/x"), model_scope("team-b", "openai/x")}
    )


@pytest.mark.parametrize("team", [False, True], ids=["global", "team-only"])
async def test_wildcard_embedding_waits_for_cooled_uncapped_deployment(team, monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    name = "private" if team else "public/*"
    info = {"team_id": "T", "team_public_model_name": "public/*"} if team else {}
    router = litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "hosted_vllm/*", "api_key": "fake", "api_base": "https://capped.local/v1"},
                "model_info": {**info, "id": "capped", "max_embedding_batch_size": 2},
            },
            {
                "model_name": name,
                "litellm_params": {
                    "model": "hosted_vllm/*",
                    "api_key": "fake",
                    "api_base": "https://uncapped.local/v1",
                },
                "model_info": {**info, "id": "uncapped"},
            },
        ],
        num_retries=0,
    )
    with respx.mock(assert_all_called=False) as mocked:
        capped = mocked.post("https://capped.local/v1/embeddings").mock(return_value=_vllm_embedding_response(3))
        uncapped = mocked.post("https://uncapped.local/v1/embeddings").mock(
            return_value=httpx.Response(429, json={"error": {"message": "rate limited"}})
        )
        kwargs = {
            "model": "public/bge-m3",
            "input": ["a", "b", "c"],
            "metadata": {"user_api_key_team_id": "T" if team else None},
        }
        with pytest.raises(litellm.RateLimitError):
            await _call_embedding(router, sync=False, **kwargs)
        with pytest.raises(RouterRateLimitError):
            await _call_embedding(router, sync=False, **kwargs)
        assert (capped.call_count, uncapped.call_count) == (0, 1)


@pytest.mark.parametrize("public", ["openai/*", "public/*"])
async def test_failover_repins_when_public_and_served_names_differ(make_core, host, public):
    core = make_core(
        model_list=[deployment(public, "a", "openai/*"), deployment(public, "b", "openai/*")],
        optional_pre_call_checks=["session_affinity"],
        session_affinity_repin_on_failover=True,
        num_retries=1,
    )
    check = _affinity_check(core)
    key = DeploymentAffinityCheck.get_session_affinity_cache_key(public, "s", "c")
    await check.pins.set(key, {"model_id": "a"}, 3600)
    host.answer("openai/x", rate_limit(), completion_response(), completion_response())
    await core.acompletion(
        model=public.replace("*", "x"), messages=MESSAGES, metadata={"session_id": "s", "user_api_key_hash": "c"}
    )
    assert host.deployments_called() == ["a", "b"]
    assert await check.pins.get(key) == {"model_id": "b"}


@pytest.mark.parametrize("overlap", [False, True], ids=["no-wildcard", "matching-wildcard"])
async def test_named_routing_group_error_ignores_unselected_wildcard(make_core, host, overlap):
    rows = [deployment("m1", "d1"), deployment("m2", "d2")]
    if overlap:
        rows.append(deployment("openai/*", "unselected", "openai/*"))
    core = make_core(
        model_list=rows,
        routing_groups=[{"group_name": "openai/rg", "models": ["m1", "m2"], "routing_strategy": "simple-shuffle"}],
        allowed_fails=0,
        num_retries=0,
        cooldown_time=45,
    )
    host.answer("openai/d1", rate_limit())
    host.answer("openai/d2", rate_limit())
    for _ in range(2):
        with pytest.raises(litellm.RateLimitError):
            await core.acompletion(model="openai/rg", messages=MESSAGES)
    with pytest.raises(RouterRateLimitError) as refused:
        await core.select("openai/rg", {})
    assert set(host.deployments_called()) == {"d1", "d2"}
    assert refused.value.type == "rate_limit_error"
    assert refused.value.all_deployments_in_cooldown is False


@pytest.mark.parametrize("overlap", [False, True], ids=["no-wildcard", "matching-wildcard"])
async def test_exact_team_public_name_error_ignores_unselected_wildcard(make_core, host, overlap):
    rows = [
        deployment("private", id, f"openai/{id}", model_info={"team_id": "T", "team_public_model_name": "public/x"})
        for id in ("d1", "d2")
    ]
    if overlap:
        rows.append(deployment("public/*", "unselected", "openai/*"))
    core = make_core(model_list=rows, allowed_fails=0, num_retries=0, cooldown_time=45)
    host.answer("openai/d1", rate_limit())
    host.answer("openai/d2", rate_limit())
    metadata = {"user_api_key_team_id": "T"}
    for _ in range(2):
        with pytest.raises(litellm.RateLimitError):
            await core.acompletion(model="public/x", messages=MESSAGES, metadata=metadata)
    with pytest.raises(RouterRateLimitError) as refused:
        await core.select("public/x", {"metadata": metadata})
    assert set(host.deployments_called()) == {"d1", "d2"}
    assert refused.value.type == "rate_limit_error"
    assert refused.value.all_deployments_in_cooldown is False


async def test_alias_to_wildcard_group_prefetches_the_concrete_served_model(make_core):
    core = make_core(
        model_list=[deployment("openai/*", "w1", "openai/*"), deployment("openai/*", "w2", "openai/*")],
        model_group_alias={"gpt-4o": "openai/*"},
    )
    assert core.registry().cooldown_ids("gpt-4o") == frozenset(
        {"w1", "w2", model_scope("w1", "openai/gpt-4o"), model_scope("w2", "openai/gpt-4o")}
    )


async def test_alias_to_wildcard_group_reports_the_concrete_model_cooling(make_core, host):
    core = make_core(
        model_list=[
            deployment("openai/*", "w1", "openai/*", weight=1),
            deployment("openai/*", "w2", "openai/*", weight=0),
        ],
        model_group_alias={"gpt-4o": "openai/*"},
        num_retries=0,
    )
    host.answer("openai/gpt-4o", rate_limit(), rate_limit())
    for _ in range(2):
        with pytest.raises(litellm.RateLimitError):
            await core.acompletion(model="gpt-4o", messages=MESSAGES)
    assert [(call.deployment_id, call.model) for call in host.calls] == [
        ("w1", "openai/gpt-4o"),
        ("w2", "openai/gpt-4o"),
    ]
    with pytest.raises(RouterRateLimitError) as refused:
        await core.select("gpt-4o", {})
    assert refused.value.all_deployments_in_cooldown is True
    assert sorted(refused.value.cooldown_list) == ["w1", "w2"]


async def test_proxy_admin_exact_team_name_ignores_cooled_unselected_wildcard(make_core, host):
    rows = [
        deployment("private", id, f"openai/{id}", model_info={"team_id": "T", "team_public_model_name": "public/x"})
        for id in ("d1", "d2")
    ] + [
        deployment("public/*", "w1", "openai/*", weight=1),
        deployment("public/*", "w2", "openai/*", weight=0),
    ]
    core = make_core(model_list=rows, allowed_fails=0, num_retries=0)
    host.answer("openai/x", rate_limit(), rate_limit())
    for _ in range(2):
        with pytest.raises(litellm.RateLimitError):
            await core.acompletion(model="public/x", messages=MESSAGES)
    assert host.deployments_called() == ["w1", "w2"]
    admin = {"metadata": {"user_api_key_auth": UserAPIKeyAuth(user_role="proxy_admin")}}
    with pytest.raises(RouterRateLimitError) as refused:
        await core.select("public/x", admin)
    assert refused.value.all_deployments_in_cooldown is False
    assert refused.value.type == "rate_limit_error"


async def test_alias_to_pattern_uses_each_resolved_copy_for_cooldowns(make_core, host):
    core = make_core(
        model_list=[
            deployment("openai/*", "a", "openai/gpt-5.6-*", weight=1),
            deployment("openai/*", "b", "openai/gpt-5.6-*", weight=0),
        ],
        model_group_alias={"openai/luna": "openai/*"},
        num_retries=0,
    )
    host.answer("openai/gpt-5.6-luna", rate_limit(), rate_limit())
    for _ in range(2):
        with pytest.raises(litellm.RateLimitError):
            await core.acompletion(model="openai/luna", messages=MESSAGES)
    assert [(call.deployment_id, call.model) for call in host.calls] == [
        ("a", "openai/gpt-5.6-luna"),
        ("b", "openai/gpt-5.6-luna"),
    ]
    with pytest.raises(RouterRateLimitError) as refused:
        await core.select("openai/luna", {})
    assert refused.value.all_deployments_in_cooldown is True
    assert sorted(refused.value.cooldown_list) == ["a", "b"]


async def test_alias_to_pattern_repins_after_failover(make_core, host):
    core = make_core(
        model_list=[
            deployment("openai/*", "a", "openai/gpt-5.6-*"),
            deployment("openai/*", "b", "openai/gpt-5.6-*"),
        ],
        model_group_alias={"openai/luna": "openai/*"},
        optional_pre_call_checks=["session_affinity"],
        session_affinity_repin_on_failover=True,
        num_retries=1,
    )
    check = _affinity_check(core)
    key = DeploymentAffinityCheck.get_session_affinity_cache_key("openai/*", "s", "c")
    await check.pins.set(key, {"model_id": "a"}, 3600)
    host.answer("openai/gpt-5.6-luna", rate_limit(), completion_response())
    await core.acompletion(
        model="openai/luna", messages=MESSAGES, metadata={"session_id": "s", "user_api_key_hash": "c"}
    )
    assert host.deployments_called() == ["a", "b"]
    assert await check.pins.get(key) == {"model_id": "b"}


async def test_specific_deployment_error_ignores_matching_wildcard(make_core, host):
    core = make_core(
        model_list=[
            deployment("fixed", "d1", "openai/x", weight=1),
            deployment("fixed", "d2", "openai/x", weight=0),
            deployment("openai/*", "w1", "openai/*", weight=1),
            deployment("openai/*", "w2", "openai/*", weight=0),
        ],
        allowed_fails=0,
        num_retries=0,
    )
    host.answer("openai/x", rate_limit(), rate_limit(), rate_limit(), rate_limit())
    for name in ("openai/x", "openai/x", "fixed", "fixed"):
        with pytest.raises(litellm.RateLimitError):
            await core.acompletion(model=name, messages=MESSAGES)
    assert host.deployments_called() == ["w1", "w2", "d1", "d2"]
    with pytest.raises(RouterRateLimitError) as refused:
        await core.select("openai/x", {}, specific_deployment=True)
    assert refused.value.all_deployments_in_cooldown is False
    assert refused.value.type == "rate_limit_error"


async def test_wildcard_queue_expiry_reports_the_cooling_deployments(make_core, host):
    core = make_core(
        model_list=[
            deployment("public/*", "w1", "openai/*", weight=1),
            deployment("public/*", "w2", "openai/*", weight=0),
        ],
        allowed_fails=0,
        num_retries=0,
    )
    host.answer("openai/x", rate_limit(), rate_limit())
    for _ in range(2):
        with pytest.raises(litellm.RateLimitError):
            await core.acompletion(model="public/x", messages=MESSAGES)
    assert host.deployments_called() == ["w1", "w2"]
    error = core._failure_error({"error_kind": "no_healthy_deployments"}, "public/x", None, request={})
    assert isinstance(error, RouterRateLimitError)
    assert error.all_deployments_in_cooldown is True
    assert sorted(error.cooldown_list) == ["w1", "w2"]


async def test_routing_group_queue_expiry_ignores_a_cooling_unselected_wildcard(make_core, host):
    core = make_core(
        model_list=[
            deployment("m1", "d1"),
            deployment("m2", "d2"),
            deployment("openai/*", "w1", "openai/*", weight=1),
            deployment("openai/*", "w2", "openai/*", weight=0),
        ],
        routing_groups=[{"group_name": "rg", "models": ["m1", "m2"], "routing_strategy": "simple-shuffle"}],
        allowed_fails=0,
        num_retries=0,
    )
    # Cool the wildcard route (never part of group "rg").
    host.answer("openai/x", rate_limit(), rate_limit())
    for _ in range(2):
        with pytest.raises(litellm.RateLimitError):
            await core.acompletion(model="openai/x", messages=MESSAGES)
    assert host.deployments_called() == ["w1", "w2"]
    # A host-built queue-expiry error for the named group names the group's ids, not the cooling
    # wildcard, so it reports no cooldown.
    error = core._failure_error({"error_kind": "no_healthy_deployments"}, "rg", None, request={})
    assert isinstance(error, RouterRateLimitError)
    assert error.all_deployments_in_cooldown is False
    assert error.cooldown_list == []
    assert error.type == "rate_limit_error"


async def test_routing_group_error_lists_its_wildcard_members_cooling_for_the_served_model(make_core):
    # Both members of the routing group cool for the model the group's name fills them in with, so the refusal
    # names them, while it still answers for the group its name resolves to rather than for those members.
    core = make_core(
        model_list=[
            deployment("public/*", "w1", "openai/*", weight=1),
            deployment("public/*", "w2", "openai/*", weight=0),
        ],
        routing_groups=[{"group_name": "public/x", "models": ["public/*"], "routing_strategy": "simple-shuffle"}],
        num_retries=0,
    )
    for id in ("w1", "w2"):
        core.health().cooldowns.add_deployment_to_cooldown(model_scope(id, "openai/x"), Exception("model"), 429, 60.0)
    with pytest.raises(RouterRateLimitError) as refused:
        await core.select("public/x", {})
    assert sorted(refused.value.cooldown_list) == ["w1", "w2"]


async def test_wildcard_model_cooldown_does_not_cool_a_deployment_named_like_the_scope(make_core, host):
    # Before the namespaced key, wildcard "w1" cooling for "openai/x" wrote "w1:model:openai/x",
    # the exact bare id of the named deployment below, so it was cooled too. The model-cooldown:
    # namespace keeps the scope distinct from any bare deployment id.
    collision = "w1:model:openai/x"
    core = make_core(
        model_list=[
            deployment("public/*", "w1", "openai/*", weight=1),
            deployment("public/*", "w2", "openai/*", weight=0),
            deployment("named", collision, "openai/named", weight=1),
            deployment("named", "n2", "openai/named", weight=0),
        ],
        allowed_fails=0,
        num_retries=0,
    )
    host.answer("openai/x", rate_limit())
    with pytest.raises(litellm.RateLimitError):
        await core.acompletion(model="public/x", messages=MESSAGES)
    await core.acompletion(model="named", messages=MESSAGES)
    assert host.deployments_called() == ["w1", collision]


async def test_a_named_deployment_can_equal_the_encoded_model_scope(make_core, host):
    collision = 'model-cooldown:["w1","openai/x"]'
    core = make_core(
        model_list=[
            deployment("public/*", "w1", "openai/*", weight=1),
            deployment("public/*", "w2", "openai/*", weight=0),
            deployment("named", collision, "openai/named", weight=1),
            deployment("named", "n2", "openai/named", weight=0),
        ],
        allowed_fails=0,
        num_retries=0,
    )
    host.answer("openai/x", rate_limit())
    with pytest.raises(litellm.RateLimitError):
        await core.acompletion(model="public/x", messages=MESSAGES)
    await core.acompletion(model="named", messages=MESSAGES)
    assert host.deployments_called() == ["w1", collision]
