"""
Unit tests for auto router management endpoints
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import ValidationError

import litellm
import litellm.llms.custom_httpx.http_handler as http_handler
import litellm.router_strategy.complexity_router.complexity_router as complexity_module
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints import auto_router_endpoints
from litellm.proxy.management_endpoints.auto_router_endpoints import (
    preview_auto_router_routing,
)
from litellm.router import Router
from litellm.router_strategy.complexity_router import ComplexityRouter
from litellm.router_strategy.complexity_router.jev_classifier import (
    JevChoiceAnswer,
    JevClassifierClient,
    JevSystemOneResponse,
)
from litellm.router_strategy.complexity_router.request_models import AutoRouterRoutingTestRequest
from litellm.types.management_endpoints.auto_router_endpoints import AutoRouterBenchmarksResponse
from litellm.types.router import Deployment
from litellm.types.utils import Choices, Message, ModelResponse
from tests.unit.proxy.rust_auth_stores import FakeTeamStore, RustAuthStores, install_rust_auth_stores

ROUTING_HTTP_REQUEST: Final = Request(
    {"type": "http", "method": "POST", "path": "/auto_router/test_routing", "headers": []}
)

ADMIN = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, api_key="sk-test", user_id="admin")


def _deployment(model_name: str, model: str, *, db_model: bool) -> dict[str, object]:
    """One entry as `Router.model_list` holds it, for either origin."""
    return {
        "model_name": model_name,
        "litellm_params": {"model": model},
        "model_info": {"id": f"{model_name}-{int(db_model)}", "db_model": db_model},
    }


TIERS = {
    "SIMPLE": ["cheap-model"],
    "MEDIUM": ["mid-model"],
    "COMPLEX": ["strong-model"],
    "REASONING": ["reasoning-model"],
}


ROUTER_MODEL_LIST = [
    {"model_name": name, "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "fake-key"}}
    for name in ("cheap-model", "mid-model", "strong-model", "reasoning-model")
]


def _router() -> Router:
    return Router(model_list=ROUTER_MODEL_LIST)


def _recording_router(classified_tier: str) -> tuple[Router, list[dict]]:
    """A real router that records the classifier calls the endpoint makes instead of sending them.

    Injected at the same `proxy_server.llm_router` boundary the endpoint reads, so model resolution
    and the key's model-access checks still run against a genuine Router.
    """
    recorded_calls: Final[list[dict]] = []

    async def record(model, messages, stream=False, **kwargs):
        recorded_calls.append({"model": model, "messages": messages, **kwargs})
        return ModelResponse(
            choices=[Choices(message=Message(content=f'{{"tier": "{classified_tier}"}}'))],
            model=model,
        )

    router: Final = Router(model_list=ROUTER_MODEL_LIST)
    router.acompletion = AsyncMock(side_effect=record)
    return router, recorded_calls


def _request_from(body: Mapping[str, object], **config_overrides: object) -> AutoRouterRoutingTestRequest:
    return AutoRouterRoutingTestRequest.model_validate(
        {
            **body,
            "complexity_router_config": {"tiers": TIERS, "classifier_type": "heuristic", **config_overrides},
        }
    )


def _request(prompt: str, **config_overrides: object) -> AutoRouterRoutingTestRequest:
    return _request_from({"prompt": prompt}, **config_overrides)


async def _route_body(body: Mapping[str, object], monkeypatch: pytest.MonkeyPatch, **config_overrides: object):
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", _router())
    return await preview_auto_router_routing(
        http_request=ROUTING_HTTP_REQUEST,
        data=_request_from(body, **config_overrides),
        user_api_key_dict=ADMIN,
    )


async def _route(prompt: str, monkeypatch: pytest.MonkeyPatch, **config_overrides: object):
    return await _route_body({"prompt": prompt}, monkeypatch, **config_overrides)


AGENTIC_MESSAGES = [
    {"role": "system", "content": "You are a database migration assistant for a payments ledger"},
    {"role": "user", "content": "duplicate ledger postings since the celery upgrade, same event_id twice"},
    {"role": "assistant", "content": "The idempotency index is not unique, so two workers both insert"},
    {"role": "user", "content": "ok do it"},
]

PLAN_MODE_TOOLS = [{"type": "function", "function": {"name": "exit_plan_mode", "description": "Leave plan mode"}}]


async def _classifier_user_payload(body: Mapping[str, object], monkeypatch: pytest.MonkeyPatch) -> str:
    """The variable half of the classifier call this body produces."""
    from litellm.proxy import proxy_server

    router, recorded_calls = _recording_router("SIMPLE")
    monkeypatch.setattr(proxy_server, "llm_router", router)

    await preview_auto_router_routing(
        http_request=ROUTING_HTTP_REQUEST,
        data=_request_from(body, classifier_type="llm", classifier_llm_config={"model": "classifier-model"}),
        user_api_key_dict=ADMIN,
    )
    return recorded_calls[0]["messages"][1]["content"]


@pytest.mark.parametrize(
    "tiers,config_default,explicit_default,expected",
    (
        ({"SIMPLE": "cheap-model", "MEDIUM": "mid-model"}, None, None, "mid-model"),
        ({"SIMPLE": ["cheap-model"], "MEDIUM": ["mid-model", "strong-model"]}, None, None, "mid-model"),
        ({"SIMPLE": ["cheap-model"], "MEDIUM": []}, None, None, "cheap-model"),
        ({"SIMPLE": "cheap-model"}, None, None, "cheap-model"),
        ({"MEDIUM": "mid-model"}, "cheap-model", None, "cheap-model"),
        ({"MEDIUM": "mid-model"}, "cheap-model", "strong-model", "strong-model"),
        ({"MEDIUM": "mid-model"}, None, "strong-model", "strong-model"),
        ({}, "cheap-model", None, "cheap-model"),
        ({}, None, "strong-model", "strong-model"),
    ),
)
@pytest.mark.asyncio
async def test_preview_and_serving_share_default_model_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tiers: Mapping[str, object],
    config_default: str | None,
    explicit_default: str | None,
    expected: str,
):
    from litellm.router_strategy.auto_router.auto_router_model_naming import validate_complexity_router_config_write
    from litellm.types.management_endpoints.auto_router_endpoints import ComplexityRouterConfigValidationRequest

    config: Final = {
        "tiers": tiers,
        "default_model": config_default,
        "classifier_type": "llm",
        "classifier_fallback": "default_model",
        "classifier_llm_config": {"model": "unconfigured-classifier"},
    }
    assert validate_complexity_router_config_write(config) is None
    verdict: Final = await auto_router_endpoints.validate_complexity_router_config(
        ComplexityRouterConfigValidationRequest(complexity_router_config=config), ADMIN
    )
    assert verdict.valid and verdict.error is None
    serving: Final = _router()
    serving.init_complexity_router_deployment(
        Deployment(
            model_name="default-parity",
            litellm_params={
                "model": "auto_router/complexity_router",
                "complexity_router_config": config,
                "complexity_router_default_model": explicit_default,
            },
            model_info={"id": "default-parity"},
        )
    )
    strategy: Final = serving.registry().plugins("complexity")["default-parity"][0].strategy
    assert strategy.config.default_model == expected
    decision: Final = await strategy.async_pre_routing_hook(
        model="default-parity", messages=[{"role": "user", "content": "hello"}], request_kwargs={}
    )
    assert decision is not None and decision.model == expected
    monkeypatch.setattr(proxy_server, "llm_router", serving)
    preview: Final = await preview_auto_router_routing(
        http_request=ROUTING_HTTP_REQUEST,
        data=AutoRouterRoutingTestRequest.model_validate(
            {"prompt": "hello", "complexity_router_config": config, "default_model": explicit_default}
        ),
        user_api_key_dict=ADMIN,
    )
    assert preview.routed_model == expected
    assert preview.routing_decision["cause"] == "default_model_fallback"


@pytest.mark.asyncio
async def test_preview_missing_unresolvable_default_is_a_config_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(proxy_server, "llm_router", _router())
    with pytest.raises(HTTPException) as error:
        await preview_auto_router_routing(
            http_request=ROUTING_HTTP_REQUEST,
            data=_request(
                "hello",
                tiers={},
                classifier_type="llm",
                classifier_fallback="default_model",
                classifier_llm_config={"model": "unconfigured-classifier"},
            ),
            user_api_key_dict=ADMIN,
        )
    assert error.value.status_code == 400
    assert "requires a default model" in error.value.detail["error"]


@pytest.mark.asyncio
async def test_simple_prompt_routes_to_the_simple_tier(monkeypatch: pytest.MonkeyPatch):
    response = await _route("what is 2+2", monkeypatch)

    assert response.routed_model == "cheap-model"
    assert response.routed_model_configured is True
    assert response.routing_decision["tier"] == "SIMPLE"
    assert response.routing_decision["cause"] == "heuristic_scorer"
    assert response.routing_decision["routed_model"] == "cheap-model"
    assert "score" in response.routing_decision


@pytest.mark.asyncio
async def test_reasoning_markers_route_to_the_reasoning_tier(monkeypatch: pytest.MonkeyPatch):
    response = await _route(
        "think step by step and explain your reasoning about sharding this table",
        monkeypatch,
    )

    assert response.routed_model == "reasoning-model"
    assert response.routing_decision["tier"] == "REASONING"


@pytest.mark.asyncio
async def test_keyword_rule_beats_the_heuristic_scorer(monkeypatch: pytest.MonkeyPatch):
    response = await _route(
        "what is 2+2",
        monkeypatch,
        keyword_tier_rules=[{"keywords": ["2+2"], "tier": "COMPLEX"}],
    )

    assert response.routed_model == "strong-model"
    assert response.routing_decision["cause"] == "literal_keyword_match"
    assert response.routing_decision["matched_keyword"] == "2+2"


@pytest.mark.asyncio
async def test_escalation_keyword_bumps_the_classified_tier(monkeypatch: pytest.MonkeyPatch):
    response = await _route("what is 2+2, ultrathink", monkeypatch, escalation_keywords=["ultrathink"])

    assert response.routed_model == "mid-model"
    assert response.routing_decision["escalated"] is True
    assert response.routing_decision["escalation_keyword"] == "ultrathink"


@pytest.mark.parametrize(
    "default_model,expected,configured", ((None, "mid-model", True), ("never-configured", "never-configured", False))
)
@pytest.mark.asyncio
async def test_tier_model_missing_from_the_proxy_is_reported(
    monkeypatch: pytest.MonkeyPatch, default_model: str | None, expected: str, configured: bool
):
    response = await _route(
        "what is 2+2", monkeypatch, tiers={**TIERS, "SIMPLE": ["never-configured"]}, default_model=default_model
    )

    assert response.routed_model == expected
    assert response.routed_model_configured is configured


@pytest.mark.parametrize(("served", "configured"), (("strong-model", False), ("mid-model", True)))
@pytest.mark.asyncio
async def test_a_team_alias_is_configured_only_when_its_key_can_call_the_model_chat_sends_it_to(
    monkeypatch: pytest.MonkeyPatch, served: str, configured: bool
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", _router())
    caller: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        api_key="sk-test",
        user_id="admin",
        team_id="team-aliases",
        models=["cheap-model", "mid-model"],
        team_models=["mid-model"],
        team_model_aliases={"fast": "cheap-model"},
        router_settings={"model_group_alias": {"fast": served}},
    )

    response: Final = await preview_auto_router_routing(
        http_request=ROUTING_HTTP_REQUEST,
        data=_request("what is 2+2", tiers={**TIERS, "SIMPLE": ["fast"]}, default_model="fast"),
        user_api_key_dict=caller,
    )

    assert response.routed_model == "fast"
    assert response.routed_model_configured is configured


@pytest.mark.asyncio
async def test_llm_classifier_call_is_billed_to_the_calling_key(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    router = _router()
    calls: list[dict] = []

    async def fake_acompletion(**kwargs):
        calls.append(kwargs)
        return ModelResponse(
            choices=[Choices(message=Message(content='{"tier": "COMPLEX"}'))],
            model="classifier-model",
        )

    monkeypatch.setattr(router, "acompletion", fake_acompletion)
    monkeypatch.setattr(proxy_server, "llm_router", router)

    response = await preview_auto_router_routing(
        http_request=ROUTING_HTTP_REQUEST,
        data=_request(
            "what is 2+2",
            classifier_type="llm",
            classifier_llm_config={"model": "classifier-model"},
        ),
        user_api_key_dict=ADMIN,
    )

    assert response.routed_model == "strong-model"
    assert len(calls) == 1
    assert calls[0]["metadata"]["user_api_key"] == ADMIN.api_key
    assert calls[0]["metadata"]["user_api_key_user_id"] == ADMIN.user_id


@pytest.mark.asyncio
async def test_a_full_turn_is_classified_on_its_system_prompt_and_prior_turns(monkeypatch: pytest.MonkeyPatch):
    """A dry run over `messages` must produce the classifier call the serving path produces.

    The `prompt` shorthand for the same final ask is the negative class: it carries neither the
    caller's system prompt nor the conversation it continues, which is why a real agentic turn
    reduced to its last sentence classifies as trivial.
    """
    full_turn = await _classifier_user_payload({"messages": AGENTIC_MESSAGES}, monkeypatch)
    last_sentence_only = await _classifier_user_payload({"prompt": "ok do it"}, monkeypatch)

    assert "You are a database migration assistant for a payments ledger" in full_turn
    assert "duplicate ledger postings since the celery upgrade" in full_turn
    assert full_turn.endswith("Classify this message:\nok do it")

    assert "database migration assistant" not in last_sentence_only
    assert "duplicate ledger postings" not in last_sentence_only
    assert last_sentence_only.endswith("Classify this message:\nok do it")


@pytest.mark.asyncio
async def test_a_top_level_system_prompt_is_not_classified_as_the_ask(monkeypatch: pytest.MonkeyPatch):
    """An Anthropic body carries `system` beside its messages, and the serving path leaves it
    there: it reaches the raw-body scan, never the ask the classifier is asked to rate."""
    payload = await _classifier_user_payload(
        {"messages": [{"role": "user", "content": "ok do it"}], "system": "You migrate payment ledgers"},
        monkeypatch,
    )

    assert payload.endswith("Classify this message:\nok do it")
    assert "You migrate payment ledgers" not in payload


@pytest.mark.parametrize(
    "body, expected_model",
    [
        pytest.param({"prompt": "what is 2+2", "tools": PLAN_MODE_TOOLS}, "strong-model", id="tools-carry-it"),
        pytest.param(
            {"prompt": "what is 2+2", "system": 'You are currently running in "Plan" mode.'},
            "strong-model",
            id="system-carries-it",
        ),
        pytest.param({"prompt": "what is 2+2"}, "cheap-model", id="neither-carries-it"),
        pytest.param(
            {"prompt": "what is 2+2", "tools": [{"type": "function", "function": {"name": "Bash"}}]},
            "cheap-model",
            id="unrelated-tool",
        ),
    ],
)
@pytest.mark.asyncio
async def test_the_plan_mode_floor_sees_the_tools_and_system_the_request_carries(
    monkeypatch: pytest.MonkeyPatch, body: dict, expected_model: str
):
    response = await _route_body(body, monkeypatch, plan_mode_min_tier="COMPLEX")

    assert response.routed_model == expected_model


def test_the_wire_body_hands_out_the_same_messages_the_hook_classifies():
    """The routing hook reads messages twice, as its own argument and through the raw-body scan.
    One value, so the two can never disagree."""
    request = _request_from({"messages": AGENTIC_MESSAGES})

    assert request.wire_body()["messages"] is request.messages


def test_a_prompt_is_carried_as_one_user_turn():
    assert _request_from({"prompt": "what is 2+2"}).messages == [{"role": "user", "content": "what is 2+2"}]


@pytest.mark.parametrize(
    "message",
    [
        pytest.param({"content": "hi"}, id="no-role"),
        pytest.param({"role": 123, "content": "hi"}, id="role-not-a-string"),
        pytest.param({"role": "   ", "content": "hi"}, id="blank-role"),
        pytest.param({"role": "user", "content": {"weird": 1}}, id="content-neither-text-nor-blocks"),
    ],
)
def test_a_message_no_surface_would_accept_is_rejected(message: dict):
    """The serving path 400s on each of these, so a routed tier here would be a promise it breaks."""
    with pytest.raises(ValidationError):
        _request_from({"messages": [message]})


@pytest.mark.parametrize(
    "message",
    [
        pytest.param({"role": "user", "content": "ok do it"}, id="text-content"),
        pytest.param({"role": "user", "content": [{"type": "text", "text": "ok"}]}, id="block-content"),
        pytest.param(
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function"}]},
            id="null-content-with-tool-calls",
        ),
        pytest.param({"role": "user", "content": "hi", "cache_control": {"type": "ephemeral"}}, id="unknown-key"),
    ],
)
def test_a_message_a_serving_surface_accepts_is_kept(message: dict):
    """The serving path returns 200 for each of these, and none of their keys are translated."""
    assert _request_from({"messages": [message]}).messages == [message]


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({}, id="neither"),
        pytest.param({"prompt": "hi", "messages": [{"role": "user", "content": "hi"}]}, id="both"),
        pytest.param({"prompt": "   "}, id="blank-prompt"),
        pytest.param({"messages": []}, id="empty-messages"),
    ],
)
def test_a_request_must_carry_exactly_one_usable_conversation(body: dict):
    with pytest.raises(ValidationError):
        _request_from(body)


@pytest.mark.parametrize(
    "config_overrides",
    [
        {"classifier_type": "llm", "classifier_llm_config": {"model": "classifier-model"}},
        {
            "classifier_type": "capability",
            "classifier_llm_config": {"model": "classifier-model"},
            "capability_classifier_config": {
                "efficient_tier": "SIMPLE",
                "capable_tier": "REASONING",
                "base_threshold": 0.5,
            },
        },
        {
            "semantic_keyword_matching": True,
            "embedding_model": "classifier-model",
            "keyword_tier_rules": [{"keywords": ["2+2"], "tier": "COMPLEX"}],
        },
    ],
)
@pytest.mark.asyncio
async def test_a_key_that_cannot_call_the_classifier_model_is_rejected_before_it_is_called(
    monkeypatch: pytest.MonkeyPatch, config_overrides: dict
):
    import litellm.proxy.proxy_server as proxy_server

    router = _router()
    calls: list[dict] = []

    async def fail_if_called(**kwargs):
        calls.append(kwargs)
        raise AssertionError("the classifier must not be called by a key that cannot call it")

    monkeypatch.setattr(router, "acompletion", fail_if_called)
    monkeypatch.setattr(router, "aembedding", fail_if_called)
    monkeypatch.setattr(proxy_server, "llm_router", router)

    with pytest.raises(ProxyException) as exc_info:
        await preview_auto_router_routing(
            http_request=ROUTING_HTTP_REQUEST,
            data=_request("what is 2+2", **config_overrides),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN,
                api_key="sk-restricted",
                user_id="admin",
                models=["cheap-model"],
            ),
        )

    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied
    assert calls == []


@pytest.mark.asyncio
async def test_a_key_over_its_budget_cannot_run_a_classifier_config(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    router = _router()
    calls: list[dict] = []

    async def fail_if_called(**kwargs):
        calls.append(kwargs)
        raise AssertionError("an exhausted key must not reach the classifier")

    monkeypatch.setattr(router, "acompletion", fail_if_called)
    monkeypatch.setattr(proxy_server, "llm_router", router)

    with pytest.raises(ProxyException) as exc_info:
        await preview_auto_router_routing(
            http_request=ROUTING_HTTP_REQUEST,
            data=_request(
                "what is 2+2",
                classifier_type="llm",
                classifier_llm_config={"model": "classifier-model"},
            ),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.PROXY_ADMIN,
                api_key="sk-broke",
                user_id="admin",
                max_budget=1.0,
                spend=2.0,
            ),
        )

    assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
    assert calls == []


@pytest.mark.parametrize(
    "max_budget, spend, denied",
    (
        pytest.param(0.0, 0.0, True, id="zero-budget"),
        pytest.param(1.0, 1.0, True, id="budget-reached"),
        pytest.param(1.0, 2.0, True, id="budget-exceeded"),
        pytest.param(1.0, 0.5, False, id="budget-remaining"),
        pytest.param(None, 2.0, False, id="unlimited"),
    ),
)
@pytest.mark.asyncio
async def test_jev_test_routing_enforces_key_budget_before_provider_invocation(
    monkeypatch: pytest.MonkeyPatch, max_budget: float | None, spend: float, denied: bool
) -> None:
    client: Final = AsyncMock(spec=JevClassifierClient)
    client.evaluate.return_value = JevSystemOneResponse(
        model="jev-test",
        answers={
            "tier": JevChoiceAnswer(type="choice", choice="SIMPLE", probabilities={"SIMPLE": 1.0}, confidence=1.0)
        },
    )
    monkeypatch.setattr(proxy_server, "llm_router", _router())
    monkeypatch.setattr(auto_router_endpoints, "ComplexityRouter", partial(ComplexityRouter, jev_client=client))
    actor: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        api_key="sk-jev-budget-test",
        user_id="admin",
        models=["cheap-model", "typesafe/jev-test"],
        max_budget=max_budget,
        spend=spend,
    )
    request: Final = _request(
        "what is 2+2",
        classifier_type="jev",
        jev_classifier_config={"model": "jev-test"},
    )

    if denied:
        with pytest.raises(ProxyException) as exc_info:
            await preview_auto_router_routing(http_request=ROUTING_HTTP_REQUEST, data=request, user_api_key_dict=actor)
        assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
        assert exc_info.value.code == "400"
        assert exc_info.value.param is None
        assert "Budget has been exceeded!" in exc_info.value.message
        client.evaluate.assert_not_called()
        return

    response: Final = await preview_auto_router_routing(
        http_request=ROUTING_HTTP_REQUEST, data=request, user_api_key_dict=actor
    )
    assert response.routed_model == "cheap-model"
    assert response.routing_decision["cause"] == "jev_classifier"
    assert response.routing_decision["classifier_model"] == "typesafe/jev-test"
    client.evaluate.assert_awaited_once()


@pytest.mark.parametrize(
    "max_budget, spend, denied",
    ((0.0, 0.0, True), (1.0, 2.0, True), (1.0, 0.5, False), (None, 2.0, False)),
)
@pytest.mark.asyncio
async def test_jev_test_routing_hard_blocks_exhausted_throttle_enabled_keys(
    monkeypatch: pytest.MonkeyPatch, max_budget: float | None, spend: float, denied: bool
) -> None:
    client: Final = AsyncMock(spec=JevClassifierClient)
    client.evaluate.return_value = JevSystemOneResponse(
        model="jev-test",
        answers={
            "tier": JevChoiceAnswer(type="choice", choice="SIMPLE", probabilities={"SIMPLE": 1.0}, confidence=1.0)
        },
    )
    monkeypatch.setattr(litellm, "budget_exceeded_throttle_percentage", 0.1)
    monkeypatch.setattr(proxy_server, "llm_router", _router())
    monkeypatch.setattr(auto_router_endpoints, "ComplexityRouter", partial(ComplexityRouter, jev_client=client))
    actor: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        api_key="sk-jev-throttle-test",
        user_id="admin",
        models=["cheap-model", "typesafe/jev-test"],
        max_budget=max_budget,
        spend=spend,
        rpm_limit=100,
        metadata={"throttle_on_budget_exceeded": True},
    )
    request: Final = _request(
        "what is 2+2",
        classifier_type="jev",
        jev_classifier_config={"model": "jev-test"},
    )
    if denied:
        with pytest.raises(ProxyException) as exc_info:
            await preview_auto_router_routing(http_request=ROUTING_HTTP_REQUEST, data=request, user_api_key_dict=actor)
        assert exc_info.value.type == ProxyErrorTypes.budget_exceeded
        assert exc_info.value.code == "400"
        client.evaluate.assert_not_called()
        return

    response: Final = await preview_auto_router_routing(
        http_request=ROUTING_HTTP_REQUEST, data=request, user_api_key_dict=actor
    )
    assert response.routing_decision["cause"] == "jev_classifier"
    client.evaluate.assert_awaited_once()


@pytest.mark.parametrize("max_budget, spend", ((0.0, 0.0), (1.0, 2.0)))
@pytest.mark.asyncio
async def test_a_heuristic_config_does_not_need_a_budget(
    monkeypatch: pytest.MonkeyPatch, max_budget: float, spend: float
):
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", _router())

    response = await preview_auto_router_routing(
        http_request=ROUTING_HTTP_REQUEST,
        data=_request("what is 2+2"),
        user_api_key_dict=UserAPIKeyAuth(
            user_role=LitellmUserRoles.PROXY_ADMIN,
            api_key="sk-broke",
            user_id="admin",
            max_budget=max_budget,
            spend=spend,
            models=["cheap-model"],
        ),
    )

    assert response.routed_model == "cheap-model"


@pytest.mark.asyncio
async def test_no_llm_router_on_the_proxy_is_a_500(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", None)

    with pytest.raises(HTTPException) as exc_info:
        await preview_auto_router_routing(
            http_request=ROUTING_HTTP_REQUEST, data=_request("what is 2+2"), user_api_key_dict=ADMIN
        )

    assert exc_info.value.status_code == 500


@pytest.mark.asyncio
async def test_non_admin_without_a_team_is_rejected(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", _router())

    with pytest.raises(HTTPException) as exc_info:
        await preview_auto_router_routing(
            http_request=ROUTING_HTTP_REQUEST,
            data=_request("what is 2+2"),
            user_api_key_dict=UserAPIKeyAuth(
                user_role=LitellmUserRoles.INTERNAL_USER, api_key="sk-user", user_id="user"
            ),
        )

    assert exc_info.value.status_code == 403


def test_blank_prompt_is_rejected():
    with pytest.raises(ValidationError):
        _request("   ")


def test_semantic_matching_without_an_embedding_model_is_rejected():
    with pytest.raises(ValidationError):
        _request("what is 2+2", semantic_keyword_matching=True)


def test_classifier_plugin_is_not_settable_over_http():
    """classifier_plugin holds a live runtime object, closed off like `plugins`; a plugin-mode
    config is therefore unrepresentable in a request body."""
    with pytest.raises(ValidationError):
        _request("what is 2+2", classifier_type="custom", classifier_plugin="my_module.instance")


def _benchmark_db(rows: Sequence[Mapping[str, object]], recorded: float | None = None) -> SimpleNamespace:
    """The joined benchmark statement returns the rows as given; any other statement is the Overall total."""
    from litellm.proxy.db.autorouter_session_rollup import AUTOROUTER_BENCHMARKS_SQL

    total: Final = recorded if recorded is not None else sum(float(row.get("saved_spend") or 0.0) for row in rows)

    async def query_raw(sql: str, *params: object) -> Sequence[Mapping[str, object]]:
        return rows if sql == AUTOROUTER_BENCHMARKS_SQL else ({"saved": total},)

    return SimpleNamespace(db=SimpleNamespace(query_raw=AsyncMock(side_effect=query_raw)))


class TestAutoRouterBenchmarks:
    from litellm.proxy.management_endpoints.auto_router_endpoints import _SessionAggRow

    @pytest.fixture(autouse=True)
    def _pin_the_router_global(self, monkeypatch: pytest.MonkeyPatch):
        """Every test here reads proxy_server.llm_router, so no test may inherit a sibling's."""
        from litellm.proxy import proxy_server

        monkeypatch.setattr(proxy_server, "llm_router", None)

    @staticmethod
    async def _benchmarks(
        monkeypatch: pytest.MonkeyPatch,
        rows: Sequence[Mapping[str, object]],
        model_list: Sequence[object],
        api_key: str | None = None,
        recorded: float | None = None,
    ) -> AutoRouterBenchmarksResponse:
        from litellm.proxy import proxy_server
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_benchmarks

        monkeypatch.setattr(proxy_server, "prisma_client", _benchmark_db(rows, recorded))
        monkeypatch.setattr(
            proxy_server, "llm_router", SimpleNamespace(registry=lambda: SimpleNamespace(all=lambda: model_list))
        )
        return await get_auto_router_benchmarks(
            user_api_key_dict=ADMIN,
            start_date="2026-07-01",
            end_date="2026-08-01",
            api_key=api_key,
        )

    ROW = _SessionAggRow(
        router_name="live-auto",
        router_type="complexity",
        tier_turns={},
        sessions=4,
        session_turns=40,
        turns=40,
        unordered_turns=1,
        covered_turns=38,
        cache_hits=28,
        same_model_turns=20,
        same_model_hits=19,
        first_visit_turns=8,
        first_visit_hits=2,
        return_turns=11,
        return_hits=6,
        return_expired_misses=2,
        return_within_ttl_misses=1,
        ttl_5m_turns=30,
        ttl_1h_turns=5,
        total_tokens=4000,
        day_total_tokens=2500,
        spend=10.0,
        saved_spend=30.0,
        savings_estimated_turns=40,
        savings_estimated_actual_spend=10.0,
        savings_estimated_classifier_cost=0.4,
        savings_estimated_saved_spend=30.0,
        classifier_cost=0.4,
        classifier_cost_recorded_turns=40,
        session_seconds=400.0,
    )

    def test_overall_hit_rate_counts_hits_independently_of_bucketing(self):
        from litellm.proxy.management_endpoints.auto_router_endpoints import _benchmark_totals

        totals = _benchmark_totals(self.ROW)
        bucket_hits = totals.cache.same_model.hits + totals.cache.first_visit.hits + totals.cache.return_to_tier.hits
        assert bucket_hits == 27
        assert totals.cache.hit_rate_pct == pytest.approx(100.0 * 28 / 38, abs=0.1)

    def test_fold_math_matches_hand_computed_truth(self):
        from litellm.proxy.management_endpoints.auto_router_endpoints import _benchmark_totals

        totals = _benchmark_totals(self.ROW)
        assert totals.sessions == 4
        assert totals.turns == 40
        assert totals.avg_turns_per_session == 10.0
        assert totals.avg_session_seconds == 100.0
        assert totals.avg_tokens_per_session == 1000.0
        assert totals.total_tokens == 2500
        assert totals.baseline_spend == 40.0
        assert totals.saved_pct == 75.0
        assert totals.savings_estimated_classifier_cost == 0.4
        assert totals.cache.coverage_pct == 95.0
        assert totals.cache.hit_rate_pct == pytest.approx(73.7)
        assert totals.cache.same_model.hit_rate_pct == 95.0
        assert totals.cache.first_visit.hit_rate_pct == 25.0
        assert totals.cache.return_to_tier.hit_rate_pct == pytest.approx(54.5)
        assert totals.cache.return_misses_unknown == 2
        assert totals.cache.unordered_turns == 1

    def test_a_losing_router_reports_negative_savings(self):
        from litellm.proxy.management_endpoints.auto_router_endpoints import _benchmark_totals

        losing = self.ROW.model_copy(update={"saved_spend": -5.0, "savings_estimated_saved_spend": -5.0})
        totals = _benchmark_totals(losing)
        assert totals.baseline_spend == 5.0
        assert totals.saved_pct == -100.0
        assert totals.classifier_cost == 0.4

    @pytest.mark.asyncio
    @pytest.mark.parametrize("historical_tokens, expected_total", [(None, None), (0, 2500), (750, 3250)])
    async def test_daily_token_totals_preserve_missing_coverage_in_any_router(
        self, historical_tokens: int | None, expected_total: int | None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        historical: Final = self.ROW.model_copy(
            update={"router_name": "historical-auto", "day_total_tokens": historical_tokens}
        )
        response: Final = await self._benchmarks(
            monkeypatch, rows=[self.ROW.model_dump(), historical.model_dump()], model_list=[]
        )
        assert [group.total_tokens for group in response.groups] == [2500, historical_tokens]
        assert response.totals.total_tokens == expected_total

    @pytest.mark.asyncio
    @pytest.mark.parametrize("estimated_turns", [0, 4])
    async def test_historical_savings_without_recorded_baselines_compare_against_all_spend(
        self, estimated_turns: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        row: Final = self.ROW.model_copy(
            update={
                "savings_estimated_turns": estimated_turns,
                "savings_estimated_actual_spend": 2.0 if estimated_turns else 0.0,
                "savings_estimated_classifier_cost": None,
                "savings_estimated_saved_spend": -0.5 if estimated_turns else 0.0,
            }
        )
        response: Final = await self._benchmarks(monkeypatch, rows=[row.model_dump()], model_list=[])
        assert response.groups[0].model_dump(exclude={"router_name", "router_type", "tier_turns"}) == (
            response.totals.model_dump()
        )
        totals: Final = response.totals
        assert (totals.spend, totals.saved_spend, totals.baseline_spend, totals.saved_pct) == (10.0, 30.0, 40.0, 75.0)
        assert (totals.savings_estimated_turns, totals.savings_estimated_actual_spend) == (40, 10.0)
        assert totals.savings_estimated_classifier_cost == 0.4

    @pytest.mark.asyncio
    @pytest.mark.parametrize("router_type, saved", [("adaptive", 0.0), ("quality", 0.0), ("quality", 2.0)])
    async def test_only_complexity_routers_enter_the_compared_totals(
        self, router_type: str, saved: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        adaptive: Final = self.ROW.model_copy(
            update={
                "router_name": f"{router_type}-auto",
                "router_type": router_type,
                "turns": 10,
                "spend": 3.0,
                "saved_spend": saved,
                "savings_estimated_turns": 0,
                "savings_estimated_actual_spend": 0.0,
                "savings_estimated_saved_spend": 0.0,
                "classifier_cost": 0.0,
                "classifier_cost_recorded_turns": 10,
            }
        )
        response: Final = await self._benchmarks(
            monkeypatch, rows=[self.ROW.model_dump(), adaptive.model_dump()], model_list=[]
        )
        unbaselined: Final = response.groups[1]
        assert (unbaselined.saved_spend, unbaselined.baseline_spend, unbaselined.saved_pct) == (None, None, None)
        assert (unbaselined.savings_estimated_turns, unbaselined.savings_estimated_classifier_cost) == (0, 0.0)
        totals: Final = response.totals
        assert (totals.turns, totals.spend) == (50, 13.0)
        assert (totals.savings_estimated_turns, totals.savings_estimated_actual_spend) == (40, 10.0)
        assert totals.unattributed_saved_spend is None
        assert (totals.saved_spend, totals.baseline_spend, totals.saved_pct) == (
            (30.0, 40.0, 75.0) if saved == 0.0 else (32.0, None, None)
        )
        assert totals.savings_estimated_classifier_cost == 0.4

    @pytest.mark.asyncio
    async def test_a_switchyard_router_with_recorded_savings_enters_the_compared_totals(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        switchyard: Final = self.ROW.model_copy(
            update={
                "router_name": "switchyard-auto",
                "router_type": "switchyard",
                "turns": 10,
                "spend": 3.0,
                "saved_spend": 9.0,
                "savings_estimated_turns": 10,
                "savings_estimated_actual_spend": 3.0,
                "savings_estimated_saved_spend": 9.0,
                "classifier_cost": 0.1,
                "classifier_cost_recorded_turns": 10,
            }
        )
        response: Final = await self._benchmarks(
            monkeypatch, rows=[self.ROW.model_dump(), switchyard.model_dump()], model_list=[], recorded=39.0
        )
        group: Final = response.groups[1]
        assert (group.saved_spend, group.baseline_spend, group.saved_pct) == (9.0, 12.0, 75.0)
        assert (group.savings_estimated_turns, group.savings_estimated_classifier_cost) == (10, 0.1)
        totals: Final = response.totals
        assert (totals.saved_spend, totals.baseline_spend, totals.saved_pct) == (39.0, 52.0, 75.0)
        assert (totals.savings_estimated_turns, totals.savings_estimated_actual_spend) == (50, 13.0)
        assert totals.savings_estimated_classifier_cost == pytest.approx(0.5)

    @pytest.mark.asyncio
    async def test_a_switchyard_router_compares_only_the_turns_that_recorded_a_baseline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        switchyard: Final = self.ROW.model_copy(
            update={
                "router_name": "switchyard-auto",
                "router_type": "switchyard",
                "turns": 10,
                "spend": 7.0,
                "saved_spend": 9.0,
                "savings_estimated_turns": 2,
                "savings_estimated_actual_spend": 3.0,
                "savings_estimated_saved_spend": 9.0,
                "classifier_cost": 0.1,
                "classifier_cost_recorded_turns": 10,
            }
        )
        response: Final = await self._benchmarks(
            monkeypatch, rows=[switchyard.model_dump()], model_list=[], recorded=9.0
        )
        group: Final = response.groups[0]
        assert (group.turns, group.spend, group.savings_estimated_turns) == (10, 7.0, 2)
        assert (group.saved_spend, group.baseline_spend, group.saved_pct) == (9.0, 12.0, 75.0)
        assert (group.savings_estimated_actual_spend, group.savings_estimated_classifier_cost) == (3.0, None)
        assert group.model_dump(exclude={"router_name", "router_type", "tier_turns"}) == response.totals.model_dump()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("judge_cost, compared_judge_cost", [(0.1, None), (0.0, 0.0)])
    async def test_a_partly_compared_switchyard_router_leaves_the_spend_of_every_request_known(
        self, judge_cost: float, compared_judge_cost: float | None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        switchyard: Final = self.ROW.model_copy(
            update={
                "router_name": "switchyard-auto",
                "router_type": "switchyard",
                "turns": 10,
                "spend": 7.0,
                "saved_spend": 9.0,
                "savings_estimated_turns": 2,
                "savings_estimated_actual_spend": 3.0,
                "savings_estimated_saved_spend": 9.0,
                "classifier_cost": judge_cost,
                "classifier_cost_recorded_turns": 10,
            }
        )
        quality: Final = self.ROW.model_copy(
            update={"router_name": "quality-auto", "router_type": "quality", "spend": 5.0, "saved_spend": 0.0}
        )
        response: Final = await self._benchmarks(
            monkeypatch,
            rows=[self.ROW.model_dump(), switchyard.model_dump(), quality.model_dump()],
            model_list=[],
            recorded=39.0,
        )
        assert [
            (group.compared_routers_turns, group.compared_routers_spend, group.compared_routers_classifier_cost)
            for group in response.groups
        ] == [(40, 10.0, 0.4), (10, 7.0, judge_cost), (0, 0.0, 0.0)]
        assert response.groups[1].savings_estimated_classifier_cost == compared_judge_cost
        totals: Final = response.totals
        assert (totals.compared_routers_turns, totals.compared_routers_spend) == (50, 17.0)
        assert totals.compared_routers_classifier_cost == pytest.approx(0.4 + judge_cost)
        assert (totals.savings_estimated_turns, totals.savings_estimated_actual_spend) == (42, 13.0)
        assert (totals.saved_spend, totals.baseline_spend, totals.saved_pct) == (39.0, 52.0, 75.0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("recorded, unattributed", [(30.0, None), (33.0, 3.0), (27.0, -3.0)])
    async def test_the_headline_is_the_overall_daily_total_and_untracked_savings_void_the_baseline(
        self, recorded: float, unattributed: float | None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        response: Final = await self._benchmarks(
            monkeypatch, rows=[self.ROW.model_dump()], model_list=[], recorded=recorded
        )
        totals: Final = response.totals
        assert (totals.saved_spend, totals.unattributed_saved_spend) == (recorded, unattributed)
        assert (totals.baseline_spend, totals.saved_pct) == ((40.0, 75.0) if unattributed is None else (None, None))
        group: Final = response.groups[0]
        assert group.saved_spend == 30.0
        assert (group.baseline_spend, group.saved_pct) == ((40.0, 75.0) if unattributed is None else (None, None))

    @pytest.mark.asyncio
    async def test_a_window_holding_only_untracked_history_shows_no_router_baseline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        history_only: Final = self.ROW.model_dump(
            exclude={
                "turns",
                "spend",
                "saved_spend",
                "savings_estimated_turns",
                "savings_estimated_actual_spend",
                "savings_estimated_classifier_cost",
                "savings_estimated_saved_spend",
                "classifier_cost",
                "classifier_cost_recorded_turns",
            }
        )
        response: Final = await self._benchmarks(monkeypatch, rows=[history_only], model_list=[], recorded=3.0)
        assert (response.totals.saved_spend, response.totals.unattributed_saved_spend) == (3.0, 3.0)
        group: Final = response.groups[0]
        assert (group.sessions, group.turns, group.saved_spend) == (4, 0, 0.0)
        assert (group.baseline_spend, group.saved_pct) == (None, None)

    def test_an_empty_window_folds_to_zeros(self):
        from litellm.proxy.management_endpoints.auto_router_endpoints import (
            _benchmark_totals,
            _summed_agg_row,
        )

        totals = _benchmark_totals(_summed_agg_row([]))
        assert totals.sessions == 0
        assert totals.turns == 0
        assert totals.total_tokens == 0
        assert totals.saved_pct == 0.0
        assert totals.cache.hit_rate_pct == 0.0
        assert totals.classifier_cost == 0.0

    def test_totals_sum_counters_across_groups_before_deriving_ratios(self):
        from litellm.proxy.management_endpoints.auto_router_endpoints import (
            _benchmark_totals,
            _summed_agg_row,
        )

        other = self.ROW.model_copy(
            update={
                "router_name": "auto-2",
                "sessions": 1,
                "turns": 10,
                "spend": 0.0,
                "savings_estimated_turns": 10,
                "savings_estimated_actual_spend": 0.0,
                "savings_estimated_classifier_cost": 0.0,
            }
        )
        summed = _summed_agg_row([self.ROW, other.model_copy(update={"session_turns": 10})])
        totals = _benchmark_totals(summed)
        assert summed.sessions == 5
        assert summed.turns == 50
        assert totals.avg_turns_per_session == 10.0
        assert totals.spend == 10.0
        assert totals.savings_estimated_classifier_cost == 0.4
        unknown_cost = other.model_copy(update={"savings_estimated_classifier_cost": None})
        assert _benchmark_totals(_summed_agg_row([self.ROW, unknown_cost])).savings_estimated_classifier_cost is None

    def test_summed_totals_carry_no_tier_map_because_names_are_router_scoped(self):
        from litellm.proxy.management_endpoints.auto_router_endpoints import _summed_agg_row

        quality = self.ROW.model_copy(update={"router_type": "quality", "tier_turns": {"2": 7}})
        complexity = self.ROW.model_copy(update={"tier_turns": {"medium": 7}})
        assert _summed_agg_row([complexity, quality]).tier_turns == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("user_id", [None, "own-user", "other-user"])
    async def test_non_admin_roles_cannot_read_benchmarks(self, user_id: str | None):
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_benchmarks

        with pytest.raises(HTTPException) as err:
            await get_auto_router_benchmarks(
                user_api_key_dict=UserAPIKeyAuth(
                    user_role=LitellmUserRoles.INTERNAL_USER, api_key="sk-x", user_id="own-user"
                ),
                start_date="2026-08-01",
                end_date="2026-08-02",
                user_id=user_id,
            )
        assert err.value.status_code == 403

    @pytest.mark.asyncio
    async def test_an_empty_user_filter_is_rejected_before_querying_deployment_data(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import httpx
        from fastapi import FastAPI

        from litellm.proxy import proxy_server
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_benchmarks

        query: Final = AsyncMock(return_value=[])
        monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(query_raw=query)))
        app: Final = FastAPI()
        app.get("/auto_router/benchmarks")(get_auto_router_benchmarks)
        app.dependency_overrides[user_api_key_auth] = lambda: ADMIN
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response: Final = await client.get("/auto_router/benchmarks", params={"user_id": ""})

        assert response.status_code == 422
        query.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_empty_key_filter_is_rejected_before_querying_deployment_data(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import httpx
        from fastapi import FastAPI

        from litellm.proxy import proxy_server
        from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_benchmarks

        query: Final = AsyncMock(return_value=[])
        monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(query_raw=query)))
        app: Final = FastAPI()
        app.get("/auto_router/benchmarks")(get_auto_router_benchmarks)
        app.dependency_overrides[user_api_key_auth] = lambda: ADMIN
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response: Final = await client.get("/auto_router/benchmarks", params={"api_key": ""})

        assert response.status_code == 422
        query.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_reversed_window_is_rejected(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.proxy import proxy_server
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_benchmarks

        monkeypatch.setattr(proxy_server, "prisma_client", object())
        with pytest.raises(HTTPException) as err:
            await get_auto_router_benchmarks(
                user_api_key_dict=ADMIN,
                start_date="2026-08-05",
                end_date="2026-08-01",
            )
        assert err.value.status_code == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", [LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY])
    @pytest.mark.parametrize("user_id", [None, "selected-user"])
    async def test_endpoint_returns_groups_and_totals_from_the_rollup(
        self, monkeypatch: pytest.MonkeyPatch, role: LitellmUserRoles, user_id: str | None
    ):
        from litellm.proxy import proxy_server
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_benchmarks

        prisma_client: Final = _benchmark_db([TestAutoRouterBenchmarks.ROW.model_dump()])
        monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)

        response = await get_auto_router_benchmarks(
            user_api_key_dict=UserAPIKeyAuth(user_role=role, api_key="sk-admin", user_id="viewer"),
            start_date="2026-07-01",
            end_date="2026-08-01",
            api_key="key-hash",
            user_id=user_id,
        )
        params: Final = tuple(call.args[1:] for call in prisma_client.db.query_raw.await_args_list)
        assert params == (
            ("2026-07-01T00:00:00", "2026-08-02T00:00:00", "key-hash", user_id, "2026-07-01", "2026-08-01"),
            ("2026-07-01", "2026-08-01", *(([user_id],) if user_id else ()), ["key-hash"]),
        )
        assert response.routers_in_scope == 1
        assert response.groups[0].router_name == "live-auto"
        assert response.groups[0].saved_pct == response.totals.saved_pct == 75.0
        assert response.groups[0].classifier_cost == response.totals.classifier_cost == 0.4
        assert response.totals.spend - response.totals.classifier_cost == pytest.approx(9.6)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("recorded_turns", [0, 3, 10])
    async def test_classifier_subtotals_require_every_included_turn_to_be_recorded(
        self, recorded_turns: int, monkeypatch: pytest.MonkeyPatch
    ):
        other: Final = self.ROW.model_copy(
            update={
                "router_name": "other-auto",
                "sessions": 1,
                "turns": 10,
                "spend": 2.0,
                "saved_spend": -0.5,
                "savings_estimated_turns": 10,
                "savings_estimated_actual_spend": 2.0,
                "savings_estimated_saved_spend": -0.5,
                "classifier_cost": recorded_turns * 0.02,
                "classifier_cost_recorded_turns": recorded_turns,
            }
        )
        response: Final = await self._benchmarks(
            monkeypatch, rows=[self.ROW.model_dump(), other.model_dump()], model_list=[]
        )
        wire: Final = response.model_dump()
        assert wire["groups"][0]["classifier_cost"] == 0.4
        assert wire["groups"][1]["classifier_cost"] == (pytest.approx(0.2) if recorded_turns == 10 else None)
        assert wire["totals"]["classifier_cost"] == (pytest.approx(0.6) if recorded_turns == 10 else None)
        assert response.totals.turns == 50
        assert response.totals.spend == 12.0
        assert response.totals.saved_spend == 29.5
        assert response.totals.baseline_spend == 41.5
        assert response.totals.saved_pct == 71.1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "wire_value, expected", [({"simple": 24, "complex": 16}, {"simple": 24, "complex": 16}), ({}, {})]
    )
    async def test_the_tier_map_reaches_the_response_as_the_jsonb_column_returns_it(
        self, wire_value: dict, expected: dict, monkeypatch: pytest.MonkeyPatch
    ):
        from litellm.proxy import proxy_server
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_benchmarks

        monkeypatch.setattr(
            proxy_server,
            "prisma_client",
            _benchmark_db([{**TestAutoRouterBenchmarks.ROW.model_dump(), "tier_turns": wire_value}]),
        )

        response = await get_auto_router_benchmarks(
            user_api_key_dict=ADMIN,
            start_date="2026-07-01",
            end_date="2026-08-01",
        )
        assert response.groups[0].tier_turns == expected

    @pytest.mark.asyncio
    async def test_the_picker_lists_configured_routers_before_they_have_traffic(self, monkeypatch: pytest.MonkeyPatch):
        """A router must be selectable the moment it exists, from either origin.

        `live-auto` is the only router the rollup knows about, so before this it was the only
        thing the dropdown could offer. Both a config.yaml router and a DB-created one now
        arrive zeroed, and neither moves the totals or duplicates the router that has traffic.
        """
        response = await self._benchmarks(
            monkeypatch,
            rows=[self.ROW.model_dump()],
            model_list=[
                _deployment("live-auto", "auto_router/complexity_router", db_model=False),
                _deployment("idle-from-config", "auto_router/complexity_router", db_model=False),
                _deployment("idle-from-db", "auto_router/complexity_router", db_model=True),
            ],
        )

        by_name = {group.router_name: group for group in response.groups}
        assert sorted(by_name) == ["idle-from-config", "idle-from-db", "live-auto"]
        assert len(response.groups) == 3
        assert response.routers_in_scope == 3
        assert by_name["live-auto"].spend == 10.0
        assert response.totals.spend == 10.0
        assert response.totals.sessions == 4
        for name in ("idle-from-config", "idle-from-db"):
            idle = by_name[name]
            assert idle.router_type == "complexity"
            assert (idle.sessions, idle.turns, idle.spend, idle.saved_spend, idle.baseline_spend) == (
                0,
                0,
                0.0,
                0.0,
                0.0,
            )
            assert (idle.saved_pct, idle.avg_turns_per_session) == (0.0, 0.0)
            assert (idle.cache.hit_rate_pct, idle.cache.coverage_pct) == (0.0, 0.0)
            assert idle.cache.same_model.turns == idle.cache.return_to_tier.hits == 0
            assert idle.tier_turns == {}
            assert idle.classifier_cost == 0.0
            assert idle.total_tokens == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model, listed_as",
        [
            ("auto_router/complexity_router", "complexity"),
            ("auto_router/adaptive_router", "adaptive"),
            ("auto_router/quality_router", "quality"),
            ("auto_router/my-semantic-router", None),
            ("openai/gpt-5", None),
        ],
    )
    async def test_only_kinds_whose_routing_the_rollup_records_are_listed(
        self, model: str, listed_as: str | None, monkeypatch: pytest.MonkeyPatch
    ):
        """A semantic auto-router records no routing decision, so it can never own a session
        row; listing it would show $0 forever even while it serves traffic."""
        response = await self._benchmarks(
            monkeypatch, rows=[], model_list=[_deployment("candidate", model, db_model=True)]
        )

        assert [group.router_type for group in response.groups] == ([listed_as] if listed_as else [])

    @pytest.mark.asyncio
    async def test_a_malformed_deployment_is_skipped_rather_than_failing_the_dashboard(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        response = await self._benchmarks(
            monkeypatch,
            rows=[self.ROW.model_dump()],
            model_list=[
                "not-a-mapping",
                {},
                {"model_name": "no-params"},
                {"model_name": "", "litellm_params": {"model": "auto_router/complexity_router"}},
                {"model_name": 7, "litellm_params": {"model": "auto_router/complexity_router"}},
                {"model_name": "no-model", "litellm_params": {}},
                {"model_name": "unreadable-model", "litellm_params": {"model": None}},
            ],
        )

        assert [group.router_name for group in response.groups] == ["live-auto"]

    @pytest.mark.asyncio
    async def test_two_deployments_of_one_router_are_listed_once(self, monkeypatch: pytest.MonkeyPatch):
        """Tagged variants share a model_name, and the picker selects by name and type."""
        response = await self._benchmarks(
            monkeypatch,
            rows=[],
            model_list=[
                _deployment("tagged", "auto_router/complexity_router", db_model=True),
                _deployment("tagged", "auto_router/complexity_router", db_model=True),
            ],
        )

        assert [group.router_name for group in response.groups] == ["tagged"]

    def test_the_listed_kinds_match_the_router_types_traffic_can_record(self):
        from typing import get_args, get_type_hints

        from litellm.router_strategy.auto_router.auto_router_model_naming import StrategyRouterKind
        from litellm.types.utils import StandardLoggingRoutingDecision

        readonly_router_type: Final = get_type_hints(StandardLoggingRoutingDecision, include_extras=True)["router_type"]
        recorded: Final = set(get_args(get_args(readonly_router_type)[0]))
        assert set(get_args(StrategyRouterKind)) == recorded


# ---------------------------------------------------------------------------
# Shadow eval endpoints
# ---------------------------------------------------------------------------

from datetime import datetime, timedelta, timezone

from litellm.integrations.shadow_eval_logger import SHADOW_EVAL_RUBRIC_ENABLED_ENV_VAR
from litellm.proxy.management_endpoints.auto_router_endpoints import (
    get_shadow_eval_job,
    get_shadow_eval_rubric_results,
    list_shadow_eval_jobs,
    start_shadow_eval,
    start_shadow_eval_rubric,
    stop_shadow_eval_job,
)
from litellm.types.management_endpoints.auto_router_endpoints import (
    SHADOW_EVAL_RUBRIC_MAX_CHARS,
    SHADOW_EVAL_RUBRIC_VERSION,
    SHADOW_EVAL_TURN_VALVE,
    StartShadowEvalRequest,
    StartShadowEvalRubricRequest,
)

VIEWER = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, api_key="sk-view", user_id="viewer")


class TestAutoRouterSession:
    """GET /auto_router/session: a key reads its own session's routed model and savings, nothing else."""

    ROW = {
        "router_name": "claude-auto",
        "router_type": "complexity",
        "first_turn_at": datetime(2026, 9, 1, 12, 0, 0),
        "last_turn_at": datetime(2026, 9, 1, 12, 5, 0),
        "turns": 3,
        "last_model": "anthropic/claude-sonnet-5",
        "spend": 0.14,
        "saved_spend": 0.24,
        "savings_estimated_turns": 3,
        "savings_estimated_actual_spend": 0.14,
        "savings_estimated_saved_spend": 0.24,
        "savings_estimated_baseline_models": {"anthropic/claude-opus-5": 3},
        "classifier_cost": 0.0,
        "tier_turns": {"simple": 1, "complex": 2},
        "baseline_models": {"anthropic/claude-opus-5": 3},
    }

    @staticmethod
    def _rig(monkeypatch: pytest.MonkeyPatch, rows: Sequence[Mapping[str, object]]):
        from litellm.proxy import proxy_server

        lookups: list[tuple[Mapping[str, object], Mapping[str, object]]] = []

        class _Table:
            async def find_first(self, where: Mapping[str, object], order: Mapping[str, object]):
                lookups.append((where, order))
                matching = [
                    r for r in rows if (r["api_key"], r["session_id"]) == (where["api_key"], where["session_id"])
                ]
                return max(matching, key=lambda r: r["last_turn_at"], default=None)

        monkeypatch.setattr(
            proxy_server,
            "prisma_client",
            type("P", (), {"db": type("D", (), {"litellm_autoroutersession": _Table()})()})(),
        )
        return lookups

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "turns, estimated", [(3, True), (10, True), (10, False)], ids=["full", "partial", "legacy"]
    )
    async def test_a_key_reads_its_own_session_with_the_baseline_its_turns_were_priced_against(
        self,
        monkeypatch: pytest.MonkeyPatch,
        turns: int,
        estimated: bool,
    ) -> None:
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_session

        caller = UserAPIKeyAuth(api_key="sk-caller")
        row: Final = {
            key: value for key, value in self.ROW.items() if estimated or not key.startswith("savings_estimated_")
        }
        spend: Final = 0.14 if turns == 3 else 10.0
        if estimated and turns != 3:
            row["savings_estimated_saved_spend"] = -0.04
        self._rig(
            monkeypatch, [{**row, "api_key": caller.api_key, "session_id": "sess-1", "turns": turns, "spend": spend}]
        )
        response = await get_auto_router_session(user_api_key_dict=caller, session_id="sess-1")
        assert response.model_dump() == {
            "session_id": "sess-1",
            "router_name": "claude-auto",
            "router_type": "complexity",
            "turns": turns,
            "last_model": "anthropic/claude-sonnet-5",
            "spend": spend,
            "total_spend": None,
            "saved_spend": 0.24,
            "savings_estimated_turns": 3 if estimated else 0,
            "savings_estimated_actual_spend": 0.14 if estimated else 0.0,
            "baseline_spend": pytest.approx(spend + 0.24),
            "savings_estimated_baseline_spend": (pytest.approx(0.38 if turns == 3 else 0.10) if estimated else None),
            "baseline_model": "anthropic/claude-opus-5",
            "baseline_models": {"anthropic/claude-opus-5": 3},
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("recorded", "expected"), [((0.5, 0.25), 0.75), ((), None)], ids=["counted", "none"])
    async def test_the_session_reports_the_spend_billed_to_its_key_under_the_session(
        self, monkeypatch: pytest.MonkeyPatch, recorded: tuple[float, ...], expected: float | None
    ) -> None:
        from litellm.proxy import proxy_server
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_session
        from litellm.proxy.spend_tracking.session_spend_total import SessionSpendTotals

        class _Redis:
            def __init__(self) -> None:
                self.values: dict[str, float] = {}  # mutable-ok: stands in for Redis state

            async def async_increment(
                self, key: str, value: float, ttl: int | None = None, refresh_ttl: bool = False
            ) -> float:
                self.values[key] = self.values.get(key, 0.0) + value
                return self.values[key]

            async def async_get_cache(self, key: str) -> object:
                return self.values.get(key)

        redis: Final = _Redis()
        totals: Final = SessionSpendTotals(lambda: redis)
        caller = UserAPIKeyAuth(api_key="sk-caller")
        for spend in recorded:
            await totals.record(caller.api_key or "", "sess-1", spend)
        await totals.record(UserAPIKeyAuth(api_key="sk-other").api_key or "", "sess-1", 9.0)
        monkeypatch.setattr(proxy_server.proxy_logging_obj, "session_spend_totals", totals)
        self._rig(monkeypatch, [{**self.ROW, "api_key": caller.api_key, "session_id": "sess-1"}])

        response = await get_auto_router_session(user_api_key_dict=caller, session_id="sess-1")

        assert response.total_spend == expected
        assert response.spend == self.ROW["spend"]

    @pytest.mark.asyncio
    async def test_another_keys_session_is_a_404_even_for_an_admin(self, monkeypatch: pytest.MonkeyPatch):
        # The scope is the caller's own key hash, exactly what the spend writer keyed the row under;
        # an admin wanting every key's sessions has /auto_router/benchmarks.
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_session

        other = UserAPIKeyAuth(api_key="sk-other")
        lookups = self._rig(monkeypatch, [{**self.ROW, "api_key": other.api_key, "session_id": "sess-1"}])
        with pytest.raises(HTTPException) as err:
            await get_auto_router_session(user_api_key_dict=ADMIN, session_id="sess-1")
        assert err.value.status_code == 404
        assert lookups == [({"api_key": ADMIN.api_key, "session_id": "sess-1"}, {"last_turn_at": "desc"})]
        assert ADMIN.api_key != "sk-test"

    @pytest.mark.asyncio
    async def test_a_caller_without_a_key_gets_a_404_without_a_lookup(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_session

        lookups: Final = self._rig(monkeypatch, [{**self.ROW, "api_key": "sk-other", "session_id": "sess-1"}])
        with pytest.raises(HTTPException) as err:
            await get_auto_router_session(user_api_key_dict=UserAPIKeyAuth(user_id="u1"), session_id="sess-1")
        assert err.value.status_code == 404
        assert lookups == []

    @pytest.mark.asyncio
    async def test_the_sessions_most_recently_active_router_is_the_one_reported(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_session

        older = {**self.ROW, "api_key": ADMIN.api_key, "session_id": "s", "router_name": "old-auto"}
        newer = {
            **self.ROW,
            "api_key": ADMIN.api_key,
            "session_id": "s",
            "router_name": "new-auto",
            "last_turn_at": datetime(2026, 9, 1, 13, 0, 0),
        }
        self._rig(monkeypatch, [older, newer])
        response = await get_auto_router_session(user_api_key_dict=ADMIN, session_id="s")
        assert response.router_name == "new-auto"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mixed", [False, True])
    async def test_session_preserves_historical_baseline_labels(self, monkeypatch: pytest.MonkeyPatch, mixed: bool):
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_session

        priced = {"anthropic/claude-opus-5": 2, "anthropic/claude-sonnet-5": 1}
        self._rig(
            monkeypatch,
            [
                {
                    **self.ROW,
                    "api_key": ADMIN.api_key,
                    "session_id": "s",
                    "baseline_models": {"old-baseline": 100, **({"unknown-baseline": 200} if mixed else {})},
                    "savings_estimated_turns": 1,
                    "savings_estimated_baseline_models": priced,
                }
            ],
        )
        response = await get_auto_router_session(user_api_key_dict=ADMIN, session_id="s")
        assert response.baseline_model == (None if mixed else "old-baseline")
        assert response.baseline_models == {"old-baseline": 100, **({"unknown-baseline": 200} if mixed else {})}

    @pytest.mark.asyncio
    async def test_an_oversized_client_session_id_is_bounded_like_the_writer_bounded_it(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from litellm.proxy.db.autorouter_session_rollup import bounded_session_id
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_session

        long_id = "s" * 300
        self._rig(monkeypatch, [{**self.ROW, "api_key": ADMIN.api_key, "session_id": bounded_session_id(long_id)}])
        response = await get_auto_router_session(user_api_key_dict=ADMIN, session_id=long_id)
        assert response.session_id == long_id
        assert response.turns == 3

    @pytest.mark.asyncio
    async def test_without_a_database_the_endpoint_says_so(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.proxy import proxy_server
        from litellm.proxy.management_endpoints.auto_router_endpoints import get_auto_router_session

        monkeypatch.setattr(proxy_server, "prisma_client", None)
        with pytest.raises(HTTPException) as err:
            await get_auto_router_session(user_api_key_dict=ADMIN, session_id="s")
        assert err.value.status_code == 500


NON_ADMIN = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, api_key="sk-user", user_id="user")


def _complexity_router_deployment(
    model_name: str, tiers: dict[str, str], default: str, classifier: str = "cheap"
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": "auto_router/complexity_router",
            "complexity_router_default_model": default,
            "complexity_router_config": {
                "tiers": tiers,
                "classifier_type": "llm",
                "classifier_llm_config": {"model": classifier},
                "session_affinity": False,
            },
        },
    }


def _shadow_router() -> Router:
    """A real Router, so the endpoint's model checks run against real resolution.

    `sonnet-router` exists to keep the judge-vs-candidate cases honest: its tiers are
    deployments named nothing like the shipped default judge, yet one of them serves
    `anthropic/claude-sonnet-5`, so only a check that resolves names finds the collision.
    `my-router` deliberately serves none of it, since the default judge has to stay valid
    for every other test in this file.
    """
    return Router(
        model_list=[
            {"model_name": "cheap", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "fake"}},
            {"model_name": "mid", "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake"}},
            {"model_name": "pricey", "litellm_params": {"model": "openai/o3", "api_key": "fake"}},
            {"model_name": "prefixed-tier", "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake"}},
            {"model_name": "bare-tier", "litellm_params": {"model": "gpt-4o", "api_key": "fake"}},
            {"model_name": "house-sonnet", "litellm_params": {"model": "anthropic/claude-sonnet-5", "api_key": "fake"}},
            {
                "model_name": "model_name_team-a_x",
                "litellm_params": {"model": "anthropic/claude-sonnet-5", "api_key": "fake"},
                "model_info": {"team_id": "team-a", "team_public_model_name": "house-judge"},
            },
            {
                "model_name": "anthropic/claude-sonnet-5-team-a",
                "litellm_params": {"model": "anthropic/claude-sonnet-5", "api_key": "fake"},
                "model_info": {"team_id": "team-a", "team_public_model_name": "anthropic/claude-sonnet-5"},
            },
            {
                "model_name": "model_name_team-b_y",
                "litellm_params": {"model": "anthropic/claude-sonnet-5", "api_key": "fake"},
                "model_info": {"team_id": "team-b", "team_public_model_name": "b-tier"},
            },
            _complexity_router_deployment(
                "my-router", {"SIMPLE": "cheap", "MEDIUM": "mid", "COMPLEX": "pricey"}, "mid"
            ),
            _complexity_router_deployment("sonnet-router", {"SIMPLE": "cheap", "MEDIUM": "house-sonnet"}, "cheap"),
            _complexity_router_deployment("classifier-router", {"SIMPLE": "cheap"}, "cheap", classifier="pricey"),
            _complexity_router_deployment("b-team-router", {"SIMPLE": "cheap", "MEDIUM": "b-tier"}, "cheap"),
            _complexity_router_deployment("prefixed-router", {"SIMPLE": "prefixed-tier"}, "prefixed-tier"),
            _complexity_router_deployment("bare-router", {"SIMPLE": "bare-tier"}, "bare-tier"),
        ],
        model_group_alias={"judge-alias": "pricey"},
    )


def _leg_record(**overrides: object) -> MagicMock:
    """Spec'd like a real prisma row: only the table's columns exist as attributes. One
    row is one key's leg of a job; legs sharing group_id are one job."""
    defaults = {
        "id": "leg-1",
        "group_id": "job-1",
        "target_type": "key",
        "target_id": "key-hash",
        "router_name": "my-router",
        "router_names": (),
        "models": (),
        "direction": "forward",
        "baseline_model": None,
        "judge_model": "anthropic/claude-sonnet-5",
        "shadow_percentage": 10.0,
        "max_turns": 200,
        "max_budget": None,
        "created_at": datetime(2026, 8, 11, tzinfo=timezone.utc),
        "ends_at": datetime.now(timezone.utc) + timedelta(days=7),
        "stopped_at": None,
        "stopped_by": None,
    }
    fields = {**defaults, **overrides}
    record = MagicMock(spec=list(fields))
    for key, value in fields.items():
        setattr(record, key, value)
    return record


def _key_record(
    token: str = "key-hash",
    key_alias: str | None = "prod-alpha",
    key_name: str | None = "sk-...lpha",
    team_id: str | None = None,
) -> MagicMock:
    record = MagicMock(spec=["token", "key_alias", "key_name", "team_id"])
    record.token = token
    record.key_alias = key_alias
    record.key_name = key_name
    record.team_id = team_id
    return record


def _team_record(team_id: str, team_alias: str | None) -> MagicMock:
    record = MagicMock(spec=["team_id", "team_alias"])
    record.team_id = team_id
    record.team_alias = team_alias
    return record


def _user_record(user_id: str, user_email: str | None) -> MagicMock:
    record = MagicMock(spec=["user_id", "user_email"])
    record.user_id = user_id
    record.user_email = user_email
    return record


def _shadow_prisma(
    legs=(),
    agg_rows=None,
    by_leg_rows=None,
    by_router_rows=None,
    known_keys=("key-hash", "key-hash-2"),
    key_teams=None,
    known_teams=None,
    known_users=None,
    grade_rows=None,
) -> MagicMock:
    """The job-table fake honours the filters it is handed, so a read that forgets
    stopped_at sees rows the partial index would have released, one that forgets
    direction sees the opposite-direction legs a key may hold at the same time, and a
    group read that matched on a leg id would come back empty."""
    prisma = MagicMock()
    teams: Final = key_teams or {}
    team_aliases: Final = known_teams or {}
    user_emails: Final = known_users or {}

    async def find_tokens(*, where):
        """Honours the token filter, like the job-table fake below: the endpoint derives the
        job's teams from these rows, so a fake returning keys the request never named would
        validate against a team no leg of the job runs under."""
        requested = where["token"]["in"]
        return [_key_record(t, team_id=teams.get(t)) for t in known_keys if t in requested]

    prisma.db.litellm_verificationtoken.find_many = AsyncMock(side_effect=find_tokens)

    async def find_teams(*, where):
        requested = where["team_id"]["in"]
        return [_team_record(t, alias) for t, alias in team_aliases.items() if t in requested]

    async def find_users(*, where):
        requested = where["user_id"]["in"]
        return [_user_record(u, email) for u, email in user_emails.items() if u in requested]

    prisma.db.litellm_teamtable.find_many = AsyncMock(side_effect=find_teams)
    prisma.db.litellm_usertable.find_many = AsyncMock(side_effect=find_users)

    async def execute_raw(sql: str, *params: object):
        if "SET stopped_by" in sql:
            group = [row for row in stored if row.group_id == params[0]]
            counts = {row["job_id"]: row["attempt_count"] for row in prisma.attempt_rows}
            spends = {row["job_id"]: row["spend"] for row in prisma.attempt_rows}
            sampling = any(
                row.stopped_at is None
                and counts.get(row.id, 0) < row.max_turns
                and (row.max_budget is None or spends.get(row.id, 0.0) < row.max_budget)
                for row in group
            )
            window_open = bool(group) and group[0].ends_at > datetime.now(timezone.utc)
            claimable = [row for row in group if row.stopped_by is None]
            if not (claimable and sampling and window_open):
                return 0
            for row in claimable:
                row.stopped_by = params[1]
                if row.stopped_at is None:
                    row.stopped_at = datetime.fromisoformat(str(params[2])).replace(tzinfo=timezone.utc)
            return len(claimable)
        return 0

    prisma.db.execute_raw = AsyncMock(side_effect=execute_raw)
    stored = legs if isinstance(legs, list) else list(legs)

    async def find_many_legs(where=None, **_: object):
        current = list(stored)
        w = dict(where or {})
        if "OR" in w:
            pairs = [
                (
                    branch["target_type"],
                    branch["target_id"]["in"] if isinstance(branch["target_id"], dict) else [branch["target_id"]],
                )
                for branch in w["OR"]
            ]
            current = [
                row
                for row in current
                if any(row.target_type == target_type and row.target_id in ids for target_type, ids in pairs)
            ]
        if "direction" in w:
            current = [row for row in current if row.direction == w["direction"]]
        if "stopped_at" in w:
            current = [row for row in current if row.stopped_at is w["stopped_at"]]
        if "group_id" in w:
            wanted = w["group_id"]["in"] if isinstance(w["group_id"], dict) else [w["group_id"]]
            current = [row for row in current if row.group_id in wanted]
        return current

    def newest_groups(rows, limit):
        latest: dict = {}
        for row in rows:
            if row.group_id not in latest or row.created_at > latest[row.group_id]:
                latest[row.group_id] = row.created_at
        ordered = sorted(latest, key=lambda group_id: latest[group_id], reverse=True)
        return ordered[: int(limit)]

    def leg_dict(row):
        fields = (
            "id",
            "group_id",
            "target_type",
            "target_id",
            "router_name",
            "router_names",
            "models",
            "direction",
            "baseline_model",
            "judge_model",
            "shadow_percentage",
            "max_turns",
            "max_budget",
            "created_at",
            "ends_at",
            "stopped_at",
            "stopped_by",
        )
        return {field: getattr(row, field) for field in fields}

    prisma.db.litellm_shadowevaljob.find_many = AsyncMock(side_effect=find_many_legs)
    prisma.db.litellm_shadowevaljob.create_many = AsyncMock(return_value=1)
    prisma.db.litellm_shadowevaljob.update_many = AsyncMock(return_value=1)
    prisma.db.litellm_shadowevalattempt.find_first = AsyncMock(return_value=None)
    prisma.db.litellm_shadowevalfunnel.create_many = AsyncMock(return_value=1)
    prisma.attempt_rows = []

    async def query_raw(sql: str, *params: object):
        if "AS attempt_count" in sql:
            return prisma.attempt_rows
        if "GROUP BY group_id" in sql:
            scoped = [
                row
                for row in stored
                if "target_type = $2" not in sql or (row.target_type == params[1] and row.target_id == params[2])
            ]
            keep = set(newest_groups(scoped, params[0]))
            return [leg_dict(row) for row in stored if row.group_id in keep]
        if "FILTER (WHERE outcome != 'error')::int AS judged_count" in sql:
            return [{"judged_count": 10, "error_count": 2, "judge_spend": 0.031}]
        if "SELECT job_id AS grp" in sql:
            return by_leg_rows if by_leg_rows is not None else []
        if "a.real_grade" in sql:
            return grade_rows if grade_rows is not None else []
        if "COALESCE(a.router_name" in sql:
            return by_router_rows if by_router_rows is not None else []
        if 'FROM "LiteLLM_ShadowEvalFunnel"' in sql:
            return prisma.funnel_rows
        return agg_rows if agg_rows is not None else []

    prisma.funnel_rows = []
    prisma.db.query_raw = AsyncMock(side_effect=query_raw)
    return prisma


def _start_request(**overrides: object) -> StartShadowEvalRequest:
    payload = {
        "api_key_ids": ("key-hash",),
        "router_name": "my-router",
        "shadow_percentage": 10.0,
        "judge_model": "anthropic/claude-sonnet-5",
        "duration_days": 7,
        "max_budget": 5.0,
    }
    payload.update(overrides)
    return StartShadowEvalRequest.model_validate(payload)


def _configure_anthropic_sdk_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    monkeypatch.setattr(litellm, "anthropic_key", "sk-test")


@pytest.mark.asyncio
async def test_start_shadow_eval_writes_one_leg_per_key_in_one_statement(monkeypatch: pytest.MonkeyPatch):
    """N keys become N sibling rows sharing group_id and identical config, written by a
    single create_many so a unique-index loser rolls back the whole claim, and expiry or
    budget exhaustion frees every requested key's slot first."""
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    response = await start_shadow_eval(_start_request(api_key_ids=("key-hash", "key-hash-2")), ADMIN)

    sweep_sql, sweep_ids, sweep_type = prisma.db.execute_raw.call_args.args
    assert "stopped_at IS NULL" in sweep_sql
    assert "j.ends_at <= (NOW() AT TIME ZONE 'utc')" in sweep_sql
    assert "SET stopped_at = (NOW() AT TIME ZONE 'utc')" in sweep_sql
    assert ">= j.max_turns" in sweep_sql
    assert "j.max_budget IS NOT NULL" in sweep_sql
    assert ">= j.max_budget" in sweep_sql
    assert "SUM(a.judge_cost + a.shadow_cost + a.shadow_classifier_cost)" in sweep_sql
    assert "j.target_type = $2 AND j.target_id = ANY($1::text[])" in sweep_sql
    assert sweep_ids == ["key-hash", "key-hash-2"]
    assert sweep_type == "key"
    prisma.db.litellm_shadowevaljob.create_many.assert_awaited_once()
    rows = prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"]
    assert [(row["target_type"], row["target_id"]) for row in rows] == [("key", "key-hash"), ("key", "key-hash-2")]
    assert (
        len(
            {
                frozenset(
                    (k, tuple(v) if isinstance(v, list) else v) for k, v in row.items() if k not in ("target_id", "id")
                )
                for row in rows
            }
        )
        == 1
    )
    assert len({row["id"] for row in rows}) == len(rows)
    assert len({row["group_id"] for row in rows}) == 1
    assert all(row["max_turns"] == SHADOW_EVAL_TURN_VALVE and row["created_by"] == "admin" for row in rows)
    assert all(row["max_budget"] == 5.0 for row in rows)
    assert all("status" not in row for row in rows)
    assert response.job_id == rows[0]["group_id"]
    assert response.status == "running"
    assert response.judged_count is None
    assert [(target.target_id, target.max_budget, target.target_alias) for target in response.targets] == [
        ("key-hash", 5.0, "prod-alpha"),
        ("key-hash-2", 5.0, "prod-alpha"),
    ]
    assert all(target.target_type == "key" for target in response.targets)
    assert all(target.max_turns == SHADOW_EVAL_TURN_VALVE for target in response.targets)


@pytest.mark.asyncio
async def test_start_shadow_eval_multi_router_writes_the_set_on_every_leg(monkeypatch: pytest.MonkeyPatch):
    """A multi-router job stores the full set in router_names and the first router in
    router_name, so a rolling-deploy pod that predates router_names still runs a valid
    single-arm eval and its unstamped attempt rows attribute to that first router."""
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    response = await start_shadow_eval(
        _start_request(router_name=None, router_names=("my-router", "classifier-router")), ADMIN
    )

    rows = prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"]
    assert all(row["router_name"] == "my-router" for row in rows)
    assert all(row["router_names"] == ["my-router", "classifier-router"] for row in rows)
    assert response.router_names == ("my-router", "classifier-router")
    assert response.router_name == "my-router"


@pytest.mark.asyncio
async def test_start_shadow_eval_rejects_an_unconfigured_router_in_the_set(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException, match="not-a-router") as exc:
        await start_shadow_eval(_start_request(router_name=None, router_names=("my-router", "not-a-router")), ADMIN)

    assert exc.value.status_code == 400
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


@pytest.mark.asyncio
async def test_judge_collision_is_found_on_every_router_of_the_set(monkeypatch: pytest.MonkeyPatch):
    """The judge-as-candidate guard walks every candidate router: a judge that serves an
    arm of the SECOND router still poisons the whole job's win rates."""
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException, match="also an arm") as exc:
        await start_shadow_eval(_start_request(router_name=None, router_names=("my-router", "sonnet-router")), ADMIN)

    assert exc.value.status_code == 400
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


@pytest.mark.asyncio
async def test_start_shadow_eval_rejects_an_uncredentialed_sdk_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(litellm, "anthropic_key", None)
    monkeypatch.setattr(litellm, "api_key", None)

    with pytest.raises(HTTPException, match="ANTHROPIC_API_KEY") as exc:
        await start_shadow_eval(_start_request(), ADMIN)

    assert exc.value.status_code == 400
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("credential_name", ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"))
async def test_start_shadow_eval_accepts_an_sdk_judge_with_anthropic_credentials(
    monkeypatch: pytest.MonkeyPatch, credential_name: str
) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())
    monkeypatch.setattr(litellm, "anthropic_key", None)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv(credential_name, "test-credential")

    response = await start_shadow_eval(_start_request(), ADMIN)

    assert response.status == "running"
    prisma.db.litellm_shadowevaljob.create_many.assert_awaited_once()


@pytest.mark.asyncio
async def test_start_shadow_eval_accepts_an_sdk_judge_when_anthropic_secret_lookup_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server
    from litellm.integrations.custom_secret_manager import CustomSecretManager
    from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

    class AnthropicSecretManager(CustomSecretManager):
        def sync_read_secret(
            self, secret_name: str, optional_params: dict | None = None, timeout: float | None = None
        ) -> str | None:
            return "test-credential" if secret_name == "ANTHROPIC_API_KEY" else None

        async def async_read_secret(
            self, secret_name: str, optional_params: dict | None = None, timeout: float | None = None
        ) -> str | None:
            return self.sync_read_secret(secret_name, optional_params, timeout)

    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())
    monkeypatch.setattr(litellm, "anthropic_key", None)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "secret_manager_client", AnthropicSecretManager())
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    response = await start_shadow_eval(_start_request(), ADMIN)

    assert response.status == "running"
    prisma.db.litellm_shadowevaljob.create_many.assert_awaited_once()


@pytest.mark.asyncio
async def test_start_shadow_eval_accepts_a_configured_judge_without_anthropic_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())
    monkeypatch.setattr(litellm, "anthropic_key", None)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    response = await start_shadow_eval(_start_request(judge_model="house-sonnet"), ADMIN)

    assert response.status == "running"
    prisma.db.litellm_shadowevaljob.create_many.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller,request_overrides,claimed,expected_status",
    [
        (NON_ADMIN, {}, (), 403),
        (VIEWER, {}, (), 403),
        (ADMIN, {"router_name": "not-a-router"}, (), 400),
        (ADMIN, {"judge_model": "not/a real model!"}, (), 400),
        (ADMIN, {"judge_model": "my-router"}, (), 400),
        (ADMIN, {}, ("key-hash",), 409),
        (ADMIN, {"api_key_ids": ("key-hash", "key-hash-2")}, ("key-hash-2",), 409),
        (ADMIN, {"direction": "reverse", "baseline_model": "my-router"}, (), 400),
        (ADMIN, {"direction": "reverse", "baseline_model": "not/a real model!"}, (), 400),
        (ADMIN, {"direction": "reverse", "baseline_model": "openai/gpt-4o", "router_name": "not-a-router"}, (), 400),
        (ADMIN, {"judge_model": "pricey"}, (), 400),
        (ADMIN, {"judge_model": "mid"}, (), 400),
        (ADMIN, {"judge_model": "judge-alias"}, (), 400),
        (ADMIN, {"router_name": "sonnet-router"}, (), 400),
        (ADMIN, {"direction": "reverse", "baseline_model": "house-sonnet"}, (), 400),
    ],
    ids=[
        "non-admin",
        "view-only",
        "unknown-router",
        "unresolvable-judge",
        "router-as-judge",
        "already-active",
        "one-of-several-keys-already-active",
        "router-as-baseline",
        "unresolvable-baseline",
        "reverse-still-needs-an-auto-router",
        "judge-is-a-tier-model",
        "judge-is-the-routers-default-model",
        "judge-alias-resolves-to-a-tier-model",
        "default-judge-is-what-a-tier-deployment-serves",
        "judge-is-what-the-reverse-baseline-serves",
    ],
)
async def test_start_shadow_eval_rejections(
    monkeypatch: pytest.MonkeyPatch, caller, request_overrides, claimed, expected_status
):
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma(legs=[_leg_record(id=f"leg-{key}", group_id="job-7", target_id=key) for key in claimed])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(_start_request(**request_overrides), caller)
    assert exc.value.status_code == expected_status
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_overrides",
    [
        {"judge_model": "house-sonnet"},
        {"judge_model": "anthropic/claude-opus-4-5"},
        {"router_name": "sonnet-router", "judge_model": "pricey"},
        {"router_name": "classifier-router", "judge_model": "pricey"},
        {"direction": "reverse", "baseline_model": "house-sonnet", "judge_model": "openai/gpt-4.1"},
    ],
    ids=[
        "judge-serves-a-model-no-tier-serves",
        "judge-is-an-unconfigured-public-name",
        "judge-is-a-tier-of-a-DIFFERENT-router",
        "judge-is-only-the-routers-classifier",
        "reverse-judge-differs-from-both-arms",
    ],
)
async def test_start_shadow_eval_accepts_a_judge_that_serves_neither_arm(
    monkeypatch: pytest.MonkeyPatch, request_overrides: dict[str, object]
) -> None:
    """The negative class of the judge-as-candidate gate.

    Without these, a gate that refused every judge would pass the rejection table above
    while making the endpoint useless.
    """
    import litellm

    monkeypatch.setattr(litellm, "api_key", "sk-test")
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    response = await start_shadow_eval(_start_request(**request_overrides), ADMIN)

    assert response.job_id
    prisma.db.litellm_shadowevaljob.create_many.assert_awaited_once()


@pytest.mark.asyncio
async def test_start_shadow_eval_names_the_colliding_arm_by_the_deployment_the_admin_configured(
    monkeypatch: pytest.MonkeyPatch,
):
    """The gate compares what would ANSWER each name, not the names themselves.

    `anthropic/claude-sonnet-5` shares no substring with the deployment `house-sonnet` that
    serves it, so a spelling comparison accepts this job and the run's whole budget buys a
    result that has to be discarded. The detail has to name the deployment, since that is
    the thing the admin can go and change.
    """
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    monkeypatch.setattr(proxy_server, "prisma_client", _shadow_prisma())
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(_start_request(router_name="sonnet-router"), ADMIN)

    assert exc.value.status_code == 400
    assert "house-sonnet" in str(exc.value.detail)
    assert "anthropic/claude-sonnet-5" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_start_shadow_eval_names_the_busy_key_and_its_job(monkeypatch: pytest.MonkeyPatch):
    """A key busy elsewhere blocks the whole start rather than being silently dropped from
    it, and the 409 names which key and which job so the caller can stop or drop it."""
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma(legs=[_leg_record(id="leg-b", group_id="job-7", target_id="key-hash-2")])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(_start_request(api_key_ids=("key-hash", "key-hash-2")), ADMIN)
    assert exc.value.status_code == 409
    assert "key key-hash-2 (job job-7)" in exc.value.detail


@pytest.mark.asyncio
async def test_start_shadow_eval_reuses_a_key_whose_previous_job_already_stopped(monkeypatch: pytest.MonkeyPatch):
    """The claim is held by unstopped legs only, matching the partial unique index. A read
    that forgets that would strand every key that has ever finished a job."""
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma(legs=[_leg_record(group_id="job-7", stopped_at=datetime.now(timezone.utc))])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    job = await start_shadow_eval(_start_request(), ADMIN)

    assert job.status == "running"
    prisma.db.litellm_shadowevaljob.create_many.assert_awaited_once()


@pytest.mark.asyncio
async def test_start_shadow_eval_rejects_an_uncredentialed_sdk_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(litellm, "anthropic_key", None)
    monkeypatch.setattr(litellm, "api_key", None)

    with pytest.raises(HTTPException, match=r"baseline_model.*ANTHROPIC_API_KEY") as exc:
        await start_shadow_eval(
            _start_request(
                direction="reverse",
                router_name="sonnet-router",
                judge_model="pricey",
                baseline_model="anthropic/claude-sonnet-5",
            ),
            ADMIN,
        )

    assert exc.value.status_code == 400
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


@pytest.mark.asyncio
async def test_start_shadow_eval_reverse_records_its_arms_and_holds_its_own_slot(monkeypatch: pytest.MonkeyPatch):
    """The two directions ask opposite questions of the same key, so a forward job holding
    the slot must not block a reverse one. The second reverse start still 409s."""
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    legs = [_leg_record(group_id="job-fwd")]
    prisma = _shadow_prisma(legs=legs)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    reverse = _start_request(direction="reverse", baseline_model="openai/gpt-4o")
    response = await start_shadow_eval(reverse, ADMIN)

    assert (response.direction, response.baseline_model) == ("reverse", "openai/gpt-4o")
    rows = prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"]
    assert rows[0]["direction"] == "reverse"
    assert rows[0]["baseline_model"] == "openai/gpt-4o"

    legs.append(_leg_record(id="leg-2", group_id="job-rev", direction="reverse"))
    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(reverse, ADMIN)
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_start_shadow_eval_forward_leaves_the_baseline_column_empty(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    await start_shadow_eval(_start_request(), ADMIN)

    rows = prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"]
    assert rows[0]["direction"] == "forward"
    assert rows[0]["baseline_model"] is None


@pytest.mark.asyncio
async def test_start_shadow_eval_writes_the_model_scope_on_every_leg_and_echoes_it(monkeypatch: pytest.MonkeyPatch):
    """A model scope is job config, so every leg carries the same copy and both the start
    response and a later list read report it; an auto-router is a legitimate scope (a
    forward job on one router may sample what another router serves today)."""
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    response = await start_shadow_eval(
        _start_request(api_key_ids=("key-hash", "key-hash-2"), models=("cheap", "sonnet-router")), ADMIN
    )

    rows = prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"]
    assert [row["models"] for row in rows] == [["cheap", "sonnet-router"], ["cheap", "sonnet-router"]]
    assert response.models == ("cheap", "sonnet-router")

    listed = _shadow_prisma(legs=[_leg_record(models=("cheap",)), _leg_record(id="leg-0", group_id="job-0")])
    monkeypatch.setattr(proxy_server, "prisma_client", listed)
    jobs = await list_shadow_eval_jobs(VIEWER, target_type=None, target_id=None, limit=50)
    assert {job.job_id: job.models for job in jobs} == {"job-1": ("cheap",), "job-0": ()}


@pytest.mark.asyncio
async def test_start_shadow_eval_accepts_a_team_public_scope_for_a_user_target(monkeypatch: pytest.MonkeyPatch):
    """A user's traffic can arrive on any team's key, so a name only one team can ask for
    is a legitimate scope for a user target even though it resolves for nobody unscoped."""
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma(known_users={"dev-alice": "alice@example.com"})
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    response = await start_shadow_eval(
        _start_request(api_key_ids=(), user_ids=("dev-alice",), models=("house-judge",)), ADMIN
    )

    assert response.models == ("house-judge",)
    assert prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"][0]["models"] == ["house-judge"]


@pytest.mark.asyncio
async def test_start_shadow_eval_rejects_a_model_scope_this_proxy_does_not_serve(monkeypatch: pytest.MonkeyPatch):
    """A typo'd model name would otherwise start a job that samples nothing. Only the
    unresolvable names are reported, so the caller fixes them in one round."""
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(_start_request(models=("cheap", "no-such-model-zzz")), ADMIN)
    assert exc.value.status_code == 400
    assert "'no-such-model-zzz'" in exc.value.detail
    assert "'cheap'" not in exc.value.detail
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


def test_start_request_dedupes_the_model_scope_and_rejects_blank_names():
    assert _start_request(models=("cheap", "mid", "cheap")).models == ("cheap", "mid")
    assert _start_request().models == ()
    with pytest.raises(ValidationError, match="non-empty model group names"):
        _start_request(models=("cheap", " "))


def test_start_request_rejects_a_model_scope_on_a_reverse_job():
    """Reverse admission is the router's own traffic, whose requested group is always the
    router, so a plain-model scope would sample nothing and the router itself is a no-op."""
    with pytest.raises(ValidationError, match="only meaningful for a forward job"):
        _start_request(direction="reverse", baseline_model="cheap", models=("mid",))
    with pytest.raises(ValidationError, match="only meaningful for a forward job"):
        _start_request(direction="reverse", baseline_model="cheap", models=("my-router",))
    assert _start_request(direction="reverse", baseline_model="cheap").models == ()


@pytest.mark.asyncio
async def test_start_shadow_eval_rejects_keys_this_proxy_does_not_know(monkeypatch: pytest.MonkeyPatch):
    """A typo'd api_key_id would otherwise create a leg no traffic can ever match. Every
    unknown key is named at once, so a caller passing several fixes them in one round."""
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(known_keys=("key-hash",))
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(_start_request(api_key_ids=("key-hash", "typo-a", "typo-b")), ADMIN)
    assert exc.value.status_code == 400
    assert "typo-a, typo-b" in exc.value.detail
    assert "key-hash," not in exc.value.detail
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


def test_start_shadow_eval_request_dedupes_and_bounds_the_key_set():
    """A key named twice would collide with itself on the one-active-per-key index, a job
    scoping no key samples nothing, and the key-count cap bounds every downstream read."""
    assert _start_request(api_key_ids=("a", "b", "a")).api_key_ids == ("a", "b")
    assert len(_start_request(api_key_ids=tuple(f"k{i}" for i in range(100))).api_key_ids) == 100
    with pytest.raises(ValidationError):
        _start_request(api_key_ids=())
    with pytest.raises(ValidationError):
        _start_request(api_key_ids=tuple(f"k{i}" for i in range(101)))


def test_start_request_bounds_the_combined_target_count_across_types():
    """The 1..100 bound counts keys, teams, and users together, so a caller cannot dodge
    it by spreading targets over the three fields, and a request naming no target of any
    type samples nothing and is rejected."""
    with pytest.raises(ValidationError, match="at least one target"):
        _start_request(api_key_ids=(), team_ids=(), user_ids=())
    with pytest.raises(ValidationError, match="at most 100 targets"):
        _start_request(api_key_ids=tuple(f"k{i}" for i in range(60)), team_ids=tuple(f"t{i}" for i in range(41)))
    mixed = _start_request(api_key_ids=tuple(f"k{i}" for i in range(60)), team_ids=tuple(f"t{i}" for i in range(40)))
    assert len(mixed.api_key_ids) + len(mixed.team_ids) == 100


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides,prisma_kwargs,expected_target",
    [
        (
            {"api_key_ids": (), "team_ids": ("team-eng",)},
            {"known_teams": {"team-eng": "Engineering"}},
            ("team", "team-eng", "Engineering"),
        ),
        (
            {"api_key_ids": (), "user_ids": ("dev-alice",)},
            {"known_users": {"dev-alice": "alice@example.com"}},
            ("user", "dev-alice", "alice@example.com"),
        ),
    ],
    ids=["team-target-labeled-by-team-alias", "user-target-labeled-by-user-email"],
)
async def test_start_shadow_eval_creates_typed_legs_for_team_and_user_targets(
    monkeypatch: pytest.MonkeyPatch, overrides, prisma_kwargs, expected_target
):
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma(**prisma_kwargs)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    response = await start_shadow_eval(_start_request(**overrides), ADMIN)

    target_type, target_id, target_alias = expected_target
    rows = prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"]
    assert [(row["target_type"], row["target_id"]) for row in rows] == [(target_type, target_id)]
    assert response.status == "running"
    target = response.targets[0]
    assert (target.target_type, target.target_id, target.target_alias, target.key_name) == (
        target_type,
        target_id,
        target_alias,
        None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides,prisma_kwargs,expected_detail",
    [
        (
            {"api_key_ids": (), "team_ids": ("team-eng", "team-ghost")},
            {"known_teams": {"team-eng": "Engineering"}},
            "team_ids not on this proxy: team-ghost",
        ),
        (
            {"api_key_ids": (), "user_ids": ("dev-alice", "dev-ghost")},
            {"known_users": {"dev-alice": "alice@example.com"}},
            "user_ids not on this proxy: dev-ghost",
        ),
    ],
    ids=["unknown-team", "unknown-user"],
)
async def test_start_shadow_eval_rejects_teams_and_users_this_proxy_does_not_know(
    monkeypatch: pytest.MonkeyPatch, overrides, prisma_kwargs, expected_detail
):
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma(**prisma_kwargs)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(_start_request(**overrides), ADMIN)
    assert exc.value.status_code == 400
    assert expected_detail in exc.value.detail
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


@pytest.mark.asyncio
async def test_start_shadow_eval_mixed_targets_create_both_legs_and_sweep_once_per_type(
    monkeypatch: pytest.MonkeyPatch,
):
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma(known_teams={"team-eng": "Engineering"})
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    response = await start_shadow_eval(_start_request(team_ids=("team-eng",)), ADMIN)

    rows = prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"]
    assert [(row["target_type"], row["target_id"]) for row in rows] == [("key", "key-hash"), ("team", "team-eng")]
    assert len({row["group_id"] for row in rows}) == 1
    sweeps = [
        call.args
        for call in prisma.db.execute_raw.await_args_list
        if "SET stopped_at = (NOW() AT TIME ZONE 'utc')" in call.args[0]
    ]
    assert [(ids, target_type) for _, ids, target_type in sweeps] == [(["key-hash"], "key"), (["team-eng"], "team")]
    assert [(t.target_type, t.target_id, t.target_alias) for t in response.targets] == [
        ("key", "key-hash", "prod-alpha"),
        ("team", "team-eng", "Engineering"),
    ]


@pytest.mark.asyncio
async def test_start_shadow_eval_names_the_busy_team_target(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma(
        legs=[_leg_record(id="leg-t", group_id="job-7", target_type="team", target_id="team-eng")],
        known_teams={"team-eng": "Engineering"},
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(_start_request(api_key_ids=(), team_ids=("team-eng",)), ADMIN)
    assert exc.value.status_code == 409
    assert "team team-eng (job job-7)" in exc.value.detail
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


@pytest.mark.asyncio
async def test_start_shadow_eval_claim_matches_exact_target_pairs_not_bare_ids(monkeypatch: pytest.MonkeyPatch):
    """A key whose hash happens to spell a team's id must not hold the team's slot: the
    claim matches (target_type, target_id) pairs, never ids across kinds."""
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma(
        legs=[_leg_record(id="leg-k", group_id="job-7", target_type="key", target_id="team-eng")],
        known_teams={"team-eng": "Engineering"},
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    response = await start_shadow_eval(_start_request(api_key_ids=(), team_ids=("team-eng",)), ADMIN)

    assert response.status == "running"
    prisma.db.litellm_shadowevaljob.create_many.assert_awaited_once()


@pytest.mark.asyncio
async def test_list_shadow_eval_jobs_rejects_a_lone_filter_half(monkeypatch: pytest.MonkeyPatch):
    """target_type and target_id only mean anything together: a bare id could name a key
    or a team, and a bare type filters nothing."""
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(legs=[_leg_record()])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(HTTPException) as id_only:
        await list_shadow_eval_jobs(VIEWER, target_type=None, target_id="key-hash", limit=50)
    assert id_only.value.status_code == 400

    with pytest.raises(HTTPException) as type_only:
        await list_shadow_eval_jobs(VIEWER, target_type="key", target_id=None, limit=50)
    assert type_only.value.status_code == 400
    prisma.db.query_raw.assert_not_called()


@pytest.mark.asyncio
async def test_start_shadow_eval_concurrent_unique_violation_is_a_409(monkeypatch: pytest.MonkeyPatch):
    from prisma.errors import UniqueViolationError

    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma()
    prisma.db.litellm_shadowevaljob.create_many = AsyncMock(
        side_effect=UniqueViolationError(MagicMock(message="unique constraint"))
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(_start_request(), ADMIN)
    assert exc.value.status_code == 409


@pytest.mark.parametrize(
    "overrides",
    [
        {"direction": "reverse"},
        {"baseline_model": "openai/gpt-4o"},
        {"direction": "sideways", "baseline_model": "openai/gpt-4o"},
    ],
    ids=["reverse-without-baseline", "forward-with-baseline", "unknown-direction"],
)
def test_start_request_pins_baseline_model_to_reverse(overrides):
    """A forward job has no second arm to name and a reverse job cannot run without one,
    so neither shape reaches the endpoint to be half-validated there."""
    with pytest.raises(ValidationError):
        _start_request(**overrides)


@pytest.mark.asyncio
async def test_get_shadow_eval_job_pools_counts_and_slices_results_per_key(monkeypatch: pytest.MonkeyPatch):
    """One read answers for every leg: totals and stratifications aggregate over the
    group's leg ids, and the by-key slice maps each leg id back to its key hash."""
    import litellm.proxy.proxy_server as proxy_server

    tier_rows = [
        {
            "grp": "SIMPLE",
            "turn_count": 8,
            "real_wins": 2,
            "shadow_wins": 4,
            "ties": 2,
            "avg_confidence": 0.8,
            "real_spend": 0.08,
            "shadow_spend": 0.02,
            "cache_hit_turns": 1,
        },
        {
            "grp": "REASONING",
            "turn_count": 2,
            "real_wins": 2,
            "shadow_wins": 0,
            "ties": 0,
            "avg_confidence": 0.9,
            "real_spend": 0.04,
            "shadow_spend": 0.05,
            "cache_hit_turns": 0,
        },
    ]
    leg_rows = [
        {
            "grp": "leg-1",
            "turn_count": 6,
            "real_wins": 1,
            "shadow_wins": 4,
            "ties": 1,
            "avg_confidence": 0.7,
            "real_spend": 0.07,
            "shadow_spend": 0.03,
            "cache_hit_turns": 0,
        },
        {
            "grp": "leg-2",
            "turn_count": 4,
            "real_wins": 3,
            "shadow_wins": 0,
            "ties": 1,
            "avg_confidence": 0.6,
            "real_spend": 0.05,
            "shadow_spend": 0.04,
            "cache_hit_turns": 1,
        },
    ]
    prisma = _shadow_prisma(
        legs=[_leg_record(), _leg_record(id="leg-2", target_id="key-hash-2", max_turns=50)],
        agg_rows=tier_rows,
        by_leg_rows=leg_rows,
    )
    prisma.db.litellm_shadowevalattempt.find_first = AsyncMock(return_value=MagicMock(error="judge call failed: boom"))
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response = await get_shadow_eval_job("job-1", VIEWER)

    assert response.job_id == "job-1"
    assert response.status == "running"
    assert response.judged_count == 10
    assert response.error_count == 2
    assert response.judge_spend == 0.031
    assert response.last_error == "judge call failed: boom"
    assert [s.group for s in response.results.by_tier] == ["SIMPLE", "REASONING"]
    assert response.results.by_tier[0].shadow_win_rate_pct == 50.0
    assert response.results.overall_shadow_win_rate_pct == 40.0
    assert response.results.overall_tie_rate_pct == 20.0
    verdicts_by_target = {(t.target_type, t.target_id): t.verdicts for t in response.targets}
    assert verdicts_by_target[("key", "key-hash")].turn_count == 6
    assert verdicts_by_target[("key", "key-hash")].shadow_win_rate_pct == 66.7
    assert verdicts_by_target[("key", "key-hash-2")].turn_count == 4
    agg_sql = next(call.args[0] for call in prisma.db.query_raw.await_args_list if "real_spend" in call.args[0])
    assert agg_sql.count("FILTER (WHERE real_cost IS NOT NULL AND NOT real_cache_hit)") == 2
    assert response.results.by_tier[0].real_spend == 0.08
    assert response.results.by_tier[0].shadow_spend == 0.02
    assert response.results.by_tier[0].cache_hit_turns == 1
    assert response.results.sampled_real_spend == pytest.approx(0.12)
    assert response.results.sampled_shadow_spend == pytest.approx(0.07)
    assert response.results.not_sampled_count is None
    assert response.results.unjudgeable_count is None
    assert response.results.shed_count is None
    assert [(target.target_id, target.max_turns) for target in response.targets] == [
        ("key-hash", 200),
        ("key-hash-2", 50),
    ]
    totals_args = [call.args for call in prisma.db.query_raw.await_args_list if "judged_count" in call.args[0]]
    assert totals_args == [(totals_args[0][0], ["leg-1", "leg-2"])]
    error_where = prisma.db.litellm_shadowevalattempt.find_first.call_args.kwargs["where"]
    assert error_where == {"job_id": {"in": ["leg-1", "leg-2"]}, "outcome": "error"}


@pytest.mark.asyncio
async def test_get_shadow_eval_job_slices_results_per_router(monkeypatch: pytest.MonkeyPatch):
    """A multi-router job's detail carries one slice per arm, aggregated by the arm
    stamped on each attempt row, with unstamped legacy rows attributed to the job's own
    router by the read (the COALESCE against the leg's router_name)."""
    import litellm.proxy.proxy_server as proxy_server

    def agg(grp: str, wins: int) -> dict[str, object]:
        return {
            "grp": grp,
            "turn_count": 4,
            "real_wins": 4 - wins,
            "shadow_wins": wins,
            "ties": 0,
            "avg_confidence": 0.8,
            "real_spend": 0.08,
            "shadow_spend": 0.02,
            "cache_hit_turns": 0,
        }

    prisma = _shadow_prisma(
        legs=[_leg_record(router_names=("my-router", "alt-router"))],
        agg_rows=[agg("SIMPLE", 3)],
        by_router_rows=[agg("my-router", 1), agg("alt-router", 3)],
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response = await get_shadow_eval_job("job-1", VIEWER)

    assert response.router_names == ("my-router", "alt-router")
    assert response.router_name == "my-router"
    assert [(s.group, s.shadow_win_rate_pct) for s in response.results.by_router] == [
        ("my-router", 25.0),
        ("alt-router", 75.0),
    ]
    router_sql = next(
        call.args[0] for call in prisma.db.query_raw.await_args_list if "COALESCE(a.router_name" in call.args[0]
    )
    assert "COALESCE(a.router_name, j.router_name)" in router_sql
    assert 'JOIN "LiteLLM_ShadowEvalJob" j ON j.id = a.job_id' in router_sql
    assert "a.job_id = ANY($1::text[])" in router_sql


@pytest.mark.asyncio
async def test_job_responses_resolve_router_names_with_legacy_fallback(monkeypatch: pytest.MonkeyPatch):
    """Rows from before router_names existed carry their whole set in router_name."""
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(legs=[_leg_record(router_names=())])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response = await get_shadow_eval_job("job-1", VIEWER)

    assert response.router_names == ("my-router",)
    assert response.router_name == "my-router"


@pytest.mark.asyncio
async def test_get_shadow_eval_job_404s_and_gates_on_role(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", _shadow_prisma())

    with pytest.raises(HTTPException) as missing:
        await get_shadow_eval_job("nope", VIEWER)
    assert missing.value.status_code == 404

    with pytest.raises(HTTPException) as forbidden:
        await get_shadow_eval_job("job-1", NON_ADMIN)
    assert forbidden.value.status_code == 403


@pytest.mark.asyncio
async def test_list_shadow_eval_jobs_collapses_legs_into_jobs_newest_first(monkeypatch: pytest.MonkeyPatch):
    """A job over two keys is one list entry with both keys, not two entries, and a job
    whose keys all stopped reads stopped while a half-stopped one still runs."""
    import litellm.proxy.proxy_server as proxy_server

    stamp = datetime.now(timezone.utc)
    prisma = _shadow_prisma(
        legs=[
            _leg_record(created_at=datetime(2026, 8, 13, tzinfo=timezone.utc)),
            _leg_record(
                id="leg-2",
                target_id="key-hash-2",
                stopped_at=stamp,
                created_at=datetime(2026, 8, 13, tzinfo=timezone.utc),
            ),
            _leg_record(
                id="leg-3",
                group_id="job-2",
                stopped_at=stamp,
                created_at=datetime(2026, 8, 12, tzinfo=timezone.utc),
            ),
            _leg_record(
                id="leg-4",
                group_id="job-3",
                ends_at=datetime.now(timezone.utc) - timedelta(days=1),
                created_at=datetime(2026, 8, 11, tzinfo=timezone.utc),
            ),
        ]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    jobs = await list_shadow_eval_jobs(VIEWER, target_type=None, target_id=None, limit=50)

    assert [(job.job_id, job.status) for job in jobs] == [
        ("job-1", "running"),
        ("job-2", "stopped"),
        ("job-3", "completed"),
    ]
    assert [target.target_id for target in jobs[0].targets] == ["key-hash", "key-hash-2"]
    assert all(job.judged_count is None and job.results is None for job in jobs)
    legs_sql, legs_limit = prisma.db.query_raw.await_args_list[0].args
    assert "GROUP BY group_id ORDER BY MAX(created_at) DESC LIMIT $1::int" in legs_sql
    assert legs_limit == 50
    counts_sql, _ = prisma.db.query_raw.await_args_list[1].args
    assert "AS attempt_count" in counts_sql
    assert "j.stopped_at IS NULL OR a.created_at <= j.stopped_at" in counts_sql
    assert prisma.db.query_raw.await_count == 2
    group_reads = [
        call
        for call in prisma.db.litellm_shadowevaljob.find_many.call_args_list
        if "group_id" in call.kwargs.get("where", {})
    ]
    assert group_reads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", ["key", "team", "budget", None])
async def test_jev_test_routing_authorizes_paid_evaluation_before_contacting_typesafe(
    monkeypatch: pytest.MonkeyPatch, denial: str | None
) -> None:
    router, recorded_calls = _recording_router("SIMPLE")
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setenv("TYPESAFE_API_KEY", "test")
    monkeypatch.setenv("TYPESAFE_API_BASE", "https://typesafe.test")
    models: Final = ["cheap-model", "typesafe/jev-latest"]
    actor: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.PROXY_ADMIN,
        api_key="sk-jev-test",
        user_id="admin",
        models=["cheap-model"] if denial == "key" else models,
        team_id="jev-test-team" if denial == "team" else None,
        team_models=["cheap-model"] if denial == "team" else models,
        max_budget=1,
        spend=1 if denial == "budget" else 0,
    )
    with respx.mock(assert_all_called=False) as http:
        handler: Final = http_handler.AsyncHTTPHandler()
        handler.client = httpx.AsyncClient(transport=httpx.MockTransport(http.async_handler))

        def http_client(_provider: object) -> http_handler.AsyncHTTPHandler:
            return handler

        monkeypatch.setattr(complexity_module, "get_async_httpx_client", http_client)
        evaluation: Final = http.post("https://typesafe.test/v1/systemone").mock(
            return_value=httpx.Response(
                200,
                json={
                    "answers": {
                        "tier": {"type": "choice", "choice": "SIMPLE", "confidence": 1, "probabilities": {"SIMPLE": 1}}
                    }
                },
            )
        )
        call: Final = preview_auto_router_routing(
            http_request=ROUTING_HTTP_REQUEST,
            data=_request("small deterministic ask", classifier_type="jev", jev_classifier_config={}),
            user_api_key_dict=actor,
        )
        if denial is not None:
            with pytest.raises(ProxyException) as exc:
                await call
            assert (
                exc.value.type
                == {
                    "key": ProxyErrorTypes.key_model_access_denied,
                    "team": ProxyErrorTypes.team_model_access_denied,
                    "budget": ProxyErrorTypes.budget_exceeded,
                }[denial]
            )
            assert evaluation.call_count == 0
        else:
            response: Final = await call
            assert response.routing_decision["cause"] == "jev_classifier"
            assert response.routed_model == "cheap-model"
            assert evaluation.call_count == 1
        assert recorded_calls == []
        await handler.client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "allowed",
        "credential-free",
        "team-admin-environment",
        "missing",
        "blocked",
        "key",
        "budget",
        "team",
        "not-router",
    ],
)
async def test_saved_jev_probe_uses_authorized_server_configuration(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    router, recorded_calls = _recording_router("SIMPLE")
    stored_key: Final = "synthetic-server-jev-key"
    monkeypatch.setenv("SAVED_JEV_KEY", stored_key)
    monkeypatch.setenv("SAVED_JEV_BASE", "https://saved-jev.test")
    stored_config: Final = {
        "classifier_type": "jev",
        "tiers": TIERS,
        "jev_classifier_config": (
            {"api_key": "os.environ/SAVED_JEV_KEY", "api_base": "os.environ/SAVED_JEV_BASE"}
            if case == "team-admin-environment"
            else {"api_key": stored_key, "api_base": "https://saved-jev.test"}
        ),
    }
    router.add_deployment(
        Deployment.model_validate(
            {
                "model_name": "saved-jev",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini" if case == "not-router" else "auto_router/complexity_router",
                    "complexity_router_config": stored_config,
                },
                "model_info": {
                    "id": "saved-jev-id",
                    "blocked": case == "blocked",
                    "team_id": (
                        "owner-team"
                        if case == "team"
                        else "admin-preview-team"
                        if case == "team-admin-environment"
                        else None
                    ),
                },
            }
        )
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    actor: Final = (
        _configure_member_preview(monkeypatch)
        if case == "team"
        else _configure_team_admin_preview(monkeypatch)
        if case == "team-admin-environment"
        else UserAPIKeyAuth(
            user_role=LitellmUserRoles.PROXY_ADMIN,
            api_key="sk-probe",
            user_id="admin",
            models=["typesafe/jev-latest"] if case == "key" else ["saved-jev", "typesafe/jev-latest"],
            max_budget=1,
            spend=1 if case == "budget" else 0,
        )
    )
    request: Final = _request_from(
        {
            "prompt": "what is 2+2",
            "saved_model_id": "missing-id" if case == "missing" else "saved-jev-id",
            "team_id": (
                "member-preview-team"
                if case == "team"
                else "admin-preview-team"
                if case == "team-admin-environment"
                else None
            ),
        },
        classifier_type="jev",
        jev_classifier_config=(
            {"model": "jev-latest", "timeout_ms": 3000}
            if case == "credential-free"
            else {"api_key": "os.environ/IGNORED_BROWSER_KEY", "api_base": "https://browser-override.test"}
            if case == "team-admin-environment"
            else {"api_key": "masked-key", "api_base": "https://browser-override.test"}
        ),
    )
    with respx.mock(assert_all_called=False) as http:
        handler: Final = http_handler.AsyncHTTPHandler()
        handler.client = httpx.AsyncClient(transport=httpx.MockTransport(http.async_handler))

        def http_client(_provider: object) -> http_handler.AsyncHTTPHandler:
            return handler

        monkeypatch.setattr(complexity_module, "get_async_httpx_client", http_client)
        evaluation: Final = http.post("https://saved-jev.test/v1/systemone").mock(
            return_value=httpx.Response(
                200,
                json={
                    "answers": {
                        "tier": {"type": "choice", "choice": "SIMPLE", "confidence": 1, "probabilities": {"SIMPLE": 1}}
                    }
                },
            )
        )
        operation: Final = preview_auto_router_routing(request, actor, ROUTING_HTTP_REQUEST)
        if case in ("missing", "blocked", "team", "not-router"):
            with pytest.raises(HTTPException) as denied:
                await operation
            assert denied.value.status_code == {"missing": 404, "blocked": 404, "team": 403, "not-router": 400}[case]
        elif case in ("key", "budget"):
            with pytest.raises(ProxyException) as forbidden:
                await operation
            assert forbidden.value.type == (
                ProxyErrorTypes.key_model_access_denied if case == "key" else ProxyErrorTypes.budget_exceeded
            )
        else:
            result: Final = await operation
            assert result.routing_decision["cause"] == "jev_classifier"
            assert result.routed_model == "cheap-model"
            assert evaluation.calls.last.request.headers["authorization"] == f"Bearer {stored_key}"
            assert stored_key not in result.model_dump_json()
        assert evaluation.call_count == (1 if case in ("allowed", "credential-free", "team-admin-environment") else 0)
        assert recorded_calls == []
        await handler.client.aclose()


@pytest.mark.asyncio
async def test_list_shadow_eval_jobs_filters_to_jobs_containing_the_key(monkeypatch: pytest.MonkeyPatch):
    """The filter matches a key anywhere in a job's key set and still returns the whole
    job, sibling keys included."""
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(
        legs=[
            _leg_record(),
            _leg_record(id="leg-2", target_id="key-hash-2"),
            _leg_record(id="leg-3", group_id="job-2", target_id="key-hash-2"),
            _leg_record(id="leg-4", group_id="job-3"),
        ]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    jobs = await list_shadow_eval_jobs(VIEWER, target_type="key", target_id="key-hash-2", limit=50)

    assert [job.job_id for job in jobs] == ["job-1", "job-2"]
    assert [target.target_id for target in jobs[0].targets] == ["key-hash", "key-hash-2"]
    legs_sql, *legs_params = prisma.db.query_raw.await_args_list[0].args
    assert "WHERE target_type = $2 AND target_id = $3" in legs_sql
    assert legs_params == [50, "key", "key-hash-2"]


@pytest.mark.parametrize(
    ("stopped_flags", "days_left", "expected"),
    [
        ((False, False), 7, "running"),
        ((True, False), 7, "running"),
        ((True, True), 7, "stopped"),
        ((True, True), -1, "completed"),
        ((False, False), -1, "completed"),
    ],
)
@pytest.mark.asyncio
async def test_job_status_runs_until_every_key_stops_and_completed_outranks_stopped(
    monkeypatch: pytest.MonkeyPatch, stopped_flags: tuple[bool, ...], days_left: int, expected: str
):
    import litellm.proxy.proxy_server as proxy_server

    stamp = datetime.now(timezone.utc)
    prisma = _shadow_prisma(
        legs=[
            _leg_record(
                id=f"leg-{index}",
                target_id=f"key-{index}",
                stopped_at=stamp if stopped else None,
                ends_at=datetime.now(timezone.utc) + timedelta(days=days_left),
            )
            for index, stopped in enumerate(stopped_flags)
        ]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    jobs = await list_shadow_eval_jobs(VIEWER, target_type=None, target_id=None, limit=50)

    assert [job.status for job in jobs] == [expected]


@pytest.mark.asyncio
async def test_list_reads_completed_once_every_key_spends_its_budget(monkeypatch: pytest.MonkeyPatch):
    """A job whose keys all exhausted their turn budgets stopped sampling on its own, so
    it must read completed on the very next list, before any sweep stamps its legs; one
    key under budget keeps the whole job running. An operator starting an unrelated eval
    must never look like it terminated a finished one."""
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(
        legs=[
            _leg_record(max_turns=5),
            _leg_record(id="leg-2", target_id="key-hash-2", max_turns=5),
            _leg_record(id="leg-3", group_id="job-2", target_id="key-hash", max_turns=5),
            _leg_record(id="leg-4", group_id="job-2", target_id="key-hash-2", max_turns=5),
        ]
    )
    prisma.attempt_rows = [
        {"job_id": "leg-1", "attempt_count": 5, "spend": 0.0},
        {"job_id": "leg-2", "attempt_count": 6, "spend": 0.0},
        {"job_id": "leg-3", "attempt_count": 5, "spend": 0.0},
        {"job_id": "leg-4", "attempt_count": 3, "spend": 0.0},
    ]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    jobs = await list_shadow_eval_jobs(VIEWER, target_type=None, target_id=None, limit=50)

    by_id = {job.job_id: job for job in jobs}
    assert by_id["job-1"].status == "completed"
    assert all(target.stopped_at is None for target in by_id["job-1"].targets)
    assert by_id["job-2"].status == "running"
    assert {t.target_id: t.attempt_count for t in by_id["job-2"].targets} == {"key-hash": 5, "key-hash-2": 3}


@pytest.mark.asyncio
async def test_recorded_operator_stop_outranks_budget_arithmetic(monkeypatch: pytest.MonkeyPatch):
    """A detached attempt can land around the stop and push the raw count past the
    budget; the recorded stopped_by must keep the job reading stopped regardless."""
    import litellm.proxy.proxy_server as proxy_server

    stamp = datetime.now(timezone.utc)
    prisma = _shadow_prisma(legs=[_leg_record(max_turns=5, stopped_at=stamp, stopped_by="admin")])
    prisma.attempt_rows = [{"job_id": "leg-1", "attempt_count": 6, "spend": 0.0}]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    jobs = await list_shadow_eval_jobs(VIEWER, target_type=None, target_id=None, limit=50)
    assert jobs[0].status == "stopped"
    assert jobs[0].stopped_by == "admin"

    detail = await get_shadow_eval_job("job-1", VIEWER)
    assert detail.status == "stopped"


@pytest.mark.asyncio
async def test_backfilled_legacy_stop_never_reads_as_completion(monkeypatch: pytest.MonkeyPatch):
    """Jobs stopped before stopped_by existed are backfilled with 'unknown' by the
    migration, so even one whose stray attempts crossed the budget stays stopped."""
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(
        legs=[_leg_record(max_turns=5, stopped_at=datetime.now(timezone.utc), stopped_by="unknown")]
    )
    prisma.attempt_rows = [{"job_id": "leg-1", "attempt_count": 6, "spend": 0.0}]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    jobs = await list_shadow_eval_jobs(VIEWER, target_type=None, target_id=None, limit=50)
    assert jobs[0].status == "stopped"


def test_stopped_by_migration_backfills_every_job_that_displayed_stopped():
    """The migration must close the pre-column population: without the backfill, a
    legacy stop whose stray attempts crossed the budget would read completed."""
    import litellm_proxy_extras

    sql = (
        Path(litellm_proxy_extras.__file__).parent
        / "migrations"
        / "20260818224500_add_shadow_eval_stopped_by"
        / "migration.sql"
    ).read_text()
    assert 'ADD COLUMN     "stopped_by" TEXT' in sql
    assert "SET stopped_by = 'unknown'" in sql
    assert "WHERE stopped_at IS NOT NULL AND ends_at > (NOW() AT TIME ZONE 'utc')" in sql


def test_a_start_request_still_sending_max_turns_is_rejected_not_silently_defaulted():
    """Pydantic ignores unknown fields, so without the explicit rejection a caller still
    sending the retired turn budget would silently run on the default dollar budget."""
    with pytest.raises(ValidationError, match="max_budget"):
        _start_request(max_turns=200)


def test_max_budget_migration_is_additive_and_leaves_legacy_rows_null():
    """max_budget stays NULL on pre-migration rows so they keep the turn budget they were
    configured with, and shadow_cost defaults to 0 so old rows price as judge-only."""
    import litellm_proxy_extras

    sql = (
        Path(litellm_proxy_extras.__file__).parent
        / "migrations"
        / "20260819000000_shadow_eval_max_budget"
        / "migration.sql"
    ).read_text()
    assert 'ALTER TABLE "LiteLLM_ShadowEvalJob" ADD COLUMN     "max_budget" DOUBLE PRECISION' in sql
    assert (
        'ALTER TABLE "LiteLLM_ShadowEvalAttempt" ADD COLUMN     "shadow_cost" DOUBLE PRECISION NOT NULL DEFAULT 0'
        in sql
    )
    assert "UPDATE" not in sql
    assert "DROP" not in sql


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_verdicts_keep_same_id_targets_of_different_kinds_distinct(monkeypatch):
    """A team and a user can legitimately share an id; their slices must not merge."""
    from litellm.proxy import proxy_server

    leg_rows = [
        {
            "grp": "leg-1",
            "turn_count": 6,
            "real_wins": 2,
            "shadow_wins": 4,
            "ties": 0,
            "avg_confidence": 0.8,
            "real_spend": 0.02,
            "shadow_spend": 0.01,
            "cache_hit_turns": 0,
        },
        {
            "grp": "leg-2",
            "turn_count": 4,
            "real_wins": 3,
            "shadow_wins": 0,
            "ties": 1,
            "avg_confidence": 0.6,
            "real_spend": 0.05,
            "shadow_spend": 0.04,
            "cache_hit_turns": 1,
        },
    ]
    prisma = _shadow_prisma(
        legs=[
            _leg_record(target_type="team", target_id="dev-alice"),
            _leg_record(id="leg-2", target_type="user", target_id="dev-alice"),
        ],
        agg_rows=leg_rows[:1],
        by_leg_rows=leg_rows,
        known_teams={"dev-alice": "alias"},
        known_users={"dev-alice": "alice@example.com"},
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response = await get_shadow_eval_job("job-1", VIEWER)

    verdicts_by_target = {(t.target_type, t.target_id): t.verdicts for t in response.targets}
    assert verdicts_by_target[("team", "dev-alice")].turn_count == 6
    assert verdicts_by_target[("team", "dev-alice")].shadow_win_rate_pct == 66.7
    assert verdicts_by_target[("user", "dev-alice")].turn_count == 4
    assert verdicts_by_target[("user", "dev-alice")].shadow_win_rate_pct == 0.0


async def test_stop_rejects_a_job_that_already_spent_its_budget(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(legs=[_leg_record(max_turns=3)])
    prisma.attempt_rows = [{"job_id": "leg-1", "attempt_count": 3, "spend": 0.0}]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(HTTPException) as exhausted:
        await stop_shadow_eval_job("job-1", ADMIN)
    assert exhausted.value.status_code == 400
    assert "completed" in exhausted.value.detail
    prisma.db.litellm_shadowevaljob.update_many.assert_not_called()


@pytest.mark.asyncio
async def test_list_reads_completed_once_every_key_spends_its_dollar_budget(monkeypatch: pytest.MonkeyPatch):
    """A spend-budgeted job completes on dollars, not turns: every key's recorded shadow
    plus judge spend reaching max_budget reads completed long before the turn valve, while
    one key with budget left keeps the whole job running."""
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(
        legs=[
            _leg_record(max_turns=SHADOW_EVAL_TURN_VALVE, max_budget=1.0),
            _leg_record(id="leg-2", target_id="key-hash-2", max_turns=SHADOW_EVAL_TURN_VALVE, max_budget=1.0),
            _leg_record(
                id="leg-3", group_id="job-2", target_id="key-hash", max_turns=SHADOW_EVAL_TURN_VALVE, max_budget=1.0
            ),
        ]
    )
    prisma.attempt_rows = [
        {"job_id": "leg-1", "attempt_count": 40, "spend": 1.0},
        {"job_id": "leg-2", "attempt_count": 55, "spend": 1.25},
        {"job_id": "leg-3", "attempt_count": 40, "spend": 0.99},
    ]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    jobs = await list_shadow_eval_jobs(VIEWER, target_type=None, target_id=None, limit=50)

    by_id = {job.job_id: job for job in jobs}
    assert by_id["job-1"].status == "completed"
    assert by_id["job-2"].status == "running"
    assert {t.target_id: t.spend for t in by_id["job-1"].targets} == {"key-hash": 1.0, "key-hash-2": 1.25}
    assert all(target.max_budget == 1.0 for target in by_id["job-1"].targets)


@pytest.mark.asyncio
async def test_stop_rejects_a_job_whose_dollar_budget_is_spent(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(legs=[_leg_record(max_turns=SHADOW_EVAL_TURN_VALVE, max_budget=0.5)])
    prisma.attempt_rows = [{"job_id": "leg-1", "attempt_count": 7, "spend": 0.5}]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(HTTPException) as exhausted:
        await stop_shadow_eval_job("job-1", ADMIN)
    assert exhausted.value.status_code == 400
    assert "completed" in exhausted.value.detail
    prisma.db.litellm_shadowevaljob.update_many.assert_not_called()


@pytest.mark.asyncio
async def test_legacy_jobs_without_a_dollar_budget_stay_turn_gated(monkeypatch: pytest.MonkeyPatch):
    """A job from before spend budgets existed carries max_budget NULL: recorded spend
    can never complete it, only its own max_turns can, so migration changes nothing about
    what it was configured to do."""
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(legs=[_leg_record(max_turns=200, max_budget=None)])
    prisma.attempt_rows = [{"job_id": "leg-1", "attempt_count": 40, "spend": 250.0}]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    jobs = await list_shadow_eval_jobs(VIEWER, target_type=None, target_id=None, limit=50)

    assert jobs[0].status == "running"
    assert jobs[0].targets[0].max_budget is None
    assert jobs[0].targets[0].spend == 250.0


@pytest.mark.asyncio
async def test_shadow_eval_responses_name_every_shadowed_key(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(
        legs=[_leg_record(), _leg_record(id="leg-2", target_id="deleted-key-hash")],
        known_keys=("key-hash", "key-hash-2"),
    )
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    jobs = await list_shadow_eval_jobs(VIEWER, target_type=None, target_id=None, limit=50)
    assert [(target.target_alias, target.key_name) for target in jobs[0].targets] == [
        (None, None),
        ("prod-alpha", "sk-...lpha"),
    ]
    batched_where = prisma.db.litellm_verificationtoken.find_many.call_args.kwargs["where"]
    assert batched_where == {"token": {"in": ["deleted-key-hash", "key-hash"]}}

    detail = await get_shadow_eval_job("job-1", VIEWER)
    assert [target.target_alias for target in detail.targets] == [None, "prod-alpha"]


@pytest.mark.asyncio
async def test_stop_shadow_eval_stops_every_unstopped_leg_and_rejects_non_running(
    monkeypatch: pytest.MonkeyPatch,
):
    """One stop ends sampling for the whole job, while a leg that already stopped on its
    own budget keeps the stopped_at it earned."""
    import litellm.proxy.proxy_server as proxy_server

    earned = datetime.now(timezone.utc) - timedelta(hours=1)
    prisma = _shadow_prisma(legs=[_leg_record(), _leg_record(id="leg-2", target_id="key-hash-2", stopped_at=earned)])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    stopped = await stop_shadow_eval_job("job-1", ADMIN)

    assert stopped.status == "stopped"
    assert stopped.stopped_by == "admin"
    stop_sql, stop_group, stop_operator, stop_stamp = prisma.db.execute_raw.call_args.args
    assert "SET stopped_by = $2, stopped_at = COALESCE(stopped_at, $3::timestamp)" in stop_sql
    assert "WHERE group_id = $1 AND stopped_by IS NULL" in stop_sql
    assert "ends_at > (NOW() AT TIME ZONE 'utc')" in stop_sql
    assert ") < k.max_turns" in stop_sql
    assert "k.max_budget IS NULL" in stop_sql
    assert ") < k.max_budget" in stop_sql
    assert "SUM(a.judge_cost + a.shadow_cost + a.shadow_classifier_cost)" in stop_sql
    assert (stop_group, stop_operator) == ("job-1", "admin")
    assert datetime.fromisoformat(stop_stamp).tzinfo is None
    assert prisma.db.execute_raw.await_count == 1
    prisma.db.litellm_shadowevaljob.update_many.assert_not_called()
    by_target = {target.target_id: target.stopped_at for target in stopped.targets}
    assert by_target["key-hash-2"] == earned
    assert by_target["key-hash"] is not None and by_target["key-hash"] != earned

    done_leg = _leg_record(ends_at=datetime.now(timezone.utc) - timedelta(days=1))
    prisma_done = _shadow_prisma(legs=[done_leg])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma_done)
    with pytest.raises(HTTPException) as exc:
        await stop_shadow_eval_job("job-1", ADMIN)
    assert exc.value.status_code == 400
    assert "already completed" in exc.value.detail
    assert done_leg.stopped_by is None

    with pytest.raises(HTTPException) as forbidden:
        await stop_shadow_eval_job("job-1", VIEWER)
    assert forbidden.value.status_code == 403


@pytest.mark.asyncio
async def test_validate_config_returns_the_write_gates_verdict_without_saving():
    """The dry-run endpoint must agree with the write gate exactly, so a form showing its
    verdict inline can never pass a config the save would then reject."""
    from litellm.proxy.management_endpoints.auto_router_endpoints import (
        validate_complexity_router_config,
    )
    from litellm.types.management_endpoints.auto_router_endpoints import (
        ComplexityRouterConfigValidationRequest,
    )

    valid = await validate_complexity_router_config(
        ComplexityRouterConfigValidationRequest(
            complexity_router_config={
                "tiers": {"CASUAL": "m1", "AUDIT": "m2"},
                "tier_definitions": [
                    {"name": "CASUAL", "description": "casual chat"},
                    {"name": "AUDIT", "description": "security audits"},
                ],
                "fallback_tier": "AUDIT",
                "classifier_type": "llm",
                "classifier_llm_config": {"model": "clf"},
            }
        ),
        ADMIN,
    )
    assert valid.valid is True
    assert valid.error is None

    rejected = await validate_complexity_router_config(
        ComplexityRouterConfigValidationRequest(
            complexity_router_config={
                "tiers": {"CASUAL": "m1", "AUDIT": "m2"},
                "tier_definitions": [
                    {"name": "CASUAL", "description": "casual chat"},
                    {"name": "AUDIT", "description": "security\naudits"},
                ],
                "fallback_tier": "AUDIT",
                "classifier_type": "llm",
                "classifier_llm_config": {"model": "clf"},
            }
        ),
        ADMIN,
    )
    assert rejected.valid is False
    assert rejected.error is not None and "newline" in rejected.error


@pytest.mark.asyncio
async def test_routing_test_never_confirms_models_the_caller_cannot_use(monkeypatch: pytest.MonkeyPatch):
    """routed_model_configured must not be an existence oracle for the whole proxy: a team
    admin probing a guessed global model name reads False unless the named team could
    actually use that model, and True once the team grants it."""
    from litellm.proxy import proxy_server

    def _team_prisma(team_id: str, models: list[str]) -> MagicMock:
        row_data = {
            "team_id": team_id,
            "members_with_roles": [{"role": "admin", "user_id": "team-admin"}],
            "models": models,
        }
        team_row = MagicMock()
        team_row.model_dump.return_value = row_data
        team_row.dict.return_value = row_data
        prisma = MagicMock()
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
        install_rust_auth_stores(monkeypatch, RustAuthStores(team=FakeTeamStore(rows={team_id: row_data})))
        return prisma

    def _request(team_id: str) -> AutoRouterRoutingTestRequest:
        return AutoRouterRoutingTestRequest.model_validate(
            {
                "prompt": "what is 2+2",
                "complexity_router_config": {"tiers": TIERS, "classifier_type": "heuristic"},
                "team_id": team_id,
            }
        )

    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "llm_router", _router())

    team_admin: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER, api_key="sk-team", user_id="team-admin"
    )

    monkeypatch.setattr(proxy_server, "prisma_client", _team_prisma("team-probe", models=["mid-model"]))
    probing = await preview_auto_router_routing(
        http_request=ROUTING_HTTP_REQUEST, data=_request("team-probe"), user_api_key_dict=team_admin
    )
    assert probing.routed_model == "cheap-model"
    assert probing.routed_model_configured is False

    monkeypatch.setattr(proxy_server, "prisma_client", _team_prisma("team-grant", models=["cheap-model"]))
    granted = await preview_auto_router_routing(
        http_request=ROUTING_HTTP_REQUEST, data=_request("team-grant"), user_api_key_dict=team_admin
    )
    assert granted.routed_model == "cheap-model"
    assert granted.routed_model_configured is True


@pytest.mark.asyncio
async def test_validate_config_gates_like_the_write_it_rehearses(monkeypatch: pytest.MonkeyPatch):
    """A caller who could not save the router must not get the dry run either: matching
    /model/new, a team admin passes only when naming their own team, and a caller who is
    neither proxy admin nor team admin is rejected before validation runs."""
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.auto_router_endpoints import (
        validate_complexity_router_config,
    )
    from litellm.types.management_endpoints.auto_router_endpoints import (
        ComplexityRouterConfigValidationRequest,
    )

    config: Final = {"tiers": {"SIMPLE": "m1"}, "classifier_type": "heuristic"}

    with pytest.raises(HTTPException) as forbidden:
        await validate_complexity_router_config(
            ComplexityRouterConfigValidationRequest(complexity_router_config=config), VIEWER
        )
    assert forbidden.value.status_code == 403

    team_row: Final = MagicMock()
    team_row.model_dump.return_value = {
        "team_id": "team-1",
        "members_with_roles": [{"role": "admin", "user_id": "team-admin"}],
    }
    prisma: Final = MagicMock()
    prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
    install_rust_auth_stores(
        monkeypatch, RustAuthStores(team=FakeTeamStore(rows={"team-1": team_row.model_dump.return_value}))
    )
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "premium_user", True)

    team_admin: Final = UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER, api_key="sk-team", user_id="team-admin"
    )
    verdict = await validate_complexity_router_config(
        ComplexityRouterConfigValidationRequest(complexity_router_config=config, team_id="team-1"),
        team_admin,
    )
    assert verdict.valid is True

    with pytest.raises(HTTPException) as not_their_team:
        await validate_complexity_router_config(
            ComplexityRouterConfigValidationRequest(complexity_router_config=config, team_id="team-1"),
            UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, api_key="sk-other", user_id="someone-else"),
        )
    assert not_their_team.value.status_code == 403


def _configure_team_admin_preview(monkeypatch: pytest.MonkeyPatch) -> UserAPIKeyAuth:
    from litellm.proxy._types import LiteLLM_TeamTable

    team: Final = LiteLLM_TeamTable(
        team_id="admin-preview-team",
        models=["saved-jev", "typesafe/jev-latest", *[TIERS[name][0] for name in TIERS]],
        members_with_roles=[{"role": "admin", "user_id": "preview-admin"}],
    )
    database: Final = MagicMock()
    database.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    install_rust_auth_stores(monkeypatch, RustAuthStores(team=FakeTeamStore(rows={team.team_id: team})))
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    return UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="preview-admin", api_key="sk-preview")


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("field", ["api_key", "api_base"])
async def test_team_admin_cannot_preview_or_validate_environment_references(
    monkeypatch: pytest.MonkeyPatch, legacy: bool, field: str
) -> None:
    from litellm.types.management_endpoints.auto_router_endpoints import ComplexityRouterConfigValidationRequest

    actor: Final = _configure_team_admin_preview(monkeypatch)
    monkeypatch.setattr(proxy_server, "llm_router", _router())
    config: Final = {
        "tiers": TIERS,
        "classifier_type": "jev" if legacy else "oss_classifier",
        "jev_classifier_config" if legacy else "opensource_classifier_config": {
            "api_key": "caller-key",
            "api_base": "https://denied-jev.test",
            field: "os.environ/PRIVATE_JEV_VALUE",
        },
    }
    validation: Final = ComplexityRouterConfigValidationRequest(
        team_id="admin-preview-team", complexity_router_config=config
    )
    with pytest.raises(HTTPException) as denied_validation:
        await auto_router_endpoints.validate_complexity_router_config(validation, actor)
    assert denied_validation.value.status_code == 403
    with respx.mock(assert_all_called=False) as http, pytest.raises(HTTPException) as denied_preview:
        await preview_auto_router_routing(
            _request_from({"prompt": "what is 2+2", "team_id": "admin-preview-team"}, **config),
            actor,
            ROUTING_HTTP_REQUEST,
        )
    assert denied_preview.value.status_code == 403
    assert len(http.calls) == 0


def _configure_member_preview(monkeypatch: pytest.MonkeyPatch, *, allowed: bool = True) -> UserAPIKeyAuth:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UI_TEAM_ID, LiteLLM_TeamTable

    team: Final = LiteLLM_TeamTable(
        team_id="member-preview-team",
        models=list(TIERS[name][0] for name in TIERS),
        members_with_roles=[{"role": "user", "user_id": "preview-member"}],
        team_member_permissions=["/auto_router/manage"] if allowed else [],
    )
    prisma: Final = MagicMock()
    prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team)
    prisma.db.litellm_teammembership.find_unique = AsyncMock(return_value=None)
    install_rust_auth_stores(monkeypatch, RustAuthStores(team=FakeTeamStore(rows={team.team_id: team})))
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "premium_user", True)
    return UserAPIKeyAuth(
        user_role=LitellmUserRoles.INTERNAL_USER,
        user_id="preview-member",
        team_id=UI_TEAM_ID,
        api_key="sk-preview-member",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("access", ["allowed", "opt-out", "limited-key"])
async def test_member_preview_and_validation_follow_team_opt_in(monkeypatch: pytest.MonkeyPatch, access: str) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.management_endpoints.auto_router_endpoints import validate_complexity_router_config
    from litellm.types.management_endpoints.auto_router_endpoints import ComplexityRouterConfigValidationRequest

    actor: Final = _configure_member_preview(monkeypatch, allowed=access != "opt-out").model_copy(
        update={
            "models": ["member-router"] if access == "limited-key" else [],
            "config": {"timeout": 60},
        }
    )
    monkeypatch.setattr(proxy_server, "llm_router", _router())
    preview: Final = _request_from({"prompt": "what is 2+2", "team_id": "member-preview-team"})
    validation: Final = ComplexityRouterConfigValidationRequest(
        team_id="member-preview-team", complexity_router_config={"tiers": TIERS, "classifier_type": "heuristic"}
    )
    if access != "allowed":
        with pytest.raises((HTTPException, ProxyException)) as denied_preview:
            await preview_auto_router_routing(preview, actor, ROUTING_HTTP_REQUEST)
        with pytest.raises((HTTPException, ProxyException)) as denied_validation:
            await validate_complexity_router_config(validation, actor)
        assert str(getattr(denied_preview.value, "status_code", None) or denied_preview.value.code) == "403"
        assert str(getattr(denied_validation.value, "status_code", None) or denied_validation.value.code) == "403"
        return
    assert (await validate_complexity_router_config(validation, actor)).valid is True
    result: Final = await preview_auto_router_routing(preview, actor, ROUTING_HTTP_REQUEST)
    assert result.routed_model == "cheap-model"
    assert result.routed_model_configured is True


@pytest.mark.asyncio
@pytest.mark.parametrize("over_budget", [False, True])
async def test_member_billable_preview_checks_and_charges_destination_team(
    monkeypatch: pytest.MonkeyPatch, over_budget: bool
) -> None:
    import importlib

    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    auth_module: Final = importlib.import_module("litellm.proxy.auth.user_api_key_auth")
    actor: Final = _configure_member_preview(monkeypatch).model_copy(update={"metadata": {"tags": ["key-tag"]}})
    router, recorded_calls = _recording_router("SIMPLE")
    monkeypatch.setattr(proxy_server, "llm_router", router)

    async def check_and_tag(
        user_api_key_auth_obj: UserAPIKeyAuth, request: Request, request_data: dict[str, object], route: str
    ) -> None:
        assert route == "/auto_router/test_routing"
        LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
            request=request, request_data=request_data, user_api_key_dict=user_api_key_auth_obj
        )
        LiteLLMProxyRequestSetup.apply_key_tags_pre_auth(
            request_data=request_data, user_api_key_dict=user_api_key_auth_obj
        )
        if over_budget:
            raise litellm.BudgetExceededError(current_cost=2, max_budget=1)

    checks: Final = AsyncMock(side_effect=check_and_tag)
    monkeypatch.setattr(auth_module, "run_centralized_common_checks", checks)
    http_request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/auto_router/test_routing",
            "headers": [(b"x-litellm-tags", b"header-tag")],
        }
    )
    data: Final = _request_from(
        {"prompt": "hi", "team_id": "member-preview-team"},
        classifier_type="llm",
        classifier_llm_config={"model": "cheap-model"},
    )
    if over_budget:
        with pytest.raises(litellm.BudgetExceededError):
            await preview_auto_router_routing(data, actor, http_request)
        assert recorded_calls == []
    else:
        await preview_auto_router_routing(data, actor, http_request)
        assert len(recorded_calls) == 1
        assert recorded_calls[0]["metadata"]["user_api_key_team_id"] == "member-preview-team"
        assert recorded_calls[0]["metadata"]["user_api_key_user_id"] == "preview-member"
        assert set(recorded_calls[0]["metadata"]["tags"]) == {"key-tag", "header-tag"}
    checks.assert_awaited_once()
    assert checks.await_args.kwargs["user_api_key_auth_obj"].team_id == "member-preview-team"
    assert checks.await_args.kwargs["route"] == "/auto_router/test_routing"


def test_every_shadow_eval_sql_constant_speaks_naive_utc():
    """The tables store naive UTC wall time (prisma's convention), so SQL-side time must be
    NOW() AT TIME ZONE 'utc' and python-side params must cast ::timestamp; a bare NOW() or a
    timestamptz cast writes session-local wall time into the naive column and skews every
    comparison against prisma-written stamps."""
    import litellm.proxy.management_endpoints.auto_router_endpoints as module

    sql_constants = {name: value for name, value in vars(module).items() if name.endswith("_SQL")}
    assert sql_constants
    for name, sql in sql_constants.items():
        assert "::timestamptz" not in sql, name
        for occurrence in sql.split("NOW()")[1:]:
            assert occurrence.startswith(" AT TIME ZONE 'utc'"), name


@pytest.mark.asyncio
async def test_a_stop_racing_the_last_budgeted_attempt_reports_completed_not_stopped(
    monkeypatch: pytest.MonkeyPatch,
):
    """The statement claims the job only while a leg still samples, so a stop landing in
    the same instant the budget spends records nothing and the job keeps reading
    completed; stamping it would misreport a self-ended job as operator-stopped forever."""
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(legs=[_leg_record(max_turns=2)])
    prisma.attempt_rows = [{"job_id": "leg-1", "attempt_count": 2, "spend": 0.0}]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    with pytest.raises(HTTPException) as exc:
        await stop_shadow_eval_job("job-1", ADMIN)
    assert exc.value.status_code == 400
    assert "already completed" in exc.value.detail
    assert prisma.db.litellm_shadowevaljob.find_many.await_args.kwargs["where"] == {"group_id": "job-1"}


@pytest.mark.asyncio
async def test_two_racing_stops_produce_exactly_one_winner(monkeypatch: pytest.MonkeyPatch):
    """The statement's stopped_by IS NULL predicate lets only one racer claim rows; the
    loser reads the stamped state and gets the same answer a late caller gets."""
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(legs=[_leg_record()])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    first = await stop_shadow_eval_job("job-1", ADMIN)
    assert first.status == "stopped"

    with pytest.raises(HTTPException) as exc:
        await stop_shadow_eval_job("job-1", ADMIN)
    assert exc.value.status_code == 400
    assert "already stopped" in exc.value.detail


@pytest.mark.asyncio
async def test_start_shadow_eval_scopes_missing_sdk_judge_credentials_to_the_sdk_team(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(key_teams={"key-hash": "team-a", "key-hash-2": "team-b"})
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())
    monkeypatch.setattr(litellm, "anthropic_key", None)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    with pytest.raises(HTTPException, match="ANTHROPIC_API_KEY") as exc:
        await start_shadow_eval(_start_request(api_key_ids=("key-hash", "key-hash-2")), ADMIN)

    assert exc.value.status_code == 400
    assert "team-b" in exc.value.detail
    assert "team-a" not in exc.value.detail
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


@pytest.mark.asyncio
async def test_start_shadow_eval_finds_a_collision_only_the_keys_team_can_see(monkeypatch: pytest.MonkeyPatch):
    """The shadow and judge calls carry the shadowed key's team, so the router selects
    deployments with it and an unscoped check answers for a caller that does not exist.

    `house-judge` is team-a's public name for a deployment serving anthropic/claude-sonnet-5,
    which is also what the router's MEDIUM tier `house-sonnet` serves. Resolved without the
    team it matches no deployment at all, so the judge reads as the literal string, nothing
    collides, and the job runs a week producing win rates its own judge authored.
    """
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(key_teams={"key-hash": "team-a"})
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(_start_request(router_name="sonnet-router", judge_model="house-judge"), ADMIN)

    assert exc.value.status_code == 400
    assert "house-sonnet" in str(exc.value.detail)
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


@pytest.mark.asyncio
async def test_start_shadow_eval_refuses_when_only_one_of_several_teams_collides(monkeypatch: pytest.MonkeyPatch):
    """Every key's verdicts land in the same win rates, so one team's biased judge is enough
    to spoil the job. team-b cannot reach `house-judge` at all; team-a can, and collides."""
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma(key_teams={"key-hash": "team-b", "key-hash-2": "team-a"})
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(
            _start_request(
                api_key_ids=("key-hash", "key-hash-2"), router_name="sonnet-router", judge_model="house-judge"
            ),
            ADMIN,
        )

    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_start_shadow_eval_sees_a_collision_hidden_behind_the_second_teams_tier(
    monkeypatch: pytest.MonkeyPatch,
):
    """The arm side is team-scoped too, and the same job is valid or not depending on which
    keys it samples for.

    `b-team-router`'s MEDIUM tier is team-b's own deployment, serving the model the judge
    `house-sonnet` also serves. A team-a key can never be routed to it, so that job is fine;
    add a team-b key and the judge starts grading its own answers. The pair is one test
    because either half alone would pass against a check that ignored teams in the direction
    it does not exercise.
    """
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

    monkeypatch.setattr(proxy_server, "prisma_client", _shadow_prisma(key_teams={"key-hash": "team-a"}))
    accepted = await start_shadow_eval(_start_request(router_name="b-team-router", judge_model="house-sonnet"), ADMIN)
    assert accepted.job_id

    monkeypatch.setattr(
        proxy_server, "prisma_client", _shadow_prisma(key_teams={"key-hash": "team-a", "key-hash-2": "team-b"})
    )
    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(
            _start_request(
                api_key_ids=("key-hash", "key-hash-2"), router_name="b-team-router", judge_model="house-sonnet"
            ),
            ADMIN,
        )

    assert exc.value.status_code == 400
    assert "b-tier" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_start_shadow_eval_matches_a_bare_public_judge_name_to_a_prefixed_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`gpt-4o` and a tier deployment serving `openai/gpt-4o` are one model.

    The judge is not configured on the proxy, so it is served by the SDK under the name
    litellm resolves it to; the tier is served by its deployment under the name the admin
    configured. Comparing those two spellings finds nothing, and the job runs a week with
    the judge grading its own answers, which is the whole defect this endpoint guards.
    """
    import litellm
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())
    monkeypatch.setattr(litellm, "api_key", "sk-test")

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(_start_request(router_name="prefixed-router", judge_model="gpt-4o"), ADMIN)

    assert exc.value.status_code == 400
    assert "prefixed-tier" in str(exc.value.detail)
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


@pytest.mark.asyncio
async def test_start_shadow_eval_matches_a_prefixed_judge_name_to_a_bare_tier_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mirror of the case above, and the reason BOTH sides are normalised.

    An admin may configure a deployment as plain `gpt-4o` and litellm infers the provider.
    Normalising only the judge would leave that tier spelled differently from the judge that
    is the same model, so the collision would be missed for exactly the configs that spell
    the two ends differently, which is every config this guard exists for.
    """
    import litellm
    import litellm.proxy.proxy_server as proxy_server

    prisma = _shadow_prisma()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())
    monkeypatch.setattr(litellm, "api_key", "sk-test")

    with pytest.raises(HTTPException) as exc:
        await start_shadow_eval(_start_request(router_name="bare-router", judge_model="openai/gpt-4o"), ADMIN)

    assert exc.value.status_code == 400
    assert "bare-tier" in str(exc.value.detail)
    prisma.db.litellm_shadowevaljob.create_many.assert_not_called()


@pytest.mark.asyncio
async def test_get_shadow_eval_job_sums_funnel_rows_across_legs(monkeypatch: pytest.MonkeyPatch):
    """Legs with funnel rows sum into job-level coverage counts; a job with no funnel
    rows at all reports None rather than a fabricated zero."""
    import litellm.proxy.proxy_server as proxy_server

    tier_rows = [
        {
            "grp": "SIMPLE",
            "turn_count": 4,
            "real_wins": 1,
            "shadow_wins": 2,
            "ties": 1,
            "avg_confidence": 0.8,
            "real_spend": 0.05,
            "shadow_spend": 0.02,
            "cache_hit_turns": 0,
        },
    ]
    prisma = _shadow_prisma(
        legs=[_leg_record(), _leg_record(id="leg-2", target_id="key-hash-2")],
        agg_rows=tier_rows,
    )
    prisma.funnel_rows = [
        {"legs_with_rows": 2, "not_sampled": 30, "same_model": 0, "unjudgeable": 5, "shed": 2, "withheld": 3}
    ]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response = await get_shadow_eval_job("job-1", VIEWER)

    assert response.results.not_sampled_count == 30
    assert response.results.unjudgeable_count == 5
    assert response.results.shed_count == 2
    assert response.results.withheld_count == 3
    funnel_args = [call.args for call in prisma.db.query_raw.await_args_list if "ShadowEvalFunnel" in call.args[0]]
    assert funnel_args == [(funnel_args[0][0], ["leg-1", "leg-2"])]


@pytest.mark.asyncio
async def test_partially_seeded_funnel_reads_as_unknown_coverage(monkeypatch: pytest.MonkeyPatch):
    """One leg's seed failing must not present the other leg's counts as job coverage."""
    import litellm.proxy.proxy_server as proxy_server

    tier_rows = [
        {
            "grp": "SIMPLE",
            "turn_count": 4,
            "real_wins": 1,
            "shadow_wins": 2,
            "ties": 1,
            "avg_confidence": 0.8,
            "real_spend": 0.05,
            "shadow_spend": 0.02,
            "cache_hit_turns": 0,
        },
    ]
    prisma = _shadow_prisma(
        legs=[_leg_record(), _leg_record(id="leg-2", target_id="key-hash-2")],
        agg_rows=tier_rows,
    )
    prisma.funnel_rows = [
        {"legs_with_rows": 1, "not_sampled": 30, "same_model": 4, "unjudgeable": 5, "shed": 2, "withheld": 0}
    ]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response = await get_shadow_eval_job("job-1", VIEWER)

    assert response.results.not_sampled_count is None
    assert response.results.unjudgeable_count is None
    assert response.results.shed_count is None
    assert response.same_model_skipped_count is None


_SKIP_TIER_ROWS: Final = (
    {
        "grp": "SIMPLE",
        "turn_count": 4,
        "real_wins": 1,
        "shadow_wins": 2,
        "ties": 1,
        "avg_confidence": 0.8,
        "real_spend": 0.05,
        "shadow_spend": 0.02,
        "cache_hit_turns": 0,
    },
)


def _funnel_row(same_model: int) -> Mapping[str, int]:
    return {"legs_with_rows": 1, "not_sampled": 3, "same_model": same_model, "unjudgeable": 0, "shed": 0, "withheld": 0}


def _skipping_leg() -> MagicMock:
    return _leg_record(direction="reverse", baseline_model="openai/gpt-4o", skip_same_model=True)


def test_start_request_pins_skip_same_model_to_reverse():
    with pytest.raises(ValidationError, match="skip_same_model"):
        _start_request(skip_same_model=True)
    assert _start_request().skip_same_model is False
    assert _start_request(direction="reverse", baseline_model="cheap").skip_same_model is False


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", [{"skip_same_model": True}, {}], ids=["opted-in", "default"])
async def test_start_shadow_eval_persists_and_echoes_skip_same_model(monkeypatch: pytest.MonkeyPatch, requested):
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma: Final = _shadow_prisma(legs=[])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())
    expected: Final = requested.get("skip_same_model", False)

    response: Final = await start_shadow_eval(
        _start_request(
            api_key_ids=("key-hash", "key-hash-2"), direction="reverse", baseline_model="openai/gpt-4o", **requested
        ),
        ADMIN,
    )

    rows: Final = prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"]
    assert [row["skip_same_model"] for row in rows] == [expected, expected]
    assert response.skip_same_model is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("leg", "expected"),
    [(_skipping_leg, True), (partial(_leg_record, direction="reverse", baseline_model="openai/gpt-4o"), False)],
    ids=["opted-in-row", "row-from-before-the-column"],
)
async def test_get_shadow_eval_job_echoes_skip_same_model(monkeypatch: pytest.MonkeyPatch, leg, expected):
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", _shadow_prisma(legs=[leg()]))

    response: Final = await get_shadow_eval_job("job-1", VIEWER)

    assert response.skip_same_model is expected


@pytest.mark.asyncio
async def test_a_job_whose_every_sample_was_skipped_still_reports_the_skips(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    prisma: Final = _shadow_prisma(legs=[_skipping_leg()])
    prisma.funnel_rows = [_funnel_row(same_model=7)]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_shadow_eval_job("job-1", VIEWER)

    assert response.results is None
    assert response.same_model_skipped_count == 7
    funnel_reads: Final = [call for call in prisma.db.query_raw.await_args_list if "ShadowEvalFunnel" in call.args[0]]
    assert len(funnel_reads) == 1


@pytest.mark.asyncio
async def test_same_model_skips_stay_out_of_the_verdict_rates(monkeypatch: pytest.MonkeyPatch):
    import litellm.proxy.proxy_server as proxy_server

    prisma: Final = _shadow_prisma(legs=[_skipping_leg()], agg_rows=list(_SKIP_TIER_ROWS))
    prisma.funnel_rows = [_funnel_row(same_model=4)]
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    response: Final = await get_shadow_eval_job("job-1", VIEWER)

    assert response.same_model_skipped_count == 4
    assert response.results.overall_shadow_win_rate_pct == 50.0
    assert response.results.overall_tie_rate_pct == 25.0
    assert response.results.not_sampled_count == 3
    funnel_reads: Final = [call for call in prisma.db.query_raw.await_args_list if "ShadowEvalFunnel" in call.args[0]]
    assert len(funnel_reads) == 1


@pytest.mark.asyncio
async def test_start_shadow_eval_seeds_a_zero_funnel_row_per_leg(monkeypatch: pytest.MonkeyPatch):
    """A fully covered job never records a skip, so only a row seeded at creation
    separates 'nothing was skipped' from a job predating the funnel."""
    import litellm.proxy.proxy_server as proxy_server

    _configure_anthropic_sdk_judge(monkeypatch)
    prisma = _shadow_prisma(legs=[])
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())
    _configure_anthropic_sdk_judge(monkeypatch)

    await start_shadow_eval(_start_request(api_key_ids=("key-hash", "key-hash-2")), ADMIN)

    created = prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"]
    leg_ids = sorted(row["id"] for row in created)
    assert len(leg_ids) == 2 and all(leg_ids)
    seeded = prisma.db.litellm_shadowevalfunnel.create_many.call_args.kwargs
    assert sorted(row["job_id"] for row in seeded["data"]) == leg_ids
    assert seeded["skip_duplicates"] is True
    group_reads = [
        call
        for call in prisma.db.litellm_shadowevaljob.find_many.call_args_list
        if "group_id" in call.kwargs.get("where", {})
    ]
    assert group_reads == []


@pytest.mark.asyncio
async def test_availability_counts_db_and_yaml_without_disclosing_router_names(monkeypatch):
    from litellm.models.model import LiteLLM_ProxyModelTable
    from litellm.proxy.management_helpers.auto_router_availability import build_auto_router_catalog
    from litellm.types.management_endpoints.auto_router_endpoints import AutoRouterAvailabilityRequest

    row = LiteLLM_ProxyModelTable(
        model_id="db-router",
        model_name="private-team-router",
        created_by="someone-else",
        litellm_params={
            "model": "auto_router/complexity_router",
            "complexity_router_config": {"classifier_type": "heuristic_v2"},
        },
    )
    yaml_row = {
        "model_name": "private-yaml-router",
        "litellm_params": {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {"classifier_type": "capability"},
        },
    }
    find_many = AsyncMock(side_effect=AssertionError("Availability must not query the model table"))
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=SimpleNamespace(litellm_proxymodeltable=SimpleNamespace(find_many=find_many))),
    )
    monkeypatch.setattr(proxy_server.proxy_config, "auto_router_db_catalog", build_auto_router_catalog((row,)))
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        SimpleNamespace(
            registry=lambda: SimpleNamespace(deployments=lambda *, source: (yaml_row,) if source == "config" else None)
        ),
    )
    monkeypatch.setattr(proxy_server, "_license_check", SimpleNamespace(auto_router_capability_limit=lambda: 1))
    monkeypatch.setattr(proxy_server, "heuristic_v1_tuning_baselines", {})
    result = await auto_router_endpoints.get_auto_router_availability(AutoRouterAvailabilityRequest(), ADMIN)
    assert {slot.key: slot.remaining for slot in result.allowances} == {
        "heuristic_v2": 0,
        "capability": 0,
        "llm_v2": 1,
        "tier_or_classifier_prompt": 1,
        "heuristic_tuning": 1,
    }
    assert "private" not in result.model_dump_json()
    edit = await auto_router_endpoints.get_auto_router_availability(
        AutoRouterAvailabilityRequest(
            saved_model_id="db-router", complexity_router_config={"classifier_type": "heuristic_v2"}
        ),
        ADMIN,
    )
    assert edit.allowances[0].used_by_this_router
    assert edit.allowances[0].remaining == 1
    assert edit.error is None
    find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_availability_denies_another_teams_edit_exemption(monkeypatch):
    from litellm.models.model import LiteLLM_ProxyModelTable
    from litellm.proxy.management_helpers.auto_router_availability import build_auto_router_catalog
    from litellm.types.management_endpoints.auto_router_endpoints import AutoRouterAvailabilityRequest

    row = LiteLLM_ProxyModelTable(
        model_id="other-router",
        model_name="other",
        created_by="other",
        model_info={"team_id": "other-team"},
        litellm_params={"model": "auto_router/complexity_router"},
    )
    find_many = AsyncMock(side_effect=AssertionError("Availability must not query the model table"))
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=SimpleNamespace(litellm_proxymodeltable=SimpleNamespace(find_many=find_many))),
    )
    monkeypatch.setattr(proxy_server.proxy_config, "auto_router_db_catalog", build_auto_router_catalog((row,)))
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        SimpleNamespace(
            registry=lambda: SimpleNamespace(deployments=lambda *, source: () if source == "config" else None)
        ),
    )
    monkeypatch.setattr(auto_router_endpoints, "_authorize_router_dry_run", AsyncMock(return_value=None))
    with pytest.raises(HTTPException) as error:
        await auto_router_endpoints.get_auto_router_availability(
            AutoRouterAvailabilityRequest(team_id="own-team", saved_model_id="other-router"),
            UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="owner"),
        )
    assert error.value.status_code == 403


@pytest.mark.asyncio
async def test_availability_waits_for_the_first_complete_catalog(monkeypatch):
    from litellm.types.management_endpoints.auto_router_endpoints import AutoRouterAvailabilityRequest

    monkeypatch.setattr(proxy_server.proxy_config, "auto_router_db_catalog", None)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        SimpleNamespace(
            registry=lambda: SimpleNamespace(deployments=lambda *, source: () if source == "config" else None)
        ),
    )
    with pytest.raises(HTTPException) as error:
        await auto_router_endpoints.get_auto_router_availability(AutoRouterAvailabilityRequest(), ADMIN)
    assert error.value.status_code == 503


class TestPerSessionAverages:
    @pytest.mark.parametrize(
        "sessions, turns, expected",
        [(4, 40, (10.0, 100.0, 1000.0)), (0, 0, (0.0, 0.0, 0.0)), (0, 3, (None, None, None))],
    )
    def test_requests_without_session_rows_have_unknown_averages_not_zero(
        self, sessions: int, turns: int, expected: tuple[float | None, ...]
    ) -> None:
        from litellm.proxy.management_endpoints.auto_router_endpoints import _benchmark_totals

        row: Final = TestAutoRouterBenchmarks.ROW.model_copy(update={"sessions": sessions, "turns": turns})
        totals: Final = _benchmark_totals(row)
        assert (totals.avg_turns_per_session, totals.avg_session_seconds, totals.avg_tokens_per_session) == expected


RUBRIC: Final = "Cites the source document and answers in under 100 words."


def _rubric_start_request(
    api_key_ids: tuple[str, ...] = ("key-hash",), rubric: str = RUBRIC
) -> StartShadowEvalRubricRequest:
    return StartShadowEvalRubricRequest.model_validate(
        {**_start_request().model_dump(exclude={"router_names"}), "api_key_ids": api_key_ids, "rubric": rubric}
    )


def _rubric_leg(id: str = "leg-1", target_id: str = "key-hash", router_names: tuple[str, ...] = ()) -> MagicMock:
    return _leg_record(
        id=id,
        target_id=target_id,
        router_names=router_names,
        rubric=RUBRIC,
        rubric_version=SHADOW_EVAL_RUBRIC_VERSION,
    )


def _grade_row(grp: str, real_grade: int | None, shadow_grade: int | None, turn_count: int) -> dict[str, object]:
    return {"grp": grp, "real_grade": real_grade, "shadow_grade": shadow_grade, "turn_count": turn_count}


class TestShadowEvalRubricStart:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("flag", [None, "false"], ids=["unset", "false"])
    async def test_is_refused_until_rubric_grading_is_enabled(
        self, monkeypatch: pytest.MonkeyPatch, flag: str | None
    ) -> None:
        if flag is None:
            monkeypatch.delenv(SHADOW_EVAL_RUBRIC_ENABLED_ENV_VAR, raising=False)
        else:
            monkeypatch.setenv(SHADOW_EVAL_RUBRIC_ENABLED_ENV_VAR, flag)
        _configure_anthropic_sdk_judge(monkeypatch)
        prisma = _shadow_prisma()
        monkeypatch.setattr(proxy_server, "prisma_client", prisma)
        monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

        with pytest.raises(HTTPException) as exc:
            await start_shadow_eval_rubric(_rubric_start_request(), ADMIN)

        assert exc.value.status_code == 400
        assert SHADOW_EVAL_RUBRIC_ENABLED_ENV_VAR in str(exc.value.detail)
        prisma.db.litellm_shadowevaljob.create_many.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("caller", [VIEWER, NON_ADMIN], ids=["viewer", "internal-user"])
    async def test_only_a_proxy_admin_can_start_one(self, monkeypatch: pytest.MonkeyPatch, caller) -> None:
        monkeypatch.setenv(SHADOW_EVAL_RUBRIC_ENABLED_ENV_VAR, "true")
        _configure_anthropic_sdk_judge(monkeypatch)
        prisma = _shadow_prisma()
        monkeypatch.setattr(proxy_server, "prisma_client", prisma)
        monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

        with pytest.raises(HTTPException) as exc:
            await start_shadow_eval_rubric(_rubric_start_request(), caller)

        assert exc.value.status_code == 403
        prisma.db.litellm_shadowevaljob.create_many.assert_not_called()

    @pytest.mark.asyncio
    async def test_stores_the_rubric_and_its_grading_version_on_every_leg(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv(SHADOW_EVAL_RUBRIC_ENABLED_ENV_VAR, "true")
        _configure_anthropic_sdk_judge(monkeypatch)
        prisma = _shadow_prisma()
        monkeypatch.setattr(proxy_server, "prisma_client", prisma)
        monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

        response = await start_shadow_eval_rubric(_rubric_start_request(api_key_ids=("key-hash", "key-hash-2")), ADMIN)

        rows = prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"]
        assert [(row["target_id"], row["rubric"], row["rubric_version"]) for row in rows] == [
            ("key-hash", RUBRIC, SHADOW_EVAL_RUBRIC_VERSION),
            ("key-hash-2", RUBRIC, SHADOW_EVAL_RUBRIC_VERSION),
        ]
        assert (response.job_id, response.rubric, response.rubric_version) == (
            rows[0]["group_id"],
            RUBRIC,
            SHADOW_EVAL_RUBRIC_VERSION,
        )
        assert response.status == "running"
        assert [target.target_id for target in response.targets] == ["key-hash", "key-hash-2"]

    @pytest.mark.asyncio
    async def test_the_preference_start_writes_and_returns_no_rubric_fields(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv(SHADOW_EVAL_RUBRIC_ENABLED_ENV_VAR, "true")
        _configure_anthropic_sdk_judge(monkeypatch)
        prisma = _shadow_prisma()
        monkeypatch.setattr(proxy_server, "prisma_client", prisma)
        monkeypatch.setattr(proxy_server, "llm_router", _shadow_router())

        response = await start_shadow_eval(_start_request(), ADMIN)

        (row,) = prisma.db.litellm_shadowevaljob.create_many.call_args.kwargs["data"]
        assert "rubric" not in row and "rubric_version" not in row
        assert "rubric" not in response.model_dump() and "rubric_version" not in response.model_dump()


@pytest.mark.parametrize(
    "rubric",
    [None, "", "   \n\t", "x" * (SHADOW_EVAL_RUBRIC_MAX_CHARS + 1)],
    ids=["missing", "empty", "whitespace", "too-long"],
)
def test_a_rubric_request_needs_bounded_criteria(rubric: str | None) -> None:
    payload = {**_start_request().model_dump(exclude={"router_names"}), "rubric": rubric}
    if rubric is None:
        payload.pop("rubric")
    with pytest.raises(ValidationError):
        StartShadowEvalRubricRequest.model_validate(payload)


def test_a_rubric_at_the_length_bound_is_kept_verbatim() -> None:
    rubric = " " + "x" * (SHADOW_EVAL_RUBRIC_MAX_CHARS - 2) + "\n"
    assert _rubric_start_request(rubric=rubric).rubric == rubric


class TestShadowEvalRubricResults:
    @pytest.mark.asyncio
    async def test_reports_joint_grades_per_router_and_counts_ungraded_turns_apart(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        prisma = _shadow_prisma(
            legs=[
                _rubric_leg(router_names=("my-router", "alt-router", "idle-router")),
                _rubric_leg(
                    id="leg-2", target_id="key-hash-2", router_names=("my-router", "alt-router", "idle-router")
                ),
            ],
            grade_rows=[
                _grade_row("my-router", 5, 5, 3),
                _grade_row("my-router", 1, 1, 2),
                _grade_row("my-router", 5, 1, 1),
                _grade_row("my-router", None, None, 4),
                _grade_row("alt-router", 4, 2, 2),
                _grade_row("alt-router", None, None, 1),
            ],
        )
        monkeypatch.setattr(proxy_server, "prisma_client", prisma)

        response = await get_shadow_eval_rubric_results("job-1", VIEWER)

        assert response.model_dump() == {
            "job_id": "job-1",
            "rubric": RUBRIC,
            "rubric_version": SHADOW_EVAL_RUBRIC_VERSION,
            "overall": {
                "group": "all",
                "graded_count": 8,
                "ungraded_count": 5,
                "grade_distribution": (
                    {"real_grade": 1, "shadow_grade": 1, "turn_count": 2},
                    {"real_grade": 4, "shadow_grade": 2, "turn_count": 2},
                    {"real_grade": 5, "shadow_grade": 1, "turn_count": 1},
                    {"real_grade": 5, "shadow_grade": 5, "turn_count": 3},
                ),
            },
            "by_router": (
                {
                    "group": "alt-router",
                    "graded_count": 2,
                    "ungraded_count": 1,
                    "grade_distribution": ({"real_grade": 4, "shadow_grade": 2, "turn_count": 2},),
                },
                {"group": "idle-router", "graded_count": 0, "ungraded_count": 0, "grade_distribution": ()},
                {
                    "group": "my-router",
                    "graded_count": 6,
                    "ungraded_count": 4,
                    "grade_distribution": (
                        {"real_grade": 1, "shadow_grade": 1, "turn_count": 2},
                        {"real_grade": 5, "shadow_grade": 1, "turn_count": 1},
                        {"real_grade": 5, "shadow_grade": 5, "turn_count": 3},
                    ),
                },
            ),
        }
        grade_query = next(call.args for call in prisma.db.query_raw.await_args_list if "a.real_grade" in call.args[0])
        assert grade_query[1] == ["leg-1", "leg-2"]

    @pytest.mark.asyncio
    async def test_a_job_started_without_a_rubric_has_no_rubric_results(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(proxy_server, "prisma_client", _shadow_prisma(legs=[_leg_record()]))

        for job_id in ("job-1", "nope"):
            with pytest.raises(HTTPException) as missing:
                await get_shadow_eval_rubric_results(job_id, VIEWER)
            assert missing.value.status_code == 404

    @pytest.mark.asyncio
    async def test_only_proxy_admin_roles_can_read_rubric_results(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(proxy_server, "prisma_client", _shadow_prisma(legs=[_rubric_leg()]))

        with pytest.raises(HTTPException) as forbidden:
            await get_shadow_eval_rubric_results("job-1", NON_ADMIN)
        assert forbidden.value.status_code == 403
        assert (await get_shadow_eval_rubric_results("job-1", ADMIN)).rubric == RUBRIC

    @pytest.mark.asyncio
    @pytest.mark.parametrize("caller", [ADMIN, VIEWER], ids=["admin", "viewer"])
    async def test_rubric_results_without_a_database_report_it_is_not_connected(
        self, monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth
    ):
        from litellm.proxy._types import CommonProxyErrors

        monkeypatch.setattr(proxy_server, "prisma_client", None)

        with pytest.raises(HTTPException) as unavailable:
            await get_shadow_eval_rubric_results("job-1", caller)

        assert (unavailable.value.status_code, unavailable.value.detail) == (
            500,
            CommonProxyErrors.db_not_connected_error.value,
        )

    @pytest.mark.asyncio
    async def test_the_regular_job_detail_of_a_rubric_job_keeps_its_legacy_shape(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(proxy_server, "prisma_client", _shadow_prisma(legs=[_rubric_leg()]))

        detail = (await get_shadow_eval_job("job-1", VIEWER)).model_dump()

        assert "rubric" not in detail and "rubric_version" not in detail


def test_emissary_router_is_a_configured_pre_routing_strategy() -> None:
    registry: Final = {"emissary": {"emissary-coding": object()}}
    llm_router: Final = MagicMock()
    llm_router.registry.return_value.plugins.side_effect = lambda kind: registry.get(kind, {})

    assert auto_router_endpoints._is_configured_pre_routing_strategy(llm_router, "emissary-coding")
    assert not auto_router_endpoints._is_configured_pre_routing_strategy(llm_router, "other")


EMISSARY_PATH: Final = "/auto_router/emissary/router_models"
EMISSARY_BASE: Final = "https://emissary.example"
EMISSARY_ROUTER_MODELS_URL: Final = f"{EMISSARY_BASE}/v1/router-models"
EMISSARY_ROUTER_MODEL: Final = "emissary-model-router-shared-v4"
EMISSARY_MARKER_ID: Final = "emissary-marker"
EMISSARY_CONNECTION: Final = {"api_key": "k", "api_base": EMISSARY_BASE}
EMISSARY_UNAVAILABLE: Final = {"detail": "Emissary is unavailable"}
OPUS_LABEL: Final = {
    "name": "claude-opus-5.5",
    "providers": {"anthropic": "claude-opus-4-5", "bedrock": "anthropic.claude-opus-4-5-v1:0"},
    "maker": "anthropic",
    "efforts": ["low", "high"],
}
SONNET_LABEL: Final = {"name": "claude-sonnet-5.5", "providers": {"anthropic": "claude-sonnet-4-5"}}
GPT_LABEL: Final = {"name": "gpt-6.1-sol", "providers": {"openai": "gpt-6.1"}}


def _model_group(name: str, model: str) -> dict[str, object]:
    return {"model_name": name, "litellm_params": {"model": model, "api_key": "k"}, "model_info": {"id": f"{name}-id"}}


def _emissary_marker() -> dict[str, object]:
    return {
        "model_name": "emissary-coding",
        "litellm_params": {
            "model": "auto_router/emissary",
            "api_key": "k",
            "api_base": EMISSARY_BASE,
            "emissary_router_config": {
                "router_model": EMISSARY_ROUTER_MODEL,
                "models": [{"label": "claude-opus-5.5", "model_group": "claude-opus"}],
                "default": "claude-opus-5.5",
            },
        },
        "model_info": {"id": EMISSARY_MARKER_ID},
    }


def _use_router(monkeypatch: pytest.MonkeyPatch, *groups: dict[str, object]) -> None:
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[*groups, _emissary_marker()]))


def _emissary_payload(*labels: Mapping[str, object]) -> dict[str, object]:
    return {
        "default": EMISSARY_ROUTER_MODEL,
        "router_models": [
            {"id": EMISSARY_ROUTER_MODEL, "display_name": "Shared v4", "models": list(labels), "makers": ["anthropic"]}
        ],
    }


def _serve_emissary(app: FastAPI, upstream: Callable[[httpx.Request], httpx.Response]) -> None:
    async def connection() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(upstream), follow_redirects=True)

    app.dependency_overrides[auto_router_endpoints.emissary_http_client] = connection


def _replying(payload: Mapping[str, object]) -> Callable[[httpx.Request], httpx.Response]:
    def upstream(request: httpx.Request) -> httpx.Response:
        assert (request.method, str(request.url)) == ("GET", EMISSARY_ROUTER_MODELS_URL)
        assert request.headers["authorization"] == "Bearer k"
        return httpx.Response(200, json=payload)

    return upstream


def _unreachable(request: httpx.Request) -> httpx.Response:
    pytest.fail(f"Emissary must not be contacted, got {request.method} {request.url}")


def _connection_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


class TestEmissaryRouterModels:
    @pytest.fixture
    def app(self, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
        monkeypatch.setattr(litellm, "user_url_validation", True)
        monkeypatch.setattr(litellm, "user_url_allowed_hosts", ["emissary.example"])
        monkeypatch.delenv("EMISSARY_API_KEY", raising=False)
        monkeypatch.delenv("EMISSARY_API_BASE", raising=False)
        _use_router(monkeypatch, _model_group("claude-opus", "anthropic/claude-opus-4-5"))
        application: Final = FastAPI()
        application.include_router(auto_router_endpoints.router)
        application.dependency_overrides[user_api_key_auth] = lambda: ADMIN
        return application

    @pytest.fixture
    def client(self, app: FastAPI) -> Iterator[TestClient]:
        with TestClient(app) as test_client:
            yield test_client

    @pytest.mark.parametrize("role", (LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY))
    def test_non_admin_is_refused(self, app: FastAPI, client: TestClient, role: LitellmUserRoles) -> None:
        app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=role)
        _serve_emissary(app, _unreachable)

        response: Final = client.post(EMISSARY_PATH, json=EMISSARY_CONNECTION)

        assert response.status_code == 403, response.text

    def test_lists_router_models_with_suggestions(self, app: FastAPI, client: TestClient) -> None:
        payload: Final = _emissary_payload(OPUS_LABEL, GPT_LABEL)
        _serve_emissary(app, _replying(payload))

        response: Final = client.post(EMISSARY_PATH, json=EMISSARY_CONNECTION)

        assert response.status_code == 200, response.text
        assert response.json() == {
            **payload,
            "suggested_mapping": {EMISSARY_ROUTER_MODEL: {"claude-opus-5.5": "claude-opus"}},
        }

    def test_ambiguous_label_gets_no_suggestion(
        self, app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _use_router(
            monkeypatch,
            _model_group("claude-opus", "anthropic/claude-opus-4-5"),
            _model_group("opus-backup", "anthropic/claude-opus-4-5"),
            _model_group("claude-sonnet", "anthropic/claude-sonnet-4-5"),
        )
        _serve_emissary(app, _replying(_emissary_payload(OPUS_LABEL, SONNET_LABEL)))

        response: Final = client.post(EMISSARY_PATH, json=EMISSARY_CONNECTION)

        assert response.status_code == 200, response.text
        assert response.json()["suggested_mapping"] == {EMISSARY_ROUTER_MODEL: {"claude-sonnet-5.5": "claude-sonnet"}}

    def test_auto_router_groups_never_suggested(self, app: FastAPI, client: TestClient) -> None:
        served_by_the_marker: Final = {"name": "router-itself", "providers": {"auto_router": "emissary"}}
        _serve_emissary(app, _replying(_emissary_payload(OPUS_LABEL, served_by_the_marker)))

        response: Final = client.post(EMISSARY_PATH, json=EMISSARY_CONNECTION)

        assert response.status_code == 200, response.text
        assert response.json()["suggested_mapping"] == {EMISSARY_ROUTER_MODEL: {"claude-opus-5.5": "claude-opus"}}

    def test_stored_key_is_used_for_model_id_and_never_returned(self, app: FastAPI, client: TestClient) -> None:
        _serve_emissary(app, _replying(_emissary_payload(OPUS_LABEL)))

        response: Final = client.post(EMISSARY_PATH, json={"model_id": EMISSARY_MARKER_ID})

        assert response.status_code == 200, response.text
        assert response.json()["suggested_mapping"] == {EMISSARY_ROUTER_MODEL: {"claude-opus-5.5": "claude-opus"}}
        assert '"k"' not in response.text

    @pytest.mark.parametrize("model_id", ("missing", "claude-opus-id"))
    def test_model_id_that_is_not_an_emissary_router_is_not_found(
        self, app: FastAPI, client: TestClient, model_id: str
    ) -> None:
        _serve_emissary(app, _unreachable)

        response: Final = client.post(EMISSARY_PATH, json={"model_id": model_id})

        assert response.status_code == 404, response.text

    @pytest.mark.parametrize("override", ({"api_key": "k"}, {"api_base": EMISSARY_BASE}))
    def test_model_id_with_override_is_refused(
        self, app: FastAPI, client: TestClient, override: dict[str, str]
    ) -> None:
        _serve_emissary(app, _unreachable)

        response: Final = client.post(EMISSARY_PATH, json={"model_id": EMISSARY_MARKER_ID, **override})

        assert response.status_code == 400, response.text

    @pytest.mark.parametrize("field", ("api_key", "api_base"))
    @pytest.mark.parametrize("prefix", ("os.environ/", "oidc/"))
    def test_secret_reference_is_refused(
        self, app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch, field: str, prefix: str
    ) -> None:
        monkeypatch.setenv("X", EMISSARY_CONNECTION[field])
        _serve_emissary(app, _unreachable)

        response: Final = client.post(EMISSARY_PATH, json={**EMISSARY_CONNECTION, field: f"{prefix}X"})

        assert (response.status_code, response.json()) == (
            400,
            {"detail": "Connection settings must use literal values, not secret references"},
        )

    @pytest.mark.parametrize("api_base", ("http://169.254.169.254", "http://127.0.0.1:4000"))
    def test_private_api_base_is_refused(self, app: FastAPI, client: TestClient, api_base: str) -> None:
        _serve_emissary(app, _unreachable)

        response: Final = client.post(EMISSARY_PATH, json={"api_key": "k", "api_base": api_base})

        assert response.status_code == 400, response.text

    @pytest.mark.parametrize(
        "api_base",
        (
            "ftp://emissary.example",
            "https://admin@emissary.example",
            "https://emissary.example?region=us",
            "https://emissary.example#router-models",
        ),
    )
    def test_malformed_api_base_is_refused(self, app: FastAPI, client: TestClient, api_base: str) -> None:
        _serve_emissary(app, _unreachable)

        response: Final = client.post(EMISSARY_PATH, json={"api_key": "k", "api_base": api_base})

        assert response.status_code == 400, response.text

    def test_missing_key_is_refused(self, app: FastAPI, client: TestClient) -> None:
        _serve_emissary(app, _unreachable)

        response: Final = client.post(EMISSARY_PATH, json={"api_base": EMISSARY_BASE})

        assert (response.status_code, response.json()) == (400, {"detail": "An Emissary API key is required"})

    def test_submitted_base_never_receives_the_environment_key(
        self, app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EMISSARY_API_KEY", "k")
        _serve_emissary(app, _unreachable)

        response: Final = client.post(EMISSARY_PATH, json={"api_base": EMISSARY_BASE})

        assert (response.status_code, response.json()) == (400, {"detail": "An Emissary API key is required"})

    def test_environment_key_goes_to_the_environment_base(
        self, app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EMISSARY_API_KEY", "k")
        monkeypatch.setenv("EMISSARY_API_BASE", EMISSARY_BASE)
        _serve_emissary(app, _replying(_emissary_payload(OPUS_LABEL)))

        response: Final = client.post(EMISSARY_PATH, json={})

        assert response.status_code == 200, response.text
        assert response.json()["suggested_mapping"] == {EMISSARY_ROUTER_MODEL: {"claude-opus-5.5": "claude-opus"}}

    def test_malformed_label_gets_no_suggestion_and_is_passed_through(self, app: FastAPI, client: TestClient) -> None:
        payload: Final = _emissary_payload(OPUS_LABEL, {"name": "claude-sonnet-5.5", "providers": None})
        _serve_emissary(app, _replying(payload))

        response: Final = client.post(EMISSARY_PATH, json=EMISSARY_CONNECTION)

        assert response.status_code == 200, response.text
        assert response.json() == {
            **payload,
            "suggested_mapping": {EMISSARY_ROUTER_MODEL: {"claude-opus-5.5": "claude-opus"}},
        }

    def test_redirect_is_not_followed(self, app: FastAPI, client: TestClient) -> None:
        def upstream(request: httpx.Request) -> httpx.Response:
            if str(request.url) != EMISSARY_ROUTER_MODELS_URL:
                pytest.fail(f"The redirect target must not be requested, got {request.url}")
            return httpx.Response(302, headers={"location": "https://elsewhere.example/v1/router-models"})

        _serve_emissary(app, upstream)

        response: Final = client.post(EMISSARY_PATH, json=EMISSARY_CONNECTION)

        assert (response.status_code, response.json()) == (502, EMISSARY_UNAVAILABLE)

    @pytest.mark.parametrize("status", (401, 403))
    def test_unauthorized_key(self, app: FastAPI, client: TestClient, status: int) -> None:
        _serve_emissary(app, lambda request: httpx.Response(status, json={"error": "invalid key k"}))

        response: Final = client.post(EMISSARY_PATH, json=EMISSARY_CONNECTION)

        assert (response.status_code, response.json()) == (400, {"detail": "Emissary rejected the API key"})

    @pytest.mark.parametrize(
        "upstream",
        (
            lambda request: httpx.Response(500, json={"error": "internal"}),
            lambda request: httpx.Response(200, content=b"<html>not json</html>"),
            lambda request: httpx.Response(200, json={"default": None, "router_models": "none"}),
            lambda request: httpx.Response(200, json={"router_models": [EMISSARY_ROUTER_MODEL]}),
            _connection_error,
        ),
        ids=("server-error", "invalid-json", "router-models-not-a-list", "router-model-not-an-object", "connect-error"),
    )
    def test_emissary_failure_is_unavailable(
        self, app: FastAPI, client: TestClient, upstream: Callable[[httpx.Request], httpx.Response]
    ) -> None:
        _serve_emissary(app, upstream)

        response: Final = client.post(EMISSARY_PATH, json=EMISSARY_CONNECTION)

        assert (response.status_code, response.json()) == (502, EMISSARY_UNAVAILABLE)


SUGGESTION_GROUPS: Final = {
    "claude-opus": ("anthropic/claude-opus-4-5",),
    "claude-sonnet": ("anthropic/claude-sonnet-4-5",),
}


@pytest.mark.parametrize(
    "malformed",
    (
        {"name": "claude-sonnet-5.5", "providers": None},
        {"name": "claude-sonnet-5.5", "providers": {"bedrock": None}},
        {"name": "claude-sonnet-5.5", "providers": ["anthropic", "claude-sonnet-4-5"]},
        {"name": "claude-sonnet-5.5", "providers": {"anthropic": 45}},
        "claude-sonnet-5.5",
        {"providers": {"anthropic": "claude-sonnet-4-5"}},
        {"name": 55, "providers": {"anthropic": "claude-sonnet-4-5"}},
    ),
    ids=(
        "providers-null",
        "provider-model-null",
        "providers-a-list",
        "provider-model-not-a-string",
        "label-not-an-object",
        "label-without-name",
        "name-not-a-string",
    ),
)
def test_emissary_suggest_mapping_skips_a_malformed_label(malformed: object) -> None:
    router_models: Final = ({"id": EMISSARY_ROUTER_MODEL, "models": [OPUS_LABEL, malformed]},)

    assert auto_router_endpoints.suggest_mapping(router_models, SUGGESTION_GROUPS) == {
        EMISSARY_ROUTER_MODEL: {"claude-opus-5.5": "claude-opus"}
    }


def test_emissary_suggest_mapping_matches_the_well_formed_providers_of_a_label() -> None:
    label: Final = {"name": "claude-opus-5.5", "providers": {"bedrock": None, "anthropic": "claude-opus-4-5"}}

    assert auto_router_endpoints.suggest_mapping(({"id": "router-1", "models": [label]},), SUGGESTION_GROUPS) == {
        "router-1": {"claude-opus-5.5": "claude-opus"}
    }


@pytest.mark.parametrize("models", (None, "claude-opus-5.5", {"claude-opus-5.5": OPUS_LABEL}))
def test_emissary_suggest_mapping_gives_no_suggestions_for_a_router_model_without_a_label_list(models: object) -> None:
    router_models: Final = ({"id": "router-1", "models": [OPUS_LABEL]}, {"id": "router-2", "models": models})

    assert auto_router_endpoints.suggest_mapping(router_models, SUGGESTION_GROUPS) == {
        "router-1": {"claude-opus-5.5": "claude-opus"},
        "router-2": {},
    }


def test_emissary_suggest_mapping_skips_a_router_model_without_a_string_id() -> None:
    router_models: Final = ({"models": [OPUS_LABEL]}, {"id": 4, "models": [OPUS_LABEL]})

    assert auto_router_endpoints.suggest_mapping(router_models, SUGGESTION_GROUPS) == {}
