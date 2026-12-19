import asyncio
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx

import litellm
from litellm.caching.affinity_cache import claim_affinity_pin
from litellm.constants import (
    SESSION_DEPLOYMENT_AFFINITY_CONVERSATION_METADATA_KEY,
    SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY,
    SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY,
    SESSION_ID_GENERATED_METADATA_KEY,
)
from litellm.redis.stores.router_session_pins import (
    DeploymentPin,
    DeploymentSessionPin,
    RouterSessionPinStore,
    TierModelPin,
)
from litellm.router_utils.pre_call_checks.deployment_affinity_check import (
    DeploymentAffinityCheck,
)
from tests.unit.redis.stores.router_session_pins_memory import memory_pins


def _repinning_router(enabled: bool | None = True) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "repin-group",
                "litellm_params": {"model": "openai/test-model", "api_key": "fake-api-key"},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in ("original", "replacement", "other")
        ]
        + [
            {
                "model_name": "unrelated-group",
                "litellm_params": {"model": "openai/test-model", "api_key": "fake-api-key"},
                "model_info": {"id": "unrelated"},
            }
        ],
        optional_pre_call_checks=["session_affinity", "deployment_affinity"],
        **({"session_affinity_repin_on_failover": enabled} if enabled is not None else {}),
    )


def _repin_params(deployment_id: str, caller: str = "caller-1") -> dict[str, object]:
    return {
        "model_info": {"id": deployment_id},
        "metadata": {
            "model_group": "repin-group",
            "deployment_model_name": "repin-group",
            "session_id": "repin-session",
            "user_api_key_hash": caller,
        },
    }


def _pins(router: litellm.Router) -> RouterSessionPinStore:
    return router.health().session_pins


def _repin_key(caller: str = "caller-1") -> DeploymentSessionPin:
    return DeploymentAffinityCheck.get_session_affinity_cache_key("repin-group", "repin-session", caller)


def _cool_down_original(router: litellm.Router) -> None:
    router.cooldown_cache.add_deployment_to_cooldown(
        model_id="original", original_exception=RuntimeError("test outage"), exception_status=503, cooldown_time=3600
    )


async def _record_replacement_success(
    router: litellm.Router,
    deployment_id: str = "replacement",
    response: object = None,
    declined: str | None = None,
) -> None:
    timestamp: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    params: Final = _repin_params(deployment_id)
    if declined is not None:
        params["metadata"][SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY] = declined
    await router.deployment_callback_on_success(
        {"litellm_params": params, "standard_logging_object": {"total_tokens": 0}},
        {"choices": [{"message": {"content": "ok"}}]} if response is None else response,
        timestamp,
        timestamp,
    )


@pytest.mark.parametrize("enabled", [None, False, True], ids=["default", "disabled", "enabled"])
@pytest.mark.parametrize("unavailable", ["cooldown", "removed", "temporary-filter"])
async def test_session_repin_requires_opt_in_unavailable_original_and_success(
    enabled: bool | None, unavailable: str
) -> None:
    router: Final = _repinning_router(enabled)
    try:
        await _pins(router).set(_repin_key(), {"model_id": "original"}, 3600)
        await _pins(router).set(_repin_key("caller-2"), {"model_id": "original"}, 3600)
        user_key: Final = DeploymentAffinityCheck.get_affinity_cache_key("repin-group", "caller-1")
        await _pins(router).set(user_key, {"model_id": "original"}, 3600)
        if unavailable == "cooldown":
            _cool_down_original(router)
        elif unavailable == "removed":
            router.delete_deployment("original")
        callback: Final = next(cb for cb in router.optional_callbacks or () if isinstance(cb, DeploymentAffinityCheck))
        await callback.async_pre_call_deployment_hook(_repin_params("replacement"), None)
        assert await _pins(router).get(_repin_key()) == {"model_id": "original"}
        await _record_replacement_success(router)
        expected: Final = "replacement" if enabled and unavailable != "temporary-filter" else "original"
        assert await _pins(router).get(_repin_key()) == {"model_id": expected}
        assert await _pins(router).get(_repin_key("caller-2")) == {"model_id": "original"}
        assert await _pins(router).get(user_key) == {"model_id": "original"}
        router.cooldown_cache.cooldown_store.evict_local("original")
        await _record_replacement_success(router, "other")
        assert await _pins(router).get(_repin_key()) == {"model_id": expected}
    finally:
        router.discard()


@pytest.mark.parametrize("enabled", [None, False, True], ids=["default", "disabled", "enabled"])
@pytest.mark.parametrize(
    ("stored", "declined", "response", "repinned"),
    [
        ("original", "original", None, "replacement"),
        ("original", "other", None, "original"),
        ("other", "original", None, "other"),
        ("original", "original", {"status": "failed"}, "original"),
        ("original", "original", {"status": "cancelled"}, "original"),
    ],
    ids=["declined-pin", "unrelated-id", "concurrent-winner", "failed-replacement", "cancelled-replacement"],
)
async def test_a_pin_declined_for_capacity_moves_only_on_an_enabled_successful_replacement(
    enabled: bool | None, stored: str, declined: str, response: Mapping[str, object] | None, repinned: str
) -> None:
    router: Final = _repinning_router(enabled)
    try:
        await _pins(router).set(_repin_key(), {"model_id": stored}, 3600)
        await _record_replacement_success(router, response=response, declined=declined)
        assert await _pins(router).get(_repin_key()) == {"model_id": repinned if enabled else stored}
    finally:
        router.discard()


@pytest.mark.parametrize("status", ["failed", "incomplete", "in_progress", "cancelled"])
@pytest.mark.parametrize("wrapped", [False, True])
async def test_unsuccessful_responses_do_not_repin(status: str, wrapped: bool) -> None:
    router: Final = _repinning_router()
    try:
        await _pins(router).set(_repin_key(), {"model_id": "original"}, 3600)
        _cool_down_original(router)
        response: Final[Mapping[str, object]] = {"status": status}
        await _record_replacement_success(router, response={"response": response} if wrapped else response)
        assert await _pins(router).get(_repin_key()) == {"model_id": "original"}
    finally:
        router.discard()


async def test_concurrent_successful_replacements_keep_first_winner() -> None:
    router: Final = _repinning_router()
    try:
        await _pins(router).set(_repin_key(), {"model_id": "original"}, 3600)
        _cool_down_original(router)
        await asyncio.gather(_record_replacement_success(router), _record_replacement_success(router, "other"))
        winner: Final = await _pins(router).get(_repin_key())
        assert winner in ({"model_id": "replacement"}, {"model_id": "other"})
        router.cooldown_cache.cooldown_store.evict_local("original")
        await _record_replacement_success(router, "original")
        assert await _pins(router).get(_repin_key()) == winner
    finally:
        router.discard()


async def test_healthy_legacy_string_pin_is_preserved_with_repinning_enabled() -> None:
    router: Final = _repinning_router()
    try:
        await _pins(router).set(_repin_key(), "original", 3600)
        await _record_replacement_success(router)
        assert await _pins(router).get(_repin_key()) == "original"
    finally:
        router.discard()


@pytest.mark.parametrize(
    "response",
    [
        {"status": "failed", "response": {"status": "completed"}},
        {"error": {"message": "test failure"}, "response": {"status": "completed"}},
        {"response": {"response": {"status": "completed"}}},
    ],
)
async def test_unsuccessful_or_nested_response_envelopes_never_repin(response: Mapping[str, object]) -> None:
    router: Final = _repinning_router()
    try:
        await _pins(router).set(_repin_key(), {"model_id": "original"}, 3600)
        _cool_down_original(router)
        await _record_replacement_success(router, response=response)
        assert await _pins(router).get(_repin_key()) == {"model_id": "original"}
    finally:
        router.discard()


class MockResponse:
    def __init__(self, json_data, status_code):
        self._json_data = json_data
        self.status_code = status_code
        self.text = json.dumps(json_data)
        self.headers = {}

    def json(self):
        return self._json_data


@pytest.mark.asyncio
async def test_async_session_id_affinity_routes_to_same_deployment():
    """
    When session_affinity is enabled, subsequent requests from the same session id
    should route to the same deployment.
    """
    mock_response_data = {
        "id": "resp_mock-resp-123",
        "object": "response",
        "created_at": 1741476542,
        "status": "completed",
        "model": "azure/computer-use-preview",
        "output": [
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello there!", "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {
            "input_tokens": 5,
            "output_tokens": 10,
            "total_tokens": 15,
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "text": {"format": {"type": "text"}},
        "error": None,
        "previous_response_id": None,
    }

    router = litellm.Router(
        model_list=[
            {
                "model_name": "azure-computer-use-preview",
                "litellm_params": {
                    "model": "azure/computer-use-preview-1",
                    "api_key": "mock-api-key-1",
                    "api_version": "mock-api-version",
                    "api_base": "https://mock-endpoint-1.openai.azure.com",
                },
                "model_info": {"base_model": "computer-use-preview"},
            },
            {
                "model_name": "azure-computer-use-preview",
                "litellm_params": {
                    "model": "azure/computer-use-preview-2",
                    "api_key": "mock-api-key-2",
                    "api_version": "mock-api-version-2",
                    "api_base": "https://mock-endpoint-2.openai.azure.com",
                },
                "model_info": {"base_model": "computer-use-preview"},
            },
        ],
        optional_pre_call_checks=["session_affinity"],
    )

    model_group = "azure-computer-use-preview"
    session_id = "test-session-id-1"

    choice_calls = {"count": 0}

    def deterministic_choice(seq):
        choice_calls["count"] += 1
        if choice_calls["count"] == 1:
            return seq[0]
        return seq[1] if len(seq) > 1 else seq[0]

    with (
        patch(
            "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
            new_callable=AsyncMock,
        ) as mock_post,
        patch(
            "litellm.router_strategy.simple_shuffle.random.choice",
            side_effect=deterministic_choice,
        ),
    ):
        mock_post.return_value = MockResponse(mock_response_data, 200)

        first_response = await router.aresponses(
            model=model_group,
            input="Hello, how are you?",
            truncation="auto",
            litellm_metadata={"session_id": session_id},
        )
        first_model_id = first_response._hidden_params["model_id"]

        second_response = await router.aresponses(
            model=model_group,
            input="Follow-up question",
            truncation="auto",
            litellm_metadata={"session_id": session_id},
        )
        assert second_response._hidden_params["model_id"] == first_model_id


@pytest.mark.asyncio
async def test_async_session_id_affinity_priority_over_user_key():
    """
    If both session_affinity and deployment_affinity are enabled,
    session_affinity should have priority. We test this by sending different
    session ids for the same user.
    """
    pins = memory_pins()
    callback = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=123,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
        enable_session_id_affinity=True,
    )

    healthy_deployments = [
        {
            "model_name": "model_group",
            "litellm_params": {"model": "model_1"},
            "model_info": {"id": "deployment-1"},
        },
        {
            "model_name": "model_group",
            "litellm_params": {"model": "model_2"},
            "model_info": {"id": "deployment-2"},
        },
    ]

    await pins.set(
        DeploymentAffinityCheck.get_affinity_cache_key("model_group", "user1"), {"model_id": "deployment-1"}, 60
    )
    await pins.set(
        DeploymentAffinityCheck.get_session_affinity_cache_key("model_group", "session1", user_key="user1"),
        {"model_id": "deployment-2"},
        60,
    )

    # Should use session mapping
    filtered = await callback.async_filter_deployments(
        model="model_group",
        healthy_deployments=healthy_deployments,
        messages=[],
        request_kwargs={"metadata": {"user_api_key_hash": "user1", "session_id": "session1"}},
    )

    assert len(filtered) == 1
    assert filtered[0]["model_info"]["id"] == "deployment-2"


@pytest.mark.asyncio
async def test_proxy_generated_session_id_does_not_pin_a_deployment():
    """A session id the proxy generated for a request that had none is per request, so a
    pin stored under it must be ignored and none must be written."""
    pins = memory_pins()
    callback = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=123,
        enable_user_key_affinity=False,
        enable_responses_api_affinity=False,
        enable_session_id_affinity=True,
    )
    healthy_deployments = [
        {"model_name": "model_group", "litellm_params": {"model": "model_1"}, "model_info": {"id": "deployment-1"}},
        {"model_name": "model_group", "litellm_params": {"model": "model_2"}, "model_info": {"id": "deployment-2"}},
    ]
    await pins.set(
        DeploymentAffinityCheck.get_session_affinity_cache_key("model_group", "generated-1", user_key="user1"),
        {"model_id": "deployment-2"},
        60,
    )
    request_kwargs = {
        "metadata": {"user_api_key_hash": "user1", "session_id": "generated-1", SESSION_ID_GENERATED_METADATA_KEY: True}
    }

    filtered = await callback.async_filter_deployments(
        model="model_group", healthy_deployments=healthy_deployments, messages=[], request_kwargs=request_kwargs
    )
    await callback.async_pre_call_deployment_hook(
        kwargs={
            "metadata": {**request_kwargs["metadata"], "deployment_model_name": "model_group"},
            "model_info": {"id": "deployment-1"},
        },
        call_type=None,
    )

    assert len(filtered) == 2
    assert await pins.get(
        DeploymentAffinityCheck.get_session_affinity_cache_key("model_group", "generated-1", user_key="user1")
    ) == {"model_id": "deployment-2"}


MOCK_RESPONSES_API_RESPONSE = {
    "id": "resp_mock-resp-456",
    "object": "response",
    "created_at": 1741476542,
    "status": "completed",
    "model": "azure/computer-use-preview",
    "output": [],
    "usage": {
        "input_tokens": 5,
        "output_tokens": 10,
        "total_tokens": 15,
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}


def _smart_router(
    session_affinity=True, ttl_seconds=777, deployment_affinity=True, conversation_header: str | None = None
):
    return litellm.Router(
        model_list=[
            {
                "model_name": "smart-router",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_default_model": "target-group",
                    "complexity_router_config": {
                        "session_affinity": session_affinity,
                        "deployment_affinity": deployment_affinity,
                        "session_affinity_ttl_seconds": ttl_seconds,
                        **({"conversation_header": conversation_header} if conversation_header else {}),
                        "tiers": {
                            "SIMPLE": "target-group",
                            "MEDIUM": "target-group",
                            "COMPLEX": "target-group",
                            "REASONING": "target-group",
                        },
                    },
                },
            },
            {
                "model_name": "target-group",
                "litellm_params": {
                    "model": "azure/computer-use-preview-1",
                    "api_key": "mock-api-key-1",
                    "api_version": "mock-api-version",
                    "api_base": "https://mock-endpoint-1.openai.azure.com",
                },
                "model_info": {"id": "deployment-1", "base_model": "computer-use-preview"},
            },
            {
                "model_name": "target-group",
                "litellm_params": {
                    "model": "azure/computer-use-preview-2",
                    "api_key": "mock-api-key-2",
                    "api_version": "mock-api-version-2",
                    "api_base": "https://mock-endpoint-2.openai.azure.com",
                },
                "model_info": {"id": "deployment-2", "base_model": "computer-use-preview"},
            },
        ],
    )


_TIER_PIN: Final = TierModelPin(
    router="smart-router", tiers="tiers", caller=None, session_id="session", tier="SIMPLE", replay_fallback=None
)
_DEPLOYMENT_PIN: Final = DeploymentSessionPin(model_group="target-group", caller=None, session_id="session")


def _session_pin_key(session_id, user_key):
    return DeploymentAffinityCheck.get_session_affinity_cache_key(
        model_group="target-group", session_id=session_id, user_key=user_key
    )


def _cleanup_router_callbacks(router):
    for callback in router.optional_callbacks or []:
        litellm.logging_callback_manager.remove_callback_from_all_lists(callback)


async def _one_turn(router, model, session_id, key_hash):
    """One request with the shuffle forced to deployment-1, so any other landing
    deployment can only come from a pin read."""
    with (
        patch(
            "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
            new_callable=AsyncMock,
        ) as mock_post,
        patch(
            "litellm.router_strategy.simple_shuffle.random.choice",
            side_effect=lambda seq: seq[0],
        ),
    ):
        mock_post.return_value = MockResponse(MOCK_RESPONSES_API_RESPONSE, 200)
        response = await router.aresponses(
            model=model,
            input=f"turn for {session_id} {key_hash}",
            litellm_metadata={"session_id": session_id, "user_api_key_hash": key_hash},
        )
    return response._hidden_params["model_id"]


@pytest.mark.asyncio
async def test_auto_router_session_affinity_writes_scoped_pin_and_follows_it():
    """Turn 1 persists a key-scoped deployment pin; a pin seeded to the deployment
    the shuffle would never pick is then followed, proving the read path."""
    router = _smart_router()
    try:
        served = await _one_turn(router, "smart-router", "write-session", "key-1")
        assert await _pins(router).get(_session_pin_key("write-session", "key-1")) == {
            "model_id": served
        }
        assert await _pins(router).get(_session_pin_key("write-session", None)) is None

        await _pins(router).set(_session_pin_key("read-session", "key-1"), {"model_id": "deployment-2"}, 3600)
        assert await _one_turn(router, "smart-router", "read-session", "key-1") == "deployment-2"
    finally:
        _cleanup_router_callbacks(router)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,key_hash",
    [
        ("target-group", "key-1"),
        ("smart-router", "key-2"),
    ],
    ids=["direct-group-call", "different-api-key"],
)
async def test_seeded_session_pin_is_invisible_outside_its_scope(model, key_hash):
    """The pin binds (auto-routed request, api key, session): a direct call to the
    group and a different key reusing the session id must both ignore it: across fresh
    routers each seeded with the pin, the request still reaches the other deployment."""
    served = set()
    for _ in range(20):
        router = _smart_router()
        try:
            await _pins(router).set(_session_pin_key("scoped-session", "key-1"), {"model_id": "deployment-2"}, 3600)
            served.add(await _one_turn(router, model, "scoped-session", key_hash))
        finally:
            _cleanup_router_callbacks(router)
    assert "deployment-1" in served


@pytest.mark.asyncio
async def test_marker_write_uses_marker_ttl_and_writes_only_the_session_pin():
    """The write hook honors the marker's TTL over the callback default and writes
    no user-key entry when only session affinity is active."""
    clock = MagicMock(return_value=100.0)
    pins = memory_pins(clock)
    callback = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=3600,
        enable_user_key_affinity=False,
        enable_responses_api_affinity=False,
    )

    await callback.async_pre_call_deployment_hook(
        kwargs={
            "model_info": {"id": "deployment-1"},
            "metadata": {
                "deployment_model_name": "target-group",
                "session_id": "ttl-session",
                "user_api_key_hash": "key-1",
                SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY: 777,
            },
        },
        call_type=None,
    )

    session_key = _session_pin_key("ttl-session", "key-1")
    assert pins.get_local(DeploymentPin(model_group="target-group", caller="key-1")) is None
    clock.return_value = 876.0
    assert pins.get_local(session_key) == {"model_id": "deployment-1"}
    clock.return_value = 878.0
    assert pins.get_local(session_key) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_marker", ["777", True, -5, 0, None])
async def test_malformed_marker_values_do_not_enable_session_affinity(bad_marker):
    pins = memory_pins()
    callback = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=3600,
        enable_user_key_affinity=False,
        enable_responses_api_affinity=False,
    )

    await callback.async_pre_call_deployment_hook(
        kwargs={
            "model_info": {"id": "deployment-1"},
            "metadata": {
                "deployment_model_name": "target-group",
                "session_id": "bad-marker-session",
                "user_api_key_hash": "key-1",
                SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY: bad_marker,
            },
        },
        call_type=None,
    )

    assert pins.get_local(_session_pin_key("bad-marker-session", "key-1")) is None
    assert pins.get_local(DeploymentPin(model_group="target-group", caller="key-1")) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_user_key", [False, True], ids=["session-pin", "user-key-pin"])
async def test_concurrent_first_requests_never_flip_a_claimed_pin(enable_user_key):
    """Two overlapping first requests select different deployments before either
    write lands. Pins are first-writer-wins claims, so the second write must leave
    the stored pin unchanged instead of flipping it."""
    pins = memory_pins()
    callback = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=3600,
        enable_user_key_affinity=enable_user_key,
        enable_responses_api_affinity=False,
    )

    def racing_kwargs(deployment_id):
        metadata = {"deployment_model_name": "target-group", "user_api_key_hash": "key-1"}
        if not enable_user_key:
            metadata["session_id"] = "racing-session"
            metadata[SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY] = 777
        return {"model_info": {"id": deployment_id}, "metadata": metadata}

    await callback.async_pre_call_deployment_hook(kwargs=racing_kwargs("deployment-1"), call_type=None)
    await callback.async_pre_call_deployment_hook(kwargs=racing_kwargs("deployment-2"), call_type=None)

    pinned_key = (
        DeploymentAffinityCheck.get_affinity_cache_key(model_group="target-group", user_key="key-1")
        if enable_user_key
        else _session_pin_key("racing-session", "key-1")
    )
    assert await pins.get(pinned_key) == {"model_id": "deployment-1"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_pin",
    [{"model_id": "deployment-1"}, "deployment-1"],
    ids=["dict-pin", "legacy-string-pin"],
)
async def test_in_memory_reclaim_slides_idle_window_only_for_the_stored_deployment(stored_pin):
    """The pod-local claim mirrors the Lua keepalive: the winning deployment's
    re-claim extends the pin's expiry, a losing deployment's claim touches neither
    the value nor the expiry, so no-Redis setups keep stickiness across an active
    session and ttl bounds idle time there too. Sameness is judged on the pinned
    model id, so a legacy string pin written by the Redis branch slides the same."""
    clock = MagicMock(return_value=100.0)
    pins = memory_pins(clock)
    callback = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=3600,
        enable_user_key_affinity=False,
        enable_responses_api_affinity=False,
    )
    pin_key = _session_pin_key("slide-session", "key-1")
    pins.set_local(pin_key, stored_pin, 10)

    reclaimed = await callback._claim_pin(cache_key=pin_key, pin_value={"model_id": "deployment-1"}, ttl_seconds=777)
    assert reclaimed == "deployment-1"
    lost = await callback._claim_pin(cache_key=pin_key, pin_value={"model_id": "deployment-2"}, ttl_seconds=10)
    assert lost == "deployment-1"

    clock.return_value = 876.0
    assert pins.get_local(pin_key) == {"model_id": "deployment-1"}
    clock.return_value = 878.0
    assert pins.get_local(pin_key) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ({"model": "first"}, {"model": "first"}),
        ({"model": "removed"}, {"model": "second"}),
        ({"model": "first", "extra": "stale"}, {"model": "second"}),
        ({"model_id": "first"}, {"model": "second"}),
        ("first", {"model": "second"}),
        (None, {"model": "second"}),
    ],
)
async def test_eligible_affinity_claim_replaces_stale_pins_and_slides_ttl(stored: object, expected: object) -> None:
    clock: Final = MagicMock(return_value=100.0)
    pins: Final = memory_pins(clock)
    if stored is not None:
        pins.set_local(_TIER_PIN, stored, 10)
    clock.return_value = 105.0

    winner: Final = await claim_affinity_pin(
        pins,
        _TIER_PIN,
        {"model": "second"},
        30,
        eligible_values=({"model": "first"}, {"model": "second"}),
    )

    assert winner == expected
    clock.return_value = 111.0
    assert pins.get_local(_TIER_PIN) == expected
    clock.return_value = 136.0
    assert pins.get_local(_TIER_PIN) is None


@pytest.mark.asyncio
async def test_concurrent_eligible_claims_return_one_winner() -> None:
    pins: Final = memory_pins()
    candidates: Final = ({"model": "first"}, {"model": "second"})
    winners: Final = await asyncio.gather(
        *(
            claim_affinity_pin(
                pins,
                _TIER_PIN,
                candidates[index % 2],
                30,
                eligible_values=candidates,
            )
            for index in range(20)
        )
    )

    assert winners == [{"model": "first"}] * 20
    assert pins.get_local(_TIER_PIN) == {"model": "first"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "expected", "refresh"),
    [
        ({"model_id": 7}, "7", True),
        ({"model_id": "other"}, "other", False),
        ({"model": "7"}, None, False),
        (["7"], None, False),
    ],
)
async def test_legacy_deployment_claim_retains_decoder_and_keepalive(
    stored: object, expected: str | None, refresh: bool
) -> None:
    clock: Final = MagicMock(return_value=100.0)
    pins: Final = memory_pins(clock)
    callback: Final = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=30,
        enable_user_key_affinity=False,
        enable_responses_api_affinity=False,
    )
    pins.set_local(_DEPLOYMENT_PIN, stored, 10)
    clock.return_value = 105.0

    winner: Final = await callback._claim_pin(_DEPLOYMENT_PIN, {"model_id": "7"}, 30)

    assert winner == expected
    assert pins.get_local(_DEPLOYMENT_PIN) == ({"model_id": "7"} if refresh else stored)
    clock.return_value = 120.0
    assert pins.get_local(_DEPLOYMENT_PIN) == ({"model_id": "7"} if refresh else None)


@pytest.mark.asyncio
async def test_marker_session_affinity_read_and_write_agree_for_wildcard_groups():
    """Wildcard deployments keep the literal pattern as model_name on both the read
    path and the write path, so the marker-gated pin round-trips through one key."""
    callback = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=3600,
        enable_user_key_affinity=False,
        enable_responses_api_affinity=False,
    )
    request_kwargs = {
        "model_info": {"id": "wild-deployment-2"},
        "metadata": {
            "deployment_model_name": "openai/*",
            "session_id": "wild-session",
            "user_api_key_hash": "key-1",
            SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY: 777,
        },
    }

    await callback.async_pre_call_deployment_hook(kwargs=request_kwargs, call_type=None)
    filtered = await callback.async_filter_deployments(
        model="openai/gpt-4o",
        healthy_deployments=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"id": f"wild-deployment-{i}"},
            }
            for i in (1, 2)
        ],
        messages=[],
        request_kwargs=request_kwargs,
    )

    assert [d["model_info"]["id"] for d in filtered] == ["wild-deployment-2"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,session_affinity,deployment_affinity,expect_marker",
    [
        ("smart-router", False, True, True),
        ("smart-router", True, False, True),
        ("smart-router", False, False, False),
        ("target-group", False, True, False),
    ],
    ids=[
        "deployment-affinity-stamps",
        "session-affinity-implies-deployment-pin",
        "both-off-no-stamp",
        "non-auto-routed-clears",
    ],
)
async def test_pre_routing_hook_stamps_or_clears_the_marker_per_attempt(
    model, session_affinity, deployment_affinity, expect_marker
):
    """Every routing attempt writes or clears the marker, so a fallback from an
    auto-routed group to a plain group cannot carry a stale marker. session_affinity
    implies the deployment pin: a session frozen onto one group must not re-shuffle
    across that group's deployments."""
    router = _smart_router(session_affinity=session_affinity, deployment_affinity=deployment_affinity)
    try:
        request_kwargs = {
            "metadata": {SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY: 111},
            "litellm_metadata": {SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY: 111},
        }
        await router.async_pre_routing_hook(
            model=model,
            request_kwargs=request_kwargs,
            messages=[{"role": "user", "content": "Hello"}],
        )
        if expect_marker:
            assert request_kwargs["litellm_metadata"][SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY] == 777
        else:
            assert SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY not in request_kwargs["metadata"]
            assert SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY not in request_kwargs["litellm_metadata"]
    finally:
        _cleanup_router_callbacks(router)


async def _conversation_turn(
    router: litellm.Router, model: str, headers: Mapping[str, str], metadata: Mapping[str, object]
) -> tuple[list[str], Mapping[str, object]]:
    request_kwargs: Final[dict[str, object]] = {
        "proxy_server_request": {"headers": headers},
        "metadata": {**metadata, "user_api_key_hash": "key-1"},
    }
    await router.async_pre_routing_hook(
        model=model, request_kwargs=request_kwargs, messages=[{"role": "user", "content": "Hello"}]
    )
    affinity: Final = next(cb for cb in router.optional_callbacks or () if isinstance(cb, DeploymentAffinityCheck))
    filtered: Final = await affinity.async_filter_deployments(
        model="target-group",
        healthy_deployments=router.get_model_list("target-group") or [],
        messages=None,
        request_kwargs=request_kwargs,
    )
    routed: Final = request_kwargs["metadata"]
    assert isinstance(routed, dict)
    await affinity.async_pre_call_deployment_hook(
        kwargs={
            **request_kwargs,
            "model_info": {"id": "deployment-2"},
            "metadata": {**routed, "deployment_model_name": "target-group"},
        },
        call_type=None,
    )
    return sorted(str(deployment["model_info"]["id"]) for deployment in filtered), routed


@pytest.mark.asyncio
async def test_configured_conversation_header_owns_the_deployment_pin() -> None:
    router: Final = _smart_router(conversation_header="x-app-conversation")
    both: Final = ["deployment-1", "deployment-2"]
    try:
        affinity: Final = next(cb for cb in router.optional_callbacks or () if isinstance(cb, DeploymentAffinityCheck))
        await affinity.async_pre_call_deployment_hook(
            kwargs={
                "model_info": {"id": "deployment-1"},
                "metadata": {
                    "deployment_model_name": "target-group",
                    "session_id": "message-1",
                    "user_api_key_hash": "key-1",
                    SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY: 777,
                },
            },
            call_type=None,
        )
        first, routed = await _conversation_turn(
            router, "smart-router", {"x-app-conversation": "Ab"}, {"session_id": "message-1"}
        )
        conversation: Final = routed[SESSION_DEPLOYMENT_AFFINITY_CONVERSATION_METADATA_KEY]
        forged: Final = {
            SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY: 777,
            SESSION_DEPLOYMENT_AFFINITY_CONVERSATION_METADATA_KEY: conversation,
        }
        same_conversation, _ = await _conversation_turn(
            router, "smart-router", {"x-app-conversation": "Ab"}, {"session_id": "message-2"}
        )
        other_conversation, _ = await _conversation_turn(
            router, "smart-router", {"x-app-conversation": "ab"}, {"session_id": "message-2"}
        )
        unusable_headers: Final = [
            (await _conversation_turn(router, "smart-router", headers, {**forged, "session_id": "message-1"}))[0]
            for headers in ({}, {"x-app-conversation": ""})
        ]
        rerouted, _ = await _conversation_turn(
            router, "target-group", {"x-app-conversation": "Ab"}, {**forged, "session_id": "message-2"}
        )
        assert (first, same_conversation, other_conversation, unusable_headers, rerouted) == (
            both, ["deployment-2"], both, [both, both], both
        )
    finally:
        _cleanup_router_callbacks(router)


def test_complexity_router_with_deployment_affinity_registers_affinity_callback():
    enabled = _smart_router()
    session_only = _smart_router(session_affinity=True, deployment_affinity=False)
    disabled = _smart_router(session_affinity=False, deployment_affinity=False)
    try:
        assert [
            (cb.enable_user_key_affinity, cb.enable_responses_api_affinity, cb.enable_session_id_affinity)
            for cb in enabled.optional_callbacks or []
            if isinstance(cb, DeploymentAffinityCheck)
        ] == [(False, False, False)]
        assert any(isinstance(cb, DeploymentAffinityCheck) for cb in session_only.optional_callbacks or [])
        assert not any(isinstance(cb, DeploymentAffinityCheck) for cb in disabled.optional_callbacks or [])
    finally:
        _cleanup_router_callbacks(enabled)
        _cleanup_router_callbacks(session_only)
        _cleanup_router_callbacks(disabled)


def _team_members(team: str = "blue", public: str = "chat", *, ordered: bool = True) -> list[dict[str, object]]:
    return [
        {
            "model_name": name,
            "litellm_params": {
                "model": "openai/local",
                "api_key": "local",
                "api_base": f"https://{name}.test/v1",
                "max_retries": 0,
            },
            "model_info": {
                "id": name,
                "team_id": team,
                "team_public_model_name": public,
                **({"order": order} if ordered else {}),
            },
        }
        for order, name in enumerate(("primary", "backup", "other"), start=1)
    ]


@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
async def test_session_follows_the_team_public_model_across_internal_names(bucket: str) -> None:
    check = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=3600,
        enable_session_id_affinity=True,
        enable_user_key_affinity=False,
        enable_responses_api_affinity=False,
    )
    members = _team_members()
    caller = {"user_api_key_team_id": "blue", "user_api_key_hash": "caller", "session_id": "s"}
    await check.async_pre_call_deployment_hook(
        {bucket: {**caller, "deployment_model_name": "backup"}, "model_info": members[1]["model_info"]}, None
    )
    assert await check.async_filter_deployments("chat", members, [], {bucket: caller}) == [members[1]]
    assert await check.async_filter_deployments("chat", members, [], {bucket: caller, "_target_order": 3}) == members
    for field in ("session_id", "user_api_key_hash"):
        request = {bucket: {**caller, field: "another"}}
        assert await check.async_filter_deployments("chat", members, [], request) == members
    unordered = _team_members(ordered=False)
    assert await check.async_filter_deployments("chat", unordered, [], {bucket: caller}) == unordered
    red = _team_members(team="red")
    request = {bucket: {**caller, "user_api_key_team_id": "red"}}
    assert await check.async_filter_deployments("chat", red, [], request) == red
    separate = _team_members(public="other")
    assert await check.async_filter_deployments("other", separate, [], {bucket: caller}) == separate


@pytest.mark.parametrize(
    ("stored", "status", "enabled", "expected"),
    [
        ("primary", "completed", True, "backup"),
        ("primary", "incomplete", True, "primary"),
        ("other", "completed", True, "other"),
        ("primary", "completed", False, "primary"),
    ],
)
async def test_ordered_team_repin_after_throttling(stored: str, status: str, enabled: bool, expected: str) -> None:
    members = _team_members()
    router = litellm.Router(
        model_list=members, optional_pre_call_checks=["session_affinity"], session_affinity_repin_on_failover=enabled
    )
    try:
        check = next(cb for cb in router.optional_callbacks or () if isinstance(cb, DeploymentAffinityCheck))
        caller = {"user_api_key_team_id": "blue", "user_api_key_hash": "caller", "session_id": "s"}
        current = next(m for m in members if m["model_name"] == stored)
        await check.async_pre_call_deployment_hook(
            {"metadata": {**caller, "deployment_model_name": stored}, "model_info": current["model_info"]}, None
        )
        params = {
            "metadata": {
                **caller,
                "deployment_model_name": "backup",
                "model_group": "chat",
                SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY: "primary",
            },
            "model_info": members[1]["model_info"],
        }
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        await router.deployment_callback_on_success(
            {"litellm_params": params, "standard_logging_object": {"total_tokens": 0}},
            {"status": status},
            now,
            now,
        )
        selected = await check.async_filter_deployments("chat", members, [], {"metadata": caller})
        assert [m["model_name"] for m in selected] == [expected]
    finally:
        router.retire()


@pytest.mark.parametrize("enabled", [False, True])
async def test_next_turn_after_one_ordered_team_429(
    enabled: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    def reply(name: str) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "local",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": name}, "finish_reason": "stop"}],
            },
        )

    primary = respx_mock.post("https://primary.test/v1/chat/completions").mock(
        side_effect=[
            reply("primary"),
            httpx.Response(429, json={"error": {"message": "limited", "type": "rate_limit_error"}}),
            reply("primary"),
            reply("primary"),
        ]
    )
    respx_mock.post("https://backup.test/v1/chat/completions").mock(return_value=reply("backup"))
    router = litellm.Router(
        model_list=_team_members()[:2],
        optional_pre_call_checks=["session_affinity"],
        session_affinity_repin_on_failover=enabled,
        num_retries=0,
        allowed_fails=5,
    )

    async def turn(session: str) -> str:
        result = await router.acompletion(
            model="chat",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"user_api_key_team_id": "blue", "user_api_key_hash": "caller", "session_id": session},
        )
        return result.choices[0].message.content

    try:
        assert await turn("s") == "primary"
        assert await turn("s") == "backup"
        assert await turn("fresh") == "primary"
        assert await turn("s") == ("backup" if enabled else "primary")
        assert primary.call_count == (3 if enabled else 4)
    finally:
        router.retire()
