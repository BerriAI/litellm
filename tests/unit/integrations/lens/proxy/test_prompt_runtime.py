import asyncio
from secrets import token_hex
from unittest.mock import AsyncMock, Mock

import httpx
import jwt
import pytest

from litellm.agent_config import AgentConfig
from litellm.caching.redis_cache import RedisCache
from litellm.integrations.lens.proxy import prompt_cache, prompt_runtime
from litellm.integrations.lens.proxy.prompt_cache import PromptCache, prompt_config_id
from litellm.integrations.lens.proxy.prompt_runtime import apply_lens_prompt
from litellm.integrations.lens.remote import LensConnection
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth


@pytest.mark.asyncio
async def test_managed_chat_applies_next_production_revision_for_the_authenticated_team(monkeypatch):
    secret = "x" * 32
    monkeypatch.setenv("LENS_GATEWAY_SECRET", secret)
    monkeypatch.setenv("LITELLM_LENS_URL", "https://lens.example.test")
    monkeypatch.setenv("LITELLM_LENS_SERVICE_TOKEN", "y" * 32)
    selected = 1
    redis = Mock(spec=RedisCache)
    redis.async_getrange = AsyncMock(return_value="")
    redis.async_get_cache = AsyncMock(return_value=None)
    redis.async_set_cache = AsyncMock()
    cache = PromptCache(redis)
    monkeypatch.setattr(prompt_runtime, "configured_prompt_cache", lambda: cache)

    def lens(request):
        claims = jwt.decode(
            request.headers["authorization"].split()[1],
            secret,
            algorithms=["HS256"],
            options={"verify_aud": False},
        )
        assert claims["identity"]["team_id"] == "payments-team"
        assert dict(request.url.params) == {"name": "card-delivery"}
        return httpx.Response(
            200,
            json={
                "id": "config",
                "agent": "card-delivery",
                "version": selected,
                "author": "developer",
                "message": "Synthetic rehearsal",
                "created_at": "2026-01-01T00:00:00Z",
                "config": {
                    "model": f"approved-{selected}",
                    "params": {"max_tokens": 40 * selected},
                    "prompts": {"system": {"template": "{{tier}} status", "variables": {"tier": {"type": "str"}}}},
                },
            },
        )

    data = {
        "model": "unused",
        "messages": [{"role": "user", "content": "Dispatched"}],
        "metadata": {"lens_prompt": "card-delivery", "lens_prompt_variables": {"tier": "gold"}, "tag": "demo"},
    }
    auth = UserAPIKeyAuth(user_id="developer", team_id="payments-team", user_role=LitellmUserRoles.INTERNAL_USER)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lens)) as client:
        monkeypatch.setattr(LensConnection, "control_client", lambda _: client)
        first = await apply_lens_prompt("/v1/chat/completions", data, auth)
        selected = 2
        assert await apply_lens_prompt("/v1/chat/completions", data, auth) == first
        redis.async_getrange.return_value = "promoted"
        second = await apply_lens_prompt("/v1/chat/completions", data, auth)
        selected = 1
        redis.async_getrange.return_value = "rolled-back"
        rolled_back = await apply_lens_prompt("/v1/chat/completions", data, auth)
    assert (
        first
        == rolled_back
        == {
            "model": "approved-1",
            "max_tokens": 40,
            "messages": [{"role": "system", "content": "gold status"}, {"role": "user", "content": "Dispatched"}],
            "metadata": {"lens.config.id": "config", "lens.config.version": 1, "tag": "demo"},
        }
    )
    assert second == {
        **first,
        "model": "approved-2",
        "max_tokens": 80,
        "metadata": {"lens.config.id": "config", "lens.config.version": 2, "tag": "demo"},
    }
    assert redis.async_set_cache.await_count == 3


@pytest.mark.asyncio
async def test_prompt_cache_coalesces_cold_fetches_and_shares_only_scoped_entries(monkeypatch):
    now = 100.0
    monkeypatch.setattr(prompt_cache, "time", Mock(time=lambda: now))
    values = {}
    redis = Mock(spec=RedisCache)
    redis.async_getrange = AsyncMock(return_value="")
    redis.async_get_cache = AsyncMock(side_effect=lambda key, **_: values.get(key))
    redis.async_set_cache = AsyncMock(side_effect=lambda key, value, **_: values.update({key: value}))
    first, second = PromptCache(redis), PromptCache(redis)
    scope = prompt_config_id("payments-team", "card-delivery")
    secret = token_hex(32)
    config = AgentConfig.model_validate(
        {
            "id": scope,
            "agent": "card-delivery",
            "version": 1,
            "author": "developer",
            "message": "Synthetic rehearsal",
            "created_at": "2026-01-01T00:00:00Z",
            "model": "approved-model",
            "params": {},
            "prompts": {"system": {"template": "Internal prompt text", "variables": {}}},
        }
    )

    async def read_lens():
        await asyncio.sleep(0.01)
        return config

    fetch = AsyncMock(side_effect=read_lens)
    args = (scope, "https://lens.example.test", secret, fetch)
    assert await asyncio.gather(*(first.resolve(*args) for _ in range(20))) == [config] * 20
    assert fetch.await_count == 1
    assert all("Internal prompt text" not in value for value in values.values())
    assert await second.resolve(*args) == config
    redis.async_get_cache.reset_mock()
    assert await second.resolve(*args) == config
    redis.async_get_cache.assert_not_awaited()
    for other_scope in (
        prompt_config_id("other-team", "card-delivery"),
        prompt_config_id("payments-team", "other-prompt"),
    ):
        await second.resolve(other_scope, *args[1:])
    assert fetch.await_count == 3

    now = 106.0
    fetch.side_effect = httpx.ConnectError("Lens unavailable")
    assert await first.resolve(*args) == config
    denied = httpx.Response(403, request=httpx.Request("GET", args[1]))
    fetch.side_effect = httpx.HTTPStatusError("Denied", request=denied.request, response=denied)
    with pytest.raises(httpx.HTTPStatusError):
        await first.resolve(*args)
    fetch.side_effect = httpx.ConnectError("Lens unavailable")
    now = 160.0
    with pytest.raises(httpx.ConnectError):
        await first.resolve(*args)
