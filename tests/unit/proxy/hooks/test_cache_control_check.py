import pytest
from fastapi import HTTPException

from litellm.caching.caching import DualCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.hooks.cache_control_check import _PROXY_CacheControlCheck


@pytest.mark.asyncio
async def test_cache_control_check_allows_permitted_key():
    hook = _PROXY_CacheControlCheck()
    await hook.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", allowed_cache_controls=["no-cache"]),
        cache=DualCache(),
        data={"cache": {"no-cache": True}},
        call_type="completion",
    )


@pytest.mark.asyncio
async def test_cache_control_check_blocks_disallowed_key():
    hook = _PROXY_CacheControlCheck()
    with pytest.raises(HTTPException) as exc_info:
        await hook.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", allowed_cache_controls=["no-cache"]),
            cache=DualCache(),
            data={"cache": {"ttl": 60}},
            call_type="completion",
        )
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_cache_control_check_fails_closed_on_unexpected_error(monkeypatch):
    """Unexpected errors during cache control validation must fail closed with HTTP 500."""
    hook = _PROXY_CacheControlCheck()

    def _raise_on_get(*args, **kwargs):
        raise RuntimeError("unexpected cache payload failure")

    monkeypatch.setattr(UserAPIKeyAuth, "allowed_cache_controls", property(_raise_on_get))

    with pytest.raises(HTTPException) as exc_info:
        await hook.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            cache=DualCache(),
            data={"cache": {"no-cache": True}},
            call_type="completion",
        )
    assert exc_info.value.status_code == 500


@pytest.mark.asyncio
async def test_cache_control_check_fails_closed_on_invalid_allowed_type(monkeypatch):
    """Non-list allowed_cache_controls values must fail closed with HTTP 500."""
    hook = _PROXY_CacheControlCheck()
    monkeypatch.setattr(UserAPIKeyAuth, "allowed_cache_controls", property(lambda _self: "no-cache"))

    with pytest.raises(HTTPException) as exc_info:
        await hook.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            cache=DualCache(),
            data={"cache": {"ttl": 60}},
            call_type="completion",
        )
    assert exc_info.value.status_code == 500
