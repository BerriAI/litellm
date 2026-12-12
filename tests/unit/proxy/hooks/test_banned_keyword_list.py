# What is this?
## This tests the blocked user pre call hook for the proxy server


import sys, os, asyncio, time, random
from datetime import datetime
import traceback
from dotenv import load_dotenv

load_dotenv()

import pytest
import litellm
from litellm.enterprise.enterprise_hooks.banned_keywords import (
    ENTERPRISE_BannedKeywords,
)
from litellm import Router, mock_completion
from litellm.proxy.utils import ProxyLogging, hash_token
from litellm.proxy._types import UserAPIKeyAuth
from litellm.caching.caching import DualCache


@pytest.mark.asyncio
async def test_banned_keywords_check():
    """
    - Set some banned keywords as a litellm module value
    - Test to see if a call with banned keywords is made, an error is raised
    - Test to see if a call without banned keywords is made it passes
    """
    litellm.banned_keywords_list = ["hello"]

    banned_keywords_obj = ENTERPRISE_BannedKeywords()

    _api_key = "sk-98765"
    _api_key = hash_token("sk-98765")
    user_api_key_dict = UserAPIKeyAuth(api_key=_api_key)
    local_cache = DualCache()

    ## Case 1: blocked user id passed
    try:
        await banned_keywords_obj.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            call_type="completion",
            data={"messages": [{"role": "user", "content": "Hello world"}]},
        )
        pytest.fail(f"Expected call to fail")
    except Exception as e:
        pass

    ## Case 2: normal user id passed
    try:
        await banned_keywords_obj.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            call_type="completion",
            data={"messages": [{"role": "user", "content": "Hey, how's it going?"}]},
        )
    except Exception as e:
        pytest.fail(f"An error occurred - {str(e)}")


@pytest.mark.asyncio
async def test_streaming_banned_keywords_blocks_separated_commentary(monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import Final

    from fastapi import HTTPException

    from litellm.types.utils import ModelResponseStream

    monkeypatch.setattr(litellm, "banned_keywords_list", ["forbidden"])
    guard: Final = ENTERPRISE_BannedKeywords()
    monkeypatch.setattr(litellm, "callbacks", [guard])
    stream: Final = ModelResponseStream(
        choices=[{"delta": {"provider_specific_fields": {"commentary": "forbidden note"}}}]
    )
    with pytest.raises(HTTPException, match="forbidden"):
        await ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_hook(
            data={}, user_api_key_dict=UserAPIKeyAuth(), response=stream
        )
