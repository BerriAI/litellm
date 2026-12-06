# What is this?
## This tests the blocked user pre call hook for the proxy server


import sys, os, asyncio, time, random
from datetime import datetime
import traceback
from dotenv import load_dotenv

load_dotenv()

import pytest
from pathlib import Path
from typing import Final, Literal
from fastapi import HTTPException
from pytest import MonkeyPatch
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
@pytest.mark.parametrize("source", ["file", "list"])
@pytest.mark.parametrize("keyword", ["badword", "BadWord", "BADWORD"])
@pytest.mark.parametrize("stage", ["request", "response", "stream"])
async def test_keyword_matching_ignores_case_across_hooks(
    source: Literal["file", "list"],
    keyword: str,
    stage: Literal["request", "response", "stream"],
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    keyword_file: Final = tmp_path / "keywords.txt"
    keyword_file.write_text(keyword, encoding="utf-8")
    monkeypatch.setattr(litellm, "banned_keywords_list", str(keyword_file) if source == "file" else [keyword])
    hook: Final = ENTERPRISE_BannedKeywords()
    auth: Final = UserAPIKeyAuth()
    cache: Final = DualCache()

    async def inspect_text(text: str) -> None:
        match stage:
            case "request":
                await hook.async_pre_call_hook(
                    user_api_key_dict=auth,
                    cache=cache,
                    call_type="completion",
                    data={"messages": [{"role": "user", "content": text}]},
                )
            case "response":
                await hook.async_post_call_success_hook(
                    data={},
                    user_api_key_dict=auth,
                    response=litellm.ModelResponse(choices=[{"message": {"content": text}}]),
                )
            case "stream":
                await hook.async_post_call_streaming_hook(user_api_key_dict=auth, response=text)

    await inspect_text("innocent text")
    with pytest.raises(HTTPException) as caught:
        await inspect_text("contains bAdWoRd")
    assert caught.value.status_code == 400
    assert caught.value.detail == {"error": f"Keyword banned. Keyword={keyword}"}


@pytest.mark.parametrize("source", ["file", "list"])
def test_case_insensitive_matching_preserves_keyword_spacing_and_error_text(
    source: Literal["file", "list"], tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    keyword: Final = " BadWord "
    keyword_file: Final = tmp_path / "keywords.txt"
    keyword_file.write_text(keyword, encoding="utf-8")
    monkeypatch.setattr(litellm, "banned_keywords_list", str(keyword_file) if source == "file" else [keyword])
    hook: Final = ENTERPRISE_BannedKeywords()

    assert hook.test_violation("badword") is None
    with pytest.raises(HTTPException) as caught:
        hook.test_violation("before BADWORD after")
    assert caught.value.status_code == 400
    assert caught.value.detail == {"error": f"Keyword banned. Keyword={keyword}"}
