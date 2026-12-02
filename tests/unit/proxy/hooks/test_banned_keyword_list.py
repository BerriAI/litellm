# What is this?
## This tests the blocked user pre call hook for the proxy server


import sys, os, asyncio, time, random
from datetime import datetime
import traceback
from dotenv import load_dotenv

load_dotenv()

import pytest
from pathlib import Path
from typing import Final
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
@pytest.mark.parametrize("contents", ["badword\n", "badword\n\n", "badword\r\n", "\nbadword\notherword\n"])
async def test_keyword_file_empty_lines_allow_unrelated_text_and_still_block_keywords(
    contents: str, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    keyword_file: Final = tmp_path / "keywords.txt"
    keyword_file.write_text(contents, encoding="utf-8", newline="")
    monkeypatch.setattr(litellm, "banned_keywords_list", str(keyword_file))
    hook: Final = ENTERPRISE_BannedKeywords()
    auth: Final = UserAPIKeyAuth()
    cache: Final = DualCache()

    await hook.async_pre_call_hook(
        user_api_key_dict=auth,
        cache=cache,
        call_type="completion",
        data={"messages": [{"role": "user", "content": "innocent text"}]},
    )
    with pytest.raises(HTTPException) as caught:
        await hook.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            call_type="completion",
            data={"messages": [{"role": "user", "content": "contains badword"}]},
        )
    assert caught.value.status_code == 400
    assert caught.value.detail == {"error": "Keyword banned. Keyword=badword"}


@pytest.mark.parametrize("contents", ["", "\n", "\r\n\r\n"])
def test_empty_keyword_file_allows_unrelated_text(contents: str, tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    keyword_file: Final = tmp_path / "keywords.txt"
    keyword_file.write_text(contents, encoding="utf-8", newline="")
    monkeypatch.setattr(litellm, "banned_keywords_list", str(keyword_file))
    hook: Final = ENTERPRISE_BannedKeywords()

    assert hook.test_violation("innocent text") is None


@pytest.mark.parametrize("keyword", [" badword ", " ", "\t"])
def test_keyword_file_preserves_nonempty_whitespace(keyword: str, tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    keyword_file: Final = tmp_path / "keywords.txt"
    keyword_file.write_text(keyword, encoding="utf-8")
    monkeypatch.setattr(litellm, "banned_keywords_list", str(keyword_file))
    hook: Final = ENTERPRISE_BannedKeywords()

    assert hook.test_violation("badword") is None
    with pytest.raises(HTTPException) as caught:
        hook.test_violation(f"before{keyword}after")
    assert caught.value.status_code == 400
    assert caught.value.detail == {"error": f"Keyword banned. Keyword={keyword}"}
