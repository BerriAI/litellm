# What is this?
## This tests the blocked user pre call hook for the proxy server


import sys, os, asyncio, time, random
import locale
from pathlib import Path
from typing import Final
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
from fastapi import HTTPException
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.types.utils import Choices, Delta, Message, ModelResponse, ModelResponseStream, StreamingChoices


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


@pytest.mark.parametrize(
    "file_contents",
    ["badword\n", "badword\n\notherword\n", "\nbadword", "badword\n \t\n", " badword \n", ""],
    ids=[
        "trailing newline",
        "empty line between keywords",
        "leading empty line",
        "whitespace only keyword",
        "padded keyword",
        "empty file",
    ],
)
def test_blank_lines_in_the_banned_keywords_file_do_not_reject_unrelated_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, file_contents: str
) -> None:
    keyword_file: Final = tmp_path / "keywords.txt"
    keyword_file.write_text(file_contents, encoding="utf-8")
    monkeypatch.setattr(litellm, "banned_keywords_list", str(keyword_file))
    hook: Final = ENTERPRISE_BannedKeywords()

    hook.test_violation("innocent text")

    keywords: Final = [line for line in file_contents.split("\n") if line]
    for keyword in keywords:
        with pytest.raises(HTTPException) as blocked:
            hook.test_violation(f"this has {keyword} in it")
        assert blocked.value.detail == {"error": f"Keyword banned. Keyword={keyword}"}


@pytest.mark.parametrize("empty_entry", ["", None], ids=["empty string", "empty yaml item"])
def test_an_empty_entry_in_the_banned_keywords_list_does_not_reject_unrelated_text(
    monkeypatch: pytest.MonkeyPatch, empty_entry: str | None
) -> None:
    monkeypatch.setattr(litellm, "banned_keywords_list", [empty_entry, "badword"])
    hook: Final = ENTERPRISE_BannedKeywords()

    hook.test_violation("innocent text")

    with pytest.raises(HTTPException) as blocked:
        hook.test_violation("this has badword in it")
    assert blocked.value.detail == {"error": "Keyword banned. Keyword=badword"}


def test_a_whitespace_keyword_in_the_banned_keywords_list_is_still_banned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "banned_keywords_list", [" "])

    with pytest.raises(HTTPException) as blocked:
        ENTERPRISE_BannedKeywords().test_violation("two words")
    assert blocked.value.detail == {"error": "Keyword banned. Keyword= "}


def test_a_keyword_added_to_the_configured_list_after_startup_is_banned(monkeypatch: pytest.MonkeyPatch) -> None:
    keywords: Final = ["badword"]
    monkeypatch.setattr(litellm, "banned_keywords_list", keywords)
    hook: Final = ENTERPRISE_BannedKeywords()
    keywords.append("later")  # rebind-ok: the keyword has to be added after the hook is built

    with pytest.raises(HTTPException) as blocked:
        hook.test_violation("this has later in it")
    assert blocked.value.detail == {"error": "Keyword banned. Keyword=later"}


_REFUSAL = "I'm sorry, but I can't assist with that request."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [Message(content=_REFUSAL, role="assistant"), Message(content=None, refusal=_REFUSAL, role="assistant")],
    ids=["content", "refusal"],
)
async def test_a_banned_keyword_in_the_answer_is_blocked_whether_it_is_content_or_a_refusal(monkeypatch, message):
    monkeypatch.setattr(litellm, "banned_keywords_list", ["sorry"])

    with pytest.raises(HTTPException) as blocked:
        await ENTERPRISE_BannedKeywords().async_post_call_success_hook(
            data={}, user_api_key_dict=UserAPIKeyAuth(), response=ModelResponse(choices=[Choices(message=message)])
        )

    assert blocked.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "delta",
    [Delta(content=" sorry", role=None), Delta(content=None, refusal=" sorry", role=None)],
    ids=["content", "refusal"],
)
async def test_a_banned_keyword_streamed_through_the_proxy_stops_the_stream_whether_it_is_content_or_a_refusal(
    monkeypatch, delta
):
    monkeypatch.setattr(litellm, "banned_keywords_list", ["sorry"])
    monkeypatch.setattr(litellm, "callbacks", [ENTERPRISE_BannedKeywords()])
    chunk = ModelResponseStream(choices=[StreamingChoices(index=0, delta=delta)])

    with pytest.raises(HTTPException) as blocked:
        await ProxyLogging(user_api_key_cache=UserApiKeyCache()).async_post_call_streaming_hook(
            data={}, response=chunk, user_api_key_dict=UserAPIKeyAuth(), str_so_far="I'm"
        )

    assert blocked.value.status_code == 400


@pytest.mark.asyncio
async def test_a_streamed_refusal_without_a_banned_keyword_passes_through_the_proxy(monkeypatch):
    monkeypatch.setattr(litellm, "banned_keywords_list", ["sorry"])
    monkeypatch.setattr(litellm, "callbacks", [ENTERPRISE_BannedKeywords()])
    chunk = ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(content=None, refusal=" can't help", role=None))]
    )

    served = await ProxyLogging(user_api_key_cache=UserApiKeyCache()).async_post_call_streaming_hook(
        data={}, response=chunk, user_api_key_dict=UserAPIKeyAuth(), str_so_far="I"
    )

    assert served is chunk


def test_a_utf8_keywords_file_is_enforced_when_the_locale_encoding_is_not_utf8(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    keyword_file: Final = tmp_path / "keywords.txt"
    keyword_file.write_text("敏感词\n", encoding="utf-8")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "ascii")
    monkeypatch.setattr(litellm, "banned_keywords_list", str(keyword_file))

    with pytest.raises(HTTPException) as blocked:
        ENTERPRISE_BannedKeywords().test_violation("这里有敏感词")
    assert blocked.value.detail == {"error": "Keyword banned. Keyword=敏感词"}


@pytest.mark.parametrize("keyword", ["敏感词", "洗钱"], ids=["not valid utf-8", "also valid utf-8"])
def test_a_keywords_file_in_the_locale_encoding_is_still_enforced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, keyword: str
) -> None:
    keyword_file: Final = tmp_path / "keywords.txt"
    keyword_file.write_text(f"{keyword}\n", encoding="cp936")
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "cp936")
    monkeypatch.setattr(litellm, "banned_keywords_list", str(keyword_file))

    with pytest.raises(HTTPException) as blocked:
        ENTERPRISE_BannedKeywords().test_violation(f"这里有{keyword}")
    assert blocked.value.detail == {"error": f"Keyword banned. Keyword={keyword}"}


def test_a_locale_encoded_keywords_file_gains_no_keyword_from_a_utf8_reading_of_its_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    keyword_file: Final = tmp_path / "keywords.txt"
    keyword_file.write_text("茅\n", encoding="cp936")
    assert keyword_file.read_text(encoding="utf-8") == "é\n"
    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "cp936")
    monkeypatch.setattr(litellm, "banned_keywords_list", str(keyword_file))
    hook: Final = ENTERPRISE_BannedKeywords()

    hook.test_violation("a nice café in paris")
    with pytest.raises(HTTPException) as blocked:
        hook.test_violation("一瓶茅台")
    assert blocked.value.detail == {"error": "Keyword banned. Keyword=茅"}
