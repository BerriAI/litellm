import json
from collections.abc import Iterator
from datetime import datetime
from typing import Final
from unittest.mock import patch

import pytest

import litellm
from litellm._uuid import uuid
from litellm.caching.caching import Cache
from litellm.caching.caching_handler import LLMCachingHandler
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.types.caching import EMBEDDING_CACHE_FORMAT_VERSION, CachedEmbedding, LiteLLMCacheType
from litellm.types.utils import CallTypes, Choices, ModelResponse


@pytest.fixture
def reject_chatgpt_authentication() -> Iterator[None]:
    with patch.object(
        litellm.ChatGPTConfig,
        "get_openai_compatible_provider_info",
        side_effect=AssertionError("A cache hit must not resolve ChatGPT credentials"),
    ) as provider_info:
        yield
        provider_info.assert_not_called()


def _logging(model: str, call_type: str, start_time: datetime) -> Logging:
    return Logging(
        model=model,
        messages=[],
        stream=False,
        call_type=call_type,
        start_time=start_time,
        litellm_call_id=str(uuid.uuid4()),
        function_id=str(uuid.uuid4()),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("call_async", [True, False])
@pytest.mark.parametrize(
    ("model", "provider_override", "expected_provider"),
    [
        ("chatgpt/gpt-5.6-sol", None, "chatgpt"),
        ("gpt-5.6-sol", "chatgpt", "chatgpt"),
        ("openai/gpt-4o", None, "openai"),
    ],
)
async def test_completion_cache_hit_resolves_metadata_without_authentication(
    monkeypatch: pytest.MonkeyPatch,
    reject_chatgpt_authentication: None,
    call_async: bool,
    model: str,
    provider_override: str | None,
    expected_provider: str,
) -> None:
    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    monkeypatch.setattr(litellm, "cache", cache)
    start_time: Final = datetime.now()
    call: Final = litellm.acompletion if call_async else litellm.completion
    call_type: Final = CallTypes.acompletion.value if call_async else CallTypes.completion.value
    kwargs: Final = {
        "model": model,
        "messages": [{"role": "user", "content": "hello"}],
        "caching": True,
        "custom_llm_provider": provider_override,
    }
    cached_response: Final = {
        "id": "chatcmpl-cache-auth-regression",
        "object": "chat.completion",
        "created": 1,
        "model": model.removeprefix(f"{expected_provider}/"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "cached"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    cache.add_cache(json.dumps(cached_response), **kwargs)
    handler: Final = LLMCachingHandler(original_function=call, request_kwargs=kwargs, start_time=start_time)
    logging_obj: Final = _logging(model, call_type, start_time)

    with (
        patch.object(handler, "_async_log_cache_hit_on_callbacks"),
        patch.object(logging_obj, "handle_sync_cache_hit_success_callbacks"),
    ):
        if call_async:
            hit = await handler.async_get_cache(model, call, logging_obj, start_time, call_type, kwargs)
        else:
            hit = handler.sync_get_cache(model, call, logging_obj, start_time, call_type, kwargs)

    assert hit is not None
    assert isinstance(hit.cached_result, ModelResponse)
    assert hit.cached_result.id == cached_response["id"]
    choice: Final = hit.cached_result.choices[0]
    assert isinstance(choice, Choices)
    assert choice.message.content == "cached"
    assert logging_obj.model_call_details["custom_llm_provider"] == expected_provider


@pytest.mark.asyncio
async def test_full_embedding_cache_hit_uses_metadata_only(
    monkeypatch: pytest.MonkeyPatch, reject_chatgpt_authentication: None
) -> None:
    # Exercise the generic embedding cache handler with a declared authenticating
    # provider; no claim is made that ChatGPT exposes an embedding endpoint.
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    model: Final = "chatgpt/gpt-5.6-sol"
    start_time: Final = datetime.now()
    kwargs: Final = {"model": model, "input": ["hello"]}
    handler: Final = LLMCachingHandler(litellm.aembedding, kwargs, start_time)
    logging_obj: Final = _logging(model, CallTypes.aembedding.value, start_time)
    record: Final[CachedEmbedding] = {
        "embedding": [0.1, 0.2],
        "index": 0,
        "object": "embedding",
        "model": model,
        "prompt_tokens": 1,
        "prompt_tokens_details": None,
        "format_version": EMBEDDING_CACHE_FORMAT_VERSION,
    }
    with patch.object(handler, "_async_log_cache_hit_on_callbacks"):
        response, hit = handler._process_async_embedding_cached_response(
            final_embedding_cached_response=None,
            cached_result=[record],
            kwargs=kwargs,
            logging_obj=logging_obj,
            start_time=start_time,
            model=model,
        )

    assert hit
    assert response is not None
    assert response.hidden_params["cache_hit"] is True
    assert logging_obj.model_call_details["custom_llm_provider"] == "chatgpt"
