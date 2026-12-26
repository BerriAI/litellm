import asyncio
import json
from pathlib import Path

import httpx
import pytest
import respx

import litellm
from litellm import Cache
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from tests._support.sdk_blackbox import disable_aiohttp_transport, openai_chat_response, openai_sse_response

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_EMBEDDINGS_URL = "https://api.openai.com/v1/embeddings"
MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
API_KEY = "test-api-key"


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_700_000_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _chat_upstream(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    prompt = body["messages"][-1]["content"]
    if body.get("stream"):
        return openai_sse_response(tokens=("streamed ", prompt))
    return httpx.Response(200, json=openai_chat_response(content=f"answer to {prompt}"))


def _embedding_upstream(request: httpx.Request) -> httpx.Response:
    inputs = json.loads(request.content)["input"]
    return httpx.Response(
        200,
        json={
            "object": "list",
            "data": [
                {"object": "embedding", "index": index, "embedding": [float(index), float(len(text))]}
                for index, text in enumerate(inputs)
            ],
            "model": EMBEDDING_MODEL,
            "usage": {"prompt_tokens": len(inputs), "total_tokens": len(inputs)},
        },
    )


def _messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def _complete(prompt: str, **kwargs: object) -> litellm.ModelResponse:
    return litellm.completion(model=MODEL, messages=_messages(prompt), api_key=API_KEY, **kwargs)


async def _let_background_cache_writes_finish() -> None:
    await GLOBAL_LOGGING_WORKER.flush()
    for _ in range(50):
        await asyncio.sleep(0)


async def _acomplete(prompt: str, **kwargs: object) -> litellm.ModelResponse:
    response = await litellm.acompletion(model=MODEL, messages=_messages(prompt), api_key=API_KEY, **kwargs)
    await _let_background_cache_writes_finish()
    return response


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr("time.time", fake)
    return fake


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> respx.MockRouter:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=False) as router:
        router.post(OPENAI_CHAT_URL, name="chat").mock(side_effect=_chat_upstream)
        router.post(OPENAI_EMBEDDINGS_URL, name="embeddings").mock(side_effect=_embedding_upstream)
        yield router


@pytest.fixture
def local_cache(monkeypatch: pytest.MonkeyPatch) -> Cache:
    cache = Cache(type="local")
    monkeypatch.setattr(litellm, "cache", cache)
    return cache


def _chat_calls(router: respx.MockRouter) -> int:
    return router.routes["chat"].call_count


def _embedding_calls(router: respx.MockRouter) -> int:
    return router.routes["embeddings"].call_count


@pytest.mark.usefixtures("local_cache")
def test_completion_cache_hit_returns_the_cached_response_without_a_second_request(
    upstream: respx.MockRouter,
) -> None:
    first = _complete("cache me")
    second = _complete("cache me")

    assert _chat_calls(upstream) == 1
    assert first._hidden_params.get("cache_hit") is not True
    assert second._hidden_params["cache_hit"] is True
    assert second.id == first.id
    assert second.choices[0].message.content == first.choices[0].message.content == "answer to cache me"


@pytest.mark.usefixtures("local_cache")
def test_different_prompts_and_models_use_different_cache_entries(upstream: respx.MockRouter) -> None:
    _complete("first prompt")
    other_prompt = _complete("second prompt")
    other_model = litellm.completion(model="gpt-4o", messages=_messages("first prompt"), api_key=API_KEY)

    assert _chat_calls(upstream) == 3
    assert other_prompt.choices[0].message.content == "answer to second prompt"
    assert other_model._hidden_params.get("cache_hit") is not True


@pytest.mark.usefixtures("local_cache")
async def test_acompletion_cache_hit_returns_the_cached_response_without_a_second_request(
    upstream: respx.MockRouter,
) -> None:
    first = await _acomplete("async cache me")
    second = await _acomplete("async cache me")

    assert _chat_calls(upstream) == 1
    assert second._hidden_params["cache_hit"] is True
    assert second.id == first.id
    assert second.choices[0].message.content == "answer to async cache me"


@pytest.mark.usefixtures("local_cache")
async def test_sync_and_async_completion_share_the_cache(upstream: respx.MockRouter) -> None:
    sync_response = _complete("shared prompt")
    async_response = await _acomplete("shared prompt")

    assert _chat_calls(upstream) == 1
    assert async_response._hidden_params["cache_hit"] is True
    assert async_response.id == sync_response.id


@pytest.mark.usefixtures("local_cache")
def test_streaming_completion_is_replayed_from_the_cache(upstream: respx.MockRouter) -> None:
    first_text = "".join(chunk.choices[0].delta.content or "" for chunk in _complete("stream me", stream=True))
    replayed = list(_complete("stream me", stream=True))

    assert _chat_calls(upstream) == 1
    assert first_text == "streamed stream me"
    assert "".join(chunk.choices[0].delta.content or "" for chunk in replayed) == "streamed stream me"


@pytest.mark.usefixtures("local_cache")
async def test_async_streaming_completion_is_replayed_from_the_cache(upstream: respx.MockRouter) -> None:
    first = await _acomplete("async stream", stream=True)
    first_text = "".join([chunk.choices[0].delta.content or "" async for chunk in first])
    await _let_background_cache_writes_finish()
    second = await _acomplete("async stream", stream=True)
    second_text = "".join([chunk.choices[0].delta.content or "" async for chunk in second])

    assert _chat_calls(upstream) == 1
    assert first_text == second_text == "streamed async stream"


@pytest.mark.usefixtures("local_cache")
def test_embedding_cache_hit_skips_the_second_request(upstream: respx.MockRouter) -> None:
    first = litellm.embedding(model=EMBEDDING_MODEL, input=["alpha", "beta"], api_key=API_KEY)
    second = litellm.embedding(model=EMBEDDING_MODEL, input=["alpha", "beta"], api_key=API_KEY)

    assert _embedding_calls(upstream) == 1
    assert second._hidden_params["cache_hit"] is True
    assert [item["embedding"] for item in second.data] == [item["embedding"] for item in first.data]
    assert [item["embedding"] for item in second.data] == [[0.0, 5.0], [1.0, 4.0]]


@pytest.mark.usefixtures("local_cache")
def test_embedding_with_a_partly_new_input_list_requests_the_whole_list(upstream: respx.MockRouter) -> None:
    litellm.embedding(model=EMBEDDING_MODEL, input=["alpha", "beta"], api_key=API_KEY)
    response = litellm.embedding(model=EMBEDDING_MODEL, input=["alpha", "gamma"], api_key=API_KEY)

    assert _embedding_calls(upstream) == 2
    assert json.loads(upstream.routes["embeddings"].calls.last.request.content)["input"] == ["alpha", "gamma"]
    assert [item["embedding"] for item in response.data] == [[0.0, 5.0], [1.0, 5.0]]


@pytest.mark.usefixtures("local_cache")
async def test_aembedding_cache_hit_skips_the_second_request(upstream: respx.MockRouter) -> None:
    first = await litellm.aembedding(model=EMBEDDING_MODEL, input=["async alpha"], api_key=API_KEY)
    await _let_background_cache_writes_finish()
    second = await litellm.aembedding(model=EMBEDDING_MODEL, input=["async alpha"], api_key=API_KEY)

    assert _embedding_calls(upstream) == 1
    assert second._hidden_params["cache_hit"] is True
    assert [item["embedding"] for item in second.data] == [item["embedding"] for item in first.data]


@pytest.mark.usefixtures("local_cache")
def test_caching_false_skips_the_lookup_but_still_stores_the_response(upstream: respx.MockRouter) -> None:
    _complete("bypass", caching=False)
    bypassed = _complete("bypass", caching=False)
    after_bypass = _chat_calls(upstream)
    cached = _complete("bypass")

    assert after_bypass == 2
    assert bypassed._hidden_params.get("cache_hit") is not True
    assert _chat_calls(upstream) == 2
    assert cached._hidden_params["cache_hit"] is True
    assert cached.id == bypassed.id


@pytest.mark.usefixtures("local_cache")
def test_no_cache_skips_the_lookup_but_refreshes_the_entry(upstream: respx.MockRouter) -> None:
    _complete("no-cache prompt")
    forced = _complete("no-cache prompt", cache={"no-cache": True})
    cached = _complete("no-cache prompt")

    assert _chat_calls(upstream) == 2
    assert forced._hidden_params.get("cache_hit") is not True
    assert cached._hidden_params["cache_hit"] is True
    assert cached.id == forced.id


@pytest.mark.usefixtures("local_cache")
def test_no_store_skips_writing_but_still_reads(upstream: respx.MockRouter) -> None:
    _complete("no-store prompt", cache={"no-store": True})
    _complete("no-store prompt")
    stored_calls = _chat_calls(upstream)
    read_back = _complete("no-store prompt", cache={"no-store": True})

    assert stored_calls == 2
    assert _chat_calls(upstream) == 2
    assert read_back._hidden_params["cache_hit"] is True


def test_default_ttl_expires_entries_on_the_controlled_clock(
    monkeypatch: pytest.MonkeyPatch, upstream: respx.MockRouter, clock: FakeClock
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type="local", ttl=10))

    _complete("ttl prompt")
    clock.advance(9)
    within_ttl = _complete("ttl prompt")
    clock.advance(2)
    expired = _complete("ttl prompt")

    assert within_ttl._hidden_params["cache_hit"] is True
    assert expired._hidden_params.get("cache_hit") is not True
    assert _chat_calls(upstream) == 2


@pytest.mark.usefixtures("local_cache")
def test_per_call_ttl_expires_that_entry_on_the_controlled_clock(upstream: respx.MockRouter, clock: FakeClock) -> None:
    _complete("per-call ttl", cache={"ttl": 3})
    clock.advance(2)
    within_ttl = _complete("per-call ttl")
    clock.advance(2)
    expired = _complete("per-call ttl")

    assert within_ttl._hidden_params["cache_hit"] is True
    assert expired._hidden_params.get("cache_hit") is not True
    assert _chat_calls(upstream) == 2


@pytest.mark.usefixtures("local_cache")
@pytest.mark.parametrize("control", ["s-maxage", "s-max-age"])
def test_s_maxage_rejects_entries_older_than_the_requested_age(
    upstream: respx.MockRouter, clock: FakeClock, control: str
) -> None:
    _complete(f"{control} prompt")
    clock.advance(5)
    fresh_enough = _complete(f"{control} prompt", cache={control: 10})
    too_old = _complete(f"{control} prompt", cache={control: 3})

    assert fresh_enough._hidden_params["cache_hit"] is True
    assert too_old._hidden_params.get("cache_hit") is not True
    assert _chat_calls(upstream) == 2


@pytest.mark.usefixtures("local_cache")
async def test_async_s_maxage_rejects_entries_older_than_the_requested_age(
    upstream: respx.MockRouter, clock: FakeClock
) -> None:
    await _acomplete("async s-maxage")
    clock.advance(5)
    fresh_enough = await _acomplete("async s-maxage", cache={"s-maxage": 10})
    too_old = await _acomplete("async s-maxage", cache={"s-maxage": 3})

    assert fresh_enough._hidden_params["cache_hit"] is True
    assert too_old._hidden_params.get("cache_hit") is not True
    assert _chat_calls(upstream) == 2


@pytest.mark.usefixtures("local_cache")
def test_plain_max_age_is_not_a_recognized_cache_control(upstream: respx.MockRouter, clock: FakeClock) -> None:
    _complete("max-age prompt")
    clock.advance(5)
    response = _complete("max-age prompt", cache={"max-age": 3})

    assert response._hidden_params["cache_hit"] is True
    assert _chat_calls(upstream) == 1


async def test_supported_call_types_limits_caching_to_the_listed_calls(
    monkeypatch: pytest.MonkeyPatch, upstream: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type="local", supported_call_types=["acompletion"]))

    _complete("typed prompt")
    sync_again = _complete("typed prompt")
    sync_calls = _chat_calls(upstream)
    await _acomplete("typed prompt")
    async_again = await _acomplete("typed prompt")

    assert sync_calls == 2
    assert sync_again._hidden_params.get("cache_hit") is not True
    assert _chat_calls(upstream) == 3
    assert async_again._hidden_params["cache_hit"] is True


def test_excluded_call_types_removes_calls_from_caching(
    monkeypatch: pytest.MonkeyPatch, upstream: respx.MockRouter
) -> None:
    cache = Cache(type="local", excluded_call_types=["embedding"])
    monkeypatch.setattr(litellm, "cache", cache)

    litellm.embedding(model=EMBEDDING_MODEL, input=["excluded"], api_key=API_KEY)
    litellm.embedding(model=EMBEDDING_MODEL, input=["excluded"], api_key=API_KEY)
    _complete("still cached")
    _complete("still cached")

    assert "embedding" not in cache.supported_call_types
    assert _embedding_calls(upstream) == 2
    assert _chat_calls(upstream) == 1


def test_namespace_prefixes_cache_keys_and_still_serves_hits(
    monkeypatch: pytest.MonkeyPatch, upstream: respx.MockRouter
) -> None:
    namespaced = Cache(type="local", namespace="team-a")
    plain_key = Cache(type="local").get_cache_key(model=MODEL, messages=_messages("namespaced"))
    monkeypatch.setattr(litellm, "cache", namespaced)

    _complete("namespaced")
    hit = _complete("namespaced")

    assert namespaced.namespace == "team-a"
    assert namespaced.get_cache_key(model=MODEL, messages=_messages("namespaced")) == f"team-a:{plain_key}"
    assert hit._hidden_params["cache_key"] == f"team-a:{plain_key}"
    assert _chat_calls(upstream) == 1


def test_cache_key_ignores_non_cache_params_but_not_model_params() -> None:
    cache = Cache(type="local")
    base = cache.get_cache_key(model=MODEL, messages=_messages("key"), temperature=0.1)

    assert cache.get_cache_key(model=MODEL, messages=_messages("key"), temperature=0.1, api_key=API_KEY) == base
    assert cache.get_cache_key(model=MODEL, messages=_messages("key"), temperature=0.2) != base
    assert cache.get_cache_key(model=MODEL, messages=_messages("other"), temperature=0.1) != base


def test_default_off_mode_caches_only_when_the_call_opts_in(
    monkeypatch: pytest.MonkeyPatch, upstream: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))

    _complete("opt-in prompt")
    _complete("opt-in prompt")
    without_opt_in = _chat_calls(upstream)
    _complete("opt-in prompt", cache={"use-cache": True})
    opted_in = _complete("opt-in prompt", cache={"use-cache": True})

    assert without_opt_in == 2
    assert _chat_calls(upstream) == 3
    assert opted_in._hidden_params["cache_hit"] is True


def test_enable_update_and_disable_cache_manage_the_global_cache(
    monkeypatch: pytest.MonkeyPatch, upstream: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "cache", None)
    for name in ("callbacks", "input_callback", "success_callback", "_async_success_callback"):
        monkeypatch.setattr(litellm, name, [])

    litellm.enable_cache(type="local")
    enabled = (
        litellm.cache,
        list(litellm.input_callback),
        list(litellm.success_callback),
        list(litellm._async_success_callback),
    )
    _complete("enabled")
    cached = _complete("enabled")
    litellm.update_cache(type="local", namespace="updated")
    updated_namespace = litellm.cache.namespace
    litellm.disable_cache()
    _complete("enabled")

    assert isinstance(enabled[0], Cache)
    assert enabled[1:] == (["cache"], ["cache"], ["cache"])
    assert cached._hidden_params["cache_hit"] is True
    assert updated_namespace == "updated"
    assert litellm.cache is None
    assert (litellm.input_callback, litellm.success_callback, litellm._async_success_callback) == ([], [], [])
    assert _chat_calls(upstream) == 2


def test_unsupported_cache_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported cache type 'memcached'"):
        Cache(type="memcached")


@pytest.mark.skip(reason="main finding: Cache(type='disk') raises ValueError, the disk backend was removed")
def test_disk_cache_serves_hits_from_tmp_path(
    monkeypatch: pytest.MonkeyPatch, upstream: respx.MockRouter, tmp_path: Path
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type="disk", disk_cache_dir=str(tmp_path)))

    first = _complete("disk prompt")
    second = _complete("disk prompt")

    assert _chat_calls(upstream) == 1
    assert second.id == first.id
    assert any(tmp_path.iterdir())


def test_disk_cache_type_currently_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported cache type 'disk'"):
        Cache(type="disk")
