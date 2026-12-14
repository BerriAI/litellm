import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator, Callable

import aiohttp
import anyio
import httpx
import pytest
import respx
from multidict import CIMultiDict

import litellm
from litellm.secret_managers.main import get_secret_bool, get_secret_str, str_to_bool
from tests._support.sdk_blackbox import (
    anthropic_message_response,
    disable_aiohttp_transport,
    openai_chat_response,
    openai_sse_bytes,
)

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "anthropic/claude-sonnet-4-20250514"
MESSAGES = [{"role": "user", "content": "hi"}]


def _server_error() -> httpx.Response:
    return httpx.Response(500, json={"error": {"message": "upstream exploded", "type": "server_error"}})


def _ok(content: str = "hello from fake upstream") -> httpx.Response:
    return httpx.Response(200, json=openai_chat_response(content=content))


def _sent_json(route: respx.Route) -> dict[str, object]:
    return json.loads(route.calls.last.request.content)


@pytest.fixture
def recorded_sync_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    sleeps: list[float] = []
    test_thread = threading.current_thread()
    real_sleep = time.sleep

    def record(delay: float) -> None:
        if threading.current_thread() is test_thread:
            sleeps.append(delay)
        else:
            real_sleep(delay)

    monkeypatch.setattr("time.sleep", record)
    return sleeps


@pytest.fixture
def recorded_async_sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    sleeps: list[float] = []

    async def record(delay: float) -> None:
        sleeps.append(delay)
        await asyncio.sleep(0)

    monkeypatch.setattr(anyio, "sleep", record)
    return sleeps


@pytest.fixture
def anthropic_upstream() -> respx.MockRouter:
    with respx.mock(assert_all_called=False) as router:
        router.get(host="raw.githubusercontent.com").mock(return_value=httpx.Response(404))
        yield router


@pytest.mark.usefixtures("recorded_sync_sleeps")
def test_per_call_num_retries_recovers_from_a_server_error() -> None:
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(side_effect=[_server_error(), _ok("recovered")])
        response = litellm.completion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", num_retries=1)

    assert response.choices[0].message.content == "recovered"
    assert route.call_count == 2


@pytest.mark.usefixtures("recorded_sync_sleeps")
@pytest.mark.parametrize(("num_retries", "attempts"), [(1, 3), (2, 5), (3, 7)])
def test_exhausted_per_call_num_retries_sends_two_n_plus_one_attempts(num_retries: int, attempts: int) -> None:
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(return_value=_server_error())
        with pytest.raises(litellm.InternalServerError, match="upstream exploded"):
            litellm.completion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", num_retries=num_retries)

    assert route.call_count == attempts


@pytest.mark.usefixtures("recorded_async_sleeps")
@pytest.mark.parametrize(("num_retries", "attempts"), [(1, 3), (2, 5)])
async def test_exhausted_async_num_retries_sends_two_n_plus_one_attempts(
    monkeypatch: pytest.MonkeyPatch, num_retries: int, attempts: int
) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(return_value=_server_error())
        with pytest.raises(litellm.InternalServerError, match="upstream exploded"):
            await litellm.acompletion(
                model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", num_retries=num_retries
            )

    assert route.call_count == attempts


@pytest.mark.usefixtures("recorded_sync_sleeps")
def test_global_num_retries_exhaustion_sends_one_more_attempt_than_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "num_retries", 1)
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(return_value=_server_error())
        with pytest.raises(litellm.InternalServerError):
            litellm.completion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key")

    assert route.call_count == 4
    assert litellm.num_retries is None


@pytest.mark.usefixtures("recorded_sync_sleeps")
def test_global_num_retries_survives_a_call_that_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "num_retries", 1)
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(side_effect=[_server_error(), _ok("recovered")])
        response = litellm.completion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key")

    assert response.choices[0].message.content == "recovered"
    assert route.call_count == 2
    assert litellm.num_retries == 1


def test_zero_num_retries_sends_exactly_one_attempt() -> None:
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(return_value=_server_error())
        with pytest.raises(litellm.InternalServerError):
            litellm.completion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", num_retries=0)

    assert route.call_count == 1


def test_retry_after_header_sets_the_backoff_before_the_retry(recorded_sync_sleeps: list[float]) -> None:
    rate_limited = httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "slow down"}})
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(side_effect=[rate_limited, _ok("after backoff")])
        response = litellm.completion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", num_retries=1)

    assert response.choices[0].message.content == "after backoff"
    assert route.call_count == 2
    assert recorded_sync_sleeps == [7.0]


async def test_async_retry_after_header_sets_the_backoff_before_the_retry(
    monkeypatch: pytest.MonkeyPatch, recorded_async_sleeps: list[float]
) -> None:
    disable_aiohttp_transport(monkeypatch)
    rate_limited = httpx.Response(429, headers={"retry-after": "3"}, json={"error": {"message": "slow down"}})
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(side_effect=[rate_limited, _ok("after backoff")])
        response = await litellm.acompletion(
            model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", num_retries=1
        )

    assert response.choices[0].message.content == "after backoff"
    assert route.call_count == 2
    assert recorded_async_sleeps == [3.0]


@pytest.mark.parametrize(
    ("headers", "remaining_retries", "max_retries", "low", "high"),
    [
        ({"retry-after": "5"}, 1, 3, 5.0, 5.75),
        ({"retry-after": "60"}, 1, 3, 60.0, 60.75),
        ({"retry-after": "120"}, 2, 3, 1.0, 1.75),
        ({"retry-after": "0"}, 3, 3, 0.5, 1.25),
        ({"retry-after": "not-a-number"}, 1, 3, 2.0, 2.75),
        ({}, 0, 10, 8.0, 8.75),
    ],
)
def test_calculate_retry_after_honours_reasonable_headers_and_otherwise_backs_off(
    headers: dict[str, str], remaining_retries: int, max_retries: int, low: float, high: float
) -> None:
    delay = litellm.calculate_retry_after(
        remaining_retries=remaining_retries, max_retries=max_retries, response_headers=httpx.Headers(headers)
    )

    assert low <= delay <= high


def test_calculate_retry_after_never_drops_below_min_timeout() -> None:
    delay = litellm.calculate_retry_after(remaining_retries=3, max_retries=3, response_headers=None, min_timeout=4)

    assert 4.0 <= delay <= 4.75


def test_read_timeout_maps_to_litellm_timeout_and_carries_the_per_call_timeout() -> None:
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(side_effect=httpx.ReadTimeout("upstream too slow"))
        with pytest.raises(litellm.Timeout) as raised:
            litellm.completion(
                model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", timeout=1.5, num_retries=0
            )

    assert raised.value.status_code == 408
    assert isinstance(raised.value, litellm.openai.APITimeoutError)
    assert route.call_count == 1
    assert route.calls.last.request.extensions["timeout"] == {"connect": 1.5, "read": 1.5, "write": 1.5, "pool": 1.5}


async def test_async_read_timeout_maps_to_litellm_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(side_effect=httpx.ReadTimeout("upstream too slow"))
        with pytest.raises(litellm.Timeout) as raised:
            await litellm.acompletion(
                model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", timeout=2, num_retries=0
            )

    assert raised.value.status_code == 408


def test_connect_error_maps_to_internal_server_error() -> None:
    with respx.mock() as router:
        router.post(OPENAI_CHAT_URL).mock(side_effect=httpx.ConnectError("connection refused"))
        with pytest.raises(litellm.InternalServerError) as raised:
            litellm.completion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", num_retries=0)

    assert raised.value.status_code == 500


@pytest.mark.parametrize(
    ("call_kwargs", "global_timeout", "expected"),
    [
        ({"request_timeout": 7}, None, 7.0),
        ({}, 9, 9.0),
        ({"timeout": 3}, 9, 3.0),
        ({"request_timeout": 4, "timeout": 2}, None, 2.0),
    ],
)
def test_timeout_resolution_reaches_the_outgoing_request(
    monkeypatch: pytest.MonkeyPatch, call_kwargs: dict[str, float], global_timeout: float | None, expected: float
) -> None:
    if global_timeout is not None:
        monkeypatch.setattr(litellm, "request_timeout", global_timeout)
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(return_value=_ok())
        litellm.completion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", **call_kwargs)

    assert route.calls.last.request.extensions["timeout"] == {
        "connect": expected,
        "read": expected,
        "write": expected,
        "pool": expected,
    }


def test_unsupported_param_raises_without_drop_params(anthropic_upstream: respx.MockRouter) -> None:
    route = anthropic_upstream.post(ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(200, json=anthropic_message_response())
    )

    with pytest.raises(litellm.UnsupportedParamsError, match="logit_bias"):
        litellm.completion(model=ANTHROPIC_MODEL, messages=MESSAGES, api_key="test-api-key", logit_bias={"1": 1})

    assert route.call_count == 0


def test_per_call_drop_params_removes_the_unsupported_param(anthropic_upstream: respx.MockRouter) -> None:
    route = anthropic_upstream.post(ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(200, json=anthropic_message_response(text="dropped"))
    )

    response = litellm.completion(
        model=ANTHROPIC_MODEL, messages=MESSAGES, api_key="test-api-key", logit_bias={"1": 1}, drop_params=True
    )

    assert response.choices[0].message.content == "dropped"
    assert "logit_bias" not in _sent_json(route)


def test_global_drop_params_removes_the_unsupported_param(
    monkeypatch: pytest.MonkeyPatch, anthropic_upstream: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    route = anthropic_upstream.post(ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(200, json=anthropic_message_response())
    )

    litellm.completion(model=ANTHROPIC_MODEL, messages=MESSAGES, api_key="test-api-key", logit_bias={"1": 1})

    assert "logit_bias" not in _sent_json(route)


def test_additional_drop_params_removes_named_supported_params() -> None:
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(return_value=_ok())
        litellm.completion(
            model="gpt-4o-mini",
            messages=MESSAGES,
            api_key="test-api-key",
            temperature=0.3,
            seed=4,
            additional_drop_params=["temperature"],
        )

    assert _sent_json(route) == {"model": "gpt-4o-mini", "messages": MESSAGES, "seed": 4}


def test_additional_drop_params_removes_nested_fields_with_a_path() -> None:
    tool = {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "look something up",
            "parameters": {"type": "object", "properties": {}},
            "strict": True,
        },
    }
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(return_value=_ok())
        litellm.completion(
            model="gpt-4o-mini",
            messages=MESSAGES,
            api_key="test-api-key",
            tools=[tool],
            additional_drop_params=["tools[*].function.strict"],
        )

    assert _sent_json(route)["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "look something up",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]


def test_system_only_anthropic_request_is_rejected_without_modify_params(anthropic_upstream: respx.MockRouter) -> None:
    route = anthropic_upstream.post(ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(200, json=anthropic_message_response())
    )

    with pytest.raises(litellm.BadRequestError, match="at least one non-system message"):
        litellm.completion(
            model=ANTHROPIC_MODEL, messages=[{"role": "system", "content": "be terse"}], api_key="test-api-key"
        )

    assert route.call_count == 0


def test_modify_params_adds_a_continue_message_to_a_system_only_request(
    monkeypatch: pytest.MonkeyPatch, anthropic_upstream: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)
    route = anthropic_upstream.post(ANTHROPIC_MESSAGES_URL).mock(
        return_value=httpx.Response(200, json=anthropic_message_response())
    )

    litellm.completion(
        model=ANTHROPIC_MODEL, messages=[{"role": "system", "content": "be terse"}], api_key="test-api-key"
    )

    body = _sent_json(route)
    assert body["system"] == [{"type": "text", "text": "be terse"}]
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Please continue."}]}]


def test_string_mock_response_returns_a_model_response_without_http() -> None:
    with respx.mock() as router:
        response = litellm.completion(model="gpt-4o-mini", messages=MESSAGES, mock_response="pong")

    assert router.calls.call_count == 0
    assert response.choices[0].message.content == "pong"
    assert response.choices[0].message.role == "assistant"
    assert response.model == "gpt-4o-mini"
    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == 20
    assert response.usage.total_tokens == 30


def test_streaming_mock_response_yields_the_text_in_chunks() -> None:
    with respx.mock() as router:
        stream = litellm.completion(model="gpt-4o-mini", messages=MESSAGES, mock_response="pong pong", stream=True)
        deltas = [chunk.choices[0].delta.content for chunk in stream]

    assert router.calls.call_count == 0
    assert "".join(delta for delta in deltas if delta) == "pong pong"
    assert len(deltas) > 2
    assert deltas[-1] is None


async def test_async_mock_response_and_async_streaming_mock_response() -> None:
    response = await litellm.acompletion(model="gpt-4o-mini", messages=MESSAGES, mock_response="async pong")
    stream = await litellm.acompletion(model="gpt-4o-mini", messages=MESSAGES, mock_response="a b", stream=True)
    deltas = [chunk.choices[0].delta.content async for chunk in stream]

    assert response.choices[0].message.content == "async pong"
    assert "".join(delta for delta in deltas if delta) == "a b"


def test_exception_mock_response_raises_a_mapped_internal_server_error() -> None:
    with pytest.raises(litellm.InternalServerError) as raised:
        litellm.completion(model="gpt-4o-mini", messages=MESSAGES, mock_response=Exception("planned failure"))

    assert raised.value.status_code == 500
    assert "planned failure" in str(raised.value)


@pytest.mark.parametrize(
    ("mock_response", "exception_type", "status_code"),
    [
        ("litellm.RateLimitError", litellm.RateLimitError, 429),
        ("litellm.InternalServerError", litellm.InternalServerError, 500),
    ],
)
def test_named_error_mock_response_raises_that_error(
    mock_response: str, exception_type: type[Exception], status_code: int
) -> None:
    with pytest.raises(exception_type) as raised:
        litellm.completion(model="gpt-4o-mini", messages=MESSAGES, mock_response=mock_response)

    assert raised.value.status_code == status_code


async def test_async_exception_mock_response_raises() -> None:
    with pytest.raises(litellm.RateLimitError):
        await litellm.acompletion(model="gpt-4o-mini", messages=MESSAGES, mock_response="litellm.RateLimitError")


def test_os_environ_reference_in_completion_api_key_is_sent_unresolved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDK_CONTRACT_KEY", "resolved-from-env")
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(return_value=_ok())
        litellm.completion(model="gpt-4o-mini", messages=MESSAGES, api_key="os.environ/SDK_CONTRACT_KEY")

    assert route.calls.last.request.headers["authorization"] == " ".join(("Bearer", "os.environ/SDK_CONTRACT_KEY"))


def test_get_secret_resolves_os_environ_refs_and_ignores_the_default_for_unset_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SDK_CONTRACT_SECRET", "resolved-value")
    monkeypatch.delenv("SDK_CONTRACT_MISSING", raising=False)

    assert litellm.get_secret("os.environ/SDK_CONTRACT_SECRET") == "resolved-value"
    assert litellm.get_secret("SDK_CONTRACT_SECRET") == "resolved-value"
    assert get_secret_str("os.environ/SDK_CONTRACT_SECRET") == "resolved-value"
    assert litellm.get_secret("os.environ/SDK_CONTRACT_MISSING", default_value="fallback") is None
    assert litellm.get_secret("SDK_CONTRACT_MISSING") is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("True", True), ("true", True), ("FALSE", False), ("false", False), ("maybe", None)],
)
def test_get_secret_bool_parses_boolean_env_values(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: bool | None
) -> None:
    monkeypatch.setenv("SDK_CONTRACT_FLAG", raw)

    assert get_secret_bool("SDK_CONTRACT_FLAG") is expected
    assert str_to_bool(raw) is expected


def test_get_secret_bool_returns_none_for_unset_vars_even_with_a_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SDK_CONTRACT_FLAG", raising=False)

    assert get_secret_bool("SDK_CONTRACT_FLAG", default_value=True) is None
    assert get_secret_bool("SDK_CONTRACT_FLAG") is None


def test_get_secret_returns_booleans_for_boolean_env_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SDK_CONTRACT_FLAG", "true")

    assert litellm.get_secret("os.environ/SDK_CONTRACT_FLAG") is True


@pytest.mark.parametrize(
    ("set_globals", "expected_authorization"),
    [
        (
            {"api_key": "from-litellm-api-key", "openai_key": "from-litellm-openai-key"},
            " ".join(("Bearer", "from-litellm-api-key")),
        ),
        ({"openai_key": "from-litellm-openai-key"}, " ".join(("Bearer", "from-litellm-openai-key"))),
        ({}, " ".join(("Bearer", "from-provider-env"))),
    ],
)
def test_provider_key_precedence_without_an_explicit_api_key(
    monkeypatch: pytest.MonkeyPatch, set_globals: dict[str, str], expected_authorization: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "from-provider-env")
    for name, value in set_globals.items():
        monkeypatch.setattr(litellm, name, value)
    with respx.mock() as router:
        route = router.post(OPENAI_CHAT_URL).mock(return_value=_ok())
        litellm.completion(model="gpt-4o-mini", messages=MESSAGES)

    assert route.calls.last.request.headers["authorization"] == expected_authorization


def test_explicit_api_key_and_api_base_beat_provider_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "from-provider-env")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env-base.example/v1")
    with respx.mock() as router:
        env_route = router.post("https://env-base.example/v1/chat/completions").mock(return_value=_ok("env"))
        explicit_route = router.post("https://explicit.example/v1/chat/completions").mock(return_value=_ok("explicit"))
        from_env = litellm.completion(model="gpt-4o-mini", messages=MESSAGES)
        from_explicit = litellm.completion(
            model="gpt-4o-mini",
            messages=MESSAGES,
            api_key="explicit-key",
            api_base="https://explicit.example/v1",
        )

    assert from_env.choices[0].message.content == "env"
    assert env_route.calls.last.request.headers["authorization"] == " ".join(("Bearer", "from-provider-env"))
    assert from_explicit.choices[0].message.content == "explicit"
    assert explicit_route.calls.last.request.headers["authorization"] == " ".join(("Bearer", "explicit-key"))


def test_global_api_base_beats_the_provider_base_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://env-base.example/v1")
    monkeypatch.setattr(litellm, "api_base", "https://global-base.example/v1")
    with respx.mock() as router:
        route = router.post("https://global-base.example/v1/chat/completions").mock(return_value=_ok("global"))
        response = litellm.completion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key")

    assert route.call_count == 1
    assert response.choices[0].message.content == "global"


class _FakeAiohttpContent:
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._chunks = chunks

    async def iter_chunked(self, _size: int) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class _FakeAiohttpResponse:
    connection = None

    def __init__(self, status: int, headers: dict[str, str], chunks: tuple[bytes, ...]) -> None:
        self.status = status
        self.headers = CIMultiDict(headers)
        self.content = _FakeAiohttpContent(chunks)

    def close(self) -> None:
        pass

    async def __aexit__(self, *_exc_info: object) -> None:
        pass


class _FakeRequestContext:
    def __init__(self, response: _FakeAiohttpResponse) -> None:
        self._response = response

    async def __aenter__(self) -> _FakeAiohttpResponse:
        return self._response

    async def __aexit__(self, *_exc_info: object) -> None:
        pass


def _fake_session_request(
    sent: list[dict[str, object]], response: Callable[[], _FakeAiohttpResponse]
) -> Callable[..., _FakeRequestContext]:
    def request(_session: aiohttp.ClientSession, method: str, url: object, **kwargs: object) -> _FakeRequestContext:
        sent.append({"method": method, "url": str(url), **kwargs})
        return _FakeRequestContext(response())

    return request


async def test_default_async_transport_sends_through_aiohttp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)
    sent: list[dict[str, object]] = []
    body = json.dumps(openai_chat_response(content="via aiohttp")).encode()
    monkeypatch.setattr(
        aiohttp.ClientSession,
        "request",
        _fake_session_request(
            sent, lambda: _FakeAiohttpResponse(200, {"content-type": "application/json"}, (body[:20], body[20:]))
        ),
    )

    response = await litellm.acompletion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", timeout=4)

    assert response.choices[0].message.content == "via aiohttp"
    assert len(sent) == 1
    request = sent[0]
    assert request["method"] == "POST"
    assert request["url"] == OPENAI_CHAT_URL
    assert request["headers"]["authorization"] == " ".join(("Bearer", "test-api-key"))
    assert json.loads(request["data"]) == {"model": "gpt-4o-mini", "messages": MESSAGES}
    assert request["allow_redirects"] is False
    timeout = request["timeout"]
    assert (timeout.connect, timeout.sock_connect, timeout.sock_read) == (4.0, 4.0, 4.0)


async def test_default_async_transport_streams_sse_through_aiohttp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)
    sent: list[dict[str, object]] = []
    sse = openai_sse_bytes(tokens=("via", " aiohttp"))
    monkeypatch.setattr(
        aiohttp.ClientSession,
        "request",
        _fake_session_request(sent, lambda: _FakeAiohttpResponse(200, {"content-type": "text/event-stream"}, (sse,))),
    )

    stream = await litellm.acompletion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", stream=True)
    text = "".join([chunk.choices[0].delta.content or "" async for chunk in stream])

    assert text == "via aiohttp"
    assert json.loads(sent[0]["data"])["stream"] is True


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (aiohttp.ServerTimeoutError("socket read timed out"), litellm.Timeout),
        (asyncio.TimeoutError(), litellm.Timeout),
        (aiohttp.ClientConnectionError("connection reset"), litellm.InternalServerError),
    ],
)
async def test_aiohttp_transport_errors_map_to_litellm_exceptions(
    monkeypatch: pytest.MonkeyPatch, raised: Exception, expected: type[Exception]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)
    attempts: list[str] = []

    def request(_session: aiohttp.ClientSession, method: str, url: object, **_kwargs: object) -> _FakeRequestContext:
        attempts.append(f"{method} {url}")
        raise raised

    monkeypatch.setattr(aiohttp.ClientSession, "request", request)

    with pytest.raises(expected):
        await litellm.acompletion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", num_retries=0)

    assert attempts == [f"POST {OPENAI_CHAT_URL}"]


async def test_aiohttp_transport_surfaces_upstream_error_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", False)
    sent: list[dict[str, object]] = []
    error_body = json.dumps({"error": {"message": "bad request from aiohttp", "type": "invalid_request_error"}})
    monkeypatch.setattr(
        aiohttp.ClientSession,
        "request",
        _fake_session_request(
            sent, lambda: _FakeAiohttpResponse(400, {"content-type": "application/json"}, (error_body.encode(),))
        ),
    )

    with pytest.raises(litellm.BadRequestError, match="bad request from aiohttp"):
        await litellm.acompletion(model="gpt-4o-mini", messages=MESSAGES, api_key="test-api-key", num_retries=0)

    assert len(sent) == 1
