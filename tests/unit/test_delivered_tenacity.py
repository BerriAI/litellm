"""Non-router tenacity wrapper + transport pins for #55036 (stage 3)."""

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.main import acompletion_with_retries, completion_with_retries

_REQUEST = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def _delivered() -> litellm.InternalServerError:
    try:
        try:
            raise httpx.ReadError("lost", request=_REQUEST)
        except httpx.ReadError as transport:
            raise litellm.APIConnectionError(message="m", llm_provider="openai", model="gpt-4o") from transport
    except litellm.APIConnectionError:
        try:
            raise litellm.InternalServerError(message="boom", llm_provider="openai", model="gpt-4o")
        except litellm.InternalServerError as mapped:
            return mapped


def test_tenacity_honors_delivered() -> None:
    calls: list = []

    def flaky(**kwargs):
        calls.append(kwargs)
        raise _delivered()

    with pytest.raises(litellm.InternalServerError):
        completion_with_retries(
            original_function=flaky, num_retries=3, never_resend_delivered=True
        )

    assert len(calls) == 1
    assert "never_resend_delivered" not in calls[0]


def test_tenacity_legacy_without_flag() -> None:
    calls: list = []

    def flaky(**kwargs):
        calls.append(kwargs)
        raise _delivered()

    with pytest.raises(litellm.InternalServerError):
        completion_with_retries(original_function=flaky, num_retries=3)

    assert len(calls) == 3


def test_tenacity_global_default(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []

    def flaky(**kwargs):
        calls.append(kwargs)
        raise _delivered()

    monkeypatch.setattr(litellm, "never_resend_delivered", True)
    with pytest.raises(litellm.InternalServerError):
        completion_with_retries(original_function=flaky, num_retries=3)

    assert len(calls) == 1


@pytest.mark.asyncio
async def test_async_tenacity_honors_delivered() -> None:
    calls: list = []

    async def flaky(**kwargs):
        calls.append(kwargs)
        raise _delivered()

    with pytest.raises(litellm.InternalServerError):
        await acompletion_with_retries(
            original_function=flaky, num_retries=3, never_resend_delivered=True
        )

    assert len(calls) == 1


class _ScriptedPostHandler(AsyncHTTPHandler):
    """AsyncHTTPHandler whose first and retry clients are scripted."""

    def __init__(self, first: httpx.AsyncClient, retry: httpx.AsyncClient) -> None:
        self._retry_client = retry
        super().__init__()
        self.client = first

    def create_client(self, timeout=None, event_hooks=None, **kwargs):  # kwargs-ok: handler options
        return self._retry_client


def _counting_pair(first_behavior, retry_behavior):
    counts = {"first": 0, "retry": 0}

    async def first_handler(request: httpx.Request) -> httpx.Response:
        counts["first"] += 1
        return first_behavior(request)

    async def retry_handler(request: httpx.Request) -> httpx.Response:
        counts["retry"] += 1
        return retry_behavior(request)

    first = httpx.AsyncClient(transport=httpx.MockTransport(first_handler))
    retry = httpx.AsyncClient(transport=httpx.MockTransport(retry_handler))
    return first, retry, counts


def _succeed(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, request=request)


@pytest.mark.asyncio
async def test_post_resends_connect_error_once() -> None:
    def fail_connect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("dropped", request=request)

    first, retry, counts = _counting_pair(fail_connect, _succeed)
    async with first, retry:
        handler = _ScriptedPostHandler(first, retry)
        response = await handler.post("https://api.example.com/v1", json={"a": 1})

        assert response.status_code == 200
        assert counts == {"first": 1, "retry": 1}
        await handler.close()


@pytest.mark.parametrize(
    "error_cls",
    [httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError],
)
@pytest.mark.asyncio
async def test_post_never_resends_after_write_started(error_cls: type) -> None:
    def fail_wire(request: httpx.Request) -> httpx.Response:
        raise error_cls("lost", request=request)

    first, retry, counts = _counting_pair(fail_wire, _succeed)
    async with first, retry:
        handler = _ScriptedPostHandler(first, retry)
        with pytest.raises(error_cls):
            await handler.post("https://api.example.com/v1", json={"a": 1})

        assert counts == {"first": 1, "retry": 0}
        await handler.close()


def _connect_loss() -> litellm.APIConnectionError:
    """Not-delivered shape: mapped error over a connect-phase cause."""
    try:
        raise httpx.ConnectError("refused", request=_REQUEST)
    except httpx.ConnectError:
        try:
            raise litellm.APIConnectionError(message="m", llm_provider="openai", model="gpt-4o")
        except litellm.APIConnectionError as mapped:
            return mapped


def test_responses_honors_delivered() -> None:
    from litellm.main import responses_with_retries

    calls: list = []

    def flaky(**kwargs):
        calls.append(kwargs)
        raise _delivered_unit()

    with pytest.raises(litellm.InternalServerError):
        responses_with_retries(original_function=flaky, num_retries=3, never_resend_delivered=True)

    assert len(calls) == 1
    assert "never_resend_delivered" not in calls[0]


@pytest.mark.asyncio
async def test_aresponses_honors_delivered() -> None:
    from litellm.main import aresponses_with_retries

    calls: list = []

    async def flaky(**kwargs):
        calls.append(kwargs)
        raise _delivered_unit()

    with pytest.raises(litellm.InternalServerError):
        await aresponses_with_retries(original_function=flaky, num_retries=3, never_resend_delivered=True)

    assert len(calls) == 1
    assert "never_resend_delivered" not in calls[0]


def _delivered_unit() -> litellm.InternalServerError:
    try:
        try:
            raise httpx.ReadError("lost", request=_REQUEST)
        except httpx.ReadError as transport:
            raise litellm.APIConnectionError(message="m", llm_provider="openai", model="gpt-4o") from transport
    except litellm.APIConnectionError:
        try:
            raise litellm.InternalServerError(message="boom", llm_provider="openai", model="gpt-4o")
        except litellm.InternalServerError as mapped:
            return mapped


@pytest.mark.parametrize(
    "wrapper",
    ["completion_with_retries", "acompletion_with_retries", "responses_with_retries", "aresponses_with_retries"],
)
def test_wrappers_retry_not_delivered_with_flag(wrapper: str) -> None:
    """Over-suppression guard: connect-phase failures still retry on every wrapper."""
    import asyncio
    import litellm.main as main_module

    calls: list = []
    fn = getattr(main_module, wrapper)
    is_async = wrapper.startswith("a")

    if is_async:

        async def flaky(**kwargs):
            calls.append(kwargs)
            raise _connect_loss()
    else:

        def flaky(**kwargs):
            calls.append(kwargs)
            raise _connect_loss()

    async def run_async():
        with pytest.raises(litellm.APIConnectionError):
            await fn(original_function=flaky, num_retries=3, never_resend_delivered=True)

    def run_sync():
        with pytest.raises(litellm.APIConnectionError):
            fn(original_function=flaky, num_retries=3, never_resend_delivered=True)

    if is_async:
        asyncio.run(run_async())
    else:
        run_sync()
    assert len(calls) == 3


def test_sdk_client_retry_default_unchanged() -> None:
    """Pin: no new SDK-client retry configuration; the single-attempt default stands."""
    import inspect

    from litellm.constants import DEFAULT_MAX_RETRIES
    from litellm.llms.openai.openai import OpenAIChatCompletion

    params = inspect.signature(OpenAIChatCompletion._get_openai_client).parameters
    assert params["max_retries"].default == DEFAULT_MAX_RETRIES


def test_sdk_client_retry_wiring_unchanged() -> None:
    """A built client carries the default through — no call site overrides it."""
    from litellm.constants import DEFAULT_MAX_RETRIES
    from litellm.llms.openai.openai import OpenAIChatCompletion

    client = OpenAIChatCompletion()._get_openai_client(is_async=False, api_key="sk-test")  # noqa: SLF001  # white-box wiring pin
    assert client is not None
    assert client.max_retries == DEFAULT_MAX_RETRIES
