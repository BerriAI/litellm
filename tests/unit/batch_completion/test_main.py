import asyncio
import copy
import json
import threading
from collections.abc import Mapping
from typing import Final, cast

import httpx
import pytest
import respx

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import ModelResponse

msg1 = [{"role": "user", "content": "hi 1"}]
msg2 = [{"role": "user", "content": "hi 2"}]


def test_batch_completion_return_exceptions_true(respx_mock: respx.MockRouter):
    """Test batch_completion's return_exceptions.

    With an invalid API key, we expect an error to be returned rather than raised.
    The error type may be AuthenticationError (from API) or InternalServerError
    (from connection issues), depending on network conditions.
    """
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            401,
            json={
                "error": {
                    "message": "Incorrect API key provided: sk_xxx.",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
        )
    )
    res = litellm.batch_completion(
        model="gpt-3.5-turbo",
        messages=[msg1, msg2],
        api_key="sk_xxx",
    )

    assert isinstance(
        res[0],
        (
            litellm.exceptions.AuthenticationError,
            litellm.exceptions.InternalServerError,
        ),
    ), f"Expected AuthenticationError or InternalServerError, got {type(res[0])}"


def test_batch_completion_returns_one_response_per_message(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-batch",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "batch answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    responses: Final[list[ModelResponse]] = cast(
        list[ModelResponse],
        litellm.batch_completion(
            model="openai/gpt-4o-mini",
            messages=[
                [{"role": "user", "content": "first prompt"}],
                [{"role": "user", "content": "second prompt"}],
            ],
            api_key="test-key",
            max_workers=1,
        ),
    )

    request_bodies: Final = tuple(json.loads(call.request.content) for call in route.calls)
    assert route.call_count == 2
    assert tuple(body["messages"][0]["content"] for body in request_bodies) == (
        "first prompt",
        "second prompt",
    )
    assert tuple(response.choices[0].message.content for response in responses) == (
        "batch answer",
        "batch answer",
    )


def _chat_reply(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-deployment",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def test_completion_with_model_list_returns_the_first_deployment_that_succeeds(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    failing: Final = respx_mock.post("https://failing.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "bad key", "type": "invalid_request_error"}})
    )
    healthy: Final = respx_mock.post("https://healthy.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the healthy deployment")
    )
    other_group: Final = respx_mock.post("https://other-group.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from another model group")
    )
    model_list: Final = [
        {
            "model_name": "mistral-7b-instruct",
            "litellm_params": {
                "model": "openai/failing-model",
                "api_base": "https://failing.deployment.test/v1",
                "api_key": "failing-key",
            },
        },
        {
            "model_name": "mistral-7b-instruct",
            "litellm_params": {
                "model": "openai/healthy-model",
                "api_base": "https://healthy.deployment.test/v1",
                "api_key": "healthy-key",
            },
        },
        {
            "model_name": "another-group",
            "litellm_params": {
                "model": "openai/other-model",
                "api_base": "https://other-group.deployment.test/v1",
                "api_key": "other-key",
            },
        },
    ]

    response: Final = cast(
        ModelResponse,
        litellm.completion(
            model="mistral-7b-instruct",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            model_list=model_list,
            max_retries=0,
        ),
    )

    assert response.choices[0].message.content == "from the healthy deployment"
    assert (failing.call_count, healthy.call_count, other_group.call_count) == (1, 1, 0)
    assert json.loads(healthy.calls[0].request.content)["model"] == "healthy-model"
    assert healthy.calls[0].request.headers["authorization"] == "Bearer healthy-key"


def test_deployments_of_the_same_model_each_count_toward_the_answer(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    region_a: Final = respx_mock.post("https://region-a.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from region a")
    )
    region_b: Final = respx_mock.post("https://region-b.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(503, json={"error": {"message": "overloaded"}})
    )
    model_list: Final = [
        {
            "model_name": "chat",
            "litellm_params": {
                "model": "openai/shared-model",
                "api_base": "https://region-a.deployment.test/v1",
                "api_key": "region-a-key",
            },
        },
        {
            "model_name": "chat",
            "litellm_params": {
                "model": "openai/shared-model",
                "api_base": "https://region-b.deployment.test/v1",
                "api_key": "region-b-key",
            },
        },
    ]

    response: Final = cast(
        ModelResponse,
        litellm.completion(
            model="chat",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            model_list=model_list,
            max_retries=0,
        ),
    )

    assert response.choices[0].message.content == "from region a"
    assert (region_a.call_count, region_b.call_count) == (1, 1)


def test_a_reused_model_list_sends_each_call_its_own_request(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    deployment: Final = respx_mock.post("https://healthy.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("ok")
    )
    model_list: Final = [
        {
            "model_name": "mistral-7b-instruct",
            "litellm_params": {
                "model": "openai/healthy-model",
                "api_base": "https://healthy.deployment.test/v1",
                "api_key": "healthy-key",
            },
        },
    ]
    unchanged_model_list: Final = copy.deepcopy(model_list)
    first_request: Final = {"messages": [{"role": "user", "content": "apple"}], "temperature": 0.2}
    second_request: Final = {"messages": [{"role": "user", "content": "banana"}], "temperature": 0.7}

    for request in (first_request, second_request):
        litellm.completion(model="mistral-7b-instruct", model_list=model_list, max_retries=0, **request)

    sent: Final = [json.loads(call.request.content) for call in deployment.calls]
    assert [(body["messages"], body["temperature"]) for body in sent] == [
        (first_request["messages"], 0.2),
        (second_request["messages"], 0.7),
    ]
    assert model_list == unchanged_model_list


def test_a_deployment_without_an_api_key_does_not_borrow_another_deployments_key(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    first: Final = respx_mock.post("https://first.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": {"message": "unavailable"}})
    )
    second: Final = respx_mock.post("https://second.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the second deployment")
    )
    model_list: Final = [
        {
            "model_name": "mistral-7b-instruct",
            "litellm_params": {
                "model": "openai/first-model",
                "api_base": "https://first.deployment.test/v1",
                "api_key": "first-key",
            },
        },
        {
            "model_name": "mistral-7b-instruct",
            "litellm_params": {"model": "openai/second-model", "api_base": "https://second.deployment.test/v1"},
        },
    ]

    litellm.completion(
        model="mistral-7b-instruct",
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
        model_list=model_list,
        max_retries=0,
    )

    assert first.calls[0].request.headers["authorization"] == "Bearer first-key"
    assert second.calls[0].request.headers["authorization"] == "Bearer env-key"


class _ModelCalls:
    """The worker threads of the model calls that reached the mocked provider."""

    def __init__(self) -> None:
        self._arrived: Final = threading.Semaphore(0)
        self._workers: Final[list[threading.Thread]] = []

    def record(self) -> None:
        self._workers.append(threading.current_thread())
        self._arrived.release()

    def join(self, expected: int) -> None:
        for _ in range(expected):
            self._arrived.acquire(timeout=30)
        for worker in list(self._workers):
            worker.join(timeout=30)


def _reply_once_released(
    slow_model: str,
    release: threading.Event,
    slow_model_answered: threading.Event,
    calls: _ModelCalls,
):
    def reply(request: httpx.Request) -> httpx.Response:
        calls.record()
        model: Final = json.loads(request.content)["model"]
        if model == slow_model:
            release.wait(timeout=30)
            slow_model_answered.set()
        return _chat_reply(f"from {model}")

    return reply


def test_batch_completion_models_returns_the_first_model_to_answer_without_waiting_for_slower_ones(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    release_slow_model: Final = threading.Event()
    slow_model_answered: Final = threading.Event()
    calls: Final = _ModelCalls()
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=_reply_once_released("slow-model", release_slow_model, slow_model_answered, calls)
    )

    try:
        response: Final = cast(
            ModelResponse,
            litellm.batch_completion_models(
                models=["openai/slow-model", "openai/fast-model"],
                messages=msg1,
                api_key="test-key",
                max_retries=0,
            ),
        )
        slow_model_had_answered: Final = slow_model_answered.is_set()
    finally:
        release_slow_model.set()
        calls.join(expected=2)

    assert response.choices[0].message.content == "from fast-model"
    assert not slow_model_had_answered, "the call returned only after the slower model answered"


def test_batch_completion_models_skips_a_failed_model_when_another_answers(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    calls: Final = _ModelCalls()

    def reply(request: httpx.Request) -> httpx.Response:
        calls.record()
        model: Final = json.loads(request.content)["model"]
        if model == "failing-model":
            return httpx.Response(401, json={"error": {"message": "bad key", "type": "invalid_request_error"}})
        return _chat_reply(f"from {model}")

    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=reply)

    try:
        response: Final = cast(
            ModelResponse,
            litellm.batch_completion_models(
                models=["openai/failing-model", "openai/healthy-model"],
                messages=msg1,
                api_key="test-key",
                max_retries=0,
            ),
        )
    finally:
        calls.join(expected=2)

    assert response.choices[0].message.content == "from healthy-model"


def test_batch_completion_models_raises_the_first_listed_models_error_when_every_model_fails(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    statuses: Final = {"unauthorized-model": 401, "missing-model": 404}

    def reply(request: httpx.Request) -> httpx.Response:
        model: Final = json.loads(request.content)["model"]
        return httpx.Response(statuses[model], json={"error": {"message": f"{model} failed", "type": "error"}})

    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(side_effect=reply)

    with pytest.raises(litellm.exceptions.AuthenticationError, match="unauthorized-model failed"):
        litellm.batch_completion_models(
            models=["openai/unauthorized-model", "openai/missing-model"],
            messages=msg1,
            api_key="test-key",
            max_retries=0,
        )


def _deployment(name: str, host: str, model: str = "openai/shared-model") -> dict[str, object]:
    return {
        "model_name": name,
        "litellm_params": {"model": model, "api_base": f"https://{host}/v1", "api_key": f"{host}-key"},
    }


async def test_async_model_list_answers_from_a_same_model_deployment_after_another_fails(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    revoked: Final = respx_mock.post("https://revoked.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})
    )

    healthy: Final = respx_mock.post("https://healthy.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the healthy deployment")
    )

    response: Final = await litellm.acompletion(
        model="openai/chat",
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
        model_list=[
            _deployment("openai/chat", "revoked.deployment.test"),
            _deployment("openai/chat", "healthy.deployment.test"),
        ],
        max_retries=0,
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "from the healthy deployment"
    assert (revoked.call_count, healthy.call_count) == (1, 1)


async def test_async_model_list_accepts_a_model_name_without_a_provider(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://healthy.deployment.test/v1/chat/completions").mock(return_value=_chat_reply("ok"))

    response: Final = await litellm.acompletion(
        model="chat",
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
        model_list=[_deployment("chat", "healthy.deployment.test")],
        max_retries=0,
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "ok"


async def test_async_model_list_raises_the_last_deployments_error_when_every_deployment_fails(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://revoked.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})
    )
    respx_mock.post("https://limited.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(429, json={"error": {"message": "Rate limit reached"}})
    )

    with pytest.raises(litellm.RateLimitError):
        await litellm.acompletion(
            model="chat",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            model_list=[_deployment("chat", "revoked.deployment.test"), _deployment("chat", "limited.deployment.test")],
            max_retries=0,
        )


class _SuccessRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.models: Final = asyncio.Queue[str]()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.models.put_nowait(str(kwargs["model"]))


async def test_async_model_list_calls_and_logs_only_the_first_deployment_that_answers(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _SuccessRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    hosts: Final = ("first.deployment.test", "second.deployment.test")
    routes: Final = tuple(
        respx_mock.post(f"https://{host}/v1/chat/completions").mock(return_value=_chat_reply(f"from {host}"))
        for host in hosts
    )

    response: Final = await litellm.acompletion(
        model="chat",
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
        model_list=[_deployment("chat", host, f"openai/{host.split('.')[0]}-model") for host in hosts],
        max_retries=0,
    )
    logged_model: Final = await asyncio.wait_for(recorder.models.get(), timeout=5)

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "from first.deployment.test"
    assert [route.called for route in routes] == [True, False]
    assert logged_model == "first-model"


async def _complete(acompletion: bool, request: Mapping[str, object]) -> object:
    return await litellm.acompletion(**request) if acompletion else litellm.completion(**request)


@pytest.mark.parametrize("acompletion", [False, True])
@pytest.mark.parametrize(
    "model_list",
    [
        [{"model_name": "other", "litellm_params": {"model": "openai/shared-model"}}],
        [{"model_name": "chat", "litellm_params": {"modle": "openai/shared-model"}}],
    ],
    ids=["no deployment of the model", "deployment without a model"],
)
async def test_model_list_without_a_usable_deployment_is_a_bad_request(
    acompletion: bool, model_list: list[dict[str, object]]
) -> None:
    request: Final = {"model": "chat", "messages": [{"role": "user", "content": "hi"}], "model_list": model_list}

    with pytest.raises(litellm.BadRequestError):
        await _complete(acompletion, request)
