import asyncio
import copy
import json
from collections.abc import Mapping
from typing import Final, cast

import httpx2 as httpx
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
async def test_a_model_list_agent_deployment_calls_the_model_after_its_prefix(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, acompletion: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    agent_route: Final = respx_mock.post("https://agent.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the agent's model")
    )

    response: Final = await _complete(
        acompletion,
        {
            "model": "agent",
            "messages": [{"role": "user", "content": "hi"}],
            "model_list": [_deployment("agent", "agent.deployment.test", "litellm_agent/openai/agent-model")],
            "max_retries": 0,
        },
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "from the agent's model"
    assert [json.loads(call.request.content)["model"] for call in agent_route.calls] == ["agent-model"]


@pytest.mark.parametrize("acompletion", [False, True])
async def test_a_model_list_name_with_the_agent_prefix_calls_its_own_deployment(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, acompletion: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    support_route: Final = respx_mock.post("https://support.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the support deployment")
    )

    response: Final = await _complete(
        acompletion,
        {
            "model": "litellm_agent/support-bot",
            "messages": [{"role": "user", "content": "hi"}],
            "model_list": [_deployment("litellm_agent/support-bot", "support.deployment.test", "openai/support-model")],
            "max_retries": 0,
        },
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "from the support deployment"
    assert [json.loads(call.request.content)["model"] for call in support_route.calls] == ["support-model"]


@pytest.mark.parametrize("acompletion", [False, True])
async def test_a_model_list_deployment_with_its_own_provider_sends_the_agent_name_whole(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, acompletion: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    gateway_route: Final = respx_mock.post("https://gateway.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the gateway")
    )

    await _complete(
        acompletion,
        {
            "model": "support",
            "messages": [{"role": "user", "content": "hi"}],
            "model_list": [
                {
                    "model_name": "support",
                    "litellm_params": {
                        "model": "litellm_agent/support-bot",
                        "custom_llm_provider": "litellm_proxy",
                        "api_base": "https://gateway.test/v1",
                        "api_key": "gateway-key",
                    },
                }
            ],
            "max_retries": 0,
        },
    )

    assert [json.loads(call.request.content)["model"] for call in gateway_route.calls] == ["litellm_agent/support-bot"]


@pytest.mark.parametrize("acompletion", [False, True])
async def test_a_caller_naming_its_provider_sends_a_model_list_agent_name_whole(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, acompletion: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    gateway_route: Final = respx_mock.post("https://gateway.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the gateway")
    )

    await _complete(
        acompletion,
        {
            "model": "support",
            "messages": [{"role": "user", "content": "hi"}],
            "model_list": [{"model_name": "support", "litellm_params": {"model": "litellm_agent/support-bot"}}],
            "custom_llm_provider": "litellm_proxy",
            "api_base": "https://gateway.test/v1",
            "api_key": "gateway-key",
            "max_retries": 0,
        },
    )

    assert [json.loads(call.request.content)["model"] for call in gateway_route.calls] == ["litellm_agent/support-bot"]


_ANTHROPIC_AGENT: Final = {"model": "litellm_agent/anthropic/claude-haiku-5-5", "api_key": "anthropic-key"}


@pytest.mark.parametrize("acompletion", [False, True])
@pytest.mark.parametrize(
    "requested_model,model_list",
    [
        ("agent", [{"model_name": "agent", "litellm_params": _ANTHROPIC_AGENT}]),
        (
            "anthropic/claude-haiku-5-5",
            [{"model_name": "anthropic/claude-haiku-5-5", "litellm_params": _ANTHROPIC_AGENT}],
        ),
        (
            "agent",
            [
                {"model_name": "agent", "litellm_params": {"model": "litellm_agent/served"}},
                {"model_name": "served", "litellm_params": _ANTHROPIC_AGENT},
            ],
        ),
    ],
    ids=["direct", "named after the model behind its prefix", "routed to another agent"],
)
async def test_a_model_list_agent_deployment_keeps_the_prompt_caching_the_caller_asked_for(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    acompletion: bool,
    requested_model: str,
    model_list: list[object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    anthropic_route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").respond(
        200,
        json={
            "id": "msg_cached",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": "Blue"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )

    await _complete(
        acompletion,
        {
            "model": requested_model,
            "messages": [
                {"role": "system", "content": "You answer in colors. " * 400},
                {"role": "user", "content": "What color is the sky?"},
            ],
            "model_list": model_list,
            "cache_control_injection_points": [{"location": "message", "role": "system"}],
            "max_retries": 0,
        },
    )

    sent: Final = [json.loads(call.request.content) for call in anthropic_route.calls]
    assert [body["model"] for body in sent] == ["claude-haiku-5-5"]
    assert sent[0]["system"][0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.parametrize("acompletion", [False, True])
async def test_a_model_list_agent_deployment_answers_through_the_group_it_names(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, acompletion: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    served_route: Final = respx_mock.post("https://served.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the served group")
    )

    response: Final = await _complete(
        acompletion,
        {
            "model": "agent",
            "messages": [{"role": "user", "content": "hi"}],
            "model_list": [
                {"model_name": "agent", "litellm_params": {"model": "litellm_agent/served", "temperature": 0.25}},
                {
                    "model_name": "served",
                    "litellm_params": {
                        "model": "openai/served-model",
                        "api_base": "https://served.deployment.test/v1",
                        "api_key": "served-key",
                        "temperature": 0.9,
                    },
                },
            ],
            "max_retries": 0,
        },
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "from the served group"
    sent: Final = [json.loads(call.request.content) for call in served_route.calls]
    assert [(body["model"], body["temperature"]) for body in sent] == [("served-model", 0.25)]
    assert served_route.calls[0].request.headers["authorization"] == "Bearer served-key"


@pytest.mark.parametrize("acompletion", [False, True])
async def test_a_model_list_agent_deployment_sends_one_request_to_a_served_group_of_several(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, acompletion: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    first_route: Final = respx_mock.post("https://served-one.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the first served deployment")
    )
    second_route: Final = respx_mock.post("https://served-two.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the second served deployment")
    )

    response: Final = await _complete(
        acompletion,
        {
            "model": "agent",
            "messages": [{"role": "user", "content": "hi"}],
            "model_list": [
                {"model_name": "agent", "litellm_params": {"model": "litellm_agent/served"}},
                {
                    "model_name": "served",
                    "litellm_params": {
                        "model": "openai/served-model",
                        "api_base": "https://served-one.test/v1",
                        "api_key": "first-key",
                    },
                },
                {
                    "model_name": "served",
                    "litellm_params": {
                        "model": "openai/served-model",
                        "api_base": "https://served-two.test/v1",
                        "api_key": "second-key",
                    },
                },
            ],
            "max_retries": 0,
        },
    )

    assert isinstance(response, ModelResponse)
    assert (len(first_route.calls), len(second_route.calls)) == (1, 0)


@pytest.mark.parametrize("acompletion", [False, True])
async def test_a_model_list_agent_deployment_moves_on_to_the_next_served_deployment_when_the_first_fails(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, acompletion: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    failing_route: Final = respx_mock.post("https://served-down.test/v1/chat/completions").respond(
        503, json={"error": {"message": "unavailable", "type": "server_error", "param": None, "code": None}}
    )
    healthy_route: Final = respx_mock.post("https://served-up.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the healthy served deployment")
    )

    response: Final = await _complete(
        acompletion,
        {
            "model": "agent",
            "messages": [{"role": "user", "content": "hi"}],
            "model_list": [
                {"model_name": "agent", "litellm_params": {"model": "litellm_agent/served"}},
                {
                    "model_name": "served",
                    "litellm_params": {
                        "model": "openai/served-model",
                        "api_base": "https://served-down.test/v1",
                        "api_key": "down-key",
                    },
                },
                {
                    "model_name": "served",
                    "litellm_params": {
                        "model": "openai/served-model",
                        "api_base": "https://served-up.test/v1",
                        "api_key": "up-key",
                    },
                },
            ],
            "max_retries": 0,
            "num_retries": 0,
        },
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "from the healthy served deployment"
    assert (len(failing_route.calls), len(healthy_route.calls)) == (1, 1)


@pytest.mark.parametrize("acompletion", [False, True])
@pytest.mark.parametrize(
    "model_list",
    [
        [{"model_name": "other", "litellm_params": {"model": "openai/shared-model"}}],
        [{"model_name": "chat", "litellm_params": {"modle": "openai/shared-model"}}],
        [
            {"model_name": "chat", "litellm_params": {"model": "litellm_agent/served"}},
            {"model_name": "served", "litellm_params": {"modle": "openai/shared-model"}},
        ],
    ],
    ids=["no deployment of the model", "deployment without a model", "agent naming a deployment without a model"],
)
async def test_model_list_without_a_usable_deployment_is_a_bad_request(
    acompletion: bool, model_list: list[dict[str, object]]
) -> None:
    request: Final = {"model": "chat", "messages": [{"role": "user", "content": "hi"}], "model_list": model_list}

    with pytest.raises(litellm.BadRequestError):
        await _complete(acompletion, request)
