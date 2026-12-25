from typing import Final

import httpx
import pytest
import respx

import litellm
from tests.unit.proxy.conftest import httpx_transport

pytestmark: Final = pytest.mark.usefixtures(httpx_transport.__name__)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_responses_model_format_rejection_is_a_bad_request(stream: bool) -> None:
    message: Final = "Model kimi-k3 is not supported for format openai"
    error: Final = {"type": "error", "error": {"type": "ModelError", "message": message}}
    with respx.mock() as upstream:
        upstream.post("https://provider.example/v1/responses").return_value = httpx.Response(401, json=error)
        with pytest.raises(litellm.BadRequestError) as exc:
            await litellm.aresponses(
                model="openai/kimi-k3",
                input="hello",
                api_base="https://provider.example/v1",
                api_key="unused",
                stream=stream,
                num_retries=0,
            )
    assert exc.value.status_code == 400
    assert f"ModelError: {message}" in str(exc.value)
    assert "use_chat_completions_api" in str(exc.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_type", "message"),
    [
        ("invalid_api_key", "Model kimi-k3 is not supported for format openai"),
        ("ModelError", "Invalid API key"),
        ("ModelError", "Model kimi-k3 is not supported for format anthropic"),
        ("ModelError", "Model kimi-k3 is not supported for this account"),
    ],
)
async def test_responses_other_unauthorized_errors_keep_authentication_error(error_type: str, message: str) -> None:
    with respx.mock() as upstream:
        upstream.post("https://provider.example/v1/responses").return_value = httpx.Response(
            401, json={"error": {"type": error_type, "message": message}}
        )
        with pytest.raises(litellm.AuthenticationError):
            await litellm.aresponses(
                model="openai/kimi-k3",
                input="hello",
                api_base="https://provider.example/v1",
                api_key="unused",
                num_retries=0,
            )


@pytest.mark.asyncio
async def test_format_rejection_does_not_cool_down_chat_on_the_same_deployment() -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat-only",
                "litellm_params": {
                    "model": "openai/kimi-k3",
                    "api_base": "https://provider.example/v1",
                    "api_key": "unused",
                },
            }
        ],
        num_retries=0,
    )
    with respx.mock() as upstream:
        upstream.post("https://provider.example/v1/responses").return_value = httpx.Response(
            401, json={"error": {"type": "ModelError", "message": "Model kimi-k3 is not supported for format openai"}}
        )
        chat: Final = upstream.post("https://provider.example/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": "kimi-k3",
                    "created": 1750000000,
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}
                    ],
                },
            )
        )
        with pytest.raises(litellm.BadRequestError):
            await router.aresponses(model="chat-only", input="hello")
        assert not chat.called
        await router.acompletion(model="chat-only", messages=[{"role": "user", "content": "hello"}])
        assert chat.call_count == 1
