import json
from typing import Final

import pytest
import respx
from httpx import Response

import litellm
from litellm import atext_completion, text_completion

COMPLETIONS_URL: Final = (
    "https://example-resource.openai.azure.com/openai/deployments/gpt-35-turbo-instruct/completions"
)
AZURE_TEXT_CALL: Final = {
    "model": "azure_text/gpt-35-turbo-instruct",
    "prompt": "hello",
    "api_base": "https://example-resource.openai.azure.com",
    "api_version": "2024-02-01",
    "api_key": "azure-test-key",
}


@pytest.fixture
def rejected_completions_endpoint():
    return respx.post(url__startswith=COMPLETIONS_URL).mock(
        return_value=Response(
            400,
            json={"error": {"message": "bad prompt", "code": "invalid_prompt"}},
            headers={"x-request-id": "req-1"},
        )
    )


@respx.mock
def test_completion_surfaces_the_status_and_headers_of_a_rejected_request(rejected_completions_endpoint):
    with pytest.raises(litellm.BadRequestError) as rejected:
        text_completion(**AZURE_TEXT_CALL)

    assert rejected.value.status_code == 400
    assert rejected.value.litellm_response_headers["x-request-id"] == "req-1"


@respx.mock
@pytest.mark.parametrize("stream", [False, True])
async def test_acompletion_surfaces_the_status_and_headers_of_a_rejected_request(
    rejected_completions_endpoint, monkeypatch, stream: bool
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with pytest.raises(litellm.BadRequestError) as rejected:
        await atext_completion(**AZURE_TEXT_CALL, stream=stream)

    assert rejected.value.status_code == 400
    assert rejected.value.litellm_response_headers["x-request-id"] == "req-1"


@pytest.mark.respx(assert_all_called=True)
def test_azure_instruct_max_retries_zero_sends_one_request(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(url__startswith=COMPLETIONS_URL).mock(
        return_value=Response(500, json={"error": {"message": "temporary failure"}})
    )

    with pytest.raises(litellm.InternalServerError):
        text_completion(**AZURE_TEXT_CALL, max_retries=0)

    assert route.call_count == 1


_COMPLETION: Final = {
    "id": "cmpl-1",
    "object": "text_completion",
    "created": 1,
    "model": "gpt-35-turbo-instruct",
    "choices": [{"index": 0, "text": "Paris", "finish_reason": "stop", "logprobs": None}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
}
_STREAMED_COMPLETION: Final = (
    'data: {"id":"cmpl-1","object":"text_completion","created":1,"model":"gpt-35-turbo-instruct",'
    '"choices":[{"index":0,"text":"Paris","finish_reason":"stop","logprobs":null}]}\n\n'
    "data: [DONE]\n\n"
)


@respx.mock
@pytest.mark.parametrize("stream", [False, True])
def test_completion_sends_a_field_the_sdk_has_no_keyword_for_in_the_request_body(stream: bool) -> None:
    route: Final = respx.post(url__startswith=COMPLETIONS_URL).mock(
        return_value=Response(200, headers={"content-type": "text/event-stream"}, content=_STREAMED_COMPLETION)
        if stream
        else Response(200, json=_COMPLETION)
    )

    response: Final = text_completion(**AZURE_TEXT_CALL, response_format={"type": "json_object"}, stream=stream)
    text: Final = "".join(chunk.choices[0].text or "" for chunk in response) if stream else response.choices[0].text

    assert json.loads(route.calls.last.request.content)["response_format"] == {"type": "json_object"}
    assert text == "Paris"


@respx.mock
@pytest.mark.parametrize("stream", [False, True])
async def test_acompletion_sends_a_field_the_sdk_has_no_keyword_for_in_the_request_body(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx.post(url__startswith=COMPLETIONS_URL).mock(
        return_value=Response(200, headers={"content-type": "text/event-stream"}, content=_STREAMED_COMPLETION)
        if stream
        else Response(200, json=_COMPLETION)
    )

    response: Final = await atext_completion(
        **AZURE_TEXT_CALL, tools=[{"type": "function", "function": {"name": "lookup"}}], stream=stream
    )
    text: Final = (
        "".join([chunk.choices[0].text or "" async for chunk in response]) if stream else response.choices[0].text
    )

    assert json.loads(route.calls.last.request.content)["tools"][0]["function"]["name"] == "lookup"
    assert text == "Paris"
