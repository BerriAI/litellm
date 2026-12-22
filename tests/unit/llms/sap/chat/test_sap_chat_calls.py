import httpx
from typing import Final
from unittest.mock import patch, PropertyMock

import pytest
import respx

from tests.unit.llms.sap.conftest import MockAICore

mock_response = {
    "request_id": "e86a0b4e-53e3-97dc-a5f7-82e451376b23",
    "intermediate_results": {
        "templating": [{"content": "Say hello", "role": "user"}],
        "llm": {
            "id": "chatcmpl-CUB63bLTYnfO2CQR0r0rArkrbe8CH",
            "object": "chat.completion",
            "created": 1761308531,
            "model": "gpt-4o-2024-08-06",
            "system_fingerprint": "fp_4a331a0222",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello from SAP!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"completion_tokens": 7, "prompt_tokens": 3, "total_tokens": 10},
        },
    },
    "final_result": {
        "id": "chatcmpl-CUB63bLTYnfO2CQR0r0rArkrbe8CH",
        "object": "chat.completion",
        "created": 1761308531,
        "model": "gpt-4o-2024-08-06",
        "system_fingerprint": "fp_4a331a0222",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from SAP!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"completion_tokens": 7, "prompt_tokens": 3, "total_tokens": 10},
    },
}
mock_stream_response = [
    b'data: {"request_id": "a07127d3-cb74-9427-a4dc-ef9bf424fb43", "intermediate_results": {"templating": [{"content": "Hi", "role": "user"}]}, "final_result": {"id": \'\', "object": \'\', "created": 0, "model": \'\', "system_fingerprint": null, "choices": [{"index": 0, "delta": {"content": ""}}]}}\n\n',
    b'data: {"request_id": "a07127d3-cb74-9427-a4dc-ef9bf424fb43", "intermediate_results": {"llm": {"id": "chatcmpl-HelloMsg", "object": "chat.completion.chunk", "created": 1761319270, "model": "gpt-4o-2024-08-06", "system_fingerprint": "fp_HelloMsg", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}}]}}, "final_result": {"id": "chatcmpl-HelloMsg", "object": "chat.completion.chunk", "created": 1761319270, "model": "gpt-4o-2024-08-06", "system_fingerprint": "fp_HelloMsg", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "}}]}}\n\n',
    b'data: {"request_id": "a07127d3-cb74-9427-a4dc-ef9bf424fb43", "intermediate_results": {"llm": {"id": "chatcmpl-CUDtFmLex96SxakzBIzhLq2h8Axmk", "object": "chat.completion.chunk", "created": 1761319269, "model": "gpt-4o-2024-08-06", "system_fingerprint": "fp_4a331a0222", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "from SAP!"}, "finish_reason": "stop"}]}}, "final_result": {"id": "chatcmpl-CUDtFmLex96SxakzBIzhLq2h8Axmk", "object": "chat.completion.chunk", "created": 1761319269, "model": "gpt-4o-2024-08-06", "system_fingerprint": "fp_4a331a0222", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "from SAP!"}, "finish_reason": "stop"}]}}\n\n',
    b"data: [DONE]\n\n",
]


@pytest.fixture
def sap_api_response():
    return mock_response


@pytest.fixture
def sap_api_stream_response():
    return mock_response


@pytest.fixture
def fake_token_creator():
    return lambda: "Bearer FAKE_TOKEN", "https://api.ai.mock-sap.com", "fake-group"


@pytest.fixture
def fake_deployment_url():
    return "https://api.ai.mock-sap.com/v2/inference/deployments/mockid"


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_sap_chat(
    respx_mock,
    sap_api_response,
    fake_token_creator,
    fake_deployment_url,
    sync_mode,
):
    import litellm

    litellm.disable_aiohttp_transport = True
    with (
        patch(
            "litellm.llms.sap.chat.transformation.GenAIHubOrchestrationConfig.deployment_url",
            new_callable=PropertyMock,
            return_value=fake_deployment_url,
        ),
        patch(
            "litellm.llms.sap.chat.transformation.get_token_creator",
            return_value=fake_token_creator,
        ),
    ):
        model = "sap/gpt-4o"
        messages = [{"role": "user", "content": "Hello"}]
        respx_mock.post(f"{fake_deployment_url}/v2/completion").respond(
            json=sap_api_response
        )

        if sync_mode:
            response = litellm.completion(model=model, messages=messages)
        else:
            response = await litellm.acompletion(model=model, messages=messages)

        assert response.choices[0].message.content == "Hello from SAP!"
        assert response.model.startswith("gpt-4o")
        assert response.usage.total_tokens == 10


@pytest.mark.asyncio
async def test_sap_streaming(
    respx_mock,
    sap_api_stream_response,
    fake_token_creator,
    fake_deployment_url,
):
    import litellm

    litellm.disable_aiohttp_transport = True
    with (
        patch(
            "litellm.llms.sap.chat.transformation.GenAIHubOrchestrationConfig.deployment_url",
            new_callable=PropertyMock,
            return_value=fake_deployment_url,
        ),
        patch(
            "litellm.llms.sap.chat.transformation.get_token_creator",
            return_value=fake_token_creator,
        ),
    ):
        model = "sap/gpt-4o"
        messages = [{"role": "user", "content": "Hello"}]

        respx_mock.post(f"{fake_deployment_url}/v2/completion").mock(
            return_value=httpx.Response(
                200,
                content=mock_stream_response,
                headers={"Content-Type": "text/event-stream"},
            )
        )

        stream = litellm.completion(model=model, messages=messages, stream=True)

        full = ""
        for chunk in stream:
            delta = getattr(chunk.choices[0].delta, "content", None) or ""
            full += delta

        assert full == "Hello from SAP!"


@pytest.mark.asyncio
async def test_sap_chat_required_headers(
    respx_mock,
    sap_api_response,
    fake_token_creator,
    fake_deployment_url,
):
    """Test that required headers are correctly set in SAP chat requests."""
    import litellm

    # Define required headers for SAP requests
    required_headers = {
        "Authorization": "Bearer FAKE_TOKEN",
        "AI-Resource-Group": "fake-group",
        "Content-Type": "application/json",
        "AI-Client-Type": "LiteLLM",
    }

    litellm.disable_aiohttp_transport = True
    with (
        patch(
            "litellm.llms.sap.chat.transformation.GenAIHubOrchestrationConfig.deployment_url",
            new_callable=PropertyMock,
            return_value=fake_deployment_url,
        ),
        patch(
            "litellm.llms.sap.chat.transformation.get_token_creator",
            return_value=fake_token_creator,
        ),
    ):
        model = "sap/gpt-4o"
        messages = [{"role": "user", "content": "Hello"}]

        # Setup respx_mock to capture request
        route = respx_mock.post(f"{fake_deployment_url}/v2/completion")
        route.respond(json=sap_api_response)

        response = await litellm.acompletion(model=model, messages=messages)

        # Verify the response is valid
        assert response.choices[0].message.content == "Hello from SAP!"

        # Verify the request was made
        assert route.called

        # Get the request and verify all required headers are present
        request = route.calls[0].request
        for header_name, expected_value in required_headers.items():
            assert header_name in request.headers, (
                f"Required header '{header_name}' missing from request. "
                f"Found headers: {list(request.headers.keys())}"
            )
            assert request.headers[header_name] == expected_value, (
                f"Header '{header_name}' has incorrect value. "
                f"Expected: '{expected_value}', Got: '{request.headers[header_name]}'"
            )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_sap_chat_reuses_oauth_token_across_calls(
    respx_mock: respx.MockRouter, aicore: MockAICore, sap_api_response: dict[str, object], sync_mode: bool
) -> None:
    import litellm

    aicore.token.respond(json={"access_token": "mock-token", "expires_in": 43200})
    completion: Final = respx_mock.post(f"{aicore.deployment_url}/v2/completion").respond(json=sap_api_response)
    messages: Final = [{"role": "user", "content": "Hello"}]

    for _ in range(3):
        if sync_mode:
            litellm.completion(model="sap/gpt-4o", messages=messages)
        else:
            await litellm.acompletion(model="sap/gpt-4o", messages=messages)

    assert (aicore.token.call_count, completion.call_count) == (1, 3)


def test_sap_chat_replaces_a_cached_token_ai_core_rejects_within_the_same_call(
    respx_mock: respx.MockRouter, aicore: MockAICore, sap_api_response: dict[str, object]
) -> None:
    import litellm

    aicore.token.side_effect = [
        httpx.Response(200, json={"access_token": "revoked", "expires_in": 43200}),
        httpx.Response(200, json={"access_token": "fresh", "expires_in": 43200}),
    ]
    completion: Final = respx_mock.post(f"{aicore.deployment_url}/v2/completion").respond(json=sap_api_response)
    aicore.reject_token(aicore.deployments, "Bearer revoked")
    aicore.reject_token(completion, "Bearer revoked")

    response: Final = litellm.completion(model="sap/gpt-4o", messages=[{"role": "user", "content": "Hello"}])

    assert response.choices[0].message.content == "Hello from SAP!"
    assert aicore.token.call_count == 2


def test_sap_chat_fetches_a_new_token_after_the_completion_rejects_the_cached_one(
    respx_mock: respx.MockRouter, aicore: MockAICore, sap_api_response: dict[str, object]
) -> None:
    import litellm

    aicore.token.side_effect = [
        httpx.Response(200, json={"access_token": "revoked", "expires_in": 43200}),
        httpx.Response(200, json={"access_token": "fresh", "expires_in": 43200}),
    ]
    completion: Final = respx_mock.post(f"{aicore.deployment_url}/v2/completion").respond(json=sap_api_response)
    aicore.reject_token(completion, "Bearer revoked")
    messages: Final = [{"role": "user", "content": "Hello"}]

    with pytest.raises(litellm.AuthenticationError):
        litellm.completion(model="sap/gpt-4o", messages=messages)
    response: Final = litellm.completion(model="sap/gpt-4o", messages=messages)

    assert response.choices[0].message.content == "Hello from SAP!"
    assert aicore.token.call_count == 2


def test_sap_chat_without_an_orchestration_deployment_names_the_missing_deployment(aicore: MockAICore) -> None:
    import litellm

    aicore.token.respond(json={"access_token": "mock-token", "expires_in": 43200})
    aicore.deployments.respond(json={"resources": []})

    with pytest.raises(litellm.NotFoundError, match="No orchestration deployment was found"):
        litellm.completion(model="sap/gpt-4o", messages=[{"role": "user", "content": "Hello"}])


def test_sap_chat_reports_a_failed_deployment_lookup_as_the_ai_core_error(aicore: MockAICore) -> None:
    import litellm

    aicore.token.respond(json={"access_token": "mock-token", "expires_in": 43200})
    aicore.deployments.respond(503, json={"error": {"message": "AI Core is unavailable"}})

    with pytest.raises(litellm.ServiceUnavailableError, match="AI Core is unavailable"):
        litellm.completion(model="sap/gpt-4o", messages=[{"role": "user", "content": "Hello"}])


def test_sap_chat_reports_a_failed_configuration_lookup_when_no_deployment_is_usable(aicore: MockAICore) -> None:
    import litellm

    aicore.token.respond(json={"access_token": "mock-token", "expires_in": 43200})
    aicore.configuration.respond(503, json={"error": {"message": "AI Core is unavailable"}})

    with pytest.raises(litellm.ServiceUnavailableError, match="AI Core is unavailable"):
        litellm.completion(model="sap/gpt-4o", messages=[{"role": "user", "content": "Hello"}])


def test_sap_chat_reports_the_server_failure_when_configuration_lookups_fail_differently(
    respx_mock: respx.MockRouter, aicore: MockAICore
) -> None:
    import litellm

    base_url: Final = aicore.deployment_url.removesuffix("/inference/deployments/orchestration")
    aicore.token.respond(json={"access_token": "mock-token", "expires_in": 43200})
    aicore.deployments.respond(
        json={
            "resources": [
                {
                    "configurationId": configuration_id,
                    "scenarioId": "orchestration",
                    "deploymentUrl": aicore.deployment_url,
                    "createdAt": "2026-01-01T00:00:00Z",
                }
                for configuration_id in ("deleted-config", "orchestration-config")
            ]
        }
    )
    respx_mock.get(f"{base_url}/lm/configurations/deleted-config").respond(
        404, json={"error": {"message": "Configuration not found"}}
    )
    aicore.configuration.respond(503, json={"error": {"message": "AI Core is unavailable"}})

    with pytest.raises(litellm.ServiceUnavailableError, match="AI Core is unavailable"):
        litellm.completion(model="sap/gpt-4o", messages=[{"role": "user", "content": "Hello"}])
