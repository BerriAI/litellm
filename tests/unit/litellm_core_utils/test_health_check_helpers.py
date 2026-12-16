"""Test health check helper functions"""

import json
import socket
import struct
import zlib
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.encoders import jsonable_encoder
import responses
import respx

import litellm
from litellm.constants import LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME
from litellm.litellm_core_utils.health_check_helpers import (
    IMAGE_EDIT_HEALTH_CHECK_PROMPT,
    WILDCARD_HEALTH_CHECK_MODE_MODEL_COUNT,
    HealthCheckHelpers,
    default_health_check_mode,
    native_health_check_mode,
    wildcard_health_check_models,
)
from litellm.llms.gemini.empty_image_response import ImageRefusalError, UnservedImageError
from litellm.main import ahealth_check
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.health_check import resolve_health_check_mode, update_litellm_params_for_health_check
from litellm.types.llms.base import HiddenParams
from litellm.types.utils import (
    LIST_BATCHES_SUPPORTED_PROVIDERS,
    AdminApiKeySecretReference,
    TextChoices,
    TextCompletionResponse,
    Usage,
)
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec, recording_service


def _png_chunks(png: bytes, offset: int = 8) -> tuple[tuple[bytes, bytes], ...]:
    if offset >= len(png):
        return ()
    (length,) = struct.unpack(">I", png[offset : offset + 4])
    chunk = (png[offset + 4 : offset + 8], png[offset + 8 : offset + 8 + length])
    return (chunk, *_png_chunks(png, offset + 12 + length))


def _distinct_rgb_colors(png: bytes) -> set[bytes]:
    width = int.from_bytes(png[16:20], "big")
    raw = zlib.decompress(b"".join(data for tag, data in _png_chunks(png) if tag == b"IDAT"))
    row_size = 1 + width * 3
    rows = tuple(raw[i : i + row_size] for i in range(0, len(raw), row_size))
    assert all(row[0] == 0 for row in rows)
    return {bytes(row[i : i + 3]) for row in rows for i in range(1, row_size, 3)}


@pytest.mark.asyncio
async def test_image_edit_health_check_handler_uses_descriptive_prompt_and_multicolor_png():
    model_params = {"model": "openai/gpt-image-1", "api_key": "sk-test"}
    mode_handlers = HealthCheckHelpers.get_mode_handlers(
        model="gpt-image-1",
        custom_llm_provider="openai",
        model_params=model_params,
    )

    assert "image_edit" in mode_handlers

    with patch(  # test-quality-ok: the public health-check path has no dependency injection seam
        "litellm.aimage_edit", new_callable=AsyncMock, return_value={}
    ) as mock_aimage_edit:
        await mode_handlers["image_edit"]()
        await HealthCheckHelpers.get_mode_handlers(
            model="gpt-image-1",
            custom_llm_provider="openai",
            model_params=model_params,
            prompt="test from litellm",
        )["image_edit"]()

    assert mock_aimage_edit.call_count == 2
    for handler_call in mock_aimage_edit.call_args_list:
        assert handler_call.kwargs["model"] == "openai/gpt-image-1"
        assert handler_call.kwargs["prompt"] == IMAGE_EDIT_HEALTH_CHECK_PROMPT
    image = mock_aimage_edit.call_args_list[0].kwargs["image"]
    assert isinstance(image, bytes)
    assert image.startswith(b"\x89PNG")
    assert int.from_bytes(image[16:20], "big") == 512
    assert int.from_bytes(image[20:24], "big") == 512
    assert len(_distinct_rgb_colors(image)) >= 2


@pytest.mark.asyncio
async def test_ahealth_check_image_edit_treats_content_policy_violation_as_healthy():
    moderation_error = litellm.ContentPolicyViolationError(
        message="Your request was rejected as a result of our safety system.",
        model="gpt-image-1",
        llm_provider="openai",
    )
    with patch(  # test-quality-ok: the public health-check path has no dependency injection seam
        "litellm.aimage_edit", new_callable=AsyncMock, side_effect=moderation_error
    ):
        result = await ahealth_check(
            {"model": "gpt-image-1", "api_key": "sk-test"},
            mode="image_edit",
        )

    assert "error" not in result


@pytest.mark.asyncio
async def test_ahealth_check_image_edit_treats_moderation_blocked_code_as_healthy():
    moderation_blocked = litellm.BadRequestError(
        message=(
            '{"error": {"code": "moderation_blocked", "message": "Your request was blocked", '
            '"moderation_stage": "output", "type": "invalid_request_error"}}'
        ),
        model="gpt-image-1",
        llm_provider="openai",
    )
    with patch(  # test-quality-ok: the public health-check path has no dependency injection seam
        "litellm.aimage_edit", new_callable=AsyncMock, side_effect=moderation_blocked
    ):
        result = await ahealth_check(
            {"model": "gpt-image-1", "api_key": "sk-test"},
            mode="image_edit",
        )

    assert "error" not in result


@pytest.mark.asyncio
async def test_ahealth_check_image_edit_still_fails_on_non_moderation_errors():
    auth_error = litellm.AuthenticationError(
        message="Incorrect API key provided",
        llm_provider="openai",
        model="gpt-image-1",
    )
    with patch(  # test-quality-ok: the public health-check path has no dependency injection seam
        "litellm.aimage_edit", new_callable=AsyncMock, side_effect=auth_error
    ):
        result = await ahealth_check(
            {"model": "gpt-image-1", "api_key": "sk-bad"},
            mode="image_edit",
        )

    assert "error" in result


def _gemini_no_image_answer() -> httpx.Response:
    return httpx.Response(422, request=httpx.Request("POST", "https://generativelanguage.googleapis.com"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("probe_error", "healthy"),
    (
        pytest.param(
            ImageRefusalError(
                message="Gemini refused to return an image, finishReason=IMAGE_SAFETY",
                model="gemini-3.1-flash-image",
                llm_provider="gemini",
                response=_gemini_no_image_answer(),
                provider_specific_fields={"finish_reason": "IMAGE_SAFETY"},
                billed_answer=None,
            ),
            True,
            id="refused",
        ),
        pytest.param(
            litellm.ContentPolicyViolationError(
                message="content_policy_violation",
                model="dall-e-3",
                llm_provider="openai",
            ),
            False,
            id="provider-content-policy-error",
        ),
        pytest.param(
            UnservedImageError(
                message="Gemini returned no image, finishReason=STOP",
                model="gemini-3.1-flash-image",
                llm_provider="gemini",
                response=_gemini_no_image_answer(),
                billed_answer=litellm.ImageResponse(),
            ),
            True,
            id="answered-without-an-image",
        ),
        pytest.param(
            litellm.UnprocessableEntityError(
                message="request body failed validation",
                model="gemini-3.1-flash-image",
                llm_provider="gemini",
                response=_gemini_no_image_answer(),
            ),
            False,
            id="rejected-request",
        ),
    ),
)
async def test_ahealth_check_image_generation_counts_a_model_answer_without_an_image_as_healthy(
    probe_error: Exception, healthy: bool
) -> None:
    with patch(  # test-quality-ok: the public health-check path has no dependency injection seam
        "litellm.aimage_generation", new_callable=AsyncMock, side_effect=probe_error
    ):
        result = await ahealth_check(
            {"model": "gemini/gemini-3.1-flash-image", "api_key": "test-key"},
            mode="image_generation",
            prompt="test from litellm",
        )

    assert ("error" not in result) is healthy


@pytest.mark.asyncio
async def test_ahealth_check_image_edit_keeps_a_content_policy_block_healthy() -> None:
    blocked: Final = litellm.ContentPolicyViolationError(
        message="moderation_blocked",
        model="gpt-image-1",
        llm_provider="openai",
    )
    with patch(  # test-quality-ok: the public health-check path has no dependency injection seam
        "litellm.aimage_edit", new_callable=AsyncMock, side_effect=blocked
    ):
        result = await ahealth_check({"model": "gpt-image-1", "api_key": "sk-test"}, mode="image_edit")

    assert "error" not in result


@pytest.mark.asyncio
async def test_ahealth_check_supports_image_edit_mode():
    with patch(  # test-quality-ok: the public health-check path has no dependency injection seam
        "litellm.aimage_edit", new_callable=AsyncMock, return_value={}
    ):
        result = await ahealth_check(
            {"model": "gpt-image-1", "api_key": "sk-test"},
            mode="image_edit",
        )

    assert "error" not in result
    assert "Mode image_edit not supported" not in str(result)


@pytest.mark.asyncio
async def test_ahealth_check_completion_includes_headers_from_hidden_params_model() -> None:
    response: Final = TextCompletionResponse(
        id="cmpl-test",
        object="text_completion",
        created=1,
        model="gpt-3.5-turbo-instruct",
        choices=[TextChoices(text="hello", index=0, logprobs=None, finish_reason="stop")],
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )
    response.hidden_params = HiddenParams(headers={"x-ratelimit-remaining-requests": "5"})

    with patch("litellm.atext_completion", new_callable=AsyncMock, return_value=response) as mock_atext_completion:
        result: Final = await ahealth_check(
            {"model": "gpt-3.5-turbo-instruct", "api_key": "sk-test"},
            mode="completion",
        )

    mock_atext_completion.assert_awaited_once()
    assert result == {"x-ratelimit-remaining-requests": "5"}


def test_update_model_params_with_health_check_tracking_information():
    """Test update_model_params_with_health_check_tracking_information adds required tracking info."""
    initial_model_params = {"model": "gpt-3.5-turbo", "api_key": "test_key"}

    with patch(
        "litellm.proxy._types.UserAPIKeyAuth.get_litellm_internal_health_check_user_api_key_auth"
    ) as mock_get_auth:
        mock_auth = MagicMock()
        mock_get_auth.return_value = mock_auth

        with patch(
            "litellm.proxy.litellm_pre_call_utils.LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata"
        ) as mock_add_auth:
            mock_add_auth.return_value = {
                **initial_model_params,
                "litellm_metadata": {
                    "tags": [LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME],
                    "user_api_key_auth": mock_auth,
                },
            }

            result = HealthCheckHelpers.update_model_params_with_health_check_tracking_information(initial_model_params)

            # Verify that litellm_metadata was added
            assert "litellm_metadata" in result
            assert result["litellm_metadata"]["tags"] == [LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME]

            # Verify the auth setup was called
            mock_add_auth.assert_called_once()
            call_args = mock_add_auth.call_args
            assert call_args[1]["user_api_key_dict"] == mock_auth
            assert call_args[1]["_metadata_variable_name"] == "litellm_metadata"


def test_get_metadata_for_health_check_call():
    """Test _get_metadata_for_health_check_call returns correct metadata structure."""
    result = HealthCheckHelpers._get_metadata_for_health_check_call()

    expected_metadata = {
        "tags": [LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME],
    }

    assert result == expected_metadata
    assert isinstance(result["tags"], list)
    assert len(result["tags"]) == 1
    assert result["tags"][0] == LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME


def test_get_litellm_internal_health_check_user_api_key_auth():
    """Test get_litellm_internal_health_check_user_api_key_auth returns properly configured UserAPIKeyAuth object."""
    result = UserAPIKeyAuth.get_litellm_internal_health_check_user_api_key_auth()

    # Verify the returned object is of correct type
    assert isinstance(result, UserAPIKeyAuth)

    # Verify all fields are set to the expected constant value
    assert result.api_key == LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME
    assert result.team_id == LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME
    assert result.key_alias == LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME
    assert result.team_alias == LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME


@pytest.mark.asyncio
async def test_ahealth_check_failure_masks_raw_request_headers():
    """
    Security test: Verify that when ahealth_check() fails, the raw_request_headers
    in raw_request_typed_dict are properly masked to prevent API key leaks.

    This tests the fix for the security vulnerability where Authorization headers
    were being exposed in health check error responses.
    """
    test_api_key = "dapi-test-key-1234567890abcdef"
    test_headers = {
        "Authorization": f"Bearer {test_api_key}",
        "Content-Type": "application/json",
    }

    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        api_base = f"http://127.0.0.1:{reserved.getsockname()[1]}/"

        response = await ahealth_check(
            model_params={
                "model": "databricks/dbrx-instruct",
                "api_base": api_base,
                "api_key": test_api_key,
                "headers": test_headers,
            },
            mode="chat",
        )

    assert "error" in response
    assert "raw_request_typed_dict" in response

    raw_request_dict = response["raw_request_typed_dict"]
    assert raw_request_dict is not None
    assert isinstance(raw_request_dict, dict)
    assert "raw_request_headers" in raw_request_dict

    headers = raw_request_dict["raw_request_headers"]
    assert headers is not None

    assert "Authorization" in headers
    auth_header = headers["Authorization"]
    assert auth_header != f"Bearer {test_api_key}", "Authorization header must be masked"
    assert auth_header != test_api_key, "API key must not appear in Authorization header"
    assert "*" in auth_header or len(auth_header) < len(f"Bearer {test_api_key}"), (
        f"Authorization header should be masked but got: {auth_header}"
    )

    assert headers["Content-Type"] == "application/json"


@pytest.mark.asyncio
async def test_batch_health_check_bridges_metadata_into_logging_obj():
    """_batch_health_check must call update_from_kwargs on the pre-injected
    logging object so callbacks receive identity/tracking fields in
    model_call_details["litellm_params"]["metadata"]."""
    mock_logging_obj = MagicMock()
    mock_logging_obj.update_from_kwargs = MagicMock()

    litellm_metadata = {
        "tags": [LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME],
        "user_api_key_alias": "health-check-key",
    }

    filtered_model_params = {
        "model": "openai/gpt-4",
        "api_base": "https://api.openai.com",
        "litellm_logging_obj": mock_logging_obj,
        "litellm_metadata": litellm_metadata,
    }

    with patch("litellm.alist_batches", new_callable=AsyncMock, return_value={}):
        await HealthCheckHelpers._batch_health_check(
            custom_llm_provider="openai",
            model_params={"model": "openai/gpt-4"},
            filtered_model_params=filtered_model_params,
        )

    mock_logging_obj.update_from_kwargs.assert_called_once()
    call_kwargs = mock_logging_obj.update_from_kwargs.call_args[1]
    assert call_kwargs["model"] == "openai/gpt-4"
    assert call_kwargs["kwargs"] is filtered_model_params
    assert call_kwargs["litellm_params"] == {"api_base": "https://api.openai.com"}


@pytest.mark.asyncio
async def test_batch_health_check_omits_api_base_when_absent():
    """api_base must not appear in litellm_params when the provider resolves
    it implicitly (bedrock, vertex, gemini)."""
    mock_logging_obj = MagicMock()
    mock_logging_obj.update_from_kwargs = MagicMock()

    litellm_metadata = {"tags": [LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME]}

    filtered_model_params = {
        "model": "bedrock/anthropic.claude-v2",
        "litellm_logging_obj": mock_logging_obj,
        "litellm_metadata": litellm_metadata,
    }

    with patch("litellm.acompletion", new_callable=AsyncMock, return_value={}):
        await HealthCheckHelpers._batch_health_check(
            custom_llm_provider="bedrock",
            model_params={"model": "bedrock/anthropic.claude-v2"},
            filtered_model_params=filtered_model_params,
        )

    call_kwargs = mock_logging_obj.update_from_kwargs.call_args[1]
    assert call_kwargs["litellm_params"] is None


@pytest.mark.asyncio
async def test_batch_health_check_skips_bridge_when_no_logging_obj():
    """When litellm_logging_obj is absent, dispatch still proceeds."""
    litellm_metadata = {"tags": [LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME]}

    filtered_model_params = {
        "model": "openai/gpt-4",
        "litellm_metadata": litellm_metadata,
    }

    with patch("litellm.alist_batches", new_callable=AsyncMock, return_value={}) as mock_alist:
        await HealthCheckHelpers._batch_health_check(
            custom_llm_provider="openai",
            model_params={"model": "openai/gpt-4"},
            filtered_model_params=filtered_model_params,
        )
        mock_alist.assert_called_once()


@pytest.mark.asyncio
async def test_batch_health_check_uses_alist_batches_for_supported_providers():
    """Providers in LIST_BATCHES_SUPPORTED_PROVIDERS dispatch to alist_batches."""
    mock_logging_obj = MagicMock()
    mock_logging_obj.update_from_kwargs = MagicMock()

    litellm_metadata = {"tags": [LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME]}

    for provider in LIST_BATCHES_SUPPORTED_PROVIDERS:
        filtered_model_params = {
            "model": f"{provider}/some-model",
            "litellm_logging_obj": mock_logging_obj,
            "litellm_metadata": litellm_metadata,
        }

        with patch("litellm.alist_batches", new_callable=AsyncMock, return_value={}) as mock_alist:
            await HealthCheckHelpers._batch_health_check(
                custom_llm_provider=provider,
                model_params={"model": f"{provider}/some-model"},
                filtered_model_params=filtered_model_params,
            )
            mock_alist.assert_called_once()


@pytest.mark.asyncio
async def test_batch_health_check_hands_the_resolved_provider_to_alist_batches():
    filtered_model_params: Final = {
        "model": "xai/grok-4.3",
        "api_key": "sk-test",
        "litellm_metadata": {"tags": [LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME]},
    }

    with patch("litellm.alist_batches", new_callable=AsyncMock, return_value={}) as mock_alist:
        await HealthCheckHelpers._batch_health_check(
            custom_llm_provider="xai",
            model_params={**filtered_model_params, "messages": []},
            filtered_model_params=filtered_model_params,
        )

    assert mock_alist.call_args.kwargs["custom_llm_provider"] == "xai"
    assert mock_alist.call_args.kwargs["model"] == "xai/grok-4.3"
    assert mock_alist.call_args.kwargs["api_key"] == "sk-test"


@pytest.mark.asyncio
async def test_batch_health_check_falls_back_to_acompletion_for_unsupported():
    """Providers not in LIST_BATCHES_SUPPORTED_PROVIDERS fall back to acompletion."""
    mock_logging_obj = MagicMock()
    mock_logging_obj.update_from_kwargs = MagicMock()

    litellm_metadata = {"tags": [LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME]}

    filtered_model_params = {
        "model": "bedrock/anthropic.claude-v2",
        "litellm_logging_obj": mock_logging_obj,
        "litellm_metadata": litellm_metadata,
    }

    model_params = {"model": "bedrock/anthropic.claude-v2", "messages": []}

    with (
        patch("litellm.alist_batches", new_callable=AsyncMock) as mock_alist,
        patch("litellm.acompletion", new_callable=AsyncMock, return_value={}) as mock_acompletion,
    ):
        await HealthCheckHelpers._batch_health_check(
            custom_llm_provider="bedrock",
            model_params=model_params,
            filtered_model_params=filtered_model_params,
        )
        mock_alist.assert_not_called()
        mock_acompletion.assert_called_once_with(**model_params)


class _FakeWebsocketConnect:
    def __init__(self, calls, url, **kwargs):
        calls.append({"url": url, **kwargs})

    async def __aenter__(self):
        return self

    async def send(self, message):
        return None

    async def recv(self):
        return '{"setupComplete": {}}'

    async def __aexit__(self, exc_type, exc, tb):
        return False


@pytest.mark.asyncio
async def test_realtime_health_check_uses_model_level_vertex_params():
    """Regression test: realtime health checks must resolve vertex_credentials,
    vertex_project, and vertex_location from the model row's params instead of
    falling back to process-global VERTEXAI_* settings."""
    import litellm
    from litellm.realtime_api import main as realtime_main

    fake_vertex_base = MagicMock()
    fake_vertex_base.get_vertex_region = MagicMock(return_value="us-central1")
    fake_vertex_base.ensure_access_token_async = AsyncMock(return_value=("model-level-token", "model-level-project"))
    connect_calls = []

    with (
        patch.object(realtime_main, "vertex_llm_base", fake_vertex_base),
        patch(
            "websockets.connect",
            lambda url, **kwargs: _FakeWebsocketConnect(connect_calls, url, **kwargs),
        ),
        patch.object(
            HealthCheckHelpers,
            "update_model_params_with_health_check_tracking_information",
            staticmethod(lambda model_params: model_params),
        ),
    ):
        result = await litellm.ahealth_check(
            model_params={
                "model": "vertex_ai/gemini-live-2.5-flash-native-audio",
                "vertex_credentials": '{"type":"service_account"}',
                "vertex_project": "model-level-project",
                "vertex_location": "us-central1",
            },
            mode="realtime",
        )

    assert result == {}
    fake_vertex_base.get_vertex_region.assert_called_once_with(
        vertex_region="us-central1", model="gemini-live-2.5-flash-native-audio"
    )
    fake_vertex_base.ensure_access_token_async.assert_called_once_with(
        credentials='{"type":"service_account"}',
        project_id="model-level-project",
        custom_llm_provider="vertex_ai",
    )
    assert connect_calls[0]["url"] == (
        "wss://us-central1-aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
    )
    assert connect_calls[0]["additional_headers"] == {
        "Authorization": "Bearer model-level-token",
        "x-goog-user-project": "model-level-project",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, custom_llm_provider, expected_document_type, expected_uri_prefix",
    [
        ("mistral/mistral-ocr-latest", "mistral", "document_url", "data:application/pdf;base64,"),
        ("azure_ai/mistral-document-ai-2512", "azure_ai", "document_url", "data:application/pdf;base64,"),
        ("cohere/parse-v5.0", "cohere", "image_url", "data:image/png;base64,"),
        ("azure_ai/Cohere-parse-v5", "azure_ai", "image_url", "data:image/png;base64,"),
    ],
)
async def test_ocr_health_check_sends_the_document_kind_the_provider_config_accepts(
    model, custom_llm_provider, expected_document_type, expected_uri_prefix
):
    handlers = HealthCheckHelpers.get_mode_handlers(
        model=model,
        custom_llm_provider=custom_llm_provider,
        model_params={"model": model, "api_key": "sk-test"},
    )

    with patch(  # test-quality-ok: the public health-check path has no dependency injection seam
        "litellm.aocr", new_callable=AsyncMock, return_value={}
    ) as mock_aocr:
        await handlers["ocr"]()

    document = mock_aocr.call_args.kwargs["document"]
    assert document["type"] == expected_document_type
    assert document[expected_document_type].startswith(expected_uri_prefix)


async def test_realtime_health_check_azure_ad_params_drop_reserved_keys():
    from litellm.realtime_api import main as realtime_main

    seen = []
    with patch.object(realtime_main, "get_azure_ad_token", lambda params: seen.append(params) or "ad-token"):
        headers = await realtime_main._realtime_health_check_auth_headers(
            "azure",
            None,
            MappingProxyType({"api_base": "https://x.openai.azure.com", "self": 1, "params": 2, "__class__": 3}),
        )

    assert dict(headers) == {"Authorization": "Bearer ad-token"}
    assert seen[0].api_base == "https://x.openai.azure.com"
    assert seen[0].model_extra == {}


def test_ocr_health_check_document_uses_the_native_binding():
    from litellm.litellm_core_utils.health_check_helpers import (
        _ocr_health_check_document,  # pyright: ignore[reportPrivateUsage]  # tests the health-check wiring
    )
    from litellm.rust_bridge.ocr.entrypoints import NATIVE_OCR_HEALTH_CHECK_DOCUMENT

    document: Final = {
        "type": "image_url",
        "image_url": "data:image/png;base64,iVBORw0KGgo=",
    }
    NATIVE_OCR_HEALTH_CHECK_DOCUMENT.override(lambda model, provider: document)
    try:
        assert _ocr_health_check_document(model="mistral/mistral-ocr-latest", custom_llm_provider="mistral") is document
    finally:
        NATIVE_OCR_HEALTH_CHECK_DOCUMENT.reset()


def test_ocr_health_check_document_raises_without_the_extension():
    from litellm.litellm_core_utils.health_check_helpers import (
        _ocr_health_check_document,  # pyright: ignore[reportPrivateUsage]  # tests the health-check wiring
    )
    from litellm.rust_bridge import runtime
    from litellm.rust_bridge.ocr.entrypoints import NATIVE_OCR_HEALTH_CHECK_DOCUMENT

    NATIVE_OCR_HEALTH_CHECK_DOCUMENT.override(None)
    try:
        with pytest.raises(runtime.NoPythonImplementationError):
            _ocr_health_check_document(model="mistral/mistral-ocr-latest", custom_llm_provider="mistral")
    finally:
        NATIVE_OCR_HEALTH_CHECK_DOCUMENT.reset()


@pytest.mark.parametrize(
    ("model", "upstream_url"),
    (
        ("perplexity/pplx-decider-v1-27b", "https://api.perplexity.ai/v1/decisions"),
        ("cloudflare/clef", "https://api.cloudflare.com/client/v4/accounts/acct-1/ai/run/@cf/cloudflare/clef"),
    ),
)
async def test_ahealth_check_probes_decisions_models_through_the_decisions_api(
    model: str,
    upstream_url: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-1")
    monkeypatch.delenv("CLOUDFLARE_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(upstream_url).respond(
        json={
            "model": model,
            "answers": {"reachable": {"type": "noul", "noul": 1.0}},
            "usage": {"input_tokens": 12, "output_tokens": 1},
        }
    )

    result: Final = await ahealth_check({"model": model, "api_key": "sk-test"}, mode=None)

    assert "error" not in result, result
    assert upstream.called
    sent: Final = json.loads(upstream.calls[0].request.content)
    assert sent["state"] == "health check"
    assert sent["questions"]["reachable"]["type"] == "noul"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("decisions", "evaluation"), ids=("decisions", "legacy-evaluation"))
async def test_ahealth_check_decisions_uses_configured_probe_state_and_questions(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(
        json={
            "model": "perplexity/pplx-decider-v1-27b",
            "answers": {"ok": {"type": "noul", "noul": 1.0}},
            "usage": {"input_tokens": 12, "output_tokens": 1},
        }
    )

    result: Final = await ahealth_check(
        {
            "model": "perplexity/pplx-decider-v1-27b",
            "api_key": "sk-test",
            "state": "custom probe",
            "questions": {"ok": {"type": "noul", "instructions": "Is it ok?"}},
        },
        mode=mode,
    )

    assert "error" not in result, result
    assert upstream.called
    sent: Final = json.loads(upstream.calls[0].request.content)
    assert sent["state"] == "custom probe"
    assert set(sent["questions"]) == {"ok"}


@pytest.mark.asyncio
async def test_ahealth_check_probes_strands_through_decisions_without_mode(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("STRANDS_DECIDER_API_KEY", raising=False)
    monkeypatch.delenv("STRANDS_DECIDER_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("http://strands.local:8080/v1/systemone").respond(
        json={
            "model": "strands-decider-2B-hobson-v19",
            "answers": {"reachable": {"type": "noul", "noul": 1.0}},
            "usage": {"input_tokens": 12, "output_tokens": 1},
        }
    )

    result: Final = await ahealth_check(
        {
            "model": "strands_decider/strands-decider-2B-hobson-v19",
            "api_base": "http://strands.local:8080",
        },
        mode=None,
    )

    assert "error" not in result, result
    assert upstream.called
    assert "authorization" not in upstream.calls[0].request.headers


@pytest.mark.asyncio
async def test_ahealth_check_probes_hosted_vllm_with_a_choice_question(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("http://vllm.local:8000/v1/systemone").respond(
        json={
            "model": "Qwen/Qwen3-0.6B",
            "answers": {
                "reachable": {
                    "type": "choice",
                    "choice": "yes",
                    "confidence": 1.0,
                    "probabilities": {"yes": 1.0, "no": 0.0},
                }
            },
            "usage": {"input_tokens": 12, "output_tokens": 1},
        }
    )

    result: Final = await ahealth_check(
        {
            "model": "hosted_vllm/Qwen/Qwen3-0.6B",
            "api_base": "http://vllm.local:8000",
        },
        mode="evaluation",
    )

    assert "error" not in result, result
    assert upstream.called
    sent: Final = json.loads(upstream.calls[0].request.content)
    assert sent["questions"] == {
        "reachable": {
            "type": "choice",
            "instructions": "Is the service reachable?",
            "criteria": {"yes": None, "no": None},
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ("ollama", "ollama_chat"))
async def test_ahealth_check_probes_ollama_decisions_with_one_noul_question_without_auth(
    provider: str, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("http://ollama.local:11434/v1/systemone").respond(
        json={
            "model": "d3:4b",
            "answers": {"reachable": {"type": "noul", "noul": 1.0}},
            "usage": {"input_tokens": 12, "output_tokens": 1},
        }
    )

    result: Final = await ahealth_check(
        {"model": f"{provider}/d3:4b", "api_base": "http://ollama.local:11434"}, mode="decisions"
    )

    assert "error" not in result, result
    assert upstream.call_count == 1
    assert "authorization" not in upstream.calls.last.request.headers
    assert json.loads(upstream.calls.last.request.content) == {
        "model": "d3:4b",
        "state": "health check",
        "questions": {"reachable": {"type": "noul", "instructions": "Is the service reachable?"}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("evaluation", "decisions"))
async def test_ahealth_check_keeps_the_noul_probe_for_other_decisions_providers(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    mode: Literal["evaluation", "decisions"],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.typesafe.ai/v1/systemone").respond(
        json={
            "model": "jev-1.13",
            "answers": {"reachable": {"type": "noul", "noul": 1.0}},
            "usage": {"input_tokens": 12, "output_tokens": 1},
        }
    )

    result: Final = await ahealth_check(
        {
            "model": "typesafe/jev-1.13",
            "api_key": "sk-test",
        },
        mode=mode,
    )

    assert "error" not in result, result
    assert upstream.called
    sent: Final = json.loads(upstream.calls[0].request.content)
    assert sent["questions"] == {"reachable": {"type": "noul", "instructions": "Is the service reachable?"}}


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "expected"),
    (
        ("anthropic.claude-haiku-4-5", "bedrock_mantle", "anthropic_messages"),
        ("Anthropic.Claude-Opus-5-5", "bedrock_mantle", "anthropic_messages"),
        ("openai.gpt-oss-120b", "bedrock_mantle", None),
        ("us.anthropic.claude-haiku-4-5-20251001-v1:0", "bedrock", None),
        ("claude-haiku-4-5", "anthropic", None),
        ("anthropic.claude-haiku-4-5", None, None),
        ("stt-rt-v5", "soniox", "realtime"),
        ("stt-rt-preview", "soniox", "realtime"),
        ("stt-async-v5", "soniox", None),
    ),
)
def test_native_health_check_mode_routes_mantle_claude_to_messages_and_soniox_realtime_models_to_realtime(
    model: str, custom_llm_provider: str | None, expected: str | None
) -> None:
    assert native_health_check_mode(model=model, custom_llm_provider=custom_llm_provider) == expected


@pytest.mark.parametrize(
    ("requested_model", "model", "expected"),
    (
        ("elevenlabs/scribe_v2_realtime", "scribe_v2_realtime", "realtime"),
        ("elevenlabs/scribe_v2_realtime", "elevenlabs/scribe_v2_realtime", "realtime"),
        ("elevenlabs/scribe_v9_realtime", "scribe_v9_realtime", "realtime"),
        ("elevenlabs/scribe_v2", "scribe_v2", "audio_transcription"),
        ("elevenlabs/eleven_v3", "eleven_v3", "audio_speech"),
    ),
)
def test_elevenlabs_health_checks_use_the_websocket_for_models_the_cost_map_lists_as_realtime(
    requested_model: str, model: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            "elevenlabs/scribe_v2_realtime": {"mode": "audio_transcription", "supported_endpoints": ["/v1/realtime"]},
            "elevenlabs/scribe_v9_realtime": {"mode": "audio_transcription", "supported_endpoints": ["/v1/realtime"]},
            "elevenlabs/scribe_v2": {"mode": "audio_transcription", "supported_endpoints": ["/v1/audio/transcriptions"]},
            "elevenlabs/eleven_v3": {"mode": "audio_speech"},
        },
    )

    assert (
        default_health_check_mode(requested_model=requested_model, model=model, custom_llm_provider="elevenlabs")
        == expected
    )


def test_default_health_check_mode_prefers_the_native_surface_over_the_cost_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_cost", {"anthropic.claude-haiku-4-5": {"mode": "chat"}})

    assert (
        default_health_check_mode(
            requested_model="bedrock_mantle/anthropic.claude-haiku-4-5",
            model="anthropic.claude-haiku-4-5",
            custom_llm_provider="bedrock_mantle",
        )
        == "anthropic_messages"
    )


@pytest.mark.parametrize(
    ("model_cost", "expected"),
    (
        ({"bedrock_mantle/openai.gpt-oss-120b": {"mode": "responses"}}, "responses"),
        ({"openai.gpt-oss-120b": {"mode": "completion"}}, "completion"),
        (
            {
                "bedrock_mantle/openai.gpt-oss-120b": {"mode": "responses"},
                "openai.gpt-oss-120b": {"mode": "completion"},
            },
            "responses",
        ),
        ({}, "chat"),
    ),
)
def test_default_health_check_mode_falls_back_to_cost_map_then_chat(
    model_cost: dict[str, dict[str, str]], expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "model_cost", model_cost)

    assert (
        default_health_check_mode(
            requested_model="bedrock_mantle/openai.gpt-oss-120b",
            model="openai.gpt-oss-120b",
            custom_llm_provider="bedrock_mantle",
        )
        == expected
    )


_MANTLE_CLAUDE_REPLY: Final = MappingProxyType(
    {
        "id": "msg_health",
        "type": "message",
        "role": "assistant",
        "model": "anthropic.claude-haiku-4-5",
        "content": [{"type": "text", "text": "pong"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }
)


@pytest.fixture
def mantle_server() -> Iterator[RecordingServer]:
    """Bedrock Mantle /v1/messages runs in Rust, so the probe is answered by a local server instead of respx."""
    with recording_service() as server:
        server.default_response = ResponseSpec(body=dict(_MANTLE_CLAUDE_REPLY))
        yield server


@pytest.mark.asyncio
@pytest.mark.parametrize("mode_kwargs", [{}, {"mode": None}], ids=["omitted", "explicit_none"])
async def test_ahealth_check_probes_mantle_claude_through_messages_without_mode(
    mantle_server: RecordingServer,
    mode_kwargs: dict[str, None],
) -> None:
    result: Final = await ahealth_check(
        {
            "model": "bedrock_mantle/anthropic.claude-haiku-4-5",
            "api_key": "test-bearer",
            "aws_region_name": "us-east-2",
            "api_base": mantle_server.base_url,
        },
        prompt="test from litellm",
        **mode_kwargs,
    )

    assert "error" not in result, result
    assert len(mantle_server.requests) == 1
    sent: Final = mantle_server.requests[0]
    assert sent.path == "/anthropic/v1/messages"
    assert sent.headers["authorization"] == "Bearer test-bearer"
    assert isinstance(sent.body, dict)
    assert sent.body["model"] == "anthropic.claude-haiku-4-5"
    assert sent.body["max_tokens"] == 16
    assert sent.body["messages"] == [{"role": "user", "content": "test from litellm"}]


@pytest.mark.asyncio
async def test_ahealth_check_anthropic_messages_mode_keeps_caller_supplied_messages(
    mantle_server: RecordingServer,
) -> None:
    result: Final = await ahealth_check(
        {
            "model": "bedrock_mantle/anthropic.claude-haiku-4-5",
            "api_key": "test-bearer",
            "aws_region_name": "us-east-2",
            "api_base": mantle_server.base_url,
            "messages": [{"role": "user", "content": "operator probe"}],
            "max_tokens": 4,
        },
        mode="anthropic_messages",
        prompt="test from litellm",
    )

    assert "error" not in result, result
    sent: Final = mantle_server.requests[0]
    assert sent.path == "/anthropic/v1/messages"
    assert isinstance(sent.body, dict)
    assert sent.body["max_tokens"] == 4
    assert sent.body["messages"] == [{"role": "user", "content": "operator probe"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_info", "expected_cap"),
    (
        ({"mode": "responses"}, {"max_output_tokens": 16}),
        ({"mode": "responses", "health_check_max_tokens": 64}, {"max_output_tokens": 64}),
        ({"mode": "responses", "health_check_max_tokens": 4}, {"max_output_tokens": 16}),
        ({"mode": "responses", "health_check_params": {"max_output_tokens": 128}}, {"max_output_tokens": 128}),
        ({"mode": "responses", "health_check_supports_max_tokens": False}, {}),
    ),
    ids=["default", "operator_override", "below_provider_minimum", "explicit_max_output_tokens", "cap_disabled"],
)
async def test_responses_health_check_sends_the_probe_cap_as_max_output_tokens(
    model_info: dict[str, object],
    expected_cap: dict[str, int],
) -> None:
    with recording_service() as server:
        server.default_response = ResponseSpec(
            body={
                "id": "resp_1",
                "object": "response",
                "created_at": 1700000000,
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "model": "my-responses-model",
                "output": [],
                "usage": {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1},
            }
        )
        litellm_params: Final[dict[str, object]] = {
            "model": "openai/my-responses-model",
            "api_base": f"{server.base_url}/v1",
            "api_key": "test-key",
        }
        result: Final = await ahealth_check(
            update_litellm_params_for_health_check(model_info, dict(litellm_params)),
            mode=resolve_health_check_mode(model_info, litellm_params),
        )

        assert "error" not in result, result
        assert [(sent.path, sent.body) for sent in server.requests] == [
            ("/v1/responses", {"model": "my-responses-model", "input": "test", **expected_cap})
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_params", "expected_error"),
    (
        ({"model": "not-a-provider/some-model"}, "LLM Provider NOT provided"),
        ({"api_key": "test-bearer"}, "model not set"),
    ),
    ids=["unknown_provider", "model_missing"],
)
async def test_ahealth_check_without_mode_reports_the_real_failure(
    model_params: dict[str, str], expected_error: str
) -> None:
    result: Final = await ahealth_check(model_params, prompt="test from litellm")

    assert expected_error in result["error"], result["error"]
    assert result["error"] == str(result["exception"])
    assert "Traceback" not in result["error"]
    assert "stack trace" not in result["error"]
    assert ahealth_check.__code__.co_filename not in result["error"]
    assert 'File "' not in result["error"]
    assert "Missing `mode`" not in result["error"]
    assert "raw_request_typed_dict" in result


def test_update_litellm_params_for_health_check():
    """
    Test if update_litellm_params_for_health_check correctly:
    1. Updates messages with a random message
    2. Updates model name when health_check_model is provided
    3. Updates voice when health_check_voice is provided for audio_speech mode
    """
    from litellm.proxy.health_check import update_litellm_params_for_health_check

    model_info = {"health_check_model": "gpt-5-mini"}
    litellm_params = {
        "model": "gpt-5.5",
        "api_key": "fake_key",
    }

    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)

    assert "messages" in updated_params
    assert isinstance(updated_params["messages"], list)
    assert updated_params["model"] == "gpt-5-mini"

    model_info = {}
    litellm_params = {
        "model": "gpt-5.5",
        "api_key": "fake_key",
    }

    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)

    assert "messages" in updated_params
    assert isinstance(updated_params["messages"], list)
    assert updated_params["model"] == "gpt-5.5"

    model_info = {"mode": "audio_speech", "health_check_voice": "en-US-JennyNeural"}
    litellm_params = {
        "model": "gpt-5.5",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert "voice" in updated_params
    assert updated_params["voice"] == "en-US-JennyNeural"

    model_info = {"mode": "audio_speech"}
    litellm_params = {
        "model": "gpt-5.5",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert "voice" in updated_params
    assert updated_params["voice"] == "alloy"

    model_info = {"mode": "chat", "health_check_voice": "en-US-JennyNeural"}
    litellm_params = {
        "model": "gpt-5.5",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert "voice" not in updated_params

    model_info = {}
    litellm_params = {
        "model": "bedrock/us-gov-west-1/anthropic.claude-sonnet-4-5-20250929-v1:0",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "anthropic.claude-sonnet-4-5-20250929-v1:0"

    litellm_params = {
        "model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "us.anthropic.claude-haiku-4-5-20251001-v1:0"

    litellm_params = {
        "model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "us.anthropic.claude-haiku-4-5-20251001-v1:0"

    litellm_params = {
        "model": "openai/gpt-5.5",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "openai/gpt-5.5"

    cris_prefixes = ["us.", "eu.", "apac.", "jp.", "au.", "us-gov.", "global."]
    for prefix in cris_prefixes:
        litellm_params = {
            "model": f"bedrock/{prefix}anthropic.claude-3-haiku-20240307-v1:0",
            "api_key": "fake_key",
        }
        updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
        assert updated_params["model"] == f"{prefix}anthropic.claude-3-haiku-20240307-v1:0", (
            f"Failed to preserve CRIS prefix: {prefix}"
        )

    litellm_params = {
        "model": "bedrock/us-east-2/us.anthropic.claude-3-haiku-20240307-v1:0",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "us.anthropic.claude-3-haiku-20240307-v1:0"

    litellm_params = {
        "model": "bedrock/us-gov-east-1/anthropic.claude-instant-v1",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "anthropic.claude-instant-v1"

    litellm_params = {
        "model": "bedrock/llama/arn:aws:bedrock:us-east-1:123:imported-model/abc",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "llama/arn:aws:bedrock:us-east-1:123:imported-model/abc"

    litellm_params = {
        "model": "bedrock/deepseek_r1/arn:aws:bedrock:us-west-2:456:imported-model/xyz",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "deepseek_r1/arn:aws:bedrock:us-west-2:456:imported-model/xyz"

    litellm_params = {
        "model": "bedrock/converse/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "converse/us.anthropic.claude-haiku-4-5-20251001-v1:0"

    litellm_params = {
        "model": "bedrock/invoke/us-west-2/anthropic.claude-instant-v1",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "invoke/anthropic.claude-instant-v1"

    litellm_params = {
        "model": "bedrock/arn:aws:bedrock:eu-central-1:000:application-inference-profile/abc",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "arn:aws:bedrock:eu-central-1:000:application-inference-profile/abc"

    litellm_params = {
        "model": "bedrock/us-west-2/llama/arn:aws:bedrock:us-east-1:123:imported-model/abc",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "llama/arn:aws:bedrock:us-east-1:123:imported-model/abc"

    litellm_params = {
        "model": "bedrock/converse/us-west-2/eu.anthropic.claude-3-sonnet-20240229-v1:0",
        "api_key": "fake_key",
    }
    updated_params = update_litellm_params_for_health_check(model_info, litellm_params)
    assert updated_params["model"] == "converse/eu.anthropic.claude-3-sonnet-20240229-v1:0"


@pytest.mark.asyncio
async def test_perform_health_check_filters_by_model_id():
    """
    When model_id is passed, only that deployment is checked (not all deployments
    that share the same model name).
    """
    from litellm.proxy.health_check import perform_health_check

    model_list = [
        {
            "model_name": "gpt-5.5",
            "model_info": {"id": "deployment-id-1"},
            "litellm_params": {"model": "gpt-5.5", "api_key": "fake-key-1"},
        },
        {
            "model_name": "gpt-5.5",
            "model_info": {"id": "deployment-id-2"},
            "litellm_params": {"model": "gpt-5.5", "api_key": "fake-key-2"},
        },
    ]

    captured_list = []

    async def mock_perform_health_check(m_list, details=True, **kwargs):
        captured_list.append(m_list)
        return (
            [{"model": "gpt-5.5", "api_key": m_list[0]["litellm_params"]["api_key"]}],
            [],
            {},
        )

    with patch(
        "litellm.proxy.health_check._perform_health_check",
        side_effect=mock_perform_health_check,
    ):
        healthy_endpoints, unhealthy_endpoints, _ = await perform_health_check(
            model_list=model_list, model_id="deployment-id-2", details=True
        )

    assert len(captured_list) == 1
    assert len(captured_list[0]) == 1
    assert (captured_list[0][0].get("model_info") or {}).get("id") == "deployment-id-2"
    assert len(healthy_endpoints) == 1
    assert healthy_endpoints[0]["api_key"] == "fake-key-2"


@pytest.mark.asyncio
async def test_perform_health_check_skip_disabled_background_models():
    from litellm.proxy.health_check import perform_health_check

    model_list = [
        {
            "model_name": "a",
            "model_info": {"id": "id-a"},
            "litellm_params": {"model": "m-a", "api_key": "k1"},
        },
        {
            "model_name": "b",
            "model_info": {
                "id": "id-b",
                "disable_background_health_check": True,
            },
            "litellm_params": {"model": "m-b", "api_key": "k2"},
        },
    ]
    captured = []

    async def mock_inner(m_list, details=True, **kwargs):
        captured.append(list(m_list))
        return [], [], {}

    with patch(
        "litellm.proxy.health_check._perform_health_check",
        side_effect=mock_inner,
    ):
        await perform_health_check(
            model_list=model_list,
            health_check_skip_disabled_background_models=True,
        )

    assert len(captured) == 1
    assert len(captured[0]) == 1
    assert captured[0][0]["model_name"] == "a"


@pytest.mark.asyncio
async def test_perform_health_check_with_health_check_model():
    """
    Test if _perform_health_check correctly uses `health_check_model` when model=`openai/*`:
    1. Verifies that health_check_model overrides the original model when model=`openai/*`
    2. Ensures the health check is performed with the override model
    """
    from litellm.proxy.health_check import _perform_health_check

    model_list = [
        {
            "litellm_params": {"model": "openai/*", "api_key": "fake-key"},
            "model_info": {
                "mode": "chat",
                "health_check_model": "openai/gpt-5-mini",
            },
        }
    ]

    health_check_calls = []

    async def mock_health_check(litellm_params, **kwargs):
        health_check_calls.append(litellm_params["model"])
        return {"status": "healthy"}

    with patch("litellm.ahealth_check", side_effect=mock_health_check):
        healthy_endpoints, unhealthy_endpoints, _ = await _perform_health_check(model_list)
        print("health check calls: ", health_check_calls)

        assert health_check_calls[0] == "openai/gpt-5-mini"
        print("healthy endpoints: ", healthy_endpoints)
        assert healthy_endpoints[0]["model"] == "openai/gpt-5-mini"
        assert len(healthy_endpoints) == 1
        assert len(unhealthy_endpoints) == 0


@pytest.mark.asyncio
async def test_image_generation_health_check_prompt(monkeypatch):
    """Health checks should respect default and environment-configured prompts."""

    import importlib

    import litellm.constants as litellm_constants
    import litellm.proxy.health_check as health_check

    def reload_modules():
        reloaded_constants = importlib.reload(litellm_constants)
        reloaded_health_check = importlib.reload(health_check)
        return reloaded_constants, reloaded_health_check

    async def run_health_check(health_check_module):
        health_check_calls = []

        async def mock_health_check(litellm_params, mode=None, prompt=None, input=None):
            health_check_calls.append(
                {
                    "mode": mode,
                    "prompt": prompt,
                    "model": litellm_params.get("model"),
                }
            )
            return {"status": "healthy"}

        model_list = [
            {
                "litellm_params": {"model": "gpt-image-1", "api_key": "fake-key"},
                "model_info": {
                    "mode": "image_generation",
                },
            }
        ]

        with patch(
            "litellm.proxy.health_check.litellm.ahealth_check",
            side_effect=mock_health_check,
        ):
            await health_check_module._perform_health_check(model_list)

        return health_check_calls

    # Default prompt is used when env var is unset
    monkeypatch.delenv("DEFAULT_HEALTH_CHECK_PROMPT", raising=False)
    reloaded_constants, reloaded_health_check = reload_modules()
    health_check_calls = await run_health_check(reloaded_health_check)

    assert len(health_check_calls) == 1
    assert health_check_calls[0]["prompt"] == reloaded_constants.DEFAULT_HEALTH_CHECK_PROMPT

    # Environment override should change the prompt without code changes
    override_prompt = "environment override prompt"
    monkeypatch.setenv("DEFAULT_HEALTH_CHECK_PROMPT", override_prompt)
    _, reloaded_health_check = reload_modules()
    health_check_calls = await run_health_check(reloaded_health_check)

    assert len(health_check_calls) == 1
    assert health_check_calls[0]["prompt"] == override_prompt


@pytest.mark.asyncio
async def test_health_check_with_custom_llm_provider(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://example.com/v1/chat/completions").respond(
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek-r1-distill-qwen-1.5B-q4",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )

    response: Final = await litellm.ahealth_check(
        model_params={
            "model": "deepseek-r1-distill-qwen-1.5B-q4",
            "custom_llm_provider": "openai",
            "api_base": "https://example.com/v1",
            "api_key": "fake-key",
        },
        mode="chat",
    )

    assert "error" not in response, response
    assert upstream.called
    assert json.loads(upstream.calls[0].request.content)["model"] == "deepseek-r1-distill-qwen-1.5B-q4"


@pytest.mark.asyncio
async def test_azure_chat_health_check_surfaces_provider_rate_limit_headers(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(
        url__regex=r"https://resource\.example/openai/deployments/gpt-4\.1-mini/chat/completions.*"
    ).respond(
        json={
            "id": "chatcmpl-health",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4.1-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
        headers={"x-ratelimit-remaining-tokens": "42"},
    )

    response: Final = await ahealth_check(
        {
            "model": "azure/gpt-4.1-mini",
            "api_key": "fake-key",
            "api_base": "https://resource.example",
            "api_version": "2024-06-01",
        },
        mode="chat",
    )

    assert response["x-ratelimit-remaining-tokens"] == "42"
    assert upstream.called


@pytest.mark.asyncio
async def test_azure_embedding_health_check_surfaces_provider_rate_limit_headers(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(
        url__regex=r"https://resource\.example/openai/deployments/text-embedding-ada-002/embeddings.*"
    ).respond(
        json={
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
            "model": "text-embedding-ada-002",
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        },
        headers={"x-ratelimit-remaining-tokens": "84"},
    )

    response: Final = await ahealth_check(
        {
            "model": "azure/text-embedding-ada-002",
            "api_key": "fake-key",
            "api_base": "https://resource.example",
            "api_version": "2024-06-01",
        },
        input=["health check"],
        mode="embedding",
    )

    assert response["x-ratelimit-remaining-tokens"] == "84"
    assert upstream.called


@pytest.mark.asyncio
async def test_image_generation_health_check_returns_a_successful_response(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/images/generations").respond(
        json={"created": 1, "data": [{"b64_json": "AA=="}]}
    )

    response: Final = await ahealth_check(
        {"model": "gpt-image-1", "api_key": "fake-key"},
        mode="image_generation",
        prompt="health check",
    )

    assert "error" not in response
    assert upstream.called


@pytest.mark.asyncio
async def test_groq_wildcard_health_check_uses_a_concrete_model(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm,
        "models_by_provider",
        {"groq": ["groq/openai/gpt-oss-20b"]},
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.groq.com/openai/v1/chat/completions").respond(
        json={
            "id": "chatcmpl-health",
            "object": "chat.completion",
            "created": 1,
            "model": "groq/openai/gpt-oss-20b",
            "service_tier": "on_demand",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "2"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )

    response: Final = await ahealth_check(
        {
            "model": "groq/*",
            "api_key": "fake-key",
            "messages": [{"role": "user", "content": "What is 1 + 1?"}],
        }
    )

    assert upstream.called
    assert json.loads(upstream.calls.last.request.content)["model"] == "openai/gpt-oss-20b"
    assert response == {}


_WILDCARD_CATALOG: Final = MappingProxyType(
    {
        "databricks": (
            "databricks/databricks-claude-fixture-d",
            "databricks/databricks-claude-fixture-c",
            "databricks/databricks-claude-fixture-b",
            "databricks/databricks-claude-fixture-a",
            "databricks/databricks-cheap-chat",
            "databricks/databricks-claude-fixture-retired",
        ),
        "bedrock": ("meta.llama-fixture", "anthropic.claude-fixture"),
        "cloudflare": ("cloudflare/@cf/meta/fixture-chat",),
        "vertex_ai": ("claude-fixture@default",),
    }
)
_WILDCARD_CATALOG_COST: Final = MappingProxyType(
    {
        "databricks/databricks-claude-fixture-retired": 1e-10,
        "databricks/databricks-cheap-chat": 1e-9,
        "databricks/databricks-claude-fixture-a": 2e-9,
        "databricks/databricks-claude-fixture-b": 3e-9,
        "databricks/databricks-claude-fixture-c": 4e-9,
        "databricks/databricks-claude-fixture-d": 5e-9,
        "meta.llama-fixture": 1e-9,
        "anthropic.claude-fixture": 2e-9,
        "cloudflare/@cf/meta/fixture-chat": 1e-9,
        "claude-fixture@default": 1e-9,
    }
)
_DATABRICKS_FIXTURE_API_BASE: Final = "https://fixture.cloud.databricks.com/serving-endpoints"


@pytest.fixture
def wildcard_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    providers: Final = {model: provider for provider, models in _WILDCARD_CATALOG.items() for model in models}
    litellm.register_model(
        {
            model: {
                "litellm_provider": providers[model],
                "mode": "chat",
                "max_tokens": 1024,
                "input_cost_per_token": cost,
                "output_cost_per_token": cost,
                **({"deprecation_date": "2000-01-01"} if model.endswith("-retired") else {}),
            }
            for model, cost in _WILDCARD_CATALOG_COST.items()
        }
    )
    for provider, models in _WILDCARD_CATALOG.items():
        monkeypatch.setitem(litellm.models_by_provider, provider, list(models))


_DATABRICKS_PROVIDER_PROBES: Final = (
    "databricks/databricks-claude-fixture-retired",
    "databricks/databricks-cheap-chat",
    "databricks/databricks-claude-fixture-a",
)
_BEDROCK_PROVIDER_PROBES: Final = ("bedrock/meta.llama-fixture", "bedrock/anthropic.claude-fixture")
_DATABRICKS_SERVED_CLAUDE_PROBES: Final = (
    "databricks/databricks-claude-fixture-a",
    "databricks/databricks-claude-fixture-b",
)


@pytest.mark.parametrize(
    ("custom_llm_provider", "wildcard", "expected"),
    [
        ("databricks", "databricks-claude-*", (*_DATABRICKS_SERVED_CLAUDE_PROBES, *_DATABRICKS_PROVIDER_PROBES[:2])),
        (
            "databricks",
            "databricks/databricks-claude-*",
            (*_DATABRICKS_SERVED_CLAUDE_PROBES, *_DATABRICKS_PROVIDER_PROBES[:2]),
        ),
        ("databricks", "*", (*_DATABRICKS_PROVIDER_PROBES[1:], _DATABRICKS_PROVIDER_PROBES[0])),
        ("databricks", "databricks-claude-fixture-r*", _DATABRICKS_PROVIDER_PROBES),
        ("databricks", "databricks-llama-*", _DATABRICKS_PROVIDER_PROBES),
        ("databricks", "*-fixture", _DATABRICKS_PROVIDER_PROBES),
        ("databricks", "team-endpoints/*", _DATABRICKS_PROVIDER_PROBES),
        ("bedrock", "converse/anthropic.*", ("bedrock/converse/anthropic.claude-fixture", *_BEDROCK_PROVIDER_PROBES)),
        (
            "bedrock",
            "converse/*",
            (
                "bedrock/converse/meta.llama-fixture",
                "bedrock/converse/anthropic.claude-fixture",
                *_BEDROCK_PROVIDER_PROBES,
            ),
        ),
        ("bedrock", "invoke/anthropic.*", ("bedrock/invoke/anthropic.claude-fixture", *_BEDROCK_PROVIDER_PROBES)),
        ("bedrock", "us-east-1/anthropic.*", ("bedrock/us-east-1/anthropic.claude-fixture", *_BEDROCK_PROVIDER_PROBES)),
        ("bedrock", "agent/anthropic.*", _BEDROCK_PROVIDER_PROBES),
        ("bedrock", "nova/*", _BEDROCK_PROVIDER_PROBES),
        ("bedrock", "nova-2/*", _BEDROCK_PROVIDER_PROBES),
        ("bedrock", "mantle/*", _BEDROCK_PROVIDER_PROBES),
        ("bedrock", "openai/*", _BEDROCK_PROVIDER_PROBES),
        ("bedrock", "chat_completions/*", _BEDROCK_PROVIDER_PROBES),
        ("bedrock", "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/*", _BEDROCK_PROVIDER_PROBES),
        (
            "bedrock",
            "converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/*",
            _BEDROCK_PROVIDER_PROBES,
        ),
        ("cloudflare", "@cf/*", ("cloudflare/@cf/meta/fixture-chat",)),
        ("vertex_ai", "claude-*", ("vertex_ai/claude-fixture@default",)),
        ("vertex_ai", "meta/*", ("vertex_ai/claude-fixture@default",)),
        ("fixture-gateway", "team/*", ()),
    ],
)
@pytest.mark.usefixtures("wildcard_catalog")
def test_wildcard_health_check_probes_the_cheapest_served_chat_models_before_the_provider_cheapest(
    custom_llm_provider: str, wildcard: str, expected: tuple[str, ...]
) -> None:
    assert wildcard_health_check_models(wildcard=wildcard, custom_llm_provider=custom_llm_provider) == expected


def _fail_first_databricks_claude_probe(request: httpx.Request) -> httpx.Response:
    model: Final = json.loads(request.content)["model"]
    if model == "databricks-claude-fixture-a":
        return httpx.Response(500, json={"error_code": "INTERNAL_ERROR", "message": "fixture outage"})
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-health",
            "object": "chat.completion",
            "created": 1,
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "2"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("wildcard_catalog")
async def test_partial_wildcard_health_check_falls_back_within_the_wildcard_before_any_other_model(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(f"{_DATABRICKS_FIXTURE_API_BASE}/chat/completions").mock(
        side_effect=_fail_first_databricks_claude_probe
    )

    response: Final = await ahealth_check(
        {
            "model": "databricks/databricks-claude-*",
            "api_key": "fake-key",
            "api_base": _DATABRICKS_FIXTURE_API_BASE,
            "messages": [{"role": "user", "content": "What is 1 + 1?"}],
        }
    )

    probed_models: Final = [json.loads(call.request.content)["model"] for call in upstream.calls]
    assert probed_models[0] == "databricks-claude-fixture-a"
    assert probed_models[-1] == "databricks-claude-fixture-b"
    assert all(model.startswith("databricks-claude-") for model in probed_models)
    assert "databricks-claude-fixture-a" not in probed_models[1:]
    assert response == {}


def _answer_only_the_retired_databricks_claude_model(request: httpx.Request) -> httpx.Response:
    model: Final = json.loads(request.content)["model"]
    if model != "databricks-claude-fixture-retired":
        return httpx.Response(404, json={"error_code": "ENDPOINT_NOT_FOUND", "message": f"{model} does not exist"})
    return _fail_first_databricks_claude_probe(request)


@pytest.mark.asyncio
@pytest.mark.usefixtures("wildcard_catalog")
async def test_partial_wildcard_health_check_stays_healthy_while_any_model_the_provider_probes_answers(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(f"{_DATABRICKS_FIXTURE_API_BASE}/chat/completions").mock(
        side_effect=_answer_only_the_retired_databricks_claude_model
    )

    response: Final = await ahealth_check(
        {
            "model": "databricks/databricks-claude-*",
            "api_key": "fake-key",
            "api_base": _DATABRICKS_FIXTURE_API_BASE,
            "messages": [{"role": "user", "content": "What is 1 + 1?"}],
        }
    )

    assert [json.loads(call.request.content)["model"] for call in upstream.calls] == [
        "databricks-claude-fixture-a",
        "databricks-claude-fixture-b",
        "databricks-claude-fixture-retired",
    ]
    assert response == {}


@pytest.mark.asyncio
@pytest.mark.usefixtures("wildcard_catalog")
async def test_partial_wildcard_health_check_that_fails_on_every_probe_tries_its_own_models_then_the_provider_probes(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(f"{_DATABRICKS_FIXTURE_API_BASE}/chat/completions").respond(
        401, json={"error_code": "UNAUTHENTICATED", "message": "fixture bad token"}
    )

    response: Final = await ahealth_check(
        {
            "model": "databricks/databricks-claude-*",
            "api_key": "fake-key",
            "api_base": _DATABRICKS_FIXTURE_API_BASE,
            "messages": [{"role": "user", "content": "What is 1 + 1?"}],
        }
    )

    assert [json.loads(call.request.content)["model"] for call in upstream.calls] == [
        "databricks-claude-fixture-a",
        "databricks-claude-fixture-b",
        "databricks-claude-fixture-retired",
        "databricks-cheap-chat",
    ]
    assert "error" in response


_DATABRICKS_EQUAL_PRICE_MODELS: Final = (
    "databricks/databricks-free-d",
    "databricks/databricks-free-c",
    "databricks/databricks-free-b",
    "databricks/databricks-free-a",
)


def _register_equal_price_databricks_models(monkeypatch: pytest.MonkeyPatch, listed_order: tuple[str, ...]) -> None:
    litellm.register_model(
        {
            model: {
                "litellm_provider": "databricks",
                "mode": "chat",
                "max_tokens": 1024,
                "input_cost_per_token": 0.0,
                "output_cost_per_token": 0.0,
            }
            for model in listed_order
        }
    )
    monkeypatch.setitem(litellm.models_by_provider, "databricks", list(listed_order))


@pytest.mark.parametrize("listed_order", [_DATABRICKS_EQUAL_PRICE_MODELS, _DATABRICKS_EQUAL_PRICE_MODELS[::-1]])
def test_partial_wildcard_health_check_orders_its_own_equal_price_models_by_id_whatever_the_listing_order(
    monkeypatch: pytest.MonkeyPatch, listed_order: tuple[str, ...]
) -> None:
    _register_equal_price_databricks_models(monkeypatch, listed_order)

    assert wildcard_health_check_models(wildcard="databricks/databricks-free-*", custom_llm_provider="databricks")[
        :2
    ] == ("databricks/databricks-free-a", "databricks/databricks-free-b")


def _answer_only_the_first_listed_databricks_free_model(request: httpx.Request) -> httpx.Response:
    model: Final = json.loads(request.content)["model"]
    if model != "databricks-free-d":
        return httpx.Response(404, json={"error_code": "ENDPOINT_NOT_FOUND", "message": f"{model} does not exist"})
    return _fail_first_databricks_claude_probe(request)


@pytest.mark.asyncio
async def test_wildcard_health_check_falls_back_to_equal_price_provider_models_in_the_provider_listing_order(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _register_equal_price_databricks_models(monkeypatch, _DATABRICKS_EQUAL_PRICE_MODELS)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(f"{_DATABRICKS_FIXTURE_API_BASE}/chat/completions").mock(
        side_effect=_answer_only_the_first_listed_databricks_free_model
    )

    response: Final = await ahealth_check(
        {
            "model": "databricks/databricks-claude-*",
            "api_key": "fake-key",
            "api_base": _DATABRICKS_FIXTURE_API_BASE,
            "messages": [{"role": "user", "content": "What is 1 + 1?"}],
        }
    )

    assert [json.loads(call.request.content)["model"] for call in upstream.calls] == ["databricks-free-d"]
    assert response == {}


@pytest.mark.asyncio
@pytest.mark.usefixtures("wildcard_catalog")
async def test_partial_wildcard_health_check_without_a_served_cost_map_model_probes_the_provider_cheapest_chat_model(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(f"{_DATABRICKS_FIXTURE_API_BASE}/chat/completions").mock(
        side_effect=_fail_first_databricks_claude_probe
    )

    response: Final = await ahealth_check(
        {
            "model": "databricks/databricks-llama-*",
            "api_key": "fake-key",
            "api_base": _DATABRICKS_FIXTURE_API_BASE,
            "messages": [{"role": "user", "content": "What is 1 + 1?"}],
        }
    )

    assert json.loads(upstream.calls[0].request.content)["model"] == "databricks-claude-fixture-retired"
    assert response == {}


@pytest.mark.asyncio
async def test_partial_wildcard_health_check_on_a_provider_without_cost_map_chat_models_names_health_check_model(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setitem(litellm.models_by_provider, "databricks", [])

    response: Final = await ahealth_check(
        {
            "model": "databricks/databricks-llama-*",
            "api_key": "fake-key",
            "api_base": _DATABRICKS_FIXTURE_API_BASE,
            "messages": [{"role": "user", "content": "What is 1 + 1?"}],
        }
    )

    assert "model_info.health_check_model" in response["error"], response["error"]
    assert respx_mock.calls.call_count == 0


@pytest.mark.asyncio
async def test_cohere_rerank_health_check_returns_a_successful_response(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.cohere.com/v2/rerank").respond(
        json={
            "id": "rerank-health",
            "results": [{"index": 0, "relevance_score": 0.7}],
            "meta": {"billed_units": {"search_units": 1}},
        }
    )

    response: Final = await ahealth_check(
        {"model": "cohere/rerank-english-v3.0", "api_key": "fake-key"},
        mode="rerank",
        prompt="health check",
    )

    assert "error" not in response
    assert upstream.called
    assert json.loads(upstream.calls.last.request.content)["query"] == "health check"


@pytest.mark.asyncio
async def test_audio_speech_health_check_returns_audio(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/audio/speech").respond(
        content=b"audio",
        headers={"content-type": "audio/mpeg"},
    )

    response: Final = await ahealth_check(
        {"model": "openai/tts-1", "api_key": "fake-key"},
        mode="audio_speech",
        prompt="health check",
    )

    assert "error" not in response
    assert upstream.called
    assert json.loads(upstream.calls.last.request.content)["input"] == "health check"


@pytest.mark.asyncio
async def test_audio_transcription_health_check_returns_transcribed_text(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.openai.com/v1/audio/transcriptions").respond(
        json={"text": "health check audio"}
    )

    response: Final = await ahealth_check(
        {"model": "openai/whisper-1", "api_key": "fake-key"},
        mode="audio_transcription",
    )

    assert "error" not in response
    assert upstream.called
    assert b'name="file"' in upstream.calls.last.request.content


@pytest.mark.parametrize("model", ("cloudflare/clairic", "cloudflare/@cf/cloudflare/clairic"))
async def test_ahealth_check_probes_extraction_models_through_the_extraction_api(
    model: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-1")
    monkeypatch.delenv("CLOUDFLARE_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(
        "https://api.cloudflare.com/client/v4/accounts/acct-1/ai/run/@cf/cloudflare/clairic"
    ).respond(
        json={
            "result": {
                "model": "clairic",
                "answers": {"reachable": {"type": "text", "value": "health"}},
                "truncated": False,
                "usage": {"input_tokens": 20, "output_tokens": 0},
            },
            "success": True,
            "errors": [],
            "messages": [],
        }
    )

    result: Final = await ahealth_check({"model": model, "api_key": "sk-test"}, mode=None)

    assert "error" not in result, result
    sent: Final = json.loads(upstream.calls[0].request.content)
    assert sent["state"] == "health check"
    assert sent["fields"]["reachable"]["type"] == "text"



@pytest.mark.parametrize(
    ("mode", "model", "upstream_url", "answer"),
    (
        (
            "decisions",
            "perplexity/pplx-decider-v1-27b",
            "https://api.perplexity.ai/v1/decisions",
            {
                "model": "perplexity/pplx-decider-v1-27b",
                "answers": {"reachable": {"type": "noul", "noul": 1.0}},
                "usage": {"input_tokens": 12, "output_tokens": 1},
            },
        ),
        (
            "extraction",
            "cloudflare/clairic",
            "https://api.cloudflare.com/client/v4/accounts/acct-1/ai/run/@cf/cloudflare/clairic",
            {
                "result": {
                    "model": "clairic",
                    "answers": {"reachable": {"type": "text", "value": "health"}},
                    "truncated": False,
                    "usage": {"input_tokens": 20, "output_tokens": 0},
                },
                "success": True,
                "errors": [],
                "messages": [],
            },
        ),
    ),
)
async def test_ahealth_check_sends_the_secret_an_admin_oidc_reference_points_to(
    mode: str,
    model: str,
    upstream_url: str,
    answer: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-1")
    monkeypatch.delenv("CLOUDFLARE_API_BASE", raising=False)
    monkeypatch.setenv("QA_HEALTH_OIDC_KEY", "resolved-health-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(upstream_url).respond(json=answer)
    reference: Final = AdminApiKeySecretReference("oidc/env/QA_HEALTH_OIDC_KEY", frozenset())

    result: Final = await ahealth_check({"model": model, "api_key": reference}, mode=mode)

    assert "error" not in result, result
    assert upstream.calls[0].request.headers["authorization"] == "Bearer resolved-health-key"


VERTEX_AUTHORIZED_USER: Final = json.dumps(
    {
        "type": "authorized_user",
        "client_id": "health-client",
        "client_secret": "health-secret",
        "refresh_token": "health-refresh",
    }
)
CHAT_COMPLETION_BODY: Final = MappingProxyType(
    {
        "id": "chatcmpl-health",
        "object": "chat.completion",
        "created": 0,
        "model": "health",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
)
GEMINI_GENERATE_CONTENT_BODY: Final = MappingProxyType(
    {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
    }
)


async def test_vertex_wildcard_health_check_only_calls_vertex_hosts(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-vertex")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    vertex_route: Final = respx_mock.route(host__regex=r".*aiplatform\.googleapis\.com$").respond(
        json=dict(GEMINI_GENERATE_CONTENT_BODY)
    )
    other_hosts: Final = respx_mock.route().respond(json=dict(CHAT_COMPLETION_BODY))

    with responses.RequestsMock() as google_token_endpoint:
        google_token_endpoint.post(
            "https://oauth2.googleapis.com/token",
            json={"access_token": "health-access-token", "expires_in": 3600, "token_type": "Bearer"},
        )
        result: Final = await ahealth_check(
            model_params={
                "model": "vertex_ai/*",
                "vertex_project": "health-project",
                "vertex_location": "us-central1",
                "vertex_credentials": VERTEX_AUTHORIZED_USER,
            },
            mode="chat",
        )

    assert "error" not in result, result
    assert vertex_route.called
    assert not other_hosts.called


async def test_ai21_wildcard_health_check_calls_ai21(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    ai21_route: Final = respx_mock.route(host="api.ai21.com").respond(json=dict(CHAT_COMPLETION_BODY))
    other_hosts: Final = respx_mock.route().respond(json=dict(CHAT_COMPLETION_BODY))

    result: Final = await ahealth_check(model_params={"model": "ai21/*", "api_key": "health-ai21-key"}, mode="chat")

    assert "error" not in result, result
    assert ai21_route.called
    assert not other_hosts.called


async def test_wildcard_health_check_with_pinned_provider_calls_a_model_without_a_routing_prefix(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(
        litellm.model_cost,
        "fake-together-chat",
        {
            "input_cost_per_token": 1e-9,
            "output_cost_per_token": 1e-9,
            "mode": "chat",
            "litellm_provider": "together_ai",
        },
    )
    monkeypatch.setitem(litellm.models_by_provider, "together_ai", ("fake-together-chat",))
    litellm.in_memory_llm_clients_cache.flush_cache()
    together_route: Final = respx_mock.route(host="api.together.ai").respond(json=dict(CHAT_COMPLETION_BODY))
    other_hosts: Final = respx_mock.route().respond(json=dict(CHAT_COMPLETION_BODY))

    result: Final = await ahealth_check(
        model_params={"model": "together_ai/*", "custom_llm_provider": "together_ai", "api_key": "health-together-key"},
        mode="chat",
    )

    assert "error" not in result, result
    assert json.loads(together_route.calls.last.request.content)["model"] == "fake-together-chat"
    assert not other_hosts.called


HEALTH_CHECK_ROUTES: Final = (
    pytest.param(
        "chat",
        {"model": "openai/missing-model", "api_base": "https://deployment.example/v1"},
        "https://deployment.example/v1/chat/completions",
        id="chat",
    ),
    pytest.param(
        "responses",
        {"model": "anthropic/missing-model", "api_base": "https://deployment.example"},
        "https://deployment.example/v1/messages",
        id="responses-bridged-to-chat",
    ),
)


def _mock_failing_deployment_with_a_healthy_openai_fallback(
    respx_mock: respx.MockRouter, deployment_url: str
) -> respx.Route:
    _ = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "healthy-fallback",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    return respx_mock.post(deployment_url).mock(
        return_value=httpx.Response(404, json={"error": {"message": "model unavailable", "type": "not_found"}})
    )


@pytest.mark.timeout(30, method="thread")
@pytest.mark.parametrize(("mode", "deployment_params", "deployment_url"), HEALTH_CHECK_ROUTES)
@pytest.mark.asyncio
async def test_ahealth_check_reports_a_failing_deployment_whatever_the_global_model_fallbacks(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["chat", "responses"],
    deployment_params: dict[str, str],
    deployment_url: str,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "model_fallbacks", ["openai/healthy-fallback"])
    deployment: Final = _mock_failing_deployment_with_a_healthy_openai_fallback(respx_mock, deployment_url)

    result: Final = await ahealth_check({**deployment_params, "api_key": "sk-test"}, mode=mode)

    assert "error" in result
    assert len(deployment.calls) == 1


@pytest.mark.timeout(30, method="thread")
@pytest.mark.asyncio
async def test_calls_after_a_health_check_still_use_the_global_model_fallbacks(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "model_fallbacks", ["openai/healthy-fallback"])
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-key")
    deployment: Final = {"model": "anthropic/missing-model", "api_base": "https://deployment.example", "api_key": "sk-test"}
    _ = _mock_failing_deployment_with_a_healthy_openai_fallback(respx_mock, "https://deployment.example/v1/messages")

    _ = await ahealth_check(deployment, mode="chat")
    response: Final = await litellm.acompletion(**deployment, messages=[{"role": "user", "content": "hi"}])

    assert response.choices[0].message.content == "ok"


def _register_catalog(monkeypatch: pytest.MonkeyPatch, provider: str, rows: Mapping[str, tuple[str, float]]) -> None:
    for model, (mode, cost) in rows.items():
        monkeypatch.setitem(
            litellm.model_cost,
            model,
            {"litellm_provider": provider, "mode": mode, "input_cost_per_token": cost, "output_cost_per_token": cost},
        )
    monkeypatch.setitem(litellm.models_by_provider, provider, tuple(rows))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()


_OPENAI_EMBEDDINGS_URL: Final = "https://api.openai.com/v1/embeddings"
_OPENAI_CHAT_URL: Final = "https://api.openai.com/v1/chat/completions"
_OPENAI_RESPONSES_URL: Final = "https://api.openai.com/v1/responses"


def _sent_models(route: respx.Route) -> list[str]:
    return [json.loads(call.request.content)["model"] for call in route.calls]


def _embedding(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "object": "list",
            "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
            "model": json.loads(request.content)["model"],
            "usage": {"prompt_tokens": 2, "total_tokens": 2},
        },
    )


@pytest.mark.asyncio
async def test_embedding_mode_wildcard_health_check_probes_the_cheapest_served_embedding_model(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _register_catalog(
        monkeypatch,
        "voyage",
        {
            "voyage/voyage-fixture-pricey": ("embedding", 3e-9),
            "voyage/voyage-fixture-rerank": ("rerank", 1e-10),
            "voyage/voyage-fixture-lite": ("embedding", 1e-9),
        },
    )
    upstream: Final = respx_mock.post("https://api.voyageai.com/v1/embeddings").mock(side_effect=_embedding)

    response: Final = await ahealth_check(
        {"model": "voyage/voyage-fixture-*", "api_key": "fake-key"}, mode="embedding", input=["health check"]
    )

    assert "error" not in response, response
    assert _sent_models(upstream) == ["voyage-fixture-lite"]
    sent: Final = json.loads(upstream.calls.last.request.content)
    assert sent["input"] == ["health check"]
    assert "max_tokens" not in sent


@pytest.fixture
def openai_embedding_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    _register_catalog(
        monkeypatch,
        "openai",
        {
            "openai/gpt-fixture-nano": ("chat", 1e-10),
            "openai/text-embedding-fixture-large": ("embedding", 3e-9),
            "openai/text-embedding-fixture-medium": ("embedding", 2e-9),
            "openai/text-embedding-fixture-small": ("embedding", 1e-9),
        },
    )


_ALL_OPENAI_FIXTURE_EMBEDDING_MODELS: Final = (
    "text-embedding-fixture-small",
    "text-embedding-fixture-medium",
    "text-embedding-fixture-large",
)


def _model_not_found(request: httpx.Request) -> httpx.Response:
    model: Final = json.loads(request.content)["model"]
    return httpx.Response(404, json={"error": {"message": f"{model} does not exist", "type": "invalid_request_error"}})


def _embedding_from_the_large_model_only(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content)["model"] != "text-embedding-fixture-large":
        return _model_not_found(request)
    return _embedding(request)


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_embedding_catalog")
async def test_embedding_mode_wildcard_health_check_tries_every_served_embedding_model_until_one_answers(
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post(_OPENAI_EMBEDDINGS_URL).mock(side_effect=_embedding_from_the_large_model_only)

    response: Final = await ahealth_check(
        {"model": "openai/text-embedding-fixture-*", "api_key": "fake-key"}, mode="embedding"
    )

    assert "error" not in response, response
    assert tuple(_sent_models(upstream)) == _ALL_OPENAI_FIXTURE_EMBEDDING_MODELS


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_embedding_catalog")
async def test_embedding_mode_wildcard_health_check_stops_at_the_first_rejected_key(
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post(_OPENAI_EMBEDDINGS_URL).respond(
        401, json={"error": {"message": "fixture key is invalid", "type": "invalid_request_error"}}
    )

    response: Final = await ahealth_check(
        {"model": "openai/text-embedding-fixture-*", "api_key": "fake-key"}, mode="embedding"
    )

    assert "fixture key is invalid" in response["error"], response
    assert _sent_models(upstream) == ["text-embedding-fixture-small"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_embedding_catalog")
async def test_embedding_mode_wildcard_health_check_that_fails_on_every_served_model_reports_the_embedding_error(
    respx_mock: respx.MockRouter,
) -> None:
    embeddings_route: Final = respx_mock.post(_OPENAI_EMBEDDINGS_URL).respond(
        403, json={"error": {"message": "fixture key lacks embedding access", "type": "invalid_request_error"}}
    )
    chat_route: Final = respx_mock.post(_OPENAI_CHAT_URL).respond(json=dict(CHAT_COMPLETION_BODY))

    response: Final = await ahealth_check(
        {"model": "openai/text-embedding-fixture-*", "api_key": "fake-key"}, mode="embedding"
    )

    assert "fixture key lacks embedding access" in response["error"], response
    assert tuple(_sent_models(embeddings_route)) == _ALL_OPENAI_FIXTURE_EMBEDDING_MODELS
    assert not chat_route.called


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_embedding_catalog")
async def test_embedding_wildcard_whose_served_models_do_not_exist_on_the_account_is_health_checked_with_a_chat_model(
    respx_mock: respx.MockRouter,
) -> None:
    embeddings_route: Final = respx_mock.post(_OPENAI_EMBEDDINGS_URL).mock(side_effect=_model_not_found)
    chat_route: Final = respx_mock.post(_OPENAI_CHAT_URL).respond(json=dict(CHAT_COMPLETION_BODY))

    response: Final = await ahealth_check(
        {"model": "openai/text-embedding-fixture-*", "api_key": "fake-key"}, mode="embedding"
    )

    assert "error" not in response, response
    assert tuple(_sent_models(embeddings_route)) == _ALL_OPENAI_FIXTURE_EMBEDDING_MODELS
    assert _sent_models(chat_route) == ["gpt-fixture-nano"]


def _bad_request_after_the_first_model(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content)["model"] == _ALL_OPENAI_FIXTURE_EMBEDDING_MODELS[0]:
        return _model_not_found(request)
    return httpx.Response(
        400, json={"error": {"message": "fixture dimensions are invalid", "type": "invalid_request_error"}}
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_embedding_catalog")
async def test_embedding_wildcard_with_an_existing_model_that_rejects_the_request_reports_the_embedding_error(
    respx_mock: respx.MockRouter,
) -> None:
    embeddings_route: Final = respx_mock.post(_OPENAI_EMBEDDINGS_URL).mock(
        side_effect=_bad_request_after_the_first_model
    )
    chat_route: Final = respx_mock.post(_OPENAI_CHAT_URL).respond(json=dict(CHAT_COMPLETION_BODY))

    response: Final = await ahealth_check(
        {"model": "openai/text-embedding-fixture-*", "api_key": "fake-key"}, mode="embedding"
    )

    assert f"{_ALL_OPENAI_FIXTURE_EMBEDDING_MODELS[0]} does not exist" in response["error"], response
    assert tuple(_sent_models(embeddings_route)) == _ALL_OPENAI_FIXTURE_EMBEDDING_MODELS
    assert not chat_route.called


@pytest.mark.asyncio
async def test_failing_embedding_wildcard_health_check_tries_a_bounded_number_of_models_and_reports_the_first_models_error_and_request(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    served_models: Final = tuple(
        f"text-embedding-fixture-{rank}" for rank in range(1, WILDCARD_HEALTH_CHECK_MODE_MODEL_COUNT + 3)
    )
    _register_catalog(
        monkeypatch,
        "openai",
        {f"openai/{model}": ("embedding", rank * 1e-9) for rank, model in enumerate(served_models, start=1)},
    )
    upstream: Final = respx_mock.post(_OPENAI_EMBEDDINGS_URL).mock(side_effect=_model_not_found)

    response: Final = await ahealth_check(
        {"model": "openai/text-embedding-fixture-*", "api_key": "fake-key"}, mode="embedding"
    )

    assert tuple(_sent_models(upstream)) == served_models[:WILDCARD_HEALTH_CHECK_MODE_MODEL_COUNT]
    assert f"{served_models[0]} does not exist" in response["error"], response
    assert response["raw_request_typed_dict"]["raw_request_body"]["model"] == served_models[0]


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_embedding_catalog")
async def test_embedding_mode_wildcard_health_check_stops_at_the_first_exhausted_quota(
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post(_OPENAI_EMBEDDINGS_URL).respond(
        429, json={"error": {"message": "fixture quota exceeded", "type": "insufficient_quota"}}
    )

    response: Final = await ahealth_check(
        {"model": "openai/text-embedding-fixture-*", "api_key": "fake-key"}, mode="embedding"
    )

    assert "fixture quota exceeded" in response["error"], response
    assert set(_sent_models(upstream)) == {"text-embedding-fixture-small"}


@pytest.mark.asyncio
async def test_embedding_mode_wildcard_health_check_probes_a_released_model_before_cheaper_preview_ones(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _register_catalog(
        monkeypatch,
        "openai",
        {
            "openai/text-embedding-fixture-preview-0409": ("embedding", 1e-10),
            "openai/text-embedding-fixture-exp-03-07": ("embedding", 2e-10),
            "openai/text-embedding-fixture-experimental": ("embedding", 3e-10),
            "openai/text-embedding-fixture-released": ("embedding", 1e-9),
        },
    )
    upstream: Final = respx_mock.post(_OPENAI_EMBEDDINGS_URL).mock(side_effect=_embedding)

    response: Final = await ahealth_check(
        {"model": "openai/text-embedding-fixture-*", "api_key": "fake-key"}, mode="embedding"
    )

    assert "error" not in response, response
    assert _sent_models(upstream) == ["text-embedding-fixture-released"]


@pytest.mark.asyncio
async def test_embedding_mode_wildcard_health_check_probes_a_plain_model_id_before_cheaper_nested_price_rows(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _register_catalog(
        monkeypatch,
        "voyage",
        {
            "voyage/eu/voyage-fixture-lite": ("embedding", 1e-10),
            "voyage/add-on/voyage-fixture-keyterms": ("embedding", 2e-10),
            "voyage/voyage-fixture-lite": ("embedding", 1e-9),
        },
    )
    upstream: Final = respx_mock.post("https://api.voyageai.com/v1/embeddings").mock(side_effect=_embedding)

    response: Final = await ahealth_check({"model": "voyage/*", "api_key": "fake-key"}, mode="embedding")

    assert "error" not in response, response
    assert _sent_models(upstream) == ["voyage-fixture-lite"]


@pytest.mark.asyncio
async def test_failed_transcription_wildcard_health_check_returns_a_json_serializable_raw_request(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _register_catalog(monkeypatch, "deepgram", {"deepgram/fixture-nova": ("audio_transcription", 1e-6)})
    upstream: Final = respx_mock.post(url__startswith="https://api.deepgram.com/v1/listen").respond(
        401, json={"err_code": "INVALID_AUTH", "err_msg": "Invalid credentials."}
    )

    response: Final = await ahealth_check({"model": "deepgram/*", "api_key": "fake-key"}, mode="audio_transcription")
    encoded: Final = json.loads(json.dumps(jsonable_encoder(response)))

    assert upstream.call_count == 1
    assert "Invalid credentials" in encoded["error"]
    assert encoded["raw_request_typed_dict"]["raw_request_api_base"].startswith("https://api.deepgram.com/v1/listen")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["image_generation", "image_edit", "video_generation"])
async def test_media_generation_mode_wildcard_health_check_keeps_the_chat_probe(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, mode: str
) -> None:
    _register_catalog(
        monkeypatch,
        "openai",
        {
            "openai/gpt-fixture-nano": ("chat", 1e-10),
            "openai/media-fixture-image": ("image_generation", 1e-11),
            "openai/media-fixture-edit": ("image_edit", 1e-11),
            "openai/media-fixture-video": ("video_generation", 1e-11),
        },
    )
    chat_route: Final = respx_mock.post(_OPENAI_CHAT_URL).respond(json=dict(CHAT_COMPLETION_BODY))

    response: Final = await ahealth_check({"model": "openai/media-fixture-*", "api_key": "fake-key"}, mode=mode)

    assert response == {}
    assert _sent_models(chat_route) == ["gpt-fixture-nano"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("openai_embedding_catalog")
async def test_wildcard_without_its_own_mode_keeps_the_chat_probe_when_a_sibling_set_a_mode_on_its_cost_map_row(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setitem(litellm.model_cost, "openai/*", {"litellm_provider": "openai", "mode": "embedding"})
    embeddings_route: Final = respx_mock.post(_OPENAI_EMBEDDINGS_URL).mock(side_effect=_embedding)
    chat_route: Final = respx_mock.post(_OPENAI_CHAT_URL).respond(json=dict(CHAT_COMPLETION_BODY))
    litellm_params: Final[dict[str, object]] = {"model": "openai/*", "api_key": "fake-key"}

    response: Final = await ahealth_check(
        update_litellm_params_for_health_check({}, dict(litellm_params)),
        mode=resolve_health_check_mode({}, litellm_params),
    )

    assert response == {}
    assert _sent_models(chat_route) == ["gpt-fixture-nano"]
    assert not embeddings_route.called


def _answers_only_the_tier_priced_model(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content)["model"] == "gpt-fixture-tiered":
        return httpx.Response(200, json=dict(CHAT_COMPLETION_BODY))
    return _model_not_found(request)


@pytest.mark.asyncio
async def test_chat_wildcard_health_check_reaches_a_tier_priced_model_when_cheaper_flat_priced_ones_are_denied(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    denied_rows: Final = {f"openai/gpt-fixture-denied-{index}": ("chat", 1e-12) for index in range(5)}
    _register_catalog(monkeypatch, "openai", denied_rows)
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/gpt-fixture-tiered",
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "tiered_pricing": [{"input_cost_per_token": 1e-9, "output_cost_per_token": 1e-9, "range": [0, 1000]}],
        },
    )
    monkeypatch.setitem(litellm.models_by_provider, "openai", (*denied_rows, "openai/gpt-fixture-tiered"))
    chat_route: Final = respx_mock.post(_OPENAI_CHAT_URL).mock(side_effect=_answers_only_the_tier_priced_model)
    litellm_params: Final[dict[str, object]] = {"model": "openai/*", "api_key": "fake-key"}

    response: Final = await ahealth_check(
        update_litellm_params_for_health_check({}, dict(litellm_params)),
        mode=resolve_health_check_mode({}, litellm_params),
    )

    assert response == {}
    assert _sent_models(chat_route) == ["gpt-fixture-tiered"]


@pytest.mark.asyncio
async def test_wildcard_health_check_with_no_cost_map_model_of_its_mode_or_chat_names_both_in_the_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _register_catalog(monkeypatch, "voyage", {"voyage/voyage-fixture-rerank": ("rerank", 1e-9)})

    response: Final = await ahealth_check({"model": "voyage/voyage-fixture-*", "api_key": "fake-key"}, mode="embedding")

    assert "the cost map has no embedding or chat model for this provider" in response["error"], response


@pytest.mark.asyncio
async def test_rerank_mode_wildcard_health_check_probes_a_served_rerank_model_on_the_rerank_api(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _register_catalog(
        monkeypatch,
        "cohere",
        {
            "rerank-fixture-pro": ("rerank", 2e-9),
            "rerank-fixture-fast": ("rerank", 1e-9),
            "embed-fixture": ("embedding", 1e-10),
        },
    )
    upstream: Final = respx_mock.post("https://api.cohere.com/v2/rerank").respond(
        json={
            "id": "rerank-health",
            "results": [{"index": 0, "relevance_score": 0.7}],
            "meta": {"billed_units": {"search_units": 1}},
        }
    )

    response: Final = await ahealth_check(
        {"model": "cohere/rerank-fixture-*", "api_key": "fake-key"}, mode="rerank", prompt="health check"
    )

    assert "error" not in response, response
    assert _sent_models(upstream) == ["rerank-fixture-fast"]
    assert json.loads(upstream.calls.last.request.content)["query"] == "health check"


@pytest.mark.asyncio
async def test_rerank_mode_wildcard_health_check_tries_query_priced_models_cheapest_first_and_unpriced_ones_last(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    rows: Final = {
        "rerank-fixture-a": {"input_cost_per_query": 2e-3},
        "rerank-fixture-b": {},
        "rerank-fixture-c": {"input_cost_per_query": 1e-3},
        "rerank-fixture-d": {"tiered_pricing": [{"input_cost_per_query": 3e-3, "max_results_range": [0, 10]}]},
        "rerank-fixture-e": {"tiered_pricing": [{"max_results_range": [0, 10]}]},
    }
    for model, prices in rows.items():
        monkeypatch.setitem(litellm.model_cost, model, {"litellm_provider": "cohere", "mode": "rerank", **prices})
    monkeypatch.setitem(litellm.models_by_provider, "cohere", tuple(rows))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.cohere.com/v2/rerank").respond(
        404, json={"message": "fixture model not found"}
    )

    response: Final = await ahealth_check(
        {"model": "cohere/rerank-fixture-*", "api_key": "fake-key"}, mode="rerank", prompt="health check"
    )

    assert "error" in response, response
    assert _sent_models(upstream) == [
        "rerank-fixture-c",
        "rerank-fixture-a",
        "rerank-fixture-d",
        "rerank-fixture-b",
        "rerank-fixture-e",
    ]


@pytest.mark.asyncio
async def test_decisions_mode_wildcard_health_check_probes_legacy_evaluation_rows_on_the_decisions_api(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _register_catalog(
        monkeypatch,
        "perplexity",
        {
            "perplexity/pplx-decider-fixture-pro": ("decisions", 2e-9),
            "perplexity/pplx-decider-fixture-lite": ("evaluation", 1e-9),
            "perplexity/sonar-fixture": ("chat", 1e-10),
        },
    )
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/decisions").respond(
        json={
            "model": "perplexity/pplx-decider-fixture-lite",
            "answers": {"reachable": {"type": "noul", "noul": 1.0}},
            "usage": {"input_tokens": 12, "output_tokens": 1},
        }
    )
    chat_route: Final = respx_mock.post("https://api.perplexity.ai/chat/completions").respond(
        json=dict(CHAT_COMPLETION_BODY)
    )

    response: Final = await ahealth_check(
        {"model": "perplexity/pplx-decider-fixture-*", "api_key": "fake-key"}, mode="decisions"
    )

    assert "error" not in response, response
    assert _sent_models(upstream) == ["pplx-decider-fixture-lite"]
    assert chat_route.call_count == 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("wildcard_catalog")
@pytest.mark.parametrize("mode", ["embedding", "moderation"])
async def test_wildcard_health_check_without_a_served_model_of_its_mode_keeps_the_chat_probe(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, mode: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post(f"{_DATABRICKS_FIXTURE_API_BASE}/chat/completions").respond(
        json=dict(CHAT_COMPLETION_BODY)
    )

    response: Final = await ahealth_check(
        {
            "model": "databricks/databricks-claude-*",
            "api_key": "fake-key",
            "api_base": _DATABRICKS_FIXTURE_API_BASE,
            "messages": [{"role": "user", "content": "What is 1 + 1?"}],
        },
        mode=mode,
    )

    assert response == {}
    assert _sent_models(upstream) == ["databricks-claude-fixture-a"]


_RESPONSES_API_BODY: Final = MappingProxyType(
    {
        "id": "resp_health",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": "gpt-fixture-mini",
        "output": [
            {
                "type": "message",
                "id": "msg_health",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "2", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
    }
)
_TEXT_COMPLETION_BODY: Final = MappingProxyType(
    {
        "id": "cmpl-health",
        "object": "text_completion",
        "created": 1700000000,
        "model": "gpt-fixture-mini",
        "choices": [{"text": "2", "index": 0, "logprobs": None, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }
)


@pytest.mark.asyncio
async def test_responses_mode_wildcard_health_check_probes_the_chat_probe_model_over_a_cheaper_first_price_tier(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    first_tier_costs: Final = {"openai/gpt-fixture-flash": 5e-9, "openai/gpt-fixture-thinking-flash": 1e-9}
    for model, first_tier_cost in first_tier_costs.items():
        monkeypatch.setitem(
            litellm.model_cost,
            model,
            {
                "litellm_provider": "openai",
                "mode": "chat",
                "tiered_pricing": [
                    {"input_cost_per_token": first_tier_cost, "output_cost_per_token": first_tier_cost, "range": [0, 1]}
                ],
            },
        )
    monkeypatch.setitem(litellm.models_by_provider, "openai", tuple(first_tier_costs))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    chat_route: Final = respx_mock.post(_OPENAI_CHAT_URL).respond(json=dict(CHAT_COMPLETION_BODY))
    responses_route: Final = respx_mock.post(_OPENAI_RESPONSES_URL).respond(json=dict(_RESPONSES_API_BODY))

    chat_response: Final = await ahealth_check({"model": "openai/gpt-fixture-*", "api_key": "fake-key"}, mode="chat")
    responses_response: Final = await ahealth_check(
        {"model": "openai/gpt-fixture-*", "api_key": "fake-key"}, mode="responses"
    )

    assert "error" not in chat_response, chat_response
    assert "error" not in responses_response, responses_response
    assert _sent_models(responses_route) == _sent_models(chat_route)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "url", "body", "token_cap_param"),
    [
        ("responses", _OPENAI_RESPONSES_URL, _RESPONSES_API_BODY, "max_output_tokens"),
        ("completion", "https://api.openai.com/v1/completions", _TEXT_COMPLETION_BODY, "max_tokens"),
    ],
)
async def test_text_generating_mode_wildcard_health_check_caps_the_probe_output_tokens(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    mode: str,
    url: str,
    body: Mapping[str, object],
    token_cap_param: str,
) -> None:
    _register_catalog(monkeypatch, "openai", {"openai/gpt-fixture-mini": (mode, 1e-9)})
    upstream: Final = respx_mock.post(url).respond(json=dict(body))

    response: Final = await ahealth_check({"model": "openai/gpt-fixture-*", "api_key": "fake-key"}, mode=mode)

    assert "error" not in response, response
    assert json.loads(upstream.calls.last.request.content)[token_cap_param] == 16


def _text_completion_from_the_fallback_model_only(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content)["model"] != "gpt-fixture-fallback":
        return _model_not_found(request)
    return httpx.Response(200, json=dict(_TEXT_COMPLETION_BODY))


@pytest.mark.asyncio
async def test_text_completion_wildcard_health_check_reports_its_own_model_whatever_the_deployment_fallbacks(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _register_catalog(monkeypatch, "openai", {"openai/gpt-fixture-mini": ("completion", 1e-9)})
    completions_route: Final = respx_mock.post("https://api.openai.com/v1/completions").mock(
        side_effect=_text_completion_from_the_fallback_model_only
    )
    chat_route: Final = respx_mock.post(_OPENAI_CHAT_URL).respond(json=dict(CHAT_COMPLETION_BODY))

    response: Final = await ahealth_check(
        {
            "model": "openai/gpt-fixture-*",
            "api_key": "fake-key",
            "fallbacks": [{"model": "openai/gpt-fixture-fallback", "api_key": "fake-key"}],
        },
        mode="completion",
    )

    assert "gpt-fixture-mini does not exist" in response.get("error", ""), response
    assert _sent_models(completions_route) == ["gpt-fixture-mini"]
    assert not chat_route.called


@pytest.mark.asyncio
async def test_responses_mode_wildcard_health_check_probes_a_cheaper_served_chat_model_on_the_responses_api(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _register_catalog(
        monkeypatch,
        "openai",
        {"openai/gpt-fixture-deep-research": ("responses", 2e-9), "openai/gpt-fixture-nano": ("chat", 1e-9)},
    )
    responses_route: Final = respx_mock.post(_OPENAI_RESPONSES_URL).respond(json=dict(_RESPONSES_API_BODY))
    chat_route: Final = respx_mock.post(_OPENAI_CHAT_URL).respond(json=dict(CHAT_COMPLETION_BODY))

    response: Final = await ahealth_check({"model": "openai/gpt-fixture-*", "api_key": "fake-key"}, mode="responses")

    assert "error" not in response, response
    assert _sent_models(responses_route) == ["gpt-fixture-nano"]
    assert chat_route.call_count == 0
