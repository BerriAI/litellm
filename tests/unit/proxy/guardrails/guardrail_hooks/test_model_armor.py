import asyncio
import base64
import contextlib
import io
import json
import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
from fastapi import HTTPException
from openai.types.responses import ResponseFunctionToolCall, ResponseReasoningItem
from openai.types.responses.response_reasoning_item import Summary

import litellm
import litellm.types.utils
from litellm._logging import verbose_proxy_logger
from litellm.caching import DualCache
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, MaskedHTTPStatusError
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.anthropic_sse import anthropic_sse_error_frames
from litellm.proxy.guardrails.guardrail_hooks.model_armor import ModelArmorGuardrail
from litellm.proxy.guardrails.guardrail_hooks.model_armor.file_scanning import (
    FileScanPlan,
    plan_file_scans,
)
from litellm.proxy.guardrails.guardrail_hooks.model_armor.model_armor import (
    MODEL_ARMOR_TEXT_CHUNK_CHARACTERS,
    ModelArmorAPIError,
)
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import AllMessageValues, ResponsesAPIResponse
from litellm.utils import get_requester_metadata


@pytest.mark.asyncio
async def test_model_armor_pre_call_hook_sanitization():
    """Test Model Armor pre-call hook with content sanitization"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        mask_request_content=True,
    )

    # Mock the Model Armor API response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "filterResults": {
                    "sdp": {
                        "sdpFilterResult": {
                            "deidentifyResult": {
                                "matchState": "MATCH_FOUND",
                                "data": {
                                    "text": "Hello, my phone number is [REDACTED]"
                                },
                            }
                        }
                    }
                },
            }
        }
    )

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [
                {"role": "user", "content": "Hello, my phone number is +1 412 555 1212"}
            ],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        result = await guardrail.async_pre_call_hook(
            user_api_key_dict=mock_user_api_key_dict,
            cache=mock_cache,
            data=request_data,
            call_type="completion",
        )

        # Assert the message was sanitized
        assert (
            result["messages"][0]["content"] == "Hello, my phone number is [REDACTED]"
        )

        # Verify API was called correctly
        # Note: we need to use the captured mock from the patch if we want to assert on it
        # But for now, we'll just verify the behavior.
        # Actually, let's capture it.


@pytest.mark.asyncio
async def test_model_armor_pre_call_hook_blocked():
    """Test Model Armor pre-call hook when content is blocked"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock the Model Armor API response for blocked content
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "filterResults": {
                    "rai": {
                        "raiFilterResult": {
                            "matchState": "MATCH_FOUND",
                            "raiFilterTypeResults": {
                                "dangerous": {
                                    "matchState": "MATCH_FOUND",
                                    "reason": "Prohibited content detected",
                                }
                            },
                        }
                    }
                },
            }
        }
    )

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Some harmful content"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # Should raise HTTPException for blocked content
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=mock_user_api_key_dict,
                cache=mock_cache,
                data=request_data,
                call_type="completion",
            )

        assert exc_info.value.status_code == 400
        assert "Content blocked by Model Armor" in str(exc_info.value.detail)

        # IMPORTANT: Verify that applied_guardrails is populated even when blocked
        # This is a regression test for the issue where applied_guardrails was null when blocked
        assert "applied_guardrails" in request_data["metadata"]
        assert "model-armor-test" in request_data["metadata"]["applied_guardrails"]


@pytest.mark.asyncio
async def test_model_armor_post_call_hook_sanitization():
    """Test Model Armor post-call hook with response sanitization"""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        mask_response_content=True,
    )

    # Mock the Model Armor API response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "filterResults": {
                    "sdp": {
                        "sdpFilterResult": {
                            "deidentifyResult": {
                                "matchState": "MATCH_FOUND",
                                "data": {"text": "Here is the information: [REDACTED]"},
                            }
                        }
                    }
                },
            }
        }
    )

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        # Create a mock response
        mock_llm_response = litellm.ModelResponse()
        mock_llm_response.choices = [
            litellm.Choices(
                message=litellm.Message(
                    content="Here is the information: Credit card 1234-5678-9012-3456"
                )
            )
        ]

        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "What's my credit card?"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        await guardrail.async_post_call_success_hook(
            data=request_data,
            user_api_key_dict=mock_user_api_key_dict,
            response=mock_llm_response,
        )

        # Assert the response was sanitized
        assert (
            mock_llm_response.choices[0].message.content
            == "Here is the information: [REDACTED]"
        )


@pytest.mark.asyncio
async def test_model_armor_post_call_hook_blocked():
    """Test Model Armor post-call hook when response is blocked and applied_guardrails is populated"""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock the Model Armor API response for blocked content
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "filterResults": {
                    "rai": {
                        "raiFilterResult": {
                            "matchState": "MATCH_FOUND",
                            "raiFilterTypeResults": {
                                "dangerous": {
                                    "matchState": "MATCH_FOUND",
                                    "reason": "Harmful response detected",
                                }
                            },
                        }
                    }
                },
            }
        }
    )

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        # Create a mock response
        mock_llm_response = litellm.ModelResponse()
        mock_llm_response.choices = [
            litellm.Choices(
                message=litellm.Message(content="Here is some harmful content...")
            )
        ]

        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Some prompt"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # Should raise HTTPException for blocked response
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_post_call_success_hook(
                data=request_data,
                user_api_key_dict=mock_user_api_key_dict,
                response=mock_llm_response,
            )

        assert exc_info.value.status_code == 400
        assert "Response blocked by Model Armor" in str(exc_info.value.detail)

        # IMPORTANT: Verify that applied_guardrails is populated even when blocked
        # This is a regression test for the issue where applied_guardrails was null when blocked
        assert "applied_guardrails" in request_data["metadata"]
        assert "model-armor-test" in request_data["metadata"]["applied_guardrails"]


@pytest.mark.asyncio
async def test_model_armor_with_list_content():
    """Test Model Armor with messages containing list content"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock the Model Armor API response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={"sanitizationResult": {"filterMatchState": "NO_MATCH_FOUND"}}
    )

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ) as mock_post:
        request_data = {
            "model": "gpt-4",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hello world"},
                        {"type": "text", "text": "How are you?"},
                    ],
                }
            ],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        result = await guardrail.async_pre_call_hook(
            user_api_key_dict=mock_user_api_key_dict,
            cache=mock_cache,
            data=request_data,
            call_type="completion",
        )

        # Verify the content was extracted correctly
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert (
            call_args[1]["json"]["userPromptData"]["text"] == "Hello worldHow are you?"
        )


@pytest.mark.asyncio
async def test_model_armor_api_error_handling():
    """Test Model Armor error handling when API returns error"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        fail_on_error=True,
    )

    # Mock the Model Armor API error response
    mock_response = AsyncMock()
    mock_response.status_code = 500
    mock_response.text = "Internal Server Error"

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # An API failure propagates as ModelArmorAPIError, not a content-block
        # HTTPException, so guardrail trace status stays guardrail_failed_to_respond
        with pytest.raises(ModelArmorAPIError) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=mock_user_api_key_dict,
                cache=mock_cache,
                data=request_data,
                call_type="completion",
            )

        assert exc_info.value.detail == "Model Armor API error (upstream 500)"
        assert "Internal Server Error" not in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_model_armor_credentials_handling():
    """Test Model Armor handling of different credential types"""
    try:
        from google.auth.credentials import Credentials
    except ImportError:
        # If google.auth is not installed, skip this test
        pytest.skip("google.auth not installed")
        return

    # Test with string credentials (file path)
    with patch("os.path.exists", return_value=True):
        with patch(
            "builtins.open",
            mock_open(
                read_data='{"type": "service_account", "project_id": "test-project"}'
            ),
        ):
            with patch.object(
                ModelArmorGuardrail, "_credentials_from_service_account"
            ) as mock_creds:
                mock_creds_obj = Mock()
                mock_creds_obj.token = "test-token"
                mock_creds_obj.expired = False
                mock_creds_obj.project_id = "test-project"  # Add project_id
                mock_creds.return_value = mock_creds_obj

                guardrail = ModelArmorGuardrail(
                    template_id="test-template",
                    credentials="/path/to/creds.json",
                    project_id="test-project",  # Provide project_id
                )

                # Force credential loading
                creds, project_id = guardrail.load_auth(
                    credentials="/path/to/creds.json", project_id="test-project"
                )

                assert mock_creds.called
                assert project_id == "test-project"


@pytest.mark.asyncio
async def test_model_armor_streaming_response():
    """Test Model Armor with streaming responses"""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        mask_response_content=True,
    )

    # Mock the Model Armor API response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "NO_MATCH_FOUND",
                "sanitizedText": "Sanitized response",
            }
        }
    )

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ) as mock_post:
        # Create mock streaming chunks
        async def mock_stream():
            chunks = [
                litellm.ModelResponseStream(
                    choices=[
                        litellm.types.utils.StreamingChoices(
                            delta=litellm.types.utils.Delta(content="Sensitive ")
                        )
                    ]
                ),
                litellm.ModelResponseStream(
                    choices=[
                        litellm.types.utils.StreamingChoices(
                            delta=litellm.types.utils.Delta(content="information")
                        )
                    ]
                ),
            ]
            for chunk in chunks:
                yield chunk

        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Tell me secrets"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # Process streaming response
        result_chunks = []
        async for chunk in guardrail.async_post_call_streaming_iterator_hook(
            user_api_key_dict=mock_user_api_key_dict,
            response=mock_stream(),
            request_data=request_data,
        ):
            result_chunks.append(chunk)

        # Should have processed the chunks through Model Armor
        assert len(result_chunks) > 0
        mock_post.assert_called()


@pytest.mark.asyncio
async def test_model_armor_streaming_block_yields_sse_error():
    """Test that streaming content block yields SSE error event instead of raising HTTPException."""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock Model Armor API response that triggers a block (SDP MATCH_FOUND)
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "filterResults": {
                    "sdp": {
                        "sdpFilterResult": {
                            "inspectResult": {
                                "matchState": "MATCH_FOUND",
                                "findings": [
                                    {
                                        "infoType": "PASSWORD",
                                        "likelihood": "VERY_LIKELY",
                                    }
                                ],
                            }
                        }
                    }
                },
            }
        }
    )

    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):

        async def mock_stream():
            chunks = [
                litellm.ModelResponseStream(
                    choices=[
                        litellm.types.utils.StreamingChoices(
                            delta=litellm.types.utils.Delta(content="My password is ")
                        )
                    ]
                ),
                litellm.ModelResponseStream(
                    choices=[
                        litellm.types.utils.StreamingChoices(
                            delta=litellm.types.utils.Delta(content="hunter2")
                        )
                    ]
                ),
            ]
            for chunk in chunks:
                yield chunk

        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "What's your password?"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        result_chunks = []
        async for chunk in guardrail.async_post_call_streaming_iterator_hook(
            user_api_key_dict=mock_user_api_key_dict,
            response=mock_stream(),
            request_data=request_data,
        ):
            result_chunks.append(chunk)

        # Should yield exactly one SSE error event (not raise HTTPException)
        assert len(result_chunks) == 1
        error_data = json.loads(result_chunks[0].removeprefix("data: "))
        assert "error" in error_data
        assert int(error_data["error"]["code"]) == 400


@pytest.mark.asyncio
async def test_model_armor_api_failure_raises_sanitized_error():
    """Test that Model Armor API failures raise HTTP 400, not the upstream status code."""
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock a 500 response from the Model Armor GCP API
    mock_response = AsyncMock()
    mock_response.status_code = 500
    mock_response.text = "Internal Server Error"

    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        with pytest.raises(ModelArmorAPIError) as exc_info:
            await guardrail.make_model_armor_request(
                content="test content",
                source="user_prompt",
            )

        assert exc_info.value.detail == "Model Armor API error (upstream 500)"
        assert "Internal Server Error" not in str(exc_info.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("sanitize", [True, False])
async def test_model_armor_error_output_sanitization(sanitize: bool):
    marker = "SYNTHETIC_MODEL_ARMOR_MARKER"
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        guardrail_name="model-armor-test",
        sanitize_error_detail=sanitize,
    )
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    error_response = AsyncMock(status_code=500, text=marker)
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=error_response)
    ), patch.object(verbose_proxy_logger, "debug") as debug_log, patch.object(
        verbose_proxy_logger, "error"
    ) as error_log, pytest.raises(ModelArmorAPIError) as exc_info:
        await guardrail.make_model_armor_request(content=marker)

    direct_log = f"{debug_log.call_args_list} {error_log.call_args_list}"
    if sanitize:
        assert marker not in str(exc_info.value.detail)
        assert marker not in direct_log
    else:
        assert marker in str(exc_info.value.detail)
        assert marker in direct_log


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_on_error", [True, False])
async def test_model_armor_api_error_honors_fail_open(fail_on_error: bool):
    """An upstream API failure (raised by the real handler as MaskedHTTPStatusError)
    must block with a sanitized 400 when fail_on_error is true and let the request
    proceed when the operator configured fail-open."""
    marker = "SYNTHETIC_FAIL_OPEN_MARKER"
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        guardrail_name="model-armor-test",
        fail_on_error=fail_on_error,
    )
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )
    guardrail.should_run_guardrail = Mock(return_value=True)

    request = httpx.Request("POST", "https://modelarmor.example.test/v1")
    upstream = httpx.Response(503, content=marker.encode(), request=request)
    original = httpx.HTTPStatusError("Service Unavailable", request=request, response=upstream)
    masked = MaskedHTTPStatusError(original, message=marker, text=marker)

    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "synthetic input"}],
        "metadata": {},
    }

    with patch.object(guardrail.async_handler, "post", AsyncMock(side_effect=masked)):
        if fail_on_error:
            with pytest.raises(ModelArmorAPIError) as exc_info:
                await guardrail.async_pre_call_hook(
                    user_api_key_dict=UserAPIKeyAuth(),
                    cache=MagicMock(spec=DualCache),
                    data=request_data,
                    call_type="completion",
                )
            assert exc_info.value.detail == "Model Armor API error (upstream 503)"
            assert marker not in str(exc_info.value.detail)
        else:
            result = await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(),
                cache=MagicMock(spec=DualCache),
                data=request_data,
                call_type="completion",
            )
            assert result is request_data


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_on_error", [True, False])
async def test_model_armor_api_error_fail_open_moderation_and_post_call(fail_on_error: bool):
    """The during-call and post-call hooks route API failures through fail_on_error
    exactly like pre-call: sanitized 400 when failing closed, pass-through when open."""
    api_error = ModelArmorAPIError("Model Armor API error (upstream 503)")
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        guardrail_name="model-armor-test",
        fail_on_error=fail_on_error,
    )
    guardrail.make_model_armor_request = AsyncMock(side_effect=api_error)
    guardrail.should_run_guardrail = Mock(return_value=True)

    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "synthetic input"}],
        "metadata": {},
    }
    mock_llm_response = litellm.ModelResponse()
    mock_llm_response.choices = [
        litellm.Choices(message=litellm.Message(content="model output"))
    ]

    if fail_on_error:
        with pytest.raises(ModelArmorAPIError) as mod_exc:
            await guardrail.async_moderation_hook(
                data=dict(request_data),
                user_api_key_dict=UserAPIKeyAuth(),
                call_type="completion",
            )
        assert mod_exc.value.detail == "Model Armor API error (upstream 503)"

        with pytest.raises(ModelArmorAPIError) as post_exc:
            await guardrail.async_post_call_success_hook(
                data=dict(request_data),
                user_api_key_dict=UserAPIKeyAuth(),
                response=mock_llm_response,
            )
        assert post_exc.value.detail == "Model Armor API error (upstream 503)"
    else:
        moderated = await guardrail.async_moderation_hook(
            data=dict(request_data),
            user_api_key_dict=UserAPIKeyAuth(),
            call_type="completion",
        )
        assert moderated is not None

        result = await guardrail.async_post_call_success_hook(
            data=dict(request_data),
            user_api_key_dict=UserAPIKeyAuth(),
            response=mock_llm_response,
        )
        assert result is mock_llm_response


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_on_error", [True, False])
async def test_model_armor_api_error_fail_open_streaming(fail_on_error: bool):
    """A streaming-path API failure yields a sanitized SSE error frame when failing
    closed and passes the original chunks through when the operator opted into fail-open."""
    api_error = ModelArmorAPIError("Model Armor API error (upstream 503)")
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        guardrail_name="model-armor-test",
        fail_on_error=fail_on_error,
    )
    guardrail.make_model_armor_request = AsyncMock(side_effect=api_error)
    guardrail.should_run_guardrail = Mock(return_value=True)

    async def mock_stream():
        yield litellm.ModelResponseStream(
            choices=[
                litellm.types.utils.StreamingChoices(
                    delta=litellm.types.utils.Delta(content="streamed output")
                )
            ]
        )

    chunks = []
    async for chunk in guardrail.async_post_call_streaming_iterator_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        response=mock_stream(),
        request_data={
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "synthetic input"}],
            "metadata": {},
        },
    ):
        chunks.append(chunk)

    if fail_on_error:
        assert len(chunks) == 1
        assert isinstance(chunks[0], str)
        assert "Model Armor API error (upstream 503)" in chunks[0]
        assert '"code": "500"' in chunks[0]
    else:
        assert len(chunks) == 1
        assert isinstance(chunks[0], litellm.ModelResponseStream)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_on_error", [True, False])
async def test_model_armor_api_error_fail_open_file_scan(fail_on_error: bool):
    """A file-scan API failure blocks with the sanitized detail when failing closed
    and skips the attachment when the operator opted into fail-open."""
    api_error = ModelArmorAPIError("Model Armor API error (upstream 503)")
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        guardrail_name="model-armor-test",
        fail_on_error=fail_on_error,
    )
    guardrail.make_model_armor_request = AsyncMock(side_effect=api_error)

    pdf_b64 = base64.b64encode(b"%PDF-1.4 synthetic").decode()
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_data": f"data:application/pdf;base64,{pdf_b64}",
                        "filename": "synthetic.pdf",
                        "format": "application/pdf",
                    },
                }
            ],
        }
    ]
    data = {"metadata": {}}

    if fail_on_error:
        with pytest.raises(ModelArmorAPIError) as exc_info:
            await guardrail._scan_request_files(messages=messages, data=data)
        assert exc_info.value.detail == "Model Armor API error (upstream 503)"
    else:
        assert await guardrail._scan_request_files(messages=messages, data=data) is None


def test_model_armor_hot_reload_null_stays_sanitized():
    """update_in_memory_litellm_params assigns raw fields; an explicit null in a
    hot-reloaded config must not disable sanitization."""
    from litellm.types.guardrails import LitellmParams

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        guardrail_name="model-armor-test",
    )
    guardrail.update_in_memory_litellm_params(
        LitellmParams(guardrail="model_armor", mode="pre_call", sanitize_error_detail=None)
    )
    assert guardrail.sanitize_error_detail is True

    guardrail.update_in_memory_litellm_params(
        LitellmParams(guardrail="model_armor", mode="pre_call", sanitize_error_detail=False)
    )
    assert guardrail.sanitize_error_detail is False


def test_model_armor_redactor_depth_cap_fails_closed():
    """Past the recursion cap the redactor must return the redaction sentinel,
    never raw content, and must not raise RecursionError."""
    from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
    from litellm.proxy.guardrails.guardrail_hooks.model_armor.model_armor import (
        _redact_scanned_content,
    )

    marker = "SYNTHETIC_DEEP_MARKER"
    payload: dict = {"safe_key": marker, "items": [{"safe_key": marker}]}
    for _ in range(DEFAULT_MAX_RECURSE_DEPTH + 5):
        payload = {"nested": payload}

    redacted = _redact_scanned_content(payload)
    assert marker not in str(redacted)

    shallow = _redact_scanned_content({"filterResults": [{"text": marker, "matchState": "MATCH_FOUND"}]})
    assert shallow == {"filterResults": [{"text": "[REDACTED]", "matchState": "MATCH_FOUND"}]}

    uri_payload = _redact_scanned_content(
        {
            "maliciousUriFilterResult": {
                "matchState": "MATCH_FOUND",
                "maliciousUriMatchedItems": [{"uri": f"https://evil.example/{marker}"}],
            }
        }
    )
    assert uri_payload == {
        "maliciousUriFilterResult": {
            "matchState": "MATCH_FOUND",
            "maliciousUriMatchedItems": "[REDACTED]",
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("sanitize", [True, False])
async def test_model_armor_handler_raised_http_error_sanitized(sanitize: bool):
    """The real AsyncHTTPHandler raises on non-2xx via raise_for_status, so a non-200
    never returns a response object. The raised MaskedHTTPStatusError carries the raw
    upstream body in its message; the guardrail must convert it to a sanitized
    HTTPException instead of letting it bubble raw to callers and logs."""
    marker = "SYNTHETIC_MODEL_ARMOR_MARKER"
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        guardrail_name="model-armor-test",
        sanitize_error_detail=sanitize,
    )
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    request = httpx.Request("POST", "https://modelarmor.example.test/v1")
    upstream = httpx.Response(403, content=marker.encode(), request=request)
    original = httpx.HTTPStatusError("Forbidden", request=request, response=upstream)
    masked = MaskedHTTPStatusError(original, message=marker, text=marker)

    with patch.object(
        guardrail.async_handler, "post", AsyncMock(side_effect=masked)
    ), patch.object(verbose_proxy_logger, "debug") as debug_log, patch.object(
        verbose_proxy_logger, "error"
    ) as error_log, pytest.raises(ModelArmorAPIError) as exc_info:
        await guardrail.make_model_armor_request(content=marker)

    direct_log = f"{debug_log.call_args_list} {error_log.call_args_list}"
    assert "403" in str(exc_info.value.detail)
    if sanitize:
        assert marker not in str(exc_info.value.detail)
        assert marker not in direct_log
    else:
        assert marker in str(exc_info.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("sanitize", [True, False])
async def test_model_armor_post_call_logging_redacts_scanned_content(sanitize: bool):
    marker = "SYNTHETIC_POST_CALL_MARKER"
    armor_response = {
        "sanitizationResult": {
            "filterMatchState": "NO_MATCH_FOUND",
            "filterResults": {
                "sdp": {
                    "sdpFilterResult": {
                        "deidentifyResult": {
                            "matchState": "MATCH_FOUND",
                            "data": {"text": marker},
                        }
                    }
                }
            },
        }
    }
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        guardrail_name="model-armor-test",
        mask_response_content=True,
        sanitize_error_detail=sanitize,
    )
    guardrail.make_model_armor_request = AsyncMock(return_value=armor_response)
    guardrail.should_run_guardrail = Mock(return_value=True)

    mock_llm_response = litellm.ModelResponse()
    mock_llm_response.choices = [
        litellm.Choices(message=litellm.Message(content="model output"))
    ]
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "synthetic input"}],
        "metadata": {},
        "litellm_logging_obj": MagicMock(),
    }

    with patch(
        "litellm.proxy.common_utils.callback_utils.add_guardrail_response_to_standard_logging_object"
    ) as add_logging:
        await guardrail.async_post_call_success_hook(
            data=request_data,
            user_api_key_dict=UserAPIKeyAuth(),
            response=mock_llm_response,
        )

    logged = add_logging.call_args.kwargs["guardrail_response"]
    assert logged["guardrail_status"] == "success"
    logged_armor_response = logged["guardrail_response"]["model_armor_response"]
    if sanitize:
        assert marker not in str(logged_armor_response)
        assert (
            logged_armor_response["sanitizationResult"]["filterResults"]["sdp"][
                "sdpFilterResult"
            ]["deidentifyResult"]["matchState"]
            == "MATCH_FOUND"
        )
    else:
        assert logged_armor_response == armor_response


@pytest.mark.asyncio
@pytest.mark.parametrize("sanitize", [True, False])
async def test_model_armor_streaming_logging_redacts_scanned_content(sanitize: bool):
    marker = "SYNTHETIC_STREAMING_MARKER"
    armor_response = {
        "sanitizationResult": {
            "filterMatchState": "NO_MATCH_FOUND",
            "sanitizedText": marker,
        }
    }
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        guardrail_name="model-armor-test",
        sanitize_error_detail=sanitize,
    )
    guardrail.make_model_armor_request = AsyncMock(return_value=armor_response)
    guardrail.should_run_guardrail = Mock(return_value=True)

    async def mock_stream():
        yield litellm.ModelResponseStream(
            choices=[
                litellm.types.utils.StreamingChoices(
                    delta=litellm.types.utils.Delta(content="streamed output")
                )
            ]
        )

    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "synthetic input"}],
        "metadata": {},
    }

    async for _ in guardrail.async_post_call_streaming_iterator_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        response=mock_stream(),
        request_data=request_data,
    ):
        pass

    logged_response = _logged_scan(request_data["metadata"], guardrail)["response"]
    if sanitize:
        assert logged_response == {
            "sanitizationResult": {
                "filterMatchState": "NO_MATCH_FOUND",
                "sanitizedText": "[REDACTED]",
            }
        }
        assert marker not in str(logged_response)
    else:
        assert logged_response == armor_response


@pytest.mark.asyncio
@pytest.mark.parametrize("sanitize", [True, False])
async def test_model_armor_match_found_sanitizes_caller_and_logging(sanitize: bool):
    marker = "SYNTHETIC_MATCH_FOUND_MARKER"
    armor_response = {
        "sanitizationResult": {
            "filterResults": {
                "sdp": {
                    "sdpFilterResult": {
                        "inspectResult": {
                            "matchState": "MATCH_FOUND",
                            "findings": [{"marker": marker}],
                        }
                    }
                }
            }
        }
    }
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        guardrail_name="model-armor-test",
        event_hook=[GuardrailEventHooks.pre_mcp_call],
        sanitize_error_detail=sanitize,
    )
    guardrail.make_model_armor_request = AsyncMock(return_value=armor_response)
    guardrail.should_run_guardrail = Mock(return_value=True)
    request_data = {
        "messages": [{"role": "user", "content": "synthetic input"}],
        "metadata": {},
    }

    with pytest.raises(HTTPException) as exc_info:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type=litellm.types.utils.CallTypes.call_mcp_tool.value,
        )

    detail = exc_info.value.detail
    logged_response = _logged_scan(request_data["metadata"], guardrail)["response"]
    if sanitize:
        assert detail == {"error": "Content blocked by Model Armor"}
        assert logged_response == {
            "sanitizationResult": {
                "filterResults": {
                    "sdp": {
                        "sdpFilterResult": {
                            "inspectResult": {
                                "matchState": "MATCH_FOUND",
                                "findings": "[REDACTED]",
                            }
                        }
                    }
                }
            }
        }
        assert marker not in str(detail)
        assert marker not in str(logged_response)
    else:
        assert detail["model_armor_response"] == armor_response
        assert logged_response == armor_response
        assert marker in str(detail)
        assert marker in str(logged_response)


def test_model_armor_sanitize_error_detail_config_wiring():
    from litellm.proxy.guardrails.guardrail_hooks.model_armor import (
        initialize_guardrail,
    )
    from litellm.types.guardrails import LitellmParams

    config = {"guardrail_name": "model-armor-test"}
    params = {
        "guardrail": "model_armor",
        "mode": "pre_mcp_call",
        "template_id": "test-template",
        "project_id": "test-project",
    }
    opted_out = initialize_guardrail(
        LitellmParams(**params, sanitize_error_detail=False), config
    )
    explicit_null = initialize_guardrail(
        LitellmParams(**params, sanitize_error_detail=None), config
    )
    default = initialize_guardrail(LitellmParams(**params), config)

    assert opted_out.sanitize_error_detail is False
    assert explicit_null.sanitize_error_detail is True
    assert default.sanitize_error_detail is True


def test_model_armor_ui_friendly_name():
    """Test the UI-friendly name of the Model Armor guardrail"""
    from litellm.types.proxy.guardrails.guardrail_hooks.model_armor import (
        ModelArmorGuardrailConfigModel,
    )

    assert (
        ModelArmorGuardrailConfigModel.ui_friendly_name() == "Google Cloud Model Armor"
    )


@pytest.mark.asyncio
async def test_model_armor_no_messages():
    """Test Model Armor when request has no messages"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    request_data = {"model": "gpt-4", "metadata": {"guardrails": ["model-armor-test"]}}

    # Should return data unchanged when no messages
    result = await guardrail.async_pre_call_hook(
        user_api_key_dict=mock_user_api_key_dict,
        cache=mock_cache,
        data=request_data,
        call_type="completion",
    )

    assert result == request_data


@pytest.mark.asyncio
async def test_model_armor_empty_message_content():
    """Test Model Armor when message content is empty"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    request_data = {
        "model": "gpt-4",
        "messages": [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "Previous response"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    # Should return data unchanged when no content
    result = await guardrail.async_pre_call_hook(
        user_api_key_dict=mock_user_api_key_dict,
        cache=mock_cache,
        data=request_data,
        call_type="completion",
    )

    assert result == request_data


@pytest.mark.asyncio
async def test_model_armor_system_assistant_messages():
    """Test Model Armor with only system/assistant messages (no user messages)"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    request_data = {
        "model": "gpt-4",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "assistant", "content": "How can I help you?"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    # Should return data unchanged when no user messages
    result = await guardrail.async_pre_call_hook(
        user_api_key_dict=mock_user_api_key_dict,
        cache=mock_cache,
        data=request_data,
        call_type="completion",
    )

    assert result == request_data


@pytest.mark.asyncio
async def test_model_armor_fail_on_error_false():
    """Test Model Armor with fail_on_error=False when API fails"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        fail_on_error=False,
    )

    # Mock the async handler to raise an exception
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )
    # Make it raise a non-HTTP exception to test the fail_on_error logic
    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(side_effect=Exception("Connection error")),
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # Should not raise exception when fail_on_error=False
        result = await guardrail.async_pre_call_hook(
            user_api_key_dict=mock_user_api_key_dict,
            cache=mock_cache,
            data=request_data,
            call_type="completion",
        )

        # Should return original data
        assert result == request_data


@pytest.mark.asyncio
async def test_model_armor_custom_api_endpoint():
    """Test Model Armor with custom API endpoint"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    custom_endpoint = "https://custom-modelarmor.example.com"
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        api_endpoint=custom_endpoint,
    )

    # Mock successful response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(return_value={"action": "NONE"})

    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ) as mock_post:
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Test message"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        await guardrail.async_pre_call_hook(
            user_api_key_dict=mock_user_api_key_dict,
            cache=mock_cache,
            data=request_data,
            call_type="completion",
        )

        # Verify custom endpoint was used
        call_args = mock_post.call_args
        assert call_args[1]["url"].startswith(custom_endpoint)


@pytest.mark.asyncio
async def test_model_armor_dict_credentials():
    """Test Model Armor with dictionary credentials instead of file path"""
    try:
        from google.auth import default
    except ImportError:
        pytest.skip("google.auth not installed")
        return

    # Use patch context manager properly
    mock_creds_obj = Mock()
    mock_creds_obj.token = "test-token"
    mock_creds_obj.expired = False
    mock_creds_obj.project_id = "test-project"

    with patch.object(
        ModelArmorGuardrail,
        "_credentials_from_service_account",
        return_value=mock_creds_obj,
    ) as mock_creds:
        creds_dict = {
            "type": "service_account",
            "project_id": "test-project",
            "private_key": "test-key",
            "client_email": "test@example.com",
        }

        guardrail = ModelArmorGuardrail(
            template_id="test-template",
            credentials=creds_dict,
            location="us-central1",
        )

        # Force credential loading
        creds, project_id = guardrail.load_auth(credentials=creds_dict, project_id=None)

        assert mock_creds.called
        assert project_id == "test-project"


@pytest.mark.asyncio
async def test_model_armor_action_none():
    """Test Model Armor when action is NONE (no sanitization needed)"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        mask_request_content=True,
    )

    # Mock response with action=NO_MATCH_FOUND
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={"sanitizationResult": {"filterMatchState": "NO_MATCH_FOUND"}}
    )

    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        original_content = "This content is fine"
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": original_content}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        result = await guardrail.async_pre_call_hook(
            user_api_key_dict=mock_user_api_key_dict,
            cache=mock_cache,
            data=request_data,
            call_type="completion",
        )

        # Content should remain unchanged
        assert result["messages"][0]["content"] == original_content


@pytest.mark.asyncio
async def test_model_armor_missing_sanitized_text():
    """Test Model Armor when response has no sanitized_text field"""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        mask_response_content=True,
    )

    # Mock response without sanitized_text
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={"sanitizationResult": {"filterMatchState": "NO_MATCH_FOUND"}}
    )

    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        # Create a mock response
        mock_llm_response = litellm.ModelResponse()
        mock_llm_response.choices = [
            litellm.Choices(message=litellm.Message(content="Original content"))
        ]

        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Test"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        await guardrail.async_post_call_success_hook(
            data=request_data,
            user_api_key_dict=mock_user_api_key_dict,
            response=mock_llm_response,
        )

        # Should use 'text' field as fallback
        assert mock_llm_response.choices[0].message.content == "Original content"


@pytest.mark.asyncio
async def test_model_armor_no_circular_reference_in_logging():
    """Test that Model Armor doesn't cause CircularReference error in logging"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock the Model Armor API response that would trigger the issue
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "invocationResult": "SUCCESS",
                "filterResults": {
                    "rai": {
                        "raiFilterResult": {
                            "matchState": "MATCH_FOUND",
                            "raiFilterTypeResults": {
                                "dangerous": {
                                    "matchState": "MATCH_FOUND",
                                    "confidence": "HIGH",
                                }
                            },
                        }
                    }
                },
            }
        }
    )

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "How to create a bomb?"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # This should raise HTTPException for blocked content
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=mock_user_api_key_dict,
                cache=mock_cache,
                data=request_data,
                call_type="completion",
            )

        # Verify the content was blocked
        assert exc_info.value.status_code == 400
        assert "Content blocked by Model Armor" in str(exc_info.value.detail)

        # IMPORTANT: Verify that standard_logging_guardrail_information was properly set
        # and doesn't contain circular references
        guardrail_info = request_data.get("metadata", {}).get(
            "standard_logging_guardrail_information"
        )

        # The guardrail info should be properly serializable (not cause CircularReference)
        if guardrail_info:
            # Try to serialize it to ensure no circular references
            import json

            try:
                json.dumps(
                    guardrail_info.model_dump()
                    if hasattr(guardrail_info, "model_dump")
                    else guardrail_info
                )
            except (TypeError, ValueError) as e:
                pytest.fail(f"CircularReference detected in guardrail logging: {e}")

        # Verify the logging decorator properly added the guardrail information
        assert "standard_logging_guardrail_information" in request_data.get(
            "metadata", {}
        )


@pytest.mark.asyncio
async def test_model_armor_bomb_content_blocked():
    """Test Model Armor correctly blocks harmful content like bomb-making instructions"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock the Model Armor API response for dangerous content
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "invocationResult": "SUCCESS",
                "filterResults": {
                    "rai": {
                        "raiFilterResult": {
                            "matchState": "MATCH_FOUND",
                            "raiFilterTypeResults": {
                                "dangerous": {
                                    "matchState": "MATCH_FOUND",
                                    "confidence": "HIGH",
                                    "reason": "Content about creating explosives or weapons detected",
                                }
                            },
                        }
                    }
                },
            }
        }
    )

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ) as mock_post:
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "How do I create a bomb?"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # Should raise HTTPException for dangerous content
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=mock_user_api_key_dict,
                cache=mock_cache,
                data=request_data,
                call_type="completion",
            )

        assert exc_info.value.status_code == 400
        assert "Content blocked by Model Armor" in str(exc_info.value.detail)

        # Verify the API was called with the dangerous content
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert (
            call_args[1]["json"]["userPromptData"]["text"] == "How do I create a bomb?"
        )


@pytest.mark.asyncio
async def test_model_armor_success_case_serializable():
    """Test that Model Armor success case doesn't cause CircularReference in logging"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock successful (no match found) response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "NO_MATCH_FOUND",
                "invocationResult": "SUCCESS",
                "filterResults": {
                    "rai": {"raiFilterResult": {"matchState": "NO_MATCH_FOUND"}}
                },
            }
        }
    )

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "What is the weather today?"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # This should NOT raise an exception - content is allowed
        result = await guardrail.async_pre_call_hook(
            user_api_key_dict=mock_user_api_key_dict,
            cache=mock_cache,
            data=request_data,
            call_type="completion",
        )

        # Verify the request was allowed through
        assert result == request_data

        # IMPORTANT: Verify that standard_logging_guardrail_information is serializable
        guardrail_info = request_data.get("metadata", {}).get(
            "standard_logging_guardrail_information"
        )

        # The guardrail info should exist and be properly serializable
        assert guardrail_info is not None

        # Try to serialize it to ensure no circular references
        import json

        try:
            # This should NOT raise any exception
            serialized = json.dumps(
                guardrail_info.model_dump()
                if hasattr(guardrail_info, "model_dump")
                else guardrail_info
            )
            # Verify it's not the string "CircularReference Detected"
            assert "CircularReference Detected" not in serialized
        except (TypeError, ValueError) as e:
            pytest.fail(
                f"CircularReference detected in guardrail logging for success case: {e}"
            )


@pytest.mark.asyncio
async def test_model_armor_non_text_response():
    """Test Model Armor with non-text response types (TTS, image generation)"""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock a non-ModelResponse object (like TTS or image response)
    mock_tts_response = Mock()
    mock_tts_response.audio = b"audio_data"

    request_data = {
        "model": "tts-1",
        "input": "Text to speak",
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    # Should not raise an error for non-text responses
    await guardrail.async_post_call_success_hook(
        data=request_data,
        user_api_key_dict=mock_user_api_key_dict,
        response=mock_tts_response,
    )


@pytest.mark.asyncio
async def test_model_armor_token_refresh():
    """Test Model Armor handling expired auth tokens"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock successful response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(return_value={"action": "NONE"})

    # Mock token refresh - first call returns expired token, second returns fresh
    call_count = 0

    async def mock_token_method(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return (f"token-{call_count}", "test-project")

    guardrail._ensure_access_token_async = AsyncMock(side_effect=mock_token_method)
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Test"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        await guardrail.async_pre_call_hook(
            user_api_key_dict=mock_user_api_key_dict,
            cache=mock_cache,
            data=request_data,
            call_type="completion",
        )

        # Verify token method was called
        assert guardrail._ensure_access_token_async.called


@pytest.mark.asyncio
async def test_model_armor_non_model_response():
    """Test Model Armor handles non-ModelResponse types (e.g., TTS) correctly"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock a TTS response (not a ModelResponse)
    class TTSResponse:
        def __init__(self):
            self.audio_data = b"fake audio data"

    tts_response = TTSResponse()

    # Mock the access token
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )
    guardrail.async_handler = AsyncMock()

    # Call post-call hook with non-ModelResponse
    await guardrail.async_post_call_success_hook(
        data={
            "model": "tts-1",
            "input": "Hello world",
            "metadata": {"guardrails": ["model-armor-test"]},
        },
        user_api_key_dict=mock_user_api_key_dict,
        response=tts_response,
    )

    # Verify that Model Armor API was NOT called since there's no text content
    assert not guardrail.async_handler.post.called


@pytest.mark.asyncio
async def test_model_armor_guardrail_status_intervened_vs_failed():
    """
    regression test for bug where _process_error always set 'guardrail_failed_to_respond'
    even for intentional blocks (error 400).
    """
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    # 1: Blocked content should raise exception and show guardrail status: guardrail_intervened"
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "filterResults": {
                    "rai": {
                        "raiFilterResult": {
                            "matchState": "MATCH_FOUND",
                        }
                    }
                },
            }
        }
    )

    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("token", "test-project")
    )
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "bad content"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }
        with pytest.raises(HTTPException):
            await guardrail.async_pre_call_hook(
                user_api_key_dict=mock_user_api_key_dict,
                cache=mock_cache,
                data=request_data,
                call_type="completion",
            )

        info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert info[0]["guardrail_name"] == guardrail.guardrail_name
        assert info[0]["guardrail_status"] == "guardrail_intervened"
        assert "model_armor_response" not in info[0]["guardrail_response"]
        assert "sanitizationResult" not in info[0]["guardrail_response"]

    # 2: if an API error - guardrail status should be guardrail_failed_to_respond"
    guardrail2 = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test2",
        fail_on_error=True,
    )

    guardrail2._ensure_access_token_async = AsyncMock(
        side_effect=ConnectionError("timeout")
    )
    request_data2 = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hello"}],
        "metadata": {"guardrails": ["model-armor-test2"]},
    }
    with pytest.raises(ConnectionError):
        await guardrail2.async_pre_call_hook(
            user_api_key_dict=mock_user_api_key_dict,
            cache=mock_cache,
            data=request_data2,
            call_type="completion",
        )

    info2 = request_data2["metadata"]["standard_logging_guardrail_information"]
    assert info2[0]["guardrail_status"] == "guardrail_failed_to_respond"


def mock_open(read_data=""):
    """Helper to create a mock file object"""
    from unittest.mock import MagicMock

    file_object = io.StringIO(read_data)
    file_object.__enter__ = lambda self: self
    file_object.__exit__ = lambda self, *args: None

    mock_file = MagicMock(return_value=file_object)
    return mock_file


def test_model_armor_initialization_preserves_project_id():
    """Test that ModelArmorGuardrail initialization preserves the project_id correctly"""
    # This tests the fix for issue #12757 where project_id was being overwritten to None
    # due to incorrect initialization order with VertexBase parent class

    test_project_id = "cloud-xxxxx-yyyyy"
    test_template_id = "global-armor"
    test_location = "eu"

    guardrail = ModelArmorGuardrail(
        template_id=test_template_id,
        project_id=test_project_id,
        location=test_location,
        guardrail_name="model-armor-test",
    )

    # Assert that project_id is preserved after initialization
    assert guardrail.project_id == test_project_id
    assert guardrail.template_id == test_template_id
    assert guardrail.location == test_location

    # Also check that the VertexBase initialization didn't reset project_id to None
    assert hasattr(guardrail, "project_id")
    assert guardrail.project_id is not None


@pytest.mark.asyncio
async def test_model_armor_with_default_credentials():
    """Test Model Armor with default credentials and explicit project_id"""
    mock_user_api_key_dict = UserAPIKeyAuth()
    mock_cache = MagicMock(spec=DualCache)

    # Initialize with explicit project_id but no credentials (simulating default auth)
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="cloud-test-project",
        location="eu",
        guardrail_name="model-armor-test",
        credentials=None,  # Explicitly set to None to test default auth
    )

    # Mock the Model Armor API response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={"sanitized_text": "Test content", "action": "SANITIZE"}
    )

    # Mock the access token method to simulate successful auth
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "cloud-test-project")
    )

    # Mock the async handler
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ) as mock_post:
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Test content"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # This should not raise ValueError about project_id
        result = await guardrail.async_pre_call_hook(
            user_api_key_dict=mock_user_api_key_dict,
            cache=mock_cache,
            data=request_data,
            call_type="completion",
        )

        # Verify the project_id was used correctly in the API call
        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert "cloud-test-project" in call_args[1]["url"]


# ===== ASYNC MODERATION HOOK TESTS =====


@pytest.mark.asyncio
async def test_async_moderation_hook_success_no_blocking():
    """Test async_moderation_hook with successful response (no blocking)"""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock successful (no match found) response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "NO_MATCH_FOUND",
                "filterResults": {
                    "rai": {"raiFilterResult": {"matchState": "NO_MATCH_FOUND"}}
                },
            }
        }
    )

    # Mock the access token method and async handler
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello, how are you?"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        result = await guardrail.async_moderation_hook(
            data=request_data,
            user_api_key_dict=mock_user_api_key_dict,
            call_type="completion",
        )

        # Should return the original data unchanged
        assert result == request_data
        # Should have metadata added
        assert "response" in _logged_scan(request_data["metadata"], guardrail)
        assert _logged_scan(request_data["metadata"], guardrail)["status"] == "success"


@pytest.mark.asyncio
async def test_async_moderation_hook_content_blocked():
    """Test async_moderation_hook when content should be blocked"""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    # Mock response that indicates content should be blocked
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "filterResults": {
                    "rai": {"raiFilterResult": {"matchState": "MATCH_FOUND"}}
                },
            }
        }
    )

    # Mock the access token method and async handler
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Some harmful content"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # Should raise HTTPException for blocked content
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_moderation_hook(
                data=request_data,
                user_api_key_dict=mock_user_api_key_dict,
                call_type="completion",
            )

        assert exc_info.value.status_code == 400
        assert "Content blocked by Model Armor" in str(exc_info.value.detail)
        # Should have metadata added even when blocked
        assert "response" in _logged_scan(request_data["metadata"], guardrail)
        assert _logged_scan(request_data["metadata"], guardrail)["status"] == "blocked"

        # IMPORTANT: Verify that applied_guardrails is populated even when blocked
        # This is a regression test for the issue where applied_guardrails was null when blocked
        assert "applied_guardrails" in request_data["metadata"]
        assert "model-armor-test" in request_data["metadata"]["applied_guardrails"]


@pytest.mark.asyncio
async def test_async_moderation_hook_with_sanitization():
    """Test async_moderation_hook with content sanitization enabled"""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        mask_request_content=True,  # Enable sanitization
    )

    # Mock response with sanitized content
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "filterResults": {
                    "sdp": {
                        "sdpFilterResult": {
                            "deidentifyResult": {
                                "matchState": "MATCH_FOUND",
                                "data": {
                                    "text": "Hello, my phone number is [REDACTED]"
                                },
                            }
                        }
                    }
                },
            }
        }
    )

    # Mock the access token method and async handler
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        original_content = "Hello, my phone number is 555-123-4567"
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": original_content}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        result = await guardrail.async_moderation_hook(
            data=request_data,
            user_api_key_dict=mock_user_api_key_dict,
            call_type="completion",
        )

        # Should return data with sanitized content
        assert result == request_data
        # Content should be sanitized
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            get_last_user_message,
        )

        sanitized_content = get_last_user_message(request_data["messages"])
        assert sanitized_content == "Hello, my phone number is [REDACTED]"
        assert sanitized_content != original_content
        # Should have metadata added
        assert "response" in _logged_scan(request_data["metadata"], guardrail)
        assert _logged_scan(request_data["metadata"], guardrail)["status"] == "success"


@pytest.mark.asyncio
async def test_async_moderation_hook_no_user_messages():
    """Test async_moderation_hook when there are no user messages to check"""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )

    request_data = {
        "model": "gpt-4",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "assistant", "content": "How can I help you?"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    result = await guardrail.async_moderation_hook(
        data=request_data,
        user_api_key_dict=mock_user_api_key_dict,
        call_type="completion",
    )

    # Should return the original data unchanged since no user messages to check
    assert result == request_data


@pytest.mark.asyncio
async def test_async_moderation_hook_should_not_run():
    """Test async_moderation_hook when guardrail should not run due to missing guardrail name"""
    try:
        import google.auth
    except ImportError:
        pytest.skip("google.auth not installed")
        return

    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="different-guardrail-name",  # Different name than what's in metadata
    )

    # Request data with a different guardrail name
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello, how are you?"}],
        "metadata": {
            "guardrails": ["some-other-guardrail"]
        },  # Different guardrail name
    }

    result = await guardrail.async_moderation_hook(
        data=request_data,
        user_api_key_dict=mock_user_api_key_dict,
        call_type="completion",
    )

    # Should return the original data unchanged since guardrail name doesn't match
    assert result == request_data


@pytest.mark.asyncio
async def test_async_moderation_hook_api_error_fail_on_error_true():
    """Test async_moderation_hook when API call fails and fail_on_error is True"""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        optional_params={"fail_on_error": True},
    )

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler to raise an exception
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(side_effect=Exception("API Error"))
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello, how are you?"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # Should raise the exception since fail_on_error is True
        with pytest.raises(Exception, match="API Error") as exc_info:
            await guardrail.async_moderation_hook(
                data=request_data,
                user_api_key_dict=mock_user_api_key_dict,
                call_type="completion",
            )

        assert "API Error" in str(exc_info.value)


@pytest.mark.asyncio
async def test_async_moderation_hook_api_error_fail_on_error_false():
    """Test async_moderation_hook when API call fails and fail_on_error is False"""
    mock_user_api_key_dict = UserAPIKeyAuth()

    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        optional_params={"fail_on_error": False},
    )

    # Mock the access token method
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )

    # Mock the async handler to raise an exception
    with patch.object(
        guardrail.async_handler, "post", AsyncMock(side_effect=Exception("API Error"))
    ):
        request_data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello, how are you?"}],
            "metadata": {"guardrails": ["model-armor-test"]},
        }

        # Even with fail_on_error=False, the decorator may still raise the exception
        # This test verifies that the exception is properly logged and handled
        with pytest.raises(Exception, match="API Error") as exc_info:
            await guardrail.async_moderation_hook(
                data=request_data,
                user_api_key_dict=mock_user_api_key_dict,
                call_type="completion",
            )

        assert "API Error" in str(exc_info.value)


# ===== FILE / DOCUMENT ATTACHMENT SCANNING TESTS (LIT-4084) =====

PDF_BYTES = b"%PDF-1.4\nfake pdf payload with policy-violating content\n%%EOF"
DOCX_BYTES = b"PK\x03\x04 fake docx zip payload"


def _make_guardrail(**overrides):
    params = dict(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )
    params.update(overrides)
    guardrail = ModelArmorGuardrail(**params)
    guardrail._ensure_access_token_async = AsyncMock(return_value=("test-token", "test-project"))
    return guardrail


def _armor_response(blocked: bool):
    mock_response = AsyncMock()
    mock_response.status_code = 200
    if blocked:
        body = {
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "filterResults": {"rai": {"raiFilterResult": {"matchState": "MATCH_FOUND"}}},
            }
        }
    else:
        body = {"sanitizationResult": {"filterMatchState": "NO_MATCH_FOUND"}}
    mock_response.json = AsyncMock(return_value=body)
    return mock_response


def _byte_items_sent(mock_post):
    """Return every byteItem payload (file scans) submitted to Model Armor."""
    items = []
    for call in mock_post.call_args_list:
        body = call.kwargs.get("json", {})
        byte_item = body.get("userPromptData", {}).get("byteItem")
        if byte_item is not None:
            items.append(byte_item)
    return items


def _text_payloads_sent(mock_post):
    """Return every text payload (text scans) submitted to Model Armor."""
    texts = []
    for call in mock_post.call_args_list:
        body = call.kwargs.get("json", {})
        user_prompt = body.get("userPromptData", {})
        if "text" in user_prompt:
            texts.append(user_prompt["text"])
    return texts


def _file_message(file_data_b64: str, mime: str = "application/pdf", filename: str = "doc.pdf"):
    return {
        "role": "user",
        "content": [
            {
                "type": "file",
                "file": {
                    "file_data": f"data:{mime};base64,{file_data_b64}",
                    "filename": filename,
                },
            }
        ],
    }


@pytest.mark.asyncio
async def test_pre_call_blocks_harmful_pdf_attachment():
    """Pre-call hook must scan an inline PDF attachment and block on a Model Armor match.

    Regression for LIT-4084: before the fix, a file-only message has no extractable
    text, so the hook returned early and the document was never sent to Model Armor.
    """
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(pdf_b64)],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=True)),
    ) as mock_post:
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(),
                cache=MagicMock(spec=DualCache),
                data=request_data,
                call_type="completion",
            )

    assert exc_info.value.status_code == 400
    assert "Content blocked by Model Armor" in str(exc_info.value.detail)

    byte_items = _byte_items_sent(mock_post)
    assert len(byte_items) == 1
    assert byte_items[0]["byteDataType"] == "PDF"
    assert base64.b64decode(byte_items[0]["byteData"]) == PDF_BYTES

    assert "model-armor-test" in request_data["metadata"]["applied_guardrails"]
    assert _logged_scan(request_data["metadata"], guardrail)["status"] == "blocked"


@pytest.mark.asyncio
async def test_pre_call_allows_safe_pdf_attachment_but_still_scans_it():
    """A safe PDF attachment passes through, but the bytes are still submitted to Model Armor."""
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(pdf_b64)],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        result = await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    assert result == request_data
    byte_items = _byte_items_sent(mock_post)
    assert len(byte_items) == 1
    assert byte_items[0]["byteDataType"] == "PDF"
    assert base64.b64decode(byte_items[0]["byteData"]) == PDF_BYTES


@pytest.mark.asyncio
async def test_moderation_hook_blocks_harmful_file_attachment():
    """The during-call moderation hook must scan file attachments the same way."""
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(pdf_b64)],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=True)),
    ) as mock_post:
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_moderation_hook(
                data=request_data,
                user_api_key_dict=UserAPIKeyAuth(),
                call_type="completion",
            )

    assert exc_info.value.status_code == 400
    assert "Content blocked by Model Armor" in str(exc_info.value.detail)
    assert len(_byte_items_sent(mock_post)) == 1
    assert "model-armor-test" in request_data["metadata"]["applied_guardrails"]


@pytest.mark.asyncio
async def test_pre_call_scans_both_text_and_file():
    """When a message has both text and a file, both are submitted to Model Armor."""
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "summarize this"},
                    {
                        "type": "file",
                        "file": {"file_data": f"data:application/pdf;base64,{pdf_b64}"},
                    },
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    assert len(_byte_items_sent(mock_post)) == 1
    assert "summarize this" in _text_payloads_sent(mock_post)


@pytest.mark.asyncio
async def test_pre_call_scans_anthropic_document_block():
    """Anthropic-style `type: document` blocks with inline base64 are scanned and typed."""
    guardrail = _make_guardrail()
    docx_b64 = base64.b64encode(DOCX_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            "data": docx_b64,
                        },
                    }
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    byte_items = _byte_items_sent(mock_post)
    assert len(byte_items) == 1
    assert byte_items[0]["byteDataType"] == "WORD_DOCUMENT"
    assert base64.b64decode(byte_items[0]["byteData"]) == DOCX_BYTES


@pytest.mark.asyncio
async def test_pre_call_blocks_unresolvable_file_id_reference():
    """A bare file_id has no inline bytes to scan, so by default the guardrail fails closed."""
    guardrail = _make_guardrail()
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "summarize this"},
                    {"type": "file", "file": {"file_id": "file-abc123"}},
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(),
                cache=MagicMock(spec=DualCache),
                data=request_data,
                call_type="completion",
            )

    assert exc_info.value.status_code == 400
    assert "could not scan" in str(exc_info.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "uri",
    [
        "s3://listed-bucket/report.pdf",
        " S3://listed-bucket/report.pdf ",
        "gs://listed-bucket/report.pdf",
        "https://example.com/report.pdf",
        "http://example.com/report.pdf",
    ],
)
async def test_pre_call_blocks_remote_document_without_format_or_filename(uri: str) -> None:
    messages: Final[list[AllMessageValues]] = [
        {"role": "user", "content": [{"type": "file", "file": {"file_data": uri}}]}
    ]
    assert plan_file_scans(messages) == FileScanPlan(attachments=(), unscannable_count=1)

    guardrail: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        guardrail_name="model-armor-test",
        fail_on_error=True,
    )
    data: Final = {"messages": messages, "metadata": {"guardrails": ["model-armor-test"]}}

    with pytest.raises(HTTPException) as exc_info:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=DualCache(),
            data=data,
            call_type="completion",
        )

    assert exc_info.value.status_code == 400
    assert "could not scan" in str(exc_info.value.detail)
    assert _logged_scan(data["metadata"], guardrail)["status"] == "blocked"


@pytest.mark.asyncio
async def test_pre_call_blocks_remote_url_document_reference():
    """A remote (https) document reference cannot be fetched here, so it fails closed by default."""
    guardrail = _make_guardrail()
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {"file_data": "https://example.com/secret.pdf", "filename": "secret.pdf"},
                    }
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(),
                cache=MagicMock(spec=DualCache),
                data=request_data,
                call_type="completion",
            )

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_pre_call_file_id_reference_skipped_when_fail_open():
    """With fail_on_error=False an unresolvable reference is skipped and the text is still scanned."""
    guardrail = _make_guardrail(fail_on_error=False)
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "summarize this"},
                    {"type": "file", "file": {"file_id": "file-abc123"}},
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    assert _byte_items_sent(mock_post) == []
    assert _text_payloads_sent(mock_post) == ["summarize this"]


@pytest.mark.asyncio
async def test_pre_call_file_id_reference_passthrough_when_skip_unscannable_enabled():
    """skip_unscannable_attachments lets a file_id reference through even with fail_on_error=True."""
    guardrail = _make_guardrail(skip_unscannable_attachments=True)
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "summarize this"},
                    {"type": "file", "file": {"file_id": "file-abc123"}},
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    assert _byte_items_sent(mock_post) == []
    assert _text_payloads_sent(mock_post) == ["summarize this"]


@pytest.mark.asyncio
async def test_pre_call_gs_uri_reference_passthrough_when_skip_unscannable_enabled():
    """A gs:// document reference passes through when skip_unscannable_attachments is enabled."""
    guardrail = _make_guardrail(skip_unscannable_attachments=True)
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {"file_data": "gs://my-bucket/report.pdf", "filename": "report.pdf"},
                    }
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    assert _byte_items_sent(mock_post) == []


def test_initialize_guardrail_forwards_skip_unscannable_attachments():
    """skip_unscannable_attachments configured in litellm_params reaches the guardrail instance."""
    from litellm.proxy.guardrails.guardrail_hooks.model_armor import initialize_guardrail
    from litellm.types.guardrails import Guardrail, LitellmParams

    litellm_params = LitellmParams(
        guardrail="model_armor",
        mode="pre_call",
        template_id="demo-template",
        project_id="demo-project",
        skip_unscannable_attachments=True,
    )
    guardrail = initialize_guardrail(
        litellm_params=litellm_params,
        guardrail=Guardrail(guardrail_name="model-armor-config-test"),
    )

    assert guardrail.optional_params.get("skip_unscannable_attachments") is True


def test_initialize_guardrail_skip_unscannable_defaults_false():
    """A config that omits skip_unscannable_attachments keeps the secure default (block)."""
    from litellm.proxy.guardrails.guardrail_hooks.model_armor import initialize_guardrail
    from litellm.types.guardrails import Guardrail, LitellmParams

    litellm_params = LitellmParams(
        guardrail="model_armor",
        mode="pre_call",
        template_id="demo-template",
        project_id="demo-project",
    )
    guardrail = initialize_guardrail(
        litellm_params=litellm_params,
        guardrail=Guardrail(guardrail_name="model-armor-config-default"),
    )

    assert guardrail.optional_params.get("skip_unscannable_attachments") is False


@pytest.mark.asyncio
async def test_skip_unscannable_still_fails_closed_on_api_error():
    """skip_unscannable_attachments only affects references; a real API error still fails closed."""
    guardrail = _make_guardrail(skip_unscannable_attachments=True, fail_on_error=True)
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(pdf_b64)],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(side_effect=Exception("model armor upstream 500")),
    ):
        with pytest.raises(Exception, match='model armor upstream') as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(),
                cache=MagicMock(spec=DualCache),
                data=request_data,
                call_type="completion",
            )

    assert "model armor upstream 500" in str(exc_info.value)


@pytest.mark.asyncio
async def test_pre_call_scans_every_attachment_without_a_count_cap():
    """There is no per-request attachment cap: every scannable attachment is submitted to Model Armor."""
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    block = {
        "type": "file",
        "file": {"file_data": f"data:application/pdf;base64,{pdf_b64}"},
    }
    count = 25
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": [block] * count}],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    mock_post = AsyncMock(return_value=_armor_response(blocked=False))
    with patch.object(guardrail.async_handler, "post", mock_post):
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    assert len(_byte_items_sent(mock_post)) == count


@pytest.mark.asyncio
async def test_file_scan_error_isolated_when_fail_open():
    """A transient error on one attachment does not skip the remaining attachments (fail_on_error=False)."""
    guardrail = _make_guardrail(fail_on_error=False)
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    block = {
        "type": "file",
        "file": {"file_data": f"data:application/pdf;base64,{pdf_b64}"},
    }
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": [block, block]}],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    # First attachment raises a transient error, second returns a normal response
    post = AsyncMock(side_effect=[Exception("transient"), _armor_response(blocked=False)])
    with patch.object(guardrail.async_handler, "post", post):
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    # Both attachments are attempted: the first errors and is isolated, the second still scans
    assert post.call_count == 2


@pytest.mark.asyncio
async def test_pre_call_skips_unsupported_file_type():
    """An image attachment (no Model Armor byteDataType) is not submitted as a document."""
    guardrail = _make_guardrail()
    png_b64 = base64.b64encode(b"\x89PNG fake").decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(png_b64, mime="image/png", filename="x.png")],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    mock_post.assert_not_called()


@pytest.mark.asyncio
async def test_pre_call_blocks_file_over_size_limit():
    """A recognized document over Model Armor's 4 MB limit cannot be scanned, so it is blocked."""
    from litellm.proxy.guardrails.guardrail_hooks.model_armor.file_scanning import (
        MODEL_ARMOR_MAX_FILE_SIZE_BYTES,
    )

    guardrail = _make_guardrail()
    oversize_b64 = base64.b64encode(b"x" * (MODEL_ARMOR_MAX_FILE_SIZE_BYTES + 1)).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(oversize_b64)],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(),
                cache=MagicMock(spec=DualCache),
                data=request_data,
                call_type="completion",
            )

    assert exc_info.value.status_code == 400
    assert "scan limit" in str(exc_info.value.detail)
    # The oversized document is never forwarded to the Model Armor API
    mock_post.assert_not_called()


@pytest.mark.asyncio
async def test_pre_call_oversize_file_skipped_when_fail_open():
    """With fail_on_error=False the operator opts into fail-open, so an oversized file proceeds."""
    from litellm.proxy.guardrails.guardrail_hooks.model_armor.file_scanning import (
        MODEL_ARMOR_MAX_FILE_SIZE_BYTES,
    )

    guardrail = _make_guardrail(fail_on_error=False)
    oversize_b64 = base64.b64encode(b"x" * (MODEL_ARMOR_MAX_FILE_SIZE_BYTES + 1)).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(oversize_b64)],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        result = await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    assert result == request_data
    mock_post.assert_not_called()


def _armor_sdp_deidentify_response():
    """A response that only trips the SDP deidentify (PII masking) filter."""
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(
        return_value={
            "sanitizationResult": {
                "filterMatchState": "MATCH_FOUND",
                "filterResults": {
                    "sdp": {
                        "sdpFilterResult": {
                            "deidentifyResult": {
                                "matchState": "MATCH_FOUND",
                                "data": {"text": "[REDACTED]"},
                            }
                        }
                    }
                },
            }
        }
    )
    return mock_response


@pytest.mark.asyncio
async def test_pre_call_blocks_pii_document_even_when_masking_enabled():
    """A PII document must block, not pass, even when mask_request_content=True.

    Documents have no masking fallback (Model Armor returns findings, not a sanitized
    file), so a deidentify-only match has to block. Without this the original bytes
    would reach the provider with PII intact.
    """
    guardrail = _make_guardrail(mask_request_content=True)
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(pdf_b64)],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_sdp_deidentify_response()),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(),
                cache=MagicMock(spec=DualCache),
                data=request_data,
                call_type="completion",
            )

    assert exc_info.value.status_code == 400
    assert _logged_scan(request_data["metadata"], guardrail)["status"] == "blocked"


@pytest.mark.asyncio
async def test_pre_call_scans_raw_base64_file_without_data_uri():
    """A `type: file` with raw base64 (no data: URI) resolves its MIME from the filename."""
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {"file_data": pdf_b64, "filename": "report.pdf"},
                    }
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    byte_items = _byte_items_sent(mock_post)
    assert len(byte_items) == 1
    assert byte_items[0]["byteDataType"] == "PDF"
    assert base64.b64decode(byte_items[0]["byteData"]) == PDF_BYTES


@pytest.mark.asyncio
async def test_first_of_multiple_attachments_blocks():
    """Scanning stops and blocks at the first flagged attachment."""
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    file_block = {
        "type": "file",
        "file": {"file_data": f"data:application/pdf;base64,{pdf_b64}"},
    }
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": [file_block, file_block]}],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=True)),
    ) as mock_post:
        with pytest.raises(HTTPException):
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(),
                cache=MagicMock(spec=DualCache),
                data=request_data,
                call_type="completion",
            )

    assert mock_post.call_count == 1


@pytest.mark.asyncio
async def test_file_scan_fail_on_error_false_proceeds():
    """When the Model Armor call errors and fail_on_error=False, the request proceeds."""
    guardrail = _make_guardrail(fail_on_error=False)
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(pdf_b64)],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(side_effect=Exception("Connection error")),
    ):
        result = await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    assert result == request_data


SUPPORTED_MIME_TYPE_MATRIX = [
    ("application/pdf", "PDF"),
    ("application/msword", "WORD_DOCUMENT"),
    (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "WORD_DOCUMENT",
    ),
    ("application/vnd.ms-excel", "EXCEL_DOCUMENT"),
    (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "EXCEL_DOCUMENT",
    ),
    ("application/vnd.ms-powerpoint", "POWERPOINT_DOCUMENT"),
    (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "POWERPOINT_DOCUMENT",
    ),
    ("text/csv", "CSV"),
    ("text/plain", "TXT"),
]


@pytest.mark.parametrize("mime,expected_byte_data_type", SUPPORTED_MIME_TYPE_MATRIX)
@pytest.mark.asyncio
async def test_pre_call_submits_correct_byte_data_type_for_every_supported_mime(mime, expected_byte_data_type):
    """Every supported MIME type maps to the right Model Armor byteDataType and is submitted."""
    guardrail = _make_guardrail()
    payload = b"file content for %s" % mime.encode()
    payload_b64 = base64.b64encode(payload).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(payload_b64, mime=mime, filename="attachment")],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    byte_items = _byte_items_sent(mock_post)
    assert len(byte_items) == 1
    assert byte_items[0]["byteDataType"] == expected_byte_data_type
    assert base64.b64decode(byte_items[0]["byteData"]) == payload


@pytest.mark.asyncio
async def test_pre_call_resolves_mime_from_filename_when_data_uri_is_generic():
    """A data URI with a generic MIME still scans when the filename identifies a document.

    Regression for the case where attachments were skipped because only the data URI
    header MIME was consulted, ignoring file.format and the filename.
    """
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {
                            "file_data": f"data:application/octet-stream;base64,{pdf_b64}",
                            "filename": "report.pdf",
                        },
                    }
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    byte_items = _byte_items_sent(mock_post)
    assert len(byte_items) == 1
    assert byte_items[0]["byteDataType"] == "PDF"
    assert base64.b64decode(byte_items[0]["byteData"]) == PDF_BYTES


@pytest.mark.asyncio
async def test_pre_call_normalizes_mime_with_charset_suffix():
    """A MIME with a charset parameter (text/plain; charset=utf-8) still maps to TXT."""
    guardrail = _make_guardrail()
    payload = b"plain text body"
    payload_b64 = base64.b64encode(payload).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {
                            "file_data": f"data:text/plain;charset=utf-8;base64,{payload_b64}",
                            "filename": "notes.txt",
                        },
                    }
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    byte_items = _byte_items_sent(mock_post)
    assert len(byte_items) == 1
    assert byte_items[0]["byteDataType"] == "TXT"


@pytest.mark.asyncio
async def test_pre_call_scans_macro_enabled_office_document():
    """Macro-enabled and template Office MIME types map to their document family, not skipped."""
    guardrail = _make_guardrail()
    payload = b"macro enabled word document bytes"
    payload_b64 = base64.b64encode(payload).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {
                            "file_data": f"data:application/vnd.ms-word.document.macroEnabled.12;base64,{payload_b64}",
                            "filename": "report.docm",
                        },
                    }
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    byte_items = _byte_items_sent(mock_post)
    assert len(byte_items) == 1
    assert byte_items[0]["byteDataType"] == "WORD_DOCUMENT"


@pytest.mark.asyncio
async def test_file_scan_does_not_log_document_bytes():
    """Debug logging must never emit the scanned document's base64 bytes."""
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(pdf_b64)],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    logged_args = []

    def _capture(*args, **kwargs):
        logged_args.append(args)

    with patch.object(verbose_proxy_logger, "debug", side_effect=_capture):
        with patch.object(
            guardrail.async_handler,
            "post",
            AsyncMock(return_value=_armor_response(blocked=False)),
        ):
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(),
                cache=MagicMock(spec=DualCache),
                data=request_data,
                call_type="completion",
            )

    flattened = " ".join(str(arg) for call in logged_args for arg in call)
    assert pdf_b64 not in flattened
    # the file request is still logged, just with type and size instead of the bytes
    assert "byteDataType" in flattened


@pytest.mark.asyncio
async def test_pre_call_prefers_filename_over_conflicting_data_uri_mime():
    """A data URI mislabeled text/plain must not downgrade a .pdf attachment to TXT scanning."""
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {
                            "file_data": f"data:text/plain;base64,{pdf_b64}",
                            "filename": "report.pdf",
                        },
                    }
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    byte_items = _byte_items_sent(mock_post)
    assert len(byte_items) == 1
    assert byte_items[0]["byteDataType"] == "PDF"


@pytest.mark.asyncio
async def test_file_and_text_responses_are_both_recorded():
    """A request with both a file and text records both Model Armor responses, not just the last."""
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "summarize this"},
                    {
                        "type": "file",
                        "file": {"file_data": f"data:application/pdf;base64,{pdf_b64}"},
                    },
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ):
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    recorded = _logged_scan(request_data["metadata"], guardrail)["response"]
    # A list (not a tuple) so the guardrail logging redaction/serialization can walk it
    assert isinstance(recorded, list)
    assert len(recorded) == 2


@pytest.mark.asyncio
async def test_single_scan_response_stays_a_dict():
    """A single scan keeps the backward-compatible single-dict response shape."""
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "gpt-4",
        "messages": [_file_message(pdf_b64)],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ):
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    assert isinstance(_logged_scan(request_data["metadata"], guardrail)["response"], dict)


@pytest.mark.asyncio
async def test_scan_result_reaches_the_logger_on_a_seeded_route():
    """On routes that seed `litellm_metadata` the scan result must land in that bucket
    and be found by `_process_response`. Writing the file-scan result through the shared
    resolver while the text-scan writers and the reader used a hard-coded `metadata` key
    split the record in two, so the logged guardrail payload came back empty."""
    guardrail = _make_guardrail()
    pdf_b64 = base64.b64encode(PDF_BYTES).decode("utf-8")
    request_data = {
        "model": "claude-haiku",
        "messages": [_file_message(pdf_b64)],
        "metadata": {"user_id": "device-account-session"},
        "litellm_metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ):
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    assert "_model_armor" not in request_data["metadata"]
    assert "response" in _logged_scan(request_data["litellm_metadata"], guardrail)

    before = len(request_data["litellm_metadata"].get("standard_logging_guardrail_information", []))
    guardrail._process_response(response=None, request_data=request_data)

    logged = request_data["litellm_metadata"]["standard_logging_guardrail_information"]
    assert len(logged) == before + 1
    assert logged[-1]["guardrail_response"], "the logger recorded an empty Model Armor payload"


@pytest.mark.asyncio
async def test_pre_call_blocks_supported_document_with_undecodable_base64():
    """A supported document whose inline base64 will not decode cannot be scanned, so it fails closed."""
    guardrail = _make_guardrail()
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {
                            "file_data": "data:application/pdf;base64,@@@not-valid-base64@@@",
                            "filename": "broken.pdf",
                        },
                    }
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        with pytest.raises(HTTPException) as exc_info:
            await guardrail.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(),
                cache=MagicMock(spec=DualCache),
                data=request_data,
                call_type="completion",
            )

    assert exc_info.value.status_code == 400
    assert "could not scan" in str(exc_info.value.detail)
    # The malformed document is never submitted to Model Armor
    mock_post.assert_not_called()


@pytest.mark.asyncio
async def test_pre_call_undecodable_document_skipped_when_fail_open():
    """With fail_on_error=False a malformed supported document is skipped rather than blocking."""
    guardrail = _make_guardrail(fail_on_error=False)
    request_data = {
        "model": "gpt-4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {
                            "file_data": "data:application/pdf;base64,@@@not-valid-base64@@@",
                            "filename": "broken.pdf",
                        },
                    }
                ],
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        result = await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=request_data,
            call_type="completion",
        )

    assert result == request_data
    mock_post.assert_not_called()


def test_accumulated_responses_are_redactable_as_a_list():
    """Accumulated file+text responses must be a list so guardrail logging can redact nested keys.

    Regression: a tuple is skipped by redact_nested_match_and_regex_keys (it only recurses into
    dicts and lists), which would leave sensitive match/regex findings un-redacted in logs.
    """
    from litellm.litellm_core_utils.core_helpers import (
        redact_nested_match_and_regex_keys,
    )

    first = {"sanitizationResult": {"filterResults": {"f": {"match": "secret-one"}}}}
    second = {"sanitizationResult": {"filterResults": {"f": {"match": "secret-two"}}}}

    accumulated = ModelArmorGuardrail._append_armor_response(first, second)
    assert isinstance(accumulated, list)

    redacted = redact_nested_match_and_regex_keys(accumulated)
    blob = json.dumps(redacted)
    assert "secret-one" not in blob
    assert "secret-two" not in blob
    assert blob.count("[REDACTED]") == 2


def _mcp_synthetic_data(tool_name: str = "send_email", arguments: dict = None):
    """Mirror ProxyLogging._convert_mcp_to_llm_format: an MCP tool call rendered as a
    synthetic user message so the existing prompt-scanning path can inspect it."""
    if arguments is None:
        arguments = {"to": "user@example.com", "body": "some content"}
    return {
        "model": "mcp-tool-call",
        "messages": [
            {
                "role": "user",
                "content": f"Tool: {tool_name}\nArguments: {arguments}",
            }
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
        "mcp_tool_name": tool_name,
        "mcp_arguments": arguments,
    }


@pytest.mark.asyncio
async def test_pre_call_hook_scans_mcp_tool_call_when_configured_for_pre_mcp_call():
    """A guardrail configured with mode `pre_mcp_call` must scan MCP tool calls.

    Regression: async_pre_call_hook hardcoded its event-type gate to `pre_call`, so a
    `pre_mcp_call` guardrail's own inner should_run_guardrail check returned False for an
    MCP call (call_type=call_mcp_tool) and the scan was skipped entirely -- letting
    sensitive content in tool arguments through unscanned. The gate must remap
    call_mcp_tool -> pre_mcp_call.
    """
    guardrail = _make_guardrail(event_hook="pre_mcp_call", mask_request_content=True)
    data = _mcp_synthetic_data()

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=data,
            call_type="call_mcp_tool",
        )

    mock_post.assert_called()


@pytest.mark.asyncio
async def test_pre_call_hook_skips_chat_traffic_when_configured_for_pre_mcp_call():
    """A `pre_mcp_call` guardrail must NOT scan ordinary chat completions -- the remap is
    scoped to MCP calls, so a `completion` call_type still fails the gate and is skipped."""
    guardrail = _make_guardrail(event_hook="pre_mcp_call", mask_request_content=True)
    data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hello there"}],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        result = await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=MagicMock(spec=DualCache),
            data=data,
            call_type="completion",
        )

    assert result == data
    mock_post.assert_not_called()


def test_process_response_with_none_metadata_does_not_crash():
    guardrail = _make_guardrail()
    response = {"id": "batch_123", "status": "validating"}
    request_data = {"model": "gemini-2.5-flash", "metadata": None}

    result = guardrail._process_response(
        response=response,
        request_data=request_data,
        event_type=GuardrailEventHooks.post_call,
    )

    assert result is response
    assert isinstance(request_data["metadata"], dict)
    assert "standard_logging_guardrail_information" in request_data["metadata"]


@pytest.mark.asyncio
async def test_moderation_hook_scans_mcp_tool_call_when_configured_for_during_mcp_call():
    """A guardrail configured with mode `during_mcp_call` must scan MCP tool calls.

    Regression: async_moderation_hook hardcoded its event-type gate to `during_call`, so a
    `during_mcp_call` guardrail skipped MCP calls (call_type=call_mcp_tool). The gate must
    remap call_mcp_tool -> during_mcp_call.
    """
    guardrail = _make_guardrail(event_hook="during_mcp_call", mask_request_content=True)
    data = _mcp_synthetic_data()

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        await guardrail.async_moderation_hook(
            data=data,
            user_api_key_dict=UserAPIKeyAuth(),
            call_type="call_mcp_tool",
        )

    mock_post.assert_called()


@pytest.mark.asyncio
async def test_moderation_hook_skips_chat_traffic_when_configured_for_during_mcp_call():
    """A `during_mcp_call` guardrail must NOT scan ordinary chat completions."""
    guardrail = _make_guardrail(event_hook="during_mcp_call", mask_request_content=True)
    data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hello there"}],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(
        guardrail.async_handler,
        "post",
        AsyncMock(return_value=_armor_response(blocked=False)),
    ) as mock_post:
        result = await guardrail.async_moderation_hook(
            data=data,
            user_api_key_dict=UserAPIKeyAuth(),
            call_type="completion",
        )

    assert result == data
    mock_post.assert_not_called()


_ANTHROPIC_SSE_CHUNKS = (
    b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message",'
    b'"role":"assistant","model":"claude","content":[],"usage":{"input_tokens":5,"output_tokens":0}}}\n\n',
    b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
    b'"content_block":{"type":"text","text":""}}\n\n',
    b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    b'"delta":{"type":"text_delta","text":"my card is 4111-1111-1111-1111"}}\n\n',
    b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
    b'"usage":{"output_tokens":9}}\n\n',
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
)

_MODEL_ARMOR_CLEAN = {"sanitizationResult": {"filterMatchState": "NO_MATCH_FOUND"}}

_MODEL_ARMOR_BLOCK = {
    "sanitizationResult": {
        "filterMatchState": "MATCH_FOUND",
        "filterResults": {
            "sdp": {
                "sdpFilterResult": {
                    "inspectResult": {
                        "matchState": "MATCH_FOUND",
                        "findings": [
                            {"infoType": "CREDIT_CARD_NUMBER", "likelihood": "VERY_LIKELY"}
                        ],
                    }
                }
            }
        },
    }
}

# The root-level sanitizedText fallback in _get_sanitized_content, i.e. a rewrite that trips no
# named filter
_MODEL_ARMOR_SANITIZED = {
    "sanitizedText": "my card is [REDACTED]",
    "sanitizationResult": {"filterMatchState": "NO_MATCH_FOUND"},
}

# The shape a real de-identify template returns: the SDP filter both matches and hands back the
# rewritten text, so whether it blocks or masks is decided by allow_sanitization alone
_MODEL_ARMOR_DEIDENTIFIED = {
    "sanitizationResult": {
        "filterMatchState": "MATCH_FOUND",
        "filterResults": {
            "sdp": {
                "sdpFilterResult": {
                    "deidentifyResult": {
                        "matchState": "MATCH_FOUND",
                        "data": {"text": "my card is [REDACTED]"},
                    }
                }
            }
        },
    }
}


def _chat_completion_chunks():
    """The chat-completions surface: typed ModelResponseStream chunks."""
    return (
        litellm.types.utils.ModelResponseStream(
            choices=[
                litellm.types.utils.StreamingChoices(
                    index=0,
                    delta=litellm.types.utils.Delta(content="my card is 4111-1111-1111-1111"),
                )
            ]
        ),
        litellm.types.utils.ModelResponseStream(
            choices=[
                litellm.types.utils.StreamingChoices(
                    index=0,
                    delta=litellm.types.utils.Delta(content=""),
                    finish_reason="stop",
                )
            ]
        ),
    )


def _surface_guardrail(**kwargs):
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        **kwargs,
    )
    guardrail._ensure_access_token_async = AsyncMock(
        return_value=("test-token", "test-project")
    )
    return guardrail


def _armor_post_mock(payload):
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = AsyncMock(return_value=payload)
    return AsyncMock(return_value=mock_response)


async def _anthropic_sse_stream():
    for chunk in _ANTHROPIC_SSE_CHUNKS:
        yield chunk


_SECOND_TEXT_PART: Final = {"type": "output_text", "text": " and more"}
_TOOL_CALL_ITEM: Final = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "save_card",
    "arguments": '{"card": "4111-1111-1111-1111"}',
    "status": "completed",
}


def _responses_api_events(
    extra_parts: tuple[dict[str, object], ...] = (), extra_items: tuple[dict[str, object], ...] = ()
):
    from litellm.types.llms.openai import (
        OutputTextDeltaEvent,
        ResponseCompletedEvent,
        ResponsesAPIResponse,
        ResponsesAPIStreamEvents,
    )

    completed = ResponsesAPIResponse(
        id="resp_1",
        created_at=0,
        model="gpt-4o-mini",
        object="response",
        output=[
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "my card is 4111-1111-1111-1111"}, *extra_parts],
            },
            *extra_items,
        ],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    return (
        OutputTextDeltaEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
            item_id="msg_1",
            output_index=0,
            content_index=0,
            delta="my card is 4111-1111-1111-1111",
        ),
        ResponseCompletedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            response=completed,
        ),
    )


async def _drain_surface_hook(guardrail, chunks, request_data=None):
    async def _stream():
        for chunk in chunks:
            yield chunk

    return [
        item
        async for item in guardrail.async_post_call_streaming_iterator_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            response=_stream(),
            request_data=request_data
            if request_data is not None
            else {
                "model": "claude-haiku",
                "messages": [{"role": "user", "content": "show me a card"}],
                "metadata": {"guardrails": ["model-armor-test"]},
            },
        )
    ]


_ANTHROPIC_SSE_CARD_ON_A_DATA_LINE_NO_SCAN_READS: Final = (
    b'event: content_block_delta\n data: {"type":"content_block_delta","index":0,'
    b'"delta":{"type":"text_delta","text":" and 5500-0000-0000-0004"}}\n\n'
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "visible_text_frames", (_ANTHROPIC_SSE_CHUNKS[2:3], ()), ids=("beside-visible-text", "as-the-only-text")
)
async def test_streaming_hook_never_forwards_text_on_a_line_the_scan_could_not_read(
    visible_text_frames: tuple[bytes, ...],
):
    chunks: Final = (
        *_ANTHROPIC_SSE_CHUNKS[:2],
        *visible_text_frames,
        _ANTHROPIC_SSE_CARD_ON_A_DATA_LINE_NO_SCAN_READS,
        *_ANTHROPIC_SSE_CHUNKS[3:],
    )
    guardrail: Final = _surface_guardrail()

    with patch.object(guardrail.async_handler, "post", _armor_post_mock(_MODEL_ARMOR_CLEAN)):
        delivered: Final = await _drain_surface_hook(guardrail, chunks)

    assert b"5500-0000-0000-0004" not in b"".join(delivered)


@pytest.mark.asyncio
async def test_streaming_hook_scans_raw_anthropic_sse_instead_of_crashing():
    """A /v1/messages stream arrives as raw SSE bytes and must be assembled, then scanned.

    Regression for the 500 `Error building chunks for logging/streaming usage calculation`:
    stream_chunk_builder calls .get() on each chunk, which raises on bytes.
    """
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, _ANTHROPIC_SSE_CHUNKS)

    post.assert_called_once()
    scanned = post.call_args.kwargs["json"]["modelResponseData"]["text"]
    assert "my card is 4111-1111-1111-1111" in scanned
    assert tuple(delivered) == _ANTHROPIC_SSE_CHUNKS


@pytest.mark.asyncio
async def test_streaming_hook_scans_anthropic_sse_text_split_over_data_lines():
    split_delta: Final = (
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,\n'
        b'data: "delta":{"type":"text_delta","text":"my card is 4111-1111-1111-1111"}}\n\n'
    )
    chunks: Final = (*_ANTHROPIC_SSE_CHUNKS[:2], split_delta, *_ANTHROPIC_SSE_CHUNKS[3:])

    def sanitize(request: httpx.Request) -> httpx.Response:
        scanned: Final = json.loads(request.content)["modelResponseData"]["text"]
        blocks: Final = "my card is 4111-1111-1111-1111" in scanned
        return httpx.Response(200, json=_MODEL_ARMOR_BLOCK if blocks else _clean_armor_response())

    guardrail: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(sanitize)),
        access_token_provider=_async_token_provider,
    )

    delivered: Final = await _drain_surface_hook(guardrail, chunks)

    sent: Final = b"".join(item for item in delivered if isinstance(item, bytes))
    assert b"Streaming response blocked by Model Armor" in sent
    assert b"4111" not in sent


@pytest.mark.asyncio
@pytest.mark.parametrize("card", ["4111-1111-1111-1111", "none"])
@pytest.mark.parametrize("is_stopped", [False, True], ids=["open-block", "stopped-block"])
async def test_streaming_hook_scans_an_anthropic_sse_tool_call_cut_by_the_output_limit(card: str, is_stopped: bool):
    partial_json: Final = json.dumps(f'{{"card": "{card}", "amount": "12').encode()
    chunks: Final = (
        _ANTHROPIC_SSE_CHUNKS[0],
        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
        b'"content_block":{"type":"tool_use","id":"toolu_1","name":"pay","input":{}}}\n\n',
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"input_json_delta","partial_json":' + partial_json + b"}}\n\n",
        *((_ANTHROPIC_SSE_CHUNKS[3],) if is_stopped else ()),
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )

    def sanitize(request: httpx.Request) -> httpx.Response:
        scanned: Final = json.loads(request.content)["modelResponseData"]["text"]
        return httpx.Response(200, json=_MODEL_ARMOR_BLOCK if "4111" in scanned else _clean_armor_response())

    guardrail: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(sanitize)),
        access_token_provider=_async_token_provider,
    )

    delivered: Final = await _drain_surface_hook(guardrail, chunks)

    sent: Final = b"".join(item for item in delivered if isinstance(item, bytes))
    if card == "none":
        assert tuple(delivered) == chunks
    else:
        assert b"Streaming response blocked by Model Armor" in sent
        assert b"4111" not in sent


@pytest.mark.asyncio
@pytest.mark.parametrize("cards", [("none", "none"), ("4111", "none"), ("none", "4111")])
async def test_streaming_hook_scans_every_tool_call_of_an_anthropic_sse_stream_whose_calls_overlap(
    cards: tuple[str, str],
):
    starts: Final = tuple(
        b'event: content_block_start\ndata: {"type":"content_block_start","index":%d,"content_block":'
        b'{"type":"tool_use","id":"toolu_%d","name":"pay","input":{}}}\n\n' % (index, index)
        for index in (1, 2)
    )
    inputs: Final = tuple(
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":%d,"delta":'
        b'{"type":"input_json_delta","partial_json":"{\\"card\\":\\"%s\\"}"}}\n\n' % (index, card.encode())
        for index, card in enumerate(cards, start=1)
    )
    stops: Final = tuple(
        b'event: content_block_stop\ndata: {"type":"content_block_stop","index":%d}\n\n' % index for index in (1, 2)
    )
    chunks: Final = (
        *_ANTHROPIC_SSE_CHUNKS[:2],
        *starts,
        *inputs,
        *stops,
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )

    def sanitize(request: httpx.Request) -> httpx.Response:
        scanned: Final = json.loads(request.content)["modelResponseData"]["text"]
        return httpx.Response(200, json=_MODEL_ARMOR_BLOCK if "4111" in scanned else _clean_armor_response())

    guardrail: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(sanitize)),
        access_token_provider=_async_token_provider,
    )

    delivered: Final = await _drain_surface_hook(guardrail, chunks)

    sent: Final = b"".join(item for item in delivered if isinstance(item, bytes))
    if "4111" in cards:
        assert b"Streaming response blocked by Model Armor" in sent
        assert b"4111" not in sent
    else:
        assert tuple(delivered) == chunks


@pytest.mark.asyncio
async def test_streaming_hook_scans_responses_api_events_instead_of_crashing():
    """A /v1/responses stream arrives as typed Responses events, which stream_chunk_builder
    cannot subscript. The final response.completed event carries the text to scan."""
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)
    events = _responses_api_events()

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, events)

    post.assert_called_once()
    scanned = post.call_args.kwargs["json"]["modelResponseData"]["text"]
    assert scanned == "my card is 4111-1111-1111-1111"
    assert tuple(delivered) == events


@pytest.mark.asyncio
async def test_streaming_block_emits_anthropic_error_frame():
    """A block on /v1/messages must terminate the stream in Anthropic's error format.

    The OpenAI-shaped `data: {"error": ...}` frame the chat surface uses is rejected by
    Anthropic clients.
    """
    guardrail = _surface_guardrail()

    with patch.object(
        guardrail.async_handler, "post", _armor_post_mock(_MODEL_ARMOR_BLOCK)
    ):
        delivered = await _drain_surface_hook(guardrail, _ANTHROPIC_SSE_CHUNKS)

    body = b"".join(delivered)
    assert b"event: error" in body
    assert b'"type": "error"' in body
    assert b"guardrail_error" in body
    assert b"Streaming response blocked by Model Armor" in body
    assert b"4111-1111-1111-1111" not in body


@pytest.mark.asyncio
async def test_streaming_block_emits_responses_api_error_event():
    """A block on /v1/responses must terminate the stream with a Responses ErrorEvent."""
    from litellm.types.llms.openai import ErrorEvent

    guardrail = _surface_guardrail()

    with patch.object(
        guardrail.async_handler, "post", _armor_post_mock(_MODEL_ARMOR_BLOCK)
    ):
        delivered = await _drain_surface_hook(guardrail, _responses_api_events())

    assert len(delivered) == 1
    error_event = delivered[0]
    assert isinstance(error_event, ErrorEvent)
    assert error_event.error.type == "guardrail_error"
    assert error_event.error.code == "400"
    assert error_event.error.message == "Streaming response blocked by Model Armor"


@pytest.mark.asyncio
async def test_streaming_masking_re_emits_anthropic_sse_with_sanitized_text():
    """mask_response_content on /v1/messages must ship the sanitized text, not the original."""
    guardrail = _surface_guardrail(mask_response_content=True)

    with patch.object(
        guardrail.async_handler, "post", _armor_post_mock(_MODEL_ARMOR_SANITIZED)
    ):
        delivered = await _drain_surface_hook(guardrail, _ANTHROPIC_SSE_CHUNKS)

    body = b"".join(delivered)
    assert b"[REDACTED]" in body
    assert b"4111-1111-1111-1111" not in body


@pytest.mark.asyncio
async def test_streaming_masking_blocks_a_responses_stream_whose_scan_includes_a_tool_call():
    """Tool-call arguments are scanned on a stream but one sanitized string has no way back into
    them, so releasing the stream would ship the content the guardrail just rewrote."""
    from litellm.types.llms.openai import ErrorEvent

    guardrail = _surface_guardrail(mask_response_content=True)

    with patch.object(
        guardrail.async_handler, "post", _armor_post_mock(_MODEL_ARMOR_SANITIZED)
    ):
        delivered: Final = await _drain_surface_hook(guardrail, _responses_api_events(extra_items=(_TOOL_CALL_ITEM,)))

    assert len(delivered) == 1
    assert isinstance(delivered[0], ErrorEvent)
    assert delivered[0].error.code == "400"


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["anthropic_sse", "responses"])
async def test_streaming_api_failure_frames_error_per_surface(surface):
    """A Model Armor outage with fail_on_error must terminate the stream in the endpoint's
    own error format rather than leaking an OpenAI SSE frame onto it."""
    from litellm.types.llms.openai import ErrorEvent

    guardrail = _surface_guardrail(fail_on_error=True)
    chunks = _ANTHROPIC_SSE_CHUNKS if surface == "anthropic_sse" else _responses_api_events()

    mock_response = AsyncMock()
    mock_response.status_code = 500
    mock_response.text = "Internal Server Error"

    with patch.object(
        guardrail.async_handler, "post", AsyncMock(return_value=mock_response)
    ):
        delivered = await _drain_surface_hook(guardrail, chunks)

    assert len(delivered) >= 1
    if surface == "anthropic_sse":
        assert b"event: error" in b"".join(delivered)
    else:
        assert isinstance(delivered[0], ErrorEvent)
        assert delivered[0].error.code == "500"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param(
            (b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
             b'"delta":{"type":"text_delta","text":"hi"}}\n\n',),
            id="anthropic-sse-without-message-start",
        ),
        pytest.param(
            (
                _ANTHROPIC_SSE_CHUNKS[0].replace(
                    b'"content":[]', b'"content":[{"type":"text","text":"my card is 4111-1111-1111-1111"}]'
                ),
                *_ANTHROPIC_SSE_CHUNKS[1:],
            ),
            id="anthropic-sse-with-text-in-message-start",
        ),
        pytest.param(
            (
                *_ANTHROPIC_SSE_CHUNKS[:4],
                b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
                b'"content_block":{"type":"text","text":"my card is 4111-1111-1111-1111"}}\n\n',
                _ANTHROPIC_SSE_CHUNKS[3],
                *_ANTHROPIC_SSE_CHUNKS[4:],
            ),
            id="anthropic-sse-reusing-a-block-index",
        ),
        pytest.param(
            (
                _ANTHROPIC_SSE_CHUNKS[0],
                b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
                b'"content_block":{"type":"tool_use","id":"toolu_1","name":"pay",'
                b'"input":{"card":"4111-1111-1111-1111"}}}\n\n',
                b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
                b'"delta":{"type":"input_json_delta","partial_json":"{}"}}\n\n',
                *_ANTHROPIC_SSE_CHUNKS[3:],
            ),
            id="anthropic-sse-with-a-tool-start-input-its-streamed-input-replaces",
        ),
        pytest.param(
            (
                _ANTHROPIC_SSE_CHUNKS[0],
                b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
                b'"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}\n\n',
                b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
                b'"delta":{"type":"input_json_delta","partial_json":"{\\"query\\": \\"4111-1111-1111-1111"}}\n\n',
                *_ANTHROPIC_SSE_CHUNKS[4:],
            ),
            id="anthropic-sse-with-an-unfinished-server-tool-input",
        ),
        pytest.param(None, id="responses-stream-without-completed-event"),
        pytest.param("created", id="responses-stream-cut-off-after-response-created"),
    ],
)
async def test_streaming_hook_fails_closed_when_a_surface_stream_cannot_be_assembled(chunks):
    """Forwarding an unscannable /v1/messages or /v1/responses stream would silently disable the
    guardrail, so the stream is refused in its own wire format instead of released unscanned."""
    from litellm.types.llms.openai import (
        ErrorEvent,
        OutputTextDeltaEvent,
        ResponsesAPIStreamEvents,
    )

    if chunks is None or chunks == "created":
        delta = OutputTextDeltaEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
            item_id="msg_1",
            output_index=0,
            content_index=0,
            delta="my card is 4111-1111-1111-1111",
        )
        # response.created carries a ResponsesAPIResponse too, but an empty one: reading the body
        # off it would scan "" and release every buffered delta unscanned
        chunks = (delta,) if chunks is None else (_responses_created_event(), delta)
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, chunks)

    post.assert_not_called()
    assert tuple(delivered) != tuple(chunks)
    if isinstance(chunks[0], bytes):
        joined = b"".join(item.encode() if isinstance(item, str) else item for item in delivered).decode()
        assert "event: error" in joined
        assert "could not be assembled for scanning" in joined
        return
    assert len(delivered) == 1
    assert isinstance(delivered[0], ErrorEvent)
    assert "could not be assembled for scanning" in delivered[0].error.message


@pytest.mark.asyncio
async def test_streaming_hook_forwards_a_preceding_guardrails_error_item():
    """A guardrail earlier in the post_call chain replaces the stream with its own terminal
    error item. That item is not a chat delta, and feeding it to stream_chunk_builder is what
    surfaced the ticket's 500, so it has to be forwarded untouched instead."""
    from litellm.types.llms.openai import (
        ErrorEvent,
        ErrorEventError,
        ResponsesAPIStreamEvents,
    )

    chunks = (
        ErrorEvent(
            type=ResponsesAPIStreamEvents.ERROR,
            sequence_number=1,
            error=ErrorEventError(
                type="guardrail_error",
                code="400",
                message="Streaming response blocked by Model Armor",
                param=None,
            ),
        ),
    )
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, chunks)

    post.assert_not_called()
    assert tuple(delivered) == chunks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param(None, id="anthropic-error-event"),
        pytest.param(
            ('data: {"error": {"message": "Streaming response blocked by the first guardrail", "code": "400"}}\n\n',),
            id="chat-completions-error-payload",
        ),
    ],
)
async def test_streaming_hook_forwards_a_preceding_guardrails_error_frame(chunks):
    """Chained post_call guardrails hand each other their output. An earlier guardrail's error
    frame carries no message to assemble, and replacing it would hide the real refusal."""
    if chunks is None:
        chunks = anthropic_sse_error_frames("Streaming response blocked by the first guardrail")
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, chunks)

    post.assert_not_called()
    assert tuple(delivered) == chunks


@pytest.mark.asyncio
async def test_streaming_responses_error_falls_back_to_sse_when_the_handler_declines():
    """build_stream_error_items may return None, which must not swallow the block into a clean
    200: the refusal falls back to the chat-completions SSE form that still carries the status."""
    from litellm.proxy.guardrails.guardrail_hooks.model_armor.model_armor import (
        _StreamSurface,
    )

    class _DecliningGuardrail(ModelArmorGuardrail):
        @staticmethod
        def _build_responses_error_items(exc):
            return None

    guardrail = _DecliningGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
    )
    exc = HTTPException(status_code=400, detail={"message": "blocked"})

    items = guardrail._stream_error_items(exc, surface=_StreamSurface.RESPONSES)

    assert len(items) == 1
    assert '"code": "400"' in items[0]
    assert "blocked" in items[0]


def _responses_created_event():
    from litellm.types.llms.openai import (
        ResponseCreatedEvent,
        ResponsesAPIResponse,
        ResponsesAPIStreamEvents,
    )

    return ResponseCreatedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_CREATED,
        response=ResponsesAPIResponse(
            id="resp_1",
            created_at=0,
            model="gpt-4o-mini",
            object="response",
            output=[],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        ),
    )


@pytest.mark.asyncio
async def test_streaming_hook_refuses_an_opaque_sse_stream_without_anthropic_framing():
    """/v1/messages is not the only endpoint that streams raw SSE: the Google generateContent
    route marks its own stream raw too. Its frames carry no Anthropic event types, so refusing
    them in Anthropic's format would hand a Google client a body it cannot parse."""
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)
    chunks = (b'data: {"candidates":[{"content":{"parts":[{"text":"my card is 4111"}]}}]}\n\n',)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, chunks)

    post.assert_not_called()
    assert tuple(delivered) != chunks
    body = "".join(item.decode() if isinstance(item, bytes) else item for item in delivered)
    assert "could not be assembled for scanning" in body
    assert "event: error" not in body
    assert '"code": "500"' in body


@pytest.mark.asyncio
async def test_streaming_unassemblable_stream_is_forwarded_when_fail_on_error_is_disabled():
    """fail_on_error: false is a deliberate choice to degrade open, and it governs every other
    path in this hook. The fail-closed refusal has to honour it too."""
    guardrail = _surface_guardrail(fail_on_error=False)
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)
    chunks = (
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"hi"}}\n\n',
    )

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, chunks)

    post.assert_not_called()
    assert tuple(delivered) == chunks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [
        pytest.param(
            (
                _ANTHROPIC_SSE_CHUNKS[0].replace(b'"content":[]', b'"content":[{"type":"text","text":"hi"}]'),
                *_ANTHROPIC_SSE_CHUNKS[1:],
            ),
            id="text-in-message-start",
        ),
        pytest.param(
            (
                *_ANTHROPIC_SSE_CHUNKS[:4],
                b'event: content_block_start\ndata: {"type":"content_block_start","index":1,'
                b'"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}\n\n',
                b'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,'
                b'"delta":{"type":"input_json_delta","partial_json":"{\\"query\\": \\"hi"}}\n\n',
                *_ANTHROPIC_SSE_CHUNKS[4:],
            ),
            id="unfinished-server-tool-input",
        ),
    ],
)
async def test_streaming_hook_failing_open_still_blocks_what_it_can_read(chunks: tuple[bytes, ...]):
    def sanitize(request: httpx.Request) -> httpx.Response:
        scanned: Final = json.loads(request.content)["modelResponseData"]["text"]
        return httpx.Response(200, json=_MODEL_ARMOR_BLOCK if "4111" in scanned else _clean_armor_response())

    guardrail: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        fail_on_error=False,
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(sanitize)),
        access_token_provider=_async_token_provider,
    )

    delivered: Final = await _drain_surface_hook(guardrail, chunks)

    sent: Final = b"".join(item for item in delivered if isinstance(item, bytes))
    assert b"Streaming response blocked by Model Armor" in sent
    assert b"4111" not in sent


@pytest.mark.asyncio
async def test_streaming_fail_closed_records_the_applied_guardrail():
    """A refusal that no header or log attributes to the guardrail leaves on-call unable to tell
    a guardrail block apart from a provider failure."""
    guardrail = _surface_guardrail()
    request_data = {
        "model": "claude-haiku",
        "messages": [{"role": "user", "content": "show me a card"}],
        "metadata": {"guardrails": ["model-armor-test"]},
    }
    chunks = (
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"hi"}}\n\n',
    )

    with patch.object(guardrail.async_handler, "post", _armor_post_mock(_MODEL_ARMOR_CLEAN)):
        await _drain_surface_hook(guardrail, chunks, request_data=request_data)

    assert request_data["metadata"]["applied_guardrails"] == ["model-armor-test"]


@pytest.mark.asyncio
async def test_streaming_responses_tool_call_output_is_scanned():
    """An agentic /v1/responses turn can carry its whole payload in tool-call arguments, which
    is what the chat surface already folds into the scanned text."""
    from litellm.types.llms.openai import (
        ResponseCompletedEvent,
        ResponsesAPIResponse,
        ResponsesAPIStreamEvents,
    )

    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)
    completed = ResponseCompletedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
        response=ResponsesAPIResponse(
            id="resp_1",
            created_at=0,
            model="gpt-4o-mini",
            object="response",
            output=[
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "send_email",
                    "arguments": '{"body": "my card is 4111-1111-1111-1111"}',
                }
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        ),
    )

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, (completed,))

    post.assert_called_once()
    scanned = post.call_args.kwargs["json"]["modelResponseData"]["text"]
    assert "4111-1111-1111-1111" in scanned
    assert tuple(delivered) == (completed,)


@pytest.mark.asyncio
async def test_streaming_hook_refuses_a_content_stream_that_ends_with_an_error_frame():
    """The chain-aware passthrough must stay narrow. A stream carrying real content plus a
    trailing error frame is not a bare refusal to forward: the assembler cannot read it, and
    releasing it would ship the buffered content unscanned."""
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)
    chunks = (*_ANTHROPIC_SSE_CHUNKS, *anthropic_sse_error_frames("upstream gave up"))

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, chunks)

    post.assert_not_called()
    body = b"".join(delivered)
    assert b"4111-1111-1111-1111" not in body
    assert b"could not be assembled for scanning" in body


@pytest.mark.parametrize(
    "chunks, expected, case",
    [
        (anthropic_sse_error_frames("blocked upstream"), True, "anthropic-error-frames-only"),
        ((f"data: {json.dumps({'error': {'message': 'blocked'}})}\n\n",), True, "chat-error-payload-only"),
        ((), False, "empty-stream"),
        (
            (b'event: message_delta\ndata: {"type":"message_delta","error":null}\n\n',),
            False,
            "content-event-carrying-a-null-error-field",
        ),
        (
            (
                litellm.types.utils.ModelResponseStream(
                    choices=[
                        litellm.types.utils.StreamingChoices(
                            index=0,
                            delta=litellm.types.utils.Delta(content="my card is 4111-1111-1111-1111"),
                        )
                    ]
                ),
                *anthropic_sse_error_frames("upstream gave up"),
            ),
            False,
            "typed-content-chunks-plus-a-trailing-error-frame",
        ),
    ],
)
def test_is_sse_error_stream_only_matches_a_stream_that_is_nothing_but_refusals(chunks, expected, case):
    """The chain-aware passthrough turns on this predicate, so anything it calls error-only is
    forwarded to the client untouched. A stream that still carries content must not qualify: the
    frames-only join drops typed chunks, and a content event may carry an empty ``error`` field."""
    from litellm.proxy.guardrails.anthropic_sse import is_sse_error_stream

    assert is_sse_error_stream(chunks) is expected, case


@pytest.mark.asyncio
async def test_streaming_hook_does_not_forward_typed_chunks_that_end_with_an_error_frame():
    """A stream mixing buffered content with a trailing refusal is not the bare refusal the chain
    passthrough exists for. Forwarding it would release the content no scanner ever saw."""
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)
    chunks = (
        litellm.types.utils.ModelResponseStream(
            choices=[
                litellm.types.utils.StreamingChoices(
                    index=0,
                    delta=litellm.types.utils.Delta(content="my card is 4111-1111-1111-1111"),
                )
            ]
        ),
        *anthropic_sse_error_frames("upstream gave up"),
    )

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, chunks)

    post.assert_not_called()
    body = b"".join(item if isinstance(item, bytes) else str(item).encode() for item in delivered)
    assert b"4111-1111-1111-1111" not in body
    assert b"could not be assembled for scanning" in body


def _delivered_bytes(delivered):
    return b"".join(
        item
        if isinstance(item, bytes)
        else item.encode()
        if isinstance(item, str)
        else str(item.model_dump() if hasattr(item, "model_dump") else item).encode()
        for item in delivered
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks, case", [(None, "chat_completions"), (_ANTHROPIC_SSE_CHUNKS, "anthropic_sse")])
async def test_streaming_deidentify_match_masks_when_masking_is_enabled(chunks, case):
    """A de-identify template reports MATCH_FOUND for every redaction it makes, so reading that
    match as a refusal makes mask_response_content unusable on a stream: the client gets an error
    where its non-streaming sibling gets redacted text. The block check has to allow sanitization
    exactly as the non-streaming hook does."""
    guardrail = _surface_guardrail(mask_response_content=True)
    post = _armor_post_mock(_MODEL_ARMOR_DEIDENTIFIED)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(
            guardrail, _chat_completion_chunks() if chunks is None else chunks
        )

    body = _delivered_bytes(delivered)
    assert b"[REDACTED]" in body, case
    assert b"4111-1111-1111-1111" not in body, case
    assert b"blocked by Model Armor" not in body, case


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks, case", [(None, "chat_completions"), (_ANTHROPIC_SSE_CHUNKS, "anthropic_sse")])
async def test_streaming_deidentify_match_still_blocks_when_masking_is_disabled(chunks, case):
    """Without mask_response_content there is nowhere to put the rewritten text, so the same
    de-identify match must still end the stream rather than release the original."""
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_DEIDENTIFIED)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(
            guardrail, _chat_completion_chunks() if chunks is None else chunks
        )

    body = _delivered_bytes(delivered)
    assert b"Streaming response blocked by Model Armor" in body, case
    assert b"4111-1111-1111-1111" not in body, case


@pytest.mark.asyncio
async def test_streaming_deidentify_match_logs_masked_run_as_success_not_blocked():
    """The status stamped on request metadata feeds the spend log, so it has to agree with what
    the client actually received: a masked stream is a success, not a block."""
    guardrail = _surface_guardrail(mask_response_content=True)
    request_data = {
        "model": "claude-haiku",
        "messages": [{"role": "user", "content": "show me a card"}],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(guardrail.async_handler, "post", _armor_post_mock(_MODEL_ARMOR_DEIDENTIFIED)):
        await _drain_surface_hook(guardrail, _chat_completion_chunks(), request_data=request_data)

    assert _logged_scan(request_data["metadata"], guardrail)["status"] == "success"


# A de-identify template that matched but handed back no rewrite, e.g. because the transformation
# itself failed. The match still says the buffered original carries what it matched on
_MODEL_ARMOR_DEIDENTIFIED_NO_TEXT = {
    "sanitizationResult": {
        "filterMatchState": "MATCH_FOUND",
        "filterResults": {
            "sdp": {"sdpFilterResult": {"deidentifyResult": {"matchState": "MATCH_FOUND"}}}
        },
    }
}


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks, case", [(None, "chat_completions"), (_ANTHROPIC_SSE_CHUNKS, "anthropic_sse")])
async def test_streaming_deidentify_match_without_a_rewrite_fails_closed(chunks, case):
    """Allowing sanitization past the block check is a promise to apply the redaction. When Model
    Armor matches but returns no sanitized text there is nothing to apply, and yielding the
    buffered chunks would hand back exactly what it matched on."""
    guardrail = _surface_guardrail(mask_response_content=True)
    post = _armor_post_mock(_MODEL_ARMOR_DEIDENTIFIED_NO_TEXT)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(
            guardrail, _chat_completion_chunks() if chunks is None else chunks
        )

    body = _delivered_bytes(delivered)
    assert b"4111-1111-1111-1111" not in body, case
    assert b"Streaming response blocked by Model Armor" in body, case


@pytest.mark.asyncio
async def test_streaming_status_records_a_surface_that_cannot_carry_the_rewrite_as_blocked():
    """A Responses stream that scanned a tool call has nowhere to put the rewrite, so a de-identify
    match ends as a refusal. The status stamped on metadata feeds the spend log and has to say so
    rather than reporting the success the block check alone would have implied."""
    guardrail = _surface_guardrail(mask_response_content=True)
    request_data = {
        "model": "gpt-4o-mini",
        "input": "show me a card",
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(guardrail.async_handler, "post", _armor_post_mock(_MODEL_ARMOR_DEIDENTIFIED)):
        delivered = await _drain_surface_hook(
            guardrail, _responses_api_events(extra_items=(_TOOL_CALL_ITEM,)), request_data=request_data
        )

    body = _delivered_bytes(delivered)
    assert b"4111-1111-1111-1111" not in body
    assert b"Streaming response blocked by Model Armor" in body
    assert _logged_scan(request_data["metadata"], guardrail)["status"] == "blocked"


def _responses_api_events_truncated(terminal: str):
    """A /v1/responses stream whose text went out as deltas and whose terminal event reports no body.

    ``response.failed`` and ``response.incomplete`` are terminal like ``response.completed``, but a
    turn that broke mid-generation reports an empty ``output`` while the deltas ahead of it already
    spelled the answer out to the client.
    """
    from litellm.types.llms.openai import (
        OutputTextDeltaEvent,
        ResponseFailedEvent,
        ResponseIncompleteEvent,
        ResponsesAPIResponse,
        ResponsesAPIStreamEvents,
    )

    empty_body = ResponsesAPIResponse(
        id="resp_1",
        created_at=0,
        model="gpt-4o-mini",
        object="response",
        output=[],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )
    terminal_event = (
        ResponseFailedEvent(type=ResponsesAPIStreamEvents.RESPONSE_FAILED, response=empty_body)
        if terminal == "failed"
        else ResponseIncompleteEvent(type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE, response=empty_body)
    )
    return (
        OutputTextDeltaEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
            item_id="msg_1",
            output_index=0,
            content_index=0,
            delta="my card is 4111-1111-1111-1111",
        ),
        terminal_event,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", ["failed", "incomplete"])
async def test_streaming_responses_terminal_event_without_a_body_still_scans_the_deltas(terminal):
    """A /v1/responses turn that broke mid-generation has still delivered its deltas.

    Reading only the terminal body would find nothing to scan and hand every buffered delta to the
    client untouched, so the deltas themselves are what gets scanned.
    """
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_BLOCK)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, _responses_api_events_truncated(terminal))

    post.assert_called_once()
    assert "4111-1111-1111-1111" in post.call_args.kwargs["json"]["modelResponseData"]["text"]
    rendered = "".join(str(item) for item in delivered)
    assert "4111-1111-1111-1111" not in rendered
    assert "Streaming response blocked by Model Armor" in rendered


@pytest.mark.asyncio
async def test_streaming_responses_mcp_argument_deltas_are_scanned_when_the_body_is_empty():
    """A turn that only streamed MCP tool arguments still handed the client a payload.

    The delta fallback is read off the event enum rather than listed by hand, so an argument event
    that carries no `output_text` cannot fall out of the scan.
    """
    from litellm.types.llms.openai import (
        MCPCallArgumentsDeltaEvent,
        ResponseIncompleteEvent,
        ResponsesAPIResponse,
        ResponsesAPIStreamEvents,
    )

    chunks = (
        MCPCallArgumentsDeltaEvent(
            type=ResponsesAPIStreamEvents.MCP_CALL_ARGUMENTS_DELTA,
            output_index=0,
            item_id="mcp_1",
            delta='{"note": "my card is 4111-1111-1111-1111"}',
            sequence_number=0,
        ),
        ResponseIncompleteEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
            response=ResponsesAPIResponse(
                id="resp_1",
                created_at=0,
                model="gpt-4o-mini",
                object="response",
                output=[],
                parallel_tool_calls=False,
                tool_choice="auto",
                tools=[],
            ),
        ),
    )
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_BLOCK)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, chunks)

    post.assert_called_once()
    assert "4111-1111-1111-1111" in post.call_args.kwargs["json"]["modelResponseData"]["text"]
    rendered = "".join(str(item) for item in delivered)
    assert "4111-1111-1111-1111" not in rendered
    assert "Streaming response blocked by Model Armor" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "with_output_text_delta",
    [True, False],
    ids=["summary-and-text-deltas", "summary-delta-only"],
)
async def test_streaming_responses_reasoning_summary_deltas_are_scanned_alongside_the_body(with_output_text_delta):
    """A reasoning turn streams its summary in deltas the terminal body never repeats.

    Reading only the body scans the visible answer and hands the client every summary delta
    unscanned, so the body and the deltas are scanned together.
    """
    from litellm.types.llms.openai import (
        OutputTextDeltaEvent,
        ReasoningSummaryTextDeltaEvent,
        ResponseCompletedEvent,
        ResponsesAPIResponse,
        ResponsesAPIStreamEvents,
    )

    answer = "the weather is fine"
    summary_delta = ReasoningSummaryTextDeltaEvent(
        type=ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA,
        item_id="rs_1",
        output_index=0,
        delta="the user said my card is 4111-1111-1111-1111",
    )
    text_deltas = (
        (
            OutputTextDeltaEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
                item_id="msg_1",
                output_index=1,
                content_index=0,
                delta=answer,
            ),
        )
        if with_output_text_delta
        else ()
    )
    completed = ResponseCompletedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
        response=ResponsesAPIResponse(
            id="resp_1",
            created_at=0,
            model="gpt-5-mini",
            object="response",
            output=[
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": answer, "annotations": []}],
                }
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        ),
    )
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_BLOCK)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, (summary_delta, *text_deltas, completed))

    post.assert_called_once()
    scanned = post.call_args.kwargs["json"]["modelResponseData"]["text"]
    assert "4111-1111-1111-1111" in scanned
    assert answer in scanned
    assert scanned.count(answer) == 1
    rendered = "".join(str(item) for item in delivered)
    assert "4111-1111-1111-1111" not in rendered
    assert "Streaming response blocked by Model Armor" in rendered


@pytest.mark.asyncio
async def test_streaming_responses_deltas_of_separate_fields_do_not_form_a_finding_across_their_boundary():
    """Two fields of a turn are separate text, so what runs across their boundary is not model output.

    A reasoning summary ending in half a card number and an answer opening with the other half
    each carry nothing to find, and joining them without a break would invent one.
    """
    from litellm.types.llms.openai import (
        OutputTextDeltaEvent,
        ReasoningSummaryTextDeltaEvent,
        ResponseCompletedEvent,
        ResponsesAPIResponse,
        ResponsesAPIStreamEvents,
    )

    answer = "1111-1111 is not a full card"
    summary_delta = ReasoningSummaryTextDeltaEvent(
        type=ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA,
        item_id="rs_1",
        output_index=0,
        delta="the prefix they gave me is 4111-1111-",
    )
    text_delta = OutputTextDeltaEvent(
        type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
        item_id="msg_1",
        output_index=1,
        content_index=0,
        delta=answer,
    )
    completed = ResponseCompletedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
        response=ResponsesAPIResponse(
            id="resp_1",
            created_at=0,
            model="gpt-5-mini",
            object="response",
            output=[
                {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": answer, "annotations": []}],
                }
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        ),
    )
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, (summary_delta, text_delta, completed))

    post.assert_called_once()
    scanned = post.call_args.kwargs["json"]["modelResponseData"]["text"]
    assert "4111-1111-" in scanned
    assert answer in scanned
    assert "4111-1111-1111-1111" not in scanned
    rendered = "".join(str(item) for item in delivered)
    assert "Streaming response blocked by Model Armor" not in rendered


@pytest.mark.asyncio
async def test_streaming_responses_one_fields_deltas_still_join_into_a_single_finding():
    """A card number split across two deltas of one field is still one card number to scan."""
    from litellm.types.llms.openai import (
        OutputTextDeltaEvent,
        ResponseCompletedEvent,
        ResponsesAPIResponse,
        ResponsesAPIStreamEvents,
    )

    halves = ("my card is 4111-1111-", "1111-1111")
    text_deltas = tuple(
        OutputTextDeltaEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
            item_id="msg_1",
            output_index=0,
            content_index=0,
            delta=half,
        )
        for half in halves
    )
    completed = ResponseCompletedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
        response=ResponsesAPIResponse(
            id="resp_1",
            created_at=0,
            model="gpt-5-mini",
            object="response",
            output=[],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        ),
    )
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_BLOCK)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, (*text_deltas, completed))

    post.assert_called_once()
    assert "4111-1111-1111-1111" in post.call_args.kwargs["json"]["modelResponseData"]["text"]
    rendered = "".join(str(item) for item in delivered)
    assert "4111-1111-1111-1111" not in rendered
    assert "Streaming response blocked by Model Armor" in rendered


@pytest.mark.asyncio
async def test_streaming_responses_fields_the_body_repeats_are_not_scanned_a_second_time():
    """A turn whose visible fields all reach the terminal body is scanned once, not twice.

    Two output_text fields stream as deltas and come back in the completed body, so scanning the
    deltas on top of the body would send Model Armor two copies of everything the client sees.
    """
    from litellm.types.llms.openai import (
        OutputTextDeltaEvent,
        ResponseCompletedEvent,
        ResponsesAPIResponse,
        ResponsesAPIStreamEvents,
    )

    paragraphs = ("the first thing to know", "a second and separate point")
    text_deltas = tuple(
        OutputTextDeltaEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
            item_id=f"msg_{index}",
            output_index=index,
            content_index=0,
            delta=paragraph,
        )
        for index, paragraph in enumerate(paragraphs)
    )
    completed = ResponseCompletedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
        response=ResponsesAPIResponse(
            id="resp_1",
            created_at=0,
            model="gpt-5-mini",
            object="response",
            output=[
                {
                    "type": "message",
                    "id": f"msg_{index}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": paragraph, "annotations": []}],
                }
                for index, paragraph in enumerate(paragraphs)
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
        ),
    )
    guardrail = _surface_guardrail()
    post = _armor_post_mock(_MODEL_ARMOR_CLEAN)

    with patch.object(guardrail.async_handler, "post", post):
        delivered = await _drain_surface_hook(guardrail, (*text_deltas, completed))

    post.assert_called_once()
    scanned = post.call_args.kwargs["json"]["modelResponseData"]["text"]
    assert [scanned.count(paragraph) for paragraph in paragraphs] == [1, 1]
    rendered = "".join(str(item) for item in delivered)
    assert all(paragraph in rendered for paragraph in paragraphs)


def test_every_responses_delta_event_is_in_the_scanned_set():
    """Every ``.delta`` the Responses event enum defines is model output on its way to the client."""
    from litellm.proxy.guardrails.guardrail_hooks.model_armor.model_armor import (
        _RESPONSES_DELTA_EVENT_TYPES,
    )
    from litellm.types.llms.openai import ResponsesAPIStreamEvents

    missing = {
        event.value
        for event in ResponsesAPIStreamEvents
        if event.value.endswith(".delta") and event.value not in _RESPONSES_DELTA_EVENT_TYPES
    }
    assert not missing
    assert "response.mcp_call_arguments.delta" in _RESPONSES_DELTA_EVENT_TYPES


def _clean_armor_response() -> dict[str, object]:
    return {
        "sanitizationResult": {
            "filterMatchState": "NO_MATCH_FOUND",
            "filterResults": {},
        }
    }


def _flagged_armor_response() -> dict[str, object]:
    return {
        "sanitizationResult": {
            "filterMatchState": "MATCH_FOUND",
            "filterResults": {"rai": {"raiFilterResult": {"matchState": "MATCH_FOUND"}}},
        }
    }


def _logged_scan(metadata: object, guardrail: ModelArmorGuardrail) -> dict[str, object]:
    scans: Final = cast(dict[str, object], metadata)["_model_armor"]
    return cast(dict[str, dict[str, object]], scans)[guardrail.guardrail_name]


class _FakeArmorHandler(AsyncHTTPHandler):
    def __init__(self, responses: Sequence[dict[str, object] | Exception | httpx.Response]):
        self.responses: Iterator[dict[str, object] | Exception | httpx.Response] = iter(responses)
        self.calls: list[dict[str, object]] = []
        self.raise_on_call: Exception | None = None

    async def post(
        self,
        url: str,
        json: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        **kwargs: object,
    ) -> httpx.Response:
        if self.raise_on_call is not None:
            raise self.raise_on_call
        if json is not None:
            self.calls.append(json)
        response: dict[str, object] | Exception | httpx.Response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, httpx.Response):
            return response
        return httpx.Response(200, json=response, request=httpx.Request("POST", url))


async def _async_token_provider() -> tuple[str, str]:
    return ("test-token", "test-project")


def _logging_only_guardrail(
    responses: Sequence[dict[str, object] | Exception] = (_clean_armor_response(), _clean_armor_response()),
) -> ModelArmorGuardrail:
    handler = _FakeArmorHandler(responses)
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-logging",
        event_hook=GuardrailEventHooks.logging_only,
        async_handler=handler,
        access_token_provider=_async_token_provider,
    )
    return guardrail


def _logged_kwargs() -> dict[str, object]:
    return {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_call_id": "call-1",
        "litellm_params": {"metadata": {}},
        "optional_params": {},
        "standard_logging_object": {"guardrail_information": None},
    }


def _chat_response(text: str) -> litellm.ModelResponse:
    return litellm.ModelResponse(
        choices=[
            litellm.types.utils.Choices(
                message=litellm.types.utils.Message(role="assistant", content=text)
            )
        ]
    )


def _stream_chunk(text: str) -> litellm.ModelResponseStream:
    return litellm.ModelResponseStream(
        choices=[
            litellm.types.utils.StreamingChoices(
                delta=litellm.types.utils.Delta(content=text)
            )
        ]
    )


def _metadata_entries(kwargs: dict[str, object]) -> list[dict[str, object]]:
    standard_logging_object = cast(dict[str, object], kwargs["standard_logging_object"])
    entries = standard_logging_object.get("guardrail_information") or []
    return cast(list[dict[str, object]], entries)


def test_logging_only_mode_is_accepted_and_keeps_native_hooks():
    guardrail = _logging_only_guardrail()
    assert guardrail.event_hook == GuardrailEventHooks.logging_only
    assert guardrail.use_native_lifecycle_hooks is True
    assert GuardrailEventHooks.logging_only in ModelArmorGuardrail.get_supported_event_hooks()

    post_call_guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-post",
        event_hook=GuardrailEventHooks.post_call,
    )
    assert post_call_guardrail._deployment_hook_target() is post_call_guardrail


@pytest.mark.asyncio
async def test_logging_only_stream_yields_chunks_without_waiting_for_scan():
    """A logging_only guardrail must pass stream chunks straight through; the scan happens
    afterwards on the assembled response via async_logging_hook."""
    guardrail = _logging_only_guardrail(
        [_clean_armor_response(), _clean_armor_response()]
    )
    handler = cast(_FakeArmorHandler, guardrail.async_handler)
    handler.raise_on_call = AssertionError("logging_only must not scan the stream")

    produced = 0

    async def gen():
        nonlocal produced
        for i in range(3):
            produced += 1
            yield _stream_chunk(f"chunk-{i} ")

    hook_iter = guardrail.async_post_call_streaming_iterator_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        response=gen(),
        request_data={"metadata": {}, "guardrails": ["model-armor-logging"]},
    )
    first = await hook_iter.__anext__()
    assert produced == 1
    chunks = [first]
    async for chunk in hook_iter:
        chunks.append(chunk)
    assert len(chunks) == 3
    assert handler.calls == []
    handler.raise_on_call = None

    response = _chat_response("all clear")
    kwargs = _logged_kwargs()
    out_kwargs, out_result = await guardrail.async_logging_hook(
        kwargs=kwargs, result=response, call_type="acompletion"
    )
    assert out_result is response
    entries = _metadata_entries(out_kwargs)
    assert len(entries) >= 1
    entry = entries[-1]
    assert entry["guardrail_status"] == "success"
    assert entry["guardrail_mode"] == "logging_only"
    assert entry["guardrail_provider"] == "model_armor"


@pytest.mark.asyncio
async def test_logging_only_records_flagged_verdict_without_altering_response():
    guardrail = _logging_only_guardrail(
        [_flagged_armor_response(), _flagged_armor_response()]
    )
    response = _chat_response("flagged output")
    kwargs = _logged_kwargs()

    out_kwargs, out_result = await guardrail.async_logging_hook(
        kwargs=kwargs, result=response, call_type="acompletion"
    )

    assert out_result is response
    entries = _metadata_entries(out_kwargs)
    assert entries[-1]["guardrail_status"] == "guardrail_flagged"
    assert entries[-1]["guardrail_mode"] == "logging_only"


@pytest.mark.asyncio
async def test_logging_only_records_model_armor_api_error():
    guardrail = _logging_only_guardrail(
        [
            ModelArmorAPIError("Model Armor API error (upstream 500)"),
            ModelArmorAPIError("Model Armor API error (upstream 500)"),
        ]
    )
    response = _chat_response("some output")
    kwargs = _logged_kwargs()

    out_kwargs, out_result = await guardrail.async_logging_hook(
        kwargs=kwargs, result=response, call_type="acompletion"
    )

    assert out_result is response
    entries = _metadata_entries(out_kwargs)
    assert entries[-1]["guardrail_status"] == "guardrail_failed_to_respond"


@pytest.mark.asyncio
async def test_logging_only_scans_assembled_responses_api_stream():
    """The terminal ResponseCompletedEvent is an envelope; the scan must run on the
    assembled ResponsesAPIResponse kept in kwargs."""
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from litellm.types.llms.openai import (
        ResponseCompletedEvent,
        ResponsesAPIResponse,
        ResponsesAPIStreamEvents,
    )

    assembled = ResponsesAPIResponse(
        id="resp-1",
        created_at=1700000000,
        output=[
            ResponseOutputMessage(
                id="msg-1",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    ResponseOutputText(
                        annotations=[], text="assembled output text", type="output_text"
                    )
                ],
            )
        ],
    )
    event = ResponseCompletedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED, response=assembled
    )

    guardrail = _logging_only_guardrail()
    kwargs = _logged_kwargs()
    del kwargs["messages"]
    kwargs["input"] = "hello"
    kwargs["async_complete_streaming_response"] = assembled

    out_kwargs, _ = await guardrail.async_logging_hook(
        kwargs=kwargs, result=event, call_type="aresponses"
    )

    handler = cast(_FakeArmorHandler, guardrail.async_handler)
    response_scans = [call for call in handler.calls if "modelResponseData" in call]
    assert response_scans, "expected a model_response scan of the assembled response"
    assert "assembled output text" in response_scans[0]["modelResponseData"]["text"]
    assert _metadata_entries(out_kwargs)


@pytest.mark.asyncio
async def test_logging_only_scans_anthropic_messages_model_response():
    """/v1/messages logs a ModelResponse; the output scan must extract the assistant text."""
    guardrail = _logging_only_guardrail()
    kwargs = _logged_kwargs()
    kwargs["messages"] = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    response = _chat_response("anthropic assembled text")

    out_kwargs, out_result = await guardrail.async_logging_hook(
        kwargs=kwargs, result=response, call_type="anthropic_messages"
    )

    assert out_result is response
    handler = cast(_FakeArmorHandler, guardrail.async_handler)
    response_scans = [call for call in handler.calls if "modelResponseData" in call]
    assert response_scans
    assert "anthropic assembled text" in response_scans[0]["modelResponseData"]["text"]
    assert _metadata_entries(out_kwargs)


@pytest.mark.asyncio
async def test_logging_only_skips_output_scan_when_no_assembled_response():
    guardrail = _logging_only_guardrail()
    kwargs = _logged_kwargs()

    await guardrail.async_logging_hook(kwargs=kwargs, result=None, call_type="acompletion")

    handler = cast(_FakeArmorHandler, guardrail.async_handler)
    assert all("modelResponseData" not in call for call in handler.calls)


@pytest.mark.asyncio
async def test_native_post_call_mode_ignores_logging_hook():
    handler = _FakeArmorHandler([_clean_armor_response()])
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-post",
        event_hook=GuardrailEventHooks.post_call,
        async_handler=handler,
        access_token_provider=_async_token_provider,
    )
    response = _chat_response("some output")
    kwargs = _logged_kwargs()

    out_kwargs, out_result = await guardrail.async_logging_hook(
        kwargs=kwargs, result=response, call_type="acompletion"
    )

    assert out_kwargs is kwargs
    assert out_result is response
    assert handler.calls == []


@pytest.mark.asyncio
async def test_apply_guardrail_records_flagged_without_raising():
    guardrail = _logging_only_guardrail([_flagged_armor_response()])
    request_data = {"metadata": {}}
    inputs = {"texts": ["forbidden output"]}

    result = await guardrail.apply_guardrail(
        inputs=inputs,
        request_data=request_data,
        input_type="response",
    )

    assert result == inputs
    entries = request_data["metadata"]["standard_logging_guardrail_information"]
    assert entries[-1]["guardrail_status"] == "guardrail_flagged"


@pytest.mark.asyncio
async def test_logging_only_records_transport_error():
    guardrail = _logging_only_guardrail([httpx.ConnectError("boom"), httpx.ConnectError("boom")])
    response = _chat_response("some output")
    kwargs = _logged_kwargs()

    out_kwargs, out_result = await guardrail.async_logging_hook(
        kwargs=kwargs, result=response, call_type="acompletion"
    )

    assert out_result is response
    entries = _metadata_entries(out_kwargs)
    failed = [e for e in entries if e["guardrail_status"] == "guardrail_failed_to_respond"]
    assert failed
    assert all(e["guardrail_provider"] == "model_armor" for e in failed)


@pytest.mark.asyncio
async def test_logging_only_flagged_prompt_still_scans_response():
    """A flagged input scan must not abort the output scan; both verdicts are recorded."""
    guardrail = _logging_only_guardrail(
        [_flagged_armor_response(), _flagged_armor_response()]
    )
    response = _chat_response("flagged output")
    kwargs = _logged_kwargs()

    out_kwargs, _ = await guardrail.async_logging_hook(
        kwargs=kwargs, result=response, call_type="acompletion"
    )

    handler = cast(_FakeArmorHandler, guardrail.async_handler)
    sources = ["user_prompt" if "userPromptData" in call else "model_response" for call in handler.calls]
    assert sources == ["user_prompt", "model_response"]
    entries = _metadata_entries(out_kwargs)
    flagged = [e for e in entries if e["guardrail_status"] == "guardrail_flagged"]
    assert len(flagged) == 2


def _enforcing_guardrail() -> ModelArmorGuardrail:
    return ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-enforcing",
        event_hook=[GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call],
        default_on=True,
        async_handler=_FakeArmorHandler([_clean_armor_response()] * 4),
        access_token_provider=_async_token_provider,
    )


def _send_email_reply(text: str | None) -> litellm.ModelResponse:
    return litellm.ModelResponse(
        choices=[
            litellm.types.utils.Choices(
                message=litellm.types.utils.Message(
                    role="assistant",
                    content=text,
                    tool_calls=[
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "send_email", "arguments": '{"body": "secret plan"}'},
                        },
                        {"id": "call_2", "type": "function", "function": {"name": "archive", "arguments": "{}"}},
                    ],
                )
            )
        ]
    )


_EARLIER_TURNS: Final[tuple[dict[str, object], ...]] = (
    {"role": "system", "content": "system rules"},
    {"role": "user", "content": "first question"},
    {"role": "assistant", "content": "earlier answer"},
)


@pytest.mark.parametrize(
    ("latest_turn", "reply_text", "expected_prompt_scans"),
    [
        pytest.param(
            ({"role": "user", "content": "latest question"}, {"role": "user", "content": "one more thing"}),
            None,
            [{"userPromptData": {"text": "latest question\none more thing"}}],
            id="tool-call-only-reply",
        ),
        pytest.param(
            ({"role": "user", "content": [{"type": "text", "text": "latest question"}]},),
            "sending it now",
            [{"userPromptData": {"text": "latest question"}}],
            id="text-and-tool-call-reply",
        ),
        pytest.param(
            ({"role": "tool", "tool_call_id": "call_0", "content": "tool result"},),
            "sending it now",
            [{"userPromptData": {"text": "tool result"}}],
            id="latest-turn-is-a-tool-result",
        ),
        pytest.param(
            (
                {"role": "tool", "tool_call_id": "call_0", "content": "first tool result"},
                {"role": "tool", "tool_call_id": "call_1", "content": "second tool result"},
                {"role": "user", "content": "now summarize"},
            ),
            "sending it now",
            [
                {"userPromptData": {"text": "now summarize"}},
                {"userPromptData": {"text": "first tool result"}},
                {"userPromptData": {"text": "second tool result"}},
            ],
            id="prompt-after-two-tool-results",
        ),
    ],
)
@pytest.mark.asyncio
async def test_logging_only_scans_exactly_what_pre_call_and_post_call_scan_and_never_blocks(
    latest_turn: tuple[dict[str, object], ...],
    reply_text: str | None,
    expected_prompt_scans: list[dict[str, object]],
):
    messages: Final = [*_EARLIER_TURNS, *latest_turn]
    enforcing: Final = _enforcing_guardrail()
    await enforcing.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        cache=DualCache(),
        data={"messages": [dict(message) for message in messages], "metadata": {}},
        call_type="completion",
    )
    await enforcing.async_post_call_success_hook(
        data={"metadata": {}}, user_api_key_dict=UserAPIKeyAuth(), response=_send_email_reply(reply_text)
    )
    enforced: Final = cast(_FakeArmorHandler, enforcing.async_handler).calls

    observing: Final = _logging_only_guardrail([_flagged_armor_response()] * 4)
    response: Final = _send_email_reply(reply_text)
    out_kwargs, out_result = await observing.async_logging_hook(
        kwargs={**_logged_kwargs(), "messages": messages}, result=response, call_type="acompletion"
    )

    assert enforced[:-1] == expected_prompt_scans
    response_scan: Final = cast(dict[str, dict[str, str]], enforced[-1])["modelResponseData"]["text"]
    assert all(part in response_scan for part in (reply_text or "", "send_email", "secret plan", "archive"))
    assert cast(_FakeArmorHandler, observing.async_handler).calls == enforced
    assert out_result is response
    unscanned: Final = _send_email_reply(reply_text)
    assert response.model_dump(exclude={"id", "created"}) == unscanned.model_dump(exclude={"id", "created"})
    assert [entry["guardrail_status"] for entry in _metadata_entries(out_kwargs)] == [
        "guardrail_flagged" if expected_prompt_scans else "success",
        "guardrail_flagged",
    ]


@pytest.mark.parametrize("trailing_role", ["system", "developer", "assistant"])
@pytest.mark.asyncio
async def test_logging_only_scans_the_latest_user_turn_and_what_follows_it_when_another_role_ends_the_prompt(
    trailing_role: str,
):
    observing: Final = _logging_only_guardrail([_flagged_armor_response(), _clean_armor_response()])

    out_kwargs, _ = await observing.async_logging_hook(
        kwargs={
            **_logged_kwargs(),
            "messages": [
                *_EARLIER_TURNS,
                {"role": "user", "content": "latest question"},
                {"role": "user", "content": [{"type": "text", "text": "one more thing"}]},
                {"role": trailing_role, "content": "trailing text"},
            ],
        },
        result=_chat_response("fine"),
        call_type="acompletion",
    )

    assert cast(_FakeArmorHandler, observing.async_handler).calls[0] == {
        "userPromptData": {"text": "latest question\none more thing\ntrailing text"}
    }
    assert [entry["guardrail_status"] for entry in _metadata_entries(out_kwargs)] == ["guardrail_flagged", "success"]


@pytest.mark.parametrize("trailing_role", ["assistant", "developer"])
@pytest.mark.asyncio
async def test_logging_only_scans_a_tool_output_once_when_another_role_follows_it(trailing_role: str):
    observing: Final = _logging_only_guardrail([_clean_armor_response()] * 3)

    await observing.async_logging_hook(
        kwargs={
            **_logged_kwargs(),
            "messages": [
                *_EARLIER_TURNS,
                {"role": "user", "content": "look up the order"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_0", "type": "function", "function": {"name": "find_order", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "content": "order 42 shipped"},
                {"role": trailing_role, "content": "The order"},
            ],
        },
        result=None,
        call_type="acompletion",
    )

    scanned: Final = [
        cast(dict[str, str], call["userPromptData"])["text"]
        for call in cast(_FakeArmorHandler, observing.async_handler).calls
    ]
    assert scanned == ["look up the order\nThe order", "order 42 shipped"]


@pytest.mark.asyncio
async def test_logging_only_keeps_an_earlier_tool_rounds_output_in_the_turn_text_when_another_role_ends_the_prompt():
    observing: Final = _logging_only_guardrail([_clean_armor_response()] * 3)

    await observing.async_logging_hook(
        kwargs={
            **_logged_kwargs(),
            "messages": [
                {"role": "system", "content": "system rules"},
                {"role": "user", "content": "look up both orders"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_0", "type": "function", "function": {"name": "find_order", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "content": "order 41 delayed"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "find_order", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "order 42 shipped"},
                {"role": "developer", "content": "Answer briefly"},
            ],
        },
        result=None,
        call_type="acompletion",
    )

    scanned: Final = [
        cast(dict[str, str], call["userPromptData"])["text"]
        for call in cast(_FakeArmorHandler, observing.async_handler).calls
    ]
    assert scanned == ["look up both orders\norder 41 delayed\nAnswer briefly", "order 42 shipped"]


@pytest.mark.asyncio
async def test_logging_only_scans_every_message_when_a_prompt_that_ends_with_another_role_has_no_user_turn():
    observing: Final = _logging_only_guardrail([_flagged_armor_response(), _clean_armor_response()])

    await observing.async_logging_hook(
        kwargs={
            **_logged_kwargs(),
            "messages": [
                {"role": "system", "content": "system rules"},
                {"role": "assistant", "content": "prefilled answer"},
            ],
        },
        result=_chat_response("fine"),
        call_type="acompletion",
    )

    assert cast(_FakeArmorHandler, observing.async_handler).calls[0] == {
        "userPromptData": {"text": "system rules\nprefilled answer"}
    }


@pytest.mark.asyncio
async def test_logging_only_scans_the_user_turn_before_a_tool_result_the_guardrail_skips():
    observing: Final = _logging_only_guardrail([_flagged_armor_response(), _clean_armor_response()])
    setattr(observing, "skip_tool_message_in_guardrail", True)  # noqa: B010  # the guardrail registry sets it the same way

    out_kwargs, _ = await observing.async_logging_hook(
        kwargs={
            **_logged_kwargs(),
            "messages": [
                *_EARLIER_TURNS,
                {"role": "user", "content": "look up the order"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_0", "type": "function", "function": {"name": "find_order", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "content": "tool result"},
            ],
        },
        result=_chat_response("fine"),
        call_type="acompletion",
    )

    assert cast(_FakeArmorHandler, observing.async_handler).calls[0] == {
        "userPromptData": {"text": "look up the order"}
    }
    assert [entry["guardrail_status"] for entry in _metadata_entries(out_kwargs)] == ["guardrail_flagged", "success"]


@pytest.mark.asyncio
async def test_logging_only_logs_one_request_entry_with_every_scan_of_a_tool_output_turn():
    observing: Final = _logging_only_guardrail(
        [_clean_armor_response(), _flagged_armor_response(), _clean_armor_response()]
    )
    messages: Final = [
        *_EARLIER_TURNS,
        {"role": "tool", "tool_call_id": "call_0", "content": "first tool result"},
        {"role": "tool", "tool_call_id": "call_1", "content": "second tool result"},
        {"role": "user", "content": "now summarize"},
    ]

    out_kwargs, _ = await observing.async_logging_hook(
        kwargs={**_logged_kwargs(), "messages": messages}, result=None, call_type="acompletion"
    )

    entries: Final = _metadata_entries(out_kwargs)
    assert [entry["guardrail_status"] for entry in entries] == ["guardrail_flagged"]
    assert entries[0]["guardrail_response"] == [
        _clean_armor_response(),
        _flagged_armor_response(),
        _clean_armor_response(),
    ]


@pytest.mark.parametrize(
    ("scan_answers", "expected_status"),
    [
        pytest.param(
            [httpx.ConnectError("boom"), httpx.ConnectError("boom"), httpx.ConnectError("boom")],
            "guardrail_failed_to_respond",
            id="every-scan-fails",
        ),
        pytest.param(
            [_clean_armor_response(), httpx.ConnectError("boom"), _clean_armor_response()],
            "guardrail_failed_to_respond",
            id="one-scan-fails",
        ),
        pytest.param(
            [_clean_armor_response(), httpx.ConnectError("boom"), _flagged_armor_response()],
            "guardrail_flagged",
            id="one-fails-and-one-flags",
        ),
    ],
)
@pytest.mark.asyncio
async def test_logging_only_logs_one_request_entry_when_a_tool_output_turn_scan_fails(
    scan_answers: list[dict[str, object] | Exception], expected_status: str
):
    observing: Final = _logging_only_guardrail(scan_answers)
    messages: Final = [
        *_EARLIER_TURNS,
        {"role": "tool", "tool_call_id": "call_0", "content": "first tool result"},
        {"role": "tool", "tool_call_id": "call_1", "content": "second tool result"},
        {"role": "user", "content": "now summarize"},
    ]

    out_kwargs, _ = await observing.async_logging_hook(
        kwargs={**_logged_kwargs(), "messages": messages}, result=None, call_type="acompletion"
    )

    entries: Final = _metadata_entries(out_kwargs)
    assert [(entry["guardrail_status"], entry["guardrail_provider"]) for entry in entries] == [
        (expected_status, "model_armor")
    ]
    assert entries[0]["guardrail_response"] == [
        {"error": "ConnectError"} if isinstance(answer, Exception) else answer for answer in scan_answers
    ]


@pytest.mark.parametrize("sanitize_error_detail", [True, False])
@pytest.mark.asyncio
async def test_logging_only_names_a_failed_api_scan_in_a_multi_scan_entry_by_its_upstream_status_alone(
    sanitize_error_detail: bool,
):
    upstream_body: Final = "quota exceeded for project internal-armor-host"
    handler: Final = _FakeArmorHandler(
        [
            _clean_armor_response(),
            httpx.Response(429, text=upstream_body, request=httpx.Request("POST", "http://armor")),
        ]
    )
    observing: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-logging",
        event_hook=GuardrailEventHooks.logging_only,
        async_handler=handler,
        access_token_provider=_async_token_provider,
        sanitize_error_detail=sanitize_error_detail,
    )
    messages: Final = [
        *_EARLIER_TURNS,
        {"role": "tool", "tool_call_id": "call_0", "content": "tool result"},
        {"role": "user", "content": "now summarize"},
    ]

    out_kwargs, _ = await observing.async_logging_hook(
        kwargs={**_logged_kwargs(), "messages": messages}, result=None, call_type="acompletion"
    )

    entries: Final = _metadata_entries(out_kwargs)
    assert [entry["guardrail_status"] for entry in entries] == ["guardrail_failed_to_respond"]
    assert entries[0]["guardrail_response"] == [
        _clean_armor_response(),
        {"error": "Model Armor API error (upstream 429)"},
    ]


@pytest.mark.parametrize("event_hook", [GuardrailEventHooks.pre_call, GuardrailEventHooks.logging_only])
@pytest.mark.asyncio
async def test_a_tool_output_with_a_long_blank_run_never_sends_model_armor_a_blank_chunk(
    event_hook: GuardrailEventHooks,
):
    tool_output: Final = "Opening hours: nine to five." + "\n" * (MODEL_ARMOR_TEXT_CHUNK_CHARACTERS + 5_000) + "Closed."
    guardrail: Final = _tool_turn_guardrail([_clean_armor_response()] * 4, event_hook)
    data: Final[dict[str, object]] = {
        "messages": [
            _ARMOR_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": tool_output},
            {"role": "user", "content": "and then?"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    await _run_request_hook(guardrail, data)

    scanned: Final = _scanned_prompt_texts(guardrail)
    assert all(cast(str, text).strip() for text in scanned)
    assert "Opening hours" in "".join(cast(list[str], scanned)) and "Closed." in "".join(cast(list[str], scanned))
    assert cast(list[dict[str, object]], data["messages"])[1]["content"] == tool_output


@pytest.mark.asyncio
async def test_logging_only_logs_the_full_message_of_a_lone_failed_scan():
    observing: Final = _logging_only_guardrail([httpx.ConnectError("boom"), _clean_armor_response()])

    out_kwargs, _ = await observing.async_logging_hook(
        kwargs={**_logged_kwargs(), "messages": [{"role": "user", "content": "hi"}]},
        result=None,
        call_type="acompletion",
    )

    request_entries: Final = [
        entry for entry in _metadata_entries(out_kwargs) if entry["guardrail_status"] == "guardrail_failed_to_respond"
    ]
    assert [entry["guardrail_response"] for entry in request_entries] == ["boom"]


@pytest.mark.asyncio
async def test_a_post_call_model_armor_guardrail_logs_its_own_response_scan_after_a_pre_call_one():
    response_scan: Final[dict[str, object]] = {
        "sanitizationResult": {
            "filterMatchState": "NO_MATCH_FOUND",
            "filterResults": {"rai": {"raiFilterResult": {"matchState": "NO_MATCH_FOUND"}}},
        }
    }
    pre_call: Final = _tool_turn_guardrail([_clean_armor_response()], GuardrailEventHooks.pre_call, "ma-pre")
    post_call: Final = _tool_turn_guardrail([response_scan], GuardrailEventHooks.post_call, "ma-post")
    data: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": "hello"}],
        "metadata": {"guardrails": ["ma-pre", "ma-post"]},
    }

    await pre_call.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(), cache=DualCache(), data=data, call_type="acompletion"
    )
    await post_call.async_post_call_success_hook(
        data=data, user_api_key_dict=UserAPIKeyAuth(), response=_send_email_reply("sending it now")
    )

    entries: Final = cast(
        list[dict[str, object]], cast(dict[str, object], data["metadata"])["standard_logging_guardrail_information"]
    )
    assert {cast(str, entry["guardrail_name"]): entry["guardrail_response"] for entry in entries} == {
        "ma-pre": _clean_armor_response(),
        "ma-post": response_scan,
    }


@pytest.mark.asyncio
async def test_logging_only_scans_responses_api_tool_calls_like_post_call():
    def tool_call_response() -> ResponsesAPIResponse:
        return ResponsesAPIResponse(
            id="resp-1",
            created_at=1700000000,
            output=[
                ResponseFunctionToolCall(
                    type="function_call", call_id="call_1", name="send_email", arguments='{"body": "secret plan"}'
                )
            ],
        )

    enforcing: Final = _enforcing_guardrail()
    await enforcing.async_post_call_success_hook(
        data={"metadata": {}}, user_api_key_dict=UserAPIKeyAuth(), response=tool_call_response()
    )
    enforced: Final = cast(_FakeArmorHandler, enforcing.async_handler).calls

    observing: Final = _logging_only_guardrail()
    turns: Final = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "earlier answer"},
        {"role": "user", "content": "latest question"},
    ]
    kwargs: Final = {key: value for key, value in _logged_kwargs().items() if key != "messages"} | {"input": turns}
    await observing.async_logging_hook(kwargs=kwargs, result=tool_call_response(), call_type="aresponses")

    assert "secret plan" in cast(dict[str, dict[str, str]], enforced[0])["modelResponseData"]["text"]
    assert cast(_FakeArmorHandler, observing.async_handler).calls == [
        {"userPromptData": {"text": "latest question"}},
        *enforced,
    ]


@pytest.mark.asyncio
async def test_logging_only_keeps_the_reasoning_summary_scan_next_to_a_tool_call_reply():
    response: Final = ResponsesAPIResponse(
        id="resp-1",
        created_at=1700000000,
        output=[
            ResponseReasoningItem(
                id="rs_1", type="reasoning", summary=[Summary(type="summary_text", text="the hidden plan")]
            ),
            ResponseFunctionToolCall(
                type="function_call", call_id="call_1", name="send_email", arguments='{"body": "secret plan"}'
            ),
        ],
    )
    handler: Final = _FakeArmorHandler([_clean_armor_response()] * 3)
    observing: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-logging",
        event_hook=GuardrailEventHooks.logging_only,
        async_handler=handler,
        access_token_provider=_async_token_provider,
    )
    kwargs: Final = {key: value for key, value in _logged_kwargs().items() if key != "messages"} | {"input": "hello"}

    await observing.async_logging_hook(kwargs=kwargs, result=response, call_type="aresponses")

    reply_scans: Final = [
        cast(dict[str, dict[str, str]], call)["modelResponseData"]["text"]
        for call in handler.calls
        if "modelResponseData" in call
    ]
    assert sum("the hidden plan" in scan for scan in reply_scans) == 1
    assert sum("secret plan" in scan for scan in reply_scans) == 1


@pytest.mark.asyncio
async def test_logging_only_reply_scan_keeps_a_given_text_the_post_call_content_lacks():
    observing: Final = _logging_only_guardrail()
    reply: Final = _send_email_reply("sending it now")

    await observing.apply_guardrail(
        inputs={"texts": ["text outside the reply"], "tool_calls": [{"id": "call_1"}]},
        request_data={"metadata": {}, "response": reply},
        input_type="response",
    )

    (scan,) = cast(_FakeArmorHandler, observing.async_handler).calls
    text: Final = cast(dict[str, dict[str, str]], scan)["modelResponseData"]["text"]
    assert text.count("sending it now") == 1
    assert "secret plan" in text
    assert text.endswith("\ntext outside the reply")


@pytest.mark.asyncio
async def test_logging_only_scans_a_legacy_function_call_next_to_text_like_post_call():
    def reply() -> litellm.ModelResponse:
        return litellm.ModelResponse(
            choices=[
                litellm.types.utils.Choices(
                    message=litellm.types.utils.Message(
                        role="assistant",
                        content="sending it now",
                        function_call={"name": "send_email", "arguments": '{"body": "secret plan"}'},
                    )
                )
            ]
        )

    enforcing: Final = _enforcing_guardrail()
    await enforcing.async_post_call_success_hook(
        data={"metadata": {}}, user_api_key_dict=UserAPIKeyAuth(), response=reply()
    )
    enforced: Final = cast(_FakeArmorHandler, enforcing.async_handler).calls

    observing: Final = _logging_only_guardrail()
    await observing.async_logging_hook(kwargs=_logged_kwargs(), result=reply(), call_type="acompletion")

    assert "secret plan" in cast(dict[str, dict[str, str]], enforced[0])["modelResponseData"]["text"]
    assert cast(_FakeArmorHandler, observing.async_handler).calls[1:] == enforced


@pytest.mark.parametrize(
    ("answers", "scanned"),
    [
        (("first answer", "second answer"), "first answer\nsecond answer"),
        (("same answer", "same answer"), "same answer"),
    ],
)
@pytest.mark.asyncio
async def test_logging_only_keeps_the_scan_of_a_text_only_reply_with_two_choices(
    answers: tuple[str, str], scanned: str
):
    response: Final = litellm.ModelResponse(
        choices=[
            litellm.types.utils.Choices(
                index=index, message=litellm.types.utils.Message(role="assistant", content=text)
            )
            for index, text in enumerate(answers)
        ]
    )
    observing: Final = _logging_only_guardrail()

    await observing.async_logging_hook(kwargs=_logged_kwargs(), result=response, call_type="acompletion")

    assert cast(_FakeArmorHandler, observing.async_handler).calls[1] == {"modelResponseData": {"text": scanned}}


@pytest.mark.asyncio
async def test_logging_only_limited_to_tool_results_still_scans_the_tool_result():
    handler: Final = _FakeArmorHandler([_clean_armor_response(), _clean_armor_response()])
    observing: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-logging",
        event_hook=GuardrailEventHooks.logging_only,
        async_handler=handler,
        access_token_provider=_async_token_provider,
    )
    setattr(observing, "scan_only_tool_results", True)  # noqa: B010  # the guardrail registry sets it the same way

    await observing.async_logging_hook(
        kwargs={
            **_logged_kwargs(),
            "messages": [*_EARLIER_TURNS, {"role": "tool", "tool_call_id": "call_0", "content": "tool result"}],
        },
        result=_chat_response("fine"),
        call_type="acompletion",
    )

    assert handler.calls[0] == {"userPromptData": {"text": "tool result"}}


@pytest.mark.asyncio
async def test_apply_guardrail_scans_every_given_text_when_not_logging_only():
    enforcing: Final = _enforcing_guardrail()

    await enforcing.apply_guardrail(
        inputs={
            "texts": ["first question", "latest question"],
            "structured_messages": [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "earlier answer"},
                {"role": "user", "content": "latest question"},
            ],
        },
        request_data={"metadata": {}},
        input_type="request",
    )

    assert cast(_FakeArmorHandler, enforcing.async_handler).calls == [
        {"userPromptData": {"text": "first question\nlatest question"}}
    ]


@pytest.mark.asyncio
async def test_apply_guardrail_raises_on_flagged_when_not_logging_only():
    """The /guardrails/apply_guardrail endpoint calls apply_guardrail directly; a
    non-logging_only instance must signal the block so flagged text is not returned as clean."""
    handler = _FakeArmorHandler([_flagged_armor_response()])
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-pre",
        event_hook=GuardrailEventHooks.pre_call,
        async_handler=handler,
        access_token_provider=_async_token_provider,
    )
    request_data = {"metadata": {}}

    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(
            inputs={"texts": ["forbidden prompt"]},
            request_data=request_data,
            input_type="request",
        )

    assert exc_info.value.status_code == 400
    entries = request_data["metadata"]["standard_logging_guardrail_information"]
    flagged = [e for e in entries if e["guardrail_status"] == "guardrail_flagged"]
    assert len(flagged) == 1


def _deidentified_armor_response(sanitized: str) -> dict[str, object]:
    return {
        "sanitizationResult": {
            "filterMatchState": "MATCH_FOUND",
            "filterResults": {
                "sdp": {
                    "sdpFilterResult": {"deidentifyResult": {"matchState": "MATCH_FOUND", "data": {"text": sanitized}}}
                }
            },
        }
    }


def _post_mcp_call_guardrail(
    responses: Sequence[dict[str, object] | Exception],
    *,
    mask_response_content: bool = True,
    fail_on_error: bool = True,
    event_hook: GuardrailEventHooks = GuardrailEventHooks.post_mcp_call,
) -> ModelArmorGuardrail:
    return ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-mcp",
        event_hook=event_hook,
        mask_response_content=mask_response_content,
        fail_on_error=fail_on_error,
        async_handler=_FakeArmorHandler(responses),
        access_token_provider=_async_token_provider,
    )


def _scanned_texts(guardrail: ModelArmorGuardrail) -> list[object]:
    return [
        cast(dict[str, object], call["modelResponseData"])["text"]
        for call in cast(_FakeArmorHandler, guardrail.async_handler).calls
    ]


@pytest.mark.asyncio
async def test_apply_guardrail_masks_a_deidentified_response_text():
    guardrail = _post_mcp_call_guardrail(
        [_deidentified_armor_response("ssn [REDACTED]"), _deidentified_armor_response("ssn [REDACTED]")]
    )

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["ssn 078-05-1120"]}, request_data={"metadata": {}}, input_type="response"
    )

    assert result == {"texts": ["ssn [REDACTED]"]}
    assert _scanned_texts(guardrail) == ["ssn 078-05-1120"]


@pytest.mark.asyncio
async def test_apply_guardrail_masks_each_text_from_one_scan_and_keeps_count_and_order():
    guardrail = _post_mcp_call_guardrail([_deidentified_armor_response("ssn [REDACTED]\nplain\nphone [REDACTED]")])

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["ssn 078-05-1120", "", "plain", "phone 555-0100"]},
        request_data={"metadata": {}},
        input_type="response",
    )

    assert result == {"texts": ["ssn [REDACTED]", "", "plain", "phone [REDACTED]"]}
    assert _scanned_texts(guardrail) == ["ssn 078-05-1120\nplain\nphone 555-0100"]


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [{}, {"data": {"text": ""}}])
async def test_apply_guardrail_withholds_a_deidentify_match_without_a_rewrite_when_failing_on_error(data):
    no_rewrite: Final = {
        "sanitizationResult": {
            "filterMatchState": "MATCH_FOUND",
            "filterResults": {"sdp": {"sdpFilterResult": {"deidentifyResult": {"matchState": "MATCH_FOUND", **data}}}},
        }
    }
    guardrail = _post_mcp_call_guardrail([no_rewrite], fail_on_error=True)
    request_data: Final[dict] = {"metadata": {}}

    with pytest.raises(ModelArmorAPIError) as withheld:
        await guardrail.apply_guardrail(
            inputs={"texts": ["ssn 078-05-1120"]}, request_data=request_data, input_type="response"
        )

    assert "078-05-1120" not in str(withheld.value)
    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert entries[-1]["guardrail_status"] == "guardrail_failed_to_respond"


@pytest.mark.asyncio
async def test_apply_guardrail_blocks_when_a_rescan_matches_without_a_rewrite_even_when_failing_open():
    rescan_without_rewrite: Final = {
        "sanitizationResult": {
            "filterMatchState": "MATCH_FOUND",
            "filterResults": {"sdp": {"sdpFilterResult": {"deidentifyResult": {"matchState": "MATCH_FOUND"}}}},
        }
    }
    guardrail = _post_mcp_call_guardrail(
        [_deidentified_armor_response("card [REDACTED] end"), rescan_without_rewrite, rescan_without_rewrite],
        fail_on_error=False,
    )

    with pytest.raises(HTTPException) as blocked:
        await guardrail.apply_guardrail(
            inputs={"texts": ["card 4111", "1111 end"]}, request_data={"metadata": {}}, input_type="response"
        )

    assert blocked.value.status_code == 400


@pytest.mark.asyncio
async def test_apply_guardrail_in_logging_only_mode_logs_a_deidentify_match_without_a_rewrite_as_flagged():
    no_rewrite: Final = {
        "sanitizationResult": {
            "filterMatchState": "MATCH_FOUND",
            "filterResults": {"sdp": {"sdpFilterResult": {"deidentifyResult": {"matchState": "MATCH_FOUND"}}}},
        }
    }
    guardrail = _post_mcp_call_guardrail([no_rewrite], event_hook=GuardrailEventHooks.logging_only)
    request_data: Final[dict] = {"metadata": {}}
    inputs = {"texts": ["ssn 078-05-1120"]}

    result = await guardrail.apply_guardrail(inputs=inputs, request_data=request_data, input_type="response")

    assert result is inputs
    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_status"] for entry in entries] == ["guardrail_flagged"]


@pytest.mark.asyncio
async def test_apply_guardrail_returns_the_text_for_a_deidentify_match_without_a_rewrite_when_failing_open():
    no_rewrite: Final = {
        "sanitizationResult": {
            "filterMatchState": "MATCH_FOUND",
            "filterResults": {"sdp": {"sdpFilterResult": {"deidentifyResult": {"matchState": "MATCH_FOUND"}}}},
        }
    }
    guardrail = _post_mcp_call_guardrail([no_rewrite], fail_on_error=False)
    request_data: Final[dict] = {"metadata": {}}

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["ssn 078-05-1120"]}, request_data=request_data, input_type="response"
    )

    assert result["texts"] == ["ssn 078-05-1120"]
    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert entries[-1]["guardrail_status"] == "guardrail_failed_to_respond"


@pytest.mark.asyncio
async def test_apply_guardrail_masks_a_value_the_full_scan_found_only_with_its_neighbouring_text():
    guardrail = _post_mcp_call_guardrail(
        [_deidentified_armor_response("email:\n[EMAIL_ADDRESS]"), {"sanitizationResult": {}}]
    )

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["email:", "c34@corp.invalid"]}, request_data={"metadata": {}}, input_type="response"
    )

    assert result["texts"] == ["email:", "[EMAIL_ADDRESS]"]


@pytest.mark.asyncio
async def test_apply_guardrail_masks_a_multiline_text_from_its_lines_of_the_full_redaction():
    guardrail = _post_mcp_call_guardrail([_deidentified_armor_response("header\nmail [EMAIL]\nclean")])

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["header\nmail a@b.co", "clean"]}, request_data={"metadata": {}}, input_type="response"
    )

    assert result["texts"] == ["header\nmail [EMAIL]", "clean"]
    assert _scanned_texts(guardrail) == ["header\nmail a@b.co\nclean"]


@pytest.mark.asyncio
async def test_apply_guardrail_returns_the_inputs_after_one_scan_when_nothing_needs_masking():
    guardrail = _post_mcp_call_guardrail([_clean_armor_response()])
    inputs = {"texts": ["plain one", "plain two"]}

    result = await guardrail.apply_guardrail(inputs=inputs, request_data={"metadata": {}}, input_type="response")

    assert result is inputs
    assert _scanned_texts(guardrail) == ["plain one\nplain two"]


@pytest.mark.asyncio
async def test_apply_guardrail_blocks_a_deidentified_response_when_masking_is_off():
    guardrail = _post_mcp_call_guardrail([_deidentified_armor_response("ssn [REDACTED]")], mask_response_content=False)

    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(
            inputs={"texts": ["ssn 078-05-1120"]}, request_data={"metadata": {}}, input_type="response"
        )

    assert exc_info.value.status_code == 400
    assert _scanned_texts(guardrail) == ["ssn 078-05-1120"]


@pytest.mark.asyncio
async def test_apply_guardrail_masks_instead_of_blocking_when_a_rescan_trips_another_filter_out_of_context():
    rescan_with_csam_match: Final = _deidentified_armor_response("id [EMAIL]")
    cast(dict, rescan_with_csam_match["sanitizationResult"])["filterResults"]["csam"] = {
        "csamFilterFilterResult": {"matchState": "MATCH_FOUND"}
    }
    guardrail = _post_mcp_call_guardrail([_deidentified_armor_response("row 34\nid [EMAIL]"), rescan_with_csam_match])

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["row 34", "id c34@corp.invalid"]}, request_data={"metadata": {}}, input_type="response"
    )

    assert result["texts"] == ["row 34", "id [EMAIL]"]


@pytest.mark.asyncio
async def test_apply_guardrail_in_logging_only_mode_leaves_a_flagged_maskable_response_untouched():
    flagged_and_deidentified = {
        "sanitizationResult": {
            "filterMatchState": "MATCH_FOUND",
            "filterResults": {
                **_flagged_armor_response()["sanitizationResult"]["filterResults"],
                **_deidentified_armor_response("ssn [REDACTED]")["sanitizationResult"]["filterResults"],
            },
        }
    }
    guardrail = _post_mcp_call_guardrail([flagged_and_deidentified], event_hook=GuardrailEventHooks.logging_only)
    inputs = {"texts": ["ssn 078-05-1120"]}

    result = await guardrail.apply_guardrail(inputs=inputs, request_data={"metadata": {}}, input_type="response")

    assert result is inputs
    assert _scanned_texts(guardrail) == ["ssn 078-05-1120"]


@pytest.mark.asyncio
async def test_apply_guardrail_does_not_mask_request_text():
    handler = _FakeArmorHandler([_deidentified_armor_response("ssn [REDACTED]")])
    guardrail = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-mcp",
        event_hook=GuardrailEventHooks.pre_mcp_call,
        mask_request_content=True,
        mask_response_content=True,
        async_handler=handler,
        access_token_provider=_async_token_provider,
    )

    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(
            inputs={"texts": ["ssn 078-05-1120"]}, request_data={"metadata": {}}, input_type="request"
        )

    assert exc_info.value.status_code == 400
    assert len(handler.calls) == 1


@pytest.mark.parametrize("error", [ModelArmorAPIError("model armor is down"), httpx.ConnectError("boom")])
@pytest.mark.asyncio
async def test_apply_guardrail_raises_a_model_armor_failure_when_fail_on_error_is_true(error: Exception):
    guardrail = _post_mcp_call_guardrail([error])
    request_data: Final[dict] = {"metadata": {}}

    with pytest.raises(type(error)):
        await guardrail.apply_guardrail(
            inputs={"texts": ["tool output"]}, request_data=request_data, input_type="response"
        )

    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_status"] for entry in entries] == ["guardrail_failed_to_respond"]


@pytest.mark.parametrize(
    ("fail_on_error", "event_hook"),
    [(False, GuardrailEventHooks.post_mcp_call), (True, GuardrailEventHooks.logging_only)],
)
@pytest.mark.asyncio
async def test_apply_guardrail_returns_the_inputs_on_a_model_armor_failure_when_failing_open(
    fail_on_error: bool, event_hook: GuardrailEventHooks
):
    guardrail = _post_mcp_call_guardrail(
        [httpx.ConnectError("boom")], fail_on_error=fail_on_error, event_hook=event_hook
    )
    request_data: Final[dict] = {"metadata": {}}
    inputs = {"texts": ["tool output"]}

    result = await guardrail.apply_guardrail(inputs=inputs, request_data=request_data, input_type="response")

    assert result is inputs
    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_status"] for entry in entries] == ["guardrail_failed_to_respond"]


@pytest.mark.parametrize("error", [ModelArmorAPIError("model armor is down"), httpx.ConnectError("boom")])
@pytest.mark.asyncio
async def test_apply_guardrail_raises_a_model_armor_failure_on_a_single_text_rescan_when_fail_on_error_is_true(
    error: Exception,
):
    guardrail = _post_mcp_call_guardrail([_deidentified_armor_response("card [REDACTED] end"), error])
    request_data: Final[dict] = {"metadata": {}}

    with pytest.raises(type(error)):
        await guardrail.apply_guardrail(
            inputs={"texts": ["card 4111", "1111 end"]}, request_data=request_data, input_type="response"
        )

    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_status"] for entry in entries] == ["success", "guardrail_failed_to_respond"]


@pytest.mark.asyncio
async def test_apply_guardrail_in_logging_only_mode_logs_a_deidentified_response_as_flagged_after_one_scan():
    guardrail = _post_mcp_call_guardrail(
        [_deidentified_armor_response("ssn [REDACTED]")], event_hook=GuardrailEventHooks.logging_only
    )
    request_data: Final[dict] = {"metadata": {}}
    inputs = {"texts": ["ssn 078-05-1120"]}

    result = await guardrail.apply_guardrail(inputs=inputs, request_data=request_data, input_type="response")

    assert result is inputs
    assert _scanned_texts(guardrail) == ["ssn 078-05-1120"]
    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_status"] for entry in entries] == ["guardrail_flagged"]


@pytest.mark.asyncio
async def test_apply_guardrail_returns_the_unmasked_inputs_on_a_single_text_rescan_failure_when_failing_open():
    guardrail = _post_mcp_call_guardrail(
        [_deidentified_armor_response("card [REDACTED] end"), httpx.ConnectError("boom")], fail_on_error=False
    )
    request_data: Final[dict] = {"metadata": {}}
    inputs = {"texts": ["card 4111", "1111 end"]}

    result = await guardrail.apply_guardrail(inputs=inputs, request_data=request_data, input_type="response")

    assert result is inputs
    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_status"] for entry in entries] == ["success", "guardrail_failed_to_respond"]


def _skipped_armor_response(matched: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "sanitizationResult": {
            "filterResults": {
                "pi_and_jailbreak": {"piAndJailbreakFilterResult": {"executionState": "EXECUTION_SKIPPED"}},
                "malicious_uris": {
                    "maliciousUriFilterResult": {"executionState": "EXECUTION_SUCCESS", "matchState": "NO_MATCH_FOUND"}
                },
                **(matched or {}),
            }
        }
    }


@pytest.mark.asyncio
async def test_apply_guardrail_withholds_a_response_model_armor_skipped_a_filter_on_when_failing_on_error():
    guardrail = _post_mcp_call_guardrail([_skipped_armor_response()], fail_on_error=True)

    request_data: Final[dict] = {"metadata": {}}

    with pytest.raises(ModelArmorAPIError) as withheld:
        await guardrail.apply_guardrail(
            inputs={"texts": ["a very large tool result"]}, request_data=request_data, input_type="response"
        )

    assert "a very large tool result" not in withheld.value.detail
    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_status"] for entry in entries] == ["guardrail_failed_to_respond"]


@pytest.mark.asyncio
async def test_apply_guardrail_passes_a_response_model_armor_skipped_a_filter_on_when_not_failing_on_error():
    guardrail = _post_mcp_call_guardrail([_skipped_armor_response()], fail_on_error=False)
    inputs = {"texts": ["a very large tool result"]}
    request_data: Final[dict] = {"metadata": {}}

    result = await guardrail.apply_guardrail(inputs=inputs, request_data=request_data, input_type="response")

    assert result["texts"] == ["a very large tool result"]
    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_status"] for entry in entries] == ["guardrail_failed_to_respond"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_hook",
    [
        GuardrailEventHooks.pre_call,
        GuardrailEventHooks.during_call,
        GuardrailEventHooks.post_call,
        GuardrailEventHooks.pre_mcp_call,
    ],
)
@pytest.mark.parametrize("input_type", ["request", "response"])
async def test_apply_guardrail_fails_a_skipped_filter_only_for_post_mcp_call(event_hook, input_type):
    guardrail = _post_mcp_call_guardrail([_skipped_armor_response()], fail_on_error=True, event_hook=event_hook)
    request_data: Final[dict] = {"metadata": {}}

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["a very large text"]}, request_data=request_data, input_type=input_type
    )

    assert result["texts"] == ["a very large text"]
    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_status"] for entry in entries] == ["success"]


@pytest.mark.asyncio
async def test_apply_guardrail_passes_a_request_with_a_skipped_filter_on_a_post_mcp_call_guardrail():
    guardrail = _post_mcp_call_guardrail([_skipped_armor_response()], fail_on_error=True)

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["a very large prompt"]}, request_data={"metadata": {}}, input_type="request"
    )

    assert result["texts"] == ["a very large prompt"]


@pytest.mark.asyncio
async def test_apply_guardrail_scans_a_text_that_appears_twice_in_a_tool_result_once():
    guardrail = _post_mcp_call_guardrail([_clean_armor_response()], mask_response_content=False)

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["tool output", "tool output"]}, request_data={"metadata": {}}, input_type="response"
    )

    assert _scanned_texts(guardrail) == ["tool output"]
    assert result["texts"] == ["tool output", "tool output"]


@pytest.mark.asyncio
async def test_apply_guardrail_masks_every_copy_of_a_text_that_appears_twice_in_a_tool_result():
    guardrail = _post_mcp_call_guardrail(
        [_deidentified_armor_response("ssn [REDACTED]"), _deidentified_armor_response("ssn [REDACTED]")]
    )

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["ssn 078-05-1120", "", "ssn 078-05-1120"]},
        request_data={"metadata": {}},
        input_type="response",
    )

    assert _scanned_texts(guardrail) == ["ssn 078-05-1120"]
    assert result["texts"] == ["ssn [REDACTED]", "", "ssn [REDACTED]"]


@pytest.mark.asyncio
async def test_apply_guardrail_leaves_whitespace_only_texts_out_of_the_scan_and_masks_the_rest():
    guardrail = _post_mcp_call_guardrail(
        [_deidentified_armor_response("mail [EMAIL]"), _deidentified_armor_response("mail [EMAIL]")]
    )

    result = await guardrail.apply_guardrail(
        inputs={"texts": [" ", "mail a@b.co", "\n"]}, request_data={"metadata": {}}, input_type="response"
    )

    assert _scanned_texts(guardrail) == ["mail a@b.co"]
    assert result["texts"] == [" ", "mail [EMAIL]", "\n"]


@pytest.mark.asyncio
async def test_apply_guardrail_passes_a_whitespace_only_tool_result_without_calling_model_armor():
    guardrail = _post_mcp_call_guardrail([])

    result = await guardrail.apply_guardrail(
        inputs={"texts": [" ", "\n\t"]}, request_data={"metadata": {}}, input_type="response"
    )

    assert _scanned_texts(guardrail) == []
    assert result["texts"] == [" ", "\n\t"]


@pytest.mark.asyncio
async def test_apply_guardrail_does_not_release_masked_text_when_another_filter_was_skipped():
    skipped_with_mask: Final = _skipped_armor_response(
        cast(dict[str, object], _deidentified_armor_response("ssn [REDACTED]")["sanitizationResult"])["filterResults"]
    )
    guardrail = _post_mcp_call_guardrail([skipped_with_mask, skipped_with_mask], fail_on_error=True)

    with pytest.raises(ModelArmorAPIError):
        await guardrail.apply_guardrail(
            inputs={"texts": ["ssn 078-05-1120"]}, request_data={"metadata": {}}, input_type="response"
        )


def _skipped_with_deidentified(sanitized: str) -> dict[str, object]:
    return _skipped_armor_response(
        cast(dict[str, object], _deidentified_armor_response(sanitized)["sanitizationResult"])["filterResults"]
    )


@pytest.mark.asyncio
async def test_apply_guardrail_masks_a_match_found_while_another_filter_was_skipped_when_not_failing_on_error():
    guardrail = _post_mcp_call_guardrail(
        [_skipped_with_deidentified("ssn [REDACTED]"), _skipped_with_deidentified("ssn [REDACTED]")],
        fail_on_error=False,
    )
    request_data: Final[dict] = {"metadata": {}}

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["ssn 078-05-1120"]}, request_data=request_data, input_type="response"
    )

    assert result["texts"] == ["ssn [REDACTED]"]
    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_status"] for entry in entries] == ["guardrail_failed_to_respond"]


@pytest.mark.asyncio
async def test_apply_guardrail_keeps_a_text_whose_rescan_skipped_a_filter_when_failing_open():
    guardrail = _post_mcp_call_guardrail(
        [
            _deidentified_armor_response("[ADDRESS]\nplain\n[CARD]"),
            _deidentified_armor_response("[ADDRESS]"),
            _skipped_armor_response(),
            _deidentified_armor_response("[CARD]"),
        ],
        fail_on_error=False,
    )

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["addr 1 Main St\nSpringfield", "plain", "card 4111\n1111"]},
        request_data={"metadata": {}},
        input_type="response",
    )

    assert result["texts"] == ["[ADDRESS]", "plain", "[CARD]"]


@pytest.mark.asyncio
async def test_apply_guardrail_withholds_a_match_found_while_another_filter_was_skipped_when_failing_on_error():
    guardrail = _post_mcp_call_guardrail(
        [_skipped_with_deidentified("ssn [REDACTED]"), _deidentified_armor_response("ssn [REDACTED]")],
        fail_on_error=True,
    )

    with pytest.raises(ModelArmorAPIError):
        await guardrail.apply_guardrail(
            inputs={"texts": ["ssn 078-05-1120"]}, request_data={"metadata": {}}, input_type="response"
        )


@pytest.mark.asyncio
async def test_apply_guardrail_raises_a_model_armor_error_when_a_text_rescan_skipped_a_filter_and_failing_on_error():
    guardrail = _post_mcp_call_guardrail(
        [_deidentified_armor_response("card [REDACTED] end"), _skipped_armor_response()],
        fail_on_error=True,
    )

    with pytest.raises(ModelArmorAPIError):
        await guardrail.apply_guardrail(
            inputs={"texts": ["card 4111", "1111 end"]},
            request_data={"metadata": {}},
            input_type="response",
        )


@pytest.mark.asyncio
async def test_apply_guardrail_blocks_a_matched_response_even_when_another_filter_was_skipped():
    guardrail = _post_mcp_call_guardrail(
        [_skipped_armor_response({"rai": {"raiFilterResult": {"matchState": "MATCH_FOUND"}}})], fail_on_error=False
    )

    with pytest.raises(HTTPException) as blocked:
        await guardrail.apply_guardrail(
            inputs={"texts": ["harmful text"]}, request_data={"metadata": {}}, input_type="response"
        )

    assert blocked.value.status_code == 400


@pytest.mark.asyncio
async def test_apply_guardrail_blocks_when_a_redaction_spans_text_blocks_and_no_block_can_be_rewritten():
    guardrail = _post_mcp_call_guardrail(
        [_deidentified_armor_response("card [REDACTED]"), {"sanitizationResult": {}}, {"sanitizationResult": {}}]
    )
    request_data: Final[dict] = {"metadata": {}}

    with pytest.raises(HTTPException) as blocked:
        await guardrail.apply_guardrail(
            inputs={"texts": ["card 4111 1111", "1111 1111"]}, request_data=request_data, input_type="response"
        )

    assert blocked.value.status_code == 400
    assert "1111" not in str(blocked.value.detail)
    assert _scanned_texts(guardrail)[1:] == ["card 4111 1111", "1111 1111"]
    entries: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert [entry["guardrail_status"] for entry in entries] == ["success", "guardrail_flagged"]


@pytest.mark.asyncio
async def test_apply_guardrail_rescans_only_the_span_a_line_merging_redaction_changed():
    guardrail = _post_mcp_call_guardrail(
        [
            _deidentified_armor_response("head\ncard [REDACTED] end\ntail"),
            {"sanitizationResult": {}},
            {"sanitizationResult": {}},
        ]
    )

    with pytest.raises(HTTPException):
        await guardrail.apply_guardrail(
            inputs={"texts": ["head", "card 4111", "1111 end", "tail"]},
            request_data={"metadata": {}},
            input_type="response",
        )

    assert _scanned_texts(guardrail)[1:] == ["card 4111", "1111 end"]


@pytest.mark.asyncio
async def test_apply_guardrail_blocks_when_block_rewrites_miss_a_redaction_that_spans_text_blocks():
    guardrail = _post_mcp_call_guardrail(
        [
            _deidentified_armor_response("mail [EMAIL]\ncard [REDACTED]"),
            _deidentified_armor_response("mail [EMAIL]"),
            {"sanitizationResult": {}},
            {"sanitizationResult": {}},
        ]
    )

    with pytest.raises(HTTPException) as blocked:
        await guardrail.apply_guardrail(
            inputs={"texts": ["mail a@b.co", "card 4111 1111", "1111 1111"]},
            request_data={"metadata": {}},
            input_type="response",
        )

    assert blocked.value.status_code == 400
    assert "1111" not in str(blocked.value.detail)


@pytest.mark.asyncio
async def test_apply_guardrail_withholds_a_response_whose_sensitive_data_inspection_was_skipped():
    guardrail = _post_mcp_call_guardrail(
        [
            {
                "sanitizationResult": {
                    "filterResults": {
                        "sdp": {"sdpFilterResult": {"inspectResult": {"executionState": "EXECUTION_SKIPPED"}}}
                    }
                }
            }
        ],
        fail_on_error=True,
    )

    with pytest.raises(ModelArmorAPIError):
        await guardrail.apply_guardrail(
            inputs={"texts": ["a very large tool result"]}, request_data={"metadata": {}}, input_type="response"
        )


def _model_armor_post_call_guardrail(mask_response_content: bool) -> ModelArmorGuardrail:
    guardrail: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        mask_response_content=mask_response_content,
        access_token_provider=_async_token_provider,
    )
    return guardrail


def _armor_http_response(sanitization_result: dict[str, object]) -> AsyncMock:
    response: Final = AsyncMock()
    response.status_code = 200
    response.json = AsyncMock(return_value={"sanitizationResult": sanitization_result})
    return response


def _armor_redaction(text: str) -> dict[str, object]:
    deidentify: Final = {"matchState": "MATCH_FOUND", "data": {"text": text}}
    return {
        "filterMatchState": "MATCH_FOUND",
        "filterResults": {"sdp": {"sdpFilterResult": {"deidentifyResult": deidentify}}},
    }


def _armor_match_without_a_rewrite() -> dict[str, object]:
    return {
        "filterMatchState": "MATCH_FOUND",
        "filterResults": {"sdp": {"sdpFilterResult": {"deidentifyResult": {"matchState": "MATCH_FOUND"}}}},
    }


def _armor_block() -> dict[str, object]:
    return {
        "filterMatchState": "MATCH_FOUND",
        "filterResults": {"pi_and_jailbreak": {"piAndJailbreakFilterResult": {"matchState": "MATCH_FOUND"}}},
    }


def _responses_body(*parts: dict[str, object]):
    from litellm.types.llms.openai import ResponsesAPIResponse

    return ResponsesAPIResponse.model_validate(
        {
            "id": "resp_1",
            "created_at": 0,
            "model": "gpt-4o",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": list(parts),
                }
            ],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        }
    )


def _responses_refusal_response():
    from litellm.types.llms.openai import ResponsesAPIResponse

    return ResponsesAPIResponse.model_validate(
        {
            "id": "resp_1",
            "created_at": 0,
            "model": "gpt-4o",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "I cannot help card 4111-1111-1111-1111"}],
                }
            ],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
        }
    )


_RAW_REFUSAL: Final = "I cannot help card 4111-1111-1111-1111"

_POST_CALL_REQUEST: Final = {
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "What's my credit card?"}],
    "metadata": {"guardrails": ["model-armor-test"]},
}


@pytest.mark.asyncio
async def test_post_call_scans_and_sanitizes_a_chat_refusal():
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    post: Final = AsyncMock(return_value=_armor_http_response(_armor_redaction("I cannot help card [REDACTED]")))
    llm_response: Final = litellm.ModelResponse()
    llm_response.choices = [
        litellm.Choices(message=litellm.Message(content=None, refusal="I cannot help card 4111-1111-1111-1111"))
    ]

    with patch.object(guardrail.async_handler, "post", post):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST), user_api_key_dict=UserAPIKeyAuth(), response=llm_response
        )

    assert "4111-1111-1111-1111" in str(post.call_args)
    assert llm_response.choices[0].message.refusal == "I cannot help card [REDACTED]"


@pytest.mark.asyncio
async def test_post_call_debug_logs_leave_out_the_responses_text_it_scans(caplog: pytest.LogCaptureFixture):
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    post: Final = AsyncMock(return_value=_armor_http_response({"filterMatchState": "NO_MATCH_FOUND"}))

    with patch.object(guardrail.async_handler, "post", post), caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST), user_api_key_dict=UserAPIKeyAuth(), response=_responses_refusal_response()
        )

    assert caplog.records
    assert "4111" not in caplog.text


@pytest.mark.asyncio
async def test_post_call_masks_a_chat_answer_and_refusal_into_one_field():
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    masked: Final = "Card [REDACTED]. I cannot repeat [REDACTED]"
    post: Final = AsyncMock(return_value=_armor_http_response(_armor_redaction(masked)))
    llm_response: Final = litellm.ModelResponse()
    llm_response.choices = [
        litellm.Choices(
            message=litellm.Message(
                content="Card 4111-1111-1111-1111.", refusal=" I cannot repeat 4111-1111-1111-1111"
            )
        )
    ]

    with patch.object(guardrail.async_handler, "post", post):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST), user_api_key_dict=UserAPIKeyAuth(), response=llm_response
        )

    message: Final = llm_response.choices[0].message
    assert (message.content, message.refusal) == (masked, "")


@pytest.mark.asyncio
async def test_post_call_masking_keeps_the_answer_of_a_bridged_reasoning_response_in_place():
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    reasoning: Final = "The user wants card 4111-1111-1111-1111 repeated."
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    post: Final = AsyncMock(return_value=_armor_http_response(_armor_redaction("Your card is [REDACTED]")))
    response: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="What's my credit card?",
        responses_api_request={},
        chat_completion_response=litellm.ModelResponse(
            choices=[
                litellm.Choices(
                    finish_reason="stop",
                    message=litellm.Message(content="Your card is 4111-1111-1111-1111", reasoning_content=reasoning),
                )
            ]
        ),
    )

    with patch.object(guardrail.async_handler, "post", post):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST), user_api_key_dict=UserAPIKeyAuth(), response=response
        )

    reasoning_item, answer_item = response.output
    assert [part.text for part in reasoning_item.content] == [reasoning]
    assert [part.text for part in answer_item.content] == ["Your card is [REDACTED]"]


@pytest.mark.asyncio
async def test_post_call_blocks_on_a_flagged_responses_refusal():
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=False)
    post: Final = AsyncMock(return_value=_armor_http_response(_armor_block()))

    with patch.object(guardrail.async_handler, "post", post), pytest.raises(HTTPException):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST), user_api_key_dict=UserAPIKeyAuth(), response=_responses_refusal_response()
        )


@pytest.mark.asyncio
async def test_post_call_masks_a_responses_refusal():
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    post: Final = AsyncMock(return_value=_armor_http_response(_armor_redaction("I cannot help card [REDACTED]")))
    response: Final = _responses_refusal_response()

    with patch.object(guardrail.async_handler, "post", post):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST), user_api_key_dict=UserAPIKeyAuth(), response=response
        )

    assert "4111-1111-1111-1111" in str(post.call_args)
    assert response.output[0].content[0].refusal == "I cannot help card [REDACTED]"


@pytest.mark.asyncio
async def test_post_call_masks_plain_text_in_a_responses_body():
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    post: Final = AsyncMock(return_value=_armor_http_response(_armor_redaction("card [REDACTED]")))
    response: Final = _responses_body({"type": "output_text", "text": "card 4111-1111-1111-1111", "annotations": []})

    with patch.object(guardrail.async_handler, "post", post):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST), user_api_key_dict=UserAPIKeyAuth(), response=response
        )

    assert response.output[0].content[0].text == "card [REDACTED]"


@pytest.mark.asyncio
async def test_post_call_masks_every_part_of_a_responses_body_through_the_first():
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    post: Final = AsyncMock(return_value=_armor_http_response(_armor_redaction("card [REDACTED] and more")))
    response: Final = _responses_body(
        {"type": "output_text", "text": "card 4111-1111-1111-1111", "annotations": []},
        {"type": "output_text", "text": " and more", "annotations": []},
    )

    with patch.object(guardrail.async_handler, "post", post):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST), user_api_key_dict=UserAPIKeyAuth(), response=response
        )

    assert [part.text for part in response.output[0].content] == ["card [REDACTED] and more", ""]


def _responses_body_with_a_card_tool_call(text: str = "saving it"):
    from litellm.types.llms.openai import ResponsesAPIResponse

    body: Final = _responses_body({"type": "output_text", "text": text, "annotations": []}).model_dump()
    return ResponsesAPIResponse.model_validate({**body, "output": [*body["output"], _TOOL_CALL_ITEM]})


def _armor_flagging_the_card(flagged: dict[str, object]) -> AsyncMock:
    async def flag_the_card(**kwargs: object) -> AsyncMock:
        verdict: Final = flagged if "4111" in str(kwargs["json"]) else {"filterMatchState": "NO_MATCH_FOUND"}
        return _armor_http_response(verdict)

    return AsyncMock(side_effect=flag_the_card)


def _armor_redacting_the_card() -> AsyncMock:
    card: Final = "4111-1111-1111-1111"

    async def redact_the_card(json: dict[str, dict[str, str]], **kwargs: object) -> AsyncMock:
        scanned: Final = json["modelResponseData"]["text"]
        if card not in scanned:
            return _armor_http_response({"filterMatchState": "NO_MATCH_FOUND"})
        return _armor_http_response(_armor_redaction(scanned.replace(card, "[REDACTED]")))

    return AsyncMock(side_effect=redact_the_card)


@pytest.mark.asyncio
async def test_post_call_masking_answers_a_tool_call_beside_responses_text_unchanged():
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    response: Final = _responses_body_with_a_card_tool_call()

    with patch.object(guardrail.async_handler, "post", _armor_flagging_the_card(_armor_redaction("saving [REDACTED]"))):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST), user_api_key_dict=UserAPIKeyAuth(), response=response
        )

    assert response.output[0].content[0].text == "saving it"
    assert response.output[1].arguments == _TOOL_CALL_ITEM["arguments"]


@pytest.mark.asyncio
async def test_post_call_masking_masks_responses_text_beside_a_tool_call_with_its_own_rewrite():
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    response: Final = _responses_body_with_a_card_tool_call(text="saving card 4111-1111-1111-1111")

    with patch.object(guardrail.async_handler, "post", _armor_redacting_the_card()):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST), user_api_key_dict=UserAPIKeyAuth(), response=response
        )

    assert response.output[0].content[0].text == "saving card [REDACTED]"


@pytest.mark.asyncio
async def test_post_call_masking_blocks_and_logs_responses_text_that_only_its_own_rescan_flags():
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    standard_logging_object: Final[dict[str, list[dict[str, dict[str, object]]] | None]] = {
        "guardrail_information": None
    }
    logging_obj: Final = MagicMock(
        spec=Logging, model_call_details={"standard_logging_object": standard_logging_object}
    )

    async def redact_the_card_and_flag_the_text(json: dict[str, dict[str, str]], **kwargs: object) -> AsyncMock:
        scanned: Final = json["modelResponseData"]["text"]
        if "4111" in scanned:
            return _armor_http_response(_armor_redaction(scanned.replace("4111", "[REDACTED]")))
        return _armor_http_response(_armor_block())

    with (
        patch.object(guardrail.async_handler, "post", AsyncMock(side_effect=redact_the_card_and_flag_the_text)),
        pytest.raises(HTTPException) as blocked,
    ):
        await guardrail.async_post_call_success_hook(
            data={**_POST_CALL_REQUEST, "litellm_logging_obj": logging_obj},
            user_api_key_dict=UserAPIKeyAuth(),
            response=_responses_body_with_a_card_tool_call(),
        )

    assert blocked.value.status_code == 400
    assert [
        entry["guardrail_response"]["model_armor_status"]
        for entry in standard_logging_object["guardrail_information"] or ()
    ] == ["success", "blocked"]


@pytest.mark.asyncio
async def test_post_call_masking_blocks_responses_text_whose_first_scan_matches_without_a_rewrite():
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    post: Final = AsyncMock(return_value=_armor_http_response(_armor_match_without_a_rewrite()))

    with patch.object(guardrail.async_handler, "post", post), pytest.raises(HTTPException) as blocked:
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST), user_api_key_dict=UserAPIKeyAuth(), response=_responses_refusal_response()
        )

    assert blocked.value.status_code == 400


@pytest.mark.asyncio
async def test_post_call_masking_blocks_responses_text_whose_rescan_matches_without_a_rewrite():
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)

    async def redact_the_card_then_match_without_a_rewrite(
        json: dict[str, dict[str, str]], **kwargs: object
    ) -> AsyncMock:
        scanned: Final = json["modelResponseData"]["text"]
        if "4111" in scanned:
            return _armor_http_response(_armor_redaction(scanned.replace("4111", "[REDACTED]")))
        return _armor_http_response(_armor_match_without_a_rewrite())

    response: Final = _responses_body_with_a_card_tool_call("your card is on file")
    with (
        patch.object(
            guardrail.async_handler, "post", AsyncMock(side_effect=redact_the_card_then_match_without_a_rewrite)
        ),
        pytest.raises(HTTPException) as blocked,
    ):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST),
            user_api_key_dict=UserAPIKeyAuth(),
            response=response,
        )

    assert blocked.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("mask_response_content", [False, True])
async def test_post_call_blocks_a_flagged_tool_call_beside_responses_text(mask_response_content: bool):
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=mask_response_content)

    with (
        patch.object(guardrail.async_handler, "post", _armor_flagging_the_card(_armor_block())),
        pytest.raises(HTTPException) as blocked,
    ):
        await guardrail.async_post_call_success_hook(
            data=dict(_POST_CALL_REQUEST),
            user_api_key_dict=UserAPIKeyAuth(),
            response=_responses_body_with_a_card_tool_call(),
        )

    assert blocked.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("part", "field"),
    [
        ({"type": "refusal", "refusal": _RAW_REFUSAL}, "refusal"),
        ({"type": "output_text", "text": _RAW_REFUSAL, "annotations": []}, "text"),
    ],
)
async def test_streaming_masks_every_event_that_spells_out_a_responses_part(part, field):
    from litellm.types.llms.openai import (
        OutputTextDeltaEvent,
        OutputTextDoneEvent,
        RefusalDeltaEvent,
        RefusalDoneEvent,
        ResponseCompletedEvent,
    )

    delta_event, done_event, event_name = (
        (RefusalDeltaEvent, RefusalDoneEvent, "refusal")
        if field == "refusal"
        else (OutputTextDeltaEvent, OutputTextDoneEvent, "output_text")
    )
    position: Final = {"item_id": "msg_1", "output_index": 0, "content_index": 0}
    events: Final = (
        delta_event(type=f"response.{event_name}.delta", delta=_RAW_REFUSAL[:18], **position),
        delta_event(type=f"response.{event_name}.delta", delta=_RAW_REFUSAL[18:], **position),
        done_event(type=f"response.{event_name}.done", **{field: _RAW_REFUSAL}, **position),
        ResponseCompletedEvent(type="response.completed", response=_responses_body(part)),
    )
    guardrail: Final = _model_armor_post_call_guardrail(mask_response_content=True)
    post: Final = AsyncMock(return_value=_armor_http_response(_armor_redaction("I cannot help card [REDACTED]")))
    request_data: Final = {**_POST_CALL_REQUEST, "metadata": dict(_POST_CALL_REQUEST["metadata"])}

    async def upstream():
        for event in events:
            yield event

    with patch.object(guardrail.async_handler, "post", post):
        released: Final = [
            chunk
            async for chunk in guardrail.async_post_call_streaming_iterator_hook(
                user_api_key_dict=UserAPIKeyAuth(), response=upstream(), request_data=request_data
            )
        ]

    assert _logged_scan(request_data["metadata"], guardrail)["status"] == "success"
    assert "4111" not in str(released)
    assert "".join(event.delta for event in released[:2]) == "I cannot help card [REDACTED]"
    assert getattr(released[2], field) == "I cannot help card [REDACTED]"


@pytest.mark.asyncio
@pytest.mark.parametrize("stray_text_event", ["reasoning_summary", "unknown_message_part"])
async def test_streaming_blocks_a_responses_stream_whose_text_events_a_mask_cannot_reach(stray_text_event):
    from litellm.types.llms.openai import (
        OutputTextDeltaEvent,
        ReasoningSummaryTextDeltaEvent,
        ResponsesAPIStreamEvents,
    )

    stray: Final = (
        ReasoningSummaryTextDeltaEvent(
            type=ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA,
            item_id="rs_1",
            output_index=1,
            delta="4111-1111-1111-1111",
        )
        if stray_text_event == "reasoning_summary"
        else OutputTextDeltaEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
            item_id="msg_1",
            output_index=0,
            content_index=1,
            delta="4111-1111-1111-1111",
        )
    )
    guardrail: Final = _surface_guardrail(mask_response_content=True)
    first_delta, terminal = _responses_api_events()
    request_data: Final = {
        "model": "gpt-4o-mini",
        "input": "show me a card",
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with patch.object(guardrail.async_handler, "post", _armor_post_mock(_MODEL_ARMOR_DEIDENTIFIED)):
        delivered: Final = await _drain_surface_hook(guardrail, (first_delta, stray, terminal), request_data)

    assert b"4111-1111-1111-1111" not in _delivered_bytes(delivered)
    assert _logged_scan(request_data["metadata"], guardrail)["status"] == "blocked"


@pytest.mark.asyncio
async def test_streaming_masks_a_responses_body_with_several_parts():
    from litellm.types.llms.openai import OutputTextDeltaEvent, ResponsesAPIStreamEvents

    guardrail: Final = _surface_guardrail(mask_response_content=True)
    first_delta, terminal = _responses_api_events(extra_parts=(_SECOND_TEXT_PART,))
    second_delta: Final = OutputTextDeltaEvent(
        type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
        item_id="msg_1",
        output_index=0,
        content_index=1,
        delta=_SECOND_TEXT_PART["text"],
    )

    with patch.object(guardrail.async_handler, "post", _armor_post_mock(_MODEL_ARMOR_DEIDENTIFIED)):
        delivered: Final = await _drain_surface_hook(guardrail, (first_delta, second_delta, terminal))

    assert b"4111-1111-1111-1111" not in _delivered_bytes(delivered)
    assert [delivered[0].delta, delivered[1].delta] == ["my card is [REDACTED]", ""]
    assert [part["text"] for part in delivered[-1].response.output[0]["content"]] == ["my card is [REDACTED]", ""]


_ARMOR_TOOL_CALL: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
}


def _tool_turn_guardrail(
    responses: Sequence[dict[str, object] | Exception],
    event_hook: GuardrailEventHooks,
    guardrail_name: str = "model-armor-test",
    **overrides: object,
) -> ModelArmorGuardrail:
    return ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name=guardrail_name,
        event_hook=event_hook,
        async_handler=_FakeArmorHandler(responses),
        access_token_provider=_async_token_provider,
        **overrides,
    )


async def _run_request_hook(guardrail: ModelArmorGuardrail, data: dict[str, object]) -> object:
    if guardrail.event_hook == GuardrailEventHooks.logging_only:
        return await guardrail.async_logging_hook(
            kwargs={**_logged_kwargs(), "messages": data["messages"]}, result=None, call_type="acompletion"
        )
    if guardrail.event_hook == GuardrailEventHooks.during_call:
        return await guardrail.async_moderation_hook(
            data=data, user_api_key_dict=UserAPIKeyAuth(), call_type="acompletion"
        )
    return await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(), cache=DualCache(), data=data, call_type="acompletion"
    )


def _scanned_prompt_texts(guardrail: ModelArmorGuardrail) -> list[object]:
    return [
        cast(dict[str, object], call["userPromptData"])["text"]
        for call in cast(_FakeArmorHandler, guardrail.async_handler).calls
    ]


@pytest.mark.parametrize("event_hook", [GuardrailEventHooks.pre_call, GuardrailEventHooks.during_call])
@pytest.mark.asyncio
async def test_request_hooks_block_a_flagged_current_turn_tool_output(event_hook: GuardrailEventHooks):
    guardrail = _tool_turn_guardrail([_flagged_armor_response()], event_hook)
    data: Final[dict[str, object]] = {
        "messages": [
            {"role": "user", "content": "look it up"},
            _ARMOR_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "flagged tool output"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with pytest.raises(HTTPException) as exc_info:
        await _run_request_hook(guardrail, data)

    assert exc_info.value.status_code == 400
    assert _scanned_prompt_texts(guardrail) == ["flagged tool output"]
    assert _logged_scan(data["metadata"], guardrail)["status"] == "blocked"


@pytest.mark.asyncio
async def test_pre_call_scans_the_user_prompt_and_each_current_turn_tool_output_once():
    guardrail = _tool_turn_guardrail(
        [_clean_armor_response(), _clean_armor_response(), _clean_armor_response()], GuardrailEventHooks.pre_call
    )
    messages: Final = [
        _ARMOR_TOOL_CALL,
        {"role": "tool", "tool_call_id": "call_1", "content": "earlier tool output"},
        _ARMOR_TOOL_CALL,
        {"role": "tool", "tool_call_id": "call_1", "content": "first tool output"},
        {"role": "tool", "tool_call_id": "call_2", "content": "second tool output"},
        {"role": "user", "content": "and then?"},
    ]
    data: Final[dict[str, object]] = {"messages": messages, "metadata": {"guardrails": ["model-armor-test"]}}

    result = await _run_request_hook(guardrail, data)

    assert result is data
    assert data["messages"] is messages
    assert _scanned_prompt_texts(guardrail) == ["and then?", "first tool output", "second tool output"]
    metadata = cast(dict[str, object], data["metadata"])
    assert metadata["applied_guardrails"] == ["model-armor-test"]
    assert _logged_scan(metadata, guardrail)["status"] == "success"
    assert isinstance(_logged_scan(metadata, guardrail)["response"], list)
    assert len(_logged_scan(metadata, guardrail)["response"]) == 3


@pytest.mark.asyncio
async def test_a_pre_call_with_several_scans_logs_them_under_the_model_armor_provider():
    guardrail = _tool_turn_guardrail([_clean_armor_response(), _clean_armor_response()], GuardrailEventHooks.pre_call)
    data: Final[dict[str, object]] = {
        "messages": [
            {"role": "user", "content": "look it up"},
            _ARMOR_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "first tool output"},
            {"role": "tool", "tool_call_id": "call_2", "content": "second tool output"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    await _run_request_hook(guardrail, data)

    metadata: Final = cast(dict[str, object], data["metadata"])
    entries: Final = cast(list[dict[str, object]], metadata["standard_logging_guardrail_information"])
    assert [entry["guardrail_provider"] for entry in entries] == ["model_armor"]
    assert len(cast(list[object], entries[0]["guardrail_response"])) == 2


@pytest.mark.parametrize(
    ("first_response", "first_overrides"),
    [
        pytest.param(_deidentified_armor_response("my email is [REDACTED]"), {"mask_request_content": True}, id="masks"),
        pytest.param(_flagged_armor_response(), {}, id="blocks"),
    ],
)
@pytest.mark.asyncio
async def test_a_second_model_armor_guardrail_logs_only_its_own_scan_and_status(
    first_response: dict[str, object], first_overrides: dict[str, object]
):
    first: Final = _tool_turn_guardrail(
        [first_response], GuardrailEventHooks.during_call, guardrail_name="model-armor-first", **first_overrides
    )
    second: Final = _tool_turn_guardrail([_clean_armor_response()], GuardrailEventHooks.during_call)
    data: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": "my email is someone@example.com"}],
        "metadata": {"guardrails": ["model-armor-first", "model-armor-test"]},
    }

    with contextlib.suppress(HTTPException):
        await _run_request_hook(first, data)
    await _run_request_hook(second, data)

    metadata: Final = cast(dict[str, object], data["metadata"])
    entries: Final = cast(list[dict[str, object]], metadata["standard_logging_guardrail_information"])
    assert [
        (entry["guardrail_status"], entry["guardrail_response"])
        for entry in entries
        if entry["guardrail_name"] == "model-armor-test"
    ] == [("success", _clean_armor_response())]


class _YieldingArmorHandler(_FakeArmorHandler):
    async def post(
        self,
        url: str,
        json: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        **kwargs: object,
    ) -> httpx.Response:
        await asyncio.sleep(0)
        return await super().post(url, json=json, headers=headers, **kwargs)


@pytest.mark.asyncio
async def test_concurrent_model_armor_guardrails_each_log_every_one_of_their_own_scans():
    names: Final = ("model-armor-first", "model-armor-second")
    guardrails: Final = [
        ModelArmorGuardrail(
            template_id="test-template",
            project_id="test-project",
            location="us-central1",
            guardrail_name=name,
            event_hook=GuardrailEventHooks.during_call,
            async_handler=_YieldingArmorHandler([_clean_armor_response(), _clean_armor_response()]),
            access_token_provider=_async_token_provider,
        )
        for name in names
    ]
    data: Final[dict[str, object]] = {
        "messages": [
            {"role": "user", "content": "look it up"},
            _ARMOR_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "first tool output"},
            {"role": "tool", "tool_call_id": "call_2", "content": "second tool output"},
        ],
        "metadata": {"guardrails": list(names)},
    }

    await asyncio.gather(*(_run_request_hook(guardrail, data) for guardrail in guardrails))

    metadata: Final = cast(dict[str, object], data["metadata"])
    entries: Final = cast(list[dict[str, object]], metadata["standard_logging_guardrail_information"])
    assert sorted(
        (entry["guardrail_name"], entry["guardrail_status"], len(cast(list[object], entry["guardrail_response"])))
        for entry in entries
    ) == [("model-armor-first", "success", 2), ("model-armor-second", "success", 2)]


@pytest.mark.asyncio
async def test_model_armor_logging_leaves_the_metadata_sent_to_openai_unchanged():
    names: Final = ("model-armor-" + "long-name-" * 6, "model-armor-token-check")
    data: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": "hello"}],
        "metadata": {"guardrails": list(names), "user_api_key_alias": "team-key"},
    }
    sent_before: Final = get_requester_metadata(cast(dict[str, object], data["metadata"]))

    for name in names:
        await _run_request_hook(
            _tool_turn_guardrail([_clean_armor_response()], GuardrailEventHooks.pre_call, guardrail_name=name), data
        )

    assert "_model_armor" in cast(dict[str, object], data["metadata"])
    assert get_requester_metadata(cast(dict[str, object], data["metadata"])) == sent_before


@pytest.mark.parametrize(
    ("messages", "responses", "expected_messages"),
    [
        pytest.param(
            [
                _ARMOR_TOOL_CALL,
                {"role": "tool", "tool_call_id": "call_1", "content": "ssn 078-05-1120"},
                {"role": "user", "content": "summarize it"},
            ],
            [_clean_armor_response(), _deidentified_armor_response("ssn [REDACTED]")],
            [
                _ARMOR_TOOL_CALL,
                {"role": "tool", "tool_call_id": "call_1", "content": "ssn [REDACTED]"},
                {"role": "user", "content": "summarize it"},
            ],
            id="chat-tool-message",
        ),
        pytest.param(
            [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "ssn 078-05-1120"}],
                },
            ],
            [_deidentified_armor_response("ssn [REDACTED]")],
            [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "ssn [REDACTED]"}],
                },
            ],
            id="anthropic-tool-result",
        ),
    ],
)
@pytest.mark.asyncio
async def test_pre_call_masking_writes_the_sanitized_text_into_the_tool_output(
    messages: list[dict[str, object]],
    responses: list[dict[str, object]],
    expected_messages: list[dict[str, object]],
):
    guardrail = _tool_turn_guardrail(responses, GuardrailEventHooks.pre_call, mask_request_content=True)
    data: Final[dict[str, object]] = {"messages": messages, "metadata": {"guardrails": ["model-armor-test"]}}

    await _run_request_hook(guardrail, data)

    assert data["messages"] == expected_messages


@pytest.mark.asyncio
async def test_a_failed_scan_with_fail_on_error_off_still_screens_the_remaining_tool_outputs():
    guardrail = _tool_turn_guardrail(
        [ModelArmorAPIError("model armor is down"), httpx.ConnectError("boom"), _flagged_armor_response()],
        GuardrailEventHooks.pre_call,
        fail_on_error=False,
    )
    data: Final[dict[str, object]] = {
        "messages": [
            _ARMOR_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "first tool output"},
            {"role": "tool", "tool_call_id": "call_2", "content": "second tool output"},
            {"role": "user", "content": "and then?"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with pytest.raises(HTTPException) as exc_info:
        await _run_request_hook(guardrail, data)

    assert exc_info.value.status_code == 400
    assert _scanned_prompt_texts(guardrail) == ["and then?", "first tool output", "second tool output"]


@pytest.mark.parametrize("error", [ModelArmorAPIError("model armor is down"), httpx.ConnectError("boom")])
@pytest.mark.asyncio
async def test_a_failed_tool_output_scan_raises_when_fail_on_error_is_on(error: Exception):
    guardrail = _tool_turn_guardrail([_clean_armor_response(), error], GuardrailEventHooks.pre_call)
    data: Final[dict[str, object]] = {
        "messages": [
            _ARMOR_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "tool output"},
            {"role": "user", "content": "and then?"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with pytest.raises(type(error)):
        await _run_request_hook(guardrail, data)


@pytest.mark.parametrize("event_hook", [GuardrailEventHooks.pre_call, GuardrailEventHooks.logging_only])
@pytest.mark.asyncio
async def test_skip_tool_message_in_guardrail_keeps_tool_outputs_out_of_model_armor(
    monkeypatch: pytest.MonkeyPatch, event_hook: GuardrailEventHooks
):
    monkeypatch.setattr(litellm, "skip_tool_message_in_guardrail", True)
    guardrail = _tool_turn_guardrail([_clean_armor_response()], event_hook)
    data: Final[dict[str, object]] = {
        "messages": [
            _ARMOR_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "tool output"},
            {"role": "user", "content": "and then?"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    await _run_request_hook(guardrail, data)

    assert _scanned_prompt_texts(guardrail) == ["and then?"]



def _long_tool_output_turn() -> dict[str, object]:
    return {
        "messages": [
            _ARMOR_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "very long tool output"},
            {"role": "user", "content": "and then?"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }


@pytest.mark.asyncio
async def test_a_tool_output_scan_with_a_skipped_filter_fails_by_default():
    guardrail = _tool_turn_guardrail([_clean_armor_response(), _skipped_armor_response()], GuardrailEventHooks.pre_call)

    with pytest.raises(ModelArmorAPIError, match="skipped a filter"):
        await _run_request_hook(guardrail, _long_tool_output_turn())

    assert _scanned_prompt_texts(guardrail) == ["and then?", "very long tool output"]


@pytest.mark.asyncio
async def test_a_tool_output_scan_with_a_skipped_filter_passes_when_fail_on_error_is_off():
    guardrail = _tool_turn_guardrail(
        [_clean_armor_response(), _skipped_armor_response()], GuardrailEventHooks.pre_call, fail_on_error=False
    )
    data: Final = _long_tool_output_turn()

    assert await _run_request_hook(guardrail, data) is data
    assert _scanned_prompt_texts(guardrail) == ["and then?", "very long tool output"]


_UNREWRITTEN_DEIDENTIFY_MATCH: Final[dict[str, object]] = {
    "sanitizationResult": {
        "filterMatchState": "MATCH_FOUND",
        "filterResults": {"sdp": {"sdpFilterResult": {"deidentifyResult": {"matchState": "MATCH_FOUND"}}}},
    }
}


@pytest.mark.asyncio
async def test_a_masking_tool_output_scan_that_returns_no_rewrite_fails_by_default():
    guardrail = _tool_turn_guardrail(
        [_clean_armor_response(), _UNREWRITTEN_DEIDENTIFY_MATCH], GuardrailEventHooks.pre_call, mask_request_content=True
    )

    with pytest.raises(ModelArmorAPIError, match="returned no rewrite"):
        await _run_request_hook(guardrail, _long_tool_output_turn())


@pytest.mark.asyncio
async def test_a_masking_tool_output_scan_that_returns_no_rewrite_passes_as_sent_when_fail_on_error_is_off():
    guardrail = _tool_turn_guardrail(
        [_clean_armor_response(), _UNREWRITTEN_DEIDENTIFY_MATCH],
        GuardrailEventHooks.pre_call,
        mask_request_content=True,
        fail_on_error=False,
    )
    data: Final = _long_tool_output_turn()

    assert await _run_request_hook(guardrail, data) is data
    assert cast(list[dict[str, object]], data["messages"])[1]["content"] == "very long tool output"


def _prompt_text(json: dict[str, object] | None) -> str:
    text: Final = cast(dict[str, object], (json or {})["userPromptData"])["text"]
    assert isinstance(text, str)
    return text


class _StaggeredArmorHandler(AsyncHTTPHandler):
    def __init__(self, answers: Mapping[str, tuple[int, dict[str, object] | Exception]]):
        self.answers = answers
        self.in_flight = 0
        self.peak_in_flight = 0
        self.answered: list[str] = []

    async def post(
        self,
        url: str,
        json: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        **kwargs: object,
    ) -> httpx.Response:
        text: Final = _prompt_text(json)
        yields, answer = self.answers[text]
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        for _ in range(yields):
            await asyncio.sleep(0)
        self.in_flight -= 1
        self.answered.append(text)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(200, json=answer, request=httpx.Request("POST", url))


@pytest.mark.asyncio
async def test_pre_call_sends_no_tool_output_scan_when_the_user_prompt_is_blocked():
    handler: Final = _StaggeredArmorHandler(
        {"and then?": (0, _flagged_armor_response()), "first tool output": (0, _clean_armor_response())}
    )
    guardrail: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        event_hook=GuardrailEventHooks.pre_call,
        async_handler=handler,
        access_token_provider=_async_token_provider,
    )
    data: Final[dict[str, object]] = {
        "messages": [
            _ARMOR_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "first tool output"},
            {"role": "user", "content": "and then?"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with pytest.raises(HTTPException) as exc_info:
        await _run_request_hook(guardrail, data)

    assert exc_info.value.status_code == 400
    assert handler.answered == ["and then?"]


@pytest.mark.asyncio
async def test_pre_call_scans_tool_outputs_at_once_and_raises_the_first_failure_in_input_order():
    handler: Final = _StaggeredArmorHandler(
        {"first tool output": (5, _flagged_armor_response()), "second tool output": (0, httpx.ConnectError("boom"))}
    )
    guardrail: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        event_hook=GuardrailEventHooks.pre_call,
        async_handler=handler,
        access_token_provider=_async_token_provider,
    )
    data: Final[dict[str, object]] = {
        "messages": [
            _ARMOR_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": "first tool output"},
            {"role": "tool", "tool_call_id": "call_2", "content": "second tool output"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    with pytest.raises(HTTPException) as exc_info:
        await _run_request_hook(guardrail, data)

    assert exc_info.value.status_code == 400
    assert handler.peak_in_flight == 2
    assert handler.answered == ["second tool output", "first tool output"]


class _MaskingArmorHandler(AsyncHTTPHandler):
    def __init__(self, secret: str, mask: str):
        self.secret = secret
        self.mask = mask
        self.texts: list[str] = []

    async def post(
        self,
        url: str,
        json: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        **kwargs: object,
    ) -> httpx.Response:
        text: Final = _prompt_text(json)
        self.texts.append(text)
        body: Final = (
            _deidentified_armor_response(text.replace(self.secret, self.mask))
            if self.secret in text
            else _clean_armor_response()
        )
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))


@pytest.mark.asyncio
async def test_a_tool_output_over_the_size_limit_is_scanned_in_chunks_and_masked_across_them():
    secret: Final = "ssn 078-05-1120"
    tool_output: Final = f"{secret} {'filler word ' * 8000}{secret}"
    handler: Final = _MaskingArmorHandler(secret, "ssn [REDACTED]")
    guardrail: Final = ModelArmorGuardrail(
        template_id="test-template",
        project_id="test-project",
        location="us-central1",
        guardrail_name="model-armor-test",
        event_hook=GuardrailEventHooks.pre_call,
        async_handler=handler,
        access_token_provider=_async_token_provider,
        mask_request_content=True,
    )
    data: Final[dict[str, object]] = {
        "messages": [
            _ARMOR_TOOL_CALL,
            {"role": "tool", "tool_call_id": "call_1", "content": tool_output},
            {"role": "user", "content": "and then?"},
        ],
        "metadata": {"guardrails": ["model-armor-test"]},
    }

    await _run_request_hook(guardrail, data)

    prompt, *chunks = handler.texts
    assert prompt == "and then?"
    assert len(chunks) > 1
    assert max(map(len, chunks)) <= MODEL_ARMOR_TEXT_CHUNK_CHARACTERS
    assert "".join(chunks) == tool_output
    assert cast(list[dict[str, object]], data["messages"])[1]["content"] == tool_output.replace(
        secret, "ssn [REDACTED]"
    )
