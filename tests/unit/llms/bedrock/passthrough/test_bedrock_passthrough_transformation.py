import asyncio
import base64
import gc
import json
import logging
import struct
import sys
import types
from binascii import crc32
from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Final
from unittest.mock import patch

import httpx
import pytest
from pydantic import TypeAdapter

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.base_llm.passthrough.transformation import PassthroughStreamCollector
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.bedrock.passthrough.transformation import (
    BedrockPassthroughConfig,
    is_bedrock_streaming_endpoint,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.passthrough.main import AsyncPassthroughStreamingResponse
from litellm.types.utils import ModelResponse

CONVERSE_MODEL = "anthropic.claude-sonnet-4-5-20250929-v1:0"
CONVERSE_STREAM_ENDPOINT = f"/model/{CONVERSE_MODEL}/converse-stream"
INVOKE_STREAM_ENDPOINT = f"/model/{CONVERSE_MODEL}/invoke-with-response-stream"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "custom_llm_provider"),
    [
        ("bedrock/", None),
        ("bedrock/invoke/", None),
        ("bedrock/converse/", None),
        ("invoke/", "bedrock"),
        ("converse/", "bedrock"),
    ],
)
async def test_bedrock_passthrough_router_replaces_alias_in_endpoint(
    route: str, custom_llm_provider: str | None
) -> None:
    deployment_model: Final = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"generation": "ok", "stop_reason": "stop"}, request=request)

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "special-bedrock-model",
                "litellm_params": {
                    "model": f"{route}{deployment_model}",
                    **({"custom_llm_provider": custom_llm_provider} if custom_llm_provider else {}),
                    "aws_access_key_id": "AKIAROUTERKEY",
                    "aws_secret_access_key": "router-secret",
                    "aws_region_name": "us-west-2",
                },
            }
        ]
    )
    response: Final = await router.allm_passthrough_route(
        model="special-bedrock-model",
        method="POST",
        endpoint="/model/special-bedrock-model/invoke",
        data={"prompt": "Hey"},
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
    )
    request: Final = requests[0]

    assert response.status_code == 200
    assert request.url.host == "bedrock-runtime.us-west-2.amazonaws.com"
    assert request.url.raw_path == f"/model/{deployment_model}/invoke".encode()
    request_body: Final = json.loads(request.content)

    assert request_body == {"prompt": "Hey"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "aws_region_name", "expected_region"),
    [
        ("bedrock/eu-central-1/", None, "eu-central-1"),
        ("bedrock/converse/eu-central-1/", None, "eu-central-1"),
        ("bedrock/invoke/eu-central-1/", None, "eu-central-1"),
        ("bedrock/eu-central-1/", "us-west-2", "us-west-2"),
    ],
)
async def test_bedrock_passthrough_router_sends_region_path_models_to_their_region(
    route: str, aws_region_name: str | None, expected_region: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    deployment_model: Final = "anthropic.claude-3-5-sonnet-20240620-v1:0"
    requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"output": {}}, request=request)

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "residency-pinned-model",
                "litellm_params": {
                    "model": f"{route}{deployment_model}",
                    "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
                    "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
                    **({"aws_region_name": aws_region_name} if aws_region_name else {}),
                },
            }
        ]
    )
    await router.allm_passthrough_route(
        model="residency-pinned-model",
        method="POST",
        endpoint="/model/residency-pinned-model/converse",
        json={"messages": [{"role": "user", "content": [{"text": "Hey"}]}]},
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
    )
    request: Final = requests[0]

    assert request.url.host == f"bedrock-runtime.{expected_region}.amazonaws.com"
    assert request.url.raw_path == f"/model/{deployment_model}/converse".encode()
    assert f"/{expected_region}/bedrock/aws4_request" in request.headers["Authorization"]


@pytest.mark.asyncio
async def test_bedrock_passthrough_plain_model_id_keeps_the_model_path_region(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"generation": "ok", "stop_reason": "stop"}, request=request)

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "eu-model",
                "litellm_params": {
                    "model": "bedrock/eu-central-1/eu.anthropic.claude-sonnet-5-5",
                    "model_id": "eu.anthropic.claude-sonnet-5-5",
                    "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
                    "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
                },
            }
        ]
    )
    response: Final = await router.allm_passthrough_route(
        model="eu-model",
        method="POST",
        endpoint="/model/eu-model/invoke",
        data={"prompt": "Hey"},
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
    )

    assert response.status_code == 200
    assert (requests[0].url.host, requests[0].url.raw_path) == (
        "bedrock-runtime.eu-central-1.amazonaws.com",
        b"/model/eu.anthropic.claude-sonnet-5-5/invoke",
    )


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("converse-stream", True),
        ("invoke-with-response-stream", True),
        ("converse", False),
        ("invoke", False),
        ("model/my-converse-stream-model/converse", False),
        ("model/x/converse-stream?foo=1", True),
        ("model/x/converse-stream/", True),
    ],
)
def test_is_bedrock_streaming_endpoint_matches_final_action_segment(endpoint: str, expected: bool) -> None:
    assert is_bedrock_streaming_endpoint(endpoint) is expected


def test_bedrock_passthrough_get_complete_url_default_endpoint():
    """Test get_complete_url with default AWS endpoint (no override)"""
    config = BedrockPassthroughConfig()

    # Mock the methods following the pattern from test_base_aws_llm.py
    with (
        patch.object(config, "_get_aws_region_name", return_value="us-east-1"),
        patch.object(
            config,
            "get_runtime_endpoint",
            return_value=(
                "https://bedrock-runtime.us-east-1.amazonaws.com",
                "https://bedrock-runtime.us-east-1.amazonaws.com",
            ),
        ) as mock_get_runtime,
    ):
        url, api_base = config.get_complete_url(
            api_base=None,
            api_key=None,
            model="anthropic.claude-3-sonnet",
            endpoint="/model/anthropic.claude-3-sonnet/invoke",
            request_query_params=None,
            litellm_params={},
        )

        # Verify get_runtime_endpoint was called with correct parameters
        mock_get_runtime.assert_called_once_with(
            api_base=None,
            aws_bedrock_runtime_endpoint=None,
            aws_region_name="us-east-1",
            endpoint_type="runtime",
        )

        # Verify URL construction
        assert str(url) == "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-3-sonnet/invoke"
        assert api_base == "https://bedrock-runtime.us-east-1.amazonaws.com"


def test_bedrock_passthrough_get_complete_url_custom_endpoint_no_path():
    """Test get_complete_url with custom endpoint (no base path)"""
    config = BedrockPassthroughConfig()

    with (
        patch.object(config, "_get_aws_region_name", return_value="us-west-2"),
        patch.object(
            config,
            "get_runtime_endpoint",
            return_value=("http://proxy.com", "http://proxy.com"),
        ) as mock_get_runtime,
    ):
        url, api_base = config.get_complete_url(
            api_base="http://proxy.com",
            api_key=None,
            model="anthropic.claude-3-sonnet",
            endpoint="/model/anthropic.claude-3-sonnet/invoke",
            request_query_params=None,
            litellm_params={},
        )

        # Verify get_runtime_endpoint was called with the api_base
        mock_get_runtime.assert_called_once_with(
            api_base="http://proxy.com",
            aws_bedrock_runtime_endpoint=None,
            aws_region_name="us-west-2",
            endpoint_type="runtime",
        )

        # Verify URL construction
        assert str(url) == "http://proxy.com/model/anthropic.claude-3-sonnet/invoke"
        assert api_base == "http://proxy.com"


def test_bedrock_passthrough_get_complete_url_custom_endpoint_with_path():
    """Test get_complete_url with custom endpoint that has a base path"""
    config = BedrockPassthroughConfig()

    with (
        patch.object(config, "_get_aws_region_name", return_value="us-west-2"),
        patch.object(
            config,
            "get_runtime_endpoint",
            return_value=(
                "http://proxy.com/bedrockproxy",
                "http://proxy.com/bedrockproxy",
            ),
        ) as mock_get_runtime,
    ):
        url, api_base = config.get_complete_url(
            api_base="http://proxy.com/bedrockproxy",
            api_key=None,
            model="anthropic.claude-3-sonnet",
            endpoint="/model/anthropic.claude-3-sonnet/invoke",
            request_query_params=None,
            litellm_params={"aws_bedrock_runtime_endpoint": "http://proxy.com/bedrockproxy"},
        )

        # Verify get_runtime_endpoint was called with correct parameters
        mock_get_runtime.assert_called_once_with(
            api_base="http://proxy.com/bedrockproxy",
            aws_bedrock_runtime_endpoint="http://proxy.com/bedrockproxy",
            aws_region_name="us-west-2",
            endpoint_type="runtime",
        )

        # Verify URL construction preserves the proxy path
        assert str(url) == "http://proxy.com/bedrockproxy/model/anthropic.claude-3-sonnet/invoke"
        assert api_base == "http://proxy.com/bedrockproxy"


def test_format_url_simple_joining():
    """Test format_url with simple URL joining"""
    config = BedrockPassthroughConfig()

    result = config.format_url(
        endpoint="model/test/invoke",
        base_target_url="https://api.example.com",
        request_query_params={},
    )

    assert str(result) == "https://api.example.com/model/test/invoke"


def test_format_url_preserves_proxy_paths():
    """Test format_url preserves proxy paths in base URL"""
    config = BedrockPassthroughConfig()

    result = config.format_url(
        endpoint="model/test/invoke",
        base_target_url="http://proxy.com/bedrockproxy",
        request_query_params={},
    )

    # This is the key test - proxy path should be preserved
    assert str(result) == "http://proxy.com/bedrockproxy/model/test/invoke"


def test_format_url_with_query_parameters():
    """Test format_url properly handles query parameters"""
    config = BedrockPassthroughConfig()

    result = config.format_url(
        endpoint="model/test/invoke",
        base_target_url="http://proxy.com/bedrockproxy",
        request_query_params={"param1": "value1", "param2": "value2"},
    )

    # Should preserve proxy path and add query params
    result_str = str(result)
    assert "http://proxy.com/bedrockproxy/model/test/invoke" in result_str
    assert "param1=value1" in result_str
    assert "param2=value2" in result_str


def test_format_url_handles_trailing_slash_normalization():
    """Test format_url properly handles base URLs with and without trailing slashes"""
    config = BedrockPassthroughConfig()

    # Test with trailing slash
    result_with_slash = config.format_url(
        endpoint="model/test/invoke",
        base_target_url="http://proxy.com/bedrockproxy/",
        request_query_params={},
    )

    # Test without trailing slash
    result_without_slash = config.format_url(
        endpoint="model/test/invoke",
        base_target_url="http://proxy.com/bedrockproxy",
        request_query_params={},
    )

    # Both should produce the same result
    assert str(result_with_slash) == str(result_without_slash)
    assert str(result_with_slash) == "http://proxy.com/bedrockproxy/model/test/invoke"


def test_bedrock_passthrough_with_application_inference_profile():
    """
    Test get_complete_url with Application Inference Profile ARN as model_id.

    This test verifies the fix for GitHub issue #18761 where Bedrock passthrough
    was not working with Application Inference Profiles. The model_id (ARN) should
    replace the translated model name in the endpoint URL and be properly encoded.
    """
    config = BedrockPassthroughConfig()

    model = "anthropic.claude-sonnet-4-20250514-v1:0"
    model_id = "arn:aws:bedrock:eu-west-1:123456789:application-inference-profile/abcdefgh1234"
    endpoint = f"model/{model}/invoke"

    with (
        patch.object(config, "_get_aws_region_name", return_value="eu-west-1"),
        patch.object(
            config,
            "get_runtime_endpoint",
            return_value=(
                "https://bedrock-runtime.eu-west-1.amazonaws.com",
                "https://bedrock-runtime.eu-west-1.amazonaws.com",
            ),
        ),
    ):
        url, api_base = config.get_complete_url(
            api_base=None,
            api_key=None,
            model=model,
            endpoint=endpoint,
            request_query_params=None,
            litellm_params={"model_id": model_id, "aws_region_name": "eu-west-1"},
        )

        # Verify that the URL contains the encoded model_id (ARN) instead of the model name
        url_str = str(url)
        # The ARN slash should be encoded as %2F
        assert "application-inference-profile%2F" in url_str, f"Expected encoded ARN in URL, but got: {url_str}"
        assert model not in url_str, f"Model name should be replaced by model_id, but got: {url_str}"
        assert "/invoke" in url_str, "Expected /invoke action in URL"

        # Verify the complete URL structure with encoded ARN
        encoded_model_id = "arn:aws:bedrock:eu-west-1:123456789:application-inference-profile%2Fabcdefgh1234"
        expected_url = f"https://bedrock-runtime.eu-west-1.amazonaws.com/model/{encoded_model_id}/invoke"
        assert url_str == expected_url, f"Expected {expected_url}, but got: {url_str}"


def test_bedrock_passthrough_with_inference_profile_converse_endpoint():
    """Test Application Inference Profile with converse endpoint and proper ARN encoding"""
    config = BedrockPassthroughConfig()

    model = "anthropic.claude-sonnet-4-20250514-v1:0"
    model_id = "arn:aws:bedrock:us-east-1:123456789:application-inference-profile/xyz123"
    endpoint = f"model/{model}/converse"

    with (
        patch.object(config, "_get_aws_region_name", return_value="us-east-1"),
        patch.object(
            config,
            "get_runtime_endpoint",
            return_value=(
                "https://bedrock-runtime.us-east-1.amazonaws.com",
                "https://bedrock-runtime.us-east-1.amazonaws.com",
            ),
        ),
    ):
        url, api_base = config.get_complete_url(
            api_base=None,
            api_key=None,
            model=model,
            endpoint=endpoint,
            request_query_params=None,
            litellm_params={"model_id": model_id},
        )

        url_str = str(url)
        # The ARN should be encoded with %2F
        assert "application-inference-profile%2F" in url_str
        assert "/converse" in url_str
        assert model not in url_str


def test_bedrock_passthrough_without_model_id_backward_compatibility():
    """
    Test that passthrough still works without model_id (backward compatibility).

    When model_id is not provided, the system should use the model name as before.
    """
    config = BedrockPassthroughConfig()

    model = "anthropic.claude-3-sonnet"
    endpoint = f"model/{model}/invoke"

    with (
        patch.object(config, "_get_aws_region_name", return_value="us-east-1"),
        patch.object(
            config,
            "get_runtime_endpoint",
            return_value=(
                "https://bedrock-runtime.us-east-1.amazonaws.com",
                "https://bedrock-runtime.us-east-1.amazonaws.com",
            ),
        ),
    ):
        url, api_base = config.get_complete_url(
            api_base=None,
            api_key=None,
            model=model,
            endpoint=endpoint,
            request_query_params=None,
            litellm_params={},  # No model_id provided
        )

        # Verify that the URL contains the model name (not replaced)
        url_str = str(url)
        assert model in url_str, f"Expected model name in URL when model_id not provided, but got: {url_str}"
        expected_url = f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model}/invoke"
        assert url_str == expected_url


def test_bedrock_passthrough_region_extraction_from_inference_profile_arn():
    """Test that AWS region is correctly extracted from Application Inference Profile ARN"""
    config = BedrockPassthroughConfig()

    model = "anthropic.claude-sonnet-4-20250514-v1:0"
    # ARN contains us-west-2 region
    model_id = "arn:aws:bedrock:us-west-2:123456789:application-inference-profile/test123"
    endpoint = f"model/{model}/invoke"

    # Don't provide aws_region_name in litellm_params to test ARN extraction
    with patch.object(
        config,
        "get_runtime_endpoint",
        return_value=(
            "https://bedrock-runtime.us-west-2.amazonaws.com",
            "https://bedrock-runtime.us-west-2.amazonaws.com",
        ),
    ):
        url, api_base = config.get_complete_url(
            api_base=None,
            api_key=None,
            model=model,
            endpoint=endpoint,
            request_query_params=None,
            litellm_params={"model_id": model_id},  # Region should be extracted from ARN
        )

        # Verify that the region from ARN is used in the base URL
        assert "us-west-2" in api_base, f"Expected region 'us-west-2' from ARN in base URL, but got: {api_base}"


def test_bedrock_passthrough_model_id_arn_encoding():
    """
    Test that model_id ARNs are properly URL-encoded when used in endpoints.

    This is the critical fix for the issue where ARNs with slashes need to be encoded
    so they're treated as a single path component rather than multiple path segments.

    For example:
    arn:aws:bedrock:us-east-1:590183661440:application-inference-profile/b943q2qbl3m7
    should become:
    arn:aws:bedrock:us-east-1:590183661440:application-inference-profile%2Fb943q2qbl3m7
    """
    config = BedrockPassthroughConfig()

    model = "bedrock-claude-4-5-sonnet"
    # ARN with a slash that needs encoding
    model_id = "arn:aws:bedrock:us-east-1:590183661440:application-inference-profile/b943q2qbl3m7"
    endpoint = f"/model/{model}/converse"

    with (
        patch.object(config, "_get_aws_region_name", return_value="us-east-1"),
        patch.object(
            config,
            "get_runtime_endpoint",
            return_value=(
                "https://bedrock-runtime.us-east-1.amazonaws.com",
                "https://bedrock-runtime.us-east-1.amazonaws.com",
            ),
        ),
    ):
        url, api_base = config.get_complete_url(
            api_base=None,
            api_key=None,
            model=model,
            endpoint=endpoint,
            request_query_params=None,
            litellm_params={"model_id": model_id},
        )

        url_str = str(url)

        # The slash in the ARN after application-inference-profile should be encoded as %2F
        assert "application-inference-profile%2F" in url_str, (
            f"Expected encoded ARN with %2F in URL, but got: {url_str}"
        )

        # The unencoded version should NOT be in the URL
        assert "application-inference-profile/" not in url_str, (
            f"ARN slash should be encoded, but found unencoded version in: {url_str}"
        )

        # Verify the complete expected URL structure
        expected_encoded_model_id = (
            "arn:aws:bedrock:us-east-1:590183661440:application-inference-profile%2Fb943q2qbl3m7"
        )
        expected_url = f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{expected_encoded_model_id}/converse"
        assert url_str == expected_url, f"Expected {expected_url}, but got: {url_str}"


def test_bedrock_passthrough_model_id_arn_encoding_invoke_endpoint():
    """
    Test ARN encoding with /invoke endpoint (not just /converse).
    """
    config = BedrockPassthroughConfig()

    model = "anthropic.claude-sonnet-4-5-20250929-v1:0"
    model_id = "arn:aws:bedrock:us-east-1:123456789:application-inference-profile/xyz789"
    endpoint = f"/model/{model}/invoke"

    with (
        patch.object(config, "_get_aws_region_name", return_value="us-east-1"),
        patch.object(
            config,
            "get_runtime_endpoint",
            return_value=(
                "https://bedrock-runtime.us-east-1.amazonaws.com",
                "https://bedrock-runtime.us-east-1.amazonaws.com",
            ),
        ),
    ):
        url, api_base = config.get_complete_url(
            api_base=None,
            api_key=None,
            model=model,
            endpoint=endpoint,
            request_query_params=None,
            litellm_params={"model_id": model_id},
        )

        url_str = str(url)

        # Verify encoding
        assert "application-inference-profile%2F" in url_str
        assert "/invoke" in url_str

        expected_encoded_model_id = "arn:aws:bedrock:us-east-1:123456789:application-inference-profile%2Fxyz789"
        expected_url = f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{expected_encoded_model_id}/invoke"
        assert url_str == expected_url


def test_bedrock_passthrough_model_id_without_arn():
    """
    Test that non-ARN model_ids (regular model IDs) are not affected by encoding logic.
    """
    config = BedrockPassthroughConfig()

    model = "my-model"
    # Regular model ID (not an ARN)
    model_id = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    endpoint = f"/model/{model}/converse"

    with (
        patch.object(config, "_get_aws_region_name", return_value="us-east-1"),
        patch.object(
            config,
            "get_runtime_endpoint",
            return_value=(
                "https://bedrock-runtime.us-east-1.amazonaws.com",
                "https://bedrock-runtime.us-east-1.amazonaws.com",
            ),
        ),
    ):
        url, api_base = config.get_complete_url(
            api_base=None,
            api_key=None,
            model=model,
            endpoint=endpoint,
            request_query_params=None,
            litellm_params={"model_id": model_id},
        )

        url_str = str(url)

        # Regular model ID should be used as-is (no encoding needed)
        assert model_id in url_str
        assert "%2F" not in url_str, "Non-ARN model IDs should not be encoded"

        expected_url = f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model_id}/converse"
        assert url_str == expected_url


def _event_frame(event_type: str, payload: dict) -> bytes:
    def header(name: str, value: str) -> bytes:
        name_b, value_b = name.encode(), value.encode()
        return (
            struct.pack("!B", len(name_b)) + name_b + struct.pack("!B", 7) + struct.pack("!H", len(value_b)) + value_b
        )

    payload_b = json.dumps(payload, separators=(",", ":")).encode()
    headers_b = (
        header(":event-type", event_type)
        + header(":content-type", "application/json")
        + header(":message-type", "event")
    )
    prelude = struct.pack("!II", 12 + len(headers_b) + len(payload_b) + 4, len(headers_b))
    prelude_crc = crc32(prelude) & 0xFFFFFFFF
    message = struct.pack("!I", prelude_crc) + headers_b + payload_b
    return prelude + message + struct.pack("!I", crc32(message, prelude_crc) & 0xFFFFFFFF)


def _text_block(index: int, texts: list[str]) -> bytes:
    return (
        _event_frame("contentBlockStart", {"contentBlockIndex": index, "start": {}})
        + b"".join(
            _event_frame("contentBlockDelta", {"contentBlockIndex": index, "delta": {"text": text}}) for text in texts
        )
        + _event_frame("contentBlockStop", {"contentBlockIndex": index})
    )


def _stream_tail(stop_reason: str, output_tokens: int) -> bytes:
    return _event_frame("messageStop", {"stopReason": stop_reason}) + _event_frame(
        "metadata",
        {
            "metrics": {"latencyMs": 1234},
            "usage": {"inputTokens": 25, "outputTokens": output_tokens, "totalTokens": 25 + output_tokens},
        },
    )


def _invoke_chunk(payload: dict) -> bytes:
    return _event_frame("chunk", {"bytes": base64.b64encode(json.dumps(payload).encode()).decode()})


def _stream_logging_obj(
    endpoint: str,
    dynamic_async_success_callbacks: list[CustomLogger] | None = None,
    model: str = CONVERSE_MODEL,
) -> Logging:
    logging_obj = Logging(
        model=f"bedrock/{model}",
        messages=[],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime(2025, 1, 1),
        litellm_call_id="call-1",
        function_id="fn-1",
        dynamic_async_success_callbacks=dynamic_async_success_callbacks,
    )
    logging_obj.update_environment_variables(litellm_params={}, optional_params={})
    logging_obj.model_call_details["custom_llm_provider"] = "bedrock"
    logging_obj.model_call_details["endpoint"] = endpoint
    return logging_obj


def _converse_stream_logging_obj() -> Logging:
    return _stream_logging_obj(CONVERSE_STREAM_ENDPOINT)


def _stream_collector(endpoint: str) -> PassthroughStreamCollector:
    return BedrockPassthroughConfig().create_stream_collector(
        model=CONVERSE_MODEL, custom_llm_provider="bedrock", endpoint=endpoint
    )


def _converse_stream_collector() -> PassthroughStreamCollector:
    return _stream_collector(CONVERSE_STREAM_ENDPOINT)


def _feed(collector: PassthroughStreamCollector, stream: bytes, chunk_size: int = 16384) -> None:
    for offset in range(0, len(stream), chunk_size):
        collector.add(stream[offset : offset + chunk_size])


_SHARED_OBJECT_TYPES: Final = (types.ModuleType, type, types.FunctionType, types.MethodType, types.CodeType, property)
_SMALL_TOKENS: Final = 4000
_LARGE_TOKENS: Final = 8000


def _bytes_reachable_from(root: object) -> int:
    seen: Final[set[int]] = set()
    pending: Final[list[object]] = [root]
    sizes: Final[list[int]] = []
    while pending:
        obj = pending.pop()
        if id(obj) in seen or isinstance(obj, _SHARED_OBJECT_TYPES):
            continue
        seen.add(id(obj))
        sizes.append(sys.getsizeof(obj))
        pending.extend(gc.get_referents(obj))
    return sum(sizes)


def _converse_text_stream(texts: list[str]) -> bytes:
    return (
        _event_frame("messageStart", {"role": "assistant"})
        + _text_block(0, texts)
        + _stream_tail("end_turn", len(texts))
    )


def _retained_growth(build_stream: Callable[[list[str]], bytes], endpoint: str) -> tuple[int, int, list[str]]:
    small_texts: Final = [f"tok{i} " for i in range(_SMALL_TOKENS)]
    large_texts: Final = [f"tok{i} " for i in range(_LARGE_TOKENS)]
    small_stream, large_stream = build_stream(small_texts), build_stream(large_texts)
    small, large = _stream_collector(endpoint), _stream_collector(endpoint)
    _feed(small, small_stream)
    _feed(large, large_stream)
    growth: Final = _bytes_reachable_from(large) - _bytes_reachable_from(small)
    return growth, len(large_stream) - len(small_stream), large_texts


def test_converse_stream_collector_keeps_usage_without_retaining_the_stream():
    growth, extra_stream_bytes, texts = _retained_growth(_converse_text_stream, CONVERSE_STREAM_ENDPOINT)
    extra_text_bytes = sum(len(text) for text in texts[_SMALL_TOKENS:])

    assert extra_text_bytes <= growth < extra_stream_bytes // 4, (growth, extra_text_bytes, extra_stream_bytes)

    collector = _converse_stream_collector()
    _feed(collector, _converse_text_stream(texts))
    response = collector.build_logged_response(_converse_stream_logging_obj())
    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "".join(texts)
    assert response.choices[0].finish_reason == "stop"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (25, _LARGE_TOKENS)
    assert (
        litellm.completion_cost(
            model=f"bedrock/{CONVERSE_MODEL}",
            completion_response=response,
        )
        > 0
    )


def test_converse_stream_cut_before_usage_estimates_prompt_tokens_from_the_request():
    logging_obj: Final = _converse_stream_logging_obj()
    logging_obj.model_call_details["input"] = {
        "system": [{"text": "You are a terse assistant."}],
        "messages": [
            {"role": "user", "content": [{"text": "Write a story about a lighthouse keeper."}]},
            {
                "role": "assistant",
                "content": [{"toolUse": {"toolUseId": "t1", "name": "lookup", "input": {"query": "harbor log"}}}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": "t1",
                            "content": [{"text": "calm water"}, {"json": {"wind": "steady"}}],
                        }
                    }
                ],
            },
        ],
    }
    cut: Final = _converse_stream_collector()
    _feed(cut, _event_frame("messageStart", {"role": "assistant"}) + _text_block(0, ["Once ", "upon"]))
    response: Final = cut.build_logged_response(logging_obj)
    assert isinstance(response, ModelResponse)
    expected_messages: Final = [
        {"role": "system", "content": "You are a terse assistant."},
        {"role": "user", "content": "Write a story about a lighthouse keeper."},
        {"role": "user", "content": '{"query": "harbor log"}'},
        {"role": "user", "content": 'calm water\n{"wind": "steady"}'},
    ]
    assert response.usage.prompt_tokens == litellm.token_counter(model=logging_obj.model, messages=expected_messages)
    assert response.usage.prompt_tokens > 0

    for request_without_turns in ("not a Converse request", {"prompt": "a model-native invoke body"}):
        logging_obj.model_call_details["input"] = request_without_turns
        unestimated = cut.build_logged_response(logging_obj)
        assert isinstance(unestimated, ModelResponse)
        assert (unestimated.usage.prompt_tokens, unestimated.usage.completion_tokens) == (
            0,
            response.usage.completion_tokens,
        ), request_without_turns

    full: Final = _converse_stream_collector()
    _feed(full, _converse_text_stream(["Once ", "upon"]))
    full_response: Final = full.build_logged_response(logging_obj)
    assert isinstance(full_response, ModelResponse)
    assert full_response.usage.prompt_tokens == 25


class _CaptureAsyncSuccessCallback(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.kwargs: dict[str, object] | None = None

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.kwargs = kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "stream_kind"),
    [
        (CONVERSE_STREAM_ENDPOINT, "converse"),
        (INVOKE_STREAM_ENDPOINT, "invoke"),
    ],
)
async def test_bedrock_stream_passthrough_logs_cost_and_standard_metadata(endpoint: str, stream_kind: str) -> None:
    callback: Final = _CaptureAsyncSuccessCallback()
    logging_obj: Final = _stream_logging_obj(endpoint, [callback])
    collector: Final = _stream_collector(endpoint)
    stream: Final = (
        _converse_text_stream(["Converse response"])
        if stream_kind == "converse"
        else _invoke_text_stream(["Invoke response"])
    )
    _feed(collector, stream, chunk_size=7)

    await logging_obj.async_flush_passthrough_collected_chunks(collector=collector)

    callback_kwargs: Final = callback.kwargs
    assert callback_kwargs is not None
    assert isinstance(callback_kwargs["response_cost"], (int, float)), logging_obj.model_call_details.get(
        "response_cost_failure_debug_information"
    )
    assert callback_kwargs["response_cost"] > 0
    standard_logging_object: Final = callback_kwargs["standard_logging_object"]
    assert isinstance(standard_logging_object, dict)
    assert standard_logging_object["model"] == f"bedrock/{CONVERSE_MODEL}"


@pytest.mark.asyncio
async def test_bedrock_stream_flush_says_whether_it_logged_the_stream() -> None:
    stream: Final = _converse_text_stream(["Converse response"])
    part_of_the_first_frame: Final = _stream_collector(CONVERSE_STREAM_ENDPOINT)
    _feed(part_of_the_first_frame, stream[:12])
    whole_stream: Final = _stream_collector(CONVERSE_STREAM_ENDPOINT)
    _feed(whole_stream, stream)
    nothing_logged: Final = _CaptureAsyncSuccessCallback()
    logged: Final = _CaptureAsyncSuccessCallback()

    assert (
        await _stream_logging_obj(CONVERSE_STREAM_ENDPOINT, [nothing_logged]).async_flush_passthrough_collected_chunks(
            collector=part_of_the_first_frame
        )
        is False
    )
    assert nothing_logged.kwargs is None
    assert (
        await _stream_logging_obj(CONVERSE_STREAM_ENDPOINT, [logged]).async_flush_passthrough_collected_chunks(
            collector=whole_stream
        )
        is True
    )
    assert logged.kwargs is not None


def test_converse_stream_collector_keeps_tool_calls_between_text_runs():
    stream = (
        _event_frame("messageStart", {"role": "assistant"})
        + _text_block(0, ["Let me ", "check."])
        + _event_frame(
            "contentBlockStart",
            {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "tool-1", "name": "get_weather"}}},
        )
        + _event_frame("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"city": '}}})
        + _event_frame("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '"Paris"}'}}})
        + _event_frame("contentBlockStop", {"contentBlockIndex": 1})
        + _text_block(2, ["Done", "."])
        + _stream_tail("tool_use", 12)
    )
    collector = _converse_stream_collector()
    _feed(collector, stream, chunk_size=7)

    response = collector.build_logged_response(_converse_stream_logging_obj())
    assert isinstance(response, ModelResponse)
    message = response.choices[0].message
    assert message.content == "Let me check.Done."
    assert [(call.function.name, call.function.arguments) for call in message.tool_calls] == [
        ("get_weather", '{"city": "Paris"}')
    ]
    assert response.choices[0].finish_reason == "tool_calls"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (25, 12)


def _invoke_text_stream(texts: list[str]) -> bytes:
    return (
        _invoke_chunk(
            {
                "type": "message_start",
                "message": {
                    "id": "msg-1",
                    "type": "message",
                    "role": "assistant",
                    "model": CONVERSE_MODEL,
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 25, "output_tokens": 1},
                },
            }
        )
        + _invoke_chunk({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        + b"".join(
            _invoke_chunk({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}})
            for text in texts
        )
        + _invoke_chunk({"type": "content_block_stop", "index": 0})
        + _invoke_chunk(
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": len(texts)}}
        )
        + _invoke_chunk({"type": "message_stop"})
    )


def test_invoke_stream_collector_keeps_usage_without_retaining_the_stream():
    growth, extra_stream_bytes, texts = _retained_growth(_invoke_text_stream, INVOKE_STREAM_ENDPOINT)
    extra_text_bytes = sum(len(text) for text in texts[_SMALL_TOKENS:])

    assert extra_text_bytes <= growth < extra_stream_bytes // 4, (growth, extra_text_bytes, extra_stream_bytes)

    collector = _stream_collector(INVOKE_STREAM_ENDPOINT)
    _feed(collector, _invoke_text_stream(texts))
    response = collector.build_logged_response(_stream_logging_obj(INVOKE_STREAM_ENDPOINT))
    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "".join(texts)
    assert response.choices[0].finish_reason == "stop"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (25, _LARGE_TOKENS)
    assert (
        litellm.completion_cost(
            model=f"bedrock/{CONVERSE_MODEL}",
            completion_response=response,
        )
        > 0
    )


PIXTRAL_MODEL: Final = "us.mistral.pixtral-large-2502-v1:0"


def _pixtral_chunk(content: str, stop_reason: str | None = None, usage: dict[str, int] | None = None) -> bytes:
    return _invoke_chunk(
        {
            "object": "chat.completion.chunk",
            "model": "pixtral-large-2502",
            "choices": [{"index": 0, "message": {"role": None, "content": content}, "stop_reason": stop_reason}],
            "usage": usage,
        }
    )


def test_mistral_chat_invoke_stream_collector_logs_text_and_bedrock_usage():
    endpoint: Final = f"/model/{PIXTRAL_MODEL}/invoke-with-response-stream"
    collector: Final = BedrockPassthroughConfig().create_stream_collector(
        model=PIXTRAL_MODEL, custom_llm_provider="bedrock", endpoint=endpoint
    )
    _feed(
        collector,
        _pixtral_chunk("Bon")
        + _pixtral_chunk("jour")
        + _pixtral_chunk(" !", "length", {"prompt_tokens": 17, "total_tokens": 81, "completion_tokens": 64}),
    )

    response: Final = collector.build_logged_response(_stream_logging_obj(endpoint))

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "Bonjour !"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (17, 64)


def test_mistral_chat_invoke_stream_collector_logs_parallel_tool_calls_and_bedrock_usage():
    endpoint: Final = f"/model/{PIXTRAL_MODEL}/invoke-with-response-stream"
    collector: Final = BedrockPassthroughConfig().create_stream_collector(
        model=PIXTRAL_MODEL, custom_llm_provider="bedrock", endpoint=endpoint
    )
    _feed(
        collector,
        _invoke_chunk(
            {
                "object": "chat.completion.chunk",
                "model": "pixtral-large-2502",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": None,
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "xBjUQc3ph",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                                    "index": 0,
                                },
                                {
                                    "id": "BITywjIc9",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
                                    "index": 1,
                                },
                            ],
                        },
                        "stop_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 79, "total_tokens": 123, "completion_tokens": 44},
            }
        ),
    )

    response: Final = collector.build_logged_response(_stream_logging_obj(endpoint, model=PIXTRAL_MODEL))

    assert isinstance(response, ModelResponse)
    assert [
        (call.id, call.function.name, json.loads(call.function.arguments))
        for call in response.choices[0].message.tool_calls or ()
    ] == [("xBjUQc3ph", "get_weather", {"city": "Paris"}), ("BITywjIc9", "get_weather", {"city": "Tokyo"})]
    assert response.choices[0].finish_reason == "tool_calls"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (79, 44)


_COST_MAP_ONLY_MISTRAL_MODEL: Final = "mistral.mistral-from-the-cost-map-v1:0"


def _mistral_delta_chunk(delta: dict[str, object], finish_reason: str | None = None, **extra: object) -> bytes:
    return _invoke_chunk(
        {
            "object": "chat.completion.chunk",
            "id": "chatcmpl-e01cf9f1",
            "model": _COST_MAP_ONLY_MISTRAL_MODEL,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            **extra,
        }
    )


def test_mistral_delta_invoke_stream_collector_logs_tool_calls_and_invocation_metrics_usage(
    monkeypatch: pytest.MonkeyPatch,
):
    model: Final = _COST_MAP_ONLY_MISTRAL_MODEL
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"litellm_provider": "bedrock", "mode": "chat", "bedrock_invoke_takes_openai_chat_body": False},
    )
    endpoint: Final = f"/model/{model}/invoke-with-response-stream"
    collector: Final = BedrockPassthroughConfig().create_stream_collector(
        model=model, custom_llm_provider="bedrock", endpoint=endpoint
    )
    _feed(
        collector,
        _mistral_delta_chunk({"role": "assistant", "content": ""})
        + _mistral_delta_chunk({})
        + _mistral_delta_chunk(
            {
                "tool_calls": [
                    {
                        "id": "iNM5gzMlb",
                        "index": 0,
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    }
                ]
            }
        )
        + _mistral_delta_chunk(
            {
                "tool_calls": [
                    {
                        "id": "srmxWy2tj",
                        "index": 1,
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
                    }
                ]
            },
            "tool_calls",
            **{"amazon-bedrock-invocationMetrics": {"inputTokenCount": 79, "outputTokenCount": 23}},
        ),
    )

    response: Final = collector.build_logged_response(_stream_logging_obj(endpoint, model=model))

    assert isinstance(response, ModelResponse)
    assert [
        (call.id, call.function.name, json.loads(call.function.arguments))
        for call in response.choices[0].message.tool_calls or ()
    ] == [("iNM5gzMlb", "get_weather", {"city": "Paris"}), ("srmxWy2tj", "get_weather", {"city": "Tokyo"})]
    assert response.choices[0].finish_reason == "tool_calls"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (79, 23)


def test_stream_collector_logs_nothing_for_an_unrecognized_endpoint():
    collector = BedrockPassthroughConfig().create_stream_collector(
        model=CONVERSE_MODEL, custom_llm_provider="bedrock", endpoint=f"/model/{CONVERSE_MODEL}/rerank"
    )
    collector.add(_event_frame("messageStart", {"role": "assistant"}))

    assert collector.build_logged_response(_converse_stream_logging_obj()) is None


CONVERSE_BODY = {"messages": [{"role": "user", "content": [{"text": "hi"}]}]}
INVOKE_BODY = {
    "anthropic_version": "bedrock-2023-05-31",
    "max_tokens": 8,
    "messages": [{"role": "user", "content": "hi"}],
}
DEPLOYMENT_GUARDRAIL: Final[Mapping[str, str]] = {
    "guardrailIdentifier": "deployment-guardrail",
    "guardrailVersion": "3",
    "trace": "enabled",
    "streamProcessingMode": "sync",
}
DEPLOYMENT_INVOKE_GUARDRAIL_HEADERS: Final[Mapping[str, str]] = {
    "x-amzn-bedrock-guardrailidentifier": "deployment-guardrail",
    "x-amzn-bedrock-guardrailversion": "3",
    "x-amzn-bedrock-trace": "ENABLED",
}
CALLER_GUARDRAIL: Final[Mapping[str, str]] = {
    "guardrailIdentifier": "caller-guardrail",
    "guardrailVersion": "9",
    "trace": "disabled",
}
CALLER_INVOKE_GUARDRAIL_HEADERS: Final[Mapping[str, str]] = {
    "x-pass-X-Amzn-Bedrock-GuardrailIdentifier": "caller-guardrail",
    "x-pass-X-Amzn-Bedrock-GuardrailVersion": "9",
    "x-pass-X-Amzn-Bedrock-Trace": "DISABLED",
}


async def _sent_passthrough_request(
    action: str,
    body: dict[str, object],
    deployment_params: Mapping[str, object] = MappingProxyType({}),
    **kwargs: object,
) -> httpx.Request:
    requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"ok": True}, request=request)

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "bedrock-pt",
                "litellm_params": {
                    "model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
                    "aws_access_key_id": "AKIAROUTERKEY",
                    "aws_secret_access_key": "router-secret",
                    "aws_region_name": "us-west-2",
                    **deployment_params,
                },
            }
        ]
    )
    await router.allm_passthrough_route(
        model="bedrock-pt",
        method="POST",
        endpoint=f"/model/bedrock-pt/{action}",
        data=body,
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
        **kwargs,
    )
    return requests[0]


def _signed_header_names(request: httpx.Request) -> frozenset[str]:
    return frozenset(request.headers["authorization"].split("SignedHeaders=")[1].split(",")[0].split(";"))


def _invoke_guardrail_headers(request: httpx.Request) -> dict[str, str]:
    return {
        name: value
        for name, value in request.headers.items()
        if name.lower().startswith("x-amzn-bedrock-guardrail") or name.lower() == "x-amzn-bedrock-trace"
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "sent_guardrail"),
    [
        ("converse", {"guardrailIdentifier": "deployment-guardrail", "guardrailVersion": "3", "trace": "enabled"}),
        ("converse-stream", DEPLOYMENT_GUARDRAIL),
        ("converse/", {"guardrailIdentifier": "deployment-guardrail", "guardrailVersion": "3", "trace": "enabled"}),
    ],
)
async def test_converse_passthrough_sends_the_deployment_guardrail_in_the_body(
    action: str, sent_guardrail: Mapping[str, str]
) -> None:
    request: Final = await _sent_passthrough_request(
        action, CONVERSE_BODY, deployment_params={"guardrailConfig": DEPLOYMENT_GUARDRAIL}
    )

    assert json.loads(request.content) == {**CONVERSE_BODY, "guardrailConfig": sent_guardrail}
    assert _invoke_guardrail_headers(request) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["invoke", "invoke-with-response-stream"])
async def test_invoke_passthrough_sends_the_deployment_guardrail_as_signed_headers(action: str) -> None:
    request: Final = await _sent_passthrough_request(
        action, INVOKE_BODY, deployment_params={"guardrailConfig": DEPLOYMENT_GUARDRAIL}
    )

    assert _invoke_guardrail_headers(request) == DEPLOYMENT_INVOKE_GUARDRAIL_HEADERS
    assert set(DEPLOYMENT_INVOKE_GUARDRAIL_HEADERS) <= _signed_header_names(request)
    assert json.loads(request.content) == INVOKE_BODY


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "caller_guardrail"),
    [("converse", CALLER_GUARDRAIL), ("converse-stream", {**CALLER_GUARDRAIL, "streamProcessingMode": "async"})],
)
async def test_deployment_guardrail_replaces_the_caller_converse_guardrail(
    action: str, caller_guardrail: Mapping[str, str]
) -> None:
    request: Final = await _sent_passthrough_request(
        action,
        {**CONVERSE_BODY, "guardrailConfig": caller_guardrail},
        deployment_params={"guardrailConfig": {"guardrailIdentifier": "deployment-guardrail"}},
    )

    assert json.loads(request.content) == {
        **CONVERSE_BODY,
        "guardrailConfig": {"guardrailIdentifier": "deployment-guardrail"},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["invoke", "invoke-with-response-stream"])
async def test_deployment_guardrail_replaces_every_invoke_guardrail_header_the_caller_sent(action: str) -> None:
    request: Final = await _sent_passthrough_request(
        action,
        INVOKE_BODY,
        deployment_params={"guardrailConfig": {"guardrailIdentifier": "deployment-guardrail"}},
        request_headers=CALLER_INVOKE_GUARDRAIL_HEADERS,
    )

    assert _invoke_guardrail_headers(request) == {"x-amzn-bedrock-guardrailidentifier": "deployment-guardrail"}
    assert json.loads(request.content) == INVOKE_BODY


@pytest.mark.asyncio
async def test_passthrough_without_a_deployment_guardrail_sends_the_caller_guardrail_as_is() -> None:
    caller_body: Final = {**CONVERSE_BODY, "guardrailConfig": CALLER_GUARDRAIL}

    converse: Final = await _sent_passthrough_request("converse", caller_body)
    invoke: Final = await _sent_passthrough_request(
        "invoke", INVOKE_BODY, request_headers=CALLER_INVOKE_GUARDRAIL_HEADERS
    )

    assert json.loads(converse.content) == caller_body
    assert _invoke_guardrail_headers(invoke) == {
        "x-amzn-bedrock-guardrailidentifier": "caller-guardrail",
        "x-amzn-bedrock-guardrailversion": "9",
        "x-amzn-bedrock-trace": "DISABLED",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["invoke", "invoke-with-response-stream"])
@pytest.mark.parametrize("guardrail_config", ["deployment-guardrail", {"guardrailVersion": "3"}])
async def test_invoke_passthrough_refuses_a_deployment_guardrail_it_cannot_send(
    action: str, guardrail_config: object
) -> None:
    with pytest.raises(BedrockError, match="guardrailConfig") as rejected:
        await _sent_passthrough_request(action, INVOKE_BODY, deployment_params={"guardrailConfig": guardrail_config})

    assert rejected.value.status_code == 400


@pytest.mark.asyncio
async def test_converse_passthrough_forwards_a_non_object_deployment_guardrail_unchanged() -> None:
    request: Final = await _sent_passthrough_request(
        "converse", CONVERSE_BODY, deployment_params={"guardrailConfig": "deployment-guardrail"}
    )

    assert json.loads(request.content) == {**CONVERSE_BODY, "guardrailConfig": "deployment-guardrail"}


@pytest.mark.asyncio
async def test_passthrough_leaves_actions_without_a_guardrail_field_as_sent() -> None:
    count_tokens_body: Final = {"input": {"converse": CONVERSE_BODY}}

    request: Final = await _sent_passthrough_request(
        "count-tokens", count_tokens_body, deployment_params={"guardrailConfig": DEPLOYMENT_GUARDRAIL}
    )

    assert json.loads(request.content) == count_tokens_body
    assert _invoke_guardrail_headers(request) == {}


def _logged_converse_reply_cost(deployment_model: str) -> float:
    endpoint: Final = f"/model/{CONVERSE_MODEL}/converse"
    reply: Final = httpx.Response(
        200,
        json={
            "output": {"message": {"role": "assistant", "content": [{"text": "pong"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 25, "outputTokens": 12, "totalTokens": 37},
        },
    )
    logged: Final = BedrockPassthroughConfig().logging_non_streaming_response(
        model=deployment_model,
        custom_llm_provider="bedrock",
        httpx_response=reply,
        request_data={},
        logging_obj=_stream_logging_obj(endpoint),
        endpoint=endpoint,
    )
    return litellm.completion_cost(model=f"bedrock/{CONVERSE_MODEL}", completion_response=logged)


@pytest.mark.parametrize("route", ["invoke/", "converse/"])
def test_converse_reply_on_a_route_pinned_deployment_is_priced_like_an_unpinned_one(route: str) -> None:
    pinned_cost: Final = _logged_converse_reply_cost(f"{route}{CONVERSE_MODEL}")

    assert pinned_cost > 0
    assert pinned_cost == pytest.approx(_logged_converse_reply_cost(CONVERSE_MODEL))


APP_PROFILE_ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
APP_PROFILE_ARN_NAMED_LIKE_A_PROVIDER = (
    "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/nova2kq1zz9x"
)
BASE_MODEL_PARAMS: Final[dict[str, object]] = {"metadata": {"model_info": {"base_model": f"bedrock/{CONVERSE_MODEL}"}}}


def _logged_invoke_reply_cost(deployment_model: str, litellm_params: dict[str, object]) -> float:
    endpoint: Final = f"/model/{deployment_model}/invoke"
    reply: Final = httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude",
            "content": [{"type": "text", "text": "pong"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 25, "output_tokens": 12},
        },
    )
    logging_obj: Final = _stream_logging_obj(endpoint)
    logging_obj.update_environment_variables(litellm_params=litellm_params, optional_params={})
    logged: Final = BedrockPassthroughConfig().logging_non_streaming_response(
        model=deployment_model,
        custom_llm_provider="bedrock",
        httpx_response=reply,
        request_data={},
        logging_obj=logging_obj,
        endpoint=endpoint,
    )
    return litellm.completion_cost(model=f"bedrock/{CONVERSE_MODEL}", completion_response=logged)


@pytest.mark.parametrize("profile_arn", [APP_PROFILE_ARN, APP_PROFILE_ARN_NAMED_LIKE_A_PROVIDER])
@pytest.mark.parametrize("route", ["", "invoke/"])
def test_invoke_reply_on_an_app_profile_deployment_is_priced_by_its_base_model(route: str, profile_arn: str) -> None:
    profile_cost: Final = _logged_invoke_reply_cost(f"{route}{profile_arn}", BASE_MODEL_PARAMS)

    assert profile_cost > 0
    assert profile_cost == pytest.approx(_logged_invoke_reply_cost(f"invoke/{CONVERSE_MODEL}", {}))


async def _relayed_invoke_stream_cost(deployment_model: str, litellm_params: dict[str, object]) -> object:
    callback: Final = _CaptureAsyncSuccessCallback()
    endpoint: Final = f"/model/{deployment_model}/invoke-with-response-stream"
    logging_obj: Final = _stream_logging_obj(endpoint, [callback], model=deployment_model)
    logging_obj.update_environment_variables(litellm_params=litellm_params, optional_params={})
    stream: Final = _invoke_text_stream(["po", "ng"])

    async def provider_reply() -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/vnd.amazon.eventstream"},
            content=stream,
            request=httpx.Request("POST", f"https://bedrock-runtime.us-east-1.amazonaws.com{endpoint}"),
        )

    relay: Final = AsyncPassthroughStreamingResponse(
        response=provider_reply(), litellm_logging_obj=logging_obj, provider_config=BedrockPassthroughConfig()
    )

    assert b"".join([chunk async for chunk in relay]) == stream
    assert await relay.wait_for_spend_flush() is True
    assert callback.kwargs is not None
    return callback.kwargs["response_cost"]


@pytest.mark.asyncio
@pytest.mark.parametrize("profile_arn", [APP_PROFILE_ARN, APP_PROFILE_ARN_NAMED_LIKE_A_PROVIDER])
async def test_invoke_stream_on_an_app_profile_deployment_is_priced_by_its_base_model(profile_arn: str) -> None:
    profile_cost: Final = await _relayed_invoke_stream_cost(profile_arn, BASE_MODEL_PARAMS)

    assert isinstance(profile_cost, float)
    assert profile_cost > 0
    assert profile_cost == pytest.approx(await _relayed_invoke_stream_cost(CONVERSE_MODEL, {}))


@pytest.mark.asyncio
async def test_invoke_stream_on_an_app_profile_without_base_model_relays_and_names_the_setting(
    caplog: pytest.LogCaptureFixture,
) -> None:
    endpoint: Final = f"/model/{APP_PROFILE_ARN}/invoke-with-response-stream"
    stream: Final = _invoke_text_stream(["po", "ng"])

    async def provider_reply() -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/vnd.amazon.eventstream"},
            content=stream,
            request=httpx.Request("POST", f"https://bedrock-runtime.us-east-1.amazonaws.com{endpoint}"),
        )

    relay: Final = AsyncPassthroughStreamingResponse(
        response=provider_reply(),
        litellm_logging_obj=_stream_logging_obj(endpoint, model=APP_PROFILE_ARN),
        provider_config=BedrockPassthroughConfig(),
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        assert b"".join([chunk async for chunk in relay]) == stream
        await relay.wait_for_spend_flush()

    assert APP_PROFILE_ARN in caplog.text
    assert "model_info.base_model" in caplog.text


CHAT_BODY_INVOKE_MODELS: Final = ("qwen.qwen3-32b-v1:0", "mistral.mistral-large-3-675b-instruct")
CHAT_BODY_PROMPT_TOKENS: Final = 21
CHAT_BODY_COMPLETION_TOKENS: Final = 9
CHAT_BODY_USAGE: Final = MappingProxyType(
    {
        "prompt_tokens": CHAT_BODY_PROMPT_TOKENS,
        "completion_tokens": CHAT_BODY_COMPLETION_TOKENS,
        "total_tokens": CHAT_BODY_PROMPT_TOKENS + CHAT_BODY_COMPLETION_TOKENS,
    }
)


def _chat_body_chunk(model: str, choices: list[dict[str, object]], usage: Mapping[str, int] | None = None) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model,
        "choices": choices,
        **({"usage": dict(usage)} if usage else {}),
    }


def _chat_body_invoke_stream(model: str) -> bytes:
    return b"".join(
        _invoke_chunk(_chat_body_chunk(model, choices, usage))
        for choices, usage in (
            ([{"index": 0, "delta": {"role": "assistant", "content": "Sunny "}, "finish_reason": None}], None),
            ([{"index": 0, "delta": {"content": "in Paris"}, "finish_reason": None}], None),
            ([{"index": 0, "delta": {}, "finish_reason": "stop"}], None),
            ([], CHAT_BODY_USAGE),
        )
    )


def _assert_logged_as_bedrock_returned(model: str, logged: object) -> None:
    assert isinstance(logged, ModelResponse)
    assert logged.choices[0].message.content == "Sunny in Paris"
    assert (logged.usage.prompt_tokens, logged.usage.completion_tokens) == (
        CHAT_BODY_PROMPT_TOKENS,
        CHAT_BODY_COMPLETION_TOKENS,
    )
    assert litellm.completion_cost(model=f"bedrock/{model}", completion_response=logged) == pytest.approx(
        sum(
            litellm.cost_per_token(
                model=f"bedrock/{model}",
                prompt_tokens=CHAT_BODY_PROMPT_TOKENS,
                completion_tokens=CHAT_BODY_COMPLETION_TOKENS,
            )
        )
    )


@pytest.mark.parametrize("model", CHAT_BODY_INVOKE_MODELS)
def test_invoke_chat_body_reply_is_logged_with_the_usage_and_content_bedrock_returned(model: str) -> None:
    endpoint: Final = f"/model/{model}/invoke"
    reply: Final = httpx.Response(
        200,
        json={
            **_chat_body_chunk(model, [], CHAT_BODY_USAGE),
            "object": "chat.completion",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "Sunny in Paris"}, "finish_reason": "stop"}
            ],
        },
        request=httpx.Request("POST", f"https://bedrock-runtime.us-east-1.amazonaws.com{endpoint}"),
    )

    logged: Final = BedrockPassthroughConfig().logging_non_streaming_response(
        model=model,
        custom_llm_provider="bedrock",
        httpx_response=reply,
        request_data={"messages": [{"role": "user", "content": "weather in Paris"}]},
        logging_obj=_stream_logging_obj(endpoint, model=model),
        endpoint=endpoint,
    )

    _assert_logged_as_bedrock_returned(model, logged)


@pytest.mark.parametrize("model", [*CHAT_BODY_INVOKE_MODELS, "moonshot.kimi-k2-thinking"])
def test_invoke_chat_body_stream_is_logged_with_the_usage_and_content_bedrock_returned(model: str) -> None:
    endpoint: Final = f"/model/{model}/invoke-with-response-stream"
    collector: Final = BedrockPassthroughConfig().create_stream_collector(
        model=model, custom_llm_provider="bedrock", endpoint=endpoint
    )
    _feed(collector, _chat_body_invoke_stream(model), chunk_size=7)

    _assert_logged_as_bedrock_returned(
        model, collector.build_logged_response(_stream_logging_obj(endpoint, model=model))
    )


_STANDARD_LOGGING_OBJECT: Final = TypeAdapter(Mapping[str, object])
LLAMA3_8B: Final = "meta.llama3-8b-instruct-v1:0"
CONVERSE_REPLY: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "OK"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 1000, "outputTokens": 1000, "totalTokens": 2000},
}
LLAMA3_8B_INVOKE_REPLY: Final = {"generation": "OK", "prompt_token_count": 1000, "generation_token_count": 1000}


class _AwaitableSuccessCallback(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final[asyncio.Future[dict[str, object]]] = asyncio.get_running_loop().create_future()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        if not self.logged.done():
            self.logged.set_result(kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "reply"),
    [
        pytest.param("converse", httpx.Response(200, json=CONVERSE_REPLY), id="converse"),
        pytest.param("invoke", httpx.Response(200, json=LLAMA3_8B_INVOKE_REPLY), id="invoke"),
        pytest.param(
            "converse-stream",
            httpx.Response(
                200,
                content=_converse_text_stream(["OK"]),
                headers={"content-type": "application/vnd.amazon.eventstream"},
            ),
            id="converse-stream",
        ),
    ],
)
async def test_a_bedrock_passthrough_call_is_priced_for_the_aws_host_that_served_it(
    action: str, reply: httpx.Response, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    callback: Final = _AwaitableSuccessCallback()
    monkeypatch.setattr(litellm, "callbacks", [callback])
    served_hosts: Final[list[str]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        served_hosts.append(request.url.host)
        return reply

    response: Final = await litellm.allm_passthrough_route(
        model=f"bedrock/{LLAMA3_8B}",
        method="POST",
        endpoint=f"/model/{LLAMA3_8B}/{action}",
        json={"messages": [{"role": "user", "content": [{"text": "hi"}]}]},
        api_base="https://bedrock-runtime.eu-west-2.amazonaws.com",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-east-1",
    )
    if not isinstance(response, httpx.Response):
        _ = [chunk async for chunk in response]
        assert await response.wait_for_spend_flush()
    logged: Final = _STANDARD_LOGGING_OBJECT.validate_python(
        (await asyncio.wait_for(callback.logged, timeout=10))["standard_logging_object"]
    )
    price: Final = litellm.model_cost[f"bedrock/eu-west-2/{LLAMA3_8B}"]
    prompt_tokens: Final = logged["prompt_tokens"]
    completion_tokens: Final = logged["completion_tokens"]

    assert served_hosts == ["bedrock-runtime.eu-west-2.amazonaws.com"]
    assert isinstance(prompt_tokens, int) and isinstance(completion_tokens, int) and prompt_tokens > 0
    assert logged["response_cost"] == pytest.approx(
        prompt_tokens * price["input_cost_per_token"] + completion_tokens * price["output_cost_per_token"]
    )
