"""
Tests for Manus Responses API transformation

Tests the ManusResponsesAPIConfig class that handles Manus-specific
transformations for the Responses API.

Source: litellm/llms/manus/responses/transformation.py
"""

import traceback
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.manus.responses.transformation import ManusResponsesAPIConfig
from litellm.llms.openai.common_utils import OpenAIError
from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams


def test_extract_agent_profile():
    """Test that agent profile is correctly extracted from model name"""
    config = ManusResponsesAPIConfig()

    assert config._extract_agent_profile("manus/manus-1.6") == "manus-1.6"
    assert config._extract_agent_profile("manus/manus-1.6-lite") == "manus-1.6-lite"
    assert config._extract_agent_profile("manus/manus-1.6-max") == "manus-1.6-max"


def test_transform_responses_api_request_adds_manus_params():
    """Test that transform_responses_api_request adds task_mode and agent_profile"""
    config = ManusResponsesAPIConfig()

    input_param = [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "What's the color of the sky?",
                }
            ],
        }
    ]

    optional_params = ResponsesAPIOptionalRequestParams()
    litellm_params = GenericLiteLLMParams()
    headers = {}

    result = config.transform_responses_api_request(
        model="manus/manus-1.6",
        input=input_param,
        response_api_optional_request_params=dict(optional_params),
        litellm_params=litellm_params,
        headers=headers,
    )

    assert result["task_mode"] == "agent"
    assert result["agent_profile"] == "manus-1.6"
    assert "input" in result
    assert "model" in result


def test_get_response_request_encodes_response_id():
    """Test response IDs are encoded before being appended to Manus URLs."""
    config = ManusResponsesAPIConfig()

    url, params = config.transform_get_response_api_request(
        response_id="../../files?x=1#frag",
        api_base="https://api.manus.im/v1/responses",
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert url == "https://api.manus.im/v1/responses/..%2F..%2Ffiles%3Fx%3D1%23frag"
    assert params == {}


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(
            lambda reply, logging_obj: ManusResponsesAPIConfig().transform_response_api_response(
                model="manus-1.6", raw_response=reply, logging_obj=logging_obj
            ),
            id="create",
        ),
        pytest.param(
            lambda reply, logging_obj: ManusResponsesAPIConfig().transform_get_response_api_response(
                raw_response=reply, logging_obj=logging_obj
            ),
            id="get",
        ),
    ],
)
def test_a_truncated_success_body_raises_without_echoing_the_reply(
    transform: Callable[[httpx.Response, Logging], object],
) -> None:
    reply: Final = httpx.Response(
        200,
        content=b'{"id": "resp_1", "output": [{"content": "CANARY-REPLY-TEXT',
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )
    logging_obj: Final = Logging(
        model="manus-1.6",
        messages=[],
        stream=False,
        call_type="responses",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="manus-unparseable",
        function_id="manus-unparseable",
    )

    with pytest.raises(OpenAIError) as raised:
        transform(reply, logging_obj)

    assert raised.value.status_code == 200
    assert "200 response could not be parsed" in str(raised.value)
    assert "CANARY-REPLY-TEXT" not in str(raised.value)
    assert "CANARY-REPLY-TEXT" not in "".join(traceback.format_exception(raised.value))
