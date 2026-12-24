"""
Tests for Bedrock Converse API serviceTier support.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Final
from unittest.mock import MagicMock

import httpx
import openai
import pytest

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.types.llms.bedrock import ServiceTierBlock


def test_service_tier_in_config_blocks():
    """Test that serviceTier is included in get_config_blocks()."""
    config_blocks = AmazonConverseConfig.get_config_blocks()

    assert "serviceTier" in config_blocks
    assert config_blocks["serviceTier"] == ServiceTierBlock


def test_transform_request_with_service_tier():
    """Test that serviceTier is properly included in the transformed request."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Hello!"}]
    optional_params = {
        "serviceTier": {"type": "priority"},
    }

    result = config.transform_request(
        model="bedrock/converse/qwen.qwen3-235b-a22b-2507-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    # serviceTier should be a top-level parameter, not in additionalModelRequestFields
    assert "serviceTier" in result
    assert result["serviceTier"]["type"] == "priority"

    # Verify it's NOT in additionalModelRequestFields
    additional_fields = result.get("additionalModelRequestFields", {})
    assert "serviceTier" not in additional_fields
    assert "service_tier" not in additional_fields


def test_transform_request_with_default_tier():
    """Test serviceTier with default value."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Hello!"}]
    optional_params = {
        "serviceTier": {"type": "default"},
    }

    result = config.transform_request(
        model="bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "serviceTier" in result
    assert result["serviceTier"]["type"] == "default"


def test_transform_request_with_flex_tier():
    """Test serviceTier with flex value."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Hello!"}]
    optional_params = {
        "serviceTier": {"type": "flex"},
    }

    result = config.transform_request(
        model="bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "serviceTier" in result
    assert result["serviceTier"]["type"] == "flex"


def test_transform_request_without_service_tier():
    """Test that requests without serviceTier work correctly."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Hello!"}]
    optional_params = {}

    result = config.transform_request(
        model="bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    # serviceTier should not be present if not specified
    assert "serviceTier" not in result


def test_service_tier_with_other_config_blocks():
    """Test serviceTier works alongside other config blocks like performanceConfig."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Hello!"}]
    optional_params = {
        "serviceTier": {"type": "priority"},
        "performanceConfig": {"latency": "optimized"},
    }

    result = config.transform_request(
        model="bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    # Both should be top-level parameters
    assert "serviceTier" in result
    assert result["serviceTier"]["type"] == "priority"
    assert "performanceConfig" in result
    assert result["performanceConfig"]["latency"] == "optimized"


# Tests for OpenAI-compatible service_tier parameter translation


def test_service_tier_in_supported_openai_params():
    """Test that service_tier is in the list of supported OpenAI params."""
    config = AmazonConverseConfig()
    supported_params = config.get_supported_openai_params(model="anthropic.claude-3-sonnet-20240229-v1:0")
    assert "service_tier" in supported_params


def test_map_openai_service_tier_priority():
    """Test that OpenAI service_tier='priority' maps to Bedrock serviceTier."""
    config = AmazonConverseConfig()

    result = config.map_openai_params(
        non_default_params={"service_tier": "priority"},
        optional_params={},
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        drop_params=False,
    )

    assert "serviceTier" in result
    assert result["serviceTier"] == {"type": "priority"}


def test_map_openai_service_tier_default():
    """Test that OpenAI service_tier='default' maps to Bedrock serviceTier."""
    config = AmazonConverseConfig()

    result = config.map_openai_params(
        non_default_params={"service_tier": "default"},
        optional_params={},
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        drop_params=False,
    )

    assert "serviceTier" in result
    assert result["serviceTier"] == {"type": "default"}


def test_map_openai_service_tier_flex():
    """Test that OpenAI service_tier='flex' maps to Bedrock serviceTier."""
    config = AmazonConverseConfig()

    result = config.map_openai_params(
        non_default_params={"service_tier": "flex"},
        optional_params={},
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        drop_params=False,
    )

    assert "serviceTier" in result
    assert result["serviceTier"] == {"type": "flex"}


def test_map_openai_service_tier_auto_sends_no_tier():
    """`auto` picks no tier, so Bedrock gets no serviceTier and serves its own default."""
    config: Final = AmazonConverseConfig()

    result: Final = config.map_openai_params(
        non_default_params={"service_tier": "auto"},
        optional_params={},
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        drop_params=False,
    )

    assert "serviceTier" not in result


def test_map_openai_service_tier_none_sends_no_tier():
    config: Final = AmazonConverseConfig()

    result: Final = config.map_openai_params(
        non_default_params={"service_tier": None},
        optional_params={},
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        drop_params=False,
    )

    assert "serviceTier" not in result


def test_map_openai_service_tier_reserved_reaches_the_request():
    config: Final = AmazonConverseConfig()
    model: Final = "anthropic.claude-3-sonnet-20240229-v1:0"

    optional_params: Final = config.map_openai_params(
        non_default_params={"service_tier": "reserved"},
        optional_params={},
        model=model,
        drop_params=False,
    )
    request: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Hello!"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request["serviceTier"] == {"type": "reserved"}


def test_map_openai_service_tier_standard_only_maps_to_default():
    """`standard_only` is the Anthropic Messages value that means Bedrock's Standard tier."""
    config: Final = AmazonConverseConfig()

    result: Final = config.map_openai_params(
        non_default_params={"service_tier": "standard_only"},
        optional_params={},
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        drop_params=False,
    )

    assert result["serviceTier"] == {"type": "default"}


@pytest.mark.parametrize(
    ("value", "bedrock_tier"),
    [("standard", "default"), ("Standard_Only", "default"), ("Priority", "priority"), ("FLEX", "flex")],
)
def test_map_openai_service_tier_maps_standard_and_any_case_to_the_bedrock_tier(value: str, bedrock_tier: str):
    config: Final = AmazonConverseConfig()

    result: Final = config.map_openai_params(
        non_default_params={"service_tier": value},
        optional_params={},
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        drop_params=False,
    )

    assert result["serviceTier"] == {"type": bedrock_tier}


def test_map_openai_service_tier_auto_in_any_case_sends_no_tier():
    config: Final = AmazonConverseConfig()

    result: Final = config.map_openai_params(
        non_default_params={"service_tier": "AUTO"},
        optional_params={},
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        drop_params=False,
    )

    assert "serviceTier" not in result


@pytest.mark.parametrize("value", ["ultrafast", "fast", "scale", "", {"type": "priority"}, ["fast"], 1])
def test_map_openai_service_tier_unmapped_value_answers_400(value: object):
    config: Final = AmazonConverseConfig()
    optional_params: Final = dict[str, object]()

    with pytest.raises(litellm.utils.UnsupportedParamsError) as error:
        config.map_openai_params(
            non_default_params={"service_tier": value},
            optional_params=optional_params,
            model="anthropic.claude-3-sonnet-20240229-v1:0",
            drop_params=False,
        )

    assert error.value.status_code == 400
    assert "`drop_params: true` under `litellm_settings`" in str(error.value)
    assert f"service_tier={value!r}" in error.value.message
    assert "default, flex, priority, reserved" in error.value.message
    assert "drop_params" in error.value.message
    assert "serviceTier" not in optional_params


@pytest.mark.parametrize("value", ["ultrafast", {"type": "priority"}])
def test_map_openai_service_tier_unmapped_value_drops_under_request_drop_params(value: object):
    config: Final = AmazonConverseConfig()

    result: Final = config.map_openai_params(
        non_default_params={"service_tier": value},
        optional_params={},
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        drop_params=True,
    )

    assert "serviceTier" not in result


def test_map_openai_service_tier_unmapped_value_drops_under_global_drop_params(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "drop_params", True)
    config: Final = AmazonConverseConfig()

    result: Final = config.map_openai_params(
        non_default_params={"service_tier": "ultrafast"},
        optional_params={},
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        drop_params=False,
    )

    assert "serviceTier" not in result


@pytest.mark.parametrize(
    "model", ["bedrock/converse/us.openai.gpt-6-luna", "bedrock/converse/us.amazon.nova-2-lite-v1:0"]
)
def test_completion_refuses_unmapped_service_tier_before_calling_bedrock(model: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    client: Final = MagicMock(spec=HTTPHandler)

    with pytest.raises(litellm.BadRequestError) as error:
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Hello!"}],
            service_tier="ultrafast",
            aws_region_name="us-east-1",
            client=client,
        )

    assert error.value.status_code == 400
    assert "service_tier='ultrafast'" in error.value.message
    client.post.assert_not_called()


_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
}
_CONVERSE_RESPONSE_WITHOUT_TIER: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 1000, "outputTokens": 500, "totalTokens": 1500},
}


class _RequestedTierLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final = threading.Semaphore(0)
        self.requested_tiers: Final[list[object]] = []

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.requested_tiers.append(kwargs["standard_logging_object"]["model_parameters"].get("service_tier"))
        self.logged.release()


def _converse_cost(monkeypatch: pytest.MonkeyPatch, *, stream: bool, **request_params: object) -> float:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    sent_bodies: Final[list[dict[str, object]]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_CONVERSE_RESPONSE_WITHOUT_TIER)

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        response: Final = litellm.completion(
            model="bedrock/global.openai.gpt-6-astra",
            messages=[{"role": "user", "content": "Hello!"}],
            tools=[_WEATHER_TOOL],
            api_key="test-bearer",
            aws_region_name="us-east-1",
            client=HTTPHandler(client=transport),
            stream=stream,
            fake_stream=stream,
            **request_params,
        )
        result: Final = litellm.stream_chunk_builder(list(response)) if stream else response

    assert [body.get("serviceTier") for body in sent_bodies] == [None], "the request must reach Converse with no tier"
    return response.logging_obj.response_cost_calculator(result) if stream else response._hidden_params["response_cost"]


@pytest.mark.parametrize("stream", [False, True])
def test_completion_bills_a_dropped_service_tier_at_the_price_of_the_request_bedrock_served(
    stream: bool, monkeypatch: pytest.MonkeyPatch
):
    logger: Final = _RequestedTierLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    cost_without_tier: Final = _converse_cost(monkeypatch, stream=stream)
    cost_with_dropped_tier: Final = _converse_cost(
        monkeypatch, stream=stream, service_tier="ultrafast", drop_params=True
    )

    assert cost_without_tier > 0
    assert cost_with_dropped_tier == pytest.approx(cost_without_tier), (
        "service_tier='ultrafast' never reached Bedrock, so it must not change the price"
    )
    assert logger.logged.acquire(timeout=10) and logger.logged.acquire(timeout=10), "both calls must be logged"
    assert sorted(logger.requested_tiers, key=str) == [None, "ultrafast"], (
        "logs must still show the tier the caller asked for"
    )


def test_completion_bills_a_sent_service_tier_after_an_attempt_on_the_same_logging_object_dropped_one(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    sent_tiers: Final[list[object]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent_tiers.append(json.loads(request.content).get("serviceTier"))
        return httpx.Response(200, json=_CONVERSE_RESPONSE_WITHOUT_TIER)

    def complete(model: str, **request_params: object):
        with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
            return litellm.completion(
                model=model,
                messages=[{"role": "user", "content": "Hello!"}],
                tools=[_WEATHER_TOOL],
                api_key="test-bearer",
                aws_region_name="us-east-1",
                client=HTTPHandler(client=transport),
                **request_params,
            )

    dropped_attempt: Final = complete(
        "bedrock/global.openai.gpt-6-astra", service_tier="ultrafast", drop_params=True, stream=True, fake_stream=True
    )
    list(dropped_attempt)
    priority_cost: Final = complete("bedrock/us.amazon.nova-2-lite-v1:0", service_tier="priority")._hidden_params[
        "response_cost"
    ]
    priority_cost_on_reused_logging_object: Final = complete(
        "bedrock/us.amazon.nova-2-lite-v1:0", service_tier="priority", litellm_logging_obj=dropped_attempt.logging_obj
    )._hidden_params["response_cost"]

    assert sent_tiers == [None, {"type": "priority"}, {"type": "priority"}]
    assert priority_cost_on_reused_logging_object == pytest.approx(priority_cost), (
        "a tier that reached Bedrock must be billed even when an earlier attempt dropped one"
    )


_CONVERSE_ULTRAFAST_RESPONSE: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "{}"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    "serviceTier": {"type": "ultrafast"},
}


@pytest.mark.parametrize(
    "converse_only_params",
    [{"tools": [_WEATHER_TOOL]}, {"response_format": {"type": "json_object"}}],
    ids=["tools", "json_object"],
)
@pytest.mark.parametrize("drop_params", [True, False])
@pytest.mark.parametrize(
    ("requested_model", "deployment_params"),
    [
        ("bedrock/global.openai.gpt-6.2-astra", {}),
        ("bedrock/arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.openai.gpt-6.2-astra", {}),
        (
            "bedrock/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
            {"base_model": "global.openai.gpt-6.2-astra"},
        ),
    ],
    ids=["profile_id", "profile_arn", "application_profile_arn_with_base_model"],
)
def test_completion_sends_ultrafast_on_converse_for_a_model_converse_serves_it_on(
    converse_only_params: dict[str, object],
    drop_params: bool,
    requested_model: str,
    deployment_params: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-access-key")
    model: Final = "global.openai.gpt-6.2-astra"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {**litellm.model_cost[model], "bedrock_supports_converse_ultrafast_service_tier": True},
    )
    client: Final = MagicMock(spec=HTTPHandler)
    client.post.return_value = httpx.Response(
        200, json=_CONVERSE_ULTRAFAST_RESPONSE, request=httpx.Request("POST", "https://bedrock.test/converse")
    )

    response: Final = litellm.completion(
        model=requested_model,
        messages=[{"role": "user", "content": "What is the weather in Paris? Answer in json."}],
        service_tier="ultrafast",
        drop_params=drop_params,
        aws_region_name="us-east-1",
        client=client,
        **converse_only_params,
        **deployment_params,
    )

    assert response.service_tier == "ultrafast"
    request: Final = client.post.call_args.kwargs
    assert json.loads(request["data"])["serviceTier"] == {"type": "ultrafast"}


def test_completion_bills_the_requested_service_tier_when_a_bedrock_attempt_sharing_the_logging_object_dropped_it(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    openai_request_sent: Final = threading.Event()
    bedrock_request_sent: Final = threading.Event()
    bedrock_attempt_started: Final = threading.Event()
    bedrock_headers: Final[list[httpx.Headers]] = []

    def openai_respond(request: httpx.Request) -> httpx.Response:
        openai_request_sent.set()
        assert bedrock_request_sent.wait(timeout=10), "the Bedrock attempt must be sent while this one is in flight"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-5",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
            },
        )

    def bedrock_respond(request: httpx.Request) -> httpx.Response:
        bedrock_headers.append(request.headers)
        bedrock_request_sent.set()
        return httpx.Response(
            200,
            json={
                "inputTextTokenCount": 1000,
                "results": [{"tokenCount": 500, "outputText": "hi", "completionReason": "FINISH"}],
            },
        )

    def openai_priority_cost(**request_params: object) -> float:
        with httpx.Client(transport=httpx.MockTransport(openai_respond)) as transport:
            return litellm.completion(
                model="openai/gpt-5",
                messages=[{"role": "user", "content": "Hello!"}],
                service_tier="priority",
                client=openai.OpenAI(api_key="test-key", http_client=transport),
                **request_params,
            )._hidden_params["response_cost"]

    bedrock_request_sent.set()
    priority_cost: Final = openai_priority_cost()
    bedrock_request_sent.clear()
    openai_request_sent.clear()

    class LoggingThatRecordsOnceTheWinnerIsInFlight(Logging):
        def record_service_tier_dropped_before_sending(self) -> None:
            bedrock_attempt_started.set()
            assert openai_request_sent.wait(timeout=10), "the winning attempt must be in flight first"
            super().record_service_tier_dropped_before_sending()

    shared_logging: Final = LoggingThatRecordsOnceTheWinnerIsInFlight(
        model="openai/gpt-5",
        messages=[{"role": "user", "content": "Hello!"}],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="shared-call",
        function_id="shared-function",
    )

    def bedrock_attempt_that_drops_the_tier() -> None:
        with httpx.Client(transport=httpx.MockTransport(bedrock_respond)) as transport:
            litellm.completion(
                model="bedrock/amazon.titan-text-express-v1",
                messages=[{"role": "user", "content": "Hello!"}],
                service_tier="priority",
                drop_params=True,
                api_key="test-bearer",
                aws_region_name="us-east-1",
                client=HTTPHandler(client=transport),
                litellm_logging_obj=shared_logging,
            )

    with ThreadPoolExecutor(max_workers=1) as pool:
        loser: Final = pool.submit(bedrock_attempt_that_drops_the_tier)
        assert bedrock_attempt_started.wait(timeout=10), "the Bedrock attempt must start before the winner"
        cost_beside_a_dropping_bedrock_attempt: Final = openai_priority_cost(litellm_logging_obj=shared_logging)
        loser.result(timeout=10)

    assert len(bedrock_headers) == 1 and "x-amzn-bedrock-service-tier" not in bedrock_headers[0]
    assert priority_cost > 0
    assert cost_beside_a_dropping_bedrock_attempt == pytest.approx(priority_cost), (
        "the deployment that answered was sent service_tier='priority', so another deployment dropping it "
        "must not change the price"
    )


# Tests for service_tier in response


def test_transform_response_with_service_tier():
    """Test that serviceTier from Bedrock response is mapped to service_tier in OpenAI format."""
    from unittest.mock import Mock

    import httpx

    from litellm.types.utils import ModelResponse

    config = AmazonConverseConfig()

    # Mock Bedrock response with serviceTier
    mock_response_data = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": "Hello! How can I assist you today?"}],
            }
        },
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 20,
            "totalTokens": 30,
        },
        "serviceTier": {"type": "priority"},  # This should be mapped to service_tier
    }

    mock_response = Mock(spec=httpx.Response)
    mock_response.json.return_value = mock_response_data
    mock_response.text = json.dumps(mock_response_data)

    model_response = ModelResponse()
    messages = [{"role": "user", "content": "Hello"}]

    result = config.transform_response(
        model="bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
        raw_response=mock_response,
        model_response=model_response,
        logging_obj=None,
        request_data={},
        messages=messages,
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    # Verify service_tier is present in the response
    assert hasattr(result, "service_tier")
    assert result.service_tier == "priority"


def test_transform_response_with_service_tier_default():
    """Test that serviceTier='default' is correctly mapped."""
    from unittest.mock import Mock

    import httpx

    from litellm.types.utils import ModelResponse

    config = AmazonConverseConfig()

    mock_response_data = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": "Response text"}],
            }
        },
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 20,
            "totalTokens": 30,
        },
        "serviceTier": {"type": "default"},
    }

    mock_response = Mock(spec=httpx.Response)
    mock_response.json.return_value = mock_response_data
    mock_response.text = json.dumps(mock_response_data)

    model_response = ModelResponse()
    messages = [{"role": "user", "content": "Hello"}]

    result = config.transform_response(
        model="bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
        raw_response=mock_response,
        model_response=model_response,
        logging_obj=None,
        request_data={},
        messages=messages,
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert hasattr(result, "service_tier")
    assert result.service_tier == "default"


def test_transform_response_with_service_tier_flex():
    """Test that serviceTier='flex' is correctly mapped."""
    from unittest.mock import Mock

    import httpx

    from litellm.types.utils import ModelResponse

    config = AmazonConverseConfig()

    mock_response_data = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": "Response text"}],
            }
        },
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 20,
            "totalTokens": 30,
        },
        "serviceTier": {"type": "flex"},
    }

    mock_response = Mock(spec=httpx.Response)
    mock_response.json.return_value = mock_response_data
    mock_response.text = json.dumps(mock_response_data)

    model_response = ModelResponse()
    messages = [{"role": "user", "content": "Hello"}]

    result = config.transform_response(
        model="bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
        raw_response=mock_response,
        model_response=model_response,
        logging_obj=None,
        request_data={},
        messages=messages,
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert hasattr(result, "service_tier")
    assert result.service_tier == "flex"


def test_transform_response_without_service_tier():
    """Test that responses without serviceTier don't have service_tier attribute."""
    from unittest.mock import Mock

    import httpx

    from litellm.types.utils import ModelResponse

    config = AmazonConverseConfig()

    # Mock Bedrock response WITHOUT serviceTier
    mock_response_data = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": "Hello! How can I assist you today?"}],
            }
        },
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 20,
            "totalTokens": 30,
        },
        # No serviceTier field
    }

    mock_response = Mock(spec=httpx.Response)
    mock_response.json.return_value = mock_response_data
    mock_response.text = json.dumps(mock_response_data)

    model_response = ModelResponse()
    messages = [{"role": "user", "content": "Hello"}]

    result = config.transform_response(
        model="bedrock/converse/anthropic.claude-3-sonnet-20240229-v1:0",
        raw_response=mock_response,
        model_response=model_response,
        logging_obj=None,
        request_data={},
        messages=messages,
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    # service_tier should not be present if not in Bedrock response
    assert not hasattr(result, "service_tier")
