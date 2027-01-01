"""Bedrock Runtime Chat Completions: the default for GPT 5.6 and newer, ``bedrock/chat_completions/<model>`` for the rest."""

import json
import logging
import re
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Final

import httpx
import pytest
from pydantic import BaseModel

import litellm
from litellm.llms.bedrock.chat.chat_completions.transformation import (
    AmazonBedrockRuntimeChatCompletionsConfig,
    BedrockRuntimeChatCompletionsStreamingHandler,
    ReasoningTagSplitter,
    chat_completions_reasoning_efforts_refused_for,
    split_reasoning_tag,
    with_max_completion_tokens,
)
from litellm.llms.bedrock.common_utils import (
    BEDROCK_CONVERSE_ONLY_REQUEST_KEYS,
    BedrockError,
    BedrockModelInfo,
    bedrock_request_bridges_to_responses,
    bedrock_request_needs_converse,
    bedrock_route_for_request,
    bedrock_runtime_chat_completions_is_default,
    get_bedrock_chat_config,
    is_bedrock_responses_project_access_denial,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

APPLICATION_INFERENCE_PROFILE_ARN = "arn:aws:bedrock:us-west-2:123412341234:application-inference-profile/a1b2c3"


@pytest.fixture
def local_cost_map(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


@pytest.mark.parametrize(
    "model",
    [
        "chat_completions/us.xai.grok-4.6",
        "chat_completions/global.xai.grok-4.6",
        "chat_completions/us-gov.xai.grok-4.6",
        "bedrock/chat_completions/us.xai.grok-4.6",
    ],
)
def test_chat_completions_prefix_opts_grok_into_the_native_route(local_cost_map, model):
    assert BedrockModelInfo.get_bedrock_route(model) == "chat_completions"
    assert isinstance(get_bedrock_chat_config(model), AmazonBedrockRuntimeChatCompletionsConfig)


def test_explicit_converse_prefix_still_uses_converse(local_cost_map):
    assert BedrockModelInfo.get_bedrock_route("bedrock/converse/us.xai.grok-4.6") == "converse"
    assert BedrockModelInfo.get_bedrock_route("converse/us.xai.grok-4.6") == "converse"


def test_claude_stays_on_converse(local_cost_map):
    assert BedrockModelInfo.get_bedrock_route("us.anthropic.claude-3-sonnet-20240229-v1:0") == "converse"


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/openai.gpt-oss-20b-1:0",
        "openai.gpt-oss-120b-1:0",
        "global.openai.gpt-5.5",
        "bedrock/us.openai.gpt-5.4",
        "bedrock/us-gov-west-1/openai.gpt-oss-20b-1:0",
        "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.openai.gpt-6-astra",
        "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc123xyz",
    ],
)
def test_models_without_the_prefix_stay_on_converse(local_cost_map, model):
    assert BedrockModelInfo.get_bedrock_route(model) == "converse"
    assert BedrockModelInfo.get_bedrock_route(model, {}) == "converse"
    assert isinstance(get_bedrock_chat_config(model), litellm.AmazonConverseConfig)


def test_cost_map_row_listing_chat_completions_leaves_the_default_route_alone(monkeypatch):
    entry = {
        "litellm_provider": "bedrock_converse",
        "supported_endpoints": ["/v1/chat/completions", "/v1/responses"],
        "supports_bedrock_runtime_chat_completions_tools_with_reasoning": True,
        "supports_bedrock_runtime_chat_completions_response_format": True,
    }
    monkeypatch.setattr(litellm, "model_cost", {"openai.gpt-oss-20b-1:0": entry})
    assert BedrockModelInfo.get_bedrock_route("bedrock/openai.gpt-oss-20b-1:0", {}) == "converse"
    assert (
        BedrockModelInfo.get_bedrock_route("bedrock/chat_completions/openai.gpt-oss-20b-1:0", {}) == "chat_completions"
    )


@pytest.mark.parametrize(
    "model, supported_endpoints, expected_route",
    [
        ("global.openai.gpt-5.5", ["/v1/chat/completions", "/v1/responses"], "converse"),
        ("us.openai.gpt-5.6-sol", ["/v1/chat/completions", "/v1/responses"], "chat_completions"),
        ("us.openai.gpt-5.6-sol", ["/v1/responses"], "converse"),
        ("global.openai.gpt-6-sol", ["/v1/chat/completions", "/v1/responses"], "chat_completions"),
        ("global.openai.gpt-6-sol", ["/v1/responses"], "converse"),
        ("global.openai.gpt-6-sol", [], "converse"),
        ("us.openai.gpt-6.1-sol", ["/v1/chat/completions"], "chat_completions"),
        ("global.openai.gpt-10-sol", ["/v1/chat/completions"], "chat_completions"),
        ("openai.gpt-oss-120b-1:0", ["/v1/chat/completions"], "converse"),
        ("us.xai.grok-4.6", ["/v1/chat/completions"], "chat_completions"),
        ("global.xai.grok-4.7", ["/v1/chat/completions"], "chat_completions"),
        ("global.xai.grok-4.7", ["/v1/responses"], "converse"),
        ("global.xai.grok-4.7", [], "converse"),
        ("us-gov.xai.grok-4.6", ["/v1/chat/completions"], "chat_completions"),
    ],
)
def test_default_route_needs_grok_or_gpt_56_or_newer_and_a_row_listing_chat_completions(
    monkeypatch, model, supported_endpoints, expected_route
):
    entry = {"litellm_provider": "bedrock_converse", "supported_endpoints": supported_endpoints}
    monkeypatch.setattr(litellm, "model_cost", {model: entry})
    assert bedrock_runtime_chat_completions_is_default(model) is (expected_route == "chat_completions")
    assert BedrockModelInfo.get_bedrock_route(f"bedrock/{model}", {}) == expected_route
    assert BedrockModelInfo.get_bedrock_route(f"bedrock/chat_completions/{model}", {}) == "chat_completions"
    assert BedrockModelInfo.get_bedrock_route(f"bedrock/converse/{model}", {}) == "converse"


@pytest.mark.parametrize("model", ["global.openai.gpt-5.6-sol", "openai.gpt-oss-20b-1:0", "us.xai.grok-4.6"])
def test_chat_completions_prefix_prices_like_the_bare_model(local_cost_map, model):
    prefixed = litellm.get_model_info(model=f"bedrock/chat_completions/{model}")
    bare = litellm.get_model_info(model=f"bedrock/{model}")
    assert prefixed["input_cost_per_token"] == bare["input_cost_per_token"] > 0
    assert prefixed["output_cost_per_token"] == bare["output_cost_per_token"] > 0


def test_complete_url_is_runtime_openai_chat_completions(monkeypatch):
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    url = cfg.get_complete_url(
        api_base=None,
        api_key=None,
        model="us.xai.grok-4.6",
        optional_params={},
        litellm_params={},
    )
    assert url == "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/chat/completions"


def test_complete_url_appends_to_openai_v1_base():
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    url = cfg.get_complete_url(
        api_base="https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1",
        api_key=None,
        model="us.xai.grok-4.6",
        optional_params={},
        litellm_params={},
    )
    assert url == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions"


SIGNING_HOST_API_BASES: Final = pytest.mark.parametrize(
    "api_base",
    ["https://signing-host.example.com", "https://signing-host.example.com/openai/v1/chat/completions"],
    ids=["bare", "full-chat-url"],
)


@SIGNING_HOST_API_BASES
def test_complete_url_sends_to_the_runtime_endpoint_over_api_base_like_converse(
    monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    cfg: Final = AmazonBedrockRuntimeChatCompletionsConfig()
    url: Final = cfg.get_complete_url(
        api_base=api_base,
        api_key=None,
        model="us.openai.gpt-5.6-sol",
        optional_params={"aws_region_name": "us-east-1", "aws_bedrock_runtime_endpoint": "https://egress.example.com/"},
        litellm_params={},
    )
    assert url == "https://egress.example.com/openai/v1/chat/completions"


def test_complete_url_sends_to_the_env_runtime_endpoint_over_api_base_like_converse(monkeypatch):
    monkeypatch.setenv("AWS_BEDROCK_RUNTIME_ENDPOINT", "https://env-egress.example.com")
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    url = cfg.get_complete_url(
        api_base="https://signing-host.example.com",
        api_key=None,
        model="us.openai.gpt-5.6-sol",
        optional_params={"aws_region_name": "us-east-1"},
        litellm_params={},
    )
    assert url == "https://env-egress.example.com/openai/v1/chat/completions"


@SIGNING_HOST_API_BASES
def test_complete_url_skips_an_unused_malformed_region_when_api_base_is_set(
    monkeypatch: pytest.MonkeyPatch, api_base: str
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    url: Final = AmazonBedrockRuntimeChatCompletionsConfig().get_complete_url(
        api_base=api_base,
        api_key=None,
        model="us.openai.gpt-5.6-sol",
        optional_params={
            "aws_region_name": "Not A Region",
            "aws_bedrock_runtime_endpoint": "https://egress.example.com",
        },
        litellm_params={},
    )
    assert url == "https://egress.example.com/openai/v1/chat/completions"


@pytest.mark.parametrize("api_base", [None, "https://signing-host.example.com/openai/v1/chat/completions"])
def test_complete_url_uses_a_full_chat_completions_runtime_endpoint_as_is(
    monkeypatch: pytest.MonkeyPatch, api_base: str | None
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    url: Final = AmazonBedrockRuntimeChatCompletionsConfig().get_complete_url(
        api_base=api_base,
        api_key=None,
        model="us.openai.gpt-5.6-sol",
        optional_params={
            "aws_region_name": "us-east-1",
            "aws_bedrock_runtime_endpoint": "https://egress.example.com/gateway/openai/v1/chat/completions/",
        },
        litellm_params={},
    )
    assert url == "https://egress.example.com/gateway/openai/v1/chat/completions"


@pytest.mark.parametrize(
    "optional_params",
    [{}, {"aws_region_name": "Not A Region"}, {"aws_region_name": "us-east-1", "aws_bedrock_runtime_endpoint": ""}],
    ids=["no-region", "unused-malformed-region", "empty-runtime-endpoint"],
)
def test_complete_url_uses_a_full_chat_completions_api_base_as_is_without_a_runtime_endpoint(
    monkeypatch: pytest.MonkeyPatch, optional_params: dict[str, str]
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    url: Final = AmazonBedrockRuntimeChatCompletionsConfig().get_complete_url(
        api_base="https://gateway.example.com/bedrock/openai/v1/chat/completions/",
        api_key=None,
        model="us.openai.gpt-5.6-sol",
        optional_params=optional_params,
        litellm_params={},
    )
    assert url == "https://gateway.example.com/bedrock/openai/v1/chat/completions"


def test_complete_url_keeps_a_full_chat_completions_api_base_over_the_env_runtime_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_BEDROCK_RUNTIME_ENDPOINT", "https://env-egress.example.com")
    url: Final = AmazonBedrockRuntimeChatCompletionsConfig().get_complete_url(
        api_base="https://gateway.example.com/bedrock/openai/v1/chat/completions",
        api_key=None,
        model="us.openai.gpt-5.6-sol",
        optional_params={"aws_region_name": "us-east-1"},
        litellm_params={},
    )
    assert url == "https://gateway.example.com/bedrock/openai/v1/chat/completions"


@pytest.mark.parametrize(
    "runtime_endpoint",
    ["https://egress.example.com/openai/v1/responses", "https://egress.example.com/v1/responses/"],
)
@pytest.mark.parametrize("api_base", [None, "https://signing-host.example.com/openai/v1/chat/completions"])
def test_complete_url_swaps_a_responses_route_on_the_runtime_endpoint_for_chat_completions(
    monkeypatch: pytest.MonkeyPatch, api_base: str | None, runtime_endpoint: str
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    url: Final = AmazonBedrockRuntimeChatCompletionsConfig().get_complete_url(
        api_base=api_base,
        api_key=None,
        model="us.openai.gpt-5.6-sol",
        optional_params={"aws_region_name": "us-east-1", "aws_bedrock_runtime_endpoint": runtime_endpoint},
        litellm_params={},
    )
    assert url == "https://egress.example.com/openai/v1/chat/completions"


@pytest.mark.parametrize("digits", [4, 4301, 30000])
@pytest.mark.parametrize("template", ["openai.gpt-{run}", "us.openai.gpt-5.{run}", "openai.gpt-{run}.{run}-sol"])
def test_overlong_gpt_version_digits_route_to_converse_without_raising(local_cost_map, template, digits):
    model = template.format(run="9" * digits)
    assert bedrock_runtime_chat_completions_is_default(model) is False
    assert bedrock_route_for_request(model, {}, None) == "converse"


def test_project_id_is_not_sent_as_openai_project_header():
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    headers = cfg.validate_environment(
        headers={},
        model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={},
        litellm_params={"aws_bedrock_project_id": "proj_from_config"},
    )
    assert "OpenAI-Project" not in headers
    assert headers["Content-Type"] == "application/json"


def test_transform_request_is_openai_chat_body_not_converse():
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    body = cfg.transform_request(
        model="bedrock/chat_completions/us.xai.grok-4.6",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={"temperature": 0.2, "aws_region_name": "us-east-1"},
        litellm_params={},
        headers={},
    )
    assert body["model"] == "us.xai.grok-4.6"
    assert body["messages"] == [{"role": "user", "content": "hello"}]
    assert body["temperature"] == 0.2
    assert "aws_region_name" not in body
    assert "inferenceConfig" not in body
    assert "messages" in body


def _chat_completion_json(content, model, tool_calls=None):
    message = {"role": "assistant", "content": content, **({"tool_calls": tool_calls} if tool_calls else {})}
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1733529600,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


CONVERSE_JSON = {
    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
}


@pytest.fixture
def fake_aws_env(monkeypatch):
    monkeypatch.setenv("AWS_REGION_NAME", "us-west-2")
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "testing")


def _recording_client(**response_kwargs):
    requests: list[httpx.Request] = []

    def handle(request):
        requests.append(request)
        return httpx.Response(200, **response_kwargs)

    return requests, HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handle)))


def _async_recording_client(**response_kwargs):
    requests: list[httpx.Request] = []

    async def handle(request):
        requests.append(request)
        return httpx.Response(200, **response_kwargs)

    return requests, AsyncHTTPHandler(transport=httpx.MockTransport(handle))


@pytest.mark.parametrize(
    "model, model_path",
    [
        ("bedrock/converse/us.xai.grok-4.6", b"/model/us.xai.grok-4.6/converse"),
        ("bedrock/openai.gpt-oss-20b-1:0", b"/model/openai.gpt-oss-20b-1%3A0/converse"),
        ("bedrock/global.openai.gpt-5.5", b"/model/global.openai.gpt-5.5/converse"),
    ],
)
def test_completion_without_the_prefix_posts_converse(local_cost_map, fake_aws_env, model, model_path):
    requests, client = _recording_client(json=CONVERSE_JSON)
    response = litellm.completion(model=model, messages=[{"role": "user", "content": "hello"}], client=client)

    assert response.choices[0].message.content == "ok"
    assert [request.url.raw_path for request in requests] == [model_path]


def test_completion_posts_runtime_chat_completions(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=_chat_completion_json("ok", "us.xai.grok-4.6"))
    response = litellm.completion(
        model="bedrock/chat_completions/us.xai.grok-4.6",
        messages=[{"role": "user", "content": "hello"}],
        client=client,
    )

    assert response.choices[0].message.content == "ok"
    assert len(requests) == 1
    assert str(requests[0].url) == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions"
    body = json.loads(requests[0].content)
    assert body["model"] == "us.xai.grok-4.6"
    assert body["messages"] == [{"role": "user", "content": "hello"}]
    assert "inferenceConfig" not in body


EXPLICIT_BREAKPOINT: Final = {"mode": "explicit"}
PROMPT_CACHE_OPTIONS: Final = {"mode": "explicit", "ttl": "30m"}


def _messages_with_a_marked_prefix(breakpoint):
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "stable prefix", "prompt_cache_breakpoint": breakpoint},
                {"type": "text", "text": "variable suffix"},
            ],
        }
    ]


async def _transformed_body(model, messages, litellm_params, is_async, optional_params=None):
    cfg: Final = AmazonBedrockRuntimeChatCompletionsConfig()
    request: Final = {
        "model": model,
        "messages": messages,
        "optional_params": dict(optional_params or {}),
        "litellm_params": litellm_params,
        "headers": {},
    }
    return await cfg.async_transform_request(**request) if is_async else cfg.transform_request(**request)


@pytest.mark.parametrize("model", ["global.openai.gpt-6.1-sol", "global.openai.gpt-6.2-sol"])
@pytest.mark.parametrize("options_via", ["top_level", "extra_body"])
def test_native_chat_sends_a_content_part_cache_breakpoint_under_drop_params(
    local_cost_map, fake_aws_env, model, options_via
):
    requests, client = _recording_client(json=_chat_completion_json("ok", model))
    options: Final = (
        {"prompt_cache_options": PROMPT_CACHE_OPTIONS}
        if options_via == "top_level"
        else {"extra_body": {"prompt_cache_options": PROMPT_CACHE_OPTIONS}}
    )

    litellm.completion(
        model=f"bedrock/{model}",
        messages=_messages_with_a_marked_prefix(EXPLICIT_BREAKPOINT),
        drop_params=True,
        client=client,
        **options,
    )

    (request,) = requests
    assert request.url.path == "/openai/v1/chat/completions"
    body: Final = json.loads(request.content)
    assert body["prompt_cache_options"] == PROMPT_CACHE_OPTIONS
    assert body["messages"][0]["content"] == _messages_with_a_marked_prefix(EXPLICIT_BREAKPOINT)[0]["content"]


@pytest.mark.parametrize(
    "model",
    ["global.openai.gpt-6.2-sol", "chat_completions/openai.gpt-oss-20b-1:0", "chat_completions/us.xai.grok-4.6"],
)
def test_native_chat_sends_the_client_cache_breakpoint_untouched_without_drop_params(
    local_cost_map, fake_aws_env, model
):
    requests, client = _recording_client(json=_chat_completion_json("ok", model.removeprefix("chat_completions/")))
    breakpoint_with_ttl: Final = {"mode": "explicit", "ttl": "30m"}

    litellm.completion(
        model=f"bedrock/{model}",
        messages=_messages_with_a_marked_prefix(breakpoint_with_ttl),
        drop_params=False,
        client=client,
    )

    (request,) = requests
    body: Final = json.loads(request.content)
    assert body["messages"][0]["content"][0]["prompt_cache_breakpoint"] == breakpoint_with_ttl


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "model, model_info, keeps_breakpoint",
    [
        ("global.openai.gpt-6.2-sol", None, True),
        ("global.openai.gpt-7-sol", None, False),
        ("vendor.native-model-v1:0", {"supports_openai_prompt_cache_breakpoint": True}, True),
        ("global.openai.gpt-6.2-sol", {"supports_openai_prompt_cache_breakpoint": False}, False),
        ("global.openai.gpt-5.5", None, False),
        ("openai.gpt-oss-20b-1:0", None, False),
        ("us.xai.grok-4.6", None, False),
        ("us.xai.grok-4.6", {"supports_openai_prompt_cache_breakpoint": True}, True),
    ],
)
async def test_native_chat_keeps_a_cache_breakpoint_under_drop_params_only_where_the_model_reads_it(
    local_cost_map, model, model_info, keeps_breakpoint, is_async
):
    litellm_params: Final = {"drop_params": True, **({"model_info": model_info} if model_info is not None else {})}

    body: Final = await _transformed_body(
        model, _messages_with_a_marked_prefix(EXPLICIT_BREAKPOINT), litellm_params, is_async
    )

    marker: Final = {"prompt_cache_breakpoint": EXPLICIT_BREAKPOINT} if keeps_breakpoint else {}
    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "stable prefix", **marker},
        {"type": "text", "text": "variable suffix"},
    ]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("supported", [True, False])
async def test_native_chat_reads_breakpoint_support_from_the_catalog_for_any_model_name(
    local_cost_map, supported, is_async
):
    model: Final = "vendor.native-model-v1:0"
    litellm.register_model(
        {model: {"litellm_provider": "bedrock", "supports_openai_prompt_cache_breakpoint": supported}}
    )

    body: Final = await _transformed_body(
        model, _messages_with_a_marked_prefix(EXPLICIT_BREAKPOINT), {"drop_params": True}, is_async
    )

    marker: Final = {"prompt_cache_breakpoint": EXPLICIT_BREAKPOINT} if supported else {}
    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "stable prefix", **marker},
        {"type": "text", "text": "variable suffix"},
    ]


@pytest.mark.parametrize(
    "breakpoint, sent",
    [
        ({"mode": "explicit", "ttl": "30m"}, EXPLICIT_BREAKPOINT),
        ({"mode": "implicit"}, None),
    ],
)
async def test_native_chat_cuts_a_kept_cache_breakpoint_down_to_the_chat_completions_shape(
    local_cost_map, breakpoint, sent
):
    body: Final = await _transformed_body(
        "global.openai.gpt-6.2-sol", _messages_with_a_marked_prefix(breakpoint), {"drop_params": True}, False
    )

    assert body["messages"][0]["content"][0].get("prompt_cache_breakpoint") == sent


@pytest.mark.parametrize("is_async", [False, True])
async def test_native_chat_keeping_content_part_breakpoints_still_strips_every_other_cache_mark(
    local_cost_map, is_async
):
    messages: Final = [
        {
            "role": "user",
            "prompt_cache_breakpoint": EXPLICIT_BREAKPOINT,
            "content": [
                {"type": "text", "text": "question", "prompt_cache_breakpoint": EXPLICIT_BREAKPOINT},
                {"type": "text", "text": "anthropic marked", "cache_control": {"type": "ephemeral"}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                    "prompt_cache_breakpoint": EXPLICIT_BREAKPOINT,
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "text", "text": "result", "prompt_cache_breakpoint": EXPLICIT_BREAKPOINT}],
        },
    ]
    tools: Final = [
        {
            "type": "function",
            "prompt_cache_breakpoint": EXPLICIT_BREAKPOINT,
            "function": {
                "name": "lookup",
                "parameters": {"type": "object"},
                "prompt_cache_breakpoint": EXPLICIT_BREAKPOINT,
            },
        }
    ]

    body: Final = await _transformed_body(
        "global.openai.gpt-6.2-sol", messages, {"drop_params": True}, is_async, optional_params={"tools": tools}
    )

    user, *rest = body["messages"]
    assert user["content"] == [
        {"type": "text", "text": "question", "prompt_cache_breakpoint": EXPLICIT_BREAKPOINT},
        {"type": "text", "text": "anthropic marked"},
    ]
    assert "prompt_cache_breakpoint" not in user
    assert "prompt_cache_breakpoint" not in json.dumps(rest)
    assert "prompt_cache_breakpoint" not in json.dumps(body["tools"])
    assert body["tools"][0]["function"]["name"] == "lookup"


@pytest.mark.parametrize(
    "model, extra",
    [
        ("bedrock/converse/global.openai.gpt-6.2-sol", {}),
        ("bedrock/global.openai.gpt-6.2-sol", {"top_k": 5}),
    ],
)
def test_converse_served_gpt_requests_still_send_no_prompt_cache_breakpoint(local_cost_map, fake_aws_env, model, extra):
    requests, client = _recording_client(json=CONVERSE_JSON)

    litellm.completion(
        model=model,
        messages=_messages_with_a_marked_prefix(EXPLICIT_BREAKPOINT),
        drop_params=True,
        client=client,
        **extra,
    )

    (request,) = requests
    assert request.url.raw_path == b"/model/global.openai.gpt-6.2-sol/converse"
    assert b"prompt_cache_breakpoint" not in request.content


def test_completion_keeps_the_aws_request_id_as_a_provider_header(local_cost_map, fake_aws_env):
    _, client = _recording_client(
        json=_chat_completion_json("ok", "us.xai.grok-4.6"), headers={"x-amzn-requestid": "req-native-1"}
    )
    response = litellm.completion(
        model="bedrock/chat_completions/us.xai.grok-4.6",
        messages=[{"role": "user", "content": "hello"}],
        client=client,
    )

    assert response._hidden_params["additional_headers"]["llm_provider-x-amzn-requestid"] == "req-native-1"


def test_region_path_sends_the_bare_model_id_to_the_path_region(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=_chat_completion_json("ok", "openai.gpt-oss-20b-1:0"))
    litellm.completion(
        model="bedrock/chat_completions/us-gov-west-1/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        client=client,
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-gov-west-1.amazonaws.com/openai/v1/chat/completions"
    assert json.loads(requests[0].content)["model"] == "openai.gpt-oss-20b-1:0"
    assert "/us-gov-west-1/bedrock/aws4_request" in requests[0].headers["Authorization"]


def test_explicit_aws_region_name_wins_over_the_region_path(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=_chat_completion_json("ok", "openai.gpt-oss-20b-1:0"))
    litellm.completion(
        model="bedrock/chat_completions/us-gov-west-1/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        aws_region_name="us-gov-east-1",
        client=client,
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-gov-east-1.amazonaws.com/openai/v1/chat/completions"
    assert json.loads(requests[0].content)["model"] == "openai.gpt-oss-20b-1:0"
    assert "/us-gov-east-1/bedrock/aws4_request" in requests[0].headers["Authorization"]


def test_region_path_falls_back_to_converse_in_the_path_region(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=CONVERSE_JSON)
    litellm.completion(
        model="bedrock/chat_completions/us-gov-west-1/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        stop=["END"],
        client=client,
    )

    assert requests[0].url.host == "bedrock-runtime.us-gov-west-1.amazonaws.com"
    assert requests[0].url.raw_path == b"/model/openai.gpt-oss-20b-1%3A0/converse"
    assert json.loads(requests[0].content)["inferenceConfig"]["stopSequences"] == ["END"]
    assert "/us-gov-west-1/bedrock/aws4_request" in requests[0].headers["Authorization"]


OPENAI_RUNTIME_MODELS = (
    "openai.gpt-oss-20b-1:0",
    "openai.gpt-oss-120b-1:0",
    "us.openai.gpt-5.6-sol",
    "global.openai.gpt-5.6-sol",
    "us.openai.gpt-5.6-terra",
    "global.openai.gpt-5.6-terra",
    "us.openai.gpt-5.6-luna",
    "global.openai.gpt-5.6-luna",
)
GET_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


@pytest.mark.parametrize(
    "model",
    [
        *(f"chat_completions/{model}" for model in OPENAI_RUNTIME_MODELS),
        "bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        "chat_completions/us-gov.openai.gpt-oss-20b-1:0",
        "bedrock/chat_completions/us-gov-west-1/openai.gpt-oss-20b-1:0",
        "chat_completions/us-gov-east-1/openai.gpt-oss-120b-1:0",
    ],
)
def test_openai_runtime_models_use_chat_completions_route(local_cost_map, model):
    assert BedrockModelInfo.get_bedrock_route(model) == "chat_completions"
    assert isinstance(get_bedrock_chat_config(model), AmazonBedrockRuntimeChatCompletionsConfig)


GPT_56_AND_NEWER_MODELS = (
    "global.openai.gpt-5.6-sol",
    "bedrock/us.openai.gpt-5.6-terra",
    "us.openai.gpt-5.6-luna",
    "bedrock/global.openai.gpt-6-astra",
    "us.openai.gpt-6-sol",
    "global.openai.gpt-6-luna",
    "bedrock/global.openai.gpt-6.1-sol",
    "us.openai.gpt-6.1-sol",
    "global.xai.grok-4.6",
    "bedrock/us.xai.grok-4.6",
    "global.xai.grok-4.7",
    "bedrock/us.xai.grok-4.7",
)


@pytest.mark.parametrize("model", GPT_56_AND_NEWER_MODELS)
def test_gpt_56_and_newer_default_to_chat_completions(local_cost_map, model):
    assert bedrock_runtime_chat_completions_is_default(model) is True
    assert BedrockModelInfo.get_bedrock_route(model) == "chat_completions"
    assert BedrockModelInfo.get_bedrock_route(model, {}) == "chat_completions"
    assert isinstance(get_bedrock_chat_config(model), AmazonBedrockRuntimeChatCompletionsConfig)


@pytest.mark.parametrize("model", ["us.amazon.nova-micro-v1:0", "us.anthropic.claude-haiku-4-5-20251001-v1:0"])
def test_nova_and_claude_stay_on_converse(local_cost_map, model):
    assert BedrockModelInfo.get_bedrock_route(model, {"tools": [GET_WEATHER_TOOL]}) == "converse"


@pytest.mark.parametrize(
    "model",
    [
        "chat_completions/openai.gpt-oss-20b-1:0",
        "bedrock/chat_completions/global.openai.gpt-5.6-sol",
        "bedrock/us.openai.gpt-5.6-sol",
        "global.openai.gpt-6-sol",
        "us.openai.gpt-6.1-sol",
    ],
)
def test_guardrail_config_falls_back_to_converse(local_cost_map, model):
    guardrail = {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}
    assert bedrock_request_needs_converse(model, {"guardrailConfig": guardrail}) is True
    assert BedrockModelInfo.get_bedrock_route(model, {"guardrailConfig": guardrail}) == "converse"
    assert BedrockModelInfo.get_bedrock_route(model, {"guardrailConfig": None}) == "chat_completions"


@pytest.mark.parametrize(
    "model",
    [
        "chat_completions/openai.gpt-oss-20b-1:0",
        "chat_completions/us.xai.grok-4.6",
        "bedrock/chat_completions/global.openai.gpt-5.6-sol",
    ],
)
@pytest.mark.parametrize(
    "request_params",
    [
        {"additionalModelRequestFields": {"reasoning_effort": "high"}},
        {"top_k": 40},
        {"model_id": APPLICATION_INFERENCE_PROFILE_ARN},
    ],
    ids=["additionalModelRequestFields", "top_k", "model_id"],
)
def test_converse_extension_params_fall_back_to_converse(local_cost_map, model, request_params):
    assert bedrock_request_needs_converse(model, request_params) is True
    assert BedrockModelInfo.get_bedrock_route(model, request_params) == "converse"
    assert BedrockModelInfo.get_bedrock_route(model, {key: None for key in request_params}) == "chat_completions"


def test_stop_keeps_gpt_oss_on_converse(local_cost_map):
    model = "chat_completions/openai.gpt-oss-20b-1:0"
    assert bedrock_request_needs_converse(model, {"stop": ["END"]}) is True
    assert BedrockModelInfo.get_bedrock_route(model, {"stop": ["END"]}) == "converse"


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/global.xai.grok-4.7",
        "bedrock/us.xai.grok-4.6",
        "bedrock/global.openai.gpt-5.6-sol",
        "bedrock/us.openai.gpt-5.6-terra",
        "bedrock/global.openai.gpt-6-sol",
        "bedrock/us.openai.gpt-6.1-sol",
    ],
)
def test_stop_is_dropped_on_chat_completions_for_models_rejecting_stop_sequences(local_cost_map, fake_aws_env, model):
    requests, client = _recording_client(json=_chat_completion_json("ok", model.removeprefix("bedrock/")))
    response = litellm.completion(
        model=model, messages=[{"role": "user", "content": "hello"}], stop=["</block>"], max_tokens=64, client=client
    )

    assert requests[0].url.raw_path == b"/openai/v1/chat/completions"
    body = json.loads(requests[0].content)
    assert "stop" not in body
    assert body["max_completion_tokens"] == 64
    assert response.choices[0].message.content == "ok"


@pytest.mark.parametrize("model_id", ["global.xai.grok-4.7", "global.openai.gpt-5.6-sol", "us.openai.gpt-6.1-sol"])
def test_stop_is_dropped_on_converse_for_models_rejecting_stop_sequences(local_cost_map, fake_aws_env, model_id):
    requests, client = _recording_client(json=CONVERSE_JSON)
    litellm.completion(
        model=f"bedrock/converse/{model_id}",
        messages=[{"role": "user", "content": "hello"}],
        stop=["</block>"],
        max_tokens=64,
        client=client,
    )

    assert requests[0].url.raw_path == f"/model/{model_id}/converse".encode()
    assert json.loads(requests[0].content)["inferenceConfig"] == {"maxTokens": 64}


@pytest.mark.parametrize(
    "model", ["bedrock/us.openai.gpt-5.6-sol", "global.openai.gpt-6-sol", "bedrock/chat_completions/us.xai.grok-4.6"]
)
def test_model_id_override_is_served_by_converse_like_the_arn_model_form(local_cost_map, model):
    assert bedrock_route_for_request(model, {"model_id": APPLICATION_INFERENCE_PROFILE_ARN}, None) == "converse"
    assert bedrock_route_for_request(model, {"model_id": None}, None) == "chat_completions"


SIGV4_PARAMS = {
    "aws_access_key_id": "AKIAIOSFODNN7EXAMPLE",
    "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    "aws_region_name": "us-east-1",
}


@pytest.mark.parametrize("api_key", ["", None], ids=["blank", "absent"])
def test_blank_api_key_is_signed_with_sigv4_instead_of_an_empty_bearer(monkeypatch, api_key):
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/chat/completions"
    headers = cfg.validate_environment(
        headers={},
        model="bedrock/us.openai.gpt-5.6-sol",
        messages=[{"role": "user", "content": "hello"}],
        optional_params=dict(SIGV4_PARAMS),
        litellm_params={},
        api_key=api_key,
    )
    assert "Authorization" not in headers
    signed, _ = cfg.sign_request(
        headers=headers,
        optional_params=dict(SIGV4_PARAMS),
        request_data={"model": "us.openai.gpt-5.6-sol", "messages": []},
        api_base=url,
        api_key=api_key,
    )
    assert signed["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/"), signed


def test_bearer_api_key_is_sent_as_the_authorization_header(monkeypatch):
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    headers = cfg.validate_environment(
        headers={},
        model="bedrock/us.openai.gpt-5.6-sol",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={},
        litellm_params={},
        api_key="bedrock-api-key",
    )
    assert headers["Authorization"] == "Bearer bedrock-api-key"


FILE_SEARCH_TOOL = {"type": "file_search", "vector_store_ids": ["vs_other_team"]}


def _weather_tool_named(name):
    return {**GET_WEATHER_TOOL, "function": {**GET_WEATHER_TOOL["function"], "name": name}}


@pytest.mark.parametrize(
    "request_params, expected_route",
    [
        ({"tools": [GET_WEATHER_TOOL]}, "responses"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low"}, "responses"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": None}, "responses"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "none"}, "chat_completions"),
        (
            {
                "tools": [GET_WEATHER_TOOL],
                "reasoning_effort": "low",
                "guardrailConfig": {"guardrailIdentifier": "gr-1"},
            },
            "converse",
        ),
        ({"tools": [GET_WEATHER_TOOL, FILE_SEARCH_TOOL], "reasoning_effort": "low"}, "converse"),
        ({"tools": GET_WEATHER_TOOL, "reasoning_effort": "low"}, "converse"),
        ({"tools": ["get_weather"], "reasoning_effort": "low"}, "converse"),
        ({"tools": [{"type": "function"}], "reasoning_effort": "low"}, "converse"),
        ({"tools": [_weather_tool_named("get weather!")], "reasoning_effort": "low"}, "converse"),
        ({"tools": [_weather_tool_named("weather.get")], "reasoning_effort": "low"}, "converse"),
        ({"tools": [_weather_tool_named("w" * 65)], "reasoning_effort": "low"}, "converse"),
        ({"tools": [_weather_tool_named("w" * 64)], "reasoning_effort": "low"}, "responses"),
        ({"tools": [_weather_tool_named("get-weather_2")], "reasoning_effort": "low"}, "responses"),
        (
            {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "extra_body": {"tools": [FILE_SEARCH_TOOL]}},
            "converse",
        ),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "extra_body": {"store": False}}, "responses"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "extra_body": {"store": None}}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "extra_body": {"store": "false"}}, "converse"),
        (
            {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "extra_body": {"previous_response_id": "resp_1"}},
            "converse",
        ),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "previous_response_id": "resp_1"}, "converse"),
        (
            {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "extra_body": {"instructions": "Be terse."}},
            "converse",
        ),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "instructions": "Be terse."}, "converse"),
        (
            {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "extra_body": {"prompt": {"id": "pmpt_1"}}},
            "converse",
        ),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "extra_body": {"top_k": 5}}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "extra_body": "store=false"}, "converse"),
        (
            {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "include": ["file_search_call.results"]},
            "responses",
        ),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "include": "file_search_call.results"}, "converse"),
        (
            {
                "tools": [GET_WEATHER_TOOL],
                "reasoning_effort": "low",
                "extra_body": {"include": ["file_search_call.results"]},
            },
            "responses",
        ),
        (
            {
                "tools": [GET_WEATHER_TOOL],
                "reasoning_effort": "low",
                "extra_body": {"include": "file_search_call.results"},
            },
            "converse",
        ),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "extra_body": {"include": {"a": 1}}}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "seed": 7}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "logit_bias": {"50256": -100}}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "web_search_options": {}}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "n": 2}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "n": 1}, "responses"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "presence_penalty": 0.5}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "presence_penalty": 0}, "responses"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "logprobs": True}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "logprobs": False}, "responses"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "prompt_cache_key": "k"}, "responses"),
        (
            {
                "tools": [GET_WEATHER_TOOL],
                "reasoning_effort": "low",
                "prompt_cache_options": {"comparison_response_id": "resp_other_team"},
            },
            "converse",
        ),
        (
            {
                "tools": [GET_WEATHER_TOOL],
                "reasoning_effort": "low",
                "extra_body": {"prompt_cache_options": {"comparison_response_id": "resp_other_team"}},
            },
            "converse",
        ),
        (
            {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "prompt_cache_options": {"mode": "implicit"}},
            "responses",
        ),
        (
            {
                "tools": [GET_WEATHER_TOOL],
                "reasoning_effort": "low",
                "extra_body": {"prompt_cache_options": {"mode": "implicit"}},
            },
            "responses",
        ),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": {"effort": "low", "summary": "auto"}}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "store": "false"}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "store": 0}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "foo_bar": 1}, "converse"),
        ({"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low", "foo_bar": None}, "responses"),
        (
            {
                "tools": [GET_WEATHER_TOOL],
                "reasoning_effort": "low",
                "model": "global.openai.gpt-6-sol",
                "messages": [{"role": "user", "content": "hi"}],
                "drop_params": True,
                "aws_region_name": "us-east-1",
                "metadata": {"team": "a"},
                "reasoning_summary": "auto",
            },
            "responses",
        ),
        ({"reasoning_effort": "low"}, "chat_completions"),
        ({"tools": None, "reasoning_effort": "low"}, "chat_completions"),
        ({"tools": [], "reasoning_effort": "low"}, "chat_completions"),
        ({}, "chat_completions"),
    ],
)
def test_gpt56_tools_with_reasoning_bridge_to_responses(local_cost_map, request_params, expected_route):
    assert (
        BedrockModelInfo.get_bedrock_route("chat_completions/global.openai.gpt-5.6-sol", request_params)
        == expected_route
    )
    assert (
        BedrockModelInfo.get_bedrock_route("bedrock/chat_completions/us.openai.gpt-5.6-terra", request_params)
        == expected_route
    )
    assert BedrockModelInfo.get_bedrock_route("bedrock/us.openai.gpt-5.6-sol", request_params) == expected_route
    assert BedrockModelInfo.get_bedrock_route("global.openai.gpt-6-sol", request_params) == expected_route
    assert BedrockModelInfo.get_bedrock_route("bedrock/us.openai.gpt-6.1-sol", request_params) == expected_route


@pytest.mark.parametrize("reasoning_effort", ["low", "high", None])
def test_gpt_oss_tools_with_any_reasoning_effort_stay_on_chat_completions(local_cost_map, reasoning_effort):
    params = {"tools": [GET_WEATHER_TOOL], "reasoning_effort": reasoning_effort}
    assert bedrock_request_needs_converse("openai.gpt-oss-120b-1:0", params) is False
    assert BedrockModelInfo.get_bedrock_route("chat_completions/openai.gpt-oss-120b-1:0", params) == "chat_completions"


@pytest.mark.parametrize(
    "request_params, expected_route",
    [
        ({"functions": [GET_WEATHER_TOOL["function"]]}, "converse"),
        ({"functions": [GET_WEATHER_TOOL["function"]], "reasoning_effort": "low"}, "converse"),
        ({"functions": [GET_WEATHER_TOOL["function"]], "reasoning_effort": "none"}, "chat_completions"),
        ({"functions": [], "reasoning_effort": "low"}, "chat_completions"),
    ],
)
def test_gpt56_legacy_functions_route_like_tools(local_cost_map, request_params, expected_route):
    assert (
        BedrockModelInfo.get_bedrock_route("chat_completions/global.openai.gpt-5.6-sol", request_params)
        == expected_route
    )
    assert (
        BedrockModelInfo.get_bedrock_route("chat_completions/openai.gpt-oss-120b-1:0", request_params)
        == "chat_completions"
    )


def test_gpt56_tools_with_reasoning_stay_on_converse_without_a_responses_endpoint(local_cost_map, monkeypatch):
    model = "global.openai.gpt-6-sol"
    monkeypatch.setitem(
        litellm.model_cost, model, {**litellm.model_cost[model], "supported_endpoints": ["/v1/chat/completions"]}
    )
    params = {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low"}
    assert BedrockModelInfo.get_bedrock_route(model, params) == "converse"
    assert BedrockModelInfo.get_bedrock_route(model, {**params, "reasoning_effort": "none"}) == "chat_completions"


def test_gpt56_region_path_tools_with_reasoning_stay_on_converse(local_cost_map):
    params = {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low"}
    assert BedrockModelInfo.get_bedrock_route("bedrock/us-west-2/global.openai.gpt-6-sol", params) == "converse"


def test_thinking_block_goes_to_converse(local_cost_map):
    thinking = {"type": "enabled", "budget_tokens": 1024}
    assert BedrockModelInfo.get_bedrock_route("chat_completions/us.xai.grok-4.6", {"thinking": thinking}) == "converse"
    assert (
        BedrockModelInfo.get_bedrock_route("chat_completions/us.xai.grok-4.6", {"thinking": None}) == "chat_completions"
    )


def test_explicit_converse_prefix_wins_for_openai_models(local_cost_map):
    assert BedrockModelInfo.get_bedrock_route("bedrock/converse/openai.gpt-oss-20b-1:0") == "converse"
    assert BedrockModelInfo.get_bedrock_route("converse/global.openai.gpt-5.6-sol", {}) == "converse"
    assert BedrockModelInfo.get_bedrock_route("bedrock/converse/global.openai.gpt-6-sol", {}) == "converse"
    assert isinstance(get_bedrock_chat_config("bedrock/converse/global.openai.gpt-6-sol"), litellm.AmazonConverseConfig)


def test_map_openai_params_sends_max_tokens_as_max_completion_tokens():
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    mapped = cfg.map_openai_params(
        non_default_params={"max_tokens": 64, "temperature": 0.1},
        optional_params={},
        model="us.xai.grok-4.6",
        drop_params=False,
    )
    assert mapped == {"max_completion_tokens": 64, "temperature": 0.1}


HTTPS_IMAGE_URL = "https://example.com/cat.png"
IMAGE_MESSAGES = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": HTTPS_IMAGE_URL},
            {"type": "image_url", "image_url": {"url": HTTPS_IMAGE_URL, "detail": "high"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            {"type": "image_url", "image_url": {"url": "s3://bucket/key.png"}},
        ],
    }
]


def _assert_remote_images_inlined(content):
    assert content[0] == {"type": "text", "text": "what is this"}
    assert content[1]["image_url"]["url"] == f"data:image/png;base64,{HTTPS_IMAGE_URL}"
    assert content[2] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{HTTPS_IMAGE_URL}", "detail": "high"},
    }
    assert content[3]["image_url"]["url"] == "data:image/png;base64,AAA"
    assert content[4]["image_url"]["url"] == "s3://bucket/key.png"


def test_transform_request_inlines_remote_image_urls(local_cost_map, monkeypatch):
    from litellm.litellm_core_utils.prompt_templates import image_handling

    monkeypatch.setattr(image_handling, "convert_url_to_base64", lambda url: f"data:image/png;base64,{url}")
    body = AmazonBedrockRuntimeChatCompletionsConfig().transform_request(
        model="us.xai.grok-4.6",
        messages=IMAGE_MESSAGES,
        optional_params={},
        litellm_params={},
        headers={},
    )

    _assert_remote_images_inlined(body["messages"][0]["content"])


async def test_async_transform_request_inlines_remote_image_urls(local_cost_map, monkeypatch):
    from litellm.litellm_core_utils.prompt_templates import image_handling

    async def fake_convert(url, timeout=None):
        return f"data:image/png;base64,{url}"

    monkeypatch.setattr(image_handling, "async_convert_url_to_base64", fake_convert)
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    assert cfg.uses_async_transform_request is True
    body = await cfg.async_transform_request(
        model="us.xai.grok-4.6",
        messages=IMAGE_MESSAGES,
        optional_params={},
        litellm_params={},
        headers={},
    )

    _assert_remote_images_inlined(body["messages"][0]["content"])


def test_map_openai_params_keeps_explicit_max_completion_tokens():
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    mapped = cfg.map_openai_params(
        non_default_params={"max_tokens": 64, "max_completion_tokens": 32},
        optional_params={},
        model="openai.gpt-oss-20b-1:0",
        drop_params=False,
    )
    assert mapped == {"max_completion_tokens": 32}


def test_with_max_completion_tokens_leaves_other_params_alone():
    assert with_max_completion_tokens({"temperature": 0.5}) == {"temperature": 0.5}


@pytest.mark.parametrize(
    ("model", "logged_model"),
    [
        ("us.xai.grok-4.6", "us.xai.grok-4.6"),
        ("chat_completions/us.xai.grok-4.6", "us.xai.grok-4.6"),
        ("bedrock/us-gov-west-1/us.xai.grok-4.6", "us-gov-west-1/us.xai.grok-4.6"),
    ],
)
def test_map_openai_params_drops_reasoning_effort_none_for_grok_with_one_warning(
    model: str, logged_model: str, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        mapped = cfg.map_openai_params(
            non_default_params={"reasoning_effort": "none", "max_tokens": 64},
            optional_params={},
            model=model,
            drop_params=False,
        )
    drop_warnings = [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()]
    assert "reasoning_effort" not in mapped
    assert len(drop_warnings) == 1
    assert "reasoning_effort='none'" in drop_warnings[0]
    assert f"model={logged_model!r}" in drop_warnings[0]
    assert "drop_params" not in drop_warnings[0]


def test_map_openai_params_keeps_reasoning_effort_low_for_grok():
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    mapped = cfg.map_openai_params(
        non_default_params={"reasoning_effort": "low", "max_tokens": 64},
        optional_params={},
        model="us.xai.grok-4.6",
        drop_params=False,
    )
    assert mapped["reasoning_effort"] == "low"


@pytest.mark.parametrize("model", ["us.xai.grok-4.6", "global.openai.gpt-5.6-sol"])
@pytest.mark.parametrize("reasoning_effort", [["low"], {"effort": "low"}, 5], ids=["list", "object", "int"])
def test_map_openai_params_refuses_a_non_string_reasoning_effort_without_drop_params(model, reasoning_effort):
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    with pytest.raises(litellm.UnsupportedParamsError, match="drop_params") as refused:
        cfg.map_openai_params(
            non_default_params={"reasoning_effort": reasoning_effort, "max_tokens": 64},
            optional_params={},
            model=model,
            drop_params=False,
        )
    assert refused.value.status_code == 400
    assert type(reasoning_effort).__name__ in str(refused.value)


@pytest.mark.parametrize("model", ["us.xai.grok-4.6", "global.openai.gpt-5.6-sol"])
@pytest.mark.parametrize("reasoning_effort", [["low"], {"effort": "low"}, 5], ids=["list", "object", "int"])
@pytest.mark.parametrize("drop_params_via", ["request", "litellm.drop_params"])
def test_map_openai_params_drops_a_non_string_reasoning_effort_under_drop_params(
    monkeypatch, caplog, model, reasoning_effort, drop_params_via
):
    monkeypatch.setattr(litellm, "drop_params", drop_params_via == "litellm.drop_params")
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        mapped = AmazonBedrockRuntimeChatCompletionsConfig().map_openai_params(
            non_default_params={"reasoning_effort": reasoning_effort, "max_tokens": 64},
            optional_params={},
            model=model,
            drop_params=drop_params_via == "request",
        )
    drop_warnings = [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()]
    assert "reasoning_effort" not in mapped
    assert mapped["max_completion_tokens"] == 64
    assert len(drop_warnings) == 1
    assert all(
        fragment in drop_warnings[0]
        for fragment in (f"reasoning_effort={reasoning_effort!r}", repr(model), "(drop_params=True)")
    )


def test_map_openai_params_keeps_reasoning_effort_none_for_gpt56():
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    mapped = cfg.map_openai_params(
        non_default_params={"reasoning_effort": "none", "max_tokens": 64},
        optional_params={},
        model="global.openai.gpt-5.6-sol",
        drop_params=False,
    )
    assert mapped["reasoning_effort"] == "none"


def test_reasoning_efforts_refused_for_is_empty_outside_xai():
    assert chat_completions_reasoning_efforts_refused_for("openai.gpt-oss-20b-1:0") == frozenset()


def test_supported_params_include_reasoning_effort_for_gpt56(local_cost_map):
    cfg = AmazonBedrockRuntimeChatCompletionsConfig()
    assert "reasoning_effort" in cfg.get_supported_openai_params("global.openai.gpt-5.6-sol")
    assert "reasoning_effort" in cfg.get_supported_openai_params("openai.gpt-oss-20b-1:0")


@pytest.mark.parametrize(
    "model, refused, kept",
    [
        (
            "bedrock/global.openai.gpt-5.6-sol",
            ("n",),
            ("temperature", "top_p", "frequency_penalty", "logprobs", "logit_bias", "reasoning_effort", "stop"),
        ),
        (
            "bedrock/us.openai.gpt-6.1-sol",
            ("n",),
            ("temperature", "top_p", "presence_penalty", "top_logprobs", "reasoning_effort", "tools", "functions"),
        ),
        (
            "us.xai.grok-4.6",
            ("frequency_penalty", "presence_penalty", "n"),
            ("stop", "logprobs", "temperature", "top_p", "logit_bias", "reasoning_effort"),
        ),
        (
            "bedrock/us-gov-west-1/openai.gpt-oss-20b-1:0",
            ("logit_bias", "n"),
            ("frequency_penalty", "presence_penalty", "stop", "logprobs", "reasoning_effort"),
        ),
        (
            "bedrock/chat_completions/global.amazon.ergo-1.0",
            ("stop", "n"),
            ("max_tokens", "reasoning_effort", "tools", "temperature", "top_p"),
        ),
        (
            "qwen.qwen3-32b-v1:0",
            ("logit_bias", "n"),
            ("frequency_penalty", "presence_penalty", "stop", "tools", "response_format"),
        ),
        (
            "mistral.mistral-large-3-675b-instruct",
            ("logit_bias", "n"),
            ("frequency_penalty", "presence_penalty", "stop", "tools", "response_format"),
        ),
        (
            "us.qwen.qwen3-coder-30b-a3b-v1:0",
            ("logit_bias", "n"),
            ("frequency_penalty", "presence_penalty", "stop", "tools", "response_format"),
        ),
        (
            "qwen.qwen3-235b-a22b-2507-v1:0",
            ("n",),
            ("logit_bias", "frequency_penalty", "stop", "tools", "response_format"),
        ),
        (
            "mistral.devstral-2-123b",
            ("n",),
            ("logit_bias", "frequency_penalty", "stop", "tools", "response_format"),
        ),
    ],
)
def test_supported_params_leave_out_what_each_family_refuses(local_cost_map, model, refused, kept):
    supported = set(AmazonBedrockRuntimeChatCompletionsConfig().get_supported_openai_params(model))
    assert supported.isdisjoint(refused)
    assert set(kept) <= supported


@pytest.mark.parametrize(
    "model, row_supports_sampling, sampling_kept",
    [
        ("us.amazon.ergo-1.0", True, True),
        ("us.amazon.ergo-1.0", False, False),
        ("us.example.reasoner-1", False, False),
        ("us.anthropic.claude-opus-5-5", False, True),
        ("us.openai.gpt-daybreak-blue-6-sol", False, True),
    ],
)
def test_sampling_params_follow_the_cost_map_row(
    local_cost_map: None, fake_aws_env: None, model: str, row_supports_sampling: bool, sampling_kept: bool
) -> None:
    row: Final = {
        "litellm_provider": "bedrock_converse",
        "mode": "chat",
        "supports_sampling_params": row_supports_sampling,
    }
    litellm.register_model({model: row})
    requests, client = _recording_client(json=_chat_completion_json("ok", model))
    litellm.completion(
        model=f"bedrock/chat_completions/{model}",
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.2,
        top_p=0.9,
        drop_params=True,
        client=client,
    )
    sent: Final = json.loads(requests[0].content)
    assert (sent.get("temperature"), sent.get("top_p")) == ((0.2, 0.9) if sampling_kept else (None, None))


@pytest.mark.parametrize(
    "model, param",
    [
        ("bedrock/chat_completions/us.xai.grok-4.6", {"presence_penalty": 0.5}),
        ("bedrock/chat_completions/openai.gpt-oss-20b-1:0", {"logit_bias": {"1": 1}}),
        ("bedrock/chat_completions/us.amazon.ergo-1.0", {"temperature": 0.2}),
        ("bedrock/chat_completions/us.amazon.ergo-1.0", {"top_p": 0.9}),
        ("bedrock/chat_completions/us.amazon.ergo-1.0", {"stop": ["7"]}),
        ("bedrock/chat_completions/us.amazon.ergo-1.0", {"reasoning_effort": "none"}),
        ("bedrock/chat_completions/us.amazon.ergo-1.0", {"reasoning_effort": "minimal"}),
        ("bedrock/chat_completions/us.openai.gpt-6.1-sol", {"reasoning_effort": "none"}),
        ("bedrock/chat_completions/qwen.qwen3-32b-v1:0", {"logit_bias": {"1": 1}}),
        ("bedrock/chat_completions/mistral.mistral-large-3-675b-instruct", {"logit_bias": {"1": 1}}),
    ],
    ids=lambda value: value if isinstance(value, str) else next(iter(value)),
)
def test_refused_params_are_dropped_or_refused_before_reaching_aws(local_cost_map, fake_aws_env, model, param):
    requests, client = _recording_client(
        json=_chat_completion_json("ok", model.removeprefix("bedrock/chat_completions/"))
    )
    with pytest.raises(litellm.UnsupportedParamsError, match=next(iter(param))):
        litellm.completion(model=model, messages=[{"role": "user", "content": "hello"}], client=client, **param)
    litellm.completion(
        model=model, messages=[{"role": "user", "content": "hello"}], drop_params=True, client=client, **param
    )

    assert str(requests[0].url).endswith("/openai/v1/chat/completions")
    assert param.keys().isdisjoint(json.loads(requests[0].content))


@pytest.mark.parametrize(
    "model_id, reasoning_effort",
    [
        ("us.openai.gpt-5.4", "minimal"),
        ("global.openai.gpt-5.5", "minimal"),
        ("us.openai.gpt-6-sol", "none"),
        ("us.amazon.ergo-1.0", "low"),
    ],
)
def test_effort_levels_aws_takes_reach_it_on_chat_completions(
    local_cost_map: None, fake_aws_env: None, model_id: str, reasoning_effort: str
) -> None:
    """AWS's native endpoint takes GPT 5.4's and 5.5's ``minimal`` and GPT 6 Sol's ``none`` (checked live on
    2026-12-05), so those levels are sent as is, even without drop_params."""
    requests, client = _recording_client(json=_chat_completion_json("ok", model_id))
    litellm.completion(
        model=f"bedrock/chat_completions/{model_id}",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort=reasoning_effort,
        client=client,
    )
    assert json.loads(requests[0].content)["reasoning_effort"] == reasoning_effort


@pytest.mark.parametrize("row_takes_minimal_natively", [True, False])
def test_chat_completions_minimal_follows_the_route_flag_on_the_row(
    local_cost_map: None, fake_aws_env: None, row_takes_minimal_natively: bool
) -> None:
    """A row that turns ``minimal`` off for Converse lets it through on the native route only when it sets
    ``supports_bedrock_chat_completions_minimal_reasoning_effort``, whatever the model is called."""
    model_id: Final = "us.example.reasoner-2"
    litellm.register_model(
        {
            model_id: {
                "litellm_provider": "bedrock_converse",
                "mode": "chat",
                "supports_reasoning": True,
                "supports_minimal_reasoning_effort": False,
                "supports_bedrock_chat_completions_minimal_reasoning_effort": row_takes_minimal_natively,
            }
        }
    )
    requests, client = _recording_client(json=_chat_completion_json("ok", model_id))
    litellm.completion(
        model=f"bedrock/chat_completions/{model_id}",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort="minimal",
        drop_params=True,
        client=client,
    )
    sent: Final = json.loads(requests[0].content)
    assert sent.get("reasoning_effort") == ("minimal" if row_takes_minimal_natively else None)


def test_amazon_ergo_sends_its_fixed_sampling_values_on_chat_completions(
    local_cost_map: None, fake_aws_env: None
) -> None:
    """AWS's native endpoint takes Ergo's ``temperature`` only at 1 and ``top_p`` only at 0.99, so those values go
    through while any other is refused before sending."""
    requests, client = _recording_client(json=_chat_completion_json("ok", "us.amazon.ergo-1.0"))
    litellm.completion(
        model="bedrock/chat_completions/us.amazon.ergo-1.0",
        messages=[{"role": "user", "content": "hello"}],
        temperature=1,
        top_p=0.99,
        client=client,
    )
    sent: Final = json.loads(requests[0].content)
    assert (sent["temperature"], sent["top_p"]) == (1, 0.99)


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize("reasoning_effort", ["ultra", "HIGH"])
def test_amazon_ergo_refuses_an_effort_level_that_does_not_exist_on_chat_completions(
    local_cost_map: None, fake_aws_env: None, reasoning_effort: str, drop_params: bool
) -> None:
    """The native route refuses an unknown level the way Converse does, listing the levels the row takes, with or
    without drop_params, so the typo never reaches AWS."""
    requests, client = _recording_client(json=_chat_completion_json("ok", "us.amazon.ergo-1.0"))
    with pytest.raises(litellm.UnsupportedParamsError, match=f"reasoning_effort={reasoning_effort!r}") as refused:
        litellm.completion(
            model="bedrock/chat_completions/us.amazon.ergo-1.0",
            messages=[{"role": "user", "content": "hello"}],
            reasoning_effort=reasoning_effort,
            drop_params=drop_params,
            client=client,
        )
    assert refused.value.status_code == 400
    assert "high" in str(refused.value)
    assert "minimal" not in str(refused.value)
    assert requests == []


@pytest.mark.parametrize("reasoning_effort", [3, ["high"]], ids=["int", "list"])
def test_non_string_reasoning_effort_is_refused_or_dropped_before_reaching_aws(
    local_cost_map, fake_aws_env, reasoning_effort
):
    requests, client = _recording_client(json=_chat_completion_json("ok", "global.openai.gpt-5.6-sol"))
    request = {
        "model": "bedrock/global.openai.gpt-5.6-sol",
        "messages": [{"role": "user", "content": "hello"}],
        "reasoning_effort": reasoning_effort,
        "client": client,
    }
    with pytest.raises(litellm.UnsupportedParamsError, match="reasoning_effort") as refused:
        litellm.completion(**request)
    assert refused.value.status_code == 400
    assert requests == []

    litellm.completion(**request, drop_params=True)

    assert str(requests[0].url).endswith("/openai/v1/chat/completions")
    assert "reasoning_effort" not in json.loads(requests[0].content)


GPT_PARAMS_TIED_TO_REASONING_OFF = {
    "temperature": 0.2,
    "top_p": 0.9,
    "frequency_penalty": 0.5,
    "presence_penalty": 0.5,
    "logprobs": True,
    "top_logprobs": 2,
}


@pytest.mark.parametrize("model", ["bedrock/global.openai.gpt-5.6-sol", "bedrock/us.openai.gpt-6-sol"])
@pytest.mark.parametrize("reasoning", [{}, {"reasoning_effort": "low"}], ids=["effort_unset", "effort_low"])
@pytest.mark.parametrize("param", list(GPT_PARAMS_TIED_TO_REASONING_OFF))
def test_gpt_sampling_params_are_refused_or_dropped_while_reasoning(
    local_cost_map, fake_aws_env, model, reasoning, param
):
    requests, client = _recording_client(json=_chat_completion_json("ok", model.removeprefix("bedrock/")))
    request = {"model": model, "messages": [{"role": "user", "content": "hello"}], "client": client, **reasoning}
    with pytest.raises(litellm.UnsupportedParamsError, match=param):
        litellm.completion(**request, **{param: GPT_PARAMS_TIED_TO_REASONING_OFF[param]})
    litellm.completion(**request, drop_params=True, **{param: GPT_PARAMS_TIED_TO_REASONING_OFF[param]})

    body = json.loads(requests[0].content)
    assert str(requests[0].url).endswith("/openai/v1/chat/completions")
    assert param not in body
    assert body.get("reasoning_effort") == reasoning.get("reasoning_effort")


@pytest.mark.parametrize("model", ["bedrock/global.openai.gpt-5.6-sol", "bedrock/us.openai.gpt-6-sol"])
def test_gpt_sampling_params_reach_aws_with_reasoning_effort_none(local_cost_map, fake_aws_env, model):
    requests, client = _recording_client(json=_chat_completion_json("ok", model.removeprefix("bedrock/")))
    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort="none",
        client=client,
        **GPT_PARAMS_TIED_TO_REASONING_OFF,
    )

    body = json.loads(requests[0].content)
    assert str(requests[0].url).endswith("/openai/v1/chat/completions")
    assert body["reasoning_effort"] == "none"
    assert {key: body[key] for key in GPT_PARAMS_TIED_TO_REASONING_OFF} == GPT_PARAMS_TIED_TO_REASONING_OFF


def test_split_reasoning_tag_splits_leading_tag():
    assert split_reasoning_tag("<reasoning>plan it\n</reasoning>\n\nHello") == ("plan it\n", "Hello")


def test_split_reasoning_tag_drops_an_empty_tag():
    assert split_reasoning_tag("<reasoning></reasoning>Hello") == (None, "Hello")


@pytest.mark.parametrize(
    "content",
    [
        "<reasoning>plan it\n</reasoning>\n\nHello",
        "<reasoning>never closed",
        "<reas",
        "Hello <reasoning>later</reasoning>",
        "<reasoning></reasoning>",
        "<reasoning>91 is 7</reasoning><reasoning> times 1</reasoning>\n<reasoning>3</reasoning>\n\nNo.",
    ],
)
@pytest.mark.parametrize("chunk_size", [1, 3, 7])
def test_split_reasoning_tag_matches_the_streamed_split(content, chunk_size):
    chunks = [content[start : start + chunk_size] for start in range(0, len(content), chunk_size)]
    streamed_reasoning, streamed_content = _run_splitter(chunks)

    assert split_reasoning_tag(content) == (streamed_reasoning or None, streamed_content)


def test_split_reasoning_tag_passes_plain_content_through():
    assert split_reasoning_tag("Hello") == (None, "Hello")


def test_split_reasoning_tag_ignores_tag_after_content_starts():
    content = "Hello <reasoning>not mine</reasoning>"
    assert split_reasoning_tag(content) == (None, content)


def _run_splitter(chunks):
    state = ReasoningTagSplitter()
    reasoning = ""
    content = ""
    for chunk in chunks:
        state, fed_reasoning, fed_content = state.feed(chunk)
        reasoning += fed_reasoning
        content += fed_content
    state, flushed_reasoning, flushed_content = state.flush()
    return reasoning + flushed_reasoning, content + flushed_content


def test_reasoning_tag_splitter_handles_tags_split_across_chunks():
    assert _run_splitter(["<reas", "oning>I think", " so</reas", "oning>\n\nHel", "lo"]) == ("I think so", "Hello")


def test_reasoning_tag_splitter_joins_reasoning_wrapped_per_chunk():
    chunks = [
        "<reasoning>91 is 7</reasoning>",
        "<reasoning> times 1</reasoning>",
        "<reasoning>3</reasoning>",
        "\n\nNo.",
    ]
    assert _run_splitter(chunks) == ("91 is 7 times 13", "No.")


def test_reasoning_tag_splitter_passes_plain_content_through():
    assert _run_splitter(["Hel", "lo <reasoning>later</reasoning>"]) == ("", "Hello <reasoning>later</reasoning>")


def test_reasoning_tag_splitter_flushes_unclosed_reasoning():
    assert _run_splitter(["<reasoning>never clo", "sed"]) == ("never closed", "")


def test_reasoning_tag_splitter_releases_a_false_tag_prefix():
    assert _run_splitter(["<", "b>x"]) == ("", "<b>x")


def _stream_chunk(delta, finish_reason=None, index=0, model="openai.gpt-oss-20b-1:0"):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 1733529600,
        "model": model,
        "choices": [{"index": index, "delta": delta, "finish_reason": finish_reason}],
    }


def test_streaming_handler_splits_reasoning_deltas_per_choice(local_cost_map):
    handler = BedrockRuntimeChatCompletionsStreamingHandler(streaming_response=iter(()), sync_stream=True)

    first = handler.chunk_parser(_stream_chunk({"role": "assistant", "content": "<reasoning>I think"}))
    assert first.choices[0].delta.reasoning_content == "I think"
    assert not first.choices[0].delta.content

    second = handler.chunk_parser(_stream_chunk({"content": " so</reasoning>\n\nHello"}))
    assert second.choices[0].delta.reasoning_content == " so"
    assert second.choices[0].delta.content == "Hello"

    tool_call = {"index": 0, "id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    third = handler.chunk_parser(_stream_chunk({"content": None, "tool_calls": [tool_call]}))
    assert third.choices[0].delta.tool_calls[0].function.name == "get_weather"

    last = handler.chunk_parser(_stream_chunk({}, finish_reason="stop"))
    assert last.choices[0].finish_reason == "stop"


def _reasoning_of(parsed):
    return getattr(parsed.choices[0].delta, "reasoning_content", None)


def test_streaming_handler_keeps_split_state_per_choice_index(local_cost_map):
    handler = BedrockRuntimeChatCompletionsStreamingHandler(streaming_response=iter(()), sync_stream=True)

    opened = handler.chunk_parser(_stream_chunk({"content": "<reasoning>first"}, index=0))
    assert _reasoning_of(opened) == "first"

    plain = handler.chunk_parser(_stream_chunk({"content": "plain answer"}, index=1))
    assert _reasoning_of(plain) is None
    assert plain.choices[0].delta.content == "plain answer"

    still_reasoning = handler.chunk_parser(_stream_chunk({"content": " more"}, index=0))
    assert _reasoning_of(still_reasoning) == " more"
    assert not still_reasoning.choices[0].delta.content


def test_streaming_handler_flushes_held_text_on_an_empty_final_delta(local_cost_map):
    handler = BedrockRuntimeChatCompletionsStreamingHandler(streaming_response=iter(()), sync_stream=True)

    held = handler.chunk_parser(_stream_chunk({"content": "<reas"}))
    assert not held.choices[0].delta.content

    final = handler.chunk_parser(_stream_chunk({}, finish_reason="stop"))
    assert final.choices[0].delta.content == "<reas"
    assert _reasoning_of(final) is None

    unclosed = BedrockRuntimeChatCompletionsStreamingHandler(streaming_response=iter(()), sync_stream=True)
    unclosed.chunk_parser(_stream_chunk({"content": "<reasoning>almost done</reas"}))
    drained = unclosed.chunk_parser(_stream_chunk({}, finish_reason="length"))
    assert _reasoning_of(drained) == "</reas"


def test_gpt_oss_completion_hits_chat_completions_and_splits_reasoning(local_cost_map, fake_aws_env):
    requests, client = _recording_client(
        json=_chat_completion_json("<reasoning>plan</reasoning>\n\nHi", "openai.gpt-oss-20b-1:0")
    )
    response = litellm.completion(
        model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        max_tokens=64,
        reasoning_effort="low",
        tools=[GET_WEATHER_TOOL],
        client=client,
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions"
    body = json.loads(requests[0].content)
    assert body["model"] == "openai.gpt-oss-20b-1:0"
    assert body["max_completion_tokens"] == 64
    assert "max_tokens" not in body
    assert body["reasoning_effort"] == "low"
    assert body["tools"] == [GET_WEATHER_TOOL]
    assert response.choices[0].message.reasoning_content == "plan"
    assert response.choices[0].message.content == "Hi"


RESPONSES_TOOL_CALL_JSON = {
    "id": "resp_test",
    "object": "response",
    "created_at": 1733529600,
    "status": "completed",
    "output": [
        {
            "type": "function_call",
            "id": "fc_0",
            "call_id": "call_0",
            "name": "get_weather",
            "arguments": '{"city": "Paris"}',
            "status": "completed",
        }
    ],
    "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
}


@pytest.mark.parametrize(
    "model", ["bedrock/chat_completions/global.openai.gpt-5.6-sol", "bedrock/global.openai.gpt-6-sol"]
)
async def test_gpt56_and_newer_tools_with_reasoning_effort_bridge_to_runtime_responses(
    local_cost_map, fake_aws_env, model
):
    requests, client = _async_recording_client(json={**RESPONSES_TOOL_CALL_JSON, "model": model})
    response = await litellm.acompletion(
        model=model,
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        temperature=0.2,
        drop_params=True,
        client=client,
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/responses"
    body = json.loads(requests[0].content)
    assert body["model"] == model.removeprefix("bedrock/").removeprefix("chat_completions/")
    assert body["reasoning"] == {"effort": "low"}
    assert [tool["name"] for tool in body["tools"]] == ["get_weather"]
    assert "temperature" not in body
    assert body["store"] is False
    assert body["include"] == ["reasoning.encrypted_content"]
    assert response.object == "chat.completion"
    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert response._hidden_params["response_cost"] > 0


async def test_a_provider_specific_param_keeps_converse_and_reaches_the_model(local_cost_map, fake_aws_env):
    requests, client = _async_recording_client(json=CONVERSE_JSON)
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        foo_bar=1,
        client=client,
    )

    assert [request.url.raw_path for request in requests] == [b"/model/global.openai.gpt-6-sol/converse"]
    assert json.loads(requests[0].content)["additionalModelRequestFields"]["foo_bar"] == 1


@pytest.mark.parametrize("store_param", [{"store": True}, {"extra_body": {"store": True}}])
async def test_tools_with_reasoning_bridge_stores_only_when_the_caller_asks(local_cost_map, fake_aws_env, store_param):
    requests, client = _async_recording_client(json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"})
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        client=client,
        **store_param,
    )

    body = json.loads(requests[0].content)
    assert body["store"] is True
    assert "include" not in body


@pytest.mark.parametrize(
    "store_param",
    [{}, {"store": False}, {"extra_body": {"store": False}}, {"store": True, "extra_body": {"store": False}}],
)
async def test_tools_with_reasoning_bridge_asks_for_encrypted_reasoning_whenever_store_is_off(
    local_cost_map, fake_aws_env, store_param
):
    requests, client = _async_recording_client(json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"})
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        client=client,
        **store_param,
    )

    body = json.loads(requests[0].content)
    assert body["store"] is False
    assert body["include"] == ["reasoning.encrypted_content"]


@pytest.mark.parametrize(
    "include_param",
    [
        {"include": ["file_search_call.results"]},
        {"extra_body": {"include": ["file_search_call.results"]}},
    ],
)
async def test_tools_with_reasoning_bridge_keeps_encrypted_reasoning_beside_a_requested_include(
    local_cost_map, fake_aws_env, include_param
):
    requests, client = _async_recording_client(json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"})
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        client=client,
        **include_param,
    )

    body = json.loads(requests[0].content)
    assert body["store"] is False
    assert body["include"] == ["file_search_call.results", "reasoning.encrypted_content"]


async def test_tools_with_reasoning_bridge_sends_a_tool_reference_result_as_its_tool_name_like_converse(
    local_cost_map, fake_aws_env
):
    requests, client = _async_recording_client(json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"})
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[
            {"role": "user", "content": "find a web tool"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "ToolSearch", "arguments": "{}"}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "tool_reference", "tool_name": "WebSearch"}],
            },
        ],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        client=client,
    )

    body = json.loads(requests[0].content)
    tool_output = next(item for item in body["input"] if item["type"] == "function_call_output")
    assert tool_output["output"] == [{"type": "input_text", "text": "WebSearch"}]


@pytest.mark.parametrize(
    ("history", "path"),
    [
        (
            {"role": "assistant", "content": [{"type": "text", "text": "which day?"}]},
            b"/openai/v1/responses",
        ),
        (
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "which day?"}, {"type": "custom_note", "note": "field-value"}],
            },
            b"/model/global.openai.gpt-6-sol/converse",
        ),
        (
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what colour is this?"},
                    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
                ],
            },
            b"/model/global.openai.gpt-6-sol/converse",
        ),
        (
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "which day?"}, {"type": ["custom_note"], "note": "field-value"}],
            },
            b"/model/global.openai.gpt-6-sol/converse",
        ),
    ],
    ids=["text", "unknown", "video_url", "type_is_a_list"],
)
async def test_a_content_part_the_responses_bridge_has_no_shape_for_keeps_converse(
    local_cost_map, fake_aws_env, history, path
):
    requests, client = _async_recording_client(
        json=CONVERSE_JSON
        if path.endswith(b"/converse")
        else {**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"}
    )
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}, history, {"role": "user", "content": "tomorrow"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        client=client,
    )

    assert [request.url.raw_path for request in requests] == [path]
    assert b"field-value" not in requests[0].content


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "streamed"])
async def test_tools_with_reasoning_bridge_returns_the_provider_response_headers(local_cost_map, fake_aws_env, stream):
    reply_kwargs: Final = (
        {
            "content": _responses_stream_with_reasoning("bedrock-minted", "global.openai.gpt-6-sol"),
            "headers": {"content-type": "text/event-stream", "x-amzn-requestid": "req-1"},
        }
        if stream
        else {
            "json": _responses_reply_with_reasoning("bedrock-minted", "global.openai.gpt-6-sol"),
            "headers": {"x-amzn-requestid": "req-1"},
        }
    )
    _, response = await _bedrock_turn([{"role": "user", "content": "weather in Paris"}], **reply_kwargs)

    assert response._hidden_params["additional_headers"]["llm_provider-x-amzn-requestid"] == "req-1"


async def test_tools_with_reasoning_and_a_param_the_bridge_drops_fail_like_converse_without_drop_params(
    local_cost_map, fake_aws_env
):
    requests, client = _async_recording_client(json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"})
    with pytest.raises(litellm.UnsupportedParamsError, match="seed"):
        await litellm.acompletion(
            model="bedrock/global.openai.gpt-6-sol",
            messages=[{"role": "user", "content": "weather in Paris"}],
            tools=[GET_WEATHER_TOOL],
            reasoning_effort="low",
            seed=7,
            client=client,
        )

    assert requests == []


@pytest.mark.parametrize(
    "runtime_endpoint_param, runtime_endpoint_env, expected_host",
    [
        ("https://vpce-param.example.com", None, "vpce-param.example.com"),
        (None, "https://vpce-env.example.com", "vpce-env.example.com"),
        (None, None, "proxy.example.com"),
    ],
)
async def test_tools_with_reasoning_bridge_goes_to_the_host_converse_would(
    local_cost_map, fake_aws_env, monkeypatch, runtime_endpoint_param, runtime_endpoint_env, expected_host
):
    if runtime_endpoint_env:
        monkeypatch.setenv("AWS_BEDROCK_RUNTIME_ENDPOINT", runtime_endpoint_env)
    params = {
        "model": "bedrock/global.openai.gpt-6-sol",
        "messages": [{"role": "user", "content": "weather in Paris"}],
        "reasoning_effort": "low",
        "api_base": "https://proxy.example.com",
        "aws_bedrock_runtime_endpoint": runtime_endpoint_param,
    }
    converse_requests, converse_client = _async_recording_client(json=CONVERSE_JSON)
    await litellm.acompletion(**params, tools=[_weather_tool_named("get weather!")], client=converse_client)
    bridge_requests, bridge_client = _async_recording_client(
        json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"}
    )
    await litellm.acompletion(**params, tools=[GET_WEATHER_TOOL], client=bridge_client)

    assert converse_requests[0].url.raw_path.endswith(b"/converse")
    assert bridge_requests[0].url.path == "/openai/v1/responses"
    assert bridge_requests[0].url.host == converse_requests[0].url.host == expected_host


async def test_tools_with_reasoning_and_a_name_openai_rejects_keep_converse_and_its_name_mapping(
    local_cost_map, fake_aws_env
):
    requests, client = _async_recording_client(json=CONVERSE_JSON)
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[_weather_tool_named("get weather!")],
        reasoning_effort="low",
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/global.openai.gpt-6-sol/converse")
    assert json.loads(requests[0].content)["toolConfig"]["tools"][0]["toolSpec"]["name"] == "get_weather_"


async def test_a_caller_param_named_like_the_bridge_flag_neither_crashes_nor_steers_the_route(
    local_cost_map, fake_aws_env
):
    requests, client = _async_recording_client(json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"})
    response = await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        _litellm_responses_api_bridge_allowed=False,
        client=client,
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/responses"
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"


async def test_tools_with_reasoning_bridge_keeps_the_reasoning_summary_alias(local_cost_map, fake_aws_env):
    requests, client = _async_recording_client(json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"})
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        extra_body={"reasoningSummary": "auto"},
        client=client,
    )

    assert json.loads(requests[0].content)["reasoning"] == {"effort": "low", "summary": "auto"}


def test_sync_tools_with_reasoning_stay_on_converse(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=CONVERSE_JSON)
    litellm.completion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/global.openai.gpt-6-sol/converse")


async def test_tools_with_an_object_reasoning_effort_stay_on_converse_like_main(local_cost_map, fake_aws_env):
    requests, client = _async_recording_client(json=CONVERSE_JSON)
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort={"effort": "low", "summary": "auto"},
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/global.openai.gpt-6-sol/converse")


def _responses_reply_with_reasoning(encrypted_content: str, model: str) -> dict:
    return {
        **RESPONSES_TOOL_CALL_JSON,
        "model": model,
        "output": [
            {"type": "reasoning", "id": "rs_0", "encrypted_content": encrypted_content, "summary": []},
            *RESPONSES_TOOL_CALL_JSON["output"],
        ],
    }


def _responses_stream_with_reasoning(encrypted_content: str, model: str) -> bytes:
    completed: Final = {
        "type": "response.completed",
        "response": _responses_reply_with_reasoning(encrypted_content, model),
    }
    return f"event: response.completed\ndata: {json.dumps(completed)}\n\n".encode()


async def _bedrock_turn(
    history: list, model: str = "global.openai.gpt-6-sol", **response_kwargs
) -> tuple[list[httpx.Request], object]:
    requests, client = _async_recording_client(**response_kwargs)
    response = await litellm.acompletion(
        model=f"bedrock/{model}",
        messages=history,
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        stream="text/event-stream" in response_kwargs.get("headers", {}).values(),
        client=client,
    )
    return requests, response


async def _openai_turn(history: list, reply: dict) -> tuple[list[httpx.Request], object]:
    requests, client = _async_recording_client(json=reply)
    response = await litellm.acompletion(
        model="openai/gpt-5.5-pro",
        api_key="x",
        api_base="http://127.0.0.1:9",
        messages=history,
        tools=[GET_WEATHER_TOOL],
        client=client,
    )
    return requests, response


def _history_after(reasoning_items: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "weather in Paris"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_items": [dict(item) for item in reasoning_items],
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "14C, light rain"},
    ]


def _replayed_reasoning(request: httpx.Request) -> list:
    return [
        item.get("encrypted_content")
        for item in json.loads(request.content)["input"]
        if item.get("type") == "reasoning"
    ]


async def _streamed_reasoning_items(response) -> list:
    deltas: Final = [chunk.choices[0].delta async for chunk in response if chunk.choices]
    return [item for delta in deltas for item in getattr(delta, "reasoning_items", None) or ()]


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "streamed"])
async def test_reasoning_bedrock_minted_replays_to_bedrock_but_never_to_openai(local_cost_map, fake_aws_env, stream):
    reply_kwargs: Final = (
        {
            "content": _responses_stream_with_reasoning("bedrock-minted", "global.openai.gpt-6-sol"),
            "headers": {"content-type": "text/event-stream"},
        }
        if stream
        else {"json": _responses_reply_with_reasoning("bedrock-minted", "global.openai.gpt-6-sol")}
    )
    _, first = await _bedrock_turn([{"role": "user", "content": "weather in Paris"}], **reply_kwargs)
    reasoning_items: Final = (
        await _streamed_reasoning_items(first) if stream else list(first.choices[0].message.reasoning_items)
    )
    history: Final = _history_after(reasoning_items)

    to_bedrock, _ = await _bedrock_turn(history, json=RESPONSES_TOOL_CALL_JSON)
    to_openai, _ = await _openai_turn(history, {**RESPONSES_TOOL_CALL_JSON, "model": "gpt-5.5-pro"})

    assert len(reasoning_items) == 1
    assert _replayed_reasoning(to_bedrock[0]) == ["bedrock-minted"]
    assert _replayed_reasoning(to_openai[0]) == []


async def test_reasoning_one_bedrock_model_minted_never_replays_to_another(local_cost_map, fake_aws_env):
    _, first = await _bedrock_turn(
        [{"role": "user", "content": "weather in Paris"}],
        json=_responses_reply_with_reasoning("gpt-6-minted", "global.openai.gpt-6-sol"),
    )
    history: Final = _history_after(first.choices[0].message.reasoning_items)

    to_same_model, _ = await _bedrock_turn(history, json=RESPONSES_TOOL_CALL_JSON)
    to_same_model_us_profile, _ = await _bedrock_turn(
        history, model="us.openai.gpt-6-sol", json=RESPONSES_TOOL_CALL_JSON
    )
    to_other_model, _ = await _bedrock_turn(history, model="us.openai.gpt-5.6-sol", json=RESPONSES_TOOL_CALL_JSON)

    assert _replayed_reasoning(to_same_model[0]) == ["gpt-6-minted"]
    assert _replayed_reasoning(to_same_model_us_profile[0]) == ["gpt-6-minted"]
    assert _replayed_reasoning(to_other_model[0]) == []


async def test_reasoning_openai_minted_replays_to_openai_but_never_to_bedrock(local_cost_map, fake_aws_env):
    _, first = await _openai_turn(
        [{"role": "user", "content": "weather in Paris"}],
        _responses_reply_with_reasoning("openai-minted", "gpt-5.5-pro"),
    )
    history: Final = _history_after(first.choices[0].message.reasoning_items)

    to_openai, _ = await _openai_turn(history, {**RESPONSES_TOOL_CALL_JSON, "model": "gpt-5.5-pro"})
    to_bedrock, _ = await _bedrock_turn(history, json=RESPONSES_TOOL_CALL_JSON)

    assert _replayed_reasoning(to_openai[0]) == ["openai-minted"]
    assert _replayed_reasoning(to_bedrock[0]) == []


async def test_async_tools_with_reasoning_bridge_uses_the_supplied_client(local_cost_map, fake_aws_env):
    requests: Final[list[httpx.Request]] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"})

    response = await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(handle)),
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/responses"
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"


class _FrozenCredentials:
    access_key = "AKIDLEGACYCLIENT"
    secret_key = "legacy-secret"
    token = None


class _LegacyCredentials:
    def get_frozen_credentials(self):
        return _FrozenCredentials()


class _LegacyBedrockClient:
    class meta:
        region_name = "eu-west-1"

    def _get_credentials(self):
        return _LegacyCredentials()


async def test_tools_with_reasoning_and_a_legacy_aws_bedrock_client_stay_on_converse(local_cost_map, fake_aws_env):
    requests, client = _async_recording_client(json=CONVERSE_JSON)
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        aws_bedrock_client=_LegacyBedrockClient(),
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/global.openai.gpt-6-sol/converse")
    assert requests[0].url.host == "bedrock-runtime.eu-west-1.amazonaws.com"
    assert "Credential=AKIDLEGACYCLIENT/" in requests[0].headers["Authorization"]


def test_responses_forced_onto_chat_completions_serves_tools_with_reasoning_on_converse(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=CONVERSE_JSON)
    litellm.responses(
        model="bedrock/global.openai.gpt-6-sol",
        input="weather in Paris",
        tools=[{"type": "function", "name": "get_weather", "parameters": GET_WEATHER_TOOL["function"]["parameters"]}],
        reasoning={"effort": "low"},
        use_chat_completions_api=True,
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/global.openai.gpt-6-sol/converse")
    body = json.loads(requests[0].content)
    assert body["additionalModelRequestFields"] == {"reasoning": {"effort": "low"}}
    assert body["toolConfig"]["tools"][0]["toolSpec"]["name"] == "get_weather"


def test_gpt56_tools_with_reasoning_none_stay_on_chat_completions(local_cost_map, fake_aws_env):
    tool_calls = [
        {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
    ]
    requests, client = _recording_client(json=_chat_completion_json(None, "global.openai.gpt-5.6-sol", tool_calls))
    response = litellm.completion(
        model="bedrock/chat_completions/global.openai.gpt-5.6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="none",
        max_tokens=64,
        client=client,
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions"
    body = json.loads(requests[0].content)
    assert body["tools"] == [GET_WEATHER_TOOL]
    assert body["reasoning_effort"] == "none"
    assert body["max_completion_tokens"] == 64
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"


@pytest.mark.parametrize("model", ["global.openai.gpt-6-sol", "us.openai.gpt-5.6-sol", "us.openai.gpt-6.1-sol"])
def test_gpt_56_and_newer_completion_without_the_prefix_posts_runtime_chat_completions(
    local_cost_map, fake_aws_env, model
):
    requests, client = _recording_client(json=_chat_completion_json("ok", model))
    response = litellm.completion(
        model=f"bedrock/{model}",
        messages=[{"role": "user", "content": "hello"}],
        reasoning_effort="low",
        client=client,
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions"
    body = json.loads(requests[0].content)
    assert body["model"] == model
    assert body["reasoning_effort"] == "low"
    assert "inferenceConfig" not in body
    assert response.choices[0].message.content == "ok"
    assert response._hidden_params["response_cost"] > 0


def test_gpt6_without_the_prefix_guardrail_config_goes_to_converse(local_cost_map, fake_aws_env):
    guardrail = {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}
    requests, client = _recording_client(json=CONVERSE_JSON)
    litellm.completion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "hello"}],
        guardrailConfig=guardrail,
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/global.openai.gpt-6-sol/converse")
    assert json.loads(requests[0].content)["guardrailConfig"] == guardrail


@pytest.mark.parametrize(
    "converse_only_param",
    [
        {"guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}},
        {"performanceConfig": {"latency": "optimized"}},
        {"requestMetadata": {"team": "search"}},
        {"serviceTier": {"type": "priority"}},
    ],
    ids=lambda param: next(iter(param)),
)
def test_converse_only_request_keys_go_to_converse(local_cost_map, fake_aws_env, converse_only_param):
    requests, client = _recording_client(json=CONVERSE_JSON)
    litellm.completion(
        model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        client=client,
        **converse_only_param,
    )

    assert requests[0].url.raw_path.endswith(b"/model/openai.gpt-oss-20b-1%3A0/converse")
    ((key, value),) = converse_only_param.items()
    assert json.loads(requests[0].content)[key] == value


def test_converse_only_keys_cover_every_converse_config_block():
    assert set(litellm.AmazonConverseConfig.get_config_blocks()) <= BEDROCK_CONVERSE_ONLY_REQUEST_KEYS


def test_operator_owned_request_metadata_goes_to_converse(local_cost_map, fake_aws_env, monkeypatch):
    monkeypatch.setattr(litellm, "bedrock_request_metadata_fields", ["user_api_key_team_alias"])
    requests, client = _recording_client(json=CONVERSE_JSON)
    litellm.completion(
        model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        metadata={"user_api_key_team_alias": "search"},
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/openai.gpt-oss-20b-1%3A0/converse")
    assert json.loads(requests[0].content)["requestMetadata"] == {"user_api_key_team_alias": "search"}


def test_dropped_converse_only_key_keeps_the_request_on_chat_completions(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=_chat_completion_json("ok", "openai.gpt-oss-20b-1:0"))
    litellm.completion(
        model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        guardrailConfig={"guardrailIdentifier": "gr-1", "guardrailVersion": "1"},
        additional_drop_params=["guardrailConfig"],
        max_tokens=8,
        client=client,
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions"
    body = json.loads(requests[0].content)
    assert "guardrailConfig" not in body
    assert body["max_completion_tokens"] == 8
    assert "inferenceConfig" not in body


def test_dropped_tools_keep_gpt56_reasoning_request_on_chat_completions(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=_chat_completion_json("ok", "global.openai.gpt-5.6-sol"))
    litellm.completion(
        model="bedrock/chat_completions/global.openai.gpt-5.6-sol",
        messages=[{"role": "user", "content": "hello"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        additional_drop_params=["tools"],
        client=client,
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions"
    body = json.loads(requests[0].content)
    assert "tools" not in body
    assert body["reasoning_effort"] == "low"


def test_legacy_functions_stay_on_chat_completions(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=_chat_completion_json("ok", "openai.gpt-oss-20b-1:0"))
    litellm.completion(
        model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        functions=[GET_WEATHER_TOOL["function"]],
        client=client,
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions"
    assert json.loads(requests[0].content)["functions"] == [GET_WEATHER_TOOL["function"]]


def test_gpt56_legacy_functions_with_reasoning_fall_back_to_converse(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=CONVERSE_JSON)
    with pytest.raises(litellm.UnsupportedParamsError, match="functions"):
        litellm.completion(
            model="bedrock/chat_completions/global.openai.gpt-5.6-sol",
            messages=[{"role": "user", "content": "hello"}],
            functions=[GET_WEATHER_TOOL["function"]],
            reasoning_effort="low",
            client=client,
        )
    litellm.completion(
        model="bedrock/chat_completions/global.openai.gpt-5.6-sol",
        messages=[{"role": "user", "content": "hello"}],
        functions=[GET_WEATHER_TOOL["function"]],
        reasoning_effort="low",
        drop_params=True,
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/global.openai.gpt-5.6-sol/converse")
    body = json.loads(requests[0].content)
    assert "functions" not in body
    assert "toolConfig" not in body


def test_grok_thinking_block_is_served_by_converse(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=CONVERSE_JSON)
    thinking = {"type": "enabled", "budget_tokens": 1024}
    litellm.completion(
        model="bedrock/chat_completions/us.xai.grok-4.6",
        messages=[{"role": "user", "content": "hello"}],
        thinking=thinking,
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/us.xai.grok-4.6/converse")
    assert json.loads(requests[0].content)["additionalModelRequestFields"]["thinking"] == thinking


def test_converse_fallback_validates_against_converse_params(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=CONVERSE_JSON)
    guardrail = {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}
    with pytest.raises(litellm.UnsupportedParamsError, match="seed"):
        litellm.completion(
            model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
            messages=[{"role": "user", "content": "hello"}],
            guardrailConfig=guardrail,
            seed=7,
            client=client,
        )
    litellm.completion(
        model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        guardrailConfig=guardrail,
        seed=7,
        drop_params=True,
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/openai.gpt-oss-20b-1%3A0/converse")
    assert "seed" not in json.loads(requests[0].content)


def test_n_is_rejected_before_reaching_chat_completions(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=_chat_completion_json("ok", "openai.gpt-oss-20b-1:0"))
    with pytest.raises(litellm.UnsupportedParamsError, match="'n'"):
        litellm.completion(
            model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
            messages=[{"role": "user", "content": "hello"}],
            n=2,
            client=client,
        )
    litellm.completion(
        model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        n=2,
        drop_params=True,
        client=client,
    )

    assert "n" not in json.loads(requests[0].content)


def _sse(chunks):
    return ("".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n").encode()


def test_gpt_oss_streaming_completion_splits_reasoning(local_cost_map, fake_aws_env):
    chunks = (
        _stream_chunk({"role": "assistant", "content": "<reasoning>plan"}),
        _stream_chunk({"content": "</reasoning>\n\nHi"}),
        _stream_chunk({}, finish_reason="stop"),
    )
    requests, client = _recording_client(content=_sse(chunks), headers={"content-type": "text/event-stream"})
    stream = litellm.completion(
        model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
        client=client,
    )
    deltas = [chunk.choices[0].delta for chunk in stream]

    assert [str(request.url) for request in requests] == [
        "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions"
    ]
    assert json.loads(requests[0].content)["stream"] is True
    assert "".join(getattr(delta, "reasoning_content", None) or "" for delta in deltas) == "plan"
    assert "".join(delta.content or "" for delta in deltas) == "Hi"


def test_streaming_handler_keeps_native_reasoning_next_to_the_tagged_split(local_cost_map):
    handler = BedrockRuntimeChatCompletionsStreamingHandler(streaming_response=iter(()), sync_stream=True)
    parsed = handler.chunk_parser(
        _stream_chunk({"reasoning": "native ", "content": "<reasoning>tagged</reasoning>Hi"}, finish_reason="stop")
    )

    assert parsed.choices[0].delta.reasoning_content == "native tagged"
    assert parsed.choices[0].delta.content == "Hi"


RESPONSE_FORMAT_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer",
        "schema": {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]},
        "strict": True,
    },
}


class Answer(BaseModel):
    word: str


@pytest.mark.parametrize(
    "model", ["chat_completions/openai.gpt-oss-20b-1:0", "bedrock/chat_completions/openai.gpt-oss-120b-1:0"]
)
@pytest.mark.parametrize(
    "response_format, expected_route",
    [
        (RESPONSE_FORMAT_JSON_SCHEMA, "converse"),
        ({"type": "json_object"}, "converse"),
        (Answer, "converse"),
        ({"type": "text"}, "chat_completions"),
        (None, "chat_completions"),
    ],
    ids=["json_schema", "json_object", "pydantic", "text", "none"],
)
def test_gpt_oss_response_format_falls_back_to_converse(local_cost_map, model, response_format, expected_route):
    params = {"response_format": response_format}
    assert bedrock_request_needs_converse(model, params) is (expected_route == "converse")
    assert BedrockModelInfo.get_bedrock_route(model, params) == expected_route


RESPONSE_FORMAT_ENFORCING_MODELS = [
    "chat_completions/global.openai.gpt-5.6-sol",
    "chat_completions/us.xai.grok-4.6",
    "bedrock/chat_completions/us-gov.xai.grok-4.6",
    "global.openai.gpt-6-sol",
    "bedrock/us.openai.gpt-6.1-sol",
]


JSON_OBJECT_WITH_RESPONSE_SCHEMA = {
    "type": "json_object",
    "response_schema": RESPONSE_FORMAT_JSON_SCHEMA["json_schema"]["schema"],
}


@pytest.mark.parametrize("model", RESPONSE_FORMAT_ENFORCING_MODELS)
@pytest.mark.parametrize("response_format", [RESPONSE_FORMAT_JSON_SCHEMA, Answer], ids=["json_schema", "pydantic"])
def test_json_schema_response_format_stays_on_chat_completions_where_aws_enforces_it(
    local_cost_map, model, response_format
):
    params = {"response_format": response_format}
    assert bedrock_request_needs_converse(model, params) is False
    assert BedrockModelInfo.get_bedrock_route(model, params) == "chat_completions"


@pytest.mark.parametrize("model", RESPONSE_FORMAT_ENFORCING_MODELS)
@pytest.mark.parametrize(
    "response_format",
    [{"type": "json_object"}, JSON_OBJECT_WITH_RESPONSE_SCHEMA],
    ids=["json_object", "json_object_with_response_schema"],
)
def test_json_object_keeps_converse_where_aws_would_demand_the_word_json(local_cost_map, model, response_format):
    params = {"response_format": response_format}
    assert bedrock_request_needs_converse(model, params) is True
    assert BedrockModelInfo.get_bedrock_route(model, params) == "converse"


SYNTHETIC_NATIVE_MODEL = "chat_completions/vendor.native-model-v1:0"


@pytest.mark.parametrize(
    "capability_flags, request_params, needs_converse",
    [
        ({}, {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low"}, True),
        ({}, {"tools": [GET_WEATHER_TOOL]}, True),
        ({}, {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "none"}, False),
        (
            {"supports_bedrock_runtime_chat_completions_tools_with_reasoning": True},
            {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "low"},
            False,
        ),
        ({}, {"response_format": RESPONSE_FORMAT_JSON_SCHEMA}, True),
        (
            {"supports_bedrock_runtime_chat_completions_response_format": True},
            {"response_format": RESPONSE_FORMAT_JSON_SCHEMA},
            False,
        ),
        (
            {"supports_bedrock_runtime_chat_completions_response_format": True},
            {"response_format": RESPONSE_FORMAT_JSON_SCHEMA, "tools": [GET_WEATHER_TOOL], "reasoning_effort": "low"},
            True,
        ),
    ],
)
def test_capability_flags_are_read_from_the_cost_map(monkeypatch, capability_flags, request_params, needs_converse):
    entry = {"litellm_provider": "bedrock_converse", **capability_flags}
    monkeypatch.setattr(litellm, "model_cost", {"vendor.native-model-v1:0": entry})
    assert bedrock_request_needs_converse(SYNTHETIC_NATIVE_MODEL, request_params) is needs_converse
    route = bedrock_route_for_request(SYNTHETIC_NATIVE_MODEL, request_params, None)
    assert (route == "chat_completions") is (not needs_converse)


@pytest.mark.parametrize("deployment_mapping", [dict, MappingProxyType])
@pytest.mark.parametrize("provider_kwargs", [{}, {"custom_llm_provider": "bedrock"}])
@pytest.mark.parametrize("catalog_flag", [False, True])
def test_deployment_tools_with_reasoning_controls_wire_route(
    local_cost_map: None,
    fake_aws_env: None,
    monkeypatch: pytest.MonkeyPatch,
    provider_kwargs: dict[str, str],
    catalog_flag: bool,
    deployment_mapping: Callable[[Mapping[str, bool]], Mapping[str, bool]],
) -> None:
    flag: Final = "supports_bedrock_runtime_chat_completions_tools_with_reasoning"
    model_id: Final = "us.moonshotai.kimi-k3.1"
    monkeypatch.setitem(litellm.model_cost, model_id, {**litellm.model_cost[model_id], flag: catalog_flag})
    model: Final = f"chat_completions/{model_id}" if provider_kwargs else f"bedrock/chat_completions/{model_id}"
    openai_reply: Final = _chat_completion_json("ok", model_id)
    reply: Final = {**CONVERSE_JSON, **openai_reply, "usage": {**CONVERSE_JSON["usage"], **openai_reply["usage"]}}
    requests, client = _recording_client(json=reply)
    for deployment, native in (({flag: True}, True), ({}, catalog_flag), ({flag: False}, False)):
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Weather?"}],
            model_info=deployment_mapping(deployment),
            reasoning_effort="high",
            tools=[GET_WEATHER_TOOL],
            client=client,
            **provider_kwargs,
        )
        request: Final = requests[-1]
        body: Final = json.loads(request.content)
        assert "model_info" not in body
        if native:
            assert request.url.path == "/openai/v1/chat/completions"
            assert body["reasoning_effort"] == "high"
            assert body["tools"] == [GET_WEATHER_TOOL]
        else:
            assert request.url.path == f"/model/{model_id}/converse"
            assert body["toolConfig"]["tools"][0]["toolSpec"]["name"] == "get_weather"


@pytest.mark.parametrize(
    "route, extra",
    [
        ("converse", {}),
        ("chat_completions", {"response_format": {"type": "json_object"}}),
        ("chat_completions", {"extra_body": {"performanceConfig": {"latency": "standard"}}}),
    ],
)
def test_tools_with_reasoning_opt_in_preserves_other_converse_requirements(
    local_cost_map: None, route: str, extra: dict[str, object]
) -> None:
    model: Final = f"{route}/us.moonshotai.kimi-k3.1"
    params: Final = {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "high", **extra}
    model_info: Final = {"supports_bedrock_runtime_chat_completions_tools_with_reasoning": True}
    assert bedrock_route_for_request(model, params, None, model_info) == "converse"


@pytest.mark.parametrize(
    "extra",
    [{}, {"extra_body": {"performanceConfig": {"latency": "optimized"}}}, {"extra_body": {"top_k": 5}}],
)
@pytest.mark.parametrize("catalog_flag", [False, True])
def test_deployment_flag_matching_the_catalog_routes_like_no_flag(
    local_cost_map: None, monkeypatch: pytest.MonkeyPatch, catalog_flag: bool, extra: dict[str, object]
) -> None:
    flag: Final = "supports_bedrock_runtime_chat_completions_tools_with_reasoning"
    model_id: Final = "us.moonshotai.kimi-k3.1"
    monkeypatch.setitem(litellm.model_cost, model_id, {**litellm.model_cost[model_id], flag: catalog_flag})
    model: Final = f"chat_completions/{model_id}"
    params: Final = {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "high", **extra}
    assert bedrock_route_for_request(model, params, None, {flag: catalog_flag}) == bedrock_route_for_request(
        model, params, None, {}
    )


@pytest.mark.parametrize("tool_field", ["tools", "functions"])
def test_deployment_reasoning_ignores_dropped_nested_fields_on_wire(
    local_cost_map: None, fake_aws_env: None, monkeypatch: pytest.MonkeyPatch, tool_field: str
) -> None:
    flag: Final = "supports_bedrock_runtime_chat_completions_tools_with_reasoning"
    model_id: Final = "us.moonshotai.kimi-k3.1"
    monkeypatch.setitem(litellm.model_cost, model_id, {**litellm.model_cost[model_id], flag: False})
    requests, client = _recording_client(json=_chat_completion_json("ok", model_id))
    tool_params: Final = {tool_field: [GET_WEATHER_TOOL if tool_field == "tools" else GET_WEATHER_TOOL["function"]]}
    litellm.completion(
        model=f"bedrock/chat_completions/{model_id}",
        messages=[{"role": "user", "content": "Weather?"}],
        model_info={flag: True},
        reasoning_effort="high",
        extra_body={"performanceConfig": {"latency": "standard"}, "user": "nested-drop-control"},
        additional_drop_params=["extra_body.performanceConfig"],
        client=client,
        **tool_params,
    )
    request: Final = requests[0]
    body: Final = json.loads(request.content)
    assert request.url.path == "/openai/v1/chat/completions"
    assert "performanceConfig" not in body
    assert body["user"] == "nested-drop-control"
    assert body[tool_field] == tool_params[tool_field]
    assert body["reasoning_effort"] == "high"


def test_route_for_request_ignores_dropped_params(local_cost_map):
    params = {"response_format": RESPONSE_FORMAT_JSON_SCHEMA, "guardrailConfig": {"guardrailIdentifier": "gr-1"}}
    model = "chat_completions/openai.gpt-oss-20b-1:0"
    assert bedrock_route_for_request(model, params, None) == "converse"
    assert bedrock_route_for_request(model, params, ["guardrailConfig"]) == "converse"
    assert bedrock_route_for_request(model, params, ["guardrailConfig", "response_format"]) == "chat_completions"


@pytest.mark.parametrize("malformed", [5, None])
def test_route_for_request_skips_non_string_drop_entries(local_cost_map: None, malformed: object) -> None:
    params: Final = {
        "tools": [GET_WEATHER_TOOL],
        "reasoning_effort": "high",
        "extra_body": {"performanceConfig": {"latency": "standard"}},
    }
    model: Final = "chat_completions/us.moonshotai.kimi-k3.1"
    model_info: Final = {"supports_bedrock_runtime_chat_completions_tools_with_reasoning": True}
    drops: Final = [malformed, "extra_body.performanceConfig"]
    assert bedrock_route_for_request(model, params, drops, model_info) == "chat_completions"


@pytest.mark.parametrize("model_id", ["us.moonshotai.kimi-k3.1", "openai.gpt-oss-120b-1:0"])
@pytest.mark.parametrize("written, parsed", [("true", True), ("false", False)])
def test_deployment_flag_written_as_string_routes_like_the_boolean(
    local_cost_map: None, model_id: str, written: str, parsed: bool
) -> None:
    flag: Final = "supports_bedrock_runtime_chat_completions_tools_with_reasoning"
    model: Final = f"chat_completions/{model_id}"
    params: Final = {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "high"}
    assert bedrock_route_for_request(model, params, None, {flag: written}) == bedrock_route_for_request(
        model, params, None, {flag: parsed}
    )


@pytest.mark.parametrize(
    "reasoning_effort, deployment_levels, route",
    [
        ("minimal", None, "converse"),
        ({"effort": "minimal"}, None, "converse"),
        ("low", None, "chat_completions"),
        ({"effort": "low"}, None, "converse"),
        ({"effort": "none"}, None, "converse"),
        ("minimal", ["minimal", "low"], "chat_completions"),
        ({"effort": "low"}, ["minimal", "low"], "converse"),
        ("minimal", [], "converse"),
        ("minimal", ["not-a-level"], "converse"),
    ],
)
def test_deployment_flag_keeps_effort_the_catalog_leaves_out_on_converse(
    local_cost_map: None, reasoning_effort: object, deployment_levels: list[str] | None, route: str
) -> None:
    flag: Final = "supports_bedrock_runtime_chat_completions_tools_with_reasoning"
    levels: Final = {} if deployment_levels is None else {"reasoning_effort_levels": deployment_levels}
    params: Final = {"tools": [GET_WEATHER_TOOL], "reasoning_effort": reasoning_effort}
    model_info: Final = {flag: True, **levels}
    assert bedrock_route_for_request("chat_completions/us.moonshotai.kimi-k3.1", params, None, model_info) == route


@pytest.mark.parametrize(
    ("declared", "bridge_allowed", "route"),
    [
        pytest.param(None, True, "responses", id="catalog-rejects-bridges"),
        pytest.param(False, True, "responses", id="deployment-rejects-bridges"),
        pytest.param(True, True, "chat_completions", id="deployment-serves-stays-native"),
        pytest.param(False, False, "converse", id="deployment-rejects-sync-keeps-converse"),
    ],
)
def test_deployment_flag_decides_whether_function_tools_bridge_to_responses(
    local_cost_map: None, declared: bool | None, bridge_allowed: bool, route: str
) -> None:
    flag: Final = "supports_bedrock_runtime_chat_completions_tools_with_reasoning"
    params: Final = {
        "tools": [GET_WEATHER_TOOL],
        "reasoning_effort": "low",
        "_litellm_responses_api_bridge_allowed": bridge_allowed,
    }
    model_info: Final = None if declared is None else {flag: declared}
    assert bedrock_route_for_request("us.openai.gpt-5.6-sol", params, None, model_info) == route
    assert bedrock_request_bridges_to_responses("bedrock", "us.openai.gpt-5.6-sol", params, None, model_info) is (
        route == "responses"
    )


def test_deployment_flag_route_ignores_effort_levels_another_deployment_lists(local_cost_map: None) -> None:
    flagged_info: Final = {"supports_bedrock_runtime_chat_completions_tools_with_reasoning": True}
    litellm.Router(
        model_list=[
            {
                "model_name": "kimi-flagged",
                "litellm_params": {"model": "bedrock/chat_completions/us.moonshotai.kimi-k3.1"},
                "model_info": flagged_info,
            },
            {
                "model_name": "kimi-own-levels",
                "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3.1"},
                "model_info": {"reasoning_effort_levels": ["minimal", "low", "medium", "high"]},
            },
        ]
    )
    params: Final = {"tools": [GET_WEATHER_TOOL], "reasoning_effort": "minimal"}
    route: Final = bedrock_route_for_request("chat_completions/us.moonshotai.kimi-k3.1", params, None, flagged_info)
    assert route == "converse"


def test_gpt_oss_response_format_goes_to_converse_with_json_tool_call(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=CONVERSE_JSON)
    litellm.completion(
        model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "Reply with the single word pong."}],
        response_format=RESPONSE_FORMAT_JSON_SCHEMA,
        max_tokens=64,
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/openai.gpt-oss-20b-1%3A0/converse")
    body = json.loads(requests[0].content)
    assert body["toolConfig"]["tools"][0]["toolSpec"]["name"] == "json_tool_call"
    assert body["toolConfig"]["toolChoice"] == {"tool": {"name": "json_tool_call"}}
    assert body["inferenceConfig"]["maxTokens"] == 64
    assert "response_format" not in body
    assert "max_completion_tokens" not in body


def test_gpt56_response_format_is_sent_as_is_on_chat_completions(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=_chat_completion_json('{"word": "pong"}', "global.openai.gpt-5.6-sol"))
    response = litellm.completion(
        model="bedrock/chat_completions/global.openai.gpt-5.6-sol",
        messages=[{"role": "user", "content": "Reply with the single word pong."}],
        response_format=RESPONSE_FORMAT_JSON_SCHEMA,
        client=client,
    )

    assert str(requests[0].url) == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1/chat/completions"
    assert json.loads(requests[0].content)["response_format"] == RESPONSE_FORMAT_JSON_SCHEMA
    assert response.choices[0].message.content == '{"word": "pong"}'


def test_gpt56_schema_less_json_object_goes_to_converse_without_a_schema_tool(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=CONVERSE_JSON)
    litellm.completion(
        model="bedrock/chat_completions/global.openai.gpt-5.6-sol",
        messages=[{"role": "user", "content": "Reply with the single word pong."}],
        response_format={"type": "json_object"},
        max_tokens=64,
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/global.openai.gpt-5.6-sol/converse")
    body = json.loads(requests[0].content)
    assert "toolConfig" not in body
    assert "response_format" not in body
    assert body["inferenceConfig"]["maxTokens"] == 64


def test_gpt56_json_object_with_response_schema_goes_to_converse_as_a_json_tool(local_cost_map, fake_aws_env):
    requests, client = _recording_client(json=CONVERSE_JSON)
    litellm.completion(
        model="bedrock/chat_completions/global.openai.gpt-5.6-sol",
        messages=[{"role": "user", "content": "Reply with the single word pong."}],
        response_format=JSON_OBJECT_WITH_RESPONSE_SCHEMA,
        max_tokens=64,
        client=client,
    )

    assert requests[0].url.raw_path.endswith(b"/model/global.openai.gpt-5.6-sol/converse")
    body = json.loads(requests[0].content)
    assert body["toolConfig"]["tools"][0]["toolSpec"]["name"] == "json_tool_call"
    assert body["toolConfig"]["toolChoice"] == {"tool": {"name": "json_tool_call"}}
    assert "response_format" not in body


LITERAL_TAGGED_ANSWER = "<reasoning>not thinking</reasoning> Hello"


@pytest.mark.parametrize("model", ["openai.gpt-5.6-sol", "us.xai.grok-4.6"])
def test_streaming_handler_keeps_a_literal_reasoning_tag_outside_gpt_oss(local_cost_map, model):
    handler = BedrockRuntimeChatCompletionsStreamingHandler(streaming_response=iter(()), sync_stream=True)

    opened = handler.chunk_parser({**_stream_chunk({"content": "<reasoning>not thinking"}), "model": model})
    assert opened.choices[0].delta.content == "<reasoning>not thinking"
    assert _reasoning_of(opened) is None

    closed = handler.chunk_parser(
        {**_stream_chunk({"content": "</reasoning> Hello"}, finish_reason="stop"), "model": model}
    )
    assert closed.choices[0].delta.content == "</reasoning> Hello"
    assert _reasoning_of(closed) is None


@pytest.mark.parametrize(
    "model, expected_content, expected_reasoning",
    [
        ("bedrock/global.openai.gpt-5.6-sol", LITERAL_TAGGED_ANSWER, None),
        ("bedrock/chat_completions/us.xai.grok-4.6", LITERAL_TAGGED_ANSWER, None),
        ("bedrock/chat_completions/openai.gpt-oss-20b-1:0", "Hello", "not thinking"),
        ("bedrock/chat_completions/openai.gpt-oss-safeguard-20b", "Hello", "not thinking"),
    ],
)
def test_reasoning_tag_split_applies_to_gpt_oss_answers_only(
    local_cost_map, fake_aws_env, model, expected_content, expected_reasoning
):
    model_id = model.removeprefix("bedrock/").removeprefix("chat_completions/")
    requests, client = _recording_client(json=_chat_completion_json(LITERAL_TAGGED_ANSWER, model_id))

    response = litellm.completion(
        model=model, messages=[{"role": "user", "content": "hello"}], client=client, max_tokens=64
    )

    assert str(requests[0].url).endswith("/openai/v1/chat/completions")
    assert response.choices[0].message.content == expected_content
    assert getattr(response.choices[0].message, "reasoning_content", None) == expected_reasoning


@pytest.mark.parametrize(
    "capability_flags, expected_content, expected_reasoning",
    [
        ({"supports_bedrock_runtime_chat_completions_inline_reasoning": True}, "Hello", "not thinking"),
        ({}, LITERAL_TAGGED_ANSWER, None),
    ],
)
def test_reasoning_tag_split_is_read_from_the_cost_map(
    monkeypatch, fake_aws_env, capability_flags, expected_content, expected_reasoning
):
    model_id = SYNTHETIC_NATIVE_MODEL.removeprefix("chat_completions/")
    monkeypatch.setattr(litellm, "model_cost", {model_id: {"litellm_provider": "bedrock_converse", **capability_flags}})
    requests, client = _recording_client(json=_chat_completion_json(LITERAL_TAGGED_ANSWER, model_id))

    response = litellm.completion(
        model=f"bedrock/{SYNTHETIC_NATIVE_MODEL}",
        messages=[{"role": "user", "content": "hello"}],
        client=client,
        max_tokens=64,
    )

    assert str(requests[0].url).endswith("/openai/v1/chat/completions")
    assert response.choices[0].message.content == expected_content
    assert getattr(response.choices[0].message, "reasoning_content", None) == expected_reasoning

    handler = BedrockRuntimeChatCompletionsStreamingHandler(streaming_response=iter(()), sync_stream=True)
    chunk = handler.chunk_parser(
        {**_stream_chunk({"content": LITERAL_TAGGED_ANSWER}, finish_reason="stop"), "model": model_id}
    )
    assert chunk.choices[0].delta.content == expected_content
    assert _reasoning_of(chunk) == expected_reasoning


def _tool_call(tool_call_id, name):
    return {"id": tool_call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}


def test_positional_tool_call_ids_are_minted_unique_per_response(local_cost_map, fake_aws_env):
    reply = _chat_completion_json(
        None,
        "global.xai.grok-4.7",
        tool_calls=[_tool_call("call_0", "read_a"), _tool_call("call_1", "read_b")],
    )
    _, client = _recording_client(json=reply)
    responses = [
        litellm.completion(
            model="bedrock/chat_completions/global.xai.grok-4.7",
            messages=[{"role": "user", "content": "hello"}],
            client=client,
        )
        for _ in range(2)
    ]

    ids = [tool_call.id for response in responses for tool_call in response.choices[0].message.tool_calls]
    assert len(set(ids)) == 4
    assert all(re.fullmatch(r"call_[0-9a-f]{32}", tool_call_id) for tool_call_id in ids)
    assert [tool_call.function.name for tool_call in responses[0].choices[0].message.tool_calls] == ["read_a", "read_b"]


def test_provider_unique_tool_call_ids_pass_through(local_cost_map, fake_aws_env):
    reply = _chat_completion_json(
        None, "openai.gpt-oss-20b-1:0", tool_calls=[_tool_call("chatcmpl-tool-90090f0c1c521528", "read_a")]
    )
    _, client = _recording_client(json=reply)
    response = litellm.completion(
        model="bedrock/chat_completions/openai.gpt-oss-20b-1:0",
        messages=[{"role": "user", "content": "hello"}],
        client=client,
    )

    assert response.choices[0].message.tool_calls[0].id == "chatcmpl-tool-90090f0c1c521528"


def _streamed_tool_call_ids(tool_call_deltas, model="global.xai.grok-4.7"):
    handler = BedrockRuntimeChatCompletionsStreamingHandler(streaming_response=iter(()), sync_stream=True)
    return [
        tool_call.id
        for delta in tool_call_deltas
        for tool_call in handler.chunk_parser(_stream_chunk({"tool_calls": [delta]}, model=model))
        .choices[0]
        .delta.tool_calls
    ]


def test_streamed_positional_tool_call_ids_are_minted_once_per_tool_call(local_cost_map):
    deltas = [
        {"index": 0, **_tool_call("call_0", "read_a")},
        {"index": 0, "function": {"arguments": '{"x":1}'}},
        {"index": 0, "id": "call_0", "function": {"arguments": "}"}},
        {"index": 1, **_tool_call("call_1", "read_b")},
    ]
    first_stream = _streamed_tool_call_ids(deltas)
    second_stream = _streamed_tool_call_ids(deltas)

    assert first_stream[0] == first_stream[2]
    assert first_stream[1] is None
    assert len({first_stream[0], first_stream[3], second_stream[0], second_stream[3]}) == 4
    assert all(re.fullmatch(r"call_[0-9a-f]{32}", first_stream[i]) for i in (0, 3))


def test_streamed_provider_unique_tool_call_ids_pass_through(local_cost_map):
    assert _streamed_tool_call_ids(
        [{"index": 0, **_tool_call("chatcmpl-tool-8c9232df5019ff4f", "read_a")}], model="openai.gpt-oss-20b-1:0"
    ) == ["chatcmpl-tool-8c9232df5019ff4f"]


def test_streamed_positional_tool_call_ids_are_minted_for_gpt_too(local_cost_map):
    deltas = [{"index": 0, **_tool_call("call_0", "read_a")}, {"index": 1, **_tool_call("call_1", "read_b")}]

    ids = _streamed_tool_call_ids(deltas, model="global.openai.gpt-5.6-sol")

    assert len(set(ids)) == 2
    assert all(re.fullmatch(r"call_[0-9a-f]{32}", tool_call_id) for tool_call_id in ids)


def test_positional_tool_call_ids_are_minted_for_gpt_too(local_cost_map, fake_aws_env):
    reply = _chat_completion_json(
        None, "global.openai.gpt-5.6-sol", tool_calls=[_tool_call("call_0", "read_a"), _tool_call("call_1", "read_b")]
    )
    _, client = _recording_client(json=reply)
    response = litellm.completion(
        model="bedrock/global.openai.gpt-5.6-sol", messages=[{"role": "user", "content": "hello"}], client=client
    )

    ids = [tool_call.id for tool_call in response.choices[0].message.tool_calls]
    assert len(set(ids)) == 2
    assert all(re.fullmatch(r"call_[0-9a-f]{32}", tool_call_id) for tool_call_id in ids)


def test_native_chat_completions_keeps_default_service_tier(
    local_cost_map: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    config: Final = AmazonBedrockRuntimeChatCompletionsConfig()

    result: Final = config.map_openai_params(
        non_default_params={"service_tier": "default"},
        optional_params={},
        model="us.openai.gpt-5.6-terra",
        drop_params=False,
    )

    assert result["service_tier"] == "default"


def _bedrock_openai_chat_models(priced_ultrafast: bool) -> list[str]:
    return sorted(
        key
        for key, entry in litellm.model_cost.items()
        if ".openai.gpt-" in key
        and entry.get("litellm_provider") == "bedrock_converse"
        and ("input_cost_per_token_ultrafast" in entry) is priced_ultrafast
    )


@pytest.mark.parametrize("drop_params", [True, False])
def test_native_chat_completions_sends_ultrafast_for_models_priced_for_it(
    local_cost_map: object, monkeypatch: pytest.MonkeyPatch, drop_params: bool
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    config: Final = AmazonBedrockRuntimeChatCompletionsConfig()
    models: Final = _bedrock_openai_chat_models(priced_ultrafast=True)

    sent: Final = {
        model: config.map_openai_params(
            non_default_params={"service_tier": "ultrafast"}, optional_params={}, model=model, drop_params=drop_params
        ).get("service_tier")
        for model in models
    }

    assert models
    assert sent == dict.fromkeys(models, "ultrafast")


def test_native_chat_completions_refuses_ultrafast_for_models_not_priced_for_it(
    local_cost_map: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    config: Final = AmazonBedrockRuntimeChatCompletionsConfig()
    models: Final = _bedrock_openai_chat_models(priced_ultrafast=False)

    assert models
    for model in models:
        dropped = config.map_openai_params(
            non_default_params={"service_tier": "ultrafast"}, optional_params={}, model=model, drop_params=True
        )
        assert "service_tier" not in dropped
        with pytest.raises(litellm.UnsupportedParamsError) as error:
            config.map_openai_params(
                non_default_params={"service_tier": "ultrafast"}, optional_params={}, model=model, drop_params=False
            )
        assert error.value.status_code == 400
        assert "ultrafast" not in error.value.message.split("one of")[1]


def _sized_schema(max_length: int, max_items: int) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {
            "text": {"type": "string", "maxLength": max_length},
            "tags": {"type": "array", "items": {"type": "string", "maxLength": max_length}, "maxItems": max_items},
        },
        "required": ["text", "tags"],
        "additionalProperties": False,
    }


def _json_schema_response_format(bound: int, strict: Mapping[str, bool]) -> dict[str, object]:
    return {"type": "json_schema", "json_schema": {"name": "reply", "schema": _sized_schema(bound, bound), **strict}}


_STRICT_SETTINGS_AND_SENT_BOUNDS: Final = (({"strict": True}, 10_000), ({"strict": False}, 20_000), ({}, 20_000))


@pytest.mark.asyncio
@pytest.mark.parametrize(("strict", "sent_bound"), _STRICT_SETTINGS_AND_SENT_BOUNDS)
@pytest.mark.parametrize("through_extra_body", [False, True])
@pytest.mark.parametrize("is_async", [False, True])
async def test_native_chat_lowers_only_the_schema_size_limits_bedrock_refuses(
    local_cost_map: object,
    fake_aws_env: object,
    is_async: bool,
    through_extra_body: bool,
    strict: dict[str, bool],
    sent_bound: int,
) -> None:
    requests: Final[list[httpx.Request]] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_chat_completion_json("ok", "us.xai.grok-4.7"))

    transport: Final = httpx.MockTransport(reply)
    output: Final = {"response_format": _json_schema_response_format(20_000, strict)}
    tool: Final = {"name": "save", "parameters": _sized_schema(20_000, 20_000), **strict}
    call: Final = {
        "model": "bedrock/us.xai.grok-4.7",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{"type": "function", "function": tool}],
        **({"extra_body": output} if through_extra_body else output),
    }
    if is_async:
        await litellm.acompletion(client=AsyncHTTPHandler(client=httpx.AsyncClient(transport=transport)), **call)
    else:
        litellm.completion(client=HTTPHandler(client=httpx.Client(transport=transport)), **call)

    (request,) = requests
    assert request.url.path == "/openai/v1/chat/completions"
    sent: Final = json.loads(request.content)
    assert sent["response_format"] == _json_schema_response_format(sent_bound, strict)
    assert sent["tools"][0]["function"]["parameters"] == _sized_schema(20_000, 10_000)


_PROJECT_DENIAL: Final = (
    "User: arn:aws:sts::123456789012:assumed-role/scoped/session is not authorized to perform: bedrock:InvokeModel"
    " on resource: arn:aws:bedrock:us-east-1:123456789012:project/default"
)


@pytest.mark.parametrize(
    ("status_code", "message", "denied"),
    [
        pytest.param(401, _PROJECT_DENIAL, True, id="project-denial-401"),
        pytest.param(403, _PROJECT_DENIAL, True, id="project-denial-403"),
        pytest.param(
            403,
            _PROJECT_DENIAL.replace("bedrock:InvokeModel ", "bedrock:InvokeModelWithResponseStream "),
            True,
            id="streamed-project-denial",
        ),
        pytest.param(
            403,
            _PROJECT_DENIAL.replace("project/default", "inference-profile/us.openai.gpt-5.6-sol"),
            False,
            id="profile-denial",
        ),
        pytest.param(401, "The security token included in the request is invalid", False, id="bad-credentials"),
        pytest.param(500, _PROJECT_DENIAL, False, id="server-error-quoting-the-denial"),
    ],
)
def test_only_a_responses_project_denial_is_retried_on_converse(status_code: int, message: str, denied: bool) -> None:
    error: Final = BedrockError(status_code=status_code, message=message)
    assert is_bedrock_responses_project_access_denial(error) is denied


@pytest.mark.parametrize(
    "store_param,dropped",
    [
        ({"store": True}, ["store"]),
        ({"extra_body": {"store": True}}, ["store"]),
        ({"extra_body": {"store": True}}, ["extra_body.store"]),
        ({"extra_body": {"store": True}}, ["extra_body"]),
    ],
)
async def test_tools_with_reasoning_bridge_never_stores_when_the_deployment_drops_store(
    local_cost_map, fake_aws_env, store_param, dropped
):
    requests, client = _async_recording_client(json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"})
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        additional_drop_params=dropped,
        client=client,
        **store_param,
    )

    assert [request.url.raw_path for request in requests] == [b"/openai/v1/responses"]
    assert json.loads(requests[0].content)["store"] is False


@pytest.mark.parametrize("output_cap", [{"max_output_tokens": 8192}, {"extra_body": {"max_output_tokens": 8192}}])
async def test_a_responses_output_cap_keeps_converse_so_it_cannot_exceed_the_reserved_max_tokens(
    local_cost_map, fake_aws_env, output_cap
):
    requests, client = _async_recording_client(json=CONVERSE_JSON)
    await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        tools=[GET_WEATHER_TOOL],
        reasoning_effort="low",
        max_tokens=16,
        client=client,
        **output_cap,
    )

    assert [request.url.raw_path for request in requests] == [b"/model/global.openai.gpt-6-sol/converse"]
    assert json.loads(requests[0].content)["inferenceConfig"]["maxTokens"] == 16


_SOL_REASONING: Final = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAAA-sol-reasoning"}
_MESSAGES_WEATHER_TOOL: Final = {
    "name": "get_weather",
    "description": "Look up the weather",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}


async def _bridged_messages_turn(model: str, messages: list[dict[str, object]], output: list[dict[str, object]]):
    requests, client = _async_recording_client(
        json={**RESPONSES_TOOL_CALL_JSON, "model": model.split("/", 1)[1], "output": output}
    )
    response = await litellm.anthropic.messages.acreate(
        model=model,
        messages=messages,
        max_tokens=4000,
        tools=[_MESSAGES_WEATHER_TOOL],
        thinking={"type": "enabled", "budget_tokens": 2000},
        client=client,
    )
    return response, requests


async def _sol_turn_one_history() -> list[dict[str, object]]:
    turn_one, _ = await _bridged_messages_turn(
        "bedrock/us.openai.gpt-5.6-sol",
        [{"role": "user", "content": "weather in Oslo"}],
        [_SOL_REASONING, RESPONSES_TOOL_CALL_JSON["output"][0]],
    )
    tool_use_id: Final = next(block["id"] for block in turn_one["content"] if block["type"] == "tool_use")
    return [
        {"role": "user", "content": "weather in Oslo"},
        {"role": "assistant", "content": turn_one["content"]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": "sunny"}]},
    ]


@pytest.mark.parametrize(
    "target_model,replayed",
    [
        ("bedrock/us.openai.gpt-5.6-sol", ["gAAAA-sol-reasoning"]),
        ("bedrock/us.openai.gpt-5.6-terra", []),
        ("openai/gpt-5.4-mini", []),
    ],
)
async def test_messages_replay_sends_bedrock_reasoning_only_to_the_model_that_minted_it(
    local_cost_map, fake_aws_env, monkeypatch, target_model, replayed
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-your-key")
    history: Final = await _sol_turn_one_history()

    _, requests = await _bridged_messages_turn(target_model, history, RESPONSES_TOOL_CALL_JSON["output"])

    assert len(requests) == 1
    assert requests[0].url.path.endswith("/v1/responses")
    assert [
        item["encrypted_content"]
        for item in json.loads(requests[0].content)["input"]
        if item.get("type") == "reasoning"
    ] == replayed
    assert b"litellm_reasoning_origin" not in requests[0].content


@pytest.mark.parametrize("output", [[_SOL_REASONING], []])
async def test_bridged_turn_that_ends_with_reasoning_and_no_answer_returns_an_empty_answer(
    local_cost_map, fake_aws_env, output
):
    response, _ = await _bridged_messages_turn(
        "bedrock/us.openai.gpt-5.6-sol", [{"role": "user", "content": "weather in Oslo"}], output
    )

    assert response["stop_reason"] == "end_turn"
    assert [block["type"] for block in response["content"] if block["type"] != "text"] == [
        "redacted_thinking" for _ in output
    ]


STRICT_WEATHER_TOOL: Final = {"type": "function", "function": {**GET_WEATHER_TOOL["function"], "strict": True}}


def _responses_client_rejecting(rejects, error):
    """A bedrock-runtime Responses API that answers 400 with ``error`` while ``rejects`` holds for the request body."""
    requests: Final[list[httpx.Request]] = []

    async def handle(request):
        requests.append(request)
        if rejects(json.loads(request.content)):
            return httpx.Response(400, json={"error": {"type": "invalid_request_error", "param": None, **error}})
        return httpx.Response(200, json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"})

    return requests, AsyncHTTPHandler(transport=httpx.MockTransport(handle))


def _bridged_weather_call(client, **params):
    return litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        reasoning_effort="low",
        client=client,
        **{"tools": [GET_WEATHER_TOOL], **params},
    )


def _unsupported_tier(tier):
    return {"message": f"'{tier}' is not supported for 'service_tier' on this model", "code": "validation_error"}


_INVALID_STRICT_SCHEMA: Final = {
    "message": "Invalid schema for function 'get_weather': 'additionalProperties' is required to be supplied",
    "code": "invalid_function_parameters",
}


@pytest.mark.parametrize("tier", ["flex", "priority"])
async def test_bridged_tools_with_reasoning_drop_a_service_tier_the_model_lacks(local_cost_map, fake_aws_env, tier):
    requests, client = _responses_client_rejecting(lambda body: "service_tier" in body, _unsupported_tier(tier))

    response = await _bridged_weather_call(client, service_tier=tier, drop_params=True)

    assert response.choices[0].message.tool_calls[0].function.arguments == '{"city": "Paris"}'
    assert [request.url.path for request in requests] == ["/openai/v1/responses", "/openai/v1/responses"]
    first, second = (json.loads(request.content) for request in requests)
    assert first["service_tier"] == tier
    assert second == {key: value for key, value in first.items() if key != "service_tier"}


async def test_bridged_tools_with_reasoning_keep_a_rejected_service_tier_without_drop_params(
    local_cost_map, fake_aws_env
):
    requests, client = _responses_client_rejecting(lambda body: "service_tier" in body, _unsupported_tier("flex"))

    with pytest.raises(litellm.BadRequestError, match="'flex' is not supported"):
        await _bridged_weather_call(client, service_tier="flex")

    assert len(requests) == 1


async def test_bridged_tools_with_reasoning_drop_strict_from_a_schema_strict_mode_refuses(local_cost_map, fake_aws_env):
    requests, client = _responses_client_rejecting(
        lambda body: any(tool.get("strict") for tool in body["tools"]), _INVALID_STRICT_SCHEMA
    )

    response = await _bridged_weather_call(client, tools=[STRICT_WEATHER_TOOL])

    assert response.choices[0].message.tool_calls[0].function.arguments == '{"city": "Paris"}'
    first, second = (json.loads(request.content) for request in requests)
    assert [tool["strict"] for tool in first["tools"]] == [True]
    assert [(tool["name"], tool["parameters"], bool(tool.get("strict"))) for tool in second["tools"]] == [
        ("get_weather", GET_WEATHER_TOOL["function"]["parameters"], False)
    ]
    assert {**second, "tools": None} == {**first, "tools": None}


async def test_bridged_tools_with_reasoning_drop_both_a_service_tier_and_strict_when_each_is_refused(
    local_cost_map, fake_aws_env
):
    def error_for(body):
        return _unsupported_tier("flex") if "service_tier" in body else _INVALID_STRICT_SCHEMA

    requests: Final[list[httpx.Request]] = []

    async def handle(request):
        requests.append(request)
        body = json.loads(request.content)
        if "service_tier" in body or any(tool.get("strict") for tool in body["tools"]):
            return httpx.Response(400, json={"error": {"type": "invalid_request_error", **error_for(body)}})
        return httpx.Response(200, json={**RESPONSES_TOOL_CALL_JSON, "model": "global.openai.gpt-6-sol"})

    response = await _bridged_weather_call(
        AsyncHTTPHandler(transport=httpx.MockTransport(handle)),
        tools=[STRICT_WEATHER_TOOL],
        service_tier="flex",
        drop_params=True,
    )

    assert response.choices[0].message.tool_calls[0].function.arguments == '{"city": "Paris"}'
    assert len(requests) == 3


@pytest.mark.parametrize(
    ("tools", "error"),
    [
        ([STRICT_WEATHER_TOOL], {"message": "Unsupported parameter: 'reasoning.effort'", "code": "unsupported_value"}),
        ([GET_WEATHER_TOOL], _INVALID_STRICT_SCHEMA),
    ],
    ids=["another_rejection_of_a_strict_tool", "schema_rejected_without_strict"],
)
async def test_bridged_tools_with_reasoning_surface_a_rejection_no_dropped_param_would_cure(
    local_cost_map, fake_aws_env, tools, error
):
    requests, client = _responses_client_rejecting(lambda body: True, error)

    with pytest.raises(litellm.BadRequestError, match=error["code"]):
        await _bridged_weather_call(client, tools=tools, drop_params=True)

    assert len(requests) == 1


_CUT_OFF_REPORT_CALL: Final = {
    "type": "function_call",
    "id": "fc_0",
    "call_id": "call_0",
    "name": "get_weather",
    "arguments": '{"city":"Paris","unit":"cel',
    "status": "incomplete",
}


async def test_bridged_messages_turn_cut_off_by_the_token_limit_keeps_the_arguments_that_arrived_whole(
    local_cost_map, fake_aws_env
):
    requests, client = _async_recording_client(
        json={
            **RESPONSES_TOOL_CALL_JSON,
            "model": "us.openai.gpt-5.6-sol",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [_CUT_OFF_REPORT_CALL],
        }
    )

    response = await litellm.anthropic.messages.acreate(
        model="bedrock/us.openai.gpt-5.6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        max_tokens=40,
        tools=[_MESSAGES_WEATHER_TOOL],
        thinking={"type": "enabled", "budget_tokens": 2000},
        client=client,
    )

    assert len(requests) == 1
    assert response["stop_reason"] == "max_tokens"
    assert [(block["name"], block["input"]) for block in response["content"] if block["type"] == "tool_use"] == [
        ("get_weather", {"city": "Paris"})
    ]


@pytest.mark.parametrize("params", [{"service_tier": "flex", "drop_params": True}, {"tools": [STRICT_WEATHER_TOOL]}])
def test_sync_tools_with_reasoning_stay_on_converse_where_no_param_is_rejected(local_cost_map, fake_aws_env, params):
    requests, client = _recording_client(json=CONVERSE_JSON)

    response = litellm.completion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        reasoning_effort="low",
        client=client,
        **{"tools": [GET_WEATHER_TOOL], **params},
    )

    assert response.choices[0].message.content == "ok"
    assert [request.url.path for request in requests] == ["/model/global.openai.gpt-6-sol/converse"]


async def test_bridged_chat_turn_cut_off_by_the_token_limit_keeps_cost_and_the_arguments_that_arrived_whole(
    local_cost_map, fake_aws_env
):
    _, client = _async_recording_client(
        json={
            **RESPONSES_TOOL_CALL_JSON,
            "model": "global.openai.gpt-6-sol",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [_CUT_OFF_REPORT_CALL],
        }
    )

    response = await litellm.acompletion(
        model="bedrock/global.openai.gpt-6-sol",
        messages=[{"role": "user", "content": "weather in Paris"}],
        reasoning_effort="low",
        tools=[GET_WEATHER_TOOL],
        max_tokens=40,
        client=client,
    )

    assert response.choices[0].finish_reason == "length"
    assert response.choices[0].message.tool_calls[0].function.arguments == '{"city": "Paris"}'
    assert response._hidden_params["response_cost"] > 0
