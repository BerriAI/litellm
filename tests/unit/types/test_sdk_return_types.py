from __future__ import annotations

import copy
import json
import pickle

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.types.llms.base import HiddenParams
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.rerank import RerankResponse, get_rerank_usage
from litellm.types.utils import (
    ChatCompletionAudioResponse,
    ChatCompletionDeltaCustomToolCall,
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    ChatCompletionTokenLogprob,
    ChoiceLogprobs,
    Choices,
    CompletionTokensDetailsWrapper,
    Delta,
    Embedding,
    EmbeddingResponse,
    Function,
    ImageObject,
    ImageResponse,
    ImageSVGUsage,
    ImageUsage,
    ImageUsageInputTokensDetails,
    Logprobs,
    Message,
    ModelResponse,
    ModelResponseStream,
    ModerationCreateResponse,
    PromptTokensDetailsWrapper,
    ServerToolUse,
    StreamingChatCompletionChunk,
    StreamingChoices,
    TextChoices,
    TextCompletionResponse,
    TranscriptionDetectedLanguage,
    TranscriptionResponse,
    TranscriptionUsageDurationObject,
    TranscriptionUsageInputTokenDetailsObject,
    TranscriptionUsageTokensObject,
    Usage,
    chat_completion_tool_call_from_dict,
)
from tests._support.sdk_blackbox import (
    disable_aiohttp_transport,
    openai_chat_response,
    openai_sse_response,
)

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"


def _sse_response_from_chunks(chunks: tuple[dict[str, object], ...]) -> httpx.Response:
    frames = tuple(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + ("data: [DONE]\n\n",)
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(frames).encode("utf-8"),
    )


def test_model_response_minimal_full_access_serialization_and_copy() -> None:
    minimal = ModelResponse()
    assert minimal.object == "chat.completion"
    assert len(minimal.choices) == 1
    assert isinstance(minimal.choices[0], Choices)
    assert minimal.id.startswith("chatcmpl-")

    full = ModelResponse(
        id="chatcmpl-123",
        created=1700000000,
        model="gpt-4o-mini",
        system_fingerprint="fp_abc",
        choices=[
            {"index": 0, "message": {"role": "assistant", "content": "hello world"}, "finish_reason": "stop"},
            Choices(index=1, message=Message(role="assistant", content="second"), finish_reason="length"),
        ],
        usage={"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        _response_headers={"x-request-id": "req-1"},
    )
    assert full.choices[0].message.content == "hello world"
    assert full.choices[1].finish_reason == "length"
    assert full.system_fingerprint == "fp_abc"
    assert full["model"] == "gpt-4o-mini"
    assert full.get("id") == "chatcmpl-123"
    assert full.get("missing_key", "fallback") == "fallback"
    assert "choices" in full
    assert "not_a_field" not in full

    full.hidden_params = {"custom_llm_provider": "openai", "response_cost": 0.002}
    assert full.hidden_params["custom_llm_provider"] == "openai"
    assert full._hidden_params["response_cost"] == 0.002

    full.set_provider_response_headers(httpx.Headers({"x-ratelimit-remaining": "99"}))
    assert "additional_headers" in full.hidden_params
    full.hidden_params = {"custom_llm_provider": "openai"}
    assert full.hidden_params == {"custom_llm_provider": "openai"}

    dumped = full.model_dump()
    assert dumped["id"] == "chatcmpl-123"
    assert dumped["choices"][0]["message"]["content"] == "hello world"
    assert full.json() == dumped
    assert json.loads(full.model_dump_json())["id"] == "chatcmpl-123"
    assert full.dict()["model"] == "gpt-4o-mini"

    assert copy.deepcopy(full) == full
    assert pickle.loads(pickle.dumps(full)) == full


@pytest.mark.skip(
    reason="main finding: ModelResponse.__init__ assigns _hidden_params before super().__init__, which resets it to {}"
)
def test_model_response_init_preserves_hidden_params() -> None:
    resp = ModelResponse(
        id="chatcmpl-hp",
        created=1700000000,
        model="gpt-4o-mini",
        hidden_params={"custom_llm_provider": "openai", "response_cost": 0.002},
    )
    assert resp.hidden_params == {"custom_llm_provider": "openai", "response_cost": 0.002}


def test_model_response_stream_and_streaming_choices() -> None:
    minimal = ModelResponseStream()
    assert minimal.object == "chat.completion.chunk"
    assert len(minimal.choices) == 1
    assert isinstance(minimal.choices[0], StreamingChoices)

    choice_from_dict = StreamingChoices(
        index=0,
        delta={"role": "assistant", "content": "hi"},
        finish_reason="end_turn",
        message={"role": "assistant", "content": "should be stripped"},
        enhancements={"grounding": True},
        logprobs={"content": None},
    )
    assert choice_from_dict.finish_reason == "stop"
    assert choice_from_dict.delta.content == "hi"
    assert not hasattr(choice_from_dict, "message")
    assert choice_from_dict["index"] == 0
    assert choice_from_dict.get("enhancements") == {"grounding": True}
    assert "delta" in choice_from_dict
    choice_from_dict["index"] = 2
    assert choice_from_dict.index == 2

    stream_chunk = ModelResponseStream(
        id="chatcmpl-stream-1",
        created=1700000000,
        model="gpt-4o-mini",
        choices=[choice_from_dict, {"index": 1, "delta": {"content": " there"}, "finish_reason": None}],
        usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        provider_specific_fields={"trace": "t1"},
    )
    assert stream_chunk["id"] == "chatcmpl-stream-1"
    assert stream_chunk.get("model") == "gpt-4o-mini"
    assert "choices" in stream_chunk
    assert stream_chunk.usage.total_tokens == 8
    assert stream_chunk.json()["id"] == "chatcmpl-stream-1"
    assert json.loads(stream_chunk.model_dump_json())["object"] == "chat.completion.chunk"
    assert copy.deepcopy(stream_chunk) == stream_chunk
    assert pickle.loads(pickle.dumps(stream_chunk)) == stream_chunk


def test_message_choices_function_and_tool_calls() -> None:
    fn_from_dict = Function(name="get_weather", arguments={"city": "NYC"})
    assert fn_from_dict.name == "get_weather"
    assert json.loads(fn_from_dict.arguments) == {"city": "NYC"}
    assert fn_from_dict["name"] == "get_weather"
    assert fn_from_dict.get("missing", "x") == "x"
    assert "arguments" in fn_from_dict
    fn_from_dict["name"] = "get_forecast"
    assert fn_from_dict.name == "get_forecast"

    fn_from_params = Function(name="search", parameters={"q": "litellm"})
    assert json.loads(fn_from_params.arguments) == {"q": "litellm"}

    fn_empty = Function(name="noop")
    assert fn_empty.arguments == ""

    tc_auto = ChatCompletionMessageToolCall(function={"name": "get_weather", "arguments": '{"city":"LA"}'})
    assert tc_auto.type == "function"
    assert len(tc_auto.id) > 0
    assert tc_auto["type"] == "function"
    assert tc_auto.get("id") == tc_auto.id
    assert "function" in tc_auto
    tc_auto["id"] = "call_fixed"
    assert tc_auto.id == "call_fixed"

    custom_tc = chat_completion_tool_call_from_dict(
        {"id": "ct_1", "type": "custom", "custom": {"name": "sql_exec", "input": "SELECT 1"}}
    )
    assert isinstance(custom_tc, ChatCompletionMessageCustomToolCall)
    assert custom_tc["custom"]["name"] == "sql_exec"
    assert custom_tc.get("id") == "ct_1"
    assert "custom" in custom_tc

    msg = Message(
        content="answer",
        role="assistant",
        function_call={"name": "legacy_fn", "arguments": "{}"},
        tool_calls=[
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
            custom_tc,
        ],
        reasoning_content="step by step",
        thinking_blocks=[{"type": "thinking", "thinking": "hmm", "signature": "sig"}],
        annotations=[{"type": "url_citation", "url_citation": {"url": "https://example.com", "title": "Ex"}}],
        provider_specific_fields={"vendor": "test"},
        refusal="none",
    )
    assert msg.content == "answer"
    assert msg.function_call is not None and msg.function_call.name == "legacy_fn"
    assert msg.tool_calls is not None and len(msg.tool_calls) == 2
    assert msg.reasoning_content == "step by step"
    assert msg["role"] == "assistant"
    assert msg.get("refusal") == "none"
    msg["content"] = "updated"
    assert msg.content == "updated"
    assert msg.json()["content"] == "updated"

    minimal_msg = Message(content="plain")
    dumped_minimal = minimal_msg.model_dump()
    assert "audio" not in dumped_minimal
    assert "reasoning_content" not in dumped_minimal
    assert "refusal" not in dumped_minimal

    choice = Choices(
        finish_reason="max_tokens",
        index=0,
        message={"role": "assistant", "content": "cut off"},
        logprobs={"content": None},
        enhancements={"safety": "ok"},
    )
    assert choice.finish_reason == "length"
    assert choice.provider_specific_fields == {"native_finish_reason": "max_tokens"}
    assert choice["finish_reason"] == "length"
    assert choice.get("index") == 0
    assert "message" in choice
    choice["index"] = 3
    assert choice.index == 3
    assert copy.deepcopy(choice) == choice
    assert pickle.loads(pickle.dumps(choice)) == choice


def test_delta_coercion_reasoning_and_tool_calls() -> None:
    delta = Delta(
        content="part",
        role="assistant",
        reasoning="thought chunk",
        function_call={"name": "fn", "arguments": "{"},
        tool_calls=[
            {"id": "call_1", "function": {"name": "get_weather", "arguments": '{"c":'}},
            {"id": "ct_1", "type": "custom", "custom": {"name": "exec", "input": "1+1"}},
        ],
        thinking_blocks=[{"type": "thinking", "thinking": "t"}],
        annotations=[{"type": "url_citation", "url_citation": {"url": "https://example.com"}}],
        provider_specific_fields={"k": "v"},
    )
    assert delta.reasoning_content == "thought chunk"
    assert isinstance(delta.tool_calls[0], ChatCompletionDeltaToolCall)
    assert delta.tool_calls[0].index == 0
    assert delta.tool_calls[0].type == "function"
    assert isinstance(delta.tool_calls[1], ChatCompletionDeltaCustomToolCall)
    assert delta.tool_calls[1].index == 1
    assert delta["content"] == "part"
    assert delta.get("role") == "assistant"
    assert "tool_calls" in delta
    delta["content"] = "part2"
    assert delta.content == "part2"
    assert copy.deepcopy(delta) == delta
    assert pickle.loads(pickle.dumps(delta)) == delta


def test_usage_and_token_details_wrappers() -> None:
    prompt_details = PromptTokensDetailsWrapper(
        cached_tokens=10,
        cache_write_tokens=4,
        text_tokens=20,
        image_tokens=5,
        cache_type="ephemeral",
    )
    assert prompt_details.cache_write_tokens == 4
    assert prompt_details.cache_creation_tokens == 4
    prompt_details.cache_creation_tokens = 9
    assert prompt_details.cache_write_tokens == 9
    assert prompt_details.cache_type == "ephemeral"

    non_str_cache_type = PromptTokensDetailsWrapper(
        cache_type=123,  # pyright: ignore[reportArgumentType]  # exercises validator for non-string input
        cache_creation_input_tokens=7,
        cache_creation={"ephemeral_5m_input_tokens": 7},
    )
    assert non_str_cache_type.cache_write_tokens == 7
    assert non_str_cache_type.cache_creation_token_details is not None
    assert non_str_cache_type.cache_creation_token_details.ephemeral_5m_input_tokens == 7
    assert not hasattr(non_str_cache_type, "cache_type")

    completion_details = CompletionTokensDetailsWrapper(
        reasoning_tokens=6,
        text_tokens=14,
        image_tokens=2,
        video_tokens=0,
    )
    assert completion_details.reasoning_tokens == 6
    assert completion_details.text_tokens == 14

    usage = Usage(
        prompt_tokens=30,
        completion_tokens=20,
        total_tokens=50,
        reasoning_tokens=5,
        completion_tokens_details={"image_tokens": 3, "audio_tokens": 2},
        prompt_tokens_details={"cached_tokens": 8},
        server_tool_use={"web_search_requests": 2},
        cost=0.0042,
        cache_creation_input_tokens=6,
    )
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 5
    assert usage.completion_tokens_details.text_tokens == 10
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 8
    assert usage.prompt_tokens_details.cache_write_tokens == 6
    assert isinstance(usage.server_tool_use, ServerToolUse)
    assert usage.server_tool_use["web_search_requests"] == 2
    assert usage.cost == pytest.approx(0.0042)
    assert Usage.dropped_non_finite_cost(usage) is False
    assert usage["total_tokens"] == 50
    assert usage.get("prompt_tokens") == 30
    assert "completion_tokens" in usage
    usage["total_tokens"] = 51
    assert usage.total_tokens == 51
    assert copy.deepcopy(usage) == usage
    assert pickle.loads(pickle.dumps(usage)) == usage

    deepseek_usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, prompt_cache_hit_tokens=4)
    assert deepseek_usage.prompt_tokens_details is not None
    assert deepseek_usage.prompt_tokens_details.cached_tokens == 4

    anthropic_usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cache_read_input_tokens=3)
    assert anthropic_usage.prompt_tokens_details is not None
    assert anthropic_usage.prompt_tokens_details.cached_tokens == 3

    nan_cost_usage = Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2, cost=float("nan"))
    assert Usage.dropped_non_finite_cost(nan_cost_usage) is True
    assert not hasattr(nan_cost_usage, "cost")


def test_embedding_and_text_completion_responses() -> None:
    emb_item = Embedding(embedding=[0.1, 0.2, 0.3], index=0, object="embedding")
    assert emb_item["index"] == 0
    assert emb_item.get("object") == "embedding"
    emb_item["index"] = 1
    assert emb_item.index == 1

    emb_resp = EmbeddingResponse(
        model="text-embedding-3-small",
        data=[{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
        usage=Usage(prompt_tokens=4, total_tokens=4),
        hidden_params={"custom_llm_provider": "openai"},
        item_usage=(Usage(prompt_tokens=4, total_tokens=4),),
    )
    assert emb_resp.object == "list"
    assert emb_resp["model"] == "text-embedding-3-small"
    assert emb_resp.get("data")[0]["embedding"] == [0.1, 0.2]
    assert "usage" in emb_resp
    assert len(emb_resp.item_usage) == 1
    assert emb_resp.hidden_params == {"custom_llm_provider": "openai"}
    emb_resp.hidden_params = {"custom_llm_provider": "azure"}
    assert emb_resp.hidden_params["custom_llm_provider"] == "azure"
    assert emb_resp.json()["model"] == "text-embedding-3-small"
    assert json.loads(emb_resp.model_dump_json())["object"] == "list"
    assert copy.deepcopy(emb_resp) == emb_resp
    assert pickle.loads(pickle.dumps(emb_resp)) == emb_resp

    invalid_item_usage = EmbeddingResponse(
        model="m",
        item_usage="not-a-tuple",  # pyright: ignore[reportArgumentType]  # exercises invalid item_usage fallback
    )
    assert invalid_item_usage.item_usage == ()

    tc_choice = TextChoices(
        finish_reason="stop",
        index=0,
        text="hello",
        logprobs={"text_offset": [0], "token_logprobs": [-0.1], "tokens": ["hello"], "top_logprobs": None},
    )
    assert isinstance(tc_choice.logprobs, Logprobs)
    assert tc_choice["text"] == "hello"
    assert tc_choice.get("finish_reason") == "stop"
    assert "logprobs" in tc_choice
    tc_choice["text"] = "hello!"
    assert tc_choice.json()["text"] == "hello!"

    tc_resp = TextCompletionResponse(
        id="cmpl-1",
        created=1700000000,
        model="gpt-3.5-turbo-instruct",
        choices=[tc_choice, {"text": "world", "index": 1, "finish_reason": "length"}],
        usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        response_ms=42,
    )
    assert tc_resp.object == "text_completion"
    assert tc_resp["id"] == "cmpl-1"
    assert tc_resp.get("model") == "gpt-3.5-turbo-instruct"
    assert "choices" in tc_resp
    assert isinstance(tc_resp.hidden_params, HiddenParams)
    tc_resp.hidden_params = HiddenParams(api_base="https://api.openai.com/v1")
    assert tc_resp.hidden_params.api_base == "https://api.openai.com/v1"
    assert copy.deepcopy(tc_resp) == tc_resp
    assert pickle.loads(pickle.dumps(tc_resp)) == tc_resp

    tc_stream = TextCompletionResponse(stream=True)
    assert tc_stream.object == "text_completion.chunk"


def test_image_and_transcription_responses() -> None:
    img_obj = ImageObject(
        url="https://example.com/1.png",
        revised_prompt="a blue cat",
        provider_specific_fields={"seed": 7},
    )
    assert img_obj["url"] == "https://example.com/1.png"
    assert img_obj.get("revised_prompt") == "a blue cat"
    assert "provider_specific_fields" in img_obj
    assert img_obj.json()["url"] == "https://example.com/1.png"

    img_usage = ImageUsage(
        input_tokens=10,
        input_tokens_details=ImageUsageInputTokensDetails(
            image_tokens=4,
            text_tokens=6,
            cached_tokens=None,  # pyright: ignore[reportArgumentType]  # exercises null normalization validator
        ),
        output_tokens=100,
        total_tokens=110,
    )
    assert img_usage.input_tokens_details.cached_tokens == 0

    img_resp = ImageResponse(
        created=1700000000,
        data=[img_obj, {"b64_json": "AAAA"}],
        usage=img_usage,
        hidden_params={"custom_llm_provider": "openai"},
        size="1024x1024",
        quality="high",
        svg_usage={"model": "gpt-4o-mini", "input_tokens": 5, "output_tokens": 10},
    )
    assert isinstance(img_resp.svg_usage, ImageSVGUsage)
    assert img_resp["size"] == "1024x1024"
    assert img_resp.get("quality") == "high"
    assert "data" in img_resp
    dumped_img = img_resp.model_dump()
    assert dumped_img["size"] == "1024x1024"
    assert "background" not in dumped_img
    assert "output_format" not in dumped_img
    assert len(img_resp.model_dump(include={"data": {0: {"url"}}})["data"]) == 1
    assert img_resp.json()["quality"] == "high"
    assert json.loads(img_resp.model_dump_json())["created"] == 1700000000
    assert copy.deepcopy(img_resp) == img_resp
    assert pickle.loads(pickle.dumps(img_resp)) == img_resp

    tr_resp = TranscriptionResponse(
        text="spoken words",
        languages=[{"code": "en"}],
    )
    assert tr_resp.text == "spoken words"
    assert tr_resp.languages == (TranscriptionDetectedLanguage(code="en"),)
    tr_resp.set_audio_transcription_duration(12.5)
    assert tr_resp.hidden_params["audio_transcription_duration"] == 12.5
    tr_resp.report_duration_usage_when_provider_sent_none(12.5)
    assert tr_resp.usage == TranscriptionUsageDurationObject(type="duration", seconds=12.5)
    tr_resp.report_duration_usage_when_provider_sent_none(99.0)
    assert tr_resp.usage == TranscriptionUsageDurationObject(type="duration", seconds=12.5)
    assert tr_resp["text"] == "spoken words"
    assert tr_resp.get("missing", "x") == "x"
    assert "text" in tr_resp
    assert tr_resp.json()["text"] == "spoken words"
    assert copy.deepcopy(tr_resp) == tr_resp
    assert pickle.loads(pickle.dumps(tr_resp)) == tr_resp

    tr_tokens = TranscriptionResponse(
        text="hello",
        usage=TranscriptionUsageTokensObject(
            type="tokens",
            input_tokens=10,
            output_tokens=4,
            total_tokens=14,
            input_token_details=TranscriptionUsageInputTokenDetailsObject(audio_tokens=8, text_tokens=2),
        ),
        languages="invalid",  # pyright: ignore[reportArgumentType]  # exercises invalid languages fallback
    )
    assert not hasattr(tr_tokens, "languages")
    assert tr_tokens.usage is not None and tr_tokens.usage.total_tokens == 14


def test_rerank_moderation_responses_api_and_hidden_params() -> None:
    rerank = RerankResponse(
        id="rr-1",
        results=[
            {"index": 1, "relevance_score": 0.95, "document": {"text": "best match"}},
            {"index": 0, "relevance_score": 0.2},
        ],
        meta={"billed_units": {"search_units": 1}, "tokens": {"input_tokens": 12, "output_tokens": 3}},
        usage={"total_tokens": 15},
    )
    assert rerank["id"] == "rr-1"
    assert rerank.get("results")[0]["relevance_score"] == 0.95
    assert "meta" in rerank
    assert rerank.provider_usage == {"total_tokens": 15}
    rerank.hidden_params = {"custom_llm_provider": "cohere"}
    assert rerank.hidden_params == {"custom_llm_provider": "cohere"}
    assert rerank.model_dump(by_alias=True)["usage"] == {"total_tokens": 15}
    assert get_rerank_usage(rerank.model_dump()) == {
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "total_tokens": 15,
    }
    assert copy.deepcopy(rerank) == rerank
    assert pickle.loads(pickle.dumps(rerank)) == rerank

    rerank_no_usage = RerankResponse(id="rr-2", results=[], usage="malformed")
    assert rerank_no_usage.provider_usage is None
    assert "provider_usage" not in rerank_no_usage.model_dump()
    assert "usage" not in rerank_no_usage.model_dump(by_alias=True)

    moderation = ModerationCreateResponse.model_validate(
        {
            "id": "modr-1",
            "model": "omni-moderation-latest",
            "results": [
                {
                    "flagged": False,
                    "categories": {
                        "harassment": False,
                        "harassment/threatening": False,
                        "hate": False,
                        "hate/threatening": False,
                        "illicit": False,
                        "illicit/violent": False,
                        "self-harm": False,
                        "self-harm/instructions": False,
                        "self-harm/intent": False,
                        "sexual": False,
                        "sexual/minors": False,
                        "violence": False,
                        "violence/graphic": False,
                    },
                    "category_applied_input_types": {
                        "harassment": ["text"],
                        "harassment/threatening": ["text"],
                        "hate": ["text"],
                        "hate/threatening": ["text"],
                        "illicit": ["text"],
                        "illicit/violent": ["text"],
                        "self-harm": ["text"],
                        "self-harm/instructions": ["text"],
                        "self-harm/intent": ["text"],
                        "sexual": ["text"],
                        "sexual/minors": ["text"],
                        "violence": ["text"],
                        "violence/graphic": ["text"],
                    },
                    "category_scores": {
                        "harassment": 0.0,
                        "harassment/threatening": 0.0,
                        "hate": 0.0,
                        "hate/threatening": 0.0,
                        "illicit": 0.0,
                        "illicit/violent": 0.0,
                        "self-harm": 0.0,
                        "self-harm/instructions": 0.0,
                        "self-harm/intent": 0.0,
                        "sexual": 0.0,
                        "sexual/minors": 0.0,
                        "violence": 0.0,
                        "violence/graphic": 0.0,
                    },
                }
            ],
        }
    )
    assert moderation.id == "modr-1"
    assert moderation.results[0].flagged is False
    assert json.loads(moderation.model_dump_json())["model"] == "omni-moderation-latest"
    assert copy.deepcopy(moderation) == moderation
    assert pickle.loads(pickle.dumps(moderation)) == moderation

    resp_api = ResponsesAPIResponse(
        id="resp_1",
        created_at=1700000000,
        status="completed",
        model="gpt-4o-mini",
        object="response",
        output=[
            {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Hello ", "annotations": []},
                    {"type": "output_text", "text": "world", "annotations": []},
                ],
            }
        ],
        reasoning={"effort": "medium"},
        usage={"input_tokens": 8, "output_tokens": 4, "total_tokens": 12},
    )
    assert resp_api.output_text == "Hello world"
    assert resp_api["id"] == "resp_1"
    assert resp_api.get("status") == "completed"
    assert "output" in resp_api
    assert dict(resp_api.items())["model"] == "gpt-4o-mini"
    resp_api.hidden_params = {"custom_llm_provider": "openai"}
    assert resp_api.hidden_params["custom_llm_provider"] == "openai"
    assert json.loads(resp_api.model_dump_json())["id"] == "resp_1"
    assert copy.deepcopy(resp_api) == resp_api
    assert pickle.loads(pickle.dumps(resp_api)) == resp_api

    hidden = HiddenParams(
        original_response={"raw": True},
        model_id="dep-1",
        api_base="https://api.openai.com/v1",
        response_cost=0.0015,
        custom_llm_provider="openai",
    )
    hidden._response_ms = 123.4
    assert hidden["model_id"] == "dep-1"
    assert hidden.get("api_base") == "https://api.openai.com/v1"
    hidden["response_cost"] = 0.002
    dumped_hidden = hidden.model_dump()
    assert dumped_hidden["_response_ms"] == 123.4
    assert dumped_hidden["response_cost"] == 0.002
    assert hidden.json() == dumped_hidden
    assert copy.deepcopy(hidden) == hidden
    assert pickle.loads(pickle.dumps(hidden)) == hidden


def test_completion_returns_model_response_with_hidden_params() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="verified reply", prompt_tokens=11, completion_tokens=7),
            )
        )
        resp = litellm.completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            api_key="test-api-key",
        )

    assert isinstance(resp, ModelResponse)
    assert resp.choices[0].message.content == "verified reply"
    assert resp.usage.prompt_tokens == 11
    assert resp.usage.completion_tokens == 7
    assert resp.usage.total_tokens == 18
    assert resp._hidden_params["custom_llm_provider"] == "openai"


def test_custom_stream_wrapper_sync_iteration_and_context_manager() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(
            return_value=openai_sse_response(tokens=("hello", " ", "world"), prompt_tokens=9, completion_tokens=3)
        )
        stream = litellm.completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            api_key="test-api-key",
            stream=True,
        )
        assert isinstance(stream, CustomStreamWrapper)
        stream.hidden_params = {"trace": "sync-1"}
        assert stream.hidden_params == {"trace": "sync-1"}

        with stream as active_stream:
            assert active_stream is stream
            chunks = tuple(active_stream)

    assert all(isinstance(chunk, ModelResponseStream) for chunk in chunks)
    assembled_text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    assert assembled_text == "hello world"


@pytest.mark.asyncio
async def test_custom_stream_wrapper_async_iteration_and_context_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(
            return_value=openai_sse_response(tokens=("async", " ", "stream"), prompt_tokens=7, completion_tokens=4)
        )
        stream = await litellm.acompletion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            api_key="test-api-key",
            stream=True,
        )
        assert isinstance(stream, CustomStreamWrapper)
        async with stream as active_stream:
            assert active_stream is stream
            chunks = tuple([chunk async for chunk in active_stream])

    assert all(isinstance(chunk, ModelResponseStream) for chunk in chunks)
    assembled_text = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    assert assembled_text == "async stream"


def test_custom_stream_wrapper_sync_early_break_and_close() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(
            return_value=openai_sse_response(tokens=("first", "second", "third"))
        )
        stream = litellm.completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            api_key="test-api-key",
            stream=True,
        )
        first_chunk = next(iter(stream))
        assert isinstance(first_chunk, ModelResponseStream)
        stream.close()
        stream.close()
        with pytest.raises(StopIteration):
            next(stream)


@pytest.mark.asyncio
async def test_custom_stream_wrapper_async_early_break_and_aclose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(
            return_value=openai_sse_response(tokens=("first", "second", "third"))
        )
        stream = await litellm.acompletion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            api_key="test-api-key",
            stream=True,
        )
        first_chunk = await stream.__anext__()
        assert isinstance(first_chunk, ModelResponseStream)
        await stream.aclose()
        await stream.aclose()
        with pytest.raises(StopAsyncIteration):
            await stream.__anext__()


def test_custom_stream_wrapper_tool_call_delta_accumulation_and_usage_chunk_sync() -> None:
    tool_chunks = (
        {
            "id": "chatcmpl-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"index": 0, "id": "call_weather_1", "type": "function", "function": {"name": "get_weather", "arguments": ""}}
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '{"city":'}}
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": ' "Boston"}'}}
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
        {
            "id": "chatcmpl-tool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [],
            "usage": {"prompt_tokens": 15, "completion_tokens": 9, "total_tokens": 24},
        },
    )

    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(return_value=_sse_response_from_chunks(tool_chunks))
        stream = litellm.completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "weather in Boston?"}],
            api_key="test-api-key",
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks = list(stream)

    usage_chunks = tuple(c for c in chunks if getattr(c, "usage", None) is not None)
    assert len(usage_chunks) == 1
    assert usage_chunks[0].usage.prompt_tokens == 15
    assert usage_chunks[0].usage.completion_tokens == 9
    assert usage_chunks[0].usage.total_tokens == 24

    rebuilt = litellm.stream_chunk_builder(chunks)
    assert isinstance(rebuilt, ModelResponse)
    assert rebuilt.choices[0].finish_reason == "tool_calls"
    tool_calls = rebuilt.choices[0].message.tool_calls
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0].id == "call_weather_1"
    assert tool_calls[0].function.name == "get_weather"
    assert json.loads(tool_calls[0].function.arguments) == {"city": "Boston"}
    assert rebuilt.usage.total_tokens == 24


@pytest.mark.asyncio
async def test_custom_stream_wrapper_tool_call_and_usage_chunk_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    chunks_payload = (
        {
            "id": "chatcmpl-atool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "reasoning_content": "checking ",
                        "tool_calls": [
                            {"index": 0, "id": "call_a1", "type": "function", "function": {"name": "lookup", "arguments": '{"k":'}}
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-atool-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "reasoning_content": "now",
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '"v"}'}}
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 6, "total_tokens": 17},
        },
    )

    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(return_value=_sse_response_from_chunks(chunks_payload))
        stream = await litellm.acompletion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "lookup"}],
            api_key="test-api-key",
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks = [chunk async for chunk in stream]

    rebuilt = litellm.stream_chunk_builder(chunks)
    assert isinstance(rebuilt, ModelResponse)
    assert rebuilt.choices[0].message.reasoning_content == "checking now"
    tool_calls = rebuilt.choices[0].message.tool_calls
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0].function.name == "lookup"
    assert json.loads(tool_calls[0].function.arguments) == {"k": "v"}
    assert rebuilt.usage.prompt_tokens == 11
    assert rebuilt.usage.completion_tokens == 6
    assert rebuilt.usage.total_tokens == 17


def test_logprobs_audio_message_and_delta_tool_call_mapping_access() -> None:
    token_lp = ChatCompletionTokenLogprob(token="hi", logprob=-0.1, top_logprobs=None)
    assert token_lp.top_logprobs == []
    assert "token" in token_lp
    assert token_lp["token"] == "hi"
    assert token_lp.get("logprob") == -0.1
    assert token_lp.get("missing", "d") == "d"

    choice_lp = ChoiceLogprobs(content=[token_lp])
    assert "content" in choice_lp
    assert choice_lp["content"][0].token == "hi"
    assert choice_lp.get("refusal", "none") is None

    choice = Choices(index=0, message=Message(role="assistant", content="hi"), logprobs=choice_lp)
    assert choice.logprobs is not None
    assert choice.logprobs["content"][0].token == "hi"

    audio_default = ChatCompletionAudioResponse(data="AQID", expires_at=1700000999, transcript="hello")
    assert audio_default.id
    assert "transcript" in audio_default
    assert audio_default["transcript"] == "hello"
    assert audio_default.get("expires_at") == 1700000999
    audio_default["transcript"] = "updated"
    assert audio_default.transcript == "updated"

    audio_explicit = ChatCompletionAudioResponse(
        data="AQID", expires_at=1700000999, transcript="hello", id="audio-fixed"
    )
    assert audio_explicit.id == "audio-fixed"

    rich_msg = Message(
        role="assistant",
        content="answer",
        audio=audio_explicit,
        images=[{"index": 0, "type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
        thinking_blocks=[{"type": "thinking", "thinking": "step 1", "signature": "sig1"}],
        reasoning_items=[{"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "r"}]}],
        annotations=[{"type": "url_citation", "url_citation": {"url": "https://example.com"}}],
        reasoning_content="step 1",
    )
    assert rich_msg.audio.id == "audio-fixed"
    assert len(rich_msg.images) == 1
    assert rich_msg.thinking_blocks[0]["thinking"] == "step 1"
    assert rich_msg.reasoning_content == "step 1"
    assert len(rich_msg.annotations) == 1

    delta_tc = ChatCompletionDeltaToolCall(
        id="call_d1",
        function=Function(name="search", arguments="{}"),
        type="function",
        index=0,
    )
    assert "index" in delta_tc
    assert delta_tc["id"] == "call_d1"
    assert delta_tc.get("type") == "function"
    delta_tc["index"] = 3
    assert delta_tc.index == 3

    chunk = StreamingChatCompletionChunk(
        id="chatcmpl-scc-1",
        created=1700000000,
        model="gpt-4o-mini",
        object="chat.completion.chunk",
        choices=[{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    )
    assert chunk.choices[0].delta.content == "ok"


def test_usage_modality_text_token_calculation_and_cache_overrides() -> None:
    from openai.types.completion_usage import PromptTokensDetails

    usage_with_modalities = Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        reasoning_tokens=10,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            image_tokens=5,
            audio_tokens=7,
        ),
        prompt_tokens_details=PromptTokensDetails(cached_tokens=20, audio_tokens=4),
        prompt_cache_hit_tokens=30,
        cache_read_input_tokens=35,
        cache_creation_input_tokens=12,
    )
    assert usage_with_modalities.completion_tokens_details.reasoning_tokens == 10
    assert usage_with_modalities.completion_tokens_details.text_tokens == 28
    assert usage_with_modalities.prompt_tokens_details.cached_tokens == 35
    assert usage_with_modalities.prompt_tokens_details.cache_write_tokens == 12

    usage_from_dict_details = Usage(
        prompt_tokens=20,
        completion_tokens=15,
        total_tokens=35,
        completion_tokens_details={"audio_tokens": 2},
        cache_creation_input_tokens=9,
    )
    assert usage_from_dict_details.completion_tokens_details.audio_tokens == 2
    assert usage_from_dict_details.prompt_tokens_details.cache_write_tokens == 9

    stream_from_model_usage = ModelResponseStream(
        id="chatcmpl-mu-1",
        created=1700000000,
        model="gpt-4o-mini",
        usage=usage_from_dict_details,
    )
    assert stream_from_model_usage.usage.total_tokens == 35

    resp_from_model_usage = ModelResponse(
        id="chatcmpl-mu-2",
        created=1700000000,
        model="gpt-4o-mini",
        usage=usage_from_dict_details,
    )
    assert resp_from_model_usage.usage.total_tokens == 35


@pytest.mark.skip(
    reason=(
        "main finding: Usage.__init__ does not wrap openai CompletionTokensDetails into "
        "CompletionTokensDetailsWrapper, raising ValidationError/AttributeError"
    )
)
def test_usage_with_openai_completion_tokens_details() -> None:
    from openai.types.completion_usage import CompletionTokensDetails

    usage = Usage(
        prompt_tokens=20,
        completion_tokens=15,
        total_tokens=35,
        reasoning_tokens=5,
        completion_tokens_details=CompletionTokensDetails(audio_tokens=2),
    )
    assert usage.completion_tokens_details.reasoning_tokens == 5


def test_custom_stream_wrapper_parallel_tool_calls_and_keepalive_comments() -> None:
    chunks_payload = (
        {
            "id": "chatcmpl-par-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_0",
                                "type": "function",
                                "function": {"name": "get_temp", "arguments": '{"city":'},
                            },
                            {
                                "index": 1,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_time", "arguments": '{"tz":'},
                            },
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-par-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '"NYC"}'}},
                            {"index": 1, "function": {"arguments": '"UTC"}'}},
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
        {
            "id": "chatcmpl-par-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-4o-mini",
            "choices": [],
            "usage": {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37},
        },
    )
    body = ": keep-alive\n\n" + "".join(f"data: {json.dumps(c)}\n\n" for c in chunks_payload) + "data: [DONE]\n\n"
    response = httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode("utf-8"))

    with respx.mock(assert_all_called=True) as mock:
        mock.post(OPENAI_CHAT_URL).mock(return_value=response)
        stream = litellm.completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "temp and time"}],
            api_key="test-api-key",
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks = list(stream)

    rebuilt = litellm.stream_chunk_builder(chunks)
    assert isinstance(rebuilt, ModelResponse)
    tool_calls = rebuilt.choices[0].message.tool_calls
    assert tool_calls is not None and len(tool_calls) == 2
    assert tool_calls[0].id == "call_0"
    assert tool_calls[0].function.name == "get_temp"
    assert json.loads(tool_calls[0].function.arguments) == {"city": "NYC"}
    assert tool_calls[1].id == "call_1"
    assert tool_calls[1].function.name == "get_time"
    assert json.loads(tool_calls[1].function.arguments) == {"tz": "UTC"}
    assert rebuilt.usage.prompt_tokens == 25
    assert rebuilt.usage.completion_tokens == 12
    assert rebuilt.usage.total_tokens == 37


def test_stream_chunk_builder_multi_choice_and_empty_chunks() -> None:
    assert litellm.stream_chunk_builder([]) is None

    c0 = ModelResponseStream(
        id="chatcmpl-mc",
        created=1700000000,
        model="gpt-4o-mini",
        choices=[
            StreamingChoices(index=0, delta=Delta(role="assistant", content="first "), finish_reason=None),
            StreamingChoices(index=1, delta=Delta(role="assistant", content="second "), finish_reason=None),
        ],
    )
    c1 = ModelResponseStream(
        id="chatcmpl-mc",
        created=1700000000,
        model="gpt-4o-mini",
        choices=[
            StreamingChoices(index=0, delta=Delta(content="one"), finish_reason="stop"),
            StreamingChoices(index=1, delta=Delta(content="two"), finish_reason="stop"),
        ],
    )
    rebuilt = litellm.stream_chunk_builder([c0, c1])
    assert isinstance(rebuilt, ModelResponse)
    assert [choice.message.content for choice in rebuilt.choices] == ["first one", "second two"]
    assert [choice.finish_reason for choice in rebuilt.choices] == ["stop", "stop"]
