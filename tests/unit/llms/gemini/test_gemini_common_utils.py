import asyncio
import contextlib
import re
import time
from collections.abc import Coroutine
from itertools import pairwise
from typing import Final
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm.litellm_core_utils.prompt_templates.common_utils import DEFS_MAX_INLINED_BYTES
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.gemini.common_utils import (
    GeminiModelInfo,
    GoogleAIStudioTokenCounter,
    map_openai_image_params_to_gemini,
)
from litellm.llms.gemini.count_tokens import handler as gemini_count_tokens_handler
from litellm.llms.gemini.count_tokens.handler import GoogleAIStudioTokenCounter as GeminiCountTokensHandler
from litellm.types.utils import TokenCountResponse
from tests.unit.conftest import event_loop_beats_until_done_with_gc_paused, in_operator_error

_JSON_BODY: Final = TypeAdapter(dict[str, JsonValue])


class _GeminiCountTokensPeer:
    def __init__(self) -> None:
        self.request_body: dict[str, JsonValue] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.request_body = _JSON_BODY.validate_json(request.content)
        return httpx.Response(200, json={"totalTokens": 11}, request=request)


@pytest.mark.asyncio
async def test_google_ai_studio_count_tokens_forwards_system_and_tools() -> None:
    peer: Final = _GeminiCountTokensPeer()
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(peer))

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        result: Final = await GoogleAIStudioTokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=None,
            contents=[{"role": "user", "parts": [{"text": "hello"}]}],
            deployment={
                "litellm_params": {
                    "api_key": "test-key",
                    "api_base": "https://count-tokens.test",
                    "system_instruction": {"parts": [{"text": "deployment-level"}]},
                }
            },
            request_model="gemini/gemini-2.5-flash",
            tools=[
                {
                    "name": "lookup",
                    "description": "Find a record",
                    "input_schema": {"type": "object", "properties": {}},
                }
            ],
            system="You are terse.",
        )

    assert result is not None
    assert result.error is False
    assert result.total_tokens == 11
    assert peer.request_body == {
        "generateContentRequest": {
            "model": "models/gemini-2.5-flash",
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "systemInstruction": {"parts": [{"text": "You are terse."}]},
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "lookup",
                            "description": "Find a record",
                            "parameters": {"type": "object"},
                        }
                    ]
                }
            ],
        }
    }


@pytest.mark.asyncio
async def test_google_ai_studio_count_tokens_sends_a_union_root_tool_as_parameters_json_schema() -> None:
    union_root: Final = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
        "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
    }
    peer: Final = _GeminiCountTokensPeer()
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(peer))

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        result: Final = await GoogleAIStudioTokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=None,
            contents=[{"role": "user", "parts": [{"text": "Look up Atlas."}]}],
            deployment={"litellm_params": {"api_key": "test-key", "api_base": "https://count-tokens.test"}},
            request_model="gemini/gemini-2.5-flash",
            tools=[{"name": "lookup", "input_schema": union_root}],
        )

    assert result is not None
    assert result.total_tokens == 11
    assert peer.request_body == {
        "generateContentRequest": {
            "model": "models/gemini-2.5-flash",
            "contents": [{"role": "user", "parts": [{"text": "Look up Atlas."}]}],
            "tools": [{"functionDeclarations": [{"name": "lookup", "parametersJsonSchema": union_root}]}],
        }
    }


@pytest.mark.asyncio
async def test_google_ai_studio_count_tokens_sends_an_entry_without_parts_as_the_caller_wrote_it() -> None:
    peer: Final = _GeminiCountTokensPeer()
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(peer))
    contents: Final = [{"role": "user"}, {"role": "user", "parts": [{"text": "hello"}]}]

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        result: Final = await GoogleAIStudioTokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=None,
            contents=contents,
            deployment={"litellm_params": {"api_key": "test-key", "api_base": "https://count-tokens.test"}},
            request_model="gemini/gemini-2.5-flash",
        )

    assert result is not None
    assert result.total_tokens == 11
    assert peer.request_body == {"contents": contents}


@pytest.mark.asyncio
async def test_google_ai_studio_count_tokens_rejects_image_system_without_request() -> None:
    peer: Final = _GeminiCountTokensPeer()
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(peer))

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        result: Final = await GoogleAIStudioTokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=None,
            contents=[{"role": "user", "parts": [{"text": "hello"}]}],
            deployment={"litellm_params": {"api_key": "test-key", "api_base": "https://count-tokens.test"}},
            request_model="gemini/gemini-2.5-flash",
            system=[
                {"type": "text", "text": "You are terse."},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
                },
            ],
        )

    assert result is not None
    assert result.error is True
    assert result.status_code == 400
    assert peer.request_body is None


@pytest.mark.asyncio
async def test_google_ai_studio_count_tokens_rejects_an_image_url_it_refuses_to_fetch_without_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", True)
    peer: Final = _GeminiCountTokensPeer()
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(peer))

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        result: Final = await GoogleAIStudioTokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:9/image.png"}}],
                }
            ],
            contents=None,
            deployment={"litellm_params": {"api_key": "test-key", "api_base": "https://count-tokens.test"}},
            request_model="gemini/gemini-2.5-flash",
            messages_format="anthropic",
        )

    assert result is not None
    assert result.error is True
    assert result.status_code == 400
    assert "http://127.0.0.1:9/image.png" in (result.error_message or "")
    assert peer.request_body is None


@pytest.mark.asyncio
async def test_google_ai_studio_count_tokens_answers_with_the_status_google_rejected_it_with() -> None:
    rejection: Final = '{"error": {"code": 400, "message": "Invalid function name", "status": "INVALID_ARGUMENT"}}'
    client: Final = AsyncHTTPHandler(
        transport=httpx.MockTransport(lambda request: httpx.Response(400, text=rejection, request=request))
    )

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        result: Final = await GoogleAIStudioTokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=None,
            contents=[{"role": "user", "parts": [{"text": "hello"}]}],
            deployment={"litellm_params": {"api_key": "test-key", "api_base": "https://count-tokens.test"}},
            request_model="gemini/gemini-2.5-flash",
        )

    assert result is not None
    assert result.error is True
    assert result.status_code == 400
    assert "Invalid function name" in (result.error_message or "")


def _weather_tool_result_messages(text: JsonValue) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Paris"}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01",
                    "content": [{"type": "text", "text": text}, {"type": "text", "text": "partly cloudy"}],
                }
            ],
        },
    ]


_COUNT_TOKENS_URL: Final = "https://count-tokens.test/v1beta/models/gemini-2.5-flash:countTokens"


def _tool_inlining_past_the_defs_budget() -> JsonValue:
    note_bytes: Final = 500
    return {
        "name": "annotate",
        "input_schema": {
            "type": "object",
            "properties": {
                f"note_{index}": {"$ref": "#/$defs/Note"} for index in range(DEFS_MAX_INLINED_BYTES // note_bytes + 1)
            },
            "$defs": {"Note": {"type": "string", "description": "x" * note_bytes}},
        },
    }


@pytest.mark.asyncio
async def test_google_ai_studio_count_tokens_refuses_a_tool_past_the_defs_budget_without_blocking_the_event_loop(
    respx_mock: respx.MockRouter,
) -> None:
    count_route: Final = respx_mock.post(_COUNT_TOKENS_URL).respond(200, json={"totalTokens": 11})

    def count_tool() -> Coroutine[object, object, TokenCountResponse | None]:
        return GoogleAIStudioTokenCounter().count_tokens(
            model_to_use="gemini-2.5-flash",
            messages=[{"role": "user", "content": "Count this"}],
            contents=None,
            deployment={"litellm_params": {"api_key": "test-key", "api_base": "https://count-tokens.test"}},
            request_model="gemini/gemini-2.5-flash",
            tools=[_tool_inlining_past_the_defs_budget()],
            messages_format="anthropic",
        )

    await count_tool()
    started: Final = time.perf_counter()
    count: Final = asyncio.create_task(count_tool())
    beats: Final = tuple([beat async for beat in event_loop_beats_until_done_with_gc_paused(count)])
    result: Final = await count
    finished: Final = time.perf_counter()

    assert max(later - earlier for earlier, later in pairwise((started, *beats, finished))) < (finished - started) / 2
    assert result is not None
    assert result.status_code == 400
    assert "tool 'annotate'" in (result.error_message or "")
    assert not count_route.called


@pytest.mark.asyncio
@pytest.mark.parametrize("text", (None, 5))
async def test_google_ai_studio_count_tokens_rejects_a_non_string_tool_result_text_without_request(
    text: JsonValue, respx_mock: respx.MockRouter
) -> None:
    count_route: Final = respx_mock.post(_COUNT_TOKENS_URL).respond(200, json={"totalTokens": 11})

    result: Final = await GoogleAIStudioTokenCounter().count_tokens(
        model_to_use="gemini-2.5-flash",
        messages=_weather_tool_result_messages(text),
        contents=None,
        deployment={"litellm_params": {"api_key": "test-key", "api_base": "https://count-tokens.test"}},
        request_model="gemini/gemini-2.5-flash",
        messages_format="anthropic",
    )

    assert result is not None
    assert result.error is True
    assert result.status_code == 400
    assert result.error_message == "tool_result toolu_01 content.0.text: Input should be a valid string"
    assert not count_route.called


@pytest.mark.asyncio
@pytest.mark.parametrize("text", (None, 5))
async def test_google_ai_studio_count_tokens_rejects_a_non_string_user_text_without_request(
    text: JsonValue, respx_mock: respx.MockRouter
) -> None:
    count_route: Final = respx_mock.post(_COUNT_TOKENS_URL).respond(200, json={"totalTokens": 11})

    result: Final = await GoogleAIStudioTokenCounter().count_tokens(
        model_to_use="gemini-2.5-flash",
        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": text}]}],
        contents=None,
        deployment={"litellm_params": {"api_key": "test-key", "api_base": "https://count-tokens.test"}},
        request_model="gemini/gemini-2.5-flash",
        messages_format="anthropic",
    )

    assert result is not None
    assert (result.error, result.status_code) == (True, 400)
    assert result.error_message == "messages.0.content.1.text: Input should be a valid string"
    assert not count_route.called


@pytest.mark.asyncio
async def test_google_ai_studio_count_tokens_leaves_out_a_numeric_tool_result_text_under_drop_params(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    count_route: Final = respx_mock.post(_COUNT_TOKENS_URL).respond(200, json={"totalTokens": 11})

    result: Final = await GoogleAIStudioTokenCounter().count_tokens(
        model_to_use="gemini-2.5-flash",
        messages=_weather_tool_result_messages(5),
        contents=None,
        deployment={
            "litellm_params": {"api_key": "test-key", "api_base": "https://count-tokens.test", "drop_params": True}
        },
        request_model="gemini/gemini-2.5-flash",
        messages_format="anthropic",
    )

    assert result is not None
    assert result.error is False
    assert result.total_tokens == 11
    assert _JSON_BODY.validate_json(count_route.calls.last.request.content)["contents"] == [
        {"role": "user", "parts": [{"text": "What is the weather in Paris?"}]},
        {"role": "model", "parts": [{"function_call": {"name": "get_weather", "args": {"city": "Paris"}}}]},
        {
            "role": "user",
            "parts": [{"function_response": {"name": "get_weather", "response": {"content": "partly cloudy"}}}],
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("system_instruction", "tools", "expected_body"),
    (
        (
            {"parts": [{"text": "Follow the system rule."}]},
            [{"functionDeclarations": [{"name": "lookup", "parameters": {"type": "OBJECT"}}]}],
            {
                "generateContentRequest": {
                    "model": "models/gemini-4-argon",
                    "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
                    "systemInstruction": {"parts": [{"text": "Follow the system rule."}]},
                    "tools": [{"functionDeclarations": [{"name": "lookup", "parameters": {"type": "OBJECT"}}]}],
                }
            },
        ),
        (
            None,
            [],
            {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]},
        ),
    ),
)
async def test_gemini_count_tokens_sends_optional_request_fields(
    system_instruction: dict[str, JsonValue] | None,
    tools: list[dict[str, JsonValue]],
    expected_body: dict[str, JsonValue],
) -> None:
    peer: Final = _GeminiCountTokensPeer()
    token_counter: Final = GeminiCountTokensHandler(client=AsyncHTTPHandler(transport=httpx.MockTransport(peer)))

    result: Final = await token_counter.acount_tokens(
        contents=[{"role": "user", "parts": [{"text": "hello"}]}],
        model="gemini-4-argon",
        api_key="test-key",
        api_base="https://count-tokens.test",
        system_instruction=system_instruction,
        tools=tools,
    )

    assert result == {"totalTokens": 11}
    assert peer.request_body == expected_body


class TestGeminiModelInfo:
    """Test suite for GeminiModelInfo class"""

    def test_process_model_name_normal_cases(self):
        """Test process_model_name with normal model names"""
        gemini_model_info = GeminiModelInfo()

        # Test with normal model names
        models = [
            {"name": "models/gemini-1.5-flash"},
            {"name": "models/gemini-1.5-pro"},
            {"name": "models/gemini-2.0-flash-exp"},
        ]

        result = gemini_model_info.process_model_name(models)

        expected = [
            "gemini/gemini-1.5-flash",
            "gemini/gemini-1.5-pro",
            "gemini/gemini-2.0-flash-exp",
        ]

        assert result == expected

    def test_process_model_name_edge_cases(self):
        """Test process_model_name with edge cases that could be affected by strip() vs replace()"""
        gemini_model_info = GeminiModelInfo()

        # Test edge cases where model names end with characters from "models/"
        # These would be incorrectly processed if using strip("models/") instead of replace("models/", "")
        models = [
            {"name": "models/gemini-1.5-pro"},  # ends with 'o' - would become "gemini-1.5-pr" with strip()
            {"name": "models/test-model"},  # ends with 'l' - would become "gemini/test-mode" with strip()
            {"name": "models/custom-models"},  # ends with 's' - would become "gemini/custom-model" with strip()
            {"name": "models/demo"},  # ends with 'o' - would become "gemini/dem" with strip()
        ]

        result = gemini_model_info.process_model_name(models)

        expected = [
            "gemini/gemini-1.5-pro",  # 'o' should be preserved
            "gemini/test-model",  # 'l' should be preserved
            "gemini/custom-models",  # 's' should be preserved
            "gemini/demo",  # 'o' should be preserved
        ]

        assert result == expected

    def test_process_model_name_empty_list(self):
        """Test process_model_name with empty list"""
        gemini_model_info = GeminiModelInfo()

        result = gemini_model_info.process_model_name([])

        assert result == []

    def test_process_model_name_no_models_prefix(self):
        """Test process_model_name with model names that don't have 'models/' prefix"""
        gemini_model_info = GeminiModelInfo()

        models = [
            {"name": "gemini-1.5-flash"},  # No "models/" prefix
            {"name": "custom-model"},
        ]

        result = gemini_model_info.process_model_name(models)

        expected = [
            "gemini/gemini-1.5-flash",
            "gemini/custom-model",
        ]

        assert result == expected


@pytest.mark.parametrize(
    ("body", "error", "message"),
    [
        ([], TypeError, "list indices must be integers or slices, not str"),
        ({"models": None}, TypeError, "'NoneType' object is not iterable"),
        ({"models": [{"name": 1}]}, AttributeError, "'int' object has no attribute 'replace'"),
    ],
)
def test_get_models_malformed_listing_raises_the_error_of_the_failing_lookup(
    body: JsonValue, error: type[Exception], message: str, respx_mock: respx.MockRouter
) -> None:
    respx_mock.get("https://models.test/v1beta/models").respond(200, json=body)

    with pytest.raises(error, match=message) as raised:
        GeminiModelInfo().get_models(api_key="test-key", api_base="https://models.test")

    assert raised.type is error


@pytest.mark.parametrize("api_base", ["https://models.test", "https://models.test/v1beta", "https://models.test/v1beta/"])
def test_get_models_lists_from_the_bare_host_or_the_versioned_base_chat_calls(
    api_base: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.get("https://models.test/v1beta/models").respond(
        200, json={"models": [{"name": "models/gemini-next"}]}
    )

    assert GeminiModelInfo().get_models(api_key="test-key", api_base=api_base) == ["gemini/gemini-next"]
    assert route.call_count == 1


class TestGoogleAIStudioTokenCounter:
    """Test suite for GoogleAIStudioTokenCounter class"""

    def test_should_use_token_counting_api(self):
        """Test should_use_token_counting_api method with different provider values"""
        from litellm.types.utils import LlmProviders

        token_counter = GoogleAIStudioTokenCounter()

        # Test with gemini provider - should return True
        assert token_counter.should_use_token_counting_api(LlmProviders.GEMINI.value) is True

        # Test with other providers - should return False
        assert token_counter.should_use_token_counting_api(LlmProviders.OPENAI.value) is False
        assert token_counter.should_use_token_counting_api("anthropic") is False
        assert token_counter.should_use_token_counting_api("vertex_ai") is False

        # Test with None - should return False
        assert token_counter.should_use_token_counting_api(None) is False

    @pytest.mark.asyncio
    async def test_count_tokens(self):
        """Test count_tokens method with mocked API response"""
        from litellm.types.utils import TokenCountResponse

        token_counter = GoogleAIStudioTokenCounter()

        # Mock the GoogleAIStudioTokenCounter from handler module
        mock_response = {
            "totalTokens": 31,
            "totalBillableCharacters": 96,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 31}],
        }

        with patch(
            "litellm.llms.gemini.count_tokens.handler.GoogleAIStudioTokenCounter.acount_tokens",
            new_callable=AsyncMock,
        ) as mock_acount_tokens:
            mock_acount_tokens.return_value = mock_response

            # Test data
            model_to_use = "gemini-1.5-flash"
            contents = [{"parts": [{"text": "Hello world"}]}]
            request_model = "gemini/gemini-1.5-flash"

            # Call the method
            result = await token_counter.count_tokens(
                model_to_use=model_to_use,
                messages=None,
                contents=contents,
                deployment=None,
                request_model=request_model,
            )

            # Verify the result
            assert result is not None
            assert isinstance(result, TokenCountResponse)
            assert result.total_tokens == 31
            assert result.request_model == request_model
            assert result.model_used == model_to_use
            assert result.original_response == mock_response

            # Verify the mock was called correctly
            mock_acount_tokens.assert_called_once_with(
                model=model_to_use,
                contents=contents,
                system_instruction=None,
                tools=None,
            )

    def test_clean_contents_for_gemini_api_removes_id_field(self):
        """Test that _clean_contents_for_gemini_api removes unsupported 'id' field from function responses"""
        from litellm.llms.gemini.count_tokens.handler import GoogleAIStudioTokenCounter

        token_counter = GoogleAIStudioTokenCounter()

        # Test contents with function response containing 'id' field (camelCase)
        contents_with_id = [
            {"parts": [{"text": "Hello world"}], "role": "user"},
            {
                "parts": [
                    {
                        "functionResponse": {
                            "id": "read_many_files-1757526647518-730a691aac11c",  # This should be removed
                            "name": "read_many_files",
                            "response": {"output": "No files matching the criteria were found or all were skipped."},
                        }
                    }
                ],
                "role": "user",
            },
        ]

        # Clean the contents
        cleaned_contents = token_counter._clean_contents_for_gemini_api(contents_with_id)

        # Verify the 'id' field was removed
        function_response = cleaned_contents[1]["parts"][0]["functionResponse"]
        assert "id" not in function_response
        assert "name" in function_response
        assert "response" in function_response
        assert function_response["name"] == "read_many_files"
        assert (
            function_response["response"]["output"] == "No files matching the criteria were found or all were skipped."
        )

    def test_clean_contents_for_gemini_api_preserves_other_fields(self):
        """Test that _clean_contents_for_gemini_api preserves other fields and structure"""
        from litellm.llms.gemini.count_tokens.handler import GoogleAIStudioTokenCounter

        token_counter = GoogleAIStudioTokenCounter()

        # Test contents without function responses
        contents_without_function_response = [
            {"parts": [{"text": "This is a regular message"}], "role": "user"},
            {"parts": [{"text": "This is a model response"}], "role": "model"},
        ]

        # Clean the contents
        cleaned_contents = token_counter._clean_contents_for_gemini_api(contents_without_function_response)

        # Verify the contents are unchanged
        assert cleaned_contents == contents_without_function_response

    @pytest.mark.parametrize(
        ("part", "message"),
        [
            (7, in_operator_error(7)),
            (frozenset({"functionResponse"}), "'frozenset' object is not subscriptable"),
            ({"functionResponse": "done"}, "FunctionResponse() argument after ** must be a mapping, not str"),
        ],
    )
    def test_clean_contents_for_gemini_api_rejects_a_malformed_part(self, part: object, message: str) -> None:
        with pytest.raises(TypeError, match=re.escape(message)):
            GeminiCountTokensHandler()._clean_contents_for_gemini_api([{"role": "user", "parts": [part]}])


def _map_image_config(raw_image_config: str) -> dict[str, object]:
    return map_openai_image_params_to_gemini(
        {"imageConfig": raw_image_config},
        "gemini-3.1-flash-image",
        ["imageConfig"],
        drop_params=False,
        parse_image_config_string=True,
    )


def test_map_openai_image_params_to_gemini_forwards_a_json_object_image_config():
    assert _map_image_config('{"aspectRatio": "1:1"}') == {"imageConfig": {"aspectRatio": "1:1"}}


@pytest.mark.parametrize("prefix", ("", "gemini/", "vertex_ai/"))
@pytest.mark.parametrize(
    "model, size, expected",
    (
        ("gemini-3-pro-image", "256x256", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3-pro-image", "512x512", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3-pro-image-preview", "512x512", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3-pro-image", "2048x2048", {"aspectRatio": "1:1", "imageSize": "2K"}),
        ("gemini-3-pro-image", "4096x4096", {"aspectRatio": "1:1", "imageSize": "4K"}),
        ("gemini-3-pro-image", "8192x8192", {"aspectRatio": "1:1", "imageSize": "4K"}),
        ("gemini-nano-banana-3", "4096x4096", {"aspectRatio": "1:1", "imageSize": "4K"}),
        ("gemini-nano-banana-3", "8192x8192", {"aspectRatio": "1:1", "imageSize": "8K"}),
        ("gemini-nano-banana-3", "16384x16384", {"aspectRatio": "1:1", "imageSize": "8K"}),
        ("gemini-3.1-flash-image", "512x512", {"aspectRatio": "1:1", "imageSize": "512"}),
        ("gemini-3.1-flash-image-preview", "512x512", {"aspectRatio": "1:1", "imageSize": "512"}),
        ("gemini-3.1-flash-image", "2048x2048", {"aspectRatio": "1:1", "imageSize": "2K"}),
        ("gemini-3.1-flash-image", "4096x4096", {"aspectRatio": "1:1", "imageSize": "4K"}),
        ("gemini-3.1-flash-lite-image", "256x256", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3.1-flash-lite-image", "512x512", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3.1-flash-lite-image", "2048x2048", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-3.1-flash-lite-image", "4096x4096", {"aspectRatio": "1:1", "imageSize": "1K"}),
        ("gemini-2.5-flash-image", "512x512", {"aspectRatio": "1:1"}),
        ("gemini-2.5-flash-image", "1024x256", {"aspectRatio": "21:9"}),
        ("gemini-2.5-flash-image", "256x1024", {"aspectRatio": "9:16"}),
        ("gemini-2.5-flash-image", "8000x1000", {"aspectRatio": "21:9"}),
        ("gemini-2.5-flash-image", "1000x8000", {"aspectRatio": "9:16"}),
        ("gemini-3.1-flash-image", "1024x256", {"aspectRatio": "4:1", "imageSize": "512"}),
    ),
)
def test_size_mapping_respects_model_image_limits(prefix: str, model: str, size: str, expected: dict[str, str]) -> None:
    """Limits as of 2026-10-26, https://ai.google.dev/gemini-api/docs/image-generation#aspect_ratios_and_image_size."""
    assert map_openai_image_params_to_gemini({"size": size}, prefix + model, ["size"], drop_params=True) == {
        "imageConfig": expected
    }


@pytest.mark.parametrize("prefix", ("", "gemini/", "vertex_ai/"))
@pytest.mark.parametrize(
    "drop_params, expected_image_size", ((False, "8K"), (True, "4K")), ids=("sent as asked", "capped when dropping")
)
def test_size_above_the_largest_tier_is_only_capped_with_drop_params(
    prefix: str, drop_params: bool, expected_image_size: str
) -> None:
    assert map_openai_image_params_to_gemini(
        {"size": "8192x8192"}, prefix + "gemini-3-pro-image", ["size"], drop_params=drop_params
    ) == {"imageConfig": {"aspectRatio": "1:1", "imageSize": expected_image_size}}


@pytest.mark.parametrize(
    "row",
    ({"gemini_max_image_size": "8K"}, {"gemini_chat_model_config": {"max_image_size": "8K"}}),
    ids=("flat", "nested"),
)
def test_size_mapping_reads_the_largest_tier_from_a_flat_or_nested_row(
    monkeypatch: pytest.MonkeyPatch, row: dict[str, object]
) -> None:
    monkeypatch.setitem(litellm.model_cost, "gemini/an-8k-image-model", row)

    assert map_openai_image_params_to_gemini(
        {"size": "11648x6528"}, "gemini/an-8k-image-model", ["size"], drop_params=True
    ) == {"imageConfig": {"aspectRatio": "16:9", "imageSize": "8K"}}


def test_size_mapping_keeps_a_registered_tier_over_the_nested_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost, "gemini/an-8k-image-model", {"gemini_chat_model_config": {"max_image_size": "8K"}}
    )
    litellm.register_model({"gemini/an-8k-image-model": {"gemini_max_image_size": "4K"}})

    assert map_openai_image_params_to_gemini(
        {"size": "11648x6528"}, "gemini/an-8k-image-model", ["size"], drop_params=True
    ) == {"imageConfig": {"aspectRatio": "16:9", "imageSize": "4K"}}


@pytest.mark.parametrize("raw_image_config", ["[1, 2]", '"16:9"', "null"])
def test_map_openai_image_params_to_gemini_drops_or_refuses_a_non_object_image_config(raw_image_config: str):
    with contextlib.suppress(litellm.UnsupportedParamsError):
        assert "imageConfig" not in _map_image_config(raw_image_config)
