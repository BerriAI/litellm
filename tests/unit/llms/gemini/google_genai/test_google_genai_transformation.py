from types import SimpleNamespace
from typing import Final

import httpx
import pytest
from pydantic import JsonValue, TypeAdapter
from respx import MockRouter, Route

import litellm
from litellm.google_genai import agenerate_content_stream
from litellm.llms.gemini.google_genai.transformation import GoogleGenAIConfig
from litellm.llms.vertex_ai.common_utils import GEMINI_MAX_ENUM_BYTES

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_PROMPT: Final = "Hello, can you tell me a short joke?"
_CONTENTS: Final = [{"role": "user", "parts": [{"text": _PROMPT}]}]
_FUNCTION_ARGS: Final = {
    "attendees": ["Bob", "Alice"],
    "date": "2025-03-27",
    "time": "10:00",
    "topic": "Q3 planning",
}


@pytest.mark.parametrize("model", ("gemini-2.5-flash", "vertex_ai/gemini-2.5-flash"))
def test_generate_content_request_maps_provider_parameters(model: str) -> None:
    request: Final = GoogleGenAIConfig().transform_generate_content_request(
        model=model,
        contents=_CONTENTS,
        tools=None,
        generate_content_config_dict={"temperature": 0.4, "topP": 0.8, "topK": 12},
    )

    assert _JSON_OBJECT.validate_python(request) == {
        "model": model,
        "contents": _CONTENTS,
        "tools": None,
        "generationConfig": {"temperature": 0.4, "topP": 0.8, "topK": 12},
    }


@pytest.mark.parametrize("model", ("gemini-2.5-flash", "vertex_ai/gemini-2.5-flash"))
def test_generate_content_response_keeps_text_usage_and_logging_response(model: str) -> None:
    raw_response: Final = httpx.Response(
        200,
        json={
            "responseId": "scripted-response",
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "Scientists trust atoms."}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 5, "totalTokenCount": 20},
        },
    )
    logging_obj: Final = SimpleNamespace(model_call_details={})
    response: Final = GoogleGenAIConfig().transform_generate_content_response(
        model=model,
        raw_response=raw_response,
        logging_obj=logging_obj,
    )

    assert _JSON_OBJECT.validate_python(response.candidates[0]) == {
        "content": {"role": "model", "parts": [{"text": "Scientists trust atoms."}]},
        "finishReason": "STOP",
    }
    assert _JSON_OBJECT.validate_python(response.model_dump(by_alias=True))["usageMetadata"] == {
        "promptTokenCount": 15,
        "candidatesTokenCount": 5,
        "totalTokenCount": 20,
    }
    assert logging_obj.model_call_details == {"httpx_response": raw_response}


def test_generate_content_response_parses_function_call() -> None:
    raw_response: Final = httpx.Response(
        200,
        json={
            "responseId": "scripted-tool-call",
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"functionCall": {"name": "schedule_meeting", "args": _FUNCTION_ARGS}}],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 5, "totalTokenCount": 20},
        },
    )
    logging_obj: Final = SimpleNamespace(model_call_details={})
    response: Final = GoogleGenAIConfig().transform_generate_content_response(
        model="gemini-2.5-flash",
        raw_response=raw_response,
        logging_obj=logging_obj,
    )

    assert _JSON_OBJECT.validate_python(response.candidates[0]) == {
        "content": {
            "role": "model",
            "parts": [{"functionCall": {"name": "schedule_meeting", "args": _FUNCTION_ARGS}}],
        },
        "finishReason": "STOP",
    }


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ([], r"argument after \*\* must be a mapping, not list"),
        (["candidates"], "list indices must be integers or slices, not str"),
    ],
)
def test_generate_content_response_non_object_body_raises_the_error_of_the_failing_lookup(
    body: JsonValue, message: str
) -> None:
    with pytest.raises(TypeError, match=message) as raised:
        GoogleGenAIConfig().transform_generate_content_response(
            model="gemini-2.5-flash",
            raw_response=httpx.Response(200, json=body),
            logging_obj=SimpleNamespace(model_call_details={}),
        )

    assert raised.type is TypeError


def test_generate_content_request_preserves_tool_declarations() -> None:
    tools: Final = [
        {
            "functionDeclarations": [
                {
                    "name": "schedule_meeting",
                    "description": "Schedules a meeting.",
                    "parameters": {
                        "type": "object",
                        "properties": {"topic": {"type": "string"}},
                        "required": ["topic"],
                    },
                }
            ]
        }
    ]
    request: Final = GoogleGenAIConfig().transform_generate_content_request(
        model="gemini-2.5-flash",
        contents=_CONTENTS,
        tools=tools,
        generate_content_config_dict={"temperature": 0.4},
    )

    assert _JSON_OBJECT.validate_python(request) == {
        "model": "gemini-2.5-flash",
        "contents": _CONTENTS,
        "tools": tools,
        "generationConfig": {"temperature": 0.4},
    }


@pytest.mark.asyncio
async def test_generate_content_stream_returns_text_and_usage(
    respx_mock: MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    ).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"responseId":"scripted-stream","candidates":[{"content":{"role":"model","parts":'
                b'[{"text":"Scientists trust "}]}}]}\n\n'
                b'data: {"responseId":"scripted-stream","candidates":[{"content":{"role":"model","parts":'
                b'[{"text":"atoms."}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":15,'
                b'"candidatesTokenCount":5,"totalTokenCount":20}}\n\n'
            ),
        )
    )

    chunks: Final = tuple(
        [
            chunk
            async for chunk in await agenerate_content_stream(
                model="gemini/gemini-2.5-flash",
                contents=_CONTENTS,
                api_key="gemini-offline",
            )
        ]
    )
    frames: Final = tuple(_JSON_OBJECT.validate_json(chunk.removeprefix(b"data: ").strip()) for chunk in chunks)

    assert frames == (
        {
            "responseId": "scripted-stream",
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": "Scientists trust "}]}}
            ],
        },
        {
            "responseId": "scripted-stream",
            "candidates": [{"content": {"role": "model", "parts": [{"text": "atoms."}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 5, "totalTokenCount": 20},
        },
    )
    assert _JSON_OBJECT.validate_json(route.calls.last.request.content) == {
        "model": "gemini-2.5-flash",
        "contents": _CONTENTS,
        "tools": None,
        "generationConfig": {},
    }


@pytest.mark.asyncio
async def test_generate_content_stream_parses_function_call(
    respx_mock: MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    ).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"responseId":"scripted-tool-call","candidates":[{"content":{"role":"model","parts":'
                b'[{"functionCall":{"name":"schedule_meeting","args":{"attendees":["Bob","Alice"],'
                b'"date":"2025-03-27","time":"10:00","topic":"Q3 planning"}}}]}}],"usageMetadata":'
                b'{"promptTokenCount":15,"candidatesTokenCount":5,"totalTokenCount":20}}\n\n'
            ),
        )
    )
    tools: Final = [{"functionDeclarations": [{"name": "schedule_meeting", "parameters": {"type": "object"}}]}]

    chunks: Final = tuple(
        [
            chunk
            async for chunk in await agenerate_content_stream(
                model="gemini/gemini-2.5-flash",
                contents=_CONTENTS,
                tools=tools,
                api_key="gemini-offline",
            )
        ]
    )
    frames: Final = tuple(_JSON_OBJECT.validate_json(chunk.removeprefix(b"data: ").strip()) for chunk in chunks)

    assert frames == (
        {
            "responseId": "scripted-tool-call",
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"functionCall": {"name": "schedule_meeting", "args": _FUNCTION_ARGS}}],
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 5, "totalTokenCount": 20},
        },
    )
    assert _JSON_OBJECT.validate_json(route.calls.last.request.content)["tools"] == tools


@pytest.mark.parametrize(
    ("model", "expected_level"),
    [
        ("gemini-flash-latest", {"type": "integer", "enum": ["1", "2", "5"]}),
        ("gemini-1.5-pro", {"type": "integer"}),
    ],
)
def test_normalize_response_schema_sends_integer_enums_to_gemini_3(
    model: str, expected_level: dict[str, object]
) -> None:
    config_dict: Final = {
        "responseSchema": {"type": "object", "properties": {"level": {"type": "integer", "enum": [1, 2, 5]}}}
    }

    GoogleGenAIConfig._normalize_response_schema(config_dict, model)

    assert config_dict["responseSchema"]["properties"]["level"] == expected_level


@pytest.mark.parametrize("route", ["vertex_ai", "gemini"])
@pytest.mark.parametrize(
    ("takes_json_schema", "sent_key"), [(True, "responseJsonSchema"), (False, "responseSchema")]
)
def test_native_generate_content_sends_the_schema_field_the_called_provider_row_declares(
    monkeypatch: pytest.MonkeyPatch, route: str, takes_json_schema: bool, sent_key: str
) -> None:
    from litellm.llms.vertex_ai.google_genai.transformation import VertexAIGoogleGenAIConfig

    model: Final = "gemini-1.5-custom" if takes_json_schema else "gemini-3-custom"
    other_route: Final = "gemini" if route == "vertex_ai" else "vertex_ai"
    monkeypatch.setitem(
        litellm.model_cost, f"{route}/{model}", {"gemini_supports_response_json_schema": takes_json_schema}
    )
    monkeypatch.setitem(
        litellm.model_cost, f"{other_route}/{model}", {"gemini_supports_response_json_schema": not takes_json_schema}
    )
    config: Final = VertexAIGoogleGenAIConfig() if route == "vertex_ai" else GoogleGenAIConfig()

    request: Final = config.transform_generate_content_request(
        model=model,
        contents=_CONTENTS,
        tools=None,
        generate_content_config_dict={"responseSchema": {"type": "object", "properties": {"a": {"type": "string"}}}},
    )

    assert {"responseJsonSchema", "responseSchema"} & set(_JSON_OBJECT.validate_python(request)["generationConfig"]) == {
        sent_key
    }


@pytest.mark.parametrize(
    ("value_count", "integer_enum_sent"),
    [(GEMINI_MAX_ENUM_BYTES // 10, True), (GEMINI_MAX_ENUM_BYTES // 10 + 1, False)],
)
def test_normalize_response_schema_drops_integer_enums_past_the_enum_budget(
    value_count: int, integer_enum_sent: bool
) -> None:
    values: Final = [10**9 + n for n in range(value_count)]
    config_dict: Final = {
        "responseSchema": {"type": "object", "properties": {"level": {"type": "integer", "enum": values}}}
    }

    GoogleGenAIConfig._normalize_response_schema(config_dict, "gemini-flash-latest")

    assert config_dict["responseSchema"]["properties"]["level"] == (
        {"type": "integer", "enum": [str(value) for value in values]}
        if integer_enum_sent
        else {"type": "integer"}
    )


_ONE_CANDIDATE_MODEL: Final = "gemini-litellm-test-one-candidate"
_IMAGE_OUTPUT_MODEL: Final = "gemini-litellm-test-image-output"
_TEXT_OUTPUT_MODEL: Final = "gemini-litellm-test-text-output"


@pytest.fixture
def candidate_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    for route, provider in (("gemini", "gemini"), ("vertex_ai", "vertex_ai-language-models")):
        monkeypatch.setitem(
            litellm.model_cost,
            f"{route}/{_ONE_CANDIDATE_MODEL}",
            {"litellm_provider": provider, "mode": "chat", "supports_multiple_candidates": False},
        )
        monkeypatch.setitem(
            litellm.model_cost,
            f"{route}/{_IMAGE_OUTPUT_MODEL}",
            {"litellm_provider": provider, "mode": "image_generation", "supports_multiple_candidates": True},
        )
        monkeypatch.setitem(
            litellm.model_cost,
            f"{route}/{_TEXT_OUTPUT_MODEL}",
            {
                "litellm_provider": provider,
                "mode": "chat",
                "supported_output_modalities": ["text"],
                "supports_multiple_candidates": True,
            },
        )


def _native_config(route: str) -> GoogleGenAIConfig:
    from litellm.llms.vertex_ai.google_genai.transformation import VertexAIGoogleGenAIConfig

    return VertexAIGoogleGenAIConfig() if route == "vertex_ai" else GoogleGenAIConfig()


@pytest.mark.usefixtures("candidate_rows")
@pytest.mark.parametrize("route", ["vertex_ai", "gemini"])
@pytest.mark.parametrize(
    ("model", "config", "names"),
    [
        pytest.param(_ONE_CANDIDATE_MODEL, {"candidateCount": 2}, "one candidate per request", id="one_candidate"),
        pytest.param(
            _IMAGE_OUTPUT_MODEL,
            {"candidateCount": 2, "responseModalities": ["TEXT", "IMAGE"]},
            "only when responseModalities is left out",
            id="image_model_with_response_modalities",
        ),
        pytest.param(
            _IMAGE_OUTPUT_MODEL,
            {"candidate_count": 2, "response_modalities": ["IMAGE"]},
            "only when responseModalities is left out",
            id="snake_case_keys",
        ),
    ],
)
def test_native_candidate_count_the_model_cannot_return_answers_a_400_naming_it(
    route: str, model: str, config: dict[str, object], names: str
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
        _native_config(route).map_generate_content_optional_params(config, model)

    assert excinfo.value.status_code == 400
    assert f"{next(iter(config))}=2 " in excinfo.value.message
    assert names in excinfo.value.message
    assert "drop_params" in excinfo.value.message


@pytest.mark.usefixtures("candidate_rows")
@pytest.mark.parametrize("route", ["vertex_ai", "gemini"])
@pytest.mark.parametrize(
    ("model", "config", "drop_params", "sends_candidate_count"),
    [
        pytest.param(_ONE_CANDIDATE_MODEL, {"candidateCount": 2}, True, False, id="drop_params_drops_it"),
        pytest.param(
            _IMAGE_OUTPUT_MODEL,
            {"candidateCount": 2, "responseModalities": ["IMAGE"]},
            True,
            False,
            id="drop_params_drops_it_next_to_response_modalities",
        ),
        pytest.param(_IMAGE_OUTPUT_MODEL, {"candidateCount": 2}, False, True, id="image_model_without_modalities"),
        pytest.param(
            _IMAGE_OUTPUT_MODEL,
            {"candidateCount": 2, "responseModalities": []},
            False,
            True,
            id="image_model_with_empty_response_modalities",
        ),
        pytest.param(_ONE_CANDIDATE_MODEL, {"candidateCount": 1}, False, True, id="one_candidate"),
    ],
)
def test_native_candidate_count_reaches_gemini_only_when_the_model_can_return_it(
    route: str, model: str, config: dict[str, object], drop_params: bool, sends_candidate_count: bool
) -> None:
    mapped: Final = _native_config(route).map_generate_content_optional_params(config, model, drop_params=drop_params)

    assert bool({"candidateCount", "candidate_count"} & set(mapped)) is sends_candidate_count
    assert len(mapped) == len(config) - (not sends_candidate_count)


@pytest.mark.usefixtures("candidate_rows")
def test_native_image_output_a_vertex_model_cannot_give_answers_a_400_naming_it() -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
        _native_config("vertex_ai").map_generate_content_optional_params(
            {"responseModalities": ["TEXT", "IMAGE"]}, _TEXT_OUTPUT_MODEL
        )

    assert excinfo.value.status_code == 400
    assert "does not output images" in excinfo.value.message


@pytest.mark.usefixtures("candidate_rows")
def test_native_image_output_on_an_ai_studio_text_model_reaches_gemini() -> None:
    mapped: Final = _native_config("gemini").map_generate_content_optional_params(
        {"responseModalities": ["TEXT", "IMAGE"]}, _TEXT_OUTPUT_MODEL
    )

    assert mapped == {"responseModalities": ["TEXT", "IMAGE"]}


@pytest.mark.usefixtures("candidate_rows")
@pytest.mark.parametrize(
    ("modalities", "kept"),
    [pytest.param(["TEXT", "IMAGE"], ("TEXT",), id="keeps_text"), pytest.param(["IMAGE"], None, id="leaves_it_out")],
)
def test_native_drop_params_drops_image_output_a_vertex_model_cannot_give_and_keeps_its_candidates(
    modalities: list[str], kept: tuple[str, ...] | None
) -> None:
    mapped: Final = _native_config("vertex_ai").map_generate_content_optional_params(
        {"candidateCount": 2, "responseModalities": modalities}, _TEXT_OUTPUT_MODEL, drop_params=True
    )

    assert next((mapped[key] for key in ("responseModalities", "response_modalities") if key in mapped), None) == kept
    assert 2 in mapped.values()


@pytest.mark.usefixtures("candidate_rows")
def test_native_response_modalities_without_image_on_a_vertex_image_model_answer_a_400() -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
        _native_config("vertex_ai").map_generate_content_optional_params(
            {"responseModalities": ["TEXT"]}, _IMAGE_OUTPUT_MODEL
        )

    assert "always returns images" in excinfo.value.message


@pytest.mark.usefixtures("candidate_rows")
def test_native_several_candidates_with_response_modalities_without_image_on_a_vertex_image_model_say_leave_it_out() -> (
    None
):
    with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
        _native_config("vertex_ai").map_generate_content_optional_params(
            {"candidateCount": 2, "responseModalities": ["TEXT"]}, _IMAGE_OUTPUT_MODEL
        )

    assert "Leave responseModalities out" in excinfo.value.message


@pytest.mark.usefixtures("candidate_rows")
def test_native_drop_params_leaves_response_modalities_without_image_out_on_a_vertex_image_model() -> None:
    mapped: Final = _native_config("vertex_ai").map_generate_content_optional_params(
        {"candidateCount": 2, "responseModalities": ["TEXT"], "temperature": 0.5},
        _IMAGE_OUTPUT_MODEL,
        drop_params=True,
    )

    assert mapped == {"temperature": 0.5}


def _one_candidate_route(respx_mock: MockRouter) -> Route:
    return respx_mock.post(
        url__regex=rf"https://generativelanguage\.googleapis\.com/v1\w+/models/{_ONE_CANDIDATE_MODEL}:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": "Hi"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
            },
        )
    )


@pytest.mark.usefixtures("candidate_rows")
@pytest.mark.respx(assert_all_called=False)
def test_generate_content_with_several_candidates_on_a_one_candidate_model_answers_a_400_before_calling_gemini(
    respx_mock: MockRouter,
) -> None:
    from litellm.google_genai import generate_content

    route: Final = _one_candidate_route(respx_mock)

    with pytest.raises(litellm.UnsupportedParamsError):
        generate_content(
            model=f"gemini/{_ONE_CANDIDATE_MODEL}",
            contents=_CONTENTS,
            config={"candidateCount": 2},
            api_key="gemini-offline",
        )

    assert not route.calls


@pytest.mark.usefixtures("candidate_rows")
def test_generate_content_drop_params_sends_one_candidate_model_no_candidate_count(respx_mock: MockRouter) -> None:
    from litellm.google_genai import generate_content

    route: Final = _one_candidate_route(respx_mock)

    generate_content(
        model=f"gemini/{_ONE_CANDIDATE_MODEL}",
        contents=_CONTENTS,
        config={"candidateCount": 2, "temperature": 0.5},
        api_key="gemini-offline",
        drop_params=True,
    )

    assert _JSON_OBJECT.validate_json(route.calls.last.request.content)["generationConfig"] == {"temperature": 0.5}


_REQUIRED_NAME_IN_BRANCHES: Final = {
    "type": "object",
    "anyOf": [{"properties": {"name": {"const": "People"}}}, {"properties": {"name": {"const": "Email"}}}],
    "required": ["name"],
}


def test_normalize_response_schema_declares_required_names_from_branches() -> None:
    config_dict: Final = {"responseSchema": _REQUIRED_NAME_IN_BRANCHES}

    GoogleGenAIConfig._normalize_response_schema(config_dict, "gemini-2.5-flash")

    assert config_dict == {
        "responseJsonSchema": {
            **_REQUIRED_NAME_IN_BRANCHES,
            "properties": {"name": {"enum": ["People", "Email"], "type": "string"}},
        }
    }


def test_normalize_response_schema_sends_a_callers_response_json_schema_as_is() -> None:
    config_dict: Final = {"responseJsonSchema": _REQUIRED_NAME_IN_BRANCHES}

    GoogleGenAIConfig._normalize_response_schema(config_dict, "gemini-2.5-flash")

    assert config_dict == {"responseJsonSchema": _REQUIRED_NAME_IN_BRANCHES}


def test_normalize_response_schema_declares_required_names_from_google_genai_any_of_branches() -> None:
    sdk_schema: Final = {
        "type": "OBJECT",
        "any_of": [{"properties": {"name": {"enum": ["People"]}}}, {"properties": {"name": {"enum": ["Email"]}}}],
        "required": ["name"],
    }
    config_dict: Final = {"response_schema": sdk_schema}

    GoogleGenAIConfig._normalize_response_schema(config_dict, "gemini-2.5-flash")

    assert config_dict["response_json_schema"]["properties"] == {"name": {"enum": ["People", "Email"]}}

