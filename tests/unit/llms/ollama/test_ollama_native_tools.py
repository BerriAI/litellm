import base64
import io
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.model_cost_table import AnsweredLate
from litellm.llms.ollama import common_utils
from litellm.llms.ollama.common_utils import server_lists_tools_for_model

_SERVER: Final = "http://ollama.test:11434"
_MODEL: Final = "ollama/local-tools-model"
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
_QUESTION: Final = {"role": "user", "content": "What is the weather in Paris?"}
_CALL: Final = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}
_RESULT: Final = {"role": "tool", "tool_call_id": "call_1", "content": "Paris: 22 degrees, clear"}


def _turn(call: Mapping[str, object]) -> list[Mapping[str, object]]:
    return [_QUESTION, {"role": "assistant", "content": None, "tool_calls": [call]}, _RESULT]


def _tool(parameters: object) -> dict[str, object]:
    return {"type": "function", "function": {"name": "get_weather", "parameters": parameters}}


@pytest.fixture(autouse=True)
def _forget_tool_support(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(litellm, "add_function_to_prompt", False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    server_lists_tools_for_model.cache_clear()
    yield
    server_lists_tools_for_model.cache_clear()


def _show(respx_mock: respx.MockRouter, capabilities: Sequence[str] = ("completion", "tools")) -> respx.Route:
    return respx_mock.post(f"{_SERVER}/api/show").respond(json={"capabilities": list(capabilities)})


def _chat(respx_mock: respx.MockRouter, message: Mapping[str, object], done_reason: str = "stop") -> respx.Route:
    return respx_mock.post(f"{_SERVER}/api/chat").respond(
        json={
            "model": "local-tools-model",
            "message": {"role": "assistant", **message},
            "done": True,
            "done_reason": done_reason,
            "prompt_eval_count": 7,
            "eval_count": 3,
        }
    )


def _generate(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(f"{_SERVER}/api/generate").respond(
        json={
            "model": "local-tools-model",
            "response": '{"name": "get_weather", "arguments": {"city": "Paris"}}',
            "done": True,
            "prompt_eval_count": 7,
            "eval_count": 3,
        }
    )


def _sent(route: respx.Route) -> dict[str, object]:
    return json.loads(route.calls.last.request.content)


def test_a_tool_result_is_answered_in_plain_text_through_ollamas_own_tool_support(respx_mock: respx.MockRouter) -> None:
    _show(respx_mock)
    chat: Final = _chat(respx_mock, {"content": "It is 22 degrees and clear in Paris."})

    response: Final = litellm.completion(
        model=_MODEL, messages=_turn(_CALL), tools=[_WEATHER_TOOL], api_base=_SERVER, num_ctx=4096
    )

    body: Final = _sent(chat)
    assert body["tools"] == [_WEATHER_TOOL]
    assert "format" not in body
    assert body["options"] == {"num_ctx": 4096}
    assert [message["role"] for message in body["messages"]] == ["user", "assistant", "tool"]
    assert body["messages"][1]["tool_calls"] == [
        {"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
    ]
    assert body["messages"][2]["content"] == _RESULT["content"]
    assert response.choices[0].message.content == "It is 22 degrees and clear in Paris."
    assert response.choices[0].message.tool_calls is None
    assert response.choices[0].finish_reason == "stop"
    assert response.model == _MODEL
    assert response._hidden_params["custom_llm_provider"] == "ollama"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (7, 3)
    assert litellm.add_function_to_prompt is False


@pytest.mark.parametrize("call_id", [{"id": "call_ollama"}, {}], ids=["with-an-id", "without-an-id"])
def test_a_native_tool_call_comes_back_without_text_and_with_an_id(
    respx_mock: respx.MockRouter, call_id: Mapping[str, str]
) -> None:
    _show(respx_mock)
    _chat(
        respx_mock,
        {
            "content": "",
            "tool_calls": [{**call_id, "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}],
        },
    )

    choice: Final = litellm.completion(
        model=_MODEL, messages=[_QUESTION], tools=[_WEATHER_TOOL], api_base=_SERVER
    ).choices[0]

    assert choice.finish_reason == "tool_calls"
    assert choice.message.content is None
    assert choice.message.tool_calls[0].id
    assert choice.message.tool_calls[0].function.name == "get_weather"
    assert json.loads(choice.message.tool_calls[0].function.arguments) == {"city": "Rome"}


@pytest.mark.parametrize("arguments", [{}, {"city": "Rome"}], ids=["no-arguments", "arguments"])
def test_a_streamed_native_reply_keeps_one_id_and_gives_every_tool_call_an_id(
    respx_mock: respx.MockRouter, arguments: Mapping[str, str]
) -> None:
    _show(respx_mock)
    parts: Final = (
        {"message": {"role": "assistant", "content": "Looking "}, "done": False},
        {"message": {"role": "assistant", "content": "it up."}, "done": False},
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "get_weather", "arguments": arguments}}],
            },
            "done": False,
        },
        {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 7,
            "eval_count": 3,
        },
    )
    respx_mock.post(f"{_SERVER}/api/chat").respond(
        content="".join(json.dumps({"model": "local-tools-model", **part}) + "\n" for part in parts).encode()
    )

    chunks: Final = tuple(
        litellm.completion(model=_MODEL, messages=[_QUESTION], tools=[_WEATHER_TOOL], api_base=_SERVER, stream=True)
    )

    deltas: Final = tuple(chunk.choices[0].delta for chunk in chunks)
    calls: Final = tuple(call for delta in deltas for call in delta.tool_calls or ())
    assert len({chunk.id for chunk in chunks}) == 1
    assert "".join(delta.content or "" for delta in deltas) == "Looking it up."
    assert [call.function.name for call in calls] == ["get_weather"]
    assert json.loads(calls[0].function.arguments) == arguments
    assert calls[0].id
    assert chunks[-1].choices[0].finish_reason == "tool_calls"


@pytest.mark.parametrize(
    "request_params",
    [
        pytest.param({"tool_choice": "required"}, id="any-tool-forced"),
        pytest.param({"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}, id="one-tool-forced"),
        pytest.param({"response_format": {"type": "json_object"}}, id="json-object-format"),
        pytest.param({"format": "json"}, id="ollama-format"),
        pytest.param({"extra_body": {"format": "json"}}, id="ollama-format-in-extra-body"),
        *(
            pytest.param({"extra_body": {field: value}}, id=f"generate-only-{field}")
            for field, value in {
                "system": "Be brief.",
                "template": "{{ .Prompt }}",
                "raw": True,
                "context": [1, 2],
                "suffix": "end",
                "images": ["aGk="],
            }.items()
        ),
        pytest.param({"messages": [{"role": "system", "content": "Look up Paris."}]}, id="only-a-system-message"),
        pytest.param({"messages": [_RESULT]}, id="no-user-message"),
        pytest.param({"messages": [_QUESTION, {"role": "assistant", "content": "It is"}]}, id="ends-on-the-assistant"),
        pytest.param({"roles": {"user": {"pre_message": "U:", "post_message": ""}}}, id="custom-prompt-template"),
        pytest.param({"tools": None, "functions": [_WEATHER_TOOL["function"]]}, id="legacy-functions"),
        pytest.param(
            {"functions": [_WEATHER_TOOL["function"]], "drop_params": True}, id="legacy-functions-beside-tools"
        ),
        pytest.param({"tools": [_WEATHER_TOOL, {"type": "web_search_preview"}]}, id="hosted-tool"),
        pytest.param({"tools": [_tool({"type": "object", "properties": {"city": True}})]}, id="boolean-property"),
        pytest.param({"tools": [_tool({"type": ["object", "null"]})]}, id="list-of-parameter-types"),
        pytest.param({"tools": [_tool({"type": "object", "required": "city"})]}, id="required-not-a-list"),
        pytest.param(
            {"messages": _turn({key: value for key, value in _CALL.items() if key != "type"})}, id="call-without-type"
        ),
        pytest.param(
            {"messages": _turn({**_CALL, "function": {"name": "get_weather", "arguments": '["Paris"]'}})},
            id="call-arguments-not-an-object",
        ),
        pytest.param(
            {
                "messages": [
                    _QUESTION,
                    {"role": "assistant", "content": None, "function_call": _CALL["function"]},
                    {"role": "function", "name": "get_weather", "content": "Paris: 22 degrees, clear"},
                ]
            },
            id="legacy-function-turn",
        ),
    ],
)
def test_a_request_native_tools_cannot_carry_still_prompts_for_the_call(
    respx_mock: respx.MockRouter, request_params: Mapping[str, object]
) -> None:
    _show(respx_mock)
    generate: Final = _generate(respx_mock)

    response: Final = litellm.completion(
        **{
            "model": _MODEL,
            "messages": [_QUESTION],
            "tools": [_WEATHER_TOOL],
            "api_base": _SERVER,
            **request_params,
        }
    )

    body: Final = _sent(generate)
    assert body["format"] == "json"
    assert "To call a function, reply with JSON ONLY" in body["prompt"]
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(httpx.Response(200, json={"capabilities": ["completion"]}), id="no-tool-support"),
        pytest.param(httpx.Response(200, json={"template": "{{ .Tools }}"}), id="server-lists-no-capabilities"),
        pytest.param(httpx.Response(404, json={"error": "model not found"}), id="unknown-model"),
        pytest.param(httpx.Response(200, text="<html>gateway</html>"), id="not-json"),
        pytest.param(httpx.Response(200, json=["tools"]), id="not-an-object"),
        pytest.param(httpx.ConnectError("refused"), id="unreachable"),
    ],
)
def test_a_model_the_server_does_not_list_tools_for_still_prompts_for_the_call(
    respx_mock: respx.MockRouter, answer: httpx.Response | Exception
) -> None:
    show: Final = respx_mock.post(f"{_SERVER}/api/show").mock(side_effect=[answer])
    generate: Final = _generate(respx_mock)

    response: Final = litellm.completion(model=_MODEL, messages=_turn(_CALL), tools=[_WEATHER_TOOL], api_base=_SERVER)

    assert show.called
    assert _sent(generate)["format"] == "json"
    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"


class _NeverAnswers(Executor):
    def submit(self, fn: Callable[..., object], /, *args: object, **kwargs: object) -> Future[object]:
        return Future()


def test_a_server_slow_to_say_whether_it_takes_tools_does_not_hold_up_the_request(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(common_utils, "_TOOL_SUPPORT_ANSWERS", AnsweredLate(0, _NeverAnswers()))
    generate: Final = _generate(respx_mock)

    litellm.completion(model=_MODEL, messages=[_QUESTION], tools=[_WEATHER_TOOL], api_base=_SERVER)

    assert _sent(generate)["format"] == "json"


def test_tool_support_is_remembered_between_requests(respx_mock: respx.MockRouter) -> None:
    show: Final = _show(respx_mock)
    chat: Final = _chat(respx_mock, {"content": "hi"})

    litellm.completion(model=_MODEL, messages=[_QUESTION], tools=[_WEATHER_TOOL], api_base=_SERVER)
    asked: Final = show.call_count
    for _ in range(3):
        litellm.completion(model=_MODEL, messages=[_QUESTION], tools=[_WEATHER_TOOL], api_base=_SERVER)

    assert asked > 0
    assert show.call_count == asked
    assert chat.call_count == 4


@pytest.mark.parametrize("tool_choice", ["auto", "none"])
def test_a_tool_choice_that_forces_no_call_uses_ollamas_own_tool_support(
    respx_mock: respx.MockRouter, tool_choice: str
) -> None:
    _show(respx_mock)
    chat: Final = _chat(respx_mock, {"content": "hi"})

    litellm.completion(
        model=_MODEL,
        messages=[_QUESTION],
        tools=[_WEATHER_TOOL],
        tool_choice=tool_choice,
        api_base=_SERVER,
        drop_params=True,
    )

    assert chat.call_count == 1


def test_a_mocked_request_asks_the_server_nothing(respx_mock: respx.MockRouter) -> None:
    show: Final = _show(respx_mock)

    response: Final = litellm.completion(
        model=_MODEL, messages=[_QUESTION], tools=[_WEATHER_TOOL], api_base=_SERVER, mock_response="mocked"
    )

    assert response.choices[0].message.content == "mocked"
    assert not show.called


@pytest.mark.parametrize(
    "request_params",
    [{"tools": []}, {"tools": [_WEATHER_TOOL], "additional_drop_params": ["tools"]}],
    ids=["empty", "dropped"],
)
def test_a_request_left_without_tools_is_never_sent_to_the_chat_endpoint(
    respx_mock: respx.MockRouter, request_params: Mapping[str, object]
) -> None:
    _show(respx_mock)
    generate: Final = _generate(respx_mock)

    litellm.completion(model=_MODEL, messages=[_QUESTION], api_base=_SERVER, **request_params)

    assert generate.call_count == 1


@pytest.mark.parametrize(
    ("credentials", "authorization"),
    [
        ({"api_key": "deployment-key"}, "Bearer deployment-key"),
        ({"extra_headers": {"Authorization": "Bearer header-key"}}, "Bearer header-key"),
        ({}, None),
    ],
    ids=["api-key", "header", "none"],
)
def test_the_tool_lookup_and_the_native_request_send_the_deployments_own_credential(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    credentials: Mapping[str, object],
    authorization: str | None,
) -> None:
    monkeypatch.setattr(litellm, "api_key", "key-of-another-provider")
    monkeypatch.setattr(litellm, "ollama_key", "key-of-ollama-chat")
    show: Final = _show(respx_mock)
    chat: Final = _chat(respx_mock, {"content": "hi"})

    litellm.completion(model=_MODEL, messages=[_QUESTION], tools=[_WEATHER_TOOL], api_base=_SERVER, **credentials)

    assert show.calls[0].request.headers.get("authorization") == authorization
    assert chat.calls.last.request.headers.get("authorization") == authorization


@pytest.mark.parametrize("prefix", ["", "/prefix", "/v1"])
@pytest.mark.parametrize("suffix", ["", "/", "/api/generate", "/api/generate/"])
def test_a_native_request_reaches_the_chat_endpoint_from_any_api_base_the_route_takes(
    respx_mock: respx.MockRouter, prefix: str, suffix: str
) -> None:
    respx_mock.post(f"{_SERVER}{prefix}/api/show").respond(json={"capabilities": ["tools"]})
    chat: Final = respx_mock.post(f"{_SERVER}{prefix}/api/chat").respond(
        json={"model": "m", "message": {"role": "assistant", "content": "hi"}, "done": True}
    )

    litellm.completion(model=_MODEL, messages=[_QUESTION], tools=[_WEATHER_TOOL], api_base=f"{_SERVER}{prefix}{suffix}")

    assert chat.call_count == 1


async def test_a_native_request_sends_the_bytes_of_a_remote_image(
    respx_mock: respx.MockRouter, async_only_image_fetch
) -> None:
    _show(respx_mock)
    chat: Final = _chat(respx_mock, {"content": "Green"})

    await litellm.acompletion(
        model=_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What colour is this?"},
                    {"type": "image_url", "image_url": {"url": "https://img.test/native-tools.png"}},
                ],
            }
        ],
        tools=[_WEATHER_TOOL],
        api_base=_SERVER,
    )

    assert _sent(chat)["messages"] == [
        {"role": "user", "content": "What colour is this?", "images": [async_only_image_fetch.base64_png]}
    ]


def test_a_native_request_reencodes_an_image_older_servers_cannot_read(respx_mock: respx.MockRouter) -> None:
    from PIL import Image

    webp: Final = io.BytesIO()
    Image.new("RGB", (2, 2), "green").save(webp, "WEBP")
    _show(respx_mock)
    chat: Final = _chat(respx_mock, {"content": "Green"})
    data_url: Final = f"data:image/webp;base64,{base64.b64encode(webp.getvalue()).decode()}"

    litellm.completion(
        model=_MODEL,
        messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url}}]}],
        tools=[_WEATHER_TOOL],
        api_base=_SERVER,
    )

    sent_image: Final = base64.b64decode(_sent(chat)["messages"][0]["images"][0])
    assert Image.open(io.BytesIO(sent_image)).format == "JPEG"
