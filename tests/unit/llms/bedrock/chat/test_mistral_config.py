import base64
import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.bedrock.chat.invoke_transformations.amazon_mistral_transformation import (
    AmazonMistralConfig,
)
from litellm.types.utils import ModelResponse
from tests.unit.conftest import AsyncOnlyImageFetch


def test_mistral_get_outputText():
    # Set initial model response with arbitrary finish reason
    model_response = ModelResponse()
    model_response.choices[0].finish_reason = "None"

    # Models like pixtral will return a completion with the openai format.
    mock_json_with_choices = {
        "choices": [{"message": {"content": "Hello!"}, "finish_reason": "stop"}]
    }

    outputText = AmazonMistralConfig.get_outputText(
        completion_response=mock_json_with_choices, model_response=model_response
    )

    assert outputText == "Hello!"
    assert model_response.choices[0].finish_reason == "stop"

    # Other models might return a completion behind "outputs"
    mock_json_with_output = {"outputs": [{"text": "Hi!", "stop_reason": "finish"}]}

    outputText = AmazonMistralConfig.get_outputText(
        completion_response=mock_json_with_output, model_response=model_response
    )

    assert outputText == "Hi!"
    assert model_response.choices[0].finish_reason == "finish"


@pytest.mark.respx(assert_all_called=True)
def test_mistral_invoke_outputs_become_message_content(respx_mock: respx.Router) -> None:
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/mistral.mistral-7b-instruct-v0%3A2/invoke"
    ).mock(
        return_value=httpx.Response(
            200, json={"outputs": [{"text": " The sky is a canvas of blue.", "stop_reason": "length"}]}
        )
    )

    response: Final = litellm.completion(
        model="bedrock/mistral.mistral-7b-instruct-v0:2",
        messages=[{"role": "user", "content": "Write a short poem about the sky"}],
        max_tokens=10,
        temperature=0.1,
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls[0].request.content) == {
        "prompt": "<s>[INST] Write a short poem about the sky [/INST]\n",
        "max_tokens": 10,
        "temperature": 0.1,
    }
    assert response.choices[0].message.content == " The sky is a canvas of blue."
    assert response.choices[0].finish_reason == "length"


@pytest.mark.parametrize(
    ("system", "expected_prompt"),
    [
        ("You are an AI", "<s>[INST] \nYou are an AI [/INST]\n hey, how's it going?</s> "),
        ([{"type": "text", "text": "You are an AI"}], "<s>[INST] \nYou are an AI [/INST]\n hey, how's it going?</s> "),
        ("", "<s>[INST] \n [/INST]\n hey, how's it going?</s> "),
    ],
    ids=["string", "text-blocks", "empty"],
)
def test_mixtral_invoke_system_prompt_variants_render_into_the_prompt(
    respx_mock: respx.Router, system: str | list[dict[str, str]], expected_prompt: str
) -> None:
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/mistral.mixtral-8x7b-instruct-v0%3A1/invoke"
    ).mock(return_value=httpx.Response(200, json={"outputs": [{"text": "Hi there", "stop_reason": "stop"}]}))

    response: Final = litellm.completion(
        model="bedrock/mistral.mixtral-8x7b-instruct-v0:1",
        messages=[
            {"role": "system", "content": system},
            {"role": "assistant", "content": "hey, how's it going?"},
        ],
        user_continue_message={"role": "user", "content": "Be a good bot!"},
        max_tokens=100,
        temperature=0.3,
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls[0].request.content) == {
        "prompt": expected_prompt,
        "temperature": 0.3,
        "max_tokens": 100,
    }
    assert response.choices[0].message.content == "Hi there"


@pytest.mark.parametrize(
    "model_id",
    [
        "mistral.mistral-large-2407-v1:0",
        "us.mistral.pixtral-large-2502-v1:0",
        "mistral.mistral-large-3-675b-instruct",
    ],
)
@pytest.mark.respx(assert_all_called=True)
def test_chat_era_mistral_invoke_models_get_a_messages_body(respx_mock: respx.Router, model_id: str) -> None:
    route: Final = respx_mock.post(
        f"https://bedrock-runtime.us-west-2.amazonaws.com/model/{model_id.replace(':', '%3A')}/invoke"
    ).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "Hi!"}, "finish_reason": "stop"}]}
        )
    )
    image: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}

    response: Final = litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=[
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": [{"type": "text", "text": "Say hi"}, image]},
        ],
        max_tokens=10,
        temperature=0.2,
        stop=["\n"],
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls[0].request.content) == {
        "messages": [
            {"role": "system", "content": "Be brief"},
            {"role": "user", "content": [{"type": "text", "text": "Say hi"}, image]},
        ],
        "max_tokens": 10,
        "temperature": 0.2,
        "stop": ["\n"],
    }
    assert response.choices[0].message.content == "Hi!"


@pytest.mark.parametrize(
    "model_id",
    [
        "mistral.mistral-7b-instruct-v0:2",
        "mistral.mixtral-8x7b-instruct-v0:1",
        "mistral.mistral-large-2402-v1:0",
        "mistral.mistral-small-2402-v1:0",
    ],
)
@pytest.mark.respx(assert_all_called=True)
def test_text_completion_mistral_invoke_models_keep_the_instruct_prompt(
    respx_mock: respx.Router, model_id: str
) -> None:
    route: Final = respx_mock.post(
        f"https://bedrock-runtime.us-west-2.amazonaws.com/model/{model_id.replace(':', '%3A')}/invoke"
    ).mock(return_value=httpx.Response(200, json={"outputs": [{"text": "Hi!", "stop_reason": "stop"}]}))

    litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=[{"role": "user", "content": "Say hi"}],
        max_tokens=10,
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls[0].request.content) == {
        "prompt": "<s>[INST] Say hi [/INST]\n",
        "max_tokens": 10,
    }


@pytest.mark.parametrize(
    ("assistant_turn", "expected_body"),
    [
        (
            {"role": "assistant", "content": "The color is"},
            {"prompt": "<s>[INST] What color is a flamingo? [/INST]\n The color is</s> ", "max_tokens": 10},
        ),
        (
            {"role": "assistant", "content": "The color is", "prefix": True},
            {
                "messages": [
                    {"role": "user", "content": "What color is a flamingo?"},
                    {"role": "assistant", "content": "The color is", "prefix": True},
                ],
                "max_tokens": 10,
            },
        ),
    ],
    ids=["unprefixed", "prefixed"],
)
@pytest.mark.respx(assert_all_called=True)
def test_chat_era_mistral_invoke_trailing_assistant_turn_gets_a_body_bedrock_serves(
    respx_mock: respx.Router, assistant_turn: dict[str, object], expected_body: dict[str, object]
) -> None:
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/mistral.mistral-large-2407-v1%3A0/invoke"
    ).mock(return_value=httpx.Response(200, json={"outputs": [{"text": " pink.", "stop_reason": "stop"}]}))

    litellm.completion(
        model="bedrock/invoke/mistral.mistral-large-2407-v1:0",
        messages=[{"role": "user", "content": "What color is a flamingo?"}, assistant_turn],
        max_tokens=10,
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls[0].request.content) == expected_body


@pytest.mark.respx(assert_all_called=True)
def test_chat_era_mistral_invoke_sends_a_tool_call_history_as_messages(respx_mock: respx.Router) -> None:
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/mistral.mistral-large-2407-v1%3A0/invoke"
    ).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "Sunny"}, "finish_reason": "stop"}]}
        )
    )
    tool_call: Final = {
        "id": "a1b2c3d4e",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }

    response: Final = litellm.completion(
        model="bedrock/invoke/mistral.mistral-large-2407-v1:0",
        messages=[
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "a1b2c3d4e", "content": "18C and sunny"},
        ],
        max_tokens=10,
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls[0].request.content)["messages"] == [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": "a1b2c3d4e", "content": "18C and sunny"},
    ]
    assert response.choices[0].message.content == "Sunny"


_ASK: Final = {"role": "user", "content": "Weather in Paris?"}
_FOLLOW_UP: Final = {"role": "user", "content": "In one word?"}
_SYSTEM: Final = {"role": "system", "content": "Answer briefly."}
_REPLY: Final = {"role": "assistant", "content": "Let me check."}
_CALL: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {"id": "a1b2c3d4e", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
    ],
}
_RESULT: Final = {"role": "tool", "tool_call_id": "a1b2c3d4e", "content": "18C and sunny"}


@pytest.mark.parametrize(
    ("messages", "body_key"),
    [
        ([_ASK, _REPLY, _SYSTEM, _FOLLOW_UP], "prompt"),
        ([_ASK, _CALL, _RESULT, _SYSTEM, _FOLLOW_UP], "prompt"),
        ([_ASK, _CALL, _RESULT, _FOLLOW_UP], "prompt"),
        ([_ASK, _RESULT], "prompt"),
        ([_SYSTEM, _RESULT], "prompt"),
        ([_SYSTEM, _ASK, _REPLY, _FOLLOW_UP], "messages"),
        ([_ASK, {"role": "developer", "content": "Answer briefly."}, _FOLLOW_UP], "messages"),
        ([_ASK, _REPLY, _REPLY, _FOLLOW_UP], "messages"),
        ([_ASK, _CALL, _RESULT], "messages"),
    ],
    ids=[
        "system-after-assistant",
        "system-after-tool",
        "user-after-tool",
        "tool-after-user",
        "tool-after-system",
        "system-first",
        "developer-after-user",
        "assistant-after-assistant",
        "tool-result-last",
    ],
)
@pytest.mark.parametrize("model_id", ["mistral.mistral-large-2407-v1:0", "us.mistral.pixtral-large-2502-v1:0"])
@pytest.mark.respx(assert_all_called=True)
def test_mistral_invoke_keeps_the_prompt_for_role_orders_the_messages_body_rejects(
    respx_mock: respx.Router, model_id: str, messages: list[dict[str, object]], body_key: str
) -> None:
    reply: Final = (
        {"outputs": [{"text": "Sunny.", "stop_reason": "stop"}]}
        if body_key == "prompt"
        else {"choices": [{"message": {"role": "assistant", "content": "Sunny."}, "finish_reason": "stop"}]}
    )
    route: Final = respx_mock.post(
        f"https://bedrock-runtime.us-west-2.amazonaws.com/model/{model_id.replace(':', '%3A')}/invoke"
    ).mock(return_value=httpx.Response(200, json=reply))

    litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=messages,
        max_tokens=10,
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert set(json.loads(route.calls[0].request.content)) == {body_key, "max_tokens"}


@pytest.mark.parametrize(
    "messages",
    [[_ASK, {"role": "assistant", "content": "The weather is"}], [_ASK, _REPLY, _SYSTEM, _FOLLOW_UP]],
    ids=["trailing-assistant", "system-after-assistant"],
)
@pytest.mark.respx(assert_all_called=True)
def test_messages_only_mistral_invoke_models_get_the_messages_body_whatever_the_role_order(
    respx_mock: respx.Router, messages: list[dict[str, object]]
) -> None:
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/mistral.mistral-large-3-675b-instruct/invoke"
    ).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "Sunny."}, "finish_reason": "stop"}]}
        )
    )

    litellm.completion(
        model="bedrock/invoke/mistral.mistral-large-3-675b-instruct",
        messages=messages,
        max_tokens=10,
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert set(json.loads(route.calls[0].request.content)) == {"messages", "max_tokens"}


@pytest.mark.parametrize(
    ("flags", "messages", "body_key"),
    [
        ({"supports_bedrock_invoke_messages": False}, [_ASK], "prompt"),
        ({"supports_bedrock_invoke_prompt": True}, [_ASK, {"role": "assistant", "content": "It is"}], "prompt"),
        ({"supports_bedrock_invoke_prompt": True}, [_ASK], "messages"),
        ({}, [_ASK, {"role": "assistant", "content": "It is"}], "messages"),
    ],
    ids=["prompt-only", "prompt-for-a-trailing-assistant-turn", "prompt-capable-plain-chat", "unflagged"],
)
@pytest.mark.respx(assert_all_called=True)
def test_mistral_invoke_body_follows_the_cost_map_flags_of_a_model_the_code_never_names(
    respx_mock: respx.Router,
    monkeypatch: pytest.MonkeyPatch,
    flags: dict[str, bool],
    messages: list[dict[str, object]],
    body_key: str,
) -> None:
    model_id: Final = "mistral.mistral-from-the-cost-map-v1:0"
    monkeypatch.setitem(litellm.model_cost, model_id, {"litellm_provider": "bedrock", "mode": "chat", **flags})
    reply: Final = (
        {"outputs": [{"text": "Sunny.", "stop_reason": "stop"}]}
        if body_key == "prompt"
        else {"choices": [{"message": {"role": "assistant", "content": "Sunny."}, "finish_reason": "stop"}]}
    )
    route: Final = respx_mock.post(
        f"https://bedrock-runtime.us-west-2.amazonaws.com/model/{model_id.replace(':', '%3A')}/invoke"
    ).mock(return_value=httpx.Response(200, json=reply))

    litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=messages,
        max_tokens=10,
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert set(json.loads(route.calls[0].request.content)) == {body_key, "max_tokens"}


@pytest.mark.respx(assert_all_called=True)
def test_mistral_invoke_keeps_the_prompt_body_when_a_custom_cost_map_predates_the_body_flags(
    respx_mock: respx.Router,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_id: Final = "mistral.mistral-7b-instruct-v0:2"
    unflagged_row: Final = {
        key: value
        for key, value in litellm.model_cost[model_id].items()
        if key not in ("supports_bedrock_invoke_messages", "supports_bedrock_invoke_prompt")
    }
    monkeypatch.setitem(litellm.model_cost, model_id, unflagged_row)
    route: Final = respx_mock.post(
        f"https://bedrock-runtime.us-west-2.amazonaws.com/model/{model_id.replace(':', '%3A')}/invoke"
    ).mock(return_value=httpx.Response(200, json={"outputs": [{"text": "Sunny.", "stop_reason": "stop"}]}))

    litellm.completion(
        model=f"bedrock/invoke/{model_id}",
        messages=[{"role": "user", "content": "Weather?"}],
        max_tokens=10,
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert set(json.loads(route.calls[0].request.content)) == {"prompt", "max_tokens"}


_PIXTRAL_INVOKE_URL: Final = (
    "https://bedrock-runtime.us-west-2.amazonaws.com/model/us.mistral.pixtral-large-2502-v1%3A0/invoke"
)
_PIXTRAL_REPLY: Final = {"choices": [{"message": {"role": "assistant", "content": "Red"}, "finish_reason": "stop"}]}


def _image_request(model: str, image_url: str) -> dict[str, object]:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color?"},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
        "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
        "aws_region_name": "us-west-2",
    }


@pytest.mark.respx(assert_all_called=True)
def test_pixtral_invoke_inlines_a_remote_image_url_as_base64(respx_mock: respx.Router) -> None:
    png: Final = b"\x89PNG\r\n\x1a\nred-pixel"
    respx_mock.get("https://93.184.215.14/red.png").mock(
        return_value=httpx.Response(200, content=png, headers={"content-type": "image/png"})
    )
    route: Final = respx_mock.post(_PIXTRAL_INVOKE_URL).mock(return_value=httpx.Response(200, json=_PIXTRAL_REPLY))

    response: Final = litellm.completion(
        **_image_request("bedrock/invoke/us.mistral.pixtral-large-2502-v1:0", "https://93.184.215.14/red.png"),
        client=HTTPHandler(),
    )

    sent_parts: Final = json.loads(route.calls[0].request.content)["messages"][0]["content"]
    assert sent_parts[1]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(png).decode()
    assert response.choices[0].message.content == "Red"


@pytest.mark.respx(assert_all_called=True)
async def test_async_pixtral_invoke_fetches_a_remote_image_off_the_event_loop(
    respx_mock: respx.Router, async_only_image_fetch: AsyncOnlyImageFetch
) -> None:
    route: Final = respx_mock.post(_PIXTRAL_INVOKE_URL).mock(return_value=httpx.Response(200, json=_PIXTRAL_REPLY))

    response: Final = await litellm.acompletion(
        **_image_request("bedrock/invoke/us.mistral.pixtral-large-2502-v1:0", "https://images.example.com/red.png"),
        client=AsyncHTTPHandler(client=httpx.AsyncClient()),
    )

    sent_parts: Final = json.loads(route.calls[0].request.content)["messages"][0]["content"]
    assert sent_parts[1]["image_url"]["url"] == async_only_image_fetch.data_url
    assert async_only_image_fetch.fetched == ["https://images.example.com/red.png"]
    assert response.choices[0].message.content == "Red"


@pytest.mark.respx(assert_all_called=True)
async def test_async_prompt_only_mistral_invoke_model_never_fetches_a_remote_image(
    respx_mock: respx.Router, async_only_image_fetch: AsyncOnlyImageFetch
) -> None:
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/mistral.mistral-7b-instruct-v0%3A2/invoke"
    ).mock(return_value=httpx.Response(200, json={"outputs": [{"text": "Hi!", "stop_reason": "stop"}]}))

    await litellm.acompletion(
        **_image_request("bedrock/invoke/mistral.mistral-7b-instruct-v0:2", "https://images.example.com/red.png"),
        client=AsyncHTTPHandler(client=httpx.AsyncClient()),
    )

    assert json.loads(route.calls[0].request.content) == {"prompt": "<s>[INST] What color? [/INST]\n"}
    assert async_only_image_fetch.fetched == []
