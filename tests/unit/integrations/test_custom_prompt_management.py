import datetime
import json
import unittest
from typing import Final, List, Optional, Tuple
from unittest.mock import ANY, Mock, patch

import httpx
import pytest

import litellm
from litellm.integrations.custom_prompt_management import CustomPromptManagement
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.llms.openai import AllMessageValues
from litellm.types.prompts.init_prompts import PromptSpec
from litellm.types.utils import StandardCallbackDynamicParams


@pytest.fixture(autouse=True)
def setup_anthropic_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-some-key")


def _anthropic_message_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-5-sonnet",
            "content": [{"type": "text", "text": "Hi"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )


class TestCustomPromptManagement(CustomPromptManagement):
    def get_chat_completion_prompt(
        self,
        model: str,
        messages: List[AllMessageValues],
        non_default_params: dict,
        prompt_id: Optional[str],
        prompt_variables: Optional[dict],
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: Optional[PromptSpec] = None,
        prompt_label: Optional[str] = None,
        prompt_version: Optional[int] = None,
        ignore_prompt_manager_model: Optional[bool] = False,
        ignore_prompt_manager_optional_params: Optional[bool] = False,
    ) -> Tuple[str, List[AllMessageValues], dict]:
        print(
            "TestCustomPromptManagement: running get_chat_completion_prompt for prompt_id: ",
            prompt_id,
        )
        if prompt_id == "test_prompt_id":
            messages = [
                {"role": "user", "content": "This is the prompt for test_prompt_id"},
            ]
            return model, messages, non_default_params
        elif prompt_id == "prompt_with_variables":
            content = "Hello, {name}! You are {age} years old and live in {city}."
            content_with_variables = content.format(**(prompt_variables or {}))
            messages = [
                {"role": "user", "content": content_with_variables},
            ]
            return model, messages, non_default_params
        else:
            return model, messages, non_default_params


@pytest.mark.asyncio
async def test_custom_prompt_management_with_prompt_id(monkeypatch):
    custom_prompt_management = TestCustomPromptManagement()
    litellm.callbacks = [custom_prompt_management]

    # Mock AsyncHTTPHandler.post method
    client = AsyncHTTPHandler()
    with patch.object(client, "post", return_value=_anthropic_message_response()) as mock_post:
        await litellm.acompletion(
            model="anthropic/claude-3-5-sonnet",
            messages=[{"role": "user", "content": "Hello, how are you?"}],
            client=client,
            prompt_id="test_prompt_id",
        )

        mock_post.assert_called_once()
        print(mock_post.call_args.kwargs)
        request_body = mock_post.call_args.kwargs["json"]
        print("request_body: ", json.dumps(request_body, indent=4))

        assert request_body["model"] == "claude-3-5-sonnet"
        # the message gets applied to the prompt from the custom prompt management callback
        assert (
            request_body["messages"][0]["content"][0]["text"]
            == "This is the prompt for test_prompt_id"
        )


@pytest.mark.asyncio
async def test_custom_prompt_management_with_prompt_id_and_prompt_variables():
    custom_prompt_management = TestCustomPromptManagement()
    litellm.callbacks = [custom_prompt_management]

    # Mock AsyncHTTPHandler.post method
    client = AsyncHTTPHandler()
    with patch.object(client, "post", return_value=_anthropic_message_response()) as mock_post:
        await litellm.acompletion(
            model="anthropic/claude-3-5-sonnet",
            messages=[],
            client=client,
            prompt_id="prompt_with_variables",
            prompt_variables={"name": "John", "age": 30, "city": "New York"},
        )

        mock_post.assert_called_once()
        print(mock_post.call_args.kwargs)
        request_body = mock_post.call_args.kwargs["json"]
        print("request_body: ", json.dumps(request_body, indent=4))

        assert request_body["model"] == "claude-3-5-sonnet"
        # the message gets applied to the prompt from the custom prompt management callback
        assert (
            request_body["messages"][0]["content"][0]["text"]
            == "Hello, John! You are 30 years old and live in New York."
        )


@pytest.mark.asyncio
async def test_custom_prompt_management_without_prompt_id():
    custom_prompt_management = TestCustomPromptManagement()
    litellm.callbacks = [custom_prompt_management]

    # Mock AsyncHTTPHandler.post method
    client = AsyncHTTPHandler()
    with patch.object(client, "post", return_value=_anthropic_message_response()) as mock_post:
        await litellm.acompletion(
            model="anthropic/claude-3-5-sonnet",
            messages=[{"role": "user", "content": "Hello, how are you?"}],
            client=client,
        )

        mock_post.assert_called_once()
        print(mock_post.call_args.kwargs)
        request_body = mock_post.call_args.kwargs["json"]
        print("request_body: ", json.dumps(request_body, indent=4))

        assert request_body["model"] == "claude-3-5-sonnet"
        # the message does not get applied to the prompt from the custom prompt management callback since we did not pass a prompt_id
        assert (
            request_body["messages"][0]["content"][0]["text"] == "Hello, how are you?"
        )


class _UpstreamModelPromptManagement(CustomPromptManagement):
    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: List[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: Optional[str],
        prompt_variables: Optional[dict[str, object]],
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: object,
        prompt_spec: Optional[PromptSpec] = None,
        tools: Optional[List[dict[str, object]]] = None,
        prompt_label: Optional[str] = None,
        prompt_version: Optional[int] = None,
        ignore_prompt_manager_model: Optional[bool] = False,
        ignore_prompt_manager_optional_params: Optional[bool] = False,
    ) -> Tuple[str, List[AllMessageValues], dict[str, object]]:
        callers_extra_body: Final = as_str_mapping(non_default_params.get("extra_body")) or {}
        return model, messages, {**non_default_params, "extra_body": {**callers_extra_body, "model": "gpt-6-luna"}}


class _InPlaceUpstreamModelPromptManagement(CustomPromptManagement):
    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: List[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: Optional[str],
        prompt_variables: Optional[dict[str, object]],
        dynamic_callback_params: StandardCallbackDynamicParams,
        litellm_logging_obj: object,
        prompt_spec: Optional[PromptSpec] = None,
        tools: Optional[List[dict[str, object]]] = None,
        prompt_label: Optional[str] = None,
        prompt_version: Optional[int] = None,
        ignore_prompt_manager_model: Optional[bool] = False,
        ignore_prompt_manager_optional_params: Optional[bool] = False,
    ) -> Tuple[str, List[AllMessageValues], dict[str, object]]:
        extra_body: Final = non_default_params.setdefault("extra_body", {})
        assert isinstance(extra_body, dict)
        extra_body["model"] = "gpt-6-luna"
        return model, messages, non_default_params


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt_manager",
    [
        pytest.param(_UpstreamModelPromptManagement, id="returns-new-params"),
        pytest.param(_InPlaceUpstreamModelPromptManagement, id="edits-params-in-place"),
    ],
)
@pytest.mark.parametrize(
    ("callers_extra_body", "served_models"),
    [
        pytest.param(None, ["gpt-6-luna"], id="caller-sends-no-extra-body"),
        pytest.param({"top_k": 3}, ["gpt-6-luna"], id="caller-sets-another-field"),
        pytest.param({"messages": [{"role": "user", "content": "from extra_body"}]}, [], id="caller-sets-messages"),
    ],
)
async def test_prompt_manager_extra_body_is_sent_unless_the_callers_own_sets_a_request_field(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock,
    prompt_manager: type[CustomPromptManagement],
    callers_extra_body: Optional[dict],
    served_models: List[str],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [prompt_manager()])
    served: Final = respx_mock.post("https://gateway.internal/v1/chat/completions").respond(
        200,
        json={
            "id": "chatcmpl-prompt-manager",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-6-luna",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )
    request: Final = {
        "model": "custom_openai/served-model",
        "api_base": "https://gateway.internal/v1",
        "api_key": "test-key",
        "messages": [{"role": "user", "content": "hello"}],
        "prompt_id": "luna_prompt",
    }

    callers_params: Final = {} if callers_extra_body is None else {"extra_body": {**callers_extra_body}}

    if served_models:
        await litellm.acompletion(**request, **callers_params)
    else:
        with pytest.raises(litellm.UnsupportedParamsError):
            await litellm.acompletion(**request, **callers_params)

    assert [json.loads(call.request.content)["model"] for call in served.calls] == served_models
