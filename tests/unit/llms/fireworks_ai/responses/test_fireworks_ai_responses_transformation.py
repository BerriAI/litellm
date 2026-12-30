import json
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final, TypedDict, cast
from unittest.mock import MagicMock, patch
from urllib.parse import quote

import httpx
import pytest
import respx
from openai.types.responses import (
    EasyInputMessage,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseReasoningItem,
)
from openai.types.responses.response_input_param import FunctionCallOutput
from openai.types.responses.tool_param import Mcp
from typing_extensions import ReadOnly

import litellm
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import CONVERTED_SYSTEM_NOTE
from litellm.llms.fireworks_ai.responses.transformation import FireworksAIResponsesAPIConfig
from litellm.types.llms.openai import InputTokensDetails, ResponseAPIUsage, ResponseInputParam, ResponsesAPIResponse
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager
from tests.unit.llms.fireworks_ai.latest_router_aliases import LATEST_ROUTER_ALIAS_TARGETS

FIREWORKS_RESPONSES_URL: Final = "https://api.fireworks.ai/inference/v1/responses"
HTTPX_CLIENT_FACTORY: Final = "litellm.llms.custom_httpx.llm_http_handler.get_httpx_client"
NO_HEADERS: Final[Mapping[str, str]] = MappingProxyType({})
NO_PARAMS: Final[Mapping[str, object]] = MappingProxyType({})


class _GeneratedSessionMetadata(TypedDict):
    litellm_session_id_generated: ReadOnly[bool]


def _fireworks_response(model: str) -> Mapping[str, object]:
    return ResponsesAPIResponse(
        id="resp_0e946f2d46bf4b49bf8b29ff78083583",
        object="response",
        created_at=1788550000,
        model=model,
        status="completed",
        output=(
            ResponseReasoningItem(id="rs_1", summary=(), type="reasoning"),
            ResponseOutputMessage(
                id="msg_1",
                status="completed",
                role="assistant",
                type="message",
                content=(ResponseOutputText(type="output_text", text="Paris is clear and 21C.", annotations=()),),
            ),
            ResponseFunctionToolCall(
                id="fc_1",
                call_id="call_abc123",
                name="get_weather",
                arguments='{"city": "Paris"}',
                status="completed",
                type="function_call",
            ),
        ),
        usage=ResponseAPIUsage(
            input_tokens=179,
            output_tokens=100,
            total_tokens=279,
            input_tokens_details=InputTokensDetails(cached_tokens=0),
        ),
    ).model_dump(mode="json", exclude_none=True)


def _mock_http_client(response_body: Mapping[str, object]) -> MagicMock:
    client: Final = MagicMock()
    response: Final = MagicMock()
    response.status_code = 200
    response.headers = httpx.Headers((("content-type", "application/json"),))
    response.json.return_value = response_body
    response.text = json.dumps(response_body)
    client.post.return_value = response
    return client


def _fireworks_responses_route(model: str) -> respx.Route:
    return respx.post(FIREWORKS_RESPONSES_URL).mock(return_value=httpx.Response(200, json=_fireworks_response(model)))


def _routed_body(route: respx.Route) -> Mapping[str, object]:
    return json.loads(route.calls.last.request.content)


def _sent_request(client: MagicMock) -> tuple[str, Mapping[str, str], Mapping[str, object]]:
    kwargs: Final = client.post.call_args.kwargs
    body: Final = kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
    return kwargs["url"], kwargs["headers"], body


@pytest.fixture(autouse=True)
def fireworks_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "FIREWORKS_API_KEY",
        "FIREWORKS_AI_API_KEY",
        "FIREWORKSAI_API_KEY",
        "FIREWORKS_AI_TOKEN",
        "FIREWORKS_API_BASE",
    ):
        monkeypatch.delenv(name, raising=False)


def test_fireworks_ai_provider_config_registration() -> None:
    config: Final = ProviderConfigManager.get_provider_responses_api_config(
        model="accounts/fireworks/models/kimi-k3", provider=LlmProviders.FIREWORKS_AI
    )
    assert isinstance(config, FireworksAIResponsesAPIConfig)
    assert config.custom_llm_provider == LlmProviders.FIREWORKS_AI


def test_responses_call_hits_native_endpoint_with_mcp_tool_untouched() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/kimi-k3"))
    mcp_tool: Final[Mcp] = {
        "type": "mcp",
        "server_label": "deepwiki",
        "server_url": "https://mcp.deepwiki.com/mcp",
        "require_approval": "never",
    }
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        response: Final = litellm.responses(
            model="fireworks_ai/accounts/fireworks/models/kimi-k3",
            input="What is litellm?",
            tools=[mcp_tool],
            api_key="fw-test-key",
        )
    url, headers, body = _sent_request(client)
    assert url == FIREWORKS_RESPONSES_URL
    assert headers["Authorization"] == "Bearer fw-test-key"
    assert body["model"] == "accounts/fireworks/models/kimi-k3"
    assert tuple(body["tools"]) == (mcp_tool,)
    assert "messages" not in body
    assert isinstance(response, ResponsesAPIResponse)
    function_calls: Final = tuple(item for item in response.output if getattr(item, "type", None) == "function_call")
    assert getattr(function_calls[0], "call_id", None) == "call_abc123"


def test_responses_call_expands_bare_model_name_to_fireworks_resource() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/glm-5p3"))
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(model="fireworks_ai/glm-5p3", input="hi", api_key="fw-test-key")
    _, _, body = _sent_request(client)
    assert body["model"] == "accounts/fireworks/models/glm-5p3"


def test_responses_call_forwards_previous_response_id_and_store() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/kimi-k3"))
    tool_output: Final[FunctionCallOutput] = {
        "type": "function_call_output",
        "call_id": "call_abc123",
        "output": "{}",
    }
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(
            model="fireworks_ai/kimi-k3",
            input=[tool_output],
            previous_response_id="resp_0e946f2d46bf4b49bf8b29ff78083583",
            store=True,
            api_key="fw-test-key",
        )
    _, _, body = _sent_request(client)
    assert body["previous_response_id"] == "resp_0e946f2d46bf4b49bf8b29ff78083583"
    assert body["store"] is True
    assert body["input"][0]["call_id"] == "call_abc123"


def test_responses_call_folds_developer_items_into_instructions() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/qwen3p8-2p4t-a95b"))
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(
            model="fireworks_ai/accounts/fireworks/models/qwen3p8-2p4t-a95b",
            input=[
                {"role": "user", "content": "Hi there"},
                {"role": "developer", "content": "Answer with exactly one word."},
                {"role": "user", "content": [{"type": "input_text", "text": "What is the capital of France?"}]},
            ],
            api_key="fw-test-key",
        )
    _, _, body = _sent_request(client)
    assert body["instructions"] == "Answer with exactly one word."
    assert tuple(body["input"]) == (
        {"role": "user", "content": "Hi there"},
        {"role": "user", "content": [{"type": "input_text", "text": "What is the capital of France?"}]},
    )


@respx.mock
def test_responses_call_keeps_developer_items_in_place_for_a_deployment_that_accepts_later_system_items() -> None:
    route: Final = _fireworks_responses_route("accounts/fireworks/models/accepts-later-system")
    litellm.responses(
        model="fireworks_ai/accounts/fireworks/models/accepts-later-system",
        instructions="You are Codex",
        input=[
            {"role": "user", "content": "Hi there"},
            {"role": "developer", "content": "Answer with exactly one word."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        model_info={"id": "deployment-1", "supports_mid_conversation_system": True},
        api_key="fw-test-key",
    )
    body: Final = _routed_body(route)
    assert body["instructions"] == "You are Codex"
    assert tuple(body["input"]) == (
        {"role": "user", "content": "Hi there"},
        {"role": "system", "content": "Answer with exactly one word.", "type": "message"},
        {"role": "user", "content": "What is the capital of France?"},
    )


@respx.mock
@pytest.mark.parametrize(
    "model",
    [
        "fireworks_ai/accounts/fireworks/models/kimi-k3",
        "fireworks_ai/accounts/fireworks/models/glm-5p3",
        "fireworks_ai/accounts/fireworks/routers/kimi-k3-fast",
        "fireworks_ai/glm-5p3-us",
        "fireworks_ai/models/kimi-k3",
        "fireworks_ai/routers/kimi-k3-fast",
    ],
)
def test_responses_call_keeps_developer_items_in_place_for_a_model_the_cost_map_declares_accepts_them(
    model: str,
) -> None:
    route: Final = _fireworks_responses_route(model.removeprefix("fireworks_ai/"))
    litellm.responses(
        model=model,
        instructions="You are Codex",
        input=[
            {"role": "user", "content": "Hi there"},
            {"role": "developer", "content": "Answer with exactly one word."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        api_key="fw-test-key",
    )
    body: Final = _routed_body(route)
    assert body["instructions"] == "You are Codex"
    assert tuple(body["input"]) == (
        {"role": "user", "content": "Hi there"},
        {"role": "system", "content": "Answer with exactly one word.", "type": "message"},
        {"role": "user", "content": "What is the capital of France?"},
    )


@respx.mock
@pytest.mark.parametrize(("alias", "target"), LATEST_ROUTER_ALIAS_TARGETS)
def test_latest_router_alias_places_developer_items_like_the_model_it_points_to(alias: str, target: str) -> None:
    route: Final = _fireworks_responses_route(alias)
    for model in (alias, target):
        litellm.responses(
            model=f"fireworks_ai/{model}",
            input=[
                {"role": "user", "content": "Hi there"},
                {"role": "developer", "content": "Answer with exactly one word."},
                {"role": "user", "content": "What is the capital of France?"},
                {"type": "message", "role": "assistant", "content": "Paris"},
                {"role": "developer", "content": "Reply with PONG."},
            ],
            api_key="fw-test-key",
        )
    alias_body, target_body = (json.loads(call.request.content) for call in route.calls)
    assert alias_body["model"] == alias
    assert {**alias_body, "model": target} == target_body


@respx.mock
def test_responses_call_moves_a_later_developer_item_into_a_leading_system_item_when_the_loaded_cost_map_turns_the_flag_off(
    declare_mid_conversation_system: Callable[[str, bool], None],
) -> None:
    declare_mid_conversation_system("fireworks_ai/accounts/fireworks/models/kimi-k3", False)
    route: Final = _fireworks_responses_route("accounts/fireworks/models/kimi-k3")
    litellm.responses(
        model="fireworks_ai/accounts/fireworks/models/kimi-k3",
        input=[
            {"role": "user", "content": "Hi there"},
            {"role": "developer", "content": "Answer with exactly one word."},
            {"role": "user", "content": "What is the capital of France?"},
            {"type": "message", "role": "assistant", "content": "Paris"},
            {"role": "developer", "content": "Reply with PONG."},
        ],
        api_key="fw-test-key",
    )
    body: Final = _routed_body(route)
    assert ("instructions" in body, tuple(body["input"])) == (
        False,
        (
            {"type": "message", "role": "system", "content": "Answer with exactly one word."},
            {"role": "user", "content": "Hi there"},
            {"role": "user", "content": "What is the capital of France?"},
            {"type": "message", "role": "assistant", "content": "Paris"},
            {"role": "user", "content": "Reply with PONG.", "type": "message"},
        ),
    )


@respx.mock
def test_responses_call_folds_developer_items_and_keeps_the_closing_one_as_a_system_item_for_an_undeclared_model() -> (
    None
):
    route: Final = _fireworks_responses_route("accounts/fireworks/models/qwen3p8-2p4t-a95b")
    litellm.responses(
        model="fireworks_ai/accounts/fireworks/models/qwen3p8-2p4t-a95b",
        input=[
            {"role": "user", "content": "Hi there"},
            {"role": "developer", "content": "Answer with exactly one word."},
            {"role": "user", "content": "What is the capital of France?"},
            {"type": "message", "role": "assistant", "content": "Paris"},
            {"role": "developer", "content": "Reply with PONG."},
        ],
        api_key="fw-test-key",
    )
    body: Final = _routed_body(route)
    assert body["instructions"] == "Answer with exactly one word."
    assert tuple(body["input"]) == (
        {"role": "user", "content": "Hi there"},
        {"role": "user", "content": "What is the capital of France?"},
        {"type": "message", "role": "assistant", "content": "Paris"},
        {"role": "system", "content": "Reply with PONG.", "type": "message"},
    )


@respx.mock
def test_responses_call_stores_a_folded_developer_item_and_sends_the_closing_one_as_a_user_turn_on_a_system_first_deployment() -> (
    None
):
    route: Final = _fireworks_responses_route("accounts/fireworks/models/qwen3p8-2p4t-a95b")
    litellm.responses(
        model="fireworks_ai/accounts/fireworks/models/qwen3p8-2p4t-a95b",
        input=[
            {"role": "user", "content": "Hi there"},
            {"role": "developer", "content": "Answer with exactly one word."},
            {"role": "user", "content": "What is the capital of France?"},
            {"type": "message", "role": "assistant", "content": "Paris"},
            {"role": "developer", "content": "Reply with PONG."},
        ],
        model_info={"id": "deployment-1", "supports_mid_conversation_system": False},
        api_key="fw-test-key",
    )
    body: Final = _routed_body(route)
    assert body.get("instructions") is None
    assert tuple(body["input"]) == (
        {"type": "message", "role": "system", "content": "Answer with exactly one word."},
        {"role": "user", "content": "Hi there"},
        {"role": "user", "content": "What is the capital of France?"},
        {"type": "message", "role": "assistant", "content": "Paris"},
        {"role": "user", "content": "Reply with PONG.", "type": "message"},
    )


def test_responses_call_folds_instructions_and_developer_item_into_instructions_with_reasoning_replayed() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/qwen3p8-2p4t-a95b"))
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(
            model="fireworks_ai/accounts/fireworks/models/qwen3p8-2p4t-a95b",
            instructions="You are a coding agent running in the Codex CLI.",
            input=[
                {
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "<permissions instructions>read-only</permissions instructions>"}],
                },
                {"role": "user", "content": [{"type": "input_text", "text": "What is the capital of France?"}]},
                {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "A trivial question."}]},
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Paris is the capital of France.", "annotations": []}],
                },
                {"role": "user", "content": [{"type": "input_text", "text": "And of Spain?"}]},
            ],
            store=False,
            api_key="fw-test-key",
        )
    _, _, body = _sent_request(client)
    assert body["instructions"] == (
        "You are a coding agent running in the Codex CLI.\n\n<permissions instructions>read-only</permissions instructions>"
    )
    assert tuple(body["input"]) == (
        {"role": "user", "content": [{"type": "input_text", "text": "What is the capital of France?"}]},
        {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "A trivial question."}]},
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Paris is the capital of France.", "annotations": []}],
        },
        {"role": "user", "content": [{"type": "input_text", "text": "And of Spain?"}]},
    )


def test_responses_call_folds_instructions_and_developer_item_with_previous_response_id() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/qwen3p8-2p4t-a95b"))
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(
            model="fireworks_ai/accounts/fireworks/models/qwen3p8-2p4t-a95b",
            instructions="You are a terse assistant.",
            input=[
                {"role": "developer", "content": "Answer with exactly one word."},
                {"role": "user", "content": "And of Spain?"},
            ],
            previous_response_id="resp_0e946f2d46bf4b49bf8b29ff78083583",
            store=True,
            api_key="fw-test-key",
        )
    _, _, body = _sent_request(client)
    assert body["instructions"] == "You are a terse assistant.\n\nAnswer with exactly one word."
    assert body["previous_response_id"] == "resp_0e946f2d46bf4b49bf8b29ff78083583"
    assert tuple(body["input"]) == ({"role": "user", "content": "And of Spain?"},)


def test_responses_call_keeps_a_closing_developer_item_after_an_assistant_turn_in_place() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/qwen3p8-2p4t-a95b"))
    assistant_turn: Final = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Paris.", "annotations": []}],
    }
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(
            model="fireworks_ai/accounts/fireworks/models/qwen3p8-2p4t-a95b",
            instructions="Be terse.",
            input=[
                {"role": "developer", "content": "Answer with exactly one word."},
                {"role": "user", "content": "What is the capital of France?"},
                assistant_turn,
                {"role": "developer", "content": "Now restate it in French."},
            ],
            api_key="fw-test-key",
        )
    _, _, body = _sent_request(client)
    assert body["instructions"] == "Be terse.\n\nAnswer with exactly one word."
    assert tuple(body["input"]) == (
        {"role": "user", "content": "What is the capital of France?"},
        assistant_turn,
        {"role": "system", "content": "Now restate it in French.", "type": "message"},
    )


def test_responses_call_keeps_a_mid_conversation_system_item_in_place() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/kimi-k3"))
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(
            model="fireworks_ai/accounts/fireworks/models/kimi-k3",
            input=[
                {"role": "user", "content": "Hi there"},
                {"role": "system", "content": "Switch to French."},
                {"role": "user", "content": "What is the capital of France?"},
            ],
            api_key="fw-test-key",
        )
    _, _, body = _sent_request(client)
    assert "instructions" not in body
    assert tuple(body["input"]) == (
        {"role": "user", "content": "Hi there"},
        {"role": "system", "content": "Switch to French."},
        {"role": "user", "content": "What is the capital of France?"},
    )


_LATER_SYSTEM_FIREWORKS_INPUT: Final = (
    {"role": "user", "content": "Hi there"},
    {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{}"},
    {"role": "system", "content": "Reply in French."},
    {"type": "function_call_output", "call_id": "call_1", "output": "21C"},
    {"type": "message", "role": "assistant", "content": "Il fait 21C."},
    {"role": "system", "content": [{"type": "input_text", "text": "Stay brief."}]},
)


def _fireworks_reminder_as_user_item(text: str) -> Mapping[str, object]:
    return {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": CONVERTED_SYSTEM_NOTE}, {"type": "input_text", "text": text}],
    }


@respx.mock
@pytest.mark.parametrize(
    ("model_info", "expected_input"),
    [
        pytest.param(None, _LATER_SYSTEM_FIREWORKS_INPUT, id="undeclared"),
        pytest.param(
            {"id": "deployment-1", "supports_mid_conversation_system": False},
            (
                _LATER_SYSTEM_FIREWORKS_INPUT[0],
                _LATER_SYSTEM_FIREWORKS_INPUT[1],
                _LATER_SYSTEM_FIREWORKS_INPUT[3],
                _fireworks_reminder_as_user_item("Reply in French."),
                _LATER_SYSTEM_FIREWORKS_INPUT[4],
                _fireworks_reminder_as_user_item("Stay brief."),
            ),
            id="declared-system-first",
        ),
    ],
)
def test_responses_call_sends_later_system_items_as_user_turns_only_for_a_declared_system_first_deployment(
    model_info: Mapping[str, object] | None, expected_input: tuple[Mapping[str, object], ...]
) -> None:
    route: Final = _fireworks_responses_route("accounts/fireworks/models/qwen3p8-2p4t-a95b")
    litellm.responses(
        model="fireworks_ai/accounts/fireworks/models/qwen3p8-2p4t-a95b",
        instructions="You are terse.",
        input=list(_LATER_SYSTEM_FIREWORKS_INPUT),
        model_info=model_info,
        api_key="fw-test-key",
    )
    body: Final = _routed_body(route)
    assert body["instructions"] == "You are terse."
    assert tuple(body["input"]) == expected_input


_FIREWORKS_SYSTEM_FIRST_DEPLOYMENT: Final = {"id": "deployment-1", "supports_mid_conversation_system": False}
_GEOGRAPHY_TUTOR_ITEM: Final = {"role": "system", "content": "You are a geography tutor."}
_KEEP_SHORT_ITEM: Final = {"role": "developer", "content": "Keep answers short."}
_HI_ITEM: Final = {"role": "user", "content": "Hi there"}
_CAPITAL_ITEM: Final = {"role": "user", "content": "What is the capital of France?"}


@respx.mock
@pytest.mark.parametrize(
    ("instructions", "previous_response_id", "input_items", "expected_instructions", "expected_input"),
    [
        pytest.param(
            None,
            None,
            (_GEOGRAPHY_TUTOR_ITEM, _HI_ITEM),
            None,
            (_GEOGRAPHY_TUTOR_ITEM, _HI_ITEM),
            id="first-turn-lone-system-item-stays-in-input",
        ),
        pytest.param(
            None,
            "",
            (_GEOGRAPHY_TUTOR_ITEM, _KEEP_SHORT_ITEM, _HI_ITEM),
            None,
            (
                {"type": "message", "role": "system", "content": "You are a geography tutor.\n\nKeep answers short."},
                _HI_ITEM,
            ),
            id="first-turn-with-an-empty-previous-response-id-keeps-the-system-item",
        ),
        pytest.param(
            None,
            None,
            (_GEOGRAPHY_TUTOR_ITEM, _KEEP_SHORT_ITEM, _HI_ITEM),
            None,
            (
                {"type": "message", "role": "system", "content": "You are a geography tutor.\n\nKeep answers short."},
                _HI_ITEM,
            ),
            id="first-turn-leading-block-becomes-one-system-item",
        ),
        pytest.param(
            None,
            None,
            (_KEEP_SHORT_ITEM, _HI_ITEM),
            None,
            ({"type": "message", "role": "system", "content": "Keep answers short."}, _HI_ITEM),
            id="first-turn-lone-developer-item-becomes-a-system-item",
        ),
        pytest.param(
            "Answer in one word.",
            None,
            (_GEOGRAPHY_TUTOR_ITEM, _KEEP_SHORT_ITEM, _HI_ITEM),
            "Answer in one word.\n\nYou are a geography tutor.\n\nKeep answers short.",
            (_HI_ITEM,),
            id="first-turn-leading-block-folds-into-caller-instructions",
        ),
        pytest.param(
            None,
            "resp_turn_1",
            ({"role": "system", "content": "Reply in French."}, _CAPITAL_ITEM),
            None,
            (_fireworks_reminder_as_user_item("Reply in French."), _CAPITAL_ITEM),
            id="continued-turn-system-item-becomes-a-user-turn",
        ),
        pytest.param(
            "Answer in one word.",
            "resp_turn_1",
            ({"role": "developer", "content": "Reply in French."}, _CAPITAL_ITEM),
            "Answer in one word.",
            (_fireworks_reminder_as_user_item("Reply in French."), _CAPITAL_ITEM),
            id="continued-turn-developer-item-becomes-a-user-turn-beside-caller-instructions",
        ),
        pytest.param(
            None,
            "resp_turn_1",
            (_CAPITAL_ITEM,),
            None,
            (_CAPITAL_ITEM,),
            id="continued-turn-without-instruction-items-is-unchanged",
        ),
    ],
)
def test_responses_call_keeps_system_items_where_a_system_first_deployment_stores_them(
    instructions: str | None,
    previous_response_id: str | None,
    input_items: tuple[Mapping[str, object], ...],
    expected_instructions: str | None,
    expected_input: tuple[Mapping[str, object], ...],
) -> None:
    route: Final = _fireworks_responses_route("accounts/fireworks/models/qwen3p8-2p4t-a95b")
    litellm.responses(
        model="fireworks_ai/accounts/fireworks/models/qwen3p8-2p4t-a95b",
        instructions=instructions,
        previous_response_id=previous_response_id,
        input=list(input_items),
        model_info=_FIREWORKS_SYSTEM_FIRST_DEPLOYMENT,
        api_key="fw-test-key",
    )
    body: Final = _routed_body(route)
    assert (body.get("instructions"), tuple(body["input"])) == (expected_instructions, expected_input)


@respx.mock
def test_responses_call_keeps_a_first_turns_system_item_in_input_when_the_cost_map_declares_system_first(
    declare_mid_conversation_system: Callable[[str, bool], None],
) -> None:
    declare_mid_conversation_system("fireworks_ai/accounts/fireworks/models/qwen4-max", False)
    route: Final = _fireworks_responses_route("accounts/fireworks/models/qwen4-max")
    litellm.responses(
        model="fireworks_ai/accounts/fireworks/models/qwen4-max",
        input=[dict(_GEOGRAPHY_TUTOR_ITEM), dict(_HI_ITEM)],
        api_key="fw-test-key",
    )
    body: Final = _routed_body(route)
    assert ("instructions" in body, tuple(body["input"])) == (False, (_GEOGRAPHY_TUTOR_ITEM, _HI_ITEM))


def test_responses_call_keeps_a_developer_item_with_non_text_parts_in_place_as_a_system_item() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/qwen3p8-2p4t-a95b"))
    developer_item: Final = {
        "role": "developer",
        "content": [
            {"type": "input_text", "text": "Match the style of this reference image."},
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=", "detail": "auto"},
        ],
    }
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(
            model="fireworks_ai/accounts/fireworks/models/qwen3p8-2p4t-a95b",
            instructions="Answer with one word.",
            input=[developer_item, {"role": "user", "content": "What is the capital of France?"}],
            store=False,
            api_key="fw-test-key",
        )
    _, _, body = _sent_request(client)
    assert body["instructions"] == "Answer with one word."
    assert tuple(body["input"]) == (
        {"role": "system", "content": developer_item["content"], "type": "message"},
        {"role": "user", "content": "What is the capital of France?"},
    )


def test_responses_call_forwards_string_input_and_instructions_unchanged() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/kimi-k3"))
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(
            model="fireworks_ai/accounts/fireworks/models/kimi-k3",
            instructions="Answer with exactly one word.",
            input="What is the capital of France?",
            api_key="fw-test-key",
        )
    _, _, body = _sent_request(client)
    assert body["instructions"] == "Answer with exactly one word."
    assert body["input"] == "What is the capital of France?"


def test_transform_request_forwards_non_string_instructions_and_input_untouched() -> None:
    developer_item: Final = {"role": "developer", "content": "Answer with exactly one word."}
    user_item: Final = {"role": "user", "content": "What is the capital of France?"}
    request: Final = FireworksAIResponsesAPIConfig().transform_responses_api_request(
        model="accounts/fireworks/models/qwen3p8-2p4t-a95b",
        input=cast(ResponseInputParam, [developer_item, user_item]),
        response_api_optional_request_params={"instructions": ["not", "a", "string"]},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    assert request["instructions"] == ["not", "a", "string"]
    assert tuple(request["input"]) == (
        {"role": "system", "content": "Answer with exactly one word.", "type": "message"},
        user_item,
    )


CODEX_CLOCK_NAMESPACE_TOOL: Final = {
    "type": "namespace",
    "name": "clock",
    "description": "Clock tools.",
    "tools": [
        {
            "type": "function",
            "name": "sleep",
            "description": "Sleep for some seconds.",
            "parameters": {"type": "object", "properties": {"seconds": {"type": "number"}}, "required": ["seconds"]},
        }
    ],
}
CODEX_ADDITIONAL_TOOLS_ITEM: Final = {
    "type": "additional_tools",
    "role": "developer",
    "tools": [CODEX_CLOCK_NAMESPACE_TOOL],
}


@pytest.mark.parametrize("instructions", [None, "Answer with exactly one word."], ids=["no-instructions", "instructions"])
def test_transform_request_moves_codex_additional_tools_item_into_tools(instructions: str | None) -> None:
    user_item: Final = {"role": "user", "content": "Sleep for two seconds."}
    request: Final = FireworksAIResponsesAPIConfig().transform_responses_api_request(
        model="accounts/fireworks/models/glm-5p3",
        input=cast(ResponseInputParam, [CODEX_ADDITIONAL_TOOLS_ITEM, user_item]),
        response_api_optional_request_params={} if instructions is None else {"instructions": instructions},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    assert tuple(request["tools"]) == (CODEX_CLOCK_NAMESPACE_TOOL,)
    assert tuple(request["input"]) == (user_item,)
    assert request.get("instructions") == instructions


@pytest.mark.parametrize(
    ("drop_params", "expected_clock_copies"),
    [
        pytest.param(True, 1, id="merged once under drop_params"),
        pytest.param(None, 2, id="forwarded as sent without drop_params"),
    ],
)
@pytest.mark.parametrize("tools_as_tuple", [False, True], ids=["tools-list", "tools-tuple"])
def test_transform_request_merges_codex_additional_tools_into_existing_tools_only_under_drop_params(
    drop_params: bool | None, expected_clock_copies: int, tools_as_tuple: bool
) -> None:
    weather_tool: Final = {
        "type": "function",
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    }
    user_item: Final = {"role": "user", "content": "Sleep for two seconds, then check the weather in Paris."}
    request: Final = FireworksAIResponsesAPIConfig().transform_responses_api_request(
        model="accounts/fireworks/models/glm-5p3",
        input=cast(ResponseInputParam, [CODEX_ADDITIONAL_TOOLS_ITEM, user_item, CODEX_ADDITIONAL_TOOLS_ITEM]),
        response_api_optional_request_params={"tools": (weather_tool,) if tools_as_tuple else [weather_tool]},
        litellm_params=GenericLiteLLMParams(drop_params=drop_params),
        headers={},
    )
    assert tuple(request["tools"]) == (weather_tool, *(CODEX_CLOCK_NAMESPACE_TOOL,) * expected_clock_copies)
    assert tuple(request["input"]) == (user_item,)


@pytest.mark.parametrize("drop_params", [True, None], ids=["drop_params", "no-drop_params"])
def test_transform_request_leaves_codex_additional_tools_in_input_when_tools_is_malformed(
    drop_params: bool | None,
) -> None:
    user_item: Final = {"role": "user", "content": "Sleep for two seconds."}
    request: Final = FireworksAIResponsesAPIConfig().transform_responses_api_request(
        model="accounts/fireworks/models/glm-5p3",
        input=cast(ResponseInputParam, [CODEX_ADDITIONAL_TOOLS_ITEM, user_item]),
        response_api_optional_request_params={"tools": {"type": "function", "name": "get_weather"}},
        litellm_params=GenericLiteLLMParams(drop_params=drop_params),
        headers={},
    )
    assert tuple(request["input"]) == (CODEX_ADDITIONAL_TOOLS_ITEM, user_item)


def test_responses_call_maps_pydantic_developer_items_and_replays_pydantic_output_items() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/qwen3p8-2p4t-a95b"))
    pydantic_input: Final = cast(
        ResponseInputParam,
        [
            EasyInputMessage(role="developer", content="Answer with exactly one word.", type="message"),
            ResponseReasoningItem(id="rs_1", summary=(), type="reasoning"),
            ResponseFunctionToolCall(
                id="fc_1",
                call_id="call_abc123",
                name="get_weather",
                arguments='{"city": "Paris"}',
                status="completed",
                type="function_call",
            ),
            FunctionCallOutput(type="function_call_output", call_id="call_abc123", output="21C"),
        ],
    )
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(
            model="fireworks_ai/accounts/fireworks/models/qwen3p8-2p4t-a95b",
            input=pydantic_input,
            api_key="fw-test-key",
        )
    _, _, body = _sent_request(client)
    assert body["instructions"] == "Answer with exactly one word."
    assert tuple(body["input"]) == (
        {"id": "rs_1", "summary": [], "type": "reasoning"},
        {
            "id": "fc_1",
            "call_id": "call_abc123",
            "name": "get_weather",
            "arguments": '{"city": "Paris"}',
            "status": "completed",
            "type": "function_call",
        },
        {"type": "function_call_output", "call_id": "call_abc123", "output": "21C"},
    )




def test_responses_call_sends_session_affinity_for_caller_session_id() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/kimi-k3"))
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(model="fireworks_ai/kimi-k3", input="hi", api_key="fw-test-key", litellm_session_id="sess-42")
    _, headers, _ = _sent_request(client)
    assert headers["x-session-affinity"] == "sess-42"


def test_responses_call_maps_provider_errors_to_fireworks_ai() -> None:
    client: Final = MagicMock()
    request: Final = httpx.Request("POST", FIREWORKS_RESPONSES_URL)
    client.post.side_effect = httpx.HTTPStatusError(
        "unauthorized",
        request=request,
        response=httpx.Response(401, text='{"error": {"message": "invalid api key"}}', request=request),
    )
    with patch(HTTPX_CLIENT_FACTORY, return_value=client), pytest.raises(litellm.AuthenticationError) as raised:
        litellm.responses(model="fireworks_ai/kimi-k3", input="hi", api_key="fw-bad-key")
    assert raised.value.llm_provider == "fireworks_ai"
    assert raised.value.status_code == 401
    assert "invalid api key" in str(raised.value)


def test_responses_call_skips_session_affinity_for_proxy_generated_session_id() -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/kimi-k3"))
    generated: Final[_GeneratedSessionMetadata] = {"litellm_session_id_generated": True}
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(
            model="fireworks_ai/kimi-k3",
            input="hi",
            api_key="fw-test-key",
            litellm_session_id="generated-1",
            litellm_metadata=generated,
        )
    _, headers, _ = _sent_request(client)
    assert "x-session-affinity" not in headers


@pytest.mark.parametrize(
    "api_base, expected",
    (
        (None, FIREWORKS_RESPONSES_URL),
        ("https://api.fireworks.ai/inference/v1", FIREWORKS_RESPONSES_URL),
        ("https://api.fireworks.ai/inference/v1/", FIREWORKS_RESPONSES_URL),
        ("https://gateway.example.com/fireworks", "https://gateway.example.com/fireworks/responses"),
    ),
)
def test_get_complete_url(api_base: str | None, expected: str) -> None:
    assert FireworksAIResponsesAPIConfig().get_complete_url(api_base=api_base, litellm_params=NO_PARAMS) == expected


def test_responses_call_reads_fireworks_api_base_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FIREWORKS_API_BASE", "https://self-hosted.example.com/v1")
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/kimi-k3"))
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(model="fireworks_ai/kimi-k3", input="hi", api_key="fw-test-key")
    url, _, _ = _sent_request(client)
    assert url == "https://self-hosted.example.com/v1/responses"


@pytest.mark.parametrize(
    "env_name", ("FIREWORKS_API_KEY", "FIREWORKS_AI_API_KEY", "FIREWORKSAI_API_KEY", "FIREWORKS_AI_TOKEN")
)
def test_validate_environment_reads_every_fireworks_key_name(monkeypatch: pytest.MonkeyPatch, env_name: str) -> None:
    monkeypatch.setenv(env_name, "env-key")
    headers: Final = FireworksAIResponsesAPIConfig().validate_environment(
        headers=NO_HEADERS, model="accounts/fireworks/models/kimi-k3", litellm_params=GenericLiteLLMParams()
    )
    assert headers["Authorization"] == "Bearer env-key"
    assert headers["Content-Type"] == "application/json"


def test_validate_environment_prefers_explicit_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FIREWORKS_API_KEY", "env-key")
    headers: Final = FireworksAIResponsesAPIConfig().validate_environment(
        headers=NO_HEADERS,
        model="accounts/fireworks/models/kimi-k3",
        litellm_params=GenericLiteLLMParams(api_key="explicit"),
    )
    assert headers["Authorization"] == "Bearer explicit"


def test_validate_environment_without_any_key_raises() -> None:
    with pytest.raises(ValueError, match="FIREWORKS_API_KEY"):
        FireworksAIResponsesAPIConfig().validate_environment(
            headers=NO_HEADERS, model="accounts/fireworks/models/kimi-k3", litellm_params=None
        )


def test_delete_responses_maps_fireworks_message_only_body_to_deleted_result() -> None:
    response_id: Final = (
        "resp_xFaIJR9Nc_OXmqKRqL78UuAGj2Te5GY5BT_knpZiMrYoNOVmu5oc2mQW1HI7hCtEYB4mcx2lEYS0DYP1U5yEQskHunuB4=="
    )
    request: Final = httpx.Request("DELETE", f"{FIREWORKS_RESPONSES_URL}/{quote(response_id, safe='')}")
    client: Final = MagicMock()
    client.delete.return_value = httpx.Response(200, json={"message": "Response deleted successfully"}, request=request)
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        result: Final = litellm.delete_responses(
            response_id=response_id, custom_llm_provider="fireworks_ai", api_key="fw-test-key"
        )
    assert client.delete.call_args.kwargs["url"] == str(request.url)
    assert (result.id, result.object, result.deleted) == (response_id, "response", True)


def _fireworks_stream_response(status: str, output: tuple[Mapping[str, object], ...]) -> Mapping[str, object]:
    return {
        "id": "resp_htnkJ8piNKeOHkn9LfAusC38O2OgcDQs4S8trSOJ6anLeqjUDGqu2PkWmg5N",
        "object": "response",
        "created_at": 1788567245,
        "model": "accounts/fireworks/models/kimi-k3",
        "status": status,
        "output": output,
        "usage": None
        if status == "in_progress"
        else {
            "input_tokens": 95,
            "output_tokens": 89,
            "total_tokens": 184,
            "input_tokens_details": {"cached_tokens": 94},
        },
    }


FIREWORKS_SSE_EVENTS: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "response.created", "sequence_number": 0, "response": _fireworks_stream_response("in_progress", ())},
    {
        "type": "response.output_item.added",
        "sequence_number": 1,
        "output_index": 0,
        "item": {"id": "rs_1", "type": "reasoning", "summary": []},
    },
    {
        "type": "response.reasoning_summary_text.delta",
        "sequence_number": 2,
        "item_id": "rs_1",
        "output_index": 0,
        "summary_index": 0,
        "delta": "pong",
    },
    {
        "type": "response.output_item.added",
        "sequence_number": 3,
        "output_index": 1,
        "item": {"id": "msg_1", "type": "message", "role": "assistant", "status": "in_progress", "content": []},
    },
    {
        "type": "response.output_text.delta",
        "sequence_number": 4,
        "item_id": "msg_1",
        "output_index": 1,
        "content_index": 0,
        "delta": "po",
    },
    {
        "type": "response.output_text.delta",
        "sequence_number": 5,
        "item_id": "msg_1",
        "output_index": 1,
        "content_index": 0,
        "delta": "ng",
    },
    {
        "type": "response.completed",
        "sequence_number": 6,
        "response": _fireworks_stream_response(
            "completed",
            (
                {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "pong"}]},
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "pong", "annotations": []}],
                },
            ),
        ),
    },
)


def _sse_body(events: tuple[Mapping[str, object], ...]) -> bytes:
    return b"".join(f"data: {json.dumps(dict(event))}\n\n".encode() for event in events) + b"data: [DONE]\n\n"


def test_streaming_responses_call_hits_native_endpoint_and_yields_every_fireworks_event() -> None:
    request: Final = httpx.Request("POST", FIREWORKS_RESPONSES_URL)
    client: Final = MagicMock()
    client.post.return_value = httpx.Response(
        200, content=_sse_body(FIREWORKS_SSE_EVENTS), headers={"content-type": "text/event-stream"}, request=request
    )
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        received: Final = tuple(
            litellm.responses(
                model="fireworks_ai/kimi-k3",
                input="Reply with the single word pong.",
                stream=True,
                api_key="fw-test-key",
            )
        )
    url, _, body = _sent_request(client)
    assert (url, body["model"], body["stream"], client.post.call_args.kwargs["stream"]) == (
        FIREWORKS_RESPONSES_URL,
        "accounts/fireworks/models/kimi-k3",
        True,
        True,
    )
    assert tuple(event.type for event in received) == tuple(event["type"] for event in FIREWORKS_SSE_EVENTS)
    assert "".join(event.delta for event in received if event.type == "response.output_text.delta") == "pong"
    assert received[-1].response.usage.output_tokens == 89


@pytest.mark.parametrize(
    "call_kwargs, expected_user",
    [
        pytest.param(
            {"fireworks_forward_user_id": True, "litellm_metadata": {"user_api_key_user_id": "dev-alice"}},
            "dev-alice",
            id="opted-in-sends-litellm-user-id",
        ),
        pytest.param(
            {
                "fireworks_forward_user_id": True,
                "litellm_metadata": {"user_api_key_user_id": "dev-alice"},
                "user": "caller",
            },
            "dev-alice",
            id="litellm-user-id-replaces-caller-user",
        ),
        pytest.param(
            {"fireworks_forward_user_id": True, "metadata": {"user_api_key_user_id": "dev-alice"}},
            None,
            id="ignores-caller-responses-metadata",
        ),
        pytest.param(
            {"fireworks_forward_user_id": True, "user": "caller"},
            "caller",
            id="no-litellm-user-id-keeps-caller-user",
        ),
        pytest.param(
            {"litellm_metadata": {"user_api_key_user_id": "dev-alice"}},
            None,
            id="not-opted-in-sends-no-user",
        ),
        pytest.param(
            {
                "fireworks_forward_user_id": True,
                "litellm_metadata": {"user_api_key_user_id": "dev-alice"},
                "extra_body": {"user": "dev-bob"},
            },
            "dev-alice",
            id="litellm-user-id-replaces-extra-body-user",
        ),
        pytest.param(
            {"litellm_metadata": {"user_api_key_user_id": "dev-alice"}, "extra_body": {"user": "dev-bob"}},
            "dev-bob",
            id="not-opted-in-keeps-extra-body-user",
        ),
    ],
)
def test_responses_call_forwards_litellm_user_id_as_user(
    call_kwargs: Mapping[str, object], expected_user: str | None
) -> None:
    client: Final = _mock_http_client(_fireworks_response("accounts/fireworks/models/kimi-k3"))
    with patch(HTTPX_CLIENT_FACTORY, return_value=client):
        litellm.responses(model="fireworks_ai/kimi-k3", input="hi", api_key="fw-test-key", **call_kwargs)
    _, _, body = _sent_request(client)
    assert body.get("user") == expected_user
    assert "fireworks_forward_user_id" not in body


@respx.mock
@pytest.mark.parametrize(
    ("model_info", "expected_instructions", "expected_input"),
    [
        (None, "Answer in one word.", ({"role": "user", "content": "What is the capital of France?"},)),
        (
            {"id": "deployment-1", "supports_mid_conversation_system": True},
            None,
            (
                {"role": "user", "content": "What is the capital of France?"},
                {"role": "system", "content": "Answer in one word.", "type": "message"},
            ),
        ),
    ],
)
def test_responses_call_forwards_developer_items_in_place_only_when_the_deployment_itself_declares_true(
    declare_mid_conversation_system: Callable[[str, bool], None],
    model_info: Mapping[str, object] | None,
    expected_instructions: str | None,
    expected_input: tuple[Mapping[str, object], ...],
) -> None:
    declare_mid_conversation_system("fireworks_ai/accounts/fireworks/models/shared-backend", True)
    route: Final = _fireworks_responses_route("accounts/fireworks/models/shared-backend")
    litellm.responses(
        model="fireworks_ai/accounts/fireworks/models/shared-backend",
        input=[
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "developer", "content": "Answer in one word."},
        ],
        model_info=model_info,
        api_key="fw-test-key",
    )
    body: Final = _routed_body(route)
    assert body.get("instructions") == expected_instructions
    assert tuple(body["input"]) == expected_input
