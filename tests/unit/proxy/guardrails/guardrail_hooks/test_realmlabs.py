"""
The realmlabs guardrail asks the service behind ``api_base`` and applies what it answers. Every test loads the
customer's config the way the proxy does and scripts the service at the HTTP boundary.
"""

import json
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from functools import reduce
from http import HTTPStatus
from itertools import chain
from typing import Final

import httpx
import pytest
import yaml
from pydantic import TypeAdapter

from litellm.caching.dual_cache import DualCache
from litellm.exceptions import GuardrailRaisedException
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_endpoints import get_provider_specific_params
from litellm.proxy.guardrails.guardrail_hooks.realmlabs.realmlabs import RealmLabsGuardrail
from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
from litellm.proxy.utils import ProxyLogging
from litellm.types.utils import (
    CallTypesLiteral,
    Choices,
    Delta,
    Message,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
)

CUSTOMER_CONFIG: Final = r"""
guardrail_name: realmguard
litellm_params:
  guardrail: realmlabs
  mode: [pre_call, post_call]
  api_base: https://realmguard.realmlabs.ai/api/integrations/v1/litellm
  extra_headers: [x-realm-appid]
  additional_provider_specific_params:
    realm_app_id: 0df4bef9-9ef2-4fb3-b2c9-24cea8d3b9e4
    patterns:
      - {name: employee_id, regex: "EMP-\\d{6}", action: redact}
"""
APP_ID: Final = "0df4bef9-9ef2-4fb3-b2c9-24cea8d3b9e4"
CALL_ID: Final = "790b754f-1f43-42a4-8ad0-00bcf2a22d1b"
REQUEST_ID: Final = "a3c1f7e2-5b0d-4c8e-9f21-6d7e8b9a0c14"

SERVICE_REWRITES: Final[Mapping[str, str]] = {"alex@example.com": "[email]"}
SERVICE_BLOCKS: Final[Mapping[str, str]] = {
    "seventeen": "Blocked by policy: forbidden number",
}


APP_POLICIES: Final = [
    {"name": "Redact email addresses", "type": "redact", "duration_ms": 0.12},
    {"name": "Block forbidden numbers", "type": "block", "duration_ms": 0.06},
]
UNKNOWN_APP_ID: Final = "0df4bef9-9ef2-4fb3-b2c9-24cea8d3b9e5"


def _app_named(check: Mapping[str, object]) -> object:
    params: Final = TypeAdapter(dict[str, object]).validate_python(
        check.get("additional_provider_specific_params") or {}
    )
    headers: Final = TypeAdapter(dict[str, str]).validate_python(check.get("request_headers") or {})
    return params.get("realm_app_id") or headers.get("x-realm-appid")


def _rewritten(text: str) -> str:
    return reduce(lambda rewritten, rule: rewritten.replace(*rule), SERVICE_REWRITES.items(), text)


def _with_rewritten_arguments(call: Mapping[str, Mapping[str, str]]) -> Mapping[str, object]:
    return {**call, "function": {**call["function"], "arguments": _rewritten(call["function"]["arguments"])}}


class _RealmLabsService:
    """Stands in for the service behind ``api_base``: records every check and answers it by one fixed policy."""

    def __init__(self) -> None:
        self.checks: tuple[Mapping[str, object], ...] = ()

    def respond(self, request: httpx.Request) -> httpx.Response:
        check: Final = json.loads(request.content)
        self.checks = (*self.checks, check)
        texts: Final[list[str]] = check["texts"] or []
        tool_calls: Final[list[dict[str, dict[str, str]]]] = check.get("tool_calls") or []
        if _app_named(check) != APP_ID or (check["input_type"] == "request" and not any(texts)):
            return httpx.Response(
                HTTPStatus.OK, json={"action": "NONE", "enforcement_time_per_policy": [], "texts": texts}
            )
        checked: Final = " ".join([*texts, *(call["function"]["arguments"] for call in tool_calls)])
        blocked_reason: Final = next((reason for word, reason in SERVICE_BLOCKS.items() if word in checked), None)
        if blocked_reason is not None:
            return httpx.Response(
                HTTPStatus.OK,
                json={
                    "action": "BLOCKED",
                    "blocked_reason": blocked_reason,
                    "enforcement_time_per_policy": APP_POLICIES,
                },
            )
        answer: Final = {
            "action": "NONE" if _rewritten(checked) == checked else "GUARDRAIL_INTERVENED",
            "texts": [_rewritten(text) for text in texts],
            "enforcement_time_per_policy": APP_POLICIES,
            **({"tool_calls": [_with_rewritten_arguments(call) for call in tool_calls]} if tool_calls else {}),
        }
        return httpx.Response(HTTPStatus.OK, json=answer)


def _never_answers(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("The read operation timed out", request=request)


def _customer_guardrail(
    respond: Callable[[httpx.Request], httpx.Response], config: str = CUSTOMER_CONFIG
) -> RealmLabsGuardrail:
    """The guardrail as the proxy builds it from the customer's config, asking ``respond`` instead of the network."""
    handler: Final = InMemoryGuardrailHandler()
    loaded: Final = handler.initialize_guardrail(guardrail=yaml.safe_load(config))
    assert loaded is not None
    guardrail: Final = handler.guardrail_id_to_custom_guardrail[loaded["guardrail_id"]]
    assert isinstance(guardrail, RealmLabsGuardrail)
    guardrail.async_handler = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
    return guardrail


@pytest.fixture
def service() -> _RealmLabsService:
    answering: Final = _RealmLabsService()
    _customer_guardrail(answering.respond)
    return answering


def _chat_prompt(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}]


def _chat_reply(message: Message, finish_reason: str) -> ModelResponse:
    return ModelResponse(
        id="chatcmpl-AZ8zyGmBZlq5ngjG1PcRvLCxMo5qT",
        created=1724900000,
        model="gpt-4o-mini",
        choices=[Choices(index=0, finish_reason=finish_reason, message=message)],
    )


def _chat_text_reply(text: str) -> ModelResponse:
    return _chat_reply(Message(role="assistant", content=text), finish_reason="stop")


@dataclass(frozen=True, slots=True)
class _Endpoint:
    route: str
    call_type: CallTypesLiteral
    model: str
    prompt_field: str
    prompt: Callable[[str], object]

    def request(self, prompt: str) -> dict[str, object]:
        """What the proxy hands its hooks for a client request that turns the guardrail on."""
        return {
            "model": self.model,
            self.prompt_field: self.prompt(prompt),
            "guardrails": ["realmguard"],
            "metadata": {},
            "proxy_server_request": {"headers": {"x-realm-appid": APP_ID, "x-request-id": REQUEST_ID}},
            "litellm_logging_obj": Logging(
                model=self.model,
                messages=[],
                stream=False,
                call_type=self.call_type,
                start_time=datetime(2026, 12, 4),
                litellm_call_id=CALL_ID,
                function_id="",
            ),
        }

    def caller(self) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(request_route=self.route)

    async def pre_call(self, request: dict[str, object]) -> dict[str, object]:
        return await ProxyLogging(user_api_key_cache=DualCache()).pre_call_hook(
            user_api_key_dict=self.caller(), data=request, call_type=self.call_type
        )

    async def post_call(self, request: dict[str, object], reply: ModelResponse) -> object:
        return await ProxyLogging(user_api_key_cache=DualCache()).post_call_success_hook(
            data=request, response=reply, user_api_key_dict=self.caller()
        )


CHAT: Final = _Endpoint(
    route="/v1/chat/completions",
    call_type="acompletion",
    model="gpt-4o-mini",
    prompt_field="messages",
    prompt=_chat_prompt,
)


async def test_customer_config_loads_a_guardrail_that_asks_the_configured_service() -> None:
    asked: Final[list[str]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return _RealmLabsService().respond(request)

    _customer_guardrail(respond)

    await CHAT.pre_call(CHAT.request("Where did the receipt go?"))

    assert asked == ["https://realmguard.realmlabs.ai/api/integrations/v1/litellm/beta/litellm_basic_guardrail_api"]


def test_config_without_api_base_never_falls_back_to_the_generic_guardrail_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERIC_GUARDRAIL_API_BASE", "https://guardrails.internal.example.com")
    config_without_api_base: Final = "\n".join(
        line for line in CUSTOMER_CONFIG.splitlines() if not line.lstrip().startswith("api_base:")
    )

    with pytest.raises(ValueError, match="needs api_base"):
        _customer_guardrail(_RealmLabsService().respond, config_without_api_base)


async def test_guardrail_settings_endpoint_offers_the_realmlabs_form() -> None:
    form: Final = (await get_provider_specific_params())["realmlabs"]

    assert form["ui_friendly_name"] == "Realm Labs"
    assert {name: field["type"] for name, field in form.items() if name != "ui_friendly_name"} == {
        "api_base": "string",
        "api_key": "string",
        "additional_provider_specific_params": "object",
        "unreachable_fallback": "select",
        "fail_on_error": "boolean",
        "optional_params": "nested",
    }
    assert {name: field["type"] for name, field in form["optional_params"]["fields"].items()} == {
        "streaming_transform_mode": "select",
        "streaming_buffer_until_moderated": "boolean",
        "streaming_end_of_stream_only": "boolean",
        "streaming_sampling_rate": "number",
    }


@pytest.mark.usefixtures("service")
async def test_one_check_writes_one_entry_to_the_guardrail_log() -> None:
    metadata: Final[dict[str, object]] = {}
    request: Final = {**CHAT.request("Is invoice 8841 paid?"), "metadata": metadata}

    await CHAT.post_call(request, _chat_text_reply("Invoice 8841 is paid."))

    logged: Final = TypeAdapter(list[Mapping[str, object]]).validate_python(
        metadata["standard_logging_guardrail_information"]
    )
    assert [entry["guardrail_name"] for entry in logged] == ["realmguard"]


async def test_header_the_config_names_in_extra_headers_reaches_the_service(service: _RealmLabsService) -> None:
    await CHAT.pre_call(CHAT.request("Is invoice 8841 paid?"))

    [check] = service.checks
    assert check["request_headers"] == {"x-realm-appid": APP_ID, "x-request-id": "[present]"}


async def test_config_value_wins_over_the_value_a_request_sends_for_the_guardrail(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    service: Final = _RealmLabsService()
    _customer_guardrail(
        service.respond,
        config="""
guardrail_name: realmguard
litellm_params:
  guardrail: realmlabs
  mode: [pre_call, post_call]
  api_base: https://realmguard.realmlabs.ai/api/integrations/v1/litellm
  additional_provider_specific_params:
    realm_app_id: 0df4bef9-9ef2-4fb3-b2c9-24cea8d3b9e4
""",
    )
    requested: Final = {
        "realm_app_id": "1e0a078c-db18-493d-926d-cb04d28883f6",
        "patterns": [{"name": "employee_id", "regex": r"EMP-\d{6}", "action": "redact"}],
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await CHAT.pre_call(
            {**CHAT.request("Is invoice 8841 paid?"), "guardrails": [{"realmguard": {"extra_body": requested}}]}
        )

    [check] = service.checks
    assert check["additional_provider_specific_params"] == {
        "realm_app_id": "0df4bef9-9ef2-4fb3-b2c9-24cea8d3b9e4",
        "patterns": [{"name": "employee_id", "regex": r"EMP-\d{6}", "action": "redact"}],
    }
    assert "Guardrail 'realmguard' ignores realm_app_id from the request" in caplog.text


CONFIG_WITHOUT_APP_SETTINGS: Final = """
guardrail_name: realmguard
litellm_params:
  guardrail: realmlabs
  mode: [pre_call, post_call]
  api_base: https://realmguard.realmlabs.ai/api/integrations/v1/litellm
"""


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(CONFIG_WITHOUT_APP_SETTINGS, id="no_app_settings"),
        pytest.param(
            CONFIG_WITHOUT_APP_SETTINGS + "  additional_provider_specific_params: {app_id: " + APP_ID + "}\n",
            id="old_app_id_key",
        ),
    ],
)
async def test_config_that_names_no_app_refuses_the_request_without_asking_the_service(config: str) -> None:
    service: Final = _RealmLabsService()
    _customer_guardrail(service.respond, config)

    with pytest.raises(GuardrailRaisedException, match=r"^Guardrail 'realmguard' has no realm_app_id for this request"):
        await CHAT.pre_call(CHAT.request("Is invoice 8841 paid?"))

    assert service.checks == ()


async def test_app_the_client_names_in_a_forwarded_header_is_enough_to_ask_the_service() -> None:
    service: Final = _RealmLabsService()
    _customer_guardrail(service.respond, CONFIG_WITHOUT_APP_SETTINGS + "  extra_headers: [x-realm-appid]\n")

    await CHAT.pre_call(CHAT.request("Is invoice 8841 paid?"))

    [check] = service.checks
    assert check["request_headers"] == {"x-realm-appid": APP_ID, "x-request-id": "[present]"}


async def test_app_the_config_names_with_a_number_refuses_the_request_without_asking_the_service() -> None:
    service: Final = _RealmLabsService()
    _customer_guardrail(
        service.respond, CONFIG_WITHOUT_APP_SETTINGS + "  additional_provider_specific_params: {realm_app_id: 8841}\n"
    )

    with pytest.raises(
        GuardrailRaisedException, match=r"^Guardrail 'realmguard' needs realm_app_id to be a string, not int"
    ):
        await CHAT.pre_call(CHAT.request("Is invoice 8841 paid?"))

    assert service.checks == ()


async def test_app_a_request_names_with_a_list_refuses_the_request_without_asking_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    service: Final = _RealmLabsService()
    _customer_guardrail(service.respond, CONFIG_WITHOUT_APP_SETTINGS)
    requested: Final = {"realm_app_id": [APP_ID]}

    with pytest.raises(
        GuardrailRaisedException, match=r"^Guardrail 'realmguard' needs realm_app_id to be a string, not list"
    ):
        await CHAT.pre_call(
            {**CHAT.request("Is invoice 8841 paid?"), "guardrails": [{"realmguard": {"extra_body": requested}}]}
        )

    assert service.checks == ()


@pytest.mark.parametrize(
    ("config", "header_app"),
    [
        pytest.param(CUSTOMER_CONFIG.replace(APP_ID, UNKNOWN_APP_ID), APP_ID, id="mistyped_config_app"),
        pytest.param(
            CONFIG_WITHOUT_APP_SETTINGS + "  extra_headers: [x-realm-appid]\n", UNKNOWN_APP_ID, id="made_up_header_app"
        ),
    ],
)
async def test_app_the_service_runs_no_policy_for_refuses_the_request(config: str, header_app: str) -> None:
    service: Final = _RealmLabsService()
    _customer_guardrail(service.respond, config)
    request: Final = CHAT.request("Is invoice 8841 paid?")

    with pytest.raises(
        GuardrailRaisedException, match=r"^Guardrail 'realmguard' ran no RealmGuard policy for this request"
    ):
        await CHAT.pre_call({**request, "proxy_server_request": {"headers": {"x-realm-appid": header_app}}})

    assert len(service.checks) == 1


async def test_empty_prompt_for_a_known_app_reaches_the_model() -> None:
    service: Final = _RealmLabsService()
    _customer_guardrail(service.respond)
    request: Final = CHAT.request("")

    checked: Final = await CHAT.pre_call(request)

    assert checked["messages"] == request["messages"]
    assert len(service.checks) == 1


async def test_reply_with_only_a_tool_call_for_an_app_the_service_runs_no_policy_for_is_refused() -> None:
    _customer_guardrail(_RealmLabsService().respond, CUSTOMER_CONFIG.replace(APP_ID, UNKNOWN_APP_ID))
    tool_call_reply: Final = _chat_reply(
        Message(
            role="assistant",
            content=None,
            tool_calls=[
                {"id": "call_1", "type": "function", "function": {"name": "pay", "arguments": '{"invoice": "8841"}'}}
            ],
        ),
        finish_reason="tool_calls",
    )

    with pytest.raises(
        GuardrailRaisedException, match=r"^Guardrail 'realmguard' ran no RealmGuard policy for this request"
    ):
        await CHAT.post_call(CHAT.request(""), tool_call_reply)


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(CONFIG_WITHOUT_APP_SETTINGS, id="no_app_settings"),
        pytest.param(CUSTOMER_CONFIG.replace(APP_ID, UNKNOWN_APP_ID), id="mistyped_config_app"),
    ],
)
async def test_fail_on_error_false_lets_a_request_through_when_no_known_app_checks_it(config: str) -> None:
    _customer_guardrail(_RealmLabsService().respond, config + "  fail_on_error: false\n")
    request: Final = CHAT.request("Is invoice 8841 paid?")

    checked: Final = await CHAT.pre_call(request)

    assert checked["messages"] == request["messages"]


async def test_answer_that_lists_no_policy_timings_is_applied_as_usual() -> None:
    service: Final = _RealmLabsService()

    def respond_without_timings(request: httpx.Request) -> httpx.Response:
        answer: Final = TypeAdapter(dict[str, object]).validate_json(service.respond(request).content)
        return httpx.Response(
            HTTPStatus.OK, json={key: value for key, value in answer.items() if key != "enforcement_time_per_policy"}
        )

    _customer_guardrail(respond_without_timings)

    reply: Final = await CHAT.post_call(
        CHAT.request("Where did the receipt go?"), _chat_text_reply("The receipt was sent to alex@example.com.")
    )

    assert isinstance(reply, ModelResponse)
    assert isinstance(choice := reply.choices[0], Choices)
    assert choice.message.content == "The receipt was sent to [email]."


@pytest.mark.parametrize(
    ("config", "extra_body", "asked_for"),
    [
        pytest.param(CONFIG_WITHOUT_APP_SETTINGS, {"realm_app_id": APP_ID}, {"realm_app_id": APP_ID}, id="caller_app"),
        pytest.param(CUSTOMER_CONFIG, None, None, id="null_extra_body"),
    ],
)
async def test_request_level_settings_reach_the_service(
    monkeypatch: pytest.MonkeyPatch,
    config: str,
    extra_body: Mapping[str, object] | None,
    asked_for: Mapping[str, object] | None,
) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    service: Final = _RealmLabsService()
    _customer_guardrail(service.respond, config)

    await CHAT.pre_call(
        {**CHAT.request("Is invoice 8841 paid?"), "guardrails": [{"realmguard": {"extra_body": extra_body}}]}
    )

    [check] = service.checks
    expected: Final = asked_for or {
        "realm_app_id": APP_ID,
        "patterns": [{"name": "employee_id", "regex": r"EMP-\d{6}", "action": "redact"}],
    }
    assert check["additional_provider_specific_params"] == expected


@pytest.mark.parametrize("respond", [_never_answers])
async def test_failed_check_blocks_the_request(respond: Callable[[httpx.Request], httpx.Response]) -> None:
    _customer_guardrail(respond)

    with pytest.raises(Exception, match=r"^Generic Guardrail API failed: "):
        await CHAT.pre_call(CHAT.request("Is invoice 8841 paid?"))


@pytest.mark.usefixtures("service")
async def test_reply_reaches_the_client_with_the_text_the_service_answered() -> None:
    reply: Final = await CHAT.post_call(
        CHAT.request("Where did the receipt go?"), _chat_text_reply("The receipt was sent to alex@example.com.")
    )

    assert isinstance(reply, ModelResponse)
    assert isinstance(choice := reply.choices[0], Choices)
    assert choice.message.content == "The receipt was sent to [email]."


@pytest.mark.usefixtures("service")
async def test_reply_with_a_tool_call_reaches_the_client_with_the_arguments_the_service_redacted() -> None:
    tool_call_reply: Final = _chat_reply(
        Message(
            role="assistant",
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "send", "arguments": '{"to": "alex@example.com"}'},
                }
            ],
        ),
        finish_reason="tool_calls",
    )

    replied: Final = await CHAT.post_call(CHAT.request("Send it on."), tool_call_reply)

    assert isinstance(replied, ModelResponse)
    choice: Final = replied.choices[0]
    assert isinstance(choice, Choices)
    assert [call.function.arguments for call in choice.message.tool_calls or ()] == ['{"to": "[email]"}']


async def test_streamed_request_reaches_the_model_with_the_prompt_the_service_redacted() -> None:
    _customer_guardrail(_RealmLabsService().respond, CUSTOMER_CONFIG + "  streaming_transform_mode: block_only\n")

    sent: Final = await CHAT.pre_call({**CHAT.request("Send the receipt to alex@example.com."), "stream": True})

    assert sent["messages"] == _chat_prompt("Send the receipt to [email].")


@pytest.mark.usefixtures("service")
async def test_prompt_the_service_blocks_never_reaches_the_model() -> None:
    with pytest.raises(GuardrailRaisedException, match=r"^Blocked by policy: forbidden number$"):
        await CHAT.pre_call(CHAT.request("Count on from fifteen, sixteen, seventeen."))


async def _streamed_reply(*texts: str) -> AsyncIterator[ModelResponseStream]:
    for text in texts:
        yield ModelResponseStream(
            choices=[StreamingChoices(index=0, delta=Delta(content=text, role="assistant"), finish_reason=None)]
        )
    yield ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(content="", role="assistant"), finish_reason="stop")]
    )


@pytest.mark.parametrize(
    "streaming_setting",
    [
        pytest.param("", id="by_default"),
        pytest.param("  streaming_transform_mode: incremental_diff\n", id="in_litellm_params"),
        pytest.param("  optional_params:\n    streaming_transform_mode: incremental_diff\n", id="in_optional_params"),
    ],
)
async def test_streamed_reply_reaches_the_client_redacted(streaming_setting: str) -> None:
    _customer_guardrail(_RealmLabsService().respond, CUSTOMER_CONFIG + streaming_setting)

    streamed: Final = [
        chunk
        async for chunk in ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
            response=_streamed_reply("The receipt was sent to ", "alex@example.com."),
            user_api_key_dict=CHAT.caller(),
            request_data=CHAT.request("Where did the receipt go?"),
        )
    ]

    chunks: Final = TypeAdapter(list[ModelResponseStream]).validate_python(streamed)
    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "The receipt was sent to [email]."


async def test_streamed_reply_the_service_blocks_shows_the_client_nothing_when_the_config_buffers() -> None:
    _customer_guardrail(_RealmLabsService().respond, CUSTOMER_CONFIG + "  streaming_buffer_until_moderated: true\n")
    stream: Final = ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
        response=_streamed_reply("Counting on: fifteen, sixteen, ", "seventeen."),
        user_api_key_dict=CHAT.caller(),
        request_data=CHAT.request("Count on from fifteen."),
    )

    with pytest.raises(Exception, match="Blocked by policy: forbidden number"):
        await anext(stream)


def _anthropic_event(event_type: str, data: Mapping[str, object]) -> bytes:
    return f"event: {event_type}\ndata: {json.dumps({'type': event_type, **data})}\n\n".encode()


async def _streamed_anthropic_reply(*texts: str) -> AsyncIterator[bytes]:
    yield _anthropic_event(
        "message_start",
        {
            "message": {
                "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 12, "output_tokens": 0},
            }
        },
    )
    yield _anthropic_event("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}})
    for text in texts:
        yield _anthropic_event("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": text}})
    yield _anthropic_event("content_block_stop", {"index": 0})
    yield _anthropic_event(
        "message_delta", {"delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 9}}
    )
    yield _anthropic_event("message_stop", {})


async def _streamed_anthropic_tool_use(*partial_json: str) -> AsyncIterator[bytes]:
    yield _anthropic_event(
        "message_start",
        {
            "message": {
                "id": "msg_01XFDUDYJgAACzvnptvVoYEM",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5",
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 40, "output_tokens": 0},
            }
        },
    )
    yield _anthropic_event(
        "content_block_start",
        {"index": 0, "content_block": {"type": "tool_use", "id": "toolu_01A", "name": "send", "input": {}}},
    )
    for part in partial_json:
        yield _anthropic_event(
            "content_block_delta", {"index": 0, "delta": {"type": "input_json_delta", "partial_json": part}}
        )
    yield _anthropic_event("content_block_stop", {"index": 0})
    yield _anthropic_event(
        "message_delta", {"delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 12}}
    )
    yield _anthropic_event("message_stop", {})


async def _released_before_refusal(stream: AsyncIterator[object], released: list[str]) -> None:
    async for chunk in stream:
        released.append(chunk.decode() if isinstance(chunk, bytes) else str(chunk))  # noqa: PERF401  # the partial list is the point when the stream is refused


@pytest.mark.parametrize(
    ("config", "route", "reply"),
    [
        pytest.param(
            CUSTOMER_CONFIG,
            "/v1/messages",
            _streamed_anthropic_reply("The receipt was sent to ", "alex@example.com."),
            id="route_without_stream_rewrites",
        ),
        pytest.param(
            CUSTOMER_CONFIG + "  streaming_transform_mode: block_only\n",
            "/v1/chat/completions",
            _streamed_reply("The receipt was sent to ", "alex@example.com."),
            id="block_only",
        ),
    ],
)
async def test_streamed_reply_the_service_redacts_is_blocked_before_the_client_sees_any_of_it_when_the_stream_cannot_carry_the_redaction(
    config: str, route: str, reply: AsyncIterator[object]
) -> None:
    _customer_guardrail(_RealmLabsService().respond, config)
    released: Final[list[str]] = []  # mutable-ok: what the client received before the stream was refused

    with pytest.raises(GuardrailRaisedException, match="cannot carry the redacted text"):
        await _released_before_refusal(
            ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
                response=reply,
                user_api_key_dict=UserAPIKeyAuth(request_route=route),
                request_data={**CHAT.request("Where did the receipt go?"), "stream": True},
            ),
            released,
        )

    assert "The receipt was sent to" not in "".join(released)


async def test_streamed_reply_the_service_redacts_writes_one_guardrail_log_entry_per_check() -> None:
    service: Final = _RealmLabsService()
    _customer_guardrail(service.respond)
    request: Final = {**CHAT.request("Where did the receipt go?"), "stream": True}
    released: Final[list[str]] = []  # mutable-ok: what the client received before the stream was refused

    with pytest.raises(GuardrailRaisedException, match="cannot carry the redacted text"):
        await _released_before_refusal(
            ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
                response=_streamed_anthropic_reply("The receipt was sent to ", "alex@example.com."),
                user_api_key_dict=UserAPIKeyAuth(request_route="/v1/messages"),
                request_data=request,
            ),
            released,
        )

    logged: Final = TypeAdapter(list[Mapping[str, object]]).validate_python(
        TypeAdapter(dict[str, object]).validate_python(request["litellm_metadata"])[
            "standard_logging_guardrail_information"
        ]
    )
    assert len(logged) == len(service.checks)
    assert logged[-1]["guardrail_status"] == "guardrail_intervened"


@pytest.mark.usefixtures("service")
async def test_streamed_reply_the_service_leaves_alone_reaches_the_client_on_a_route_without_stream_rewrites() -> None:
    streamed: Final = [
        chunk.decode() if isinstance(chunk, bytes) else str(chunk)
        async for chunk in ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
            response=_streamed_anthropic_reply("The receipt is ", "in your inbox."),
            user_api_key_dict=UserAPIKeyAuth(request_route="/v1/messages"),
            request_data={**CHAT.request("Where did the receipt go?"), "stream": True},
        )
    ]

    assert '"text": "The receipt is "' in "".join(streamed)
    assert '"text": "in your inbox."' in "".join(streamed)


async def _streamed_tool_call(*arguments: str) -> AsyncIterator[ModelResponseStream]:
    yield ModelResponseStream(
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        {"index": 0, "id": "call_1", "type": "function", "function": {"name": "send", "arguments": ""}}
                    ],
                ),
                finish_reason=None,
            )
        ]
    )
    for part in arguments:
        yield ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(tool_calls=[{"index": 0, "function": {"arguments": part}}]),
                    finish_reason=None,
                )
            ]
        )
    yield ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(), finish_reason="tool_calls")])


@pytest.mark.parametrize(
    ("arguments", "refusal"),
    [
        pytest.param(('{"to": "alex@', 'example.com"}'), "cannot carry the redacted text", id="redacted"),
        pytest.param(('{"count": "seven', 'teen"}'), "Blocked by policy: forbidden number", id="blocked"),
    ],
)
@pytest.mark.usefixtures("service")
async def test_streamed_tool_call_the_service_acts_on_never_reaches_the_client(
    arguments: tuple[str, ...], refusal: str
) -> None:
    released: Final[list[str]] = []  # mutable-ok: what the client received before the stream was refused

    with pytest.raises(GuardrailRaisedException, match=refusal):
        await _released_before_refusal(
            ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
                response=_streamed_tool_call(*arguments),
                user_api_key_dict=CHAT.caller(),
                request_data={**CHAT.request("Send it on."), "stream": True},
            ),
            released,
        )

    assert released == []


@pytest.mark.usefixtures("service")
async def test_streamed_tool_call_the_service_leaves_alone_reaches_the_client() -> None:
    streamed: Final = [
        chunk
        async for chunk in ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
            response=_streamed_tool_call('{"to": "the ', 'front desk"}'),
            user_api_key_dict=CHAT.caller(),
            request_data={**CHAT.request("Send it on."), "stream": True},
        )
    ]

    chunks: Final = TypeAdapter(list[ModelResponseStream]).validate_python(streamed)
    calls: Final = chain.from_iterable(chunk.choices[0].delta.tool_calls or () for chunk in chunks)
    arguments: Final = "".join(call.function.arguments or "" for call in calls)
    assert arguments == '{"to": "the front desk"}'


@pytest.mark.usefixtures("service")
async def test_streamed_tool_use_the_service_leaves_alone_reaches_the_client_on_a_route_without_stream_rewrites() -> (
    None
):
    streamed: Final = "".join(
        [
            chunk.decode() if isinstance(chunk, bytes) else str(chunk)
            async for chunk in ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
                response=_streamed_anthropic_tool_use('{"to": "the ', 'front desk"}'),
                user_api_key_dict=UserAPIKeyAuth(request_route="/v1/messages"),
                request_data={**CHAT.request("Send it on."), "stream": True},
            )
        ]
    )

    events: Final = [
        json.loads(line.removeprefix("data: ")) for line in streamed.splitlines() if line.startswith("data: ")
    ]
    tool_input: Final = "".join(
        event["delta"]["partial_json"] for event in events if event["type"] == "content_block_delta"
    )
    assert tool_input == '{"to": "the front desk"}'
