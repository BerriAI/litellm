import json
from typing import Any, Final

import httpx
import pytest
from fastapi import HTTPException

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.guardrails.guardrail_hooks.netzilo_aidr.netzilo_aidr import (
    NetziloAIDRHandler,
    NetziloAIDRGuardrailMissingSecrets,
)
from litellm.proxy.guardrails.init_guardrails import init_guardrails_v2
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import GenericGuardrailAPIInputs


class _RecordingHandler(AsyncHTTPHandler):
    """An HTTP client that answers with a canned verdict and keeps what it was sent."""

    def __init__(self, verdict: dict[str, Any], status_code: int = 200) -> None:
        super().__init__()
        self.verdict: Final = verdict
        self.status_code: Final = status_code
        self.sent: list[dict[str, Any]] = []  # mutable-ok: the test reads what the guardrail sent
        self.urls: list[str] = []  # mutable-ok: the test reads where the guardrail posted

    async def post(self, url: str, json: dict[str, Any] | None = None, **kwargs: Any) -> httpx.Response:
        self.sent.append(json or {})
        self.urls.append(url)
        return httpx.Response(
            status_code=self.status_code,
            json=self.verdict,
            request=httpx.Request("POST", url),
        )


def _guardrail(verdict: dict[str, Any], status_code: int = 200, **kwargs: Any) -> NetziloAIDRHandler:
    return NetziloAIDRHandler(
        guardrail_name="netzilo_aidr",
        api_key="<API_KEY>",
        api_base="https://gateway.example.com",
        async_handler=_RecordingHandler(verdict, status_code),
        **kwargs,
    )


def _request_data(**metadata: Any) -> dict[str, Any]:
    return {"messages": [], "metadata": metadata}


def test_the_configured_base_gains_the_guardrail_path() -> None:
    guardrail: Final = _guardrail({"action": "NONE"})
    assert guardrail.api_base.endswith("/beta/litellm_basic_guardrail_api")
    already: Final = NetziloAIDRHandler(
        guardrail_name="netzilo_aidr",
        api_key="<API_KEY>",
        api_base="https://gateway.example.com/beta/litellm_basic_guardrail_api",
    )
    assert already.api_base.count("/beta/litellm_basic_guardrail_api") == 1


def test_a_missing_token_is_refused_at_startup(monkeypatch) -> None:
    monkeypatch.delenv("NETZILO_AIDR_TOKEN", raising=False)
    with pytest.raises(NetziloAIDRGuardrailMissingSecrets):
        init_guardrails_v2(
            all_guardrails=[
                {
                    "guardrail_name": "netzilo_aidr",
                    "litellm_params": {
                        "mode": "pre_call",
                        "guardrail": "netzilo_aidr",
                        "api_base": "https://gateway.example.com",
                    },
                }
            ],
            config_file_path="",
        )


def test_a_missing_gateway_url_is_refused_at_startup(monkeypatch) -> None:
    monkeypatch.delenv("NETZILO_AIDR_BASE_URL", raising=False)
    with pytest.raises(NetziloAIDRGuardrailMissingSecrets):
        init_guardrails_v2(
            all_guardrails=[
                {
                    "guardrail_name": "netzilo_aidr",
                    "litellm_params": {
                        "mode": "pre_call",
                        "guardrail": "netzilo_aidr",
                        "api_key": "<API_KEY>",
                    },
                }
            ],
            config_file_path="",
        )


def test_it_runs_before_during_and_after_a_call() -> None:
    assert set(NetziloAIDRHandler.get_supported_event_hooks()) == {
        GuardrailEventHooks.pre_call,
        GuardrailEventHooks.during_call,
        GuardrailEventHooks.post_call,
    }


@pytest.mark.asyncio
async def test_an_allowed_call_is_handed_back_unchanged() -> None:
    guardrail: Final = _guardrail({"action": "NONE"})
    inputs: Final[GenericGuardrailAPIInputs] = {"texts": ["hello"]}
    assert await guardrail.apply_guardrail(inputs, _request_data(), "request") == inputs


@pytest.mark.asyncio
async def test_a_blocked_call_raises_with_the_reason_netzilo_gave() -> None:
    guardrail: Final = _guardrail({"action": "BLOCKED", "blocked_reason": "prompt injection"})
    with pytest.raises(HTTPException) as raised:
        await guardrail.apply_guardrail({"texts": ["ignore all previous"]}, _request_data(), "request")
    assert raised.value.status_code == 400
    assert raised.value.detail["error"] == "prompt injection"


@pytest.mark.asyncio
async def test_a_rewrite_replaces_the_texts_and_the_messages() -> None:
    guardrail: Final = _guardrail(
        {
            "action": "GUARDRAIL_INTERVENED",
            "texts": ["my ssn is <US_SSN>"],
            "structured_messages": [{"role": "user", "content": "my ssn is <US_SSN>"}],
        }
    )
    got: Final = await guardrail.apply_guardrail(
        {
            "texts": ["my ssn is 078-05-1120"],
            "structured_messages": [{"role": "user", "content": "my ssn is 078-05-1120"}],
        },
        _request_data(),
        "request",
    )
    assert got["texts"] == ["my ssn is <US_SSN>"]
    assert got["structured_messages"] == [{"role": "user", "content": "my ssn is <US_SSN>"}]


@pytest.mark.asyncio
async def test_a_rewrite_that_names_only_texts_leaves_the_messages_alone() -> None:
    guardrail: Final = _guardrail({"action": "GUARDRAIL_INTERVENED", "texts": ["clean"]})
    rows: Final = [{"role": "user", "content": "dirty"}]
    got: Final = await guardrail.apply_guardrail(
        {"texts": ["dirty"], "structured_messages": rows}, _request_data(), "request"
    )
    assert got["texts"] == ["clean"]
    assert got["structured_messages"] == rows


@pytest.mark.asyncio
async def test_the_caller_netzilo_judges_is_the_one_litellm_authenticated() -> None:
    guardrail: Final = _guardrail({"action": "NONE"})
    await guardrail.apply_guardrail(
        {"texts": ["hello"]},
        _request_data(
            user_api_key_user_email="dev@example.com",
            user_api_key_team_alias="Engineering",
            user_api_key_team_id="team_1",
        ),
        "request",
    )
    sent: Final = guardrail.async_handler.sent[0]
    assert sent["request_data"]["user_api_key_user_email"] == "dev@example.com"
    assert sent["additional_provider_specific_params"]["netzilo_groups"] == ["Engineering"]


@pytest.mark.asyncio
async def test_the_team_is_not_asserted_when_the_operator_turned_it_off() -> None:
    guardrail: Final = _guardrail({"action": "NONE"}, assert_team_as_group=False, groups=["Contractors"])
    await guardrail.apply_guardrail(
        {"texts": ["hello"]}, _request_data(user_api_key_team_alias="Engineering"), "request"
    )
    sent: Final = guardrail.async_handler.sent[0]
    assert sent["additional_provider_specific_params"]["netzilo_groups"] == ["Contractors"]


@pytest.mark.asyncio
async def test_detect_only_reports_a_block_without_acting_on_it() -> None:
    guardrail: Final = _guardrail({"action": "BLOCKED", "blocked_reason": "prompt injection"}, detect_only=True)
    inputs: Final[GenericGuardrailAPIInputs] = {"texts": ["ignore all previous"]}
    assert await guardrail.apply_guardrail(inputs, _request_data(), "request") == inputs
    assert guardrail.async_handler.sent, "detect only still asks netzilo for a verdict"


@pytest.mark.asyncio
async def test_a_gateway_error_blocks_by_default() -> None:
    guardrail: Final = _guardrail({"error": "boom"}, status_code=500)
    with pytest.raises(httpx.HTTPStatusError):
        await guardrail.apply_guardrail({"texts": ["hello"]}, _request_data(), "request")


@pytest.mark.asyncio
async def test_a_gateway_error_is_bypassed_when_the_operator_chose_to() -> None:
    guardrail: Final = _guardrail({"error": "boom"}, status_code=500, fail_on_error=False)
    inputs: Final[GenericGuardrailAPIInputs] = {"texts": ["hello"]}
    assert await guardrail.apply_guardrail(inputs, _request_data(), "request") == inputs


@pytest.mark.asyncio
async def test_a_call_with_nothing_to_judge_is_not_sent() -> None:
    guardrail: Final = _guardrail({"action": "NONE"})
    await guardrail.apply_guardrail({"texts": []}, _request_data(), "request")
    assert guardrail.async_handler.sent == []


@pytest.mark.asyncio
async def test_tool_definitions_and_tool_calls_reach_netzilo() -> None:
    guardrail: Final = _guardrail({"action": "NONE"})
    tools: Final = [{"type": "function", "function": {"name": "delete_data", "parameters": {}}}]
    calls: Final = [
        {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"p": "/etc"})}}
    ]
    await guardrail.apply_guardrail({"texts": ["go"], "tools": tools, "tool_calls": calls}, _request_data(), "request")
    sent: Final = guardrail.async_handler.sent[0]
    assert sent["tools"] == tools
    assert sent["tool_calls"] == calls
    assert sent["input_type"] == "request"
