import json

import httpx
import pytest
import respx
from fastapi import HTTPException

from litellm.proxy.guardrails.guardrail_hooks.aporia_ai.aporia_ai import AporiaGuardrail

pytestmark = pytest.mark.usefixtures("httpx_transport")

_API_BASE = "https://aporia.example.test/project-1"
_USER_MESSAGE = {"role": "user", "content": "what is my balance"}


def _guardrail() -> AporiaGuardrail:
    return AporiaGuardrail(
        api_key="aporia-key",
        api_base=_API_BASE,
        guardrail_name="aporia-guard",
        event_hook="during_call",
        default_on=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("new_messages", "response_string", "expected"),
    [
        pytest.param(
            [_USER_MESSAGE],
            "your balance is 10",
            {"messages": [_USER_MESSAGE], "response": "your balance is 10", "validation_target": "both"},
            id="prompt-and-response",
        ),
        pytest.param(
            [_USER_MESSAGE],
            None,
            {"messages": [_USER_MESSAGE], "validation_target": "prompt"},
            id="prompt-only",
        ),
        pytest.param(
            [],
            "your balance is 10",
            {"messages": [], "response": "your balance is 10", "validation_target": "response"},
            id="response-only",
        ),
        pytest.param([], None, {"messages": []}, id="nothing-to-validate"),
    ],
)
async def test_prepare_aporia_request_sets_validation_target_from_supplied_content(
    new_messages: list[dict], response_string: str | None, expected: dict[str, object]
) -> None:
    request = await _guardrail().prepare_aporia_request(new_messages=new_messages, response_string=response_string)

    assert request == expected


@pytest.mark.asyncio
async def test_make_aporia_api_request_posts_prepared_body_to_validate_endpoint(respx_mock: respx.MockRouter) -> None:
    route = respx_mock.post(f"{_API_BASE}/validate").respond(json={"action": "passthrough"})

    await _guardrail().make_aporia_api_request(
        request_data={}, new_messages=[_USER_MESSAGE], response_string="your balance is 10"
    )

    sent = route.calls.last.request
    assert json.loads(sent.content) == {
        "messages": [_USER_MESSAGE],
        "response": "your balance is 10",
        "validation_target": "both",
    }
    assert sent.headers["X-APORIA-API-KEY"] == "aporia-key"


@pytest.mark.asyncio
async def test_make_aporia_api_request_raises_400_when_aporia_blocks(respx_mock: respx.MockRouter) -> None:
    verdict = {"action": "block", "revised_response": "blocked by policy"}
    respx_mock.post(f"{_API_BASE}/validate").mock(return_value=httpx.Response(200, json=verdict))

    with pytest.raises(HTTPException) as blocked:
        await _guardrail().make_aporia_api_request(
            request_data={}, new_messages=[_USER_MESSAGE], response_string="your balance is 10"
        )

    assert blocked.value.status_code == 400
    assert blocked.value.detail == {"error": "Violated guardrail policy", "aporia_ai_response": verdict}


_ENV_NAMES = ("APORIA_API_KEY", "APORIA_API_BASE", "APORIO_API_KEY", "APORIO_API_BASE")


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["APORIA", "APORIO"], ids=["documented-name", "legacy-misspelled-name"])
async def test_guardrail_reads_its_key_and_base_from_the_environment(
    prefix: str, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(f"{prefix}_API_KEY", "env-key")
    monkeypatch.setenv(f"{prefix}_API_BASE", _API_BASE)
    route = respx_mock.post(f"{_API_BASE}/validate").respond(json={"action": "passthrough"})

    guardrail = AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True)
    await guardrail.make_aporia_api_request(request_data={}, new_messages=[_USER_MESSAGE])

    assert route.calls.last.request.headers["X-APORIA-API-KEY"] == "env-key"


@pytest.mark.asyncio
async def test_guardrail_prefers_the_documented_env_names_over_the_legacy_ones(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("APORIA_API_KEY", "documented-key")
    monkeypatch.setenv("APORIA_API_BASE", _API_BASE)
    monkeypatch.setenv("APORIO_API_KEY", "legacy-key")
    monkeypatch.setenv("APORIO_API_BASE", "https://legacy.example.test/project-1")
    route = respx_mock.post(f"{_API_BASE}/validate").respond(json={"action": "passthrough"})

    guardrail = AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True)
    await guardrail.make_aporia_api_request(request_data={}, new_messages=[_USER_MESSAGE])

    assert route.calls.last.request.headers["X-APORIA-API-KEY"] == "documented-key"


def test_guardrail_without_a_key_names_the_documented_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(KeyError, match="APORIA_API_KEY"):
        AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True)
