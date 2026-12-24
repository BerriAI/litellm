import json
import logging
from typing import Final

import httpx
import pytest
import respx
from fastapi import HTTPException

from litellm.proxy._types import UserAPIKeyAuth
from litellm._logging import verbose_proxy_logger
from litellm.proxy.guardrails.guardrail_hooks.aporia_ai.aporia_ai import AporiaGuardrail
from litellm.types.utils import ModelResponse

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


@pytest.mark.asyncio
async def test_aporia_scans_commentary_in_history_and_output(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{_API_BASE}/validate").respond(json={"action": "passthrough"})
    guardrail: Final = AporiaGuardrail(
        api_key="unused", api_base=_API_BASE, guardrail_name="notes", event_hook="post_call", default_on=True
    )
    message: Final = {"role": "assistant", "content": "Paris", "provider_specific_fields": {"commentary": "Checking."}}
    response: Final = ModelResponse(choices=[{"message": message}])
    await guardrail.async_post_call_success_hook(
        data={"messages": [message]}, user_api_key_dict=UserAPIKeyAuth(), response=response
    )
    assert json.loads(route.calls.last.request.content) == {
        "messages": [{"role": "assistant", "content": "Checking."}, message],
        "response": "Checking.\nParis",
        "validation_target": "both",
    }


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
async def test_guardrail_keeps_using_the_legacy_env_names_when_both_spellings_are_set(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("APORIA_API_KEY", "stale-documented-key")
    monkeypatch.setenv("APORIA_API_BASE", "https://stale.example.test/project-0")
    monkeypatch.setenv("APORIO_API_KEY", "legacy-key")
    monkeypatch.setenv("APORIO_API_BASE", _API_BASE)
    route = respx_mock.post(f"{_API_BASE}/validate").respond(json={"action": "passthrough"})

    guardrail = AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True)
    await guardrail.make_aporia_api_request(request_data={}, new_messages=[_USER_MESSAGE])

    assert route.calls.last.request.headers["X-APORIA-API-KEY"] == "legacy-key"


@pytest.mark.asyncio
async def test_guardrail_reads_the_documented_env_names_when_the_legacy_ones_are_blank(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("APORIO_API_KEY", "")
    monkeypatch.setenv("APORIO_API_BASE", "")
    monkeypatch.setenv("APORIA_API_KEY", "documented-key")
    monkeypatch.setenv("APORIA_API_BASE", _API_BASE)
    route = respx_mock.post(f"{_API_BASE}/validate").respond(json={"action": "passthrough"})

    guardrail = AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True)
    await guardrail.make_aporia_api_request(request_data={}, new_messages=[_USER_MESSAGE])

    assert route.calls.last.request.headers["X-APORIA-API-KEY"] == "documented-key"


@pytest.mark.parametrize(
    ("env", "missing_name"),
    [
        pytest.param(
            {"APORIO_API_KEY": "legacy-key", "APORIA_API_BASE": _API_BASE},
            "APORIO_API_BASE",
            id="legacy-key-documented-base",
        ),
        pytest.param(
            {"APORIA_API_KEY": "documented-key", "APORIO_API_BASE": _API_BASE},
            "APORIO_API_KEY",
            id="documented-key-legacy-base",
        ),
    ],
)
def test_guardrail_refuses_a_key_and_base_from_different_spellings(
    env: dict[str, str], missing_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(KeyError, match=missing_name):
        AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True)


@pytest.mark.parametrize(
    "documented_env",
    [
        pytest.param({}, id="no-documented-names"),
        pytest.param({"APORIA_API_BASE": _API_BASE}, id="only-documented-base"),
        pytest.param({"APORIA_API_KEY": "documented-key"}, id="only-documented-key"),
    ],
)
def test_guardrail_still_starts_on_blank_legacy_env_names_while_a_documented_one_is_missing(
    documented_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APORIO_API_KEY", "")
    monkeypatch.setenv("APORIO_API_BASE", "")
    for name, value in documented_env.items():
        monkeypatch.setenv(name, value)

    guardrail = AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True)

    assert (guardrail.aporia_api_key, guardrail.aporia_api_base) == ("", "")


@pytest.mark.parametrize(
    ("env", "missing_name"),
    [
        pytest.param({"APORIO_API_BASE": ""}, "APORIO_API_KEY", id="only-blank-legacy-base"),
        pytest.param(
            {"APORIO_API_KEY": "", "APORIA_API_BASE": _API_BASE},
            "APORIO_API_BASE",
            id="blank-legacy-key-documented-base",
        ),
    ],
)
def test_guardrail_reads_the_legacy_env_names_when_only_one_is_set_blank_and_a_documented_one_is_missing(
    env: dict[str, str], missing_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(KeyError, match=missing_name):
        AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True)


@pytest.mark.parametrize(
    ("env", "missing_name"),
    [
        pytest.param({"APORIA_API_KEY": "", "APORIA_API_BASE": ""}, "APORIA_API_KEY", id="both-empty"),
        pytest.param({"APORIA_API_KEY": "documented-key", "APORIA_API_BASE": ""}, "APORIA_API_BASE", id="base-empty"),
    ],
)
def test_guardrail_treats_an_empty_documented_env_name_as_missing(
    env: dict[str, str], missing_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(KeyError, match=missing_name):
        AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "env", "expected_key"),
    [
        pytest.param(
            {"api_key": "config-key"},
            {"APORIO_API_KEY": "stale-legacy-key", "APORIA_API_BASE": _API_BASE},
            "config-key",
            id="key-in-config",
        ),
        pytest.param(
            {"api_base": _API_BASE},
            {"APORIO_API_BASE": "https://stale.example.test/project-0", "APORIA_API_KEY": "documented-key"},
            "documented-key",
            id="base-in-config",
        ),
    ],
)
async def test_guardrail_ignores_the_legacy_env_name_of_a_field_set_in_config(
    config: dict[str, str],
    env: dict[str, str],
    expected_key: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    route = respx_mock.post(f"{_API_BASE}/validate").respond(json={"action": "passthrough"})

    guardrail = AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True, **config)
    await guardrail.make_aporia_api_request(request_data={}, new_messages=[_USER_MESSAGE])

    assert route.calls.last.request.headers["X-APORIA-API-KEY"] == expected_key


@pytest.mark.parametrize(
    ("prefix", "expected_renames"),
    [
        pytest.param("APORIA", (), id="documented-name"),
        pytest.param(
            "APORIO",
            (("APORIO_API_KEY", "APORIA_API_KEY"), ("APORIO_API_BASE", "APORIA_API_BASE")),
            id="legacy-misspelled-name",
        ),
    ],
)
def test_guardrail_warns_to_rename_only_the_legacy_env_names_it_reads(
    prefix: str,
    expected_renames: tuple[tuple[str, str], ...],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(f"{prefix}_API_KEY", "env-key")
    monkeypatch.setenv(f"{prefix}_API_BASE", _API_BASE)

    verbose_proxy_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
            AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True)
    finally:
        verbose_proxy_logger.removeHandler(caplog.handler)

    warnings: Final = frozenset(record.getMessage() for record in caplog.records if record.levelno == logging.WARNING)
    assert len(warnings) == len(expected_renames)
    for legacy_name, documented_name in expected_renames:
        assert any(legacy_name in warning and documented_name in warning for warning in warnings)


def test_guardrail_without_a_key_names_the_documented_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(KeyError, match="APORIA_API_KEY"):
        AporiaGuardrail(guardrail_name="aporia-guard", event_hook="during_call", default_on=True)
