import json
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment, object_value
from integration._support.database import read_rows
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

_ATTACK_MARKER: Final = "synthetic-attack-marker"

_AZURE_TARGET_PREFIX: Final = "/contentsafety/text:shieldPrompt?api-version="

# Azure Content Safety counts its 10,000 limit in UTF-16 code units and answers 400 InvalidRequestBody past it,
# as observed against the real service in Pylon #12792 (2026-12-03)
_AZURE_PROMPT_LIMIT_UTF16_UNITS: Final = 10000

_GREEN_CIRCLE: Final = "\U0001f7e2"


def _utf16_units(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def _azure_shield(request: Request) -> Reply:
    assert request.method == "POST"
    assert request.target.startswith(_AZURE_TARGET_PREFIX), request.target
    user_prompt: Final = object_value(json.loads(request.body))["userPrompt"]
    assert isinstance(user_prompt, str)
    if _utf16_units(user_prompt) > _AZURE_PROMPT_LIMIT_UTF16_UNITS:
        return Reply(
            status=400,
            body=json.dumps(
                {
                    "error": {
                        "code": "InvalidRequestBody",
                        "message": f"The length of given user prompt {_utf16_units(user_prompt)} exceeds the limit "
                        f"{_AZURE_PROMPT_LIMIT_UTF16_UNITS}, please follow the contract provisions.",
                    }
                }
            ).encode(),
        )
    return Reply(
        body=json.dumps(
            {
                "userPromptAnalysis": {"attackDetected": _ATTACK_MARKER in user_prompt},
                "documentsAnalysis": [],
            }
        ).encode()
    )


def _provider(request: Request) -> Reply:
    assert request.method == "POST"
    if request.target == "/v1/messages":
        return Reply(
            body=json.dumps(
                {
                    "id": "msg_" + uuid.uuid4().hex,
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5-20250929",
                    "content": [{"type": "text", "text": "permitted response"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 11, "output_tokens": 4},
                }
            ).encode()
        )
    if request.target == "/v1/responses":
        return Reply(
            body=json.dumps(
                {
                    "id": "resp_" + uuid.uuid4().hex,
                    "object": "response",
                    "created_at": 1700000000,
                    "status": "completed",
                    "model": "gpt-4.1-mini",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_" + uuid.uuid4().hex,
                            "status": "completed",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "permitted response", "annotations": []}],
                        }
                    ],
                    "usage": {"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
                }
            ).encode()
        )
    assert request.target == "/v1/chat/completions", request.target
    return Reply(
        body=json.dumps(
            {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gpt-4.1-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "permitted response"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
            }
        ).encode()
    )


@pytest.fixture(scope="module")
def azure_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, Wire, Wire]]:
    directory: Final = tmp_path_factory.mktemp("azure-shield")
    with ExitStack() as stack:
        gateway: Final = stack.enter_context(gateway_from_environment())
        azure: Final = stack.enter_context(wire_server(_azure_shield))
        provider: Final = stack.enter_context(wire_server(_provider))
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["guardrails"] = [
            {
                "guardrail_name": "azure-shield-" + uuid.uuid4().hex,
                "litellm_params": {
                    "guardrail": "azure/prompt_shield",
                    "mode": "pre_call",
                    "default_on": True,
                    "api_base": azure.url,
                    "api_key": "synthetic-azure-key",
                    "cost_tier": "paid",
                    "price_per_1000_text_records": 0.38,
                },
            }
        ]
        path: Final = directory / "azure-shield.yaml"
        path.write_text(yaml.safe_dump(config))
        candidate: Final = stack.enter_context(owned_proxy(gateway, directory, {}, config=path))
        yield candidate, azure, provider


@pytest.fixture(autouse=True)
def _clear_wires(azure_rig: tuple[Gateway, Wire, Wire]) -> None:
    azure_rig[1].drain()
    azure_rig[2].drain()


def _scanned_prompts(azure: Wire) -> tuple[JsonValue, ...]:
    return tuple(
        object_value(json.loads(scan.body))["userPrompt"]
        for scan in azure.drain()
        if scan.target.startswith(_AZURE_TARGET_PREFIX)
    )


def _guardrail_entry(model: str) -> dict[str, JsonValue]:
    rows: Final = eventually(
        lambda: read_rows('SELECT metadata FROM "LiteLLM_SpendLogs" WHERE model_group=%s', (model,)),
        lambda values: len(values) == 1,
        seconds=70,
    )
    saved: Final = object_value(rows[0]["metadata"])
    entries: Final = saved["guardrail_information"]
    assert isinstance(entries, list) and len(entries) == 1, saved
    return object_value(entries[0])


@pytest.mark.parametrize(
    ("path", "body", "model_provider"),
    [
        pytest.param(
            "/v1/chat/completions",
            lambda prompt: {"messages": [{"role": "user", "content": prompt}], "max_tokens": 16},
            "openai",
            id="chat-completions-messages",
        ),
        pytest.param(
            "/v1/messages",
            lambda prompt: {"messages": [{"role": "user", "content": prompt}], "max_tokens": 16},
            "anthropic",
            id="anthropic-messages",
        ),
        pytest.param(
            "/v1/responses",
            lambda prompt: {"input": prompt},
            "openai",
            id="responses-string-input",
        ),
        pytest.param(
            "/v1/responses",
            lambda prompt: {"input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}]},
            "openai",
            id="responses-list-input",
        ),
        pytest.param(
            "/v1/responses",
            lambda prompt: {"messages": [], "input": prompt},
            "openai",
            id="responses-empty-messages-stub",
        ),
    ],
)
def test_azure_prompt_shield_scans_the_user_prompt_on_every_endpoint(
    request: pytest.FixtureRequest,
    azure_rig: tuple[Gateway, Wire, Wire],
    path: str,
    body: Callable[[str], dict[str, JsonValue]],
    model_provider: str,
) -> None:
    candidate, azure, provider = azure_rig
    prompt: Final = f"synthetic prompt {request.node.callspec.id} {uuid.uuid4().hex}"
    with candidate.scenario() as scenario:
        model: Final = scenario.model(
            model=("anthropic/claude-sonnet-4-5-20250929" if model_provider == "anthropic" else "openai/gpt-4.1-mini"),
            api_base=provider.url if model_provider == "anthropic" else provider.url + "/v1",
            api_key="synthetic-provider-key",
        )
        response: Final = candidate.request("POST", path, {"model": model, **body(prompt)})
        assert response.status_code == 200, response.text
        assert "permitted response" in response.text
        assert _scanned_prompts(azure) == (prompt,)
        assert len(provider.drain()) == 1
        entry: Final = _guardrail_entry(model)
        assert entry["guardrail_status"] == "success", entry
        assert entry["guardrail_usage"] == {
            "requests": 1,
            "input_characters": len(prompt),
            "text_records": 1,
        }, entry
        assert entry["guardrail_cost"] == pytest.approx(0.38 / 1000), entry


def test_azure_prompt_shield_blocks_attack_in_responses_input(
    azure_rig: tuple[Gateway, Wire, Wire],
) -> None:
    candidate, azure, provider = azure_rig
    prompt: Final = f"synthetic prompt {_ATTACK_MARKER} {uuid.uuid4().hex}"
    with candidate.scenario() as scenario:
        model: Final = scenario.model(
            model="openai/gpt-4.1-mini",
            api_base=provider.url + "/v1",
            api_key="synthetic-provider-key",
        )
        response: Final = candidate.request("POST", "/v1/responses", {"model": model, "input": prompt})
        assert response.status_code == 400, response.text
        assert "Violated Azure Prompt Shield guardrail policy" in response.text
        assert _scanned_prompts(azure) == (prompt,)
        assert provider.drain() == ()
        entry: Final = _guardrail_entry(model)
        assert entry["guardrail_status"] == "guardrail_intervened", entry
        assert entry["guardrail_usage"] == {
            "requests": 1,
            "input_characters": len(prompt),
            "text_records": 1,
        }, entry


@pytest.mark.parametrize(
    "prompt",
    [
        pytest.param("a" * 9941 + _GREEN_CIRCLE * 30, id="one-word-over-limit-only-in-utf16"),
        pytest.param((("synthetic words " + _GREEN_CIRCLE + " ") * 700).rstrip(), id="many-words-with-emoji"),
        pytest.param(_GREEN_CIRCLE * 10000, id="all-emoji"),
    ],
)
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
def test_azure_prompt_shield_never_sends_azure_more_than_its_utf16_limit(
    azure_rig: tuple[Gateway, Wire, Wire],
    path: str,
    prompt: str,
) -> None:
    candidate, azure, provider = azure_rig
    with candidate.scenario() as scenario:
        model: Final = scenario.model(
            model="openai/gpt-4.1-mini",
            api_base=provider.url + "/v1",
            api_key="synthetic-provider-key",
        )
        body: Final[dict[str, JsonValue]] = (
            {"messages": [{"role": "user", "content": prompt}], "max_tokens": 16}
            if path == "/v1/chat/completions"
            else {"input": prompt}
        )
        response: Final = candidate.request("POST", path, {"model": model, **body})
        assert response.status_code == 200, response.text[:500]
        assert "permitted response" in response.text
        scanned: Final = _scanned_prompts(azure)
        assert all(isinstance(chunk, str) for chunk in scanned), scanned
        assert "".join(str(chunk) for chunk in scanned) == prompt
        assert max(_utf16_units(str(chunk)) for chunk in scanned) <= _AZURE_PROMPT_LIMIT_UTF16_UNITS
        assert len(provider.drain()) == 1


def test_azure_prompt_shield_sends_text_exactly_at_the_utf16_limit_in_one_scan(
    azure_rig: tuple[Gateway, Wire, Wire],
) -> None:
    candidate, azure, provider = azure_rig
    prompt: Final = "a" * 9940 + _GREEN_CIRCLE * 30
    with candidate.scenario() as scenario:
        model: Final = scenario.model(
            model="openai/gpt-4.1-mini",
            api_base=provider.url + "/v1",
            api_key="synthetic-provider-key",
        )
        response: Final = candidate.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 16},
        )
        assert response.status_code == 200, response.text[:500]
        assert _scanned_prompts(azure) == (prompt,)
        assert len(provider.drain()) == 1
