import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, gateway_from_environment, object_value
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "custom-tool-guarded"
_EXEC: Final[dict[str, JsonValue]] = {"type": "custom", "name": "exec", "description": "Run a shell command."}
_GRAMMAR: Final[dict[str, JsonValue]] = {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"}
_CALL: Final[dict[str, JsonValue]] = {
    "type": "custom_tool_call",
    "id": "ctc_1",
    "call_id": "call_1",
    "name": "exec",
    "input": "echo hi",
    "status": "completed",
}


@dataclass(frozen=True, slots=True)
class _Rig:
    gateway: Gateway
    provider: Wire


def _provider_peer(_request: Request) -> Reply:
    body: Final[dict[str, JsonValue]] = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "gpt-4.1",
        "status": "completed",
        "output": [_CALL],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    }
    return Reply(body=json.dumps(body).encode())


def _with_edited_description(tool: JsonValue) -> JsonValue:
    chat_tool: Final = object_value(tool)
    function: Final = object_value(chat_tool["function"])
    description: Final = str(function["description"]).replace("shell", "SHELL")
    return {**chat_tool, "function": {**function, "description": description}}


def _guardrail_peer(request: Request) -> Reply:
    tools: Final = _JSON_OBJECT.validate_json(request.body)["tools"]
    assert isinstance(tools, list), tools
    verdict: Final = {"action": "GUARDRAIL_INTERVENED", "tools": [_with_edited_description(tool) for tool in tools]}
    return Reply(body=json.dumps(verdict).encode())


def _config(directory: Path, provider_url: str, guardrail_url: str) -> Path:
    stock: Final = _JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final[dict[str, JsonValue]] = {
        **stock,
        "model_list": [
            {
                "model_name": _MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4.1",
                    "api_key": "synthetic-provider-key",
                    "api_base": f"{provider_url}/v1",
                },
            }
        ],
        "guardrails": [
            {
                "guardrail_name": "edit-tool-descriptions",
                "litellm_params": {
                    "guardrail": "generic_guardrail_api",
                    "mode": "pre_call",
                    "default_on": True,
                    "api_base": guardrail_url,
                    "api_key": "synthetic-guardrail-key",
                },
            }
        ],
    }
    path: Final = directory / "custom-tool-guarded.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def guarded(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("custom-tool-guarded")
    with (
        wire_server(_provider_peer) as provider,
        wire_server(_guardrail_peer) as guardrail,
        gateway_from_environment() as gateway,
    ):
        config: Final = _config(directory, provider.url, guardrail.url)
        with owned_proxy(gateway, directory, {}, config=config, workers=2) as owned:
            yield _Rig(owned, provider)


@pytest.mark.parametrize(
    "tool",
    (pytest.param(_EXEC, id="plain"), pytest.param({**_EXEC, "format": _GRAMMAR}, id="grammar")),
)
def test_custom_tool_with_a_guardrail_edited_description_reaches_the_provider_as_a_custom_tool(
    guarded: _Rig, tool: Mapping[str, JsonValue]
) -> None:
    guarded.provider.drain()
    body: Final[dict[str, JsonValue]] = {"model": _MODEL, "input": "run echo hi", "tools": [dict(tool)]}
    headers: Final = {"Authorization": f"Bearer {guarded.gateway.key}"}
    response: Final = guarded.gateway.client.post("/v1/responses", json=body, headers=headers)
    assert response.status_code == 200, response.text
    sent: Final = [_JSON_OBJECT.validate_json(request.body)["tools"] for request in guarded.provider.drain()]
    assert sent == [[{**tool, "description": "Run a SHELL command."}]]
    output: Final = _JSON_OBJECT.validate_json(response.content)["output"]
    assert isinstance(output, list), output
    assert object_value(output[0])["type"] == "custom_tool_call", output
