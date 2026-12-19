import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, gateway_from_environment, object_value
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from integration.providers._cache_control_marks_support import anthropic_deployment, anthropic_peer, new_marker
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_MODEL: Final = "aidr-nul"
_AIDR_NUL_REJECTION: Final = json.dumps(
    {
        "status": "ValidationError",
        "summary": "There was an error validating the request",
        "result": {"errors": [{"code": "ValueError", "detail": "Null characters are not allowed"}]},
    }
).encode()
_AIDR_CLEAN: Final = json.dumps({"status": "Success", "result": {"blocked": False, "transformed": False}}).encode()
_BASH_TOOL: Final[dict[str, JsonValue]] = {
    "name": "Bash",
    "description": "Run a shell command",
    "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
}


@dataclass(frozen=True, slots=True)
class _Rig:
    gateway: Gateway
    provider: Wire
    aidr: Wire


@dataclass(frozen=True, slots=True)
class _Case:
    route: str
    body: dict[str, JsonValue]
    scanned_text: str


def _holds_nul(value: JsonValue) -> bool:
    if isinstance(value, str):
        return "\x00" in value
    if isinstance(value, list):
        return any(_holds_nul(item) for item in value)
    if isinstance(value, dict):
        return any(_holds_nul(item) for item in value.values())
    return False


def _aidr_peer(request: Request) -> Reply:
    guard_input: Final = _JSON_OBJECT.validate_json(request.body)["guard_input"]
    return Reply(status=400, body=_AIDR_NUL_REJECTION) if _holds_nul(guard_input) else Reply(body=_AIDR_CLEAN)


def _config(directory: Path, provider_url: str, aidr_url: str) -> Path:
    stock: Final = _JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final[dict[str, JsonValue]] = {
        **stock,
        "model_list": [anthropic_deployment(_MODEL, provider_url)],
        "router_settings": {**object_value(stock["router_settings"]), "num_retries": 0},
        "guardrails": [
            {
                "guardrail_name": "aidr",
                "litellm_params": {
                    "guardrail": "crowdstrike_aidr",
                    "mode": ["pre_call", "post_call"],
                    "default_on": True,
                    "api_base": aidr_url,
                    "api_key": "synthetic-aidr-key",
                },
            }
        ],
    }
    path: Final = directory / "aidr-nul.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("aidr-nul")
    with (
        wire_server(anthropic_peer) as provider,
        wire_server(_aidr_peer) as aidr,
        gateway_from_environment() as gateway,
    ):
        config: Final = _config(directory, provider.url, aidr.url)
        with owned_proxy(gateway, directory, {}, config=config, workers=2) as owned:
            yield _Rig(owned, provider, aidr)


def _chat_text(marker: str) -> _Case:
    return _Case(
        "/v1/chat/completions",
        {"model": _MODEL, "messages": [{"role": "user", "content": f"abc\x00def marker-{marker}"}]},
        f"abc def marker-{marker}",
    )


def _messages_text_block(marker: str) -> _Case:
    return _Case(
        "/v1/messages",
        {
            "model": _MODEL,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [{"type": "text", "text": f"abc\x00def marker-{marker}"}]}],
        },
        f"abc def marker-{marker}",
    )


def _claude_code_tool_result(marker: str) -> _Case:
    return _Case(
        "/v1/messages",
        {
            "model": _MODEL,
            "max_tokens": 64,
            "tools": [_BASH_TOOL],
            "messages": [
                {"role": "user", "content": "What is in a.out?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_aidr_nul", "name": "Bash", "input": {"command": "cat a.out"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_aidr_nul",
                            "content": f"ELF\x00\x00binary marker-{marker}",
                        }
                    ],
                },
            ],
        },
        f"ELF  binary marker-{marker}",
    )


@pytest.mark.parametrize(
    "build",
    (_chat_text, _messages_text_block, _claude_code_tool_result),
    ids=("chat-completions-text", "messages-text-block", "messages-claude-code-tool-result"),
)
def test_aidr_scans_nuls_as_spaces_and_the_model_gets_the_original_request(
    rig: _Rig, build: Callable[[str], _Case]
) -> None:
    marker: Final = new_marker()
    case: Final = build(marker)
    response: Final = rig.gateway.client.post(
        case.route, json=case.body, headers={"Authorization": f"Bearer {rig.gateway.key}"}
    )
    needle: Final = f"marker-{marker}".encode()
    scans: Final = [_JSON_OBJECT.validate_json(r.body) for r in rig.aidr.drain() if needle in r.body]
    upstream: Final = [_JSON_OBJECT.validate_json(r.body) for r in rig.provider.drain() if needle in r.body]

    assert response.status_code == 200, response.text
    assert "sunny" in response.text, response.text
    assert len(scans) == 1, scans
    assert not _holds_nul(scans[0]["guard_input"]), scans[0]
    assert case.scanned_text in json.dumps(scans[0]["guard_input"]), scans[0]
    assert len(upstream) == 1, upstream
    assert _holds_nul(upstream[0]["messages"]), upstream[0]
