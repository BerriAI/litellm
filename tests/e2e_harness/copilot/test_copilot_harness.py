from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
from cli_harness.rate_limiter import RateBucket, RateLimiter
from copilot.harness import McpServer, base_flags, copilot_harness, gateway_env
from copilot.setups import ModelSetup, Wire, with_expected_failures
from pydantic import JsonValue, TypeAdapter

GATEWAY: Final = "http://127.0.0.1:4000"
JSON_OBJECT: Final = TypeAdapter[Mapping[str, JsonValue]](Mapping[str, JsonValue])


def _setup(wire: Wire) -> ModelSetup:
    return ModelSetup(
        model="e2e-copilot-1",
        model_id="model-id",
        real_model_name="claude-opus-5-5",
        wire=wire,
        rate_bucket=RateBucket.AZURE,
        api_key="virtual-key",
    )


@pytest.mark.parametrize(
    ("wire", "provider_type", "base_url", "wire_api"),
    (("chat", "openai", f"{GATEWAY}/v1", "completions"), ("messages", "anthropic", GATEWAY, None)),
)
def test_each_wire_points_copilot_at_the_gateway_route_it_speaks(
    wire: Wire, provider_type: str, base_url: str, wire_api: str | None, tmp_path: Path
) -> None:
    env: Final = gateway_env(GATEWAY, _setup(wire), tmp_path)

    assert env["COPILOT_PROVIDER_TYPE"] == provider_type
    assert env["COPILOT_PROVIDER_BASE_URL"] == base_url
    assert env.get("COPILOT_PROVIDER_WIRE_API") == wire_api
    assert env["COPILOT_OFFLINE"] == "true"
    assert (env["COPILOT_MODEL"], env["COPILOT_PROVIDER_MODEL_ID"]) == ("e2e-copilot-1", "claude-opus-5-5")
    assert env["COPILOT_PROVIDER_API_KEY"] == "virtual-key"


def test_the_shell_and_mcp_servers_never_see_the_gateway_key(tmp_path: Path) -> None:
    hidden: Final = next(flag for flag in base_flags(tmp_path / "usage.json") if flag.startswith("--secret-env-vars="))

    assert "COPILOT_PROVIDER_API_KEY" in hidden.removeprefix("--secret-env-vars=").split(",")


def test_each_added_mcp_server_lands_in_copilots_user_config_next_to_the_others(tmp_path: Path) -> None:
    with copilot_harness(
        gateway=GATEWAY,
        setup=_setup("chat"),
        limiter=RateLimiter({}, tmp_path, time.monotonic, time.sleep),
    ) as copilot:
        copilot.add_mcp_server("vault", McpServer(command="/opt/py", args=("server.py",), env={"SECRET_FILE": "/a b"}))
        copilot.add_mcp_server("other", McpServer(command="node", args=(), env={}))
        config: Final = JSON_OBJECT.validate_json((copilot.copilot_home / "mcp-config.json").read_text())

    assert config == {
        "mcpServers": {
            "vault": {
                "type": "local",
                "command": "/opt/py",
                "args": ["server.py"],
                "env": {"SECRET_FILE": "/a b"},
                "tools": ["*"],
            },
            "other": {"type": "local", "command": "node", "args": [], "env": {}, "tools": ["*"]},
        }
    }


def test_an_expected_failure_for_a_setup_that_does_not_exist_is_refused() -> None:
    with pytest.raises(ValueError, match="openai-responses"):
        _ = with_expected_failures({"openai-responses": "Copilot never sends this wire here"})
