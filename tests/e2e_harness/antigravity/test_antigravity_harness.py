from __future__ import annotations

import stat
import sys
import time
from pathlib import Path
from typing import Final

import pytest
from antigravity.harness import AntigravityHarness, McpServer, antigravity_harness
from cli_harness.rate_limiter import RateBucket, RateLimiter
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

GATEWAY: Final = "http://127.0.0.1:4000"
_CONFIG: Final = TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue])
HOST_ONLY_ENV: Final = "HOST_ONLY_PROVIDER_CREDENTIAL"
FAKE_CLI: Final = f"""#!{sys.executable}
import json, os, sys
seen = {{"argv": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd()}}
usage = {{"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cache_read_tokens": 0, "total_tokens": 0}}
result = {{"conversation_id": "c-1", "status": "SUCCESS", "response": json.dumps(seen), "usage": usage}}
print(json.dumps({{"event": "result", "result": result}}))
"""


class _Seen(BaseModel):
    model_config = ConfigDict(frozen=True)

    argv: tuple[str, ...]
    env: dict[str, str]
    cwd: str


def _harness(tmp_path: Path, home: Path) -> AntigravityHarness:
    cli: Final = tmp_path / "agy"
    _ = cli.write_text(FAKE_CLI)
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    return AntigravityHarness(
        home=home,
        gateway=GATEWAY,
        api_key="unused",
        rate_bucket=RateBucket.OPENAI,
        limiter=RateLimiter({}, tmp_path, time.monotonic, time.sleep),
        cli=str(cli),
    )


def test_a_run_points_the_cli_at_the_gateway_and_hides_the_host_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(HOST_ONLY_ENV, "host-only")
    home: Final = tmp_path / "home"
    home.mkdir()
    harness: Final = _harness(tmp_path, home)
    workspace: Final = harness.new_workspace(files={"secret.txt": "zebra"})

    run: Final = harness.exec("-starts with a dash", model="gemini-4-neon", cwd=workspace, effort="high")
    seen: Final = _Seen.model_validate_json(run.answer)

    assert run.succeeded
    assert (workspace / "secret.txt").read_text() == "zebra"
    assert seen.cwd == str(workspace)
    assert seen.argv[-2:] == ("--print", "-starts with a dash")
    assert _flag(seen.argv, "--model") == "gemini-4-neon"
    assert _flag(seen.argv, "--output-format") == "stream-json"
    assert _flag(seen.argv, "--effort") == "high"
    assert "--json-schema" not in seen.argv
    assert seen.env["HOME"] == str(home)
    assert seen.env["AGY_LLM_GATEWAY_URL"] == GATEWAY
    assert seen.env["AGY_LLM_GATEWAY_WIRE_PROTOCOL"] == "genai"
    assert seen.env["AGY_LLM_GATEWAY_MODELS"] == "gemini-4-neon"
    assert HOST_ONLY_ENV not in seen.env


def test_a_resumed_run_names_the_conversation_it_continues(tmp_path: Path) -> None:
    home: Final = tmp_path / "home"
    home.mkdir()
    harness: Final = _harness(tmp_path, home)

    run: Final = harness.resume("c-1", "again", model="gpt-6.1-sol", cwd=home)

    assert _flag(_Seen.model_validate_json(run.answer).argv, "--conversation") == "c-1"


def test_every_added_mcp_server_lands_in_the_config_file_the_cli_reads_from_its_home(tmp_path: Path) -> None:
    server: Final = McpServer(command="/opt/py/bin/python", args=("mcp_server.py", "--flag"), env={"SECRET_FILE": "/s"})
    other: Final = McpServer(command="/opt/py/bin/notes", args=(), env={})
    with antigravity_harness(
        gateway=GATEWAY,
        api_key="unused",
        rate_bucket=RateBucket.OPENAI,
        limiter=RateLimiter({}, tmp_path, time.monotonic, time.sleep),
    ) as harness:
        harness.add_mcp_server("vault", server)
        harness.add_mcp_server("notes", other)
        config: Final = _CONFIG.validate_json((harness.home / ".gemini" / "config" / "mcp_config.json").read_text())
        home: Final = harness.home

    assert config == {
        "mcpServers": {
            "vault": {"command": server.command, "args": list(server.args), "env": dict(server.env)},
            "notes": {"command": other.command, "args": [], "env": {}},
        }
    }
    assert not home.exists()


def _flag(argv: tuple[str, ...], flag: str) -> str:
    return argv[argv.index(flag) + 1]
