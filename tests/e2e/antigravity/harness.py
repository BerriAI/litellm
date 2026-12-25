from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from pydantic import JsonValue, TypeAdapter

from antigravity.run import AntigravityRun, antigravity_run
from cli_harness.lockdown import isolated_home, locked_down_env
from cli_harness.rate_limiter import RateBucket, RateLimiter
from e2e_metadata import step

ANTIGRAVITY_CLI: Final = "agy"
EXEC_TIMEOUT_SECONDS: Final = 600.0
_MCP_CONFIG: Final = Path(".gemini") / "config" / "mcp_config.json"
_MCP_SERVERS: Final = TypeAdapter[dict[str, dict[str, JsonValue]]](dict[str, dict[str, JsonValue]])


@dataclass(frozen=True, slots=True)
class McpServer:
    command: str
    args: tuple[str, ...]
    env: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class AntigravityHarness:
    home: Path
    gateway: str
    api_key: str = field(repr=False)
    rate_bucket: RateBucket
    limiter: RateLimiter
    cli: str = ANTIGRAVITY_CLI
    timeout_seconds: float = EXEC_TIMEOUT_SECONDS

    @step("Create a workspace folder holding the test's files")
    def new_workspace(self, files: Mapping[str, str]) -> Path:
        workspace: Final = Path(tempfile.mkdtemp(prefix="workspace-", dir=self.home)).resolve()
        for name, content in files.items():
            _ = (workspace / name).write_text(content)
        return workspace

    @step("Give Antigravity the {name} MCP server")
    def add_mcp_server(self, name: str, server: McpServer) -> None:
        config: Final = self.home / _MCP_CONFIG
        config.parent.mkdir(parents=True, exist_ok=True)
        earlier: Final = _MCP_SERVERS.validate_json(config.read_text())["mcpServers"] if config.exists() else {}
        entry: Final = {"command": server.command, "args": list(server.args), "env": dict(server.env)}
        _ = config.write_text(json.dumps({"mcpServers": {**earlier, name: entry}}))

    @step('Run Antigravity on {model} through the proxy with the prompt "{prompt}"')
    def exec(
        self, prompt: str, *, model: str, cwd: Path, effort: str | None = None, json_schema: str | None = None
    ) -> AntigravityRun:
        return self._run(model, (*_optional("--effort", effort), *_optional("--json-schema", json_schema)), prompt, cwd)

    @step('Resume Antigravity conversation {conversation_id} on {model} through the proxy with the prompt "{prompt}"')
    def resume(self, conversation_id: str, prompt: str, *, model: str, cwd: Path) -> AntigravityRun:
        return self._run(model, ("--conversation", conversation_id), prompt, cwd)

    def _env(self, model: str) -> Mapping[str, str]:
        return locked_down_env(
            home=self.home,
            overrides={
                "AGY_LLM_GATEWAY_URL": self.gateway,
                "AGY_LLM_GATEWAY_API_KEY": self.api_key,
                "AGY_LLM_GATEWAY_WIRE_PROTOCOL": "genai",
                "AGY_LLM_GATEWAY_MODELS": model,
                "AGY_CLI_DISABLE_AUTO_UPDATE": "true",
            },
        )

    def _run(self, model: str, flags: tuple[str, ...], prompt: str, cwd: Path) -> AntigravityRun:
        _ = self.limiter.acquire(self.rate_bucket)
        completed: Final = subprocess.run(
            (
                self.cli,
                "--model",
                model,
                "--output-format",
                "stream-json",
                "--dangerously-skip-permissions",
                "--print-timeout",
                f"{int(self.timeout_seconds)}s",
                *flags,
                "--print",
                prompt,
            ),
            cwd=cwd,
            env=self._env(model),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds + 30,
            check=False,
        )
        return antigravity_run(exit_code=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)


def _optional(flag: str, value: str | None) -> tuple[str, ...]:
    return () if value is None else (flag, value)


@step("Give Antigravity a fresh empty home and point it at the proxy as its LLM gateway")
@contextmanager
def antigravity_harness(
    *, gateway: str, api_key: str, rate_bucket: RateBucket, limiter: RateLimiter
) -> Generator[AntigravityHarness]:
    with isolated_home("antigravity-cli-home-") as home:
        yield AntigravityHarness(home=home, gateway=gateway, api_key=api_key, rate_bucket=rate_bucket, limiter=limiter)
