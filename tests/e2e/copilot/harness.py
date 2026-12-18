from __future__ import annotations

import os
import signal
import subprocess
import tempfile
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

from cli_harness.lockdown import isolated_home, locked_down_env
from cli_harness.rate_limiter import RateLimiter
from copilot.run import CopilotRun, copilot_run
from copilot.setups import ModelSetup, Wire
from e2e_metadata import step
from pydantic import BaseModel, ConfigDict

COPILOT_CLI: Final = "copilot"
EXEC_TIMEOUT_SECONDS: Final = 600.0
_API_KEY_ENV: Final = "COPILOT_PROVIDER_API_KEY"


@dataclass(frozen=True, slots=True)
class McpServer:
    command: str
    args: tuple[str, ...]
    env: Mapping[str, str]


class _McpEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["local"] = "local"
    command: str
    args: tuple[str, ...]
    env: Mapping[str, str]
    tools: tuple[str, ...] = ("*",)


class _McpConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    mcpServers: Mapping[str, _McpEntry]


@dataclass(frozen=True, slots=True)
class CopilotHarness:
    home: Path
    gateway: str
    setup: ModelSetup
    limiter: RateLimiter
    cli: str = COPILOT_CLI
    timeout_seconds: float = EXEC_TIMEOUT_SECONDS

    @property
    def copilot_home(self) -> Path:
        return self.home / ".copilot"

    @step("Create a workspace folder holding the test's files")
    def new_workspace(self, files: Mapping[str, str]) -> Path:
        workspace: Final = Path(tempfile.mkdtemp(prefix="workspace-", dir=self.home)).resolve()
        for name, content in files.items():
            _ = (workspace / name).write_text(content)
        return workspace

    @step("Give Copilot the {name} MCP server")
    def add_mcp_server(self, name: str, server: McpServer) -> None:
        path: Final = self.copilot_home / "mcp-config.json"
        existing: Final[Mapping[str, _McpEntry]] = (
            _McpConfig.model_validate_json(path.read_text()).mcpServers if path.exists() else MappingProxyType({})
        )
        entry: Final = _McpEntry(command=server.command, args=server.args, env=server.env)
        _ = path.write_text(_McpConfig(mcpServers={**existing, name: entry}).model_dump_json())

    @step('Run Copilot CLI on {self.setup.model} through the proxy with the prompt "{prompt}"')
    def exec(self, prompt: str, *, cwd: Path, flags: tuple[str, ...] = ()) -> CopilotRun:
        return self._run((*flags, "-p", prompt), cwd)

    @step('Resume Copilot CLI session {session_id} on {self.setup.model} through the proxy with the prompt "{prompt}"')
    def resume(self, session_id: str, prompt: str, *, cwd: Path, flags: tuple[str, ...] = ()) -> CopilotRun:
        return self._run((*flags, f"--resume={session_id}", "-p", prompt), cwd)

    def _env(self) -> Mapping[str, str]:
        return locked_down_env(home=self.home, overrides=gateway_env(self.gateway, self.setup, self.copilot_home))

    def _run(self, args: tuple[str, ...], cwd: Path) -> CopilotRun:
        _ = self.limiter.acquire(self.setup.rate_bucket)
        completed: Final = run_in_own_process_group(
            (self.cli, *BASE_FLAGS, *args), cwd=cwd, env=self._env(), timeout_seconds=self.timeout_seconds
        )
        return copilot_run(exit_code=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)


def run_in_own_process_group(
    command: tuple[str, ...], *, cwd: Path, env: Mapping[str, str], timeout_seconds: float
) -> subprocess.CompletedProcess[str]:
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
        except BaseException:
            _kill_group(process)
            raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _kill_group(process: subprocess.Popen[str]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    _ = process.wait()


BASE_FLAGS: Final = (
    "--output-format=json",
    "--allow-all",
    "--no-ask-user",
    "--no-auto-update",
    f"--secret-env-vars={_API_KEY_ENV}",
)


def gateway_env(gateway: str, setup: ModelSetup, copilot_home: Path) -> Mapping[str, str]:
    return MappingProxyType(
        {
            "COPILOT_HOME": str(copilot_home),
            "COPILOT_OFFLINE": "true",
            "COPILOT_AUTO_UPDATE": "false",
            "COPILOT_DISABLE_LOGIN_SHELL_ENV": "1",
            "NO_COLOR": "1",
            **_provider_env(gateway, setup.wire),
            _API_KEY_ENV: setup.api_key,
            "COPILOT_MODEL": setup.model,
            "COPILOT_PROVIDER_MODEL_ID": setup.real_model_name,
            "COPILOT_PROVIDER_VISION": "true",
        }
    )


def _provider_env(gateway: str, wire: Wire) -> Mapping[str, str]:
    match wire:
        case "chat":
            return MappingProxyType(
                {
                    "COPILOT_PROVIDER_TYPE": "openai",
                    "COPILOT_PROVIDER_WIRE_API": "completions",
                    "COPILOT_PROVIDER_BASE_URL": f"{gateway}/v1",
                }
            )
        case "messages":
            return MappingProxyType({"COPILOT_PROVIDER_TYPE": "anthropic", "COPILOT_PROVIDER_BASE_URL": gateway})


@step("Give Copilot CLI a fresh empty home whose provider settings send every request to the proxy")
@contextmanager
def copilot_harness(*, gateway: str, setup: ModelSetup, limiter: RateLimiter) -> Generator[CopilotHarness]:
    with isolated_home("copilot-cli-home-") as home:
        harness: Final = CopilotHarness(home=home, gateway=gateway, setup=setup, limiter=limiter)
        harness.copilot_home.mkdir()
        yield harness
