from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

from cli_harness.lockdown import isolated_home, locked_down_env
from cli_harness.rate_limiter import RateBucket, RateLimiter
from codex.rollout import (
    Compaction,
    Subagent,
    rollout_compactions,
    rollout_parent_thread,
    rollout_subagent,
    rollout_turn_models,
)
from codex.run import CodexRun, codex_run
from e2e_metadata import step
from pydantic import BaseModel, ConfigDict

CODEX_CLI: Final = "codex"
EXEC_TIMEOUT_SECONDS: Final = 600.0
_API_KEY_ENV: Final = "LITELLM_API_KEY"
_PROVIDER: Final = "litellm"
_CONFIG_TOML: Final = """\
model_provider = "{provider}"
approval_policy = "never"
sandbox_mode = "workspace-write"
check_for_update_on_startup = false

[analytics]
enabled = false

[model_providers.{provider}]
name = "LiteLLM"
base_url = "{gateway}/v1"
env_key = "{api_key_env}"
wire_api = "responses"
model_catalog_url = "{gateway}/v1/models"
"""


type CodexCatalog = Literal["gateway", "openai", "amazon-bedrock", "amazon-bedrock-runtime"]


class _CatalogTier(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str


class _CatalogModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    slug: str
    service_tiers: tuple[_CatalogTier, ...] = ()
    tool_mode: str | None = None


class _Catalog(BaseModel):
    model_config = ConfigDict(frozen=True)

    models: tuple[_CatalogModel, ...]


@dataclass(frozen=True, slots=True)
class McpServer:
    command: str
    args: tuple[str, ...]
    env: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class CodexHarness:
    home: Path
    api_key: str = field(repr=False)
    rate_bucket: RateBucket
    limiter: RateLimiter
    cli: str = CODEX_CLI
    timeout_seconds: float = EXEC_TIMEOUT_SECONDS

    @property
    def codex_home(self) -> Path:
        return self.home / ".codex"

    @step('Run Codex on {model} through the proxy with the flags {flags} and the prompt "{prompt}"')
    def exec_with_flags(self, prompt: str, *, model: str, cwd: Path, flags: tuple[str, ...]) -> CodexRun:
        return self._run(("exec",), (*flags, "--model", model, "--", prompt), cwd)

    @step("Create a workspace folder holding the test's files")
    def new_workspace(self, files: Mapping[str, str]) -> Path:
        workspace: Final = Path(tempfile.mkdtemp(prefix="workspace-", dir=self.home)).resolve()
        for name, content in files.items():
            _ = (workspace / name).write_text(content)
        return workspace

    @step("Give Codex the {name} MCP server")
    def add_mcp_server(self, name: str, server: McpServer) -> None:
        with (self.codex_home / "config.toml").open("a") as config:
            _ = config.write(_mcp_server_table(name, server))

    @step('Run Codex on {model} through the proxy with the prompt "{prompt}"')
    def exec(
        self,
        prompt: str,
        *,
        model: str,
        cwd: Path,
        compact_after_tokens: int | None = None,
        enable: tuple[str, ...] = (),
        disable: tuple[str, ...] = (),
        fast: bool = False,
    ) -> CodexRun:
        return self._run(
            ("exec",),
            (
                *_compaction_flags(compact_after_tokens),
                *_feature_flags(enable=enable, disable=disable),
                *_fast_mode_flags(fast),
                "--model",
                model,
                "--",
                prompt,
            ),
            cwd,
        )

    @step('Resume Codex thread {thread_id} on {model} through the proxy with the prompt "{prompt}"')
    def resume(
        self,
        thread_id: str,
        prompt: str,
        *,
        model: str,
        cwd: Path,
        compact_after_tokens: int | None = None,
        flags: tuple[str, ...] = (),
    ) -> CodexRun:
        return self._run(
            ("exec", "resume"),
            (*_compaction_flags(compact_after_tokens), *flags, "--model", model, "--", thread_id, prompt),
            cwd,
        )

    def compactions(self, thread_id: str) -> tuple[Compaction, ...]:
        return tuple(chain.from_iterable(rollout_compactions(rollout) for rollout in self._rollouts(thread_id)))

    def turn_models(self, thread_id: str) -> tuple[str, ...]:
        return tuple(chain.from_iterable(rollout_turn_models(rollout) for rollout in self._rollouts(thread_id)))

    def _rollouts(self, thread_id: str) -> tuple[str, ...]:
        paths: Final = sorted(self.codex_home.glob(f"sessions/**/rollout-*-{thread_id}.jsonl"))
        return tuple(path.read_text() for path in paths)

    def subagents(self, thread_id: str) -> tuple[Subagent, ...]:
        rollouts: Final = tuple(
            path.read_text() for path in sorted(self.codex_home.glob("sessions/**/rollout-*.jsonl"))
        )
        return tuple(rollout_subagent(rollout) for rollout in rollouts if rollout_parent_thread(rollout) == thread_id)

    @step("Read the service tiers Codex's catalog from the gateway offers each model")
    def service_tiers(self) -> Mapping[str, frozenset[str]]:
        return MappingProxyType(
            {
                model.slug: frozenset(tier.id for tier in model.service_tiers)
                for model in self._catalog("gateway").models
            }
        )

    @step("Read the tool mode the {source} catalog gives each model in Codex")
    def tool_modes(self, source: CodexCatalog = "gateway") -> Mapping[str, str | None]:
        return MappingProxyType({model.slug: model.tool_mode for model in self._catalog(source).models})

    def _catalog(self, source: CodexCatalog) -> _Catalog:
        completed: Final = subprocess.run(
            (self.cli, *_catalog_args(source)),
            cwd=self.home,
            env=self._env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=True,
        )
        return _Catalog.model_validate_json(completed.stdout)

    def _env(self) -> Mapping[str, str]:
        return locked_down_env(
            home=self.home, overrides={"CODEX_HOME": str(self.codex_home), _API_KEY_ENV: self.api_key}
        )

    def _run(self, subcommand: tuple[str, ...], args: tuple[str, ...], cwd: Path) -> CodexRun:
        _ = self.limiter.acquire(self.rate_bucket)
        completed: Final = subprocess.run(
            (self.cli, *subcommand, "--json", "--skip-git-repo-check", *args),
            cwd=cwd,
            env=self._env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        return codex_run(exit_code=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)


def _mcp_server_table(name: str, server: McpServer) -> str:
    env: Final = ", ".join(f"{json.dumps(key)} = {json.dumps(value)}" for key, value in server.env.items())
    return (
        f"\n[mcp_servers.{json.dumps(name)}]\n"
        f"command = {json.dumps(server.command)}\n"
        f"args = {json.dumps(server.args)}\n"
        f"env = {{ {env} }}\n"
        'default_tools_approval_mode = "approve"\n'
        "required = true\n"
    )


def _feature_flags(*, enable: tuple[str, ...], disable: tuple[str, ...]) -> tuple[str, ...]:
    return (
        *chain.from_iterable(("--enable", feature) for feature in enable),
        *chain.from_iterable(("--disable", feature) for feature in disable),
    )


def _catalog_args(catalog: CodexCatalog) -> tuple[str, ...]:
    match catalog:
        case "gateway":
            return ("debug", "models")
        case "openai":
            return ("debug", "models", "--bundled")
        case "amazon-bedrock" | "amazon-bedrock-runtime":
            return ("--config", f'model_provider="{catalog}"', "debug", "models")


def _compaction_flags(after_tokens: int | None) -> tuple[str, ...]:
    match after_tokens:
        case None:
            return ()
        case int():
            return (
                "--config",
                f'model_providers.{_PROVIDER}.capabilities.remote_compaction="v2"',
                "--config",
                'model_auto_compact_token_limit_scope="body_after_prefix"',
                "--config",
                f"model_auto_compact_token_limit={after_tokens}",
            )


def _fast_mode_flags(fast: bool) -> tuple[str, ...]:
    return ("--config", 'service_tier="priority"') if fast else ()


@step("Give Codex a fresh empty home whose config sends every request to the proxy")
@contextmanager
def codex_harness(
    *, gateway: str, api_key: str, rate_bucket: RateBucket, limiter: RateLimiter
) -> Generator[CodexHarness]:
    with isolated_home("codex-cli-home-") as home:
        harness: Final = CodexHarness(home=home, api_key=api_key, rate_bucket=rate_bucket, limiter=limiter)
        harness.codex_home.mkdir()
        _ = (harness.codex_home / "config.toml").write_text(
            _CONFIG_TOML.format(provider=_PROVIDER, gateway=gateway, api_key_env=_API_KEY_ENV)
        )
        yield harness
