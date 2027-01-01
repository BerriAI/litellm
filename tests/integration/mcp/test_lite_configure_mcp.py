import asyncio
import json
import os
import shlex
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import httpx
import pytest
import tomlkit
from integration._support.client import Gateway, Scenario
from integration._support.mcp import echo_tool, register_mcp, scripted_peer
from integration._support.mcp_grants import grant
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter
from tomlkit.items import Table

from litellm.proxy._types import LiteLLM_UserTable
from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

_REPOSITORY: Final = Path(__file__).resolve().parents[3]
_CODEX_VERSION: Final = "codex-cli 0.177.4"
_DEFAULT_SALT: Final = "-".join(("sk", "integration", "salt"))


class ClaudeEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["http"]
    url: str
    headers: dict[str, str] | None = None
    headersHelper: str | None = None


class CodexEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str
    http_headers: dict[str, str] | None = None
    http_headers_helper: str | None = None
    env_http_headers: dict[str, str] | None = None


_CLAUDE_SERVERS: Final = TypeAdapter(dict[str, ClaudeEntry])
_CODEX_SERVERS: Final = TypeAdapter(dict[str, CodexEntry])
_HEADERS: Final = TypeAdapter(dict[str, str])


def _executable(path: Path, script: str) -> None:
    path.write_text(f"#!/bin/sh\n{script}\n")
    path.chmod(0o700)


@dataclass(frozen=True, slots=True)
class Workstation:
    """A user's machine: a home with Claude Code and Codex config directories, and `lite` and `codex` on PATH."""

    home: Path
    environment: Mapping[str, str]

    @property
    def claude_file(self) -> Path:
        return self.home / "claude" / ".claude.json"

    @property
    def codex_file(self) -> Path:
        return self.home / "codex" / "config.toml"

    def run(self, *command: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(command, env=dict(self.environment), capture_output=True, text=True, timeout=120)

    def lite(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return self.run(str(self.home / "bin" / "lite"), *arguments)

    def log_in(self, gateway_url: str, token: str, user_id: str) -> None:
        directory: Final = self.home / ".litellm"
        directory.mkdir(mode=0o700, exist_ok=True)
        record: Final = directory / "token.json"
        record.write_text(
            json.dumps({"base_url": gateway_url, "key": token, "user_id": user_id, "timestamp": time.time()})
        )
        record.chmod(0o600)

    def set_claude_server(self, name: str, entry: Mapping[str, str]) -> None:
        settings: Final = json.loads(self.claude_file.read_text())
        self.claude_file.write_text(json.dumps({**settings, "mcpServers": {**settings["mcpServers"], name: entry}}))

    def set_codex_server(self, name: str, entry: Mapping[str, str]) -> None:
        document: Final = tomlkit.parse(self.codex_file.read_text())
        servers: Final = document["mcp_servers"]
        assert isinstance(servers, Table)
        servers[name] = dict(entry)
        self.codex_file.write_text(tomlkit.dumps(document))

    def claude_servers(self) -> dict[str, ClaudeEntry]:
        return _CLAUDE_SERVERS.validate_python(json.loads(self.claude_file.read_text())["mcpServers"])

    def codex_servers(self) -> dict[str, CodexEntry]:
        return _CODEX_SERVERS.validate_python(tomlkit.parse(self.codex_file.read_text()).unwrap()["mcp_servers"])

    def helper_headers(self, command: str) -> dict[str, str]:
        printed: Final = self.run("sh", "-c", command)
        assert printed.returncode == 0, printed.stderr
        return _HEADERS.validate_json(printed.stdout)


def _workstation(home: Path) -> Workstation:
    for directory in ("bin", "claude", "codex"):
        (home / directory).mkdir(parents=True)
    _executable(
        home / "bin" / "lite",
        f"exec {shlex.quote(sys.executable)} -P -c 'from litellm.cli.main import cli; cli()' \"$@\"",
    )
    _executable(home / "bin" / "codex", f'echo "{_CODEX_VERSION}"')
    return Workstation(
        home,
        {
            "PATH": os.pathsep.join((str(home / "bin"), os.environ["PATH"])),
            "HOME": str(home),
            "CLAUDE_CONFIG_DIR": str(home / "claude"),
            "CODEX_HOME": str(home / "codex"),
            "PYTHONPATH": str(_REPOSITORY),
            "PYTHON_DOTENV_DISABLED": "1",
            "LITELLM_CLI_DISABLE_KEYRING": "1",
            "PYTHON_KEYRING_BACKEND": "keyring.backends.null.Keyring",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        },
    )


def _gateway_url(gateway: Gateway) -> str:
    return str(gateway.client.base_url).rstrip("/")


def _team_login(scenario: Scenario, **team: JsonValue) -> tuple[str, str]:
    """A user on a new team and the session token `lite login` would store for them."""
    user_id: Final = scenario.user(user_role="internal_user")
    team_id: Final = scenario.team(members_with_roles=[{"role": "user", "user_id": user_id}], **team)
    session_token: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        user_info=LiteLLM_UserTable(user_id=user_id, user_role="internal_user", teams=[team_id], models=[]),
        team_id=team_id,
        team_alias="cli-team",
    )
    return user_id, session_token


def _tools_served_at(url: str, headers: Mapping[str, str]) -> frozenset[str]:
    """MCP `initialize` then `tools/list` against a written entry, the way a coding tool connects to it."""

    async def connect() -> frozenset[str]:
        async with (
            httpx.AsyncClient(headers=dict(headers), timeout=30, trust_env=False) as http,
            streamable_http_client(url, http_client=http) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            return frozenset(tool.name for tool in (await session.list_tools()).tools)

    return asyncio.run(connect())


def test_a_virtual_key_writes_static_entries_that_connect_to_the_servers_the_key_can_reach(
    gateway: Gateway, tmp_path: Path
) -> None:
    tool: Final = "echo" + uuid.uuid4().hex[:8]
    with scripted_peer(echo_tool(tool)) as reachable, scripted_peer(echo_tool("hidden")) as hidden:
        with gateway.scenario() as scenario:
            granted_alias: Final = "cfg" + uuid.uuid4().hex[:8]
            denied_alias: Final = "off" + uuid.uuid4().hex[:8]
            granted: Final = register_mcp(scenario, reachable, granted_alias)
            denied: Final = register_mcp(scenario, hidden, denied_alias)
            caller: Final = grant(scenario, "key", (granted,), (granted, denied))
            workstation: Final = _workstation(tmp_path)

            configured: Final = workstation.lite(
                "configure", "mcp", "--api-key", caller.key, "--gateway-url", _gateway_url(gateway)
            )

            assert configured.returncode == 0, configured.stdout + configured.stderr
            claude: Final = workstation.claude_servers()
            codex: Final = workstation.codex_servers()
            assert denied_alias not in claude and denied_alias not in codex
            claude_headers: Final = claude[granted_alias].headers
            codex_headers: Final = codex[granted_alias].http_headers
            assert claude_headers is not None and codex_headers is not None
            assert f"{granted_alias}-{tool}" in _tools_served_at(claude[granted_alias].url, claude_headers)
            assert f"{granted_alias}-{tool}" in _tools_served_at(codex[granted_alias].url, codex_headers)


def test_a_stored_login_writes_helper_entries_whose_printed_header_connects_to_the_team_server(
    gateway: Gateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", _DEFAULT_SALT))
    tool: Final = "echo" + uuid.uuid4().hex[:8]
    with scripted_peer(echo_tool(tool)) as peer, gateway.scenario() as scenario:
        alias: Final = "cfg" + uuid.uuid4().hex[:8]
        server: Final = register_mcp(scenario, peer, alias)
        user_id, session_token = _team_login(scenario, object_permission={"mcp_servers": [server]})
        workstation: Final = _workstation(tmp_path)
        workstation.log_in(_gateway_url(gateway), session_token, user_id)

        configured: Final = workstation.lite("configure", "mcp")

        assert configured.returncode == 0, configured.stdout + configured.stderr
        assert session_token not in workstation.claude_file.read_text()
        assert session_token not in workstation.codex_file.read_text()
        claude: Final = workstation.claude_servers()[alias]
        codex: Final = workstation.codex_servers()[alias]
        assert claude.headers is None and codex.http_headers is None
        assert claude.headersHelper is not None and codex.http_headers_helper is not None
        assert f"{alias}-{tool}" in _tools_served_at(claude.url, workstation.helper_headers(claude.headersHelper))
        assert f"{alias}-{tool}" in _tools_served_at(codex.url, workstation.helper_headers(codex.http_headers_helper))


def test_a_server_open_to_every_key_is_written_and_connects_for_callers_with_no_grant_of_their_own(
    gateway: Gateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", _DEFAULT_SALT))
    tool: Final = "echo" + uuid.uuid4().hex[:8]
    with scripted_peer(echo_tool(tool)) as open_peer, scripted_peer(echo_tool("hidden")) as hidden:
        with gateway.scenario() as scenario:
            open_alias: Final = "all" + uuid.uuid4().hex[:8]
            closed_alias: Final = "off" + uuid.uuid4().hex[:8]
            register_mcp(scenario, open_peer, open_alias, allow_all_keys=True)
            register_mcp(scenario, hidden, closed_alias)
            user_id, session_token = _team_login(scenario)
            with_key: Final = _workstation(tmp_path / "key")
            with_login: Final = _workstation(tmp_path / "login")
            with_login.log_in(_gateway_url(gateway), session_token, user_id)

            configured: Final = (
                with_key.lite("configure", "mcp", "--api-key", scenario.key(), "--gateway-url", _gateway_url(gateway)),
                with_login.lite("configure", "mcp"),
            )

            assert [ran.returncode for ran in configured] == [0, 0], [ran.stdout + ran.stderr for ran in configured]
            for workstation in (with_key, with_login):
                claude = workstation.claude_servers()
                codex = workstation.codex_servers()
                assert closed_alias not in claude and closed_alias not in codex
                claude_headers = claude[open_alias].headers or workstation.helper_headers(
                    claude[open_alias].headersHelper or ""
                )
                codex_headers = codex[open_alias].http_headers or workstation.helper_headers(
                    codex[open_alias].http_headers_helper or ""
                )
                assert f"{open_alias}-{tool}" in _tools_served_at(claude[open_alias].url, claude_headers)
                assert f"{open_alias}-{tool}" in _tools_served_at(codex[open_alias].url, codex_headers)


def test_a_rerun_after_lite_login_keeps_the_users_own_key_and_helper_entries_and_adds_the_team_server(
    gateway: Gateway, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", os.environ.get("LITELLM_SALT_KEY", _DEFAULT_SALT))
    tool: Final = "echo" + uuid.uuid4().hex[:8]
    with (
        scripted_peer(echo_tool(tool)) as open_peer,
        scripted_peer(echo_tool(tool)) as own_peer,
        scripted_peer(echo_tool(tool)) as team_peer,
        gateway.scenario() as scenario,
    ):
        open_alias: Final = "all" + uuid.uuid4().hex[:8]
        own_alias: Final = "own" + uuid.uuid4().hex[:8]
        team_alias: Final = "cfg" + uuid.uuid4().hex[:8]
        register_mcp(scenario, open_peer, open_alias, allow_all_keys=True)
        register_mcp(scenario, own_peer, own_alias, allow_all_keys=True)
        team_server: Final = register_mcp(scenario, team_peer, team_alias)
        user_id, session_token = _team_login(scenario, object_permission={"mcp_servers": [team_server]})
        long_lived: Final = scenario.key()
        workstation: Final = _workstation(tmp_path)
        first: Final = workstation.lite(
            "configure", "mcp", "--api-key", long_lived, "--gateway-url", _gateway_url(gateway)
        )
        assert first.returncode == 0, first.stdout + first.stderr
        static: Final = {"x-litellm-api-key": f"Bearer {long_lived}"}
        own_helper: Final = workstation.home / "bin" / "my-vault-helper"
        _executable(own_helper, f"printf '%s' {shlex.quote(json.dumps(static))}")
        own_url: Final = workstation.claude_servers()[own_alias].url
        workstation.set_claude_server(own_alias, {"type": "http", "url": own_url, "headersHelper": str(own_helper)})
        workstation.set_codex_server(own_alias, {"url": own_url, "http_headers_helper": str(own_helper)})
        workstation.log_in(_gateway_url(gateway), session_token, user_id)

        rerun: Final = workstation.lite("configure", "mcp")

        assert rerun.returncode == 0, rerun.stdout + rerun.stderr
        assert rerun.stdout.count(f"since your entry holds a static key: {open_alias}.") == 2, rerun.stdout
        assert rerun.stdout.count(f"since your entry runs its own headers helper: {own_alias}.") == 2, rerun.stdout
        claude: Final = workstation.claude_servers()
        codex: Final = workstation.codex_servers()
        assert (claude[open_alias].headers, claude[open_alias].headersHelper) == (static, None)
        assert (codex[open_alias].http_headers, codex[open_alias].http_headers_helper) == (static, None)
        assert (claude[own_alias].headers, claude[own_alias].headersHelper) == (None, str(own_helper))
        assert (codex[own_alias].http_headers, codex[own_alias].http_headers_helper) == (None, str(own_helper))
        for alias, headers in ((open_alias, static), (own_alias, workstation.helper_headers(str(own_helper)))):
            assert f"{alias}-{tool}" in _tools_served_at(claude[alias].url, headers)
            assert f"{alias}-{tool}" in _tools_served_at(codex[alias].url, headers)
        claude_helper: Final = claude[team_alias].headersHelper
        codex_helper: Final = codex[team_alias].http_headers_helper
        assert claude_helper is not None and codex_helper is not None
        for url, helper in ((claude[team_alias].url, claude_helper), (codex[team_alias].url, codex_helper)):
            assert f"{team_alias}-{tool}" in _tools_served_at(url, workstation.helper_headers(helper))


def test_a_rerun_refuses_a_codex_file_it_would_drop_another_server_from_and_leaves_it_as_it_was(
    gateway: Gateway, tmp_path: Path
) -> None:
    tool: Final = "echo" + uuid.uuid4().hex[:8]
    with scripted_peer(echo_tool(tool)) as peer, gateway.scenario() as scenario:
        alias: Final = "cfg" + uuid.uuid4().hex[:8]
        server: Final = register_mcp(scenario, peer, alias)
        caller: Final = grant(scenario, "key", (server,), (server,))
        workstation: Final = _workstation(tmp_path)
        split_around_another_server: Final = (
            f'[mcp_servers.{alias}]\nurl = "{_gateway_url(gateway)}/{alias}/mcp"\n\n'
            '[tui]\ntheme = "dark"\n\n'
            '[mcp_servers.local]\ncommand = "local-mcp"\n\n'
            f'[mcp_servers.{alias}.tools.{tool}]\napproval_mode = "approve"\n'
        )
        workstation.codex_file.write_text(split_around_another_server)

        rerun: Final = workstation.lite(
            "configure", "mcp", "--api-key", caller.key, "--gateway-url", _gateway_url(gateway)
        )

        kept: Final = tomlkit.parse(workstation.codex_file.read_text()).unwrap()["mcp_servers"]
        assert sorted(kept) == sorted((alias, "local")), rerun.stdout + rerun.stderr
        assert workstation.codex_file.read_text() == split_around_another_server
        assert rerun.returncode != 0 and "sub-tables right below it" in rerun.stderr, rerun.stdout + rerun.stderr
        assert not workstation.claude_file.exists()


def test_a_server_the_gateway_lists_under_a_provider_pass_through_name_gets_no_entry(
    gateway: Gateway, tmp_path: Path
) -> None:
    with (
        scripted_peer(echo_tool("shadowed")) as shadowed,
        scripted_peer(echo_tool("reached")) as reached,
        gateway.scenario() as scenario,
    ):
        alias: Final = "cfg" + uuid.uuid4().hex[:8]
        servers: Final = (register_mcp(scenario, shadowed, "openai"), register_mcp(scenario, reached, alias))
        caller: Final = grant(scenario, "key", servers, servers)
        workstation: Final = _workstation(tmp_path)

        configured: Final = workstation.lite(
            "configure", "mcp", "--api-key", caller.key, "--gateway-url", _gateway_url(gateway)
        )

        assert configured.returncode == 0, configured.stdout + configured.stderr
        assert "Skipped openai, since the gateway serves another of its APIs at that URL." in configured.stdout
        claude: Final = workstation.claude_servers()
        assert list(claude) == [alias] and list(workstation.codex_servers()) == [alias]
        headers: Final = claude[alias].headers
        assert headers is not None
        assert f"{alias}-reached" in _tools_served_at(claude[alias].url, headers)


def _headers_codex_sends(entry: CodexEntry, environment: Mapping[str, str]) -> dict[str, str]:
    """Codex adds `env_http_headers` after `http_headers`, so a name in both takes the environment's value
    (codex-rs `rmcp-client/src/utils.rs`, read at codex-cli 0.180.0 on 2026-12-27)."""
    from_environment: Final = {
        name: environment[variable]
        for name, variable in (entry.env_http_headers or {}).items()
        if variable in environment
    }
    return {**(entry.http_headers or {}), **from_environment}


def test_a_key_rerun_connects_codex_with_the_new_key_when_the_entry_read_its_key_from_the_environment(
    gateway: Gateway, tmp_path: Path
) -> None:
    tool: Final = "echo" + uuid.uuid4().hex[:8]
    with scripted_peer(echo_tool(tool)) as peer, gateway.scenario() as scenario:
        alias: Final = "cfg" + uuid.uuid4().hex[:8]
        server: Final = register_mcp(scenario, peer, alias)
        new_key: Final = grant(scenario, "key", (server,), (server,)).key
        old_key_with_no_grant: Final = scenario.key()
        workstation: Final = _workstation(tmp_path)
        url: Final = f"{_gateway_url(gateway)}/{alias}/mcp"
        workstation.codex_file.write_text(
            f'[mcp_servers.{alias}]\nurl = "{url}"\nenv_http_headers = {{ x-litellm-api-key = "GATEWAY_KEY" }}\n'
        )

        rerun: Final = workstation.lite(
            "configure", "mcp", "--api-key", new_key, "--gateway-url", _gateway_url(gateway)
        )

        assert rerun.returncode == 0, rerun.stdout + rerun.stderr
        assert f"refreshed: {alias}" in rerun.stdout
        sent: Final = _headers_codex_sends(
            workstation.codex_servers()[alias], {"GATEWAY_KEY": f"Bearer {old_key_with_no_grant}"}
        )
        assert sent == {"x-litellm-api-key": f"Bearer {new_key}"}
        assert f"{alias}-{tool}" in _tools_served_at(url, sent)
