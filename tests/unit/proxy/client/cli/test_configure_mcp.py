import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import dropwhile, islice, takewhile
from pathlib import Path
from typing import Final

import click
import pytest
import requests
import responses
import tomlkit
from click.testing import CliRunner
from fastapi import FastAPI
from starlette.routing import BaseRoute, Match, compile_path

from litellm.litellm_core_utils.cli_token_utils import CliTokenRecord, save_cli_token
from litellm.proxy.client.cli.commands.claude_settings import (
    ApiKeyHelper,
    ClaudeSettingsError,
    lite_api_key_helper,
)
from litellm.proxy.client.cli.commands.codex_settings import CodexSettingsError
from litellm.proxy.client.cli.commands.configure_mcp import codex_login_refusal, configure_mcp_servers
from litellm.proxy.client.cli.commands.configure_profiles import setup_locks
from litellm.proxy._lazy_features import register_all_features
from litellm.proxy.client.cli.main import cli
from litellm.proxy.control_plane.proxy.allowlist import DataplaneRoute, load_route_table
from tests.unit.litellm_core_utils.fake_secret_vault import FakeSecretVault

GATEWAY: Final = "https://gateway.example.com"
VIRTUAL_KEY: Final = "virtual-key-under-test"
ROTATED_KEY: Final = "rotated-key-under-test"
LOGIN_KEY: Final = "login-session-key-under-test"
HEADER: Final = "x-litellm-api-key"
LITE: Final = "/opt/tools/lite"


@dataclass(frozen=True)
class _Answer:
    status_code: int
    body: object = None

    def json(self) -> object:
        return self.body


@dataclass(frozen=True)
class _Gateway:
    """The proxy's `GET /v1/mcp/server`, answering every caller with the same rows and recording who asked."""

    answer: _Answer
    asked: list[tuple[str, str]] = field(default_factory=list)

    def __call__(self, url: str, *, headers: dict[str, str], timeout: float) -> _Answer:
        self.asked.append((url, headers["Authorization"]))
        return self.answer


def _serving(*names: str) -> _Gateway:
    return _Gateway(_Answer(200, [{"server_name": name, "alias": name} for name in names]))


@dataclass(frozen=True)
class _Tools:
    claude: Path
    codex: Path

    def claude_servers(self) -> dict[str, object]:
        return json.loads(self.claude.read_text())["mcpServers"]

    def codex_servers(self) -> dict[str, object]:
        return tomlkit.parse(self.codex.read_text()).unwrap()["mcp_servers"]


@pytest.fixture
def tools(tmp_path: Path, fake_codex_version: Callable[[str | None, int], Path]) -> _Tools:
    """Claude Code known by its config directory and Codex by a `codex` on PATH new enough for every entry."""
    (tmp_path / ".claude").mkdir()
    fake_codex_version("codex-cli 0.149.0\n", 0)
    return _Tools(tmp_path / ".claude" / ".claude.json", tmp_path / ".codex" / "config.toml")


def _lite_helper(gateway: str) -> ApiKeyHelper:
    return ApiKeyHelper(f"{LITE} --base-url {gateway} auth print-token")


def _context(**connection: object) -> click.Context:
    return click.Context(click.Command("mcp"), obj={"base_url": GATEWAY, "base_url_explicit": True, **connection})


def _logged_in(gateway: str = GATEWAY) -> FakeSecretVault:
    vault: Final = FakeSecretVault()
    save_cli_token(CliTokenRecord(base_url=gateway, key=LOGIN_KEY, user_id="u-1", timestamp=1.0), vault=vault)
    return vault


def _codex_with_helpers() -> str | None:
    return "codex-cli 0.149.0\n"


def _codex_with_wide_names() -> str | None:
    return "codex-cli 0.152.0\n"


def _login_readable() -> str | None:
    return None


def _static(name: str) -> dict[str, object]:
    return {"type": "http", "url": f"{GATEWAY}/{name}/mcp", "headers": {HEADER: f"Bearer {VIRTUAL_KEY}"}}


def test_a_virtual_key_lands_as_a_static_header_on_every_server_the_gateway_lists_for_it(tools: _Tools) -> None:
    gateway: Final = _serving("github", "jira")

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=gateway,
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert gateway.asked == [(f"{GATEWAY}/v1/mcp/server", f"Bearer {VIRTUAL_KEY}")]
    assert tools.claude_servers() == {"github": _static("github"), "jira": _static("jira")}
    assert tools.codex_servers() == {
        name: {"url": f"{GATEWAY}/{name}/mcp", "http_headers": {HEADER: f"Bearer {VIRTUAL_KEY}"}}
        for name in ("github", "jira")
    }


def test_a_stored_login_writes_a_command_that_prints_the_header_and_no_key_material(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    gateway: Final = _serving("github")

    configure_mcp_servers(
        _context(base_url="http://localhost:4000", base_url_explicit=False),
        _logged_in(),
        get=gateway,
        helper=_lite_helper,
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    command: Final = f"{LITE} --base-url {GATEWAY} auth print-token --mcp-headers"
    assert gateway.asked == [(f"{GATEWAY}/v1/mcp/server", f"Bearer {LOGIN_KEY}")]
    assert tools.claude_servers() == {
        "github": {"type": "http", "url": f"{GATEWAY}/github/mcp", "headersHelper": command}
    }
    assert tools.codex_servers() == {"github": {"url": f"{GATEWAY}/github/mcp", "http_headers_helper": command}}
    assert LOGIN_KEY not in tools.claude.read_text() and LOGIN_KEY not in tools.codex.read_text()
    assert "No key was written" in capsys.readouterr().out


def test_a_login_key_the_cli_resolved_for_another_command_is_never_written_statically(tools: _Tools) -> None:
    configure_mcp_servers(
        _context(api_key=LOGIN_KEY, api_key_from_token_file=True),
        _logged_in(),
        get=_serving("github"),
        helper=_lite_helper,
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert LOGIN_KEY not in tools.claude.read_text() and LOGIN_KEY not in tools.codex.read_text()
    assert "headersHelper" in tools.claude.read_text() and "http_headers_helper" in tools.codex.read_text()


def test_a_rerun_leaves_both_files_exactly_as_the_first_run_wrote_them(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github", "jira"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )
    first: Final = (tools.claude.read_bytes(), tools.codex.read_bytes())
    capsys.readouterr()

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github", "jira"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert (tools.claude.read_bytes(), tools.codex.read_bytes()) == first
    assert capsys.readouterr().out.count("refreshed: github, jira") == 2


def test_a_rerun_adds_a_server_granted_since_and_moves_its_own_entries_to_the_new_credential(tools: _Tools) -> None:
    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    configure_mcp_servers(
        _context(api_key=ROTATED_KEY),
        FakeSecretVault(),
        get=_serving("github", "jira"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    rotated: Final = {HEADER: f"Bearer {ROTATED_KEY}"}
    assert tools.claude_servers() == {
        name: {"type": "http", "url": f"{GATEWAY}/{name}/mcp", "headers": rotated} for name in ("github", "jira")
    }
    assert tools.codex_servers() == {
        name: {"url": f"{GATEWAY}/{name}/mcp", "http_headers": rotated} for name in ("github", "jira")
    }


_BYOK: Final = {"x-mcp-github-authorization": "Bearer user-github-token"}


def test_a_key_refresh_keeps_the_users_own_settings_and_headers_and_drops_only_the_old_credential(
    tools: _Tools,
) -> None:
    url: Final = f"{GATEWAY}/github/mcp"
    stale: Final = {"X-LiteLLM-API-Key": f"Bearer {VIRTUAL_KEY}"}
    claude_entry: Final = {**_static("github"), "headers": {**stale, **_BYOK}, "timeout": 30}
    tools.claude.write_text(json.dumps({"mcpServers": {"github": claude_entry}}))
    tools.codex.parent.mkdir()
    tools.codex.write_text(
        f'[mcp_servers.github]\nurl = "{url}"\nenabled = false\ntool_timeout_sec = 99\n'
        f'http_headers = {{ "X-LiteLLM-API-Key" = "Bearer {VIRTUAL_KEY}", '
        f'x-mcp-github-authorization = "{_BYOK["x-mcp-github-authorization"]}" }}\n'
    )

    configure_mcp_servers(
        _context(api_key=ROTATED_KEY),
        FakeSecretVault(),
        get=_serving("github"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    headers: Final = {**_BYOK, HEADER: f"Bearer {ROTATED_KEY}"}
    assert tools.claude_servers() == {"github": {"type": "http", "url": url, "headers": headers, "timeout": 30}}
    assert tools.codex_servers() == {
        "github": {"url": url, "http_headers": headers, "enabled": False, "tool_timeout_sec": 99}
    }
    assert VIRTUAL_KEY not in tools.claude.read_text() and VIRTUAL_KEY not in tools.codex.read_text()


def _written_by_lite(platform: str, lite_path: str) -> str:
    helper: Final = lite_api_key_helper(GATEWAY, platform=platform, which=lambda _name: lite_path)
    assert helper is not None
    return f"{helper.command} --mcp-headers"


@pytest.mark.parametrize(
    ("platform", "old_lite"),
    [
        ("linux", "/old/venv/bin/lite"),
        ("darwin", "/Users/me/My Tools/bin/lite"),
        ("win32", r"C:\Users\me\AppData\Roaming\Python\Scripts\lite.exe"),
    ],
)
def test_a_login_refresh_keeps_the_users_own_settings_and_headers_and_replaces_only_the_old_helper(
    tools: _Tools, platform: str, old_lite: str
) -> None:
    url: Final = f"{GATEWAY}/github/mcp"
    old_helper: Final = _written_by_lite(platform, old_lite)
    claude_entry: Final = {"type": "http", "url": url, "headersHelper": old_helper, "headers": _BYOK, "timeout": 30}
    tools.claude.write_text(json.dumps({"mcpServers": {"github": claude_entry}}))
    tools.codex.parent.mkdir()
    tools.codex.write_text(
        f'[mcp_servers.github]\nurl = "{url}"\nenabled = false\ntool_timeout_sec = 99\n'
        f"http_headers_helper = {json.dumps(old_helper)}\n"
        f'http_headers = {{ x-mcp-github-authorization = "{_BYOK["x-mcp-github-authorization"]}" }}\n'
    )

    configure_mcp_servers(
        _context(base_url_explicit=False),
        _logged_in(),
        get=_serving("github"),
        helper=_lite_helper,
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    command: Final = f"{LITE} --base-url {GATEWAY} auth print-token --mcp-headers"
    assert tools.claude_servers() == {
        "github": {"type": "http", "url": url, "headersHelper": command, "headers": _BYOK, "timeout": 30}
    }
    assert tools.codex_servers() == {
        "github": {
            "url": url,
            "http_headers_helper": command,
            "http_headers": _BYOK,
            "enabled": False,
            "tool_timeout_sec": 99,
        }
    }


@pytest.mark.parametrize(
    ("claude_headers", "codex_credential"),
    [
        ({HEADER: f"Bearer {VIRTUAL_KEY}"}, f'http_headers = {{ {HEADER} = "Bearer {VIRTUAL_KEY}" }}'),
        ({"X-LiteLLM-API-Key": "Bearer ${GATEWAY_KEY}"}, 'env_http_headers = { "X-LiteLLM-API-Key" = "GATEWAY_KEY" }'),
    ],
)
def test_a_login_rerun_keeps_an_entry_holding_a_static_key_and_says_how_to_change_it(
    tools: _Tools, capsys: pytest.CaptureFixture[str], claude_headers: dict[str, str], codex_credential: str
) -> None:
    url: Final = f"{GATEWAY}/github/mcp"
    claude_entry: Final = {"type": "http", "url": url, "headers": {**claude_headers, **_BYOK}}
    tools.claude.write_text(json.dumps({"mcpServers": {"github": claude_entry}}))
    tools.codex.parent.mkdir()
    codex_entry: Final = f'[mcp_servers.github]\nurl = "{url}"\n{codex_credential}\n'
    tools.codex.write_text(codex_entry)

    configure_mcp_servers(
        _context(base_url_explicit=False),
        _logged_in(),
        get=_serving("github", "jira"),
        helper=_lite_helper,
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    command: Final = f"{LITE} --base-url {GATEWAY} auth print-token --mcp-headers"
    jira: Final = f"{GATEWAY}/jira/mcp"
    assert tools.claude_servers() == {
        "github": claude_entry,
        "jira": {"type": "http", "url": jira, "headersHelper": command},
    }
    assert tools.codex.read_text().startswith(codex_entry)
    assert tools.codex_servers()["jira"] == {"url": jira, "http_headers_helper": command}
    output: Final = capsys.readouterr().out
    kept: Final = (
        "since your entry holds a static key: github. Remove the entry, or rerun with --api-key and --gateway-url"
    )
    assert output.count(f"{kept}, to change it") == 1, output
    assert output.count(f"{kept} on Codex 0.149.0 or newer, to change it") == 1, output
    assert "refreshed" not in output


def test_a_login_run_names_the_gateway_flag_wherever_it_offers_a_key_run_since_a_key_run_never_reads_the_login(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    url: Final = f"{GATEWAY}/github/mcp"
    tools.claude.write_text(json.dumps({"mcpServers": {"github": _static("github")}}))
    tools.codex.parent.mkdir()
    static_header: Final = f'http_headers = {{ {HEADER} = "Bearer {VIRTUAL_KEY}" }}'
    tools.codex.write_text(f'[mcp_servers.github]\nurl = "{url}"\n{static_header}\n')
    unset: Final = "http://localhost:4000"
    login_run: Final = _serving("github")
    key_run: Final = _serving("github")

    configure_mcp_servers(
        _context(base_url=unset, base_url_explicit=False),
        _logged_in(),
        get=login_run,
        helper=_lite_helper,
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )
    offers: Final = tuple(line for line in capsys.readouterr().out.splitlines() if "--api-key" in line)
    configure_mcp_servers(
        _context(base_url=unset, base_url_explicit=False, api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=key_run,
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert [asked for asked, _ in login_run.asked] == [f"{GATEWAY}/v1/mcp/server"]
    assert [asked for asked, _ in key_run.asked] == [f"{unset}/v1/mcp/server"]
    assert len(offers) == 2, offers
    assert all("--gateway-url" in line for line in offers), offers


_THEIR_HELPERS: Final = (
    "my-sso-minter --short-lived",
    "/home/me/my-own-vault-helper.sh",
    "my-sso-minter 'unterminated",
    ["my-sso-minter"],
    f"/opt/sso/bin/minter --base-url {GATEWAY} auth print-token --mcp-headers",
    f"{LITE} --api-key team-key-under-test auth print-token --mcp-headers",
    f"{LITE} --base-url {GATEWAY} auth print-token --otel-headers",
)


def _run(tools: _Tools, credential: str, *names: str) -> None:
    connection: Final = {"api_key": VIRTUAL_KEY} if credential == "key" else {"base_url_explicit": False}
    configure_mcp_servers(
        _context(**connection),
        FakeSecretVault() if credential == "key" else _logged_in(),
        get=_serving(*names),
        helper=_lite_helper,
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )


@pytest.mark.parametrize("credential", ["login", "key"])
@pytest.mark.parametrize("their_helper", _THEIR_HELPERS)
def test_an_entry_running_a_headers_helper_lite_did_not_write_is_kept_on_every_run_and_named(
    tools: _Tools, capsys: pytest.CaptureFixture[str], credential: str, their_helper: str | list[str]
) -> None:
    url: Final = f"{GATEWAY}/github/mcp"
    claude_entry: Final = {"type": "http", "url": url, "headersHelper": their_helper, "headers": _BYOK}
    tools.claude.write_text(json.dumps({"mcpServers": {"github": claude_entry}}))
    tools.codex.parent.mkdir()
    codex_entry: Final = f'[mcp_servers.github]\nurl = "{url}"\nhttp_headers_helper = {json.dumps(their_helper)}\n'
    tools.codex.write_text(codex_entry)

    _run(tools, credential, "github", "jira")

    assert tools.claude_servers()["github"] == claude_entry
    assert tools.codex.read_text().startswith(codex_entry)
    assert set(tools.claude_servers()) == set(tools.codex_servers()) == {"github", "jira"}
    output: Final = capsys.readouterr().out
    assert output.count("since your entry runs its own headers helper: github. Remove the entry to change it") == 2
    assert "refreshed" not in output


@pytest.mark.parametrize("credential", ["login", "key"])
@pytest.mark.parametrize(
    ("claude_headers", "codex_credential"),
    [
        ({"Authorization": f"Bearer {ROTATED_KEY}"}, f'http_headers = {{ Authorization = "Bearer {ROTATED_KEY}" }}'),
        ({"authorization": "Bearer ${GATEWAY_KEY}"}, 'env_http_headers = { authorization = "GATEWAY_KEY" }'),
        ({"AUTHORIZATION": "Bearer ${GATEWAY_KEY}"}, 'bearer_token_env_var = "GATEWAY_KEY"'),
        (
            {HEADER: f"Bearer {ROTATED_KEY}", "Authorization": f"Bearer {ROTATED_KEY}"},
            f'http_headers = {{ {HEADER} = "Bearer {ROTATED_KEY}", Authorization = "Bearer {ROTATED_KEY}" }}',
        ),
    ],
)
def test_an_entry_sending_its_own_authorization_is_kept_on_every_run_so_no_other_key_joins_it(
    tools: _Tools,
    capsys: pytest.CaptureFixture[str],
    credential: str,
    claude_headers: dict[str, str],
    codex_credential: str,
) -> None:
    url: Final = f"{GATEWAY}/github/mcp"
    claude_entry: Final = {"type": "http", "url": url, "headers": {**claude_headers, **_BYOK}}
    tools.claude.write_text(json.dumps({"mcpServers": {"github": claude_entry}}))
    tools.codex.parent.mkdir()
    codex_entry: Final = f'[mcp_servers.github]\nurl = "{url}"\n{codex_credential}\n'
    tools.codex.write_text(codex_entry)

    _run(tools, credential, "github", "jira")

    assert tools.claude_servers()["github"] == claude_entry
    assert tools.codex.read_text().startswith(codex_entry)
    assert tools.codex_servers()["github"] == tomlkit.parse(codex_entry).unwrap()["mcp_servers"]["github"]
    assert set(tools.claude_servers()) == set(tools.codex_servers()) == {"github", "jira"}
    output: Final = capsys.readouterr().out
    kept: Final = "since your entry sends an Authorization of its own: github. Remove the entry to change it"
    assert output.count(kept) == 2, output
    assert "refreshed" not in output and "holds a static key" not in output


@pytest.mark.parametrize("credential", ["login", "key"])
def test_an_entry_running_the_helper_lite_writes_beside_its_own_authorization_is_kept_on_every_run(
    tools: _Tools, capsys: pytest.CaptureFixture[str], credential: str
) -> None:
    url: Final = f"{GATEWAY}/github/mcp"
    helper: Final = f"{LITE} --base-url {GATEWAY} auth print-token --mcp-headers"
    authorization: Final = {"Authorization": f"Bearer {ROTATED_KEY}"}
    claude_entry: Final = {"type": "http", "url": url, "headersHelper": helper, "headers": authorization}
    tools.claude.write_text(json.dumps({"mcpServers": {"github": claude_entry}}))
    tools.codex.parent.mkdir()
    codex_entry: Final = (
        f'[mcp_servers.github]\nurl = "{url}"\nhttp_headers_helper = {json.dumps(helper)}\n'
        f'http_headers = {{ Authorization = "Bearer {ROTATED_KEY}" }}\n'
    )
    tools.codex.write_text(codex_entry)

    _run(tools, credential, "github")

    assert tools.claude_servers() == {"github": claude_entry}
    assert tools.codex.read_text() == codex_entry
    assert capsys.readouterr().out.count("sends an Authorization of its own: github") == 2


def test_an_entry_with_its_own_helper_and_a_static_key_is_named_once_for_its_helper(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    url: Final = f"{GATEWAY}/github/mcp"
    claude_entry: Final = {"type": "http", "url": url, "headersHelper": "my-sso-minter", "headers": {HEADER: "x"}}
    tools.claude.write_text(json.dumps({"mcpServers": {"github": claude_entry}}))
    tools.codex.parent.mkdir()
    tools.codex.write_text(
        f'[mcp_servers.github]\nurl = "{url}"\nhttp_headers_helper = "my-sso-minter"\nbearer_token_env_var = "K"\n'
    )

    _run(tools, "login", "github")

    output: Final = capsys.readouterr().out
    assert output.count("runs its own headers helper: github") == 2
    assert "static key" not in output and "Authorization of its own" not in output


def test_a_rerun_never_removes_a_server_the_gateway_stopped_listing(tools: _Tools) -> None:
    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github", "jira"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("jira"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert tools.claude_servers()["github"] == _static("github")
    assert "github" in tools.codex_servers()


_USERS_CODEX_ENTRY: Final = (
    '[mcp_servers.github]\nurl = "https://api.githubcopilot.com/mcp/" # my own\nenabled = false\n'
)
_USERS_CLAUDE_ENTRY: Final = {"type": "http", "url": "https://api.githubcopilot.com/mcp/", "note": [1, {"a": None}]}


def test_an_entry_of_the_same_name_pointing_elsewhere_is_the_users_and_stays_as_written(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    tools.claude.write_text(json.dumps({"mcpServers": {"github": _USERS_CLAUDE_ENTRY}}))
    tools.codex.parent.mkdir()
    tools.codex.write_text(_USERS_CODEX_ENTRY)

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github", "jira"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert tools.claude_servers() == {"github": _USERS_CLAUDE_ENTRY, "jira": _static("jira")}
    assert tools.codex.read_text().startswith(_USERS_CODEX_ENTRY)
    assert sorted(tools.codex_servers()) == ["github", "jira"]
    assert capsys.readouterr().out.count("is not at this URL: github") == 2


def test_a_claude_file_holding_infinity_is_left_alone_when_the_run_writes_nothing_there(tools: _Tools) -> None:
    claude_before: Final = '{"numStartups": 1e400, "mcpServers": {"github": {"url": "https://example.com/mcp"}}}'
    tools.claude.write_text(claude_before)

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert tools.claude.read_text() == claude_before
    assert tools.codex_servers() == {
        "github": {"url": f"{GATEWAY}/github/mcp", "http_headers": {HEADER: f"Bearer {VIRTUAL_KEY}"}}
    }


def test_a_run_with_nothing_to_add_or_refresh_does_not_touch_either_file(tools: _Tools) -> None:
    claude_before: Final = '{"mcpServers":   {"github": {"url": "https://api.githubcopilot.com/mcp/"}, "jira": 7}}\n'
    codex_before: Final = '[mcp_servers]\njira = "not a table"\n\n' + _USERS_CODEX_ENTRY
    tools.claude.write_text(claude_before)
    tools.codex.parent.mkdir()
    tools.codex.write_text(codex_before)

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github", "jira"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert tools.claude.read_text() == claude_before
    assert tools.codex.read_text() == codex_before


_CODEX_BEFORE: Final = (
    "# my codex settings\n"
    'model = "gpt-codex" # keep me\n'
    "\n"
    "[mcp_servers.local] # a stdio server\n"
    'command = "npx"\n'
    'args = ["-y", "some-server"]\n'
    "\n"
    "[profiles.work]\n"
    'model = "other" # profile comment\n'
)


def test_everything_else_in_both_files_survives_including_toml_comments(tools: _Tools) -> None:
    claude_before: Final = {
        "numStartups": 12,
        "lastCost": 0.25,
        "projects": {"/work/repo": {"allowedTools": ["Bash"], "history": [{"display": "héllo"}]}},
        "mcpServers": {"local": {"type": "stdio", "command": "npx", "args": ["-y", "some-server"]}},
    }
    tools.claude.write_text(json.dumps(claude_before))
    tools.codex.parent.mkdir()
    tools.codex.write_text(_CODEX_BEFORE)

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    claude_after: Final = json.loads(tools.claude.read_text())
    assert {**claude_after, "mcpServers": None} == {**claude_before, "mcpServers": None}
    assert claude_after["mcpServers"] == {**claude_before["mcpServers"], "github": _static("github")}
    codex_text: Final = tools.codex.read_text()
    assert all(line in codex_text.splitlines() for line in _CODEX_BEFORE.splitlines())
    codex_after: Final = tomlkit.parse(codex_text).unwrap()
    codex_before: Final = tomlkit.parse(_CODEX_BEFORE).unwrap()
    assert {**codex_after, "mcp_servers": None} == {**codex_before, "mcp_servers": None}
    assert codex_after["mcp_servers"]["local"] == codex_before["mcp_servers"]["local"]
    assert codex_after["mcp_servers"]["github"]["url"] == f"{GATEWAY}/github/mcp"


def test_codex_entries_are_added_as_one_block_each_and_a_refresh_replaces_the_block_in_place(tools: _Tools) -> None:
    tools.codex.parent.mkdir()
    tools.codex.write_text(_CODEX_BEFORE)
    before_profiles, profiles = _CODEX_BEFORE.split("[profiles.work]")

    configure_mcp_servers(
        _context(base_url_explicit=False),
        _logged_in(),
        get=_serving("github", "docs.internal"),
        helper=_lite_helper,
        codex_version=_codex_with_wide_names,
        codex_login=_login_readable,
    )
    helpers: Final = tools.codex.read_text()
    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github", "docs.internal"),
        codex_version=_codex_with_wide_names,
        codex_login=_login_readable,
    )

    command: Final = f"{LITE} --base-url {GATEWAY} auth print-token --mcp-headers"
    assert helpers == (
        before_profiles
        + f'[mcp_servers.github]\nurl = "{GATEWAY}/github/mcp"\nhttp_headers_helper = "{command}"\n\n'
        + f'[mcp_servers."docs.internal"]\nurl = "{GATEWAY}/docs.internal/mcp"\nhttp_headers_helper = "{command}"\n\n'
        + "[profiles.work]"
        + profiles
    )
    assert tools.codex.read_text() == (
        before_profiles
        + f'[mcp_servers.github]\nurl = "{GATEWAY}/github/mcp"\n'
        + f'http_headers = {{{HEADER} = "Bearer {VIRTUAL_KEY}"}}\n\n'
        + f'[mcp_servers."docs.internal"]\nurl = "{GATEWAY}/docs.internal/mcp"\n'
        + f'http_headers = {{{HEADER} = "Bearer {VIRTUAL_KEY}"}}\n\n'
        + "[profiles.work]"
        + profiles
    )


@pytest.mark.parametrize("before", ["", 'model = "gpt-codex" # keep me\n', "ratio = nan\n"])
def test_the_first_codex_entry_goes_after_whatever_the_file_already_holds(tools: _Tools, before: str) -> None:
    tools.codex.parent.mkdir()
    tools.codex.write_text(before)

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert tools.codex.read_text() == (
        (before + "\n" if before else "")
        + f'[mcp_servers.github]\nurl = "{GATEWAY}/github/mcp"\n'
        + f'http_headers = {{{HEADER} = "Bearer {VIRTUAL_KEY}"}}\n\n'
    )


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        '{"mcpServers": ["github"]}',
        '{"numStartups": 1e400}',
        '{"numStartups": NaN}',
        '{"projects": {"/repo": {"history": [-Infinity]}}}',
        '{"mcpServers": {"local": {"type": "stdio", "command": "npx", "timeout": NaN}}}',
        f'{{"numStartups": 1e400, "mcpServers": {{"github": {{"type": "http", "url": "{GATEWAY}/github/mcp"}}}}}}',
    ],
)
def test_a_claude_file_this_cannot_merge_into_is_refused_and_nothing_is_written(tools: _Tools, content: str) -> None:
    tools.claude.write_text(content)

    with pytest.raises(ClaudeSettingsError):
        configure_mcp_servers(
            _context(api_key=VIRTUAL_KEY),
            FakeSecretVault(),
            get=_serving("github"),
            codex_version=_codex_with_helpers,
            codex_login=_login_readable,
        )

    assert tools.claude.read_text() == content
    assert not tools.codex.exists()


@pytest.mark.parametrize(
    "content",
    [
        "[mcp_servers\n",
        'mcp_servers = "none"\n',
        'mcp_servers = { local = { command = "npx" } }\n',
        'mcp_servers.local.command = "npx"\nmodel = "gpt-codex"\n',
    ],
)
def test_a_codex_file_this_cannot_merge_into_is_refused_before_claude_code_is_written(
    tools: _Tools, content: str
) -> None:
    tools.codex.parent.mkdir()
    tools.codex.write_text(content)

    with pytest.raises(CodexSettingsError):
        configure_mcp_servers(
            _context(api_key=VIRTUAL_KEY),
            FakeSecretVault(),
            get=_serving("github"),
            codex_version=_codex_with_helpers,
            codex_login=_login_readable,
        )

    assert tools.codex.read_text() == content
    assert not tools.claude.exists()


def test_codex_settings_that_cannot_be_staged_stop_the_run_before_claude_code_is_written(tools: _Tools) -> None:
    tools.codex.parent.write_text("a file where the Codex directory would go")

    with pytest.raises(CodexSettingsError, match="no settings were changed"):
        configure_mcp_servers(
            _context(api_key=VIRTUAL_KEY),
            FakeSecretVault(),
            get=_serving("github"),
            codex_version=_codex_with_helpers,
            codex_login=_login_readable,
        )

    assert list(tools.claude.parent.iterdir()) == []


def test_a_claude_code_write_that_cannot_land_changes_neither_tool_and_leaves_no_staged_copy(tools: _Tools) -> None:
    def refuse(staged: str, target: str) -> None:
        raise OSError("read-only file system")

    with pytest.raises(ClaudeSettingsError, match="Could not write"):
        configure_mcp_servers(
            _context(api_key=VIRTUAL_KEY),
            FakeSecretVault(),
            get=_serving("github"),
            codex_version=_codex_with_helpers,
            codex_login=_login_readable,
            commit=refuse,
        )

    assert list(tools.claude.parent.iterdir()) == []
    assert list(tools.codex.parent.iterdir()) == []


def test_a_codex_write_that_cannot_land_reports_claude_code_as_written_and_leaves_no_staged_copy(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    def land_only_claude_code(staged: str, target: str) -> None:
        if Path(target).name == tools.codex.name:
            raise OSError("read-only file system")
        os.replace(staged, target)

    with pytest.raises(CodexSettingsError) as refused:
        configure_mcp_servers(
            _context(api_key=VIRTUAL_KEY),
            FakeSecretVault(),
            get=_serving("github"),
            codex_version=_codex_with_helpers,
            codex_login=_login_readable,
            commit=land_only_claude_code,
        )

    assert "Could not write Codex settings" in str(refused.value) and "no settings were changed" not in str(
        refused.value
    )
    assert tools.claude_servers() == {"github": _static("github")}
    assert f"Claude Code ({tools.claude}):\n  added: github" in capsys.readouterr().out
    assert list(tools.codex.parent.iterdir()) == []


def test_a_server_is_named_by_its_alias_then_its_name_then_its_id_and_one_with_a_slash_is_skipped(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    rows: Final = [
        {"server_id": "id-1", "server_name": "internal name", "alias": "docs"},
        {"server_id": "id-2", "server_name": "wiki.v2", "alias": None},
        {"server_id": "5b0e9d4c-71a2", "server_name": None, "alias": None},
        {"server_id": "id-4", "server_name": "team/wiki", "alias": None},
        {"server_id": "id-5", "server_name": "org/team/wiki", "alias": None},
        {"server_name": None, "alias": None},
    ]

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_Gateway(_Answer(200, rows)),
        codex_version=_codex_with_wide_names,
        codex_login=_login_readable,
    )

    expected: Final = {
        "docs": f"{GATEWAY}/docs/mcp",
        "wiki.v2": f"{GATEWAY}/wiki.v2/mcp",
        "5b0e9d4c-71a2": f"{GATEWAY}/5b0e9d4c-71a2/mcp",
    }
    assert {name: entry["url"] for name, entry in tools.claude_servers().items()} == expected
    assert {name: entry["url"] for name, entry in tools.codex_servers().items()} == expected
    assert "Skipped team/wiki, org/team/wiki, since the gateway rejects non-admin keys" in capsys.readouterr().out


def test_a_name_listed_for_two_servers_is_written_once_and_the_user_is_told_the_other_gets_no_entry(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    rows: Final = [
        {"server_id": "docs", "server_name": None, "alias": None},
        {"server_id": "id-2", "server_name": "internal name", "alias": "docs"},
        {"server_id": "id-3", "server_name": None, "alias": "jira"},
        {"server_id": "sse", "server_name": None, "alias": None},
        {"server_id": "id-5", "server_name": None, "alias": "sse"},
    ]

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_Gateway(_Answer(200, rows)),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert tools.claude_servers() == {"docs": _static("docs"), "jira": _static("jira")}
    assert "More than one MCP server is listed as docs. " in capsys.readouterr().out


_TWO_SERVERS_LISTED_AS_DOCS: Final = (
    {"server_id": "docs", "server_name": None, "alias": None},
    {"server_id": "id-2", "server_name": "internal name", "alias": "docs"},
)


def test_a_name_listed_twice_that_stays_the_users_own_entry_draws_no_note_about_the_other_server(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    own_url: Final = "https://elsewhere.example/mcp"
    _ = tools.claude.write_text(json.dumps({"mcpServers": {"docs": {"type": "http", "url": own_url}}}))
    tools.codex.parent.mkdir()
    _ = tools.codex.write_text(f'[mcp_servers.docs]\nurl = "{own_url}"\n')

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_Gateway(_Answer(200, list(_TWO_SERVERS_LISTED_AS_DOCS))),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert capsys.readouterr().out == (
        f"Claude Code ({tools.claude}):\n"
        "  kept as it is, since your entry of that name is not at this URL: docs\n"
        f"Codex ({tools.codex}):\n"
        "  kept as it is, since your entry of that name is not at this URL: docs\n"
        "Nothing was written, so every entry keeps the credential it had.\n"
    )


def test_a_name_listed_twice_with_neither_tool_installed_draws_no_note_about_the_other_server(
    fake_codex_version: Callable[[str | None, int], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _ = fake_codex_version(None, 0)

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_Gateway(_Answer(200, list(_TWO_SERVERS_LISTED_AS_DOCS))),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert capsys.readouterr().out == (
        "Claude Code: skipped. Claude Code is not installed.\nCodex: skipped. Codex is not installed.\n"
    )


_OTHER_SERVER_GETS_NO_ENTRY: Final = (
    "More than one MCP server is listed as docs. The gateway routes each of those names to one server, so the others "
    "get no entry.\n"
)


def test_a_name_listed_twice_that_only_codex_gets_written_still_draws_the_note(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = tools.claude.write_text(
        json.dumps({"mcpServers": {"docs": {"type": "http", "url": "https://elsewhere.example/mcp"}}})
    )

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_Gateway(_Answer(200, list(_TWO_SERVERS_LISTED_AS_DOCS))),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert capsys.readouterr().out == (
        f"Claude Code ({tools.claude}):\n"
        + "  kept as it is, since your entry of that name is not at this URL: docs\n"
        + f"Codex ({tools.codex}):\n"
        + "  added: docs\n"
        + _OTHER_SERVER_GETS_NO_ENTRY
        + f"Credential: your virtual key, written as a static {HEADER} header.\n"
    )


def test_a_name_listed_twice_that_only_claude_code_gets_written_still_draws_the_note(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    tools.codex.parent.mkdir()
    _ = tools.codex.write_text('[mcp_servers.docs]\nurl = "https://elsewhere.example/mcp"\n')

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_Gateway(_Answer(200, list(_TWO_SERVERS_LISTED_AS_DOCS))),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert capsys.readouterr().out == (
        f"Claude Code ({tools.claude}):\n"
        + "  added: docs\n"
        + f"Codex ({tools.codex}):\n"
        + "  kept as it is, since your entry of that name is not at this URL: docs\n"
        + _OTHER_SERVER_GETS_NO_ENTRY
        + f"Credential: your virtual key, written as a static {HEADER} header.\n"
    )


def test_the_note_about_a_name_listed_twice_follows_the_skipped_tool_and_the_entries_it_is_about(
    tools: _Tools, fake_codex_version: Callable[[str | None, int], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    _ = fake_codex_version(None, 0)

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_Gateway(_Answer(200, list(_TWO_SERVERS_LISTED_AS_DOCS))),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert capsys.readouterr().out == (
        "Codex: skipped. Codex is not installed.\n"
        + f"Claude Code ({tools.claude}):\n"
        + "  added: docs\n"
        + _OTHER_SERVER_GETS_NO_ENTRY
        + f"Credential: your virtual key, written as a static {HEADER} header.\n"
    )


def test_a_name_listed_twice_draws_no_note_when_the_settings_cannot_be_staged_and_nothing_is_written(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = tools.codex.parent.write_text("a file where the Codex directory would go")

    with pytest.raises(CodexSettingsError, match="no settings were changed"):
        configure_mcp_servers(
            _context(api_key=VIRTUAL_KEY),
            FakeSecretVault(),
            get=_Gateway(_Answer(200, list(_TWO_SERVERS_LISTED_AS_DOCS))),
            codex_version=_codex_with_helpers,
            codex_login=_login_readable,
        )

    assert capsys.readouterr().out == ""
    assert not tools.claude.exists()


def test_names_each_listed_once_are_reported_with_no_note_about_a_shared_name(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github", "jira"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert capsys.readouterr().out == (
        f"Claude Code ({tools.claude}):\n"
        "  added: github, jira\n"
        f"Codex ({tools.codex}):\n"
        "  added: github, jira\n"
        f"Credential: your virtual key, written as a static {HEADER} header.\n"
    )


def test_a_gateway_that_lists_only_names_with_a_slash_writes_nothing_and_reports_no_credential(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    rows: Final = [
        {"server_id": "id-1", "server_name": "team/wiki", "alias": None},
        {"server_id": "id-2", "server_name": "org/a,b", "alias": None},
    ]

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_Gateway(_Answer(200, rows)),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    output: Final = capsys.readouterr().out
    assert not tools.claude.exists() and not tools.codex.exists()
    assert "Skipped team/wiki" in output and "Credential" not in output and "beyond that one server" not in output


@pytest.mark.parametrize("name", [".", "..", "sse", "docs,wiki", "docs?wiki", "docs#wiki"])
def test_a_name_whose_url_the_gateway_would_route_beyond_that_server_is_skipped(
    tools: _Tools, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving(name, "docs"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert list(tools.claude_servers()) == ["docs"]
    assert list(tools.codex_servers()) == ["docs"]
    assert f"Skipped {name}, since the gateway would route that URL beyond that one server." in capsys.readouterr().out


def test_a_name_codex_would_not_load_is_written_for_claude_code_only_and_named_in_the_output(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("docs", "team wiki"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert {name: entry["url"] for name, entry in tools.claude_servers().items()} == {
        "docs": f"{GATEWAY}/docs/mcp",
        "team wiki": f"{GATEWAY}/team%20wiki/mcp",
    }
    assert list(tools.codex_servers()) == ["docs"]
    assert "Codex: skipped team wiki, since the installed Codex only loads server names" in capsys.readouterr().out


# Codex fact, checked live 2026-12-16 (https://github.com/openai/codex/releases/tag/rust-v0.152.0): 0.151.0 lists
# `docs.wiki` with 0 tools and 0.152.0 with all of them.
@pytest.mark.parametrize(
    ("codex_version", "codex_names", "skip_notes"),
    [
        ("codex-cli 0.151.0\n", ["docs"], ["Codex: skipped docs.wiki, team:wiki, me@wiki"]),
        ("codex-cli 0.152.0\n", ["docs", "docs.wiki", "team:wiki", "me@wiki"], []),
    ],
)
def test_codex_gets_names_with_dots_colons_or_ats_only_from_the_release_that_loads_them(
    tools: _Tools, capsys: pytest.CaptureFixture[str], codex_version: str, codex_names: list[str], skip_notes: list[str]
) -> None:
    names: Final = ("docs", "docs.wiki", "team:wiki", "me@wiki")

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving(*names),
        codex_version=lambda: codex_version,
        codex_login=_login_readable,
    )

    skip_lines: Final = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Codex: skipped")]
    assert list(tools.claude_servers()) == list(names)
    assert list(tools.codex_servers()) == codex_names
    assert [line.split(", since")[0] for line in skip_lines] == skip_notes


@pytest.mark.parametrize(
    ("codex_version", "codex_names"),
    [
        ("codex-cli 0.151.0\n", ["docs", "docs.wiki", "org/wiki", "wiki_all"]),
        ("codex-cli 0.152.0\n", ["docs.wiki", "org/wiki"]),
    ],
)
def test_a_codex_entry_whose_name_the_installed_codex_will_not_load_does_not_stand_in_for_the_gateway_server(
    tools: _Tools, codex_version: str, codex_names: list[str]
) -> None:
    tools.codex.parent.mkdir()
    tools.codex.write_text(
        f'[mcp_servers."docs.wiki"]\nurl = "{GATEWAY}/wiki_all/mcp"\n\n'
        f'[mcp_servers."org/wiki"]\nurl = "{GATEWAY}/docs/mcp"\n'
    )

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("wiki_all", "docs"),
        codex_version=lambda: codex_version,
        codex_login=_login_readable,
    )

    assert sorted(tools.codex_servers()) == codex_names


def test_a_server_another_entry_already_points_at_is_not_added_again_under_its_gateway_name(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    url: Final = f"{GATEWAY}/atlassian_mcp/mcp"
    hand_made: Final = {"type": "http", "url": url, "headers": {HEADER: "Bearer the-users-own-key"}}
    tools.claude.write_text(json.dumps({"mcpServers": {"atlassian": hand_made}}))
    tools.codex.parent.mkdir()
    tools.codex.write_text(f'[mcp_servers.atlassian]\nurl = "{url}"\n')

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("atlassian_mcp", "docs"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert tools.claude_servers() == {"atlassian": hand_made, "docs": _static("docs")}
    assert tools.codex_servers() == {
        "atlassian": {"url": url},
        "docs": {"url": f"{GATEWAY}/docs/mcp", "http_headers": {HEADER: f"Bearer {VIRTUAL_KEY}"}},
    }
    assert capsys.readouterr().out.count("already points at its URL: atlassian_mcp (as atlassian)") == 2


def test_when_codex_would_load_none_of_the_names_its_file_is_neither_read_nor_reported(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    tools.codex.parent.mkdir()
    tools.codex.write_text("not = [valid toml\n")

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("team wiki"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    output: Final = capsys.readouterr().out
    assert list(tools.claude_servers()) == ["team wiki"]
    assert "Codex: skipped team wiki" in output and "Codex (" not in output


def test_a_gateway_that_lists_nothing_for_the_caller_writes_nothing(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving(),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert not tools.claude.exists() and not tools.codex.exists()
    assert "Nothing was written" in capsys.readouterr().out


def _unreachable(url: str, *, headers: dict[str, str], timeout: float) -> _Answer:
    raise requests.ConnectionError("connection refused")


@pytest.mark.parametrize(
    "get,connection,explanation",
    [
        (_Gateway(_Answer(401)), {"api_key": VIRTUAL_KEY}, "rejected your key (HTTP 401). Pass a valid --api-key"),
        (
            _Gateway(_Answer(401)),
            {"base_url_explicit": False},
            "rejected your login (HTTP 401). Run `lite login` again",
        ),
        (
            _Gateway(_Answer(403)),
            {"base_url_explicit": False},
            "refused to list MCP servers (HTTP 403). Your key or login may not be allowed to",
        ),
        (_Gateway(_Answer(403)), {"api_key": VIRTUAL_KEY}, "management routes turned off"),
        (_unreachable, {"api_key": VIRTUAL_KEY}, f"Could not connect. Is the proxy at {GATEWAY} running"),
        (_Gateway(_Answer(302)), {"api_key": VIRTUAL_KEY}, "answered HTTP 302, so check that it is a LiteLLM proxy"),
        (_Gateway(_Answer(404)), {"api_key": VIRTUAL_KEY}, "answered HTTP 404, so check that it is a LiteLLM proxy"),
        (_Gateway(_Answer(500)), {"api_key": VIRTUAL_KEY}, "answered HTTP 500, so check that it is a LiteLLM proxy"),
        (_Gateway(_Answer(200, {"servers": []})), {"api_key": VIRTUAL_KEY}, "answered, so check that it is a LiteLLM"),
        (_Gateway(_Answer(200, [{"alias": 7}])), {"api_key": VIRTUAL_KEY}, "check that it is a LiteLLM proxy"),
    ],
)
def test_each_way_the_listing_can_fail_gets_its_own_explanation_and_writes_nothing(
    tools: _Tools, get: Callable[..., _Answer], connection: dict[str, object], explanation: str
) -> None:
    with pytest.raises(click.ClickException) as refused:
        configure_mcp_servers(
            _context(**connection),
            _logged_in(),
            get=get,
            helper=_lite_helper,
            codex_version=_codex_with_helpers,
            codex_login=_login_readable,
        )

    assert explanation in refused.value.message
    assert not tools.claude.exists() and not tools.codex.exists()


@pytest.mark.parametrize(
    "vault,connection,named",
    [
        (FakeSecretVault, {"base_url": "http://localhost:4000", "base_url_explicit": False}, "Run `lite login` first"),
        (
            _logged_in,
            {"base_url": "https://other.example.com"},
            "Run `lite --base-url https://other.example.com login` first, or pass --api-key with a long-lived virtual "
            "key and --gateway-url https://other.example.com.",
        ),
    ],
)
def test_without_a_key_or_a_login_issued_for_the_gateway_the_command_names_both_ways_in(
    tools: _Tools, vault: Callable[[], FakeSecretVault], connection: dict[str, object], named: str
) -> None:
    gateway: Final = _serving("github")

    with pytest.raises(click.ClickException) as refused:
        configure_mcp_servers(
            _context(**connection),
            vault(),
            get=gateway,
            helper=_lite_helper,
            codex_version=_codex_with_helpers,
            codex_login=_login_readable,
        )

    assert named in refused.value.message and "--api-key" in refused.value.message
    assert gateway.asked == []
    assert not tools.claude.exists() and not tools.codex.exists()


def test_a_saved_cli_gateway_is_not_overridden_by_a_login_issued_for_another_one(tools: _Tools, tmp_path: Path) -> None:
    (tmp_path / ".litellm").mkdir(exist_ok=True)
    (tmp_path / ".litellm" / "config.json").write_text(json.dumps({"base_url": "https://saved.example.com"}))
    gateway: Final = _serving("github")

    with pytest.raises(click.ClickException) as refused:
        configure_mcp_servers(
            _context(base_url="https://saved.example.com", base_url_explicit=False),
            _logged_in(),
            get=gateway,
            helper=_lite_helper,
            codex_version=_codex_with_helpers,
            codex_login=_login_readable,
        )

    assert "https://saved.example.com" in refused.value.message
    assert gateway.asked == []


def test_a_login_with_no_lite_executable_to_run_fails_instead_of_writing_the_key(tools: _Tools) -> None:
    with pytest.raises(click.ClickException) as refused:
        configure_mcp_servers(
            _context(base_url_explicit=False),
            _logged_in(),
            get=_serving("github"),
            helper=lambda gateway: None,
            codex_version=_codex_with_helpers,
            codex_login=_login_readable,
        )

    assert "`lite` executable" in refused.value.message
    assert not tools.claude.exists() and not tools.codex.exists()


def test_with_neither_tool_installed_nothing_is_created_and_no_credential_is_reported_as_written(
    tmp_path: Path, fake_codex_version: Callable[[str | None, int], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_codex_version(None, 0)

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert not (tmp_path / ".claude").exists() and not (tmp_path / ".codex").exists()
    assert "Credential" not in capsys.readouterr().out


def test_claude_code_that_is_not_installed_is_skipped_without_creating_its_config(
    tmp_path: Path, fake_codex_version: Callable[[str | None, int], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert not (tmp_path / ".claude").exists()
    assert "github" in tomlkit.parse((tmp_path / ".codex" / "config.toml").read_text()).unwrap()["mcp_servers"]
    assert "Claude Code: skipped. Claude Code is not installed." in capsys.readouterr().out


def test_codex_that_is_not_installed_is_skipped_without_creating_its_config(
    tools: _Tools, fake_codex_version: Callable[[str | None, int], Path], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_codex_version(None, 0)

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert not tools.codex.parent.exists()
    assert tools.claude_servers() == {"github": _static("github")}
    assert "Codex: skipped. Codex is not installed." in capsys.readouterr().out


@pytest.mark.skipif(sys.platform.startswith("win"), reason="the planted codex is a sh script")
@pytest.mark.parametrize(
    ("config_dirs", "skip_note"),
    [
        ((".claude",), "Codex is not installed."),
        ((".claude", ".codex"), "Codex 0.149.0 or newer (stable) must be installed"),
    ],
)
def test_a_codex_planted_in_the_current_directory_is_neither_detected_nor_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config_dirs: tuple[str, ...],
    skip_note: str,
) -> None:
    for name in config_dirs:
        (tmp_path / name).mkdir()
    repo: Final = tmp_path / "repo"
    repo.mkdir()
    planted: Final = repo / "codex"
    planted_ran: Final = tmp_path / "planted-codex-ran"
    planted.write_text(f"#!/bin/sh\ntouch '{planted_ran}'\necho 'codex-cli 9.9.9'\n")
    planted.chmod(0o700)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("PATH", os.pathsep + str(tmp_path / "empty-bin"))

    configure_mcp_servers(_context(api_key=VIRTUAL_KEY), FakeSecretVault(), get=_serving("github"))

    assert not planted_ran.exists()
    assert not (tmp_path / ".codex" / "config.toml").exists()
    claude_servers: Final = json.loads((tmp_path / ".claude" / ".claude.json").read_text())["mcpServers"]
    assert claude_servers == {"github": _static("github")}
    assert f"Codex: skipped. {skip_note}" in capsys.readouterr().out


def test_a_claude_on_path_with_no_config_dir_variable_is_written_in_the_home_directory(
    tmp_path: Path, fake_codex_version: Callable[[str | None, int], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLAUDE_CONFIG_DIR")
    claude: Final = fake_codex_version("codex-cli 0.149.0\n", 0).with_name("claude")
    claude.write_text("#!/bin/sh\n")
    claude.chmod(0o700)

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github"),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert json.loads((tmp_path / ".claude.json").read_text())["mcpServers"] == {"github": _static("github")}


# Codex fact, read 2026-12-29 in codex-rs `rmcp-client/src/oauth_http_client.rs`: at rust-v0.148.0 an OAuth sign-in
# sends the entry's `http_headers` to every endpoint it calls, and from rust-v0.149.0 only to the MCP server's own
# origin (https://github.com/openai/codex/releases/tag/rust-v0.149.0). `http_headers_helper` output is kept to that
# origin from 0.148.0 on (`rmcp-client/src/http_headers.rs`).
@pytest.mark.parametrize(
    "version,connection,written",
    [
        ("codex-cli 0.148.0\n", {"base_url_explicit": False}, True),
        ("codex-cli 0.147.0\n", {"base_url_explicit": False}, False),
        ("codex-cli 0.149.0\n", {"api_key": VIRTUAL_KEY}, True),
        ("codex-cli 0.148.0\n", {"api_key": VIRTUAL_KEY}, False),
        ("codex-cli 0.148.9\n", {"api_key": VIRTUAL_KEY}, False),
        ("codex-cli 0.150.0-alpha.1\n", {"base_url_explicit": False}, False),
    ],
)
def test_codex_is_written_only_when_the_installed_version_honors_the_entry(
    tools: _Tools,
    capsys: pytest.CaptureFixture[str],
    version: str,
    connection: dict[str, object],
    written: bool,
) -> None:
    configure_mcp_servers(
        _context(**connection),
        _logged_in(),
        get=_serving("github"),
        helper=_lite_helper,
        codex_version=lambda: version,
        codex_login=_login_readable,
    )

    assert tools.codex.exists() is written
    assert ("Codex: skipped. Codex 0.1" in capsys.readouterr().out) is not written
    assert "github" in tools.claude_servers()


def test_a_login_codex_could_not_read_skips_codex_with_the_reason_and_still_writes_claude_code(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_mcp_servers(
        _context(base_url_explicit=False),
        _logged_in(),
        get=_serving("github"),
        helper=_lite_helper,
        codex_version=_codex_with_helpers,
        codex_login=lambda: "the reason Codex cannot read it",
    )

    assert not tools.codex.exists()
    assert "github" in tools.claude_servers()
    assert "Codex: skipped. the reason Codex cannot read it" in capsys.readouterr().out


def test_a_virtual_key_is_written_to_codex_whatever_codex_could_read_of_the_login(tools: _Tools) -> None:
    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github"),
        codex_version=_codex_with_helpers,
        codex_login=lambda: "the reason Codex cannot read it",
    )

    assert tools.codex_servers() == {
        "github": {"url": f"{GATEWAY}/github/mcp", "http_headers": {HEADER: f"Bearer {VIRTUAL_KEY}"}}
    }


@pytest.mark.parametrize(
    "platform,secret_in_file,opted_out,refusal",
    [
        ("linux", True, False, None),
        ("linux", True, True, None),
        ("linux", False, False, "cannot read a login kept in the system keyring"),
        ("freebsd14", False, False, "cannot read a login kept in the system keyring"),
        ("darwin", False, False, None),
        ("darwin", True, False, None),
        ("darwin", True, True, "would move your login into the keychain"),
        ("win32", False, True, "would move your login into the keychain"),
    ],
)
def test_codex_reads_a_login_only_where_the_lite_it_starts_with_no_environment_finds_it_unchanged(
    platform: str, secret_in_file: bool, opted_out: bool, refusal: str | None
) -> None:
    outcome: Final = codex_login_refusal(
        platform=platform, secret_in_file=lambda: secret_in_file, opted_out=lambda: opted_out
    )

    assert (outcome is None) if refusal is None else (outcome is not None and refusal in outcome)


def _login_kept_in_a_keyring_codex_cannot_reach() -> str | None:
    return codex_login_refusal(platform="linux", secret_in_file=lambda: False)


def _login_codex_would_move_into_the_keychain() -> str | None:
    return codex_login_refusal(platform="darwin", opted_out=lambda: True)


_CODEX_STATIC_KEY_ENTRY: Final = (
    f'[mcp_servers.github]\nurl = "{GATEWAY}/github/mcp"\nhttp_headers = {{ {HEADER} = "Bearer {ROTATED_KEY}" }}\n'
)


def _codex_lines(output: str) -> tuple[str, ...]:
    """The Codex skip notes, then the lines printed under the Codex settings file."""
    lines: Final = output.splitlines()
    under_codex: Final = dropwhile(lambda line: not line.startswith("Codex ("), lines)
    report: Final = takewhile(lambda line: line.startswith("  "), islice(under_codex, 1, None))
    return (*(line for line in lines if line.startswith("Codex: skipped")), *report)


@pytest.mark.parametrize(
    ("version", "codex_login", "codex_settings"),
    [
        ("codex-cli 0.147.0\n", _login_readable, ""),
        ("codex-cli 0.148.0\n", _login_kept_in_a_keyring_codex_cannot_reach, ""),
        ("codex-cli 0.148.0\n", _login_codex_would_move_into_the_keychain, ""),
        ("codex-cli 0.149.0\n", _login_kept_in_a_keyring_codex_cannot_reach, ""),
        ("codex-cli 0.148.0\n", _login_readable, _CODEX_STATIC_KEY_ENTRY),
        ("codex-cli 0.149.0\n", _login_readable, _CODEX_STATIC_KEY_ENTRY),
    ],
)
def test_a_login_run_offers_codex_a_key_run_only_where_it_would_change_codex_or_with_the_codex_it_needs(
    tools: _Tools,
    capsys: pytest.CaptureFixture[str],
    version: str,
    codex_login: Callable[[], str | None],
    codex_settings: str,
) -> None:
    tools.codex.parent.mkdir()
    tools.codex.write_text(codex_settings)
    configure_mcp_servers(
        _context(base_url_explicit=False),
        _logged_in(),
        get=_serving("github"),
        helper=_lite_helper,
        codex_version=lambda: version,
        codex_login=codex_login,
    )
    shown: Final = _codex_lines(capsys.readouterr().out)
    after_login_run: Final = tools.codex.read_bytes()

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving("github"),
        codex_version=lambda: version,
        codex_login=codex_login,
    )

    key_run_changed_codex: Final = tools.codex.read_bytes() != after_login_run
    assert shown, "the login run said nothing about Codex"
    assert all("--api-key" not in line or key_run_changed_codex or "0.149.0" in line for line in shown), shown
    assert all("--api-key" not in line or "--gateway-url" in line for line in shown), shown


@pytest.mark.parametrize(
    "arguments,explanation",
    [
        (["configure", "mcp"], "Run `lite login` first, or pass --api-key"),
        (["configure", "mcp", "--api-key", " "], "must not be blank"),
    ],
)
def test_the_command_refuses_before_any_request_when_it_has_no_usable_credential(
    tools: _Tools, monkeypatch: pytest.MonkeyPatch, arguments: list[str], explanation: str
) -> None:
    monkeypatch.delenv("LITELLM_PROXY_URL", raising=False)
    monkeypatch.delenv("LITELLM_PROXY_API_KEY", raising=False)

    result: Final = CliRunner().invoke(cli, arguments)

    assert result.exit_code == 1 and explanation in result.output
    assert not tools.claude.exists() and not tools.codex.exists()


@responses.activate
def test_the_command_sends_the_key_to_the_named_gateway_only_and_never_follows_it_elsewhere(tools: _Tools) -> None:
    elsewhere: Final = "https://elsewhere.example.com/v1/mcp/server"
    responses.get(f"{GATEWAY}/v1/mcp/server", status=302, headers={"Location": elsewhere})
    responses.get(elsewhere, json=[{"server_name": "github", "alias": "github"}])

    result: Final = CliRunner().invoke(cli, ["configure", "mcp", "--api-key", VIRTUAL_KEY, "--gateway-url", GATEWAY])

    assert result.exit_code == 1 and "check that it is a LiteLLM proxy" in result.output
    assert [call.request.url for call in responses.calls] == [f"{GATEWAY}/v1/mcp/server"]
    assert not tools.claude.exists() and not tools.codex.exists()


@responses.activate
def test_the_command_writes_what_the_gateway_lists_for_the_key_on_its_own_flags(
    tools: _Tools, fake_codex_version: Callable[[str | None, int], Path]
) -> None:
    fake_codex_version(None, 0)
    responses.get(f"{GATEWAY}/v1/mcp/server", json=[{"server_name": "github", "alias": "github"}])

    result: Final = CliRunner().invoke(cli, ["configure", "mcp", "--api-key", VIRTUAL_KEY, "--gateway-url", GATEWAY])

    assert result.exit_code == 0, result.output
    assert responses.calls[0].request.headers["Authorization"] == f"Bearer {VIRTUAL_KEY}"
    assert tools.claude_servers() == {"github": _static("github")}
    assert "added: github" in result.output and f"static {HEADER} header" in result.output


@responses.activate
def test_a_setup_lock_held_by_another_configure_blocks_the_request_and_both_writes(tools: _Tools) -> None:
    responses.get(f"{GATEWAY}/v1/mcp/server", json=[{"server_name": "github", "alias": "github"}])

    with setup_locks(("codex",)):
        blocked: Final = CliRunner().invoke(
            cli, ["configure", "mcp", "--api-key", VIRTUAL_KEY, "--gateway-url", GATEWAY]
        )

    assert blocked.exit_code != 0 and "Could not lock agent setup" in blocked.output
    assert len(responses.calls) == 0
    assert not tools.claude.exists() and not tools.codex.exists()


@responses.activate
def test_the_command_takes_the_gateway_and_key_from_the_login_this_invocation_can_read(
    tools: _Tools, fake_codex_version: Callable[[str | None, int], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LITELLM_PROXY_URL", raising=False)
    monkeypatch.delenv("LITELLM_PROXY_API_KEY", raising=False)
    lite: Final = fake_codex_version(None, 0).with_name("lite")
    lite.write_text("#!/bin/sh\n")
    lite.chmod(0o700)
    responses.get(f"{GATEWAY}/v1/mcp/server", json=[{"server_name": "github", "alias": "github"}])

    result: Final = CliRunner().invoke(cli, ["configure", "mcp"], obj={"secret_vault": _logged_in()})

    assert result.exit_code == 0, result.output
    assert responses.calls[0].request.headers["Authorization"] == f"Bearer {LOGIN_KEY}"
    assert LOGIN_KEY not in tools.claude.read_text()
    assert str(tools.claude_servers()["github"]["headersHelper"]).endswith(
        f" --base-url {GATEWAY} auth print-token --mcp-headers"
    )


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the desktop keyring Codex cannot reach is Linux's")
@pytest.mark.parametrize("keychain_takes_it", [True, False])
def test_on_linux_codex_is_written_for_a_login_only_when_the_token_file_holds_its_secret(
    tools: _Tools, capsys: pytest.CaptureFixture[str], keychain_takes_it: bool
) -> None:
    vault: Final = FakeSecretVault(available=keychain_takes_it)
    save_cli_token(CliTokenRecord(base_url=GATEWAY, key=LOGIN_KEY, user_id="u-1", timestamp=1.0), vault=vault)

    configure_mcp_servers(
        _context(base_url_explicit=False),
        vault,
        get=_serving("github"),
        helper=_lite_helper,
        codex_version=_codex_with_helpers,
    )

    assert "github" in tools.claude_servers()
    assert tools.codex.exists() is not keychain_takes_it
    assert ("cannot read a login kept in the system keyring" in capsys.readouterr().out) is keychain_takes_it


_DOCS_URL: Final = f"{GATEWAY}/docs/mcp"
_DOCS_TOOL_APPROVAL: Final = '[mcp_servers.docs.tools.search]\napproval_mode = "approve"\n'
_DOCS_RULES: Final = "[[mcp_servers.docs.rules]]\nallow = false\n\n[[mcp_servers.docs.rules]]\nallow = true\n"
_OTHER_SERVER: Final = '[mcp_servers.github]\ncommand = "gh-mcp"\n'
_OTHER_TABLE: Final = '[tui]\ntheme = "dark"\n'


def _refresh_docs_with_a_key(names: tuple[str, ...] = ("docs",)) -> None:
    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving(*names),
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )


def test_a_codex_entry_whose_tables_are_split_around_another_server_is_refused_and_no_server_is_lost(
    tools: _Tools,
) -> None:
    before: Final = "\n".join(
        (f'[mcp_servers.docs]\nurl = "{_DOCS_URL}"\n', _OTHER_TABLE, _OTHER_SERVER, _DOCS_TOOL_APPROVAL)
    )
    tools.codex.parent.mkdir()
    tools.codex.write_text(before)

    with pytest.raises(CodexSettingsError, match="with its sub-tables right below it"):
        _refresh_docs_with_a_key()

    assert tools.codex.read_text() == before
    assert not tools.claude.exists()


@pytest.mark.parametrize(
    "blocks",
    [
        pytest.param(("docs", _DOCS_TOOL_APPROVAL, _OTHER_TABLE, _OTHER_SERVER), id="sub-table right below its entry"),
        pytest.param(("docs", _OTHER_SERVER, _DOCS_TOOL_APPROVAL), id="sub-table after the next server"),
        pytest.param(("docs", _OTHER_TABLE, _OTHER_SERVER), id="servers around another table"),
        pytest.param((_OTHER_SERVER, _OTHER_TABLE, "docs", _DOCS_TOOL_APPROVAL), id="entry last"),
        pytest.param(("docs", _DOCS_RULES, _OTHER_TABLE), id="array of tables"),
    ],
)
def test_a_refresh_keeps_every_other_codex_table_and_a_rerun_writes_the_same_bytes(
    tools: _Tools, blocks: tuple[str, ...]
) -> None:
    entry: Final = f'[mcp_servers.docs]\nurl = "{_DOCS_URL}"\n'
    before: Final = "\n".join(entry if block == "docs" else block for block in blocks)
    tools.codex.parent.mkdir()
    tools.codex.write_text(before)

    _refresh_docs_with_a_key()
    first: Final = tools.codex.read_bytes()
    _refresh_docs_with_a_key()
    _refresh_docs_with_a_key()

    expected: Final = tomlkit.parse(before).unwrap()
    assert tomlkit.parse(first.decode()).unwrap() == {
        **expected,
        "mcp_servers": {
            **expected["mcp_servers"],
            "docs": {**expected["mcp_servers"]["docs"], "http_headers": {HEADER: f"Bearer {VIRTUAL_KEY}"}},
        },
    }
    assert tools.codex.read_bytes() == first


@pytest.mark.parametrize("name", ["openai", "anthropic", "gemini", "cursor", "search", "eu.assemblyai"])
def test_a_server_named_after_another_gateway_api_is_skipped_since_its_url_never_reaches_it(
    tools: _Tools, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    _refresh_docs_with_a_key((name, "docs"))

    assert list(tools.claude_servers()) == ["docs"]
    assert list(tools.codex_servers()) == ["docs"]
    assert f"Skipped {name}, since the gateway serves another of its APIs at that URL." in capsys.readouterr().out


def _names_another_route_answers(routes: Sequence[DataplaneRoute]) -> tuple[str, ...]:
    """The names whose `<gateway>/<name>/mcp` a route other than the MCP one answers for a POST, the request every
    MCP call makes."""
    others: Final = tuple(
        compile_path(route.path)[0]
        for route in routes
        if route.path != "/{mcp_server_name}/mcp" and "POST" in route.methods
    )
    firsts: Final = frozenset(
        matched.group(1)
        for matched in (re.match(r"/([^/{}]+)/", route.path) for route in routes)
        if matched is not None
    )
    return tuple(sorted(first for first in firsts if any(other.match(f"/{first}/mcp") for other in others)))


_MCP_ROUTE: Final = "/{mcp_server_name}/mcp"


@pytest.fixture(scope="module")
def gateway_routes() -> tuple[BaseRoute, ...]:
    """Every route the gateway serves, in the order it matches them. Built on a scratch app, so the real one
    keeps the table it had."""
    from litellm.proxy.proxy_server import app

    scratch: Final = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    scratch.router.routes[:] = app.router.routes
    scratch.state.lazy_slots = app.state.lazy_slots
    register_all_features(scratch)
    return tuple(scratch.router.routes)


def _routes_taking_a_post(routes: Sequence[BaseRoute], name: str) -> tuple[str, ...]:
    """The paths of the routes that match a POST to `/<name>/mcp`, the one the gateway picks first."""
    scope: Final = {"type": "http", "method": "POST", "path": f"/{name}/mcp", "root_path": "", "headers": []}
    return tuple(getattr(route, "path", "") for route in routes if route.matches(scope)[0] is Match.FULL)


def _matched_after_the_mcp_route(routes: Sequence[BaseRoute], name: str) -> bool:
    taking: Final = _routes_taking_a_post(routes, name)
    return taking[0] == _MCP_ROUTE and len(taking) > 1


def test_no_entry_is_written_for_a_name_the_gateway_matches_to_another_api_before_the_mcp_route(
    tools: _Tools, capsys: pytest.CaptureFixture[str], gateway_routes: tuple[BaseRoute, ...]
) -> None:
    answered_elsewhere: Final = tuple(
        name
        for name in _names_another_route_answers(load_route_table())
        if not _matched_after_the_mcp_route(gateway_routes, name)
    )
    assert {"openai", "anthropic", "search"} <= set(answered_elsewhere)

    _refresh_docs_with_a_key((*answered_elsewhere, "docs"))

    assert list(tools.claude_servers()) == ["docs"]
    assert list(tools.codex_servers()) == ["docs"]
    assert f"Skipped {', '.join(answered_elsewhere)}, since the gateway serves another" in capsys.readouterr().out


def test_a_name_another_api_also_matches_gets_its_entry_when_the_gateway_matches_the_mcp_route_first(
    tools: _Tools, capsys: pytest.CaptureFixture[str], gateway_routes: tuple[BaseRoute, ...]
) -> None:
    reaches_mcp: Final = tuple(
        name
        for name in _names_another_route_answers(load_route_table())
        if _matched_after_the_mcp_route(gateway_routes, name)
    )
    assert {"langfuse", "a2a"} <= set(reaches_mcp)

    _refresh_docs_with_a_key((*reaches_mcp, "docs"))

    assert set(tools.claude_servers()) == set(tools.codex_servers()) == {*reaches_mcp, "docs"}
    assert "Skipped" not in capsys.readouterr().out


@dataclass(frozen=True)
class _EntryUrls:
    """The gateway answering a POST with no key at each entry URL, and recording what was sent."""

    answer: Callable[[str], _Answer]
    sent: list[tuple[str, dict[str, object]]] = field(default_factory=list)

    def __call__(self, url: str, **request: object) -> _Answer:
        self.sent.append((url, request))
        return self.answer(url)


_PAGE_NAMES: Final = ("scalar", "swagger", "ui", "_next")


def _gateway_pages_on(url: str) -> _Answer:
    return _Answer(405)


def _gateway_pages_off(url: str) -> _Answer:
    return _Answer(401)


def _no_answer(url: str) -> _Answer:
    raise requests.ConnectionError("connection refused")


@pytest.mark.parametrize(
    ("answer", "written"),
    [
        pytest.param(_gateway_pages_on, ["docs"], id="pages on"),
        pytest.param(_gateway_pages_off, [*_PAGE_NAMES, "docs"], id="pages off"),
        pytest.param(_no_answer, [*_PAGE_NAMES, "docs"], id="no answer"),
    ],
)
def test_a_server_named_after_a_gateway_page_is_skipped_only_while_the_gateway_serves_that_page_at_its_url(
    tools: _Tools, capsys: pytest.CaptureFixture[str], answer: Callable[[str], _Answer], written: list[str]
) -> None:
    entry_urls: Final = _EntryUrls(answer)

    configure_mcp_servers(
        _context(api_key=VIRTUAL_KEY),
        FakeSecretVault(),
        get=_serving(*_PAGE_NAMES, "docs"),
        post=entry_urls,
        codex_version=_codex_with_helpers,
        codex_login=_login_readable,
    )

    assert list(tools.claude_servers()) == written
    assert list(tools.codex_servers()) == written
    assert entry_urls.sent == [(f"{GATEWAY}/{name}/mcp", {"timeout": 10}) for name in _PAGE_NAMES]
    note: Final = f"Skipped {', '.join(_PAGE_NAMES)}, since the gateway serves its own pages at that URL."
    assert (note in capsys.readouterr().out) == (written == ["docs"])


@pytest.mark.parametrize(
    ("env_headers", "kept_env_headers"),
    [
        pytest.param('{ "X-LiteLLM-API-Key" = "GATEWAY_KEY" }', None, id="only the gateway key"),
        pytest.param(
            '{ x-litellm-api-key = "GATEWAY_KEY", x-trace = "TRACE_ID" }', {"x-trace": "TRACE_ID"}, id="another header"
        ),
    ],
)
def test_a_key_refresh_drops_the_gateway_key_codex_would_read_from_the_environment_over_the_new_one(
    tools: _Tools, env_headers: str, kept_env_headers: dict[str, str] | None
) -> None:
    tools.codex.parent.mkdir()
    tools.codex.write_text(
        f'[mcp_servers.docs]\nurl = "{_DOCS_URL}"\nenabled = false\nenv_http_headers = {env_headers}\n'
    )

    _refresh_docs_with_a_key()

    assert tools.codex_servers() == {
        "docs": {
            "url": _DOCS_URL,
            "http_headers": {HEADER: f"Bearer {VIRTUAL_KEY}"},
            "enabled": False,
            **({} if kept_env_headers is None else {"env_http_headers": kept_env_headers}),
        }
    }


def test_a_claude_file_saved_by_claude_code_while_this_ran_is_left_as_saved_and_codex_is_not_written(
    tools: _Tools,
) -> None:
    tools.claude.write_text(json.dumps({"numStartups": 1}))
    saved_meanwhile: Final = json.dumps({"numStartups": 2})

    def claude_code_saves_then_codex_answers() -> str | None:
        tools.claude.write_text(saved_meanwhile)
        return _codex_with_helpers()

    with pytest.raises(ClaudeSettingsError, match="changed while this ran"):
        configure_mcp_servers(
            _context(api_key=VIRTUAL_KEY),
            FakeSecretVault(),
            get=_serving("docs"),
            codex_version=claude_code_saves_then_codex_answers,
            codex_login=_login_readable,
        )

    assert tools.claude.read_text() == saved_meanwhile
    assert list(tools.claude.parent.iterdir()) == [tools.claude]
    assert not tools.codex.exists()


def test_a_codex_file_saved_by_codex_while_this_ran_is_left_as_saved(tools: _Tools) -> None:
    tools.codex.parent.mkdir()
    tools.codex.write_text('model = "gpt-codex"\n')
    saved_meanwhile: Final = 'model = "another-model"\n'

    def codex_saves_as_claude_code_lands(staged: str, target: str) -> None:
        tools.codex.write_text(saved_meanwhile)
        os.replace(staged, target)

    with pytest.raises(CodexSettingsError, match="changed while this ran"):
        configure_mcp_servers(
            _context(api_key=VIRTUAL_KEY),
            FakeSecretVault(),
            get=_serving("docs"),
            codex_version=_codex_with_helpers,
            codex_login=_login_readable,
            commit=codex_saves_as_claude_code_lands,
        )

    assert tools.codex.read_text() == saved_meanwhile
    assert list(tools.codex.parent.iterdir()) == [tools.codex]
    assert list(tools.claude_servers()) == ["docs"]


@pytest.fixture
def linked_tools(tools: _Tools, tmp_path: Path) -> _Tools:
    """Both settings files kept in a dotfiles checkout and linked into place."""
    dotfiles: Final = tmp_path / "dotfiles"
    dotfiles.mkdir()
    tools.codex.parent.mkdir()
    (dotfiles / "claude.json").write_text(json.dumps({"numStartups": 1}))
    (dotfiles / "config.toml").write_text('model = "gpt-codex"\n')
    tools.claude.symlink_to(dotfiles / "claude.json")
    tools.codex.symlink_to(dotfiles / "config.toml")
    return _Tools(dotfiles / "claude.json", dotfiles / "config.toml")


def test_a_key_lands_in_the_files_the_settings_links_point_at_and_the_user_is_told_where_it_lives(
    tools: _Tools, linked_tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    _refresh_docs_with_a_key()

    assert tools.claude.is_symlink() and tools.codex.is_symlink()
    assert not linked_tools.claude.is_symlink() and not linked_tools.codex.is_symlink()
    assert linked_tools.claude_servers() == {"docs": _static("docs")}
    assert json.loads(linked_tools.claude.read_text())["numStartups"] == 1
    assert linked_tools.codex_servers()["docs"]["http_headers"] == {HEADER: f"Bearer {VIRTUAL_KEY}"}
    notes: Final = capsys.readouterr().err
    for link, target in ((tools.claude, linked_tools.claude), (tools.codex, linked_tools.codex)):
        assert f"Note: {link} is a symlink to {target}, so your key now lives in that file." in notes


def test_a_login_writes_through_the_settings_links_and_has_no_key_to_warn_about(
    tools: _Tools, linked_tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    _run(tools, "login", "docs")

    assert tools.claude.is_symlink() and tools.codex.is_symlink()
    assert "headersHelper" in linked_tools.claude_servers()["docs"]
    assert "http_headers_helper" in linked_tools.codex_servers()["docs"]
    assert capsys.readouterr().err == ""


def test_a_login_rerun_that_keeps_every_entry_does_not_claim_the_login_is_now_the_credential(
    tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    _refresh_docs_with_a_key()
    written: Final = (tools.claude.read_bytes(), tools.codex.read_bytes())
    capsys.readouterr()

    _run(tools, "login", "docs")

    output: Final = capsys.readouterr().out
    assert (tools.claude.read_bytes(), tools.codex.read_bytes()) == written
    assert output.count("since your entry holds a static key: docs.") == 2
    assert "Credential:" not in output and "No key was written" not in output
    assert output.endswith("Nothing was written, so every entry keeps the credential it had.\n")


def test_a_codex_file_that_is_not_utf8_is_refused_instead_of_being_rewritten_in_another_encoding(
    tools: _Tools,
) -> None:
    before: Final = 'model = "gpt-codex" # caf\xe9\n'.encode("latin-1")
    tools.codex.parent.mkdir()
    tools.codex.write_bytes(before)

    with pytest.raises(CodexSettingsError, match="not valid UTF-8"):
        _refresh_docs_with_a_key()

    assert tools.codex.read_bytes() == before
    assert not tools.claude.exists()


@pytest.mark.parametrize(
    "after_the_entry",
    [
        pytest.param("\n# my notes on the next table\n" + _OTHER_TABLE, id="above another table"),
        pytest.param("\n\n# my notes on github\n" + _OTHER_SERVER, id="above another server"),
        pytest.param(_DOCS_TOOL_APPROVAL + "\n# my notes on the next table\n" + _OTHER_TABLE, id="below a sub-table"),
        pytest.param("\n# a closing note\n", id="at the end of the file"),
        pytest.param(_DOCS_RULES + "\n# my notes on the next table\n" + _OTHER_TABLE, id="below an array of tables"),
        pytest.param(
            _DOCS_RULES + '[mcp_servers.docs.rules.match]\ntool = "search"\n\n# my notes\n' + _OTHER_TABLE,
            id="below a table inside an array of tables",
        ),
    ],
)
def test_a_comment_the_user_wrote_under_a_refreshed_codex_entry_stays_where_it_was(
    tools: _Tools, after_the_entry: str
) -> None:
    tools.codex.parent.mkdir()
    tools.codex.write_text(f'[mcp_servers.docs]\nurl = "{_DOCS_URL}"\n{after_the_entry}')

    _refresh_docs_with_a_key()
    first: Final = tools.codex.read_text()
    _refresh_docs_with_a_key()

    comment: Final = next(line for line in after_the_entry.splitlines() if line.startswith("#"))
    following: Final = first.splitlines()[first.splitlines().index(comment) + 1 :]
    assert following == after_the_entry.split(comment + "\n")[1].splitlines()
    assert first.endswith("\n")
    assert tools.codex.read_text() == first


@pytest.mark.parametrize(
    "before",
    [
        pytest.param(_OTHER_TABLE + f'[mcp_servers.docs]\nurl = "{_DOCS_URL}"', id="entry last with no newline"),
        pytest.param(f'[mcp_servers.docs]\nurl = "{_DOCS_URL}"\n' + _OTHER_TABLE, id="no blank line after the entry"),
        pytest.param(
            _OTHER_TABLE + f'[mcp_servers.docs]\nurl = "{_DOCS_URL}"\n' + _DOCS_TOOL_APPROVAL,
            id="entry with a sub-table",
        ),
    ],
)
def test_a_run_that_refreshes_one_codex_entry_and_adds_another_writes_what_a_rerun_writes(
    tools: _Tools, before: str
) -> None:
    tools.codex.parent.mkdir()
    tools.codex.write_text(before)

    _refresh_docs_with_a_key(("jira", "docs"))
    first: Final = tools.codex.read_bytes()
    _refresh_docs_with_a_key(("jira", "docs"))

    assert sorted(tools.codex_servers()) == ["docs", "jira"]
    assert tools.codex.read_bytes() == first


def test_a_codex_file_the_user_keeps_without_a_final_newline_gets_none(tools: _Tools) -> None:
    tools.codex.parent.mkdir()
    tools.codex.write_text(f'[mcp_servers.docs]\nurl = "{_DOCS_URL}"\n\n' + _OTHER_TABLE.rstrip("\n"))

    _refresh_docs_with_a_key()

    assert tools.codex.read_text().endswith(_OTHER_TABLE.rstrip("\n"))


def test_a_codex_layout_the_toml_writer_cannot_place_a_table_in_is_refused_with_the_file_left_alone(
    tools: _Tools,
) -> None:
    before: Final = "\n".join(
        (
            f'[mcp_servers.docs]\nurl = "{_DOCS_URL}"\n',
            _OTHER_TABLE,
            f'[mcp_servers.jira]\nurl = "{GATEWAY}/jira/mcp"\n',
            _DOCS_TOOL_APPROVAL,
        )
    )
    tools.codex.parent.mkdir()
    tools.codex.write_text(before)

    with pytest.raises(CodexSettingsError, match="cannot update in place"):
        _refresh_docs_with_a_key(("docs", "jira"))

    assert tools.codex.read_text() == before
    assert not tools.claude.exists()


def test_a_linked_settings_file_the_run_leaves_alone_draws_no_note_about_the_key(
    tools: _Tools, linked_tools: _Tools, capsys: pytest.CaptureFixture[str]
) -> None:
    theirs: Final = {"mcpServers": {"docs": {"type": "http", "url": "https://elsewhere.example/mcp"}}}
    linked_tools.claude.write_text(json.dumps(theirs))

    _refresh_docs_with_a_key()

    assert json.loads(linked_tools.claude.read_text()) == theirs
    notes: Final = capsys.readouterr().err
    assert notes.count("Note:") == 1
    assert f"Note: {tools.codex} is a symlink to {linked_tools.codex}" in notes
