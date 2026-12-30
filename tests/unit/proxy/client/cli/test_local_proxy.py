"""Unit tests for `lite --local` local proxy attach/spawn and interactive model picker."""

import io
import json
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
import os
import subprocess
import sys
from pathlib import Path
from typing import Final
from unittest.mock import MagicMock, patch

import pytest
import requests
from filelock import FileLock, Timeout

from litellm.proxy.client.cli.commands.local_proxy import (
    LOCAL_API_KEY,
    LocalProxyError,
    ensure_local_proxy,
    fetch_local_models,
    has_explicit_model_arg,
    is_local_proxy_running,
    local_model_launch_overrides,
    local_proxy_is_running,
    local_proxy_url,
    no_upgrade_while_the_proxy_boots,
    pick_local_model,
)


def _response(status_code: int, payload: dict[str, object] | None = None, *, text: str = "") -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = payload if payload is not None else {}
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}")
    return resp


def test_is_local_proxy_running_returns_true_on_healthy_liveliness() -> None:
    calls: list[str] = []

    def fake_get(url: str, *, timeout: float) -> MagicMock:
        calls.append(url)
        return _response(200, text='"I\'m alive!"')

    assert is_local_proxy_running("http://127.0.0.1:4000", get=fake_get) is True
    assert calls == ["http://127.0.0.1:4000/health/liveliness"]


def test_is_local_proxy_running_rejects_unrelated_404_server() -> None:
    def fake_get(url: str, *, timeout: float) -> MagicMock:
        return _response(404, text="Not Found")

    assert is_local_proxy_running("http://127.0.0.1:4000", get=fake_get) is False


def test_is_local_proxy_running_rejects_unrelated_200_html_server() -> None:
    def fake_get(url: str, *, timeout: float) -> MagicMock:
        return _response(200, payload={"hello": "world"}, text="<html>unrelated app</html>")

    assert is_local_proxy_running("http://127.0.0.1:4000", get=fake_get) is False


def test_is_local_proxy_running_returns_false_on_connection_error() -> None:
    def fake_get(url: str, *, timeout: float) -> MagicMock:
        raise requests.ConnectionError("refused")

    assert is_local_proxy_running("http://127.0.0.1:4000", get=fake_get) is False


def test_ensure_local_proxy_attaches_when_already_running_with_verified_token() -> None:
    url, token, proc = ensure_local_proxy(
        port=4321,
        explicit_api_key="verified-local-token",
        is_running=lambda candidate: candidate == "http://127.0.0.1:4321",
        verify_token=lambda candidate, tok: candidate == "http://127.0.0.1:4321" and tok == "verified-local-token",
        has_proxy_runtime=lambda: False,
    )
    assert url == "http://127.0.0.1:4321"
    assert token == "verified-local-token"
    assert proc is None


def test_ensure_local_proxy_refuses_unverified_listener() -> None:
    with pytest.raises(LocalProxyError, match="Refusing to attach to an unverified listener"):
        ensure_local_proxy(
            port=4321,
            is_running=lambda _: True,
            resolve_token=lambda _explicit, _port: None,
            has_proxy_runtime=lambda: True,
        )


def test_ensure_local_proxy_fails_with_uvx_hint_when_cli_only() -> None:
    with pytest.raises(LocalProxyError, match=r"uvx 'litellm\[proxy\]' --local --port 4567"):
        ensure_local_proxy(
            port=4567,
            is_running=lambda _: False,
            has_proxy_runtime=lambda: False,
        )


def test_ensure_local_proxy_spawns_and_waits_for_readiness(monkeypatch: pytest.MonkeyPatch, tmp_path: object) -> None:
    from pathlib import Path

    assert isinstance(tmp_path, Path)
    monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
    monkeypatch.setenv("PYTHONPATH", "/untrusted/workspace")
    monkeypatch.setenv("LITELLM_LOCAL_STATE_DIR", str(tmp_path))
    checks = iter([False, False, True])
    rendezvous_tokens = iter([None, None, "rendezvous-token-from-child"])
    fake_proc = MagicMock()
    fake_proc.poll.return_value = None
    captured_cmd: list[list[str]] = []
    captured_env: list[object] = []
    captured_cwd: list[object] = []

    def _fake_popen(cmd: list[str], **kwargs: object) -> MagicMock:
        captured_cmd.append(cmd)
        captured_env.append(kwargs.get("env"))
        captured_cwd.append(kwargs.get("cwd"))
        return fake_proc

    url, token, proc = ensure_local_proxy(
        port=4000,
        poll_interval_s=0.0,
        is_running=lambda _: next(checks),
        resolve_token=lambda _explicit, _port: next(rendezvous_tokens),
        verify_token=lambda _u, tok: tok == "rendezvous-token-from-child",
        has_proxy_runtime=lambda: True,
        popen=_fake_popen,
        boot_guard=nullcontext,
    )
    assert url == local_proxy_url(4000)
    assert token == "rendezvous-token-from-child"
    assert isinstance(captured_env[0], dict)
    assert "PYTHONPATH" not in captured_env[0]
    assert "LITELLM_MASTER_KEY" not in captured_env[0]
    assert captured_cwd == [str(tmp_path)]
    assert "-I" not in captured_cmd[0]
    assert captured_cmd[0][1:4] == ["-P", "-m", "litellm.proxy.proxy_cli"]
    assert proc is fake_proc


def test_ensure_local_proxy_reports_early_exit_stderr() -> None:
    fake_proc = MagicMock()
    fake_proc.poll.return_value = 1
    fake_proc.stderr = io.BytesIO(b"No provider API keys were detected")

    with pytest.raises(LocalProxyError, match="No provider API keys were detected"):
        ensure_local_proxy(
            port=4000,
            poll_interval_s=0.0,
            is_running=lambda _: False,
            has_proxy_runtime=lambda: True,
            popen=lambda cmd, **kwargs: fake_proc,
        )


def test_fetch_local_models_parses_sorted_ids() -> None:
    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> MagicMock:
        assert headers == {"Authorization": f"Bearer {LOCAL_API_KEY}"}
        return _response(200, {"data": [{"id": "openai/*"}, {"id": "anthropic/*"}, {"id": "ollama/llama3.2"}]})

    assert fetch_local_models("http://127.0.0.1:4000", get=fake_get) == (
        "anthropic/*",
        "ollama/llama3.2",
        "openai/*",
    )


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--model", "openai/gpt-4o"], True),
        (["-m", "openai/gpt-4o"], True),
        (["--model=anthropic/claude-sonnet-4-6"], True),
        (["--verbose", "fix", "tests"], False),
        ([], False),
    ],
)
def test_has_explicit_model_arg(args: list[str], expected: bool) -> None:
    assert has_explicit_model_arg(args) is expected


def test_pick_local_model_returns_none_non_interactively() -> None:
    assert (
        pick_local_model(
            "http://127.0.0.1:4000",
            binary="claude",
            interactive=False,
            fetch_models=lambda _u, _k: ("openai/*",),
        )
        is None
    )


def test_pick_local_model_prompts_for_model_name_when_wildcard_selected() -> None:
    fuzzy_prompt = MagicMock()
    fuzzy_prompt.execute.return_value = "openai/*"
    text_prompt = MagicMock()
    text_prompt.execute.return_value = "gpt-4o"

    with (
        patch("InquirerPy.inquirer.fuzzy", return_value=fuzzy_prompt),
        patch("InquirerPy.inquirer.text", return_value=text_prompt),
    ):
        chosen = pick_local_model(
            "http://127.0.0.1:4000",
            binary="claude",
            interactive=True,
            fetch_models=lambda _u, _k: ("openai/*", "ollama/llama3.2"),
        )

    assert chosen == "openai/gpt-4o"


def test_pick_local_model_returns_exact_model_without_second_prompt() -> None:
    fuzzy_prompt = MagicMock()
    fuzzy_prompt.execute.return_value = "ollama/llama3.2"

    with patch("InquirerPy.inquirer.fuzzy", return_value=fuzzy_prompt):
        chosen = pick_local_model(
            "http://127.0.0.1:4000",
            binary="codex",
            interactive=True,
            fetch_models=lambda _u, _k: ("openai/*", "ollama/llama3.2"),
        )

    assert chosen == "ollama/llama3.2"


def test_local_model_launch_overrides_maps_each_harness() -> None:
    claude_env, claude_args = local_model_launch_overrides("claude", "openai/gpt-4o")
    assert claude_env == {
        "ANTHROPIC_MODEL": "openai/gpt-4o",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "openai/gpt-4o",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "openai/gpt-4o",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "openai/gpt-4o",
    }
    assert claude_args == ("--model", "openai/gpt-4o")

    codex_env, codex_args = local_model_launch_overrides("codex", "anthropic/claude-sonnet-4-6")
    assert codex_env == {}
    assert codex_args == ("--model", "anthropic/claude-sonnet-4-6")

    opencode_env, opencode_args = local_model_launch_overrides("opencode", "ollama/llama3.2")
    assert opencode_env == {}
    assert opencode_args == ("--model", "litellm/ollama/llama3.2")


def test_resolve_launch_target_preserves_skip_verify_and_explicit_api_key() -> None:
    import click

    from litellm.proxy.client.cli.commands.agents import _resolve_launch_target

    ctx = click.Context(
        click.Command("opencode"),
        obj={"base_url": "http://127.0.0.1:4000", "api_key": "explicit-local-key"},
    )
    with patch(
        "litellm.proxy.client.cli.commands.local_proxy.ensure_local_proxy",
        return_value=("http://127.0.0.1:4000", "explicit-local-key", None),
    ) as mock_ensure:
        target = _resolve_launch_target(
            ctx,
            "opencode",
            (),
            skip_verify=False,
            started_interactive=False,
            local=True,
            local_port=4000,
        )

    assert target.skip_verify is False
    assert target.api_key == "explicit-local-key"
    mock_ensure.assert_called_once_with(port=4000, explicit_api_key="explicit-local-key")


def test_resolve_up_target_forwards_explicit_api_key_in_local_mode() -> None:
    import click

    from litellm.proxy.client.cli.commands.up import _resolve_up_target

    ctx = click.Context(
        click.Command("up"),
        obj={"base_url": "http://127.0.0.1:4000", "api_key": "explicit-up-key"},
    )
    with patch(
        "litellm.proxy.client.cli.commands.local_proxy.ensure_local_proxy",
        return_value=("http://127.0.0.1:4000", "explicit-up-key", None),
    ) as mock_ensure:
        url, key, proc = _resolve_up_target(ctx, local=True, local_port=4000)

    assert url == "http://127.0.0.1:4000"
    assert key == "explicit-up-key"
    assert proc is None
    mock_ensure.assert_called_once_with(port=4000, explicit_api_key="explicit-up-key")


def test_explicit_cli_api_key_ignores_stored_remote_login_and_env() -> None:
    import click

    from litellm.proxy.client.cli.commands.local_proxy import explicit_cli_api_key

    root_cmd = click.Command("lite", params=[click.Option(["--api-key"], envvar="LITELLM_PROXY_API_KEY")])

    stored_ctx = click.Context(
        root_cmd,
        obj={
            "base_url": "https://remote.example.test",
            "api_key": "remote-stored-token",
            "api_key_from_token_file": True,
        },
    )
    assert explicit_cli_api_key(stored_ctx) is None

    env_ctx = click.Context(
        root_cmd,
        obj={
            "base_url": "https://remote.example.test",
            "api_key": "remote-env-token",
            "api_key_from_token_file": False,
        },
    )
    env_ctx.set_parameter_source("api_key", click.core.ParameterSource.ENVIRONMENT)
    assert explicit_cli_api_key(env_ctx) is None

    cli_ctx = click.Context(
        root_cmd,
        obj={
            "base_url": "http://127.0.0.1:4000",
            "api_key": "explicit-flag-token",
            "api_key_from_token_file": False,
        },
    )
    cli_ctx.set_parameter_source("api_key", click.core.ParameterSource.COMMANDLINE)
    assert explicit_cli_api_key(cli_ctx) == "explicit-flag-token"


def test_loopback_get_disables_env_proxies() -> None:
    from litellm.proxy.client.cli.commands.local_proxy import _loopback_get

    seen_trust_env: list[bool] = []

    class _FakeSession:
        def __init__(self) -> None:
            self.trust_env = True

        def __enter__(self) -> "_FakeSession":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def get(self, url: str, *, headers: object = None, timeout: float = 1.0) -> MagicMock:
            seen_trust_env.append(self.trust_env)
            return _response(200, {"object": "list", "data": []})

    with patch("litellm.proxy.client.cli.commands.local_proxy.requests.Session", return_value=_FakeSession()):
        resp = _loopback_get("http://127.0.0.1:4000/v1/models", headers={"X-Probe": "1"})

    assert resp.status_code == 200
    assert seen_trust_env == [False]


def test_run_agent_overlays_saved_remote_claude_proxy_for_local_launch(tmp_path: object) -> None:
    import json
    from pathlib import Path

    from litellm.proxy.client.cli.commands.agents import run_agent

    assert isinstance(tmp_path, Path)
    written: dict[str, str] = {}
    launched: dict[str, object] = {}

    def _read_settings(_path: Path) -> dict[str, object]:
        return {
            "env": {
                "ANTHROPIC_BASE_URL": "https://remote-proxy.example.test",
                "ANTHROPIC_AUTH_TOKEN": "saved-remote-token",
            },
            "model": "remote-pinned-model",
        }

    def _write_overlay(name: str, text: str, _env: object) -> Path:
        overlay_path = tmp_path / name
        written[name] = text
        return overlay_path

    def _launcher(_binary: str, argv: list[str], env: object) -> None:
        launched["argv"] = argv
        launched["env"] = env

    run_agent(
        "http://127.0.0.1:4000",
        "local-session-token",
        ["claude", "--model", "openai/gpt-4o"],
        skip_verify=True,
        which=lambda _name: "/usr/bin/claude",
        read_settings=_read_settings,
        write_overlay=_write_overlay,
        launcher=_launcher,
        project_dir=tmp_path,
    )

    assert len(written) == 1
    overlay = json.loads(next(iter(written.values())))
    assert overlay["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:4000"
    assert overlay["env"]["ANTHROPIC_AUTH_TOKEN"] == "local-session-token"
    argv = launched["argv"]
    assert isinstance(argv, list)
    assert "--settings" in argv
    assert "--model" in argv
    assert "openai/gpt-4o" in argv


def test_run_agent_overlays_stale_claude_token_on_same_local_url(tmp_path: object) -> None:
    import json
    from pathlib import Path

    from litellm.proxy.client.cli.commands.agents import run_agent

    assert isinstance(tmp_path, Path)
    written: dict[str, str] = {}

    def _read_settings(_path: Path) -> dict[str, object]:
        return {
            "env": {
                "ANTHROPIC_BASE_URL": "http://127.0.0.1:4000",
                "ANTHROPIC_AUTH_TOKEN": "stale-local-token",
            },
        }

    def _write_overlay(name: str, text: str, _env: object) -> Path:
        written[name] = text
        return tmp_path / name

    run_agent(
        "http://127.0.0.1:4000",
        "fresh-local-token",
        ["claude"],
        skip_verify=True,
        which=lambda _name: "/usr/bin/claude",
        read_settings=_read_settings,
        write_overlay=_write_overlay,
        launcher=lambda _binary, _argv, _env: None,
        project_dir=tmp_path,
    )

    assert len(written) == 1
    overlay = json.loads(next(iter(written.values())))
    assert overlay["env"]["ANTHROPIC_AUTH_TOKEN"] == "fresh-local-token"


def test_managed_command_uses_windows_shim_escaping_on_win32(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.client.cli.commands.local_proxy import _managed_command

    monkeypatch.setattr("litellm.proxy.client.cli.commands.local_proxy.sys.platform", "win32")
    cmd = _managed_command(r"C:\npm\claude.cmd", ["claude", "--model", "ollama/m&calc.exe"])
    assert isinstance(cmd, str)
    assert "cmd.exe" in cmd.lower()
    assert '"--model"' in cmd
    assert '"ollama/m&calc.exe"' in cmd


def test_read_local_proxy_rendezvous_rejects_and_removes_stale_dead_pid(tmp_path: object) -> None:
    import json
    from pathlib import Path

    from litellm.proxy.client.cli.commands.local_proxy import read_local_proxy_rendezvous

    assert isinstance(tmp_path, Path)
    rendezvous = tmp_path / "local-proxy-4123.json"
    rendezvous.write_text(
        json.dumps({"pid": 999_999_999, "host": "127.0.0.1", "port": 4123, "token": "stale-token"}),
        encoding="utf-8",
    )
    rendezvous.chmod(0o600)

    assert read_local_proxy_rendezvous(4123, environ={"LITELLM_LOCAL_STATE_DIR": str(tmp_path)}) is None
    assert not rendezvous.exists()


def test_verify_local_proxy_token_rejects_unauthenticated_proxy() -> None:
    from litellm.proxy.client.cli.commands.local_proxy import verify_local_proxy_token

    expected_token = "tok-" + "valid"
    expected_auth = " ".join(("Bearer", expected_token))

    def _open_get(_url: str, **_kwargs: object) -> requests.Response:
        return _response(200, {"object": "list", "data": []})

    assert verify_local_proxy_token("http://127.0.0.1:4000", expected_token, get=_open_get) is False

    def _auth_get(_url: str, **kwargs: object) -> requests.Response:
        headers = kwargs.get("headers")
        if isinstance(headers, dict) and headers.get("Authorization") == expected_auth:
            return _response(200, {"object": "list", "data": []})
        return _response(401, {"error": "unauthorized"})

    assert verify_local_proxy_token("http://127.0.0.1:4000", expected_token, get=_auth_get) is True
    assert verify_local_proxy_token("http://127.0.0.1:4000", "wrong-tok", get=_auth_get) is False


def test_resolve_local_api_key_requires_owned_rendezvous_before_using_master_key(tmp_path: object) -> None:
    import json
    import os
    from pathlib import Path

    from litellm.proxy.client.cli.commands.local_proxy import resolve_local_api_key

    assert isinstance(tmp_path, Path)
    env_with_master = {
        "LITELLM_LOCAL_STATE_DIR": str(tmp_path),
        "LITELLM_MASTER_KEY": "env-master-key",
    }
    assert resolve_local_api_key(port=4125, environ=env_with_master) is None

    rendezvous = tmp_path / "local-proxy-4125.json"
    rendezvous.write_text(
        json.dumps({"pid": os.getpid(), "host": "127.0.0.1", "port": 4125, "token": "ephemeral-tok"}),
        encoding="utf-8",
    )
    rendezvous.chmod(0o600)
    assert resolve_local_api_key(port=4125, environ=env_with_master) == "ephemeral-tok"

    rendezvous.write_text(
        json.dumps({"pid": os.getpid(), "host": "127.0.0.1", "port": 4125, "token": ""}),
        encoding="utf-8",
    )
    assert resolve_local_api_key(port=4125, environ=env_with_master) == "env-master-key"


def test_user_connection_rejects_explicit_local_port() -> None:
    from click.testing import CliRunner

    from litellm.proxy.client.cli.main import cli

    runner = CliRunner()
    result = runner.invoke(cli, ["claude", "--user-connection", "work", "--local-port", "4123"])
    assert result.exit_code != 0
    assert "Use --user-connection NAME alone" in result.output


def test_claude_settings_model_pin_triggers_overlay(tmp_path: object) -> None:
    import json
    from pathlib import Path

    from litellm.proxy.client.cli.commands.agents import (
        _claude_settings_override_model,
        _launch_key_overlay_args,
    )

    assert isinstance(tmp_path, Path)
    saved = {
        "model": "claude-opus-4-6",
        "theme": "dark",
        "env": {
            "ANTHROPIC_MODEL": "claude-opus-4-6",
            "ANTHROPIC_DEFAULT_SONNET_MODEL": "claude-sonnet-4-6",
            "CUSTOM_FLAG": "1",
        },
    }

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps(saved), encoding="utf-8")
    env = {
        "CLAUDE_CONFIG_DIR": str(tmp_path),
        "ANTHROPIC_MODEL": "openai/gpt-4o-mini",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "openai/gpt-4o-mini",
    }
    assert (
        _claude_settings_override_model(lambda p: json.loads(p.read_text()) if p.exists() else {}, env, tmp_path)
        is True
    )

    written: dict[str, str] = {}

    def _capture_overlay(name: str, text: str, _env: object) -> Path:
        written[name] = text
        return tmp_path / name

    args, _rest = _launch_key_overlay_args(
        ["claude"],
        "http://127.0.0.1:4000",
        "local-tok",
        True,
        env,
        _capture_overlay,
        override_saved_model=True,
    )
    assert args[0] == "--settings"
    overlay_payload = json.loads(next(iter(written.values())))
    assert overlay_payload["model"] == "openai/gpt-4o-mini"
    assert overlay_payload["env"]["ANTHROPIC_MODEL"] == "openai/gpt-4o-mini"

    written.clear()
    _launch_key_overlay_args(
        ["claude"],
        "https://proxy.example.com",
        "remote-tok",
        True,
        env,
        _capture_overlay,
        override_saved_model=False,
    )
    remote_overlay = json.loads(next(iter(written.values())))
    assert "model" not in remote_overlay
    assert "ANTHROPIC_MODEL" not in remote_overlay["env"]


def _rendezvous(state_dir: Path, port: int, pid: int) -> None:
    path: Final = state_dir / f"local-proxy-{port}.json"
    path.write_text(json.dumps({"pid": pid, "port": port, "token": "rendezvous-token"}), encoding="utf-8")
    path.chmod(0o600)


def _exited_pid() -> int:
    process: Final = subprocess.Popen((sys.executable, "-I", "-c", "pass"))
    process.wait()
    return process.pid


@pytest.mark.skipif(sys.platform == "win32", reason="lite only upgrades itself on macOS and Linux")
def test_a_local_proxy_on_any_port_counts_as_running_while_its_process_lives(tmp_path: Path) -> None:
    _rendezvous(tmp_path, 4123, os.getpid())
    assert local_proxy_is_running({"LITELLM_LOCAL_STATE_DIR": str(tmp_path)}) is True


@pytest.mark.skipif(sys.platform == "win32", reason="lite only upgrades itself on macOS and Linux")
def test_a_local_proxy_whose_process_exited_does_not_count_as_running(tmp_path: Path) -> None:
    _rendezvous(tmp_path, 4123, _exited_pid())
    assert local_proxy_is_running({"LITELLM_LOCAL_STATE_DIR": str(tmp_path)}) is False


def test_no_local_proxy_state_folder_means_no_local_proxy(tmp_path: Path) -> None:
    assert local_proxy_is_running({"LITELLM_LOCAL_STATE_DIR": str(tmp_path / "missing")}) is False


def test_a_local_proxy_starts_only_while_lites_upgrade_is_held_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_STATE_DIR", str(tmp_path))
    events: Final[list[str]] = []
    checks: Final = iter([False, True])

    @contextmanager
    def boot_guard() -> Iterator[None]:
        events.append("upgrade held off")
        yield
        events.append("upgrade allowed")

    def popen(cmd: list[str], **kwargs: object) -> MagicMock:
        events.append("proxy started")
        proc: Final = MagicMock()
        proc.poll.return_value = None
        return proc

    ensure_local_proxy(
        port=4123,
        poll_interval_s=0.0,
        is_running=lambda _: next(checks),
        resolve_token=lambda _explicit, _port: "rendezvous-token",
        verify_token=lambda _u, _tok: True,
        has_proxy_runtime=lambda: True,
        popen=popen,
        boot_guard=boot_guard,
    )
    assert events == ["upgrade held off", "proxy started", "upgrade allowed"]


def test_lites_upgrade_lock_is_held_while_a_local_proxy_boots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    with no_upgrade_while_the_proxy_boots():
        with pytest.raises(Timeout):
            FileLock(str(tmp_path / ".litellm" / "upgrade.lock"), timeout=0).acquire()
    with FileLock(str(tmp_path / ".litellm" / "upgrade.lock"), timeout=0):
        pass
