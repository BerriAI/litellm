from pathlib import Path
from typing import Final

import pytest
from click.testing import CliRunner

from litellm.proxy.client.cli import cli
from litellm.proxy.client.cli.commands.update import (
    CHECK_INTERVAL_SECONDS,
    UpdateState,
    background_update,
    latest_stable_version,
    notify_and_schedule_update,
    package_manager_env,
    read_state,
    upgrade_command,
    write_state,
)

NOW: Final = 1_800_000_000.0
UNPINNED: Final = '[tool]\nrequirements = [{ name = "litellm", extras = ["cli"] }]\n'
UV: Final = "/opt/uv/bin/uv"
UPGRADE: Final = (UV, "tool", "upgrade", "litellm")


def _which_uv(name: str) -> str | None:
    return UV if name == "uv" else None


def _tool_env(tmp_path: Path, receipt: str | None) -> Path:
    if receipt is not None:
        (tmp_path / "uv-receipt.toml").write_text(receipt, encoding="utf-8")
    return tmp_path


def _launch(state_path: Path, *, subcommand: str | None = "claude", interactive: bool = True, ci: bool = False):
    spawned: Final[list[bool]] = []
    notices: Final[list[str]] = []
    notify_and_schedule_update(
        subcommand,
        interactive=interactive,
        environ={"CI": "true"} if ci else {},
        now=NOW,
        state_path=state_path,
        installed="1.110.0",
        spawn=lambda: spawned.append(True),
        notify=notices.append,
    )
    return len(spawned), notices


def _background(tmp_path: Path, *, receipt: str | None = UNPINNED, latest: str | None = "1.111.0", auto_update=True):
    ran: Final[list[tuple[str, ...]]] = []
    state_path: Final = tmp_path / "state" / "update_check.json"
    background_update(
        state_path=state_path,
        prefix=_tool_env(tmp_path, receipt),
        auto_update=auto_update,
        installed="1.110.0",
        fetch_latest=lambda: latest,
        run=ran.append,
        which=_which_uv,
    )
    return ran, read_state(state_path)


@pytest.mark.parametrize(
    "receipt",
    [
        None,
        "not = [toml",
        '[tool]\nrequirements = [{ name = "litellm", extras = ["cli"], specifier = "==1.110.0" }]\n',
        '[tool]\nrequirements = [{ name = "litellm", git = "https://github.com/BerriAI/litellm.git?rev=main" }]\n',
        '[tool]\nrequirements = [{ name = "litellm", editable = "/src/litellm" }]\n',
        '[tool]\nrequirements = [{ name = "ruff" }]\n',
    ],
)
def test_an_install_that_is_not_an_unpinned_uv_tool_is_never_upgraded(tmp_path: Path, receipt: str | None):
    assert upgrade_command(_tool_env(tmp_path, receipt), _which_uv) is None
    assert _background(tmp_path, receipt=receipt)[0] == []


def test_an_unpinned_uv_tool_without_uv_on_the_machine_is_not_upgraded(tmp_path: Path):
    assert upgrade_command(_tool_env(tmp_path, UNPINNED), lambda name: None) is None


def test_background_update_upgrades_an_unpinned_uv_tool_to_a_newer_release(tmp_path: Path):
    ran, state = _background(tmp_path)
    assert ran == [UPGRADE]
    assert state.latest_version == "1.111.0"


@pytest.mark.parametrize("latest", ["1.110.0", "1.109.5", "not-a-version", None])
def test_background_update_leaves_the_install_alone_without_a_newer_release(tmp_path: Path, latest: str | None):
    assert _background(tmp_path, latest=latest)[0] == []


def test_auto_update_turned_off_still_records_the_latest_release_but_does_not_upgrade(tmp_path: Path):
    ran, state = _background(tmp_path, auto_update=False)
    assert ran == []
    assert state.latest_version == "1.111.0"


def test_first_interactive_launch_starts_one_check_and_the_next_waits_a_day(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    assert _launch(state_path) == (1, [])
    assert _launch(state_path) == (0, [])
    write_state(state_path, UpdateState(checked_at=NOW - CHECK_INTERVAL_SECONDS))
    assert _launch(state_path) == (1, [])


def test_a_known_newer_release_is_announced_on_every_interactive_launch(tmp_path: Path):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(checked_at=NOW, latest_version="1.111.0"))
    spawned, notices = _launch(state_path)
    assert spawned == 0
    assert notices == ["lite 1.111.0 is available (you have 1.110.0). Run `lite update` to upgrade."]


@pytest.mark.parametrize(
    "quiet",
    [{"interactive": False}, {"ci": True}, {"subcommand": "update"}],
)
def test_scripts_ci_and_lite_update_itself_get_no_notice_and_no_check(tmp_path: Path, quiet: dict[str, bool | str]):
    state_path: Final = tmp_path / "update_check.json"
    write_state(state_path, UpdateState(latest_version="1.111.0"))
    assert _launch(state_path, **quiet) == (0, [])
    assert read_state(state_path).checked_at == 0


@pytest.mark.parametrize(
    ("project", "expected"),
    [
        ({"info": {"version": "1.111.1", "yanked": False}}, "1.111.1"),
        ({"info": {"version": "1.111.1", "yanked": True}}, None),
        ({"message": "Not Found"}, None),
    ],
)
def test_latest_stable_version_skips_yanked_and_malformed_projects(project: dict[str, object], expected: str | None):
    assert latest_stable_version(project) == expected


def test_lite_update_refuses_to_touch_an_install_it_does_not_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("sys.prefix", str(tmp_path))
    result: Final = CliRunner().invoke(cli, ["update"])
    assert result.exit_code == 1
    assert "pip install --upgrade 'litellm[cli]'" in result.output


def test_auto_update_config_defaults_on_and_can_be_turned_off():
    from litellm.proxy.client.cli.commands.config import auto_update_enabled

    assert auto_update_enabled() is True
    assert CliRunner().invoke(cli, ["config", "set", "auto_update", "off"]).exit_code == 0
    assert auto_update_enabled() is False


def test_uv_never_sees_the_proxy_credentials():
    environ: Final = {"PATH": "/usr/bin", "LITELLM_PROXY_API_KEY": "proxy-key", "LITELLM_PROXY_URL": "http://proxy"}
    assert package_manager_env(environ) == {"PATH": "/usr/bin"}
