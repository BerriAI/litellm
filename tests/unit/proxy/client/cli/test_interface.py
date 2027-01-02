from collections.abc import Mapping
from typing import Final

import click
import pytest
from click.testing import CliRunner, Result

from litellm._version import version as litellm_version
from litellm.proxy.client.cli import cli
from litellm.proxy.client.cli.interface import interactive_shell, run_shell_line
from litellm.proxy.client.cli.presentation import _color_tool_marks, _split_menu_columns, show_next

GATEWAY: Final = "https://gateway.example.com"


def _shell(*lines: str, env: Mapping[str, str] | None = None) -> Result:
    """Type each line into a bare `lite` shell against the gateway, then quit"""
    typed: Final = "".join(f"{line}\n" for line in (*lines, "quit"))
    return CliRunner(env=env).invoke(
        cli, ["--base-url", GATEWAY, "--api-key", "sk-shell"], input=typed, prog_name="lite"
    )


@pytest.fixture
def credentials_endpoint(requests_mock):
    return requests_mock.get(
        f"{GATEWAY}/credentials",
        json={"credentials": [{"credential_name": "shared-openai", "credential_info": {}}]},
    )


def test_welcome_shows_the_configured_gateway_and_keeps_the_command_catalog_behind_help():
    welcome = _shell()
    help_screen = _shell("help")

    assert welcome.exit_code == help_screen.exit_code == 0
    assert "Gateway console" in welcome.output
    assert GATEWAY in welcome.output
    assert "login   |   models list   |   configure   |   help" in welcome.output
    assert "lite > " in welcome.output
    assert "Available commands:" not in welcome.output
    assert "Set up Claude Code, Codex, or Antigravity" in help_screen.output


def test_welcome_remains_readable_on_a_legacy_windows_encoding():
    result: Final = CliRunner(charset="cp1252").invoke(cli, ["--base-url", GATEWAY], input="quit\n")

    assert result.exit_code == 0, result.output
    assert "##  LiteLLM   Gateway console" in result.output
    assert f"Connected to LiteLLM server: {GATEWAY}" in result.output


def test_tool_mark_colors_preserve_the_selected_row_style():
    assert _color_tool_marks(
        [("class:pointer", "✻  Claude Code"), ("", "⌘  Codex"), ("", "Λ  Antigravity"), ("", "□  OpenCode")]
    ) == [
        ("class:pointer #d97757", "✻"),
        ("class:pointer", "  Claude Code"),
        (" #e8e8e8", "⌘"),
        ("", "  Codex"),
        (" #749bff", "Λ"),
        ("", "  Antigravity"),
        (" #cfcecd", "□"),
        ("", "  OpenCode"),
    ]


def test_menu_columns_dim_the_description_without_dimmed_selection():
    assert _split_menu_columns([("class:pointer", "Λ  Antigravity   \tGoogle subscription or gateway")]) == [
        ("class:pointer", "Λ  Antigravity   "),
        ("#858d9e", "Google subscription or gateway"),
    ]


def test_setup_next_panel_explains_how_to_reuse_or_remove_saved_routing():
    result: Final = CliRunner().invoke(click.command()(lambda: show_next("03")))

    assert result.exit_code == 0, result.output
    assert "03  Next" in result.output
    assert "agy                            Open Antigravity with saved routing" in result.output
    assert "lite unconfigure antigravity   Remove saved routing" in result.output


def test_a_group_typed_alone_prints_its_own_usage_and_opens_a_prompt_inside_it(credentials_endpoint):
    result: Final = _shell("credentials", "list")

    assert "Usage: lite credentials [OPTIONS] COMMAND [ARGS]..." in result.output
    assert "lite lite" not in result.output
    assert "credentials > " in result.output
    assert "Unknown command" not in result.output
    assert credentials_endpoint.call_count == 1
    assert credentials_endpoint.last_request.headers["Authorization"] == "Bearer sk-shell"


@pytest.mark.parametrize(
    "lines",
    [
        ("credentials list",),
        ("lite credentials list",),
        ("credentials", "list"),
        ("credentials", "credentials list"),
        ("credentials", "lite credentials list"),
    ],
)
def test_every_spelling_of_a_group_subcommand_runs_it(lines, credentials_endpoint):
    result: Final = _shell(*lines)

    assert "Unknown command" not in result.output
    assert "shared-openai" in result.output
    assert credentials_endpoint.call_count == 1


@pytest.mark.parametrize(
    "create_line",
    [
        """create shell-made --info '{"custom_llm_provider": "openai"}' --values '{"api_key": "YWJjZA==", "organization": "b3Jn"}'""",
        """create shell-made --info {"custom_llm_provider":"openai"} --values {"api_key":"YWJjZA==","organization":"b3Jn"}""",
        """create shell-made --info={"custom_llm_provider":"openai"} --values={"api_key":"YWJjZA==","organization":"b3Jn"}""",
        """create shell-made --info='{"custom_llm_provider": "openai"}' --values='{"api_key": "YWJjZA==", "organization": "b3Jn"}'""",
    ],
)
def test_quoted_and_compact_json_arguments_reach_the_gateway_as_typed(requests_mock, create_line):
    create: Final = requests_mock.post(f"{GATEWAY}/credentials", json={"credential_name": "shell-made"})

    _shell("credentials", create_line)

    assert create.call_count == 1
    assert create.last_request.json() == {
        "credential_name": "shell-made",
        "credential_info": {"custom_llm_provider": "openai"},
        "credential_values": {"api_key": "YWJjZA==", "organization": "b3Jn"},
    }


def test_an_unclosed_quote_runs_nothing_and_keeps_the_group(requests_mock, credentials_endpoint):
    create: Final = requests_mock.post(f"{GATEWAY}/credentials", json={})

    result: Final = _shell("credentials", "create shell-made --info '{", "list")

    assert "Could not read that command" in result.output
    assert create.call_count == 0
    assert credentials_endpoint.call_count == 1


def test_an_unknown_command_inside_a_group_keeps_the_group(credentials_endpoint):
    result: Final = _shell("credentials", "frobnicate", "list")

    assert "Unknown command: frobnicate" in result.output
    assert credentials_endpoint.call_count == 1


@pytest.mark.parametrize("leaving_line", ["models list", "help", "lite"])
def test_a_top_level_line_inside_a_group_leaves_the_group(leaving_line, requests_mock, credentials_endpoint):
    requests_mock.get(f"{GATEWAY}/models", json={"data": []})

    result: Final = _shell("credentials", leaving_line, "list")

    assert "Unknown command: list" in result.output
    assert credentials_endpoint.call_count == 0


def test_the_shell_help_lists_the_update_command():
    result: Final = _shell("help")

    assert any(line.split()[:1] == ["update"] for line in result.output.splitlines())


def test_help_inside_a_group_shows_that_group_and_keeps_it(credentials_endpoint):
    result: Final = _shell("credentials", "--help", "list")

    assert "Unknown command" not in result.output
    assert result.output.count("Usage: lite credentials [OPTIONS] COMMAND [ARGS]...") == 2
    assert credentials_endpoint.call_count == 1


def test_lite_with_its_own_options_inside_the_shell_runs_against_the_server_it_names(
    requests_mock, credentials_endpoint
):
    other: Final = requests_mock.get(
        "https://other-gateway.example.com/credentials", json={"credentials": [{"credential_name": "other-openai"}]}
    )

    result: Final = _shell("lite --base-url https://other-gateway.example.com --api-key sk-other credentials list")

    assert "other-openai" in result.output
    assert other.last_request.headers["Authorization"] == "Bearer sk-other"
    assert credentials_endpoint.call_count == 0


def test_a_lite_line_that_names_only_a_key_stays_on_the_shell_server_over_litellm_proxy_url(credentials_endpoint):
    result: Final = _shell(
        "lite --api-key sk-typed credentials list", env={"LITELLM_PROXY_URL": "https://elsewhere.example.com"}
    )

    assert "shared-openai" in result.output
    assert credentials_endpoint.last_request.headers["Authorization"] == "Bearer sk-typed"


def test_a_group_that_runs_on_its_own_does_not_become_the_scope(capsys):
    @click.group()
    def root() -> None:
        pass

    @root.group(invoke_without_command=True)
    def wizard() -> None:
        click.echo("wizard ran")

    @wizard.command()
    def undo() -> None:
        pass

    scope: Final = run_shell_line("wizard", (), click.Context(root, info_name="lite", obj={}), root)

    assert scope == ()
    assert "wizard ran" in capsys.readouterr().out


def test_a_line_splits_on_spaces_and_unwraps_quotes_that_open_a_word_or_follow_an_equals_sign(capsys):
    @click.group()
    def root() -> None:
        pass

    @root.command()
    @click.argument("words", nargs=-1)
    def echo(words: tuple[str, ...]) -> None:
        click.echo("\n".join(words))

    run_shell_line(
        r"""echo C:\Users\me\notes.txt "two words" '{"a": 1}' info='{"a": 1}' {"b":2} it's issue#1""",
        (),
        click.Context(root, info_name="lite", obj={}),
        root,
    )

    assert capsys.readouterr().out.splitlines() == [
        r"C:\Users\me\notes.txt",
        "two words",
        '{"a": 1}',
        'info={"a": 1}',
        '{"b":2}',
        "it's",
        "issue#1",
    ]


RESTART_LINE: Final = f"lite 99.0.0 is installed, and this console still runs {litellm_version}"


def _console_with(installed_at_start: str | None, *lines: str) -> tuple[list[str], str]:
    """Type each line into a console where `land` stands for an upgrade from elsewhere finishing and `update`
    installs 99.0.0"""
    on_disk: Final[list[str | None]] = [installed_at_start]
    ran: Final[list[str]] = []

    @click.group()
    def root() -> None:
        pass

    @root.command()
    def models() -> None:
        ran.append("models")

    @root.command()
    def land() -> None:
        on_disk.append("99.0.0")

    @root.command()
    def update() -> None:
        ran.append("update")
        on_disk.append("99.0.0")
        raise SystemExit(0)

    @click.command()
    def console() -> None:
        interactive_shell(click.Context(root, info_name="lite", obj={}), root, installed=lambda: on_disk[-1])

    typed: Final = "".join(f"{line}\n" for line in (*lines, "quit"))
    return ran, CliRunner().invoke(console, input=typed).output


def test_a_console_runs_nothing_but_quit_once_an_upgrade_has_installed_a_newer_lite():
    ran, output = _console_with(litellm_version, "models", "land", "models", "help", "clear")

    assert ran == ["models"]
    assert output.count(RESTART_LINE) == 3
    assert "Show this help message" not in output
    assert "Goodbye!" in output


def test_a_console_on_an_install_whose_record_names_another_version_stops_only_once_an_upgrade_lands():
    ran, output = _console_with("0.0.1", "models", "models", "land", "models")

    assert ran == ["models", "models"]
    assert output.count(RESTART_LINE) == 1


def test_a_console_runs_commands_where_no_install_record_is_found():
    ran, output = _console_with(None, "models", "models")

    assert ran == ["models", "models"]
    assert "start lite again" not in output


def test_update_in_the_console_says_to_start_lite_again_once_it_installed_a_newer_lite():
    ran, output = _console_with(litellm_version, "update")

    assert ran == ["update"]
    assert output.count(RESTART_LINE) == 1


def test_update_in_the_console_that_installs_nothing_newer_says_nothing_about_a_restart(capsys):
    @click.group()
    def root() -> None:
        pass

    @root.command()
    def update() -> None:
        raise SystemExit(0)

    run_shell_line("update", (), click.Context(root, info_name="lite", obj={}), root, installed=lambda: litellm_version)

    assert "start lite again" not in capsys.readouterr().out
