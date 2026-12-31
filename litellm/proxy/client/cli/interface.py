# stdlib imports
import functools
import re
from collections.abc import Callable
from typing import Final, TypeAlias

# third party imports
import click

from litellm._version import version as litellm_version

from .commands.auth import cli_context_obj, context_secret_vault
from .commands.update import installed_version
from .presentation import ACCENT, show_banner

ShellScope: TypeAlias = tuple[str, ...]
SHELL_WORD: Final = re.compile(r"""(?P<prefix>[\w-]+=)?(?P<quoted>"[^"]*"|'[^']*')(?P<rest>\S*)|\S+""")
OPENING_QUOTE: Final = re.compile(r"""(?:[\w-]+=)?["']""")


def styled_prompt(scope: ShellScope = ()) -> str:
    label: Final = " ".join(scope) if scope else "lite"
    click.echo(f"{click.style(label, bold=True)} {click.style('>', fg=ACCENT, bold=True)} ", nl=False)
    return input().strip()


def show_commands():
    """Display available commands, minus any the operator chose to hide."""
    from .commands.agents import agent_commands
    from .commands.config import hidden_command_names

    commands = [
        ("login", "Authenticate with the LiteLLM proxy server"),
        ("logout", "Clear stored authentication"),
        ("whoami", "Show current authentication status"),
        ("models", "Manage and view model configurations"),
        ("credentials", "Manage API credentials"),
        ("chat", "Interactive streaming chat with models"),
        ("configure", "Set up Claude Code, Codex, or Antigravity"),
        ("http", "Make HTTP requests to the proxy"),
        ("keys", "Manage API keys"),
        ("teams", "Manage teams and team assignments"),
        ("users", "Manage users"),
    ]
    commands += [(c.name, c.get_short_help_str()) for c in agent_commands()]
    commands += [
        ("update", "Upgrade lite to the latest release"),
        ("version", "Show version information"),
        ("help", "Show this help message"),
        ("quit", "Exit the interactive session"),
    ]

    hidden: Final = hidden_command_names()

    click.echo("Available commands:")
    for cmd, description in commands:
        if cmd not in hidden:
            click.echo(f"  {cmd:<20} {description}")
    click.echo()


def setup_shell(ctx: click.Context) -> None:
    show_banner("Gateway console")
    click.echo(f"Connected to LiteLLM server: {cli_context_obj(ctx).get('base_url')}")
    click.echo(f"  {click.style('Start', dim=True)}    login   |   models list   |   configure   |   help")
    click.echo()


def handle_special_commands(user_input: str) -> bool:
    """Handle special commands like exit, help, clear. Returns True if command was handled."""
    if user_input.lower() in ["exit", "quit"]:
        click.echo("Goodbye!")
        return True
    elif user_input.lower() == "help":
        click.echo("")  # Add space before help
        show_commands()
        return True
    elif user_input.lower() == "clear":
        click.clear()
        show_banner("Gateway console")
        show_commands()
        return True

    return False


def _subgroup(group: click.Group | None, name: str) -> click.Group | None:
    if group is None:
        return None
    child: Final = group.commands.get(name)
    return child if isinstance(child, click.Group) else None


def _group_at(group: click.Group, path: ShellScope) -> click.Group | None:
    """The group `path` names under `group`, or None when it names a plain command or nothing"""
    return functools.reduce(_subgroup, path, group)


def split_shell_line(line: str) -> ShellScope:
    """Split on spaces and unwrap a quote that opens a word or follows its leading `name=`, keeping the rest as typed"""
    words: Final = tuple(SHELL_WORD.finditer(line))
    if any(word["quoted"] is None and OPENING_QUOTE.match(word.group()) for word in words):
        raise ValueError("No closing quotation")
    return tuple(
        word.group() if word["quoted"] is None else f"{word['prefix'] or ''}{word['quoted'][1:-1]}{word['rest']}"
        for word in words
    )


def resolve_command_path(words: ShellScope, scope: ShellScope, cli: click.Group) -> ShellScope:
    """The full command path a line names: from the top after a leading `lite`, else inside the shell's group"""
    if words[0] == "lite":
        return words[1:]
    scope_group: Final = _group_at(cli, scope)
    if scope and scope_group is not None and (words[0] in scope_group.commands or words[0].startswith("-")):
        return (*scope, *words)
    return words


def scope_after(path: ShellScope, scope: ShellScope, cli: click.Group) -> ShellScope:
    """A group typed alone becomes the scope, a command run inside the scope keeps it, anything else leaves it"""
    group: Final = _group_at(cli, path)
    if path and group is not None and not group.invoke_without_command:
        return path
    return scope if path[: len(scope)] == scope else ()


def execute_command(path: ShellScope, ctx: click.Context, cli: click.Group) -> None:
    """Run a resolved command path as `lite` would, so its usage and errors name `lite <command>`."""
    try:
        if path[0].startswith("-"):
            cli.main(
                ["--base-url", cli_context_obj(ctx)["base_url"], *path],
                prog_name="lite",
                obj={"secret_vault": context_secret_vault(ctx)},
                standalone_mode=False,
            )
            return
        with ctx.scope():
            cli.commands[path[0]].main(list(path[1:]), prog_name=path[0], parent=ctx, standalone_mode=False)

    except click.ClickException as e:
        e.show()
    except click.Abort:
        click.echo("Command aborted.")
    except SystemExit:
        # Prevent the interactive shell from exiting on command errors
        pass
    except Exception as e:
        click.echo(f"Error executing command: {e}")


def _newer_lite_installed(installed: Callable[[], str | None], loaded: str) -> str | None:
    on_disk: Final = installed()
    return None if on_disk in (None, loaded) else on_disk


def _say_start_lite_again(upgraded_to: str) -> None:
    click.echo(
        f"lite {upgraded_to} is installed, and this console still runs {litellm_version}. "
        "Type 'quit' and start lite again to use it."
    )


def _stopped_by_an_upgrade(user_input: str, installed: Callable[[], str | None], loaded: str) -> bool:
    if user_input.lower() in ["exit", "quit"]:
        return False
    upgraded_meanwhile: Final = _newer_lite_installed(installed, loaded)
    if upgraded_meanwhile is None:
        return False
    _say_start_lite_again(upgraded_meanwhile)
    return True


def run_shell_line(
    user_input: str,
    scope: ShellScope,
    ctx: click.Context,
    cli: click.Group,
    installed: Callable[[], str | None] = installed_version,
    loaded: str = litellm_version,
) -> ShellScope:
    """Run one line typed at the prompt and return the scope the next prompt starts in. `loaded` is the version
    `installed` read when the console started, which an install with a stale record reports instead of the running
    one"""
    try:
        words: Final = split_shell_line(user_input)
    except ValueError as e:
        click.echo(f"Could not read that command: {e}")
        return scope
    if not words:
        return scope

    path: Final = resolve_command_path(words, scope, cli)
    if not path:
        show_commands()
        return ()
    if path[0] not in cli.commands and not path[0].startswith("-"):
        click.echo(f"Unknown command: {path[0]}")
        click.echo("Type 'help' to see available commands.")
        return scope

    execute_command(path, ctx, cli)
    upgraded_by_it: Final = _newer_lite_installed(installed, loaded) if path[0] == "update" else None
    if upgraded_by_it is not None:
        _say_start_lite_again(upgraded_by_it)
    return scope_after(path, scope, cli)


def interactive_shell(ctx: click.Context, cli: click.Group, installed: Callable[[], str | None] = installed_version):
    """Run the interactive shell. Once an upgrade has replaced the files this console loaded, a line that imports
    any of them would mix two releases, so every line but quit runs nothing and says so"""
    setup_shell(ctx)
    loaded: Final = installed() or litellm_version
    scope: ShellScope = ()  # rebind-ok: a group typed alone stays the scope for the prompts after it

    while True:
        try:
            user_input = styled_prompt(scope)

            if not user_input:
                continue

            if _stopped_by_an_upgrade(user_input, installed, loaded):
                continue

            # Handle special commands
            if handle_special_commands(user_input):
                if user_input.lower() in ["exit", "quit"]:
                    break
                scope = ()
                continue

            scope = run_shell_line(user_input, scope, ctx, cli, installed, loaded)
            click.echo()

        except (KeyboardInterrupt, EOFError):
            click.echo("\nGoodbye!")
            break
        except Exception as e:
            click.echo(f"Error: {e}")
