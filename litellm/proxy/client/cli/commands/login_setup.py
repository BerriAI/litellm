from collections.abc import Callable
from typing import Final

import click

from ..presentation import select, show_banner
from .agents import AgentRunError, run_agent
from .antigravity_setup import (
    AntigravityAuth,
    choose_antigravity_auth,
    choose_antigravity_model,
    launch_antigravity,
    launch_antigravity_subscription,
)
from .config import hidden_command_names, subscription_default

_TOOLS: Final = (
    ("claude", "\u273b  Claude Code"),
    ("codex", "\u2318  Codex"),
    ("antigravity", "\u039b  Antigravity"),
    ("opencode", "\u25a1  OpenCode"),
    ("skip", "\u2039  Back to terminal"),
)
_TOOL_DESCRIPTIONS: Final = {
    "claude": "Claude subscription or gateway",
    "codex": "Use your LiteLLM gateway",
    "antigravity": "Google subscription or gateway",
    "opencode": "Use your LiteLLM gateway",
}


def guide_login(base_url: str, api_key: str, *, stored: bool, key_provider: Callable[[], str | None] | None) -> bool:
    show_banner("Tool setup")
    hidden: Final = hidden_command_names()
    options: Final = tuple(
        option for option in _TOOLS if option[0] in ("antigravity", "skip") or option[0] not in hidden
    )
    while True:
        tool = select(
            "Choose an AI tool",
            options,
            separate_back=True,
            section="01",
            descriptions=_TOOL_DESCRIPTIONS,
            proxy_url=base_url,
        )
        if tool != "antigravity":
            return _launch_tool(tool, base_url, api_key, stored=stored)
        if _guide_antigravity(base_url, api_key, stored=stored, key_provider=key_provider):
            return True


def _guide_antigravity(
    base_url: str, api_key: str, *, stored: bool, key_provider: Callable[[], str | None] | None
) -> bool:
    while True:
        auth = choose_antigravity_auth(back=True, proxy_url=base_url)
        if auth is None:
            return False
        if auth is AntigravityAuth.SUBSCRIPTION:
            try:
                launch_antigravity_subscription(base_url, api_key, (), save_setup=stored, key_provider=key_provider)
            except click.ClickException as error:
                click.echo(error.format_message(), err=True)
                continue
            return True
        model = choose_antigravity_model(base_url, api_key, back=True)
        if model is not None:
            if not stored:
                click.echo("Your LiteLLM login could not be saved. Starting agy for this session only.")
            launch_antigravity(base_url, api_key, model, (), save_setup=stored)
            return True


def _launch_tool(tool: str, base_url: str, api_key: str, *, stored: bool) -> bool:
    if tool == "skip":
        return False
    try:
        run_agent(base_url, api_key, (tool,), subscription=subscription_default(tool), key_from_stored_login=stored)
    except AgentRunError as error:
        raise click.ClickException(str(error)) from error
    return True
