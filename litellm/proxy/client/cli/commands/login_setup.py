from typing import Final

import click

from ..presentation import select, show_banner
from .agents import AgentRunError, run_agent
from .antigravity_setup import choose_antigravity_auth, choose_antigravity_model, launch_antigravity, launch_direct
from .config import hidden_command_names, subscription_default

_TOOLS: Final = (
    ("claude", "✻  Claude Code"),
    ("codex", "◎  Codex"),
    ("antigravity", "◭  Antigravity"),
    ("opencode", "◇  OpenCode"),
    ("skip", "‹  Back to terminal"),
)


def guide_login(base_url: str, api_key: str, *, stored: bool) -> None:
    show_banner("Gateway console · Launch an AI tool", base_url)
    hidden: Final = hidden_command_names()
    options: Final = tuple(
        option for option in _TOOLS if option[0] in ("antigravity", "skip") or option[0] not in hidden
    )
    while True:
        tool: Final = select("Choose an AI tool", options)
        if tool != "antigravity":
            _launch_tool(tool, base_url, api_key, stored=stored)
            return
        if _guide_antigravity(base_url, api_key):
            return


def _guide_antigravity(base_url: str, api_key: str) -> bool:
    while True:
        auth: Final = choose_antigravity_auth(back=True)
        if auth == "back":
            return False
        if auth == "subscription":
            launch_direct()
            return True
        model: Final = choose_antigravity_model(base_url, api_key, back=True)
        if model is not None:
            launch_antigravity(base_url, api_key, model, ())
            return True


def _launch_tool(tool: str, base_url: str, api_key: str, *, stored: bool) -> None:
    if tool == "skip":
        return
    try:
        run_agent(base_url, api_key, (tool,), subscription=subscription_default(tool), key_from_stored_login=stored)
    except AgentRunError as error:
        raise click.ClickException(str(error)) from error
