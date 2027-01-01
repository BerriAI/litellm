import hashlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal

import click
import requests
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.models.credentials import ClaudeCodeConnectionRequest

from ...credentials import CredentialsManagementClient
from ...exceptions import UnauthorizedError


class _Account(BaseModel):
    model_config = ConfigDict(frozen=True)

    loggedIn: Literal[True]
    authMethod: Literal["claude.ai"]
    apiProvider: Literal["firstParty"]
    subscriptionType: Literal["pro", "max", "ultra"]
    email: str = Field(min_length=1)
    orgId: str = Field(min_length=1)

    def fingerprint(self) -> str:
        identity: Final = f"{self.email.casefold()}\0{self.orgId}"
        return hashlib.sha256(identity.encode()).hexdigest()


_FRAME: Final = TypeAdapter(Mapping[str, object])


def _invoke(args: tuple[str, ...], prompt: str = "") -> bytes:
    executable: Final = shutil.which("claude")
    if not executable:
        raise click.ClickException("Install Claude Code and sign in with claude auth login.")
    # npm launchers use /usr/bin/env node. Add only the selected interpreter's directory.
    node: Final = shutil.which("node")
    config_dir: Final = os.environ.get("CLAUDE_CONFIG_DIR")
    env: Final = {
        "HOME": str(Path.home()),
        "PATH": os.pathsep.join((str(Path(node).absolute().parent), os.defpath)) if node else os.defpath,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "DISABLE_AUTOUPDATER": "1",
        **{key: os.environ[key] for key in ("USERPROFILE", "SYSTEMROOT") if key in os.environ},
        **({"CLAUDE_CONFIG_DIR": str(Path(config_dir).absolute())} if config_dir else {}),
    }
    with tempfile.TemporaryDirectory() as cwd:
        try:
            completed: Final = subprocess.run(
                (str(Path(executable).absolute()), *args),
                cwd=cwd,
                env=env,
                input=prompt.encode(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=180,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            raise click.ClickException(
                "Claude Code failed. Check claude auth status. No gateway retry was made."
            ) from None
        return completed.stdout


def _account() -> _Account:
    try:
        return _Account.model_validate_json(_invoke(("auth", "status", "--json")))
    except ValidationError:
        raise click.ClickException("Sign in to a personal subscription with claude auth login.") from None


def _verify(
    client: CredentialsManagementClient,
    name: str,
    action: Literal["connect", "check"],
    account: _Account,
    *,
    unauthorized_signs_in: bool = False,
) -> None:
    try:
        body: Final = ClaudeCodeConnectionRequest(action=action, account_hash=account.fingerprint())
        connected: Final = client.claude_code_connection(name, body)
    except UnauthorizedError:
        if unauthorized_signs_in:
            raise
        raise click.ClickException("Could not verify your Claude Code connection with LiteLLM.") from None
    except (requests.RequestException, ValidationError):
        raise click.ClickException("Could not verify your Claude Code connection with LiteLLM.") from None
    if not connected:
        raise click.ClickException("No matching connection for this user, Claude account, and organization.")


def connect_claude_code(client: CredentialsManagementClient, name: str) -> None:
    account: Final = _account()
    _verify(client, name, "connect", account, unauthorized_signs_in=True)
    click.echo(f"Connected {account.email} to {name}. Claude Code keeps the login on this device.")


def _no_overage(limit: object) -> bool:
    match limit:
        case {"isUsingOverage": False}:
            return True
        case _:
            return False


def _verified_output(raw: bytes) -> str | None:
    try:
        frames: Final = tuple(_FRAME.validate_json(line) for line in raw.splitlines() if line.strip())
    except ValidationError:
        return None
    init: Final = next((f for f in frames if f.get("type") == "system" and f.get("subtype") == "init"), None)
    limits: Final = tuple(f.get("rate_limit_info") for f in frames if f.get("type") == "rate_limit_event")
    if not init or not init.get("session_id"):
        return None
    if init.get("apiKeySource") != "none" or init.get("tools") != []:
        return None
    if not limits or not all(_no_overage(limit) for limit in limits):
        return None
    match frames[-1]:
        case {
            "type": "result",
            "subtype": "success",
            "session_id": session_id,
            "is_error": False,
            "result": str(text),
            "usage": {"output_tokens": int(count)},
        } if session_id == init["session_id"] and count > 0 and text:
            return text
        case _:
            return None


def run_claude_code(client: CredentialsManagementClient, name: str, prompt: str) -> str:
    if not prompt.strip():
        raise click.ClickException("Supply a non-empty prompt.")
    account: Final = _account()
    _verify(client, name, "check", account)
    raw: Final = _invoke(
        (
            "--print",
            "--output-format",
            "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--safe-mode",
            "--tools",
            "",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--mcp-config",
            '{"mcpServers":{}}',
            "--setting-sources",
            "",
        ),
        prompt,
    )
    reply: Final = _verified_output(raw)
    if not reply or _account() != account:
        raise click.ClickException("Could not confirm the subscription result. No gateway retry was made.")
    _verify(client, name, "check", account)
    return reply
