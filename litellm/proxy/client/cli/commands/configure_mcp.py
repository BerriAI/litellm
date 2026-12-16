"""`lite configure mcp`: write the gateway MCP servers a caller can reach into Claude Code and Codex.

An explicit virtual key lands in each entry as a static header. A stored `lite login` is never written:
its entries run `lite auth print-token --mcp-headers`, so the key each tool sends follows the login.
"""

import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final
from urllib.parse import quote

import click
import requests
import tomlkit
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError

from litellm.litellm_core_utils.cli_keyring import SecretVault
from litellm.types.llms.base_model import LiteLLMBaseModel

from .auth import MCP_API_KEY_HEADER, MCP_HEADERS_FLAG, get_stored_api_key, load_token
from .claude_settings import (
    CLAUDE_CONFIG_DIR_ENV,
    ApiKeyHelper,
    ClaudeCredential,
    ClaudeSettingsError,
    StaticToken,
    claude_settings_path,
    lite_api_key_helper,
    load_json_or_empty,
    write_claude_settings,
)
from .codex_settings import (
    CodexSettingsError,
    codex_is_at_least,
    read_codex_section,
    require_safe_codex,
    write_codex_section,
)
from .config import get_config_value
from .configure_profiles import settings_path_for
from .configure_setup import ConnectionSettings, resolve_credential
from .pi import ListingFailure, PiSyncError

_CLAUDE_SERVERS_KEY: Final = "mcpServers"
_CODEX_SERVERS_KEY: Final = "mcp_servers"
_HELPER_MIN_CODEX: Final = (0, 148, 0)
_REJECTED_STATUSES: Final = frozenset((401, 403))
_GET_WITHOUT_REDIRECTS: Final = partial(requests.get, allow_redirects=False)


class _ListedServer(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    server_name: str | None = None
    alias: str | None = None


class _ExistingEntry(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    url: str | None = None


_SERVER_LIST: Final = TypeAdapter(tuple[_ListedServer, ...])


@dataclass(frozen=True, slots=True)
class McpSync:
    added: tuple[str, ...]
    refreshed: tuple[str, ...]
    kept: tuple[str, ...]

    @property
    def written(self) -> tuple[str, ...]:
        return (*self.added, *self.refreshed)


@dataclass(frozen=True, slots=True)
class _Plan:
    label: str
    path: Path
    sync: McpSync
    write: Callable[[], None]


def claude_mcp_path(environ: Mapping[str, str]) -> Path:
    """Where Claude Code keeps user-scope `mcpServers`: `.claude.json` in CLAUDE_CONFIG_DIR when set, else in home."""
    config_dir: Final = claude_settings_path(environ).parent if environ.get(CLAUDE_CONFIG_DIR_ENV) else Path.home()
    return config_dir / ".claude.json"


def fetch_mcp_server_names(
    gateway: str,
    api_key: str,
    *,
    get: Callable[..., requests.Response] = _GET_WITHOUT_REDIRECTS,
) -> tuple[str, ...] | PiSyncError:
    """The names the gateway serves this caller's MCP servers under, alias first as its `/<name>/mcp` route resolves."""
    try:
        response: Final = get(f"{gateway}/v1/mcp/server", headers={"Authorization": f"Bearer {api_key}"}, timeout=10)
    except requests.RequestException as error:
        return PiSyncError(f"Could not list MCP servers from the proxy: {error}", kind=ListingFailure.UNREACHABLE)
    if response.status_code != 200:
        return PiSyncError(
            f"The proxy returned HTTP {response.status_code} for /v1/mcp/server.",
            response.status_code,
            ListingFailure.REJECTED if response.status_code in _REJECTED_STATUSES else ListingFailure.OTHER,
        )
    try:
        listed: Final = _SERVER_LIST.validate_python(response.json())
    except (ValueError, ValidationError) as error:
        return PiSyncError(f"Unexpected /v1/mcp/server response from the proxy: {error}", kind=ListingFailure.BAD_BODY)
    return tuple(name for server in listed if (name := server.alias or server.server_name))


def _listing_error(gateway: str, error: PiSyncError, credential: ClaudeCredential) -> str:
    if error.kind is ListingFailure.REJECTED and isinstance(credential, ApiKeyHelper):
        return f"LiteLLM rejected your login (HTTP {error.status}). Run `lite login` again, or pass --api-key."
    if error.kind is ListingFailure.REJECTED:
        return f"LiteLLM rejected your key (HTTP {error.status}). Pass a valid --api-key."
    if error.kind is ListingFailure.UNREACHABLE:
        return f"Could not connect. Is the proxy at {gateway} running, and is --gateway-url (or LITELLM_PROXY_URL) correct?"
    return f"The proxy at {gateway} answered, so check that it is a LiteLLM proxy and is healthy."


def _stored_login(settings: ConnectionSettings, vault: SecretVault) -> tuple[str, str]:
    """The gateway and key of the stored `lite login`, used only for the gateway it was issued for."""
    login: Final = load_token(vault=vault)
    issued_for: Final = login.get("base_url") if login is not None else None
    pinned: Final = settings.base_url_explicit or bool(get_config_value("base_url"))
    gateway: Final = settings.base_url if pinned else issued_for
    if not isinstance(gateway, str) or not gateway:
        raise click.ClickException(
            "`lite configure mcp` needs a credential. Run `lite login` first, or pass --api-key with a long-lived "
            "virtual key."
        )
    key: Final = get_stored_api_key(expected_base_url=gateway, vault=vault)
    if key is None:
        raise click.ClickException(
            f"No usable `lite login` is stored for {gateway}. Run `lite --base-url {gateway} login` first, or pass "
            "--api-key with a long-lived virtual key."
        )
    return gateway, key


def _helper_credential(gateway: str, helper: Callable[[str], ApiKeyHelper | None]) -> ApiKeyHelper:
    found: Final = helper(gateway)
    if found is None:
        raise click.ClickException(
            "Could not find the `lite` executable beside this Python or on PATH, and the MCP entries need to run it "
            "for your `lite login` key, which is never written into agent settings. Put `lite` on PATH, or pass "
            "--api-key with a long-lived virtual key. Nothing was written."
        )
    return ApiKeyHelper(f"{found.command} {MCP_HEADERS_FLAG}")


def _claude_entry(url: str, credential: ClaudeCredential) -> JsonValue:
    match credential:
        case StaticToken(token=token):
            return {"type": "http", "url": url, "headers": {MCP_API_KEY_HEADER: f"Bearer {token}"}}
        case ApiKeyHelper(command=command):
            return {"type": "http", "url": url, "headersHelper": command}


def _codex_entry(url: str, credential: ClaudeCredential) -> Mapping[str, object]:
    match credential:
        case StaticToken(token=token):
            return {"url": url, "http_headers": tomlkit.inline_table().append(MCP_API_KEY_HEADER, f"Bearer {token}")}
        case ApiKeyHelper(command=command):
            return {"url": url, "http_headers_helper": command}


def _existing_url(entry: object) -> str | None:
    try:
        return _ExistingEntry.model_validate(entry).url
    except ValidationError:
        return None


def _sync(urls: Mapping[str, str], existing: Mapping[str, object]) -> McpSync:
    """An entry is ours to refresh only while it still points at the URL this run writes; any other is the user's."""
    current: Final = {name: _existing_url(entry) for name, entry in existing.items()}
    return McpSync(
        added=tuple(name for name in urls if name not in current),
        refreshed=tuple(name for name, url in urls.items() if name in current and current[name] == url),
        kept=tuple(name for name, url in urls.items() if name in current and current[name] != url),
    )


def _plan_claude(path: Path, urls: Mapping[str, str], credential: ClaudeCredential) -> _Plan:
    settings: Final = load_json_or_empty(path)
    servers: Final = settings.get(_CLAUDE_SERVERS_KEY, {})
    if not isinstance(servers, dict):
        raise ClaudeSettingsError(
            f'{path} has a non-object "{_CLAUDE_SERVERS_KEY}" value, which this would discard. Fix or remove it, '
            "then retry."
        )
    sync: Final = _sync(urls, servers)
    entries: Final = {name: _claude_entry(urls[name], credential) for name in sync.written}
    merged: Final = {**settings, _CLAUDE_SERVERS_KEY: {**servers, **entries}}
    return _Plan("Claude Code", path, sync, partial(write_claude_settings, path, merged))


def _plan_codex(path: Path, urls: Mapping[str, str], credential: ClaudeCredential) -> _Plan:
    document, servers = read_codex_section(path, _CODEX_SERVERS_KEY)
    sync: Final = _sync(urls, servers)
    tables: Final = {name: _codex_entry(urls[name], credential) for name in sync.written}
    return _Plan("Codex", path, sync, partial(write_codex_section, path, document, _CODEX_SERVERS_KEY, tables))


def _codex_refusal(credential: ClaudeCredential) -> str | None:
    match credential:
        case ApiKeyHelper():
            if codex_is_at_least(_HELPER_MIN_CODEX):
                return None
            return (
                "Codex 0.148.0 or newer (stable) must be installed for an MCP entry that follows your `lite login`, "
                "since older versions ignore `http_headers_helper`. Update Codex and check `codex --version`, or "
                "pass --api-key."
            )
        case StaticToken():
            try:
                require_safe_codex()
            except CodexSettingsError as error:
                return str(error)
            return None


def _installed(executable: str, config_dir: Path) -> bool:
    return shutil.which(executable) is not None or config_dir.is_dir()


def _plans(urls: Mapping[str, str], credential: ClaudeCredential) -> tuple[_Plan, ...]:
    claude_dir: Final = settings_path_for("claude").parent
    codex_path: Final = settings_path_for("codex")
    claude: Final = _installed("claude", claude_dir)
    codex_skipped: Final = (
        _codex_refusal(credential) if _installed("codex", codex_path.parent) else "Codex is not installed."
    )
    if not claude:
        click.echo("Claude Code: skipped. Claude Code is not installed.")
    if codex_skipped is not None:
        click.echo(f"Codex: skipped. {codex_skipped}")
    return (
        *((_plan_claude(claude_mcp_path(os.environ), urls, credential),) if claude else ()),
        *((_plan_codex(codex_path, urls, credential),) if codex_skipped is None else ()),
    )


def _report(plan: _Plan) -> None:
    click.echo(f"{plan.label} ({plan.path}):")
    for outcome, names in (
        ("added", plan.sync.added),
        ("refreshed", plan.sync.refreshed),
        ("kept as it is, since an entry of that name points at another URL", plan.sync.kept),
    ):
        if names:
            click.echo(f"  {outcome}: {', '.join(names)}")


def configure_mcp_servers(
    ctx: click.Context,
    vault: SecretVault,
    *,
    get: Callable[..., requests.Response] = _GET_WITHOUT_REDIRECTS,
    helper: Callable[[str], ApiKeyHelper | None] = lite_api_key_helper,
) -> None:
    settings: Final = ConnectionSettings.model_validate(ctx.find_object(object))
    explicit: Final = None if settings.api_key_from_token_file else settings.api_key
    gateway, api_key = (settings.base_url, explicit) if explicit is not None else _stored_login(settings, vault)
    credential: Final = (
        resolve_credential(ctx, explicit) if explicit is not None else _helper_credential(gateway, helper)
    )
    listed: Final = fetch_mcp_server_names(gateway, api_key, get=get)
    if isinstance(listed, PiSyncError):
        raise click.ClickException(_listing_error(gateway, listed, credential))
    if not listed:
        click.echo(f"{gateway} lists no MCP servers this credential can reach. Nothing was written.")
        return
    plans: Final = _plans({name: f"{gateway}/{quote(name, safe='')}/mcp" for name in listed}, credential)
    for plan in plans:
        if plan.sync.written:
            plan.write()
        _report(plan)
    if not plans:
        return
    match credential:
        case StaticToken():
            click.echo(f"Credential: your virtual key, written as a static {MCP_API_KEY_HEADER} header.")
        case ApiKeyHelper():
            click.echo(
                f"Credential: your `lite login`, read by `lite auth print-token {MCP_HEADERS_FLAG}` on each connect. "
                "No key was written."
            )
