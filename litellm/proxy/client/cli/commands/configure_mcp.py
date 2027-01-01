import json
import ntpath
import os
import re
import shlex
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial, reduce
from http import HTTPStatus
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final
from urllib.parse import quote

import click
import requests
import tomlkit
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError
from tomlkit.items import InlineTable

from litellm.litellm_core_utils.cli_keyring import SecretVault, keyring_disabled
from litellm.litellm_core_utils.cli_token_utils import cli_token_file_holds_secret
from litellm.litellm_core_utils.private_json import commit_staged_json, discard_staged_json
from litellm.types.llms.base_model import LiteLLMBaseModel

from .auth import MCP_API_KEY_HEADER, MCP_HEADERS_FLAG, get_stored_api_key, load_token
from .claude_settings import (
    CLAUDE_CONFIG_DIR_ENV,
    ApiKeyHelper,
    ClaudeCredential,
    ClaudeSettingsError,
    StaticToken,
    claude_settings_path,
    land_claude_settings,
    lite_api_key_helper,
    load_json_or_empty,
    stage_claude_settings,
)
from .codex_settings import (
    CodexSettingsError,
    codex_is_at_least,
    installed_codex,
    installed_codex_version,
    land_codex_settings,
    read_codex_section,
    stage_codex_settings,
    with_codex_tables,
)
from .config import get_config_value
from .configure_profiles import settings_path_for
from .configure_setup import ConnectionSettings, resolve_credential
from .pi import ListingFailure, PiSyncError, get_listing

_CLAUDE_SERVERS_KEY: Final = "mcpServers"
_CODEX_SERVERS_KEY: Final = "mcp_servers"
_CLAUDE_OWNED: Final = frozenset(("type", "url", "headers", "headersHelper"))
_CODEX_OWNED: Final = frozenset(("url", "http_headers", "http_headers_helper"))
_CODEX_HEADER_TABLES: Final = ("http_headers", "env_http_headers")
_HELPER_MIN_CODEX: Final = (0, 148, 0)
_STATIC_KEY_MIN_CODEX: Final = (0, 149, 0)
_WIDE_NAMES_MIN_CODEX: Final = (0, 152, 0)
_MISROUTED_NAMES: Final = frozenset((".", "..", "sse"))
_MISROUTED_CHARACTERS: Final = frozenset(",?#")
_NAMES_OF_OTHER_GATEWAY_APIS: Final = frozenset(
    (
        "anthropic",
        "assemblyai",
        "azure",
        "azure_ai",
        "azure_speech",
        "bedrock",
        "cohere",
        "comprehendmedical",
        "cursor",
        "eu.assemblyai",
        "fal_ai",
        "gemini",
        "gigachat",
        "lens",
        "milvus",
        "mistral",
        "nvidia_nim",
        "openai",
        "openai_passthrough",
        "openrouter",
        "opensearch",
        "search",
        "tinyfish",
        "transcribe",
        "vertex-ai",
        "vertex_ai",
        "vllm",
        "watsonx",
    )
)
_GATEWAY_PAGE_NAMES: Final = frozenset(("_next", "scalar", "swagger", "ui"))
_LITE_EXECUTABLES: Final = frozenset(("lite", "lite.exe"))
_LITE_HELPER_ARGS: Final = ("auth", "print-token", MCP_HEADERS_FLAG)
_GET_WITHOUT_REDIRECTS: Final = partial(requests.get, allow_redirects=False)
_POST_WITHOUT_REDIRECTS: Final = partial(requests.post, allow_redirects=False)


class _ListedServer(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    server_id: str | None = None
    server_name: str | None = None
    alias: str | None = None


class _ExistingEntry(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    url: str | None = None


@dataclass(frozen=True, slots=True)
class _CodexNames:
    pattern: re.Pattern[str]
    loads: str


_CODEX_NAMES: Final = _CodexNames(
    re.compile(r"[a-zA-Z0-9_-]+"), "letters, digits, _, and - (0.152.0 and newer also load . : and @)"
)
_CODEX_WIDE_NAMES: Final = _CodexNames(re.compile(r"[a-zA-Z0-9_:@/.-]+"), "letters, digits, and _ - . : @")

_SERVER_LIST: Final = TypeAdapter(tuple[_ListedServer, ...])
_TABLE_FIELDS: Final = TypeAdapter(dict[str, object])


@dataclass(frozen=True, slots=True)
class McpSync:
    added: tuple[str, ...]
    refreshed: tuple[str, ...]
    kept: tuple[str, ...]
    kept_static: tuple[str, ...]
    kept_authorization: tuple[str, ...]
    kept_helper: tuple[str, ...]
    elsewhere: tuple[tuple[str, str], ...]

    @property
    def written(self) -> tuple[str, ...]:
        return (*self.added, *self.refreshed)


@dataclass(frozen=True, slots=True)
class _Plan:
    label: str
    path: Path
    sync: McpSync
    stage: Callable[[], str]
    land: Callable[[str, Callable[[str, str], None]], None]
    key_rerun: str


def claude_mcp_path(environ: Mapping[str, str]) -> Path:
    config_dir: Final = claude_settings_path(environ).parent if environ.get(CLAUDE_CONFIG_DIR_ENV) else Path.home()
    return config_dir / ".claude.json"


def fetch_mcp_server_names(
    gateway: str,
    api_key: str,
    *,
    get: Callable[..., requests.Response] = _GET_WITHOUT_REDIRECTS,
) -> tuple[str, ...] | PiSyncError:
    response: Final = get_listing(gateway, "/v1/mcp/server", "MCP servers", api_key, get=get)
    if isinstance(response, PiSyncError):
        return response
    try:
        listed: Final = _SERVER_LIST.validate_python(response.json())
    except (ValueError, ValidationError) as error:
        return PiSyncError(f"Unexpected /v1/mcp/server response from the proxy: {error}", kind=ListingFailure.BAD_BODY)
    names: Final = (server.alias or server.server_name or server.server_id for server in listed)
    return tuple(name for name in names if name)


def _gateway_page_answers(url: str, post: Callable[..., requests.Response]) -> bool:
    """The gateway's docs and dashboard pages are static files, which refuse the POST every MCP call makes. The
    probe carries no key."""
    try:
        return post(url, timeout=10).status_code == HTTPStatus.METHOD_NOT_ALLOWED
    except requests.RequestException:
        return False


def _listing_error(gateway: str, error: PiSyncError, credential: ClaudeCredential) -> str:
    if error.kind is ListingFailure.REJECTED and error.status == 403:
        return (
            f"LiteLLM refused to list MCP servers (HTTP 403). Your key or login may not be allowed to, or {gateway} "
            "may be a gateway with its management routes turned off."
        )
    if error.kind is ListingFailure.REJECTED and isinstance(credential, ApiKeyHelper):
        return f"LiteLLM rejected your login (HTTP {error.status}). Run `lite login` again, or pass --api-key."
    if error.kind is ListingFailure.REJECTED:
        return f"LiteLLM rejected your key (HTTP {error.status}). Pass a valid --api-key."
    if error.kind is ListingFailure.UNREACHABLE:
        return (
            f"Could not connect. Is the proxy at {gateway} running, "
            "and is --gateway-url (or LITELLM_PROXY_URL) correct?"
        )
    answered: Final = "answered" if error.status is None else f"answered HTTP {error.status}"
    return f"The proxy at {gateway} {answered}, so check that it is a LiteLLM proxy and is healthy."


def _stored_login(settings: ConnectionSettings, vault: SecretVault) -> tuple[str, str]:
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
            f"--api-key with a long-lived virtual key and --gateway-url {gateway}."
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


def _claude_entry(url: str, credential: ClaudeCredential, existing: JsonValue) -> JsonValue:
    theirs: Final[Mapping[str, JsonValue]] = existing if isinstance(existing, dict) else MappingProxyType({})
    headers: Final = theirs.get("headers")
    other_headers: Final[Mapping[str, JsonValue]] = (
        {name: value for name, value in headers.items() if name.lower() != MCP_API_KEY_HEADER}
        if isinstance(headers, dict)
        else MappingProxyType({})
    )
    kept: Final = {key: value for key, value in theirs.items() if key not in _CLAUDE_OWNED}
    match credential:
        case StaticToken(token=token):
            return {
                "type": "http",
                "url": url,
                "headers": {**other_headers, MCP_API_KEY_HEADER: f"Bearer {token}"},
                **kept,
            }
        case ApiKeyHelper(command=command) if other_headers:
            return {"type": "http", "url": url, "headersHelper": command, "headers": {**other_headers}, **kept}
        case ApiKeyHelper(command=command):
            return {"type": "http", "url": url, "headersHelper": command, **kept}


def _table_fields(value: object) -> Mapping[str, object]:
    try:
        return _TABLE_FIELDS.validate_python(value)
    except ValidationError:
        return MappingProxyType({})


def _inline_table(values: Mapping[str, object]) -> InlineTable:
    return reduce(lambda table, item: table.append(*item), values.items(), tomlkit.inline_table())


def _without_env_key(fields: Mapping[str, object]) -> Mapping[str, object]:
    """Codex applies `env_http_headers` after `http_headers`, so a key header left there would win over the
    static key this run writes."""
    from_env: Final = _table_fields(fields.get("env_http_headers"))
    others: Final = {name: value for name, value in from_env.items() if name.lower() != MCP_API_KEY_HEADER}
    if len(others) == len(from_env):
        return fields
    kept: Final = {key: value for key, value in fields.items() if key != "env_http_headers"}
    return {**kept, "env_http_headers": _inline_table(others)} if others else kept


def _codex_entry(url: str, credential: ClaudeCredential, existing: object) -> Mapping[str, object]:
    theirs: Final = _table_fields(existing)
    other_headers: Final = {
        name: value
        for name, value in _table_fields(theirs.get("http_headers")).items()
        if name.lower() != MCP_API_KEY_HEADER
    }
    kept: Final = {key: value for key, value in theirs.items() if key not in _CODEX_OWNED}
    match credential:
        case StaticToken(token=token):
            headers: Final = _inline_table({**other_headers, MCP_API_KEY_HEADER: f"Bearer {token}"})
            return {"url": url, "http_headers": headers, **_without_env_key(kept)}
        case ApiKeyHelper(command=command) if other_headers:
            return {"url": url, "http_headers_helper": command, "http_headers": _inline_table(other_headers), **kept}
        case ApiKeyHelper(command=command):
            return {"url": url, "http_headers_helper": command, **kept}


def _existing_url(entry: object) -> str | None:
    try:
        return _ExistingEntry.model_validate(entry).url
    except ValidationError:
        return None


def _has_header(headers: object, wanted: str) -> bool:
    return any(name.lower() == wanted for name in _table_fields(headers))


def _claude_holds_key(entry: object) -> bool:
    return _has_header(_table_fields(entry).get("headers"), MCP_API_KEY_HEADER)


def _codex_holds_key(entry: object) -> bool:
    fields: Final = _table_fields(entry)
    return any(_has_header(fields.get(table), MCP_API_KEY_HEADER) for table in _CODEX_HEADER_TABLES)


def _claude_sends_authorization(entry: object) -> bool:
    return _has_header(_table_fields(entry).get("headers"), "authorization")


def _codex_sends_authorization(entry: object) -> bool:
    fields: Final = _table_fields(entry)
    return "bearer_token_env_var" in fields or any(
        _has_header(fields.get(table), "authorization") for table in _CODEX_HEADER_TABLES
    )


def _holds_nothing(_entry: object) -> bool:
    return False


def _is_lite_helper(command: object) -> bool:
    if not isinstance(command, str):
        return False
    try:
        tokens: Final = shlex.split(command)
    except ValueError:
        return False
    match tokens:
        case [executable, "--base-url", _, *rest]:
            return ntpath.basename(executable) in _LITE_EXECUTABLES and tuple(rest) == _LITE_HELPER_ARGS
        case _:
            return False


def _runs_other_helper(entry: object, helper_field: str) -> bool:
    fields: Final = _table_fields(entry)
    return helper_field in fields and not _is_lite_helper(fields[helper_field])


def _writes_back_as_json(settings: Mapping[str, JsonValue]) -> bool:
    try:
        _ = json.dumps(settings, allow_nan=False)
    except ValueError:
        return False
    return True


def _sync(
    urls: Mapping[str, str],
    existing: Mapping[str, object],
    owners: Mapping[str, object],
    holds_static_key: Callable[[object], bool],
    sends_authorization: Callable[[object], bool],
    runs_other_helper: Callable[[object], bool],
) -> McpSync:
    """An entry is ours to refresh only while it points at the URL this run writes, runs no headers helper but the
    one `lite` writes, sends no `Authorization` of its own and holds no static key this run must keep, and then only
    its url and credential are. Every other entry, field and header stays the user's. The gateway takes a key header
    as the caller's credential and can pass an `Authorization` beside it on to the MCP server, so a key header never
    joins an `Authorization` that may itself be a gateway key."""
    current: Final = {name: _existing_url(entry) for name, entry in existing.items()}
    owner_of_url: Final = {_existing_url(entry): name for name, entry in owners.items()}
    missing: Final = tuple(name for name in urls if name not in current)
    at_url: Final = tuple(name for name, url in urls.items() if name in current and current[name] == url)
    own_helper: Final = tuple(name for name in at_url if runs_other_helper(existing[name]))
    credentialed: Final = tuple(name for name in at_url if name not in own_helper)
    authorization: Final = tuple(name for name in credentialed if sends_authorization(existing[name]))
    static_key: Final = tuple(
        name for name in credentialed if name not in authorization and holds_static_key(existing[name])
    )
    theirs: Final = frozenset((*own_helper, *authorization, *static_key))
    return McpSync(
        added=tuple(name for name in missing if urls[name] not in owner_of_url),
        refreshed=tuple(name for name in at_url if name not in theirs),
        kept=tuple(name for name, url in urls.items() if name in current and current[name] != url),
        kept_static=static_key,
        kept_authorization=authorization,
        kept_helper=own_helper,
        elsewhere=tuple((name, owner_of_url[urls[name]]) for name in missing if urls[name] in owner_of_url),
    )


def _bytes_now(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _land_if_untouched(
    path: Path,
    read: bytes | None,
    refusal: Callable[[str], Exception],
    land: Callable[[str, Callable[[str, str], None]], None],
    staged: str,
    commit: Callable[[str, str], None],
) -> None:
    """The tool itself may save its settings while this runs, and replacing the file then would undo that."""
    if _bytes_now(path) != read:
        raise refusal(f"{path} changed while this ran, so it was left as it is. Run `lite configure mcp` again.")
    land(staged, commit)


def _plan_claude(path: Path, urls: Mapping[str, str], credential: ClaudeCredential) -> _Plan:
    read: Final = _bytes_now(path)
    settings: Final = load_json_or_empty(path)
    servers: Final = settings.get(_CLAUDE_SERVERS_KEY, {})
    if not isinstance(servers, dict):
        raise ClaudeSettingsError(
            f'{path} has a non-object "{_CLAUDE_SERVERS_KEY}" value, which this would discard. Fix or remove it, '
            "then retry."
        )
    sync: Final = _sync(
        urls,
        servers,
        servers,
        _claude_holds_key if isinstance(credential, ApiKeyHelper) else _holds_nothing,
        _claude_sends_authorization,
        partial(_runs_other_helper, helper_field="headersHelper"),
    )
    if sync.written and not _writes_back_as_json(settings):
        raise ClaudeSettingsError(
            f"{path} holds a number JSON cannot write back (NaN, Infinity, or one beyond the float range), which "
            "this would corrupt. Fix that value, then retry."
        )
    entries: Final = {name: _claude_entry(urls[name], credential, servers.get(name)) for name in sync.written}
    merged: Final = {**settings, _CLAUDE_SERVERS_KEY: {**servers, **entries}}
    return _Plan(
        "Claude Code",
        path,
        sync,
        partial(stage_claude_settings, path, merged),
        partial(_land_if_untouched, path, read, ClaudeSettingsError, partial(land_claude_settings, path)),
        "rerun with --api-key and --gateway-url",
    )


def _plan_codex(path: Path, urls: Mapping[str, str], credential: ClaudeCredential, names: _CodexNames) -> _Plan:
    read: Final = _bytes_now(path)
    document, servers = read_codex_section(path, _CODEX_SERVERS_KEY)
    loaded: Final = {name: entry for name, entry in servers.items() if names.pattern.fullmatch(name)}
    sync: Final = _sync(
        urls,
        servers,
        loaded,
        _codex_holds_key if isinstance(credential, ApiKeyHelper) else _holds_nothing,
        _codex_sends_authorization,
        partial(_runs_other_helper, helper_field="http_headers_helper"),
    )
    tables: Final = {name: _codex_entry(urls[name], credential, servers.get(name)) for name in sync.written}
    updated: Final = with_codex_tables(document, _CODEX_SERVERS_KEY, tables)
    return _Plan(
        "Codex",
        path,
        sync,
        partial(stage_codex_settings, path, updated),
        partial(_land_if_untouched, path, read, CodexSettingsError, partial(land_codex_settings, path)),
        "rerun with --api-key and --gateway-url on Codex 0.149.0 or newer",
    )


def codex_login_refusal(
    *,
    platform: str = sys.platform,
    secret_in_file: Callable[[], bool] = cli_token_file_holds_secret,
    opted_out: Callable[[], bool] = keyring_disabled,
) -> str | None:
    native_keychain: Final = platform.startswith(("darwin", "win"))
    if not native_keychain and not secret_in_file():
        return (
            "Codex starts `lite` without your desktop session, so it cannot read a login kept in the system "
            "keyring. Pass --api-key and --gateway-url, which needs Codex 0.149.0 or newer, or run `lite login` "
            "again with LITELLM_CLI_DISABLE_KEYRING=1."
        )
    if native_keychain and opted_out():
        return (
            "Codex starts `lite` without LITELLM_CLI_DISABLE_KEYRING, so it would move your login into the "
            "keychain. Pass --api-key and --gateway-url, which needs Codex 0.149.0 or newer, to write Codex."
        )
    return None


def _codex_refusal(
    credential: ClaudeCredential, codex_version: Callable[[], str | None], codex_login: Callable[[], str | None]
) -> str | None:
    match credential:
        case ApiKeyHelper():
            if not codex_is_at_least(_HELPER_MIN_CODEX, version=codex_version):
                return (
                    "Codex 0.148.0 or newer (stable) must be installed for an MCP entry that follows your "
                    "`lite login`, since older versions ignore `http_headers_helper`. Update Codex and check "
                    "`codex --version`."
                )
            return codex_login()
        case StaticToken():
            if not codex_is_at_least(_STATIC_KEY_MIN_CODEX, version=codex_version):
                return (
                    "Codex 0.149.0 or newer (stable) must be installed for an MCP entry that holds a virtual key, "
                    "since older versions also send the entry's headers to the sign-in service of a server that "
                    "signs you in with OAuth. Update Codex and check `codex --version`."
                )
            return None


def _installed(executable: str, config_dir: Path, which: Callable[[str], str | None] = shutil.which) -> bool:
    return which(executable) is not None or config_dir.is_dir()


def _plans(
    urls: Mapping[str, str],
    credential: ClaudeCredential,
    codex_version: Callable[[], str | None],
    codex_login: Callable[[], str | None],
) -> tuple[_Plan, ...]:
    claude_dir: Final = settings_path_for("claude").parent
    codex_path: Final = settings_path_for("codex")
    claude: Final = (
        (_plan_claude(claude_mcp_path(os.environ), urls, credential),) if _installed("claude", claude_dir) else ()
    )
    codex_skipped: Final = (
        _codex_refusal(credential, codex_version, codex_login)
        if _installed("codex", codex_path.parent, installed_codex)
        else "Codex is not installed."
    )
    codex_names: Final = (
        _CODEX_WIDE_NAMES
        if codex_skipped is None and codex_is_at_least(_WIDE_NAMES_MIN_CODEX, version=codex_version)
        else _CODEX_NAMES
    )
    codex_urls: Final = {name: url for name, url in urls.items() if codex_names.pattern.fullmatch(name)}
    codex_refused: Final = tuple(name for name in urls if name not in codex_urls)
    if not claude:
        click.echo("Claude Code: skipped. Claude Code is not installed.")
    if codex_skipped is not None:
        click.echo(f"Codex: skipped. {codex_skipped}")
    if codex_skipped is None and codex_refused:
        click.echo(
            f"Codex: skipped {', '.join(codex_refused)}, since the installed Codex only loads server names made of "
            f"{codex_names.loads}."
        )
    return (
        *claude,
        *(
            (_plan_codex(codex_path, codex_urls, credential, codex_names),)
            if codex_skipped is None and codex_urls
            else ()
        ),
    )


def _report(plan: _Plan) -> None:
    click.echo(f"{plan.label} ({plan.path}):")
    for outcome, names in (
        ("added", plan.sync.added),
        ("refreshed", plan.sync.refreshed),
        ("kept as it is, since your entry of that name is not at this URL", plan.sync.kept),
    ):
        if names:
            click.echo(f"  {outcome}: {', '.join(names)}")
    if plan.sync.kept_static:
        click.echo(
            f"  kept as it is, since your entry holds a static key: {', '.join(plan.sync.kept_static)}. "
            f"Remove the entry, or {plan.key_rerun}, to change it."
        )
    if plan.sync.kept_authorization:
        click.echo(
            "  kept as it is, since your entry sends an Authorization of its own: "
            f"{', '.join(plan.sync.kept_authorization)}. Remove the entry to change it."
        )
    if plan.sync.kept_helper:
        click.echo(
            f"  kept as it is, since your entry runs its own headers helper: {', '.join(plan.sync.kept_helper)}. "
            "Remove the entry to change it."
        )
    if plan.sync.elsewhere:
        present: Final = ", ".join(f"{name} (as {owner})" for name, owner in plan.sync.elsewhere)
        click.echo(f"  not added, since another entry already points at its URL: {present}")


def _staged(plan: _Plan, staged_copies: ExitStack, commit: Callable[[str, str], None]) -> Callable[[], None]:
    if not plan.sync.written:
        return lambda: None
    staged: Final = plan.stage()
    _ = staged_copies.callback(discard_staged_json, staged)
    return partial(plan.land, staged, commit)


def _write(plans: Sequence[_Plan], commit: Callable[[str, str], None]) -> None:
    with ExitStack() as staged_copies:
        landings: Final = tuple(_staged(plan, staged_copies, commit) for plan in plans)
        for plan, land in zip(plans, landings, strict=True):
            land()
            _report(plan)


def configure_mcp_servers(
    ctx: click.Context,
    vault: SecretVault,
    *,
    get: Callable[..., requests.Response] = _GET_WITHOUT_REDIRECTS,
    post: Callable[..., requests.Response] = _POST_WITHOUT_REDIRECTS,
    helper: Callable[[str], ApiKeyHelper | None] = lite_api_key_helper,
    codex_version: Callable[[], str | None] = installed_codex_version,
    codex_login: Callable[[], str | None] = codex_login_refusal,
    commit: Callable[[str, str], None] = commit_staged_json,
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
    unroutable: Final = tuple(name for name in listed if "/" in name)
    misrouted: Final = tuple(
        name
        for name in listed
        if "/" not in name and (name in _MISROUTED_NAMES or not _MISROUTED_CHARACTERS.isdisjoint(name))
    )
    taken: Final = tuple(name for name in listed if name in _NAMES_OF_OTHER_GATEWAY_APIS)
    gateway_pages: Final = tuple(
        name
        for name in listed
        if name in _GATEWAY_PAGE_NAMES and _gateway_page_answers(f"{gateway}/{quote(name, safe='')}/mcp", post)
    )
    if unroutable:
        click.echo(f"Skipped {', '.join(unroutable)}, since the gateway rejects non-admin keys on MCP names with '/'.")
    if misrouted:
        click.echo(f"Skipped {', '.join(misrouted)}, since the gateway would route that URL beyond that one server.")
    if taken:
        click.echo(f"Skipped {', '.join(taken)}, since the gateway serves another of its APIs at that URL.")
    if gateway_pages:
        click.echo(f"Skipped {', '.join(gateway_pages)}, since the gateway serves its own pages at that URL.")
    skipped: Final = frozenset((*unroutable, *misrouted, *taken, *gateway_pages))
    urls: Final = {name: f"{gateway}/{quote(name, safe='')}/mcp" for name in listed if name not in skipped}
    plans: Final = _plans(urls, credential, codex_version, codex_login) if urls else ()
    _write(plans, commit)
    if not plans:
        return
    written: Final = frozenset(chain.from_iterable(plan.sync.written for plan in plans))
    shared: Final = tuple(name for name, count in Counter(listed).items() if count > 1 and name in written)
    if shared:
        click.echo(
            f"More than one MCP server is listed as {', '.join(shared)}. The gateway routes each of those names to "
            "one server, so the others get no entry."
        )
    if not written:
        click.echo("Nothing was written, so every entry keeps the credential it had.")
        return
    match credential:
        case StaticToken():
            click.echo(f"Credential: your virtual key, written as a static {MCP_API_KEY_HEADER} header.")
            for plan in plans:
                if plan.sync.written and plan.path.is_symlink():
                    click.echo(
                        f"Note: {plan.path} is a symlink to {plan.path.resolve()}, so your key now lives in that "
                        "file. Keep it out of version control.",
                        err=True,
                    )
        case ApiKeyHelper():
            click.echo(
                f"Credential: your `lite login`, read by `lite auth print-token {MCP_HEADERS_FLAG}` on each connect. "
                "No key was written."
            )
