import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain, product
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, TypeVar
from urllib.parse import urlencode, urlsplit

import click
import requests
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError

from litellm.proxy.common_utils.codex_model_catalog import (
    CODEX_BASE_INSTRUCTIONS_PATH,
    CodexCatalogRow,
    CodexStockCatalog,
    CodexStockModel,
    codex_models_response_json,
    generic_service_tier,
)
from litellm.proxy.common_utils.codex_model_translation import CodexServiceTier
from litellm.types.llms.base_model import LiteLLMBaseModel

from .auth import (
    cli_context_obj,
    context_secret_vault,
    get_stored_api_key,
    is_pkce_login,
    load_token,
    login,
    login_pkce_from_env,
    login_team_from_env,
)
from .claude_settings import (
    API_KEY_HELPER_KEY,
    ENV_KEY,
    LAUNCH_KEY_OVERLAY_PREFIX,
    OVERLAY_FILE_NAME,
    ClaudeSettingsError,
    claude_settings_path,
    install_statusline_script,
    is_lite_api_key_helper,
    is_lite_api_key_helper_for,
    load_json_or_empty,
)
from .cmd_quoting import quote_for_cmd
from .config import pkce_default, subscription_default
from .pi import (
    ALL_PROXY_MODELS,
    LITELLM_PROXY_API_KEY_ENV,
    PI_PROVIDER_NAME,
    ListingFailure,
    ModelLimits,
    PiSyncError,
    fetch_model_ids,
    fetch_model_limits,
    models_json_path,
    sync_models_json,
)

ANTHROPIC_BASE_URL_ENV: Final = "ANTHROPIC_BASE_URL"
ANTHROPIC_AUTH_TOKEN_ENV: Final = "ANTHROPIC_AUTH_TOKEN"
ANTHROPIC_API_KEY_ENV: Final = "ANTHROPIC_API_KEY"
ANTHROPIC_CUSTOM_HEADERS_ENV: Final = "ANTHROPIC_CUSTOM_HEADERS"
LITELLM_KEY_HEADER: Final = "x-litellm-api-key"
ENABLE_TOOL_SEARCH_ENV: Final = "ENABLE_TOOL_SEARCH"
ENABLE_TOOL_SEARCH_VALUE: Final = "true"
ENABLE_GATEWAY_MODEL_DISCOVERY_ENV: Final = "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"
ENABLE_GATEWAY_MODEL_DISCOVERY_VALUE: Final = "1"
OPENAI_BASE_URL_ENV: Final = "OPENAI_BASE_URL"
OPENAI_API_KEY_ENV: Final = "OPENAI_API_KEY"
OPENCODE_CONFIG_CONTENT_ENV: Final = "OPENCODE_CONFIG_CONTENT"
OPENCODE_PROVIDER_ID: Final = "litellm"
OPENCODE_PROVIDER_NAME: Final = "LiteLLM"
OPENCODE_PROVIDER_NPM: Final = "@ai-sdk/openai-compatible"
OPENCODE_STANDALONE_FLAG: Final = "--standalone"
_OPENCODE_SERVER_FLAGS: Final = frozenset({OPENCODE_STANDALONE_FLAG, "--no-standalone", "--server"})
_OPENCODE_CONFIG_COMMANDS: Final = frozenset(
    {(), ("run",), ("mini",), ("models",), ("debug", "config"), ("debug", "agents")}
)
_OPENCODE_VALUE_FLAGS: Final = frozenset({"--session", "-s", "--prompt", "-p", "--log-level", "--completions"})
_OPENCODE_HELP_USAGE: Final = re.compile(r"^USAGE\n\s+opencode((?: [^\s<\[]+)*)", re.MULTILINE)
_OPENCODE_HELP_LISTS_STANDALONE: Final = re.compile(rf"^\s+{OPENCODE_STANDALONE_FLAG}\b", re.MULTILINE)
_OPENCODE_PROBE_TIMEOUT_SECONDS: Final = 10.0
_OPENCODE_SERVICE_STOPPED: Final = "stopped"
_OPENCODE_SERVICE_ONLY_ENV: Final = frozenset({"XDG_STATE_HOME"})
_OPENCODE_SERVICE_ONLY_COMMANDS: Final = frozenset({("machine",)})
COPILOT_PROVIDER_BASE_URL_ENV: Final = "COPILOT_PROVIDER_BASE_URL"
COPILOT_PROVIDER_TYPE_ENV: Final = "COPILOT_PROVIDER_TYPE"
COPILOT_PROVIDER_API_KEY_ENV: Final = "COPILOT_PROVIDER_API_KEY"
COPILOT_PROVIDER_BEARER_TOKEN_ENV: Final = "COPILOT_PROVIDER_BEARER_TOKEN"
COPILOT_MODEL_ENV: Final = "COPILOT_MODEL"
COPILOT_HOME_ENV: Final = "COPILOT_HOME"
COPILOT_PROVIDERS_CONFIG_ENV: Final = "COPILOT_PROVIDERS_CONFIG"
COPILOT_PROVIDER_ENV_PREFIX: Final = "COPILOT_PROVIDER_"
COPILOT_PROVIDER_NAME: Final = "litellm"
COPILOT_PROVIDERS_FILE_PREFIX: Final = "litellm-providers-"
COPILOT_MODEL_FLAG: Final = "--model"
COPILOT_PROVIDER_ANTHROPIC: Final = "anthropic"
COPILOT_PROVIDER_OPENAI: Final = "openai"
_COPILOT_SETTINGS_THAT_OUTRANK_THE_PROXY: Final = ("COPILOT_PROVIDER_API_KEY_COMMAND", COPILOT_PROVIDERS_CONFIG_ENV)

_SKIP_VERIFY_FLAG: Final = "--skip-verify"

PROFILE_ANTHROPIC: Final = "anthropic"
PROFILE_OPENAI: Final = "openai"
PROFILE_LITELLM: Final = "litellm"
PROFILE_COPILOT: Final = "copilot"

_KNOWN_AGENTS: Final[dict[str, tuple[str, frozenset[str]]]] = {
    "claude": ("Claude Code", frozenset({PROFILE_ANTHROPIC})),
    "codex": ("Codex", frozenset({PROFILE_OPENAI})),
    "opencode": ("OpenCode", frozenset({PROFILE_OPENAI})),
    "copilot": ("Copilot CLI", frozenset({PROFILE_COPILOT})),
    "pi": ("pi", frozenset({PROFILE_LITELLM})),
}

_INSTALL_DOCS: Final[dict[str, str]] = {
    "claude": "https://docs.claude.com/en/docs/claude-code/setup",
    "codex": "https://developers.openai.com/codex/cli",
    "opencode": "https://opencode.ai/docs",
    "copilot": "https://docs.github.com/en/copilot/how-tos/copilot-cli/set-up-copilot-cli/install-copilot-cli",
    "pi": "https://pi.dev",
}

_HIDDEN_AGENTS: Final = frozenset({"pi"})
_SUBSCRIPTION_LOGINS: Final = MappingProxyType({"claude": "claude.ai", "codex": "ChatGPT"})
_SUBSCRIPTION_AGENTS: Final = frozenset(_SUBSCRIPTION_LOGINS)

CODEX_PROXY_PROVIDER: Final = "litellm"
CODEX_SUBSCRIPTION_PROVIDER: Final = "lite_subscription"
CODEX_HOME_ENV: Final = "CODEX_HOME"
CODEX_MODEL_CATALOG_FILENAME: Final = "litellm-models.json"
_CODEX_PREFLIGHT_TIMEOUT_SECONDS: Final = 10.0


class AgentRunError(Exception):
    """Raised for any user-actionable failure while preparing to run an agent."""


def agent_profile(command: str) -> tuple[str, frozenset[str]]:
    """Return the (display name, env profiles) for a wrapped command.

    Known agents map to the API family they speak. Anything else gets both
    families so it works regardless of which env vars the tool reads.
    """
    base: Final = os.path.basename(command)
    if base in _KNOWN_AGENTS:
        return _KNOWN_AGENTS[base]
    return base, frozenset({PROFILE_ANTHROPIC, PROFILE_OPENAI})


def _custom_headers_with_litellm_key(existing: str, api_key: str) -> str:
    kept: Final = tuple(
        line for line in existing.splitlines() if line.strip() and not _is_header_line(line, LITELLM_KEY_HEADER)
    )
    return "\n".join((*kept, f"{LITELLM_KEY_HEADER}: Bearer {api_key}"))


def _is_header_line(line: str, name: str) -> bool:
    return line.partition(":")[0].strip().lower() == name


def build_agent_env(
    base_env: Mapping[str, str],
    base_url: str,
    api_key: str,
    profiles: frozenset[str],
    *,
    subscription: bool = False,
    helper_renews_key: bool = False,
) -> dict[str, str]:
    """Return a copy of base_env wired to route the agent through the proxy.

    Anthropic clients (Claude Code) append /v1/messages to ANTHROPIC_BASE_URL,
    so it stays the bare proxy root; OpenAI clients (Codex, OpenCode) expect the
    /v1 suffix on OPENAI_BASE_URL. ANTHROPIC_API_KEY is dropped so a stray
    Anthropic key cannot win over the bearer token we set. ENABLE_TOOL_SEARCH
    defaults to true because Claude Code turns tool search off when
    ANTHROPIC_BASE_URL is not a first-party Anthropic host; a value already in
    the environment is left alone. CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY
    defaults to 1 so Claude Code (v2.1.129+) fills its /model picker from the
    proxy's /v1/models; likewise left alone when already set.
    pi ignores both base URL variables and instead resolves $LITELLM_PROXY_API_KEY
    from its synced models.json provider entry.
    With subscription=True the Anthropic profile keeps Claude Code on its claude.ai login: the key
    travels in the x-litellm-api-key header through ANTHROPIC_CUSTOM_HEADERS, and no
    ANTHROPIC_AUTH_TOKEN or ANTHROPIC_API_KEY is left in the environment, since either one makes
    Claude Code stop using the subscription (and its connectors).
    With helper_renews_key=True the Anthropic profile leaves ANTHROPIC_AUTH_TOKEN out, so Claude Code takes
    its key from the renewing apiKeyHelper in its settings instead of a launch-time copy that expires.
    With subscription=True the OpenAI profile keeps Codex on its ChatGPT login: the key goes to
    LITELLM_PROXY_API_KEY, which Codex sends in the x-litellm-api-key header, and OPENAI_API_KEY and
    OPENAI_BASE_URL are left exactly as the caller had them, so the key is never offered to Codex as an
    OpenAI credential and a child process never pairs the caller's own OpenAI key with the proxy URL.
    Copilot CLI takes the proxy as its COPILOT_PROVIDER_* provider, which needs no GitHub login. It speaks
    chat completions at /v1 unless the caller exported COPILOT_PROVIDER_TYPE=anthropic, which keeps it on
    /v1/messages from the bare proxy root. The key is exported as both the provider API key and its bearer
    token, so it reaches the proxy in the Authorization header on either wire format. A key command or
    providers file already in the environment is dropped, since Copilot CLI would use either one in place
    of the proxy and its key.
    """
    env: Final = dict(base_env)
    root: Final = base_url.rstrip("/")
    if PROFILE_ANTHROPIC in profiles:
        env[ANTHROPIC_BASE_URL_ENV] = root
        if subscription:
            env[ANTHROPIC_CUSTOM_HEADERS_ENV] = _custom_headers_with_litellm_key(
                env.get(ANTHROPIC_CUSTOM_HEADERS_ENV, ""), api_key
            )
            env.pop(ANTHROPIC_AUTH_TOKEN_ENV, None)
        elif helper_renews_key:
            env.pop(ANTHROPIC_AUTH_TOKEN_ENV, None)
        else:
            env[ANTHROPIC_AUTH_TOKEN_ENV] = api_key
        env.pop(ANTHROPIC_API_KEY_ENV, None)
        if ENABLE_TOOL_SEARCH_ENV not in env:
            env[ENABLE_TOOL_SEARCH_ENV] = ENABLE_TOOL_SEARCH_VALUE
        if ENABLE_GATEWAY_MODEL_DISCOVERY_ENV not in env:
            env[ENABLE_GATEWAY_MODEL_DISCOVERY_ENV] = ENABLE_GATEWAY_MODEL_DISCOVERY_VALUE
    if PROFILE_OPENAI in profiles:
        if subscription:
            env[LITELLM_PROXY_API_KEY_ENV] = api_key
        else:
            env[OPENAI_BASE_URL_ENV] = root + "/v1"
            env[OPENAI_API_KEY_ENV] = api_key
    if PROFILE_LITELLM in profiles:
        env[LITELLM_PROXY_API_KEY_ENV] = api_key
    if PROFILE_COPILOT in profiles:
        speaks_anthropic: Final = env.get(COPILOT_PROVIDER_TYPE_ENV) == COPILOT_PROVIDER_ANTHROPIC
        env[COPILOT_PROVIDER_TYPE_ENV] = COPILOT_PROVIDER_ANTHROPIC if speaks_anthropic else COPILOT_PROVIDER_OPENAI
        env[COPILOT_PROVIDER_BASE_URL_ENV] = root if speaks_anthropic else root + "/v1"
        env[COPILOT_PROVIDER_API_KEY_ENV] = api_key
        env[COPILOT_PROVIDER_BEARER_TOKEN_ENV] = api_key
        for outranking in _COPILOT_SETTINGS_THAT_OUTRANK_THE_PROXY:
            env.pop(outranking, None)
    return env


def codex_proxy_provider(base_url: str, *, subscription: bool = False) -> Mapping[str, str | bool]:
    return MappingProxyType(
        {
            "name": "LiteLLM proxy",
            "base_url": base_url.rstrip("/") + "/v1",
            "wire_api": "responses",
            "supports_websockets": False,
            "requires_openai_auth": subscription,
        }
    )


_SETTINGS_FLAG: Final = "--settings"
_SUBSCRIPTION_SETTINGS_ENV: Final = MappingProxyType({ANTHROPIC_AUTH_TOKEN_ENV: "", ANTHROPIC_API_KEY_ENV: ""})
_SETTINGS_OVERRIDE_ADAPTER: Final = TypeAdapter(dict[str, JsonValue])


def _settings_flag_spans(args: Sequence[str]) -> tuple[tuple[int, int, str], ...]:
    """(start, end, value) of every `--settings X` or `--settings=X` in args, in order."""
    return tuple(
        (i, i + 1, arg.partition("=")[2]) if arg != _SETTINGS_FLAG else (i, i + 2, "".join(args[i + 1 : i + 2]))
        for i, arg in enumerate(args)
        if arg == _SETTINGS_FLAG or arg.startswith(_SETTINGS_FLAG + "=")
    )


def _split_settings_flags(args: Sequence[str]) -> tuple[str | None, tuple[str, ...]]:
    """The value of the last `--settings` the user passed (the one Claude Code would keep), and args without any."""
    spans: Final = _settings_flag_spans(args)
    covered: Final = frozenset(chain.from_iterable(range(start, end) for start, end, _ in spans))
    rest: Final = tuple(arg for i, arg in enumerate(args) if i not in covered)
    return (spans[-1][2] if spans else None), rest


def _load_settings_override(value: str) -> Mapping[str, JsonValue]:
    """The user's `--settings` value: inline JSON when it starts with `{`, else a settings file that must exist."""
    if value.lstrip().startswith("{"):
        try:
            return _SETTINGS_OVERRIDE_ADAPTER.validate_json(value)
        except ValidationError as e:
            raise AgentRunError(f"`{_SETTINGS_FLAG}` is not a JSON object: {value}") from e
    path: Final = Path(value).expanduser()
    try:
        return load_json_or_empty(path) if path.is_file() else _missing_settings_file(path)
    except ClaudeSettingsError as e:
        raise AgentRunError(str(e)) from e
    except OSError as e:
        raise AgentRunError(f"`{_SETTINGS_FLAG}` must be a settings file or a JSON object, got: {value}") from e


def _missing_settings_file(path: Path) -> Mapping[str, JsonValue]:
    raise AgentRunError(f"`{_SETTINGS_FLAG}` file not found: {path}")


def _settings_env(settings: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    env: Final = settings.get(ENV_KEY)
    return env if isinstance(env, dict) else {}


def _settings_json(base: Mapping[str, JsonValue], api_key: str, inherited_headers: str) -> str:
    base_env: Final = _settings_env(base)
    own_headers: Final = base_env.get(ANTHROPIC_CUSTOM_HEADERS_ENV)
    headers: Final = _custom_headers_with_litellm_key(
        own_headers if isinstance(own_headers, str) else inherited_headers, api_key
    )
    overlay: Final = {**base_env, **_SUBSCRIPTION_SETTINGS_ENV, ANTHROPIC_CUSTOM_HEADERS_ENV: headers}
    return json.dumps({**base, API_KEY_HELPER_KEY: "", ENV_KEY: overlay}, separators=(",", ":"))


def _inherited_custom_headers(settings_files: Sequence[Mapping[str, JsonValue]], environ: Mapping[str, str]) -> str:
    """The ANTHROPIC_CUSTOM_HEADERS Claude Code would apply without the overlay: the first settings file in
    precedence order that sets it, else the process environment."""
    from_files: Final = (_settings_env(settings).get(ANTHROPIC_CUSTOM_HEADERS_ENV) for settings in settings_files)
    return next(
        (value for value in from_files if isinstance(value, str)), environ.get(ANTHROPIC_CUSTOM_HEADERS_ENV, "")
    )


def claude_settings_files(
    read_settings: Callable[[Path], Mapping[str, JsonValue]], environ: Mapping[str, str], project_dir: Path
) -> tuple[Mapping[str, JsonValue], ...]:
    """The settings files Claude Code merges below `--settings`, highest precedence first: project local, project,
    then user. A missing file reads as empty, a malformed one is a clean CLI error."""
    paths: Final = (
        project_dir / ".claude" / "settings.local.json",
        project_dir / ".claude" / "settings.json",
        claude_settings_path(environ),
    )
    try:
        return tuple(read_settings(path) for path in paths)
    except ClaudeSettingsError as e:
        raise AgentRunError(str(e)) from e


def claude_api_key_helper(
    args: Sequence[str],
    read_settings: Callable[[Path], Mapping[str, JsonValue]],
    environ: Mapping[str, str],
    project_dir: Path,
) -> JsonValue:
    """The first apiKeyHelper in Claude Code's settings precedence, the user's last `--settings` on top. One lite
    cannot read counts as none, so the key stays exported as before."""
    override_value, _ = _split_settings_flags(args)
    try:
        override: Final = () if override_value is None else (_load_settings_override(override_value),)
    except AgentRunError:
        return None
    settings_files: Final = (*override, *_readable_settings_files(read_settings, environ, project_dir))
    return next((settings[API_KEY_HELPER_KEY] for settings in settings_files if API_KEY_HELPER_KEY in settings), None)


def _claude_settings_blank_auth_token(
    read_settings: Callable[[Path], Mapping[str, JsonValue]], environ: Mapping[str, str], project_dir: Path
) -> bool:
    """Whether the ANTHROPIC_AUTH_TOKEN Claude Code takes from its settings files is the blank one a
    `lite login --pkce --config-claude` writes, which hides a key exported at launch."""
    tokens: Final = (
        _settings_env(settings).get(ANTHROPIC_AUTH_TOKEN_ENV)
        for settings in _readable_settings_files(read_settings, environ, project_dir)
    )
    return next((token for token in tokens if token is not None), None) == ""


def _claude_settings_override_auth_token(
    read_settings: Callable[[Path], Mapping[str, JsonValue]],
    environ: Mapping[str, str],
    project_dir: Path,
    api_key: str,
) -> bool:
    """Whether Claude Code's settings files pin an ANTHROPIC_AUTH_TOKEN different from this launch's key."""
    tokens: Final = (
        _settings_env(settings).get(ANTHROPIC_AUTH_TOKEN_ENV)
        for settings in _readable_settings_files(read_settings, environ, project_dir)
    )
    saved: Final = next((token for token in tokens if token is not None), None)
    return saved is not None and saved != api_key


def _claude_settings_override_proxy(
    read_settings: Callable[[Path], Mapping[str, JsonValue]],
    environ: Mapping[str, str],
    project_dir: Path,
    base_url: str,
) -> bool:
    """Whether Claude Code's settings files pin a different ANTHROPIC_BASE_URL than this launch's proxy."""
    urls: Final = (
        _settings_env(settings).get(ANTHROPIC_BASE_URL_ENV)
        for settings in _readable_settings_files(read_settings, environ, project_dir)
    )
    saved: Final = next((url for url in urls if isinstance(url, str) and url.strip()), None)
    return saved is not None and saved.rstrip("/") != base_url.rstrip("/")


_CLAUDE_MODEL_ENV_KEYS: Final[tuple[str, ...]] = (
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
)


def _claude_settings_override_model(
    read_settings: Callable[[Path], Mapping[str, JsonValue]],
    environ: Mapping[str, str],
    project_dir: Path,
) -> bool:
    """Whether Claude Code's settings files pin a model or tier env var that conflicts with this launch's env."""
    desired: Final = {key: environ[key] for key in _CLAUDE_MODEL_ENV_KEYS if environ.get(key)}
    if not desired:
        return False
    files: Final = _readable_settings_files(read_settings, environ, project_dir)
    if "ANTHROPIC_MODEL" in desired:
        saved_models: Final = (settings.get("model") for settings in files if isinstance(settings.get("model"), str))
        saved_model: Final = next((value for value in saved_models if value), None)
        if saved_model is not None and saved_model != desired["ANTHROPIC_MODEL"]:
            return True
    for key, expected in desired.items():
        saved_values = (_settings_env(settings).get(key) for settings in files)
        saved_value = next((value for value in saved_values if value is not None), None)
        if saved_value is not None and saved_value != expected:
            return True
    return False


def _launch_key_overlay_args(
    command: Sequence[str],
    base_url: str,
    api_key: str,
    settings_hide_key: bool,
    environ: Mapping[str, str],
    write_overlay: Callable[[str, str, Mapping[str, str]], Path],
    *,
    override_saved_model: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """A `--settings` overlay carrying the key this launch resolved, and the proxy it was issued for, when Claude
    Code's settings would hide it. It merges the user's last `--settings`, since Claude Code keeps only the last.
    The file is named by its contents, so two launches share one only when they carry the same settings."""
    if not settings_hide_key:
        return (), tuple(command[1:])
    user_value, rest = _split_settings_flags(tuple(command[1:]))
    base: Final[Mapping[str, JsonValue]] = _load_settings_override(user_value) if user_value is not None else {}
    forced_model_env: Final[Mapping[str, str]] = (
        {key: environ[key] for key in _CLAUDE_MODEL_ENV_KEYS if environ.get(key)} if override_saved_model else {}
    )
    overlay_model: Final[Mapping[str, JsonValue]] = (
        {"model": environ["ANTHROPIC_MODEL"]} if override_saved_model and environ.get("ANTHROPIC_MODEL") else {}
    )
    overlay: Final = {
        API_KEY_HELPER_KEY: "",
        **overlay_model,
        **base,
        ENV_KEY: {
            ANTHROPIC_AUTH_TOKEN_ENV: api_key,
            ANTHROPIC_BASE_URL_ENV: base_url.rstrip("/"),
            **forced_model_env,
            **_settings_env(base),
        },
    }
    text: Final = json.dumps(overlay, separators=(",", ":"))
    name: Final = f"{LAUNCH_KEY_OVERLAY_PREFIX}{hashlib.sha256(text.encode()).hexdigest()[:16]}.json"
    return (_SETTINGS_FLAG, str(write_overlay(name, text, environ))), rest


def _readable_settings_files(
    read_settings: Callable[[Path], Mapping[str, JsonValue]], environ: Mapping[str, str], project_dir: Path
) -> tuple[Mapping[str, JsonValue], ...]:
    try:
        return claude_settings_files(read_settings, environ, project_dir)
    except AgentRunError:
        return ()


def write_settings_overlay(name: str, text: str, environ: Mapping[str, str]) -> Path:
    """Write the overlay next to Claude Code's own settings.json (so under CLAUDE_CONFIG_DIR when set) and return
    its path. The file is replaced in one step with mode 0600, so a Claude Code starting at the same time never
    reads half of it. It carries the LiteLLM key, which is why it is a private file and not an inline `--settings`
    argument that every local user could read from the process list, and why it does not pile up in the temp dir."""
    path: Final = claude_settings_path(environ).parent / name
    path.parent.mkdir(parents=True, exist_ok=True)
    _replace_file(path, text)
    return path


def subscription_launch_args(
    command: Sequence[str],
    api_key: str,
    environ: Mapping[str, str],
    settings_files: Sequence[Mapping[str, JsonValue]],
    write_overlay: Callable[[str, str, Mapping[str, str]], Path],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The `--settings` that keeps Claude Code on its claude.ai login, plus the user's remaining args.

    Claude Code applies `env` from its settings files over the process environment, so a key that `lite up` or
    `lite configure claude` left in ANTHROPIC_AUTH_TOKEN would land back in `Authorization`, and an
    ANTHROPIC_CUSTOM_HEADERS there would drop the x-litellm-api-key header, and an apiKeyHelper outranks the
    claude.ai login. The overlay blanks both credential keys and the helper (read as unset for this session only)
    and carries the custom headers with the LiteLLM key appended, taking the headers from the user's
    `--settings`, else the settings files in Claude Code's precedence order, else the process environment. Any
    `--settings` the user passed is stripped and the last one (inline JSON or a file, the one Claude Code would
    keep) is merged in, since Claude Code keeps only the last `--settings`.
    """
    inherited: Final = _inherited_custom_headers(settings_files, environ)
    user_value, rest = _split_settings_flags(tuple(command[1:]))
    base: Final[Mapping[str, JsonValue]] = _load_settings_override(user_value) if user_value is not None else {}
    overlay: Final = write_overlay(OVERLAY_FILE_NAME, _settings_json(base, api_key, inherited), environ)
    return (_SETTINGS_FLAG, str(overlay)), rest


def _codex_proxy_args(base_url: str, subscription: bool) -> list[str]:
    """Codex `-c` overrides that point it at the proxy.

    Codex ignores OPENAI_BASE_URL (it always dials api.openai.com), so the env
    profile alone cannot route it. It does honor a custom provider, so define one
    inline; supports_websockets=false forces the HTTP/SSE Responses transport
    because the proxy does not speak the Responses WebSocket protocol. The key is
    read from OPENAI_API_KEY, which build_agent_env already exports.
    With subscription=True the provider is `lite_subscription` with requires_openai_auth, so Codex
    signs in with its own ChatGPT login, and the key travels in the x-litellm-api-key header from
    LITELLM_PROXY_API_KEY. It sets no env_key, which would win over the login. A `-c` override cannot
    remove keys, so the id is one no config.toml defines: `lite configure codex` writes `litellm`, and
    the cookbook tells users to write `litellm_subscription`, whose env_key or headers would otherwise apply.
    """
    provider_id: Final = CODEX_SUBSCRIPTION_PROVIDER if subscription else CODEX_PROXY_PROVIDER
    provider: Final = f"model_providers.{provider_id}"
    credential: Final = (
        f"{provider}.env_http_headers={{{json.dumps(LITELLM_KEY_HEADER)}={json.dumps(LITELLM_PROXY_API_KEY_ENV)}}}"
        if subscription
        else f'{provider}.env_key="{OPENAI_API_KEY_ENV}"'
    )
    return [
        "-c",
        f'model_provider="{provider_id}"',
        *(
            argument
            for key, value in codex_proxy_provider(base_url, subscription=subscription).items()
            for argument in ("-c", f"{provider}.{key}={json.dumps(value)}")
        ),
        "-c",
        credential,
        "-c",
        f"{provider}.http_headers={{}}",
    ]


_PROXY_ARGS: Final[dict[str, Callable[[str, bool], list[str]]]] = {
    "codex": _codex_proxy_args,
}


def prepare_pi(
    base_url: str,
    api_key: str,
    base_env: Mapping[str, str],
    *,
    get: Callable[..., requests.Response] = requests.get,
) -> tuple[str, ...]:
    """Sync the proxy's model list into pi's models.json before handoff.

    pi has no base-URL env vars, so this file is the only way to point it at the
    proxy. Only the litellm provider entry is touched; the synced entry references
    the key as $LITELLM_PROXY_API_KEY, which build_agent_env exports. The returned
    --model pin is needed because pi ignores a bare --provider when picking the
    interactive startup model; a user-supplied --model comes later in argv and wins.
    """
    ids: Final = fetch_model_ids(base_url, api_key, get=get)
    if isinstance(ids, PiSyncError):
        raise AgentRunError(
            f"{ids.message} pi would have nothing to run."
            if ids.kind in (ListingFailure.EMPTY, ListingFailure.UNNAMED)
            else ids.message
        )
    limits: Final = fetch_model_limits(base_url, api_key, get=get)
    path: Final = models_json_path(base_env)
    error: Final = sync_models_json(path, base_url, ids, limits)
    if error is not None:
        raise AgentRunError(error.message)
    click.echo(f"litellm: synced {len(ids)} proxy models into {path}")
    return ("--model", f"{PI_PROVIDER_NAME}/{ids[0]}")


def _warn(message: str) -> None:
    click.echo(message, err=True)


_CODEX_STOP_HOOKS_DECLARED: Final = re.compile(
    r"^\s*(\[\[\s*\"?hooks\"?\s*\.\s*\"?Stop\"?\s*\]\]|\"?hooks\"?(?:\s*\.\s*\"?Stop\"?)?\s*=|\[\s*\"?hooks\"?\s*\])",
    re.MULTILINE,
)


def codex_config_path(base_env: Mapping[str, str]) -> Path:
    return Path(base_env.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"


def codex_declares_stop_hooks(config_path: Path) -> bool:
    """A config that cannot be read or decoded declares nothing we can see; Codex reports its own
    TOML failure at launch, so the pre-check must not be the thing that stops `lite codex`."""
    try:
        return _CODEX_STOP_HOOKS_DECLARED.search(config_path.read_text(encoding="utf-8")) is not None
    except (OSError, UnicodeDecodeError):
        return False


def prepare_codex(
    base_url: str,
    api_key: str,
    base_env: Mapping[str, str],
    *,
    install: Callable[[], str] = install_statusline_script,
    warn: Callable[[str], None] = _warn,
) -> tuple[str, ...]:
    """A `-c hooks.Stop=` session flag replaces the user's whole Stop list, so their own hooks win over ours."""
    if codex_declares_stop_hooks(codex_config_path(base_env)):
        warn("litellm: your Codex config already declares hooks; not adding the routed-model Stop hook")
        return ()
    try:
        command: Final = install()
    except ClaudeSettingsError as e:
        raise AgentRunError(str(e)) from e
    return ("-c", f'hooks.Stop=[{{hooks=[{{type="command",command={json.dumps(command)}}}]}}]')


_Preparer: TypeAlias = Callable[[str, str, Mapping[str, str]], Sequence[str]]

_PREPARERS: Final[Mapping[str, _Preparer]] = MappingProxyType({"pi": prepare_pi, "codex": prepare_codex})


def agent_launch_args(command: str, base_url: str, *, subscription: bool = False) -> list[str]:
    """Extra CLI args an agent needs to actually honor the proxy.

    Claude Code and OpenCode respect the exported env vars, so they get nothing
    here; Codex needs its provider pointed via config overrides.
    """
    builder: Final = _PROXY_ARGS.get(os.path.basename(command))
    return builder(base_url, subscription) if builder else []


class ListedModel(LiteLLMBaseModel):
    """The fields of a /v1/models entry that an OpenCode or Codex model entry is built from."""

    id: str
    mode: str | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None


class _ModelListing(LiteLLMBaseModel):
    data: tuple[ListedModel, ...]


_MODEL_LISTING: Final = TypeAdapter(_ModelListing)
_CHAT_MODES: Final[frozenset[str]] = frozenset({"chat", "responses"})
_NO_EXTRA_ENV: Final[Mapping[str, str]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class ModelSyncSkipped:
    """Why the model list was not synced, plus any env the launch still needs without it."""

    reason: str
    env: Mapping[str, str] = field(default_factory=lambda: _NO_EXTRA_ENV)


@dataclass(frozen=True, slots=True)
class ModelSyncArgs:
    """CLI args, placed before the user's own, that hand an agent the synced model list."""

    args: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ModelSyncLaunch:
    """Env that hands an agent the synced model list, plus the user's own args naming models the way that list does."""

    env: Mapping[str, str]
    args: tuple[str, ...]
    notes: tuple[str, ...] = ()


ModelSyncResult: TypeAlias = Mapping[str, str] | ModelSyncArgs | ModelSyncLaunch | ModelSyncSkipped


def _chat_models(models: Sequence[ListedModel]) -> tuple[ListedModel, ...]:
    return tuple(m for m in models if m.mode is None or m.mode in _CHAT_MODES)


def _fetch_model_listing(
    base_url: str,
    api_key: str,
    *,
    get: Callable[..., requests.Response],
) -> tuple[ListedModel, ...] | ModelSyncSkipped:
    url: Final = base_url.rstrip("/") + "/v1/models"
    try:
        resp: Final = get(url, headers=MappingProxyType({"Authorization": f"Bearer {api_key}"}), timeout=10)
    except requests.RequestException as e:
        return ModelSyncSkipped(f"could not reach {url}: {e}")
    if resp.status_code != 200:
        return ModelSyncSkipped(f"{url} returned HTTP {resp.status_code}")
    try:
        listing: Final = _MODEL_LISTING.validate_json(resp.content)
    except ValidationError:
        return ModelSyncSkipped(f"{url} returned an unexpected body")
    return tuple(m for m in listing.data if m.id != ALL_PROXY_MODELS)


class _DeploymentParams(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    custom_llm_provider: str | None = None
    api_base: str | None = None
    litellm_credential_name: str | None = None
    reasoning_effort: JsonValue = None


class _DeploymentInfo(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    team_public_model_name: str | None = None
    team_id: str | None = None
    blocked: bool | None = None
    service_tiers: JsonValue = None
    display_name: JsonValue = None
    description: JsonValue = None
    codex_priority: JsonValue = None


class _Deployment(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    model_name: str
    litellm_params: _DeploymentParams
    model_info: _DeploymentInfo | None = None


class _DeploymentListing(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[_Deployment, ...]


@dataclass(frozen=True, slots=True)
class ModelUpstream:
    """The OpenAI model every deployment behind a public name routes to, and the reasoning effort they all pin."""

    model: str
    reasoning_effort: str | None = None


@dataclass(frozen=True, slots=True)
class ConfiguredModelInfo:
    """The service tiers, display name, description and place the proxy's own Codex catalog serves the caller for a
    public name, the first three kept only where the operator configured them: `service_tiers` holds that catalog's
    tiers as the one configured value, and is empty to keep Codex's own, and `codex_priority` is the entry's position
    in that catalog, set for every served name once any deployment configures a priority, so the written catalog
    keeps the proxy's order for this key."""

    service_tiers: tuple[JsonValue, ...] = ()
    display_name: str | None = None
    description: str | None = None
    codex_priority: int | None = None


_UNCONFIGURED: Final = ConfiguredModelInfo()
_NO_CONFIGURED: Final[Mapping[str, ConfiguredModelInfo]] = MappingProxyType({})
_Pinned = TypeVar("_Pinned", bound=Hashable)
_Fetched = TypeVar("_Fetched", bound=LiteLLMBaseModel)


def _public_name(deployment: _Deployment) -> str:
    team_name: Final = deployment.model_info.team_public_model_name if deployment.model_info is not None else None
    return team_name or deployment.model_name


def _is_paused(deployment: _Deployment) -> bool:
    return deployment.model_info is not None and deployment.model_info.blocked is True


def _is_openai_host(params: _DeploymentParams) -> bool:
    if params.api_base is None:
        return not params.litellm_credential_name
    host: Final = urlsplit(params.api_base).hostname or ""
    return host == "api.openai.com" or host.endswith(".api.openai.com")


def _openai_model(params: _DeploymentParams) -> str | None:
    if params.custom_llm_provider not in (None, "openai") or not _is_openai_host(params):
        return None
    provider, slash, name = params.model.partition("/")
    if not slash:
        return params.model
    return name if provider == "openai" else None


def _pinned_effort(params: _DeploymentParams) -> str | None:
    return params.reasoning_effort if isinstance(params.reasoning_effort, str) else None


def _shared_by_every_deployment(values: Iterable[tuple[str, _Pinned]]) -> Mapping[str, _Pinned]:
    distinct: Final = frozenset(values)
    values_per_name: Final = Counter(name for name, _ in distinct)
    return MappingProxyType({name: value for name, value in distinct if values_per_name[name] == 1})


def _upstreams_by_public_name(deployments: Sequence[_Deployment]) -> Mapping[str, ModelUpstream]:
    live: Final = tuple(d for d in deployments if not _is_paused(d))
    models: Final = _shared_by_every_deployment((_public_name(d), _openai_model(d.litellm_params)) for d in live)
    efforts: Final = _shared_by_every_deployment((_public_name(d), _pinned_effort(d.litellm_params)) for d in live)
    return MappingProxyType(
        {name: ModelUpstream(model, efforts.get(name)) for name, model in models.items() if model is not None}
    )


def _fetch_validated(
    url: str,
    api_key: str,
    shape: type[_Fetched],
    *,
    get: Callable[..., requests.Response],
) -> _Fetched | None:
    try:
        resp: Final = get(url, headers=MappingProxyType({"Authorization": f"Bearer {api_key}"}), timeout=10)
    except requests.RequestException:
        return None
    if resp.status_code != 200:
        return None
    try:
        return shape.model_validate_json(resp.content)
    except ValidationError:
        return None


def _is_team_row(deployment: _Deployment) -> bool:
    return deployment.model_info is not None and deployment.model_info.team_id is not None


def _configured_names(
    deployments: Sequence[_Deployment], field: Callable[[_DeploymentInfo], JsonValue]
) -> frozenset[str]:
    shared: Final = frozenset(_public_name(d) for d in deployments if not _is_team_row(d))
    deciding: Final = tuple(d for d in deployments if not _is_team_row(d) or _public_name(d) not in shared)
    return frozenset(_public_name(d) for d in deciding if d.model_info is not None and field(d.model_info) is not None)


def _described_names(deployments: Sequence[_Deployment]) -> frozenset[str]:
    return frozenset(
        _public_name(d)
        for d in deployments
        if d.model_info is not None and d.model_info.description and d.model_info.blocked is not True
    )


def _served_tier(tier: CodexServiceTier) -> JsonValue:
    if tier == generic_service_tier(tier.id):
        return tier.id
    return {"id": tier.id, "name": tier.name, "description": tier.description}


def _served_info(
    model: CodexStockModel,
    named: frozenset[str],
    tiered: frozenset[str],
    described: frozenset[str],
    served_order: bool,
) -> ConfiguredModelInfo:
    return ConfiguredModelInfo(
        service_tiers=([_served_tier(tier) for tier in model.service_tiers],) if model.slug in tiered else (),
        display_name=model.display_name if model.slug in named else None,
        description=model.description if model.slug in described else None,
        codex_priority=model.priority if served_order else None,
    )


def _fetch_configured(
    base_url: str,
    api_key: str,
    models: Sequence[ListedModel],
    deployments: Sequence[_Deployment] | None,
    client_version: str | None,
    *,
    get: Callable[..., requests.Response],
    warn: Callable[[str], None],
) -> Mapping[str, ConfiguredModelInfo]:
    if deployments is None:
        return _NO_CONFIGURED
    named: Final = _configured_names(deployments, lambda info: info.display_name)
    tiered: Final = _configured_names(deployments, lambda info: info.service_tiers)
    described: Final = _described_names(deployments)
    prioritized: Final = frozenset(
        _public_name(d)
        for d in deployments
        if not _is_paused(d) and d.model_info is not None and d.model_info.codex_priority is not None
    )
    undeployed: Final = frozenset(m.id for m in models) - frozenset(_public_name(d) for d in deployments)
    configured: Final = named | tiered | described | prioritized
    if not configured | undeployed:
        return _NO_CONFIGURED
    if client_version is None:
        return _keep_codex_values(configured, "`codex --version` printed no version", warn)
    url: Final = f"{base_url.rstrip('/')}/v1/models?{urlencode({'client_version': client_version})}"
    served: Final = _fetch_validated(url, api_key, CodexStockCatalog, get=get)
    if served is None:
        return _keep_codex_values(configured, f"{url} served no Codex catalog", warn)
    served_slugs: Final = frozenset(m.slug for m in served.models)
    listed_ids: Final = frozenset(m.id for m in models)
    reordered: Final = [m.slug for m in served.models if m.slug in listed_ids] != [
        m.id for m in models if m.id in served_slugs
    ]
    return MappingProxyType(
        {
            m.slug: _served_info(
                m, named | undeployed, tiered | undeployed, described | undeployed, bool(prioritized) or reordered
            )
            for m in served.models
        }
    )


def _keep_codex_values(
    configured: frozenset[str], reason: str, warn: Callable[[str], None]
) -> Mapping[str, ConfiguredModelInfo]:
    if configured:
        warn(f"litellm: Codex keeps its own display names, descriptions, service tiers and model order: {reason}")
    return _NO_CONFIGURED


class _OpenCodeLimit(LiteLLMBaseModel):
    context: int
    output: int


class _OpenCodeVariant(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    reasoningEffort: str


class _OpenCodeReasoningOption(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["effort"] = "effort"
    values: tuple[str, ...]


class _OpenCodeModel(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    limit: _OpenCodeLimit | None = None
    reasoning: Literal[True] | None = None
    reasoning_options: tuple[_OpenCodeReasoningOption, ...] | None = None
    variants: Mapping[str, _OpenCodeVariant] | None = None


class _OpenCodeProviderOptions(LiteLLMBaseModel):
    baseURL: str
    apiKey: str


class _OpenCodeProvider(LiteLLMBaseModel):
    npm: str
    name: str
    options: _OpenCodeProviderOptions
    models: Mapping[str, _OpenCodeModel]


_NO_GROUPS: Final[Mapping[str, ModelLimits]] = MappingProxyType({})
_OPENCODE_CONFIG_ADAPTER: Final = TypeAdapter(Mapping[str, JsonValue])
_NO_OPENCODE_CONFIG: Final[Mapping[str, JsonValue]] = MappingProxyType({})
_OPENCODE_RESOLVED_CONFIG_ADAPTER: Final = TypeAdapter(Sequence[Mapping[str, JsonValue]])
_OPENCODE_SUBSTITUTION: Final = re.compile(r"\{(?:env|file):[^}]*\}")
_OPENCODE_PREFLIGHT_TIMEOUT_SECONDS: Final = 10.0
_OPENCODE_VERSION: Final = re.compile(r"(?:^|[\sv])(\d+)\.\d+\.\d+")


def _opencode_provider_filtered_out(config: Mapping[str, JsonValue]) -> bool:
    enabled: Final = config.get("enabled_providers")
    disabled: Final = config.get("disabled_providers")
    return (isinstance(enabled, list) and OPENCODE_PROVIDER_ID not in enabled) or (
        isinstance(disabled, list) and OPENCODE_PROVIDER_ID in disabled
    )


def _opencode_config_text(config: Mapping[str, object]) -> str:
    """`config` as JSON the launch environment can carry: non-ASCII text as it is where that encodes, escaped where not."""
    text: Final = json.dumps(config, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    try:
        os.fsencode(text)
    except UnicodeEncodeError:
        return json.dumps(config, separators=(",", ":"), allow_nan=False)
    return text


def _survives_a_rewrite(content: str, config: Mapping[str, JsonValue]) -> bool:
    """Whether parsing `content` and writing it back hands OpenCode the same config.

    OpenCode substitutes {env:...} and {file:...} in the raw text, so the rewrite must leave exactly the
    references the text had: an escaped one turns live once rewritten, and one holding non-ASCII text
    changes when escaped. A number past a float's range comes back as a token that is not JSON."""
    try:
        rewritten: Final = _opencode_config_text(config)
    except ValueError:
        return False
    return _OPENCODE_SUBSTITUTION.findall(content) == _OPENCODE_SUBSTITUTION.findall(rewritten)


def _inherited_opencode_config(base_env: Mapping[str, str]) -> Mapping[str, JsonValue] | ModelSyncSkipped:
    """The OPENCODE_CONFIG_CONTENT to add the proxy's provider to, or why it has to stay as it is."""
    content: Final = base_env.get(OPENCODE_CONFIG_CONTENT_ENV)
    if content is None:
        return _NO_OPENCODE_CONFIG
    if not content.strip():
        return ModelSyncSkipped(f"{OPENCODE_CONFIG_CONTENT_ENV} is already set")
    try:
        config: Final = _OPENCODE_CONFIG_ADAPTER.validate_json(content)
    except ValidationError:
        return ModelSyncSkipped(f"{OPENCODE_CONFIG_CONTENT_ENV} is already set and is not a plain JSON object")
    for key in ("provider", "providers"):
        providers = config.get(key, {})
        if not isinstance(providers, dict):
            return ModelSyncSkipped(f"{OPENCODE_CONFIG_CONTENT_ENV} is already set and its `{key}` is not an object")
        if OPENCODE_PROVIDER_ID in providers:
            return ModelSyncSkipped(
                f"{OPENCODE_CONFIG_CONTENT_ENV} already defines the `{OPENCODE_PROVIDER_ID}` provider"
            )
    if _opencode_provider_filtered_out(config):
        return ModelSyncSkipped(
            f"{OPENCODE_CONFIG_CONTENT_ENV} is already set and turns the `{OPENCODE_PROVIDER_ID}` provider off"
        )
    if not _survives_a_rewrite(content, config):
        return ModelSyncSkipped(f"{OPENCODE_CONFIG_CONTENT_ENV} is already set and cannot be rewritten unchanged")
    return config


def _defines_opencode_provider(config: JsonValue | Mapping[str, JsonValue]) -> bool:
    if not isinstance(config, Mapping):
        return False
    return any(
        isinstance(providers := config.get(key), dict) and OPENCODE_PROVIDER_ID in providers
        for key in ("provider", "providers")
    )


def _opencode_major_version(
    binary: str,
    env: Mapping[str, str],
    *,
    run: Callable[..., subprocess.CompletedProcess[str]],
) -> int | None:
    """The major version `opencode --version` prints (`1.19.6`, `opencode v2.6.7`), or None when it cannot be read."""
    try:
        completed: Final = run(
            _windows_command(binary, (binary, "--version")),
            env=dict(env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            timeout=_OPENCODE_PREFLIGHT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None
    found: Final = _OPENCODE_VERSION.search(completed.stdout) if completed.returncode == 0 else None
    return int(found[1]) if found is not None else None


def _opencode_files_define_provider(
    binary: str,
    env: Mapping[str, str],
    *,
    run: Callable[..., subprocess.CompletedProcess[str]],
) -> bool:
    """Whether the config OpenCode resolves for this launch already has a `litellm` provider.

    `opencode debug config` prints one merged object on 1.x and one entry per source, each under `info`,
    on 2.x. 2.x answers it from a background service that it starts when none runs and that the launch
    then shares, so without `--standalone` the launch would run on a service started without the proxy's
    provider. 1.x has no such service and rejects the flag, and an unreadable version gets the flag.
    The output goes to a file because 1.x exits before a pipe has taken a large config. A failed or
    unreadable run counts as no provider, so the launch still gets the model list."""
    isolated: Final = () if _opencode_major_version(binary, env, run=run) == 1 else ("--standalone",)
    try:
        with tempfile.TemporaryFile() as printed:
            completed: Final = run(
                _windows_command(binary, (binary, "debug", "config", *isolated)),
                env=dict(env),
                stdin=subprocess.DEVNULL,
                stdout=printed,
                stderr=subprocess.DEVNULL,
                timeout=_OPENCODE_PREFLIGHT_TIMEOUT_SECONDS,
            )
            printed.seek(0)
            output: Final = printed.read()
    except (OSError, subprocess.SubprocessError):
        return False
    if completed.returncode != 0:
        return False
    try:
        sources: Final = _OPENCODE_RESOLVED_CONFIG_ADAPTER.validate_json(output)
    except ValidationError:
        try:
            return _defines_opencode_provider(_OPENCODE_CONFIG_ADAPTER.validate_json(output))
        except ValidationError:
            return False
    return any(
        _defines_opencode_provider(source) or _defines_opencode_provider(source.get("info")) for source in sources
    )


def _reasoning_efforts(model_id: str, groups: Mapping[str, ModelLimits]) -> tuple[str, ...] | None:
    group: Final = groups.get(model_id)
    return group.supported_reasoning_efforts if group is not None else None


def _opencode_model_entry(model: ListedModel, groups: Mapping[str, ModelLimits]) -> _OpenCodeModel:
    """One OpenCode model entry, with the model group's reasoning efforts as its variants when known.

    OpenCode 1.x builds its own variants for a reasoning model and replaces them only through
    `reasoning_options`. 2.x ignores `reasoning` and `reasoning_options` and builds its own variants
    unless the entry lists some, so the efforts go in all three, and a model with none lists an
    empty `variants`."""
    limit: Final = (
        _OpenCodeLimit(context=model.max_input_tokens, output=model.max_output_tokens)
        if model.max_input_tokens is not None and model.max_output_tokens is not None
        else None
    )
    efforts: Final = _reasoning_efforts(model.id, groups)
    if efforts is None:
        return _OpenCodeModel(name=model.id, limit=limit)
    if not efforts:
        return _OpenCodeModel(name=model.id, limit=limit, variants=MappingProxyType({}))
    return _OpenCodeModel(
        name=model.id,
        limit=limit,
        reasoning=True,
        reasoning_options=(_OpenCodeReasoningOption(values=efforts),),
        variants=MappingProxyType({effort: _OpenCodeVariant(reasoningEffort=effort) for effort in efforts}),
    )


def opencode_provider_config(
    base_url: str,
    models: Sequence[ListedModel],
    groups: Mapping[str, ModelLimits] = _NO_GROUPS,
    inherited: Mapping[str, JsonValue] = _NO_OPENCODE_CONFIG,
) -> str:
    """OPENCODE_CONFIG_CONTENT declaring the proxy as OpenCode provider `litellm`.

    One model entry per chat-capable /v1/models row (mode chat, responses, or
    unknown), so OpenCode's model picker mirrors what the key can call. The key
    is read back through {env:OPENAI_API_KEY}, which build_agent_env exports, so
    it never lands in the config text. OpenCode merges this inline config over
    the user's own files, leaving unrelated keys and providers untouched.
    `groups` is /model_group/info by model group, where the reasoning efforts come from.
    `inherited` is the inline config the launch already had, whose settings and other providers are kept.
    """
    chat_models: Final = _chat_models(models)
    provider: Final = _OpenCodeProvider(
        npm=OPENCODE_PROVIDER_NPM,
        name=OPENCODE_PROVIDER_NAME,
        options=_OpenCodeProviderOptions(
            baseURL=base_url.rstrip("/") + "/v1",
            apiKey=f"{{env:{OPENAI_API_KEY_ENV}}}",
        ),
        models=MappingProxyType({m.id: _opencode_model_entry(m, groups) for m in chat_models}),
    )
    inherited_providers: Final = inherited.get("provider")
    providers: Final = {
        **(inherited_providers if isinstance(inherited_providers, dict) else {}),
        OPENCODE_PROVIDER_ID: provider.model_dump(mode="json", exclude_none=True),
    }
    return _opencode_config_text({**inherited, "provider": providers})


def opencode_model_sync_env(
    base_env: Mapping[str, str],
    base_url: str,
    api_key: str,
    *,
    binary: str = "opencode",
    get: Callable[..., requests.Response] = requests.get,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> Mapping[str, str] | ModelSyncSkipped:
    """Env addition that hands OpenCode the proxy's model list, or why it was skipped.

    Fetches /v1/models with the key, and /model_group/info for each model's reasoning
    efforts, and packs them into OPENCODE_CONFIG_CONTENT.
    An OPENCODE_CONFIG_CONTENT already in the environment keeps its settings and gains
    the provider, unless it or the user's own config files define `litellm`, it turns
    `litellm` off, or it is not plain JSON that survives a rewrite, and a
    failed fetch is reported rather than raised: OpenCode still launches on the
    plain OPENAI_* env, just without a synced model list.
    """
    inherited: Final = _inherited_opencode_config(base_env)
    if isinstance(inherited, ModelSyncSkipped):
        return inherited
    if OPENCODE_CONFIG_CONTENT_ENV in base_env and _opencode_files_define_provider(binary, base_env, run=run):
        return ModelSyncSkipped(
            f"{OPENCODE_CONFIG_CONTENT_ENV} is already set and your OpenCode config defines "
            f"the `{OPENCODE_PROVIDER_ID}` provider"
        )
    listing: Final = _fetch_model_listing(base_url, api_key, get=get)
    if isinstance(listing, ModelSyncSkipped):
        return listing
    groups: Final = fetch_model_limits(base_url, api_key, get=get)
    return MappingProxyType(
        {OPENCODE_CONFIG_CONTENT_ENV: opencode_provider_config(base_url, listing, groups, inherited)}
    )


class _CopilotProvider(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    type: str
    baseUrl: str
    apiKeyCommand: str


class _CopilotLimits(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    max_output_tokens: int
    max_context_window_tokens: int


class _CopilotCapabilities(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    limits: _CopilotLimits


class _CopilotModel(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    provider: str
    maxPromptTokens: int | None = None
    capabilities: _CopilotCapabilities | None = None


class _CopilotProviders(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    providers: tuple[_CopilotProvider, ...]
    models: tuple[_CopilotModel, ...]


_COPILOT_MODEL_PREFIX: Final = COPILOT_PROVIDER_NAME + "/"
_COPILOT_MODEL_FLAG_WITH_VALUE: Final = COPILOT_MODEL_FLAG + "="
_COPILOT_AUTO_MODEL: Final = "auto"
_COPILOT_NO_AUTO_UPDATE_FLAG: Final = "--no-auto-update"
_COPILOT_KEY_COMMAND_SINCE: Final = (1, 0, 113)
_COPILOT_PICKER_MODELS: Final = 50
_COPILOT_STALE_FILE_SECONDS: Final = 7 * 24 * 60 * 60
_COPILOT_VERSION: Final = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_COPILOT_PROVIDERS_FILE_NAME: Final = re.compile(re.escape(COPILOT_PROVIDERS_FILE_PREFIX) + r"[0-9a-f]{16}\.json")
_COPILOT_SESSION_EVENT: Final = b'{"type":"session.'
_COPILOT_SESSION_MODEL: Final = re.compile(
    rb'"(?:selectedModel|newModel)":"' + re.escape(_COPILOT_MODEL_PREFIX.encode()) + rb'([^"]+)"'
)
_COPILOT_MODEL_MENTION: Final = re.compile(re.escape(_COPILOT_MODEL_PREFIX) + r"""([^\s"',\[\]]+)""")
_COPILOT_REPO_AGENT_FOLDERS: Final = (".github/agents", ".claude/agents")


def copilot_providers_path(env: Mapping[str, str], config: str, *, home: Callable[[], Path] = Path.home) -> Path:
    """Named from its contents, so a launch against another proxy or key never rewrites a file a session reads."""
    override: Final = env.get(COPILOT_HOME_ENV)
    root: Final = Path(override) if override else home() / ".copilot"
    return root / f"{COPILOT_PROVIDERS_FILE_PREFIX}{hashlib.sha256(config.encode()).hexdigest()[:16]}.json"


def _copilot_capabilities(model: ListedModel) -> _CopilotCapabilities | None:
    """The output cap, with a context window that still holds the whole prompt beside it.

    Copilot CLI sets the output cap aside from the context window before it sends anything, and for a model id it
    knows it takes that window from its own catalog. A cap as large as the window leaves no room for the prompt, and
    Copilot CLI then exits without sending a request. A model with no known prompt limit gets no cap.
    """
    if model.max_input_tokens is None or model.max_output_tokens is None:
        return None
    return _CopilotCapabilities(
        limits=_CopilotLimits(
            max_output_tokens=model.max_output_tokens,
            max_context_window_tokens=model.max_input_tokens + model.max_output_tokens,
        )
    )


def copilot_providers_config(base_url: str, models: Sequence[ListedModel]) -> str:
    """The providers file that lists the proxy's models in Copilot CLI's /model picker.

    Copilot CLI runs apiKeyCommand for the key, so the file holds no secret: the command prints the key
    `lite copilot` already exports for the session. The output cap goes under capabilities, where Copilot CLI
    only uses it to decide when to summarize a long session, next to a context window that fits the prompt and the cap. As maxOutputTokens it would be sent as max_tokens
    on every request, and a provider rejects one above its own limit.
    """
    config: Final = _CopilotProviders(
        providers=(
            _CopilotProvider(
                name=COPILOT_PROVIDER_NAME,
                type=COPILOT_PROVIDER_OPENAI,
                baseUrl=base_url.rstrip("/") + "/v1",
                apiKeyCommand=f"printenv {COPILOT_PROVIDER_API_KEY_ENV}",
            ),
        ),
        models=tuple(
            _CopilotModel(
                id=m.id,
                provider=COPILOT_PROVIDER_NAME,
                maxPromptTokens=m.max_input_tokens,
                capabilities=_copilot_capabilities(m),
            )
            for m in models
        ),
    )
    return config.model_dump_json(exclude_none=True)


def _copilot_provider_model(model: str, listed: frozenset[str]) -> str:
    """A proxy model name the way Copilot CLI names a providers-file model. One already written that way is kept."""
    if model.startswith(_COPILOT_MODEL_PREFIX) and model not in listed:
        return model
    return _COPILOT_MODEL_PREFIX + model


def _copilot_models_named(args: Sequence[str]) -> tuple[str, ...]:
    after_flag: Final = tuple(value for flag, value in zip(args, args[1:]) if flag == COPILOT_MODEL_FLAG)
    joined: Final = tuple(
        arg.removeprefix(_COPILOT_MODEL_FLAG_WITH_VALUE)
        for arg in args
        if arg.startswith(_COPILOT_MODEL_FLAG_WITH_VALUE)
    )
    return (*after_flag, *joined)


def _copilot_version(
    binary: str,
    env: Mapping[str, str],
    args: Sequence[str],
    *,
    run: Callable[..., subprocess.CompletedProcess[str]],
) -> tuple[int, int, int] | None:
    """The version this launch will run, or None when `copilot --version` does not print one."""
    pinned: Final = (_COPILOT_NO_AUTO_UPDATE_FLAG,) if _COPILOT_NO_AUTO_UPDATE_FLAG in args else ()
    try:
        completed: Final = run(
            _windows_command(binary, (binary, *pinned, "--version")),
            env=dict(env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            timeout=_CODEX_PREFLIGHT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return None
    found: Final = _COPILOT_VERSION.search(completed.stdout) if completed.returncode == 0 else None
    return (int(found[1]), int(found[2]), int(found[3])) if found is not None else None


def _without_copilot_auto(args: Sequence[str], listed: frozenset[str]) -> tuple[str, ...]:
    """The user's args without `--model auto`, which Copilot CLI refuses once a providers file is named."""
    if _COPILOT_AUTO_MODEL in listed:
        return tuple(args)
    return tuple(
        arg
        for previous, arg, following in zip((None, *args), args, (*args[1:], None))
        if not (
            (arg == COPILOT_MODEL_FLAG and following == _COPILOT_AUTO_MODEL)
            or (previous == COPILOT_MODEL_FLAG and arg == _COPILOT_AUTO_MODEL)
            or arg == _COPILOT_MODEL_FLAG_WITH_VALUE + _COPILOT_AUTO_MODEL
        )
    )


def _make_private_dirs(folder: Path) -> None:
    """Create the missing folders the way Copilot CLI creates its home, readable by the user only."""
    for missing in reversed(tuple(p for p in (folder, *folder.parents) if not p.exists())):
        missing.mkdir(mode=0o700, exist_ok=True)


def _remove_stale_copilot_files(current: Path, now: float) -> None:
    for other in current.parent.glob(f"{COPILOT_PROVIDERS_FILE_PREFIX}*.json"):
        if other == current or _COPILOT_PROVIDERS_FILE_NAME.fullmatch(other.name) is None:
            continue
        try:
            if now - other.stat().st_mtime > _COPILOT_STALE_FILE_SECONDS:
                other.unlink()
        except OSError:
            continue


def _copilot_session_model(events: Path) -> str | None:
    """The proxy model a saved session resumes on, or None when it runs on another provider's."""
    try:
        with events.open("rb") as lines:
            chosen: Final = tuple(
                found[1]
                for line in lines
                if line.startswith(_COPILOT_SESSION_EVENT)
                and (found := _COPILOT_SESSION_MODEL.search(line)) is not None
            )
    except OSError:
        return None
    return chosen[-1].decode(errors="replace") if chosen else None


def _copilot_agent_folders(copilot_home: Path, cwd: Path) -> tuple[Path, ...]:
    """Where Copilot CLI loads custom agents from: its home, and each folder from cwd up to the repo root."""
    ancestors: Final = (cwd, *cwd.parents)
    repo_root: Final = next((i for i, folder in enumerate(ancestors) if (folder / ".git").exists()), 0)
    return (
        copilot_home / "agents",
        *(folder / name for folder, name in product(ancestors[: repo_root + 1], _COPILOT_REPO_AGENT_FOLDERS)),
    )


def _copilot_models_mentioned(file: Path) -> tuple[str, ...]:
    try:
        return tuple(_COPILOT_MODEL_MENTION.findall(file.read_text(encoding="utf-8", errors="replace")))
    except OSError:
        return ()


def _copilot_models_in_use(copilot_home: Path, cwd: Path) -> frozenset[str]:
    """The proxy models saved sessions, custom agents and Copilot CLI's settings already run on."""
    agents: Final = chain.from_iterable(folder.glob("*.md") for folder in _copilot_agent_folders(copilot_home, cwd))
    mentioned: Final = map(_copilot_models_mentioned, (copilot_home / "settings.json", *agents))
    resumable: Final = map(_copilot_session_model, copilot_home.glob("session-state/*/events.jsonl"))
    return frozenset((*chain.from_iterable(mentioned), *(model for model in resumable if model is not None)))


def _copilot_arg(previous: str | None, arg: str, listed: frozenset[str]) -> str:
    if previous == COPILOT_MODEL_FLAG:
        return _copilot_provider_model(arg, listed)
    if arg.startswith(_COPILOT_MODEL_FLAG_WITH_VALUE):
        model: Final = arg.removeprefix(_COPILOT_MODEL_FLAG_WITH_VALUE)
        return _COPILOT_MODEL_FLAG_WITH_VALUE + _copilot_provider_model(model, listed)
    return arg


def copilot_model_sync_env(
    base_env: Mapping[str, str],
    base_url: str,
    api_key: str,
    args: Sequence[str] = (),
    *,
    binary: str = "copilot",
    get: Callable[..., requests.Response] = requests.get,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    home: Callable[[], Path] = Path.home,
    cwd: Callable[[], Path] = Path.cwd,
    os_name: str = os.name,
    now: Callable[[], float] = time.time,
) -> Mapping[str, str] | ModelSyncLaunch | ModelSyncSkipped:
    """What starts Copilot CLI with the proxy's chat models in its /model picker, or why it could not.

    The models go into a providers file under Copilot CLI's home, named in COPILOT_PROVIDERS_CONFIG, and
    Copilot CLI then names each one litellm/<model>. A model the user named the proxy's way, in COPILOT_MODEL
    or after --model, is rewritten to that form, and added to the file when the listing lacks it, as a
    model behind a wildcard route does. Without one, Copilot CLI starts on the first chat model the key can
    see, since it refuses to start on a custom provider without a model.

    A COPILOT_PROVIDER_* setting the user exported keeps the launch on the environment provider those
    settings tune, since Copilot CLI ignores them all once a providers file is named. So does Windows,
    which has no printenv for the key command, and a Copilot CLI older than 1.0.113 or one whose version
    cannot be read, since those send no key for a providers file. There the picker stays empty and only
    the starting model is set, unless COPILOT_MODEL already names one.

    The picker file lists the first 50 models, since Copilot CLI repeats every listed model in each request
    it sends, plus any past those that a saved session, a custom agent or Copilot CLI's settings run on,
    since Copilot CLI cannot resume a session or honor an agent on a model the file lacks. `auto` is dropped
    when the proxy lists no model of that name, so the launch starts on the starting model. Picker files
    older than a week are removed, and folders this creates are private to the user.
    """
    pinned: Final = base_env.get(COPILOT_MODEL_ENV)
    tuned_by_env: Final = any(
        name.startswith(COPILOT_PROVIDER_ENV_PREFIX) and name not in _COPILOT_SETTINGS_THAT_OUTRANK_THE_PROXY
        for name in base_env
    )
    reads_key_command: Final = (
        os_name != "nt"
        and not tuned_by_env
        and (_copilot_version(binary, base_env, args, run=run) or (0, 0, 0)) >= _COPILOT_KEY_COMMAND_SINCE
    )
    on_env_provider: Final = not reads_key_command
    if on_env_provider and pinned not in (None, _COPILOT_AUTO_MODEL):
        return _NO_EXTRA_ENV
    listing: Final = _fetch_model_listing(base_url, api_key, get=get)
    if isinstance(listing, ModelSyncSkipped):
        return listing
    chat_models: Final = _chat_models(listing)
    if not chat_models:
        return ModelSyncSkipped(f"{base_url.rstrip('/')}/v1/models lists no chat model for this key")
    listed: Final = frozenset(m.id for m in chat_models)
    pinned_model: Final = None if pinned == _COPILOT_AUTO_MODEL and _COPILOT_AUTO_MODEL not in listed else pinned
    if on_env_provider:
        return _NO_EXTRA_ENV if pinned_model is not None else MappingProxyType({COPILOT_MODEL_ENV: chat_models[0].id})
    launch_args: Final = _without_copilot_auto(args, listed)
    named: Final = (*((pinned_model,) if pinned_model is not None else ()), *_copilot_models_named(launch_args))
    named_ids: Final = dict.fromkeys(
        _copilot_provider_model(name, listed).removeprefix(_COPILOT_MODEL_PREFIX) for name in named
    )
    starting_model: Final = pinned_model if pinned_model is not None else chat_models[0].id
    in_picker: Final = chat_models[:_COPILOT_PICKER_MODELS]
    past_picker: Final = chat_models[_COPILOT_PICKER_MODELS:]
    in_use: Final = (
        _copilot_models_in_use(copilot_providers_path(base_env, "", home=home).parent, cwd())
        if past_picker
        else frozenset[str]()
    )
    unlisted: Final = tuple(ListedModel(id=model_id) for model_id in named_ids if model_id not in listed)
    added: Final = (*(m for m in past_picker if m.id in named_ids or m.id in in_use), *unlisted)
    config: Final = copilot_providers_config(base_url, (*in_picker, *added))
    path: Final = copilot_providers_path(base_env, config, home=home)
    try:
        _make_private_dirs(path.parent)
        _replace_file(path, config)
    except OSError as e:
        return ModelSyncSkipped(f"could not write {path}: {e}", MappingProxyType({COPILOT_MODEL_ENV: starting_model}))
    _remove_stale_copilot_files(path, now())
    cap_note: Final = (
        f"/model lists the first {len(in_picker)} of the proxy's {len(chat_models)} chat models; "
        f"start on any other with {COPILOT_MODEL_FLAG} <name>"
    )
    auto_note: Final = (
        f"the proxy lists no model named {_COPILOT_AUTO_MODEL}, so it is ignored; if the proxy serves one it does "
        f"not list, use {COPILOT_MODEL_FLAG} {_COPILOT_MODEL_PREFIX}{_COPILOT_AUTO_MODEL}"
    )
    dropped_auto: Final = pinned_model != pinned or launch_args != tuple(args)
    return ModelSyncLaunch(
        MappingProxyType(
            {
                COPILOT_PROVIDERS_CONFIG_ENV: str(path),
                COPILOT_MODEL_ENV: _copilot_provider_model(starting_model, listed),
            }
        ),
        tuple(_copilot_arg(previous, arg, listed) for previous, arg in zip((None, *launch_args), launch_args)),
        (*((cap_note,) if past_picker else ()), *((auto_note,) if dropped_auto else ())),
    )


@dataclass(frozen=True, slots=True)
class _OpencodeProbeFailed:
    reason: str


@dataclass(frozen=True, slots=True)
class OpencodeLaunch:
    args: tuple[str, ...]
    service_env: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class _OpencodeStandaloneCommand:
    insert_at: int
    reads_config: bool


_OPENCODE_SERVICE_ENV: Final = TypeAdapter(dict[str, str])


def _run_opencode(
    binary: str, words: Sequence[str], env: Mapping[str, str], *, run: Callable[..., subprocess.CompletedProcess[str]]
) -> str | _OpencodeProbeFailed:
    try:
        completed: Final = run(
            _windows_command(binary, (binary, *words)),
            env=dict(env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            timeout=_OPENCODE_PROBE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return _OpencodeProbeFailed(f"timed out after {_OPENCODE_PROBE_TIMEOUT_SECONDS:g} seconds")
    except (OSError, UnicodeError) as error:
        return _OpencodeProbeFailed(str(error) or type(error).__name__)
    if completed.returncode != 0:
        return _OpencodeProbeFailed(f"exit code {completed.returncode}")
    return completed.stdout


def _opencode_service_env(
    binary: str, env: Mapping[str, str], *, run: Callable[..., subprocess.CompletedProcess[str]]
) -> Mapping[str, str] | _OpencodeProbeFailed:
    printed: Final = _run_opencode(binary, ("service", "get", "env"), env, run=run)
    if isinstance(printed, _OpencodeProbeFailed):
        return printed
    try:
        service_env: Final = _OPENCODE_SERVICE_ENV.validate_json(printed)
    except ValidationError:
        return _OpencodeProbeFailed("it did not print a JSON object of strings")
    return MappingProxyType(
        {name: value for name, value in service_env.items() if name not in _OPENCODE_SERVICE_ONLY_ENV}
    )


def _opencode_service_running(
    binary: str, env: Mapping[str, str], *, run: Callable[..., subprocess.CompletedProcess[str]]
) -> bool | _OpencodeProbeFailed:
    printed: Final = _run_opencode(binary, ("service", "status"), env, run=run)
    if isinstance(printed, _OpencodeProbeFailed):
        return printed
    return printed.strip() != _OPENCODE_SERVICE_STOPPED


def _opencode_command_words(args: Sequence[str]) -> tuple[int, tuple[str, ...]]:
    index: Final = next(
        (
            index
            for index, (previous, arg) in enumerate(zip(("", *args), args))
            if not arg.startswith("-") and previous not in _OPENCODE_VALUE_FLAGS
        ),
        None,
    )
    if index is None:
        return 0, ()
    following: Final = args[index + 1 : index + 2]
    return index, (args[index], *(word for word in following if not word.startswith("-")))


def _opencode_standalone_command(
    help_text: str, index: int
) -> _OpencodeStandaloneCommand | None | _OpencodeProbeFailed:
    if _OPENCODE_HELP_LISTS_STANDALONE.search(help_text) is None:
        return None
    usage: Final = _OPENCODE_HELP_USAGE.search(help_text)
    if usage is None:
        return _OpencodeProbeFailed("its --help has no USAGE line lite can read")
    command: Final = tuple(usage.group(1).split())
    if command[:1] in _OPENCODE_SERVICE_ONLY_COMMANDS:
        return None
    return _OpencodeStandaloneCommand(
        insert_at=index + len(command) if command else 0,
        reads_config=command in _OPENCODE_CONFIG_COMMANDS,
    )


def with_opencode_private_server(
    binary: str,
    args: Sequence[str],
    base_env: Mapping[str, str],
    *,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    warn: Callable[[str], None] = _warn,
) -> OpencodeLaunch:
    """The launch args with `--standalone` added where an OpenCode 2+ launch would read its config from a shared service.

    OpenCode 2 keeps a background service running after the TUI exits, and later
    launches reuse it, so the provider config and key exported here never reach
    the server that lists and calls models. A standalone server is a private
    child of this launch with this env. Only a command whose own --help lists
    it gets one, since OpenCode 1 has no such flag and 2.x adds it command by
    command. Commands that start a session or print the config always get it,
    and the others only when no service runs, so they never start a shared
    service that keeps this env after they exit. `machine` never gets one,
    since OpenCode runs it only on the shared service.
    A `--server`, `--standalone` or `--no-standalone` the user passed wins.
    A private server gets the env set with `opencode service set env` too, which
    OpenCode itself applies only to the shared service.
    """
    unchanged: Final = OpencodeLaunch(tuple(args), _NO_EXTRA_ENV)
    if os.path.splitext(os.path.basename(binary))[0] != "opencode":
        return unchanged
    if any(arg.partition("=")[0] in _OPENCODE_SERVER_FLAGS for arg in args):
        return unchanged
    index, words = _opencode_command_words(args)
    help_text: Final = _run_opencode(binary, (*words, "--help"), base_env, run=run)
    command: Final = (
        help_text
        if isinstance(help_text, _OpencodeProbeFailed)
        else _opencode_standalone_command(click.unstyle(help_text), index)
    )
    if isinstance(command, _OpencodeProbeFailed):
        warn(
            f"litellm: could not check whether OpenCode takes {OPENCODE_STANDALONE_FLAG} ({command.reason}), "
            "so a running OpenCode service may not see the LiteLLM models"
        )
        return unchanged
    if command is None:
        return unchanged
    service_running: Final = False if command.reads_config else _opencode_service_running(binary, base_env, run=run)
    if isinstance(service_running, _OpencodeProbeFailed):
        warn(
            f"litellm: could not check whether the OpenCode service is running ({service_running.reason}), "
            "so this command may start it with the LiteLLM config"
        )
        return unchanged
    if service_running:
        return unchanged
    service_env: Final = _opencode_service_env(binary, base_env, run=run)
    if isinstance(service_env, _OpencodeProbeFailed):
        warn(
            f"litellm: could not read the env set with `opencode service set env` ({service_env.reason}), "
            "so this launch runs without it"
        )
    return OpencodeLaunch(
        (*args[: command.insert_at], OPENCODE_STANDALONE_FLAG, *args[command.insert_at :]),
        _NO_EXTRA_ENV if isinstance(service_env, _OpencodeProbeFailed) else service_env,
    )


def _codex_row(
    model: ListedModel,
    upstream: ModelUpstream | None,
    configured: ConfiguredModelInfo,
    groups: Mapping[str, ModelLimits],
) -> CodexCatalogRow:
    return CodexCatalogRow(
        id=model.id,
        mode=model.mode,
        max_input_tokens=model.max_input_tokens,
        upstream_model=upstream.model if upstream is not None else None,
        reasoning_effort=upstream.reasoning_effort if upstream is not None else None,
        display_name=configured.display_name,
        description=configured.description,
        service_tiers=configured.service_tiers,
        codex_priority=configured.codex_priority,
        supported_reasoning_efforts=_reasoning_efforts(model.id, groups),
    )


def codex_model_catalog(
    models: Sequence[ListedModel],
    stock: Sequence[CodexStockModel],
    instructions: str,
    upstreams: Mapping[str, ModelUpstream],
    configured: Mapping[str, ConfiguredModelInfo],
    groups: Mapping[str, ModelLimits] = _NO_GROUPS,
    client_version: str | None = None,
) -> str | None:
    """The `model_catalog_json` body listing the proxy's chat models, or None if there are none.

    Codex refuses an empty catalog, hence None instead of `{"models": []}`.
    Passing a catalog replaces Codex's built-in one, so a proxy model the
    installed Codex knows keeps that Codex's own entry and the proxy
    decides its place in the picker: the listing orders it, after the names
    `configured` gives a `codex_priority`, lists it even when
    Codex hides it or keeps it off the API, and keeps Codex's upgrade nudge only
    when the model it points at is served too. An alias of such a model, per
    `upstreams`, takes that entry too, minus the defaults Codex picks for the
    model: only its configured service tiers, no upgrade nudge, the reasoning
    effort its deployments pin, and a window no larger than its listed
    max_input_tokens. A model Codex does not know gets the fallback
    entry, with the same base instructions Codex itself uses so the agent never
    runs without a system prompt, and offers the reasoning efforts `groups` gives its model group
    that the installed Codex, at `client_version`, can parse. Every entry takes the display name,
    description, service tiers and priority `configured` holds for its id. Apart from aliases, the window the
    deployments' `model_info.max_input_tokens` gives a model Codex knows, and descriptions never left
    out for size here, since no Codex limits a `model_catalog_json` file (the served catalog they come
    from may already have left out the longest), the catalog is the one `/v1/models?client_version=...`
    serves, built from the installed Codex's own entries instead of the proxy's vendored ones.
    """
    rows: Final = tuple(_codex_row(m, upstreams.get(m.id), configured.get(m.id, _UNCONFIGURED), groups) for m in models)
    body: Final = codex_models_response_json(
        rows,
        stock=MappingProxyType({m.slug: m for m in stock}),
        instructions=instructions,
        byte_limit=None,
        alias_defaults="deployment",
        client_version=client_version,
        fit_discovery_limit=False,
    )
    return body.json if body.listed else None


def codex_model_catalog_path(env: Mapping[str, str], *, home: Callable[[], Path] = Path.home) -> Path:
    override: Final = env.get(CODEX_HOME_ENV)
    root: Final = Path(override) if override else home() / ".codex"
    return root / CODEX_MODEL_CATALOG_FILENAME


def _replace_file(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        _ = tmp.write(text)
    try:
        os.replace(tmp.name, path)
    except OSError:
        Path(tmp.name).unlink(missing_ok=True)
        raise


def _codex_debug_models(
    binary: str,
    args: Sequence[str],
    env: Mapping[str, str],
    *,
    run: Callable[..., subprocess.CompletedProcess[str]],
) -> str | ModelSyncSkipped:
    """What `codex debug models` prints with `args` in front, or why the installed Codex could not run it.

    The command prints the catalog Codex would launch with, without touching
    the network, so it lists the installed Codex's own models and parses a
    catalog override the way a launch does. Releases before 0.130.0 have no
    such command and are reported the same way. A batch shim goes through
    cmd.exe exactly as the launch will.
    """
    name: Final = os.path.basename(binary)
    command: Final = _windows_command(binary, (binary, *args, "debug", "models"))
    try:
        completed: Final = run(
            command,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            timeout=_CODEX_PREFLIGHT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError) as e:
        return ModelSyncSkipped(f"`{name} debug models` failed: {e}")
    if completed.returncode == 0:
        return completed.stdout
    lines: Final = completed.stderr.strip().splitlines()
    detail: Final = lines[0] if lines else "no output"
    return ModelSyncSkipped(f"`{name} debug models` exited {completed.returncode}: {detail}")


def _stock_codex_models(
    binary: str, env: Mapping[str, str], *, run: Callable[..., subprocess.CompletedProcess[str]]
) -> tuple[CodexStockModel, ...] | ModelSyncSkipped:
    printed: Final = _codex_debug_models(binary, (), env, run=run)
    if isinstance(printed, ModelSyncSkipped):
        return printed
    try:
        return CodexStockCatalog.model_validate_json(printed).models
    except ValidationError as e:
        name: Final = os.path.basename(binary)
        return ModelSyncSkipped(f"`{name} debug models` printed no model catalog: {e.errors()[0]['msg']}")


def _codex_version(
    binary: str, env: Mapping[str, str], *, run: Callable[..., subprocess.CompletedProcess[str]]
) -> str | None:
    """The version `codex --version` prints (`codex-cli 0.165.0`), or None when it cannot be read."""
    try:
        completed: Final = run(
            _windows_command(binary, (binary, "--version")),
            env=dict(env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            timeout=_CODEX_PREFLIGHT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return None
    words: Final = completed.stdout.split()
    return words[-1] if completed.returncode == 0 and words else None


def codex_model_sync_args(
    base_env: Mapping[str, str],
    base_url: str,
    api_key: str,
    *,
    binary: str = "codex",
    get: Callable[..., requests.Response] = requests.get,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    home: Callable[[], Path] = Path.home,
    instructions_path: Path = CODEX_BASE_INSTRUCTIONS_PATH,
    warn: Callable[[str], None] = _warn,
) -> ModelSyncArgs | ModelSyncSkipped:
    """`-c model_catalog_json=...` pointing Codex at the proxy's model list, or why it was skipped.

    Codex has no env or inline equivalent of OPENCODE_CONFIG_CONTENT: the catalog
    must be a file, so it is written under $CODEX_HOME (default ~/.codex) and
    atomically replaced on every launch. The Codex at `binary` first lists its
    own models, so the ones the proxy serves keep that Codex's entries, an alias
    included when every unpaused deployment /v1/model/info lists for it routes
    to the same OpenAI model and Codex knows that model, and its version, so a
    model it does not know offers only reasoning efforts it can parse. A name
    whose deployments on /v1/model/info set `display_name` or `service_tiers`
    (its shared deployments when it has any, since a team's copy only serves that
    team's keys), or whose deployment rows of any team set `description`, takes that
    field from the catalog the proxy serves this key at `/v1/models?client_version=...`,
    so the proxy's own team, alias and tier rules decide it, and a tier the proxy could
    only name generically takes the installed Codex's name for it. Once any deployment
    there, a team's copy included, sets `codex_priority`, every name takes its position
    in that catalog, so the file keeps the order the proxy gives this key, and a name it
    lacks follows them. A listed name with no deployment (a key's or team's alias) takes
    its name, description and tiers from that catalog too, since only the proxy can resolve its
    target, even one the key cannot see on /v1/model/info. It then
    reads the file back once before it is handed over. The key never lands in
    the file. A failed fetch, read, listing, write or read-back is reported
    rather than raised: Codex still launches with its built-in catalog and takes
    a proxy model by name via -m, and a rejected file stays on disk to be looked
    at. An unavailable /v1/model/info only leaves every alias on the fallback entry
    and every model on Codex's own display name, description, service tiers and the listing's order, and so does an
    unavailable served catalog or an unreadable Codex version, which `warn` reports
    when a name is configured.
    """
    listing: Final = _fetch_model_listing(base_url, api_key, get=get)
    if isinstance(listing, ModelSyncSkipped):
        return listing
    try:
        instructions: Final = instructions_path.read_text(encoding="utf-8")
    except OSError as e:
        return ModelSyncSkipped(f"could not read {instructions_path}: {e}")
    path: Final = codex_model_catalog_path(base_env, home=home)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return ModelSyncSkipped(f"could not write {path}: {e}")
    stock: Final = _stock_codex_models(binary, base_env, run=run)
    if isinstance(stock, ModelSyncSkipped):
        return stock
    model_info: Final = _fetch_validated(base_url.rstrip("/") + "/v1/model/info", api_key, _DeploymentListing, get=get)
    deployments: Final = model_info.data if model_info is not None else None
    groups: Final = fetch_model_limits(base_url, api_key, get=get)
    version: Final = _codex_version(binary, base_env, run=run)
    catalog: Final = codex_model_catalog(
        listing,
        stock,
        instructions,
        _upstreams_by_public_name(deployments or ()),
        _fetch_configured(base_url, api_key, listing, deployments, version, get=get, warn=warn),
        groups,
        version,
    )
    if catalog is None:
        return ModelSyncSkipped(f"{base_url.rstrip('/')}/v1/models lists no chat models")
    try:
        _replace_file(path, catalog)
    except OSError as e:
        return ModelSyncSkipped(f"could not write {path}: {e}")
    override: Final = f"model_catalog_json={json.dumps(str(path))}"
    read_back: Final = _codex_debug_models(binary, ("-c", override), base_env, run=run)
    if isinstance(read_back, ModelSyncSkipped):
        return read_back
    return ModelSyncArgs(("-c", override))


def agent_model_sync_env(
    binary: str,
    base_env: Mapping[str, str],
    base_url: str,
    api_key: str,
    skip_verify: bool,
    args: Sequence[str] = (),
    *,
    get: Callable[..., requests.Response] = requests.get,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> ModelSyncResult:
    """Extra env or args an agent needs to see the proxy's model list.

    binary is the resolved path the launch will run (`codex.cmd` on a Windows
    npm install). OpenCode takes the list as env, Codex as a `-c` override that
    binary has read back first, and Copilot CLI as a providers file named in env, with `args`, the
    user's own, rewritten to name models the way that file does; Claude Code
    discovers models itself through CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY. skip_verify means the caller
    wants no pre-launch proxy call at all, so the listing is skipped too rather
    than hanging on an offline proxy.
    """
    agent: Final = os.path.splitext(os.path.basename(binary))[0]
    if agent not in ("opencode", "codex", "copilot"):
        return _NO_EXTRA_ENV
    if skip_verify:
        return ModelSyncSkipped(f"{_SKIP_VERIFY_FLAG} was passed")
    if agent == "codex":
        return codex_model_sync_args(base_env, base_url, api_key, binary=binary, get=get, run=run)
    if agent == "copilot":
        return copilot_model_sync_env(base_env, base_url, api_key, args, binary=binary, get=get, run=run)
    return opencode_model_sync_env(base_env, base_url, api_key, binary=binary, get=get, run=run)


def verify_proxy_key(
    base_url: str,
    api_key: str,
    *,
    get: Callable[..., requests.Response] = requests.get,
    key_header: str = "Authorization",
) -> None:
    """Probe the proxy with the key so bad creds fail here, not inside the agent.

    Raises AgentRunError when the proxy is unreachable or rejects the key. Other
    non-2xx responses are tolerated; the agent's own call is the real test.
    """
    url: Final = base_url.rstrip("/") + "/v1/models"
    try:
        resp: Final = get(url, headers={key_header: f"Bearer {api_key}"}, timeout=10)
    except requests.RequestException as e:
        raise AgentRunError(
            f"Could not reach the LiteLLM proxy at {base_url.rstrip('/')}: {e}. "
            "Is it running, and is --base-url (or LITELLM_PROXY_URL) correct?"
        )
    if resp.status_code in (401, 403):
        raise AgentRunError(
            f"LiteLLM rejected your key (HTTP {resp.status_code}). "
            "Run `lite login` to refresh it, or pass a valid --api-key."
        )


def verify_subscription_key(
    base_url: str,
    api_key: str,
    *,
    get: Callable[..., requests.Response] = requests.get,
) -> None:
    verify_proxy_key(base_url, api_key, get=get, key_header=LITELLM_KEY_HEADER)


_WINDOWS_SHIM_SUFFIXES: Final[frozenset[str]] = frozenset({".cmd", ".bat"})
_CMD_LINE_BREAKS: Final = ("\r", "\n")


def _windows_command(path: str, args: Sequence[str]) -> str | tuple[str, ...]:
    """Build what CreateProcess runs, routing batch shims through cmd.exe.

    npm installs Claude Code as `claude.cmd`, which PATHEXT lets shutil.which
    resolve but CreateProcess refuses to run (WinError 193), so a shim has to go
    through the command processor. cmd.exe does not follow the C runtime quoting
    that subprocess would apply to an argument list, and it would split on `&` or
    `|` in a forwarded argument, so the shim case is emitted as one verbatim
    command line with every token quoted. Every switch is load-bearing: `/s`
    makes cmd strip only the outer pair, leaving each token quoted and its
    metacharacters inert, `/e:on` keeps the command extensions that the percent
    guard is built out of, `/v:off` keeps `!` from expanding, and `/d` keeps a
    machine's AutoRun commands out of the launch. argv[0] carries the
    caller-facing name on POSIX; Windows needs the resolved path there.

    Raises AgentRunError for an argument holding a line break, which cmd would
    read as the end of the command line and silently drop the rest of.
    """
    rest: Final = tuple(args[1:])
    if os.path.splitext(path)[1].lower() not in _WINDOWS_SHIM_SUFFIXES:
        return (path, *rest)
    if any(brk in token for token in rest for brk in _CMD_LINE_BREAKS):
        raise AgentRunError(
            f"Cannot pass an argument containing a line break to `{os.path.basename(path)}` on "
            "Windows: cmd.exe ends the command line there, so the agent would silently lose it."
        )
    inner: Final = " ".join(quote_for_cmd(token) for token in (path, *rest))
    return f'cmd.exe /d /e:on /v:off /s /c "{inner}"'


windows_command: Final = _windows_command


def _spawn_and_wait(command: str | Sequence[str], env: Mapping[str, str]) -> int:
    return subprocess.run(command, env=dict(env), check=False).returncode


def _replace_process(
    path: str,
    args: Sequence[str],
    env: Mapping[str, str],
    *,
    execvpe: Callable[..., None] = os.execvpe,
) -> None:
    execvpe(path, list(args), dict(env))


def _hand_off(
    path: str,
    args: Sequence[str],
    env: Mapping[str, str],
    *,
    platform: str = sys.platform,
    replace: Callable[[str, Sequence[str], Mapping[str, str]], None] = _replace_process,
    spawn: Callable[[str | Sequence[str], Mapping[str, str]], int] = _spawn_and_wait,
) -> None:
    """Replace this process with the agent; on Windows, run it as a child instead.

    os.exec* has no process-replacement semantics on Windows: the C runtime
    spawns a detached child and terminates the parent, so the shell reclaims the
    console and the agent's TUI never gets one. Windows therefore waits on the
    child and exits with its status.
    """
    if platform.startswith("win"):
        raise SystemExit(spawn(_windows_command(path, args), env))
    replace(path, list(args), dict(env))


def _restore_controlling_terminal() -> None:
    """Reattach the controlling terminal to stdin before handing off to the agent.

    Completing the browser SSO login can leave stdin detached from the terminal,
    which makes a TUI agent like Claude Code start in non-interactive mode and
    exit immediately. Reopening /dev/tty onto fd 0 gives the agent a live
    terminal; when stdin is still a tty (no login happened) this is a no-op.
    """
    if sys.stdin.isatty():
        return
    try:
        fd: Final = os.open("/dev/tty", os.O_RDONLY)
    except OSError:
        return
    try:
        os.dup2(fd, 0)
    finally:
        os.close(fd)


def _synced_env(synced: ModelSyncResult) -> Mapping[str, str]:
    if isinstance(synced, ModelSyncLaunch | ModelSyncSkipped):
        return synced.env
    return synced if isinstance(synced, Mapping) else _NO_EXTRA_ENV


def run_agent(
    base_url: str,
    api_key: str,
    command: Sequence[str],
    *,
    skip_verify: bool = False,
    subscription: bool = False,
    base_env: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = shutil.which,
    verify: Callable[[str, str], None] = verify_proxy_key,
    verify_subscription: Callable[[str, str], None] = verify_subscription_key,
    sync_models: Callable[
        [str, Mapping[str, str], str, str, bool, Sequence[str]], ModelSyncResult
    ] = agent_model_sync_env,
    private_server: Callable[[str, Sequence[str], Mapping[str, str]], OpencodeLaunch] = with_opencode_private_server,
    warn: Callable[[str], None] = _warn,
    launcher: Callable[[str, Sequence[str], Mapping[str, str]], None] = _hand_off,
    reattach_terminal: Callable[[], None] | None = None,
    preparers: Mapping[str, _Preparer] = MappingProxyType(_PREPARERS),
    read_settings: Callable[[Path], Mapping[str, JsonValue]] = load_json_or_empty,
    write_overlay: Callable[[str, str, Mapping[str, str]], Path] = write_settings_overlay,
    project_dir: Path | None = None,
    key_from_stored_login: bool = False,
    override_saved_model: bool = False,
) -> None:
    """Validate, wire the environment, and hand off to the agent.

    On success this replaces the current process and never returns. Raises
    AgentRunError for missing binaries, an unreachable proxy, a rejected key, or
    a failed pre-launch config sync (pi). reattach_terminal, when given, runs
    just before handoff to restore stdin. key_from_stored_login says api_key is the
    stored `lite login` key, the only one lite's apiKeyHelper may stand in for, since
    it prints that login's key and would replace a key passed with --api-key.
    """
    if not command:
        raise AgentRunError("Nothing to run.")

    display_name, profiles = agent_profile(command[0])
    binary: Final = which(command[0])
    if binary is None:
        docs: Final = _INSTALL_DOCS.get(os.path.basename(command[0]))
        hint: Final = f" Install it first: {docs}" if docs else ""
        raise AgentRunError(f"Could not find `{command[0]}` on your PATH.{hint}")

    if not skip_verify:
        (verify_subscription if subscription else verify)(base_url, api_key)

    env_before_sync: Final = base_env if base_env is not None else os.environ
    project: Final = project_dir if project_dir is not None else Path.cwd()
    reads_helper: Final = not subscription and PROFILE_ANTHROPIC in profiles
    configured_helper: Final = (
        claude_api_key_helper(command[1:], read_settings, env_before_sync, project) if reads_helper else None
    )
    settings_helper: Final = (
        claude_api_key_helper((), read_settings, env_before_sync, project) if reads_helper else None
    )
    helper_renews_key: Final = key_from_stored_login and is_lite_api_key_helper_for(configured_helper, base_url)
    settings_hide_key: Final = (
        reads_helper
        and not helper_renews_key
        and (
            is_lite_api_key_helper(settings_helper)
            or _claude_settings_blank_auth_token(read_settings, env_before_sync, project)
            or _claude_settings_override_auth_token(read_settings, env_before_sync, project, api_key)
            or _claude_settings_override_proxy(read_settings, env_before_sync, project, base_url)
            or (override_saved_model and _claude_settings_override_model(read_settings, env_before_sync, project))
        )
    )
    synced: Final = (
        _NO_EXTRA_ENV
        if subscription
        else sync_models(binary, env_before_sync, base_url, api_key, skip_verify, tuple(command[1:]))
    )
    if isinstance(synced, ModelSyncSkipped):
        warn(f"litellm: not syncing {display_name} models from the proxy: {synced.reason}")
    for note in synced.notes if isinstance(synced, ModelSyncLaunch) else ():
        warn(f"litellm: {note}")

    prepare: Final = None if subscription else preparers.get(os.path.basename(command[0]))
    prepared_args: Final = tuple(prepare(base_url, api_key, env_before_sync)) if prepare is not None else ()

    env: Final = MappingProxyType(
        {
            **build_agent_env(
                env_before_sync,
                base_url,
                api_key,
                profiles,
                subscription=subscription,
                helper_renews_key=helper_renews_key,
            ),
            **_synced_env(synced),
        }
    )
    synced_args: Final = synced.args if isinstance(synced, ModelSyncArgs) else ()
    extra_args: Final = (
        *agent_launch_args(command[0], base_url, subscription=subscription),
        *synced_args,
        *prepared_args,
    )
    settings_args, forwarded = (
        subscription_launch_args(
            command,
            api_key,
            env_before_sync,
            claude_settings_files(read_settings, env_before_sync, project),
            write_overlay,
        )
        if subscription and os.path.basename(command[0]) == "claude"
        else _launch_key_overlay_args(
            command,
            base_url,
            api_key,
            settings_hide_key,
            env_before_sync,
            write_overlay,
            override_saved_model=override_saved_model,
        )
    )
    if reattach_terminal is not None:
        reattach_terminal()
    user_args: Final = synced.args if isinstance(synced, ModelSyncLaunch) else forwarded
    launch: Final = private_server(binary, user_args, env_before_sync)
    argv: Final = [command[0], *extra_args, *settings_args, *launch.args]
    try:
        launcher(binary, argv, MappingProxyType({**launch.service_env, **env}))
    except OSError as e:
        if e.errno != errno.E2BIG or not isinstance(synced, Mapping) or not synced:
            raise
        warn(f"litellm: not syncing {display_name} models from the proxy: the model list is too large to pass on")
        inherited_env: Final = {key: env_before_sync[key] for key in synced if key in env_before_sync}
        unsynced_env: Final = {k: v for k, v in env.items() if k not in synced} | inherited_env
        launcher(binary, argv, MappingProxyType({**launch.service_env, **unsynced_env}))


def _is_interactive() -> bool:
    return sys.stdin.isatty()


def resolve_api_key(ctx: click.Context) -> str:
    ctx_obj: Final = cli_context_obj(ctx)
    base_url: Final = ctx_obj["base_url"]
    api_key = ctx_obj.get("api_key")
    if api_key:
        return api_key

    vault: Final = context_secret_vault(ctx)
    pkce: Final = login_pkce_from_env(default=is_pkce_login(load_token(vault=vault), base_url) or pkce_default())
    if not _is_interactive():
        raise click.ClickException(
            "No LiteLLM key found. Set LITELLM_PROXY_API_KEY (or pass --api-key) for "
            f"non-interactive use, or run `{'lite login --pkce' if pkce else 'lite login'}` from a terminal."
        )

    click.echo("No LiteLLM credentials found; starting login...")
    ctx.invoke(login, pkce=pkce, team=login_team_from_env())
    api_key = get_stored_api_key(expected_base_url=base_url, vault=vault)
    if not api_key:
        raise click.ClickException("Login did not produce an API key; cannot start the agent.")
    return api_key


_SKIP_VERIFY_HELP: Final = "Skip the pre-launch key check against the proxy."
_LOCAL_HELP: Final = (
    "Connect to a zero-config local LiteLLM proxy on 127.0.0.1 "
    "(auto-starts one if `litellm[proxy]` is installed) and pick any model interactively."
)
_LOCAL_PORT_HELP: Final = "Port for the --local LiteLLM proxy (default: 4000)."
_SUBSCRIPTION_HELP: Final = MappingProxyType(
    {
        "claude": (
            "Keep using your claude.ai login (and its connectors). The LiteLLM key is sent in the "
            "x-litellm-api-key header instead of replacing Claude Code's own credential. "
            "Make it the default with `lite config set claude_subscription true`."
        ),
        "codex": (
            "Keep using your ChatGPT login. The LiteLLM key is sent in the "
            "x-litellm-api-key header instead of replacing Codex's own credential. "
            "Make it the default with `lite config set codex_subscription true`."
        ),
    }
)


@dataclass(frozen=True, slots=True)
class _LaunchTarget:
    base_url: str
    api_key: str
    key_from_stored_login: bool
    skip_verify: bool
    spawned_proxy: subprocess.Popen[bytes] | None
    extra_env: Mapping[str, str]
    launch_args: tuple[str, ...]
    launcher: Callable[[str, Sequence[str], Mapping[str, str]], None]


def _loopback_get_fn() -> Callable[..., requests.Response]:
    from .local_proxy import loopback_get

    return loopback_get


def _resolve_launch_target(
    ctx: click.Context,
    binary: str,
    args: Sequence[str],
    *,
    skip_verify: bool,
    started_interactive: bool,
    local: bool,
    local_port: int,
) -> _LaunchTarget:
    if not local:
        ctx_obj: Final = cli_context_obj(ctx)
        return _LaunchTarget(
            base_url=ctx_obj["base_url"],
            api_key=resolve_api_key(ctx),
            key_from_stored_login=ctx_obj.get("api_key_from_token_file", False) or not ctx_obj.get("api_key"),
            skip_verify=skip_verify,
            spawned_proxy=None,
            extra_env={},
            launch_args=tuple(args),
            launcher=_hand_off,
        )

    from .local_proxy import (
        LocalProxyError,
        ensure_local_proxy,
        explicit_cli_api_key,
        has_explicit_model_arg,
        local_model_launch_overrides,
        pick_local_model,
        run_managed_subprocess,
    )

    explicit_key: Final = explicit_cli_api_key(ctx)
    try:
        local_base_url, local_api_key, local_proc = ensure_local_proxy(
            port=local_port,
            explicit_api_key=explicit_key,
        )
    except LocalProxyError as e:
        raise click.ClickException(str(e)) from None

    def _make_managed_launcher(
        managed: subprocess.Popen[bytes],
    ) -> Callable[[str, Sequence[str], Mapping[str, str]], None]:
        def _managed_launcher(resolved_binary: str, argv: Sequence[str], env: Mapping[str, str]) -> None:
            run_managed_subprocess(resolved_binary, argv, env, managed)

        return _managed_launcher

    resolved_launcher: Final = _make_managed_launcher(local_proc) if local_proc is not None else _hand_off
    selected_model: Final = (
        pick_local_model(local_base_url, binary=binary, api_key=local_api_key, interactive=started_interactive)
        if not has_explicit_model_arg(args) and started_interactive
        else None
    )
    empty_overrides: Final[tuple[Mapping[str, str], tuple[str, ...]]] = ({}, ())
    model_env, model_args = (
        local_model_launch_overrides(binary, selected_model) if selected_model is not None else empty_overrides
    )
    return _LaunchTarget(
        base_url=local_base_url,
        api_key=local_api_key,
        key_from_stored_login=False,
        skip_verify=skip_verify,
        spawned_proxy=local_proc,
        extra_env=model_env,
        launch_args=(*model_args, *args),
        launcher=resolved_launcher,
    )


def _launch(
    ctx: click.Context,
    binary: str,
    args: Sequence[str],
    *,
    skip_verify: bool,
    subscription: bool | None = None,
    local: bool = False,
    local_port: int = 4000,
) -> None:
    started_interactive: Final = _is_interactive()
    target: Final = _resolve_launch_target(
        ctx,
        binary,
        args,
        skip_verify=skip_verify,
        started_interactive=started_interactive,
        local=local,
        local_port=local_port,
    )

    display_name, _profiles = agent_profile(binary)
    use_subscription: Final = subscription if subscription is not None else subscription_default(binary)
    login_note: Final = f" (keeping your {_SUBSCRIPTION_LOGINS[binary]} login)" if use_subscription else ""
    click.echo(f"litellm: routing {display_name} through proxy at {target.base_url.rstrip('/')}{login_note}")

    base_env_override: Final[Mapping[str, str] | None] = (
        {**os.environ, **target.extra_env} if target.extra_env else None
    )

    try:
        if local:
            local_get: Final = _loopback_get_fn()

            def _verify_local(url: str, key: str) -> None:
                verify_proxy_key(url, key, get=local_get)

            def _sync_local_models(
                resolved_binary: str,
                env_map: Mapping[str, str],
                url: str,
                key: str,
                skip: bool,
                cmd_args: Sequence[str],
            ) -> ModelSyncResult:
                return agent_model_sync_env(resolved_binary, env_map, url, key, skip, cmd_args, get=local_get)

            def _prepare_local_pi(url: str, key: str, env_map: Mapping[str, str]) -> tuple[str, ...]:
                return prepare_pi(url, key, env_map, get=local_get)

            run_agent(
                target.base_url,
                target.api_key,
                [binary, *target.launch_args],
                skip_verify=target.skip_verify,
                subscription=use_subscription,
                base_env=base_env_override,
                verify=_verify_local,
                sync_models=_sync_local_models,
                preparers=MappingProxyType({"pi": _prepare_local_pi}),
                launcher=target.launcher,
                reattach_terminal=(_restore_controlling_terminal if started_interactive else None),
                key_from_stored_login=target.key_from_stored_login,
                override_saved_model=bool(target.extra_env),
            )
        else:
            run_agent(
                target.base_url,
                target.api_key,
                [binary, *target.launch_args],
                skip_verify=target.skip_verify,
                subscription=use_subscription,
                base_env=base_env_override,
                launcher=target.launcher,
                reattach_terminal=(_restore_controlling_terminal if started_interactive else None),
                key_from_stored_login=target.key_from_stored_login,
            )
    except AgentRunError as e:
        if target.spawned_proxy is not None:
            from .local_proxy import stop_local_proxy as _stop_proxy

            _stop_proxy(target.spawned_proxy)
        raise click.ClickException(str(e))


_Decorated = TypeVar("_Decorated", bound=Callable[..., object] | click.Command)


def _subscription_option(binary: str) -> Callable[[_Decorated], _Decorated]:
    if binary not in _SUBSCRIPTION_AGENTS:
        return lambda func: func
    return click.option("--subscription/--no-subscription", default=None, help=_SUBSCRIPTION_HELP[binary])


def _user_connection_option(binary: str) -> Callable[[_Decorated], _Decorated]:
    if binary != "claude":
        return lambda func: func
    return click.option(
        "--user-connection", help="Send one prompt from stdin to your connected local Claude Code login."
    )


_SUBSCRIPTION_COMMANDS: Final = frozenset({"connect", "status", "disconnect", "reconnect"})


class _ClaudeCommand(click.Command):
    """`lite claude connect` and its siblings run here. Everything else, `lite claude -- connect` too, goes to Claude."""

    def make_context(
        self,
        info_name: str | None,
        args: list[str],  # mutable-ok: click's own signature, and its parser consumes this list
        parent: click.Context | None = None,
        **extra: object,  # kwargs-ok: click's own signature
    ) -> click.Context:
        if not args or args[0] not in _SUBSCRIPTION_COMMANDS:
            return super().make_context(info_name, args, parent, **extra)
        from .claude_subscription import claude_subscription_group

        return claude_subscription_group.make_context(info_name, args, parent, **extra)

    def invoke(self, ctx: click.Context) -> object:
        """`main`, which the `lite` shell calls, invokes this command even when the context is the group's."""
        result: Final[object] = super().invoke(ctx) if ctx.command is self else ctx.command.invoke(ctx)
        return result


def _make_agent_command(binary: str, display_name: str) -> click.Command:
    @click.command(
        name=binary,
        cls=_ClaudeCommand if binary == "claude" else click.Command,
        context_settings={"ignore_unknown_options": True},
        short_help="Run Claude Code through LiteLLM or with a local connection"
        if binary == "claude"
        else f"Run {display_name} through your LiteLLM proxy",
        hidden=binary in _HIDDEN_AGENTS,
    )
    @click.option("--skip-verify", is_flag=True, default=False, help=_SKIP_VERIFY_HELP)
    @click.option("--local", is_flag=True, default=False, help=_LOCAL_HELP)
    @click.option("--local-port", default=4000, type=int, help=_LOCAL_PORT_HELP)
    @_subscription_option(binary)
    @_user_connection_option(binary)
    @click.argument("args", nargs=-1, type=click.UNPROCESSED)
    @click.pass_context
    def _command(
        ctx: click.Context,
        skip_verify: bool,
        local: bool,
        local_port: int,
        args: Sequence[str],
        subscription: bool | None = None,
        user_connection: str | None = None,
    ) -> None:
        if user_connection is not None:
            from ...credentials import CredentialsManagementClient
            from .claude_connection import run_claude_code

            local_port_explicit: Final = (
                ctx.get_parameter_source("local_port") is click.core.ParameterSource.COMMANDLINE
            )
            if (
                not user_connection
                or args
                or (skip_verify, subscription, local, local_port_explicit) != (False, None, False, False)
            ):
                raise click.UsageError("Use --user-connection NAME alone and supply one prompt on stdin.")
            client: Final = CredentialsManagementClient(cli_context_obj(ctx)["base_url"], resolve_api_key(ctx))
            click.echo(run_claude_code(client, user_connection, sys.stdin.read()))
            return
        _launch(
            ctx,
            binary,
            list(args),
            skip_verify=skip_verify,
            subscription=subscription,
            local=local,
            local_port=local_port,
        )

    _command.help = (
        "By default, route Claude Code through your LiteLLM proxy and forward arguments to claude. "
        "With --user-connection, LiteLLM checks your linked account and Claude Code sends a single prompt "
        "directly to Anthropic. Supply it on stdin without other options or arguments.\n\n"
        "Use `lite claude connect`, `status`, `reconnect` and `disconnect` to manage Claude subscriptions "
        "stored on the proxy."
        if binary == "claude"
        else f"Run {display_name} routed through your LiteLLM proxy.\n\n"
        f"Logs in with LiteLLM if needed, verifies your key against the proxy, "
        f"exports the env vars {binary} reads, then hands off. Any arguments are "
        f"forwarded to `{binary}`."
    )
    return _command


def agent_commands() -> tuple[click.Command, ...]:
    """Build one top-level command per known agent, e.g. `lite claude`."""
    return tuple(_make_agent_command(binary, name) for binary, (name, _profiles) in _KNOWN_AGENTS.items())


__all__ = [
    "AgentRunError",
    "ListedModel",
    "ModelSyncLaunch",
    "ModelSyncSkipped",
    "OpencodeLaunch",
    "agent_commands",
    "agent_launch_args",
    "agent_model_sync_env",
    "agent_profile",
    "build_agent_env",
    "claude_settings_files",
    "copilot_model_sync_env",
    "opencode_model_sync_env",
    "opencode_provider_config",
    "prepare_pi",
    "resolve_api_key",
    "run_agent",
    "subscription_launch_args",
    "verify_proxy_key",
    "verify_subscription_key",
    "with_opencode_private_server",
    "write_settings_overlay",
]
