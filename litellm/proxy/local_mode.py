"""Zero-config local coding-agent proxy mode (`litellm --local`).

Discovers configured provider API keys from the environment and locally pulled
Ollama models, generates an ephemeral DB-free proxy config using `os.environ/...`
references (never writing secrets to disk), enforces loopback-only no-auth
guardrails, and formats startup banners and actionable model-mismatch errors.
"""

import atexit
import ipaddress
import json
import os
import ssl
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from urllib.parse import urlparse

import httpx2 as httpx
import yaml
from pydantic import BaseModel, TypeAdapter, ValidationError

LOCAL_MODE_ENV_VAR: Final = "LITELLM_LOCAL_MODE"
LOCAL_STATE_DIR_ENV_VAR: Final = "LITELLM_LOCAL_STATE_DIR"
DEFAULT_LOCAL_HOST: Final = "127.0.0.1"
DEFAULT_OLLAMA_API_BASE: Final = "http://127.0.0.1:11434"
LOCAL_MODE_IGNORED_DB_ENV_VARS: Final[tuple[str, ...]] = (
    "DATABASE_URL",
    "DIRECT_URL",
    "DATABASE_URL_READ_REPLICA",
    "DATABASE_HOST",
    "DATABASE_USER",
    "DATABASE_USERNAME",
    "DATABASE_PASSWORD",
    "DATABASE_NAME",
    "DATABASE_SCHEMA",
    "DATABASE_HOST_READ_REPLICA",
    "DATABASE_USER_READ_REPLICA",
    "DATABASE_USERNAME_READ_REPLICA",
    "DATABASE_PASSWORD_READ_REPLICA",
    "DATABASE_NAME_READ_REPLICA",
    "DATABASE_SCHEMA_READ_REPLICA",
)
LOCAL_MODE_IGNORED_CONFIG_ENV_VARS: Final[tuple[str, ...]] = (
    "CONFIG_FILE_PATH",
    "LITELLM_CONFIG_BUCKET_NAME",
    "LITELLM_CONFIG_BUCKET_OBJECT_KEY",
    "LITELLM_CONFIG_BUCKET_TYPE",
    "AWS_BUCKET_NAME",
    "GCS_BUCKET_NAME",
)


class _OllamaTagModel(BaseModel, frozen=True):
    name: str = ""


class _OllamaTagsPayload(BaseModel, frozen=True):
    models: tuple[_OllamaTagModel, ...] = ()


_OLLAMA_TAGS_ADAPTER: Final = TypeAdapter(_OllamaTagsPayload)


class _RendezvousRecord(BaseModel, frozen=True):
    pid: int = 0
    token: str = ""


_RENDEZVOUS_RECORD_ADAPTER: Final = TypeAdapter(_RendezvousRecord)


class LocalModeError(RuntimeError):
    """Raised when `litellm --local` cannot start safely or has no providers."""


@dataclass(frozen=True, slots=True)
class LocalProviderSpec:
    provider_id: str
    display_name: str
    env_vars: tuple[str, ...]
    wildcard_prefix: str


@dataclass(frozen=True, slots=True)
class DiscoveredProvider:
    spec: LocalProviderSpec
    env_var: str


@dataclass(frozen=True, slots=True)
class LocalDiscoveryResult:
    providers: tuple[DiscoveredProvider, ...]
    ollama_models: tuple[str, ...]
    ollama_api_base: str

    @property
    def is_empty(self) -> bool:
        return not self.providers and not self.ollama_models


LOCAL_PROVIDERS: Final[tuple[LocalProviderSpec, ...]] = (
    LocalProviderSpec("anthropic", "Anthropic", ("ANTHROPIC_API_KEY",), "anthropic"),
    LocalProviderSpec("openai", "OpenAI", ("OPENAI_API_KEY",), "openai"),
    LocalProviderSpec("gemini", "Google Gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "gemini"),
    LocalProviderSpec("openrouter", "OpenRouter", ("OPENROUTER_API_KEY",), "openrouter"),
    LocalProviderSpec("deepseek", "DeepSeek", ("DEEPSEEK_API_KEY",), "deepseek"),
    LocalProviderSpec("groq", "Groq", ("GROQ_API_KEY",), "groq"),
    LocalProviderSpec("xai", "xAI", ("XAI_API_KEY",), "xai"),
    LocalProviderSpec("mistral", "Mistral", ("MISTRAL_API_KEY",), "mistral"),
    LocalProviderSpec("together_ai", "Together AI", ("TOGETHERAI_API_KEY",), "together_ai"),
    LocalProviderSpec("fireworks_ai", "Fireworks AI", ("FIREWORKS_AI_API_KEY",), "fireworks_ai"),
    LocalProviderSpec("perplexity", "Perplexity", ("PERPLEXITYAI_API_KEY",), "perplexity"),
)


def is_local_mode_enabled(environ: Mapping[str, str] | None = None) -> bool:
    env: Final = environ if environ is not None else os.environ
    return env.get(LOCAL_MODE_ENV_VAR, "").strip().lower() in ("1", "true", "yes")


def is_loopback_host(host: str) -> bool:
    normalized: Final = host.strip().lower().strip("[]")
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def validate_local_host(host: str, master_key: str | None) -> None:
    if is_loopback_host(host):
        return
    if master_key and master_key.strip():
        return
    raise LocalModeError(
        f"Refusing to bind `litellm --local` to non-loopback host '{host}' without LITELLM_MASTER_KEY. "
        "Keep the default 127.0.0.1 for local use, or set LITELLM_MASTER_KEY before exposing the proxy on the network."
    )


def _first_present_env_var(spec: LocalProviderSpec, env: Mapping[str, str]) -> str | None:
    for env_var in spec.env_vars:
        value = env.get(env_var)
        if value is not None and value.strip():
            return env_var
    return None


def discover_env_providers(environ: Mapping[str, str] | None = None) -> tuple[DiscoveredProvider, ...]:
    env: Final = environ if environ is not None else os.environ
    return tuple(
        DiscoveredProvider(spec=spec, env_var=env_var)
        for spec in LOCAL_PROVIDERS
        if (env_var := _first_present_env_var(spec, env)) is not None
    )


def discover_ollama_models(
    api_base: str | None = None,
    *,
    timeout_s: float = 0.5,
) -> tuple[str, ...]:
    from litellm.llms.custom_httpx.http_handler import get_ssl_configuration

    base: Final = (api_base or os.environ.get("OLLAMA_API_BASE") or DEFAULT_OLLAMA_API_BASE).rstrip("/")
    tags_url: Final = f"{base}/api/tags"
    parsed_host: Final = urlparse(base).hostname or ""
    trust_env: Final = not is_loopback_host(parsed_host)
    try:
        with httpx.Client(timeout=timeout_s, verify=get_ssl_configuration(), trust_env=trust_env) as client:
            response: Final = client.get(tags_url)
            response.raise_for_status()
            raw_bytes: Final[bytes] = response.content
    except (httpx.HTTPError, OSError):
        return ()

    try:
        payload: Final = _OLLAMA_TAGS_ADAPTER.validate_json(raw_bytes)
    except (json.JSONDecodeError, ValidationError, UnicodeDecodeError):
        return ()

    names: Final = frozenset(entry.name.strip() for entry in payload.models if entry.name.strip())
    return tuple(sorted(names))


def discover_local_providers(
    environ: Mapping[str, str] | None = None,
    *,
    ollama_api_base: str | None = None,
    ollama_timeout_s: float = 0.5,
) -> LocalDiscoveryResult:
    env: Final = environ if environ is not None else os.environ
    resolved_ollama_base: Final = (ollama_api_base or env.get("OLLAMA_API_BASE") or DEFAULT_OLLAMA_API_BASE).rstrip("/")
    providers: Final = discover_env_providers(env)
    ollama_models: Final = discover_ollama_models(resolved_ollama_base, timeout_s=ollama_timeout_s)
    return LocalDiscoveryResult(
        providers=providers,
        ollama_models=ollama_models,
        ollama_api_base=resolved_ollama_base,
    )


def _is_served_by_discovery(model: str, discovery: LocalDiscoveryResult) -> bool:
    return model in (f"ollama/{name}" for name in discovery.ollama_models) or any(
        model.startswith(f"{item.spec.wildcard_prefix}/") for item in discovery.providers
    )


def build_local_config(
    discovery: LocalDiscoveryResult,
    *,
    cli_model: str | None = None,
    cli_api_base: str | None = None,
) -> Mapping[str, object]:
    cli_model_entries: Final[tuple[Mapping[str, object], ...]] = (
        (
            {
                "model_name": cli_model,
                "litellm_params": {"model": cli_model, **({"api_base": cli_api_base} if cli_api_base else {})},
            },
        )
        if cli_model and not _is_served_by_discovery(cli_model, discovery)
        else ()
    )
    if discovery.is_empty and not cli_model_entries:
        supported_vars: Final = ", ".join(spec.env_vars[0] for spec in LOCAL_PROVIDERS[:6])
        raise LocalModeError(
            "No provider API keys or local Ollama models were detected for `litellm --local`. "
            f"Export at least one provider key (for example {supported_vars}) or start Ollama with a pulled model, "
            "or run `litellm --setup` to create a config file."
        )

    provider_entries: Final[tuple[Mapping[str, object], ...]] = tuple(
        {
            "model_name": f"{item.spec.wildcard_prefix}/*",
            "litellm_params": {
                "model": f"{item.spec.wildcard_prefix}/*",
                "api_key": f"os.environ/{item.env_var}",
            },
        }
        for item in discovery.providers
    )
    ollama_entries: Final[tuple[Mapping[str, object], ...]] = tuple(
        {
            "model_name": f"ollama/{ollama_model}",
            "litellm_params": {
                "model": f"ollama_chat/{ollama_model}",
                "api_base": discovery.ollama_api_base,
            },
        }
        for ollama_model in discovery.ollama_models
    )

    return {
        "model_list": [*provider_entries, *ollama_entries, *cli_model_entries],
        "litellm_settings": {
            "drop_params": True,
        },
    }


def write_ephemeral_local_config(
    discovery: LocalDiscoveryResult,
    *,
    cli_model: str | None = None,
    cli_api_base: str | None = None,
) -> Path:
    config_data: Final = build_local_config(discovery, cli_model=cli_model, cli_api_base=cli_api_base)
    serialized: Final = yaml.safe_dump(dict(config_data), sort_keys=False)

    fd, raw_path = tempfile.mkstemp(prefix="litellm-local-", suffix=".yaml")
    if hasattr(os, "fchmod"):
        os.fchmod(fd, 0o600)
    else:
        try:
            os.chmod(raw_path, 0o600)
        except OSError:
            pass
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(serialized)

    path: Final = Path(raw_path)

    def _cleanup() -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    atexit.register(_cleanup)
    return path


def generate_ephemeral_local_token() -> str:
    """Generate a FIPS-compliant unpredictable per-instance token for `litellm --local`."""
    return "".join(("sk", "-local-", ssl.RAND_bytes(24).hex()))


def local_proxy_rendezvous_path(port: int, environ: Mapping[str, str] | None = None) -> Path:
    env: Final = environ if environ is not None else os.environ
    state_dir_raw: Final = env.get(LOCAL_STATE_DIR_ENV_VAR, "").strip()
    state_dir: Final = Path(state_dir_raw) if state_dir_raw else Path.home() / ".litellm"
    return state_dir / f"local-proxy-{port}.json"


def write_local_proxy_rendezvous(
    *,
    host: str,
    port: int,
    token: str,
    environ: Mapping[str, str] | None = None,
) -> Path:
    path: Final = local_proxy_rendezvous_path(port, environ)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass

    owner_pid: Final = os.getpid()
    payload: Final = json.dumps({"pid": owner_pid, "host": host, "port": port, "token": token})
    fd, tmp_raw = tempfile.mkstemp(prefix=f".local-proxy-{port}-", suffix=".tmp", dir=str(path.parent))
    tmp_path: Final = Path(tmp_raw)
    try:
        os.chmod(tmp_raw, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    def _cleanup() -> None:
        try:
            current: Final = _RENDEZVOUS_RECORD_ADAPTER.validate_json(path.read_bytes())
        except (OSError, ValidationError, ValueError):
            return
        if current.pid == owner_pid and current.token == token:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    atexit.register(_cleanup)
    return path


def format_local_banner(
    discovery: LocalDiscoveryResult,
    *,
    host: str,
    port: int,
    api_key: str | None = None,
    cli_model: str | None = None,
) -> str:
    base_url: Final = f"http://{host}:{port}"
    cli_model_lines: Final[tuple[str, ...]] = (
        (f"  --model   : {cli_model} (serves every request)",) if cli_model else ()
    )
    provider_lines: Final[tuple[str, ...]] = (
        (
            "  Providers : "
            + ", ".join(f"{item.spec.display_name} ({item.spec.wildcard_prefix}/*)" for item in discovery.providers),
        )
        if discovery.providers
        else ()
    )
    ollama_suffix: Final = f" (+{len(discovery.ollama_models) - 5} more)" if len(discovery.ollama_models) > 5 else ""
    ollama_lines: Final[tuple[str, ...]] = (
        ("  Ollama    : " + ", ".join(f"ollama/{name}" for name in discovery.ollama_models[:5]) + ollama_suffix,)
        if discovery.ollama_models
        else ()
    )
    port_flag: Final = f" --local-port {port}" if port != 4000 else ""
    token_display: Final = api_key if api_key else "$LITELLM_MASTER_KEY"
    lines: Final[tuple[str, ...]] = (
        "",
        f"LiteLLM Local Mode listening on {base_url} (DB-free, loopback)",
        *provider_lines,
        *ollama_lines,
        *cli_model_lines,
        "",
        "Launch a coding agent with interactive model selection:",
        f"  lite claude --local{port_flag}",
        f"  lite codex --local{port_flag}",
        f"  lite opencode --local{port_flag}",
        "",
        "Or point any client directly:",
        f"  ANTHROPIC_BASE_URL={base_url} ANTHROPIC_AUTH_TOKEN={token_display}",
        f"  OPENAI_BASE_URL={base_url}/v1 OPENAI_API_KEY={token_display}",
        "",
    )
    return "\n".join(lines)


def format_local_model_not_found_hint(
    route: str,
    model_name: str,
    available_models: Sequence[str],
) -> str:
    routes_preview: Final = ", ".join(available_models[:12]) if available_models else "(none)"
    extra: Final = f" (+{len(available_models) - 12} more)" if len(available_models) > 12 else ""
    return (
        f"{route}: Model '{model_name}' is not configured on your local proxy. "
        f"Available local routes: {routes_preview}{extra}. "
        "Run `lite claude --local` / `lite codex --local` to pick any model interactively, "
        "or pass `--model <provider/model>`."
    )
