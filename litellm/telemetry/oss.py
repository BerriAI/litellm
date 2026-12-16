import functools
import json
import os
import platform
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Final, Literal, TypeAlias

from pydantic import TypeAdapter, ValidationError

OSS_TELEMETRY_SCHEMA_VERSION: Final = 1
DEFAULT_OSS_TELEMETRY_ENDPOINT: Final = "https://events.litellm.ai/v1/events"
DEFAULT_OSS_HEARTBEAT_INTERVAL_SECONDS: Final = 86_400.0
OSS_TELEMETRY_DOCS_URL: Final = "https://docs.litellm.ai/docs/proxy/telemetry"

_TRUTHY: Final = frozenset({"1", "true", "yes", "on"})
_FALSY: Final = frozenset({"0", "false", "no", "off"})
_CI_ENV_VARS: Final = (
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "BUILDKITE",
    "CIRCLECI",
    "JENKINS_URL",
    "TF_BUILD",
)

OssEventName: TypeAlias = Literal[
    "deployment_heartbeat",
    "cli_command",
    "feature_milestone",
    "setting_toggled",
]
OssSurface: TypeAlias = Literal["gateway", "cli"]
VolumeBucket: TypeAlias = Literal["0", "1-100", "100-10k", "10k-1M", "1M+"]
JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = "JsonScalar | Sequence[JsonValue] | Mapping[str, JsonValue]"

KNOWN_GUARDRAIL_TYPES: Final = frozenset(
    {
        "aporia",
        "aim",
        "azure_content_safety",
        "bedrock",
        "crowdstrike_aidr",
        "enkryptai",
        "generic_guardrail_api",
        "guardrails_ai",
        "javelin",
        "lakera",
        "lakera_v2",
        "lasso",
        "litellm_content_filter",
        "model_armor",
        "noma",
        "openai_moderation",
        "pangea",
        "panw_prisma_airs",
        "pillar",
        "presidio",
        "prompt_injection_detection",
        "prompt_security",
        "qualifire",
        "tool_permission",
        "tool_policy",
        "unified_guardrail",
        "zscaler_ai_guard",
    }
)

KNOWN_CALLBACK_TYPES: Final = frozenset(
    {
        "arize",
        "arize_phoenix",
        "braintrust",
        "clickhouse",
        "datadog",
        "datadog_llm_observability",
        "gcs_bucket",
        "helicone",
        "langfuse",
        "langfuse_otel",
        "langsmith",
        "lens",
        "loki",
        "mlflow",
        "newrelic",
        "openmeter",
        "otel",
        "otel_v1",
        "otel_v2",
        "posthog",
        "prometheus",
        "s3",
        "s3_v2",
        "sentry",
        "signoz",
        "weave",
    }
)


def _is_truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _TRUTHY


def _is_falsy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _FALSY


def oss_telemetry_enabled(
    env: Mapping[str, str] | None = None,
    *,
    is_enterprise: bool = False,
) -> bool:
    environ: Final = os.environ if env is None else env
    if is_enterprise:
        return False
    if (environ.get("LITELLM_LICENSE") or "").strip():
        return False
    if _is_truthy(environ.get("LITELLM_AIRGAPPED")):
        return False
    if _is_truthy(environ.get("LITELLM_OFFLINE_MODE")):
        return False
    if _is_truthy(environ.get("DO_NOT_TRACK")):
        return False
    if _is_truthy(environ.get("LITELLM_TELEMETRY_DISABLED")):
        return False
    return not _is_falsy(environ.get("LITELLM_TELEMETRY"))


def oss_telemetry_endpoint(env: Mapping[str, str] | None = None) -> str:
    environ: Final = os.environ if env is None else env
    override: Final = (environ.get("LITELLM_OSS_TELEMETRY_ENDPOINT") or "").strip()
    if override.startswith(("https://", "http://")):
        return override
    return DEFAULT_OSS_TELEMETRY_ENDPOINT


def oss_heartbeat_interval_seconds(env: Mapping[str, str] | None = None) -> float:
    environ: Final = os.environ if env is None else env
    raw: Final = (environ.get("LITELLM_OSS_TELEMETRY_INTERVAL_SECONDS") or "").strip()
    if not raw:
        return DEFAULT_OSS_HEARTBEAT_INTERVAL_SECONDS
    try:
        parsed: Final = float(raw)
    except ValueError:
        return DEFAULT_OSS_HEARTBEAT_INTERVAL_SECONDS
    return parsed if parsed > 0 else DEFAULT_OSS_HEARTBEAT_INTERVAL_SECONDS


def default_config_dir(env: Mapping[str, str] | None = None) -> Path | None:
    environ: Final = os.environ if env is None else env
    xdg: Final = (environ.get("XDG_CONFIG_HOME") or "").strip()
    if xdg:
        return Path(xdg) / "litellm"
    try:
        return Path.home() / ".config" / "litellm"
    except (OSError, RuntimeError):
        return None


def load_or_create_machine_id(config_dir: Path | None = None) -> tuple[str, bool]:
    directory: Final = default_config_dir() if config_dir is None else config_dir
    candidate: Final = uuid.uuid4().hex
    if directory is None:
        return candidate, True
    id_file: Final = directory / "telemetry_id"
    try:
        existing: Final = id_file.read_text(encoding="utf-8").strip()
        if existing and len(existing) <= 64 and existing.replace("-", "").replace("_", "").isalnum():
            return existing, False
    except (OSError, UnicodeDecodeError):
        pass

    try:
        directory.mkdir(parents=True, exist_ok=True)
        id_file.write_text(candidate, encoding="utf-8")
    except OSError:
        return candidate, True
    else:
        return candidate, False


def maybe_emit_first_run_notice(
    emit: Callable[[str], None],
    *,
    config_dir: Path | None = None,
) -> bool:
    directory: Final = default_config_dir() if config_dir is None else config_dir
    if directory is None:
        return False
    marker: Final = directory / ".telemetry_notice_shown"
    try:
        if marker.exists():
            return False
        directory.mkdir(parents=True, exist_ok=True)
        marker.write_text("1", encoding="utf-8")
    except OSError:
        return False

    emit(
        f"LiteLLM collects anonymous OSS usage telemetry (no prompts, keys, tokens, or spend). "
        f"Details: {OSS_TELEMETRY_DOCS_URL}\n"
        f"Opt out anytime with DO_NOT_TRACK=1 or LITELLM_TELEMETRY=false."
    )
    return True


def volume_bucket(request_count: int) -> VolumeBucket:
    if request_count <= 0:
        return "0"
    if request_count <= 100:
        return "1-100"
    if request_count <= 10_000:
        return "100-10k"
    if request_count <= 1_000_000:
        return "10k-1M"
    return "1M+"


def canonical_guardrail_type(name: str) -> str:
    normalized: Final = name.strip().lower().replace("-", "_")
    return normalized if normalized in KNOWN_GUARDRAIL_TYPES else "custom"


def canonical_callback_type(name: str) -> str:
    normalized: Final = name.strip().lower().replace("-", "_")
    return normalized if normalized in KNOWN_CALLBACK_TYPES else "custom"


_KNOWN_MODELS_ADAPTER: Final = TypeAdapter(dict[str, dict[str, object]])
_EXTRA_KNOWN_PROVIDERS: Final = frozenset(
    {"hosted_vllm", "vllm", "sglang", "lm_studio", "ollama_chat", "openai_compatible"}
)


@functools.cache
def _load_builtin_catalog() -> Mapping[str, Mapping[str, object]]:
    try:
        raw: Final = files("litellm").joinpath("model_prices_and_context_window_backup.json").read_bytes()
        return _KNOWN_MODELS_ADAPTER.validate_json(raw)
    except (OSError, ValidationError):
        return {}


@functools.cache
def builtin_known_models() -> frozenset[str]:
    return frozenset(key for key in _load_builtin_catalog() if key != "sample_spec")


@functools.cache
def builtin_known_providers() -> frozenset[str]:
    catalog: Final = _load_builtin_catalog()
    from_field: Final = frozenset(
        provider.strip().lower()
        for key, entry in catalog.items()
        if key != "sample_spec" and isinstance(provider := entry.get("litellm_provider"), str) and provider.strip()
    )
    from_prefix: Final = frozenset(
        key.split("/", 1)[0].strip().lower() for key in catalog if key != "sample_spec" and "/" in key
    )
    return from_field | from_prefix | _EXTRA_KNOWN_PROVIDERS


def canonical_provider_name(provider: str, known_providers: frozenset[str] | None = None) -> str:
    cleaned: Final = provider.strip().lower()
    if not cleaned:
        return "custom"
    allowed: Final = builtin_known_providers() if known_providers is None else known_providers
    return cleaned if cleaned in allowed else "custom"


def canonical_model_name(
    model: str,
    known_models: Mapping[str, object] | frozenset[str],
    known_providers: frozenset[str] | None = None,
) -> str:
    cleaned: Final = model.strip()
    if not cleaned:
        return "custom"
    if cleaned in known_models:
        return cleaned
    if "/" in cleaned:
        prefix, bare = cleaned.split("/", 1)
        if canonical_provider_name(prefix, known_providers) != "custom" and bare in known_models:
            return cleaned
    return "custom"


@dataclass(frozen=True, slots=True)
class RuntimeEnvironment:
    litellm_version: str
    python_version: str
    os_name: str
    arch: str
    is_ci: bool
    is_docker: bool
    is_k8s: bool

    def to_properties(self) -> Mapping[str, JsonValue]:
        return {
            "litellm_version": self.litellm_version,
            "python_version": self.python_version,
            "os": self.os_name,
            "arch": self.arch,
            "is_ci": self.is_ci,
            "is_docker": self.is_docker,
            "is_k8s": self.is_k8s,
        }


def detect_runtime_environment(
    litellm_version: str,
    env: Mapping[str, str] | None = None,
    *,
    dockerenv_exists: Callable[[], bool] | None = None,
) -> RuntimeEnvironment:
    environ: Final = os.environ if env is None else env
    check_dockerenv: Final = (lambda: Path("/.dockerenv").exists()) if dockerenv_exists is None else dockerenv_exists
    return RuntimeEnvironment(
        litellm_version=litellm_version,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}",
        os_name=platform.system().lower(),
        arch=platform.machine().lower(),
        is_ci=any(_is_truthy(environ.get(var)) or bool(environ.get(var)) for var in _CI_ENV_VARS),
        is_docker=_is_truthy(environ.get("LITELLM_DOCKER")) or check_dockerenv(),
        is_k8s=bool(environ.get("KUBERNETES_SERVICE_HOST")),
    )


class OssActivityTracker:
    """In-memory Option B activity tracker: records only used_in_last_24h flags and a coarse volume bucket."""

    def __init__(self) -> None:
        self._request_count: int = 0
        self._endpoints: set[str] = set()  # mutable-ok: in-memory daily activity set reset on flush
        self._providers: set[str] = set()  # mutable-ok: in-memory daily activity set reset on flush
        self._guardrails: set[str] = set()  # mutable-ok: in-memory daily activity set reset on flush
        self._callbacks: set[str] = set()  # mutable-ok: in-memory daily activity set reset on flush
        self._rust_used: bool = False
        self._cache_used: bool = False
        self._mcp_used: bool = False
        self._first_request_recorded: bool = False

    def record_request(self, *, endpoint: str, handled_by_rust: bool = False) -> bool:
        self._request_count += 1
        if endpoint:
            self._endpoints.add(endpoint[:64])
        if handled_by_rust:
            self._rust_used = True
        if endpoint == "/mcp":
            self._mcp_used = True
        if not self._first_request_recorded:
            self._first_request_recorded = True
            return True
        return False

    def record_provider(self, provider: str) -> None:
        cleaned: Final = provider.strip().lower()
        if cleaned:
            self._providers.add(cleaned[:64])

    def record_guardrail(self, guardrail_type: str) -> None:
        self._guardrails.add(canonical_guardrail_type(guardrail_type))

    def record_callback(self, callback_type: str) -> None:
        self._callbacks.add(canonical_callback_type(callback_type))

    def record_cache_hit(self) -> None:
        self._cache_used = True

    def snapshot_and_reset(self) -> tuple[VolumeBucket, Mapping[str, JsonValue]]:
        bucket: Final = volume_bucket(self._request_count)
        activity: Final[Mapping[str, JsonValue]] = {
            "requests": self._request_count > 0,
            "rust": self._rust_used,
            "cache": self._cache_used,
            "mcp": self._mcp_used,
            "endpoints": sorted(self._endpoints),
            "providers": sorted(self._providers),
            "guardrails": sorted(self._guardrails),
            "callbacks": sorted(self._callbacks),
        }
        self._request_count = 0
        self._endpoints.clear()
        self._providers.clear()
        self._guardrails.clear()
        self._callbacks.clear()
        self._rust_used = False
        self._cache_used = False
        self._mcp_used = False
        return bucket, activity


def build_event_payload(
    *,
    event: OssEventName,
    surface: OssSurface,
    distinct_id: str,
    properties: Mapping[str, JsonValue],
) -> Mapping[str, JsonValue]:
    return {
        "schema_version": OSS_TELEMETRY_SCHEMA_VERSION,
        "event": event,
        "surface": surface,
        "distinct_id": distinct_id,
        "properties": dict(properties),
    }


def serialize_event_payload(payload: Mapping[str, JsonValue]) -> bytes:
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")
