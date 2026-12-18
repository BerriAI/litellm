import functools
import os
import platform
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Final, TypeAlias

from pydantic import TypeAdapter, ValidationError

from litellm.telemetry.oss_schema import (
    KNOWN_CALLBACK_TYPES,
    KNOWN_GUARDRAIL_TYPES,
    OSS_TELEMETRY_SCHEMA_VERSION,
    OssEventName,
    OssSurface,
    VolumeBucket,
    validate_oss_event,
)

DEFAULT_OSS_TELEMETRY_ENDPOINT: Final = "https://telemetry.litellm.ai/v1/events"
DEFAULT_OSS_HEARTBEAT_INTERVAL_SECONDS: Final = 21_600.0
DEFAULT_OSS_WARMUP_INTERVAL_SECONDS: Final = 900.0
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

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = "JsonScalar | Sequence[JsonValue] | Mapping[str, JsonValue]"


def _is_truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _TRUTHY


def _is_falsy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _FALSY


def _is_ci_environment(env: Mapping[str, str]) -> bool:
    return any(bool((value := env.get(var) or "").strip()) and not _is_falsy(value) for var in _CI_ENV_VARS)


def oss_telemetry_hard_disabled(
    env: Mapping[str, str] | None = None,
    *,
    is_enterprise: bool = False,
) -> bool:
    environ: Final = os.environ if env is None else env
    if is_enterprise:
        return True
    if (environ.get("LITELLM_LICENSE") or "").strip():
        return True
    if _is_truthy(environ.get("LITELLM_AIRGAPPED")):
        return True
    if _is_truthy(environ.get("LITELLM_OFFLINE_MODE")):
        return True
    if _is_ci_environment(environ):
        return True
    if _is_truthy(environ.get("DO_NOT_TRACK")):
        return True
    if _is_truthy(environ.get("LITELLM_TELEMETRY_DISABLED")):
        return True
    return _is_falsy(environ.get("LITELLM_TELEMETRY"))


def oss_telemetry_env_opt_in(env: Mapping[str, str] | None = None) -> bool:
    environ: Final = os.environ if env is None else env
    return _is_truthy(environ.get("LITELLM_TELEMETRY"))


def oss_telemetry_enabled(
    env: Mapping[str, str] | None = None,
    *,
    is_enterprise: bool = False,
    db_consent: bool | None = None,
) -> bool:
    if oss_telemetry_hard_disabled(env, is_enterprise=is_enterprise):
        return False
    if oss_telemetry_env_opt_in(env):
        return True
    if db_consent is not None:
        return db_consent
    return False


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


def default_config_dir(
    env: Mapping[str, str] | None = None,
    *,
    home_dir: Callable[[], Path] | None = None,
) -> Path | None:
    environ: Final = os.environ if env is None else env
    xdg: Final = (environ.get("XDG_CONFIG_HOME") or "").strip()
    if xdg:
        return Path(xdg) / "litellm"
    resolve_home: Final = Path.home if home_dir is None else home_dir
    try:
        return resolve_home() / ".config" / "litellm"
    except (OSError, RuntimeError):
        return None


def _read_valid_machine_id(id_file: Path) -> str | None:
    try:
        existing: Final = id_file.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if existing and len(existing) <= 64 and existing.replace("-", "").replace("_", "").isalnum():
        return existing
    return None


def load_or_create_machine_id(
    config_dir: Path | None = None,
    *,
    home_dir: Callable[[], Path] | None = None,
) -> tuple[str, bool]:
    directory: Final = default_config_dir(home_dir=home_dir) if config_dir is None else config_dir
    candidate: Final = uuid.uuid4().hex
    if directory is None:
        return candidate, True
    id_file: Final = directory / "telemetry_id"
    existing: Final = _read_valid_machine_id(id_file)
    if existing is not None:
        return existing, False

    try:
        directory.mkdir(parents=True, exist_ok=True)
        try:
            with id_file.open("x", encoding="utf-8") as handle:
                handle.write(candidate)
        except FileExistsError:
            winner: Final = _read_valid_machine_id(id_file)
            if winner is not None:
                return winner, False
            tmp_file: Final = directory / f".telemetry_id.{uuid.uuid4().hex}.tmp"
            tmp_file.write_text(candidate, encoding="utf-8")
            tmp_file.replace(id_file)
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


_INTERNAL_CALLBACK_NAMES: Final = frozenset(
    {
        "ossusagecallback",
        "telemetryattemptlogger",
    }
)

_CALLBACK_CLASS_ALIASES: Final[Mapping[str, str]] = {
    "opentelemetry": "otel",
    "opentelemetryv2": "otel_v2",
    "prometheuslogger": "prometheus",
    "langfuselogger": "langfuse",
    "langfusepromptmanagement": "langfuse",
    "langfuse_otel": "langfuse_otel",
    "langsmithlogger": "langsmith",
    "datadoglogger": "datadog",
    "datadogllmobslogger": "datadog_llm_observability",
    "s3logger": "s3",
    "s3v2logger": "s3_v2",
    "gcsbucketlogger": "gcs_bucket",
    "arizelogger": "arize",
    "arizephoenixlogger": "arize_phoenix",
    "braintrustlogger": "braintrust",
    "heliconelogger": "helicone",
    "posthoglogger": "posthog",
    "sentrylogger": "sentry",
    "slackalerting": "slack",
    "webhooklogger": "webhook",
    "logfirelogger": "logfire",
    "mlflowlogger": "mlflow",
    "opiklogger": "opik",
    "weavelogger": "weave",
    "galileologger": "galileo",
    "lunarylogger": "lunary",
    "weightsandbiaseslogger": "wandb",
    "tracelooplogger": "traceloop",
    "laminarlogger": "laminar",
    "argillalogger": "argilla",
    "deepevallogger": "deepeval",
    "promptlayerlogger": "promptlayer",
    "athinalogger": "athina",
    "patronuslogger": "patronus",
    "greenshootlogger": "greenshoot",
    "dynatracelogger": "dynatrace",
    "newreliclogger": "new_relic",
    "splunklogger": "splunk",
    "elasticlogger": "elasticsearch",
    "clickhouselogger": "clickhouse",
    "bigquerylogger": "bigquery",
    "snowflakelogger": "snowflake",
}


def is_internal_callback_name(name: str) -> bool:
    return name.strip().lower().replace("_", "").replace("-", "") in _INTERNAL_CALLBACK_NAMES


def canonical_guardrail_type(name: str) -> str:
    normalized: Final = name.strip().lower().replace("-", "_")
    return normalized if normalized in KNOWN_GUARDRAIL_TYPES else "custom"


def canonical_callback_type(name: str) -> str:
    normalized: Final = name.strip().lower().replace("-", "_")
    if normalized in KNOWN_CALLBACK_TYPES:
        return normalized
    compact: Final = normalized.replace("_", "")
    aliased: Final = _CALLBACK_CLASS_ALIASES.get(compact)
    if aliased is not None and aliased in KNOWN_CALLBACK_TYPES:
        return aliased
    return "custom"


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


def canonical_provider_for_model(model: str, known_providers: frozenset[str] | None = None) -> str:
    cleaned: Final = model.strip()
    if not cleaned:
        return "custom"
    if "/" in cleaned:
        return canonical_provider_name(cleaned.split("/", 1)[0], known_providers)
    entry: Final = _load_builtin_catalog().get(cleaned)
    if entry is not None:
        raw_provider: Final = entry.get("litellm_provider")
        if isinstance(raw_provider, str) and raw_provider.strip():
            return canonical_provider_name(raw_provider, known_providers)
    return "custom"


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
        is_ci=_is_ci_environment(environ),
        is_docker=_is_truthy(environ.get("LITELLM_DOCKER")) or check_dockerenv(),
        is_k8s=bool(environ.get("KUBERNETES_SERVICE_HOST")),
    )


@dataclass(frozen=True, slots=True)
class ActivityWindowSnapshot:
    volume_bucket: VolumeBucket
    endpoint_volume_buckets: Mapping[str, VolumeBucket]
    window_seconds: int
    used_in_last_24h: Mapping[str, JsonValue]


class OssActivityTracker:
    """In-memory Option B activity tracker: records window activity flags and coarse volume buckets."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock: Final = clock
        self._window_started_at: float = clock()
        self._request_count: int = 0
        self._endpoint_counts: dict[str, int] = {}  # mutable-ok: in-memory window activity counts reset on flush
        self._providers: set[str] = set()  # mutable-ok: in-memory window activity set reset on flush
        self._models: set[str] = set()  # mutable-ok: in-memory window activity set reset on flush
        self._guardrails: set[str] = set()  # mutable-ok: in-memory window activity set reset on flush
        self._callbacks: set[str] = set()  # mutable-ok: in-memory window activity set reset on flush
        self._rust_used: bool = False
        self._cache_used: bool = False
        self._mcp_used: bool = False
        self._first_request_recorded: bool = False

    @property
    def has_activity(self) -> bool:
        return self._request_count > 0

    def record_request(self, *, endpoint: str, handled_by_rust: bool = False) -> bool:
        self._request_count += 1
        if endpoint:
            key: Final = endpoint[:64]
            self._endpoint_counts[key] = self._endpoint_counts.get(key, 0) + 1
        if handled_by_rust:
            self._rust_used = True
        if endpoint == "/mcp":
            self._mcp_used = True
        if not self._first_request_recorded:
            self._first_request_recorded = True
            return True
        return False

    def record_provider(self, provider: str) -> None:
        if provider.strip():
            self._providers.add(canonical_provider_name(provider))

    def record_model_usage(
        self,
        *,
        provider: str | None,
        model: str | None,
        known_models: Mapping[str, object] | frozenset[str] | None = None,
    ) -> None:
        cleaned_provider: Final = (provider or "").strip().lower()
        if cleaned_provider:
            self._providers.add(canonical_provider_name(cleaned_provider))
        cleaned_model: Final = (model or "").strip()
        if not cleaned_model:
            return
        allowed_models: Final = builtin_known_models() if known_models is None else known_models
        candidate: Final = (
            f"{cleaned_provider}/{cleaned_model}" if cleaned_provider and "/" not in cleaned_model else cleaned_model
        )
        self._models.add(canonical_model_name(candidate, allowed_models))

    def record_guardrail(self, guardrail_type: str) -> None:
        self._guardrails.add(canonical_guardrail_type(guardrail_type))

    def record_callback(self, callback_type: str) -> None:
        self._callbacks.add(canonical_callback_type(callback_type))

    def record_cache_hit(self) -> None:
        self._cache_used = True

    def snapshot_and_reset(self) -> ActivityWindowSnapshot:
        now: Final = self._clock()
        elapsed_seconds: Final = max(0, round(now - self._window_started_at))
        self._window_started_at = now
        bucket: Final = volume_bucket(self._request_count)
        endpoint_buckets: Final[Mapping[str, VolumeBucket]] = {
            ep: volume_bucket(count) for ep, count in sorted(self._endpoint_counts.items())[:64]
        }
        activity: Final[Mapping[str, JsonValue]] = {
            "requests": self._request_count > 0,
            "rust": self._rust_used,
            "cache": self._cache_used,
            "mcp": self._mcp_used,
            "endpoints": sorted(self._endpoint_counts),
            "providers": sorted(self._providers),
            "models": sorted(self._models),
            "guardrails": sorted(self._guardrails),
            "callbacks": sorted(self._callbacks),
        }
        self._request_count = 0
        self._endpoint_counts.clear()
        self._providers.clear()
        self._models.clear()
        self._guardrails.clear()
        self._callbacks.clear()
        self._rust_used = False
        self._cache_used = False
        self._mcp_used = False
        return ActivityWindowSnapshot(
            volume_bucket=bucket,
            endpoint_volume_buckets=endpoint_buckets,
            window_seconds=elapsed_seconds,
            used_in_last_24h=activity,
        )


def build_event_payload(
    *,
    event: OssEventName,
    surface: OssSurface,
    distinct_id: str,
    properties: Mapping[str, JsonValue],
) -> Mapping[str, JsonValue]:
    validated: Final = validate_oss_event(
        {
            "schema_version": OSS_TELEMETRY_SCHEMA_VERSION,
            "event": event,
            "surface": surface,
            "distinct_id": distinct_id,
            "properties": dict(properties),
        }
    )
    return validated.model_dump(mode="json", exclude_none=True)


def serialize_event_payload(payload: Mapping[str, JsonValue]) -> bytes:
    validated: Final = validate_oss_event(payload)
    return validated.model_dump_json(exclude_none=True).encode("utf-8")
