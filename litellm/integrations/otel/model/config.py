"""Typed configuration for the OpenTelemetry instrumentation."""

import os
import re
from collections.abc import Mapping
from enum import Enum
from functools import cache, lru_cache
from types import MappingProxyType
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import AliasChoices, ConfigDict, Field, TypeAdapter, ValidationError, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, NoDecode, PydanticBaseSettingsSource, SettingsConfigDict

from litellm._logging import verbose_logger
from litellm.integrations.otel.model.baggage import (
    BAGGAGE_PROMOTED_KEYS,
    DEFAULT_BAGGAGE_METADATA_KEYS,
    DEFAULT_BAGGAGE_TEAM_METADATA_KEYS,
    usable_metric_metadata_keys,
    usable_server_span_metadata_keys,
)
from litellm.integrations.otel.model.semconv import GEN_AI_LATEST_EXPERIMENTAL
from litellm.integrations.otel.model.spans import POSTGRESQL, db_system
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.utils import (
    CAPTURE_MESSAGE_CONTENT_VALUES,
    CaptureMessageContent,
    OtelSpanScope,
    captures_span_content,
)

#: Master feature-flag env var. The logger is inert until this is truthy.
OTEL_V2_ENV: Final = "LITELLM_OTEL_V2"
EMIT_BACKGROUND_SERVICE_SPANS_ENV: Final = "LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS"
DEFAULT_EMIT_BACKGROUND_SERVICE_SPANS: Final = True
ExcludedServicesScope: TypeAlias = Literal["tenant", "operator", "all"]
_BOOLEAN_SETTING: Final = TypeAdapter(bool)
_YAML_MAPPING: Final = TypeAdapter(Mapping[object, object])
_SERVER_SPAN_METADATA_KEYS_NAMES: Final = ("server_span_metadata_keys", "LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS")


def otel_v2_yaml_settings(settings: object) -> Mapping[str, object]:
    try:
        entries: Final = _YAML_MAPPING.validate_python(settings)
    except ValidationError:
        return MappingProxyType({})
    return MappingProxyType(
        {
            key: value
            for key, value in entries.items()
            if isinstance(key, str)
            and not (
                key == "excluded_services_scope" and (value is None or (isinstance(value, str) and not value.strip()))
            )
        }
    )


def parse_background_service_spans_setting(value: object) -> bool | None:
    try:
        return _BOOLEAN_SETTING.validate_python(value)
    except ValidationError:
        return None


def background_service_spans_from_yaml(settings: object) -> bool | None:
    otel_settings: Final = otel_v2_yaml_settings(settings)
    return parse_background_service_spans_setting(
        otel_settings.get("emit_background_service_spans", otel_settings.get(EMIT_BACKGROUND_SERVICE_SPANS_ENV))
    )


def provider_model_as_request_model_from_yaml(settings: object) -> bool | None:
    otel_settings: Final = otel_v2_yaml_settings(settings)
    return parse_background_service_spans_setting(
        otel_settings.get(
            "provider_model_as_request_model", otel_settings.get("LITELLM_OTEL_PROVIDER_MODEL_AS_REQUEST_MODEL")
        )
    )


def server_span_metadata_keys_from_yaml(settings: object) -> tuple[str, ...] | None:
    """The YAML ``server_span_metadata_keys``, or ``None`` when the YAML does not set it."""
    otel_settings: Final = otel_v2_yaml_settings(settings)
    listed: Final = next((name for name in _SERVER_SPAN_METADATA_KEYS_NAMES if name in otel_settings), None)
    return None if listed is None else usable_server_span_metadata_keys(otel_settings[listed])


class ExporterOwner(str, Enum):
    """The preset that contributed an exporter. Values match the callback names
    in ``presets.PRESET_BY_CALLBACK`` so per-request dynamic-credential routing
    can match an exporter's owner against the credential source's callback name.
    A ``str`` enum so the value compares equal to the bare callback-name string."""

    # Arize AX (the hosted platform) and Arize Phoenix (the open-source / Phoenix
    # Cloud tracer) are distinct backends with separate config and auth, so they
    # are separate owners. The member value stays the public callback name.
    ARIZE_AX = "arize"
    ARIZE_PHOENIX = "arize_phoenix"
    LANGFUSE_OTEL = "langfuse_otel"
    WEAVE_OTEL = "weave_otel"
    LEVO = "levo"
    AGENTOPS = "agentops"
    NEWRELIC = "newrelic"
    SIGNOZ = "signoz"
    WILDEDGE = "wildedge"
    MIXPANEL = "mixpanel"


class _OTelV2Flag(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    enabled: bool = Field(default=False, validation_alias=AliasChoices(OTEL_V2_ENV))


@lru_cache(maxsize=1)
def is_otel_v2_enabled() -> bool:
    # Resolved once at startup and cached: constructing the pydantic-settings
    # model re-scans the environment and cost ~28us, which on the proxy hot path
    # (auth, logging-callback setup) compounded into a measurable throughput
    # regression. Tests that toggle the env must call ``is_otel_v2_enabled.cache_clear()``.
    return _OTelV2Flag().enabled


def ignores_context_propagation() -> bool:
    """Whether OTel V2 is on and ``OTEL_IGNORE_CONTEXT_PROPAGATION`` is ``true``, so each request starts a new trace
    whatever trace context its caller sends."""
    return is_otel_v2_enabled() and (os.getenv("OTEL_IGNORE_CONTEXT_PROPAGATION") or "").strip().lower() == "true"


#: The ``tracestate`` member a proxy ignoring context propagation sends upstream beside its own ``traceparent``: the
#: trace id of the caller it did not continue, so a call an agent or tool makes back to the proxy keeps that
#: caller's LiteLLM trace id and spend-log session.
CALLER_TRACE_STATE_KEY: Final = "litellm-caller"
_CALLER_TRACE_ID: Final = re.compile(r"(?!0{32})[0-9a-f]{32}")


def caller_trace_id_in_tracestate(tracestate: str) -> str | None:
    """The caller trace id ``CALLER_TRACE_STATE_KEY`` carries in a ``tracestate`` header value, if it holds one."""
    for member in tracestate.split(","):
        key, _, value = member.strip().partition("=")
        if key == CALLER_TRACE_STATE_KEY:
            return value if _CALLER_TRACE_ID.fullmatch(value) else None
    return None


class ExporterSpec(LiteLLMBaseModel):
    """One span-export destination.

    The shared ``TracerProvider`` attaches one ``SpanProcessor`` per spec, so
    listing several specs sends every span to all of them at once (e.g. Arize +
    Phoenix + your own Honeycomb).
    """

    model_config = ConfigDict(extra="forbid")

    kind: str = Field(
        default="console",
        description="console | in_memory | otlp_http | http/json | otlp_grpc | <factory kind>",
    )
    endpoint: str | None = None
    traces_endpoint: str | None = Field(
        default=None,
        description=(
            "Complete OTLP/HTTP trace URL, used verbatim. Set this when the "
            "collector serves traces on a path other than ``/v1/traces``; "
            "``endpoint`` is a base URL the signal path is appended to."
        ),
    )
    logs_endpoint: str | None = None
    headers: str | None = None
    owner: ExporterOwner | None = Field(
        default=None,
        description=(
            "The preset that contributed this exporter. Per-request dynamic OTLP "
            "credentials are applied only to the exporter whose owner matches the "
            "credential source, so one tenant's vendor key never lands on a "
            "different backend's exporter."
        ),
    )
    resource_attributes: Mapping[str, str] = Field(
        default_factory=dict,
        description="Resource attributes only this exporter's copy of a span carries, under the provider's resource.",
    )
    options: dict[str, str] | None = Field(
        default=None,
        description=(
            "Factory-specific configuration for a custom exporter ``kind`` "
            "registered via ``providers.register_exporter_factory`` (e.g. an "
            "API key a lazy-auth exporter fetches a token with). Ignored by the "
            "built-in console/in_memory/otlp exporters."
        ),
    )
    use_simple_processor: bool | None = Field(
        default=None,
        description=(
            "Force SimpleSpanProcessor regardless of exporter kind. Default: "
            "auto (Simple for console/in_memory, Batch otherwise)."
        ),
    )
    requires_headers: bool = Field(
        default=False,
        description=(
            "Skip this exporter when no headers are resolved. For destinations "
            "that reject unauthenticated exports (e.g. New Relic), a spec kept "
            "only as the per-request credential-stamping target would otherwise "
            "export keyless traffic and produce a 4xx for every span batch."
        ),
    )


def is_unconfigured_placeholder(spec: ExporterSpec) -> bool:
    """Whether ``spec`` is the one ``_normalize`` folds in when nothing was configured.

    No field set is what says the operator asked for nothing: an exporter they did
    configure survives, even ``OTEL_EXPORTER=console`` whose value matches the default,
    and so does the gated spec ``credential_gated_exporters`` appends, which would
    otherwise eat itself when one preset layers onto another.
    """
    return not spec.model_fields_set


class _EnvWithoutBareExcludedServices(PydanticBaseSettingsSource):
    def __init__(self, settings_cls: type[BaseSettings], env_settings: PydanticBaseSettingsSource) -> None:
        super().__init__(settings_cls)
        self._env_settings: Final = env_settings

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[object, str, bool]:
        return self._env_settings.get_field_value(field, field_name)

    def __call__(self) -> dict[str, object]:
        settings: Final = self._env_settings()
        return {key: settings[key] for key in settings if key not in ("excluded_services", "excluded_services_scope")}


class OpenTelemetryV2Config(BaseSettings):
    model_config = SettingsConfigDict(populate_by_name=True, extra="ignore")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            _EnvWithoutBareExcludedServices(settings_cls, env_settings),
            dotenv_settings,
            file_secret_settings,
        )

    # ----- single-destination shorthand, read from standard OTEL_* envs ----- #
    exporter: str = Field(
        default="console",
        validation_alias=AliasChoices("OTEL_EXPORTER", "OTEL_EXPORTER_OTLP_PROTOCOL"),
        description=(
            "Exporter kind for the single-destination shorthand. The model "
            "validator folds this (with ``endpoint`` / ``headers``) into a "
            "one-entry ``exporters`` list when ``exporters`` is empty; set "
            "``exporters`` directly for multiple destinations."
        ),
    )
    endpoint: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OTEL_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT"),
    )
    traces_endpoint: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OTEL_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"),
        description=(
            "Complete OTLP/HTTP trace URL for the single-destination shorthand, "
            "used verbatim instead of ``endpoint`` + ``/v1/traces``."
        ),
    )
    logs_endpoint: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OTEL_LOGS_ENDPOINT", "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT"),
    )
    headers: str | None = Field(
        default=None,
        validation_alias=AliasChoices("OTEL_HEADERS", "OTEL_EXPORTER_OTLP_HEADERS"),
    )
    service_name: str = Field(default="litellm", validation_alias=AliasChoices("OTEL_SERVICE_NAME"))
    deployment_environment: str | None = Field(default=None, validation_alias=AliasChoices("OTEL_ENVIRONMENT_NAME"))

    enable_metrics: bool = Field(
        default=False,
        validation_alias=AliasChoices("LITELLM_OTEL_INTEGRATION_ENABLE_METRICS"),
    )
    enable_events: bool = Field(
        default=False,
        validation_alias=AliasChoices("LITELLM_OTEL_INTEGRATION_ENABLE_EVENTS"),
    )
    capture_message_content: str = Field(
        default=CaptureMessageContent.NO_CONTENT,
        validation_alias=AliasChoices("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"),
    )
    semconv_stability_opt_in: str = Field(
        default="",
        validation_alias=AliasChoices("semconv_stability_opt_in", "OTEL_SEMCONV_STABILITY_OPT_IN"),
        description=(
            "Comma-separated semantic-convention opt-ins. ``gen_ai_latest_experimental`` writes "
            "``gen_ai.input.messages`` and ``gen_ai.output.messages`` in the GenAI parts shape."
        ),
    )
    legacy_compat: bool = Field(default=True, validation_alias=AliasChoices("LITELLM_OTEL_LEGACY_COMPAT"))
    emit_background_service_spans: bool = Field(
        default=DEFAULT_EMIT_BACKGROUND_SERVICE_SPANS,
        validation_alias=AliasChoices("emit_background_service_spans", EMIT_BACKGROUND_SERVICE_SPANS_ENV),
        description=(
            "Export service spans that start their own trace, such as background jobs and post-response cache writes"
        ),
    )
    provider_model_as_request_model: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "provider_model_as_request_model", "LITELLM_OTEL_PROVIDER_MODEL_AS_REQUEST_MODEL"
        ),
        description=(
            "Set ``gen_ai.request.model`` on LLM call spans to the model sent to the provider, without the "
            "provider prefix, and add the model group as ``litellm.model_group``"
        ),
    )
    langfuse_span_scope: OtelSpanScope = Field(
        default="full",
        validation_alias=AliasChoices("langfuse_span_scope", "LITELLM_OTEL_LANGFUSE_SPAN_SCOPE"),
        description=(
            "``llm_only`` keeps just the model-call spans on the operator's own Langfuse "
            "exporter (the spec whose owner is ``langfuse_otel``). Other exporters and "
            "key/team destinations are not affected. Destinations default to "
            "``langfuse_destination_span_scope`` instead."
        ),
    )
    excluded_services: Annotated[frozenset[str], NoDecode] = Field(
        default_factory=frozenset,
        validation_alias=AliasChoices("LITELLM_OTEL_EXCLUDED_SERVICES"),
        description=(
            "Datastore services whose spans are withheld from OTel destinations selected "
            "by ``excluded_services_scope``. Accepted "
            "values are the datastore ``ServiceTypes`` names (``redis``, ``postgres``, "
            "``batch_write_to_db``, ``redis_*``) or their ``db.system.name`` spellings "
            "(``redis``, ``postgresql``); stored normalized to ``db.system.name`` values. "
            "Configure via the ``LITELLM_OTEL_EXCLUDED_SERVICES`` env var (comma-separated) "
            "or ``callback_settings.otel.excluded_services`` in config.yaml (a YAML list)."
        ),
    )

    excluded_services_scope: ExcludedServicesScope = Field(
        default="tenant",
        validation_alias="LITELLM_OTEL_EXCLUDED_SERVICES_SCOPE",
        description="Apply the global datastore exclusion list to tenant destinations, operator exporters, or both.",
    )

    # ----- explicit multi-destination / vocabulary configuration ------------ #

    exporters: list[ExporterSpec] = Field(
        default_factory=list,
        description=(
            "One destination per spec. The shared TracerProvider attaches a "
            "SpanProcessor per entry. When empty, the model validator folds "
            "the ``exporter`` / ``endpoint`` / ``headers`` shorthand into a "
            "single spec so there is always at least one destination."
        ),
    )

    mapper_names: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["genai"],
        description=(
            "Ordered attribute vocabularies to emit. ``genai`` is the "
            "canonical OTel GenAI vocabulary and is always placed first. "
            "Vendor names: ``openinference`` (Arize + Phoenix), ``langfuse``, "
            "``weave``, ``langtrace``."
        ),
    )

    resource_attributes: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Extra Resource attributes beyond ``service.name`` and "
            "``deployment.environment`` (e.g. integration-specific markers)."
        ),
    )

    baggage_promoted_keys: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(BAGGAGE_PROMOTED_KEYS),
        validation_alias=AliasChoices("baggage_promoted_keys", "LITELLM_OTEL_BAGGAGE_PROMOTED_KEYS"),
        description=(
            "Identity attribute keys written into Baggage and stamped on every "
            "child span (e.g. ``litellm.team.id``). Configure via the "
            "``LITELLM_OTEL_BAGGAGE_PROMOTED_KEYS`` env var (comma-separated) or "
            "``callback_settings.otel.baggage_promoted_keys`` in config.yaml (a "
            "YAML list)."
        ),
    )
    baggage_metadata_keys: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_BAGGAGE_METADATA_KEYS),
        validation_alias=AliasChoices("baggage_metadata_keys", "LITELLM_OTEL_BAGGAGE_METADATA_KEYS"),
        description=(
            "Metadata sub-keys promoted under the ``litellm.metadata.*`` "
            "namespace. A dotted path such as ``requester_metadata.trace_id`` "
            "reads the caller's nested ``metadata.trace_id`` and is promoted as "
            "``litellm.metadata.trace_id``; other dotted keys keep their full path. "
            "Configure via the ``LITELLM_OTEL_BAGGAGE_METADATA_KEYS`` "
            "env var (comma-separated) or "
            "``callback_settings.otel.baggage_metadata_keys`` in config.yaml."
        ),
    )
    metric_metadata_keys: Annotated[tuple[str, ...], NoDecode] = Field(
        default=(),
        validation_alias=AliasChoices("metric_metadata_keys", "LITELLM_OTEL_METRIC_METADATA_KEYS"),
        description=(
            "Keys of the caller's request metadata, written ``requester_metadata.<key>``, "
            "added to every GenAI metric datapoint as ``litellm.metadata.<key>``. Empty by "
            "default. Each distinct value starts a new time series: a worker keeps the first "
            "100 label sets that carry listed values, each counted together with the "
            "metric's other labels such as model, key and team, and records later ones "
            "without the listed keys. A value over 128 characters is dropped. Configure via the "
            "``LITELLM_OTEL_METRIC_METADATA_KEYS`` env var (comma-separated) or "
            "``callback_settings.otel.metric_metadata_keys`` in config.yaml."
        ),
    )
    server_span_metadata_keys: Annotated[tuple[str, ...], NoDecode] = Field(
        default=(),
        validation_alias=AliasChoices(*_SERVER_SPAN_METADATA_KEYS_NAMES),
        description=(
            "Keys of the request's ``spend_logs_metadata``, written ``spend_logs_metadata.<key>``, "
            "stamped as ``litellm.spend_logs_metadata.<key>`` on the server span of a request whose route runs "
            "the proxy's post-call step, such as ``/v1/chat/completions``, with each value a guardrail wrote "
            "before the response was sent. A dotted key reads a nested value, and an escaped "
            "dot (``a\\.b``) reads a key that holds the dot. Numbers and booleans are stamped as text. A request "
            "refused at auth, or one that turned logging off with ``no-log``, gets none of them. An entry in "
            "another form is logged and ignored. Empty by default. "
            "Configure via the "
            "``LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS`` env var (comma-separated) or "
            "``callback_settings.otel.server_span_metadata_keys`` in config.yaml."
        ),
    )
    baggage_team_metadata_keys: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: list(DEFAULT_BAGGAGE_TEAM_METADATA_KEYS),
        validation_alias=AliasChoices("baggage_team_metadata_keys", "LITELLM_OTEL_BAGGAGE_TEAM_METADATA_KEYS"),
        description=(
            "Sub-keys of the team's free-form metadata promoted under "
            "``litellm.team.metadata``. Empty by default so none of a team's "
            "metadata leaves the process until explicitly allowlisted. Configure "
            "via the ``LITELLM_OTEL_BAGGAGE_TEAM_METADATA_KEYS`` env var "
            "(comma-separated) or "
            "``callback_settings.otel.baggage_team_metadata_keys`` in config.yaml."
        ),
    )

    @field_validator("capture_message_content", mode="before")
    @classmethod
    def _normalize_capture_message_content(cls, value: object) -> object:
        """Fold the capture mode to its canonical lower_snake_case form.

        V1 read this env var case-insensitively, so operators set the
        UPPER_SNAKE_CASE form (e.g. ``SPAN_AND_EVENT``). The canonical values
        here are lower_snake_case; normalizing at the boundary keeps both
        spellings working and lets every downstream comparison stay exact.
        """
        return _normalized_capture_message_content(value)

    @field_validator("langfuse_span_scope", mode="before")
    @classmethod
    def _normalize_langfuse_span_scope(cls, value: object) -> object:
        return _normalized_span_scope(value)

    @field_validator(
        "baggage_promoted_keys",
        "baggage_metadata_keys",
        "baggage_team_metadata_keys",
        "mapper_names",
        mode="before",
    )
    @classmethod
    def _split_csv(cls, value: object) -> object:
        """Accept a comma-separated string for list fields.

        Env vars are strings, but these fields are lists. Pydantic-settings would
        otherwise require JSON for a list env var; splitting on commas here lets
        an operator write ``LITELLM_OTEL_BAGGAGE_PROMOTED_KEYS=litellm.team.id,litellm.api_key.hash``.
        YAML lists (from ``callback_settings.otel.*``) and real lists pass through
        unchanged.
        """
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("metric_metadata_keys", mode="before")
    @classmethod
    def _read_metric_metadata_keys(cls, value: object) -> tuple[str, ...]:
        return usable_metric_metadata_keys(value)

    @field_validator("server_span_metadata_keys", mode="before")
    @classmethod
    def _read_server_span_metadata_keys(cls, value: object) -> tuple[str, ...]:
        return usable_server_span_metadata_keys(value)

    @field_validator("excluded_services", mode="before")
    @classmethod
    def _read_excluded_services(cls, value: object) -> frozenset[str]:
        return excluded_service_names(value)

    @field_validator("excluded_services_scope", mode="before")
    @classmethod
    def _read_excluded_services_scope(cls, value: object) -> ExcludedServicesScope:
        return parse_excluded_services_scope(value)

    @model_validator(mode="after")
    def _normalize(self) -> "OpenTelemetryV2Config":
        # An endpoint with the default exporter kind implies OTLP/HTTP.
        if self.exporter == "console" and any((self.endpoint, self.traces_endpoint, self.logs_endpoint)):
            self.exporter = "otlp_http"
        # When no explicit destinations are given, fold the single-destination
        # shorthand into one spec so the provider always has a destination. A spec
        # with no fields set is how the presets tell "nothing configured" from an
        # operator who asked for the console by name.
        if not self.exporters:
            self.exporters = [
                ExporterSpec(
                    kind=self.exporter,
                    endpoint=self.endpoint,
                    traces_endpoint=self.traces_endpoint,
                    logs_endpoint=self.logs_endpoint,
                    headers=self.headers,
                )
                if not self.model_fields_set.isdisjoint(
                    ("exporter", "endpoint", "traces_endpoint", "logs_endpoint", "headers")
                )
                else ExporterSpec()
            ]
        # Ensure ``genai`` is always present and first.
        names = list(self.mapper_names)
        if "genai" in names:
            names = ["genai"] + [n for n in names if n != "genai"]
        else:
            names = ["genai"] + names
        # When enabled, also emit attribute keys under their semconv-ai /
        # Traceloop names via the ``legacy`` mapper. Append it at the tail so
        # the canonical ``genai`` keys win on any conflict.
        if self.legacy_compat and "legacy" not in names:
            names.append("legacy")
        self.mapper_names = names
        self.excluded_services = _normalize_excluded_services(self.excluded_services)
        return self

    @property
    def semconv_message_parts(self) -> bool:
        """Whether ``gen_ai_latest_experimental`` is among the semantic-convention opt-ins."""
        return GEN_AI_LATEST_EXPERIMENTAL in {token.strip() for token in self.semconv_stability_opt_in.split(",")}

    @property
    def capture_span_content(self) -> bool:
        """Whether the global setting permits prompt/response span attributes."""
        return captures_span_content(self.capture_message_content)

    @classmethod
    def from_env(cls) -> "OpenTelemetryV2Config":
        return cls()


def _normalized_capture_message_content(value: object) -> object:
    if isinstance(value, str):
        return value.lower()
    return value


class _CaptureMessageContentSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", frozen=True)

    capture_message_content: str = Field(
        default=CaptureMessageContent.NO_CONTENT,
        validation_alias=AliasChoices("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"),
    )

    @field_validator("capture_message_content", mode="before")
    @classmethod
    def _normalize_capture_message_content(cls, value: object) -> object:
        return _normalized_capture_message_content(value)


def capture_message_content_from_env() -> str:
    """The global capture mode, read without building a settings model that rereads every other env var"""
    return _CaptureMessageContentSettings().capture_message_content


def _normalized_span_scope(value: object) -> object:
    return value.strip().lower() if isinstance(value, str) else value


class _LangfuseDestinationSpanScopeSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", frozen=True)

    langfuse_destination_span_scope: OtelSpanScope = Field(
        default="full",
        validation_alias=AliasChoices("LITELLM_OTEL_LANGFUSE_DESTINATION_SPAN_SCOPE"),
    )

    @field_validator("langfuse_destination_span_scope", mode="before")
    @classmethod
    def _normalize_scope(cls, value: object) -> object:
        return _normalized_span_scope(value)


def langfuse_destination_span_scope(configured: object = None) -> OtelSpanScope:
    return _cached_langfuse_destination_span_scope(None if configured is None else str(configured))


@cache
def _cached_langfuse_destination_span_scope(configured: str | None) -> OtelSpanScope:
    try:
        return _LangfuseDestinationSpanScopeSettings.model_validate(
            {"LITELLM_OTEL_LANGFUSE_DESTINATION_SPAN_SCOPE": configured} if configured is not None else {}
        ).langfuse_destination_span_scope
    except ValidationError as error:
        verbose_logger.warning(
            "Invalid LITELLM_OTEL_LANGFUSE_DESTINATION_SPAN_SCOPE or "
            "callback_settings.otel.langfuse_destination_span_scope. "
            "Allowed values are 'full' and 'llm_only'. Falling back to 'full'. %s",
            error,
        )
        return "full"


_EXCLUDED_SERVICES_INPUT: Final[TypeAdapter[str | tuple[object, ...]]] = TypeAdapter(str | tuple[object, ...])


def excluded_db_systems_from(value: object) -> frozenset[str]:
    """Normalize a raw ``excluded_services`` value without building a settings model that rereads the env"""
    return _normalize_excluded_services(excluded_service_names(value))


def parse_excluded_services_scope(value: object) -> ExcludedServicesScope:
    normalized: Final = value.strip().lower() if isinstance(value, str) else value
    if normalized == "operator":
        return "operator"
    if normalized == "all":
        return "all"
    if normalized != "tenant":
        verbose_logger.error("Invalid excluded_services_scope %r; using tenant", value)
    return "tenant"


def invalid_excluded_service_names(value: str) -> tuple[str, ...]:
    names: Final = tuple(service.strip().lower() for service in value.split(","))
    return tuple(
        name
        for name in names
        if name != "none" and (not name or _resolved_db_system_for_excluded_service(name) is None)
    )


def parse_excluded_services(value: object) -> frozenset[str] | None:
    if not isinstance(value, str):
        return None
    if value.strip().lower() == "none":
        return frozenset()
    return excluded_db_systems_from(value)


def parse_capture_message_content(value: object) -> str | None:
    return value if isinstance(value, str) and value in CAPTURE_MESSAGE_CONTENT_VALUES else None


def excluded_service_names(value: object) -> frozenset[str]:
    """Read a YAML list or comma-separated string of service names, logging and dropping unusable input
    so a malformed value cannot stop the OTel logger from being built"""
    if value is None:
        return frozenset()
    try:
        parsed: Final = _EXCLUDED_SERVICES_INPUT.validate_python(value)
    except ValidationError:
        verbose_logger.error("excluded_services must be a list or comma-separated string; %r ignored", value)
        return frozenset()
    items: Final = tuple(parsed.split(",")) if isinstance(parsed, str) else parsed
    return frozenset(name for item in items if (name := _service_name(item)))


def _service_name(item: object) -> str:
    if not isinstance(item, str):
        verbose_logger.error("excluded_services must be a list of service names; %r ignored", item)
        return ""
    return item.strip().lower()


def _normalize_excluded_services(services: frozenset[str]) -> frozenset[str]:
    """Fold each accepted spelling to its ``db.system.name`` value.

    ``postgres`` and ``postgresql`` name the same system, as do every
    ``ServiceTypes`` member that ``db_system`` maps. Anything else means the
    operator pointed the setting at a span family it cannot cover; those names
    are logged and dropped so a typo cannot take the proxy down.
    """
    resolved: Final = frozenset(
        system for service in services if (system := _db_system_for_excluded_service(service)) is not None
    )
    return resolved


def _db_system_for_excluded_service(service: str) -> str | None:
    resolved: Final = _resolved_db_system_for_excluded_service(service)
    if resolved is None:
        verbose_logger.error(
            "excluded_services: %r is not a datastore service; ignored. Allowed: postgres, redis", service
        )
    return resolved


def _resolved_db_system_for_excluded_service(service: str) -> str | None:
    return db_system(service) if service != POSTGRESQL else POSTGRESQL
