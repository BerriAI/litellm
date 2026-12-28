"""Preset tests. Focused on the AgentOps JWT fetch, which must never block the
event loop: the preset does no network I/O, and a custom exporter mints the JWT
lazily on its first export (in the BatchSpanProcessor worker thread)."""

import json
from collections.abc import Callable, Iterator, Mapping
from typing import Final

import httpx
import pytest
import requests_mock
import respx
from opentelemetry.sdk.trace.export import SpanExportResult

import litellm
from litellm.integrations.otel.plumbing import providers
from litellm.integrations.otel.model.config import ExporterSpec, OpenTelemetryV2Config, is_otel_v2_enabled
from litellm.integrations.otel.presets import PRESET_BY_CALLBACK
from litellm.integrations.otel.presets import agentops as agentops_mod
from litellm.integrations.otel.presets.agentops import (
    _AGENTOPS_AUTH_ENDPOINT,
    _AGENTOPS_ENDPOINT,
    _AGENTOPS_EXPORTER_KIND,
    _build_agentops_exporter,
    _fetch_agentops_jwt,
    agentops_preset,
)
from litellm.litellm_core_utils.litellm_logging import _maybe_construct_otel_v2


def test_agentops_preset_does_no_network_io(monkeypatch):
    # The preset must not fetch the JWT at build time — that would block the
    # event loop during callback construction. It only describes the exporter.
    def _boom(*_a, **_k):
        raise AssertionError("agentops_preset must not fetch the JWT eagerly")

    monkeypatch.setattr(agentops_mod, "_fetch_agentops_jwt", _boom)
    monkeypatch.setenv("AGENTOPS_API_KEY", "ak-123")
    cfg = agentops_preset()
    agentops_exporters = [e for e in cfg.exporters if e.kind == _AGENTOPS_EXPORTER_KIND]
    assert len(agentops_exporters) == 1
    spec = agentops_exporters[0]
    assert spec.endpoint == _AGENTOPS_ENDPOINT
    assert spec.options == {"api_key": "ak-123"}  # carried to the lazy exporter


def test_agentops_preset_without_key_omits_options(monkeypatch):
    monkeypatch.delenv("AGENTOPS_API_KEY", raising=False)
    cfg = agentops_preset()
    spec = next(e for e in cfg.exporters if e.kind == _AGENTOPS_EXPORTER_KIND)
    assert spec.options is None


def test_agentops_exporter_factory_is_registered():
    assert _AGENTOPS_EXPORTER_KIND in providers._EXPORTER_FACTORIES


def test_dynamic_cred_presets_tag_exporter_with_matching_owner(monkeypatch):
    """Each dynamic-credential preset must tag the exporter it contributes with
    its own callback name, so per-request tenant routing
    (``TenantTracerCache``) applies that integration's credentials only to its
    own exporter and never bleeds them onto a co-configured backend.
    """
    from litellm.integrations.otel.presets import (
        DYNAMIC_HEADERS_BY_CALLBACK,
        PRESET_BY_CALLBACK,
    )

    monkeypatch.setenv("ARIZE_SPACE_ID", "S")
    monkeypatch.setenv("ARIZE_API_KEY", "K")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    monkeypatch.setenv("WANDB_API_KEY", "w")
    monkeypatch.setenv("WANDB_PROJECT_ID", "entity/project")

    from litellm.integrations.otel.model.config import ExporterOwner

    for callback_name in DYNAMIC_HEADERS_BY_CALLBACK:
        cfg = PRESET_BY_CALLBACK[callback_name]()
        owners = {e.owner for e in cfg.exporters}
        assert ExporterOwner(callback_name) in owners, (
            f"{callback_name} preset did not tag its exporter with "
            f"owner={callback_name!r}; tenant credentials would leak across "
            f"exporters. owners present: {owners}"
        )


def _agentops_exporter():
    return _build_agentops_exporter(
        ExporterSpec(
            kind=_AGENTOPS_EXPORTER_KIND,
            endpoint=_AGENTOPS_ENDPOINT,
            options={"api_key": "ak"},
        )
    )


def test_agentops_exporter_mints_the_jwt_once_on_first_export_and_sends_it_with_every_batch():
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    with respx.mock() as auth, requests_mock.Mocker() as collector:
        token_route = auth.post(_AGENTOPS_AUTH_ENDPOINT).respond(200, json={"token": "jwt-xyz"})
        agentops_route: Final = collector.post(_AGENTOPS_ENDPOINT, status_code=200)
        exporter = _agentops_exporter()
        assert token_route.call_count == 0, "building the exporter must not fetch the JWT"

        results = [exporter.export(()), exporter.export(())]

    assert results == [SpanExportResult.SUCCESS, SpanExportResult.SUCCESS]
    assert [json.loads(call.request.content) for call in token_route.calls] == [{"api_key": "ak"}]
    assert [request.headers.get("Authorization") for request in agentops_route.request_history] == [
        "Bearer jwt-xyz",
        "Bearer jwt-xyz",
    ]


def test_agentops_exporter_still_exports_without_auth_when_the_jwt_fetch_fails():
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    with respx.mock() as auth, requests_mock.Mocker() as collector:
        auth.post(_AGENTOPS_AUTH_ENDPOINT).mock(side_effect=httpx.ConnectError("auth down"))
        collector.post(_AGENTOPS_ENDPOINT, status_code=200)

        result = _agentops_exporter().export(())

    assert result is SpanExportResult.SUCCESS
    assert [request.headers.get("Authorization") for request in collector.request_history] == [None]


def test_fetch_jwt_uses_owned_client_not_shared_pool(monkeypatch):
    """The fetch owns a short-lived client and closes it, rather than closing
    the process-wide cached ``get_httpx_client`` pool shared by other callers."""
    closed = {"n": 0}

    class _FakeResponse:
        status_code = 200

        def json(self):
            return {"token": "jwt-123"}

    class _FakeClient:
        def __init__(self, *_a, **_k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            closed["n"] += 1

        def post(self, *_a, **_k):
            return _FakeResponse()

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    assert not hasattr(agentops_mod, "get_httpx_client")

    result = _fetch_agentops_jwt("api-key")
    assert result == {"token": "jwt-123"}
    assert closed["n"] == 1  # the owned client was closed


def test_agentops_endpoint_points_at_live_host():
    # Regression: the OTLP endpoint must be the resolvable AgentOps host. The
    # deprecated otlp.agentops.cloud domain no longer resolves (NXDOMAIN), so
    # spans silently failed to export with a NameResolutionError. Pin the host
    # so a typo or stale domain can never ship again.
    assert _AGENTOPS_ENDPOINT == "https://otlp.agentops.ai/v1/traces"
    assert "agentops.cloud" not in _AGENTOPS_ENDPOINT


def test_newrelic_preset_reads_env_license_key(monkeypatch):
    monkeypatch.setenv("NEW_RELIC_LICENSE_KEY", "env-license-key")
    from litellm.integrations.otel.model.config import ExporterOwner
    from litellm.integrations.otel.presets.newrelic import newrelic_preset

    cfg = newrelic_preset()
    spec = next(e for e in cfg.exporters if e.owner == ExporterOwner.NEWRELIC)
    assert spec.kind == "otlp_http"
    assert spec.endpoint == "https://otlp.nr-data.net"
    assert spec.headers == "api-key=env-license-key"
    assert spec.requires_headers is True
    assert "genai" in cfg.mapper_names


def test_newrelic_preset_without_key_still_contributes_owned_spec(monkeypatch):
    # The owned spec is the stamping target for per-team credentials, so it must
    # exist even with no operator env key; requires_headers keeps the keyless
    # copy from ever exporting.
    monkeypatch.delenv("NEW_RELIC_LICENSE_KEY", raising=False)
    from litellm.integrations.otel.model.config import ExporterOwner
    from litellm.integrations.otel.presets.newrelic import newrelic_preset

    cfg = newrelic_preset()
    spec = next(e for e in cfg.exporters if e.owner == ExporterOwner.NEWRELIC)
    assert spec.headers is None
    assert spec.requires_headers is True


def test_newrelic_preset_operator_region_and_content_knob(monkeypatch):
    monkeypatch.setenv("NEW_RELIC_LICENSE_KEY", "env-license-key")
    monkeypatch.setenv("NEW_RELIC_REGION", "EU")
    monkeypatch.setenv("NEW_RELIC_AI_MONITORING_RECORD_CONTENT_ENABLED", "true")
    from litellm.integrations.otel.model.config import ExporterOwner
    from litellm.integrations.otel.presets.newrelic import newrelic_preset

    cfg = newrelic_preset()
    spec = next(e for e in cfg.exporters if e.owner == ExporterOwner.NEWRELIC)
    assert spec.endpoint == "https://otlp.eu01.nr-data.net"
    assert cfg.capture_span_content is True

    monkeypatch.setenv("NEW_RELIC_AI_MONITORING_RECORD_CONTENT_ENABLED", "false")
    assert newrelic_preset().capture_span_content is False


def test_newrelic_preset_unset_content_knob_keeps_default(monkeypatch):
    monkeypatch.delenv("NEW_RELIC_AI_MONITORING_RECORD_CONTENT_ENABLED", raising=False)
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    from litellm.integrations.otel.presets.newrelic import newrelic_preset

    assert newrelic_preset().capture_span_content is False


def test_signoz_preset_reads_env_endpoint_and_key(monkeypatch):
    monkeypatch.setenv("SIGNOZ_INGESTION_ENDPOINT", "https://ingest.eu.signoz.cloud:443")
    monkeypatch.setenv("SIGNOZ_INGESTION_KEY", "env-ingestion-key")
    from litellm.integrations.otel.model.config import ExporterOwner
    from litellm.integrations.otel.presets.signoz import signoz_preset

    cfg = signoz_preset()
    spec = next(e for e in cfg.exporters if e.owner == ExporterOwner.SIGNOZ)
    assert spec.kind == "otlp_http"
    assert spec.endpoint == "https://ingest.eu.signoz.cloud:443"
    assert spec.headers == "signoz-ingestion-key=env-ingestion-key"
    assert spec.requires_headers is True
    assert "genai" in cfg.mapper_names


def test_signoz_preset_without_key_is_self_hosted(monkeypatch):
    # A self-hosted collector accepts unauthenticated OTLP, so requiring headers
    # would drop exports that would have succeeded.
    monkeypatch.setenv("SIGNOZ_INGESTION_ENDPOINT", "http://signoz-collector.internal:4318")
    monkeypatch.delenv("SIGNOZ_INGESTION_KEY", raising=False)
    from litellm.integrations.otel.model.config import ExporterOwner
    from litellm.integrations.otel.presets.signoz import signoz_preset

    cfg = signoz_preset()
    spec = next(e for e in cfg.exporters if e.owner == ExporterOwner.SIGNOZ)
    assert spec.endpoint == "http://signoz-collector.internal:4318"
    assert spec.headers is None
    assert spec.requires_headers is False


def test_signoz_preset_has_no_default_endpoint(monkeypatch):
    # No region table and no default host: the preset never invents a destination.
    monkeypatch.delenv("SIGNOZ_INGESTION_ENDPOINT", raising=False)
    monkeypatch.delenv("SIGNOZ_INGESTION_KEY", raising=False)
    from litellm.integrations.otel.model.config import ExporterOwner
    from litellm.integrations.otel.presets.signoz import signoz_preset

    cfg = signoz_preset()
    spec = next(e for e in cfg.exporters if e.owner == ExporterOwner.SIGNOZ)
    assert spec.endpoint is None


def test_signoz_preset_endpoint_passed_through_verbatim(monkeypatch):
    # The plumbing appends the signal path, so pre-appending would double it.
    monkeypatch.setenv("SIGNOZ_INGESTION_ENDPOINT", "https://ingest.us.signoz.cloud:443/v1/traces")
    monkeypatch.delenv("SIGNOZ_INGESTION_KEY", raising=False)
    from litellm.integrations.otel.model.config import ExporterOwner
    from litellm.integrations.otel.plumbing.providers import _otlp_traces_endpoint
    from litellm.integrations.otel.presets.signoz import signoz_preset

    cfg = signoz_preset()
    spec = next(e for e in cfg.exporters if e.owner == ExporterOwner.SIGNOZ)
    assert spec.endpoint == "https://ingest.us.signoz.cloud:443/v1/traces"
    assert _otlp_traces_endpoint(spec.endpoint) == "https://ingest.us.signoz.cloud:443/v1/traces"


def test_signoz_preset_accepts_the_factory_call_shape(monkeypatch):
    monkeypatch.setenv("SIGNOZ_INGESTION_ENDPOINT", "http://127.0.0.1:1")
    monkeypatch.delenv("SIGNOZ_INGESTION_KEY", raising=False)
    from litellm.integrations.otel.model.config import ExporterOwner
    from litellm.integrations.otel.presets import PRESET_BY_CALLBACK

    cfg = PRESET_BY_CALLBACK["signoz"](allow_missing_credentials=True)
    assert any(e.owner == ExporterOwner.SIGNOZ for e in cfg.exporters)


def test_mixpanel_preset_reads_token_and_defaults_to_us(monkeypatch: pytest.MonkeyPatch) -> None:
    import base64

    monkeypatch.setenv("MIXPANEL_PROJECT_TOKEN", "mp-token-123")
    monkeypatch.delenv("MIXPANEL_REGION", raising=False)
    monkeypatch.delenv("MIXPANEL_ENDPOINT", raising=False)
    from litellm.integrations.otel.model.config import ExporterOwner
    from litellm.integrations.otel.plumbing.providers import _otlp_traces_endpoint
    from litellm.integrations.otel.presets.mixpanel import mixpanel_preset

    cfg: Final = mixpanel_preset()
    spec: Final = next(e for e in cfg.exporters if e.owner == ExporterOwner.MIXPANEL)
    expected_basic: Final = base64.b64encode(b"mp-token-123:").decode()
    assert spec.kind == "otlp_http"
    assert spec.endpoint == "https://ingestion-us.mixpanel.com/v1/ai/otel/traces"
    assert _otlp_traces_endpoint(spec.endpoint) == "https://ingestion-us.mixpanel.com/v1/ai/otel/traces"
    assert spec.headers == f"Authorization=Basic {expected_basic}"
    assert spec.requires_headers is True
    assert "genai" in cfg.mapper_names
    assert "mixpanel" in cfg.mapper_names
    assert "user.id" not in cfg.baggage_promoted_keys


def test_mixpanel_preset_region_and_endpoint_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MIXPANEL_PROJECT_TOKEN", "mp-token-123")
    monkeypatch.setenv("MIXPANEL_REGION", "EU")
    monkeypatch.delenv("MIXPANEL_ENDPOINT", raising=False)
    from litellm.integrations.otel.model.config import ExporterOwner
    from litellm.integrations.otel.presets.mixpanel import mixpanel_preset

    eu_cfg: Final = mixpanel_preset()
    eu_spec: Final = next(e for e in eu_cfg.exporters if e.owner == ExporterOwner.MIXPANEL)
    assert eu_spec.endpoint == "https://ingestion-eu.mixpanel.com/v1/ai/otel/traces"

    monkeypatch.setenv("MIXPANEL_REGION", "in")
    in_cfg: Final = mixpanel_preset()
    in_spec: Final = next(e for e in in_cfg.exporters if e.owner == ExporterOwner.MIXPANEL)
    assert in_spec.endpoint == "https://ingestion-in.mixpanel.com/v1/ai/otel/traces"

    monkeypatch.setenv("MIXPANEL_ENDPOINT", "http://collector.internal:4318/v1/ai/otel/traces")
    override_cfg: Final = mixpanel_preset()
    override_spec: Final = next(e for e in override_cfg.exporters if e.owner == ExporterOwner.MIXPANEL)
    assert override_spec.endpoint == "http://collector.internal:4318/v1/ai/otel/traces"


def test_mixpanel_preset_without_token_is_header_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MIXPANEL_PROJECT_TOKEN", raising=False)
    from litellm.integrations.otel.model.config import ExporterOwner
    from litellm.integrations.otel.presets.mixpanel import mixpanel_preset

    cfg: Final = mixpanel_preset()
    spec: Final = next(e for e in cfg.exporters if e.owner == ExporterOwner.MIXPANEL)
    assert spec.headers is None
    assert spec.requires_headers is True


def test_mixpanel_without_a_token_or_collector_stays_on_v2_and_exports_nowhere(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.litellm_core_utils.litellm_logging import _exports_nowhere, _maybe_construct_otel_v2

    monkeypatch.delenv("MIXPANEL_PROJECT_TOKEN", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER", raising=False)
    monkeypatch.delenv("OTEL_ENDPOINT", raising=False)
    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    is_otel_v2_enabled.cache_clear()
    try:
        logger: Final = _maybe_construct_otel_v2("mixpanel", [])
    finally:
        is_otel_v2_enabled.cache_clear()
    assert isinstance(logger, OpenTelemetryV2)
    assert logger.callback_name == "mixpanel"
    assert _exports_nowhere(logger.config)


def test_mixpanel_with_a_token_keeps_the_operators_collector_beside_its_own_exporter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.otel.model.config import ExporterOwner, ExporterSpec, OpenTelemetryV2Config
    from litellm.integrations.otel.presets.mixpanel import mixpanel_preset

    monkeypatch.setenv("MIXPANEL_PROJECT_TOKEN", "mp-token")
    collector: Final = ExporterSpec(kind="otlp_http", endpoint="http://collector.local")
    cfg: Final = mixpanel_preset(config_overrides=OpenTelemetryV2Config(exporters=[collector]))
    assert [spec.owner for spec in cfg.exporters] == [None, ExporterOwner.MIXPANEL]
    assert "user.id" not in cfg.baggage_promoted_keys


_BAGGAGE_ENV_VARS: Final = (
    "LITELLM_OTEL_BAGGAGE_PROMOTED_KEYS",
    "LITELLM_OTEL_BAGGAGE_METADATA_KEYS",
    "LITELLM_OTEL_BAGGAGE_TEAM_METADATA_KEYS",
)


@pytest.fixture
def preset_config(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[[str, Mapping[str, object]], OpenTelemetryV2Config]]:
    credentials: Final = {
        "AGENTOPS_API_KEY": "k",
        "ARIZE_SPACE_ID": "s",
        "ARIZE_API_KEY": "k",
        "PHOENIX_API_KEY": "k",
        "LANGFUSE_PUBLIC_KEY": "pk",
        "LANGFUSE_SECRET_KEY": "sk",
        "LANGFUSE_HOST": "http://collector.local",
        "LEVOAI_API_KEY": "k",
        "LEVOAI_ORG_ID": "o",
        "LEVOAI_WORKSPACE_ID": "w",
        "LEVOAI_COLLECTOR_URL": "http://collector.local",
        "MIXPANEL_PROJECT_TOKEN": "k",
        "NEW_RELIC_LICENSE_KEY": "k",
        "SIGNOZ_INGESTION_KEY": "k",
        "WANDB_API_KEY": "k",
        "WANDB_PROJECT_ID": "entity/project",
        "OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector.local",
        "LITELLM_OTEL_V2": "true",
    }
    for name in _BAGGAGE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for name in ("service_callback", "input_callback", "_async_success_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, name, [])
    monkeypatch.setattr("litellm.proxy.proxy_server.open_telemetry_logger", None)
    is_otel_v2_enabled.cache_clear()

    def build(callback_name: str, otel_settings: Mapping[str, object]) -> OpenTelemetryV2Config:
        for name, value in credentials.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_HEADERS", raising=False)
        monkeypatch.setattr(litellm, "callback_settings", {"otel": otel_settings})
        logger: Final = _maybe_construct_otel_v2(callback_name, [])
        assert logger is not None
        return logger.config

    yield build
    is_otel_v2_enabled.cache_clear()


@pytest.mark.parametrize("callback_name", sorted(PRESET_BY_CALLBACK))
def test_preset_reads_only_the_baggage_keys_from_yaml(
    preset_config: Callable[[str, Mapping[str, object]], OpenTelemetryV2Config], callback_name: str
) -> None:
    without_yaml: Final = preset_config(callback_name, {})
    baggage_keys: Final = {
        "baggage_promoted_keys": ["litellm.team.id"],
        "baggage_metadata_keys": ["requester_metadata.trace_marker"],
        "baggage_team_metadata_keys": ["cost_center"],
    }
    with_yaml: Final = preset_config(
        callback_name,
        {**baggage_keys, "capture_message_content": "span_only", "endpoint": "http://other.local", "service_name": "x"},
    )
    assert with_yaml.model_dump() == {**without_yaml.model_dump(), **baggage_keys}


def test_baggage_env_var_wins_over_yaml_for_a_preset(
    preset_config: Callable[[str, Mapping[str, object]], OpenTelemetryV2Config], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_OTEL_BAGGAGE_METADATA_KEYS", "user_api_key_alias")
    config: Final = preset_config(
        "arize", {"baggage_metadata_keys": ["from_yaml"], "baggage_team_metadata_keys": ["cost_center"]}
    )
    assert config.baggage_metadata_keys == ["user_api_key_alias"]
    assert config.baggage_team_metadata_keys == ["cost_center"]


@pytest.mark.parametrize("unusable", [None, 5, {"a": "b"}])
def test_unusable_yaml_baggage_keys_leave_the_preset_on_its_defaults(
    preset_config: Callable[[str, Mapping[str, object]], OpenTelemetryV2Config], unusable: object
) -> None:
    assert preset_config("arize", {"baggage_metadata_keys": unusable}) == preset_config("arize", {})


def test_a_null_yaml_baggage_key_does_not_discard_the_others(
    preset_config: Callable[[str, Mapping[str, object]], OpenTelemetryV2Config],
) -> None:
    config: Final = preset_config(
        "arize", {"baggage_metadata_keys": None, "baggage_team_metadata_keys": ["cost_center"]}
    )
    assert config.baggage_metadata_keys == preset_config("arize", {}).baggage_metadata_keys
    assert config.baggage_team_metadata_keys == ["cost_center"]
