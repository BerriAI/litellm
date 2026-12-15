"""Behavior of three V2 OTel instrumentation areas:

1. Baggage allowlists are configurable via env vars and config.yaml
   (``callback_settings.otel.*``), not just hard-coded.
2. Pass-through LLM-call spans nest under the proxy server span because they are
   opened at the ``pre_call`` boundary in the request task (where the server span
   is ambient) — no span threaded through metadata.
3. Guardrail span data is built from the typed
   ``StandardLoggingGuardrailInformation`` shape (provider-agnostic), not from
   one provider's assumed field names.
"""

import asyncio
import logging
from typing import Final

import pytest

pytest.importorskip("opentelemetry")

from opentelemetry import trace  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)

from litellm.integrations.otel import LiteLLM, OpenTelemetryV2Config  # noqa: E402
from litellm.integrations.otel.logger import OpenTelemetryV2  # noqa: E402
from litellm.integrations.otel.model.baggage import (  # noqa: E402
    BAGGAGE_PROMOTED_KEYS,
    DEFAULT_BAGGAGE_METADATA_KEYS,
)
from litellm.integrations.otel.model.config import (  # noqa: E402
    excluded_db_systems_from,
)
from litellm.integrations.otel.model.payloads import GuardrailSpanData  # noqa: E402
from litellm.integrations.otel.model.spans import (  # noqa: E402
    LITELLM_PROXY_REQUEST_SPAN_NAME,
    SpanRole,
)
from litellm.integrations.otel.plumbing import providers  # noqa: E402

# --------------------------------------------------------------------------- #
#  Area 1 — baggage allowlists configurable
# --------------------------------------------------------------------------- #


def test_baggage_keys_default_when_unset():
    cfg = OpenTelemetryV2Config()
    assert cfg.baggage_promoted_keys == list(BAGGAGE_PROMOTED_KEYS)
    assert cfg.baggage_metadata_keys == list(DEFAULT_BAGGAGE_METADATA_KEYS)


def test_baggage_promoted_keys_from_env_csv(monkeypatch):
    monkeypatch.setenv(
        "LITELLM_OTEL_BAGGAGE_PROMOTED_KEYS",
        f"{LiteLLM.TEAM_ID}, {LiteLLM.KEY_HASH}",
    )
    monkeypatch.setenv(
        "LITELLM_OTEL_BAGGAGE_METADATA_KEYS",
        "user_api_key_user_id,requester_ip_address",
    )
    cfg = OpenTelemetryV2Config()
    # Whitespace around comma-separated entries is trimmed.
    assert cfg.baggage_promoted_keys == [LiteLLM.TEAM_ID, LiteLLM.KEY_HASH]
    assert cfg.baggage_metadata_keys == [
        "user_api_key_user_id",
        "requester_ip_address",
    ]


def test_baggage_keys_from_config_yaml_kwargs():
    """``callback_settings.otel.*`` reaches the config through the logger kwargs."""
    logger = OpenTelemetryV2(
        baggage_promoted_keys=[LiteLLM.TEAM_ALIAS],
        baggage_metadata_keys=["user_api_key_alias"],
    )
    assert logger.config.baggage_promoted_keys == [LiteLLM.TEAM_ALIAS]
    assert logger.config.baggage_metadata_keys == ["user_api_key_alias"]


def test_baggage_processor_allowlist_uses_config_keys():
    cfg = OpenTelemetryV2Config(exporter="in_memory", baggage_promoted_keys=[LiteLLM.TEAM_ID])
    provider, exporter = providers.in_memory_provider(cfg)
    from litellm.integrations.otel.emitter import SpanEmitter
    from litellm.integrations.otel.model.payloads import ServiceSpanData
    from litellm.integrations.otel.plumbing import context as ctx_mod

    engine = SpanEmitter(providers.get_tracer(provider, "t"), cfg)
    ctx = ctx_mod.set_request_baggage({LiteLLM.TEAM_ID: "t1", LiteLLM.TEAM_ALIAS: "ta"})
    engine.emit(SpanRole.SERVICE, ServiceSpanData("redis"), ctx)
    (span,) = exporter.get_finished_spans()
    assert span.attributes.get(LiteLLM.TEAM_ID) == "t1"
    assert LiteLLM.TEAM_ALIAS not in span.attributes  # not in this allowlist


@pytest.mark.parametrize(
    "given,expected",
    [
        (["redis"], frozenset({"redis"})),
        (["postgres"], frozenset({"postgresql"})),
        (["postgresql"], frozenset({"postgresql"})),
        (["batch_write_to_db"], frozenset({"postgresql"})),
        (["redis_spend_update_queue"], frozenset({"redis"})),
        (["redis", "postgres"], frozenset({"redis", "postgresql"})),
    ],
)
def test_excluded_services_normalize_to_db_system_names(given, expected):
    assert OpenTelemetryV2Config(excluded_services=given).excluded_services == expected


def test_excluded_services_from_env_csv(monkeypatch):
    monkeypatch.setenv("LITELLM_OTEL_EXCLUDED_SERVICES", "redis, postgres")
    assert OpenTelemetryV2Config().excluded_services == frozenset({"redis", "postgresql"})


def test_exclusion_scope_reads_only_the_namespaced_env_and_logs_invalid_values(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("LITELLM_OTEL_EXCLUDED_SERVICES", "redis")
    monkeypatch.delenv("LITELLM_OTEL_EXCLUDED_SERVICES_SCOPE", raising=False)
    monkeypatch.setenv("excluded_services_scope", "all")
    assert OpenTelemetryV2Config().excluded_services_scope == "tenant"

    monkeypatch.setenv("LITELLM_OTEL_EXCLUDED_SERVICES_SCOPE", " Operator ")
    assert OpenTelemetryV2Config().excluded_services_scope == "operator"
    monkeypatch.setenv("LITELLM_OTEL_EXCLUDED_SERVICES_SCOPE", "tenant,operator")
    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        config: Final = OpenTelemetryV2Config()
    assert config.excluded_services_scope == "tenant"
    assert "Invalid excluded_services_scope 'tenant,operator'; using tenant" in caplog.text
    assert config.excluded_services == frozenset({"redis"})


@pytest.mark.parametrize("name", ["EXCLUDED_SERVICES", "excluded_services", "Excluded_Services"])
def test_a_bare_excluded_services_env_var_is_ignored(monkeypatch, name):
    for env_name in ("LITELLM_OTEL_EXCLUDED_SERVICES", "EXCLUDED_SERVICES", "excluded_services", "Excluded_Services"):
        monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setenv(name, "redis,postgres")
    assert OpenTelemetryV2Config().excluded_services == frozenset()


@pytest.mark.parametrize(
    ("set_env_name", "env_value", "case_sensitive", "env_ignore_empty", "env_parse_none_str"),
    [
        pytest.param("otel_service_name", "lower", True, False, None, id="case-sensitive"),
        pytest.param("OTEL_SERVICE_NAME", "", False, True, None, id="ignore-empty"),
        pytest.param("OTEL_ENDPOINT", "null", False, False, "null", id="parse-none"),
        pytest.param("excluded_services", "redis", True, False, None, id="bare-exclusion"),
    ],
)
def test_env_source_preserves_runtime_options(
    monkeypatch: pytest.MonkeyPatch,
    set_env_name: str,
    env_value: str,
    case_sensitive: bool,
    env_ignore_empty: bool,
    env_parse_none_str: str | None,
) -> None:
    for env_name in (
        "OTEL_SERVICE_NAME",
        "otel_service_name",
        "OTEL_ENDPOINT",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "LITELLM_OTEL_EXCLUDED_SERVICES",
        "EXCLUDED_SERVICES",
        "excluded_services",
        "Excluded_Services",
    ):
        monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setenv(set_env_name, env_value)
    config: Final = OpenTelemetryV2Config(
        _case_sensitive=case_sensitive,
        _env_ignore_empty=env_ignore_empty,
        _env_parse_none_str=env_parse_none_str,
    )
    assert config.service_name == "litellm"
    assert config.endpoint is None
    assert config.excluded_services == frozenset()


def test_the_documented_env_var_wins_over_a_bare_excluded_services(monkeypatch):
    for env_name in ("LITELLM_OTEL_EXCLUDED_SERVICES", "EXCLUDED_SERVICES", "excluded_services", "Excluded_Services"):
        monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setenv("EXCLUDED_SERVICES", "postgres")
    monkeypatch.setenv("LITELLM_OTEL_EXCLUDED_SERVICES", "redis")
    assert OpenTelemetryV2Config().excluded_services == frozenset({"redis"})


def test_excluded_services_config_wins_over_env(monkeypatch):
    monkeypatch.setenv("LITELLM_OTEL_EXCLUDED_SERVICES", "redis")
    assert OpenTelemetryV2Config(excluded_services=["postgres"]).excluded_services == frozenset({"postgresql"})


def test_excluded_services_drops_a_non_datastore_service_and_logs(caplog):
    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        config = OpenTelemetryV2Config(excluded_services=["auth", "redis"])
    assert config.excluded_services == frozenset({"redis"})
    assert any("'auth' is not a datastore service; ignored" in record.message for record in caplog.records)


def test_excluded_services_env_drops_a_bad_value_and_logs(monkeypatch, caplog):
    monkeypatch.setenv("LITELLM_OTEL_EXCLUDED_SERVICES", "auth,postgres")
    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        config = OpenTelemetryV2Config()
    assert config.excluded_services == frozenset({"postgresql"})
    assert any("'auth' is not a datastore service; ignored" in record.message for record in caplog.records)


@pytest.mark.parametrize(
    "given,expected,logged",
    [
        (None, frozenset(), None),
        ("", frozenset(), None),
        ([], frozenset(), None),
        (["REDIS", " Postgres "], frozenset({"redis", "postgresql"}), None),
        (7, frozenset(), "excluded_services must be a list or comma-separated string; 7 ignored"),
        ({"redis": True}, frozenset(), "excluded_services must be a list or comma-separated string"),
        ([7, "redis"], frozenset({"redis"}), "excluded_services must be a list of service names; 7 ignored"),
    ],
)
def test_malformed_excluded_services_logs_and_still_builds_the_config(given, expected, logged, caplog):
    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        config = OpenTelemetryV2Config(excluded_services=given)
        resolved = excluded_db_systems_from(given)
    assert config.excluded_services == expected
    assert resolved == expected
    messages = [record.message for record in caplog.records]
    assert (logged is None and messages == []) or any(logged in message for message in messages), messages


# --------------------------------------------------------------------------- #
#  Area 2 — pass-through LLM span parents to the ambient server span
# --------------------------------------------------------------------------- #


def _logger():
    cfg = OpenTelemetryV2Config(exporter="in_memory")
    exporter = InMemorySpanExporter()
    tracer_provider = providers.build_tracer_provider(cfg, exporter=exporter)
    return OpenTelemetryV2(config=cfg, tracer_provider=tracer_provider), exporter


def _payload():
    return {
        "call_type": "pass_through_endpoint",
        "custom_llm_provider": "openai",
        "model": "gpt-4o",
        "prompt_tokens": 1,
        "completion_tokens": 1,
        "total_tokens": 2,
        "status": "success",
        "litellm_call_id": "call_pt",
        "metadata": {},
        "hidden_params": {},
    }


def test_passthrough_llm_span_parents_to_ambient_server_span():
    """Pass-through calls ``logging_obj.pre_call`` in the request task, where the
    server span is the ambient context — so the LLM-call span is opened there and
    parents to it natively, with no ``litellm_parent_otel_span`` threading. The
    later (possibly detached) success callback only closes the already-parented
    span, so it never becomes a separate root trace."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    kwargs = {
        "standard_logging_object": _payload(),
        "litellm_params": {"metadata": {}},
    }
    # pre_call runs in the request task (server span ambient); success closes it.
    with trace.use_span(server, end_on_exit=False):
        logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
    asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    server.end()

    by_name = {s.name: s for s in exporter.get_finished_spans()}
    llm_span = by_name["chat gpt-4o"]
    assert llm_span.parent is not None
    assert llm_span.parent.span_id == server.get_span_context().span_id


def test_llm_span_unaffected_by_phase_span_active_at_close():
    """The LLM-call span's parent is captured at the ``pre_call`` boundary (under
    the server span), so a phase span (e.g. ``auth``) that happens to be ambient
    when the *close* callback fires can't re-parent it. This is the structural
    successor to the old auth-failure-401 case where the LLM log nested under
    ``auth``: the span is now born after auth, parented to the request root."""
    logger, exporter = _logger()
    server = logger._emitter.start_span(SpanRole.PROXY_REQUEST, LITELLM_PROXY_REQUEST_SPAN_NAME)
    kwargs = {
        "standard_logging_object": _payload(),
        "litellm_params": {"metadata": {}},
    }
    with trace.use_span(server, end_on_exit=False):
        logger.log_pre_api_call(model="gpt-4o", messages=[], kwargs=kwargs)
    # A phase span is ambient when the close callback fires — must not re-parent.
    phase = logger._emitter.start_span(SpanRole.SERVICE, "auth /v1/chat/completions")
    with trace.use_span(phase, end_on_exit=False):
        asyncio.run(logger.async_log_success_event(kwargs, None, None, None))
    phase.end()
    server.end()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    llm_span = by_name["chat gpt-4o"]
    assert llm_span.parent.span_id == server.get_span_context().span_id


# --------------------------------------------------------------------------- #
#  Area 3 — typed, provider-agnostic guardrail span data
# --------------------------------------------------------------------------- #


def test_guardrail_mode_enum_normalized_to_value():
    from litellm.types.guardrails import GuardrailEventHooks

    d = GuardrailSpanData.from_logging_entry(
        {
            "guardrail_name": "bedrock-guardrail",
            "guardrail_mode": GuardrailEventHooks.pre_call,
            "guardrail_status": "success",
        }
    )
    # The enum *value* ("pre_call"), not "GuardrailEventHooks.pre_call".
    assert d.mode == "pre_call"


def test_guardrail_mode_list_of_enums_joined():
    from litellm.types.guardrails import GuardrailEventHooks

    d = GuardrailSpanData.from_logging_entry(
        {
            "guardrail_name": "g",
            "guardrail_mode": [
                GuardrailEventHooks.pre_call,
                GuardrailEventHooks.post_call,
            ],
            "guardrail_status": "success",
        }
    )
    assert d.mode == "pre_call,post_call"


def test_guardrail_typed_metadata_fields_mapped_to_span():
    from litellm.integrations.otel.mappers.genai import GenAIMapper

    d = GuardrailSpanData.from_logging_entry(
        {
            "guardrail_name": "eu-pii",
            "guardrail_status": "success",
            "guardrail_id": "gd-eu-pii-001",
            "policy_template": "EU AI Act Article 5",
            "detection_method": "presidio",
        }
    )
    assert d.guardrail_id == "gd-eu-pii-001"
    assert d.policy_template == "EU AI Act Article 5"
    assert d.detection_method == "presidio"
    attrs = GenAIMapper().map(d)
    assert attrs[LiteLLM.GUARDRAIL_ID] == "gd-eu-pii-001"
    assert attrs[LiteLLM.GUARDRAIL_POLICY_TEMPLATE] == "EU AI Act Article 5"
    assert attrs[LiteLLM.GUARDRAIL_DETECTION_METHOD] == "presidio"


def test_guardrail_ignores_non_canonical_provider_keys():
    """Only canonical ``StandardLoggingGuardrailInformation`` keys are read; a
    provider's ad-hoc bare ``name``/``status``/``mode`` keys are not assumed."""
    d = GuardrailSpanData.from_logging_entry(
        {"name": "bare", "status": "blocked", "mode": "pre"}  # type: ignore[typeddict-unknown-key]
    )
    assert d.guardrail_name == "guardrail"  # fell back to the default
    assert d.status is None
    assert d.mode is None


# --------------------------------------------------------------------------- #
#  Metric metadata keys
# --------------------------------------------------------------------------- #


def test_metric_metadata_keys_default_to_empty():
    assert OpenTelemetryV2Config().metric_metadata_keys == ()


def test_metric_metadata_keys_from_env_csv(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_OTEL_METRIC_METADATA_KEYS", "requester_metadata.component, requester_metadata.tier")
    assert OpenTelemetryV2Config().metric_metadata_keys == ("requester_metadata.component", "requester_metadata.tier")


def test_metric_metadata_keys_from_config_yaml_kwargs():
    logger: Final = OpenTelemetryV2(metric_metadata_keys=["requester_metadata.component"])
    assert logger.config.metric_metadata_keys == ("requester_metadata.component",)


@pytest.mark.parametrize(
    "entry,logged",
    [
        ("component", "use requester_metadata.<key>"),
        ("requester_metadata.", "use requester_metadata.<key>"),
        ("user_api_key_alias", "use requester_metadata.<key>"),
        ("requester_metadata.user_api_key_alias", "would look like a proxy identity attribute"),
        ("requester_metadata.user_api_key_custom", "would look like a proxy identity attribute"),
        ("requester_metadata.headers", "would put request headers on metrics"),
        ("requester_metadata.headers.x-forwarded-for", "would put request headers on metrics"),
        ("requester_metadata.Headers.user-agent", "would put request headers on metrics"),
    ],
)
def test_unusable_metric_metadata_key_is_dropped_and_logged(entry: str, logged: str, caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        config: Final = OpenTelemetryV2Config(metric_metadata_keys=[entry, "requester_metadata.component"])
    assert config.metric_metadata_keys == ("requester_metadata.component",)
    assert any(repr(entry) in record.message and logged in record.message for record in caplog.records), [
        record.message for record in caplog.records
    ]


def test_metric_metadata_keys_dedupe_and_cap_at_twenty(caplog: pytest.LogCaptureFixture):
    keys: Final = [f"requester_metadata.k{index}" for index in range(25)]
    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        config: Final = OpenTelemetryV2Config(metric_metadata_keys=[keys[0], *keys])
    assert config.metric_metadata_keys == tuple(keys[:20])
    assert any("at most 20" in record.message and "k20" in record.message for record in caplog.records)


@pytest.mark.parametrize(
    "value,expected,logged",
    [
        (None, (), None),
        ([123, "requester_metadata.component"], ("requester_metadata.component",), "each entry must be a string"),
        ({"requester_metadata.component": True}, (), "use a list of requester_metadata.<key> entries"),
        (123, (), "use a list of requester_metadata.<key> entries"),
    ],
)
def test_metric_metadata_keys_of_the_wrong_shape_are_dropped_and_logged(
    value: object, expected: tuple[str, ...], logged: str | None, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        config: Final = OpenTelemetryV2Config(metric_metadata_keys=value)
    assert config.metric_metadata_keys == expected
    messages: Final = [record.message for record in caplog.records if "metric_metadata_keys" in record.message]
    assert (logged is None and messages == []) or any(logged in message for message in messages), messages


def test_metric_metadata_keys_of_the_wrong_shape_keep_the_logger_running(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        logger: Final = OpenTelemetryV2(metric_metadata_keys=None)
    assert logger.config.metric_metadata_keys == ()


# --------------------------------------------------------------------------- #
#  Server span metadata keys
# --------------------------------------------------------------------------- #


def test_server_span_metadata_keys_default_to_empty():
    assert OpenTelemetryV2Config().server_span_metadata_keys == ()


def test_server_span_metadata_keys_from_env_csv(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(
        "LITELLM_OTEL_SERVER_SPAN_METADATA_KEYS", "spend_logs_metadata.decision, spend_logs_metadata.detail.rule"
    )
    assert OpenTelemetryV2Config().server_span_metadata_keys == (
        "spend_logs_metadata.decision",
        "spend_logs_metadata.detail.rule",
    )


def test_server_span_metadata_keys_from_config_yaml_kwargs():
    logger: Final = OpenTelemetryV2(server_span_metadata_keys=["spend_logs_metadata.decision"])
    assert logger.config.server_span_metadata_keys == ("spend_logs_metadata.decision",)


@pytest.mark.parametrize(
    "value,expected,logged",
    [
        (None, (), None),
        (123, (), "use a list of spend_logs_metadata.<key> entries"),
        ({"spend_logs_metadata.decision": True}, (), "use a list of spend_logs_metadata.<key> entries"),
        ([123, "spend_logs_metadata.decision"], ("spend_logs_metadata.decision",), "each entry must be a string"),
        (
            ["decision", "metadata.decision", "spend_logs_metadata.", "spend_logs_metadata.decision"],
            ("spend_logs_metadata.decision",),
            "ignored: use spend_logs_metadata.<key>",
        ),
        (
            ["spend_logs_metadata.decision", "spend_logs_metadata.rule", "spend_logs_metadata.decision"],
            ("spend_logs_metadata.decision", "spend_logs_metadata.rule"),
            None,
        ),
    ],
)
def test_server_span_metadata_keys_of_the_wrong_shape_are_dropped_and_logged(
    value: object, expected: tuple[str, ...], logged: str | None, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        config: Final = OpenTelemetryV2Config(server_span_metadata_keys=value)
    assert config.server_span_metadata_keys == expected
    messages: Final = [record.message for record in caplog.records if "server_span_metadata_keys" in record.message]
    assert (logged is None and messages == []) or (
        logged is not None and len(messages) == 1 and logged in messages[0]
    ), messages


@pytest.mark.parametrize("value", [None, 123, "", ["decision"]])
def test_server_span_metadata_keys_of_the_wrong_shape_keep_the_logger_running(value: object):
    logger: Final = OpenTelemetryV2(server_span_metadata_keys=value)
    assert logger.config.server_span_metadata_keys == ()
