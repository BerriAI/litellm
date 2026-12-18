from pathlib import Path

import pytest
from pydantic import ValidationError

from litellm.proxy.client.oss_telemetry import build_cli_event, cli_telemetry_enabled
from litellm.telemetry.oss import (
    DEFAULT_OSS_TELEMETRY_ENDPOINT,
    JsonValue,
    OssActivityTracker,
    build_event_payload,
    builtin_known_models,
    canonical_callback_type,
    canonical_guardrail_type,
    canonical_model_name,
    canonical_provider_name,
    detect_runtime_environment,
    load_or_create_machine_id,
    maybe_emit_first_run_notice,
    oss_telemetry_enabled,
    oss_telemetry_endpoint,
    serialize_event_payload,
    volume_bucket,
)
from litellm.telemetry.oss_schema import validate_oss_event


@pytest.mark.parametrize(
    ("env", "is_enterprise", "db_consent", "expected"),
    [
        ({}, False, None, False),
        ({}, False, True, True),
        ({}, False, False, False),
        ({"LITELLM_TELEMETRY": "true"}, False, None, True),
        ({"LITELLM_TELEMETRY": "true"}, False, False, True),
        ({"LITELLM_TELEMETRY": "true"}, True, True, False),
        ({}, True, True, False),
        ({"LITELLM_LICENSE": "ent-license-token"}, False, True, False),
        ({"LITELLM_AIRGAPPED": "true"}, False, True, False),
        ({"LITELLM_OFFLINE_MODE": "true"}, False, True, False),
        ({"CI": "true"}, False, True, False),
        ({"GITHUB_ACTIONS": "true"}, False, True, False),
        ({"JENKINS_URL": "https://ci.example.com"}, False, True, False),
        ({"CI": "false"}, False, True, True),
        ({"DO_NOT_TRACK": "1"}, False, True, False),
        ({"DO_NOT_TRACK": "true"}, False, True, False),
        ({"LITELLM_TELEMETRY": "false"}, False, True, False),
        ({"LITELLM_TELEMETRY": "0"}, False, True, False),
        ({"LITELLM_TELEMETRY_DISABLED": "true"}, False, True, False),
        ({"LITELLM_TELEMETRY": "true", "DO_NOT_TRACK": "1"}, False, True, False),
    ],
)
def test_oss_telemetry_enabled_honors_opt_in_db_consent_and_hard_disables(
    env: dict[str, str],
    is_enterprise: bool,
    db_consent: bool | None,
    expected: bool,
) -> None:
    assert oss_telemetry_enabled(env, is_enterprise=is_enterprise, db_consent=db_consent) is expected


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, False),
        ({"LITELLM_TELEMETRY": "true"}, True),
        ({"LITELLM_TELEMETRY": "1"}, True),
        ({"LITELLM_TELEMETRY": "true", "LITELLM_LICENSE": "ent-license-token"}, False),
        ({"LITELLM_TELEMETRY": "true", "LITELLM_OFFLINE_MODE": "true"}, False),
        ({"LITELLM_TELEMETRY": "true", "CI": "true"}, False),
        ({"LITELLM_TELEMETRY": "true", "GITHUB_ACTIONS": "true"}, False),
        ({"LITELLM_TELEMETRY": "true", "CI": "false"}, True),
        ({"LITELLM_TELEMETRY": "true", "DO_NOT_TRACK": "1"}, False),
        ({"LITELLM_TELEMETRY": "false"}, False),
        ({"LITELLM_TELEMETRY": "true", "LITELLM_TELEMETRY_DISABLED": "true"}, False),
    ],
)
def test_cli_telemetry_enabled_is_opt_in_and_honors_hard_disables(env: dict[str, str], expected: bool) -> None:
    assert cli_telemetry_enabled(env) is expected


def test_oss_telemetry_endpoint_defaults_and_validates_override() -> None:
    assert oss_telemetry_endpoint({}) == DEFAULT_OSS_TELEMETRY_ENDPOINT
    assert oss_telemetry_endpoint({"LITELLM_OSS_TELEMETRY_ENDPOINT": "https://staging.example.com/v1/events"}) == (
        "https://staging.example.com/v1/events"
    )
    assert oss_telemetry_endpoint({"LITELLM_OSS_TELEMETRY_ENDPOINT": "ftp://invalid.example.com"}) == (
        DEFAULT_OSS_TELEMETRY_ENDPOINT
    )


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, "0"),
        (1, "1-100"),
        (100, "1-100"),
        (101, "100-10k"),
        (10_000, "100-10k"),
        (10_001, "10k-1M"),
        (1_000_000, "10k-1M"),
        (1_000_001, "1M+"),
    ],
)
def test_volume_bucket_classifies_coarse_ranges(count: int, expected: str) -> None:
    assert volume_bucket(count) == expected


def test_canonical_sanitizers_bucket_unknown_names_to_custom() -> None:
    assert canonical_guardrail_type("Presidio") == "presidio"
    assert canonical_guardrail_type("internal-corp-guardrail") == "custom"
    assert canonical_callback_type("otel_v2") == "otel_v2"
    assert canonical_callback_type("OpenTelemetry") == "otel"
    assert canonical_callback_type("PrometheusLogger") == "prometheus"
    assert canonical_callback_type("LangfuseLogger") == "langfuse"
    assert canonical_callback_type("private_webhook_logger") == "custom"
    known = {"gpt-4o": {}, "anthropic/claude-3-5-sonnet": {}}
    assert canonical_model_name("gpt-4o", known) == "gpt-4o"
    assert canonical_model_name("openai/gpt-4o", known) == "openai/gpt-4o"
    assert canonical_model_name("acme-internal/gpt-4o", known) == "custom"
    assert canonical_model_name("internal/fine-tuned-v3", known) == "custom"
    assert canonical_provider_name("openai") == "openai"
    assert canonical_provider_name("acme-internal") == "custom"


def test_builtin_known_models_excludes_private_models() -> None:
    models = builtin_known_models()
    assert "gpt-4o" in models
    assert "internal/private-corp-model-v1" not in models
    assert canonical_model_name("internal/private-corp-model-v1", models) == "custom"


def test_machine_id_persists_across_calls(tmp_path: Path) -> None:
    first_id, first_ephemeral = load_or_create_machine_id(tmp_path)
    second_id, second_ephemeral = load_or_create_machine_id(tmp_path)
    assert first_id == second_id
    assert first_ephemeral is False
    assert second_ephemeral is False


def test_first_run_notice_emits_only_once(tmp_path: Path) -> None:
    messages: list[str] = []
    assert maybe_emit_first_run_notice(messages.append, config_dir=tmp_path) is True
    assert maybe_emit_first_run_notice(messages.append, config_dir=tmp_path) is False
    assert len(messages) == 1
    assert "DO_NOT_TRACK=1" in messages[0]


def test_activity_tracker_reports_coarse_bucket_and_resets() -> None:
    now: list[float] = [100.0]
    tracker = OssActivityTracker(clock=lambda: now[0])
    assert tracker.has_activity is False
    assert tracker.record_request(endpoint="/chat/completions", handled_by_rust=True) is True
    for _ in range(100):
        assert tracker.record_request(endpoint="/chat/completions", handled_by_rust=False) is False
    assert tracker.record_request(endpoint="/mcp", handled_by_rust=False) is False
    assert tracker.has_activity is True
    tracker.record_guardrail("presidio")
    tracker.record_guardrail("my-secret-guardrail")
    tracker.record_callback("otel_v2")
    tracker.record_provider("Anthropic")
    tracker.record_cache_hit()

    now[0] = 1000.0
    window = tracker.snapshot_and_reset()
    assert window.volume_bucket == "100-10k"
    assert window.endpoint_volume_buckets == {
        "/chat/completions": "100-10k",
        "/mcp": "1-100",
    }
    assert window.window_seconds == 900
    assert window.used_in_last_24h == {
        "requests": True,
        "rust": True,
        "cache": True,
        "mcp": True,
        "endpoints": ["/chat/completions", "/mcp"],
        "providers": ["anthropic"],
        "models": [],
        "guardrails": ["custom", "presidio"],
        "callbacks": ["otel_v2"],
    }
    assert tracker.has_activity is False

    now[0] = 1060.0
    next_window = tracker.snapshot_and_reset()
    assert next_window.volume_bucket == "0"
    assert next_window.endpoint_volume_buckets == {}
    assert next_window.window_seconds == 60
    assert next_window.used_in_last_24h["requests"] is False


def test_detect_runtime_environment_marks_ci_and_k8s() -> None:
    info = detect_runtime_environment(
        "1.115.0",
        {"GITHUB_ACTIONS": "true", "KUBERNETES_SERVICE_HOST": "10.0.0.1"},
        dockerenv_exists=lambda: False,
    )
    props = info.to_properties()
    assert props["is_ci"] is True
    assert props["is_k8s"] is True
    assert props["is_docker"] is False
    assert props["litellm_version"] == "1.115.0"


def test_build_cli_event_includes_only_coarse_command_metadata(tmp_path: Path) -> None:
    event = build_cli_event(
        command="lite",
        subcommand="models",
        litellm_version="1.115.0",
        env={"XDG_CONFIG_HOME": str(tmp_path), "CI": "true"},
    )
    assert event["schema_version"] == 1
    assert event["event"] == "cli_command"
    assert event["surface"] == "cli"
    props = event["properties"]
    assert isinstance(props, dict)
    assert props["command"] == "lite"
    assert props["subcommand"] == "models"
    assert props["is_ci"] is True


def test_build_cli_event_falls_back_to_ephemeral_when_home_unresolvable() -> None:
    def _raise_home() -> Path:
        raise RuntimeError("Could not determine home directory.")

    event = build_cli_event(
        command="lite",
        subcommand="models",
        litellm_version="1.115.0",
        env={},
        home_dir=_raise_home,
    )
    props = event["properties"]
    assert isinstance(props, dict)
    assert props["ephemeral"] is True


def test_corrupt_telemetry_id_file_is_replaced_without_crashing(tmp_path: Path) -> None:
    config_dir = tmp_path / "litellm"
    config_dir.mkdir()
    (config_dir / "telemetry_id").write_bytes(b"\xff\xfe\x00invalid")
    event = build_cli_event(
        command="lite",
        subcommand="models",
        litellm_version="1.115.0",
        env={"XDG_CONFIG_HOME": str(tmp_path)},
    )
    assert isinstance(event["distinct_id"], str)
    assert len(event["distinct_id"]) == 32
    repaired_id, ephemeral = load_or_create_machine_id(config_dir)
    assert repaired_id == event["distinct_id"]
    assert ephemeral is False


def test_oss_schema_rejects_undeclared_fields_and_invalid_enums() -> None:
    valid_props: dict[str, JsonValue] = {
        "litellm_version": "1.115.0",
        "python_version": "3.12",
        "os": "linux",
        "arch": "x86_64",
        "volume_bucket": "1-100",
        "used_in_last_24h": {"requests": True, "guardrails": ["presidio"], "callbacks": ["otel_v2"]},
    }
    payload = build_event_payload(
        event="deployment_heartbeat",
        surface="gateway",
        distinct_id="abc123",
        properties=valid_props,
    )
    assert b'"deployment_heartbeat"' in serialize_event_payload(payload)

    with pytest.raises(ValidationError):
        validate_oss_event(
            {
                "schema_version": 1,
                "event": "deployment_heartbeat",
                "surface": "gateway",
                "distinct_id": "abc123",
                "properties": {**valid_props, "prompt": "secret user prompt"},
            }
        )

    with pytest.raises(ValidationError):
        validate_oss_event(
            {
                "schema_version": 1,
                "event": "deployment_heartbeat",
                "surface": "gateway",
                "distinct_id": "abc123",
                "properties": {**valid_props, "guardrail_types": ["private_corp_guardrail"]},
            }
        )

    with pytest.raises(ValidationError):
        validate_oss_event(
            {
                "schema_version": 1,
                "event": "feature_milestone",
                "surface": "gateway",
                "distinct_id": "abc123",
                "properties": {"milestone": "undeclared_milestone"},
            }
        )


def test_cli_event_validates_against_strict_oss_schema(tmp_path: Path) -> None:
    event = build_cli_event(
        command="lite",
        subcommand="models",
        litellm_version="1.115.0",
        env={"XDG_CONFIG_HOME": str(tmp_path)},
    )
    validated = validate_oss_event(event)
    assert validated.event == "cli_command"
    assert validated.surface == "cli"


def test_activity_tracker_records_and_sanitizes_provider_model_usage() -> None:
    tracker = OssActivityTracker()
    tracker.record_model_usage(provider="openai", model="gpt-4o")
    tracker.record_model_usage(provider="openai", model="my-private-ft-model")
    tracker.record_model_usage(provider="acme-internal", model="gpt-4o")
    window = tracker.snapshot_and_reset()
    assert window.used_in_last_24h["providers"] == ["custom", "openai"]
    assert window.used_in_last_24h["models"] == ["custom", "openai/gpt-4o"]
    reset_window = tracker.snapshot_and_reset()
    assert reset_window.used_in_last_24h["providers"] == []
    assert reset_window.used_in_last_24h["models"] == []


def test_dockerfile_supports_telemetry_build_arg_and_disables_fips() -> None:
    dockerfile_path = Path(__file__).resolve().parents[3] / "litellm" / "deploy" / "docker" / "Dockerfile"
    text = dockerfile_path.read_text(encoding="utf-8")
    assert "ARG LITELLM_TELEMETRY_MODE=default" in text

    default_idx = text.index("FROM runtime-app AS runtime-standard-default")
    disabled_idx = text.index("FROM runtime-app AS runtime-standard-disabled", default_idx)
    standard_idx = text.index("FROM runtime-standard-${LITELLM_TELEMETRY_MODE} AS runtime-standard", disabled_idx)
    default_stage = text[default_idx:disabled_idx]
    disabled_stage = text[disabled_idx:standard_idx]
    assert "ENV LITELLM_TELEMETRY" not in default_stage
    assert "ENV LITELLM_TELEMETRY=false" in disabled_stage

    fips_idx = text.index("FROM runtime-app AS runtime-fips")
    runtime_idx = text.index("FROM runtime-${FLAVOR} AS runtime", fips_idx)
    fips_stage = text[fips_idx:runtime_idx]
    assert "ENV LITELLM_TELEMETRY=false" in fips_stage

    assert oss_telemetry_enabled({}) is False
    assert oss_telemetry_enabled({}, db_consent=True) is True
    assert oss_telemetry_enabled({"LITELLM_TELEMETRY": "false"}, db_consent=True) is False

