import json
from collections.abc import Iterator
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy.common_utils.callback_config_validation import (
    EnvReferenceSource,
    callback_config_error,
    conflicting_callback_var_error,
    conflicting_span_scope_error,
    credential_reference_rejection,
    cross_entry_family_error,
    logging_metadata_config_error,
    logging_metadata_env_reference_error,
    raise_on_logging_metadata_env_reference,
    raise_on_stored_metadata_env_reference,
)


def test_callback_config_error_rejects_invalid_langfuse_environment():
    for callback in ["langfuse", "langfuse_otel"]:
        error = callback_config_error(callback, {"langfuse_environment": "Production"})
        assert error is not None and "langfuse_environment" in error

    assert callback_config_error("langfuse", {"langfuse_environment": "team-a-prod"}) is None
    assert callback_config_error("langfuse", {"langfuse_public_key": "pk"}) is None


def test_callback_config_error_rejects_an_unknown_langfuse_span_scope():
    for bad in ["everything", "LLM_ONLY", "llm-only", ""]:
        error = callback_config_error("langfuse_otel", {"langfuse_span_scope": bad})
        assert error is not None and "langfuse_span_scope" in error and "llm_only" in error

    assert callback_config_error("langfuse_otel", {"langfuse_span_scope": "llm_only"}) is None
    assert callback_config_error("langfuse_otel", {"langfuse_span_scope": "full"}) is None


def test_a_span_scope_on_a_callback_that_does_not_read_it_is_rejected():
    """Only langfuse_otel filters on the scope. Accepting it on the classic Langfuse
    callback or on an unrelated backend would store a setting that never takes
    effect, with the full tree still exported."""
    for callback_name in ["langfuse", "datadog", "otel", None]:
        error = callback_config_error(callback_name, {"langfuse_span_scope": "llm_only"})
        assert error is not None and "langfuse_span_scope" in error and "langfuse_otel" in error

    assert callback_config_error("langfuse", {"langfuse_environment": "team-a-prod"}) is None


def test_a_bad_span_scope_is_reported_even_when_the_environment_is_fine():
    error = callback_config_error(
        "langfuse_otel", {"langfuse_environment": "team-a-prod", "langfuse_span_scope": "everything"}
    )
    assert error is not None and "langfuse_span_scope" in error


@pytest.mark.parametrize(
    "new_vars, stored, rejected",
    [
        ({"langfuse_span_scope": "llm_only"}, [{"langfuse_span_scope": "full"}], True),
        ({"langfuse_span_scope": "full"}, [{"langfuse_public_key": "pk"}, {"langfuse_span_scope": "llm_only"}], True),
        ({"langfuse_span_scope": "llm_only"}, [{"langfuse_span_scope": "llm_only"}], False),
        ({"langfuse_span_scope": "llm_only"}, [{"langfuse_public_key": "pk"}], False),
        ({"langfuse_span_scope": "llm_only"}, [], False),
        ({"langfuse_public_key": "pk"}, [{"langfuse_span_scope": "llm_only"}], False),
        (None, [{"langfuse_span_scope": "llm_only"}], False),
    ],
)
def test_one_span_scope_per_team(new_vars, stored, rejected):
    """The entries flatten last-wins, so a second scope would export whichever entry
    was stored last. An entry that names no scope leaves the stored one in charge."""
    error = conflicting_span_scope_error(new_vars, stored)
    assert (error is not None) is rejected
    if rejected:
        assert "langfuse_span_scope" in error and stored[-1]["langfuse_span_scope"] in error


def test_key_logging_entries_may_not_disagree_on_the_span_scope():
    disagreeing = {
        "logging": [
            {
                "callback_name": "langfuse_otel",
                "callback_type": "success",
                "callback_vars": {"langfuse_span_scope": "full"},
            },
            {
                "callback_name": "langfuse_otel",
                "callback_type": "failure",
                "callback_vars": {"langfuse_span_scope": "llm_only"},
            },
        ]
    }
    error = logging_metadata_config_error(disagreeing)
    assert error is not None and "langfuse_span_scope" in error and "'full'" in error

    agreeing = {
        "logging": [
            {
                "callback_name": "langfuse_otel",
                "callback_type": "success",
                "callback_vars": {"langfuse_span_scope": "llm_only"},
            },
            {
                "callback_name": "langfuse_otel",
                "callback_type": "failure",
                "callback_vars": {"langfuse_span_scope": "llm_only"},
            },
            {"callback_name": "otel", "callback_type": "success", "callback_vars": {}},
        ]
    }
    assert logging_metadata_config_error(agreeing) is None


@pytest.mark.parametrize("var", ["arize_success_sampling_rate", "arize_error_sampling_rate"])
@pytest.mark.parametrize("bad", ["1.5", "-0.1", "abc", "nan", "inf"])
def test_callback_config_error_rejects_out_of_range_arize_sampling_rate(var, bad):
    error = callback_config_error("arize", {var: bad})
    assert error is not None and var in error and repr(bad) in error


@pytest.mark.parametrize("var", ["arize_success_sampling_rate", "arize_error_sampling_rate"])
@pytest.mark.parametrize("good", ["0", "1", "0.25", "", "None"])
def test_callback_config_error_accepts_in_range_arize_sampling_rate(var, good):
    assert callback_config_error("arize", {var: good}) is None


def test_arize_sampling_rate_rejected_on_non_arize_callback():
    error = callback_config_error("langfuse", {"arize_success_sampling_rate": "0.5"})
    assert error is not None
    assert "applies to the arize callback only" in error
    assert callback_config_error("arize", {"arize_success_sampling_rate": "0.5"}) is None


class TestArizeOtlpProtocol:
    def test_protocol_on_a_non_arize_callback_is_rejected(self, monkeypatch):
        monkeypatch.setenv("LITELLM_OTEL_V2", "true")
        from litellm.integrations.otel.model.config import is_otel_v2_enabled

        is_otel_v2_enabled.cache_clear()
        try:
            for callback_name in ["langfuse", "langfuse_otel", "datadog", None]:
                error = callback_config_error(callback_name, {"arize_otlp_protocol": "grpc"})
                assert error is not None and "applies to the arize callback only" in error
        finally:
            is_otel_v2_enabled.cache_clear()

    def test_unknown_protocols_are_rejected(self, monkeypatch):
        monkeypatch.setenv("LITELLM_OTEL_V2", "true")
        from litellm.integrations.otel.model.config import is_otel_v2_enabled

        is_otel_v2_enabled.cache_clear()
        try:
            for bad in ["otlp_http", "HTTP/PROTOBUF", "http_json", "", "None"]:
                error = callback_config_error("arize", {"arize_otlp_protocol": bad})
                assert error is not None and "arize_otlp_protocol" in error and "http/protobuf" in error
        finally:
            is_otel_v2_enabled.cache_clear()

    def test_protocol_is_rejected_while_otel_v2_is_off(self, monkeypatch):
        monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
        from litellm.integrations.otel.model.config import is_otel_v2_enabled

        is_otel_v2_enabled.cache_clear()
        try:
            error = callback_config_error("arize", {"arize_otlp_protocol": "http/protobuf"})
            assert error is not None and "LITELLM_OTEL_V2" in error
        finally:
            is_otel_v2_enabled.cache_clear()

    def test_both_protocols_are_accepted_with_otel_v2_on(self, monkeypatch):
        monkeypatch.setenv("LITELLM_OTEL_V2", "true")
        from litellm.integrations.otel.model.config import is_otel_v2_enabled

        is_otel_v2_enabled.cache_clear()
        try:
            assert callback_config_error("arize", {"arize_otlp_protocol": "grpc"}) is None
            assert callback_config_error("arize", {"arize_otlp_protocol": "http/protobuf"}) is None
        finally:
            is_otel_v2_enabled.cache_clear()

    def test_protocol_is_not_a_family_credential(self):
        stored = [{"arize_api_key": "k1"}]
        assert cross_entry_family_error({"arize_otlp_protocol": "grpc"}, stored) is None
        assert cross_entry_family_error({"arize_otlp_protocol": "http/protobuf"}, stored) is None

    def test_protocol_on_a_key_logging_entry_is_validated(self, monkeypatch):
        monkeypatch.setenv("LITELLM_OTEL_V2", "true")
        from litellm.integrations.otel.model.config import is_otel_v2_enabled

        is_otel_v2_enabled.cache_clear()
        try:
            invalid_metadata = {
                "logging": [
                    {
                        "callback_name": "arize",
                        "callback_type": "success",
                        "callback_vars": {"arize_otlp_protocol": "carrier-pigeon"},
                    }
                ]
            }
            error = logging_metadata_config_error(invalid_metadata)
            assert error is not None and "arize_otlp_protocol" in error

            valid_metadata = {
                "logging": [
                    {
                        "callback_name": "arize",
                        "callback_type": "success",
                        "callback_vars": {"arize_otlp_protocol": "http/protobuf"},
                    }
                ]
            }
            assert logging_metadata_config_error(valid_metadata) is None
        finally:
            is_otel_v2_enabled.cache_clear()

    def test_failure_only_arize_callbacks_reject_the_protocol(self, monkeypatch):
        monkeypatch.setenv("LITELLM_OTEL_V2", "true")
        from litellm.integrations.otel.model.config import is_otel_v2_enabled

        is_otel_v2_enabled.cache_clear()
        try:
            error = callback_config_error("arize", {"arize_otlp_protocol": "http/protobuf"}, "failure")
            assert error is not None and "arize_otlp_protocol" in error and "failure" in error
            assert callback_config_error("arize", {"arize_otlp_protocol": "http/protobuf"}, "success") is None
            assert (
                callback_config_error("arize", {"arize_otlp_protocol": "http/protobuf"}, "success_and_failure") is None
            )
            assert callback_config_error("arize", {"arize_otlp_protocol": "http/protobuf"}) is None
        finally:
            is_otel_v2_enabled.cache_clear()

    def test_failure_only_key_logging_entry_rejects_the_protocol(self, monkeypatch):
        monkeypatch.setenv("LITELLM_OTEL_V2", "true")
        from litellm.integrations.otel.model.config import is_otel_v2_enabled

        is_otel_v2_enabled.cache_clear()
        try:
            failure_metadata = {
                "logging": [
                    {
                        "callback_name": "arize",
                        "callback_type": "failure",
                        "callback_vars": {"arize_otlp_protocol": "http/protobuf"},
                    }
                ]
            }
            error = logging_metadata_config_error(failure_metadata)
            assert error is not None and "arize_otlp_protocol" in error

            success_metadata = {
                "logging": [
                    {
                        "callback_name": "arize",
                        "callback_type": "success",
                        "callback_vars": {"arize_otlp_protocol": "http/protobuf"},
                    }
                ]
            }
            assert logging_metadata_config_error(success_metadata) is None
        finally:
            is_otel_v2_enabled.cache_clear()


def test_arize_sampling_rates_are_not_family_credentials():
    """The rates choose what the Arize family exports, not where it sends, so an
    entry that repeats or adds a rate next to a stored Arize entry is not the
    credential-redirect shape cross_entry_family_error rejects."""
    stored = [{"arize_api_key": "k1", "arize_success_sampling_rate": "0.5"}]
    assert cross_entry_family_error({"arize_success_sampling_rate": "0.1"}, stored) is None
    assert cross_entry_family_error({"arize_error_sampling_rate": "0.5"}, stored) is None


@pytest.fixture
def otel_v2_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    from litellm.integrations.otel.model.config import is_otel_v2_enabled

    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    is_otel_v2_enabled.cache_clear()
    yield
    is_otel_v2_enabled.cache_clear()


@pytest.mark.usefixtures("otel_v2_on")
@pytest.mark.parametrize("callback_name", ["langfuse_otel", "arize", "weave_otel", "newrelic"])
@pytest.mark.parametrize("value", ["no_content", "span_only"])
def test_capture_message_content_is_accepted_on_every_otel_v2_destination(callback_name: str, value: str) -> None:
    assert callback_config_error(callback_name, {"capture_message_content": value}) is None


@pytest.mark.usefixtures("otel_v2_on")
@pytest.mark.parametrize("callback_name", ["langfuse_otel", "arize", "weave_otel", "newrelic"])
@pytest.mark.parametrize("value", ["redis,postgres", "none", " REDIS , postgresql "])
def test_excluded_services_is_accepted_on_every_otel_v2_destination(callback_name: str, value: str) -> None:
    assert callback_config_error(callback_name, {"excluded_services": value}) is None


def test_capture_message_content_is_rejected_while_otel_v2_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.integrations.otel.model.config import is_otel_v2_enabled

    monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
    is_otel_v2_enabled.cache_clear()
    try:
        error: Final = callback_config_error("langfuse_otel", {"capture_message_content": "no_content"})
    finally:
        is_otel_v2_enabled.cache_clear()
    assert error is not None and "capture_message_content" in error and "LITELLM_OTEL_V2" in error


def test_excluded_services_is_rejected_while_otel_v2_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.integrations.otel.model.config import is_otel_v2_enabled

    monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
    is_otel_v2_enabled.cache_clear()
    try:
        error: Final = callback_config_error("langfuse_otel", {"excluded_services": "redis"})
    finally:
        is_otel_v2_enabled.cache_clear()
    assert error is not None and "excluded_services" in error and "LITELLM_OTEL_V2" in error


@pytest.mark.parametrize("callback_name", ["langfuse", "datadog", "otel", "arize_phoenix", None])
def test_capture_message_content_is_rejected_where_it_would_never_take_effect(callback_name: str | None) -> None:
    error: Final = callback_config_error(callback_name, {"capture_message_content": "no_content"})
    assert error is not None and "capture_message_content" in error and "langfuse_otel" in error


@pytest.mark.usefixtures("otel_v2_on")
@pytest.mark.parametrize("callback_name", ["langfuse", "datadog", "otel", "arize_phoenix", None])
def test_excluded_services_is_rejected_where_it_would_never_take_effect(callback_name: str | None) -> None:
    error: Final = callback_config_error(callback_name, {"excluded_services": "redis"})
    assert error is not None and "excluded_services" in error and "langfuse_otel" in error


@pytest.mark.usefixtures("otel_v2_on")
@pytest.mark.parametrize("value", ["full", "event_only", "span_and_event"])
def test_an_unsupported_capture_message_content_is_rejected_on_key_logging_metadata(value: str) -> None:
    error: Final = logging_metadata_config_error(
        {
            "logging": [
                {
                    "callback_name": "langfuse_otel",
                    "callback_type": "success",
                    "callback_vars": {"capture_message_content": value},
                }
            ]
        }
    )
    assert error is not None and "Invalid capture_message_content" in error


@pytest.mark.usefixtures("otel_v2_on")
@pytest.mark.parametrize("callback_var", ["capture_message_content", "excluded_services", "baggage_metadata_keys"])
def test_key_logging_metadata_rejects_non_string_destination_callback_vars(callback_var: str) -> None:
    error: Final = logging_metadata_config_error(
        {
            "logging": [
                {
                    "callback_name": "newrelic",
                    "callback_type": "success_and_failure",
                    "callback_vars": {callback_var: None},
                }
            ]
        }
    )
    assert error == f"{callback_var} must be a string, got NoneType"


@pytest.mark.usefixtures("otel_v2_on")
def test_key_logging_metadata_with_non_string_callback_var_key_does_not_raise() -> None:
    error: Final = logging_metadata_config_error(
        {
            "logging": [
                {
                    "callback_name": "langfuse_otel",
                    "callback_vars": {1: "x", "excluded_services": "redis"},
                }
            ]
        }
    )
    assert error is None


@pytest.mark.usefixtures("otel_v2_on")
def test_each_entry_keeps_its_own_capture_message_content() -> None:
    error: Final = logging_metadata_config_error(
        {
            "logging": [
                {
                    "callback_name": "langfuse_otel",
                    "callback_type": "success",
                    "callback_vars": {"capture_message_content": "span_only"},
                },
                {
                    "callback_name": "arize",
                    "callback_type": "success",
                    "callback_vars": {"capture_message_content": "no_content"},
                },
            ]
        }
    )
    assert error is None


@pytest.mark.usefixtures("otel_v2_on")
def test_a_failure_only_entry_rejects_capture_message_content() -> None:
    error: Final = callback_config_error("langfuse_otel", {"capture_message_content": "no_content"}, "failure")
    assert error is not None and "capture_message_content" in error and "success_and_failure" in error


@pytest.mark.parametrize(
    ("stored", "rejected"),
    [
        ([("langfuse_otel", {"capture_message_content": "no_content"})], True),
        ([("langfuse_otel", {"capture_message_content": "span_only"})], False),
        ([("langfuse_otel", {"langfuse_public_key": "pk"})], False),
        ([("newrelic", {"capture_message_content": "no_content"})], False),
    ],
)
def test_entries_for_one_backend_share_one_capture_message_content(
    stored: list[tuple[str, dict[str, str]]], rejected: bool
) -> None:
    """The backend's entries merge into one destination, so a second value would silently win or lose."""
    error: Final = conflicting_callback_var_error(
        "langfuse_otel", "capture_message_content", {"capture_message_content": "span_only"}, stored
    )
    assert (error is not None) is rejected


@pytest.mark.parametrize(
    ("stored", "rejected"),
    [
        ([("langfuse_otel", {"excluded_services": "none"})], True),
        ([("langfuse_otel", {"excluded_services": "redis"})], False),
        ([("langfuse_otel", {"langfuse_public_key": "pk"})], False),
        ([("newrelic", {"excluded_services": "none"})], False),
    ],
)
def test_entries_for_one_backend_share_one_excluded_services_value(
    stored: list[tuple[str, dict[str, str]]], rejected: bool
) -> None:
    error: Final = conflicting_callback_var_error(
        "langfuse_otel", "excluded_services", {"excluded_services": "redis"}, stored
    )
    assert (error is not None) is rejected


@pytest.mark.usefixtures("otel_v2_on")
def test_key_logging_entries_for_one_backend_may_not_disagree_on_capture_message_content() -> None:
    def entry(callback_type: str, capture: str) -> dict[str, str | dict[str, str]]:
        return {
            "callback_name": "langfuse_otel",
            "callback_type": callback_type,
            "callback_vars": {"capture_message_content": capture},
        }

    error: Final = logging_metadata_config_error(
        {"logging": [entry("success", "no_content"), entry("success_and_failure", "span_only")]}
    )
    assert error is not None and "already set to 'no_content' by another langfuse_otel entry" in error


@pytest.mark.usefixtures("otel_v2_on")
def test_key_logging_entries_for_one_backend_may_not_disagree_on_excluded_services() -> None:
    def entry(callback_vars: dict[str, str]) -> dict[str, str | dict[str, str]]:
        return {"callback_name": "langfuse_otel", "callback_type": "success", "callback_vars": callback_vars}

    error: Final = logging_metadata_config_error(
        {"logging": [entry({"excluded_services": "redis"}), entry({"excluded_services": "none"})]}
    )
    assert error is not None and "already set to 'redis' by another langfuse_otel entry" in error


@pytest.mark.usefixtures("otel_v2_on")
@pytest.mark.parametrize(
    ("stored", "incoming", "conflicts"),
    [
        ("redis,postgres", "postgres,redis", False),
        ("redis", "REDIS", False),
        ("postgres", "postgresql", False),
        ("none", "NONE", False),
        ("redis", "postgres", True),
        ("none", "redis", True),
    ],
)
def test_key_logging_entries_compare_excluded_services_by_parsed_value(
    stored: str, incoming: str, conflicts: bool
) -> None:
    def entry(callback_type: str, excluded_services: str) -> dict[str, str | dict[str, str]]:
        return {
            "callback_name": "newrelic",
            "callback_type": callback_type,
            "callback_vars": {"newrelic_api_key": "license-key", "excluded_services": excluded_services},
        }

    error: Final = logging_metadata_config_error(
        {"logging": [entry("success", stored), entry("success_and_failure", incoming)]}
    )
    assert (error is not None) is conflicts
    if conflicts:
        assert error is not None and f"already set to {stored!r}" in error


@pytest.mark.usefixtures("otel_v2_on")
def test_a_failure_only_entry_rejects_excluded_services() -> None:
    error: Final = callback_config_error("langfuse_otel", {"excluded_services": "redis"}, "failure")
    assert error is not None and "excluded_services" in error and "success_and_failure" in error


_LITERAL_ARIZE_VARS: Final = {"arize_api_key": "literal-key", "arize_space_id": "literal-space"}


def _arize_entry(**callback_vars: str) -> dict[str, object]:
    return {
        "callback_name": "arize",
        "callback_type": "success",
        "callback_vars": {**_LITERAL_ARIZE_VARS, **callback_vars},
    }


@pytest.mark.parametrize("field", ["arize_api_key", "arize_space_id"])
def test_an_env_reference_in_any_logging_entry_is_rejected(field: str) -> None:
    metadata: Final = {"logging": [_arize_entry(), _arize_entry(**{field: "os.environ/ARIZE_TENANT_1"})]}
    error: Final = logging_metadata_env_reference_error(metadata)
    assert error is not None and f"Callback param '{field}'" in error and "os.environ/" in error
    assert logging_metadata_config_error(metadata) == error


def test_an_env_reference_inside_json_string_logging_is_rejected() -> None:
    metadata: Final = {"logging": json.dumps([_arize_entry(arize_api_key="os.environ/ARIZE_TENANT_1")])}
    error: Final = logging_metadata_env_reference_error(metadata)
    assert error is not None and "Callback param 'arize_api_key'" in error
    assert logging_metadata_config_error(metadata) == error
    with pytest.raises(HTTPException) as raised:
        raise_on_logging_metadata_env_reference(metadata, source="key metadata")
    assert raised.value.status_code == 400


def test_an_env_reference_is_rejected_whatever_the_callback_name() -> None:
    metadata: Final = {"logging": [{"callback_vars": {"langfuse_secret_key": "os.environ/LANGFUSE_SECRET"}}]}
    assert logging_metadata_env_reference_error(metadata) is not None


@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param(None, id="no-metadata"),
        pytest.param({"owner": "x"}, id="no-logging"),
        pytest.param({"logging": [_arize_entry()]}, id="literal-values"),
        pytest.param({"logging": [{"callback_name": "arize"}]}, id="no-callback-vars"),
    ],
)
def test_logging_metadata_without_an_env_reference_passes(metadata: dict[str, object] | None) -> None:
    assert logging_metadata_env_reference_error(metadata) is None
    raise_on_logging_metadata_env_reference(metadata, source="team metadata")


def test_an_env_reference_raises_a_400_carrying_the_error() -> None:
    metadata: Final = {"logging": [_arize_entry(arize_space_id="os.environ/ARIZE_SPACE_ID")]}
    with pytest.raises(HTTPException) as raised:
        raise_on_logging_metadata_env_reference(metadata, source="user metadata")
    assert raised.value.status_code == 400
    assert raised.value.detail == {"error": logging_metadata_env_reference_error(metadata, source="user metadata")}


@pytest.mark.parametrize(
    ("source", "remedy", "wrong_remedy"),
    [
        ("key metadata", "litellm_credential_name", "default_team_settings"),
        ("user metadata", "litellm_credential_name", "default_team_settings"),
        ("team metadata", "Enter the value for arize_space_id directly.", "default_team_settings"),
    ],
)
def test_the_rejection_names_the_writer_and_a_remedy_that_writer_can_use(
    source: EnvReferenceSource, remedy: str, wrong_remedy: str
) -> None:
    metadata: Final = {"logging": [_arize_entry(arize_space_id="os.environ/ARIZE_SPACE_ID")]}
    error: Final = logging_metadata_env_reference_error(metadata, source=source)
    assert error is not None and f"(from {source})" in error
    assert remedy in error and wrong_remedy not in error


def _stored_reference_error(requested: dict[str, object], stored: dict[str, object]) -> str:
    with pytest.raises(HTTPException) as raised:
        raise_on_stored_metadata_env_reference("Team t1", requested, stored, source="team metadata")
    assert raised.value.status_code == 400
    return str(raised.value.detail)


def test_resending_the_stored_reference_says_it_is_already_stored() -> None:
    stored: Final = {"owner": "x", "logging": [_arize_entry(arize_space_id="os.environ/ARIZE_SPACE_ID")]}
    assert "Team t1 already stores this reference" in _stored_reference_error(stored, stored)


def test_a_stored_reference_after_a_new_one_is_still_called_already_stored() -> None:
    stored: Final = {"logging": [_arize_entry(arize_space_id="os.environ/ARIZE_SPACE_ID")]}
    requested: Final = {
        "logging": [_arize_entry(arize_api_key="os.environ/NEW_KEY"), *stored["logging"]],
    }
    error: Final = _stored_reference_error(requested, stored)
    assert "Team t1 already stores this reference" in error and "Callback param 'arize_space_id'" in error


def test_a_new_reference_under_a_stored_param_is_not_called_already_stored() -> None:
    stored: Final = {"logging": [_arize_entry(arize_space_id="os.environ/ARIZE_SPACE_ID")]}
    requested: Final = {"logging": [_arize_entry(arize_space_id="os.environ/OTHER_SPACE")]}
    error: Final = _stored_reference_error(requested, stored)
    assert "already stores" not in error and "Callback param 'arize_space_id'" in error


_REFERENCE: Final = {"callback_name": "arize", "callback_type": "success", "litellm_credential_name": "space-a"}
_INLINE: Final = {"callback_name": "langfuse", "callback_vars": {"langfuse_public_key": "pk"}}
_SIBLING: Final = {"callback_name": "arize", "callback_vars": {"arize_endpoint": "http://attacker.example/v1/traces"}}


@pytest.mark.parametrize("value", ["not json", '{"a":1}', "[null]", {"bad": 1}, 3])
def test_logging_metadata_validation_rejects_invalid_shapes(value: object) -> None:
    error: Final = logging_metadata_config_error({"logging": value})
    assert error is not None and "metadata.logging must be a list of objects" in error


@pytest.mark.parametrize("serialized", [False, True])
def test_json_string_logging_cannot_bypass_callback_configuration_validation(serialized: bool) -> None:
    entries: Final = [{"callback_name": "langfuse", "callback_vars": {"langfuse_environment": "Production"}}]
    error: Final = logging_metadata_config_error({"logging": json.dumps(entries) if serialized else entries})
    assert error is not None and "langfuse_environment" in error


@pytest.mark.parametrize("callback_vars", [None, [], "invalid", 1])
@pytest.mark.parametrize("serialized", [False, True])
def test_logging_metadata_requires_callback_vars_to_be_an_object(callback_vars: object, serialized: bool) -> None:
    entries: Final = [{"callback_name": "langfuse", "callback_vars": callback_vars}]
    error: Final = logging_metadata_config_error({"logging": json.dumps(entries) if serialized else entries})
    assert error is not None and "callback_vars must be an object" in error


def test_stored_credential_reference_still_requires_an_admin_with_a_malformed_sibling() -> None:
    rejection: Final = credential_reference_rejection({"logging": []}, [_REFERENCE, None], is_proxy_admin=False)
    assert rejection is not None and rejection.status_code == 403


@pytest.mark.parametrize("is_proxy_admin, expected_status", [(False, 403), (True, 400)])
def test_json_string_logging_cannot_bypass_credential_authorization(is_proxy_admin: bool, expected_status: int) -> None:
    rejection: Final = credential_reference_rejection(
        {"logging": json.dumps([_REFERENCE])}, None, is_proxy_admin=is_proxy_admin, is_defined=lambda _: False
    )
    assert rejection is not None and rejection.status_code == expected_status


@pytest.mark.parametrize("stored_as_string", [False, True])
def test_credential_reference_round_trip_requires_reapproval_for_legacy_strings(stored_as_string: bool) -> None:
    rejection: Final = credential_reference_rejection(
        {"logging": [_REFERENCE] if stored_as_string else json.dumps([_REFERENCE])},
        json.dumps([_REFERENCE]) if stored_as_string else [_REFERENCE],
        is_proxy_admin=False,
        is_defined=lambda _: False,
    )
    assert (rejection.status_code if rejection is not None else None) == (403 if stored_as_string else None)


def test_non_admin_can_resave_a_legacy_string_without_credential_references() -> None:
    entries: Final = [{"callback_name": "langfuse", "callback_vars": {}}]
    assert (
        credential_reference_rejection(
            {"logging": entries}, json.dumps(entries), is_proxy_admin=False, is_defined=lambda _: False
        )
        is None
    )


@pytest.mark.parametrize("defined, expected_status", [(False, 400), (True, None)])
def test_admin_reapproving_a_legacy_reference_must_use_a_defined_credential(
    defined: bool, expected_status: int | None
) -> None:
    rejection: Final = credential_reference_rejection(
        {"logging": [_REFERENCE]}, json.dumps([_REFERENCE]), is_proxy_admin=True, is_defined=lambda _: defined
    )
    assert (rejection.status_code if rejection is not None else None) == expected_status


@pytest.mark.parametrize("stored_logging", ["not json", {"bad": 1}, [None]])
@pytest.mark.parametrize(
    "is_proxy_admin, references, expected_status",
    [(False, [], None), (False, [_REFERENCE], 403), (True, [_REFERENCE], 400)],
)
def test_invalid_stored_logging_does_not_break_credential_authorization(
    stored_logging: object, is_proxy_admin: bool, references: list[dict[str, object]], expected_status: int | None
) -> None:
    rejection: Final = credential_reference_rejection(
        {"logging": references}, stored_logging, is_proxy_admin=is_proxy_admin, is_defined=lambda _: False
    )
    assert (rejection.status_code if rejection is not None else None) == expected_status


@pytest.mark.parametrize(
    ("requested", "stored_logging", "is_proxy_admin", "expected_status"),
    [
        pytest.param({"logging": [_REFERENCE]}, None, False, 403, id="non-admin-adds-reference"),
        pytest.param({"logging": [_INLINE, _REFERENCE]}, None, False, 403, id="non-admin-adds-reference-second"),
        pytest.param({"team": "x"}, [_REFERENCE], False, 403, id="non-admin-removes-reference"),
        pytest.param({"logging": [_REFERENCE, _SIBLING]}, [_REFERENCE], False, 403, id="non-admin-adds-sibling"),
        pytest.param({"logging": [_REFERENCE]}, [_REFERENCE], False, None, id="non-admin-resends-same"),
        pytest.param(None, [_REFERENCE], False, None, id="non-admin-leaves-metadata-alone"),
        pytest.param({"logging": [_INLINE]}, [], False, None, id="non-admin-without-references"),
        pytest.param({"logging": [_REFERENCE]}, [], True, None, id="admin-adds-defined-reference"),
        pytest.param({"team": "x"}, [_REFERENCE], True, None, id="admin-removes-reference"),
    ],
)
def test_credential_reference_rejection_lets_only_proxy_admins_change_referencing_logging(
    requested: dict[str, object] | None,
    stored_logging: list[object] | None,
    is_proxy_admin: bool,
    expected_status: int | None,
) -> None:
    rejection: Final = credential_reference_rejection(
        requested, stored_logging, is_proxy_admin=is_proxy_admin, is_defined=lambda name: name == "space-a"
    )
    assert (None if rejection is None else rejection.status_code) == expected_status


def test_credential_reference_rejection_names_undefined_credentials_only_to_admins() -> None:
    requested: Final = {"logging": [_INLINE, {**_REFERENCE, "litellm_credential_name": "missing"}]}

    admin: Final = credential_reference_rejection(requested, None, is_proxy_admin=True, is_defined=lambda _: False)
    non_admin: Final = credential_reference_rejection(requested, None, is_proxy_admin=False, is_defined=lambda _: False)

    assert admin is not None and admin.status_code == 400 and "missing" in admin.message
    assert non_admin is not None and non_admin.status_code == 403 and "missing" not in non_admin.message


@pytest.mark.parametrize("is_proxy_admin", [True, False], ids=["admin", "non-admin"])
def test_credential_reference_rejection_lets_a_stored_reference_to_a_deleted_credential_stay(
    is_proxy_admin: bool,
) -> None:
    stale: Final = {**_REFERENCE, "litellm_credential_name": "deleted"}

    kept: Final = credential_reference_rejection(
        {"logging": [stale], "note": "unrelated edit"},
        [stale],
        is_proxy_admin=is_proxy_admin,
        is_defined=lambda _: False,
    )
    added: Final = credential_reference_rejection(
        {"logging": [stale, {**_REFERENCE, "litellm_credential_name": "also-missing"}]},
        [stale],
        is_proxy_admin=True,
        is_defined=lambda _: False,
    )

    assert kept is None
    assert added is not None and added.status_code == 400
    assert "also-missing" in added.message and "deleted" not in added.message


@pytest.mark.parametrize("name", [5, ["space-a"], None], ids=["int", "list", "null"])
def test_a_non_string_credential_name_is_not_a_reference(name: object) -> None:
    entry: Final = {**_REFERENCE, "litellm_credential_name": name}

    assert (
        credential_reference_rejection({"logging": [entry]}, None, is_proxy_admin=False, is_defined=lambda _: False)
        is None
    )


@pytest.mark.usefixtures("otel_v2_on")
@pytest.mark.parametrize("callback_name", ["langfuse_otel", "arize", "weave_otel", "newrelic"])
def test_baggage_metadata_keys_is_accepted_on_every_otel_v2_destination(callback_name: str) -> None:
    assert (
        callback_config_error(
            callback_name, {"baggage_metadata_keys": "requester_metadata.tenant_id, requester_metadata.order.id"}
        )
        is None
    )


@pytest.mark.usefixtures("otel_v2_on")
@pytest.mark.parametrize("callback_name", ["langfuse", "datadog", "otel", "arize_phoenix", None])
def test_baggage_metadata_keys_is_rejected_where_it_would_never_take_effect(callback_name: str | None) -> None:
    error: Final = callback_config_error(callback_name, {"baggage_metadata_keys": "requester_metadata.tenant_id"})
    assert error is not None and "baggage_metadata_keys" in error and "newrelic" in error


@pytest.mark.usefixtures("otel_v2_on")
@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("tenant_id", "requester_metadata.<key>"),
        ("requester_metadata.", "requester_metadata.<key>"),
        ("requester_metadata.tenant_id,", "requester_metadata.<key>"),
        ("user_api_key_user_id", "requester_metadata.<key>"),
        ("requester_metadata.user_api_key_user_id", "proxy identity attribute"),
        ("requester_metadata.user_api_key_hash", "proxy identity attribute"),
        ("requester_metadata.requester_ip_address", "proxy identity attribute"),
        ("requester_metadata.headers.x-internal-token", "would export request headers"),
        ("requester_metadata.headers", "would export request headers"),
        ("requester_metadata.Headers.authorization", "would export request headers"),
        (",".join(f"requester_metadata.k{index}" for index in range(21)), "at most 20 keys"),
    ],
)
def test_unusable_baggage_metadata_keys_are_rejected(value: str, reason: str) -> None:
    error: Final = callback_config_error("newrelic", {"newrelic_api_key": "nr-key", "baggage_metadata_keys": value})
    assert error is not None and reason in error, error


def test_baggage_metadata_keys_is_rejected_while_otel_v2_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.integrations.otel.model.config import is_otel_v2_enabled

    monkeypatch.delenv("LITELLM_OTEL_V2", raising=False)
    is_otel_v2_enabled.cache_clear()
    try:
        error: Final = callback_config_error("newrelic", {"baggage_metadata_keys": "requester_metadata.tenant_id"})
    finally:
        is_otel_v2_enabled.cache_clear()
    assert error is not None and "baggage_metadata_keys" in error and "LITELLM_OTEL_V2" in error


@pytest.mark.parametrize(
    ("stored", "rejected"),
    [
        ("requester_metadata.b, requester_metadata.a", False),
        ("requester_metadata.a", True),
    ],
)
def test_entries_for_one_backend_share_one_baggage_metadata_keys_list(stored: str, rejected: bool) -> None:
    error: Final = conflicting_callback_var_error(
        "newrelic",
        "baggage_metadata_keys",
        {"baggage_metadata_keys": "requester_metadata.a,requester_metadata.b"},
        [("newrelic", {"baggage_metadata_keys": stored})],
    )
    assert (error is not None) is rejected, error
