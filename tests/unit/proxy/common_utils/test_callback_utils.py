import copy
import json
import logging
import sys
from collections import UserString
from collections.abc import Iterator
from types import ModuleType, SimpleNamespace
from typing import Final
from unittest.mock import patch

import pytest
from prometheus_client import REGISTRY

import litellm
from litellm.caching.caching import DualCache
from litellm.constants import MAX_GUARDRAIL_SCAN_METADATA_HEADER_LENGTH
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils import callback_timing
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.callback_config_validation import logging_metadata_config_error
from litellm.proxy.common_utils.callback_utils import (
    _serialize_scan_metadata_header,
    add_guardrail_scan_id,
    add_policy_to_applied_policies_header,
    decrypt_callback_vars,
    encrypt_callback_vars,
    get_logging_caching_headers,
    get_remaining_tokens_and_requests_from_request_data,
    initialize_callbacks_on_proxy,
    key_logging_entries,
    normalize_callback_names,
    process_callback,
    sanitize_openai_provider_metadata,
    strip_callback_config,
)
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.hooks.model_max_budget_limiter import PROXY_VirtualKeyModelMaxBudgetLimiter
from litellm.proxy.utils import ProxyLogging
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import CredentialItem


def test_get_remaining_tokens_and_requests_from_request_data():
    model_group = "openrouter/google/gemini-2.0-flash-001"
    casedata = {
        "metadata": {
            "model_group": model_group,
            f"litellm-key-remaining-requests-{model_group}": 100,
            f"litellm-key-remaining-tokens-{model_group}": 200,
        }
    }

    headers = get_remaining_tokens_and_requests_from_request_data(casedata)

    expected_name = "openrouter-google-gemini-2.0-flash-001"
    assert headers == {
        f"x-litellm-key-remaining-requests-{expected_name}": 100,
        f"x-litellm-key-remaining-tokens-{expected_name}": 200,
    }


@pytest.mark.parametrize("client_model_group", [7, ["embed-only"], {"name": "embed-only"}])
def test_remaining_limit_headers_ignore_a_model_group_that_is_not_a_string(client_model_group: object):
    casedata: Final = {
        "metadata": {
            "model_group": client_model_group,
            f"litellm-key-remaining-requests-{client_model_group}": 100,
            f"litellm-key-remaining-tokens-{client_model_group}": 200,
        }
    }

    assert get_remaining_tokens_and_requests_from_request_data(casedata) == {}


@patch(
    "litellm.proxy.common_utils.callback_utils.CustomLogger.get_callback_env_vars",
    return_value=["API_KEY", "MISSING_VAR"],
)
def test_process_callback_with_env_vars(mock_get_env_vars):
    environment_variables = {
        "API_KEY": "PLAIN_VALUE",
        "UNUSED": "SHOULD_BE_IGNORED",
    }

    result = process_callback(
        _callback="my_callback",
        callback_type="input",
        environment_variables=environment_variables,
    )

    assert result["name"] == "my_callback"
    assert result["type"] == "input"
    assert result["variables"] == {
        "API_KEY": "PLAIN_VALUE",
        "MISSING_VAR": None,
    }


@patch(
    "litellm.proxy.common_utils.callback_utils.CustomLogger.get_callback_env_vars",
    return_value=[],
)
def test_process_callback_with_no_required_env_vars(mock_get_env_vars):
    result = process_callback(
        _callback="another_callback",
        callback_type="output",
        environment_variables={"SHOULD_NOT_BE_USED": "VALUE"},
    )

    assert result["name"] == "another_callback"
    assert result["type"] == "output"
    assert result["variables"] == {}


@patch(
    "litellm.proxy.common_utils.callback_utils.CustomLogger.get_callback_env_vars",
    return_value=["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"],
)
def test_process_callback_falls_back_to_process_env(mock_get_env_vars, monkeypatch):
    """A callback env var set only in the process env must be surfaced.

    The logging integrations read their config from the process environment, so a
    callback configured purely via env vars (IaC) is live even with no stored
    entry. Reporting it as unset makes a working callback read as unconfigured.
    """
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "env-public-key")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "env-secret-key")
    # stored config only carries the public key; the secret is env-only
    environment_variables = {"LANGFUSE_PUBLIC_KEY": "db-public-key"}

    result = process_callback(
        _callback="langfuse",
        callback_type="success",
        environment_variables=environment_variables,
    )

    # stored value wins; the env-only var is resolved rather than reported None
    assert result["variables"] == {
        "LANGFUSE_PUBLIC_KEY": "db-public-key",
        "LANGFUSE_SECRET_KEY": "env-secret-key",
    }


@patch(
    "litellm.proxy.common_utils.callback_utils.CustomLogger.get_callback_env_vars",
    return_value=["LANGFUSE_SECRET_KEY"],
)
def test_process_callback_reports_none_when_absent_everywhere(mock_get_env_vars, monkeypatch):
    """A var set in neither the stored config nor the process env stays None."""
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    result = process_callback(
        _callback="langfuse",
        callback_type="success",
        environment_variables={},
    )

    assert result["variables"] == {"LANGFUSE_SECRET_KEY": None}


def test_process_otel_callback_returns_saved_background_service_span_toggle(monkeypatch):
    env_var: Final = "LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS"
    monkeypatch.setenv("LITELLM_SALT_KEY", "callback-boolean-test-salt")
    monkeypatch.setenv(env_var, "true")
    result = process_callback("otel", "success", {env_var: encrypt_value_helper("false")})

    assert isinstance(result["variables"], dict)
    assert result["variables"].get(env_var) == "false"


def test_process_otel_callback_reports_yaml_background_span_setting_over_env_and_db(monkeypatch):
    env_var: Final = "LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS"
    monkeypatch.setenv("LITELLM_SALT_KEY", "callback-boolean-test-salt")
    monkeypatch.setenv(env_var, "true")
    monkeypatch.setattr(litellm, "callback_settings", {"otel": {"emit_background_service_spans": False}})

    result = process_callback("otel", "success", {env_var: encrypt_value_helper("true")})

    assert isinstance(result["variables"], dict)
    assert result["variables"].get(env_var) == "false"


def test_normalize_callback_names_none_returns_empty_list():
    assert normalize_callback_names(None) == []
    assert normalize_callback_names([]) == []


def test_normalize_callback_names_lowercases_strings():
    assert normalize_callback_names(["SQS", "S3", "CUSTOM_CALLBACK"]) == [
        "sqs",
        "s3",
        "custom_callback",
    ]


def test_add_policy_to_applied_policies_header_uses_litellm_metadata_bucket():
    request_data = {
        "input_file_id": "file-abc123",
        "litellm_metadata": {},
    }

    add_policy_to_applied_policies_header(
        request_data=request_data, policy_name="global-baseline"
    )

    assert request_data["litellm_metadata"]["applied_policies"] == ["global-baseline"]
    assert "applied_policies" not in request_data.get("metadata", {})


def test_sanitize_openai_provider_metadata_strips_internal_tracking_fields():
    metadata = {
        "customer_id": "cust-123",
        "applied_policies": ["global-baseline"],
        "applied_guardrails": ["pii_blocker"],
        "_session_deployment_affinity_declined": "deployment-A",
        "note": 42,
    }

    sanitized = sanitize_openai_provider_metadata(metadata)

    assert sanitized == {"customer_id": "cust-123"}


def test_get_logging_caching_headers_merges_metadata_and_litellm_metadata():
    request_data = {
        "metadata": {"customer_id": "cust-123"},
        "litellm_metadata": {
            "applied_policies": ["global-baseline"],
            "applied_guardrails": ["pii_blocker"],
            "policy_sources": {"global-baseline": "team_default"},
        },
    }

    headers = get_logging_caching_headers(request_data)

    assert headers["x-litellm-applied-policies"] == "global-baseline"
    assert headers["x-litellm-applied-guardrails"] == "pii_blocker"
    assert headers["x-litellm-policy-sources"] == "global-baseline=team_default"


def _record(
    request_data: dict[str, object],
    scan_id: str | None,
    guardrail_name: str = "airs",
    provider: str = "panw_prisma_airs",
    stage: GuardrailEventHooks = GuardrailEventHooks.pre_call,
) -> None:
    add_guardrail_scan_id(
        request_data=request_data, scan_id=scan_id, guardrail_name=guardrail_name, provider=provider, stage=stage
    )


def test_add_guardrail_scan_id_dedupes_and_becomes_response_header():
    request_data = {"litellm_metadata": {}}

    _record(request_data, "scan-1")
    _record(request_data, "scan-1")
    _record(request_data, "scan-2")
    _record(request_data, None)

    assert request_data["litellm_metadata"]["guardrail_scan_ids"] == ("scan-1", "scan-2")
    assert get_logging_caching_headers(request_data)["x-litellm-guardrail-scan-id"] == "scan-1,scan-2"


def test_scan_metadata_header_maps_each_id_to_its_guardrail_stage_and_provider():
    request_data: Final[dict[str, object]] = {"litellm_metadata": {}}

    _record(
        request_data, "scan-1", guardrail_name="airs", provider="panw_prisma_airs", stage=GuardrailEventHooks.pre_call
    )
    _record(
        request_data, "mod-1", guardrail_name="mod", provider="openai_moderation", stage=GuardrailEventHooks.pre_call
    )
    _record(
        request_data, "scan-2", guardrail_name="airs", provider="panw_prisma_airs", stage=GuardrailEventHooks.post_call
    )
    _record(
        request_data, "scan-2", guardrail_name="airs", provider="panw_prisma_airs", stage=GuardrailEventHooks.post_call
    )
    _record(request_data, None, guardrail_name="mod", provider="openai_moderation", stage=GuardrailEventHooks.post_call)

    headers: Final = get_logging_caching_headers(request_data)
    assert headers is not None
    assert headers["x-litellm-guardrail-scan-id"] == "scan-1,mod-1,scan-2"
    assert json.loads(headers["x-litellm-guardrail-scan-metadata"]) == [
        {"guardrail": "airs", "stage": "pre_call", "provider": "panw_prisma_airs", "scan_id": "scan-1"},
        {"guardrail": "mod", "stage": "pre_call", "provider": "openai_moderation", "scan_id": "mod-1"},
        {"guardrail": "airs", "stage": "post_call", "provider": "panw_prisma_airs", "scan_id": "scan-2"},
    ]


def test_scan_metadata_keeps_same_id_reused_across_stages():
    request_data: Final[dict[str, object]] = {"metadata": {}}

    _record(request_data, "scan-1", stage=GuardrailEventHooks.pre_call)
    _record(request_data, "scan-1", stage=GuardrailEventHooks.post_call)

    headers: Final = get_logging_caching_headers(request_data)
    assert headers is not None
    assert headers["x-litellm-guardrail-scan-id"] == "scan-1"
    assert [entry["stage"] for entry in json.loads(headers["x-litellm-guardrail-scan-metadata"])] == [
        "pre_call",
        "post_call",
    ]


def test_scan_metadata_header_drops_trailing_entries_to_stay_within_length_limit():
    request_data: Final[dict[str, object]] = {"litellm_metadata": {}}
    scan_ids: Final = tuple(f"0f9c4b7e-3d2a-4c1b-9e8f-{index:012d}" for index in range(40))
    for scan_id in scan_ids:
        _record(request_data, scan_id, stage=GuardrailEventHooks.post_call)

    headers: Final = get_logging_caching_headers(request_data)
    assert headers is not None
    assert headers["x-litellm-guardrail-scan-id"] == ",".join(scan_ids)
    header: Final = headers["x-litellm-guardrail-scan-metadata"]
    assert len(header) <= MAX_GUARDRAIL_SCAN_METADATA_HEADER_LENGTH
    kept: Final = json.loads(header)
    assert 1 < len(kept) < len(scan_ids)
    assert [entry["scan_id"] for entry in kept] == list(scan_ids[: len(kept)])


def test_serialize_scan_metadata_header_keeps_exactly_the_entries_that_fit():
    entries: Final = ({"scan_id": "a"}, {"scan_id": "b"}, {"scan_id": "c"})
    two_entries: Final = '[{"scan_id":"a"},{"scan_id":"b"}]'

    assert _serialize_scan_metadata_header(entries, max_length=len(two_entries)) == two_entries
    assert _serialize_scan_metadata_header(entries, max_length=len(two_entries) - 1) == '[{"scan_id":"a"}]'
    assert _serialize_scan_metadata_header(entries, max_length=len(two_entries) + 1) == two_entries
    assert _serialize_scan_metadata_header(entries, max_length=1000) == json.dumps(entries, separators=(",", ":"))
    assert _serialize_scan_metadata_header(entries, max_length=5) is None
    assert _serialize_scan_metadata_header((), max_length=1000) is None


def test_scan_metadata_is_an_internal_metadata_key():
    assert sanitize_openai_provider_metadata({"guardrail_scan_metadata": "x", "keep": "y"}) == {"keep": "y"}


def test_get_logging_caching_headers_omits_scan_headers_without_scans():
    headers: Final = get_logging_caching_headers({"litellm_metadata": {}})
    assert headers is not None
    assert "x-litellm-guardrail-scan-id" not in headers
    assert "x-litellm-guardrail-scan-metadata" not in headers


def test_initialize_callbacks_on_proxy_instantiates_compression_interception(
    monkeypatch,
):
    dummy_callback = object()
    monkeypatch.setitem(
        sys.modules,
        "litellm.proxy.proxy_server",
        SimpleNamespace(prisma_client=None),
    )
    monkeypatch.setattr(
        "litellm.integrations.compression_interception.handler.CompressionInterceptionLogger.initialize_from_proxy_config",
        lambda litellm_settings, callback_specific_params: dummy_callback,
    )

    original_callbacks = (
        list(litellm.callbacks) if isinstance(litellm.callbacks, list) else []
    )
    litellm.callbacks = []
    try:
        initialize_callbacks_on_proxy(
            value=["compression_interception"],
            premium_user=False,
            config_file_path=".",
            litellm_settings={"compression_interception_params": {"enabled": True}},
            callback_specific_params={},
        )
        assert dummy_callback in litellm.callbacks
        assert "compression_interception" not in litellm.callbacks
    finally:
        litellm.callbacks = original_callbacks


# ---------------------------------------------------------------------------
# encrypt_callback_vars / decrypt_callback_vars
# ---------------------------------------------------------------------------


def _sample_metadata():
    return {
        "logging": [
            {
                "callback_name": "langfuse",
                "callback_type": "success_and_failure",
                "callback_vars": {
                    "langfuse_public_key": "pk-lf-public",
                    "langfuse_secret_key": "sk-lf-secret",
                    "langfuse_host": "https://cloud.langfuse.com",
                },
            }
        ],
        "callback_settings": {
            "callback_vars": {"langsmith_api_key": "ls-api-key"},
        },
        "tags": ["unrelated"],
    }


def _set_salt_key(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-salt-32-bytes-aaaaaaaaaaaaaa")


def test_encrypt_callback_vars_round_trip(monkeypatch):
    _set_salt_key(monkeypatch)
    original = _sample_metadata()
    encrypted = encrypt_callback_vars(original)

    enc_vars = encrypted["logging"][0]["callback_vars"]
    assert enc_vars["langfuse_secret_key"] != "sk-lf-secret"
    assert enc_vars["langfuse_public_key"] != "pk-lf-public"
    assert (
        encrypted["callback_settings"]["callback_vars"]["langsmith_api_key"]
        != "ls-api-key"
    )

    decrypted = decrypt_callback_vars(encrypted)
    assert (
        decrypted["logging"][0]["callback_vars"]
        == original["logging"][0]["callback_vars"]
    )
    assert (
        decrypted["callback_settings"]["callback_vars"]
        == original["callback_settings"]["callback_vars"]
    )


def test_encrypt_callback_vars_is_idempotent(monkeypatch):
    _set_salt_key(monkeypatch)
    once = encrypt_callback_vars(_sample_metadata())
    twice = encrypt_callback_vars(once)
    assert once == twice


def test_encrypt_callback_vars_does_not_mutate_input(monkeypatch):
    _set_salt_key(monkeypatch)
    original = _sample_metadata()
    snapshot = copy.deepcopy(original)
    encrypt_callback_vars(original)
    assert original == snapshot


def test_decrypt_callback_vars_passes_through_legacy_plaintext(monkeypatch):
    _set_salt_key(monkeypatch)
    plaintext = _sample_metadata()
    decrypted = decrypt_callback_vars(plaintext)
    # legacy rows decrypt-fail and fall through unchanged
    assert (
        decrypted["logging"][0]["callback_vars"]["langfuse_secret_key"]
        == "sk-lf-secret"
    )


def test_callback_vars_helpers_handle_edge_shapes(monkeypatch):
    _set_salt_key(monkeypatch)
    assert encrypt_callback_vars(None) is None
    assert encrypt_callback_vars({}) == {}
    assert decrypt_callback_vars(None) is None
    assert decrypt_callback_vars({}) == {}

    weird: Final = {"callback_settings": {"callback_vars": None}}
    assert encrypt_callback_vars(weird) == weird

    # empty/None callback_vars values stay as-is
    has_blanks = {
        "logging": [
            {
                "callback_vars": {
                    "langfuse_public_key": "",
                    "langfuse_secret_key": None,
                    "langfuse_host": "https://cloud.langfuse.com",
                }
            }
        ]
    }
    out = encrypt_callback_vars(has_blanks)
    cv = out["logging"][0]["callback_vars"]
    assert cv["langfuse_public_key"] == ""
    assert cv["langfuse_secret_key"] is None
    # langfuse_host is a routing field, not a credential — stays plain.
    assert cv["langfuse_host"] == "https://cloud.langfuse.com"


def test_encrypt_callback_vars_only_encrypts_credential_fields(monkeypatch):
    """Routing/identifier fields stay plaintext; credential fields encrypt."""
    _set_salt_key(monkeypatch)
    metadata = {
        "logging": [
            {
                "callback_vars": {
                    "langfuse_secret_key": "sk-real",
                    "langfuse_public_key": "pk-real",
                    "langfuse_host": "https://cloud.langfuse.com",
                    "langsmith_project": "my-proj",
                    "langsmith_base_url": "https://smith.example",
                    "gcs_path_service_account": "{json contents}",
                }
            }
        ]
    }
    cv = encrypt_callback_vars(metadata)["logging"][0]["callback_vars"]

    # Sensitive (key-name segments match SensitiveDataMasker patterns):
    assert cv["langfuse_secret_key"] != "sk-real"
    assert cv["langfuse_public_key"] != "pk-real"
    # Sensitive via the explicit gcs override:
    assert cv["gcs_path_service_account"] != "{json contents}"
    # Routing / identifiers stay plaintext:
    assert cv["langfuse_host"] == "https://cloud.langfuse.com"
    assert cv["langsmith_project"] == "my-proj"
    assert cv["langsmith_base_url"] == "https://smith.example"


def test_initialize_callbacks_on_proxy_lakera_ignores_non_dict_callback_settings(
    monkeypatch,
):
    """Regression: a non-dict value under callback_settings.lakera_prompt_injection
    must not crash initialize_callbacks_on_proxy.

    Forwarding callback_settings as callback_specific_params (so callbacks like
    DatadogCostManagementLogger receive their init params) exposes the lakera
    branch, which previously did lakeraAI_Moderation(**callback_specific_params[
    "lakera_prompt_injection"]) with no isinstance(dict) guard. For a config like
    {"lakera_prompt_injection": "x"} that is `**"x"` -> TypeError: argument after
    ** must be a mapping, not str. The branch now guards on isinstance(dict),
    matching the presidio / datadog_cost_management branches.
    """
    captured = {}

    class _DummyLakera:
        def __init__(self, **kwargs):
            captured["kwargs"] = kwargs

    # Inject a fake lakera_ai module so the branch's
    # `from ...lakera_ai import lakeraAI_Moderation` resolves to our stub without
    # importing the real module (which imports proxy_server symbols not present
    # under the stubbed proxy_server below).
    fake_lakera = ModuleType("litellm.proxy.guardrails.guardrail_hooks.lakera_ai")
    fake_lakera.lakeraAI_Moderation = _DummyLakera
    monkeypatch.setitem(
        sys.modules,
        "litellm.proxy.guardrails.guardrail_hooks.lakera_ai",
        fake_lakera,
    )
    monkeypatch.setitem(
        sys.modules,
        "litellm.proxy.proxy_server",
        SimpleNamespace(prisma_client=None),
    )

    original_callbacks = (
        list(litellm.callbacks) if isinstance(litellm.callbacks, list) else []
    )
    litellm.callbacks = []
    try:
        # A non-dict value must be ignored (init_params stays {}), not **-unpacked.
        initialize_callbacks_on_proxy(
            value=["lakera_prompt_injection"],
            premium_user=False,
            config_file_path=".",
            litellm_settings={},
            callback_specific_params={"lakera_prompt_injection": "any-string"},
        )
        assert captured["kwargs"] == {}
        assert any(isinstance(c, _DummyLakera) for c in litellm.callbacks)
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.parametrize("bad_root", [None, True])
def test_initialize_callbacks_on_proxy_non_dict_callback_specific_params_root(
    monkeypatch, bad_root
):
    """Regression: a blank `callback_settings:` key in YAML loads as None (and
    `callback_settings: true` as a bool); load_config forwards that value
    verbatim as callback_specific_params. Membership tests like
    `"compression_interception" in callback_specific_params` then raise
    TypeError and abort proxy startup. A non-dict root must be normalized to {}
    so the callback initializes with its defaults.
    """
    monkeypatch.setitem(
        sys.modules,
        "litellm.proxy.proxy_server",
        SimpleNamespace(prisma_client=None),
    )
    from litellm.integrations.compression_interception.handler import (
        CompressionInterceptionLogger,
    )

    original_callbacks = (
        list(litellm.callbacks) if isinstance(litellm.callbacks, list) else []
    )
    litellm.callbacks = []
    try:
        initialize_callbacks_on_proxy(
            value=["compression_interception"],
            premium_user=False,
            config_file_path=".",
            litellm_settings={},
            callback_specific_params=bad_root,
        )
        assert any(
            isinstance(c, CompressionInterceptionLogger) for c in litellm.callbacks
        )
    finally:
        litellm.callbacks = original_callbacks


def test_strip_callback_config_drops_credential_bearing_slots():
    """
    `logging` and `callback_settings` hold operator-configured integration
    credentials. Both must be dropped from the key/team metadata the proxy
    stamps into request metadata, while every other field survives untouched
    (`priority` is read back by the dynamic rate limiter, `guardrails` by the
    guardrail hooks).
    """
    metadata = {
        "logging": [
            {
                "callback_name": "langsmith",
                "callback_vars": {"langsmith_api_key": "litellm_enc::ciphertext"},
            }
        ],
        "callback_settings": {"callback_vars": {"langfuse_secret_key": "litellm_enc::other"}},
        "secret_manager_settings": {"vault_token": "vt-secret"},
        "priority": "high",
        "guardrails": ["presidio"],
        "langsmith_provisioning": {"api_key_id": "prov-1"},
    }

    stripped = strip_callback_config(metadata)

    assert "logging" not in stripped
    assert "callback_settings" not in stripped
    assert "secret_manager_settings" not in stripped
    assert stripped["priority"] == "high"
    assert stripped["guardrails"] == ["presidio"]
    assert stripped["langsmith_provisioning"] == {"api_key_id": "prov-1"}
    # the caller's dict (UserAPIKeyAuth.metadata) is shared state - never mutate it
    assert "logging" in metadata
    assert "callback_settings" in metadata


@pytest.mark.parametrize("value", [None, "not-a-dict", 42])
def test_strip_callback_config_passes_through_non_dicts(value):
    assert strip_callback_config(value) is value


# ---------------------------------------------------------------------------
# initialize_callbacks_on_proxy: dotted-path entries must resolve to something
# the request path can actually dispatch
# ---------------------------------------------------------------------------

_PROBE_MODULE_NAME = "custom_callback_probe"

_PROBE_MODULE_SOURCE = '''
from litellm.integrations.custom_logger import CustomLogger


class FloorMaxTokens(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        data["max_tokens"] = 16
        return data


class NotALogger:
    pass


def log_event_fn(kwargs, response_obj, start_time, end_time):
    return None


NOT_A_CALLBACK = "some-plain-string"

proxy_handler_instance = FloorMaxTokens()
second_proxy_handler_instance = FloorMaxTokens()
'''


@pytest.fixture
def probe_config_path(tmp_path):
    """Write a callback module next to a config.yaml, the layout get_instance_fn's file
    branch expects, and restore every global the load + dispatch path touches.

    ``ProxyLogging._callback_capabilities_cache`` is keyed on the id()s of the
    litellm.callbacks members, so an entry left behind here can be read back by an
    unrelated test whose (len, ids) signature happens to collide.
    """
    (tmp_path / f"{_PROBE_MODULE_NAME}.py").write_text(_PROBE_MODULE_SOURCE)

    original_callbacks = (
        list(litellm.callbacks) if isinstance(litellm.callbacks, list) else litellm.callbacks
    )
    litellm.callbacks = []
    ProxyLogging._callback_capabilities_cache.clear()
    try:
        yield str(tmp_path / "config.yaml")
    finally:
        litellm.callbacks = original_callbacks
        ProxyLogging._callback_capabilities_cache.clear()


def _load_callbacks(value, config_file_path):
    initialize_callbacks_on_proxy(
        value=value,
        premium_user=False,
        config_file_path=config_file_path,
        litellm_settings={},
        callback_specific_params={},
    )


def test_initialize_callbacks_on_proxy_rejects_class_valued_entry(probe_config_path):
    """A class path loads an object that fails the `isinstance(_callback, CustomLogger)`
    dispatch gate in ProxyLogging.pre_call_hook, so the proxy used to boot clean and
    silently never run the hook. Config load must fail instead."""
    entry = f"{_PROBE_MODULE_NAME}.FloorMaxTokens"

    with pytest.raises(ValueError, match='litellm_settings\\.callbacks entry') as exc_info:
        _load_callbacks([entry], probe_config_path)

    message = str(exc_info.value)
    assert entry in message
    assert "the class" in message
    assert "FloorMaxTokens" in message
    assert f"{_PROBE_MODULE_NAME}.proxy_handler_instance" in message
    assert litellm.callbacks == []


@pytest.mark.parametrize(
    "attribute, expected_fragment",
    [
        ("NotALogger", "the class"),
        ("NOT_A_CALLBACK", "str 'some-plain-string'"),
    ],
)
def test_initialize_callbacks_on_proxy_rejects_non_dispatchable_values(
    probe_config_path, attribute, expected_fragment
):
    entry = f"{_PROBE_MODULE_NAME}.{attribute}"

    with pytest.raises(ValueError, match='litellm_settings\\.callbacks entry') as exc_info:
        _load_callbacks([entry], probe_config_path)

    message = str(exc_info.value)
    assert entry in message
    assert expected_fragment in message
    assert litellm.callbacks == []


def test_initialize_callbacks_on_proxy_rejects_class_valued_non_list_value(probe_config_path):
    entry = f"{_PROBE_MODULE_NAME}.FloorMaxTokens"

    with pytest.raises(ValueError, match='litellm_settings\\.callbacks entry') as exc_info:
        _load_callbacks(entry, probe_config_path)

    assert entry in str(exc_info.value)


@pytest.mark.asyncio
async def test_initialize_callbacks_on_proxy_instance_entry_runs_pre_call_hook(probe_config_path):
    """Positive control: the supported shape must still load AND still run. Drives the
    real ProxyLogging.pre_call_hook, which is where a class-valued entry goes silent."""
    _load_callbacks([f"{_PROBE_MODULE_NAME}.proxy_handler_instance"], probe_config_path)

    assert len(litellm.callbacks) == 1
    assert isinstance(litellm.callbacks[0], CustomLogger)

    ProxyLogging._callback_capabilities_cache.clear()
    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
    data = await proxy_logging.pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-probe"),
        data={
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 1,
            "metadata": {},
        },
        call_type="acompletion",
    )

    assert data["max_tokens"] == 16


@pytest.fixture
def callback_execution_metrics(monkeypatch: pytest.MonkeyPatch) -> Iterator[PrometheusLogger]:
    """A real PrometheusLogger with the opt-in histogram, on a registry emptied before and after."""
    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # no public list
        REGISTRY.unregister(collector)
    monkeypatch.setattr(litellm, "prometheus_callback_execution_metrics", True)
    logger: Final = PrometheusLogger()
    yield logger
    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # no public list
        REGISTRY.unregister(collector)


def test_registration_names_leave_callback_deduplication_unchanged(
    probe_config_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names: Final = [
        f"{_PROBE_MODULE_NAME}.{name}" for name in ("proxy_handler_instance", "second_proxy_handler_instance")
    ]
    _load_callbacks(names, probe_config_path)
    loaded: Final = [callback for callback in litellm.callbacks if isinstance(callback, CustomLogger)]
    unnamed: Final = [type(callback)() for callback in loaded]

    def deduplicated(callbacks: list[CustomLogger]) -> int:  # mutable-ok: mirrors the manager's list input
        monkeypatch.setattr(litellm, "_async_success_callback", [])
        for callback in (*callbacks, *callbacks):
            litellm.logging_callback_manager.add_litellm_async_success_callback(callback)
        return len(litellm._async_success_callback)

    assert [callback_timing.registered_callback_name(callback) for callback in loaded] == names
    assert deduplicated(loaded) == deduplicated(unnamed)
    assert deduplicated([loaded[0], unnamed[0]]) == 1


def test_callback_execution_metric_honors_prometheus_metrics_config_label_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # no public list
        REGISTRY.unregister(collector)
    try:
        monkeypatch.setattr(litellm, "prometheus_callback_execution_metrics", True)
        monkeypatch.setattr(
            litellm,
            "prometheus_metrics_config",
            [
                {
                    "group": "callback_timing",
                    "metrics": ["litellm_callback_execution_seconds"],
                    "include_labels": ["callback_name", "hook"],
                }
            ],
        )
        logger: Final = PrometheusLogger()
        logger.observe_callback_execution("callbacks.mark", "async_pre_call_hook", "request_path", 0.02)

        assert (
            REGISTRY.get_sample_value(
                "litellm_callback_execution_seconds_count",
                {"callback_name": "callbacks.mark", "hook": "async_pre_call_hook"},
            )
            == 1.0
        )
    finally:
        for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # no public list
            REGISTRY.unregister(collector)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream", "guardrails_only", "expected"), ((False, False, 1), (True, False, None), (False, True, None))
)
async def test_pre_call_hook_records_live_non_streaming_chat_requests_once(
    callback_execution_metrics: PrometheusLogger,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    guardrails_only: bool,
    expected: int | None,
) -> None:
    class FlipStream(CustomLogger):
        enforces_request_content = True

        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            return {**data, "stream": not stream}

    class MarkRequest(CustomLogger):
        enforces_request_content = True

        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            return {**data, "ran_hook": True}

    hook: Final = MarkRequest()
    callback_timing.register_callback_name("callbacks.mark", hook)
    monkeypatch.setattr(litellm, "callbacks", [callback_execution_metrics, FlipStream(), hook])
    monkeypatch.setattr(ProxyLogging, "_callback_capabilities_cache", {})

    result: Final = await ProxyLogging(user_api_key_cache=DualCache()).pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-probe"),
        data={"model": "chat", "stream": stream},
        call_type="acompletion",
        guardrails_only=guardrails_only,
    )

    assert result["ran_hook"] is True
    assert result["stream"] is not stream
    assert (
        REGISTRY.get_sample_value(
            "litellm_callback_execution_seconds_count",
            {"callback_name": "callbacks.mark", "hook": "async_pre_call_hook", "execution_path": "request_path"},
        )
        == expected
    )


def test_initialize_callbacks_on_proxy_keeps_known_string_callback(probe_config_path):
    """Non-narrowing control: a known callback name never reaches get_instance_fn and
    stays a plain string in litellm.callbacks."""
    _load_callbacks(["langfuse"], probe_config_path)

    assert litellm.callbacks == ["langfuse"]


def test_initialize_callbacks_on_proxy_accepts_plain_function_callback(probe_config_path):
    """Non-narrowing control: litellm.callbacks is typed
    `Callable | <known name> | CustomLogger`, so a dotted path resolving to a plain
    function is a supported shape and must keep loading."""
    _load_callbacks([f"{_PROBE_MODULE_NAME}.log_event_fn"], probe_config_path)

    assert [getattr(cb, "__name__", None) for cb in litellm.callbacks] == ["log_event_fn"]


def test_initialize_callbacks_on_proxy_accepts_instance_non_list_value(probe_config_path):
    _load_callbacks(f"{_PROBE_MODULE_NAME}.proxy_handler_instance", probe_config_path)

    assert len(litellm.callbacks) == 1
    assert isinstance(litellm.callbacks[0], CustomLogger)


def test_initialize_callbacks_on_proxy_loads_a_non_str_path_that_supports_str_methods(probe_config_path: str) -> None:
    _load_callbacks(UserString(f"{_PROBE_MODULE_NAME}.proxy_handler_instance"), probe_config_path)

    assert len(litellm.callbacks) == 1
    assert isinstance(litellm.callbacks[0], CustomLogger)


@pytest.mark.parametrize("as_list", [False, True], ids=["string_value", "list_value"])
def test_initialize_callbacks_on_proxy_keeps_previously_registered_callbacks(probe_config_path: str, as_list: bool):
    entry: Final = f"{_PROBE_MODULE_NAME}.proxy_handler_instance"
    internal_callback: Final = PROXY_VirtualKeyModelMaxBudgetLimiter(dual_cache=DualCache())
    litellm.callbacks.append(internal_callback)

    _load_callbacks([entry] if as_list else entry, probe_config_path)

    assert litellm.callbacks[0] is internal_callback
    assert [type(cb).__name__ for cb in litellm.callbacks[1:]] == ["FloorMaxTokens"]


def _loaded_callback_names() -> tuple[str, ...]:
    return tuple(cb if isinstance(cb, str) else type(cb).__name__ for cb in litellm.callbacks)


@pytest.mark.parametrize(
    ("entry", "expected"),
    [("langsmith", ("langsmith",)), (f"{_PROBE_MODULE_NAME}.proxy_handler_instance", ("FloorMaxTokens",))],
    ids=["built_in_name", "custom_module_path"],
)
@pytest.mark.parametrize("as_list", [False, True], ids=["string_value", "list_value"])
def test_initialize_callbacks_on_proxy_loads_a_single_string_like_a_one_item_list(
    probe_config_path: str, entry: str, expected: tuple[str, ...], as_list: bool
):
    _load_callbacks([entry] if as_list else entry, probe_config_path)

    assert _loaded_callback_names() == expected


def _metrics_mounts() -> int:
    from starlette.routing import Mount

    from litellm.proxy.proxy_server import app

    return sum(1 for route in app.routes if isinstance(route, Mount) and route.path == "/metrics")


@pytest.mark.parametrize("value", ["prometheus", ["prometheus"]], ids=["string_value", "list_value"])
def test_initialize_callbacks_on_proxy_mounts_the_metrics_endpoint_for_prometheus(
    probe_config_path: str, monkeypatch: pytest.MonkeyPatch, value: str | list[str]
):
    from litellm.proxy.proxy_server import app

    monkeypatch.setattr(app.router, "routes", list(app.routes))
    mounts_before: Final = _metrics_mounts()

    _load_callbacks(value, probe_config_path)

    assert _metrics_mounts() == mounts_before + 1


@pytest.mark.parametrize("as_list", [False, True], ids=["string_value", "list_value"])
def test_initialize_callbacks_on_proxy_applies_its_settings_to_a_single_string_entry(
    probe_config_path: str, as_list: bool
):
    from litellm.proxy.guardrails.guardrail_hooks.presidio import OPTIONAL_PresidioPIIMasking

    initialize_callbacks_on_proxy(
        value=["presidio"] if as_list else "presidio",
        premium_user=False,
        config_file_path=probe_config_path,
        litellm_settings={"presidio_logging_only": True},
        callback_specific_params={
            "presidio": {
                "presidio_analyzer_api_base": "http://analyzer.test",
                "presidio_anonymizer_api_base": "http://anonymizer.test",
            }
        },
    )

    (presidio,) = litellm.callbacks
    assert isinstance(presidio, OPTIONAL_PresidioPIIMasking)
    assert presidio.event_hook == GuardrailEventHooks.logging_only
    assert presidio.presidio_analyzer_api_base == "http://analyzer.test/"


@pytest.mark.parametrize("as_list", [False, True], ids=["string_value", "list_value"])
def test_initialize_callbacks_on_proxy_loads_a_premium_only_single_string_entry_for_a_premium_user(
    probe_config_path: str, as_list: bool
):
    initialize_callbacks_on_proxy(
        value=["openai_moderations"] if as_list else "openai_moderations",
        premium_user=True,
        config_file_path=probe_config_path,
        litellm_settings={},
    )

    assert _loaded_callback_names() == ("ENTERPRISE_OpenAI_Moderation",)


def _credential(name: str, values: dict[str, object]) -> CredentialItem:
    return CredentialItem(credential_name=name, credential_values=values, credential_info={})


def test_key_logging_entries_merges_each_referenced_credential_under_its_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            _credential("space-a", {"arize_api_key": "key-a", "arize_space_id": "space-a", "api_base": "x"}),
            _credential("space-b", {"arize_api_key": "key-b", "arize_space_id": "space-b"}),
        ],
    )
    entries: Final = [
        {"callback_name": "langfuse", "callback_vars": {"langfuse_public_key": "pk"}},
        {"callback_name": "arize", "litellm_credential_name": "space-a", "callback_vars": {"arize_space_id": "own"}},
        {"callback_name": "arize", "litellm_credential_name": "space-b", "callback_vars": {}},
    ]

    resolved: Final = key_logging_entries({"logging": entries})

    assert resolved is not None
    assert [entry["callback_vars"] for entry in resolved] == [
        {"langfuse_public_key": "pk"},
        {"arize_api_key": "key-a", "arize_space_id": "own"},
        {"arize_api_key": "key-b", "arize_space_id": "space-b"},
    ]


@pytest.mark.parametrize(
    "credential_values",
    [{"api_key": "sk-model-key"}, {"arize_api_key": None}],
    ids=["model-credential", "null-values"],
)
def test_key_logging_entries_drops_an_entry_whose_credential_supplies_no_logging_values(
    monkeypatch: pytest.MonkeyPatch, credential_values: dict[str, object]
) -> None:
    monkeypatch.setattr(litellm, "credential_list", [_credential("model-only", credential_values)])
    kept: Final = {"callback_name": "langfuse", "callback_vars": {"langfuse_public_key": "pk"}}
    entries: Final = [
        kept,
        {"callback_name": "arize", "litellm_credential_name": "model-only", "callback_vars": {}},
    ]

    assert key_logging_entries({"logging": entries}) == (kept,)


def test_a_dropped_credential_reference_is_logged_as_an_error_so_key_health_reports_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(litellm, "credential_list", [])
    entry: Final = {"callback_name": "arize", "litellm_credential_name": "missing", "callback_vars": {}}

    with caplog.at_level(logging.WARNING):
        key_logging_entries({"logging": [entry]})

    assert [record.levelno for record in caplog.records if "missing" in record.getMessage()] == [logging.ERROR]


def test_key_logging_entries_drops_an_entry_whose_credential_is_not_defined(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "credential_list", [_credential("space-a", {"arize_api_key": "key-a"})])
    kept: Final = {"callback_name": "langfuse", "callback_vars": {"langfuse_public_key": "pk"}}
    entries: Final = [
        kept,
        {"callback_name": "arize", "litellm_credential_name": "missing", "callback_vars": {}},
    ]

    assert key_logging_entries({"logging": entries}) == (kept,)


@pytest.mark.parametrize(
    "logging_value",
    [
        pytest.param("abc", id="string"),
        pytest.param({"callback_name": "arize"}, id="object"),
        pytest.param(5, id="number"),
        pytest.param(["x"], id="list-with-string"),
        pytest.param([{"callback_name": "langfuse", "callback_vars": {}}, None], id="list-with-null"),
    ],
)
def test_key_logging_entries_skips_non_object_logging_with_a_warning(
    logging_value: object,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        entries: Final = key_logging_entries({"logging": logging_value})
    expected: Final = (
        (logging_value[0],) if isinstance(logging_value, list) and isinstance(logging_value[0], dict) else ()
    )
    assert entries == expected
    assert "Ignoring invalid metadata.logging" in caplog.text


def test_json_string_logging_is_encrypted_as_a_list_and_reads_like_list_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_salt_key(monkeypatch)
    original: Final = _sample_metadata()
    serialized: Final = {**original, "logging": json.dumps(original["logging"])}
    encrypted: Final = encrypt_callback_vars(serialized)
    assert isinstance(encrypted["logging"], list)
    assert encrypted["logging"][0]["callback_vars"]["langfuse_secret_key"].startswith("litellm_enc::")
    assert decrypt_callback_vars(encrypted) == original
    assert key_logging_entries(serialized) == tuple(original["logging"])
    assert serialized["logging"] == json.dumps(original["logging"])


@pytest.mark.parametrize("value", ["not json", '{"a":1}', '"text"', "null", "[null]", {"bad": 1}, [1]])
def test_invalid_logging_passes_through_encryption_but_is_rejected_by_write_validation(value: object) -> None:
    metadata: Final = {"logging": value}
    assert encrypt_callback_vars(metadata) == metadata
    assert decrypt_callback_vars(metadata) == metadata
    assert "metadata.logging must be a list of objects" in str(logging_metadata_config_error(metadata))


def test_encryption_preserves_malformed_siblings_and_encrypts_valid_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_salt_key(monkeypatch)
    original: Final = _sample_metadata()
    metadata: Final = {**original, "logging": [None, "bad", *original["logging"]]}
    encrypted: Final = encrypt_callback_vars(metadata)
    assert encrypted["logging"][:2] == [None, "bad"]
    assert encrypted["logging"][2]["callback_vars"]["langfuse_secret_key"].startswith("litellm_enc::")
    assert decrypt_callback_vars(encrypted) == metadata


@pytest.mark.parametrize("value", [[], "[]"])
def test_empty_logging_is_stored_as_an_empty_list(value: object) -> None:
    assert encrypt_callback_vars({"logging": value, "other": 1}) == {"logging": [], "other": 1}


@pytest.mark.parametrize("metadata", [{}, {"logging": ""}, {"logging": {}}, {"logging": None}])
def test_empty_logging_sentinels_are_preserved_without_validation_errors_or_warnings(
    metadata: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        assert logging_metadata_config_error(metadata) is None
        assert encrypt_callback_vars(metadata) == metadata
        assert key_logging_entries(metadata) == (() if metadata.get("logging") is not None else None)
    assert "Ignoring invalid metadata.logging" not in caplog.text


@pytest.mark.parametrize(
    ("logging_value", "expected"),
    [
        pytest.param("", (), id="empty-string"),
        pytest.param({}, (), id="empty-object"),
        pytest.param([], (), id="empty-list"),
        pytest.param([{"bad": 1}], ({"bad": 1},), id="object-with-unknown-fields"),
    ],
)
def test_key_logging_entries_passes_empty_and_object_entries_through(
    logging_value: object, expected: tuple[dict[str, object], ...]
) -> None:
    assert key_logging_entries({"logging": logging_value}) == expected


def test_key_logging_entries_leaves_an_entry_with_a_non_string_credential_name_as_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "credential_list", [_credential("5", {"arize_api_key": "k"})])
    entry: Final = {"callback_name": "arize", "litellm_credential_name": 5, "callback_vars": {}}

    assert key_logging_entries({"logging": [entry]}) == (entry,)
