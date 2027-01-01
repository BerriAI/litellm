"""Tests for litellm_core_utils.core_helpers module."""

import datetime
import json
import logging
import operator
import threading
from collections.abc import Callable, Container, Iterator, Mapping
from types import MappingProxyType, SimpleNamespace
from typing import Final

import httpx
import pytest
from openai.types.chat import ChatCompletionChunk

from litellm.constants import AGENT_ATTRIBUTION_METADATA_KEYS
from litellm.litellm_core_utils.core_helpers import (
    _FINISH_REASON_MAP,
    RESPONSE_COST_HEADER,
    KeywordArguments,
    bind_budget_reservation_to_callbacks,
    budget_reservation_from_metadata,
    callable_of,
    claude_subscription_usage,
    concatenated,
    dict_from_pairs,
    drop_params_env_flag,
    env_flag,
    filter_exceptions_from_params,
    filter_internal_params,
    float_of,
    get_litellm_metadata_from_kwargs,
    get_or_create_metadata_bucket,
    get_parent_otel_span_from_kwargs,
    get_provider_response_headers_from_hidden_params,
    get_spend_log_metadata_from_kwargs,
    int_of,
    iter_items,
    joined,
    json_contains,
    json_loaded,
    keyword_arguments,
    length_of,
    map_finish_reason,
    normalize_drop_params,
    only,
    preserve_upstream_non_openai_attributes,
    process_response_headers,
    provider_reported_usage_cost,
    qualify_agentic_followup_model,
    qualify_provider_stripped_model,
    reconstruct_model_name,
    redact_nested_match_and_regex_keys,
    safe_deep_copy,
    require_attributes,
    require_get,
    response_cost_in_hidden_params,
    set_item,
    set_provider_response_headers_in_hidden_params,
    spread,
    str_param,
    subscript,
    sum_of,
    unbind_budget_reservation_from_callbacks,
    unpackable_mapping,
    without,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import (
    Delta,
    ImageResponse,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    TranscriptionResponse,
)


@pytest.mark.parametrize("prefix", ("", "llm_provider-"))
@pytest.mark.parametrize(
    "signals, expected_overage",
    (
        ({"status": "allowed"}, False),
        ({"status": "allowed_warning", "overage-status": "allowed"}, False),
        ({"status": "rejected", "overage-status": "allowed"}, True),
        ({"status": "rejected", "overage-status": "allowed_warning"}, True),
        ({"status": "allowed", "overage-in-use": "true"}, True),
        ({"overage-in-use": "true"}, True),
        ({"status": "rejected", "overage-status": "rejected"}, False),
    ),
)
def test_claude_subscription_usage_reads_oauth_billing_signals(
    prefix: str, signals: dict[str, str], expected_overage: bool
) -> None:
    usage: Final = claude_subscription_usage(
        {
            "custom_llm_provider": "anthropic",
            "litellm_params": {"litellm_metadata": {"used_client_oauth_token": True}},
            "response_headers": {f"{prefix}anthropic-ratelimit-unified-{key}": value for key, value in signals.items()},
        }
    )
    assert usage == {
        "is_overage": expected_overage,
        "status": signals.get("status"),
        "overage_status": signals.get("overage-status"),
    }


@pytest.mark.parametrize(
    "provider, metadata, headers",
    (
        ("anthropic", {"used_client_oauth_token": True}, {}),
        ("anthropic", {"used_client_oauth_token": True}, {"anthropic-ratelimit-unified-status": 123}),
        ("anthropic", {}, {"anthropic-ratelimit-unified-status": "allowed"}),
        ("anthropic", {"used_client_oauth_token": False}, {"anthropic-ratelimit-unified-status": "allowed"}),
        ("bedrock", {"used_client_oauth_token": True}, {"anthropic-ratelimit-unified-status": "allowed"}),
    ),
)
def test_claude_subscription_usage_requires_oauth_anthropic_and_valid_headers(provider, metadata, headers) -> None:
    assert (
        claude_subscription_usage(
            {"custom_llm_provider": provider, "litellm_params": {"metadata": metadata}, "response_headers": headers}
        )
        is None
    )


def test_parent_otel_span_reads_dict_like_metadata_by_index():
    from typing import cast

    span = object()

    class Metadata:
        def __contains__(self, key: object) -> bool:
            return key == "litellm_parent_otel_span"

        def __getitem__(self, key: str) -> object:
            assert key == "litellm_parent_otel_span"
            return span

    result = get_parent_otel_span_from_kwargs({"metadata": cast(object, Metadata())})

    assert result is span


@pytest.mark.parametrize("header", ("request-id", "x-request-id", "llm_provider-request-id"))
def test_native_request_id_survives_stream_header_processing(header: str) -> None:
    processed: Final = process_response_headers(httpx.Headers({header: "req_native"}))

    assert processed["request-id"] == "req_native"
    assert processed[header if header.startswith("llm_provider-") else "llm_provider-" + header] == "req_native"


def test_preserve_upstream_non_openai_attributes_keeps_scalar_and_structured_values() -> None:
    original_chunk: Final = ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(content="hello"))],
        scalar_attribute="scalar",
        structured_attribute={"items": ["value"]},
    )
    model_response: Final = ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(content="hello"))])

    preserve_upstream_non_openai_attributes(model_response, original_chunk)

    assert model_response.scalar_attribute == "scalar"
    assert model_response.structured_attribute == {"items": ["value"]}


@pytest.mark.parametrize("last_extra_value", [9, {"nested": 9}], ids=["all_scalar", "one_structured"])
def test_preserve_upstream_non_openai_attributes_keeps_upstream_key_order(last_extra_value: object) -> None:
    extra_names: Final = ("zeta", "alpha", "mid", "beta", "omega", "delta", "kappa", "gamma", "theta", "iota")
    extras: Final = {
        **{f"extra_{name}": index for index, name in enumerate(extra_names[:-1])},
        f"extra_{extra_names[-1]}": last_extra_value,
    }
    original_chunk: Final = ChatCompletionChunk(
        id="chatcmpl-1",
        created=0,
        model="gpt-x",
        object="chat.completion.chunk",
        choices=[],
        service_tier="default",
        **extras,
    )
    model_response: Final = ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(content="hello"))])

    preserve_upstream_non_openai_attributes(model_response, original_chunk)

    serialized_keys: Final = tuple(json.loads(model_response.model_dump_json(exclude_none=True, exclude_unset=True)))
    assert serialized_keys[-len(extras) - 1 :] == ("service_tier", *extras)


class TestBudgetReservationBinding:
    """The request-end release skips a reservation a cost callback has claimed, so the claim
    must land on the one dict auth stamped, through whichever metadata field or auth object
    carries it, and a failed call must be able to hand it back."""

    @staticmethod
    def _reservation() -> dict:
        return {"reserved_cost": 0.5, "entries": [], "finalized": False, "callback_bound": False}

    @pytest.mark.parametrize("metadata_variable_name", ["metadata", "litellm_metadata"])
    def test_reservation_stamped_on_the_metadata_is_bound(self, metadata_variable_name: str):
        reservation = self._reservation()

        bind_budget_reservation_to_callbacks({metadata_variable_name: {"user_api_key_budget_reservation": reservation}})

        assert reservation["callback_bound"] is True

    def test_reservation_reachable_only_through_the_auth_object_is_bound(self):
        reservation = self._reservation()
        user_api_key_auth = UserAPIKeyAuth(token="hashed")
        user_api_key_auth.budget_reservation = reservation

        bind_budget_reservation_to_callbacks({"metadata": {"user_api_key_auth": user_api_key_auth}})

        assert reservation["callback_bound"] is True

    def test_reservation_reachable_only_through_a_dumped_auth_object_is_bound(self):
        reservation = self._reservation()

        bind_budget_reservation_to_callbacks({"metadata": {"user_api_key_auth": {"budget_reservation": reservation}}})

        assert reservation["callback_bound"] is True

    def test_unbind_hands_a_claimed_reservation_back(self):
        reservation = self._reservation()
        litellm_params = {"litellm_metadata": {"user_api_key_budget_reservation": reservation}}
        bind_budget_reservation_to_callbacks(litellm_params)

        unbind_budget_reservation_from_callbacks(litellm_params)

        assert reservation["callback_bound"] is False

    def test_request_without_a_reservation_binds_nothing(self):
        metadata = {"user_api_key_auth": UserAPIKeyAuth(token="hashed")}

        bind_budget_reservation_to_callbacks({"metadata": metadata, "litellm_metadata": None})

        assert budget_reservation_from_metadata(metadata) is None
        assert "user_api_key_budget_reservation" not in metadata


class TestGetOrCreateMetadataBucket:
    """The single owner every guardrail writer and reader shares, so the response
    header and the spend log can never disagree about which dict a record lives in."""

    def test_prefers_litellm_metadata_when_both_present(self):
        request_data = {"metadata": {"user_id": "caller"}, "litellm_metadata": {}}

        key, bucket = get_or_create_metadata_bucket(request_data)

        assert key == "litellm_metadata"
        assert bucket is request_data["litellm_metadata"]

    def test_uses_metadata_when_litellm_metadata_absent(self):
        request_data = {"metadata": {"user_id": "caller"}}

        key, bucket = get_or_create_metadata_bucket(request_data)

        assert key == "metadata"
        assert bucket is request_data["metadata"]

    def test_creates_the_bucket_in_place_when_missing(self):
        request_data: dict = {}

        key, bucket = get_or_create_metadata_bucket(request_data)

        assert key == "metadata"
        assert request_data["metadata"] is bucket
        bucket["k"] = "v"
        assert request_data["metadata"]["k"] == "v"

    def test_replaces_a_non_dict_bucket(self):
        request_data = {"litellm_metadata": None}

        key, bucket = get_or_create_metadata_bucket(request_data)

        assert key == "litellm_metadata"
        assert isinstance(request_data["litellm_metadata"], dict)
        assert bucket is request_data["litellm_metadata"]


def test_filter_internal_params_drops_only_the_mcp_handler_keys() -> None:
    rest_of_the_call: Final = {
        "api_key": "sk-test",
        "guardrails": ["default"],
        "metadata": {"team": "search"},
        "stream_chunk_size": 64,
        "temperature": 0.2,
    }

    filtered: Final = filter_internal_params(
        {
            **rest_of_the_call,
            "_skip_mcp_handler": True,
            "skip_mcp_handler": True,
            "mcp_handler_context": {"server": "docs"},
        }
    )

    assert filtered == rest_of_the_call


def test_filter_exceptions_from_params_keeps_none_only_when_asked() -> None:
    tool: Final = {"function": {"name": "file_ticket", "description": None, "parameters": {"enum": ["open", None]}}}
    params: Final = {
        "tools": [tool],
        "metadata": None,
        "leaked_error": ValueError("must not survive"),
        "leaked_callback": print,
        "nested": {"leaked_error": ValueError("must not survive"), "errors": [ValueError("must not survive"), None]},
    }

    kept: Final = filter_exceptions_from_params(params, keep_none=True)
    dropped: Final = filter_exceptions_from_params(params)

    assert kept == {"tools": [tool], "metadata": None, "nested": {"errors": [None]}}, (
        f"keep_none must keep every null while still removing exceptions and callables, got {kept!r}"
    )
    assert dropped == {
        "tools": [{"function": {"name": "file_ticket", "parameters": {"enum": ["open"]}}}],
        "nested": {"errors": []},
    }, f"callers that do not ask must keep dropping every null, got {dropped!r}"


def test_reconstruct_model_name_prefers_deployment_value():
    """Ensure deployment metadata wins when reconstructing the model name."""

    metadata = {"deployment": "vertex_ai/gemini-1.5-flash"}

    result = reconstruct_model_name(
        model_name="gemini-1.5-flash",
        custom_llm_provider="vertex_ai",
        metadata=metadata,
    )

    assert result == "vertex_ai/gemini-1.5-flash"


def test_reconstruct_model_name_adds_bedrock_prefix_when_missing():
    """Bedrock model names without prefixes should gain the provider prefix."""

    metadata = {}

    result = reconstruct_model_name(
        model_name="us.anthropic.claude-3-sonnet",
        custom_llm_provider="bedrock",
        metadata=metadata,
    )

    assert result == "bedrock/us.anthropic.claude-3-sonnet"


def test_reconstruct_model_name_returns_original_for_other_providers():
    """Non-Bedrock providers should not prepend anything."""

    metadata = {}

    result = reconstruct_model_name(
        model_name="claude-3-sonnet",
        custom_llm_provider="anthropic",
        metadata=metadata,
    )

    assert result == "claude-3-sonnet"


# ---------------------------------------------------------------------------
# map_finish_reason tests
# ---------------------------------------------------------------------------

VALID_OPENAI_FINISH_REASONS = {
    "stop",
    "length",
    "tool_calls",
    "function_call",
    "content_filter",
}


class TestMapFinishReasonAnthropic:
    @pytest.mark.parametrize(
        "provider_reason,expected",
        [
            ("stop_sequence", "stop"),
            ("end_turn", "stop"),
            ("max_tokens", "length"),
            ("tool_use", "tool_calls"),
            ("compaction", "length"),
            ("pause_turn", "length"),
            ("schema_enforcement_failed", "length"),
            ("model_context_window_exceeded", "length"),
            ("content_filtered", "content_filter"),
        ],
    )
    def test_anthropic_finish_reasons(self, provider_reason: str, expected: str) -> None:
        assert map_finish_reason(provider_reason) == expected

    def test_refusal(self):
        assert map_finish_reason("refusal") == "content_filter"


class TestMapFinishReasonGemini:
    @pytest.mark.parametrize(
        "gemini_reason,expected",
        [
            ("STOP", "stop"),
            ("MAX_TOKENS", "length"),
            ("SAFETY", "content_filter"),
            ("RECITATION", "content_filter"),
            ("FINISH_REASON_UNSPECIFIED", "stop"),
            ("MALFORMED_FUNCTION_CALL", "stop"),
            ("LANGUAGE", "content_filter"),
            ("OTHER", "content_filter"),
            ("BLOCKLIST", "content_filter"),
            ("PROHIBITED_CONTENT", "content_filter"),
            ("SPII", "content_filter"),
            ("IMAGE_SAFETY", "content_filter"),
            ("IMAGE_PROHIBITED_CONTENT", "content_filter"),
            ("TOO_MANY_TOOL_CALLS", "stop"),
            ("MALFORMED_RESPONSE", "stop"),
            ("NO_IMAGE", "content_filter"),
            ("IMAGE_RECITATION", "content_filter"),
            ("IMAGE_OTHER", "content_filter"),
            ("ESCALATION", "content_filter"),
            ("UNEXPECTED_TOOL_CALL", "stop"),
            ("MISSING_THOUGHT_SIGNATURE", "stop"),
            ("CONTINUATION", "length"),
        ],
    )
    def test_gemini_finish_reasons(self, gemini_reason, expected):
        assert map_finish_reason(gemini_reason) == expected


class TestMapFinishReasonCohere:
    def test_complete(self):
        assert map_finish_reason("COMPLETE") == "stop"

    def test_error_toxic(self):
        assert map_finish_reason("ERROR_TOXIC") == "content_filter"

    def test_error(self):
        assert map_finish_reason("ERROR") == "stop"

    def test_tool_call(self):
        assert map_finish_reason("TOOL_CALL") == "tool_calls"

    def test_stop_sequence(self):
        assert map_finish_reason("STOP_SEQUENCE") == "stop"


class TestMapFinishReasonHuggingFace:
    def test_eos_token(self):
        assert map_finish_reason("eos_token") == "stop"

    def test_eos(self):
        assert map_finish_reason("eos") == "stop"


class TestMapFinishReasonBedrock:
    def test_guardrail_intervened(self):
        assert map_finish_reason("guardrail_intervened") == "content_filter"


class TestMapFinishReasonZhipu:
    def test_network_error(self):
        assert map_finish_reason("network_error") == "stop"

    def test_sensitive(self):
        assert map_finish_reason("sensitive") == "content_filter"


class TestMapFinishReasonOpenAIPassthrough:
    @pytest.mark.parametrize("reason", ["stop", "length", "tool_calls", "function_call", "content_filter"])
    def test_openai_values_pass_through(self, reason):
        assert map_finish_reason(reason) == reason


class TestMapFinishReasonGenericError:
    def test_lowercase_error_is_explicitly_mapped(self):
        assert "error" in _FINISH_REASON_MAP
        assert map_finish_reason("error") == "stop"

    def test_lowercase_error_does_not_warn(self, mocker):
        warn = mocker.patch("litellm.litellm_core_utils.core_helpers.verbose_logger.warning")
        assert map_finish_reason("error") == "stop"
        warn.assert_not_called()


class TestMapFinishReasonUnknown:
    def test_unknown_value_defaults_to_stop(self):
        assert map_finish_reason("some_unknown_value") == "stop"

    def test_empty_string_defaults_to_stop(self):
        assert map_finish_reason("") == "stop"


class TestFinishReasonMapOutputsAreValid:
    def test_all_mapped_values_are_valid_openai_reasons(self):
        """Every value in _FINISH_REASON_MAP must be a valid OpenAI finish reason."""
        for provider_reason, openai_reason in _FINISH_REASON_MAP.items():
            assert openai_reason in VALID_OPENAI_FINISH_REASONS, (
                f"Mapped value '{openai_reason}' (from '{provider_reason}') is not a valid OpenAI finish reason"
            )


class TestRedactNestedMatchAndRegexKeys:
    def test_redacts_match_and_regex_recursively(self):
        payload = {
            "assessments": [
                {
                    "sensitiveInformationPolicy": {
                        "piiEntities": [{"type": "NAME", "match": "secret-name", "action": "BLOCKED"}]
                    },
                    "wordPolicy": {"customWords": [{"match": "badword", "action": "BLOCKED"}]},
                }
            ],
            "regex": "should-redact-key-named-regex",
        }
        out = redact_nested_match_and_regex_keys(payload)
        assert out["assessments"][0]["sensitiveInformationPolicy"]["piiEntities"][0]["match"] == "[REDACTED]"
        assert out["assessments"][0]["wordPolicy"]["customWords"][0]["match"] == ("[REDACTED]")
        assert out["regex"] == "[REDACTED]"
        assert payload["assessments"][0]["sensitiveInformationPolicy"]["piiEntities"][0]["match"] == "secret-name"

    def test_passes_through_none_and_str(self):
        assert redact_nested_match_and_regex_keys(None) is None
        assert redact_nested_match_and_regex_keys("plain") == "plain"

    def test_redacts_custom_keys_without_changing_default_keys(self):
        payload = {
            "keyword": "secret-keyword",
            "snippet": "secret-snippet",
            "match": "secret-match",
            "regex": "secret-regex",
            "nested": [{"keyword": "nested-keyword", "match": "nested-match"}],
        }

        custom_keys = redact_nested_match_and_regex_keys(payload, keys=("keyword", "snippet"))
        default_keys = redact_nested_match_and_regex_keys(payload)

        assert custom_keys["keyword"] == "[REDACTED]"
        assert custom_keys["snippet"] == "[REDACTED]"
        assert custom_keys["nested"][0]["keyword"] == "[REDACTED]"
        assert custom_keys["match"] == "secret-match"
        assert custom_keys["regex"] == "secret-regex"
        assert default_keys["match"] == "[REDACTED]"
        assert default_keys["regex"] == "[REDACTED]"
        assert default_keys["keyword"] == "secret-keyword"
        assert default_keys["snippet"] == "secret-snippet"


@pytest.mark.parametrize(
    "value, expected",
    [
        (True, True),
        (False, False),
        ("true", True),
        ("True", True),
        (" TRUE ", True),
        ("false", False),
        ("False", False),
        ("yes", True),
        ("off", False),
        ("1", True),
        (1, True),
        (0, False),
        (None, None),
        ("", None),
        ("os.environ/DROP_PARAMS", None),
        ("v2:gcm:not-a-flag", None),
        (2, None),
    ],
)
def test_normalize_drop_params(value, expected):
    assert normalize_drop_params(value) is expected


@pytest.mark.parametrize(
    "environ, expected",
    [
        ({}, False),
        ({"LITELLM_DROP_PARAMS": ""}, False),
        ({"LITELLM_DROP_PARAMS": "   "}, False),
        ({"LITELLM_DROP_PARAMS": "true"}, True),
        ({"LITELLM_DROP_PARAMS": " False "}, False),
        ({"LITELLM_DROP_PARAMS": "0"}, False),
        ({"LITELLM_BEST_EFFORT": "yes"}, True),
        ({"LITELLM_DROP_PARAMS": "false", "LITELLM_BEST_EFFORT": "true"}, False),
    ],
)
def test_drop_params_env_flag_reads_a_flag_without_a_warning(environ, expected, caplog):
    with caplog.at_level(logging.WARNING, logger="drop-params-test"):
        assert drop_params_env_flag(environ, logging.getLogger("drop-params-test")) is expected
    assert caplog.text == ""


@pytest.mark.parametrize("configured", ["temperature", "temperature,top_p", "enabled"])
def test_drop_params_env_flag_keeps_a_non_flag_value_on_with_a_warning(configured, caplog):
    with caplog.at_level(logging.WARNING, logger="drop-params-test"):
        assert drop_params_env_flag({"LITELLM_DROP_PARAMS": configured}, logging.getLogger("drop-params-test")) is True
    assert (
        f"LITELLM_DROP_PARAMS={configured!r} is not a flag value, treating it as on. Set it to true or false"
        in caplog.text
    )


@pytest.mark.parametrize(
    ("configured", "expected"),
    [("", False), ("false", False), ("False", False), ("0", False), ("no", False), ("true", True), (" 1 ", True)],
)
def test_env_flag_parses_modify_params_as_a_bool(configured: str, expected: bool, caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger="env-flag-test"):
        assert (
            env_flag({"LITELLM_MODIFY_PARAMS": configured}, "LITELLM_MODIFY_PARAMS", logging.getLogger("env-flag-test"))
            is expected
        )
    assert caplog.text == ""


def test_env_flag_treats_a_non_flag_value_as_on_with_a_warning(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger="env-flag-test"):
        assert (
            env_flag({"LITELLM_MODIFY_PARAMS": "enabled"}, "LITELLM_MODIFY_PARAMS", logging.getLogger("env-flag-test"))
            is True
        )
    assert "LITELLM_MODIFY_PARAMS='enabled' is not a flag value, treating it as on" in caplog.text


def test_env_flag_is_off_when_unset():
    assert env_flag({}, "LITELLM_MODIFY_PARAMS", logging.getLogger("env-flag-test")) is False


class TestIsExpectedClientError:
    def test_status_ranges(self):
        from litellm.litellm_core_utils.core_helpers import is_expected_client_error

        class WithStatusCode(Exception):
            def __init__(self, status_code):
                self.status_code = status_code

        class WithCode(Exception):
            def __init__(self, code):
                self.code = code

        assert is_expected_client_error(WithStatusCode(400)) is True
        assert is_expected_client_error(WithStatusCode(429)) is True
        assert is_expected_client_error(WithStatusCode(499)) is True
        assert is_expected_client_error(WithStatusCode(500)) is False
        assert is_expected_client_error(WithStatusCode(399)) is False
        assert is_expected_client_error(WithCode("403")) is True
        assert is_expected_client_error(WithCode("invalid_request_error")) is False
        assert is_expected_client_error(Exception("no status")) is False
        assert is_expected_client_error(None) is False

    def test_provider_originated_4xx_is_not_expected(self):
        """Regression for LIT-6163: a 4xx the provider returned is an upstream or
        deployment problem, so it keeps its traceback; only the proxy's own
        pre-call rejections (no llm_provider) are expected client errors."""
        from litellm.exceptions import AuthenticationError, RateLimitError
        from litellm.litellm_core_utils.core_helpers import is_expected_client_error
        from litellm.llms.anthropic.common_utils import AnthropicError
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        provider_auth_failure = AuthenticationError(
            message="AnthropicException - API key is invalid.", llm_provider="anthropic", model="claude-haiku-4-5"
        )
        assert is_expected_client_error(provider_auth_failure) is False

        provider_rate_limit = RateLimitError(message="rate limited upstream", llm_provider="openai", model="gpt-4o")
        assert is_expected_client_error(provider_rate_limit) is False

        unmapped_provider_failure = AnthropicError(status_code=401, message='{"type":"authentication_error"}')
        assert is_expected_client_error(unmapped_provider_failure) is False

        proxy_rate_limit = ProxyRateLimitError(
            detail={"error": "Max parallel requests reached"}, model="claude-haiku-4-5", llm_provider="anthropic"
        )
        assert proxy_rate_limit.llm_provider == "anthropic"
        assert is_expected_client_error(proxy_rate_limit) is True

        class RouterRejection(Exception):
            def __init__(self):
                self.status_code = 429
                self.llm_provider = ""

        assert is_expected_client_error(RouterRejection()) is True

    def test_budget_rejection_decorated_with_provider_is_expected(self):
        """The auth handler stamps the requested model's provider onto the proxy's
        own BudgetExceededError before logging it, which must not turn a key-over-budget
        429 into a provider error that keeps its traceback."""
        from litellm.exceptions import BudgetExceededError, RateLimitError, RateLimitErrorCategory
        from litellm.litellm_core_utils.core_helpers import is_expected_client_error

        over_budget = BudgetExceededError(current_cost=0.01, max_budget=0.0, llm_provider="anthropic")
        assert over_budget.llm_provider == "anthropic"
        assert is_expected_client_error(over_budget) is True

        litellm_limit = RateLimitError(
            message="key over rpm",
            llm_provider="anthropic",
            model="claude-haiku-4-5",
            category=RateLimitErrorCategory.LITELLM_RATE_LIMIT,
        )
        assert is_expected_client_error(litellm_limit) is True

        vendor_limit = RateLimitError(
            message="rate limited upstream",
            llm_provider="anthropic",
            model="claude-haiku-4-5",
            category=RateLimitErrorCategory.VENDOR_RATE_LIMIT,
        )
        assert is_expected_client_error(vendor_limit) is False


class TestProviderResponseHeadersInHiddenParams:
    def test_records_raw_headers_and_the_processed_additional_headers(self):
        response = ImageResponse()
        response._hidden_params = {"additional_headers": {RESPONSE_COST_HEADER: 0.04}}

        set_provider_response_headers_in_hidden_params(
            response, httpx.Headers({"X-Request-Id": "req_img", "x-ratelimit-remaining-requests": "41"})
        )

        assert response._hidden_params["headers"] == {
            "x-request-id": "req_img",
            "x-ratelimit-remaining-requests": "41",
        }
        additional_headers = response._hidden_params["additional_headers"]
        assert additional_headers["llm_provider-x-request-id"] == "req_img"
        assert additional_headers["x-ratelimit-remaining-requests"] == "41"
        assert additional_headers[RESPONSE_COST_HEADER] == 0.04

    def test_litellm_owned_additional_headers_win_over_provider_headers(self):
        response = TranscriptionResponse(text="hi")
        response._hidden_params = {"additional_headers": {"llm_provider-x-request-id": "kept"}}

        set_provider_response_headers_in_hidden_params(response, {"x-request-id": "provider"})

        assert response._hidden_params["additional_headers"]["llm_provider-x-request-id"] == "kept"
        assert response._hidden_params["headers"] == {"x-request-id": "provider"}

    def test_getter_returns_the_recorded_headers(self):
        response = ImageResponse()

        set_provider_response_headers_in_hidden_params(response, {"x-request-id": "req_img"})

        assert get_provider_response_headers_from_hidden_params(response) == {"x-request-id": "req_img"}

    @pytest.mark.parametrize(
        "hidden_params",
        [
            None,
            "headers",
            {"additional_headers": {}},
            {"headers": "x-request-id: req_img"},
            {"headers": {"x-request-id": 7}},
        ],
    )
    def test_getter_returns_none_without_a_string_header_mapping(self, hidden_params):
        response = ImageResponse()
        response._hidden_params = hidden_params

        assert get_provider_response_headers_from_hidden_params(response) is None

    def test_getter_returns_none_for_an_object_without_hidden_params(self):
        assert get_provider_response_headers_from_hidden_params(object()) is None

    def test_headers_never_leak_into_a_sibling_response(self):
        recorded = TranscriptionResponse()
        sibling = TranscriptionResponse()

        set_provider_response_headers_in_hidden_params(recorded, {"x-request-id": "req_stt"})

        assert get_provider_response_headers_from_hidden_params(sibling) is None
        assert "additional_headers" not in sibling._hidden_params


@pytest.mark.parametrize(
    "model,provider,expected",
    [
        ("mantle/anthropic.claude-sonnet-5", "bedrock", "bedrock/mantle/anthropic.claude-sonnet-5"),
        ("invoke/anthropic.claude-v2", "bedrock", "bedrock/invoke/anthropic.claude-v2"),
        ("openai/gpt-4o", "openrouter", "openrouter/openai/gpt-4o"),
        ("gpt-4o", "openai", "openai/gpt-4o"),
        ("claude-sonnet-4-5", "anthropic", "anthropic/claude-sonnet-4-5"),
    ],
)
def test_the_provider_prefix_is_restored(model: str, provider: str, expected: str) -> None:
    assert qualify_provider_stripped_model(model, provider) == expected


@pytest.mark.parametrize(
    "model,provider",
    [
        ("bedrock/mantle/anthropic.claude-sonnet-5", "bedrock"),
        ("openai/gpt-4o", "openai"),
        ("cohere/command-a-03-2025", "cohere_chat"),
        ("ai21/jamba-1.5-large", "ai21_chat"),
        ("anthropic/claude-2", "anthropic_text"),
    ],
)
def test_an_already_qualified_model_is_left_alone(model: str, provider: str) -> None:
    assert qualify_provider_stripped_model(model, provider) == model


def test_a_provider_that_only_shares_a_prefix_is_still_qualified() -> None:
    assert qualify_provider_stripped_model("openai_like/foo", "openai") == "openai/openai_like/foo"


def test_no_provider_leaves_the_model_untouched() -> None:
    assert qualify_provider_stripped_model("gpt-4o", "") == "gpt-4o"


def test_a_cross_provider_patched_model_is_dispatched_as_the_hook_asked() -> None:
    assert qualify_agentic_followup_model("anthropic/claude-sonnet-4-5", "gpt-4o", "openai") == (
        "anthropic/claude-sonnet-4-5"
    )


def test_a_bare_patched_model_takes_the_request_provider() -> None:
    assert qualify_agentic_followup_model("gpt-4o-mini", "gpt-4o", "openai") == "openai/gpt-4o-mini"


def test_a_sub_path_request_model_keeps_its_provider() -> None:
    assert qualify_agentic_followup_model(None, "mantle/anthropic.claude-sonnet-5", "bedrock") == (
        "bedrock/mantle/anthropic.claude-sonnet-5"
    )


def test_an_unpatched_ordinary_model_takes_the_request_provider() -> None:
    assert qualify_agentic_followup_model(None, "gpt-4o", "openai") == "openai/gpt-4o"


def test_a_patched_model_already_holding_the_request_provider_is_left_alone() -> None:
    assert qualify_agentic_followup_model("openai/gpt-4o", "gpt-4o", "openai") == "openai/gpt-4o"


@pytest.mark.parametrize("patched", ["", None])
def test_a_patch_without_a_model_falls_back_to_the_request_model(patched: str | None) -> None:
    assert qualify_agentic_followup_model(patched, "gpt-4o", "openai") == "openai/gpt-4o"


def test_a_patched_sub_path_model_still_takes_the_request_provider() -> None:
    assert qualify_agentic_followup_model("mantle/anthropic.claude-sonnet-5", "gpt-4o", "bedrock") == (
        "bedrock/mantle/anthropic.claude-sonnet-5"
    )


def test_a_patched_model_on_a_json_configured_provider_reaches_that_provider() -> None:
    assert qualify_agentic_followup_model("aihubmix/gpt-4o", "gpt-4o", "openai") == "aihubmix/gpt-4o"


def test_a_patch_echoing_the_request_model_keeps_the_request_provider() -> None:
    assert qualify_agentic_followup_model("openai/gpt-4o", "openai/gpt-4o", "openrouter") == (
        "openrouter/openai/gpt-4o"
    )


def test_spend_metadata_merge_survives_the_logging_thread_inserting_into_the_request_metadata() -> None:
    metadata: Final[dict[str, object]] = {}

    def logging_thread_records_hidden_params() -> None:
        metadata["hidden_params"] = {"response_cost": 0.1}

    class KeyCheckedWhileTheLoggingThreadRuns(str):
        def __contains__(self, key: str) -> bool:
            writer: Final = threading.Thread(target=logging_thread_records_hidden_params)
            writer.start()
            writer.join()
            return super().__contains__(key)

    metadata[KeyCheckedWhileTheLoggingThreadRuns("user_api_key_alias")] = "alias"
    metadata["user_api_key_hash"] = "hash"
    metadata["requester_ip_address"] = "10.0.0.1"
    litellm_metadata: Final[dict[str, object]] = {"user_api_key_alias": "stale", "model_group": "claude"}

    merged: Final = get_litellm_metadata_from_kwargs(
        {"litellm_params": {"metadata": metadata, "litellm_metadata": litellm_metadata}}
    )

    assert "hidden_params" in metadata
    assert merged == {"user_api_key_alias": "alias", "user_api_key_hash": "hash", "model_group": "claude"}


def test_spend_metadata_merge_reads_request_metadata_that_is_a_read_only_mapping() -> None:
    class ReadOnlyMetadata(Mapping[str, object]):
        def __init__(self, values: dict[str, object]) -> None:
            self._values: Final = values

        def __getitem__(self, key: str) -> object:
            return self._values[key]

        def __iter__(self) -> Iterator[str]:
            return iter(self._values)

        def __len__(self) -> int:
            return len(self._values)

    merged: Final = get_litellm_metadata_from_kwargs(
        {
            "litellm_params": {
                "metadata": ReadOnlyMetadata({"user_api_key_hash": "hash", "requester_ip_address": "10.0.0.1"}),
                "litellm_metadata": {"model_group": "claude"},
            }
        }
    )

    assert merged == {"user_api_key_hash": "hash", "model_group": "claude"}


class TestReceiveStampSurvivesASecondMetadataBucket:
    """A guardrail hook can plant ``litellm_metadata`` on a chat request after the proxy stamped
    ``litellm_received_at`` into ``metadata``. The resolved bucket must still carry the stamp, or
    ``x-litellm-overhead-duration-ms`` starts at the router call and hides every pre-call cost."""

    def test_receive_stamp_is_carried_into_litellm_metadata(self):
        received_at = datetime.datetime(2026, 10, 21, 5, 0, tzinfo=datetime.timezone.utc)
        kwargs = {
            "litellm_params": {
                "metadata": {"litellm_received_at": received_at, "user_api_key_user_id": "user-1"},
                "litellm_metadata": {"applied_guardrails": ["perf-pre"]},
            }
        }

        resolved = get_litellm_metadata_from_kwargs(kwargs)

        assert resolved is kwargs["litellm_params"]["litellm_metadata"]
        assert resolved["litellm_received_at"] is received_at
        assert resolved["user_api_key_user_id"] == "user-1"

    def test_litellm_metadata_keeps_its_own_receive_stamp(self):
        own = datetime.datetime(2026, 10, 21, 5, 0, tzinfo=datetime.timezone.utc)
        other = datetime.datetime(2026, 10, 21, 5, 1, tzinfo=datetime.timezone.utc)
        kwargs = {
            "litellm_params": {
                "metadata": {"litellm_received_at": other},
                "litellm_metadata": {"litellm_received_at": own},
            }
        }

        assert get_litellm_metadata_from_kwargs(kwargs)["litellm_received_at"] is own


@pytest.mark.parametrize(
    ("planted", "logged"),
    [
        ({"user_api_key_hash": "hash"}, {"team": "search"}),
        ({"user_api_key_hash": "hash", "spend_logs_metadata": {"team": "planted"}}, {"team": "planted"}),
    ],
)
def test_a_planted_litellm_metadata_keeps_the_callers_spend_logs_metadata(
    planted: dict[str, object], logged: dict[str, str]
) -> None:
    kwargs: Final = {
        "litellm_params": {
            "metadata": {
                "litellm_api_version": "1.0.0",
                "user_api_key_hash": "hash",
                "spend_logs_metadata": {"team": "search"},
            },
            "litellm_metadata": planted,
        }
    }

    assert get_spend_log_metadata_from_kwargs(kwargs)["spend_logs_metadata"] == logged


def test_carrying_spend_logs_metadata_leaves_the_planted_litellm_metadata_as_the_hook_set_it() -> None:
    planted: Final = {"user_api_key_hash": "hash", "applied_guardrails": ["pre"]}
    kwargs: Final = {
        "litellm_params": {
            "metadata": {
                "litellm_api_version": "1.0.0",
                "user_api_key_hash": "hash",
                "spend_logs_metadata": {"team": "search"},
            },
            "litellm_metadata": planted,
        }
    }

    assert get_spend_log_metadata_from_kwargs(kwargs)["spend_logs_metadata"] == {"team": "search"}
    assert planted == {"user_api_key_hash": "hash", "applied_guardrails": ["pre"]}


def test_a_planted_litellm_metadata_keeps_the_fields_the_proxy_filled() -> None:
    kwargs: Final = {
        "litellm_params": {
            "metadata": {
                "litellm_api_version": "1.0.0",
                "user_api_key_hash": "hash",
                "requester_ip_address": "10.0.0.1",
                "session_id": "session-1",
                "applied_guardrails": [],
            },
            "litellm_metadata": {"user_api_key_hash": "hash", "applied_guardrails": ["pre"]},
        }
    }

    spend_metadata: Final = get_spend_log_metadata_from_kwargs(kwargs)

    assert spend_metadata["requester_ip_address"] == "10.0.0.1"
    assert spend_metadata["session_id"] == "session-1"
    assert spend_metadata["applied_guardrails"] == ["pre"]


def test_a_callers_litellm_api_version_in_the_provider_body_metadata_never_reaches_the_spend_row() -> None:
    kwargs: Final = {
        "litellm_params": {
            "metadata": {
                "litellm_api_version": "forged",
                "user_api_key_hash": "hash",
                "spend_logs_metadata": {"team": "from-the-body"},
            },
            "litellm_metadata": {"litellm_api_version": "1.0.0", "user_api_key_hash": "hash"},
        }
    }

    assert "spend_logs_metadata" not in get_spend_log_metadata_from_kwargs(kwargs)


def test_a_provider_body_metadata_field_never_reaches_the_spend_row_metadata() -> None:
    kwargs: Final = {
        "litellm_params": {
            "metadata": {"user_api_key_hash": "hash", "spend_logs_metadata": {"team": "from-the-body"}},
            "litellm_metadata": {"user_api_key_hash": "hash"},
        }
    }

    assert "spend_logs_metadata" not in get_spend_log_metadata_from_kwargs(kwargs)


@pytest.mark.parametrize("reported", [float("nan"), float("inf"), {"total_cost": float("nan")}])
def test_a_non_finite_provider_reported_cost_counts_as_unreported(reported: object) -> None:
    assert provider_reported_usage_cost({"cost": reported}, "openrouter") is None
    assert provider_reported_usage_cost({"cost": {"total_cost": 0.25}}, "openrouter") == 0.25


@pytest.mark.parametrize("header_cost", [float("nan"), float("inf")])
def test_a_non_finite_response_cost_header_counts_as_unreported(header_cost: float) -> None:
    response: Final = ModelResponse()
    response._hidden_params = {"additional_headers": {RESPONSE_COST_HEADER: header_cost}}
    finite: Final = ModelResponse()
    finite._hidden_params = {"additional_headers": {RESPONSE_COST_HEADER: 0.25}}

    assert response_cost_in_hidden_params(response) is None
    assert response_cost_in_hidden_params(finite) == 0.25


def test_billed_usage_cost_bills_any_chat_upstream_without_its_own_reader() -> None:
    from types import SimpleNamespace

    from litellm.litellm_core_utils.core_helpers import billed_usage_cost
    from litellm.types.utils import ModelResponse, Usage

    usage = Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120, cost=0.037)
    chat = ModelResponse(usage=usage)
    assert billed_usage_cost(chat, "openai") == 0.037
    assert billed_usage_cost(chat, "openrouter") == 0.037
    assert billed_usage_cost(chat, "xai") is None
    assert billed_usage_cost(SimpleNamespace(usage=usage), "openai") == 0.037


def test_billed_usage_cost_keeps_the_upstream_charge_after_litellm_wrote_its_bill_into_usage_cost() -> None:
    from litellm.litellm_core_utils.core_helpers import billed_usage_cost, stamp_litellm_bill_on_usage
    from litellm.types.utils import ModelResponse, Usage

    reported = ModelResponse(usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120, cost=0.037))
    stamp_litellm_bill_on_usage(reported, reported.usage, 0.0407)
    stamp_litellm_bill_on_usage(reported, reported.usage, 0.0407)
    assert reported.usage.cost == 0.0407
    assert reported._hidden_params["response_cost"] == 0.0407
    assert billed_usage_cost(reported, "openai") == 0.037

    unreported = ModelResponse(usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120))
    stamp_litellm_bill_on_usage(unreported, unreported.usage, 0.0015)
    assert unreported.usage.cost == 0.0015
    assert billed_usage_cost(unreported, "openai") is None


def test_subscript_reads_keys_and_indexes_and_rejects_values_without_item_access() -> None:
    assert subscript({"role": "user"}, "role") == "user"
    assert subscript(["system", "user"], 1) == "user"
    with pytest.raises(TypeError, match="'int' object is not subscriptable"):
        subscript(5, "role")


class _IterOnly:
    def __iter__(self) -> Iterator[object]:
        return iter(("error",))


class _GetItemOnly:
    def __getitem__(self, index: int) -> object:
        return ("error",)[index]


@pytest.mark.parametrize(
    "value",
    [{"error": 1}, {"data": 1}, ["error"], "an error", "", _IterOnly(), _GetItemOnly()],
)
def test_json_contains_answers_what_the_in_operator_answers(value: Container[object]) -> None:
    assert json_contains(value, "error") is ("error" in value)


@pytest.mark.parametrize("value", [5, 1.5, None, True, object()])
def test_json_contains_raises_the_in_operators_own_error(value: Container[object]) -> None:
    with pytest.raises(TypeError) as native:
        _ = "error" in value
    with pytest.raises(TypeError) as ours:
        json_contains(value, "error")
    assert str(ours.value) == str(native.value)


_DATE: Final = datetime.date(2024, 1, 1)
_MAPPING: Final = {"a": 1}


def _outcome(operation: Callable[[], object]) -> tuple[object, ...]:
    try:
        returned: Final = operation()
    except Exception as error:
        return ("raised", type(error), str(error), getattr(error, "__notes__", None), getattr(error, "name", None))
    return ("returned", type(returned), returned)


def _spread_by_star(value: object) -> object:
    return (*value,)  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]  # the builtin under test


def _unpacked_by_double_star(value: object) -> object:
    return {**value}  # pyright: ignore[reportGeneralTypeIssues, reportUnknownVariableType]  # the builtin under test


def _called(value: object) -> object:
    return value()  # pyright: ignore[reportCallIssue]  # the builtin under test


def _called_with_unpacked(value: object, target: Callable[..., object]) -> object:
    return target(**value)  # pyright: ignore[reportCallIssue, reportUnknownVariableType]  # the builtin under test


def _dict_of(value: object) -> object:
    return dict[object, object](value)  # pyright: ignore[reportCallIssue, reportArgumentType]  # the builtin under test


def _iterated_by_helper(value: object) -> object:
    return tuple(iter_items(value))


def _required_keys(value: object) -> object:
    return require_attributes(value, KeywordArguments, "keys")


@pytest.mark.parametrize(
    ("ours", "builtin", "arguments"),
    [
        pytest.param(int_of, int, ("12",), id="int_of-str"),
        pytest.param(int_of, int, (3.9,), id="int_of-float"),
        pytest.param(int_of, int, (b"7",), id="int_of-bytes"),
        pytest.param(int_of, int, (True,), id="int_of-bool"),
        pytest.param(int_of, int, (_DATE,), id="int_of-date"),
        pytest.param(int_of, int, (None,), id="int_of-none"),
        pytest.param(int_of, int, ("x",), id="int_of-not-a-number"),
        pytest.param(float_of, float, ("1.5",), id="float_of-str"),
        pytest.param(float_of, float, (2,), id="float_of-int"),
        pytest.param(float_of, float, (_DATE,), id="float_of-date"),
        pytest.param(float_of, float, (None,), id="float_of-none"),
        pytest.param(float_of, float, ("x",), id="float_of-not-a-number"),
        pytest.param(length_of, len, ([1, 2],), id="length_of-list"),
        pytest.param(length_of, len, ("abc",), id="length_of-str"),
        pytest.param(length_of, len, (_DATE,), id="length_of-date"),
        pytest.param(length_of, len, (5,), id="length_of-int"),
        pytest.param(joined, str.join, (", ", ["a", "b"]), id="joined-list"),
        pytest.param(joined, str.join, (", ", "ab"), id="joined-str"),
        pytest.param(joined, str.join, (", ", _DATE), id="joined-date"),
        pytest.param(joined, str.join, (", ", ["a", _DATE]), id="joined-date-item"),
        pytest.param(json_loaded, json.loads, ('{"a": 1}',), id="json_loaded-str"),
        pytest.param(json_loaded, json.loads, (b"[1]",), id="json_loaded-bytes"),
        pytest.param(json_loaded, json.loads, (_DATE,), id="json_loaded-date"),
        pytest.param(json_loaded, json.loads, ("{",), id="json_loaded-malformed"),
        pytest.param(set_item, operator.setitem, (_DATE, "key", "value"), id="set_item-date"),
        pytest.param(set_item, operator.setitem, ((), "key", "value"), id="set_item-tuple"),
        pytest.param(set_item, operator.setitem, (list[object](), "key", "value"), id="set_item-list-with-a-str-key"),
        pytest.param(sum_of, operator.add, (1, 2), id="sum_of-int"),
        pytest.param(sum_of, operator.add, ("a", "b"), id="sum_of-str"),
        pytest.param(sum_of, operator.add, (_DATE, 1), id="sum_of-date-left"),
        pytest.param(sum_of, operator.add, (1, _DATE), id="sum_of-date-right"),
        pytest.param(concatenated, operator.add, ("a", "b"), id="concatenated-str"),
        pytest.param(concatenated, operator.add, ("a", _DATE), id="concatenated-date"),
        pytest.param(concatenated, operator.add, ("a", 1), id="concatenated-int"),
        pytest.param(spread, _spread_by_star, ([1, 2],), id="spread-list"),
        pytest.param(spread, _spread_by_star, ("ab",), id="spread-str"),
        pytest.param(spread, _spread_by_star, (_DATE,), id="spread-date"),
        pytest.param(spread, _spread_by_star, (None,), id="spread-none"),
        pytest.param(callable_of, _called, (_DATE,), id="callable_of-date"),
        pytest.param(keyword_arguments, _called_with_unpacked, (_DATE, dict), id="keyword_arguments-date"),
        pytest.param(keyword_arguments, _called_with_unpacked, ([("a", 1)], dict), id="keyword_arguments-pairs"),
        pytest.param(unpackable_mapping, _unpacked_by_double_star, (_DATE,), id="unpackable_mapping-date"),
        pytest.param(unpackable_mapping, _unpacked_by_double_star, ([("a", 1)],), id="unpackable_mapping-pairs"),
        pytest.param(_iterated_by_helper, tuple, ([1, 2],), id="iter_items-list"),
        pytest.param(_iterated_by_helper, tuple, ("ab",), id="iter_items-str"),
        pytest.param(_iterated_by_helper, tuple, (_DATE,), id="iter_items-date"),
        pytest.param(_iterated_by_helper, tuple, (5,), id="iter_items-int"),
        pytest.param(subscript, operator.getitem, ({"a": 1}, "a"), id="subscript-key"),
        pytest.param(subscript, operator.getitem, ("abc", slice(None, 2)), id="subscript-slice"),
        pytest.param(subscript, operator.getitem, (_DATE, "a"), id="subscript-date"),
        pytest.param(subscript, operator.getitem, (dict[str, object](), "missing"), id="subscript-missing-key"),
        pytest.param(json_contains, operator.contains, (_DATE, "a"), id="json_contains-date"),
        pytest.param(_required_keys, operator.attrgetter("keys"), (_DATE,), id="require_attributes-date"),
        pytest.param(require_get, operator.attrgetter("get"), (_DATE,), id="require_get-date"),
        pytest.param(require_get, operator.attrgetter("get"), (list[object](),), id="require_get-list"),
    ],
)
def test_helper_returns_or_raises_exactly_what_the_builtin_operation_does(
    ours: Callable[..., object], builtin: Callable[..., object], arguments: tuple[object, ...]
) -> None:
    assert _outcome(lambda: ours(*arguments)) == _outcome(lambda: builtin(*arguments))


def test_set_item_assigns_the_key_in_place() -> None:
    container: Final[dict[str, object]] = {"kept": 1}

    set_item(container, "key", "value")

    assert container == {"kept": 1, "key": "value"}


def _keyword_arguments_for_a_dict(value: object) -> object:
    return keyword_arguments(value, dict[str, object])


class _ServesEveryAttribute:
    def __getattr__(self, name: str) -> object:
        return name


@pytest.mark.parametrize(
    "narrow",
    [
        pytest.param(_required_keys, id="require_attributes"),
        pytest.param(_keyword_arguments_for_a_dict, id="keyword_arguments"),
        pytest.param(unpackable_mapping, id="unpackable_mapping"),
        pytest.param(require_get, id="require_get"),
    ],
)
@pytest.mark.parametrize("value", [_MAPPING, _ServesEveryAttribute()], ids=["dict", "served-by-getattr"])
def test_narrowing_helpers_return_a_value_that_has_the_attributes_unchanged(
    narrow: Callable[[object], object], value: object
) -> None:
    assert narrow(value) is value


def test_callable_of_returns_a_callable_unchanged() -> None:
    assert callable_of(len) is len


class _AnswersEveryOtherLookup:
    def __init__(self) -> None:
        self.lookups = 0

    def __getattr__(self, name: str) -> object:
        self.lookups += 1
        if self.lookups % 2:
            raise AttributeError(name)
        return name


def test_require_attributes_raises_instead_of_retrying_when_an_attribute_answers_only_every_other_lookup() -> None:
    flickering: Final = _AnswersEveryOtherLookup()

    with pytest.raises(AttributeError):
        _required_keys(flickering)

    assert flickering.lookups == 2


@pytest.mark.parametrize("value", [_DATE, [("a", 1)], None], ids=["date", "pairs", "none"])
def test_keyword_arguments_never_calls_the_target_with_a_value_that_is_not_a_mapping(value: object) -> None:
    calls: Final[list[object]] = []

    with pytest.raises(TypeError, match=r"argument after \*\* must be a mapping"):
        keyword_arguments(value, calls.append)

    assert calls == []


@pytest.mark.parametrize(
    "value",
    [
        pytest.param({"ab": 1}, id="dict-with-a-two-letter-key"),
        pytest.param(MappingProxyType({"a": 1}), id="mappingproxy"),
        pytest.param([("a", 1), ("b", 2)], id="list-of-pairs"),
        pytest.param(["ab"], id="two-letter-string-element"),
        pytest.param([("a", "b", "c")], id="element-of-the-wrong-length"),
        pytest.param([_DATE], id="element-that-cannot-be-iterated"),
        pytest.param(_DATE, id="date"),
        pytest.param(5, id="int"),
    ],
)
def test_dict_from_pairs_builds_or_rejects_exactly_what_dict_does(value: object) -> None:
    assert _outcome(lambda: dict_from_pairs(value)) == _outcome(lambda: _dict_of(value))


def test_without_drops_the_named_keys_and_keeps_the_rest_in_order() -> None:
    source: Final = {"a": 1, "b": 2, "c": 3, "d": 4}

    assert list(without(source, "b", "d").items()) == [("a", 1), ("c", 3)]
    assert without(source, "missing") == source
    assert without(source) == source


def test_without_returns_a_new_dict_and_leaves_the_source_unchanged() -> None:
    source: Final = {"a": 1, "b": 2}

    result: Final = without(source, "a")
    result["c"] = 3

    assert source == {"a": 1, "b": 2}
    assert result == {"b": 2, "c": 3}


def test_only_keeps_the_named_keys_in_order_and_leaves_the_source_unchanged() -> None:
    source: Final = {"a": 1, "b": 2, "c": 3, "d": 4}

    result: Final = only(source, "d", "b", "missing")
    result["e"] = 5

    assert list(result.items()) == [("b", 2), ("d", 4), ("e", 5)]
    assert only(source) == {}
    assert source == {"a": 1, "b": 2, "c": 3, "d": 4}


def test_str_param_returns_a_declared_string_field_of_the_params_model() -> None:
    from litellm.types.router import GenericLiteLLMParams

    assert str_param(GenericLiteLLMParams(api_base="https://example.test"), "api_base") == "https://example.test"


def test_str_param_returns_the_same_admin_secret_reference_object() -> None:
    from litellm.types.router import GenericLiteLLMParams
    from litellm.types.utils import AdminApiKeySecretReference

    reference: Final = AdminApiKeySecretReference("oidc/google/aud", frozenset({"https://example.test"}))

    assert str_param(GenericLiteLLMParams(api_key=reference), "api_key") is reference


def test_str_param_is_none_for_an_absent_undeclared_key_and_an_unset_field() -> None:
    from litellm.types.router import GenericLiteLLMParams

    params: Final = GenericLiteLLMParams()

    assert str_param(params, "not_a_field") is None
    assert str_param(params, "api_key") is None
    assert str_param({}, "api_key") is None


def test_str_param_reads_an_undeclared_extra_key() -> None:
    from litellm.types.router import GenericLiteLLMParams

    params: Final = GenericLiteLLMParams(**{"not_a_declared_field": "extra-value"})

    assert "not_a_declared_field" not in GenericLiteLLMParams.model_fields
    assert str_param(params, "not_a_declared_field") == "extra-value"


@pytest.mark.parametrize("wrong", [123, True, b"sk-bytes", ["sk-list"], {"key": "sk"}])
def test_str_param_is_none_for_a_value_that_is_not_a_string(wrong: object) -> None:
    assert str_param({"api_key": wrong}, "api_key") is None


def test_str_param_reads_a_plain_dict_receiver() -> None:
    assert str_param({"api_key": "sk-dict"}, "api_key") == "sk-dict"
    assert str_param({"api_key": ""}, "api_key") == ""


class TestAgentAttributionSurvivesASecondMetadataBucket:
    _STAMPED: Final = MappingProxyType(
        {
            "user_api_key_auth": "auth",
            "agent_id": "invoice-bot",
            "actor_agent_id": "invoice-bot",
            "target_agent_id": None,
            "billing_agent_id": "invoice-bot",
            "agent_execution_mode": "delegated",
            "verified_human_user_id": "maria",
            "agent_actor_chain": "wlp1agent,0oa1service",
        }
    )

    def _resolve(self, metadata: Mapping[str, object], litellm_metadata: Mapping[str, object]) -> Mapping[str, object]:
        return get_litellm_metadata_from_kwargs(
            {"litellm_params": {"metadata": dict(metadata), "litellm_metadata": dict(litellm_metadata)}}
        )

    def test_hook_bucket_gets_every_agent_field_the_proxy_stamped(self) -> None:
        resolved: Final = self._resolve(self._STAMPED, {"_panw_pre_call_scanned_c1": True})

        assert {key: resolved[key] for key in AGENT_ATTRIBUTION_METADATA_KEYS} == {
            "agent_id": "invoice-bot",
            "actor_agent_id": "invoice-bot",
            "target_agent_id": None,
            "billing_agent_id": "invoice-bot",
            "agent_execution_mode": "delegated",
            "verified_human_user_id": "maria",
            "agent_actor_chain": "wlp1agent,0oa1service",
        }

    def test_agent_field_already_in_litellm_metadata_is_kept(self) -> None:
        resolved: Final = self._resolve(self._STAMPED, {"billing_agent_id": "router-bot", "agent_id": None})

        assert resolved["billing_agent_id"] == "router-bot"
        assert resolved["agent_id"] is None

    def test_caller_metadata_without_the_proxy_stamp_fills_nothing(self) -> None:
        caller: Final = {"billing_agent_id": "other-bot", "agent_id": "other-bot", "agent_execution_mode": "x"}

        resolved: Final = self._resolve(caller, {"user_api_key_auth": "auth", "model_group": "gpt"})

        assert resolved == {"user_api_key_auth": "auth", "model_group": "gpt"}

    def test_caller_agent_label_is_not_carried_when_no_agent_was_authenticated(self) -> None:
        stamped: Final = {**self._STAMPED, "agent_id": "other-bot", "billing_agent_id": None, "actor_agent_id": None}

        resolved: Final = self._resolve(stamped, {"_panw_pre_call_scanned_c6": True})

        assert "agent_id" not in resolved
        assert resolved.get("billing_agent_id") is None

    def test_absent_actor_chain_stays_absent(self) -> None:
        stamped: Final = {key: value for key, value in self._STAMPED.items() if key != "agent_actor_chain"}

        resolved: Final = self._resolve(stamped, {"_panw_pre_call_scanned_c2": True})

        assert "agent_actor_chain" not in resolved


@pytest.mark.parametrize(
    "buckets",
    (("metadata",), ("litellm_metadata",), ("metadata", "litellm_metadata")),
)
def test_safe_deep_copy_keeps_each_metadata_bucket_s_own_otel_span(buckets: tuple[str, ...]) -> None:
    spans: Final = {bucket: threading.Lock() for bucket in buckets}
    data: Final = {bucket: {"litellm_parent_otel_span": span, "tags": ["a"]} for bucket, span in spans.items()}

    copied: Final = safe_deep_copy(data)

    for bucket, span in spans.items():
        assert copied[bucket]["litellm_parent_otel_span"] is span, f"the copy of {bucket} lost its span"
        assert data[bucket]["litellm_parent_otel_span"] is span, f"the caller's {bucket} lost its span"
        assert copied[bucket]["tags"] == ["a"]
        assert copied[bucket]["tags"] is not data[bucket]["tags"], f"the copy of {bucket} shares the caller's tags"


def test_safe_deep_copy_keeps_the_otel_span_when_both_buckets_are_the_same_dict() -> None:
    span: Final = threading.Lock()
    shared: Final = {"litellm_parent_otel_span": span}
    data: Final = {"metadata": shared, "litellm_metadata": shared}

    copied: Final = safe_deep_copy(data)

    assert copied["metadata"]["litellm_parent_otel_span"] is span
    assert copied["litellm_metadata"]["litellm_parent_otel_span"] is span
    assert shared == {"litellm_parent_otel_span": span}


def test_safe_deep_copy_leaves_the_otel_span_on_the_caller_s_metadata_while_it_copies() -> None:
    span: Final = threading.Lock()
    seen_during_copy: Final[list[object]] = []  # mutable-ok: filled by the probe while the copy runs
    metadata: Final[dict[str, object]] = {"litellm_parent_otel_span": span}  # mutable-ok: the caller's own metadata

    class _Probe:
        def __deepcopy__(self, memo: dict[int, object]) -> "_Probe":  # mutable-ok: deepcopy's own memo
            seen_during_copy.append(metadata.get("litellm_parent_otel_span"))
            return self

    metadata["probe"] = _Probe()

    copied: Final = safe_deep_copy({"metadata": metadata})

    assert seen_during_copy == [span]
    assert copied["metadata"]["litellm_parent_otel_span"] is span


def test_safe_deep_copy_keeps_the_caller_s_bucket_when_another_value_in_it_cannot_be_copied() -> None:
    span: Final = threading.Lock()
    bucket: Final = {"litellm_parent_otel_span": span, "user_api_key_auth": SimpleNamespace(parent_otel_span=span)}

    copied: Final = safe_deep_copy({"litellm_metadata": bucket})

    assert copied["litellm_metadata"] is bucket
    assert bucket["litellm_parent_otel_span"] is span


def test_safe_deep_copy_leaves_a_missing_otel_span_missing() -> None:
    data: Final = {"metadata": {"litellm_parent_otel_span": None}}

    copied: Final = safe_deep_copy(data)

    assert copied == {"metadata": {"litellm_parent_otel_span": None}}
    assert data == {"metadata": {"litellm_parent_otel_span": None}}


@pytest.mark.parametrize("bucket", ("metadata", "litellm_metadata"))
def test_safe_deep_copy_copies_a_request_whose_metadata_bucket_is_none(bucket: str) -> None:
    data: Final = {bucket: None, "tags": ["a"]}

    copied: Final = safe_deep_copy(data)

    assert copied == {bucket: None, "tags": ["a"]}
    assert copied["tags"] is not data["tags"]
