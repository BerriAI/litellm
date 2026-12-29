"""
Unit tests for prometheus metric labels configuration
"""

from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import TYPE_CHECKING, Final, Literal

import pytest
from pydantic import JsonValue

import litellm
from litellm.cost.shared.guardrail_cost import proxy_recorded
from litellm.types.integrations.prometheus import (
    PrometheusMetricLabels,
    UserAPIKeyLabelNames,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging


def _clear_prometheus_registry() -> None:
    from prometheus_client import REGISTRY

    for collector in list(REGISTRY._collector_to_names.keys()):
        try:
            REGISTRY.unregister(collector)
        except Exception:
            pass


def _collected_samples(metric_name: str):
    from prometheus_client import REGISTRY

    return [sample for metric in REGISTRY.collect() for sample in metric.samples if sample.name == metric_name]


def test_user_email_in_required_metrics():
    """
    Test that user_email label is present in all the metrics that should have it:
    - litellm_proxy_total_requests_metric (already had it)
    - litellm_proxy_failed_requests_metric (added)
    - litellm_input_tokens_metric (added)
    - litellm_output_tokens_metric (added)
    - litellm_requests_metric (already had it)
    - litellm_spend_metric (added)
    """
    user_email_label = UserAPIKeyLabelNames.USER_EMAIL.value

    # Metrics that should have user_email
    metrics_with_user_email = [
        "litellm_proxy_total_requests_metric",
        "litellm_proxy_failed_requests_metric",
        "litellm_input_tokens_metric",
        "litellm_output_tokens_metric",
        "litellm_requests_metric",
        "litellm_spend_metric",
    ]

    for metric_name in metrics_with_user_email:
        labels = PrometheusMetricLabels.get_labels(metric_name)
        assert user_email_label in labels, f"Metric {metric_name} should contain user_email label"
        print(f"✅ {metric_name} contains user_email label")


def test_model_id_in_extended_metric_set():
    """
    Test that model_id label is present in all the metrics that should have it
    """
    model_id_label = UserAPIKeyLabelNames.MODEL_ID.value

    # Metrics that should have model_id
    metrics_with_model_id = [
        "litellm_proxy_total_requests_metric",
        "litellm_proxy_failed_requests_metric",
        "litellm_input_tokens_metric",
        "litellm_output_tokens_metric",
        "litellm_requests_metric",
        "litellm_spend_metric",
        "litellm_llm_api_latency_metric",
        "litellm_remaining_requests_metric",
        "litellm_deployment_successful_fallbacks",
        "litellm_cache_hits_metric",
        "litellm_cache_misses_metric",
        "litellm_remaining_api_key_requests_for_model",
        "litellm_remaining_api_key_tokens_for_model",
        "litellm_llm_api_failed_requests_metric",
    ]

    for metric_name in metrics_with_model_id:
        labels = PrometheusMetricLabels.get_labels(metric_name)
        assert model_id_label in labels, f"Metric {metric_name} should contain model_id label"
        print(f"✅ {metric_name} contains model_id label")


def test_api_provider_in_spend_and_requests_metrics():
    """
    Test that api_provider label is present in spend and requests metrics
    so users can build spend-by-provider and request-count-by-provider dashboards.
    """
    api_provider_label = UserAPIKeyLabelNames.API_PROVIDER.value

    for metric_name in ["litellm_spend_metric", "litellm_requests_metric"]:
        labels = PrometheusMetricLabels.get_labels(metric_name)
        assert api_provider_label in labels, f"Metric {metric_name} should contain api_provider label"
        print(f"✅ {metric_name} contains api_provider label")


def test_api_provider_in_token_latency_and_request_metrics():
    """
    Regression test for LIT-4178.

    These metrics are all emitted from the same call site (async_log_success_event
    / async_post_call_failure_hook) as litellm_spend_metric and
    litellm_requests_metric, which already carry api_provider. They were the odd
    ones out with no way to break down tokens, latency, request counts or cache
    hits by upstream provider, even though the provider is available on the
    payload as custom_llm_provider.
    """
    api_provider_label = UserAPIKeyLabelNames.API_PROVIDER.value

    metrics_with_api_provider = [
        "litellm_llm_api_latency_metric",
        "litellm_llm_api_time_to_first_token_metric",
        "litellm_request_total_latency_metric",
        "litellm_request_queue_time_seconds",
        "litellm_proxy_total_requests_metric",
        "litellm_proxy_failed_requests_metric",
        "litellm_input_tokens_metric",
        "litellm_total_tokens_metric",
        "litellm_output_tokens_metric",
        "litellm_cache_hits_metric",
        "litellm_cache_misses_metric",
        # The remaining cache metrics share _cache_metric_labels, so they pick up
        # api_provider from the same change. Assert them explicitly so the shared
        # list can't silently drop the label from them.
        "litellm_cached_tokens_metric",
        "litellm_provider_cache_read_input_tokens_metric",
        "litellm_provider_cache_creation_input_tokens_metric",
    ]

    for metric_name in metrics_with_api_provider:
        labels = PrometheusMetricLabels.get_labels(metric_name)
        assert api_provider_label in labels, f"Metric {metric_name} should contain api_provider label"


def test_extract_api_provider_from_request_data_failure_path():
    """
    On the client-side failure path the provider is not always known. Prefer the
    resolved custom_llm_provider on litellm_params, fall back to a partial
    standard_logging_object (e.g. a stream that broke mid-flight), then infer it
    from the requested model name, and return None only when nothing maps so the
    label emits empty rather than a guess.
    """
    from litellm.integrations.prometheus import PrometheusLogger

    extract = PrometheusLogger._extract_api_provider_from_request_data

    assert extract({"litellm_params": {"custom_llm_provider": "bedrock"}}) == "bedrock"
    assert extract({"standard_logging_object": {"custom_llm_provider": "vertex_ai"}}) == "vertex_ai"
    # litellm_params wins over standard_logging_object when both are present
    assert (
        extract(
            {
                "litellm_params": {"custom_llm_provider": "openai"},
                "standard_logging_object": {"custom_llm_provider": "azure"},
            }
        )
        == "openai"
    )
    # Fallback: infer provider from the requested model name when the proxy's
    # failure request_data carries only the client-supplied model. This is the
    # common client-side failure case (e.g. an invalid param rejected with 400).
    assert extract({"model": "gpt-4o-mini"}) == "openai"
    assert extract({"litellm_params": {"model": "anthropic/claude-haiku-4-5"}}) == "anthropic"
    assert extract({}) is None
    # Unmappable model name -> None, not a guess
    assert extract({"model": "some-unknown-model-xyz"}) is None


_PASS_THROUGH_CALL_TYPE: Final = "pass_through_endpoint"


@pytest.mark.parametrize(
    "request_data, expected_provider",
    [
        ({"model": "gpt-4o-mini", "call_type": "acompletion", "custom_llm_provider": "anthropic"}, "openai"),
        ({"model": "gpt-4o-mini", "litellm_params": {"custom_llm_provider": "humanloop"}}, "humanloop"),
        ({"model": "gemini-3.8-flash", "call_type": _PASS_THROUGH_CALL_TYPE}, "vertex_ai"),
        (
            {"model": "gemini-3.8-flash", "call_type": _PASS_THROUGH_CALL_TYPE, "custom_llm_provider": "gemini"},
            "gemini",
        ),
        (
            {
                "call_type": _PASS_THROUGH_CALL_TYPE,
                "custom_llm_provider": "gemini",
                "standard_logging_object": {"custom_llm_provider": "vertex_ai"},
            },
            "vertex_ai",
        ),
    ],
)
def test_extract_api_provider_reads_the_request_declared_provider_only_on_pass_through_failures(
    request_data: dict[str, object], expected_provider: str
):
    from litellm.integrations.prometheus import PrometheusLogger

    assert PrometheusLogger._extract_api_provider_from_request_data(request_data) == expected_provider


@pytest.mark.parametrize(
    "declared_provider",
    ["azure", "bedrock", "openrouter", "client-supplied-value", "", {"nested": "object"}, 42],
)
def test_extract_api_provider_ignores_pass_through_declared_values_outside_gemini_and_vertex(
    declared_provider: object,
):
    from litellm.integrations.prometheus import PrometheusLogger

    extract = PrometheusLogger._extract_api_provider_from_request_data
    declared = {"call_type": _PASS_THROUGH_CALL_TYPE, "custom_llm_provider": declared_provider}

    assert extract({"model": "gpt-4o-mini", **declared}) == "openai"
    assert extract({"model": "no-such-model", **declared}) is None


def test_extract_api_provider_swallows_unknown_model_but_logs_unexpected_errors():
    """
    get_llm_provider raises BadRequestError for a model that maps to no
    provider; that is the expected miss and must resolve to None quietly. Any
    other exception is unexpected (e.g. a real bug) and must not vanish
    silently, nor break metric emission: it is logged and still returns None.
    """
    from unittest.mock import patch

    import litellm
    from litellm.integrations.prometheus import PrometheusLogger

    extract = PrometheusLogger._extract_api_provider_from_request_data

    # Expected miss: BadRequestError -> None, no log noise
    with patch.object(
        litellm,
        "get_llm_provider",
        side_effect=litellm.exceptions.BadRequestError(message="no provider", model="x", llm_provider="y"),
    ):
        with patch("litellm.integrations.prometheus.verbose_logger") as mock_logger:
            assert extract({"model": "x"}) is None
            mock_logger.debug.assert_not_called()

    # Unexpected error: must be logged and still return None (never raised)
    with patch.object(litellm, "get_llm_provider", side_effect=RuntimeError("boom")):
        with patch("litellm.integrations.prometheus.verbose_logger") as mock_logger:
            assert extract({"model": "x"}) is None
            mock_logger.debug.assert_called_once()


def test_user_email_label_exists():
    """Test that the USER_EMAIL label is properly defined"""
    assert UserAPIKeyLabelNames.USER_EMAIL.value == "user_email"


def test_prometheus_metric_labels_structure():
    """Test that all required prometheus metrics have proper label structure"""
    from typing import get_args

    from litellm.types.integrations.prometheus import DEFINED_PROMETHEUS_METRICS

    # Test a few key metrics to ensure they have proper label structure
    test_metrics = [
        "litellm_proxy_total_requests_metric",
        "litellm_proxy_failed_requests_metric",
        "litellm_input_tokens_metric",
        "litellm_output_tokens_metric",
        "litellm_spend_metric",
    ]

    for metric_name in test_metrics:
        # Check metric is in DEFINED_PROMETHEUS_METRICS
        assert metric_name in get_args(DEFINED_PROMETHEUS_METRICS), (
            f"{metric_name} should be in DEFINED_PROMETHEUS_METRICS"
        )

        # Check labels can be retrieved
        labels = PrometheusMetricLabels.get_labels(metric_name)
        assert isinstance(labels, list), f"Labels for {metric_name} should be a list"
        assert len(labels) > 0, f"Labels for {metric_name} should not be empty"

        # Check user_email is in the labels
        assert "user_email" in labels, f"{metric_name} should have user_email label"

        print(f"✅ {metric_name} has proper label structure with user_email")


def test_model_id_in_required_metrics():
    """
    Test that model_id label is present in all the metrics that should have it:
    - litellm_proxy_total_requests_metric
    - litellm_proxy_failed_requests_metric
    - litellm_request_total_latency_metric
    - litellm_llm_api_time_to_first_token_metric
    """
    model_id_label = UserAPIKeyLabelNames.MODEL_ID.value

    # Metrics that should have model_id
    metrics_with_model_id = [
        "litellm_proxy_total_requests_metric",
        "litellm_proxy_failed_requests_metric",
        "litellm_request_total_latency_metric",
        "litellm_llm_api_time_to_first_token_metric",
    ]

    for metric_name in metrics_with_model_id:
        labels = PrometheusMetricLabels.get_labels(metric_name)
        assert model_id_label in labels, f"Metric {metric_name} should contain model_id label"
        print(f"✅ {metric_name} contains model_id label")


def test_requested_model_in_spend_and_requests_metrics():
    """
    Regression test for LIT-3796.

    litellm_spend_metric and litellm_requests_metric must expose the
    requested_model label so spend and request counts can be grouped by the
    model alias the caller asked for, not just the backend deployment that
    served the request. The sibling token metrics (input/output/total)
    already carry this label; spend and requests were the odd ones out, even
    though both are emitted side-by-side from the same call site.
    """
    requested_model_label = UserAPIKeyLabelNames.REQUESTED_MODEL.value

    metrics_with_requested_model = [
        "litellm_spend_metric",
        "litellm_requests_metric",
        "litellm_input_tokens_metric",
        "litellm_output_tokens_metric",
        "litellm_total_tokens_metric",
    ]

    for metric_name in metrics_with_requested_model:
        labels = PrometheusMetricLabels.get_labels(metric_name)
        assert requested_model_label in labels, f"Metric {metric_name} should contain requested_model label"


def test_route_normalization_for_responses_api():
    """
    Test that route normalization prevents high cardinality in Prometheus metrics
    for the /v1/responses/{response_id} endpoint.

    Issue: https://github.com/BerriAI/litellm/issues/XXXX
    Each unique response ID was creating a separate metric line, causing the
    /metrics endpoint to grow to ~30MB and take ~40 seconds to respond.

    Fix: Routes are normalized to collapse dynamic IDs into placeholders.
    """
    from litellm.proxy.auth.auth_utils import normalize_request_route

    # Test responses API routes
    responses_routes = [
        ("/v1/responses/1234567890", "/v1/responses/{response_id}"),
        ("/v1/responses/9876543210", "/v1/responses/{response_id}"),
        ("/v1/responses/abcdefghij", "/v1/responses/{response_id}"),
        ("/v1/responses/resp_abc123", "/v1/responses/{response_id}"),
        ("/v1/responses/litellm_poll_xyz", "/v1/responses/{response_id}"),
    ]

    for original, expected in responses_routes:
        normalized = normalize_request_route(original)
        assert normalized == expected, f"Failed: {original} -> {normalized} (expected {expected})"

    # Verify cardinality reduction
    unique_normalized = set(normalize_request_route(route) for route, _ in responses_routes)
    assert len(unique_normalized) == 1, (
        f"Expected 1 unique normalized route, got {len(unique_normalized)}: {unique_normalized}"
    )

    print(f"✅ Responses API routes: {len(responses_routes)} different IDs normalized to 1 metric label")


def test_route_normalization_for_sub_routes():
    """Test that sub-routes like /cancel and /input_items are normalized correctly"""
    from litellm.proxy.auth.auth_utils import normalize_request_route

    sub_routes = [
        ("/v1/responses/id1/cancel", "/v1/responses/{response_id}/cancel"),
        ("/v1/responses/id2/cancel", "/v1/responses/{response_id}/cancel"),
        ("/v1/responses/id3/input_items", "/v1/responses/{response_id}/input_items"),
        (
            "/openai/v1/responses/id4/input_items",
            "/openai/v1/responses/{response_id}/input_items",
        ),
    ]

    for original, expected in sub_routes:
        normalized = normalize_request_route(original)
        assert normalized == expected, f"Failed: {original} -> {normalized} (expected {expected})"

    print("✅ Sub-routes normalized correctly")


def test_route_normalization_preserves_static_routes():
    """Test that static routes are not affected by normalization"""
    from litellm.proxy.auth.auth_utils import normalize_request_route

    static_routes = [
        "/chat/completions",
        "/v1/chat/completions",
        "/v1/embeddings",
        "/health",
        "/metrics",
        "/v1/models",
        "/v1/responses",  # List endpoint without ID
    ]

    for route in static_routes:
        normalized = normalize_request_route(route)
        assert normalized == route, f"Static route should not be modified: {route} -> {normalized}"

    print(f"✅ {len(static_routes)} static routes preserved")


def test_route_normalization_other_dynamic_apis():
    """Test normalization for other OpenAI-compatible APIs with dynamic IDs"""
    from litellm.proxy.auth.auth_utils import normalize_request_route

    test_cases = [
        # Threads API
        ("/v1/threads/thread_123", "/v1/threads/{thread_id}"),
        ("/v1/threads/thread_abc/messages", "/v1/threads/{thread_id}/messages"),
        (
            "/v1/threads/thread_abc/runs/run_123",
            "/v1/threads/{thread_id}/runs/{run_id}",
        ),
        # Vector Stores API
        ("/v1/vector_stores/vs_123", "/v1/vector_stores/{vector_store_id}"),
        ("/v1/vector_stores/vs_123/files", "/v1/vector_stores/{vector_store_id}/files"),
        # Assistants API
        ("/v1/assistants/asst_123", "/v1/assistants/{assistant_id}"),
        # Files API
        ("/v1/files/file_123", "/v1/files/{file_id}"),
        ("/v1/files/file_123/content", "/v1/files/{file_id}/content"),
        # Batches API
        ("/v1/batches/batch_123", "/v1/batches/{batch_id}"),
        ("/v1/batches/batch_123/cancel", "/v1/batches/{batch_id}/cancel"),
    ]

    for original, expected in test_cases:
        normalized = normalize_request_route(original)
        assert normalized == expected, f"Failed: {original} -> {normalized} (expected {expected})"

    print(f"✅ {len(test_cases)} other API routes normalized correctly")


def test_prometheus_label_value_sanitization_unicode_paragraph_separator():
    """Test that U+2029 (Paragraph Separator) is also stripped."""
    from litellm.types.integrations.prometheus import sanitize_prometheus_label_value

    result = sanitize_prometheus_label_value("model\u2029name")
    assert result == "modelname"
    assert "\u2029" not in result

    print("✅ U+2029 Paragraph Separator is stripped")


def test_prometheus_label_value_sanitization_none():
    """Test that None values pass through unchanged."""
    from litellm.types.integrations.prometheus import sanitize_prometheus_label_value

    assert sanitize_prometheus_label_value(None) is None

    print("✅ None values pass through unchanged")


def test_prometheus_label_value_sanitization_non_string_types():
    """Test that non-string values (int, bool, etc.) are coerced to str."""
    from litellm.types.integrations.prometheus import sanitize_prometheus_label_value

    assert sanitize_prometheus_label_value(200) == "200"
    assert sanitize_prometheus_label_value(True) == "True"
    assert sanitize_prometheus_label_value(3.14) == "3.14"

    print("✅ Non-string values are coerced to str")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "usage", "response_cost", "expected_spend", "expected_tokens"),
    (
        pytest.param(
            "aimage_generation", litellm.Usage(prompt_tokens=8, total_tokens=8), 0.25, 0.25, 8.0, id="billed_image"
        ),
        pytest.param("aimage_edit", litellm.Usage(prompt_tokens=8, total_tokens=8), 0.25, 0.25, 8.0, id="billed_edit"),
        pytest.param("aimage_generation", None, 0.25, None, None, id="unbilled_image"),
        pytest.param(
            "aimage_generation",
            litellm.Usage(prompt_tokens=15, total_tokens=15),
            0.0,
            None,
            None,
            id="estimated_prompt",
        ),
        pytest.param(
            "acompletion", litellm.Usage(prompt_tokens=8, total_tokens=8), 0.25, 0.25, 8.0, id="cut_chat_stream"
        ),
    ),
)
async def test_failure_hook_counts_the_spend_of_a_billed_image_failure_once(
    call_type: str,
    usage: litellm.Usage | None,
    response_cost: float,
    expected_spend: float | None,
    expected_tokens: float | None,
) -> None:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data={
                "model": "image-group",
                "metadata": {},
                "call_type": call_type,
                "response_cost": response_cost,
                "standard_logging_object": {"model": "gemini/image-model", "custom_llm_provider": "gemini"},
                **({} if usage is None else {"combined_usage_object": usage}),
            },
            original_exception=Exception("refused"),
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
        )
        spend: Final = _collected_samples("litellm_spend_metric_total")
        tokens: Final = _collected_samples("litellm_total_tokens_metric_total")
        assert [sample.value for sample in spend] == ([] if expected_spend is None else [expected_spend])
        assert [sample.value for sample in tokens] == ([] if expected_tokens is None else [expected_tokens])
        assert all(sample.labels["model"] == "image-model" for sample in (*spend, *tokens))
    finally:
        _clear_prometheus_registry()


_BILLED_COUNTERS: Final = (
    "litellm_spend_metric_total",
    "litellm_total_tokens_metric_total",
    "litellm_input_tokens_metric_total",
    "litellm_output_tokens_metric_total",
)


def _billed_counter_values() -> dict[str, list[tuple[str, float]]]:
    return {
        metric_name: sorted((sample.labels["model_id"], sample.value) for sample in _collected_samples(metric_name))
        for metric_name in _BILLED_COUNTERS
    }


def _completed_chat_failure(metadata: dict[str, JsonValue] | None = None, **logged: JsonValue) -> dict[str, object]:
    return {
        "model": "chat-group",
        "metadata": metadata or {},
        "call_type": "acompletion",
        "standard_logging_object": {
            "model": "openai/gpt-test",
            "model_group": "chat-group",
            "model_id": "dep-chat",
            "custom_llm_provider": "openai",
            "status": "failure",
            "cost_finalized": True,
            "response_cost": 0.4,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            **logged,
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_data", "expected"),
    (
        pytest.param(
            _completed_chat_failure(),
            {
                "litellm_spend_metric_total": [("dep-chat", 0.4)],
                "litellm_total_tokens_metric_total": [("dep-chat", 15.0)],
                "litellm_input_tokens_metric_total": [("dep-chat", 10.0)],
                "litellm_output_tokens_metric_total": [("dep-chat", 5.0)],
            },
            id="completed_cost",
        ),
        pytest.param(
            _completed_chat_failure(
                {
                    "standard_logging_guardrail_information": [
                        proxy_recorded({"guardrail_name": "priced", "guardrail_cost": 0.3})
                    ]
                },
                cost_finalized=False,
                response_cost=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
            ),
            {
                "litellm_spend_metric_total": [("dep-chat", 0.3)],
                "litellm_total_tokens_metric_total": [("dep-chat", 0.0)],
                "litellm_input_tokens_metric_total": [("dep-chat", 0.0)],
                "litellm_output_tokens_metric_total": [("dep-chat", 0.0)],
            },
            id="guardrail_cost_only",
        ),
        pytest.param(
            {
                **_completed_chat_failure(cost_finalized=False, response_cost=0.0),
                "response_cost": 0.25,
                "combined_usage_object": litellm.Usage(prompt_tokens=8, completion_tokens=3, total_tokens=11),
            },
            {
                "litellm_spend_metric_total": [("dep-chat", 0.25)],
                "litellm_total_tokens_metric_total": [("dep-chat", 11.0)],
                "litellm_input_tokens_metric_total": [("dep-chat", 8.0)],
                "litellm_output_tokens_metric_total": [("dep-chat", 3.0)],
            },
            id="recovered_stream_cost",
        ),
        pytest.param(
            _completed_chat_failure(response_cost=0.0),
            {metric_name: [] for metric_name in _BILLED_COUNTERS},
            id="charged_nothing",
        ),
        pytest.param(
            _completed_chat_failure(status="success"),
            {metric_name: [] for metric_name in _BILLED_COUNTERS},
            id="already_counted_as_a_success",
        ),
    ),
)
async def test_failure_hook_counts_the_spend_and_tokens_a_failure_was_charged_once(
    request_data: dict[str, object], expected: dict[str, list[tuple[str, float]]]
) -> None:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data=dict(request_data),
            original_exception=Exception("post_call guardrail blocked the response"),
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
        )
        assert _billed_counter_values() == expected
        assert {sample.labels["model"] for sample in _collected_samples("litellm_spend_metric_total")} <= {"gpt-test"}
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("final_attempt_cost", "expected"),
    (
        pytest.param(
            0.5,
            {
                "litellm_spend_metric_total": [("dep-a", 0.25), ("dep-chat", 0.5)],
                "litellm_total_tokens_metric_total": [("dep-a", 24.0), ("dep-chat", 24.0)],
                "litellm_input_tokens_metric_total": [("dep-a", 24.0), ("dep-chat", 24.0)],
                "litellm_output_tokens_metric_total": [("dep-a", 0.0), ("dep-chat", 0.0)],
            },
            id="every_attempt_billed",
        ),
        pytest.param(
            0.0,
            {
                "litellm_spend_metric_total": [("dep-a", 0.25)],
                "litellm_total_tokens_metric_total": [("dep-a", 24.0)],
                "litellm_input_tokens_metric_total": [("dep-a", 24.0)],
                "litellm_output_tokens_metric_total": [("dep-a", 0.0)],
            },
            id="final_attempt_charged_nothing",
        ),
    ),
)
async def test_failure_hook_counts_each_billed_fallback_attempt_under_its_own_deployment(
    final_attempt_cost: float, expected: dict[str, list[tuple[str, float]]]
) -> None:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import BilledFailedAttempt

    usage: Final = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)
    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data={
                **_completed_chat_failure(cost_finalized=False, response_cost=0.0),
                "combined_usage_object": usage,
                "response_cost": final_attempt_cost,
                "billed_failed_attempts": (
                    BilledFailedAttempt(attempted_retries=0, deployment_id="dep-a", usage=usage, response_cost=0.25),
                ),
            },
            original_exception=litellm.Timeout("Request timed out.", model="gpt-test", llm_provider="openai"),
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
        )
        assert _billed_counter_values() == expected
    finally:
        _clear_prometheus_registry()


def _billed_anthropic_failure(
    usage_tier: str | None, model_parameters: dict[str, JsonValue], **request: object
) -> dict[str, object]:
    reported_tier: Final[dict[str, JsonValue]] = {} if usage_tier is None else {"service_tier": usage_tier}
    return {
        "model": "claude-group",
        "metadata": {},
        "call_type": "acompletion",
        "response_cost": 0.4,
        "combined_usage_object": litellm.Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, **reported_tier),
        "standard_logging_object": {
            "model": "claude-test",
            "model_group": "claude-group",
            "model_id": "dep-claude",
            "custom_llm_provider": "anthropic",
            "status": "failure",
            "cost_finalized": True,
            "response_cost": 0.4,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "response": {},
            "model_parameters": model_parameters,
            "metadata": {
                "usage_object": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, **reported_tier}
            },
        },
        **request,
    }


def _spend_by_service_tier() -> list[tuple[str, str, float]]:
    return sorted(
        (sample.labels["model_id"], sample.labels["service_tier"], sample.value)
        for sample in _collected_samples("litellm_spend_metric_total")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_data", "expected"),
    (
        pytest.param(
            _billed_anthropic_failure("priority", {"service_tier": "auto"}, service_tier="auto"),
            [("dep-claude", "priority", 0.4)],
            id="tier_the_provider_reported_on_usage",
        ),
        pytest.param(
            {
                **_billed_anthropic_failure("priority", {"service_tier": "auto"}, service_tier="auto"),
                "combined_usage_object": None,
            },
            [("dep-claude", "priority", 0.4)],
            id="tier_the_provider_reported_on_the_logged_usage_only",
        ),
        pytest.param(
            _billed_anthropic_failure(None, {"service_tier": "standard_only"}, service_tier="standard_only"),
            [("dep-claude", "standard_only", 0.4)],
            id="no_reported_tier_falls_back_to_the_requested_tier",
        ),
        pytest.param(
            _billed_anthropic_failure(None, {}, service_tier="auto"),
            [("dep-claude", "auto", 0.4)],
            id="no_reported_tier_and_no_logged_parameters_falls_back_to_the_request_body",
        ),
    ),
)
async def test_failure_spend_is_labelled_with_the_service_tier_a_success_would_get(
    request_data: dict[str, object], expected: list[tuple[str, str, float]]
) -> None:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data=dict(request_data),
            original_exception=Exception("post_call guardrail blocked the response"),
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
        )
        assert _spend_by_service_tier() == expected
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
async def test_billed_earlier_attempt_spend_is_not_labelled_with_the_final_attempts_reported_tier() -> None:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import BilledFailedAttempt

    estimated_prompt: Final = litellm.Usage(prompt_tokens=10, completion_tokens=0, total_tokens=10)
    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data=_billed_anthropic_failure(
                "priority",
                {"service_tier": "auto"},
                service_tier="auto",
                billed_failed_attempts=(
                    BilledFailedAttempt(
                        attempted_retries=0, deployment_id="dep-a", usage=estimated_prompt, response_cost=0.25
                    ),
                ),
            ),
            original_exception=litellm.Timeout("Request timed out.", model="claude-test", llm_provider="anthropic"),
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
        )
        assert _spend_by_service_tier() == [("dep-a", "auto", 0.25), ("dep-claude", "priority", 0.4)]
    finally:
        _clear_prometheus_registry()


def _openai_logging_obj(call_id: str, *, stream: bool, call_type: str) -> "Logging":
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        call_type=call_type,
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id=call_id,
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user="",
        optional_params={"service_tier": "auto"},
        litellm_params=get_litellm_params(custom_llm_provider="openai"),
        custom_llm_provider="openai",
    )
    return logging_obj


def _lifted_failure(logging_obj: "Logging") -> dict[str, object]:
    from litellm.proxy.utils import _failure_fields_to_lift

    return {"model": "gpt-group", "metadata": {}, **_failure_fields_to_lift({"litellm_logging_obj": logging_obj})}


async def _responses_stream_that_ended_in_response_failed() -> tuple[dict[str, object], Exception]:
    import json

    import httpx

    from litellm.exceptions import MidStreamFallbackError
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator, drain_logging_tasks
    from litellm.utils import ProviderConfigManager

    logging_obj: Final = _openai_logging_obj("responses-failed-after-billing", stream=True, call_type="aresponses")
    failed_event: Final = {
        "type": "response.failed",
        "sequence_number": 1,
        "response": {
            "id": "resp_failed_after_billing",
            "object": "response",
            "created_at": 1790000000,
            "status": "failed",
            "model": "gpt-5.6",
            "output": [],
            "service_tier": "priority",
            "error": {"code": "server_error", "message": "boom"},
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        },
    }
    iterator: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=f"data: {json.dumps(failed_event)}\n\n".encode()
        ),
        model="gpt-5.6",
        responses_api_provider_config=ProviderConfigManager.get_provider_responses_api_config(
            provider="openai", model="gpt-5.6"
        ),
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )
    with pytest.raises(MidStreamFallbackError) as failed:
        await anext(aiter(iterator))
    await drain_logging_tasks()
    return _lifted_failure(logging_obj), failed.value


async def _responses_stream_a_guardrail_blocked_after_it_completed() -> tuple[dict[str, object], Exception]:
    import json
    from unittest.mock import MagicMock

    import httpx

    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator, drain_logging_tasks
    from litellm.exceptions import GuardrailRaisedException
    from litellm.utils import ProviderConfigManager

    logging_obj: Final = _openai_logging_obj("responses-blocked-after-billing", stream=True, call_type="aresponses")
    completed_event: Final = {
        "type": "response.completed",
        "sequence_number": 1,
        "response": {
            "id": "resp_blocked_after_billing",
            "object": "response",
            "created_at": 1790000000,
            "status": "completed",
            "model": "gpt-5.6",
            "output": [],
            "service_tier": "priority",
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        },
    }
    iterator: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=f"data: {json.dumps(completed_event)}\n\n".encode(),
        ),
        model="gpt-5.6",
        responses_api_provider_config=ProviderConfigManager.get_provider_responses_api_config(
            provider="openai", model="gpt-5.6"
        ),
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )
    ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
        response=iterator, route_type="aresponses", user_api_key_dict=MagicMock(), logging_obj=logging_obj
    )
    _ = [event async for event in iterator]
    await drain_logging_tasks()
    blocked: Final = GuardrailRaisedException(guardrail_name="output-policy", message="blocked")
    assert ProxyLogging._discard_deferred_stream_logging_for_failure({"litellm_logging_obj": logging_obj}, blocked)
    await logging_obj.async_failure_handler(exception=blocked, traceback_exception="")
    return _lifted_failure(logging_obj), blocked


async def _chat_answer_a_guardrail_blocked() -> tuple[dict[str, object], Exception]:
    logging_obj: Final = _openai_logging_obj("chat-blocked-after-billing", stream=False, call_type="acompletion")
    logging_obj.prepare_response_cost(
        litellm.ModelResponse(
            model="gpt-5.6",
            service_tier="priority",
            usage=litellm.Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        ),
        datetime(2026, 1, 1),
    )
    blocked: Final = Exception("post_call guardrail blocked the response")
    await logging_obj.async_failure_handler(exception=blocked, traceback_exception="")
    return _lifted_failure(logging_obj), blocked


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "charged_failure",
    (
        pytest.param(_responses_stream_that_ended_in_response_failed, id="responses_stream_ended_in_response_failed"),
        pytest.param(
            _responses_stream_a_guardrail_blocked_after_it_completed,
            id="completed_responses_stream_blocked_by_a_post_call_guardrail",
        ),
        pytest.param(_chat_answer_a_guardrail_blocked, id="chat_answer_reporting_its_tier_only_at_the_top_level"),
    ),
)
async def test_a_charged_failure_is_counted_under_the_tier_the_provider_served_over_the_requested_one(
    charged_failure: Callable[[], Awaitable[tuple[dict[str, object], Exception]]],
) -> None:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    request_data, error = await charged_failure()
    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data=request_data,
            original_exception=error,
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
        )
        spend: Final = [(service_tier, value) for _, service_tier, value in _spend_by_service_tier()]
        assert spend == [("priority", pytest.approx(request_data["response_cost"]))]
        assert spend[0][1] > 0
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
@pytest.mark.parametrize(("prometheus_end_user_tracking", "expected_end_user"), ((False, "None"), (True, "end-user-1")))
async def test_failure_spend_carries_the_end_user_label_a_success_would(
    monkeypatch: pytest.MonkeyPatch, prometheus_end_user_tracking: bool, expected_end_user: str
) -> None:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setattr(litellm, "enable_end_user_cost_tracking_prometheus_only", prometheus_end_user_tracking)
    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data=_completed_chat_failure(),
            original_exception=Exception("post_call guardrail blocked the response"),
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token", end_user_id="end-user-1"),
        )
        spend: Final = _collected_samples("litellm_spend_metric_total")
        assert [(sample.labels.get("end_user"), sample.value) for sample in spend] == [(expected_end_user, 0.4)]
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_writer_ran_first", (True, False))
async def test_failure_spend_count_does_not_depend_on_the_failure_writer_running_first(
    failure_writer_ran_first: bool,
) -> None:
    from unittest.mock import AsyncMock, patch

    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger

    request_data: Final = _completed_chat_failure()
    user_api_key_dict: Final = UserAPIKeyAuth(token="metric-test-token", user_id="u1", team_id="t1")
    blocked: Final = Exception("post_call guardrail blocked the response")
    _clear_prometheus_registry()
    try:
        hooks: Final = (ProxyDBLogger(), PrometheusLogger())
        with patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database", new_callable=AsyncMock
        ) as charged_rows:
            for hook in hooks if failure_writer_ran_first else reversed(hooks):
                await hook.async_post_call_failure_hook(
                    request_data=request_data, original_exception=blocked, user_api_key_dict=user_api_key_dict
                )
        assert [call.kwargs["response_cost"] for call in charged_rows.call_args_list] == [0.4]
        assert _billed_counter_values()["litellm_spend_metric_total"] == [("dep-chat", 0.4)]
    finally:
        _clear_prometheus_registry()


def _image_refusal() -> Exception:
    import httpx

    from litellm.llms.gemini.empty_image_response import ImageRefusalError

    return ImageRefusalError(
        message="Gemini refused to return an image, finishReason=IMAGE_SAFETY",
        model="gemini-3.1-flash-image",
        llm_provider="gemini",
        response=httpx.Response(400, request=httpx.Request("POST", "https://gemini.invalid")),
        provider_specific_fields={"finish_reason": "IMAGE_SAFETY"},
        billed_answer=None,
    )


def _billed_image_failure(standard_logging_object: dict[str, JsonValue], **request: JsonValue) -> dict[str, object]:
    return {
        "model": "image-group",
        "metadata": {},
        "call_type": "aimage_generation",
        "response_cost": 0.25,
        "standard_logging_object": standard_logging_object,
        "combined_usage_object": litellm.Usage(prompt_tokens=8, total_tokens=8),
        **request,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_data", "error", "expected_spend"),
    (
        pytest.param(
            _completed_chat_failure(), Exception("post_call guardrail blocked the response"), 0.4, id="blocked_chat"
        ),
        pytest.param(
            _billed_image_failure({"model": "gemini/image-model", "custom_llm_provider": "gemini"}),
            _image_refusal(),
            0.25,
            id="refused_image",
        ),
    ),
)
async def test_failure_hook_counts_billed_spend_with_spend_updates_disabled_like_a_success(
    monkeypatch: pytest.MonkeyPatch, request_data: dict[str, object], error: Exception, expected_spend: float
) -> None:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setitem(proxy_server.general_settings, "disable_spend_updates", True)
    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data=request_data,
            original_exception=error,
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
        )
        assert [sample.value for sample in _collected_samples("litellm_spend_metric_total")] == [
            pytest.approx(expected_spend)
        ]
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
async def test_refused_image_prompt_keeps_the_custom_metadata_labels_of_its_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setattr(litellm, "custom_prometheus_metadata_labels", ["metadata.rig_label"])
    standard_logging_object: Final[dict[str, JsonValue]] = {
        "model": "gemini/image-model",
        "model_id": "dep-1",
        "model_group": "image-group",
        "custom_llm_provider": "gemini",
        "metadata": {"requester_metadata": {"rig_label": "alpha"}},
    }
    refusal: Final = _image_refusal()
    _clear_prometheus_registry()
    try:
        logger: Final = PrometheusLogger()
        logger.set_llm_deployment_failure_metrics(
            {
                "model": "gemini/image-model",
                "litellm_params": {
                    "custom_llm_provider": "gemini",
                    "metadata": {"model_info": {"id": "dep-1"}, "model_group": "image-group"},
                },
                "standard_logging_object": standard_logging_object,
                "exception": refusal,
            }
        )
        await logger.async_post_call_failure_hook(
            request_data=_billed_image_failure(standard_logging_object),
            original_exception=refusal,
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
        )
        labelled: Final = {
            metric_name: [sample.labels.get("metadata_rig_label") for sample in _collected_samples(metric_name)]
            for metric_name in (
                "litellm_deployment_success_responses_total",
                "litellm_deployment_total_requests_total",
                "litellm_proxy_failed_requests_metric_total",
                "litellm_proxy_total_requests_metric_total",
                "litellm_spend_metric_total",
            )
        }
        assert labelled == {metric_name: ["alpha"] for metric_name in labelled}
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("global_disable_no_log_param", "expected_spend", "expected_tokens", "exports_requester_label"),
    ((False, [], [], False), (True, [0.25], [8.0], True)),
)
async def test_failure_hook_counts_no_spend_for_a_no_log_image_failure(
    monkeypatch: pytest.MonkeyPatch,
    global_disable_no_log_param: bool,
    expected_spend: list[float],
    expected_tokens: list[float],
    exports_requester_label: bool,
) -> None:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setattr(litellm, "global_disable_no_log_param", global_disable_no_log_param)
    monkeypatch.setattr(litellm, "custom_prometheus_metadata_labels", ["metadata.rig_label"])
    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data=_billed_image_failure(
                {
                    "model": "gemini/image-model",
                    "custom_llm_provider": "gemini",
                    "metadata": {"requester_metadata": {"rig_label": "alpha"}},
                },
                **{"no-log": True},
            ),
            original_exception=_image_refusal(),
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
        )
        assert [sample.value for sample in _collected_samples("litellm_spend_metric_total")] == expected_spend
        assert [sample.value for sample in _collected_samples("litellm_total_tokens_metric_total")] == expected_tokens
        proxy_request_samples: Final = (
            *_collected_samples("litellm_proxy_failed_requests_metric_total"),
            *_collected_samples("litellm_proxy_total_requests_metric_total"),
        )
        labels: Final = {sample.labels.get("metadata_rig_label") for sample in proxy_request_samples}
        assert proxy_request_samples
        assert ("alpha" in labels) is exports_requester_label
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
async def test_an_image_served_after_a_refusal_then_rejected_counts_its_spend_once(monkeypatch) -> None:
    import asyncio
    from datetime import datetime
    from unittest.mock import AsyncMock

    import httpx
    import respx
    from fastapi import HTTPException

    from litellm import Router
    from litellm.caching.caching import DualCache
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import ProxyLogging
    from litellm.utils import Rules, function_setup

    class _CountedPrometheus(PrometheusLogger):
        def __init__(self) -> None:
            super().__init__()
            self.success_logged: Final = asyncio.Event()

        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            await super().async_log_success_event(kwargs, response_obj, start_time, end_time)
            self.success_logged.set()

    usage: Final = {"promptTokenCount": 9, "candidatesTokenCount": 7, "totalTokenCount": 16}
    image: Final = {"inlineData": {"mimeType": "image/png", "data": "aW1n"}}
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _clear_prometheus_registry()
    try:
        prometheus: Final = _CountedPrometheus()
        monkeypatch.setattr(litellm, "callbacks", [prometheus])
        router: Final = Router(
            model_list=[
                {
                    "model_name": group,
                    "litellm_params": {
                        "model": "gemini/gemini-3.1-flash-image",
                        "api_key": "test-key",
                        "api_base": f"https://{group}.invalid/v1",
                    },
                }
                for group in ("primary", "backup")
            ],
            fallbacks=[{"primary": ["backup"]}],
            num_retries=0,
        )
        logging_obj, request = function_setup(
            original_function="aimage_generation",
            rules_obj=Rules(),
            start_time=datetime.now(),
            model="primary",
            prompt="a single small red dot",
            litellm_call_id="refused-then-served-then-rejected",
        )
        with respx.mock(assert_all_called=False) as upstream:
            upstream.post(url__startswith="https://primary.invalid/").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "candidates": [{"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}],
                        "usageMetadata": usage,
                    },
                )
            )
            upstream.post(url__startswith="https://backup.invalid/").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "candidates": [{"finishReason": "STOP", "content": {"parts": [image]}}],
                        "usageMetadata": usage,
                    },
                )
            )
            await router.aimage_generation(**request, litellm_logging_obj=logging_obj)
            await asyncio.wait_for(prometheus.success_logged.wait(), 10)
        served_spend: Final = sum(sample.value for sample in _collected_samples("litellm_spend_metric_total"))

        proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging.alert_types = []
        monkeypatch.setattr(proxy_logging, "update_request_status", AsyncMock())
        await proxy_logging.post_call_failure_hook(
            request_data={"litellm_logging_obj": logging_obj, "model": "primary", "metadata": {}},
            original_exception=HTTPException(status_code=400, detail="post_call guardrail rejected the image"),
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
            dispatched_call_type="aimage_generation",
        )

        assert served_spend > 0
        assert sum(sample.value for sample in _collected_samples("litellm_spend_metric_total")) == pytest.approx(
            served_spend
        )
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
async def test_a_billed_fallback_refusal_labels_its_spend_with_the_fallback_group() -> None:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data=_billed_image_failure(
                {
                    "model": "gemini/image-model",
                    "model_id": "dep-backup",
                    "model_group": "backup",
                    "custom_llm_provider": "gemini",
                },
                model="primary",
            ),
            original_exception=_image_refusal(),
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
        )
        assert {
            metric_name: [sample.labels.get("requested_model") for sample in _collected_samples(metric_name)]
            for metric_name in ("litellm_spend_metric_total", "litellm_total_tokens_metric_total")
        } == {"litellm_spend_metric_total": ["backup"], "litellm_total_tokens_metric_total": ["backup"]}
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
async def test_a_fallback_refusal_after_a_provider_failure_counts_on_the_fallback_deployment(monkeypatch) -> None:
    import asyncio
    from datetime import datetime

    import httpx
    import respx

    from litellm import Router
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.utils import Rules, function_setup

    class _CountedPrometheus(PrometheusLogger):
        def __init__(self) -> None:
            super().__init__()
            self.failed_attempt_logged: Final = asyncio.Event()

        async def async_log_failed_attempt(self, kwargs, start_time, end_time):
            await super().async_log_failed_attempt(kwargs, start_time, end_time)
            self.failed_attempt_logged.set()

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    _clear_prometheus_registry()
    try:
        prometheus: Final = _CountedPrometheus()
        monkeypatch.setattr(litellm, "callbacks", [prometheus])
        router: Final = Router(
            model_list=[
                {
                    "model_name": group,
                    "litellm_params": {
                        "model": "gemini/gemini-3.1-flash-image",
                        "api_key": "test-key",
                        "api_base": f"https://{group}.invalid/v1",
                    },
                    "model_info": {"id": f"dep-{group}"},
                }
                for group in ("primary", "backup")
            ],
            fallbacks=[{"primary": ["backup"]}],
            num_retries=0,
        )
        logging_obj, request = function_setup(
            original_function="aimage_generation",
            rules_obj=Rules(),
            start_time=datetime.now(),
            model="primary",
            prompt="a single small red dot",
            litellm_call_id="outage-then-refused",
        )
        with respx.mock(assert_all_called=False) as upstream:
            upstream.post(url__startswith="https://primary.invalid/").mock(
                return_value=httpx.Response(503, json={"error": {"code": 503, "message": "overloaded"}})
            )
            upstream.post(url__startswith="https://backup.invalid/").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "candidates": [{"finishReason": "IMAGE_SAFETY", "content": {"role": "model"}}],
                        "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 9},
                    },
                )
            )
            with pytest.raises(litellm.ContentPolicyViolationError):
                await router.aimage_generation(**request, litellm_logging_obj=logging_obj)
            await asyncio.wait_for(prometheus.failed_attempt_logged.wait(), 10)

        assert {
            metric_name: [
                sample.value
                for sample in _collected_samples(metric_name)
                if sample.labels.get("model_id") == "dep-backup"
            ]
            for metric_name in ("litellm_deployment_success_responses_total", "litellm_deployment_total_requests_total")
        } == {"litellm_deployment_success_responses_total": [1.0], "litellm_deployment_total_requests_total": [1.0]}
    finally:
        _clear_prometheus_registry()


def test_model_group_in_deployment_metrics():
    """
    Test that model_group label is present on the deployment-scoped metrics
    needed to build model-group dashboards (request counts, success/failure
    counts, tpm/rpm limits). These metrics previously only carried
    requested_model, litellm_model_name and model_id, none of which identify
    the model_group a pooled deployment belongs to.
    """
    model_group_label = UserAPIKeyLabelNames.MODEL_GROUP.value

    metrics_with_model_group = [
        "litellm_deployment_total_requests",
        "litellm_deployment_success_responses",
        "litellm_deployment_failure_responses",
        "litellm_deployment_tpm_limit",
        "litellm_deployment_rpm_limit",
    ]

    for metric_name in metrics_with_model_group:
        labels = PrometheusMetricLabels.get_labels(metric_name)
        assert model_group_label in labels, f"Metric {metric_name} should contain model_group label"
        print(f"✅ {metric_name} contains model_group label")


def test_model_group_in_latency_metrics():
    """
    Test that model_group label is present on the end-to-end / per-call
    latency metrics needed to build model-group latency dashboards. These
    metrics previously only carried requested_model, litellm_model_name and
    model_id, none of which identify the model_group a pooled deployment
    belongs to -- only the proxy-overhead-only latency metrics
    (litellm_overhead_latency_metric and friends) carried model_group.
    """
    model_group_label = UserAPIKeyLabelNames.MODEL_GROUP.value

    metrics_with_model_group = [
        "litellm_llm_api_latency_metric",
        "litellm_llm_api_time_to_first_token_metric",
        "litellm_request_total_latency_metric",
        "litellm_deployment_latency_per_output_token",
    ]

    for metric_name in metrics_with_model_group:
        labels = PrometheusMetricLabels.get_labels(metric_name)
        assert model_group_label in labels, f"Metric {metric_name} should contain model_group label"
        print(f"✅ {metric_name} contains model_group label")


if __name__ == "__main__":
    test_user_email_in_required_metrics()
    test_user_email_label_exists()
    test_prometheus_metric_labels_structure()
    test_route_normalization_for_responses_api()
    test_route_normalization_for_sub_routes()
    test_route_normalization_preserves_static_routes()
    test_route_normalization_other_dynamic_apis()
    test_prometheus_label_value_sanitization_unicode_paragraph_separator()
    test_prometheus_label_value_sanitization_none()
    test_prometheus_label_value_sanitization_non_string_types()
    print("\n✅ All prometheus label tests passed!")
