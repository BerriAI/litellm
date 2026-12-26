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

    return [
        sample
        for metric in REGISTRY.collect()
        for sample in metric.samples
        if sample.name == metric_name
    ]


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
        assert (
            user_email_label in labels
        ), f"Metric {metric_name} should contain user_email label"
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
        assert (
            model_id_label in labels
        ), f"Metric {metric_name} should contain model_id label"
        print(f"✅ {metric_name} contains model_id label")


def test_api_provider_in_spend_and_requests_metrics():
    """
    Test that api_provider label is present in spend and requests metrics
    so users can build spend-by-provider and request-count-by-provider dashboards.
    """
    api_provider_label = UserAPIKeyLabelNames.API_PROVIDER.value

    for metric_name in ["litellm_spend_metric", "litellm_requests_metric"]:
        labels = PrometheusMetricLabels.get_labels(metric_name)
        assert (
            api_provider_label in labels
        ), f"Metric {metric_name} should contain api_provider label"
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
        assert (
            api_provider_label in labels
        ), f"Metric {metric_name} should contain api_provider label"


def test_api_provider_value_flows_through_label_factory():
    """
    The label being in the allow-list is necessary but not sufficient: the
    factory must also carry the value from the enum through to the emitted
    label. This would fail if the label were dropped from the metric's list or
    if the value plumbing regressed, which the allow-list assertion above cannot
    catch on its own.
    """
    from unittest.mock import MagicMock

    from litellm.integrations.prometheus import (
        PrometheusLogger,
        UserAPIKeyLabelValues,
        prometheus_label_factory,
    )

    prometheus_logger = MagicMock()
    prometheus_logger._cached_metric_labels = {}
    prometheus_logger.label_filters = {}
    prometheus_logger.get_labels_for_metric = (
        PrometheusLogger.get_labels_for_metric.__get__(prometheus_logger)
    )

    enum_values = UserAPIKeyLabelValues(
        api_provider="anthropic",
        litellm_model_name="claude-sonnet-4",
        requested_model="claude",
        status_code="200",
    )

    for metric_name in [
        "litellm_input_tokens_metric",
        "litellm_total_tokens_metric",
        "litellm_output_tokens_metric",
        "litellm_llm_api_latency_metric",
        "litellm_request_total_latency_metric",
        "litellm_proxy_total_requests_metric",
        "litellm_cache_hits_metric",
    ]:
        labels = prometheus_label_factory(
            supported_enum_labels=prometheus_logger.get_labels_for_metric(
                metric_name=metric_name
            ),
            enum_values=enum_values,
        )
        assert (
            labels.get("api_provider") == "anthropic"
        ), f"{metric_name} should emit api_provider=anthropic, got {labels.get('api_provider')!r}"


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
    assert (
        extract({"standard_logging_object": {"custom_llm_provider": "vertex_ai"}})
        == "vertex_ai"
    )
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
        side_effect=litellm.exceptions.BadRequestError(
            message="no provider", model="x", llm_provider="y"
        ),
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
        assert metric_name in get_args(
            DEFINED_PROMETHEUS_METRICS
        ), f"{metric_name} should be in DEFINED_PROMETHEUS_METRICS"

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
        assert (
            model_id_label in labels
        ), f"Metric {metric_name} should contain model_id label"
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
        assert requested_model_label in labels, (
            f"Metric {metric_name} should contain requested_model label"
        )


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
        assert (
            normalized == expected
        ), f"Failed: {original} -> {normalized} (expected {expected})"

    # Verify cardinality reduction
    unique_normalized = set(
        normalize_request_route(route) for route, _ in responses_routes
    )
    assert (
        len(unique_normalized) == 1
    ), f"Expected 1 unique normalized route, got {len(unique_normalized)}: {unique_normalized}"

    print(
        f"✅ Responses API routes: {len(responses_routes)} different IDs normalized to 1 metric label"
    )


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
        assert (
            normalized == expected
        ), f"Failed: {original} -> {normalized} (expected {expected})"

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
        assert (
            normalized == route
        ), f"Static route should not be modified: {route} -> {normalized}"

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
        assert (
            normalized == expected
        ), f"Failed: {original} -> {normalized} (expected {expected})"

    print(f"✅ {len(test_cases)} other API routes normalized correctly")


def test_prometheus_metrics_use_normalized_routes():
    """
    Test that Prometheus metrics use the normalized route in labels
    to prevent high cardinality.
    """
    from unittest.mock import MagicMock

    from litellm.integrations.prometheus import (
        PrometheusLogger,
        UserAPIKeyLabelValues,
        prometheus_label_factory,
    )

    # Create a mock PrometheusLogger
    prometheus_logger = MagicMock()
    # ``get_labels_for_metric`` reads ``_cached_metric_labels`` and
    # ``label_filters`` off ``self``; default MagicMock attribute access
    # returns Mocks that masquerade as a populated cache, so seed real
    # containers before binding the real method.
    prometheus_logger._cached_metric_labels = {}
    prometheus_logger.label_filters = {}
    prometheus_logger.get_labels_for_metric = (
        PrometheusLogger.get_labels_for_metric.__get__(prometheus_logger)
    )

    # Test with a normalized route
    enum_values = UserAPIKeyLabelValues(
        route="/v1/responses/{response_id}",  # Normalized route
        status_code="200",
        requested_model="gpt-4",
    )

    labels = prometheus_label_factory(
        supported_enum_labels=prometheus_logger.get_labels_for_metric(
            metric_name="litellm_proxy_total_requests_metric"
        ),
        enum_values=enum_values,
    )

    # Verify the route is normalized in labels
    assert (
        labels["route"] == "/v1/responses/{response_id}"
    ), f"Expected normalized route in labels, got: {labels.get('route')}"

    print("✅ Prometheus metrics use normalized routes in labels")


def test_prometheus_label_value_sanitization():
    """
    Test that Prometheus label values are sanitized to prevent breaking
    the Prometheus text format.

    Issue: Unicode Line Separator (U+2028) in label values (e.g. from a
    malformed model name) breaks the Prometheus exposition format, causing
    scrapers like Datadog to fail parsing the entire /metrics endpoint.
    """
    from litellm.integrations.prometheus import (
        PrometheusLogger,
        UserAPIKeyLabelValues,
        prometheus_label_factory,
    )
    from unittest.mock import MagicMock

    prometheus_logger = MagicMock()
    prometheus_logger._cached_metric_labels = {}
    prometheus_logger.label_filters = {}
    prometheus_logger.get_labels_for_metric = (
        PrometheusLogger.get_labels_for_metric.__get__(prometheus_logger)
    )

    # Simulate a model name with U+2028 (Unicode Line Separator) appended
    # and an api_key_alias with newlines and quotes
    enum_values = UserAPIKeyLabelValues(
        requested_model="claude-haiku-4-5-20251001\u2028",
        api_key_alias='My Key "test"\nwith newline',
        route="/v1/chat/completions",
        status_code="400",
    )

    labels = prometheus_label_factory(
        supported_enum_labels=prometheus_logger.get_labels_for_metric(
            metric_name="litellm_proxy_total_requests_metric"
        ),
        enum_values=enum_values,
    )

    # U+2028 must be stripped
    assert (
        "\u2028" not in (labels["requested_model"] or "")
    ), f"U+2028 should be removed from label value, got: {repr(labels['requested_model'])}"
    assert labels["requested_model"] == "claude-haiku-4-5-20251001"

    # Newlines must be replaced with spaces, quotes must be escaped
    assert "\n" not in (labels["api_key_alias"] or "")
    assert labels["api_key_alias"] == 'My Key \\"test\\" with newline'

    print("✅ Prometheus label values are properly sanitized")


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
@pytest.mark.parametrize("metadata_bucket", ("metadata", "litellm_metadata"))
@pytest.mark.parametrize("populate_other_bucket", (False, True))
@pytest.mark.parametrize("original_model_group", (None, "", 123, "requested-source"))
@pytest.mark.parametrize("stream", (False, True))
async def test_success_hook_preserves_requested_model_and_deployment_labels(
    metadata_bucket: Literal["metadata", "litellm_metadata"],
    populate_other_bucket: bool,
    original_model_group: str | int | None,
    stream: bool,
) -> None:
    """
    End-to-end emit wiring for the success path.

    The label-list and factory tests prove the label exists and that the factory
    carries a value handed to it, but neither drives the real logger, so deleting
    the production api_provider=standard_logging_payload["custom_llm_provider"]
    assignment in async_log_success_event would still pass them. This drives
    async_log_success_event with a payload whose provider is openai and asserts
    the collected litellm_total_tokens_metric sample actually carries
    api_provider="openai"; it fails if that assignment is removed.
    """
    import datetime

    from litellm.integrations.prometheus import PrometheusLogger

    payload: Final = {
        "id": "t",
        "call_type": "completion",
        "response_cost": 0.001,
        "status": "success",
        "stream": stream,
        "total_tokens": 30,
        "prompt_tokens": 20,
        "completion_tokens": 10,
        "startTime": 1.0,
        "endTime": 2.0,
        "completionStartTime": 1.5,
        "model": "gpt-4o-mini",
        "model_id": "model-123",
        "model_group": "gpt-4o-mini",
        "api_base": "https://api.openai.com",
        "custom_llm_provider": "openai",
        "request_tags": [],
        "end_user": None,
        "cache_hit": False,
        "metadata": {
            "user_api_key_hash": "h",
            "user_api_key_alias": "a",
            "user_api_key_team_id": "t",
            "user_api_key_team_alias": "ta",
            "user_api_key_user_id": "u",
            "user_api_key_user_email": "e@x.com",
            "user_api_key_org_id": None,
            "user_api_key_org_alias": None,
            "requester_metadata": None,
            "user_api_key_end_user_id": None,
        },
        "hidden_params": {"litellm_overhead_time_ms": None, "additional_headers": None},
    }

    other_bucket: Final = "litellm_metadata" if metadata_bucket == "metadata" else "metadata"
    litellm_params: Final = {
        metadata_bucket: {
            "request_tag": "router",
            **({"original_model_group": original_model_group} if original_model_group is not None else {}),
        },
        **({other_bucket: {"request_tag": "client"}} if populate_other_bucket else {}),
    }
    _clear_prometheus_registry()
    try:
        logger: Final = PrometheusLogger()
        now: Final = datetime.datetime.fromtimestamp(1, tz=datetime.timezone.utc)
        await logger.async_log_success_event(
            {
                "model": "gpt-4o-mini",
                "litellm_params": litellm_params,
                "standard_logging_object": payload,
            },
            None,
            now,
            now,
        )
        request_samples: Final = _collected_samples("litellm_proxy_total_requests_metric_total")
        assert len(request_samples) == 1
        assert request_samples[0].value == 1
        expected_requested_model: Final = (
            original_model_group
            if isinstance(original_model_group, str) and original_model_group
            else payload["model_group"]
        )
        assert request_samples[0].labels["requested_model"] == expected_requested_model
        assert request_samples[0].labels["model_id"] == payload["model_id"]
        assert request_samples[0].labels["api_provider"] == payload["custom_llm_provider"]
        assert request_samples[0].labels["status_code"] == "200"
        samples: Final = _collected_samples("litellm_total_tokens_metric_total")
        assert samples, "expected litellm_total_tokens_metric to be emitted"
        assert all(s.labels.get("api_provider") == "openai" for s in samples), (
            "collected token metric must carry api_provider=openai, got "
            f"{[s.labels.get('api_provider') for s in samples]}"
        )
        assert all(sample.labels["requested_model"] == payload["model_group"] for sample in samples)
        spend_samples: Final = _collected_samples("litellm_spend_metric_total")
        assert len(spend_samples) == 1
        assert spend_samples[0].value == payload["response_cost"]
        assert spend_samples[0].labels["requested_model"] == payload["model_group"]
        assert spend_samples[0].labels["model"] == payload["model"]
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
async def test_failure_hook_emits_api_provider_value_on_failed_requests_metric():
    """
    End-to-end emit wiring for the failure path.

    async_post_call_failure_hook on a request whose model resolves to openai must
    emit litellm_proxy_failed_requests_metric with api_provider="openai". This
    fails if the api_provider assignment in the failure hook is removed, which the
    helper-only test cannot catch.
    """
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    _clear_prometheus_registry()
    try:
        logger = PrometheusLogger()
        await logger.async_post_call_failure_hook(
            request_data={"model": "gpt-4o-mini", "metadata": {}},
            original_exception=Exception("boom"),
            user_api_key_dict=UserAPIKeyAuth(token="tok"),
        )
        samples = _collected_samples("litellm_proxy_failed_requests_metric_total")
        assert samples, "expected litellm_proxy_failed_requests_metric to be emitted"
        assert any(s.labels.get("api_provider") == "openai" for s in samples), (
            "collected failed-requests metric must carry api_provider=openai, got "
            f"{[s.labels.get('api_provider') for s in samples]}"
        )
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata_id", "request_id", "logged_id", "expected"),
    (
        (None, None, "logged-deployment", "logged-deployment"),
        ("", None, "logged-deployment", "logged-deployment"),
        ("metadata-deployment", "request-deployment", "logged-deployment", "metadata-deployment"),
        (None, "request-deployment", "logged-deployment", "request-deployment"),
        (None, None, None, "None"),
    ),
)
async def test_failure_counters_keep_logged_deployment_attribution(
    metadata_id: str | None, request_id: str | None, logged_id: str | None, expected: str
) -> None:
    from fastapi import HTTPException

    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    request_data: Final[dict[str, JsonValue]] = {
        "model": "metric-test-alias",
        "metadata": {"model_info": {"id": metadata_id}},
        "model_info": {"id": request_id},
        "standard_logging_object": {"model_id": logged_id, "custom_llm_provider": "openai"},
    }
    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data=request_data,
            original_exception=HTTPException(status_code=400, detail="guardrail rejected"),
            user_api_key_dict=UserAPIKeyAuth(token="metric-test-token"),
        )
        for metric_name in ("litellm_proxy_failed_requests_metric_total", "litellm_proxy_total_requests_metric_total"):
            samples: Final = _collected_samples(metric_name)
            assert [(sample.labels["model_id"], sample.value) for sample in samples] == [
                (expected, 1.0)
            ]
    finally:
        _clear_prometheus_registry()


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
            "aimage_generation", litellm.Usage(prompt_tokens=15, total_tokens=15), 0.0, None, None, id="estimated_prompt"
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
                    json={"candidates": [{"finishReason": "STOP", "content": {"parts": [image]}}], "usageMetadata": usage},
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


@pytest.mark.asyncio
async def test_failure_hook_labels_a_cli_session_with_the_per_user_alias_not_the_login_token():
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data={"model": "gpt-4o-mini", "metadata": {}},
            original_exception=Exception("boom"),
            user_api_key_dict=UserAPIKeyAuth(
                api_key="cli-session-Qm7xJ2kP9sLw4vT1nR8yAa",
                user_id="alice",
                key_alias="cli-session-alice",
                is_session_token=True,
            ),
        )
        hashed_keys = {s.labels.get("hashed_api_key") for s in _collected_samples("litellm_proxy_failed_requests_metric_total")}
        assert hashed_keys == {"cli-session-alice"}, hashed_keys
    finally:
        _clear_prometheus_registry()


async def _failed_requests_api_provider_labels(
    request_data: dict[str, object],
    original_exception: Exception,
) -> list[str]:
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    _clear_prometheus_registry()
    try:
        await PrometheusLogger().async_post_call_failure_hook(
            request_data=request_data,
            original_exception=original_exception,
            user_api_key_dict=UserAPIKeyAuth(token="tok"),
        )
        return [
            s.labels.get("api_provider")
            for s in _collected_samples("litellm_proxy_failed_requests_metric_total")
        ]
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
async def test_failure_hook_emits_api_provider_from_pre_call_rate_limit_error_for_router_alias():
    """
    Pre-call limiters reject before a deployment lands on request_data and a
    router alias cannot be inferred from its name, so the provider the limiter
    resolved onto the exception is the only source for the label.
    """
    from litellm.exceptions import RateLimitType
    from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

    err = ProxyRateLimitError(
        detail={"error": "rpm exceeded"},
        rate_limit_type=RateLimitType.REQUESTS,
        model="openai/gpt-5.4-mini",
        llm_provider="openai",
    )

    assert await _failed_requests_api_provider_labels(
        {"model": "team-chat-model", "metadata": {}}, err
    ) == ["openai"]


@pytest.mark.asyncio
async def test_failure_hook_leaves_api_provider_unset_when_rate_limiter_could_not_resolve_provider():
    from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

    err = ProxyRateLimitError(detail={"error": "rpm exceeded"}, model="unknown-alias")

    assert await _failed_requests_api_provider_labels(
        {"model": "unknown-alias", "metadata": {}}, err
    ) == ["None"]


@pytest.mark.asyncio
async def test_failure_hook_prefers_request_data_provider_over_exception_provider():
    from litellm.exceptions import RateLimitError

    err = RateLimitError(message="upstream 429", llm_provider="openai", model="gpt-4o")

    assert await _failed_requests_api_provider_labels(
        {
            "model": "gpt-4o",
            "metadata": {},
            "litellm_params": {"custom_llm_provider": "azure"},
        },
        err,
    ) == ["azure"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type, custom_llm_provider, expected_requested_model",
    [
        (_PASS_THROUGH_CALL_TYPE, "vertex_ai", "gcp/google/gemini-2.5-flash"),
        ("acompletion", "vertex_ai", "other"),
        (_PASS_THROUGH_CALL_TYPE, "bedrock", "other"),
    ],
)
async def test_failure_hook_labels_a_pass_through_failure_with_the_router_model_the_client_requested(
    call_type: str, custom_llm_provider: str, expected_requested_model: str
):
    from unittest.mock import patch

    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.proxy._types import UserAPIKeyAuth

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gcp/google/gemini-2.5-flash",
                "litellm_params": {
                    "model": "vertex_ai/gemini-2.5-flash",
                    "vertex_project": "p",
                    "vertex_location": "us-central1",
                },
            }
        ]
    )
    _clear_prometheus_registry()
    try:
        with patch("litellm.proxy.proxy_server.llm_router", router, create=True):  # test-quality-ok: production reads proxy_server.llm_router lazily, no injection seam
            await PrometheusLogger().async_post_call_failure_hook(
                request_data={
                    "model": "gemini-2.5-flash",
                    "call_type": call_type,
                    "custom_llm_provider": custom_llm_provider,
                    "metadata": {},
                    "litellm_params": {"metadata": {"model_group": "gcp/google/gemini-2.5-flash"}},
                },
                original_exception=Exception("upstream 400"),
                user_api_key_dict=UserAPIKeyAuth(token="tok"),
            )
        assert {
            s.labels.get("requested_model") for s in _collected_samples("litellm_proxy_failed_requests_metric_total")
        } == {expected_requested_model}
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
        assert (
            model_group_label in labels
        ), f"Metric {metric_name} should contain model_group label"
        print(f"✅ {metric_name} contains model_group label")


def test_model_group_value_flows_through_deployment_metrics_label_factory():
    """
    The label being in the allow-list is necessary but not sufficient: the
    factory must also carry the value from the enum through to the emitted
    label. This would fail if the label were dropped from a metric's list or
    if the value plumbing regressed, which the allow-list assertion above
    cannot catch on its own.
    """
    from unittest.mock import MagicMock

    from litellm.integrations.prometheus import (
        PrometheusLogger,
        UserAPIKeyLabelValues,
        prometheus_label_factory,
    )

    prometheus_logger = MagicMock()
    prometheus_logger._cached_metric_labels = {}
    prometheus_logger.label_filters = {}
    prometheus_logger.get_labels_for_metric = (
        PrometheusLogger.get_labels_for_metric.__get__(prometheus_logger)
    )

    enum_values = UserAPIKeyLabelValues(
        model_group="example-model-group",
        litellm_model_name="gpt-4o-mini",
        requested_model="example-model-group",
        status_code="200",
    )

    for metric_name in [
        "litellm_deployment_total_requests",
        "litellm_deployment_success_responses",
        "litellm_deployment_failure_responses",
        "litellm_deployment_tpm_limit",
        "litellm_deployment_rpm_limit",
    ]:
        labels = prometheus_label_factory(
            supported_enum_labels=prometheus_logger.get_labels_for_metric(
                metric_name=metric_name
            ),
            enum_values=enum_values,
        )
        assert (
            labels.get("model_group") == "example-model-group"
        ), f"{metric_name} should emit model_group=example-model-group, got {labels.get('model_group')!r}"


def test_deployment_failure_metrics_emit_model_group_from_standard_logging_payload():
    """
    End-to-end emit wiring for the failure path.

    The label-list and factory tests above prove the label exists and that
    the factory carries a value handed to it, but neither drives the real
    set_llm_deployment_failure_metrics code path, so deleting the production
    model_group=model_group assignment there would still pass them. This
    calls it directly with a standard_logging_object carrying model_group and
    asserts the real litellm_deployment_failure_responses / _total_requests
    Counter series actually carry it.
    """
    from litellm.integrations.prometheus import PrometheusLogger

    _clear_prometheus_registry()
    try:
        logger = PrometheusLogger()
        logger.set_llm_deployment_failure_metrics(
            request_kwargs={
                "model": "gpt-4o-mini",
                "litellm_params": {"metadata": {}},
                "standard_logging_object": {
                    "model_group": "example-model-group",
                    "model_id": "model-123",
                    "api_base": "https://api.openai.com",
                    "request_tags": [],
                },
                "exception": Exception("boom"),
            }
        )

        for metric in (
            logger.litellm_deployment_failure_responses,
            logger.litellm_deployment_total_requests,
        ):
            index = metric._labelnames.index("model_group")
            values = {sample_key[index] for sample_key in metric._metrics}
            assert values == {"example-model-group"}, (
                f"expected model_group=example-model-group on {metric._name}, got {values}"
            )
    finally:
        _clear_prometheus_registry()


def _routed(deployment: object) -> dict[str, object]:
    return {"deployment": deployment, "model_info": {"id": "model-123"}}


@pytest.mark.parametrize(
    ("litellm_params", "logged_provider", "expected"),
    [
        pytest.param(
            {"custom_llm_provider": "bedrock", "metadata": _routed("azure/gpt-4o")},
            "vertex_ai",
            "bedrock",
            id="resolved-provider-wins",
        ),
        pytest.param(
            {"custom_llm_provider": None, "metadata": _routed("anthropic/claude-haiku-4-5")},
            "openai",
            "openai",
            id="provider-on-the-payload-wins",
        ),
        pytest.param({"metadata": _routed("azure/limited-azure")}, None, "azure", id="deployment-prefix"),
        pytest.param(
            {"litellm_metadata": _routed("anthropic/claude-haiku-4-5"), "metadata": {}},
            None,
            "anthropic",
            id="litellm-metadata-deployment",
        ),
        pytest.param(
            {"litellm_metadata": _routed("anthropic/claude-haiku-4-5"), "metadata": _routed("bedrock/converse/model")},
            None,
            "anthropic",
            id="litellm-metadata-deployment-wins",
        ),
        pytest.param(
            {"litellm_metadata": {"deployment": "bedrock/forged"}, "metadata": _routed("anthropic/claude-haiku-4-5")},
            None,
            "anthropic",
            id="routed-bucket-wins-over-a-bare-deployment",
        ),
        pytest.param({"metadata": _routed("abliteration/model")}, None, "abliteration", id="json-configured-provider"),
        pytest.param({"metadata": _routed("langfuse/my-prompt")}, None, "", id="prompt-management-deployment"),
        pytest.param({"metadata": _routed("gpt-4o")}, None, "", id="unprefixed-deployment"),
        pytest.param({"metadata": _routed("meta-llama/Llama-3")}, None, "", id="prefix-is-not-a-provider"),
        pytest.param({"metadata": _routed(5)}, None, "", id="non-string-deployment"),
        pytest.param({"metadata": {}}, None, "", id="nothing-known"),
    ],
)
def test_deployment_failure_metrics_label_the_selected_deployment_provider(litellm_params, logged_provider, expected):
    """
    A failure on a selected deployment labels api_provider with that
    deployment's provider, never the string "None" and never a guess from the
    requested model name (gpt-4o-mini here would read openai).
    """
    from litellm.integrations.prometheus import PrometheusLogger

    _clear_prometheus_registry()
    try:
        logger = PrometheusLogger()
        logger.set_llm_deployment_failure_metrics(
            request_kwargs={
                "model": "gpt-4o-mini",
                "litellm_params": litellm_params,
                "standard_logging_object": {
                    "model_group": "gpt-4o-mini",
                    "model_id": "model-123",
                    "api_base": "https://example.openai.azure.com",
                    "custom_llm_provider": logged_provider,
                    "request_tags": [],
                },
                "exception": Exception("boom"),
            }
        )

        for metric in (
            logger.litellm_deployment_failure_responses,
            logger.litellm_deployment_total_requests,
        ):
            index = metric._labelnames.index("api_provider")
            values = {sample_key[index] for sample_key in metric._metrics}
            assert values == {expected}, f"expected api_provider={expected!r} on {metric._name}, got {values}"
    finally:
        _clear_prometheus_registry()


def test_deployment_failure_metrics_label_a_custom_provider_deployment(monkeypatch):
    from litellm.integrations.prometheus import PrometheusLogger

    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "in-house", "custom_handler": object()}])
    _clear_prometheus_registry()
    try:
        logger = PrometheusLogger()
        logger.set_llm_deployment_failure_metrics(
            request_kwargs={
                "model": "gpt-4o-mini",
                "litellm_params": {"metadata": _routed("in-house/model")},
                "standard_logging_object": {
                    "model_group": "gpt-4o-mini",
                    "model_id": "model-123",
                    "api_base": "https://in-house.example",
                    "request_tags": [],
                },
                "exception": Exception("boom"),
            }
        )

        index = logger.litellm_deployment_failure_responses._labelnames.index("api_provider")
        values = {sample_key[index] for sample_key in logger.litellm_deployment_failure_responses._metrics}
        assert values == {"in-house"}
    finally:
        _clear_prometheus_registry()


def test_deployment_tpm_rpm_limit_metrics_emit_model_group_from_enum_values():
    """
    End-to-end emit wiring for the tpm/rpm limit gauges.

    _set_deployment_tpm_rpm_limit_metrics used to build its own
    UserAPIKeyLabelValues with no model_group parameter at all, dropping the
    value even though its only caller (set_llm_deployment_success_metrics)
    already had it on enum_values. This drives set_llm_deployment_success_metrics
    directly with a deployment that has tpm/rpm configured and asserts the real
    litellm_deployment_tpm_limit / litellm_deployment_rpm_limit Gauge series
    carry model_group; it fails if that plumbing is removed.
    """
    import datetime

    from litellm.integrations.prometheus import PrometheusLogger, UserAPIKeyLabelValues

    _clear_prometheus_registry()
    try:
        logger = PrometheusLogger()
        now = datetime.datetime.now()
        enum_values = UserAPIKeyLabelValues(
            model_group="example-model-group",
            litellm_model_name="gpt-4o-mini",
            requested_model="example-model-group",
            status_code="200",
        )
        logger.set_llm_deployment_success_metrics(
            request_kwargs={
                "model": "gpt-4o-mini",
                "litellm_params": {"metadata": {"model_info": {"id": "model-123", "tpm": 1000, "rpm": 10}}},
                "standard_logging_object": {
                    "model_group": "example-model-group",
                    "model_id": "model-123",
                    "api_base": "https://api.openai.com",
                    "hidden_params": {"additional_headers": None, "litellm_overhead_time_ms": None},
                },
            },
            start_time=now,
            end_time=now,
            enum_values=enum_values,
        )

        for metric in (logger.litellm_deployment_tpm_limit, logger.litellm_deployment_rpm_limit):
            index = metric._labelnames.index("model_group")
            values = {sample_key[index] for sample_key in metric._metrics}
            assert values == {"example-model-group"}, (
                f"expected model_group=example-model-group on {metric._name}, got {values}"
            )
    finally:
        _clear_prometheus_registry()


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
        assert (
            model_group_label in labels
        ), f"Metric {metric_name} should contain model_group label"
        print(f"✅ {metric_name} contains model_group label")


def test_model_group_value_flows_through_latency_metrics_label_factory():
    """
    The label being in the allow-list is necessary but not sufficient: the
    factory must also carry the value from the enum through to the emitted
    label. This would fail if the label were dropped from a metric's list or
    if the value plumbing regressed, which the allow-list assertion above
    cannot catch on its own.
    """
    from unittest.mock import MagicMock

    from litellm.integrations.prometheus import (
        PrometheusLogger,
        UserAPIKeyLabelValues,
        prometheus_label_factory,
    )

    prometheus_logger = MagicMock()
    prometheus_logger._cached_metric_labels = {}
    prometheus_logger.label_filters = {}
    prometheus_logger.get_labels_for_metric = (
        PrometheusLogger.get_labels_for_metric.__get__(prometheus_logger)
    )

    enum_values = UserAPIKeyLabelValues(
        model_group="example-model-group",
        litellm_model_name="gpt-4o-mini",
        requested_model="example-model-group",
        status_code="200",
    )

    for metric_name in [
        "litellm_llm_api_latency_metric",
        "litellm_llm_api_time_to_first_token_metric",
        "litellm_request_total_latency_metric",
        "litellm_deployment_latency_per_output_token",
    ]:
        labels = prometheus_label_factory(
            supported_enum_labels=prometheus_logger.get_labels_for_metric(
                metric_name=metric_name
            ),
            enum_values=enum_values,
        )
        assert (
            labels.get("model_group") == "example-model-group"
        ), f"{metric_name} should emit model_group=example-model-group, got {labels.get('model_group')!r}"


def test_latency_metrics_emit_model_group_from_set_latency_metrics():
    """
    End-to-end emit wiring for _set_latency_metrics.

    The label-list and factory tests above prove the label exists and that
    the factory carries a value handed to it, but neither drives the real
    _set_latency_metrics code path, so deleting the production model_group
    plumbing there would still pass them. This calls it directly with a
    streaming request (so the time-to-first-token branch also fires) and
    asserts the real litellm_llm_api_latency_metric,
    litellm_llm_api_time_to_first_token_metric and
    litellm_request_total_latency_metric Histogram series actually carry it.
    """
    import datetime

    from litellm.integrations.prometheus import PrometheusLogger, UserAPIKeyLabelValues

    _clear_prometheus_registry()
    try:
        logger = PrometheusLogger()
        start_time = datetime.datetime(2024, 1, 1, 0, 0, 0)
        api_call_start_time = datetime.datetime(2024, 1, 1, 0, 0, 1)
        completion_start_time = datetime.datetime(2024, 1, 1, 0, 0, 2)
        end_time = datetime.datetime(2024, 1, 1, 0, 0, 3)

        enum_values = UserAPIKeyLabelValues(
            model_group="example-model-group",
            litellm_model_name="gpt-4o-mini",
            requested_model="example-model-group",
            status_code="200",
        )

        logger._set_latency_metrics(
            kwargs={
                "start_time": start_time,
                "end_time": end_time,
                "api_call_start_time": api_call_start_time,
                "completion_start_time": completion_start_time,
                "stream": True,
                "litellm_params": {"metadata": {}},
            },
            model="gpt-4o-mini",
            user_api_key=None,
            user_api_key_alias=None,
            user_api_team=None,
            user_api_team_alias=None,
            enum_values=enum_values,
        )

        for metric in (
            logger.litellm_llm_api_latency_metric,
            logger.litellm_llm_api_time_to_first_token_metric,
            logger.litellm_request_total_latency_metric,
        ):
            index = metric._labelnames.index("model_group")
            values = {sample_key[index] for sample_key in metric._metrics}
            assert values == {"example-model-group"}, (
                f"expected model_group=example-model-group on {metric._name}, got {values}"
            )
    finally:
        _clear_prometheus_registry()


def test_deployment_latency_per_output_token_emits_model_group_from_enum_values():
    """
    End-to-end emit wiring for litellm_deployment_latency_per_output_token.

    Drives set_llm_deployment_success_metrics directly (its only caller) with
    output_tokens > 0 so the latency-per-token branch fires, and asserts the
    real Histogram series carries model_group; fails if that label-list
    addition or the enum_values plumbing is removed.
    """
    import datetime

    from litellm.integrations.prometheus import PrometheusLogger, UserAPIKeyLabelValues

    _clear_prometheus_registry()
    try:
        logger = PrometheusLogger()
        start_time = datetime.datetime(2024, 1, 1, 0, 0, 0)
        end_time = datetime.datetime(2024, 1, 1, 0, 0, 2)
        enum_values = UserAPIKeyLabelValues(
            model_group="example-model-group",
            litellm_model_name="gpt-4o-mini",
            requested_model="example-model-group",
            status_code="200",
        )
        logger.set_llm_deployment_success_metrics(
            request_kwargs={
                "model": "gpt-4o-mini",
                "litellm_params": {"metadata": {"model_info": {"id": "model-123"}}},
                "standard_logging_object": {
                    "model_group": "example-model-group",
                    "model_id": "model-123",
                    "api_base": "https://api.openai.com",
                    "hidden_params": {"additional_headers": None, "litellm_overhead_time_ms": None},
                },
            },
            start_time=start_time,
            end_time=end_time,
            enum_values=enum_values,
            output_tokens=10.0,
        )

        metric = logger.litellm_deployment_latency_per_output_token
        index = metric._labelnames.index("model_group")
        values = {sample_key[index] for sample_key in metric._metrics}
        assert values == {"example-model-group"}, (
            f"expected model_group=example-model-group on {metric._name}, got {values}"
        )
    finally:
        _clear_prometheus_registry()


_BEFORE_START: Final = datetime(2026, 1, 1, 0, 0, 9)
_REQUEST_START: Final = datetime(2026, 1, 1, 0, 0, 10)
_FIRST_CHUNK: Final = datetime(2026, 1, 1, 0, 0, 12)
_REQUEST_END: Final = datetime(2026, 1, 1, 0, 0, 20)
_AFTER_END: Final = datetime(2026, 1, 1, 0, 0, 21)


@pytest.mark.parametrize(
    ("request_timing", "output_tokens", "seconds_per_token"),
    [
        pytest.param({"stream": True, "completion_start_time": _FIRST_CHUNK}, 5, [2.0], id="stream"),
        pytest.param({"stream": True, "completion_start_time": _REQUEST_START}, 5, [2.5], id="first-chunk-at-start"),
        pytest.param({"stream": True, "completion_start_time": _FIRST_CHUNK}, 2, [8.0], id="stream-of-two-tokens"),
        pytest.param({"stream": True, "completion_start_time": _FIRST_CHUNK}, 1, [], id="stream-of-one-token"),
        pytest.param({"stream": True}, 5, [], id="stream-without-first-chunk"),
        pytest.param({"stream": True, "completion_start_time": None}, 5, [], id="stream-with-unset-first-chunk"),
        pytest.param({"stream": True, "completion_start_time": _REQUEST_END}, 5, [], id="first-chunk-at-end"),
        pytest.param({"stream": True, "completion_start_time": _BEFORE_START}, 5, [], id="first-chunk-before-start"),
        pytest.param({"stream": True, "completion_start_time": _AFTER_END}, 5, [], id="first-chunk-after-end"),
        pytest.param({}, 5, [2.0], id="whole-response"),
        pytest.param({}, 1, [10.0], id="whole-response-of-one-token"),
        pytest.param({}, 0, [], id="whole-response-of-no-tokens"),
        pytest.param({"completion_start_time": _FIRST_CHUNK}, 5, [2.0], id="whole-response-with-first-chunk"),
    ],
)
def test_deployment_success_observes_seconds_per_output_token(
    request_timing: dict[str, bool | datetime | None],
    output_tokens: int,
    seconds_per_token: list[float],
    caplog: pytest.LogCaptureFixture,
) -> None:
    from litellm.integrations.prometheus import PrometheusLogger, UserAPIKeyLabelValues

    _clear_prometheus_registry()
    try:
        PrometheusLogger().set_llm_deployment_success_metrics(
            request_kwargs={
                "model": "gpt-4o-mini",
                "litellm_params": {"metadata": {"model_info": {"id": "model-123"}}},
                "standard_logging_object": {
                    "model_group": "example-model-group",
                    "model_id": "model-123",
                    "api_base": "https://api.openai.com",
                    "hidden_params": {"additional_headers": None, "litellm_overhead_time_ms": None},
                },
                **request_timing,
            },
            start_time=_REQUEST_START,
            end_time=_REQUEST_END,
            enum_values=UserAPIKeyLabelValues(model_group="example-model-group", litellm_model_name="gpt-4o-mini"),
            output_tokens=output_tokens,
        )

        observed: Final = [
            sample.value for sample in _collected_samples("litellm_deployment_latency_per_output_token_sum")
        ]
        assert observed == seconds_per_token
        succeeded: Final = _collected_samples("litellm_deployment_success_responses_total")
        assert [sample.value for sample in succeeded] == [1.0]
        assert [record.getMessage() for record in caplog.records if record.levelname == "ERROR"] == []
    finally:
        _clear_prometheus_registry()


if __name__ == "__main__":
    test_user_email_in_required_metrics()
    test_user_email_label_exists()
    test_prometheus_metric_labels_structure()
    test_route_normalization_for_responses_api()
    test_route_normalization_for_sub_routes()
    test_route_normalization_preserves_static_routes()
    test_route_normalization_other_dynamic_apis()
    test_prometheus_metrics_use_normalized_routes()
    test_prometheus_label_value_sanitization()
    test_prometheus_label_value_sanitization_unicode_paragraph_separator()
    test_prometheus_label_value_sanitization_none()
    test_prometheus_label_value_sanitization_non_string_types()
    print("\n✅ All prometheus label tests passed!")


@pytest.mark.parametrize("excluded", [False, True])
def test_routed_attempt_counter_keeps_phase_kind_and_result_together(
    monkeypatch: pytest.MonkeyPatch, excluded: bool
) -> None:
    from prometheus_client import REGISTRY

    from litellm.integrations.prometheus import PrometheusLogger

    metric: Final = "litellm_deployment_attempts_total"
    monkeypatch.setattr(litellm, "prometheus_exclude_metrics", [metric] if excluded else [])
    _clear_prometheus_registry()
    try:
        logger: Final = PrometheusLogger()
        logger.record_deployment_attempt("error", model_group="primary-chat", phase="primary", attempt_kind="initial")
        logger.record_deployment_attempt("error", model_group="fallback-chat", phase="fallback", attempt_kind="initial")
        logger.record_deployment_attempt("success", model_group="fallback-chat", phase="fallback", attempt_kind="retry")
        logger.record_deployment_attempt("error", model_group=None, phase="primary", attempt_kind="initial")
        expected: Final = None if excluded else 1.0
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "primary-chat", "phase": "primary", "attempt_kind": "initial", "result": "error"},
            )
            == expected
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "fallback-chat", "phase": "fallback", "attempt_kind": "initial", "result": "error"},
            )
            == expected
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "fallback-chat", "phase": "fallback", "attempt_kind": "retry", "result": "success"},
            )
            == expected
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "other", "phase": "primary", "attempt_kind": "initial", "result": "error"},
            )
            == expected
        )
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
async def test_router_attempt_counter_bounds_model_group_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    from prometheus_client import REGISTRY

    from litellm.integrations.prometheus import PrometheusLogger

    metric: Final = "litellm_deployment_attempts_total"
    _clear_prometheus_registry()
    logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])

    try:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "primary-group",
                    "litellm_params": {
                        "model": "openai/fail-primary",
                        "api_key": "k",
                        "mock_response": "litellm.InternalServerError",
                    },
                },
                {
                    "model_name": "fallback-group",
                    "litellm_params": {
                        "model": "openai/ok-fallback",
                        "api_key": "k",
                        "mock_response": "ok",
                    },
                },
                {
                    "model_name": "openai/*",
                    "litellm_params": {
                        "model": "openai/*",
                        "api_key": "k",
                        "mock_response": "ok",
                    },
                },
            ],
            num_retries=1,
            retry_after=0,
            disable_cooldowns=True,
            fallbacks=[{"primary-group": ["fallback-group"]}],
        )
        router.default_deployment = {
            "model_name": "default-wildcard",
            "litellm_params": {
                "model": "openai/default-model",
                "custom_llm_provider": "openai",
                "api_key": "k",
                "mock_response": "ok",
            },
            "model_info": {"id": "default-id"},
        }

        await router.acompletion(model="primary-group", messages=[{"role": "user", "content": "hi"}])
        await router.acompletion(model="openai/caller-a", messages=[{"role": "user", "content": "hi"}])
        await router.acompletion(model="openai/caller-b", messages=[{"role": "user", "content": "hi"}])
        await router.acompletion(model="unconfigured-a", messages=[{"role": "user", "content": "hi"}])
        await router.acompletion(model="unconfigured-b", messages=[{"role": "user", "content": "hi"}])

        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "primary-group", "phase": "primary", "attempt_kind": "initial", "result": "error"},
            )
            == 1.0
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "primary-group", "phase": "primary", "attempt_kind": "retry", "result": "error"},
            )
            == 1.0
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "fallback-group", "phase": "fallback", "attempt_kind": "initial", "result": "success"},
            )
            == 1.0
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "openai/*", "phase": "primary", "attempt_kind": "initial", "result": "success"},
            )
            == 2.0
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "openai/caller-a", "phase": "primary", "attempt_kind": "initial", "result": "success"},
            )
            is None
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "other", "phase": "primary", "attempt_kind": "initial", "result": "success"},
            )
            == 2.0
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "unconfigured-a", "phase": "primary", "attempt_kind": "initial", "result": "success"},
            )
            is None
        )
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
async def test_router_streaming_attempt_counter_records_retries_fallbacks_and_cancellations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from prometheus_client import REGISTRY

    from litellm.integrations.prometheus import PrometheusLogger

    metric: Final = "litellm_deployment_attempts_total"
    _clear_prometheus_registry()
    logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])

    try:
        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "stream-primary",
                    "litellm_params": {
                        "model": "openai/fail-stream",
                        "api_key": "k",
                        "mock_response": "litellm.InternalServerError",
                    },
                },
                {
                    "model_name": "stream-fallback",
                    "litellm_params": {
                        "model": "openai/ok-stream",
                        "api_key": "k",
                        "mock_response": "hello streaming world",
                    },
                },
                {
                    "model_name": "stream-cancel",
                    "litellm_params": {
                        "model": "openai/cancel-stream",
                        "api_key": "k",
                        "mock_response": "one two three four five",
                    },
                },
            ],
            num_retries=2,
            retry_after=0,
            disable_cooldowns=True,
            fallbacks=[{"stream-primary": ["stream-fallback"]}],
        )

        # Primary fails initial + 2 retries, then fallback streams to completion.
        fallback_stream: Final = await router.acompletion(
            model="stream-primary",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        chunks: Final = [chunk async for chunk in fallback_stream]
        assert chunks

        # Client closes stream early after reading first chunk -> cancelled.
        cancelled_stream: Final = await router.acompletion(
            model="stream-cancel",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        _ = await cancelled_stream.__anext__()
        await cancelled_stream.aclose()

        # Client closes stream before reading any chunk -> cancelled.
        unstarted_stream: Final = await router.acompletion(
            model="stream-cancel",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        await unstarted_stream.aclose()

        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "stream-primary", "phase": "primary", "attempt_kind": "initial", "result": "error"},
            )
            == 1.0
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "stream-primary", "phase": "primary", "attempt_kind": "retry", "result": "error"},
            )
            == 2.0
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "stream-fallback", "phase": "fallback", "attempt_kind": "initial", "result": "success"},
            )
            == 1.0
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "stream-cancel", "phase": "primary", "attempt_kind": "initial", "result": "cancelled"},
            )
            == 2.0
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "stream-cancel", "phase": "primary", "attempt_kind": "initial", "result": "success"},
            )
            is None
        )
    finally:
        _clear_prometheus_registry()


@pytest.mark.asyncio
async def test_router_streaming_attempt_counter_records_mid_stream_error_once() -> None:
    from collections.abc import AsyncIterator
    from types import SimpleNamespace

    from prometheus_client import REGISTRY

    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.router_rust.invoke.streaming import StreamAttempt, open_attempt_stream
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    metric: Final = "litellm_deployment_attempts_total"
    _clear_prometheus_registry()
    logger: Final = PrometheusLogger()

    async def broken_chunks() -> AsyncIterator[ModelResponseStream]:
        yield ModelResponseStream(
            id="chatcmpl-mid-err",
            model="gpt-4o-mini",
            choices=[StreamingChoices(index=0, delta=Delta(content="partial"), finish_reason=None)],
        )
        raise RuntimeError("upstream stream reset")

    class _PassthroughStream(CustomStreamWrapper):
        def __init__(self) -> None:
            self.completion_stream = broken_chunks()
            self.make_call = None
            self.model = "gpt-4o-mini"
            self.custom_llm_provider = "openai"
            self.logging_obj = SimpleNamespace(model_call_details={})  # pyright: ignore[reportAttributeAccessIssue]  # minimal logging stub for CustomStreamWrapper init
            self.chunks = []
            self._hidden_params = {}
            self._response_headers = None

        def __aiter__(self) -> AsyncIterator[ModelResponseStream]:
            return self.completion_stream

    async def _noop_report(*_args: object, **_kwargs: object) -> None:
        return None

    fake_core: Final = SimpleNamespace(
        outcome_callbacks=lambda *_a, **_kw: {"success": False, "failure": False},
        report_stream_failure=_noop_report,
    )
    logging_obj: Final = SimpleNamespace(_has_logged_async_failure=True)
    attempt: Final = StreamAttempt(
        core=fake_core,  # pyright: ignore[reportArgumentType]  # minimal stub for stream outcome recording
        op="acompletion",
        request={"model": "mid-err-group", "stream": True},
        kwargs={"model": "openai/gpt-4o-mini", "stream": True, "litellm_logging_obj": logging_obj},
        group="mid-err-group",
        order=None,
        depth=0,
        level=0,
        deployment_id="dep-1",
        attempted_retries=1,
        attempt_recorder=lambda result: logger.record_deployment_attempt(
            result, model_group="mid-err-group", phase="primary", attempt_kind="retry"
        ),
    )

    try:
        wrapped: Final = await open_attempt_stream(attempt, _PassthroughStream(), first_output=None)
        assert isinstance(wrapped, CustomStreamWrapper)
        assert isinstance(await wrapped.__anext__(), ModelResponseStream)
        with pytest.raises(RuntimeError, match="upstream stream reset"):
            await wrapped.__anext__()
        await wrapped.aclose()
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "mid-err-group", "phase": "primary", "attempt_kind": "retry", "result": "error"},
            )
            == 1.0
        )
        assert (
            REGISTRY.get_sample_value(
                metric,
                {"model_group": "mid-err-group", "phase": "primary", "attempt_kind": "retry", "result": "cancelled"},
            )
            is None
        )
    finally:
        _clear_prometheus_registry()
