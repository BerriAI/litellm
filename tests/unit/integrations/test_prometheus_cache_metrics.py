"""
Unit tests for cache Prometheus metrics.

Run with: uv run pytest tests/unit/integrations/test_prometheus_cache_metrics.py -v
"""

import pytest
from unittest.mock import MagicMock, patch
from prometheus_client import REGISTRY

from litellm.integrations.prometheus import PrometheusLogger
from litellm.types.integrations.prometheus import UserAPIKeyLabelValues


class TestPrometheusCacheMetrics:
    """Tests for cache-related Prometheus metrics"""

    @pytest.fixture
    def sample_enum_values(self):
        """Create sample enum values for labels"""
        return UserAPIKeyLabelValues(
            end_user="test-end-user",
            hashed_api_key="test-key-hash",
            api_key_alias="test-key-alias",
            team="test-team",
            team_alias="test-team-alias",
            user="test-user",
            model="gpt-3.5-turbo",
        )

    def test_cache_metrics_defined_in_types(self):
        """Test that cache metrics are defined in DEFINED_PROMETHEUS_METRICS"""
        from litellm.types.integrations.prometheus import DEFINED_PROMETHEUS_METRICS
        from typing import get_args

        defined_metrics = get_args(DEFINED_PROMETHEUS_METRICS)

        assert "litellm_cache_hits_metric" in defined_metrics
        assert "litellm_cache_misses_metric" in defined_metrics
        assert "litellm_cached_tokens_metric" in defined_metrics
        assert "litellm_provider_cache_read_input_tokens_metric" in defined_metrics
        assert "litellm_provider_cache_creation_input_tokens_metric" in defined_metrics

    def test_cache_metric_labels_defined(self):
        """Test that cache metric labels are properly defined"""
        from litellm.types.integrations.prometheus import PrometheusMetricLabels

        # Verify labels are defined for each cache metric
        assert hasattr(PrometheusMetricLabels, "litellm_cache_hits_metric")
        assert hasattr(PrometheusMetricLabels, "litellm_cache_misses_metric")
        assert hasattr(PrometheusMetricLabels, "litellm_cached_tokens_metric")
        assert hasattr(
            PrometheusMetricLabels, "litellm_provider_cache_read_input_tokens_metric"
        )
        assert hasattr(
            PrometheusMetricLabels,
            "litellm_provider_cache_creation_input_tokens_metric",
        )

        # Verify labels include expected keys
        expected_labels = [
            "model",
            "hashed_api_key",
            "api_key_alias",
            "team",
            "team_alias",
            "end_user",
            "user",
        ]
        for label in expected_labels:
            assert label in PrometheusMetricLabels.litellm_cache_hits_metric
            assert label in PrometheusMetricLabels.litellm_cache_misses_metric
            assert label in PrometheusMetricLabels.litellm_cached_tokens_metric
            assert (
                label
                in PrometheusMetricLabels.litellm_provider_cache_read_input_tokens_metric
            )
            assert (
                label
                in PrometheusMetricLabels.litellm_provider_cache_creation_input_tokens_metric
            )

    def test_increment_cache_metrics_on_cache_hit(self, sample_enum_values):
        """Test that cache hit increments the correct metrics"""
        # Create mock for PrometheusLogger instance
        mock_logger = MagicMock()

        # Import the method directly and bind it to our mock
        from litellm.integrations.prometheus import PrometheusLogger

        # Create a mock standard logging payload with cache_hit=True
        standard_logging_payload = {
            "cache_hit": True,
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "model_group": "openai",
            "request_tags": [],
            "metadata": {
                "usage_object": {
                    "cache_read_input_tokens": 25,
                    "cache_creation_input_tokens": 10,
                }
            },
        }

        # Create mock metrics
        mock_logger.litellm_cache_hits_metric = MagicMock()
        mock_logger.litellm_cache_misses_metric = MagicMock()
        mock_logger.litellm_cached_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_read_input_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_creation_input_tokens_metric = MagicMock()
        mock_logger.get_labels_for_metric = MagicMock(
            return_value=[
                "model",
                "hashed_api_key",
                "api_key_alias",
                "team",
                "team_alias",
                "end_user",
                "user",
            ]
        )

        # Call the method using unbound method approach
        PrometheusLogger._increment_cache_metrics(
            mock_logger,
            standard_logging_payload=standard_logging_payload,
            enum_values=sample_enum_values,
        )

        # Verify cache hits metric was incremented
        mock_logger.litellm_cache_hits_metric.labels.assert_called()
        mock_logger.litellm_cache_hits_metric.labels().inc.assert_called_once()

        # Verify cached tokens metric was incremented with total_tokens
        mock_logger.litellm_cached_tokens_metric.labels.assert_called()
        mock_logger.litellm_cached_tokens_metric.labels().inc.assert_called_once_with(
            100
        )

        # Verify cache misses metric was NOT called
        mock_logger.litellm_cache_misses_metric.labels.assert_not_called()

        mock_logger.litellm_provider_cache_read_input_tokens_metric.labels().inc.assert_not_called()
        mock_logger.litellm_provider_cache_creation_input_tokens_metric.labels().inc.assert_not_called()

    def test_increment_cache_metrics_on_cache_miss(self, sample_enum_values):
        """Test that cache miss increments the correct metrics"""
        # Create mock for PrometheusLogger instance
        mock_logger = MagicMock()

        from litellm.integrations.prometheus import PrometheusLogger

        # Create a mock standard logging payload with cache_hit=False
        standard_logging_payload = {
            "cache_hit": False,
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "model_group": "openai",
            "request_tags": [],
            "metadata": {
                "usage_object": {
                    # Explicit provider field absent -> fallback should use prompt_tokens_details.cached_tokens
                    "prompt_tokens_details": {"cached_tokens": 20},
                }
            },
        }

        # Create mock metrics
        mock_logger.litellm_cache_hits_metric = MagicMock()
        mock_logger.litellm_cache_misses_metric = MagicMock()
        mock_logger.litellm_cached_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_read_input_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_creation_input_tokens_metric = MagicMock()
        mock_logger.get_labels_for_metric = MagicMock(
            return_value=[
                "model",
                "hashed_api_key",
                "api_key_alias",
                "team",
                "team_alias",
                "end_user",
                "user",
            ]
        )

        # Call the method
        PrometheusLogger._increment_cache_metrics(
            mock_logger,
            standard_logging_payload=standard_logging_payload,
            enum_values=sample_enum_values,
        )

        # Verify cache misses metric was incremented
        mock_logger.litellm_cache_misses_metric.labels.assert_called()
        mock_logger.litellm_cache_misses_metric.labels().inc.assert_called_once()

        # Verify cache hits and cached tokens metrics were NOT called
        mock_logger.litellm_cache_hits_metric.labels.assert_not_called()
        mock_logger.litellm_cached_tokens_metric.labels.assert_not_called()

        # Provider prompt caching metrics should still be emitted
        mock_logger.litellm_provider_cache_read_input_tokens_metric.labels().inc.assert_called_once_with(
            20
        )
        mock_logger.litellm_provider_cache_creation_input_tokens_metric.labels.assert_not_called()

    def test_provider_cache_read_does_not_fallback_on_explicit_zero(
        self, sample_enum_values
    ):
        """Explicit cache_read_input_tokens=0 must not trigger fallback to cached_tokens."""
        mock_logger = MagicMock()

        from litellm.integrations.prometheus import PrometheusLogger

        standard_logging_payload = {
            "cache_hit": False,
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "model_group": "openai",
            "request_tags": [],
            "metadata": {
                "usage_object": {
                    "cache_read_input_tokens": 0,
                    "prompt_tokens_details": {"cached_tokens": 20},
                }
            },
        }

        mock_logger.litellm_cache_hits_metric = MagicMock()
        mock_logger.litellm_cache_misses_metric = MagicMock()
        mock_logger.litellm_cached_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_read_input_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_creation_input_tokens_metric = MagicMock()
        mock_logger.get_labels_for_metric = MagicMock(
            return_value=[
                "model",
                "hashed_api_key",
                "api_key_alias",
                "team",
                "team_alias",
                "end_user",
                "user",
            ]
        )

        PrometheusLogger._increment_cache_metrics(
            mock_logger,
            standard_logging_payload=standard_logging_payload,
            enum_values=sample_enum_values,
        )

        # Should not emit read metric, because explicit provider value is zero.
        mock_logger.litellm_provider_cache_read_input_tokens_metric.labels.assert_not_called()

    def test_provider_cache_creation_fallback_to_cache_write_tokens(
        self, sample_enum_values
    ):
        """OpenAI-style usage (prompt_tokens_details.cache_write_tokens, no top-level
        cache_creation_input_tokens) must populate the provider cache creation metric."""
        mock_logger = MagicMock()

        from litellm.integrations.prometheus import PrometheusLogger

        standard_logging_payload = {
            "cache_hit": False,
            "total_tokens": 12100,
            "prompt_tokens": 12000,
            "completion_tokens": 100,
            "model_group": "openai",
            "request_tags": [],
            "metadata": {
                "usage_object": {
                    "prompt_tokens_details": {
                        "cached_tokens": 0,
                        "cache_write_tokens": 800,
                    },
                }
            },
        }

        mock_logger.litellm_cache_hits_metric = MagicMock()
        mock_logger.litellm_cache_misses_metric = MagicMock()
        mock_logger.litellm_cached_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_read_input_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_creation_input_tokens_metric = MagicMock()
        mock_logger.get_labels_for_metric = MagicMock(
            return_value=[
                "model",
                "hashed_api_key",
                "api_key_alias",
                "team",
                "team_alias",
                "end_user",
                "user",
            ]
        )

        PrometheusLogger._increment_cache_metrics(
            mock_logger,
            standard_logging_payload=standard_logging_payload,
            enum_values=sample_enum_values,
        )

        mock_logger.litellm_provider_cache_creation_input_tokens_metric.labels().inc.assert_called_once_with(
            800
        )

    def test_provider_cache_creation_fallback_to_cache_creation_tokens(
        self, sample_enum_values
    ):
        """Normalized litellm usage dumps carry cache_creation_tokens in
        prompt_tokens_details; the fallback must read it when cache_write_tokens is absent."""
        mock_logger = MagicMock()

        from litellm.integrations.prometheus import PrometheusLogger

        standard_logging_payload = {
            "cache_hit": False,
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "model_group": "openai",
            "request_tags": [],
            "metadata": {
                "usage_object": {
                    "prompt_tokens_details": {"cache_creation_tokens": 42},
                }
            },
        }

        mock_logger.litellm_cache_hits_metric = MagicMock()
        mock_logger.litellm_cache_misses_metric = MagicMock()
        mock_logger.litellm_cached_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_read_input_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_creation_input_tokens_metric = MagicMock()
        mock_logger.get_labels_for_metric = MagicMock(
            return_value=[
                "model",
                "hashed_api_key",
                "api_key_alias",
                "team",
                "team_alias",
                "end_user",
                "user",
            ]
        )

        PrometheusLogger._increment_cache_metrics(
            mock_logger,
            standard_logging_payload=standard_logging_payload,
            enum_values=sample_enum_values,
        )

        mock_logger.litellm_provider_cache_creation_input_tokens_metric.labels().inc.assert_called_once_with(
            42
        )

    def test_provider_cache_creation_does_not_fallback_on_explicit_zero(
        self, sample_enum_values
    ):
        """Explicit cache_creation_input_tokens=0 must not trigger fallback to
        prompt_tokens_details, mirroring the cache-read semantics."""
        mock_logger = MagicMock()

        from litellm.integrations.prometheus import PrometheusLogger

        standard_logging_payload = {
            "cache_hit": False,
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "model_group": "openai",
            "request_tags": [],
            "metadata": {
                "usage_object": {
                    "cache_creation_input_tokens": 0,
                    "prompt_tokens_details": {"cache_write_tokens": 800},
                }
            },
        }

        mock_logger.litellm_cache_hits_metric = MagicMock()
        mock_logger.litellm_cache_misses_metric = MagicMock()
        mock_logger.litellm_cached_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_read_input_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_creation_input_tokens_metric = MagicMock()
        mock_logger.get_labels_for_metric = MagicMock(
            return_value=[
                "model",
                "hashed_api_key",
                "api_key_alias",
                "team",
                "team_alias",
                "end_user",
                "user",
            ]
        )

        PrometheusLogger._increment_cache_metrics(
            mock_logger,
            standard_logging_payload=standard_logging_payload,
            enum_values=sample_enum_values,
        )

        mock_logger.litellm_provider_cache_creation_input_tokens_metric.labels.assert_not_called()

    def test_increment_cache_metrics_when_cache_hit_is_none(self, sample_enum_values):
        """Test that no metrics are incremented when cache_hit is None"""
        # Create mock for PrometheusLogger instance
        mock_logger = MagicMock()

        from litellm.integrations.prometheus import PrometheusLogger

        # Create a mock standard logging payload with cache_hit=None
        standard_logging_payload = {
            "cache_hit": None,
            "total_tokens": 100,
            "prompt_tokens": 50,
            "completion_tokens": 50,
            "model_group": "openai",
            "request_tags": [],
            "metadata": {
                "usage_object": {
                    "cache_read_input_tokens": 25,
                }
            },
        }

        # Create mock metrics
        mock_logger.litellm_cache_hits_metric = MagicMock()
        mock_logger.litellm_cache_misses_metric = MagicMock()
        mock_logger.litellm_cached_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_read_input_tokens_metric = MagicMock()
        mock_logger.litellm_provider_cache_creation_input_tokens_metric = MagicMock()
        mock_logger.get_labels_for_metric = MagicMock(
            return_value=[
                "model",
                "hashed_api_key",
                "api_key_alias",
                "team",
                "team_alias",
                "end_user",
                "user",
            ]
        )

        # Call the method
        PrometheusLogger._increment_cache_metrics(
            mock_logger,
            standard_logging_payload=standard_logging_payload,
            enum_values=sample_enum_values,
        )

        # Verify NO metrics were called
        mock_logger.litellm_cache_hits_metric.labels.assert_not_called()
        mock_logger.litellm_cache_misses_metric.labels.assert_not_called()
        mock_logger.litellm_cached_tokens_metric.labels.assert_not_called()

        # Provider prompt caching metrics should still be emitted
        mock_logger.litellm_provider_cache_read_input_tokens_metric.labels().inc.assert_called_once_with(
            25
        )
        mock_logger.litellm_provider_cache_creation_input_tokens_metric.labels.assert_not_called()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def _unregister_all_collectors() -> None:
    for collector in tuple(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # prometheus_client has no public reset
        REGISTRY.unregister(collector)


@pytest.fixture
def prometheus_logger():
    _unregister_all_collectors()
    yield PrometheusLogger()
    _unregister_all_collectors()


def _counter_total(logger: PrometheusLogger, name: str) -> float:
    return sum(
        sample.value
        for family in getattr(logger, name).collect()
        for sample in family.samples
        if sample.name.endswith("_total")
    )


def _record_request(logger: PrometheusLogger, *, cache_hit: bool) -> None:
    payload = {
        "cache_hit": cache_hit,
        "total_tokens": 100,
        "prompt_tokens": 80,
        "completion_tokens": 20,
        "model_group": "cache-repro",
        "request_tags": [],
        "metadata": {
            "usage_object": {
                "prompt_tokens": 80,
                "completion_tokens": 20,
                "total_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 25, "cache_creation_tokens": 10},
            }
        },
    }
    enum_values = UserAPIKeyLabelValues(model="cache-repro", hashed_api_key="key-hash", team="team")
    logger._increment_token_detail_metrics(standard_logging_payload=payload, enum_values=enum_values)
    logger._increment_cache_metrics(standard_logging_payload=payload, enum_values=enum_values)


def test_response_cache_hit_does_not_replay_provider_prompt_cache_tokens(prometheus_logger):
    _record_request(prometheus_logger, cache_hit=False)
    _record_request(prometheus_logger, cache_hit=True)

    counted = (
        "litellm_provider_cache_read_input_tokens_metric",
        "litellm_provider_cache_creation_input_tokens_metric",
        "litellm_input_cached_tokens_metric",
        "litellm_input_cache_creation_tokens_metric",
        "litellm_cache_hits_metric",
        "litellm_cached_tokens_metric",
    )

    assert {name: _counter_total(prometheus_logger, name) for name in counted} == {
        "litellm_provider_cache_read_input_tokens_metric": 25.0,
        "litellm_provider_cache_creation_input_tokens_metric": 10.0,
        "litellm_input_cached_tokens_metric": 25.0,
        "litellm_input_cache_creation_tokens_metric": 10.0,
        "litellm_cache_hits_metric": 1.0,
        "litellm_cached_tokens_metric": 100.0,
    }


def _semantic_cache_embedding_payload() -> dict[str, object]:
    return {
        "id": "cache-embedding-call",
        "call_type": "aembedding",
        "response_cost": 2e-07,
        "status": "success",
        "total_tokens": 8,
        "prompt_tokens": 8,
        "completion_tokens": 0,
        "startTime": 1.0,
        "endTime": 2.0,
        "completionStartTime": 2.0,
        "model": "text-embedding-3-small",
        "model_id": "embedding-deployment",
        "model_group": "text-embedding-3-small",
        "api_base": "https://api.openai.com",
        "custom_llm_provider": "openai",
        "request_tags": [],
        "end_user": None,
        "cache_hit": False,
        "stream": False,
        "response": {"object": "list"},
        "model_parameters": {},
        "metadata": {
            "user_api_key_hash": "embedding-key-hash",
            "user_api_key_alias": "embedding-key",
            "user_api_key_team_id": "team-a",
            "user_api_key_team_alias": "team-a-alias",
            "user_api_key_user_id": "user-a",
            "user_api_key_user_email": None,
            "user_api_key_org_id": None,
            "user_api_key_org_alias": None,
            "requester_metadata": None,
            "user_api_key_end_user_id": None,
            "usage_object": None,
        },
        "hidden_params": {"litellm_overhead_time_ms": None, "additional_headers": None},
    }


def _sample_total(metric_name: str, api_key_hash: str) -> float:
    return sum(
        sample.value
        for metric in REGISTRY.collect()
        for sample in metric.samples
        if sample.name == metric_name and sample.labels.get("hashed_api_key") == api_key_hash
    )


@pytest.mark.asyncio
async def test_a_semantic_cache_embedding_adds_spend_but_no_proxy_request(prometheus_logger):
    import datetime
    from typing import Final

    from litellm.caching._embedding_router import build_router_embedding_metadata

    now: Final = datetime.datetime.now()
    await prometheus_logger.async_log_success_event(
        {
            "model": "text-embedding-3-small",
            "litellm_params": {
                "metadata": dict(build_router_embedding_metadata({"metadata": {"user_api_key": "embedding-key-hash"}}))
            },
            "standard_logging_object": _semantic_cache_embedding_payload(),
            "stream": False,
            "start_time": now,
            "api_call_start_time": now,
            "completion_start_time": now,
            "end_time": now,
        },
        None,
        now,
        now,
    )

    assert _sample_total("litellm_spend_metric_total", "embedding-key-hash") == pytest.approx(2e-07)
    assert _sample_total("litellm_requests_metric_total", "embedding-key-hash") == 0
    assert _sample_total("litellm_proxy_total_requests_metric_total", "embedding-key-hash") == 0
