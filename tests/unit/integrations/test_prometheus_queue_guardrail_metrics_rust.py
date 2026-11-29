import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone

import pytest
from prometheus_client import REGISTRY

from litellm.integrations.prometheus import PrometheusLogger
from tests.unit.integrations.prometheus_rust_support import (
    enable_rust_prometheus,
    labelsets,
    rust_success,
    series,
    standard_payload,
)


@pytest.fixture(autouse=True)
def rust_prometheus(monkeypatch):
    enable_rust_prometheus(monkeypatch)


@pytest.fixture(autouse=True)
def cleanup_prometheus_registry():
    collectors = list(REGISTRY._collector_to_names.keys())
    for collector in collectors:
        REGISTRY.unregister(collector)
    yield
    collectors = list(REGISTRY._collector_to_names.keys())
    for collector in collectors:
        REGISTRY.unregister(collector)


@pytest.fixture
def los_angeles_host(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


async def _success(
    prometheus_logger: PrometheusLogger, metadata: dict, start_time: datetime, end_time: datetime
) -> None:
    kwargs = {
        "litellm_params": {"metadata": metadata},
        "model": "gpt-3.5-turbo",
        "start_time": start_time,
        "end_time": end_time,
        "standard_logging_object": standard_payload(
            metadata={"user_api_key_hash": "test-key", "user_api_key_alias": "test-alias"},
            model="gpt-3.5-turbo",
            model_group="gpt-3.5-turbo",
            model_id="gpt-3.5-turbo",
            api_base="https://api.openai.com",
            custom_llm_provider="openai",
        ),
    }
    await rust_success(prometheus_logger, kwargs, None)


def _observed(prometheus_logger: PrometheusLogger, attribute: str) -> list[float]:
    return [value for _, value in series(getattr(prometheus_logger, attribute).name)]


class TestPrometheusQueueTimeMetric:
    @pytest.mark.asyncio
    async def test_queue_time_metric_recorded_in_set_latency_metrics(self):
        prometheus_logger = PrometheusLogger()
        queue_time_seconds = 0.5

        await _success(prometheus_logger, {"queue_time_seconds": queue_time_seconds}, datetime.now(), datetime.now())

        observed = _observed(prometheus_logger, "litellm_request_queue_time_metric")
        assert observed == [queue_time_seconds]
        assert observed[0] >= 0

    @pytest.mark.asyncio
    async def test_queue_time_metric_not_recorded_when_missing(self):
        prometheus_logger = PrometheusLogger()

        await _success(prometheus_logger, {}, datetime.now(), datetime.now())

        assert 0.5 not in _observed(prometheus_logger, "litellm_request_queue_time_metric")

    @pytest.mark.asyncio
    async def test_queue_time_metric_not_recorded_when_negative(self):
        prometheus_logger = PrometheusLogger()

        await _success(prometheus_logger, {"queue_time_seconds": -0.1}, datetime.now(), datetime.now())

        assert -0.1 not in _observed(prometheus_logger, "litellm_request_queue_time_metric")


class TestPrometheusTotalLatencyMetric:
    @pytest.mark.asyncio
    @pytest.mark.usefixtures("los_angeles_host")
    async def test_total_latency_recorded_when_only_one_request_time_has_a_timezone(self):
        prometheus_logger = PrometheusLogger()
        started_at_epoch_seconds = 1_700_000_000

        await _success(
            prometheus_logger,
            {},
            datetime.fromtimestamp(started_at_epoch_seconds),
            datetime.fromtimestamp(started_at_epoch_seconds + 2, tz=timezone.utc),
        )

        [observed_value] = _observed(prometheus_logger, "litellm_request_total_latency_metric")
        assert observed_value == pytest.approx(2.0)

    @pytest.mark.asyncio
    async def test_total_latency_includes_queue_time_when_present(self):
        prometheus_logger = PrometheusLogger()

        await _success(
            prometheus_logger,
            {"queue_time_seconds": 0.5},
            datetime(2024, 1, 1, 0, 0, 0),
            datetime(2024, 1, 1, 0, 0, 2),
        )

        [observed_value] = _observed(prometheus_logger, "litellm_request_total_latency_metric")
        assert observed_value == pytest.approx(2.5)

    @pytest.mark.asyncio
    async def test_total_latency_falls_back_to_start_end_delta_without_queue_time(self):
        prometheus_logger = PrometheusLogger()

        await _success(prometheus_logger, {}, datetime(2024, 1, 1, 0, 0, 0), datetime(2024, 1, 1, 0, 0, 2))

        [observed_value] = _observed(prometheus_logger, "litellm_request_total_latency_metric")
        assert observed_value == pytest.approx(2.0)

    @pytest.mark.asyncio
    async def test_total_latency_ignores_negative_queue_time(self):
        prometheus_logger = PrometheusLogger()

        await _success(
            prometheus_logger,
            {"queue_time_seconds": -0.1},
            datetime(2024, 1, 1, 0, 0, 0),
            datetime(2024, 1, 1, 0, 0, 2),
        )

        [observed_value] = _observed(prometheus_logger, "litellm_request_total_latency_metric")
        assert observed_value == pytest.approx(2.0)


def _record(prometheus_logger: PrometheusLogger, **values: object) -> None:
    prometheus_logger._record_guardrail_metrics(**values)


class TestPrometheusGuardrailMetrics:
    def test_record_guardrail_metrics_success(self):
        prometheus_logger = PrometheusLogger()
        _record(
            prometheus_logger,
            guardrail_name="test_guardrail",
            latency_seconds=0.15,
            status="success",
            error_type=None,
            hook_type="pre_call",
        )

        assert series("litellm_guardrail_latency_seconds") == [
            (
                {
                    "guardrail_name": "test_guardrail",
                    "status": "success",
                    "error_type": "none",
                    "hook_type": "pre_call",
                },
                0.15,
            )
        ]
        assert series("litellm_guardrail_requests_total") == [
            ({"guardrail_name": "test_guardrail", "status": "success", "hook_type": "pre_call"}, 1.0)
        ]
        assert series("litellm_guardrail_errors_total") == []

    def test_record_guardrail_metrics_error(self):
        prometheus_logger = PrometheusLogger()
        _record(
            prometheus_logger,
            guardrail_name="test_guardrail",
            latency_seconds=0.2,
            status="error",
            error_type="ValueError",
            hook_type="pre_call",
        )

        assert series("litellm_guardrail_latency_seconds") == [
            (
                {
                    "guardrail_name": "test_guardrail",
                    "status": "error",
                    "error_type": "ValueError",
                    "hook_type": "pre_call",
                },
                0.2,
            )
        ]
        assert series("litellm_guardrail_requests_total") == [
            ({"guardrail_name": "test_guardrail", "status": "error", "hook_type": "pre_call"}, 1.0)
        ]
        assert series("litellm_guardrail_errors_total") == [
            ({"guardrail_name": "test_guardrail", "error_type": "ValueError", "hook_type": "pre_call"}, 1.0)
        ]

    def test_record_guardrail_metrics_during_call_hook(self):
        prometheus_logger = PrometheusLogger()
        _record(
            prometheus_logger,
            guardrail_name="moderation_guardrail",
            latency_seconds=0.1,
            status="success",
            error_type=None,
            hook_type="during_call",
        )

        [call_kwargs] = labelsets("litellm_guardrail_latency_seconds")
        assert call_kwargs["hook_type"] == "during_call"

    def test_record_guardrail_metrics_with_guardrail_name_attribute(self):
        prometheus_logger = PrometheusLogger()
        _record(
            prometheus_logger,
            guardrail_name="custom_guardrail_name",
            latency_seconds=0.1,
            status="success",
            error_type=None,
            hook_type="pre_call",
        )

        [call_kwargs] = labelsets("litellm_guardrail_latency_seconds")
        assert call_kwargs["guardrail_name"] == "custom_guardrail_name"

    def test_record_guardrail_metrics_never_raises_on_an_unusable_latency(self):
        prometheus_logger = PrometheusLogger()

        _record(
            prometheus_logger,
            guardrail_name="test",
            latency_seconds="slow",
            status="success",
            error_type=None,
            hook_type="pre_call",
        )

        ((_, observed),) = series("litellm_guardrail_latency_seconds")
        assert observed == 0.0

    def test_record_guardrail_action_metrics_defaults_to_low_cardinality_labels(self):
        """By default, litellm_guardrail_actions_total omits pattern_name and api_key_alias and counts once per run."""
        from prometheus_client import REGISTRY

        prometheus_logger = PrometheusLogger()
        prometheus_logger.record_guardrail_action_metrics(
            guardrail_name="secret-redaction",
            action="masked",
            patterns=("aws_access_key", "github_token"),
            team_alias="platform-eng",
            api_key_alias="prod-key",
            hook_type="pre_call",
        )

        sample = REGISTRY.get_sample_value(
            "litellm_guardrail_actions_total",
            {
                "guardrail_name": "secret-redaction",
                "action": "masked",
                "team_alias": "platform-eng",
                "hook_type": "pre_call",
            },
        )
        assert sample == 1.0

    @pytest.mark.parametrize(
        ("configured", "expected_labels"),
        [
            (
                ["pattern_name", "api_key_alias"],
                {"pattern_name": "aws_access_key,github_token", "api_key_alias": "prod-key"},
            ),
            (["not_a_label", "pattern_name"], {"pattern_name": "aws_access_key,github_token"}),
            ("api_key_alias", {"api_key_alias": "prod-key"}),
        ],
    )
    def test_record_guardrail_action_metrics_opt_in_labels_and_validation(
        self, monkeypatch: pytest.MonkeyPatch, configured: Sequence[str] | str, expected_labels: Mapping[str, str]
    ) -> None:
        import litellm

        monkeypatch.setattr(litellm, "prometheus_guardrail_action_include_labels", configured)
        prometheus_logger = PrometheusLogger()
        prometheus_logger.record_guardrail_action_metrics(
            guardrail_name="secret-redaction",
            action="masked",
            patterns=("github_token", "aws_access_key"),
            team_alias="platform-eng",
            api_key_alias="prod-key",
            hook_type="pre_call",
        )

        sample = REGISTRY.get_sample_value(
            "litellm_guardrail_actions_total",
            {
                "guardrail_name": "secret-redaction",
                "action": "masked",
                "team_alias": "platform-eng",
                **expected_labels,
                "hook_type": "pre_call",
            },
        )
        assert sample == 1.0
        total_across_patterns = sum(
            s.value
            for metric in REGISTRY.collect()
            if metric.name == "litellm_guardrail_actions"
            for s in metric.samples
            if s.name == "litellm_guardrail_actions_total"
        )
        assert total_across_patterns == 1.0

    def test_record_guardrail_action_metrics_respects_exclude_labels(self, monkeypatch):
        """Test prometheus_exclude_labels drops configured labels from litellm_guardrail_actions_total."""
        from prometheus_client import REGISTRY

        import litellm

        monkeypatch.setattr(litellm, "prometheus_exclude_labels", ["team_alias"])
        prometheus_logger = PrometheusLogger()
        prometheus_logger.record_guardrail_action_metrics(
            guardrail_name="secret-redaction",
            action="masked",
            patterns=("aws_access_key",),
            team_alias="platform-eng",
            api_key_alias="prod-key",
            hook_type="pre_call",
        )

        sample = REGISTRY.get_sample_value(
            "litellm_guardrail_actions_total",
            {
                "guardrail_name": "secret-redaction",
                "action": "masked",
                "hook_type": "pre_call",
            },
        )
        assert sample == 1.0
