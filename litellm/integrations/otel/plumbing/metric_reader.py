import math
import os
from typing import Final

from opentelemetry.sdk.environment_variables import OTEL_METRIC_EXPORT_INTERVAL
from opentelemetry.sdk.metrics.export import MetricExporter, PeriodicExportingMetricReader

from litellm._logging import verbose_logger

DEFAULT_METRIC_EXPORT_INTERVAL_MILLIS: Final = 5000
SUB_SECOND_MILLIS: Final = 1000


def resolve_metric_export_interval_millis() -> float:
    raw: Final = os.environ.get(OTEL_METRIC_EXPORT_INTERVAL)
    if not raw:
        return DEFAULT_METRIC_EXPORT_INTERVAL_MILLIS
    try:
        interval: Final = float(raw)
    except ValueError:
        verbose_logger.warning(
            "OTEL_METRIC_EXPORT_INTERVAL=%r is not a number; using %sms",
            raw,
            DEFAULT_METRIC_EXPORT_INTERVAL_MILLIS,
        )
        return DEFAULT_METRIC_EXPORT_INTERVAL_MILLIS
    if not math.isfinite(interval) or interval <= 0:
        verbose_logger.warning(
            "OTEL_METRIC_EXPORT_INTERVAL=%r must be a positive finite number; using %sms",
            raw,
            DEFAULT_METRIC_EXPORT_INTERVAL_MILLIS,
        )
        return DEFAULT_METRIC_EXPORT_INTERVAL_MILLIS
    if interval < SUB_SECOND_MILLIS:
        verbose_logger.warning(
            "OTEL_METRIC_EXPORT_INTERVAL=%r is in milliseconds, so OpenTelemetry metrics export every %sms",
            raw,
            interval,
        )
        return interval
    verbose_logger.info("Exporting OpenTelemetry metrics every %sms (OTEL_METRIC_EXPORT_INTERVAL=%r)", interval, raw)
    return interval


def periodic_metric_reader(exporter: MetricExporter) -> PeriodicExportingMetricReader:
    return PeriodicExportingMetricReader(exporter, export_interval_millis=resolve_metric_export_interval_millis())
