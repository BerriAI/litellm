import math
import os
from typing import Final

from opentelemetry.sdk.environment_variables import OTEL_METRIC_EXPORT_INTERVAL
from opentelemetry.sdk.metrics.export import MetricExporter, PeriodicExportingMetricReader

from litellm._logging import verbose_logger

DEFAULT_METRIC_EXPORT_INTERVAL_MILLIS: Final = 5000
MIN_METRIC_EXPORT_INTERVAL_MILLIS: Final = 1000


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
    if not math.isfinite(interval) or interval < MIN_METRIC_EXPORT_INTERVAL_MILLIS:
        verbose_logger.warning(
            "OTEL_METRIC_EXPORT_INTERVAL=%r is in milliseconds and must be a finite number of at least %s; using %sms",
            raw,
            MIN_METRIC_EXPORT_INTERVAL_MILLIS,
            DEFAULT_METRIC_EXPORT_INTERVAL_MILLIS,
        )
        return DEFAULT_METRIC_EXPORT_INTERVAL_MILLIS
    verbose_logger.info("Exporting OpenTelemetry metrics every %sms (OTEL_METRIC_EXPORT_INTERVAL=%r)", interval, raw)
    return interval


def periodic_metric_reader(exporter: MetricExporter) -> PeriodicExportingMetricReader:
    return PeriodicExportingMetricReader(exporter, export_interval_millis=resolve_metric_export_interval_millis())
