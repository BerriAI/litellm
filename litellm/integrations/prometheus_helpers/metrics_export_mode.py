"""How the proxy's operational metrics leave a worker. Kept free of ``prometheus_client`` so the CLI can read
the mode before it decides whether to export ``PROMETHEUS_MULTIPROC_DIR``."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Final, Literal, TypeAlias

MetricsExportMode: TypeAlias = Literal["prometheus", "otlp", "both"]
# A pushed-only worker resends every gauge it holds on each push, so an idle one is dropped after this long unless
# ``prometheus_metrics_ttl_seconds`` says otherwise
DEFAULT_PUSHED_ONLY_GAUGE_TTL_SECONDS: Final = 3600.0


def metrics_export_mode(configured: object) -> MetricsExportMode:
    """Validate the ``prometheus_metrics_export_mode`` setting. Unset means the Prometheus scrape."""
    match configured:
        case None | "prometheus":
            return "prometheus"
        case "otlp":
            return "otlp"
        case "both":
            return "both"
        case _:
            raise ValueError(
                f"prometheus_metrics_export_mode must be one of prometheus, otlp, both, got {configured!r}"
            )


def _from_environment(configured: object) -> object:
    """The value an ``os.environ/NAME`` reference names. Settings read straight from config.yaml, before the
    proxy resolves its references, still carry the reference itself."""
    if isinstance(configured, str) and configured.startswith("os.environ/"):
        return os.environ.get(configured.removeprefix("os.environ/"))
    return configured


def settings_export_mode(litellm_settings: Mapping[str, object] | None) -> MetricsExportMode:
    return metrics_export_mode(
        None if litellm_settings is None else _from_environment(litellm_settings.get("prometheus_metrics_export_mode"))
    )


def store_export_mode_setting(litellm_settings: Mapping[str, object]) -> None:
    """Store the export mode before any callback is initialised, so YAML key order cannot mount ``/metrics``
    or build Prometheus collectors ahead of an ``otlp`` setting, and an invalid value fails the boot."""
    import litellm

    if "prometheus_metrics_export_mode" in litellm_settings:
        litellm.prometheus_metrics_export_mode = settings_export_mode(litellm_settings)


def store_prometheus_startup_settings(litellm_settings: Mapping[str, object]) -> None:
    """Store every Prometheus setting that has to be known before the callbacks are initialised."""
    from litellm.types.integrations.prometheus import validate_caller_identity_settings

    validate_caller_identity_settings(litellm_settings)
    store_export_mode_setting(litellm_settings)
