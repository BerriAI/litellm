"""
Prometheus metrics for spend-log rows dropped before database persistence.

When ``allow_requests_on_db_unavailable`` is enabled or a flush encounters a
non-retryable error, spend logs can be discarded while the proxy keeps serving
HTTP 200 responses. This counter exposes every drop site by reason so operators
can alert on silent billing or audit loss.

``prometheus_client`` is an optional dependency, so every recorder degrades to a
no-op when it is absent.
"""

from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from litellm._logging import verbose_proxy_logger

if TYPE_CHECKING:
    from prometheus_client import Counter as PrometheusCounter

SpendLogDropReason: TypeAlias = Literal[
    "queue_budget_exceeded",
    "db_unavailable_no_client",
    "non_retryable_write_error",
    "rejected_row",
    "isolation_budget_exhausted",
    "shutdown_unparked",
]

_REASON_LABEL: Final = ("reason",)


class SpendLogDropMetrics:
    """
    Lazily-registered Prometheus counter for dropped spend-log rows.

    Registration is deferred to first use so importing this module never touches
    the Prometheus registry when Prometheus callbacks are not configured.
    """

    _initialized: bool = False
    dropped: "PrometheusCounter | None" = None

    @classmethod
    def _ensure_initialized(cls) -> None:
        if cls._initialized:
            return
        cls._initialized = True
        try:
            from prometheus_client import Counter

            cls.dropped = Counter(
                "litellm_spend_logs_dropped_total",
                "Spend log rows dropped before being persisted to the database",
                labelnames=_REASON_LABEL,
            )
        except Exception as e:  # noqa: BLE001  # a metrics problem must never break spend logging
            verbose_proxy_logger.warning("Could not register spend-log drop metrics: %s", e)

    @classmethod
    def record_dropped(cls, reason: SpendLogDropReason, count: int = 1) -> None:
        if count <= 0:
            return
        cls._ensure_initialized()
        if cls.dropped is not None:
            cls.dropped.labels(reason=reason).inc(count)


def record_dropped_spend_logs(count: int, *, reason: SpendLogDropReason) -> None:
    """Increment the dropped spend-log counter for ``reason``."""
    SpendLogDropMetrics.record_dropped(reason=reason, count=count)
