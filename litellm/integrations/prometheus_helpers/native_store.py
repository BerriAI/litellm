from __future__ import annotations

import builtins
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, TypeVar, get_args

from prometheus_client import REGISTRY
from prometheus_client import metrics as prometheus_metrics
from prometheus_client.metrics_core import Metric
from prometheus_client.registry import Collector
from prometheus_client.utils import (
    floatToGoString,  # pyright: ignore[reportUnknownVariableType]  # the client ships no annotations
)
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.custom_logger_v2.enums import Field
from litellm.integrations.custom_logger_v2.rust import (
    _plain,  # pyright: ignore[reportPrivateUsage]  # the fields reach the bridge in the contract's wire shape
)
from litellm.integrations.prometheus_helpers.forwarding_store import ForwardingStore, PrometheusKind, forwarded_metric
from litellm.integrations.prometheus_helpers.shared_prometheus_series_admissions import (
    SharedPrometheusSeriesAdmissions,
)
from litellm.rust_bridge import _native
from litellm.types.integrations.prometheus import DEFINED_PROMETHEUS_METRICS, NoOpMetric, PrometheusMetricLabels

if TYPE_CHECKING:
    from litellm.integrations.custom_logger_v2.call import CallFacts
    from litellm.integrations.prometheus import PrometheusLogger

_Parsed: Final = TypeVar("_Parsed")
NativeStep: TypeAlias = Literal["success_head", "success_limits", "success_latency", "success_tail", "failure"]
NativeOp: TypeAlias = Literal[
    "deployment_state",
    "deployment_failure",
    "cooled_down",
    "guardrail",
    "managed_batch_created",
    "managed_file_created",
    "managed_file_size",
    "managed_batch_duration",
    "managed_file_deleted",
    "check_batch_cost_run",
    "check_batch_cost_error",
    "callback_failure",
    "provider_budget",
    "spend_capture_rate",
    "dynamic_limiter_share",
    "dynamic_limiter_throttled",
    "fallback",
    "proxy_failure",
    "budget",
    "team_members",
    "counts",
    "router_remaining",
]

NativePrometheusMetric: Final = _native.NativePrometheusMetric

_EPOCH_NAIVE: Final = datetime(1970, 1, 1)  # noqa: DTZ001  # callback timestamps use the legacy naive contract
_EPOCH_AWARE: Final = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ONE_MICROSECOND: Final = timedelta(microseconds=1)
_JSON_INTS: Final = (-(2**63), 2**64 - 1)
NUMBER_KEY: Final = "$num"
_MOST_RECENT_MODES: Final = frozenset(("mostrecent", "livemostrecent"))
_STRICT: Final = ConfigDict(strict=True)
_DICT: Final[TypeAdapter[dict[object, object]]] = TypeAdapter(  # mutable-ok: pydantic hands back a fresh dict per call
    dict[object, object], config=_STRICT
)
_LIST: Final[TypeAdapter[list[object]]] = TypeAdapter(  # mutable-ok: pydantic hands back a fresh list per call
    list[object], config=_STRICT
)
_TUPLE: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...], config=_STRICT)
_DEFINED_METRICS: Final = TypeAdapter(tuple[DEFINED_PROMETHEUS_METRICS, ...]).validate_python(
    get_args(DEFINED_PROMETHEUS_METRICS)
)
_KINDS: Final[Mapping[str, PrometheusKind]] = {"counter": "counter", "gauge": "gauge", "histogram": "histogram"}

# What an ended attempt hands the crate: the contract fields `derivations.py` reads off the call, and the payload.
ATTEMPT_FIELDS: Final = (
    Field.model,
    Field.outcome,
    Field.logged_key_identity,
    Field.deployment,
    Field.usage,
    Field.cost,
    Field.request_tags,
    Field.guardrail_info,
    Field.attempt_timing,
    Field.rate_limit_state,
    Field.logged_request,
    Field.mcp_tool_call,
    Field.logged_model_group,
    Field.metadata_labels,
    Field.input_sequence_length,
    Field.standard_logging_payload,
)


def _parsed(adapter: TypeAdapter[_Parsed], value: object) -> _Parsed | None:
    try:
        return adapter.validate_python(value)
    except ValidationError:
        return None


def _items(value: object) -> Sequence[object] | None:
    listed: Final = _parsed(_LIST, value)
    return listed if listed is not None else _parsed(_TUPLE, value)


def json_safe(value: object) -> object:
    root: Final = [value]
    pending: Final = [(partial(root.__setitem__, 0), value, frozenset[int]())]
    while pending:
        assign, current, path = pending.pop()
        converted, children = _json_node(current)
        assign(converted)
        if children:
            if id(current) in path:
                raise ValueError("Circular reference detected")
            nested = path | {id(current)}
            pending.extend((child_assign, child, nested) for child_assign, child in reversed(children))
    return root[0]


def _json_node(value: object) -> tuple[object, Sequence[tuple[partial[None], object]]]:
    if value is None or isinstance(value, bool | str):
        return value, ()
    if isinstance(value, int):
        return (value if _JSON_INTS[0] <= value <= _JSON_INTS[1] else {NUMBER_KEY: str(value)}), ()
    if isinstance(value, float):
        return (value if math.isfinite(value) else {NUMBER_KEY: repr(value)}), ()
    mapping: Final = _parsed(_DICT, value)
    if mapping is not None:
        if not all(isinstance(key, str) for key in mapping):
            return _opaque(value), ()
        converted: Final = {str(key): item for key, item in mapping.items()}
        return converted, [(partial(converted.__setitem__, str(key)), item) for key, item in mapping.items()]
    items: Final = _items(value)
    if items is not None:
        listed: Final = list(items)
        return listed, [(partial(listed.__setitem__, index), item) for index, item in enumerate(items)]
    return _opaque(value), ()


def _opaque(value: object) -> Mapping[str, object]:
    return {"$py": str(value), "$type": type(value).__name__}


def moment(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, datetime):
        return None
    aware: Final = value.utcoffset() is not None
    return {"us": (value - (_EPOCH_AWARE if aware else _EPOCH_NAIVE)) // _ONE_MICROSECOND, "aware": aware}


def wall_moment(value: datetime | None) -> Mapping[str, object] | None:
    return None if value is None else moment(value.replace(tzinfo=None))


def current_prometheus_settings() -> Mapping[str, object]:
    return {
        "emit_stream_label": litellm.prometheus_emit_stream_label is True,
        "custom_tags": list(litellm.custom_prometheus_tags or ()),
        "disable_end_user_cost_tracking": bool(litellm.disable_end_user_cost_tracking),
        "end_user_prometheus_only": litellm.enable_end_user_cost_tracking_prometheus_only is True,
        "end_user_max_series": litellm.prometheus_end_user_metrics_max_series_per_metric,
        "end_user_ttl_seconds": litellm.prometheus_end_user_metrics_ttl_seconds,
        "end_user_cleanup_interval_seconds": litellm.prometheus_end_user_metrics_cleanup_interval_seconds,
    }


def _labelnames(kwargs: Mapping[str, object]) -> tuple[str, ...]:
    labelnames: Final = _items(kwargs.get("labelnames") or ())
    return () if labelnames is None else tuple(str(name) for name in labelnames)


def native_metric_factory(
    store: _native.NativePrometheusStore,
    kind: PrometheusKind,
    is_enabled: Callable[[str], bool],
    exclude_labels: frozenset[str],
    limits_enabled: bool,
    shares_overflow_series: bool,
    forwarding: ForwardingStore | None = None,
) -> Callable[..., _native.NativePrometheusMetric | NoOpMetric]:
    def factory(
        *args: object,
        **kwargs: object,  # kwargs-ok: mirrors the prometheus_client constructors it replaces
    ) -> _native.NativePrometheusMetric | NoOpMetric:
        name: Final = str(args[0] if args else kwargs.get("name", ""))
        if not is_enabled(name):
            return NoOpMetric()
        documentation: Final = str(args[1] if len(args) > 1 else kwargs.get("documentation", ""))
        original: Final = _labelnames(kwargs)
        kept: Final = tuple(label for label in original if label not in exclude_labels)
        wrapped: Final = bool(original) and (kept != original or limits_enabled)
        mode: Final = str(kwargs.get("multiprocess_mode", "all"))
        if mode not in prometheus_metrics.Gauge._MULTIPROC_MODES:  # pyright: ignore[reportPrivateUsage]  # the client's own mode table
            raise ValueError("Invalid multiprocess mode: " + mode)
        bounds: Final = _items(kwargs.get("buckets", prometheus_metrics.Histogram.DEFAULT_BUCKETS))
        buckets: Final = (
            [] if bounds is None else [float(bound) for bound in bounds]  # pyright: ignore[reportArgumentType]  # prometheus_client calls float() on each bound the same way
        )
        metric: Final = store.metric(
            kind,
            name,
            documentation,
            list(original),
            [label for label in original if label in exclude_labels],
            buckets if kind == "histogram" else [],
            mode in _MOST_RECENT_MODES,
            wrapped,
            shares_overflow_series,
        )
        if forwarding is None:
            REGISTRY.register(NativeFamilyCollector(metric))
        else:
            forwarding.add(
                name, forwarded_metric(kind, name, documentation, kept, buckets, mode), wrapped, shares_overflow_series
            )
        return metric

    return factory


class NativeFamilyCollector(Collector):
    def __init__(self, metric: _native.NativePrometheusMetric) -> None:
        self._metric: Final = metric

    def describe(self) -> Iterable[Metric]:
        name, documentation, kind, *_ = self._metric.collect()
        return [Metric(name, documentation, kind)]

    def collect(self) -> Iterable[Metric]:
        name, documentation, kind, labelnames, buckets, series = self._metric.collect()
        return [
            _family(
                name,
                documentation,
                kind,
                labelnames,
                buckets,
                series,
                prometheus_metrics._use_created,  # pyright: ignore[reportPrivateUsage]  # the client's own created-series switch
            )
        ]


def _family(
    name: str,
    documentation: str,
    kind: str,
    labelnames: Sequence[str],
    buckets: Sequence[float],
    series: Sequence[tuple[Sequence[str], float, float, Sequence[float], float]],
    created: bool,
) -> Metric:
    metric: Final = Metric(name, documentation, kind)
    for values, value, total, counts, created_at in series:
        labels = dict(zip(labelnames, values))
        if kind == "counter":
            metric.add_sample(name + "_total", labels, value)
        elif kind == "gauge":
            metric.add_sample(name, labels, value)
        else:
            cumulative = 0.0
            for bound, count in zip(buckets, counts):
                cumulative += count
                metric.add_sample(name + "_bucket", {**labels, "le": floatToGoString(bound)}, cumulative)
            metric.add_sample(name + "_count", labels, cumulative)
            if buckets[0] >= 0:
                metric.add_sample(name + "_sum", labels, total)
        if created and kind != "gauge":
            metric.add_sample(name + "_created", labels, created_at)
    return metric


_STOP_ERRORS: Final[Mapping[str, type[Exception]]] = {
    "value": ValueError,
    "key": KeyError,
    "type": TypeError,
    "runtime": RuntimeError,
}


class NativeStop(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    step: NativeStep
    kind: Literal["value", "key", "type", "runtime", "named"]
    message: str
    error_type: str | None = None


def _named_error(error_type: str, text: str) -> Exception:
    found: Final[object] = getattr(builtins, error_type, None)
    base: Final = found if isinstance(found, type) and issubclass(found, Exception) else Exception

    def text_of(_error: BaseException) -> str:
        return text

    named: Final = type(error_type, (base,), {"__module__": "builtins", "__str__": text_of})
    return named(text)


class AttemptStopped(Exception):
    """The crate stopped recording an attempt at `step`, raising `error` as Python's logger raised it there."""

    def __init__(self, step: NativeStep | None, error: Exception) -> None:
        super().__init__(str(error))
        self.step: Final = step
        self.error: Final = error


def _stopped(error: RuntimeError) -> AttemptStopped:
    try:
        stop: Final = NativeStop.model_validate_json(str(error))
    except ValidationError:
        return AttemptStopped(None, error)
    if stop.kind == "named" and stop.error_type is not None:
        return AttemptStopped(stop.step, _named_error(stop.error_type, stop.message))
    return AttemptStopped(stop.step, _STOP_ERRORS.get(stop.kind, RuntimeError)(stop.message))


def replay_log(level: str, message: str, args: Sequence[str]) -> None:
    (verbose_logger.debug if level == "debug" else verbose_logger.error)(message, *args)


PAYLOAD_KEYS: Final = (
    "model",
    "model_group",
    "model_id",
    "api_base",
    "custom_llm_provider",
    "cache_hit",
    "hidden_params",
)


def _payload_read(payload: object) -> object:
    """The keys of the logging `payload` the crate reads, so the rest of a large payload is never converted."""
    mapping: Final = _parsed(_DICT, payload)
    if mapping is None:
        return json_safe(payload)
    return json_safe({key: mapping[key] for key in PAYLOAD_KEYS if key in mapping})


def _wire_fields(fields: Mapping[Field, object]) -> Mapping[str, object]:
    return {
        field.value: _payload_read(value) if field is Field.standard_logging_payload else _plain(value)
        for field, value in fields.items()
    }


class NativeStore:
    __slots__ = ("forwarding", "store")

    def __init__(self, store: _native.NativePrometheusStore, forwarding: ForwardingStore | None = None) -> None:
        self.store: Final = store
        self.forwarding: Final = forwarding

    @classmethod
    def open(cls, logger: PrometheusLogger, admissions: SharedPrometheusSeriesAdmissions | None) -> NativeStore:
        limits: Final = logger._series_limits  # pyright: ignore[reportPrivateUsage]  # the logger's resolved caps
        store: Final = _native.NativePrometheusStore(
            limits.max_series, limits.ttl_seconds, limits.cleanup_interval_seconds
        )
        if admissions is None:
            return cls(store)
        forwarding: Final = ForwardingStore(admissions, limits.max_series)
        store.forward(forwarding)
        return cls(store, forwarding)

    def flush(self) -> None:
        self.store.flush()

    def factory(
        self, metric_class: type[prometheus_metrics.MetricWrapperBase], logger: PrometheusLogger, shares: bool
    ) -> Callable[..., _native.NativePrometheusMetric | NoOpMetric]:
        return native_metric_factory(
            self.store,
            _KINDS[str(metric_class._type)],  # pyright: ignore[reportPrivateUsage]  # the client's own kind name
            logger._is_metric_enabled,  # pyright: ignore[reportPrivateUsage]  # the logger's enable rule
            logger.exclude_labels,
            logger._series_limits.enabled,  # pyright: ignore[reportPrivateUsage]  # the logger's resolved caps
            shares,
            self.forwarding,
        )

    def attach(self, logger: PrometheusLogger) -> None:
        for metric in _DEFINED_METRICS:
            if hasattr(PrometheusMetricLabels, metric):
                self.store.declare_labels(metric, list(logger.get_labels_for_metric(metric)))
        self.store.log_to(
            replay_log,
            logger._emit_input_sequence_length_label,  # pyright: ignore[reportPrivateUsage]  # read once when the logger is built
        )

    def op(self, name: NativeOp, facts: Mapping[str, object]) -> None:
        self.store.op(
            name,
            json.dumps(
                {**{key: json_safe(value) for key, value in facts.items()}, "settings": current_prometheus_settings()}
            ),
        )

    def attempt_ended(self, fields: Mapping[Field, object], call: CallFacts | None, now: datetime) -> None:
        """Records the attempt `fields` end through the crate at the naive `now`, as the gateway records one. Raises
        `AttemptStopped` with the step the crate stopped at, the way Python's logger stopped at the error that step
        raised."""
        try:
            self.store.attempt_ended(
                _wire_fields(fields),
                None if call is None else asdict(call),
                json.dumps(current_prometheus_settings()),
                (now - _EPOCH_NAIVE) // _ONE_MICROSECOND,
            )
        except RuntimeError as error:
            raise _stopped(error) from error

    def track_end_user(
        self, metric: str, values: Sequence[object], max_series: int | None, ttl_seconds: float | None
    ) -> None:
        self.store.track_end_user(
            metric,
            [None if value is None else str(value) for value in values],
            max_series,
            ttl_seconds,
            litellm.prometheus_end_user_metrics_cleanup_interval_seconds,
        )
