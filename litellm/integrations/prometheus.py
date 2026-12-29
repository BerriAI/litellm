# used for /metrics endpoint on LiteLLM Proxy
#### What this does ####
#    On success, log events to Prometheus
from __future__ import annotations

import asyncio
import math
import os
import sys
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from itertools import accumulate, chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Final, Generic, Literal, Protocol, TypeAlias, TypeVar, cast

import openai
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict, assert_never

import litellm
from litellm._internal_context import is_tool_error_answered_to_model, with_service_target
from litellm._logging import print_verbose, verbose_logger
from litellm.caching.redis_batch import active_request_redis_batches
from litellm.constants import (
    AUTH_OBJECTS_TARGET,
    LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL,
    PROMETHEUS_OVERFLOW_SERIES_LABEL_VALUE,
    PROXY_LLM_PROVIDER_FALLBACK,
    PROXY_REJECTED_BEFORE_ROUTING_KEY,
)
from litellm.exceptions import (
    CallerCredentialAuthenticationError,
    DeploymentCredentialAuthenticationError,
    MalformedRequestFieldError,
    validate_rate_limit_category,
    validate_rate_limit_type,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.prometheus_helpers import (
    PrometheusLabelFactoryContext,
    get_cached_end_user_id_for_cost_tracking,
)
from litellm.integrations.prometheus_helpers.bounded_prometheus_series_tracker import (
    BoundedPrometheusSeriesTracker,
    PrometheusSeriesLimits,
)
from litellm.integrations.prometheus_helpers.event_loop_lag import start_event_loop_lag_sampler
from litellm.integrations.prometheus_helpers.metrics_export_mode import (
    DEFAULT_PUSHED_ONLY_GAUGE_TTL_SECONDS,
    metrics_export_mode,
)
from litellm.integrations.prometheus_helpers.shared_prometheus_series_admissions import (
    SharedPrometheusSeriesAdmissions,
)
from litellm.litellm_core_utils.batch_utils import (
    ChargeOnceJob,
    charged_poll_cost,
    job_charged_once_marker_key,
    job_to_charge_once,
)
from litellm.litellm_core_utils.clientside_credential_handler import is_blank_configurable_credential
from litellm.litellm_core_utils.core_helpers import (
    CONTENT_FILTER_REASONS,
    as_str_mapping,
    finite_cost,
    float_of,
    get_litellm_metadata_from_kwargs,
    get_metadata_variable_name_from_kwargs,
    has_attributes,
    prompt_management_callback_names,
    require_attributes,
    require_get,
    subscript,
    without,
)
from litellm.litellm_core_utils.get_llm_provider_logic import is_registered_custom_provider
from litellm.litellm_core_utils.internal_call_metadata import is_unbilled_non_inference_call_from_params
from litellm.litellm_core_utils.service_tier_utils import (
    get_service_tier_from_standard_logging_payload,
    normalize_requested_service_tier,
)
from litellm.llms.azure.common_utils import caused_by_entra_rejection
from litellm.llms.gemini.empty_image_response import is_answer_without_an_image
from litellm.llms.github_copilot.per_user_auth import is_github_copilot_per_user_request
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.models.end_user import LiteLLM_EndUserTable
from litellm.models.organization import LiteLLM_OrganizationTable
from litellm.models.team import LiteLLM_TeamTable
from litellm.models.user import LiteLLM_UserTable
from litellm.models.verification_token import LiteLLM_DeletedVerificationToken
from litellm.proxy.request_auth_context import REQUEST_AUTH
from litellm.repositories.base_repository import BaseRepository
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.end_user_repository import EndUserRepository
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.router_api import deployment_metadata
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.integrations.prometheus import *
from litellm.types.integrations.prometheus import (
    sanitize_prometheus_label_name,
    sanitize_prometheus_label_value,
    validate_prometheus_deployment_and_latency_caller_identity,
)
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, committed_budget_spend_of_row
from litellm.types.proxy.carried_budget_state import (
    CommittedBudgetSpend,
    EntitySpendCounterKeys,
    KeyBudgetSnapshot,
    OrgBudgetSnapshot,
    TeamBudgetSnapshot,
    UserBudgetSnapshot,
)
from litellm.types.utils import (
    PROMPT_QUOTING_ROUTING_DECISION_FIELDS,
    CallTypes,
    ModelResponse,
    StandardLoggingGuardrailInformation,
    StandardLoggingPayload,
    StandardLoggingZeroCostDiagnostic,
    TextCompletionResponse,
)

if TYPE_CHECKING:
    from apscheduler.schedulers.asyncio import AsyncIOScheduler
    from prisma.types import (
        LiteLLM_BudgetTableWhereUniqueInput,
        LiteLLM_EndUserTableInclude,
        LiteLLM_EndUserTableOrderByInput,
    )
    from prometheus_client import Counter as PrometheusCounter
    from prometheus_client import Gauge
    from prometheus_client.metrics import MetricWrapperBase

    from litellm.integrations.prometheus_helpers.otlp_push_metrics import MetricsExporter, OtlpMetricsPusher
    from litellm.proxy.hooks.proxy_track_cost_callback import ChargedFailureRow
    from litellm.proxy.utils import PrismaClient
    from litellm.router import Router
else:
    AsyncIOScheduler = Any

_IsNotNull = TypedDict("_IsNotNull", {"not": ReadOnly[None]})


class _BudgetedCustomerFilter(TypedDict):
    budget_id: ReadOnly[_IsNotNull]


class _DeploymentFailureLabelValues(TypedDict):
    api_key_alias: ReadOnly[str | None]
    user_email: ReadOnly[object]
    team: ReadOnly[str | None]
    team_alias: ReadOnly[str | None]
    hashed_api_key: ReadOnly[str | None]
    client_ip: ReadOnly[object]
    user_agent: ReadOnly[object]


_BudgetRowT = TypeVar("_BudgetRowT")
_TableRowT = TypeVar("_TableRowT", bound=BaseModel)

_DEFAULT_BUDGET_METRICS_PER_REQUEST_TIMEOUT: Final = 5.0

UNRECOGNIZED_REQUESTED_MODEL_LABEL: Final = "other"

_NON_ENUM_METRIC_LABELS: Final[frozenset[str]] = frozenset(
    (
        "guardrail_name",
        "action",
        "pattern_name",
        "status",
        "error_type",
        "hook_type",
        "purpose",
        "file_type",
        "result",
    )
)


class _PaginatedPrismaTable(Protocol[_TableRowT]):
    """The slice of a prisma table action surface used for budget-metric pagination."""

    async def find_many(
        self,
        *,
        skip: int,
        take: int,
        order: Mapping[str, str],
        include: Mapping[str, bool] | None = None,
    ) -> list[_TableRowT]: ...

    async def count(self) -> int: ...


def _paginated_table(repository: BaseRepository[_TableRowT]) -> _PaginatedPrismaTable[_TableRowT]:
    """View a repository's prisma table through the pagination surface budget metrics need."""
    return cast(
        _PaginatedPrismaTable[_TableRowT],
        repository.table,
    )


class _JoinedBudgetRow(Protocol):
    """The budget columns joined onto an organization or customer row."""

    @property
    def max_budget(self) -> float | None: ...

    @property
    def budget_reset_at(self) -> datetime | None: ...


class _CustomerBudgetRow(Protocol):
    """The columns of a customer (end user) row that budget gauges read."""

    @property
    def user_id(self) -> str: ...

    @property
    def spend(self) -> float: ...

    @property
    def litellm_budget_table(self) -> _JoinedBudgetRow | None: ...


def _dynamic_limiter_holder_labels(
    kind: Literal["team", "key", "customer_org"], holder_id: str, holder_alias: str | None
) -> Mapping[str, str | None]:
    match kind:
        case "team":
            return {"team": holder_id, "team_alias": holder_alias}
        case "key":
            return {"hashed_api_key": holder_id, "api_key_alias": holder_alias}
        case "customer_org":
            return {"customer_org_id": holder_id, "customer_org_alias": holder_alias}


def _customer_budget_metrics_enabled() -> bool:
    return litellm.enable_end_user_cost_tracking_prometheus_only is True and not litellm.disable_end_user_cost_tracking


_MetricT = TypeVar("_MetricT", bound="MetricWrapperBase")


class _LabeledMetric(Generic[_MetricT]):
    """Proxies a labeled prometheus metric. Globally excluded labels are dropped from every ``labels(...)``
    call so the emitted arguments match the metric's real label set. With ``limits.max_series`` set, only that
    many label sets get a series of their own: a counter or histogram records every later label set on one
    series whose labels are all ``other``, so totals stay exact, and a gauge skips it, since one shared gauge
    value would mean nothing. In multi-process mode the tracker is the one the workers share, and ``remove`` does
    nothing there, since the prometheus client cannot remove a series."""

    __slots__ = (
        "_excluded_labels",
        "_limits",
        "_metric",
        "_metric_name",
        "_original_labelnames",
        "_overflow_child",
        "_tracker",
    )

    def __init__(
        self,
        metric: _MetricT,
        metric_name: str,
        original_labelnames: tuple[str, ...],
        excluded_labels: frozenset[str],
        tracker: BoundedPrometheusSeriesTracker | SharedPrometheusSeriesAdmissions,
        limits: PrometheusSeriesLimits,
        shares_overflow_series: bool,
    ) -> None:
        kept_label_count: Final = len(tuple(name for name in original_labelnames if name not in excluded_labels))
        self._metric = metric
        self._metric_name = metric_name
        self._original_labelnames = original_labelnames
        self._excluded_labels = excluded_labels
        self._tracker = tracker
        self._limits = limits
        self._overflow_child: Callable[[], _MetricT | NoOpMetric] = (
            partial(metric.labels, *(PROMETHEUS_OVERFLOW_SERIES_LABEL_VALUE,) * kept_label_count)
            if shares_overflow_series
            else NoOpMetric
        )

    def labels(self, *labelvalues: object, **labelkwargs: object) -> _MetricT | NoOpMetric:
        values: Final = labelvalues or tuple(labelkwargs[name] for name in self._original_labelnames)
        kept_values: Final = self._kept_values(values)
        if not kept_values:
            return self._metric
        if not self._limits.enabled:
            return self._metric.labels(*kept_values)
        with self._tracker.lock:
            if self._admits(kept_values):
                return self._metric.labels(*kept_values)
        return self._overflow_child()

    def remove(self, *labelvalues: object) -> None:
        match self._tracker:
            case SharedPrometheusSeriesAdmissions():
                pass
            case BoundedPrometheusSeriesTracker():
                kept_values: Final = self._kept_values(labelvalues)
                with self._tracker.lock:
                    self._tracker.forget_series(self._metric_name, kept_values)
                    self._metric.remove(*kept_values)
            case _:
                assert_never(self._tracker)

    def _admits(self, kept_values: tuple[str, ...]) -> bool:
        if isinstance(self._tracker, SharedPrometheusSeriesAdmissions):
            return self._limits.max_series is None or self._tracker.admit_series(
                metric_name=self._metric_name, label_values=kept_values, max_series=self._limits.max_series
            )
        return self._tracker.admit_series(
            metric=self._metric, metric_name=self._metric_name, label_values=kept_values, limits=self._limits
        )

    def kept_labelnames(self) -> tuple[str, ...]:
        return tuple(name for name in self._original_labelnames if name not in self._excluded_labels)

    def collect_gauge_series(self) -> frozenset[tuple[str, ...]]:
        from prometheus_client import Gauge

        kept_names: Final = self.kept_labelnames()
        if not kept_names or not isinstance(self._metric, Gauge):
            return frozenset()
        return _collect_gauge_series(self._metric, kept_names)

    def remove_kept_series(self, kept_values: tuple[str, ...]) -> None:
        match self._tracker:
            case SharedPrometheusSeriesAdmissions():
                pass
            case BoundedPrometheusSeriesTracker():
                with self._tracker.lock:
                    self._tracker.forget_series(self._metric_name, kept_values)
                    try:
                        self._metric.remove(*kept_values)
                    except KeyError:
                        pass
            case _:
                assert_never(self._tracker)

    def _kept_values(self, values: tuple[object, ...]) -> tuple[str, ...]:
        return tuple(
            str(value) for name, value in zip(self._original_labelnames, values) if name not in self._excluded_labels
        )


def _collect_gauge_series(gauge: Gauge, labelnames: Sequence[str]) -> frozenset[tuple[str, ...]]:
    if not labelnames:
        return frozenset()
    samples: Final = chain.from_iterable(family.samples for family in gauge.collect())
    return frozenset(
        tuple(sample.labels[name] for name in labelnames)
        for sample in samples
        if all(name in sample.labels for name in labelnames)
    )


_MetricLike: TypeAlias = "NoOpMetric | _LabeledMetric[_MetricT] | _MetricT"

_SeriesLimitT = TypeVar("_SeriesLimitT", int, float)
_REQUEST_METADATA_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_POSITIVE_SERIES_CAP: Final[TypeAdapter[int]] = TypeAdapter(Annotated[int, Field(gt=0)])
_POSITIVE_SERIES_TTL: Final[TypeAdapter[float]] = TypeAdapter(Annotated[float, Field(gt=0)])
_SERIES_CLEANUP_INTERVAL: Final[TypeAdapter[float]] = TypeAdapter(Annotated[float, Field(ge=0)])
_DEFAULT_SERIES_CLEANUP_INTERVAL_SECONDS: Final = 60.0
_ADDITIONAL_HEADERS: Final[TypeAdapter[Mapping[object, object]]] = TypeAdapter(Mapping[object, object])
_LOGGED_FIELDS: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_KWARG_VALUE: Final[TypeAdapter[object]] = TypeAdapter(object)
_NO_LOGGED_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


def _is_dict(value: object) -> bool:
    return isinstance(value, dict)


def _set_gauge_value(series: Gauge | NoOpMetric, value: object) -> None:
    if isinstance(value, (int, float)):
        series.set(value)
    elif not isinstance(series, NoOpMetric):
        series.set(float_of(value))


def _subscriptable_payload(value: object) -> StandardLoggingPayload:
    if has_attributes(value, StandardLoggingPayload, "__getitem__", "get"):
        return value
    subscript(value, "metadata")
    return require_attributes(value, StandardLoggingPayload, "__getitem__", "get")


def _logged_payload_or_none(value: object) -> StandardLoggingPayload | None:
    return None if value is None else require_attributes(value, StandardLoggingPayload, "get")


def _logged_fields(value: object) -> Mapping[str, object]:
    try:
        return _LOGGED_FIELDS.validate_python(value)
    except ValidationError:
        return _NO_LOGGED_FIELDS


def _response_cost_of(logged: Mapping[str, object]) -> float:
    cost: Final = logged.get("response_cost")
    return float(cost) if isinstance(cost, (int, float)) else 0.0


_GOOGLE_PASS_THROUGH_PROVIDERS: Final = frozenset(
    (litellm.LlmProviders.GEMINI.value, litellm.LlmProviders.VERTEX_AI.value)
)


def _is_llm_provider(name: str) -> bool:
    routable: Final = (
        name in litellm.provider_list or JSONProviderRegistry.exists(name) or is_registered_custom_provider(name)
    )
    return routable and name not in prompt_management_callback_names(
        litellm._known_custom_logger_compatible_callbacks  # pyright: ignore[reportPrivateUsage]  # the router shares these prompt-management names
    )


def _deployment_model_provider(deployment: object) -> str:
    if not isinstance(deployment, str):
        return ""
    prefix, separator, _ = deployment.partition("/")
    return prefix if separator and _is_llm_provider(prefix) else ""


def _number_or_none(value: object, limit: TypeAdapter[_SeriesLimitT]) -> _SeriesLimitT | None:
    if isinstance(value, bool):
        return None
    try:
        return limit.validate_python(value)
    except ValidationError:
        return None


def _gauge_reading_or_none(value: object) -> float | None:
    if not isinstance(value, str | int | float):
        return None
    try:
        return float(value)
    except (ValueError, OverflowError):
        return None


def _positive_or_ignored(setting: str, value: object, limit: TypeAdapter[_SeriesLimitT]) -> _SeriesLimitT | None:
    if value is None:
        return None
    validated: Final = _number_or_none(value, limit)
    if validated is not None:
        return validated
    verbose_logger.warning(
        "%s is ignored because it is not a number greater than 0 (got %r). Prometheus metrics are emitted without it",
        setting,
        value,
    )
    return None


def _cleanup_interval_or_default(value: object) -> float | None:
    if value is None:
        return None
    validated: Final = _number_or_none(value, _SERIES_CLEANUP_INTERVAL)
    if validated is not None:
        return validated
    verbose_logger.warning(
        "prometheus_metrics_cleanup_interval_seconds is ignored because it is not a number of at least 0 (got %r). "
        "Idle series are checked every %s seconds",
        value,
        _DEFAULT_SERIES_CLEANUP_INTERVAL_SECONDS,
    )
    return _DEFAULT_SERIES_CLEANUP_INTERVAL_SECONDS


def _get_budget_metrics_per_request_timeout() -> float:
    raw: Final = os.getenv("PROMETHEUS_BUDGET_METRICS_PER_REQUEST_TIMEOUT")
    if raw is None:
        return _DEFAULT_BUDGET_METRICS_PER_REQUEST_TIMEOUT
    try:
        parsed = float(raw)
    except ValueError:
        parsed = None
    if parsed is None or not math.isfinite(parsed) or parsed <= 0:
        verbose_logger.debug(
            "[Non-Blocking] Prometheus: invalid PROMETHEUS_BUDGET_METRICS_PER_REQUEST_TIMEOUT=%r; using default %ss.",
            raw,
            _DEFAULT_BUDGET_METRICS_PER_REQUEST_TIMEOUT,
        )
        return _DEFAULT_BUDGET_METRICS_PER_REQUEST_TIMEOUT
    return parsed


def _stored_spend(value: object) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


_OWN_CHARGE_MATCH_RATIO: Final = 1 - 1e-9


def _committed_floor(stored: float, committed: float | None) -> float:
    return stored if committed is None else max(stored, committed)


def _customer_spend_after_request(cached_spend: float, committed_spend: float | None, response_cost: float) -> float:
    if committed_spend is None:
        return cached_spend + response_cost
    return max(committed_spend + response_cost, cached_spend)


def _budgeted_org_counter(org_id: str | None, org: OrgBudgetSnapshot | None) -> EntitySpendCounterKeys:
    if org is None or org.max_budget is None:
        return EntitySpendCounterKeys()
    return EntitySpendCounterKeys.of(token=None, team_id=None, user_id=None, org_id=org_id, end_user_id=None)


async def _committed_spend_now(counter_keys: EntitySpendCounterKeys, timeout: float) -> CommittedBudgetSpend:
    if not counter_keys.tracked():
        return CommittedBudgetSpend()
    try:
        from litellm.proxy.proxy_server import spend_counter_store
        from litellm.proxy.spend_tracking.committed_spend import read_committed_budget_spend

        return await asyncio.wait_for(
            read_committed_budget_spend(spend_counter_store, counter_keys),
            timeout=timeout,
        )
    except Exception as e:  # noqa: BLE001  # a gauge read never fails the request; the gauges keep the stored spend
        verbose_logger.debug("[Non-Blocking] Prometheus: committed spend read failed: %s", e)
        return CommittedBudgetSpend()


_JOB_SPEND_COUNTED_ONCE_KEY: Final = "prometheus_spend"
_JOB_SPEND_COUNTED_ONCE_TTL_SECONDS: Final = 7 * 24 * 60 * 60


async def _is_first_poll_counted(job: ChargeOnceJob) -> bool:
    """Whether no earlier retrieve of this job, on any worker sharing the proxy's cache, counted its cost."""
    try:
        from litellm.proxy.proxy_server import proxy_logging_obj
    except ImportError:
        return True
    polls: Final = await proxy_logging_obj.internal_usage_cache.dual_cache.async_increment_cache(  # pyright: ignore[reportUnknownMemberType]  # DualCache.async_increment_cache takes untyped kwargs
        key=job_charged_once_marker_key(spend_key=_JOB_SPEND_COUNTED_ONCE_KEY, job=job),
        value=1,
        ttl=_JOB_SPEND_COUNTED_ONCE_TTL_SECONDS,
        refresh_ttl=True,
    )
    return polls == 1


async def _cost_counted_once_per_batch(
    kwargs: Mapping[str, object], response_obj: object, response_cost: float
) -> float:
    """A finished batch reports its whole cost on every retrieve, so the spend metrics count it on one retrieve."""
    job: Final = job_to_charge_once(kwargs, response_obj, finite_cost(charged_poll_cost(kwargs)) or 0.0)
    if job is None or job.kind != "batch" or await _is_first_poll_counted(job):
        return response_cost
    return job.repeat_poll_cost


OwnCharge: TypeAlias = Literal["unknown", "pending", "counted"]


def _own_charge() -> OwnCharge:
    """Whether this request's committed spend charge is in Redis yet, known only inside a request with Redis."""
    try:
        from litellm.proxy.proxy_server import spend_counter_store
    except ImportError:
        return "unknown"
    batches: Final = active_request_redis_batches()
    if batches is None or not spend_counter_store.has_redis:
        return "unknown"
    native: Final = batches.existing_native()
    return "counted" if native is not None and native.tracked_writes_settled else "pending"


def _committed_spend_before_request(
    at_auth: CommittedBudgetSpend, now: CommittedBudgetSpend, response_cost: float, own_charge: OwnCharge
) -> CommittedBudgetSpend:
    def before(at_auth_spend: float | None, now_spend: float | None) -> float | None:
        if now_spend is None:
            return at_auth_spend
        match own_charge:
            case "pending":
                return now_spend
            case "counted":
                without_own_charge: Final = now_spend - response_cost
                return without_own_charge if at_auth_spend is None else max(at_auth_spend, without_own_charge)
            case "unknown":
                if at_auth_spend is None:
                    return now_spend - response_cost
                own_charge_counted: Final = now_spend - at_auth_spend >= response_cost * _OWN_CHARGE_MATCH_RATIO
                return max(at_auth_spend, now_spend - response_cost) if own_charge_counted else now_spend
            case _:
                assert_never(own_charge)

    return CommittedBudgetSpend(
        key=before(at_auth.key, now.key),
        team=before(at_auth.team, now.team),
        user=before(at_auth.user, now.user),
        org=before(at_auth.org, now.org),
        end_user=before(at_auth.end_user, now.end_user),
    )


async def _committed_spend_without_own_charge(
    counter_keys: EntitySpendCounterKeys,
    at_auth: CommittedBudgetSpend | None,
    response_cost: float,
    read_timeout: float,
) -> CommittedBudgetSpend:
    own_charge_before_read: Final = _own_charge()
    now: Final = await _committed_spend_now(counter_keys, read_timeout)
    own_charge: Final = own_charge_before_read if _own_charge() == own_charge_before_read else "unknown"
    return _committed_spend_before_request(
        at_auth=now if at_auth is None else at_auth, now=now, response_cost=response_cost, own_charge=own_charge
    )


def _get_proxy_llm_router() -> Router | None:
    try:
        from litellm.proxy.proxy_server import llm_router
    except Exception:
        return None
    return llm_router


_CALLER_CREDENTIAL_FIELDS: Final = frozenset(
    {
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "aws_web_identity_token",
        "azure_ad_token",
        "azure_password",
        "azure_scope",
        "azure_username",
        "client_id",
        "client_secret",
        "gigachat_access_token",
        "litellm_credential_name",
        "oci_fingerprint",
        "oci_key",
        "oci_key_file",
        "oci_tenancy",
        "oci_user",
        "tenant_id",
        "token",
        "user_config",
        "vertex_ai_credentials",
        "vertex_credentials",
        "watsonx_credentials",
        "wx_credentials",
        "zen_api_key",
    }
)


_CALLER_ENDPOINT_FIELDS: Final = frozenset(
    {"aws_bedrock_runtime_endpoint", "aws_sts_endpoint", "deployment_url", "s3_endpoint_url", "sagemaker_base_url"}
)


_CALLER_TRANSPORT_FIELDS: Final = frozenset(
    {"api_key", "extra_headers", "headers", "organization", "provider_specific_header"}
)


def _sent_a_provider_credential_or_endpoint(caller_body: Mapping[str, object]) -> bool:
    """True when the caller's request body, or its ``extra_body``, carries a provider credential field or a
    provider endpoint field."""
    sent: Final = {*_set_fields(caller_body), *_set_fields(_logged_fields(caller_body.get("extra_body")))}
    return not (_CALLER_CREDENTIAL_FIELDS.isdisjoint(sent) and _CALLER_ENDPOINT_FIELDS.isdisjoint(sent))


def _set_fields(fields: Mapping[str, object]) -> frozenset[str]:
    return frozenset(key for key, value in fields.items() if not is_blank_configurable_credential(key, value))


def _used_a_caller_credential(logged_call: Mapping[str, object]) -> bool:
    """True when the provider was called with a credential or at an endpoint that belongs to the caller rather than
    the deployment: an api_key, header, OpenAI organization or other provider credential or endpoint field the caller
    sent with the request, a stored credential the caller picked by name, the caller's own Anthropic OAuth token, the caller's own GitHub Copilot connection, or the
    caller's identity token that a token-exchange deployment trades in on every call."""
    litellm_params: Final = _logged_fields(logged_call.get("litellm_params"))
    proxy_server_request: Final = _logged_fields(litellm_params.get("proxy_server_request"))
    caller_credential_fields: Final = proxy_server_request.get("caller_credential_fields")
    logged_metadata: Final = _logged_fields(_logged_fields(logged_call.get("standard_logging_object")).get("metadata"))
    return (
        (
            isinstance(caller_credential_fields, tuple)
            and any(field in caller_credential_fields for field in _CALLER_TRANSPORT_FIELDS)
        )
        or _sent_a_provider_credential_or_endpoint(_logged_fields(proxy_server_request.get("body")))
        or bool(litellm_params.get("token_exchange_endpoint"))
        or logged_metadata.get("used_client_oauth_token") is True
        or is_github_copilot_per_user_request(litellm_params)
    )


def _is_deployment_failure(exception: openai.APIError, logged_call: Mapping[str, object]) -> bool:
    """True for an error raised while calling the deployment with its own credential, on a request the proxy
    did not reject itself. An error LiteLLM raises before it calls the provider, such as a missing deployment key,
    is not one."""
    return not (
        isinstance(exception, CallerCredentialAuthenticationError)
        or bool(logged_call.get(LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL))
        or (
            logged_call.get("api_call_start_time") is None
            and not isinstance(exception, DeploymentCredentialAuthenticationError)
            and not caused_by_entra_rejection(exception)
        )
        or _used_a_caller_credential(logged_call)
    )


def _failed_request_project(logged_metadata: Mapping[str, object]) -> tuple[str | None, str | None]:
    """The project id and alias of a failed request: the authenticated key's, or the logged ones for a request
    refused before authorization finished."""
    request_auth: Final = REQUEST_AUTH.get()
    if request_auth is not None:
        return request_auth.project_id, request_auth.project_alias
    project_id: Final = logged_metadata.get("user_api_key_project_id")
    project_alias: Final = logged_metadata.get("user_api_key_project_alias")
    return (
        project_id if isinstance(project_id, str) else None,
        project_alias if isinstance(project_alias, str) else None,
    )


def _bounded_requested_model_label(requested_model: object, router_originated: bool = False) -> str | None:
    """
    Bound ``requested_model`` label cardinality: names the router recognizes
    (model names, deployment ids, aliases, routing groups, team public model
    names) or matches via a global or team wildcard/pattern route keep their
    own label value; any other client-supplied string collapses into the
    single ``other`` bucket, as does any non-string request ``model`` value.
    With no proxy router to vouch for the string, client-supplied values
    collapse to ``other`` while ``router_originated`` values (emitted by an
    SDK ``Router``'s own deployment failure and fallback events, where the
    proxy router never exists) pass through.
    """
    if requested_model is None:
        return None
    if not isinstance(requested_model, str):
        return UNRECOGNIZED_REQUESTED_MODEL_LABEL
    if not requested_model:
        return requested_model
    llm_router: Final = _get_proxy_llm_router()
    if llm_router is None:
        return requested_model if router_originated else UNRECOGNIZED_REQUESTED_MODEL_LABEL
    registry: Final = llm_router.registry()
    if registry.resolve(requested_model, kind="recognized"):
        return requested_model
    if requested_model in registry.names(kind="team_public"):
        return requested_model
    if registry.patterns().route(requested_model) is not None:
        return requested_model
    if any(
        team_pattern_router.route(requested_model) is not None
        for team_pattern_router in registry.patterns(team=True).values()
    ):
        return requested_model
    return UNRECOGNIZED_REQUESTED_MODEL_LABEL


_PAYLOADLESS_SUCCESS_CALL_TYPES: Final[frozenset[str]] = frozenset(
    (
        "_arealtime",
        "acreate_realtime_client_secret",
        "acreate_realtime_transcription_session",
        "arealtime_calls",
        "acreate_realtime_translation_client_secret",
        "arealtime_translation_calls",
        "aget_interaction",
        "adelete_interaction",
        "acancel_interaction",
        "avideo_content",
        "adelete_responses",
    )
)
_INTERACTION_CREATE_CALL_TYPES: Final[frozenset[str]] = frozenset(("acreate_interaction", "acreate"))


def _success_has_no_payload_by_design(kwargs: Mapping[str, object], response_obj: object) -> bool:
    """Reads, deletes, cancels, and downloads never carry a logging payload. An interaction create
    carries none only when it has no usage and its status did not produce output."""
    from litellm.interactions.background_cost_polling import missing_usage_is_expected
    from litellm.types.interactions import InteractionsAPIResponse

    call_type: Final = str(kwargs.get("call_type"))
    if call_type in _PAYLOADLESS_SUCCESS_CALL_TYPES:
        return True
    return (
        call_type in _INTERACTION_CREATE_CALL_TYPES
        and isinstance(response_obj, InteractionsAPIResponse)
        and response_obj.usage is None
        and missing_usage_is_expected(response_obj)
    )


def _choice_filter_reason(choice: object) -> str | None:
    fields: Final = as_str_mapping(getattr(choice, "provider_specific_fields", None)) or MappingProxyType({})
    reasons: Final = (
        fields.get("block_reason"),
        fields.get("native_finish_reason"),
        getattr(choice, "finish_reason", None),
    )
    return next((reason for reason in reasons if isinstance(reason, str) and reason in CONTENT_FILTER_REASONS), None)


def _incomplete_reason(details: object) -> object:
    fields: Final = as_str_mapping(details)
    return getattr(details, "reason", None) if fields is None else fields.get("reason")


def _provider_filter_reason(response: object) -> str | None:
    match response:
        case ModelResponse() | TextCompletionResponse():
            return next(filter(None, map(_choice_filter_reason, response.choices)), None)
        case ResponsesAPIResponse() if _incomplete_reason(response.incomplete_details) == "content_filter":
            return "content_filter"
        case _:
            return None


def _latency_per_output_token(
    *,
    is_stream: bool,
    start_time: datetime,
    end_time: datetime,
    completion_start_time: datetime | None,
    output_tokens: float | None,
) -> float | None:
    """Average seconds per output token, or None when the request has no measurable one.

    A stream is measured from its first chunk to its end over the tokens that followed the first. A first
    chunk stamped at the end is skipped, because success logging also stamps it there when none was recorded.
    """
    if output_tokens is None or output_tokens <= 0:
        return None
    if not is_stream:
        return (end_time - start_time).total_seconds() / output_tokens
    if output_tokens <= 1 or completion_start_time is None or not start_time <= completion_start_time < end_time:
        return None
    return (end_time - completion_start_time).total_seconds() / (output_tokens - 1)


@dataclass(slots=True)
class _ObservedKeyBudgetSeries:
    remaining: frozenset[tuple[str, ...]] = frozenset()
    max_budget: frozenset[tuple[str, ...]] = frozenset()
    remaining_hours: frozenset[tuple[str, ...]] = frozenset()


class PrometheusLogger(CustomLogger):
    # Class variables or attributes

    _ADDITIVE_GUARDRAIL_MODES = frozenset((GuardrailEventHooks.pre_call.value, GuardrailEventHooks.post_call.value))
    _GUARDRAIL_ACTION_OPT_IN_LABELS: Final[frozenset[str]] = frozenset({"pattern_name", "api_key_alias"})

    @staticmethod
    def get_instance() -> PrometheusLogger | None:
        """Find the PrometheusLogger instance from litellm.callbacks, if registered."""
        import litellm

        for cb in litellm.callbacks:
            if isinstance(cb, PrometheusLogger):
                return cb
        return None

    def __init__(
        self,
        otlp_metric_exporter: MetricsExporter | None = None,
        **kwargs: object,
    ):
        try:
            from prometheus_client import REGISTRY, Counter, Gauge, Histogram

            # Validate the caller-identity mode before any collector registers so an
            # invalid value cannot leave partially-registered metrics behind in the
            # process-global registry.
            validate_prometheus_deployment_and_latency_caller_identity()

            # Always initialize label_filters, even for non-premium users
            self.label_filters = self._parse_prometheus_config()

            self.exclude_metrics, self.exclude_labels = self._parse_exclude_config()
            self._guardrail_action_labelnames: Final[tuple[str, ...]] = self._resolve_guardrail_action_labels()

            # Cache resolved label sets per metric. Several entries in
            # ``PrometheusMetricLabels.get_labels`` read module-level toggles
            # (e.g. ``litellm.prometheus_emit_stream_label``,
            # ``litellm.prometheus_emit_rate_limit_labels``) that can be
            # changed at runtime. Prometheus counters/gauges/histograms are
            # created with a *fixed* ``labelnames`` set; if a runtime call
            # to ``get_labels_for_metric`` returned a different set, the
            # subsequent ``counter.labels(**_labels)`` would raise a
            # ``ValueError`` from the prometheus client. Snapshotting at
            # logger init time pins the label set for the lifetime of the
            # logger so toggling these flags only takes effect after a
            # restart, keeping init-time and runtime label sets in sync.
            self._cached_metric_labels: dict[str, list[str]] = {}
            self._emit_input_sequence_length_label = litellm.prometheus_emit_input_sequence_length_label is True

            _custom_buckets: Final = litellm.prometheus_latency_buckets
            self.latency_buckets = tuple(_custom_buckets) if _custom_buckets is not None else LATENCY_BUCKETS
            self._bounded_prometheus_series_tracker = BoundedPrometheusSeriesTracker()
            _export_mode: Final = metrics_export_mode(litellm.prometheus_metrics_export_mode)
            # Pushed-only metrics write no multi-process files, so each worker caps and expires its own series
            _multiproc_dir: Final = None if _export_mode == "otlp" else os.environ.get("PROMETHEUS_MULTIPROC_DIR")
            self._series_cap_tracker = (
                BoundedPrometheusSeriesTracker()
                if _multiproc_dir is None
                else SharedPrometheusSeriesAdmissions(directory=_multiproc_dir)
            )
            _configured_limits: Final = self._configured_series_limits(multiprocess_mode=_multiproc_dir is not None)
            # A pushed-only gauge idle past the default TTL leaves the push, so it gives up its series slot too
            self._series_limits = (
                replace(_configured_limits, ttl_seconds=DEFAULT_PUSHED_ONLY_GAUGE_TTL_SECONDS)
                if _export_mode == "otlp"
                and _configured_limits.max_series is not None
                and _configured_limits.ttl_seconds is None
                else _configured_limits
            )

            if _export_mode == "prometheus":
                self._counter_factory = self._create_metric_factory(Counter)
                self._gauge_factory = self._create_metric_factory(Gauge, shares_overflow_series=False)
                self._histogram_factory = self._create_metric_factory(Histogram)
                self.otlp_metrics_pusher: OtlpMetricsPusher | None = None
            else:
                # Imported here because it imports prometheus_client, which the proxy must start without and
                # which fixes its single or multi-process mode when first imported
                from litellm.integrations.prometheus_helpers.otlp_push_metrics import (
                    OtlpMetricsPusher,
                    PushedSeriesStore,
                    build_otlp_metric_exporter,
                    push_interval_seconds,
                    pushed_metric_classes,
                )
                from litellm.integrations.prometheus_helpers.otlp_registry_metrics import RegistryMetricsReader

                _keeps_prometheus: Final = _export_mode == "both"
                _configured_gauge_ttl: Final = _positive_or_ignored(
                    "prometheus_metrics_ttl_seconds", litellm.prometheus_metrics_ttl_seconds, _POSITIVE_SERIES_TTL
                )
                _push_store: Final = PushedSeriesStore(
                    gauge_ttl_seconds=_configured_gauge_ttl
                    if _configured_gauge_ttl is not None or _keeps_prometheus
                    else DEFAULT_PUSHED_ONLY_GAUGE_TTL_SECONDS
                )
                _pushed: Final = pushed_metric_classes(_push_store, keeps_prometheus=_keeps_prometheus)
                # A pushed-only counter or histogram series lasts one push window, so no TTL may drop it unsent
                _windowed_limits: Final = (
                    self._series_limits if _keeps_prometheus else replace(self._series_limits, ttl_seconds=None)
                )
                self._counter_factory = self._create_metric_factory(_pushed.counter, limits=_windowed_limits)
                self._gauge_factory = self._create_metric_factory(_pushed.gauge, shares_overflow_series=False)
                self._histogram_factory = self._create_metric_factory(_pushed.histogram, limits=_windowed_limits)
                if not _keeps_prometheus and isinstance(self._series_cap_tracker, BoundedPrometheusSeriesTracker):
                    # Every push empties the counters and histograms, so the series cap counts one push window
                    _windowed_tracker: Final = self._series_cap_tracker
                    _push_store.call_after_drain(
                        lambda: _windowed_tracker.forget_metrics(
                            _push_store.windowed_metric_names(), admitted_before=_push_store.window_started_monotonic()
                        )
                    )
                    # A gauge the push expired gives its slot back now, not at the tracker's next idle check
                    _gauge_ttl: Final = _push_store.gauge_ttl_seconds
                    if _gauge_ttl is not None:
                        _push_store.call_after_drain(
                            lambda: _windowed_tracker.forget_expired(_push_store.expired_gauge_labels(), _gauge_ttl)
                        )
                self.otlp_metrics_pusher = OtlpMetricsPusher(
                    store=_push_store,
                    exporter=otlp_metric_exporter or build_otlp_metric_exporter(),
                    interval_seconds=push_interval_seconds(os.environ),
                    read_registry_metrics=RegistryMetricsReader(
                        registry=REGISTRY, not_read=lambda: _push_store.metrics.keys() | self.exclude_metrics
                    ).read,
                )
                self.otlp_metrics_pusher.start()

            self.litellm_proxy_failed_requests_metric = self._counter_factory(
                name="litellm_proxy_failed_requests_metric",
                documentation="Total number of failed responses from proxy - the client did not get a success response from litellm proxy",
                labelnames=self.get_labels_for_metric("litellm_proxy_failed_requests_metric"),
            )

            self.litellm_proxy_total_requests_metric = self._counter_factory(
                name="litellm_proxy_total_requests_metric",
                documentation="Total number of requests made to the proxy server - track number of client side requests",
                labelnames=self.get_labels_for_metric("litellm_proxy_total_requests_metric"),
            )

            # request latency metrics
            self.litellm_request_total_latency_metric = self._histogram_factory(
                "litellm_request_total_latency_metric",
                "End-to-end latency (seconds) for a request to LiteLLM Proxy Server, from the moment "
                "the request reached the proxy through the end of processing -- includes "
                "authentication, pre-call hooks, the LLM API call, and post-call processing",
                labelnames=self.get_labels_for_metric("litellm_request_total_latency_metric"),
                buckets=self.latency_buckets,
            )

            self.litellm_llm_api_latency_metric = self._histogram_factory(
                "litellm_llm_api_latency_metric",
                "Total latency (seconds) for a models LLM API call",
                labelnames=self.get_labels_for_metric("litellm_llm_api_latency_metric"),
                buckets=self.latency_buckets,
            )

            self.litellm_llm_api_time_to_first_token_metric = self._histogram_factory(
                "litellm_llm_api_time_to_first_token_metric",
                "Time to first token for a models LLM API call",
                # labelnames=[
                #     "model",
                #     "hashed_api_key",
                #     "api_key_alias",
                #     "team",
                #     "team_alias",
                # ],
                labelnames=self.get_labels_for_metric("litellm_llm_api_time_to_first_token_metric"),
                buckets=self.latency_buckets,
            )

            # Counter for spend
            self.litellm_spend_metric = self._counter_factory(
                "litellm_spend_metric",
                "Total spend on LLM requests",
                labelnames=self.get_labels_for_metric("litellm_spend_metric"),
            )

            # Counter for total_output_tokens
            self.litellm_tokens_metric = self._counter_factory(
                "litellm_total_tokens_metric",
                "Total number of input + output tokens from LLM requests",
                labelnames=self.get_labels_for_metric("litellm_total_tokens_metric"),
            )

            self.litellm_input_tokens_metric = self._counter_factory(
                "litellm_input_tokens_metric",
                "Total number of input tokens from LLM requests",
                labelnames=self.get_labels_for_metric("litellm_input_tokens_metric"),
            )

            self.litellm_output_tokens_metric = self._counter_factory(
                "litellm_output_tokens_metric",
                "Total number of output tokens from LLM requests",
                labelnames=self.get_labels_for_metric("litellm_output_tokens_metric"),
            )

            # Token-type detail metrics. These break out cached, cache-creation,
            # audio and reasoning tokens that providers report inside
            # prompt_tokens_details / completion_tokens_details on the usage
            # object. They are sparse (only incremented when the provider
            # reports a non-zero value) and are additive to the existing
            # input/output token totals — no breaking change for existing
            # dashboards built on the totals.
            self.litellm_input_cached_tokens_metric = self._counter_factory(
                "litellm_input_cached_tokens_metric",
                "Provider-side cached input tokens (e.g. OpenAI prompt_tokens_details.cached_tokens, Anthropic cache_read_input_tokens)",
                labelnames=self.get_labels_for_metric("litellm_input_cached_tokens_metric"),
            )

            self.litellm_input_cache_creation_tokens_metric = self._counter_factory(
                "litellm_input_cache_creation_tokens_metric",
                "Provider-side input tokens written to prompt cache (e.g. Anthropic cache_creation_input_tokens)",
                labelnames=self.get_labels_for_metric("litellm_input_cache_creation_tokens_metric"),
            )

            self.litellm_input_audio_tokens_metric = self._counter_factory(
                "litellm_input_audio_tokens_metric",
                "Audio input tokens reported in prompt_tokens_details.audio_tokens",
                labelnames=self.get_labels_for_metric("litellm_input_audio_tokens_metric"),
            )

            self.litellm_output_reasoning_tokens_metric = self._counter_factory(
                "litellm_output_reasoning_tokens_metric",
                "Reasoning tokens reported in completion_tokens_details.reasoning_tokens",
                labelnames=self.get_labels_for_metric("litellm_output_reasoning_tokens_metric"),
            )

            self.litellm_output_audio_tokens_metric = self._counter_factory(
                "litellm_output_audio_tokens_metric",
                "Audio output tokens reported in completion_tokens_details.audio_tokens",
                labelnames=self.get_labels_for_metric("litellm_output_audio_tokens_metric"),
            )

            self.litellm_video_duration_seconds_metric = self._counter_factory(
                "litellm_video_duration_seconds_metric",
                "Seconds of video generated, from usage.duration_seconds on video generation calls",
                labelnames=self.get_labels_for_metric("litellm_video_duration_seconds_metric"),
            )

            self.litellm_images_generated_metric = self._counter_factory(
                "litellm_images_generated_metric",
                "Number of images generated, from the image generation response",
                labelnames=self.get_labels_for_metric("litellm_images_generated_metric"),
            )

            # Remaining Budget for Team
            self.litellm_remaining_team_budget_metric = self._gauge_factory(
                "litellm_remaining_team_budget_metric",
                "Remaining budget for team",
                labelnames=self.get_labels_for_metric("litellm_remaining_team_budget_metric"),
            )

            # Max Budget for Team
            self.litellm_team_max_budget_metric = self._gauge_factory(
                "litellm_team_max_budget_metric",
                "Maximum budget set for team",
                labelnames=self.get_labels_for_metric("litellm_team_max_budget_metric"),
            )

            # Team Budget Reset At
            self.litellm_team_budget_remaining_hours_metric = self._gauge_factory(
                "litellm_team_budget_remaining_hours_metric",
                "Remaining days for team budget to be reset",
                labelnames=self.get_labels_for_metric("litellm_team_budget_remaining_hours_metric"),
            )

            # Number of members in a team
            self.litellm_team_members_metric = self._gauge_factory(
                "litellm_team_members_metric",
                "Number of members in a team",
                labelnames=self.get_labels_for_metric("litellm_team_members_metric"),
            )

            # Remaining Budget for Org
            self.litellm_remaining_org_budget_metric = self._gauge_factory(
                "litellm_remaining_org_budget_metric",
                "Remaining budget for org",
                labelnames=self.get_labels_for_metric("litellm_remaining_org_budget_metric"),
            )

            # Max Budget for Org
            self.litellm_org_max_budget_metric = self._gauge_factory(
                "litellm_org_max_budget_metric",
                "Maximum budget set for org",
                labelnames=self.get_labels_for_metric("litellm_org_max_budget_metric"),
            )

            # Org Budget Reset At
            self.litellm_org_budget_remaining_hours_metric = self._gauge_factory(
                "litellm_org_budget_remaining_hours_metric",
                "Remaining hours for org budget to be reset",
                labelnames=self.get_labels_for_metric("litellm_org_budget_remaining_hours_metric"),
            )

            # Remaining Budget for API Key
            self.litellm_remaining_api_key_budget_metric = self._gauge_factory(
                "litellm_remaining_api_key_budget_metric",
                "Remaining budget for api key",
                labelnames=self.get_labels_for_metric("litellm_remaining_api_key_budget_metric"),
            )

            # Max Budget for API Key
            self.litellm_api_key_max_budget_metric = self._gauge_factory(
                "litellm_api_key_max_budget_metric",
                "Maximum budget set for api key",
                labelnames=self.get_labels_for_metric("litellm_api_key_max_budget_metric"),
            )

            self.litellm_api_key_budget_remaining_hours_metric = self._gauge_factory(
                "litellm_api_key_budget_remaining_hours_metric",
                "Remaining hours for api key budget to be reset",
                labelnames=self.get_labels_for_metric("litellm_api_key_budget_remaining_hours_metric"),
            )

            # Remaining Budget for User
            self.litellm_remaining_user_budget_metric = self._gauge_factory(
                "litellm_remaining_user_budget_metric",
                "Remaining budget for user",
                labelnames=self.get_labels_for_metric("litellm_remaining_user_budget_metric"),
            )

            # Max Budget for User
            self.litellm_user_max_budget_metric = self._gauge_factory(
                "litellm_user_max_budget_metric",
                "Maximum budget set for user",
                labelnames=self.get_labels_for_metric("litellm_user_max_budget_metric"),
            )

            self.litellm_user_budget_remaining_hours_metric = self._gauge_factory(
                "litellm_user_budget_remaining_hours_metric",
                "Remaining hours for user budget to be reset",
                labelnames=self.get_labels_for_metric("litellm_user_budget_remaining_hours_metric"),
            )

            self.litellm_remaining_customer_budget_metric = self._gauge_factory(
                "litellm_remaining_customer_budget_metric",
                "Remaining budget for customer (end user)",
                labelnames=self.get_labels_for_metric("litellm_remaining_customer_budget_metric"),
            )

            self.litellm_customer_max_budget_metric = self._gauge_factory(
                "litellm_customer_max_budget_metric",
                "Maximum budget set for customer (end user)",
                labelnames=self.get_labels_for_metric("litellm_customer_max_budget_metric"),
            )

            self.litellm_customer_budget_remaining_hours_metric = self._gauge_factory(
                "litellm_customer_budget_remaining_hours_metric",
                "Remaining hours for customer (end user) budget to be reset",
                labelnames=self.get_labels_for_metric("litellm_customer_budget_remaining_hours_metric"),
            )

            ########################################
            # LiteLLM Virtual API KEY metrics
            ########################################

            # Remaining MODEL RPM limit for API Key
            self.litellm_remaining_api_key_requests_for_model = self._gauge_factory(
                "litellm_remaining_api_key_requests_for_model",
                "Remaining Requests API Key can make for model (model based rpm limit on key)",
                labelnames=self.get_labels_for_metric("litellm_remaining_api_key_requests_for_model"),
            )

            # Remaining MODEL TPM limit for API Key
            self.litellm_remaining_api_key_tokens_for_model = self._gauge_factory(
                "litellm_remaining_api_key_tokens_for_model",
                "Remaining Tokens API Key can make for model (model based tpm limit on key)",
                labelnames=self.get_labels_for_metric("litellm_remaining_api_key_tokens_for_model"),
            )

            self.litellm_api_key_rate_limit_allowed_metric = self._gauge_factory(
                "litellm_api_key_rate_limit_allowed_metric",
                "Configured rate limit for the API Key in the current window (rpm_limit / tpm_limit), by rate_limit_type",
                labelnames=self.get_labels_for_metric("litellm_api_key_rate_limit_allowed_metric"),
            )

            self.litellm_api_key_rate_limit_used_metric = self._gauge_factory(
                "litellm_api_key_rate_limit_used_metric",
                "Requests or tokens the API Key has consumed in the current rate limit window, by rate_limit_type",
                labelnames=self.get_labels_for_metric("litellm_api_key_rate_limit_used_metric"),
            )

            self.litellm_team_rate_limit_allowed_metric = self._gauge_factory(
                "litellm_team_rate_limit_allowed_metric",
                "Configured rate limit for the Team in the current window (team rpm_limit / tpm_limit), by rate_limit_type",
                labelnames=self.get_labels_for_metric("litellm_team_rate_limit_allowed_metric"),
            )

            self.litellm_team_rate_limit_used_metric = self._gauge_factory(
                "litellm_team_rate_limit_used_metric",
                "Requests or tokens the Team has consumed in the current rate limit window, by rate_limit_type",
                labelnames=self.get_labels_for_metric("litellm_team_rate_limit_used_metric"),
            )

            self.litellm_project_model_rate_limit_allowed_metric = self._gauge_factory(
                "litellm_project_model_rate_limit_allowed_metric",
                (
                    "Configured rate limit for the Project on the requested model in the current window "
                    "(model_rpm_limit / model_tpm_limit / model_itpm_limit / model_otpm_limit), by rate_limit_type"
                ),
                labelnames=self.get_labels_for_metric("litellm_project_model_rate_limit_allowed_metric"),
            )

            self.litellm_project_model_rate_limit_used_metric = self._gauge_factory(
                "litellm_project_model_rate_limit_used_metric",
                (
                    "Requests or tokens the Project has consumed on the requested model in the current rate limit "
                    "window, by rate_limit_type"
                ),
                labelnames=self.get_labels_for_metric("litellm_project_model_rate_limit_used_metric"),
            )

            ########################################
            # LLM API Deployment Metrics / analytics
            ########################################

            # Remaining Rate Limit for model
            self.litellm_remaining_requests_metric = self._gauge_factory(
                "litellm_remaining_requests_metric",
                "LLM Deployment Analytics - remaining requests for model, returned from LLM API Provider",
                labelnames=self.get_labels_for_metric("litellm_remaining_requests_metric"),
            )

            self.litellm_remaining_tokens_metric = self._gauge_factory(
                "litellm_remaining_tokens_metric",
                "remaining tokens for model, returned from LLM API Provider",
                labelnames=self.get_labels_for_metric("litellm_remaining_tokens_metric"),
            )

            self.litellm_overhead_latency_metric = self._histogram_factory(
                "litellm_overhead_latency_metric",
                "Latency overhead (seconds) added by LiteLLM processing",
                labelnames=self.get_labels_for_metric("litellm_overhead_latency_metric"),
                buckets=self.latency_buckets,
            )

            self.litellm_overhead_with_guardrails_latency_metric = self._histogram_factory(
                "litellm_overhead_with_guardrails_latency_metric",
                "Total internal latency (seconds) added by LiteLLM, including "
                "pre/post-call guardrails (excludes the LLM API call)",
                labelnames=self.get_labels_for_metric("litellm_overhead_with_guardrails_latency_metric"),
                buckets=self.latency_buckets,
            )

            # Request queue time metric
            self.litellm_request_queue_time_metric = self._histogram_factory(
                "litellm_request_queue_time_seconds",
                "Time (seconds) from request arrival at the proxy to the start of pre-call "
                "processing -- includes authentication and any ASGI-level queueing",
                labelnames=self.get_labels_for_metric("litellm_request_queue_time_seconds"),
                buckets=self.latency_buckets,
            )

            # Guardrail metrics
            self.litellm_guardrail_latency_metric = self._histogram_factory(
                "litellm_guardrail_latency_seconds",
                "Latency (seconds) for guardrail execution",
                labelnames=["guardrail_name", "status", "error_type", "hook_type"],
                buckets=self.latency_buckets,
            )

            self.litellm_guardrail_errors_total = self._counter_factory(
                "litellm_guardrail_errors_total",
                "Total number of errors encountered during guardrail execution",
                labelnames=["guardrail_name", "error_type", "hook_type"],
            )

            self.litellm_guardrail_requests_total = self._counter_factory(
                "litellm_guardrail_requests_total",
                "Total number of guardrail invocations",
                labelnames=["guardrail_name", "status", "hook_type"],
            )

            self.litellm_guardrail_actions_total = self._counter_factory(
                "litellm_guardrail_actions_total",
                "Total number of guardrail actions taken",
                labelnames=list(self._guardrail_action_labelnames),
            )
            # llm api provider budget metrics
            self.litellm_provider_remaining_budget_metric = self._gauge_factory(
                "litellm_provider_remaining_budget_metric",
                "Remaining budget for provider - used when you set provider budget limits",
                labelnames=["api_provider"],
            )

            # Metric for deployment state
            self.litellm_deployment_state = self._gauge_factory(
                "litellm_deployment_state",
                "LLM Deployment Analytics - The state of the deployment: 0 = healthy, 1 = partial outage, 2 = complete outage",
                labelnames=self.get_labels_for_metric("litellm_deployment_state"),
            )

            self.litellm_deployment_tpm_limit = self._gauge_factory(
                "litellm_deployment_tpm_limit",
                "Deployment TPM limit found in config",
                labelnames=self.get_labels_for_metric("litellm_deployment_tpm_limit"),
            )

            self.litellm_deployment_rpm_limit = self._gauge_factory(
                "litellm_deployment_rpm_limit",
                "Deployment RPM limit found in config",
                labelnames=self.get_labels_for_metric("litellm_deployment_rpm_limit"),
            )

            self.litellm_deployment_cooled_down = self._counter_factory(
                "litellm_deployment_cooled_down",
                "LLM Deployment Analytics - Number of times a deployment has been cooled down by LiteLLM load balancing logic. exception_status is the status of the exception that caused the deployment to be cooled down",
                # labelnames=_logged_llm_labels + [EXCEPTION_STATUS],
                labelnames=self.get_labels_for_metric("litellm_deployment_cooled_down"),
            )

            self.litellm_deployment_pod_cooled_down = self._counter_factory(
                "litellm_deployment_pod_cooled_down",
                "LLM Deployment Analytics - Number of times one Kubernetes pod of a deployment has been cooled down by LiteLLM load balancing logic while the deployment kept serving. exception_status is the status of the exception that caused the pod to be cooled down",
                labelnames=self.get_labels_for_metric("litellm_deployment_pod_cooled_down"),
            )

            self.litellm_deployment_success_responses = self._counter_factory(
                name="litellm_deployment_success_responses",
                documentation="LLM Deployment Analytics - Total number of successful LLM API calls via litellm",
                labelnames=self.get_labels_for_metric("litellm_deployment_success_responses"),
            )
            self.litellm_deployment_failure_responses = self._counter_factory(
                name="litellm_deployment_failure_responses",
                documentation="LLM Deployment Analytics - Total number of failed LLM API calls for a specific LLM deploymeny. exception_status is the status of the exception from the llm api",
                labelnames=self.get_labels_for_metric("litellm_deployment_failure_responses"),
            )

            self.litellm_deployment_total_requests = self._counter_factory(
                name="litellm_deployment_total_requests",
                documentation="LLM Deployment Analytics - Total number of LLM API calls via litellm - success + failure",
                labelnames=self.get_labels_for_metric("litellm_deployment_total_requests"),
            )

            # Deployment Latency tracking
            self.litellm_deployment_latency_per_output_token = self._histogram_factory(
                name="litellm_deployment_latency_per_output_token",
                documentation="LLM Deployment Analytics - Latency per output token",
                labelnames=self.get_labels_for_metric("litellm_deployment_latency_per_output_token"),
            )

            self.litellm_deployment_successful_fallbacks: _MetricLike[PrometheusCounter] = self._counter_factory(
                "litellm_deployment_successful_fallbacks",
                "LLM Deployment Analytics - Number of successful fallback requests from primary model -> fallback model",
                labelnames=self.get_labels_for_metric("litellm_deployment_successful_fallbacks"),
            )

            self.litellm_deployment_failed_fallbacks: _MetricLike[PrometheusCounter] = self._counter_factory(
                "litellm_deployment_failed_fallbacks",
                "LLM Deployment Analytics - Number of failed fallback requests from primary model -> fallback model",
                labelnames=self.get_labels_for_metric("litellm_deployment_failed_fallbacks"),
            )

            self.litellm_dynamic_limiter_share_tokens: _MetricLike[Gauge] = self._gauge_factory(
                "litellm_dynamic_limiter_share_tokens",
                "Dynamic rate limiter: the team's share of the model's TPM, as of the team's last settled request",
                labelnames=self.get_labels_for_metric("litellm_dynamic_limiter_share_tokens"),
                multiprocess_mode="livemostrecent",
            )

            self.litellm_dynamic_limiter_borrowed_tokens: _MetricLike[Gauge] = self._gauge_factory(
                "litellm_dynamic_limiter_borrowed_tokens",
                "Dynamic rate limiter: tokens the team has used above its share this window, 0 while under its share",
                labelnames=self.get_labels_for_metric("litellm_dynamic_limiter_borrowed_tokens"),
                multiprocess_mode="livemostrecent",
            )

            self.litellm_dynamic_limiter_throttled_total: _MetricLike[PrometheusCounter] = self._counter_factory(
                "litellm_dynamic_limiter_throttled_total",
                "Dynamic rate limiter: requests refused per team, model and reason, "
                "the reason being the value of the response's rate_limited_by header",
                labelnames=self.get_labels_for_metric("litellm_dynamic_limiter_throttled_total"),
            )

            # Callback Logging Failure Metrics
            self.litellm_callback_logging_failures_metric = self._counter_factory(
                name="litellm_callback_logging_failures_metric",
                documentation="Total number of failures when emitting logs to callbacks (e.g. s3_v2, langfuse, etc)",
                labelnames=["callback_name"],
            )

            self.litellm_llm_api_failed_requests_metric = self._counter_factory(
                name="litellm_llm_api_failed_requests_metric",
                documentation="deprecated - use litellm_proxy_failed_requests_metric",
                labelnames=self.get_labels_for_metric("litellm_llm_api_failed_requests_metric"),
            )

            self.litellm_requests_metric = self._counter_factory(
                name="litellm_requests_metric",
                documentation="deprecated - use litellm_proxy_total_requests_metric. Total number of LLM calls to litellm - track total per API Key, team, user",
                labelnames=self.get_labels_for_metric("litellm_requests_metric"),
            )

            self.litellm_zero_cost_requests_total = self._counter_factory(
                name="litellm_zero_cost_requests_total",
                documentation=(
                    "Requests that carried usage but were logged at $0 on a model whose pricing entry "
                    "has a non-zero rate, or on a Bedrock ARN that names no priced model, by reason "
                    "(missing_pricing_key, pricing_not_applied, cost_calculation_error, unpriced_bedrock_arn)"
                ),
                labelnames=self.get_labels_for_metric("litellm_zero_cost_requests_total"),
            )

            self.litellm_provider_filtered_responses_total = self._counter_factory(
                name="litellm_provider_filtered_responses_total",
                documentation=(
                    "Successful responses whose output the provider's content filter blocked or cut short, "
                    "by the provider's finish or block reason (content_filter when it gives no known one)"
                ),
                labelnames=self.get_labels_for_metric("litellm_provider_filtered_responses_total"),
            )

            self.litellm_spend_capture_rate = self._gauge_factory(
                "litellm_spend_capture_rate",
                (
                    "Share of the provider's bill LiteLLM captured as spend over the scheduled check's window "
                    "(captured spend / provider bill), by api_provider; NaN when the last check produced no rate"
                ),
                labelnames=self.get_labels_for_metric("litellm_spend_capture_rate"),
            )

            # Cache metrics
            self.litellm_cache_hits_metric = self._counter_factory(
                name="litellm_cache_hits_metric",
                documentation="Total number of LiteLLM cache hits",
                labelnames=self.get_labels_for_metric("litellm_cache_hits_metric"),
            )

            self.litellm_cache_misses_metric = self._counter_factory(
                name="litellm_cache_misses_metric",
                documentation="Total number of LiteLLM cache misses",
                labelnames=self.get_labels_for_metric("litellm_cache_misses_metric"),
            )

            self.litellm_cached_tokens_metric = self._counter_factory(
                name="litellm_cached_tokens_metric",
                documentation="Total tokens served from LiteLLM cache",
                labelnames=self.get_labels_for_metric("litellm_cached_tokens_metric"),
            )

            # Provider prompt-caching metrics
            self.litellm_provider_cache_read_input_tokens_metric = self._counter_factory(
                name="litellm_provider_cache_read_input_tokens_metric",
                documentation="Total prompt/input tokens read from provider prompt cache (e.g. OpenAI/Anthropic/Gemini/Bedrock)",
                labelnames=self.get_labels_for_metric("litellm_provider_cache_read_input_tokens_metric"),
            )

            self.litellm_provider_cache_creation_input_tokens_metric = self._counter_factory(
                name="litellm_provider_cache_creation_input_tokens_metric",
                documentation="Total prompt/input tokens written to provider prompt cache (e.g. Anthropic/Bedrock)",
                labelnames=self.get_labels_for_metric("litellm_provider_cache_creation_input_tokens_metric"),
            )

            # User and Team count metrics
            self.litellm_total_users_metric = self._gauge_factory(
                "litellm_total_users",
                "Total number of users in LiteLLM",
                labelnames=[],
            )

            self.litellm_active_users_metric = self._gauge_factory(
                "litellm_active_users",
                "Number of billable users in LiteLLM (excludes SCIM-deactivated users)",
                labelnames=[],
            )

            self.litellm_teams_count_metric = self._gauge_factory(
                "litellm_teams_count",
                "Total number of teams in LiteLLM",
                labelnames=[],
            )

            ########################################
            # Managed Batch Metrics
            ########################################
            self.litellm_managed_batch_created_total = self._counter_factory(
                name="litellm_managed_batch_created_total",
                documentation="Total number of managed batches created",
                labelnames=[
                    "model",
                    "api_provider",
                    "user",
                    "user_email",
                    "api_key_alias",
                ],
            )

            self.litellm_managed_file_size_bytes = self._gauge_factory(
                "litellm_managed_file_size_bytes",
                "Size of the most recent managed batch file in bytes (last-seen value per label combination)",
                labelnames=["purpose", "file_type", "model", "api_provider", "user"],
            )

            self.litellm_managed_batch_duration_seconds = self._histogram_factory(
                "litellm_managed_batch_duration_seconds",
                "Duration of completed managed batches in seconds (completed_at - created_at)",
                labelnames=["model", "api_provider"],
                buckets=BATCH_DURATION_BUCKETS,
            )

            self.litellm_managed_file_created_total = self._counter_factory(
                name="litellm_managed_file_created_total",
                documentation="Total number of managed files created",
                labelnames=[
                    "model",
                    "api_provider",
                    "user",
                    "user_email",
                    "api_key_alias",
                ],
            )

            self.litellm_managed_file_deleted_total = self._counter_factory(
                name="litellm_managed_file_deleted_total",
                documentation="Total number of managed file deletions (success or blocked)",
                labelnames=["result"],
            )

            self.litellm_check_batch_cost_jobs_polled = self._gauge_factory(
                "litellm_check_batch_cost_jobs_polled",
                "Number of unprocessed batches found by the last CheckBatchCost poll",
                labelnames=[],
            )

            self.litellm_check_batch_cost_jobs_processed_total = self._counter_factory(
                name="litellm_check_batch_cost_jobs_processed_total",
                documentation="Total number of batches successfully cost-tracked by CheckBatchCost",
                labelnames=["model", "api_provider"],
            )

            self.litellm_check_batch_cost_errors_total = self._counter_factory(
                name="litellm_check_batch_cost_errors_total",
                documentation="Total number of errors in CheckBatchCost by error type",
                labelnames=["error_type"],
            )

            self.litellm_check_batch_cost_last_run_timestamp = self._gauge_factory(
                "litellm_check_batch_cost_last_run_timestamp",
                "Unix timestamp of the last CheckBatchCost job run",
                labelnames=[],
            )

            ########################################
            # MCP Tool Call Metrics
            ########################################
            self.litellm_mcp_tool_calls_total = self._counter_factory(
                name="litellm_mcp_tool_calls_total",
                documentation="Total MCP tool calls, segmented by tool and server name",
                labelnames=self.get_labels_for_metric("litellm_mcp_tool_calls_total"),
            )

            self.litellm_mcp_tool_call_spend_metric = self._counter_factory(
                name="litellm_mcp_tool_call_spend_metric",
                documentation="Total spend on MCP tool calls, segmented by tool and server name",
                labelnames=self.get_labels_for_metric("litellm_mcp_tool_call_spend_metric"),
            )

            self._event_loop_lag_sampler: Final = start_event_loop_lag_sampler(self._gauge_factory)

        except Exception as e:
            print_verbose(f"Got exception on init prometheus client {e}")
            raise e

    def _parse_prometheus_config(self) -> dict[str, list[str]]:
        """Parse prometheus metrics configuration for label filtering and enabled metrics"""
        import litellm
        from litellm.types.integrations.prometheus import PrometheusMetricsConfig

        config: Final = litellm.prometheus_metrics_config

        # If no config is provided, return empty dict (no filtering)
        if not config:
            return {}

        verbose_logger.debug("prometheus config: %s", config)

        # Parse and validate all configuration groups
        parsed_configs: Final = list[PrometheusMetricsConfig]()
        self.enabled_metrics = set[str]()

        for group_config in config:
            if isinstance(group_config, dict):
                parsed_config = PrometheusMetricsConfig(**group_config)
            else:
                parsed_config = group_config

            parsed_configs.append(parsed_config)
            self.enabled_metrics.update(parsed_config.metrics)

        # Validate all configurations
        validation_results: Final = self._validate_all_configurations(parsed_configs)

        if validation_results.has_errors:
            self._pretty_print_validation_errors(validation_results)
            error_message = "Configuration validation failed:\n" + "\n".join(validation_results.all_error_messages)
            raise ValueError(error_message)

        # Build label filters from valid configurations
        label_filters: Final = self._build_label_filters(parsed_configs)

        if litellm.suppress_startup_output is not True:
            self._pretty_print_prometheus_config(label_filters)
        return label_filters

    def _parse_exclude_config(self) -> tuple[frozenset[str], frozenset[str]]:
        """Parse and validate the global ``exclude_metrics`` / ``exclude_labels`` settings."""
        from typing import get_args

        import litellm

        exclude_metrics: Final = frozenset(litellm.prometheus_exclude_metrics or ())
        exclude_labels: Final = frozenset(litellm.prometheus_exclude_labels or ())

        valid_metrics: Final = frozenset(get_args(DEFINED_PROMETHEUS_METRICS))
        invalid_metrics: Final = sorted(exclude_metrics - valid_metrics)

        valid_labels: Final = self._all_defined_labels()
        invalid_labels: Final = sorted(exclude_labels - valid_labels)

        errors: Final = (
            *(f"Invalid metric name in prometheus_exclude_metrics: {metric}" for metric in invalid_metrics),
            *(f"Invalid label name in prometheus_exclude_labels: {label}" for label in invalid_labels),
        )
        if errors:
            raise ValueError("Prometheus exclude configuration validation failed:\n" + "\n".join(errors))

        return exclude_metrics, exclude_labels

    @staticmethod
    def _all_defined_labels() -> frozenset[str]:
        """Every label a metric can emit: enum labels, hard-coded labels, and configured custom labels / tags."""
        import litellm

        builtin_labels: Final = frozenset(label.value for label in UserAPIKeyLabelNames)
        custom_metadata_labels: Final = frozenset(
            sanitize_prometheus_label_name(label) for label in litellm.custom_prometheus_metadata_labels
        )
        custom_tag_labels: Final = frozenset(
            sanitize_prometheus_label_name(f"tag_{tag}") for tag in litellm.custom_prometheus_tags
        )
        return builtin_labels | _NON_ENUM_METRIC_LABELS | custom_metadata_labels | custom_tag_labels

    def _validate_all_configurations(self, parsed_configs: Sequence[PrometheusMetricsConfig]) -> ValidationResults:
        """Validate all metric configurations and return collected errors"""
        metric_errors: Final = list[MetricValidationError]()
        label_errors: Final = list[LabelValidationError]()

        for config in parsed_configs:
            for metric_name in config.metrics:
                # Validate metric name
                metric_error = self._validate_single_metric_name(metric_name)
                if metric_error:
                    metric_errors.append(metric_error)
                    continue  # Skip label validation if metric name is invalid

                # Validate labels if provided
                if config.include_labels:
                    label_error = self._validate_single_metric_labels(metric_name, config.include_labels)
                    if label_error:
                        label_errors.append(label_error)

        return ValidationResults(metric_errors=metric_errors, label_errors=label_errors)

    def _validate_single_metric_name(self, metric_name: str) -> MetricValidationError | None:
        """Validate a single metric name"""
        from typing import get_args

        if metric_name not in set(get_args(DEFINED_PROMETHEUS_METRICS)):
            return MetricValidationError(
                metric_name=metric_name,
                valid_metrics=get_args(DEFINED_PROMETHEUS_METRICS),
            )
        return None

    def _validate_single_metric_labels(self, metric_name: str, labels: list[str]) -> LabelValidationError | None:
        """Validate labels for a single metric"""
        from typing import cast

        # Get valid labels for this metric from PrometheusMetricLabels
        valid_labels: Final = PrometheusMetricLabels.get_labels(cast(DEFINED_PROMETHEUS_METRICS, metric_name))

        # Find invalid labels
        invalid_labels: Final = [label for label in labels if label not in valid_labels]

        if invalid_labels:
            return LabelValidationError(
                metric_name=metric_name,
                invalid_labels=invalid_labels,
                valid_labels=valid_labels,
            )
        return None

    def _build_label_filters(self, parsed_configs: Sequence[PrometheusMetricsConfig]) -> dict[str, list[str]]:
        """Build label filters from validated configurations"""
        label_filters: Final = dict[str, list[str]]()

        for config in parsed_configs:
            for metric_name in config.metrics:
                if config.include_labels:
                    # Only add if metric name is valid (validation already passed)
                    if self._validate_single_metric_name(metric_name) is None:
                        label_filters[metric_name] = config.include_labels

        return label_filters

    #########################################################
    # Pretty print functions
    #########################################################

    def _pretty_print_validation_errors(self, validation_results: ValidationResults) -> None:
        """Pretty print all validation errors using rich"""
        try:
            from rich.console import Console
            from rich.panel import Panel
            from rich.table import Table
            from rich.text import Text

            console: Final = Console()

            # Create error panel title
            title: Final = Text("🚨🚨 Configuration Validation Errors", style="bold red")

            # Print main error panel
            console.print("\n")
            console.print(Panel(title, border_style="red"))

            # Show invalid metric names if any
            if validation_results.metric_errors:
                invalid_metrics: Final = [e.metric_name for e in validation_results.metric_errors]
                valid_metrics = validation_results.metric_errors[0].valid_metrics  # All should have same valid metrics

                metrics_error_text: Final = Text(
                    f"Invalid Metric Names: {', '.join(invalid_metrics)}",
                    style="bold red",
                )
                console.print(Panel(metrics_error_text, border_style="red"))

                metrics_table: Final = Table(
                    title="📊 Valid Metric Names",
                    show_header=True,
                    header_style="bold green",
                    title_justify="left",
                    border_style="green",
                )
                metrics_table.add_column("Available Metrics", style="cyan", no_wrap=True)

                for metric in sorted(valid_metrics):
                    metrics_table.add_row(metric)

                console.print(metrics_table)

            # Show invalid labels if any
            if validation_results.label_errors:
                for error in validation_results.label_errors:
                    labels_error_text = Text(
                        f"Invalid Labels for '{error.metric_name}': {', '.join(error.invalid_labels)}",
                        style="bold red",
                    )
                    console.print(Panel(labels_error_text, border_style="red"))

                    labels_table = Table(
                        title=f"🏷️ Valid Labels for '{error.metric_name}'",
                        show_header=True,
                        header_style="bold green",
                        title_justify="left",
                        border_style="green",
                    )
                    labels_table.add_column("Valid Labels", style="cyan", no_wrap=True)

                    for label in sorted(error.valid_labels):
                        labels_table.add_row(label)

                    console.print(labels_table)

            console.print("\n")

        except ImportError:
            # Fallback to simple logging if rich is not available
            for metric_error in validation_results.metric_errors:
                verbose_logger.error(metric_error.message)
            for label_error in validation_results.label_errors:
                verbose_logger.error(label_error.message)

    #########################################################
    # End of pretty print functions
    #########################################################

    def _pretty_print_prometheus_config(self, label_filters: dict[str, list[str]]) -> None:
        """Pretty print the processed prometheus configuration using rich"""
        try:
            from rich.console import Console
            from rich.panel import Panel
            from rich.table import Table
            from rich.text import Text

            console: Final = Console()

            # Create main panel title
            title: Final = Text("Prometheus Configuration Processed", style="bold blue")

            # Create enabled metrics table
            metrics_table: Final = Table(
                title="📊 Enabled Metrics",
                show_header=True,
                header_style="bold magenta",
                title_justify="left",
            )
            metrics_table.add_column("Metric Name", style="cyan", no_wrap=True)

            if hasattr(self, "enabled_metrics") and self.enabled_metrics:
                for metric in sorted(self.enabled_metrics):
                    metrics_table.add_row(metric)
            else:
                metrics_table.add_row("[yellow]All metrics enabled (no filter applied)[/yellow]")

            # Create label filters table
            labels_table: Final = Table(
                title="🏷️  Label Filters",
                show_header=True,
                header_style="bold green",
                title_justify="left",
            )
            labels_table.add_column("Metric Name", style="cyan", no_wrap=True)
            labels_table.add_column("Allowed Labels", style="yellow")

            if label_filters:
                for metric_name, labels in sorted(label_filters.items()):
                    labels_str = ", ".join(labels) if labels else "[dim]No labels specified[/dim]"
                    labels_table.add_row(metric_name, labels_str)
            else:
                labels_table.add_row(
                    "[yellow]No label filtering applied[/yellow]",
                    "[dim]All default labels will be used[/dim]",
                )

            # Print everything in a nice panel
            console.print("\n")
            console.print(Panel(title, border_style="blue"))
            console.print(metrics_table)
            console.print(labels_table)
            console.print("\n")

        except ImportError:
            # Fallback to simple logging if rich is not available
            verbose_logger.info(
                "Enabled metrics: %s",
                sorted(self.enabled_metrics) if hasattr(self, "enabled_metrics") else "All metrics",
            )
            verbose_logger.info("Label filters: %s", label_filters)

    def _is_metric_enabled(self, metric_name: str) -> bool:
        """Check if a metric is enabled based on configuration"""
        if metric_name in self.exclude_metrics:
            return False

        # If no specific configuration is provided, enable all metrics (default behavior)
        if not hasattr(self, "enabled_metrics"):
            return True

        # If enabled_metrics is empty, enable all metrics
        if not self.enabled_metrics:
            return True

        return metric_name in self.enabled_metrics

    async def async_close_proxy(self) -> None:
        if self._event_loop_lag_sampler is not None:
            self._event_loop_lag_sampler.cancel()
        if self.otlp_metrics_pusher is not None:
            await asyncio.to_thread(self.otlp_metrics_pusher.stop)

    def _create_metric_factory(
        self,
        metric_class: Callable[..., _MetricT],
        shares_overflow_series: bool = True,
        limits: PrometheusSeriesLimits | None = None,
    ) -> Callable[..., NoOpMetric | _MetricT | _LabeledMetric[_MetricT]]:
        """Create a factory function that returns either a real metric or a no-op metric"""
        series_limits: Final = self._series_limits if limits is None else limits

        def factory(*args: object, **kwargs) -> NoOpMetric | _MetricT | _LabeledMetric[_MetricT]:
            # Extract metric name from the first argument or 'name' keyword argument
            metric_name: Final = str(args[0] if args else kwargs.get("name", ""))

            if not self._is_metric_enabled(metric_name):
                return NoOpMetric()

            original_labelnames: Final = tuple(kwargs.get("labelnames") or ())
            kept: Final = tuple(name for name in original_labelnames if name not in self.exclude_labels)
            if not original_labelnames or (kept == original_labelnames and not series_limits.enabled):
                return metric_class(*args, **kwargs)

            return _LabeledMetric(
                metric=metric_class(*args, **{**kwargs, "labelnames": kept}),
                metric_name=metric_name,
                original_labelnames=original_labelnames,
                excluded_labels=self.exclude_labels,
                tracker=self._series_cap_tracker,
                limits=series_limits,
                shares_overflow_series=shares_overflow_series,
            )

        return factory

    @staticmethod
    def _configured_series_limits(multiprocess_mode: bool) -> PrometheusSeriesLimits:
        limits: Final = PrometheusSeriesLimits(
            max_series=_positive_or_ignored(
                "prometheus_metrics_max_series_per_metric",
                litellm.prometheus_metrics_max_series_per_metric,
                _POSITIVE_SERIES_CAP,
            ),
            ttl_seconds=_positive_or_ignored(
                "prometheus_metrics_ttl_seconds", litellm.prometheus_metrics_ttl_seconds, _POSITIVE_SERIES_TTL
            ),
            cleanup_interval_seconds=_cleanup_interval_or_default(litellm.prometheus_metrics_cleanup_interval_seconds),
        )
        if limits.ttl_seconds is None or not multiprocess_mode:
            return limits
        verbose_logger.warning(
            "prometheus_metrics_ttl_seconds is ignored while PROMETHEUS_MULTIPROC_DIR is set: the prometheus "
            "client cannot remove a series in multi-process mode. prometheus_metrics_max_series_per_metric "
            "still applies"
        )
        return replace(limits, ttl_seconds=None)

    def get_labels_for_metric(self, metric_name: DEFINED_PROMETHEUS_METRICS) -> list[str]:
        """
        Get the labels for a metric, filtered if configured.

        The result is cached on the instance so the label set used to
        construct each Prometheus metric at ``__init__`` time stays in lock
        step with the label set passed to ``counter.labels(...)`` at
        runtime, even if the underlying module-level toggles consulted by
        :meth:`PrometheusMetricLabels.get_labels` (e.g.
        ``litellm.prometheus_emit_rate_limit_labels``,
        ``litellm.prometheus_emit_stream_label``) are flipped after the
        logger has been created.
        """
        cached: Final = self._cached_metric_labels.get(metric_name)
        if cached is not None:
            return cached

        # Get default labels for this metric from PrometheusMetricLabels
        default_labels: Final = PrometheusMetricLabels.get_labels(metric_name)

        resolved_labels: Final = [
            label
            for label in default_labels
            if label not in self.exclude_labels
            and (metric_name not in self.label_filters or label in self.label_filters[metric_name])
        ]

        self._cached_metric_labels[metric_name] = resolved_labels
        return resolved_labels

    @staticmethod
    def _guardrail_mode_values(info: StandardLoggingGuardrailInformation) -> frozenset[str]:
        mode: Final = info.get("guardrail_mode")
        modes: Final = mode if isinstance(mode, list) else [mode]
        return frozenset(m.value if isinstance(m, GuardrailEventHooks) else m for m in modes if isinstance(m, str))

    @staticmethod
    def _guardrail_is_additive(info: StandardLoggingGuardrailInformation) -> bool:
        mode_values: Final = PrometheusLogger._guardrail_mode_values(info)
        return bool(mode_values) and mode_values <= PrometheusLogger._ADDITIVE_GUARDRAIL_MODES

    @staticmethod
    def _guardrail_started_at(info: Mapping[str, object]) -> float | None:
        started_at: Final = info.get("start_time")
        return started_at if isinstance(started_at, (int, float)) else None

    @staticmethod
    def _guardrail_span(info: Mapping[str, object]) -> tuple[float, float] | None:
        started_at: Final = PrometheusLogger._guardrail_started_at(info)
        ended_at: Final = info.get("end_time")
        if started_at is None or not isinstance(ended_at, (int, float)):
            return None
        return (started_at, ended_at)

    @staticmethod
    def _guardrail_ran_before_llm_call(
        info: StandardLoggingGuardrailInformation, llm_call_started_at: float | None
    ) -> bool:
        """A guardrail configured for both pre_call and post_call logs both modes on
        each run, so its start time decides which side of the LLM call it ran on."""
        started_at: Final = PrometheusLogger._guardrail_started_at(info)
        if started_at is not None and llm_call_started_at is not None:
            return started_at < llm_call_started_at
        return PrometheusLogger._guardrail_mode_values(info) == frozenset((GuardrailEventHooks.pre_call.value,))

    @staticmethod
    def _additive_guardrail_entries(
        standard_logging_payload: StandardLoggingPayload,
    ) -> tuple[StandardLoggingGuardrailInformation, ...]:
        """Pre/post-call guardrail runs on the payload.

        during_call guardrails run concurrently with the LLM call, so their
        wall-clock overlaps the provider call and is not additive overhead;
        logging_only and MCP modes never block the user-facing response. A
        guardrail counts only when every mode it carries is pre/post-call, so a
        mixed list such as ["pre_call", "during_call"] is excluded.

        guardrail_information is typed as a list, but some guardrails assign a
        single dict directly, so normalize that shape to a one-item list.
        """
        guardrail_information: Final = standard_logging_payload.get("guardrail_information")
        entries: Final[list[StandardLoggingGuardrailInformation]] = (
            [cast("StandardLoggingGuardrailInformation", guardrail_information)]
            if isinstance(guardrail_information, dict)
            else guardrail_information or []
        )
        return tuple(info for info in entries if PrometheusLogger._guardrail_is_additive(info))

    @staticmethod
    def _guardrail_seconds(entries: Iterable[StandardLoggingGuardrailInformation]) -> float:
        return sum((float(info.get("duration") or 0.0) for info in entries), 0.0)

    @staticmethod
    def _get_guardrail_overhead_seconds(
        standard_logging_payload: StandardLoggingPayload,
        overhead_starts_at_proxy_receive: bool = False,
        llm_call_started_at: float | None = None,
    ) -> float:
        """Seconds of additive guardrail time (pre/post-call only) on the payload.

        An overhead that starts at proxy receive time already spans the guardrails
        that ran before the LLM call, so those are left out.
        """
        return PrometheusLogger._guardrail_seconds(
            info
            for info in PrometheusLogger._additive_guardrail_entries(standard_logging_payload)
            if not (
                overhead_starts_at_proxy_receive
                and PrometheusLogger._guardrail_ran_before_llm_call(info, llm_call_started_at)
            )
        )

    @staticmethod
    def _get_pre_call_guardrail_seconds(
        standard_logging_payload: StandardLoggingPayload,
        llm_call_started_at: float | None = None,
    ) -> float:
        """Seconds of guardrail time that an overhead starting at proxy receive time spans.

        Guardrails with run_in_parallel overlap, so timed runs count their combined
        wall-clock once; a run without both timestamps falls back to its duration.
        """
        entries: Final = tuple(
            info
            for info in PrometheusLogger._additive_guardrail_entries(standard_logging_payload)
            if PrometheusLogger._guardrail_ran_before_llm_call(info, llm_call_started_at)
        )
        spans: Final = sorted(span for info in entries if (span := PrometheusLogger._guardrail_span(info)) is not None)
        covered_until: Final = accumulate((ended_at for _, ended_at in spans), max, initial=-math.inf)
        return sum(
            (
                max(ended_at - max(started_at, covered), 0.0)
                for (started_at, ended_at), covered in zip(spans, covered_until)
            ),
            0.0,
        ) + PrometheusLogger._guardrail_seconds(
            info for info in entries if PrometheusLogger._guardrail_span(info) is None
        )

    def _set_overhead_with_guardrails_metric(
        self,
        standard_logging_payload: StandardLoggingPayload,
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext | None = None,
        overhead_starts_at_proxy_receive: bool = False,
        llm_call_started_at: float | None = None,
    ) -> None:
        """Record litellm_overhead_with_guardrails_latency_metric (seconds): SDK overhead +
        pre/post-call guardrail time. Recorded outside the SDK-overhead gate so
        guardrail-only overhead is still captured when litellm_overhead_time_ms
        is 0 or absent.
        """
        litellm_overhead_time_ms: Final = standard_logging_payload["hidden_params"].get("litellm_overhead_time_ms")
        guardrail_overhead_seconds: Final = self._get_guardrail_overhead_seconds(
            standard_logging_payload,
            overhead_starts_at_proxy_receive=overhead_starts_at_proxy_receive and litellm_overhead_time_ms is not None,
            llm_call_started_at=llm_call_started_at,
        )
        if litellm_overhead_time_ms is None and guardrail_overhead_seconds <= 0:
            return
        labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(
                metric_name="litellm_overhead_with_guardrails_latency_metric"
            ),
            enum_values=enum_values,
            label_context=label_context,
        )
        self.litellm_overhead_with_guardrails_latency_metric.labels(**labels).observe(
            ((litellm_overhead_time_ms or 0.0) / 1000) + guardrail_overhead_seconds
        )

    def _track_end_user_metric_series(
        self,
        metric: object,
        metric_name: DEFINED_PROMETHEUS_METRICS,
        labels: Mapping[str, str | None],
    ) -> None:
        """
        Cap the cardinality of metrics that include the ``end_user`` label.

        Called *after* ``metric.labels(...).inc()/observe()`` so the emission is
        recorded in prometheus-client's child map before any eviction runs.
        Series that get evicted before the next scrape lose updates accrued
        since the last scrape — this is inherent to any cardinality cap.
        """
        labelnames: Final = self.get_labels_for_metric(metric_name)
        if UserAPIKeyLabelNames.END_USER.value not in labelnames:
            return
        if labels.get(UserAPIKeyLabelNames.END_USER.value) is None:
            return

        max_series: Final = litellm.prometheus_end_user_metrics_max_series_per_metric
        ttl_seconds: Final = litellm.prometheus_end_user_metrics_ttl_seconds
        if max_series is None and ttl_seconds is None:
            return

        self._bounded_prometheus_series_tracker.track_series(
            metric=metric,
            metric_name=metric_name,
            label_values=tuple(labels.get(label) for label in labelnames),
            max_series=max_series,
            ttl_seconds=ttl_seconds,
            cleanup_interval_seconds=litellm.prometheus_end_user_metrics_cleanup_interval_seconds,
        )

    def _inc_labeled_counter(
        self,
        counter: _MetricLike[PrometheusCounter],
        metric_name: DEFINED_PROMETHEUS_METRICS,
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext | None = None,
        amount: float = 1.0,
    ) -> None:
        _labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(metric_name=metric_name),
            enum_values=enum_values,
            label_context=label_context,
        )
        counter.labels(**_labels).inc(amount)
        self._track_end_user_metric_series(counter, metric_name, _labels)

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ):
        # Define prometheus client
        verbose_logger.debug(
            "prometheus Logging - Enters success logging function (kwargs keys: %s)",
            list(kwargs.keys()) if _is_dict(kwargs) else type(kwargs).__name__,
        )

        # unpack kwargs
        standard_logging_object: Final = kwargs.get("standard_logging_object")

        if standard_logging_object is None and _success_has_no_payload_by_design(kwargs, response_obj):
            verbose_logger.debug(
                "prometheus Logging - skipping a success event with no standard logging payload, call_type=%s",
                kwargs.get("call_type"),
            )
            return
        if not _is_dict(standard_logging_object):
            raise ValueError(f"standard_logging_object is required, got={standard_logging_object}")
        standard_logging_payload: Final = require_attributes(standard_logging_object, StandardLoggingPayload, "get")

        if self._should_skip_metrics_for_invalid_key(kwargs=kwargs, standard_logging_payload=standard_logging_payload):
            return

        logged_model: Final = kwargs.get("model", "")
        litellm_params: Final = require_attributes(kwargs.get("litellm_params", {}) or {}, dict[str, object], "get")
        _metadata: Final = litellm_params.get("metadata") or {}
        get_end_user_id_for_cost_tracking: Final = get_cached_end_user_id_for_cost_tracking()

        end_user_id: Final = get_end_user_id_for_cost_tracking(litellm_params, service_type="prometheus")
        user_id: Final = standard_logging_payload["metadata"]["user_api_key_user_id"]
        user_api_key = standard_logging_payload["metadata"]["user_api_key_hash"]
        user_api_key_alias: Final = standard_logging_payload["metadata"]["user_api_key_alias"]
        user_api_team: Final = standard_logging_payload["metadata"]["user_api_key_team_id"]
        user_api_team_alias: Final = standard_logging_payload["metadata"]["user_api_key_team_alias"]
        user_api_key_org_id: Final = standard_logging_payload["metadata"].get("user_api_key_org_id")
        user_api_key_org_alias: Final = standard_logging_payload["metadata"].get("user_api_key_org_alias")
        output_tokens: Final = standard_logging_payload["completion_tokens"]
        tokens_used: Final = standard_logging_payload["total_tokens"]
        response_cost: Final = await _cost_counted_once_per_batch(
            kwargs, response_obj, standard_logging_payload["response_cost"]
        )
        combined_metadata: Final = _get_combined_custom_metadata_from_standard_logging_payload(
            standard_logging_payload=standard_logging_payload
        )
        _tags: Final = standard_logging_payload["request_tags"]

        print_verbose(
            f"inside track_prometheus_metrics, model {logged_model}, response_cost {response_cost}, tokens_used {tokens_used}, end_user_id {end_user_id}, user_api_key {user_api_key}"
        )

        enum_values: Final = UserAPIKeyLabelValues(
            end_user=end_user_id,
            hashed_api_key=user_api_key,
            api_key_alias=user_api_key_alias,
            requested_model=standard_logging_payload["model_group"],
            model_group=standard_logging_payload["model_group"],
            team=user_api_team,
            team_alias=user_api_team_alias,
            project_id=standard_logging_payload["metadata"].get("user_api_key_project_id"),
            project_alias=standard_logging_payload["metadata"].get("user_api_key_project_alias"),
            org_id=user_api_key_org_id,
            org_alias=user_api_key_org_alias,
            user=user_id,
            user_email=standard_logging_payload["metadata"]["user_api_key_user_email"],
            status_code="200",
            model=logged_model,
            litellm_model_name=logged_model,
            tags=_tags,
            model_id=standard_logging_payload["model_id"],
            api_base=standard_logging_payload["api_base"],
            api_provider=standard_logging_payload["custom_llm_provider"],
            exception_status=None,
            exception_class=None,
            custom_metadata_labels=get_custom_labels_from_metadata(metadata=combined_metadata),
            route=standard_logging_payload["metadata"].get("user_api_key_request_route"),
            client_ip=standard_logging_payload["metadata"].get("requester_ip_address"),
            user_agent=standard_logging_payload["metadata"].get("user_agent"),
            stream=(str(standard_logging_payload.get("stream")) if litellm.prometheus_emit_stream_label else None),
            service_tier=get_service_tier_from_standard_logging_payload(standard_logging_payload),
        )

        if user_api_key is not None and isinstance(user_api_key, str) and user_api_key.startswith("sk-"):
            from litellm.proxy.utils import hash_token

            user_api_key = hash_token(user_api_key)

        label_context: Final = PrometheusLabelFactoryContext(enum_values)  # amortized per request.
        gauge_enum_values: Final = replace(
            enum_values,
            custom_metadata_labels=get_custom_labels_from_metadata(
                metadata=_get_combined_custom_metadata_from_standard_logging_payload(
                    standard_logging_payload=standard_logging_payload, include_router_record=False
                )
            ),
        )
        gauge_label_context: Final = PrometheusLabelFactoryContext(gauge_enum_values)
        model: Final = enum_values.model

        # increment total LLM requests and spend metric
        self._increment_top_level_request_and_spend_metrics(
            end_user_id=end_user_id,
            user_api_key=user_api_key,
            user_api_key_alias=user_api_key_alias,
            model=model,
            user_api_team=user_api_team,
            user_api_team_alias=user_api_team_alias,
            user_id=user_id,
            response_cost=response_cost,
            enum_values=enum_values,
            label_context=label_context,
        )
        self._increment_zero_cost_requests_metric(
            zero_cost_diagnostic=standard_logging_payload.get("zero_cost_diagnostic"),
            enum_values=enum_values,
            label_context=label_context,
        )
        if not standard_logging_payload.get("cache_hit") and not is_unbilled_non_inference_call_from_params(
            standard_logging_payload.get("call_type"), as_str_mapping(kwargs.get("litellm_params")), response_obj
        ):
            self._increment_provider_filtered_responses_metric(
                reason=_provider_filter_reason(response_obj),
                enum_values=enum_values,
                label_context=label_context,
            )

        # input, output, total token metrics
        self._increment_token_metrics(
            # why type ignore below?
            # 1. We just checked if isinstance(standard_logging_payload, dict). Pyright complains.
            # 2. Pyright does not allow us to run isinstance(standard_logging_payload, StandardLoggingPayload) <- this would be ideal
            standard_logging_payload=standard_logging_payload,
            end_user_id=end_user_id,
            user_api_key=user_api_key,
            user_api_key_alias=user_api_key_alias,
            model=model,
            user_api_team=user_api_team,
            user_api_team_alias=user_api_team_alias,
            user_id=user_id,
            enum_values=enum_values,
            label_context=label_context,
        )

        # remaining budget metrics
        await self._increment_remaining_budget_metrics(
            user_api_team=user_api_team,
            user_api_team_alias=user_api_team_alias,
            user_api_key=user_api_key,
            user_api_key_alias=user_api_key_alias,
            litellm_params=litellm_params,
            response_cost=response_cost,
            user_id=user_id,
            user_api_key_org_id=user_api_key_org_id,
            end_user_id=end_user_id,
        )

        # set proxy virtual key rpm/tpm metrics
        self._set_virtual_key_rate_limit_metrics(
            user_api_key=user_api_key,
            user_api_key_alias=user_api_key_alias,
            kwargs=kwargs,
            metadata=_metadata,
            model_id=enum_values.model_id,
        )

        self._set_v3_rate_limit_allowed_and_used_metrics(
            standard_logging_payload=standard_logging_payload,  # pyright: ignore[reportArgumentType]  # isinstance(dict) above narrows the TypedDict to dict[Unknown, Unknown]
            enum_values=gauge_enum_values,
        )

        # set latency metrics
        self._set_latency_metrics(
            kwargs=kwargs,
            model=model,
            user_api_key=user_api_key,
            user_api_key_alias=user_api_key_alias,
            user_api_team=user_api_team,
            user_api_team_alias=user_api_team_alias,
            # why type ignore below?
            # 1. We just checked if isinstance(standard_logging_payload, dict). Pyright complains.
            # 2. Pyright does not allow us to run isinstance(standard_logging_payload, StandardLoggingPayload) <- this would be ideal
            enum_values=enum_values,
            label_context=label_context,
            input_sequence_length=(
                self._get_input_sequence_length(standard_logging_payload, kwargs, response_obj)
                if self._emit_input_sequence_length_label
                else None
            ),
        )

        # set x-ratelimit headers
        self.set_llm_deployment_success_metrics(
            kwargs,
            start_time,
            end_time,
            enum_values,
            output_tokens,
            label_context=label_context,
            gauge_label_context=gauge_label_context,
        )

        # Provider-agnostic fallback: providers like Bedrock and Vertex don't return
        # x-ratelimit-remaining-* headers, so the gauges above only fire for OpenAI /
        # Anthropic / Azure. When the proxy router has tpm/rpm configured for the
        # model_group, derive remaining from configured-limit minus current usage so
        # the same metric is populated for any provider.
        await self._async_set_router_remaining_metrics(
            standard_logging_payload=standard_logging_payload,
            enum_values=gauge_enum_values,
            label_context=gauge_label_context,
        )

        # cache metrics
        self._increment_cache_metrics(
            standard_logging_payload=standard_logging_payload,
            enum_values=enum_values,
            label_context=label_context,
        )

        self._increment_media_generation_metrics(
            standard_logging_payload=standard_logging_payload,
            enum_values=enum_values,
            label_context=label_context,
        )

        # MCP tool call metrics
        self._increment_mcp_tool_call_metrics(
            standard_logging_payload=standard_logging_payload,
            enum_values=enum_values,
            response_cost=response_cost,
        )

        # increment litellm_proxy_total_requests_metric for all successful requests
        # (both streaming and non-streaming) in this single location to prevent
        # double-counting that occurs when async_post_call_success_hook also increments
        request_metadata: Final = {
            **_REQUEST_METADATA_ADAPTER.validate_python(get_litellm_metadata_from_kwargs(kwargs)),
            **_REQUEST_METADATA_ADAPTER.validate_python(_metadata),
        }
        original_model_group: Final = request_metadata.get("original_model_group")
        request_enum_values: Final = replace(
            enum_values,
            requested_model=(
                original_model_group
                if isinstance(original_model_group, str) and original_model_group
                else standard_logging_payload["model_group"]
            ),
        )
        PrometheusLogger._inc_labeled_counter(
            self,
            self.litellm_proxy_total_requests_metric,
            "litellm_proxy_total_requests_metric",
            request_enum_values,
            label_context=PrometheusLabelFactoryContext(request_enum_values),
        )

    def _increment_token_metrics(
        self,
        standard_logging_payload: StandardLoggingPayload,
        end_user_id: str | None,
        user_api_key: str | None,
        user_api_key_alias: str | None,
        model: str | None,
        user_api_team: str | None,
        user_api_team_alias: str | None,
        user_id: str | None,
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext | None = None,
    ):
        verbose_logger.debug("prometheus Logging - Enters token metrics function")
        # token metrics

        if standard_logging_payload is not None and isinstance(standard_logging_payload, dict):
            _tags: Final = standard_logging_payload["request_tags"]

        PrometheusLogger._inc_labeled_counter(
            self,
            self.litellm_tokens_metric,
            "litellm_total_tokens_metric",
            enum_values,
            label_context=label_context,
            amount=float(standard_logging_payload["total_tokens"]),
        )
        PrometheusLogger._inc_labeled_counter(
            self,
            self.litellm_input_tokens_metric,
            "litellm_input_tokens_metric",
            enum_values,
            label_context=label_context,
            amount=float(standard_logging_payload["prompt_tokens"]),
        )
        PrometheusLogger._inc_labeled_counter(
            self,
            self.litellm_output_tokens_metric,
            "litellm_output_tokens_metric",
            enum_values,
            label_context=label_context,
            amount=float(standard_logging_payload["completion_tokens"]),
        )

        # Token-type detail metrics — sparse, only emitted when the provider
        # reports a non-zero value in usage.prompt_tokens_details /
        # usage.completion_tokens_details.
        self._increment_token_detail_metrics(
            standard_logging_payload=standard_logging_payload,
            enum_values=enum_values,
            label_context=label_context,
        )

    def _increment_token_detail_metrics(
        self,
        standard_logging_payload: StandardLoggingPayload,
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext | None = None,
    ) -> None:
        """
        Increment per-token-type counters from the Usage object that providers
        attach to the request. The Usage dict is plumbed onto
        ``standard_logging_payload["metadata"]["usage_object"]`` by
        ``get_standard_logging_object_payload``.

        Each counter is only incremented when the underlying value is > 0, so
        scrape output stays sparse for providers that don't report these
        details (most non-OpenAI/Anthropic models).
        """
        metadata: Final = standard_logging_payload.get("metadata") or {}
        usage_object: Final = metadata.get("usage_object") if isinstance(metadata, dict) else None
        if not isinstance(usage_object, dict):
            return

        prompt_details: Final = usage_object.get("prompt_tokens_details") or {}
        completion_details: Final = usage_object.get("completion_tokens_details") or {}

        is_response_cache_hit: Final = standard_logging_payload.get("cache_hit") is True
        cache_creation_detail_tokens: Final = (
            None if is_response_cache_hit else PrometheusLogger._resolve_cache_write_tokens(prompt_details)
        )

        detail_metrics: Final[list[tuple[_MetricLike[PrometheusCounter], DEFINED_PROMETHEUS_METRICS, object]]] = [
            (
                self.litellm_input_cached_tokens_metric,
                "litellm_input_cached_tokens_metric",
                (
                    prompt_details.get("cached_tokens")
                    if isinstance(prompt_details, dict) and not is_response_cache_hit
                    else None
                ),
            ),
            (
                self.litellm_input_cache_creation_tokens_metric,
                "litellm_input_cache_creation_tokens_metric",
                cache_creation_detail_tokens,
            ),
            (
                self.litellm_input_audio_tokens_metric,
                "litellm_input_audio_tokens_metric",
                (prompt_details.get("audio_tokens") if isinstance(prompt_details, dict) else None),
            ),
            (
                self.litellm_output_reasoning_tokens_metric,
                "litellm_output_reasoning_tokens_metric",
                (completion_details.get("reasoning_tokens") if isinstance(completion_details, dict) else None),
            ),
            (
                self.litellm_output_audio_tokens_metric,
                "litellm_output_audio_tokens_metric",
                (completion_details.get("audio_tokens") if isinstance(completion_details, dict) else None),
            ),
        ]

        PrometheusLogger._inc_sparse_usage_counters(
            self,
            detail_metrics,
            enum_values=enum_values,
            label_context=label_context,
        )

    def _increment_media_generation_metrics(
        self,
        standard_logging_payload: StandardLoggingPayload,
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext | None = None,
    ) -> None:
        """
        Increment video-seconds and images-generated counters from
        ``standard_logging_payload["metadata"]["usage_object"]``. Video
        providers report ``duration_seconds`` there; image generation calls
        report ``output_image_count``. Both are sparse: only emitted when the
        value is present and > 0, so token-only call types are unaffected.
        """
        metadata: Final = standard_logging_payload.get("metadata") or {}
        usage_object: Final = metadata.get("usage_object") if isinstance(metadata, dict) else None
        if not isinstance(usage_object, dict):
            return

        media_metrics: Final[list[tuple[_MetricLike[PrometheusCounter], DEFINED_PROMETHEUS_METRICS, object]]] = [
            (
                self.litellm_video_duration_seconds_metric,
                "litellm_video_duration_seconds_metric",
                usage_object.get("duration_seconds"),
            ),
            (
                self.litellm_images_generated_metric,
                "litellm_images_generated_metric",
                usage_object.get("output_image_count"),
            ),
        ]

        PrometheusLogger._inc_sparse_usage_counters(
            self,
            media_metrics,
            enum_values=enum_values,
            label_context=label_context,
        )

    def _inc_sparse_usage_counters(
        self,
        counters_with_values: Sequence[tuple[_MetricLike[PrometheusCounter], DEFINED_PROMETHEUS_METRICS, object]],
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext | None = None,
    ) -> None:
        """
        Increment each ``(counter, metric_name, value)`` entry whose value is
        a positive number. Non-numeric values (including booleans from
        malformed provider usage dicts) and values <= 0 are skipped, keeping
        scrape output sparse.
        """
        for counter, metric_name, value in counters_with_values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                continue
            PrometheusLogger._inc_labeled_counter(
                self,
                counter,
                metric_name,
                enum_values,
                label_context=label_context,
                amount=float(value),
            )

    def _increment_cache_metrics(
        self,
        standard_logging_payload: StandardLoggingPayload,
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext | None = None,
    ):
        """
        Increment cache-related Prometheus metrics based on cache hit/miss status.

        Args:
            standard_logging_payload: Contains cache_hit field (True/False/None)
            enum_values: Label values for Prometheus metrics
        """
        cache_hit: Final = standard_logging_payload.get("cache_hit")

        if cache_hit is None:
            # Historically these metrics only tracked LiteLLM caching.
            # Provider prompt-caching metrics are still emitted below.
            pass
        elif cache_hit is True:
            # Increment cache hits counter
            PrometheusLogger._inc_labeled_counter(
                self,
                self.litellm_cache_hits_metric,
                "litellm_cache_hits_metric",
                enum_values,
                label_context=label_context,
            )

            # Increment cached tokens counter
            total_tokens: Final = standard_logging_payload.get("total_tokens", 0)
            if total_tokens > 0:
                PrometheusLogger._inc_labeled_counter(
                    self,
                    self.litellm_cached_tokens_metric,
                    "litellm_cached_tokens_metric",
                    enum_values,
                    label_context=label_context,
                    amount=float(total_tokens),
                )
            return
        else:
            # cache_hit is False - increment cache misses counter
            PrometheusLogger._inc_labeled_counter(
                self,
                self.litellm_cache_misses_metric,
                "litellm_cache_misses_metric",
                enum_values,
                label_context=label_context,
            )

        usage_obj: Final = (standard_logging_payload.get("metadata", {}) or {}).get("usage_object")
        if isinstance(usage_obj, dict):
            (
                provider_cache_read_tokens,
                provider_cache_creation_tokens,
            ) = PrometheusLogger._resolve_provider_cache_tokens(usage_obj)

            if provider_cache_read_tokens > 0:
                PrometheusLogger._inc_labeled_counter(
                    self,
                    self.litellm_provider_cache_read_input_tokens_metric,
                    "litellm_provider_cache_read_input_tokens_metric",
                    enum_values,
                    label_context=label_context,
                    amount=float(provider_cache_read_tokens),
                )

            if provider_cache_creation_tokens > 0:
                PrometheusLogger._inc_labeled_counter(
                    self,
                    self.litellm_provider_cache_creation_input_tokens_metric,
                    "litellm_provider_cache_creation_input_tokens_metric",
                    enum_values,
                    label_context=label_context,
                    amount=float(provider_cache_creation_tokens),
                )

    @staticmethod
    def _resolve_provider_cache_tokens(usage_obj: Mapping[str, object]) -> tuple[int, int]:
        # Prefer explicit provider cache fields when available.
        _read: Final = usage_obj.get("cache_read_input_tokens")
        _write: Final = usage_obj.get("cache_creation_input_tokens")

        provider_cache_read_tokens = _read if isinstance(_read, int) else 0
        provider_cache_creation_tokens = _write if isinstance(_write, int) else 0

        # Fallback to prompt_tokens_details (common normalization point).
        # Only fallback when the explicit field is genuinely absent (None).
        prompt_details: Final = usage_obj.get("prompt_tokens_details")
        if _read is None and isinstance(prompt_details, dict):
            cached_tokens: Final = prompt_details.get("cached_tokens")
            if isinstance(cached_tokens, int):
                provider_cache_read_tokens = cached_tokens

        if _write is None:
            write_tokens: Final = PrometheusLogger._resolve_cache_write_tokens(prompt_details)
            if write_tokens is not None:
                provider_cache_creation_tokens = write_tokens

        return provider_cache_read_tokens, provider_cache_creation_tokens

    @staticmethod
    def _resolve_cache_write_tokens(prompt_details: object) -> int | None:
        if not isinstance(prompt_details, dict):
            return None
        for key in ("cache_write_tokens", "cache_creation_tokens"):
            value = prompt_details.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
        return None

    def _increment_mcp_tool_call_metrics(
        self,
        standard_logging_payload: StandardLoggingPayload,
        enum_values: UserAPIKeyLabelValues,
        response_cost: float,
    ) -> None:
        metadata: Final = standard_logging_payload.get("metadata")
        if not isinstance(metadata, dict):
            return
        mcp_meta: Final = metadata.get("mcp_tool_call_metadata")
        if not isinstance(mcp_meta, dict):
            return

        mcp_enum_values: Final = UserAPIKeyLabelValues(
            mcp_tool_name=mcp_meta.get("name"),
            mcp_server_name=mcp_meta.get("mcp_server_name"),
            hashed_api_key=enum_values.hashed_api_key,
            api_key_alias=enum_values.api_key_alias,
            team=enum_values.team,
            team_alias=enum_values.team_alias,
            user=enum_values.user,
            end_user=enum_values.end_user,
        )
        mcp_label_context: Final = PrometheusLabelFactoryContext(mcp_enum_values)

        PrometheusLogger._inc_labeled_counter(
            self,
            self.litellm_mcp_tool_calls_total,
            "litellm_mcp_tool_calls_total",
            mcp_enum_values,
            label_context=mcp_label_context,
        )

        if response_cost > 0:
            PrometheusLogger._inc_labeled_counter(
                self,
                self.litellm_mcp_tool_call_spend_metric,
                "litellm_mcp_tool_call_spend_metric",
                mcp_enum_values,
                label_context=mcp_label_context,
                amount=response_cost,
            )

    async def _increment_remaining_budget_metrics(
        self,
        user_api_team: str | None,
        user_api_team_alias: str | None,
        user_api_key: str | None,
        user_api_key_alias: str | None,
        litellm_params: dict,
        response_cost: float,
        user_id: str | None = None,
        user_api_key_org_id: str | None = None,
        end_user_id: str | None = None,
    ):
        if (
            isinstance(self.litellm_remaining_team_budget_metric, NoOpMetric)
            and isinstance(self.litellm_remaining_api_key_budget_metric, NoOpMetric)
            and isinstance(self.litellm_remaining_user_budget_metric, NoOpMetric)
            and isinstance(self.litellm_remaining_org_budget_metric, NoOpMetric)
            and self._customer_budget_gauges_are_noop()
        ):
            return

        _metadata: Final = litellm_params.get("metadata") or {}
        _team_spend: Final = _metadata.get("user_api_key_team_spend", None)
        _team_max_budget: Final = _metadata.get("user_api_key_team_max_budget", None)

        _api_key_spend: Final = _metadata.get("user_api_key_spend", None)
        _api_key_max_budget: Final = _metadata.get("user_api_key_max_budget", None)

        _user_spend: Final = _metadata.get("user_api_key_user_spend", None)
        _user_max_budget: Final = _metadata.get("user_api_key_user_max_budget", None)
        _user_email: Final = _metadata.get("user_api_key_user_email", None)
        _org_alias: Final = _metadata.get("user_api_key_org_alias", None)
        _carried_metadata: Final = _REQUEST_METADATA_ADAPTER.validate_python(_metadata)
        _committed_at_auth: Final = committed_budget_spend_of_row(
            _carried_metadata, _REQUEST_METADATA_ADAPTER.validate_python(litellm_params)
        )

        # Bound the per-request budget-metric emission so that slow Redis/DB
        # lookups under load cannot consume the whole LoggingWorker watchdog
        # (LOGGING_WORKER_MAX_TIME_PER_COROUTINE, default 20s) and get the entire
        # success-logging event cancelled. Budget gauges are also refreshed by the
        # periodic cron every PROMETHEUS_BUDGET_METRICS_REFRESH_INTERVAL_MINUTES,
        # so dropping one slow per-request emission only loses sub-cron real-time
        # detail, not correctness.
        budget_metrics_timeout: Final = _get_budget_metrics_per_request_timeout()
        committed_read_timeout: Final = budget_metrics_timeout / 2

        async def emit_budget_metrics() -> tuple[object, ...]:
            committed: Final = await _committed_spend_without_own_charge(
                counter_keys=_committed_at_auth.counter_keys
                if _committed_at_auth is not None
                else EntitySpendCounterKeys.of(
                    token=user_api_key,
                    team_id=user_api_team,
                    user_id=user_id,
                    org_id=user_api_key_org_id,
                    end_user_id=end_user_id,
                ),
                at_auth=_committed_at_auth,
                response_cost=response_cost,
                read_timeout=committed_read_timeout,
            )
            return await asyncio.gather(
                self._set_api_key_budget_metrics_after_api_request(
                    user_api_key=user_api_key,
                    user_api_key_alias=user_api_key_alias,
                    response_cost=response_cost,
                    key_max_budget=_api_key_max_budget,
                    key_spend=_committed_floor(_stored_spend(_api_key_spend), committed.key),
                    carried=KeyBudgetSnapshot.from_metadata(_carried_metadata),
                ),
                self._set_team_budget_metrics_after_api_request(
                    user_api_team=user_api_team,
                    user_api_team_alias=user_api_team_alias,
                    team_spend=_committed_floor(_stored_spend(_team_spend), committed.team),
                    team_max_budget=_team_max_budget,
                    response_cost=response_cost,
                    carried=TeamBudgetSnapshot.from_metadata(_carried_metadata),
                ),
                self._set_user_budget_metrics_after_api_request(
                    user_id=user_id,
                    user_spend=_committed_floor(_stored_spend(_user_spend), committed.user),
                    user_max_budget=_user_max_budget,
                    response_cost=response_cost,
                    carried=UserBudgetSnapshot.from_metadata(_carried_metadata),
                    user_email=_user_email if isinstance(_user_email, str) else None,
                ),
                self._set_org_budget_metrics_after_api_request(
                    org_id=user_api_key_org_id,
                    response_cost=response_cost,
                    carried=OrgBudgetSnapshot.from_metadata(_carried_metadata),
                    org_alias=_org_alias if isinstance(_org_alias, str) else None,
                    committed_spend=committed.org,
                ),
                self._set_customer_budget_metrics_after_api_request(
                    end_user_id=end_user_id,
                    response_cost=response_cost,
                    committed_spend=committed.end_user,
                ),
                return_exceptions=True,
            )

        try:
            results: Final = await asyncio.wait_for(emit_budget_metrics(), timeout=budget_metrics_timeout)
        except asyncio.TimeoutError:
            verbose_logger.debug(
                "[Non-Blocking] Prometheus: per-request budget metric emission "
                "exceeded %ss under load; skipping (values are refreshed by the "
                "periodic budget-metrics cron job).",
                budget_metrics_timeout,
            )
            return
        for i, r in enumerate(results):
            if isinstance(r, Exception):
                verbose_logger.debug(
                    "[Non-Blocking] Prometheus: Budget metric lookup %s failed: %s",
                    ("key", "team", "user", "org", "customer")[i],
                    r,
                )

    def _increment_top_level_request_and_spend_metrics(
        self,
        end_user_id: str | None,
        user_api_key: str | None,
        user_api_key_alias: str | None,
        model: str | None,
        user_api_team: str | None,
        user_api_team_alias: str | None,
        user_id: str | None,
        response_cost: float,
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext | None = None,
    ):
        PrometheusLogger._inc_labeled_counter(
            self,
            self.litellm_requests_metric,
            "litellm_requests_metric",
            enum_values,
            label_context=label_context,
        )
        PrometheusLogger._inc_labeled_counter(
            self,
            self.litellm_spend_metric,
            "litellm_spend_metric",
            enum_values,
            label_context=label_context,
            amount=float(response_cost),
        )

    def _increment_zero_cost_requests_metric(
        self,
        zero_cost_diagnostic: StandardLoggingZeroCostDiagnostic | None,
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext,
    ) -> None:
        if zero_cost_diagnostic is None:
            return
        supported_labels: Final = self.get_labels_for_metric("litellm_zero_cost_requests_total")
        reason_label: Final = (
            MappingProxyType({ZERO_COST_REASON_LABEL: zero_cost_diagnostic["reason"]})
            if ZERO_COST_REASON_LABEL in supported_labels
            else MappingProxyType[str, str]({})
        )
        labels: Final = MappingProxyType(
            {
                **prometheus_label_factory(
                    supported_enum_labels=supported_labels, enum_values=enum_values, label_context=label_context
                ),
                **reason_label,
            }
        )
        self.litellm_zero_cost_requests_total.labels(**labels).inc()

    def _increment_provider_filtered_responses_metric(
        self,
        reason: str | None,
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext,
    ) -> None:
        if reason is None:
            return
        labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric("litellm_provider_filtered_responses_total"),
            enum_values=enum_values,
            label_context=label_context,
        )
        counter: Final = self.litellm_provider_filtered_responses_total
        filled: Final = {
            label: reason if label == PROVIDER_FILTER_REASON_LABEL else value for label, value in labels.items()
        }
        series: Final = counter if not filled and not isinstance(counter, _LabeledMetric) else counter.labels(**filled)
        series.inc()

    def set_spend_capture_rate(self, api_provider: str, capture_rate: float | None) -> None:
        labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric("litellm_spend_capture_rate"),
            enum_values=UserAPIKeyLabelValues(api_provider=api_provider),
        )
        gauge: Final = self.litellm_spend_capture_rate
        series: Final = gauge.labels(**labels) if labels else gauge
        series.set(math.nan if capture_rate is None else capture_rate)

    @staticmethod
    def _get_remaining_from_v3_rate_limit_headers(
        standard_logging_payload: StandardLoggingPayload | None,
        rate_limit_type: Literal["requests", "tokens"],
    ) -> int | None:
        """
        Read the per-(key, model) remaining value emitted by the v3 rate
        limiter (``parallel_request_limiter_v3.py``), which writes
        ``x-ratelimit-model_per_key-remaining-{requests,tokens}`` into
        ``standard_logging_object.hidden_params.additional_headers`` instead
        of the ``litellm-key-remaining-*`` metadata keys the legacy limiter
        sets. The header carries no model group; it always refers to this
        request's model group, which is what the gauges are labeled with.
        Values are written in-process as plain ints (never HTTP-serialized
        strings), so anything else is rejected rather than coerced.
        """
        if standard_logging_payload is None:
            return None
        return PrometheusLogger._get_int_from_v3_rate_limit_headers(
            standard_logging_payload=standard_logging_payload,
            header_name=f"x-ratelimit-model_per_key-remaining-{rate_limit_type}",
        )

    @staticmethod
    def _get_int_from_v3_rate_limit_headers(
        standard_logging_payload: StandardLoggingPayload,
        header_name: str,
    ) -> int | None:
        hidden_params: Final = standard_logging_payload.get("hidden_params")
        if hidden_params is None:
            return None
        additional_headers: Final[Mapping[str, object] | None] = hidden_params.get("additional_headers")
        if additional_headers is None:
            return None
        value: Final = additional_headers.get(header_name)
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    def _set_v3_rate_limit_allowed_and_used_metrics(
        self,
        standard_logging_payload: StandardLoggingPayload,
        enum_values: UserAPIKeyLabelValues,
    ) -> None:
        """Export v3 rate-limit limits and window usage from mirrored logging headers."""
        descriptor_gauges: Final[
            tuple[
                tuple[
                    Literal[
                        "api_key",
                        "team",
                        "model_per_project",
                        "model_per_project_itpm",
                        "model_per_project_otpm",
                    ],
                    Literal["requests", "tokens"],
                    Literal["requests", "tokens", "input_tokens", "output_tokens"],
                    DEFINED_PROMETHEUS_METRICS,
                    Gauge,
                    Gauge,
                ],
                ...,
            ]
        ] = (
            (
                "api_key",
                "requests",
                "requests",
                "litellm_api_key_rate_limit_allowed_metric",
                self.litellm_api_key_rate_limit_allowed_metric,
                self.litellm_api_key_rate_limit_used_metric,
            ),
            (
                "api_key",
                "tokens",
                "tokens",
                "litellm_api_key_rate_limit_allowed_metric",
                self.litellm_api_key_rate_limit_allowed_metric,
                self.litellm_api_key_rate_limit_used_metric,
            ),
            (
                "team",
                "requests",
                "requests",
                "litellm_team_rate_limit_allowed_metric",
                self.litellm_team_rate_limit_allowed_metric,
                self.litellm_team_rate_limit_used_metric,
            ),
            (
                "team",
                "tokens",
                "tokens",
                "litellm_team_rate_limit_allowed_metric",
                self.litellm_team_rate_limit_allowed_metric,
                self.litellm_team_rate_limit_used_metric,
            ),
            (
                "model_per_project",
                "requests",
                "requests",
                "litellm_project_model_rate_limit_allowed_metric",
                self.litellm_project_model_rate_limit_allowed_metric,
                self.litellm_project_model_rate_limit_used_metric,
            ),
            (
                "model_per_project",
                "tokens",
                "tokens",
                "litellm_project_model_rate_limit_allowed_metric",
                self.litellm_project_model_rate_limit_allowed_metric,
                self.litellm_project_model_rate_limit_used_metric,
            ),
            (
                "model_per_project_itpm",
                "tokens",
                "input_tokens",
                "litellm_project_model_rate_limit_allowed_metric",
                self.litellm_project_model_rate_limit_allowed_metric,
                self.litellm_project_model_rate_limit_used_metric,
            ),
            (
                "model_per_project_otpm",
                "tokens",
                "output_tokens",
                "litellm_project_model_rate_limit_allowed_metric",
                self.litellm_project_model_rate_limit_allowed_metric,
                self.litellm_project_model_rate_limit_used_metric,
            ),
        )
        for (
            descriptor_key,
            header_rate_limit_type,
            rate_limit_type,
            metric_name,
            allowed_gauge,
            used_gauge,
        ) in descriptor_gauges:
            self._set_rate_limit_allowed_and_used_gauges(
                standard_logging_payload=standard_logging_payload,
                enum_values=enum_values,
                descriptor_key=descriptor_key,
                header_rate_limit_type=header_rate_limit_type,
                metric_name=metric_name,
                allowed_gauge=allowed_gauge,
                used_gauge=used_gauge,
                rate_limit_type=rate_limit_type,
            )

    def _set_rate_limit_allowed_and_used_gauges(
        self,
        standard_logging_payload: StandardLoggingPayload,
        enum_values: UserAPIKeyLabelValues,
        descriptor_key: Literal[
            "api_key",
            "team",
            "model_per_project",
            "model_per_project_itpm",
            "model_per_project_otpm",
        ],
        header_rate_limit_type: Literal["requests", "tokens"],
        metric_name: DEFINED_PROMETHEUS_METRICS,
        allowed_gauge: Gauge,
        used_gauge: Gauge,
        rate_limit_type: Literal["requests", "tokens", "input_tokens", "output_tokens"],
    ) -> None:
        limit: Final = self._get_int_from_v3_rate_limit_headers(
            standard_logging_payload=standard_logging_payload,
            header_name=f"x-ratelimit-{descriptor_key}-limit-{header_rate_limit_type}",
        )
        remaining: Final = self._get_int_from_v3_rate_limit_headers(
            standard_logging_payload=standard_logging_payload,
            header_name=f"x-ratelimit-{descriptor_key}-remaining-{header_rate_limit_type}",
        )
        labelled_values: Final = replace(enum_values, rate_limit_type=rate_limit_type)
        labelnames: Final = self.get_labels_for_metric(metric_name)
        labels: Final = prometheus_label_factory(
            supported_enum_labels=labelnames,
            enum_values=labelled_values,
            label_context=PrometheusLabelFactoryContext(labelled_values),
        )
        if limit is None or remaining is None:
            label_values: Final = tuple(labels.get(label) for label in labelnames)
            self._bounded_prometheus_series_tracker.remove_series(allowed_gauge, label_values)
            self._bounded_prometheus_series_tracker.remove_series(used_gauge, label_values)
            return
        allowed_gauge.labels(**labels).set(limit)
        used_gauge.labels(**labels).set(limit - remaining)

    def _set_virtual_key_rate_limit_metrics(
        self,
        user_api_key: str | None,
        user_api_key_alias: str | None,
        kwargs: dict[str, object],
        metadata: object,
        model_id: str | None = None,
    ):
        from litellm.proxy.common_utils.callback_utils import (
            get_model_group_from_litellm_kwargs,
        )

        # Set remaining rpm/tpm for API Key + model
        # see parallel_request_limiter.py - variables are set there
        model_group: Final = get_model_group_from_litellm_kwargs(kwargs)
        remaining_requests_variable_name: Final = f"litellm-key-remaining-requests-{model_group}"
        remaining_tokens_variable_name: Final = f"litellm-key-remaining-tokens-{model_group}"
        standard_logging_object: Final = kwargs.get("standard_logging_object")

        remaining_requests = require_get(metadata).get(remaining_requests_variable_name)
        if remaining_requests is None:
            remaining_requests = self._get_remaining_from_v3_rate_limit_headers(
                standard_logging_payload=_logged_payload_or_none(standard_logging_object), rate_limit_type="requests"
            )
        if remaining_requests is None:
            remaining_requests = sys.maxsize
        remaining_tokens = require_get(metadata).get(remaining_tokens_variable_name)
        if remaining_tokens is None:
            remaining_tokens = self._get_remaining_from_v3_rate_limit_headers(
                standard_logging_payload=_logged_payload_or_none(standard_logging_object), rate_limit_type="tokens"
            )
        if remaining_tokens is None:
            remaining_tokens = sys.maxsize

        enum_values: Final = UserAPIKeyLabelValues(
            hashed_api_key=user_api_key,
            api_key_alias=user_api_key_alias,
            model=model_group,
            model_id=model_id,
            custom_metadata_labels=get_custom_labels_from_metadata(
                metadata=_get_combined_custom_metadata_from_standard_logging_payload(
                    standard_logging_payload=kwargs.get("standard_logging_object"), include_router_record=False
                )
            ),
        )
        label_context: Final = PrometheusLabelFactoryContext(enum_values)
        requests_labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric("litellm_remaining_api_key_requests_for_model"),
            enum_values=enum_values,
            label_context=label_context,
        )
        _set_gauge_value(
            self.litellm_remaining_api_key_requests_for_model.labels(**requests_labels), remaining_requests
        )

        tokens_labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric("litellm_remaining_api_key_tokens_for_model"),
            enum_values=enum_values,
            label_context=label_context,
        )
        _set_gauge_value(self.litellm_remaining_api_key_tokens_for_model.labels(**tokens_labels), remaining_tokens)

    @staticmethod
    def _get_input_sequence_length(
        standard_logging_payload: StandardLoggingPayload,
        kwargs: Mapping[str, object],
        response_obj: object,
    ) -> str:
        prompt_tokens: Final = standard_logging_payload.get("prompt_tokens")
        if prompt_tokens:
            return get_input_sequence_length_bucket(prompt_tokens)
        combined_usage: Final = kwargs.get("combined_usage_object")
        if (
            combined_usage is not None
            and getattr(kwargs.get("_litellm_upstream_reported_usage"), "total_tokens", None) is not None
        ):
            return get_input_sequence_length_bucket(None)
        reported_usage: Final = (
            response_obj.get("usage") if isinstance(response_obj, dict) else getattr(response_obj, "usage", None)
        )
        if reported_usage is None and combined_usage is None:
            return get_input_sequence_length_bucket(None)
        usage_metadata: Final = standard_logging_payload["metadata"].get("usage_object")
        if isinstance(usage_metadata, Mapping):
            return get_input_sequence_length_bucket(usage_metadata.get("prompt_tokens"))
        if combined_usage is None and isinstance(response_obj, dict):
            from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

            normalized_usage: Final[Mapping[str, object]] = StandardLoggingPayloadSetup.get_usage_as_dict(response_obj)
            return get_input_sequence_length_bucket(normalized_usage.get("prompt_tokens"))
        return get_input_sequence_length_bucket(prompt_tokens)

    def _set_latency_metrics(
        self,
        kwargs: dict,
        model: str | None,
        user_api_key: str | None,
        user_api_key_alias: str | None,
        user_api_team: str | None,
        user_api_team_alias: str | None,
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext | None = None,
        input_sequence_length: str | None = None,
    ):
        latency_enum_values: Final = (
            replace(enum_values, input_sequence_length=input_sequence_length)
            if input_sequence_length is not None
            else enum_values
        )
        latency_label_context: Final = (
            PrometheusLabelFactoryContext(latency_enum_values) if input_sequence_length is not None else label_context
        )
        # latency metrics
        end_time: Final[datetime] = kwargs.get("end_time") or datetime.now()
        start_time: Final[datetime | None] = kwargs.get("start_time")
        api_call_start_time: Final = kwargs.get("api_call_start_time", None)
        completion_start_time: Final = kwargs.get("completion_start_time", None)
        time_to_first_token_seconds: Final = self._safe_duration_seconds(
            start_time=api_call_start_time,
            end_time=completion_start_time,
        )
        if (
            time_to_first_token_seconds is not None
            and kwargs.get("stream", False) is True  # only emit for streaming requests
        ):
            _ttft_labels: Final = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(
                    metric_name="litellm_llm_api_time_to_first_token_metric"
                ),
                enum_values=latency_enum_values,
                label_context=latency_label_context,
            )
            self.litellm_llm_api_time_to_first_token_metric.labels(**_ttft_labels).observe(time_to_first_token_seconds)
            self._track_end_user_metric_series(
                self.litellm_llm_api_time_to_first_token_metric,
                "litellm_llm_api_time_to_first_token_metric",
                _ttft_labels,
            )
        else:
            verbose_logger.debug(
                "Time to first token metric not emitted, stream option in model_parameters is not True"
            )

        api_call_total_time_seconds: Final = self._safe_duration_seconds(
            start_time=api_call_start_time,
            end_time=end_time,
        )
        if api_call_total_time_seconds is not None:
            _labels = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_llm_api_latency_metric"),
                enum_values=latency_enum_values,
                label_context=latency_label_context,
            )
            self.litellm_llm_api_latency_metric.labels(**_labels).observe(api_call_total_time_seconds)
            self._track_end_user_metric_series(
                self.litellm_llm_api_latency_metric,
                "litellm_llm_api_latency_metric",
                _labels,
            )

        # request queue time (time from arrival to processing start) -- read first so
        # it can be folded into the total-latency metric below. start_time/end_time
        # only span from after auth completes, so without this the "total" latency
        # metric silently excludes auth and pre-call hook time.
        _litellm_params: Final = kwargs.get("litellm_params", {}) or {}
        queue_time_seconds: Final = (_litellm_params.get("metadata") or {}).get("queue_time_seconds")

        # total request latency: true end-to-end, from request arrival (queue_time_seconds,
        # when available) through the end of processing.
        total_time_seconds: Final = self._safe_duration_seconds(
            start_time=start_time,
            end_time=end_time,
        )
        if total_time_seconds is not None:
            _observed_total_time_seconds: Final = (
                total_time_seconds + queue_time_seconds
                if queue_time_seconds is not None and queue_time_seconds >= 0
                else total_time_seconds
            )
            _labels = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_request_total_latency_metric"),
                enum_values=latency_enum_values,
                label_context=latency_label_context,
            )
            self.litellm_request_total_latency_metric.labels(**_labels).observe(_observed_total_time_seconds)
            self._track_end_user_metric_series(
                self.litellm_request_total_latency_metric,
                "litellm_request_total_latency_metric",
                _labels,
            )

        if queue_time_seconds is not None and queue_time_seconds >= 0:
            _labels = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_request_queue_time_seconds"),
                enum_values=enum_values,
                label_context=label_context,
            )
            self.litellm_request_queue_time_metric.labels(**_labels).observe(queue_time_seconds)
            self._track_end_user_metric_series(
                self.litellm_request_queue_time_metric,
                "litellm_request_queue_time_seconds",
                _labels,
            )

    def logs_failed_attempt(self, exception: BaseException) -> bool:
        return is_answer_without_an_image(exception)

    async def async_log_failed_attempt(
        self,
        kwargs: Mapping[str, object],
        start_time: datetime | float | None,
        end_time: datetime | float | None,
    ) -> None:
        self.set_llm_deployment_failure_metrics(dict(kwargs))

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        verbose_logger.debug(
            "prometheus Logging - Enters failure logging function (kwargs keys: %s)",
            list(kwargs.keys()) if _is_dict(kwargs) else type(kwargs).__name__,
        )

        standard_logging_object: Final = kwargs.get("standard_logging_object", {})

        if self._should_skip_metrics_for_invalid_key(kwargs=kwargs, standard_logging_payload=standard_logging_object):
            return

        model: Final = kwargs.get("model", "")

        litellm_params: Final = require_attributes(kwargs.get("litellm_params", {}) or {}, dict[str, object], "get")
        get_end_user_id_for_cost_tracking: Final = get_cached_end_user_id_for_cost_tracking()

        end_user_id: Final = get_end_user_id_for_cost_tracking(litellm_params, service_type="prometheus")
        standard_logging_payload: Final = _subscriptable_payload(standard_logging_object)
        user_id: Final = standard_logging_payload["metadata"]["user_api_key_user_id"]
        user_api_key: Final = standard_logging_payload["metadata"]["user_api_key_hash"]
        user_api_key_alias: Final = standard_logging_payload["metadata"]["user_api_key_alias"]
        user_api_team: Final = standard_logging_payload["metadata"]["user_api_key_team_id"]
        user_api_team_alias: Final = standard_logging_payload["metadata"]["user_api_key_team_alias"]
        user_api_key_org_id: Final = standard_logging_payload["metadata"].get("user_api_key_org_id")

        project_id, project_alias = _failed_request_project(standard_logging_payload["metadata"])
        try:
            enum_values: Final = UserAPIKeyLabelValues(
                end_user=end_user_id,
                hashed_api_key=user_api_key,
                api_key_alias=user_api_key_alias,
                model=model,
                team=user_api_team,
                team_alias=user_api_team_alias,
                project_id=project_id,
                project_alias=project_alias,
                user=user_id,
                model_id=standard_logging_payload.get("model_id", ""),
                requested_model=standard_logging_payload.get("model_group"),
                api_provider=standard_logging_payload.get("custom_llm_provider"),
                custom_metadata_labels=get_custom_labels_from_metadata(
                    metadata=_get_combined_custom_metadata_from_standard_logging_payload(
                        standard_logging_payload=standard_logging_payload
                    )
                ),
            )
            if is_tool_error_answered_to_model(kwargs.get("exception")):
                self._increment_mcp_tool_call_metrics(standard_logging_payload, enum_values, 0)
            PrometheusLogger._inc_labeled_counter(
                self,
                self.litellm_llm_api_failed_requests_metric,
                "litellm_llm_api_failed_requests_metric",
                enum_values,
            )
            self._increment_zero_cost_requests_metric(
                zero_cost_diagnostic=standard_logging_payload.get("zero_cost_diagnostic"),
                enum_values=enum_values,
                label_context=PrometheusLabelFactoryContext(enum_values),
            )
            self.set_llm_deployment_failure_metrics(kwargs)
            failure_metadata: Final = _REQUEST_METADATA_ADAPTER.validate_python(
                get_litellm_metadata_from_kwargs(kwargs)
            )
            failure_org_alias: Final = failure_metadata.get("user_api_key_org_alias")
            failure_org: Final = OrgBudgetSnapshot.from_metadata(failure_metadata)
            failure_cost: Final = _response_cost_of(_LOGGED_FIELDS.validate_python(standard_logging_payload))
            failure_committed: Final = await _committed_spend_without_own_charge(
                counter_keys=_budgeted_org_counter(user_api_key_org_id, failure_org),
                at_auth=committed_budget_spend_of_row(
                    failure_metadata, _REQUEST_METADATA_ADAPTER.validate_python(litellm_params)
                )
                or CommittedBudgetSpend(),
                response_cost=failure_cost,
                read_timeout=_get_budget_metrics_per_request_timeout(),
            )
            await self._set_org_budget_metrics_after_api_request(
                org_id=user_api_key_org_id,
                response_cost=failure_cost,
                carried=failure_org,
                org_alias=failure_org_alias if isinstance(failure_org_alias, str) else None,
                committed_spend=failure_committed.org,
            )
        except Exception as e:
            verbose_logger.exception("prometheus Layer Error(): Exception occured - %s", e)

    def _extract_status_code(
        self,
        kwargs: Mapping[str, object] | None = None,
        enum_values: UserAPIKeyLabelValues | None = None,
        exception: Exception | None = None,
    ) -> int | None:
        """
        Extract HTTP status code from various input formats for validation.

        This is a centralized helper to extract status code from different
        callback function signatures. Handles both ProxyException (uses 'code')
        and standard exceptions (uses 'status_code').

        Args:
            kwargs: Dictionary potentially containing 'exception' key
            enum_values: Object with 'status_code' attribute
            exception: Exception object to extract status code from directly

        Returns:
            Status code as integer if found, None otherwise
        """
        status_code: int | None = None

        # Try from enum_values first (most common in our callbacks)
        if enum_values and hasattr(enum_values, "status_code") and enum_values.status_code:
            try:
                status_code = int(enum_values.status_code)
            except (ValueError, TypeError):
                pass

        if not status_code and exception:
            # ProxyException uses 'code' attribute, other exceptions may use 'status_code'
            status_code = getattr(exception, "status_code", None) or getattr(exception, "code", None)
            if status_code is not None:
                try:
                    status_code = int(status_code)
                except (ValueError, TypeError):
                    status_code = None

        if not status_code and kwargs:
            exception_in_kwargs: Final = kwargs.get("exception")
            if exception_in_kwargs:
                status_code = getattr(exception_in_kwargs, "status_code", None) or getattr(
                    exception_in_kwargs, "code", None
                )
                if status_code is not None:
                    try:
                        status_code = int(status_code)
                    except (ValueError, TypeError):
                        status_code = None

        return status_code

    def _is_invalid_api_key_request(
        self,
        status_code: int | None,
        exception: object = None,
    ) -> bool:
        """
        Determine if a request has an invalid API key based on status code and exception.

        This method prevents invalid authentication attempts from being recorded in
        Prometheus metrics. A 401 status code is the definitive indicator of authentication
        failure. Additionally, we check exception messages for authentication error patterns
        to catch cases where the exception hasn't been converted to a ProxyException yet.

        Args:
            status_code: HTTP status code (401 indicates authentication error)
            exception: Exception object to check for auth-related error messages

        Returns:
            True if the request has an invalid API key and metrics should be skipped,
            False otherwise
        """
        if status_code == 401:
            return True

        # Handle cases where AssertionError is raised before conversion to ProxyException
        if exception is not None:
            exception_str: Final = str(exception).lower()
            auth_error_patterns: Final = [
                "virtual key expected",
                "expected to start with 'sk-'",
                "authentication error",
                "invalid api key",
                "api key not valid",
            ]
            if any(pattern in exception_str for pattern in auth_error_patterns):
                return True

        return False

    def _should_skip_metrics_for_invalid_key(
        self,
        kwargs: Mapping[str, object] | None = None,
        user_api_key_dict: UserAPIKeyAuth | None = None,
        enum_values: UserAPIKeyLabelValues | None = None,
        standard_logging_payload: object = None,
        exception: Exception | None = None,
    ) -> bool:
        """
        Determine if Prometheus metrics should be skipped for invalid API key requests.

        This is a centralized validation method that extracts status code and exception
        information from various callback function signatures and determines if the request
        represents an invalid API key attempt that should be filtered from metrics.

        An error raised while calling the deployment with its own credential is never skipped.

        Args:
            kwargs: Dictionary potentially containing exception and other data
            user_api_key_dict: User API key authentication object (currently unused)
            enum_values: Object with status_code attribute
            standard_logging_payload: Standard logging payload dictionary
            exception: Exception object to check directly

        Returns:
            True if metrics should be skipped (invalid key detected), False otherwise
        """
        status_code: Final = self._extract_status_code(
            kwargs=kwargs,
            enum_values=enum_values,
            exception=exception,
        )

        raised: Final = kwargs.get("exception") if exception is None and kwargs else exception

        if isinstance(raised, openai.APIError) and _is_deployment_failure(
            raised, _LOGGED_FIELDS.validate_python(kwargs or {})
        ):
            return False

        if self._is_invalid_api_key_request(status_code, exception=raised):
            verbose_logger.debug(
                "Skipping Prometheus metrics for invalid API key request: status_code=%s, exception=%s",
                status_code,
                type(raised).__name__ if raised else None,
            )
            return True

        return False

    @staticmethod
    def _google_pass_through_provider(request_data: Mapping[str, object]) -> str | None:
        declared_provider: Final = request_data.get("custom_llm_provider")
        if request_data.get("call_type") != CallTypes.pass_through.value or not isinstance(declared_provider, str):
            return None
        return declared_provider if declared_provider in _GOOGLE_PASS_THROUGH_PROVIDERS else None

    @staticmethod
    def _failed_request_requested_model(request_data: Mapping[str, object]) -> object:
        requested_model: Final = request_data.get("model", "")
        if PrometheusLogger._google_pass_through_provider(request_data) is None:
            return requested_model
        request_metadata: Final = _logged_fields(_logged_fields(request_data.get("litellm_params")).get("metadata"))
        model_group: Final = request_metadata.get("model_group")
        return model_group if isinstance(model_group, str) and model_group else requested_model

    @staticmethod
    def _extract_api_provider_from_request_data(request_data: Mapping[str, object]) -> str | None:
        """
        Best-effort provider for the client-side failure path.

        A request can fail before a deployment is resolved, so the provider is
        not always known. Prefer the resolved ``custom_llm_provider`` on
        ``litellm_params``, then any provider recovered onto a partial
        ``standard_logging_object`` (e.g. a stream that broke mid-flight). On a
        Gemini or Vertex pass-through failure only, next take the provider the
        failure payload names (``gemini`` or ``vertex_ai``), so every other
        pass-through route keeps its earlier label. Finally infer it from the
        requested model name (e.g. ``gpt-4o-mini`` -> ``openai``) since the
        proxy's failure ``request_data`` usually carries only the client-supplied
        model. Return ``None`` when it cannot be determined so the label emits
        empty rather than a guess.
        """
        litellm_params: Final = _logged_fields(request_data.get("litellm_params"))
        resolved_provider: Final = litellm_params.get("custom_llm_provider") or _logged_fields(
            request_data.get("standard_logging_object")
        ).get("custom_llm_provider")
        if isinstance(resolved_provider, str) and resolved_provider:
            return resolved_provider
        google_provider: Final = PrometheusLogger._google_pass_through_provider(request_data)
        if google_provider is not None:
            return google_provider
        model: Final = litellm_params.get("model") or request_data.get("model")
        if not isinstance(model, str) or not model:
            return None
        try:
            return litellm.get_llm_provider(model=model)[1] or None
        except litellm.exceptions.BadRequestError:
            return None
        except Exception as e:  # noqa: BLE001 - metrics labeling must never break request/failure handling
            verbose_logger.debug(
                "prometheus: unexpected error inferring api_provider from model=%s: %s",
                model,
                e,
            )
            return None

    @staticmethod
    def _extract_deployment_api_provider(request_kwargs: Mapping[str, object]) -> str:
        """
        Provider of the deployment a failed call was routed to: the resolved
        ``custom_llm_provider`` on ``litellm_params``, then the one recorded on
        ``standard_logging_object``, then the provider prefix of the deployment
        model the router wrote into the request metadata (``azure/my-gpt`` ->
        ``azure``) when that prefix is an LLM provider the router accepts.
        Returns an empty string otherwise.
        """
        litellm_params: Final = _logged_fields(request_kwargs.get("litellm_params"))
        provider: Final = litellm_params.get("custom_llm_provider") or _logged_fields(
            request_kwargs.get("standard_logging_object")
        ).get("custom_llm_provider")
        if isinstance(provider, str) and provider:
            return provider
        picked_deployment: Final = deployment_metadata(litellm_params)
        return _deployment_model_provider(picked_deployment.get("deployment") if picked_deployment else None)

    @staticmethod
    def _extract_api_provider_from_exception(exception: Exception) -> str | None:
        if not isinstance(exception, litellm.exceptions.RateLimitError):
            return None
        llm_provider: Final = exception.llm_provider
        if not llm_provider or llm_provider == PROXY_LLM_PROVIDER_FALLBACK:
            return None
        return llm_provider

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ):
        """
        Track client side failures

        Proxy level tracking - failed client side requests

        See :attr:`PrometheusMetricLabels.litellm_proxy_failed_requests_metric`
        for the authoritative list of labels emitted on this metric.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            StandardLoggingPayloadSetup,
        )
        from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

        status_code: Final = self._extract_status_code(exception=original_exception)

        try:
            _tags: Final = StandardLoggingPayloadSetup.get_request_tags(
                litellm_params=request_data,
                proxy_server_request=_logged_fields(request_data.get("proxy_server_request")),
            )
            _metadata: Final = _logged_fields(request_data.get("metadata"))
            standard_logging_payload: Final = _logged_fields(request_data.get("standard_logging_object"))
            _request_metadata: Final = _logged_fields(
                request_data.get(get_metadata_variable_name_from_kwargs(request_data))
            )
            model_id: Final = (
                _logged_fields(_metadata.get("model_info")).get("id")
                or _logged_fields(request_data.get("model_info")).get("id")
                or standard_logging_payload.get("model_id")
            )
            rate_limit_category, rate_limit_type = self._extract_rate_limit_labels(original_exception)
            api_provider: Final = self._extract_api_provider_from_request_data(
                request_data
            ) or self._extract_api_provider_from_exception(original_exception)
            _model_parameters: Final = _logged_fields(standard_logging_payload.get("model_parameters"))
            service_tier: Final = normalize_requested_service_tier(
                request_data.get("service_tier")
            ) or normalize_requested_service_tier(_model_parameters.get("service_tier"))
            logged_metadata: Final = (
                {}
                if _opted_out_of_logging(request_data)
                else _get_combined_custom_metadata_from_standard_logging_payload(
                    standard_logging_payload=dict(standard_logging_payload)
                )
            )
            enum_values: Final = UserAPIKeyLabelValues(
                end_user=user_api_key_dict.end_user_id,
                user=user_api_key_dict.user_id,
                user_email=user_api_key_dict.user_email,
                hashed_api_key=None
                if status_code == 401
                else LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict),
                api_key_alias=user_api_key_dict.key_alias,
                team=user_api_key_dict.team_id,
                team_alias=user_api_key_dict.team_alias,
                project_id=user_api_key_dict.project_id,
                project_alias=user_api_key_dict.project_alias,
                org_id=user_api_key_dict.org_id,
                org_alias=user_api_key_dict.organization_alias,
                requested_model=_bounded_requested_model_label(self._failed_request_requested_model(request_data)),
                status_code=str(status_code),
                exception_status=str(status_code),
                exception_class=self._get_exception_class_name(original_exception),
                rate_limit_category=rate_limit_category,
                rate_limit_type=rate_limit_type,
                tags=_tags,
                route=user_api_key_dict.request_route,
                client_ip=_request_metadata.get("requester_ip_address"),
                user_agent=_request_metadata.get("user_agent"),
                model_id=model_id,
                api_provider=api_provider,
                service_tier=service_tier,
                stream=(str(request_data.get("stream")) if litellm.prometheus_emit_stream_label else None),
                custom_metadata_labels=get_custom_labels_from_metadata(
                    metadata=without(logged_metadata, "user_api_key_hash") if status_code == 401 else logged_metadata
                ),
            )
            _label_ctx: Final = PrometheusLabelFactoryContext(enum_values)
            PrometheusLogger._inc_labeled_counter(
                self,
                self.litellm_proxy_failed_requests_metric,
                "litellm_proxy_failed_requests_metric",
                enum_values,
                label_context=_label_ctx,
            )
            PrometheusLogger._inc_labeled_counter(
                self,
                self.litellm_proxy_total_requests_metric,
                "litellm_proxy_total_requests_metric",
                enum_values,
                label_context=_label_ctx,
            )
            self._increment_billed_failure_metrics(request_data, original_exception, user_api_key_dict, enum_values)

        except Exception as e:
            verbose_logger.exception("prometheus Layer Error(): Exception occured - %s", e)

    def _increment_billed_failure_metrics(
        self,
        request_data: Mapping[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        enum_values: UserAPIKeyLabelValues,
    ) -> None:
        from litellm.proxy.hooks.proxy_track_cost_callback import charged_failure_rows

        if _opted_out_of_logging(request_data):
            return
        for row in charged_failure_rows(request_data, original_exception, user_api_key_dict):
            self._increment_billed_row_metrics(row, enum_values)

    def _increment_billed_row_metrics(self, row: ChargedFailureRow, enum_values: UserAPIKeyLabelValues) -> None:
        billed_model: Final = row.logged.get("model")
        provider: Final = row.logged.get("custom_llm_provider")
        billed_group: Final = row.logged.get("model_group")
        billed_values: Final = replace(
            enum_values,
            model=billed_model.removeprefix(f"{provider}/" if isinstance(provider, str) else "")
            if isinstance(billed_model, str)
            else None,
            requested_model=billed_group if isinstance(billed_group, str) else enum_values.requested_model,
            model_id=row.served_model_id or enum_values.model_id,
            api_provider=provider if isinstance(provider, str) and provider else enum_values.api_provider,
            service_tier=row.service_tier or enum_values.service_tier,
        )
        label_context: Final = PrometheusLabelFactoryContext(billed_values)

        def count_billed(
            counter: _MetricLike[PrometheusCounter], metric_name: DEFINED_PROMETHEUS_METRICS, amount: float
        ) -> None:
            PrometheusLogger._inc_labeled_counter(
                self, counter, metric_name, billed_values, label_context=label_context, amount=amount
            )

        count_billed(self.litellm_spend_metric, "litellm_spend_metric", row.cost)
        count_billed(self.litellm_tokens_metric, "litellm_total_tokens_metric", float(row.total_tokens))
        count_billed(self.litellm_input_tokens_metric, "litellm_input_tokens_metric", float(row.prompt_tokens))
        count_billed(self.litellm_output_tokens_metric, "litellm_output_tokens_metric", float(row.completion_tokens))

    async def async_post_call_success_hook(
        self, data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth, response: object
    ):
        """
        Proxy level tracking - triggered when the proxy responds with a success response to the client

        Note: litellm_proxy_total_requests_metric is NOT incremented here to avoid
        double-counting. It is incremented in async_log_success_event which fires
        for all successful requests (both streaming and non-streaming).
        """

    def _safe_get(self, obj: object, key: str, default: object = None) -> object:
        """Get value from dict or Pydantic model."""
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    def _extract_deployment_failure_label_values(self, request_kwargs: dict) -> _DeploymentFailureLabelValues:
        """
        Extract label values for deployment failure metrics from all available
        sources in request_kwargs. Falls back to litellm_params metadata and
        user_api_key_auth when standard_logging_payload has None values.
        """
        standard_logging_payload: Final = request_kwargs.get("standard_logging_object", {}) or {}
        _litellm_params: Final = request_kwargs.get("litellm_params", {}) or {}
        _metadata_raw: Final[object] = self._safe_get(standard_logging_payload, "metadata") or {}
        if isinstance(_metadata_raw, dict):
            _metadata = _metadata_raw
        else:
            _metadata = {
                "user_api_key_alias": getattr(_metadata_raw, "user_api_key_alias", None),
                "user_api_key_user_email": getattr(_metadata_raw, "user_api_key_user_email", None),
                "user_api_key_team_id": getattr(_metadata_raw, "user_api_key_team_id", None),
                "user_api_key_team_alias": getattr(_metadata_raw, "user_api_key_team_alias", None),
                "user_api_key_hash": getattr(_metadata_raw, "user_api_key_hash", None),
                "requester_ip_address": getattr(_metadata_raw, "requester_ip_address", None),
                "user_agent": getattr(_metadata_raw, "user_agent", None),
            }
        _litellm_params_metadata: Final = _litellm_params.get("metadata", {}) or {}

        # Extract user_api_key_auth if present (proxy injects this, skipped in merge)
        user_api_key_auth: Final = _litellm_params_metadata.get("user_api_key_auth")

        def _get_api_key_alias() -> str | None:
            val = _metadata.get("user_api_key_alias")
            if val is not None:
                return val
            val = _litellm_params_metadata.get("user_api_key_alias")
            if val is not None:
                return val
            if user_api_key_auth is not None:
                return getattr(user_api_key_auth, "key_alias", None)
            return None

        def _get_user_email() -> object:
            from_metadata: Final = _metadata.get("user_api_key_user_email")
            if from_metadata is not None:
                return from_metadata
            from_params: Final = _litellm_params_metadata.get("user_api_key_user_email")
            if from_params is not None:
                return from_params
            if user_api_key_auth is not None:
                return self._safe_get(user_api_key_auth, "user_email")
            return None

        def _get_team_id() -> str | None:
            val = _metadata.get("user_api_key_team_id")
            if val is not None:
                return val
            val = _litellm_params_metadata.get("user_api_key_team_id")
            if val is not None:
                return val
            if user_api_key_auth is not None:
                return getattr(user_api_key_auth, "team_id", None)
            return None

        def _get_team_alias() -> str | None:
            val = _metadata.get("user_api_key_team_alias")
            if val is not None:
                return val
            val = _litellm_params_metadata.get("user_api_key_team_alias")
            if val is not None:
                return val
            if user_api_key_auth is not None:
                return getattr(user_api_key_auth, "team_alias", None)
            return None

        def _get_hashed_api_key() -> str | None:
            val = _metadata.get("user_api_key_hash")
            if val is not None:
                return val
            val = _litellm_params_metadata.get("user_api_key_hash")
            if val is not None:
                return val
            if user_api_key_auth is not None:
                return getattr(user_api_key_auth, "api_key", None) or getattr(user_api_key_auth, "api_key_hash", None)
            return None

        return {
            "api_key_alias": _get_api_key_alias(),
            "user_email": _get_user_email(),
            "team": _get_team_id(),
            "team_alias": _get_team_alias(),
            "hashed_api_key": _get_hashed_api_key(),
            "client_ip": _metadata.get("requester_ip_address") or _litellm_params_metadata.get("requester_ip_address"),
            "user_agent": _metadata.get("user_agent") or _litellm_params_metadata.get("user_agent"),
        }

    def set_llm_deployment_failure_metrics(self, request_kwargs: dict[str, object]):
        """
        Sets Failure metrics when an LLM API call fails

        - mark the deployment as partial outage
        - increment deployment failure responses metric
        - increment deployment total requests metric

        Both counters also carry a model_group label. When a deployment was
        actually selected, model_group is the router-resolved value and is
        trusted as-is. On a pre-routing reject (no deployment selected), it
        is caller-supplied via litellm_params.metadata and is bounded with
        _bounded_requested_model_label the same way requested_model is, so an
        unrecognized value cannot mint unbounded label series.

        Args:
            request_kwargs: dict

        """
        try:
            verbose_logger.debug("setting remaining tokens requests metric")
            standard_logging_payload: Final = require_attributes(
                request_kwargs.get("standard_logging_object", {}), StandardLoggingPayload, "get"
            )
            _litellm_params: Final = require_get(request_kwargs.get("litellm_params", {}) or {})
            litellm_model_name: Final = request_kwargs.get("model", None)
            model_group = standard_logging_payload.get("model_group", None)
            api_base: Final = standard_logging_payload.get("api_base", None)
            model_id = standard_logging_payload.get("model_id", None)
            exception: Final = request_kwargs.get("exception", None)

            # Fallback: model_id from litellm_metadata.model_info
            if model_id is None:
                _model_info: Final = require_get(
                    require_get(_litellm_params.get("litellm_metadata") or {}).get("model_info")
                    or require_get(_litellm_params.get("metadata") or {}).get("model_info")
                    or {}
                )
                model_id = _model_info.get("id")

            # Fallback: model_group from litellm_metadata
            if model_group is None:
                model_group = require_get(_litellm_params.get("litellm_metadata") or {}).get(
                    "model_group"
                ) or require_get(_litellm_params.get("metadata") or {}).get("model_group")

            llm_provider: Final = _litellm_params.get("custom_llm_provider", None)

            if self._should_skip_metrics_for_invalid_key(
                kwargs=request_kwargs,
                standard_logging_payload=standard_logging_payload,
            ):
                return

            # Extract context labels from all available sources (fix for None labels)
            fallback_values: Final = self._extract_deployment_failure_label_values(request_kwargs)
            _metadata: Final = standard_logging_payload.get("metadata", {}) or {}
            hashed_api_key: Final = fallback_values.get("hashed_api_key") or _metadata.get("user_api_key_hash")
            api_key_alias: Final = fallback_values.get("api_key_alias") or _metadata.get("user_api_key_alias")
            user_email: Final = fallback_values.get("user_email")
            team: Final = fallback_values.get("team") or _metadata.get("user_api_key_team_id")
            team_alias: Final = fallback_values.get("team_alias") or _metadata.get("user_api_key_team_alias")
            client_ip: Final = fallback_values.get("client_ip") or _metadata.get("requester_ip_address")
            user_agent: Final = fallback_values.get("user_agent") or _metadata.get("user_agent")
            project_id, project_alias = _failed_request_project(_metadata)

            # exception_status: prefer status_code, fallback to exception class for known types
            exception_status = None
            if exception is not None:
                exception_status = str(getattr(exception, "status_code", None))
                if exception_status == "None" or not exception_status:
                    code: Final[object] = getattr(exception, "code", None)
                    if code is not None:
                        exception_status = str(code)

            # On LiteLLM-side rejects (no deployment picked), route request_kwargs["model"]
            # into requested_model and leave deployment-scoped labels empty.
            deployment_selected: Final = (
                bool(model_id)
                and not _litellm_params.get(PROXY_REJECTED_BEFORE_ROUTING_KEY)
                and not isinstance(exception, MalformedRequestFieldError)
            )
            if deployment_selected:
                label_litellm_model_name = litellm_model_name
                label_model_id = model_id
                label_api_base = api_base
                label_api_provider = self._extract_deployment_api_provider(
                    _LOGGED_FIELDS.validate_python(request_kwargs)
                )
                label_requested_model = model_group or litellm_model_name
                label_model_group = model_group
            else:
                label_litellm_model_name = ""
                label_model_id = ""
                label_api_base = ""
                label_api_provider = ""
                label_requested_model = (
                    _bounded_requested_model_label(litellm_model_name or model_group, router_originated=True) or ""
                )
                label_model_group = _bounded_requested_model_label(model_group, router_originated=True)

            refused_prompt: Final = isinstance(exception, Exception) and is_answer_without_an_image(exception)
            enum_values: Final = UserAPIKeyLabelValues(
                litellm_model_name=label_litellm_model_name,
                model_id=label_model_id,
                api_base=label_api_base,
                api_provider=label_api_provider,
                exception_status=exception_status,
                exception_class=(self._get_exception_class_name(exception) if exception else None),
                requested_model=label_requested_model,
                model_group=label_model_group,
                hashed_api_key=hashed_api_key,
                api_key_alias=api_key_alias,
                user_email=user_email,
                team=team,
                team_alias=team_alias,
                project_id=project_id,
                project_alias=project_alias,
                tags=standard_logging_payload.get("request_tags", []),
                client_ip=client_ip,
                user_agent=user_agent,
                custom_metadata_labels=get_custom_labels_from_metadata(
                    metadata=_get_combined_custom_metadata_from_standard_logging_payload(
                        standard_logging_payload=dict(standard_logging_payload)
                    )
                ),
            )

            """
            log these labels
            ["litellm_model_name", "model_id", "api_base", "api_provider"]
            """
            # Only mark a deployment outage when one was actually picked.
            if deployment_selected:
                self._set_deployment_state_after_failure(
                    refused_prompt=refused_prompt,
                    litellm_model_name=litellm_model_name or "",
                    model_id=model_id,
                    api_base=api_base,
                    api_provider=llm_provider or "",
                )
            _deployment_label_ctx: Final = PrometheusLabelFactoryContext(enum_values)
            if refused_prompt:
                PrometheusLogger._inc_labeled_counter(
                    self,
                    self.litellm_deployment_success_responses,
                    "litellm_deployment_success_responses",
                    enum_values,
                    label_context=_deployment_label_ctx,
                )
            elif exception is not None:
                PrometheusLogger._inc_labeled_counter(
                    self,
                    self.litellm_deployment_failure_responses,
                    "litellm_deployment_failure_responses",
                    enum_values,
                    label_context=_deployment_label_ctx,
                )

            PrometheusLogger._inc_labeled_counter(
                self,
                self.litellm_deployment_total_requests,
                "litellm_deployment_total_requests",
                enum_values,
                label_context=_deployment_label_ctx,
            )

        except Exception as e:
            verbose_logger.debug("Prometheus Error: set_llm_deployment_failure_metrics. Exception occured - %s", e)

    def _set_deployment_tpm_rpm_limit_metrics(
        self,
        model_info: dict,
        litellm_params: dict,
        litellm_model_name: str | None,
        model_id: str | None,
        api_base: str | None,
        llm_provider: str | None,
        model_group: str | None,
    ):
        """
        Set the deployment TPM and RPM limits metrics

        Args:
            model_info: the deployment's static model_info config (id, tpm, rpm, etc.)
            litellm_params: the deployment's litellm_params, as a tpm/rpm fallback source
            litellm_model_name: the resolved deployment model name
            model_id: the deployment's model_id
            api_base: the deployment's api_base
            llm_provider: the deployment's custom_llm_provider
            model_group: the router-resolved model_group the deployment belongs to,
                from the caller's already-resolved enum_values.model_group (trusted,
                not caller-supplied at this call site)
        """
        tpm: Final = model_info.get("tpm") or litellm_params.get("tpm")
        rpm: Final = model_info.get("rpm") or litellm_params.get("rpm")

        if tpm is not None:
            _labels = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_deployment_tpm_limit"),
                enum_values=UserAPIKeyLabelValues(
                    litellm_model_name=litellm_model_name,
                    model_id=model_id,
                    api_base=api_base,
                    api_provider=llm_provider,
                    model_group=model_group,
                ),
            )
            self.litellm_deployment_tpm_limit.labels(**_labels).set(tpm)

        if rpm is not None:
            _labels = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_deployment_rpm_limit"),
                enum_values=UserAPIKeyLabelValues(
                    litellm_model_name=litellm_model_name,
                    model_id=model_id,
                    api_base=api_base,
                    api_provider=llm_provider,
                    model_group=model_group,
                ),
            )
            self.litellm_deployment_rpm_limit.labels(**_labels).set(rpm)

    async def _async_set_router_remaining_metrics(
        self,
        standard_logging_payload: StandardLoggingPayload,
        enum_values: UserAPIKeyLabelValues,
        label_context: PrometheusLabelFactoryContext | None = None,
    ) -> None:
        """
        Populate ``litellm_remaining_tokens_metric`` /
        ``litellm_remaining_requests_metric`` from the router's internal usage
        counters when the upstream provider did not return
        ``x-ratelimit-remaining-*`` response headers.

        OpenAI / Anthropic / Azure return remaining tokens/requests in response
        headers, but Bedrock and Vertex AI do not. This fallback computes
        ``configured_limit - current_usage`` via
        ``Router.health().usage(model_group, kind="remaining")`` so the same gauges are
        emitted for every provider when tpm/rpm is configured on the
        deployment.
        """
        try:
            additional_headers: Final = (standard_logging_payload.get("hidden_params", {}) or {}).get(
                "additional_headers"
            ) or {}

            already_have_tokens: Final = additional_headers.get("x_ratelimit_remaining_tokens") is not None
            already_have_requests: Final = additional_headers.get("x_ratelimit_remaining_requests") is not None
            if already_have_tokens and already_have_requests:
                return

            model_group: Final = standard_logging_payload.get("model_group")
            if not model_group:
                return

            try:
                from litellm.proxy.proxy_server import llm_router
            except ImportError:
                llm_router = None

            if llm_router is None:
                return

            try:
                remaining_usage: Final = await llm_router.health().usage(model_group, kind="remaining")
            except Exception as e:
                verbose_logger.exception(
                    "Prometheus: get_remaining_model_group_usage failed for model_group=%s: %s",
                    model_group,
                    e,
                )
                return

            if not remaining_usage:
                return

            remaining_tokens: Final = remaining_usage.get("x-ratelimit-remaining-tokens")
            remaining_requests: Final = remaining_usage.get("x-ratelimit-remaining-requests")

            if not already_have_tokens and remaining_tokens is not None:
                _labels = prometheus_label_factory(
                    supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_remaining_tokens_metric"),
                    enum_values=enum_values,
                    label_context=label_context,
                )
                self.litellm_remaining_tokens_metric.labels(**_labels).set(remaining_tokens)

            if not already_have_requests and remaining_requests is not None:
                _labels = prometheus_label_factory(
                    supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_remaining_requests_metric"),
                    enum_values=enum_values,
                    label_context=label_context,
                )
                self.litellm_remaining_requests_metric.labels(**_labels).set(remaining_requests)
        except Exception as e:
            verbose_logger.exception("Prometheus Error: _async_set_router_remaining_metrics. Exception occured - %s", e)

    def set_llm_deployment_success_metrics(
        self,
        request_kwargs: dict,
        start_time: datetime,
        end_time: datetime,
        enum_values: UserAPIKeyLabelValues,
        output_tokens: float = 1.0,
        label_context: PrometheusLabelFactoryContext | None = None,
        gauge_label_context: PrometheusLabelFactoryContext | None = None,
    ):
        try:
            verbose_logger.debug("setting remaining tokens requests metric")
            standard_logging_payload: StandardLoggingPayload | None = request_kwargs.get("standard_logging_object")

            if standard_logging_payload is None:
                return

            # Skip recording metrics for invalid API key requests
            if self._should_skip_metrics_for_invalid_key(
                kwargs=request_kwargs,
                enum_values=enum_values,
                standard_logging_payload=standard_logging_payload,
            ):
                return

            api_base: Final = standard_logging_payload["api_base"]
            _litellm_params: Final = request_kwargs.get("litellm_params", {}) or {}
            _metadata: Final = get_litellm_metadata_from_kwargs(request_kwargs)
            litellm_model_name: Final = request_kwargs.get("model", None)
            llm_provider: Final = _litellm_params.get("custom_llm_provider", None)
            _model_info: Final = _metadata.get("model_info") or {}
            model_id: Final = _model_info.get("id", None)

            if _model_info or _litellm_params:
                self._set_deployment_tpm_rpm_limit_metrics(
                    model_info=_model_info,
                    litellm_params=_litellm_params,
                    litellm_model_name=litellm_model_name,
                    model_id=model_id,
                    api_base=api_base,
                    llm_provider=llm_provider,
                    model_group=enum_values.model_group,
                )

            additional_headers: Final = _ADDITIONAL_HEADERS.validate_python(
                standard_logging_payload["hidden_params"]["additional_headers"] or {}
            )
            remaining_requests: Final = _gauge_reading_or_none(additional_headers.get("x_ratelimit_remaining_requests"))
            remaining_tokens: Final = _gauge_reading_or_none(additional_headers.get("x_ratelimit_remaining_tokens"))

            llm_call_started_at: Final = _REQUEST_METADATA_ADAPTER.validate_python(request_kwargs).get(
                "api_call_start_time"
            )
            llm_call_started_at_seconds: Final = (
                llm_call_started_at.timestamp() if isinstance(llm_call_started_at, datetime) else None
            )
            overhead_starts_at_proxy_receive: Final = isinstance(
                _REQUEST_METADATA_ADAPTER.validate_python(_metadata).get("litellm_received_at"), datetime
            )

            if litellm_overhead_time_ms := standard_logging_payload["hidden_params"].get("litellm_overhead_time_ms"):
                pre_call_guardrail_seconds: Final = (
                    self._get_pre_call_guardrail_seconds(standard_logging_payload, llm_call_started_at_seconds)
                    if overhead_starts_at_proxy_receive
                    else 0.0
                )
                _labels = prometheus_label_factory(
                    supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_overhead_latency_metric"),
                    enum_values=enum_values,
                    label_context=label_context,
                )
                overhead_seconds: Final = float(litellm_overhead_time_ms) / 1000
                self.litellm_overhead_latency_metric.labels(**_labels).observe(
                    overhead_seconds - min(pre_call_guardrail_seconds, max(overhead_seconds, 0.0))
                )

            self._set_overhead_with_guardrails_metric(
                standard_logging_payload=standard_logging_payload,
                enum_values=enum_values,
                label_context=label_context,
                overhead_starts_at_proxy_receive=overhead_starts_at_proxy_receive,
                llm_call_started_at=llm_call_started_at_seconds,
            )

            gauge_context: Final = gauge_label_context if gauge_label_context is not None else label_context
            gauge_enum_values: Final = gauge_context.enum_values if gauge_context is not None else enum_values

            if remaining_requests is not None:
                """
                "model_group",
                "api_provider",
                "api_base",
                "litellm_model_name"
                """
                _labels = prometheus_label_factory(
                    supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_remaining_requests_metric"),
                    enum_values=gauge_enum_values,
                    label_context=gauge_context,
                )
                self.litellm_remaining_requests_metric.labels(**_labels).set(remaining_requests)

            if remaining_tokens is not None:
                _labels = prometheus_label_factory(
                    supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_remaining_tokens_metric"),
                    enum_values=gauge_enum_values,
                    label_context=gauge_context,
                )
                self.litellm_remaining_tokens_metric.labels(**_labels).set(remaining_tokens)

            """
            log these labels
            ["litellm_model_name", "requested_model", model_id", "api_base", "api_provider"]
            """
            self.set_deployment_healthy(
                litellm_model_name=litellm_model_name or "",
                model_id=model_id or "",
                api_base=api_base or "",
                api_provider=llm_provider or "",
            )

            PrometheusLogger._inc_labeled_counter(
                self,
                self.litellm_deployment_success_responses,
                "litellm_deployment_success_responses",
                enum_values,
                label_context=label_context,
            )
            PrometheusLogger._inc_labeled_counter(
                self,
                self.litellm_deployment_total_requests,
                "litellm_deployment_total_requests",
                enum_values,
                label_context=label_context,
            )

            latency_per_token: Final = _latency_per_output_token(
                is_stream=request_kwargs.get("stream") is True,
                start_time=start_time,
                end_time=end_time,
                completion_start_time=request_kwargs.get("completion_start_time"),
                output_tokens=output_tokens,
            )
            if latency_per_token is not None:
                _labels = prometheus_label_factory(
                    supported_enum_labels=self.get_labels_for_metric(
                        metric_name="litellm_deployment_latency_per_output_token"
                    ),
                    enum_values=enum_values,
                    label_context=label_context,
                )
                self.litellm_deployment_latency_per_output_token.labels(**_labels).observe(latency_per_token)

        except Exception as e:
            verbose_logger.exception("Prometheus Error: set_llm_deployment_success_metrics. Exception occured - %s", e)
            return

    def _record_guardrail_metrics(
        self,
        guardrail_name: str,
        latency_seconds: float,
        status: str,
        error_type: str | None,
        hook_type: str,
    ):
        """
        Record guardrail metrics for prometheus.

        Args:
            guardrail_name: Name of the guardrail
            latency_seconds: Execution latency in seconds
            status: "success", "error", or "intervened"
            error_type: Type of error if any, None otherwise
            hook_type: "pre_call", "during_call", or "post_call"
        """
        try:
            # Record latency
            self.litellm_guardrail_latency_metric.labels(
                guardrail_name=guardrail_name,
                status=status,
                error_type=error_type or "none",
                hook_type=hook_type,
            ).observe(latency_seconds)

            # Record request count
            self.litellm_guardrail_requests_total.labels(
                guardrail_name=guardrail_name,
                status=status,
                hook_type=hook_type,
            ).inc()

            # Record error count if there was an error
            if status == "error" and error_type:
                self.litellm_guardrail_errors_total.labels(
                    guardrail_name=guardrail_name,
                    error_type=error_type,
                    hook_type=hook_type,
                ).inc()
        except Exception as e:
            verbose_logger.debug("Error recording guardrail metrics: %s", e)

    @classmethod
    def _resolve_guardrail_action_labels(cls) -> tuple[str, ...]:
        import litellm

        raw: Final = litellm.prometheus_guardrail_action_include_labels
        items: Final = (raw,) if isinstance(raw, str) else raw
        requested: Final = frozenset(items) if items else frozenset[str]()
        invalid: Final = sorted(requested - cls._GUARDRAIL_ACTION_OPT_IN_LABELS)
        if invalid:
            allowed: Final = sorted(cls._GUARDRAIL_ACTION_OPT_IN_LABELS)
            verbose_logger.warning(
                "Ignoring invalid prometheus_guardrail_action_include_labels: %s. Allowed opt-in labels: %s",
                invalid,
                allowed,
            )
        opt_in: Final = requested & cls._GUARDRAIL_ACTION_OPT_IN_LABELS
        return tuple(
            label
            for label in (
                "guardrail_name",
                "action",
                "pattern_name" if "pattern_name" in opt_in else None,
                "team_alias",
                "api_key_alias" if "api_key_alias" in opt_in else None,
                "hook_type",
            )
            if label is not None
        )

    @property
    def guardrail_action_metrics_enabled(self) -> bool:
        return not isinstance(self.litellm_guardrail_actions_total, NoOpMetric)

    @property
    def guardrail_action_pattern_enabled(self) -> bool:
        return "pattern_name" in self._guardrail_action_labelnames and "pattern_name" not in self.exclude_labels

    def record_guardrail_action_metrics(
        self,
        guardrail_name: str,
        action: str,
        patterns: Sequence[str] = (),
        team_alias: str = "",
        api_key_alias: str = "",
        hook_type: str = "",
    ) -> None:
        include_api_key: Final = "api_key_alias" in self._guardrail_action_labelnames
        pattern_label: Final = (
            ",".join(sorted({p for p in patterns if p})) if self.guardrail_action_pattern_enabled else ""
        )
        try:
            candidate_labels: Final[Mapping[str, str]] = {
                "guardrail_name": guardrail_name,
                "action": action,
                "team_alias": team_alias,
                "hook_type": hook_type,
                **({"pattern_name": pattern_label} if "pattern_name" in self._guardrail_action_labelnames else {}),
                **({"api_key_alias": api_key_alias} if include_api_key else {}),
            }
            self.litellm_guardrail_actions_total.labels(**candidate_labels).inc()
        except (ValueError, TypeError) as e:
            verbose_logger.debug("Error recording guardrail action metrics: %s", e)

    ########################################
    # Managed Batch Metric Recording Methods
    ########################################

    def record_managed_batch_created(
        self,
        model: str | None,
        api_provider: str | None,
        user: str | None,
        user_email: str | None,
        api_key_alias: str | None,
    ):
        try:
            self.litellm_managed_batch_created_total.labels(
                model=model,
                api_provider=api_provider,
                user=user,
                user_email=user_email,
                api_key_alias=api_key_alias,
            ).inc()
        except Exception as e:
            verbose_logger.warning("Error recording batch created metric: %s", e)

    def record_managed_file_size(
        self,
        size_bytes: int,
        purpose: str,
        file_type: str,
        model: str | None = None,
        api_provider: str | None = None,
        user: str | None = None,
    ):
        """Record the size of a managed file. Uses a gauge (last-seen value per label combination)."""
        try:
            self.litellm_managed_file_size_bytes.labels(
                purpose=purpose,
                file_type=file_type,
                model=model or "",
                api_provider=api_provider or "",
                user=user or "",
            ).set(size_bytes)
        except Exception as e:
            verbose_logger.warning("Error recording file size metric: %s", e)

    def record_managed_batch_duration(
        self,
        duration_seconds: float,
        model: str | None = None,
        api_provider: str | None = None,
    ):
        try:
            self.litellm_managed_batch_duration_seconds.labels(
                model=model or "",
                api_provider=api_provider or "",
            ).observe(duration_seconds)
        except Exception as e:
            verbose_logger.warning("Error recording batch duration metric: %s", e)

    def record_managed_file_created(
        self,
        model: str | None,
        api_provider: str | None,
        user: str | None,
        user_email: str | None,
        api_key_alias: str | None,
    ):
        try:
            self.litellm_managed_file_created_total.labels(
                model=model,
                api_provider=api_provider,
                user=user,
                user_email=user_email,
                api_key_alias=api_key_alias,
            ).inc()
        except Exception as e:
            verbose_logger.warning("Error recording file created metric: %s", e)

    def record_managed_file_deleted(self, result: str):
        """Record a managed file deletion attempt. result is 'success' or 'blocked'."""
        try:
            self.litellm_managed_file_deleted_total.labels(result=result).inc()
        except Exception as e:
            verbose_logger.warning("Error recording file deleted metric: %s", e)

    def record_check_batch_cost_run(
        self,
        jobs_polled: int,
        processed_models: list[tuple[str | None, str | None]] | None = None,
    ):
        """
        Record CheckBatchCost polling metrics.

        Args:
            jobs_polled: Number of unprocessed batches found
            processed_models: List of (model, api_provider) tuples for processed jobs
        """
        import time

        try:
            self.litellm_check_batch_cost_last_run_timestamp.set(time.time())
            self.litellm_check_batch_cost_jobs_polled.set(jobs_polled)

            if processed_models:
                for model, api_provider in processed_models:
                    self.litellm_check_batch_cost_jobs_processed_total.labels(
                        model=model or "",
                        api_provider=api_provider or "",
                    ).inc()
        except Exception as e:
            verbose_logger.warning("Error recording check batch cost metrics: %s", e)

    def record_check_batch_cost_error(self, error_type: str):
        try:
            self.litellm_check_batch_cost_errors_total.labels(
                error_type=error_type,
            ).inc()
        except Exception as e:
            verbose_logger.warning("Error recording check batch cost error metric: %s", e)

    @staticmethod
    def _get_exception_class_name(exception: object) -> str:
        # Some exception types pin the ``exception_class`` label to a legacy
        # value for back-compat with existing dashboards (e.g. proxy-side 429s
        # keep reporting as "HTTPException"). Honor that opt-in marker before
        # deriving the label from the runtime class name. Reading it via
        # ``getattr`` keeps this core integrations module free of a transitive
        # ``fastapi`` dependency.
        legacy_class_name: Final = getattr(exception, "prometheus_exception_class_name", None)
        if isinstance(legacy_class_name, str) and legacy_class_name:
            return legacy_class_name

        # Same back-compat reasoning for ``BudgetExceededError``: the unified
        # rate-limit error work attached ``.llm_provider`` to budget errors
        # too (so callbacks reading ``StandardLoggingPayload`` get provider
        # attribution). Without this short-circuit, the provider prefix below
        # would silently flip the label from "BudgetExceededError" to e.g.
        # "Openai.BudgetExceededError" and break dashboards keyed on the
        # original value.
        try:
            from litellm.exceptions import BudgetExceededError
        except ImportError:
            BudgetExceededError = None

        if BudgetExceededError is not None and isinstance(exception, BudgetExceededError):
            return "BudgetExceededError"

        exception_class_name = ""
        if hasattr(exception, "llm_provider"):
            exception_class_name = getattr(exception, "llm_provider") or ""

        # pretty print the provider name on prometheus
        # eg. `openai` -> `Openai.`
        if len(exception_class_name) >= 1:
            exception_class_name = exception_class_name[0].upper() + exception_class_name[1:] + "."

        exception_class_name += exception.__class__.__name__
        return exception_class_name

    @staticmethod
    def _extract_rate_limit_labels(
        exception: Exception | None,
    ) -> tuple[str | None, str | None]:
        """
        Pull the unified ``category`` / ``rate_limit_type`` fields off any
        exception that declares them (``litellm.RateLimitError`` and bare-
        Exception subclasses like ``BudgetExceededError``).

        Values are validated against the :class:`RateLimitErrorCategory` /
        :class:`RateLimitType` enums so unrelated third-party exceptions that
        happen to declare ``.category`` / ``.rate_limit_type`` string attributes
        can't leak garbage into Prometheus label cardinality.
        """
        if exception is None:
            return None, None
        return (
            validate_rate_limit_category(getattr(exception, "category", None)),
            validate_rate_limit_type(getattr(exception, "rate_limit_type", None)),
        )

    async def log_success_fallback_event(self, original_model_group: str, kwargs: dict, original_exception: Exception):
        """

        Logs a successful LLM fallback event on prometheus

        """
        from litellm.litellm_core_utils.litellm_logging import (
            StandardLoggingMetadata,
            StandardLoggingPayloadSetup,
        )

        verbose_logger.debug(
            "Prometheus: log_success_fallback_event, original_model_group: %s, kwargs: %s",
            original_model_group,
            kwargs,
        )
        _metadata_key: Final = get_metadata_variable_name_from_kwargs(kwargs)
        _metadata: Final = kwargs.get(_metadata_key) or {}
        standard_metadata: Final[StandardLoggingMetadata] = StandardLoggingPayloadSetup.get_standard_logging_metadata(
            metadata=_metadata
        )
        _new_model: Final = _KWARG_VALUE.validate_python(kwargs.get("model"))
        _tags: Final = cast(list[str], kwargs.get("tags") or [])
        request_auth: Final = REQUEST_AUTH.get()

        enum_values: Final = UserAPIKeyLabelValues(
            requested_model=_bounded_requested_model_label(original_model_group, router_originated=True),
            fallback_model=_new_model,
            hashed_api_key=standard_metadata["user_api_key_hash"],
            api_key_alias=standard_metadata["user_api_key_alias"],
            team=standard_metadata["user_api_key_team_id"],
            team_alias=standard_metadata["user_api_key_team_alias"],
            project_id=request_auth.project_id if request_auth is not None else None,
            project_alias=request_auth.project_alias if request_auth is not None else None,
            exception_status=str(getattr(original_exception, "status_code", None)),
            exception_class=self._get_exception_class_name(original_exception),
            tags=_tags,
            custom_metadata_labels=get_custom_labels_from_metadata(
                metadata=_get_combined_custom_metadata_from_standard_logging_payload({"metadata": standard_metadata})
            ),
        )
        PrometheusLogger._inc_labeled_counter(
            self,
            self.litellm_deployment_successful_fallbacks,
            "litellm_deployment_successful_fallbacks",
            enum_values,
            label_context=PrometheusLabelFactoryContext(enum_values),
        )

    async def log_failure_fallback_event(self, original_model_group: str, kwargs: dict, original_exception: Exception):
        """
        Logs a failed LLM fallback event on prometheus
        """
        from litellm.litellm_core_utils.litellm_logging import (
            StandardLoggingMetadata,
            StandardLoggingPayloadSetup,
        )

        verbose_logger.debug(
            "Prometheus: log_failure_fallback_event, original_model_group: %s, kwargs: %s",
            original_model_group,
            kwargs,
        )
        _new_model: Final = _KWARG_VALUE.validate_python(kwargs.get("model"))
        _metadata_key: Final = get_metadata_variable_name_from_kwargs(kwargs)
        _metadata: Final = kwargs.get(_metadata_key) or {}
        _tags: Final = cast(list[str], kwargs.get("tags") or [])
        standard_metadata: Final[StandardLoggingMetadata] = StandardLoggingPayloadSetup.get_standard_logging_metadata(
            metadata=_metadata
        )
        request_auth: Final = REQUEST_AUTH.get()

        enum_values: Final = UserAPIKeyLabelValues(
            requested_model=_bounded_requested_model_label(original_model_group, router_originated=True),
            fallback_model=_new_model,
            hashed_api_key=standard_metadata["user_api_key_hash"],
            api_key_alias=standard_metadata["user_api_key_alias"],
            team=standard_metadata["user_api_key_team_id"],
            team_alias=standard_metadata["user_api_key_team_alias"],
            project_id=request_auth.project_id if request_auth is not None else None,
            project_alias=request_auth.project_alias if request_auth is not None else None,
            exception_status=str(getattr(original_exception, "status_code", None)),
            exception_class=self._get_exception_class_name(original_exception),
            tags=_tags,
            custom_metadata_labels=get_custom_labels_from_metadata(
                metadata=_get_combined_custom_metadata_from_standard_logging_payload({"metadata": standard_metadata})
            ),
        )

        PrometheusLogger._inc_labeled_counter(
            self,
            self.litellm_deployment_failed_fallbacks,
            "litellm_deployment_failed_fallbacks",
            enum_values,
            label_context=PrometheusLabelFactoryContext(enum_values),
        )

    def set_litellm_deployment_state(
        self,
        state: int,
        litellm_model_name: object,
        model_id: object,
        api_base: object,
        api_provider: object,
    ):
        """
        Set the deployment state.
        """
        ### get labels
        _labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_deployment_state"),
            enum_values=UserAPIKeyLabelValues(
                litellm_model_name=litellm_model_name,
                model_id=model_id,
                api_base=api_base,
                api_provider=api_provider,
            ),
        )
        self.litellm_deployment_state.labels(**_labels).set(state)

    def set_deployment_healthy(
        self,
        litellm_model_name: object,
        model_id: object,
        api_base: object,
        api_provider: object,
    ):
        self.set_litellm_deployment_state(0, litellm_model_name, model_id, api_base, api_provider)

    def _set_deployment_state_after_failure(
        self,
        *,
        refused_prompt: bool,
        litellm_model_name: object,
        model_id: object,
        api_base: object,
        api_provider: object,
    ) -> None:
        set_state: Final = self.set_deployment_healthy if refused_prompt else self.set_deployment_partial_outage
        set_state(
            litellm_model_name=litellm_model_name, model_id=model_id, api_base=api_base, api_provider=api_provider
        )

    def set_deployment_partial_outage(
        self,
        litellm_model_name: object,
        model_id: object,
        api_base: object,
        api_provider: object,
    ):
        self.set_litellm_deployment_state(1, litellm_model_name, model_id, api_base, api_provider)

    def set_deployment_complete_outage(
        self,
        litellm_model_name: object,
        model_id: object,
        api_base: object,
        api_provider: object,
    ):
        self.set_litellm_deployment_state(2, litellm_model_name, model_id, api_base, api_provider)

    def increment_deployment_cooled_down(
        self,
        litellm_model_name: str,
        model_id: str,
        api_base: str,
        api_provider: str,
        exception_status: str,
    ):
        """
        increment metric when litellm.Router / load balancing logic places a deployment in cool down
        """
        _labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_deployment_cooled_down"),
            enum_values=UserAPIKeyLabelValues(
                litellm_model_name=litellm_model_name,
                model_id=model_id,
                api_base=api_base,
                api_provider=api_provider,
                exception_status=exception_status,
            ),
        )
        self.litellm_deployment_cooled_down.labels(**_labels).inc()

    def increment_deployment_pod_cooled_down(
        self,
        litellm_model_name: str,
        model_id: str,
        api_base: str,
        api_provider: str,
        exception_status: str,
    ) -> None:
        labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_deployment_pod_cooled_down"),
            enum_values=UserAPIKeyLabelValues(
                litellm_model_name=litellm_model_name,
                model_id=model_id,
                api_base=api_base,
                api_provider=api_provider,
                exception_status=exception_status,
            ),
        )
        self.litellm_deployment_pod_cooled_down.labels(**labels).inc()

    def set_dynamic_limiter_share(
        self,
        model_group: str,
        holder_kind: Literal["team", "key", "customer_org"],
        holder_id: str,
        holder_alias: str | None,
        priority: str,
        share_tokens: int,
        borrowed_tokens: int,
    ) -> None:
        enum_values: Final = UserAPIKeyLabelValues(
            model_group=model_group,
            priority=priority,
            **_dynamic_limiter_holder_labels(holder_kind, holder_id, holder_alias),
        )
        self._set_labeled_gauge(
            self.litellm_dynamic_limiter_share_tokens, "litellm_dynamic_limiter_share_tokens", enum_values, share_tokens
        )
        self._set_labeled_gauge(
            self.litellm_dynamic_limiter_borrowed_tokens,
            "litellm_dynamic_limiter_borrowed_tokens",
            enum_values,
            borrowed_tokens,
        )

    def _set_labeled_gauge(
        self,
        gauge: _MetricLike[Gauge],
        metric_name: DEFINED_PROMETHEUS_METRICS,
        enum_values: UserAPIKeyLabelValues,
        value: float,
    ) -> None:
        from prometheus_client import Gauge

        labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(metric_name=metric_name), enum_values=enum_values
        )
        series: Final = gauge.labels(**labels)
        if isinstance(series, Gauge):
            series.set(value)

    def increment_dynamic_limiter_throttled(
        self,
        model_group: str,
        holder_kind: Literal["team", "key", "customer_org"],
        holder_id: str,
        holder_alias: str | None,
        priority: str,
        rate_limit_type: str,
        reason: str,
    ) -> None:
        self._inc_labeled_counter(
            self.litellm_dynamic_limiter_throttled_total,
            "litellm_dynamic_limiter_throttled_total",
            UserAPIKeyLabelValues(
                model_group=model_group,
                priority=priority,
                rate_limit_type=rate_limit_type,
                reason=reason,
                **_dynamic_limiter_holder_labels(holder_kind, holder_id, holder_alias),
            ),
        )

    def increment_callback_logging_failure(
        self,
        callback_name: str,
    ):
        """
        Increment metric when logging to a callback fails (e.g., s3_v2, langfuse, etc.)
        """
        self.litellm_callback_logging_failures_metric.labels(callback_name=callback_name).inc()

    def track_provider_remaining_budget(self, provider: str, spend: float, budget_limit: float):
        """
        Track provider remaining budget in Prometheus
        """
        self.litellm_provider_remaining_budget_metric.labels(provider).set(
            self._safe_get_remaining_budget(
                max_budget=budget_limit,
                spend=spend,
            )
        )

    def _safe_get_remaining_budget(self, max_budget: float | None, spend: float | None) -> float:
        if max_budget is None:
            return float("inf")

        if spend is None:
            return max_budget

        return max_budget - spend

    async def _initialize_budget_metrics(
        self,
        data_fetch_function: Callable[..., Awaitable[tuple[Sequence[_BudgetRowT], int | None]]],
        set_metrics_function: Callable[[Sequence[_BudgetRowT]], Awaitable[None]],
        data_type: Literal["teams", "keys", "users", "orgs", "customers"],
    ) -> bool:
        """
        Generic method to initialize budget metrics for teams or API keys.

        Args:
            data_fetch_function: Function to fetch data with pagination.
            set_metrics_function: Function to set metrics for the fetched data.
            data_type: String representing the type of data ("teams" or "keys") for logging purposes.
        """
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            return False

        try:
            page = 1
            page_size: Final = 50
            data, total_count = await data_fetch_function(page_size=page_size, page=page)

            if total_count is None:
                total_count = len(data)

            # Calculate total pages needed
            total_pages: Final = (total_count + page_size - 1) // page_size

            # Set metrics for first page of data
            await set_metrics_function(data)

            # Get and set metrics for remaining pages
            for page in range(2, total_pages + 1):
                data, _ = await data_fetch_function(page_size=page_size, page=page)
                await set_metrics_function(data)

        except Exception as e:
            verbose_logger.exception("Error initializing %s budget metrics: %s", data_type, e)
            return False
        else:
            return True

    async def _initialize_team_budget_metrics(self):
        """
        Initialize team budget metrics by reusing the generic pagination logic.
        """
        from litellm.proxy.management_endpoints.team_endpoints import (
            get_paginated_teams,
        )
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            verbose_logger.debug("Prometheus: skipping team metrics initialization, DB not initialized")
            return

        async def fetch_teams(page_size: int, page: int) -> tuple[list[LiteLLM_TeamTable], int | None]:
            teams, total_count = await get_paginated_teams(prisma_client=prisma_client, page_size=page_size, page=page)
            if total_count is None:
                total_count = len(teams)
            return teams, total_count

        await self._initialize_budget_metrics(
            data_fetch_function=fetch_teams,
            set_metrics_function=self._set_team_list_budget_metrics,
            data_type="teams",
        )

    async def _initialize_api_key_budget_metrics(self):
        """
        Initialize API key budget metrics by reusing the generic pagination logic.
        """
        from litellm.proxy.management_endpoints.key_management_endpoints import (
            list_key_helper,
        )
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            verbose_logger.debug("Prometheus: skipping key metrics initialization, DB not initialized")
            return

        async def fetch_keys(
            page_size: int, page: int
        ) -> tuple[
            list[str | UserAPIKeyAuth | LiteLLM_DeletedVerificationToken],
            int | None,
        ]:
            key_list_response: Final = await list_key_helper(
                prisma_client=prisma_client,
                page=page,
                size=page_size,
                user_id=None,
                team_id=None,
                key_alias=None,
                key_hash=None,
                return_full_object=True,
                organization_id=None,
            )
            keys: Final = key_list_response.get("keys", [])
            total_count = key_list_response.get("total_count")
            if total_count is None:
                total_count = len(keys)
            return keys, total_count

        prior_remaining: Final = self._snapshot_gauge_series(
            self.litellm_remaining_api_key_budget_metric, "litellm_remaining_api_key_budget_metric"
        )
        prior_max: Final = self._snapshot_gauge_series(
            self.litellm_api_key_max_budget_metric, "litellm_api_key_max_budget_metric"
        )
        prior_hours: Final = self._snapshot_gauge_series(
            self.litellm_api_key_budget_remaining_hours_metric, "litellm_api_key_budget_remaining_hours_metric"
        )
        observed: Final = _ObservedKeyBudgetSeries()

        async def set_key_metrics_page(
            keys: Sequence[str | UserAPIKeyAuth | LiteLLM_DeletedVerificationToken],
        ) -> None:
            page_series: Final = tuple(
                self._set_key_budget_metrics_with_series(key) for key in keys if isinstance(key, UserAPIKeyAuth)
            )
            observed.remaining = observed.remaining | frozenset(
                series[0] for series in page_series if series[0] is not None
            )
            observed.max_budget = observed.max_budget | frozenset(
                series[1] for series in page_series if series[1] is not None
            )
            observed.remaining_hours = observed.remaining_hours | frozenset(
                series[2] for series in page_series if series[2] is not None
            )

        completed: Final = await self._initialize_budget_metrics(
            data_fetch_function=fetch_keys,
            set_metrics_function=set_key_metrics_page,
            data_type="keys",
        )
        if completed:
            self._retract_stale_gauge_series(
                self.litellm_remaining_api_key_budget_metric, prior_remaining, observed.remaining
            )
            self._retract_stale_gauge_series(self.litellm_api_key_max_budget_metric, prior_max, observed.max_budget)
            self._retract_stale_gauge_series(
                self.litellm_api_key_budget_remaining_hours_metric, prior_hours, observed.remaining_hours
            )

    async def _initialize_user_budget_metrics(self):
        """
        Initialize user budget metrics by reusing the generic pagination logic.
        """
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            verbose_logger.debug("Prometheus: skipping user metrics initialization, DB not initialized")
            return

        async def fetch_users(page_size: int, page: int) -> tuple[list[LiteLLM_UserTable], int | None]:
            skip: Final = (page - 1) * page_size
            users: Final = await _paginated_table(UserRepository(prisma_client)).find_many(
                skip=skip,
                take=page_size,
                order={"created_at": "desc"},
            )
            total_count: Final = await _paginated_table(UserRepository(prisma_client)).count()
            return users, total_count

        await self._initialize_budget_metrics(
            data_fetch_function=fetch_users,
            set_metrics_function=self._set_user_list_budget_metrics,
            data_type="users",
        )

    async def _initialize_org_budget_metrics(self):
        """
        Initialize org budget metrics by reusing the generic pagination logic.
        """
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            verbose_logger.debug("Prometheus: skipping org metrics initialization, DB not initialized")
            return

        async def fetch_orgs(page_size: int, page: int) -> tuple[Sequence[LiteLLM_OrganizationTable], int | None]:
            skip: Final = (page - 1) * page_size
            orgs: Final = await _paginated_table(OrganizationRepository(prisma_client)).find_many(
                skip=skip,
                take=page_size,
                order={"created_at": "desc"},
                include={"litellm_budget_table": True},
            )
            total_count: Final = await _paginated_table(OrganizationRepository(prisma_client)).count()
            return orgs, total_count

        await self._initialize_budget_metrics(
            data_fetch_function=fetch_orgs,
            set_metrics_function=self._set_org_list_budget_metrics,
            data_type="orgs",
        )

    async def _initialize_customer_budget_metrics(self):
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            verbose_logger.debug("Prometheus: skipping customer metrics initialization, DB not initialized")
            return

        if self._customer_budget_gauges_are_noop():
            return

        if not _customer_budget_metrics_enabled():
            verbose_logger.debug("Prometheus: skipping customer metrics initialization, end_user tracking disabled")
            return

        default_budget: Final = await self._get_default_customer_budget(prisma_client)
        customers_table: Final = EndUserRepository(prisma_client).table
        with_persisted_budget: Final[_BudgetedCustomerFilter] = {"budget_id": {"not": None}}
        budgeted_customers: Final = None if default_budget is not None else with_persisted_budget
        by_user_id: Final[LiteLLM_EndUserTableOrderByInput] = {"user_id": "asc"}
        with_budget: Final[LiteLLM_EndUserTableInclude] = {"litellm_budget_table": True}

        async def fetch_customers(page_size: int, page: int) -> tuple[Sequence[_CustomerBudgetRow], int | None]:
            skip: Final = (page - 1) * page_size
            customers: Final = await customers_table.find_many(
                skip=skip,
                take=page_size,
                where=budgeted_customers,
                order=by_user_id,
                include=with_budget,
            )
            total_count: Final = await customers_table.count(where=budgeted_customers) if page == 1 else None
            return customers, total_count

        async def set_customer_metrics(customers: Sequence[_CustomerBudgetRow]) -> None:
            for customer in customers:
                self._set_customer_budget_metrics_from_row(customer, default_budget=default_budget)

        await self._initialize_budget_metrics(
            data_fetch_function=fetch_customers,
            set_metrics_function=set_customer_metrics,
            data_type="customers",
        )

    async def initialize_remaining_budget_metrics(self):
        """
        Handler for initializing remaining budget metrics for all teams to avoid metric discrepancies.

        Runs when prometheus logger starts up.

        - If redis cache is available, we use the pod lock manager to acquire a lock and initialize the metrics.
            - Ensures only one pod emits the metrics at a time.
        - If redis cache is not available, we initialize the metrics directly.
        """
        from litellm.constants import PROMETHEUS_EMIT_BUDGET_METRICS_JOB_NAME
        from litellm.proxy.proxy_server import proxy_logging_obj

        pod_lock_manager: Final = proxy_logging_obj.db_spend_update_writer.pod_lock_manager

        # if using redis, ensure only one pod emits the metrics at a time
        if pod_lock_manager and pod_lock_manager.redis_cache:
            if await pod_lock_manager.acquire_lock(cronjob_id=PROMETHEUS_EMIT_BUDGET_METRICS_JOB_NAME):
                try:
                    await self._initialize_remaining_budget_metrics()
                finally:
                    await pod_lock_manager.release_lock(cronjob_id=PROMETHEUS_EMIT_BUDGET_METRICS_JOB_NAME)
        else:
            # if not using redis, initialize the metrics directly
            await self._initialize_remaining_budget_metrics()

    async def _initialize_remaining_budget_metrics(self):
        """
        Helper to initialize remaining budget metrics for all teams, API keys, and users.
        """
        verbose_logger.debug("Emitting key, team, user, org, customer budget metrics....")
        await self._initialize_team_budget_metrics()
        await self._initialize_api_key_budget_metrics()
        await self._initialize_user_budget_metrics()
        await self._initialize_org_budget_metrics()
        await self._initialize_customer_budget_metrics()
        await self._initialize_user_and_team_count_metrics()

    async def _initialize_user_and_team_count_metrics(self):
        """
        Initialize user and team count metrics by querying the database.

        Updates:
        - litellm_total_users: Total count of users in the database
        - litellm_active_users: Count of billable users (excludes SCIM-deactivated)
        - litellm_teams_count: Total count of teams in the database
        """
        from litellm.proxy.proxy_server import prisma_client

        if prisma_client is None:
            verbose_logger.debug("Prometheus: skipping user/team count metrics initialization, DB not initialized")
            return

        try:
            # Get total user count
            total_users: Final = await _paginated_table(UserRepository(prisma_client)).count()
            self.litellm_total_users_metric.set(total_users)
            verbose_logger.debug("Prometheus: set litellm_total_users to %s", total_users)

            billable_users: Final = await UserRepository(prisma_client).count_billable_users()
            self.litellm_active_users_metric.set(billable_users)
            verbose_logger.debug("Prometheus: set litellm_active_users to %s", billable_users)

            # Get total team count
            total_teams: Final = await _paginated_table(TeamRepository(prisma_client)).count()
            self.litellm_teams_count_metric.set(total_teams)
            verbose_logger.debug("Prometheus: set litellm_teams_count to %s", total_teams)
        except Exception as e:
            verbose_logger.exception("Error initializing user/team count metrics: %s", e)

    async def _set_key_list_budget_metrics(
        self, keys: Sequence[str | UserAPIKeyAuth | LiteLLM_DeletedVerificationToken]
    ) -> None:
        """Helper function to set budget metrics for a list of keys"""
        for key in keys:
            if isinstance(key, UserAPIKeyAuth):
                self._set_key_budget_metrics(key)

    async def _set_team_list_budget_metrics(self, teams: Sequence[LiteLLM_TeamTable]):
        """Helper function to set budget metrics for a list of teams"""
        for team in teams:
            self._set_team_budget_metrics(team)

    async def _set_user_list_budget_metrics(self, users: Sequence[LiteLLM_UserTable]):
        """Helper function to set budget metrics for a list of users"""
        for user in users:
            self._set_user_budget_metrics(user)

    async def _set_org_list_budget_metrics(self, orgs: Sequence[LiteLLM_OrganizationTable]):
        """Helper function to set budget metrics for a list of orgs"""
        for org in orgs:
            budget_table: _JoinedBudgetRow | None = getattr(org, "litellm_budget_table", None)
            self._set_org_budget_metrics(
                org_id=org.organization_id or "",
                org_alias=org.organization_alias or "",
                spend=org.spend or 0.0,
                max_budget=budget_table.max_budget if budget_table else None,
                budget_reset_at=(getattr(budget_table, "budget_reset_at", None) if budget_table else None),
            )

    def _set_customer_budget_metrics_from_row(
        self, customer: _CustomerBudgetRow, default_budget: _JoinedBudgetRow | None
    ):
        budget_table: Final = (
            customer.litellm_budget_table if customer.litellm_budget_table is not None else default_budget
        )
        self._set_customer_budget_metrics(
            end_user_id=customer.user_id,
            spend=customer.spend,
            max_budget=budget_table.max_budget if budget_table is not None else None,
            budget_reset_at=budget_table.budget_reset_at if budget_table is not None else None,
        )

    async def _set_team_budget_metrics_after_api_request(
        self,
        user_api_team: str | None,
        user_api_team_alias: str | None,
        team_spend: float | None,
        team_max_budget: float | None,
        response_cost: float,
        carried: TeamBudgetSnapshot | None = None,
    ):
        """
        Set team budget metrics after an LLM API request

        - Assemble a LiteLLM_TeamTable object
            - looks up team info from db if not available in metadata
        - Set team budget metrics
        """
        if isinstance(self.litellm_remaining_team_budget_metric, NoOpMetric):
            return

        if user_api_team:
            team_object: Final = await self._assemble_team_object(
                team_id=user_api_team,
                team_alias=user_api_team_alias or "",
                spend=team_spend,
                max_budget=team_max_budget,
                response_cost=response_cost,
                carried=carried,
            )

            self._set_team_budget_metrics(team_object)

    async def _assemble_team_object(
        self,
        team_id: str,
        team_alias: str,
        spend: float | None,
        max_budget: float | None,
        response_cost: float,
        carried: TeamBudgetSnapshot | None = None,
    ) -> LiteLLM_TeamTable:
        """
        Assemble a LiteLLM_TeamTable object

        ``budget_reset_at`` comes from the auth-carried snapshot when the request has one,
        otherwise from the team lookup
        """
        from litellm.proxy.auth.auth_checks import get_team_object
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        _total_team_spend: Final = (spend or 0) + response_cost
        if carried is not None:
            return LiteLLM_TeamTable(
                team_id=team_id,
                team_alias=team_alias,
                spend=_total_team_spend,
                max_budget=max_budget if max_budget is not None else carried.max_budget,
                budget_reset_at=carried.budget_reset_at,
            )
        team_object: Final = LiteLLM_TeamTable(
            team_id=team_id,
            team_alias=team_alias,
            spend=_total_team_spend,
            max_budget=max_budget,
        )
        try:
            team_info: Final = await get_team_object(
                team_id=team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
            )
        except Exception as e:
            verbose_logger.debug("[Non-Blocking] Prometheus: Error getting team info: %s", e)
            return team_object

        if team_info:
            team_object.budget_reset_at = team_info.budget_reset_at
            if team_object.max_budget is None and team_info.max_budget is not None:
                team_object.max_budget = team_info.max_budget

        return team_object

    def _set_team_budget_metrics(
        self,
        team: LiteLLM_TeamTable,
    ):
        """
        Set team budget metrics for a single team

        - Remaining Budget
        - Max Budget
        - Budget Reset At
        """
        enum_values: Final = UserAPIKeyLabelValues(
            team=team.team_id,
            team_alias=team.team_alias or "",
        )

        _labels = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_remaining_team_budget_metric"),
            enum_values=enum_values,
        )
        self.litellm_remaining_team_budget_metric.labels(**_labels).set(
            self._safe_get_remaining_budget(
                max_budget=team.max_budget,
                spend=team.spend,
            )
        )

        if team.max_budget is not None:
            _labels = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_team_max_budget_metric"),
                enum_values=enum_values,
            )
            self.litellm_team_max_budget_metric.labels(**_labels).set(team.max_budget)

        if team.budget_reset_at is not None:
            _labels = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(
                    metric_name="litellm_team_budget_remaining_hours_metric"
                ),
                enum_values=enum_values,
            )
            self.litellm_team_budget_remaining_hours_metric.labels(**_labels).set(
                self._get_remaining_hours_for_budget_reset(budget_reset_at=team.budget_reset_at)
            )

    def set_team_members_metric(self, team: LiteLLM_TeamTable) -> None:
        """Set the team members gauge to the team's current member count."""
        enum_values: Final = UserAPIKeyLabelValues(
            team=team.team_id,
            team_alias=team.team_alias or "",
        )
        _labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_team_members_metric"),
            enum_values=enum_values,
        )
        self.litellm_team_members_metric.labels(**_labels).set(len(team.members_with_roles))

    async def _set_org_budget_metrics_after_api_request(
        self,
        org_id: str | None,
        response_cost: float,
        carried: OrgBudgetSnapshot | None = None,
        org_alias: str | None = None,
        committed_spend: float | None = None,
    ):
        """
        Set org budget metrics after an LLM API request

        - Uses the auth-carried org budget when the request has one, else fetches via get_org_object
        - Sets org budget metrics
        """
        if isinstance(self.litellm_remaining_org_budget_metric, NoOpMetric):
            return

        if not org_id:
            return

        if carried is not None:
            self._set_org_budget_metrics(
                org_id=org_id,
                org_alias=org_alias or "",
                spend=_committed_floor(carried.spend, committed_spend) + response_cost,
                max_budget=carried.max_budget,
                budget_reset_at=None,
            )
            return

        from litellm.proxy.auth.auth_checks import get_org_object
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        if prisma_client is None:
            return

        try:
            org_info: Final = await get_org_object(
                org_id=org_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                include_budget_table=True,
            )
        except Exception as e:
            verbose_logger.debug("[Non-Blocking] Prometheus: Error getting org info: %s", e)
            return

        if org_info is None:
            return

        _total_org_spend: Final = _committed_floor(org_info.spend or 0.0, committed_spend) + response_cost
        budget_table: Final = org_info.litellm_budget_table
        max_budget: Final = budget_table.max_budget if budget_table else None
        budget_reset_at: Final = getattr(budget_table, "budget_reset_at", None) if budget_table else None

        self._set_org_budget_metrics(
            org_id=org_id,
            org_alias=org_info.organization_alias or "",
            spend=_total_org_spend,
            max_budget=max_budget,
            budget_reset_at=budget_reset_at,
        )

    def _set_org_budget_metrics(
        self,
        org_id: str,
        org_alias: str,
        spend: float,
        max_budget: float | None,
        budget_reset_at: datetime | None,
    ):
        """
        Set org budget metrics for a single org

        - Remaining Budget
        - Max Budget
        - Budget Reset At
        """
        enum_values: Final = UserAPIKeyLabelValues(
            org_id=org_id,
            org_alias=org_alias,
        )

        _labels = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_remaining_org_budget_metric"),
            enum_values=enum_values,
        )
        self.litellm_remaining_org_budget_metric.labels(**_labels).set(
            self._safe_get_remaining_budget(
                max_budget=max_budget,
                spend=spend,
            )
        )

        if max_budget is not None:
            _labels = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_org_max_budget_metric"),
                enum_values=enum_values,
            )
            self.litellm_org_max_budget_metric.labels(**_labels).set(max_budget)

        if budget_reset_at is not None:
            _labels = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(
                    metric_name="litellm_org_budget_remaining_hours_metric"
                ),
                enum_values=enum_values,
            )
            self.litellm_org_budget_remaining_hours_metric.labels(**_labels).set(
                self._get_remaining_hours_for_budget_reset(budget_reset_at=budget_reset_at)
            )

    @with_service_target(AUTH_OBJECTS_TARGET)
    async def _set_customer_budget_metrics_after_api_request(
        self,
        end_user_id: str | None,
        response_cost: float,
        committed_spend: float | None = None,
    ):
        if self._customer_budget_gauges_are_noop() or not _customer_budget_metrics_enabled():
            return

        if not end_user_id:
            return

        from litellm.proxy.proxy_server import user_api_key_cache
        from litellm.redis.stores.auth_cache import AuthObject

        try:
            cached_customer: Final = await user_api_key_cache.async_get_cache(
                key=AuthObject.end_user(end_user_id),
                model_type=LiteLLM_EndUserTable,
            )
        except Exception as e:
            verbose_logger.debug("[Non-Blocking] Prometheus: Error getting customer info: %s", e)
            return

        if cached_customer is None:
            return

        budget_table: Final = cached_customer.litellm_budget_table
        self._set_customer_budget_metrics(
            end_user_id=end_user_id,
            spend=_customer_spend_after_request(
                cached_spend=cached_customer.spend, committed_spend=committed_spend, response_cost=response_cost
            ),
            max_budget=budget_table.max_budget if budget_table is not None else None,
            budget_reset_at=None,
        )

    async def _get_default_customer_budget(self, prisma_client: PrismaClient) -> _JoinedBudgetRow | None:
        default_budget_id: Final = litellm.max_end_user_budget_id
        if default_budget_id is None:
            return None
        default_budget_key: Final[LiteLLM_BudgetTableWhereUniqueInput] = {"budget_id": default_budget_id}
        try:
            return await BudgetRepository(prisma_client).table.find_unique(where=default_budget_key)
        except Exception as e:
            verbose_logger.debug("[Non-Blocking] Prometheus: Error getting default customer budget: %s", e)
            return None

    def _customer_budget_gauges_are_noop(self) -> bool:
        return (
            isinstance(self.litellm_remaining_customer_budget_metric, NoOpMetric)
            and isinstance(self.litellm_customer_max_budget_metric, NoOpMetric)
            and isinstance(self.litellm_customer_budget_remaining_hours_metric, NoOpMetric)
        )

    def _set_customer_budget_metrics(
        self,
        end_user_id: str,
        spend: float,
        max_budget: float | None,
        budget_reset_at: datetime | None,
    ):
        _labels: Final[dict[str, str | None]] = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_remaining_customer_budget_metric"),
            enum_values=UserAPIKeyLabelValues(end_user=end_user_id),
        )
        if _labels.get(UserAPIKeyLabelNames.END_USER.value) is None:
            return

        self.litellm_remaining_customer_budget_metric.labels(**_labels).set(
            self._safe_get_remaining_budget(
                max_budget=max_budget,
                spend=spend,
            )
        )
        self._track_end_user_metric_series(
            self.litellm_remaining_customer_budget_metric, "litellm_remaining_customer_budget_metric", _labels
        )

        if max_budget is not None:
            self.litellm_customer_max_budget_metric.labels(**_labels).set(max_budget)
            self._track_end_user_metric_series(
                self.litellm_customer_max_budget_metric, "litellm_customer_max_budget_metric", _labels
            )

        if budget_reset_at is not None:
            self.litellm_customer_budget_remaining_hours_metric.labels(**_labels).set(
                self._get_remaining_hours_for_budget_reset(budget_reset_at=budget_reset_at)
            )
            self._track_end_user_metric_series(
                self.litellm_customer_budget_remaining_hours_metric,
                "litellm_customer_budget_remaining_hours_metric",
                _labels,
            )

    def _snapshot_gauge_series(
        self, metric: _MetricLike[Gauge], metric_name: DEFINED_PROMETHEUS_METRICS
    ) -> frozenset[tuple[str, ...]]:
        from prometheus_client import Gauge

        if os.environ.get("PROMETHEUS_MULTIPROC_DIR") or os.environ.get("prometheus_multiproc_dir"):
            return frozenset()
        if isinstance(metric, _LabeledMetric):
            return metric.collect_gauge_series()
        if isinstance(metric, Gauge):
            return _collect_gauge_series(metric, self.get_labels_for_metric(metric_name=metric_name))
        return frozenset()

    def _gauge_series_key(
        self,
        metric: _MetricLike[Gauge],
        metric_name: DEFINED_PROMETHEUS_METRICS,
        labels: Mapping[str, str | None],
    ) -> tuple[str, ...] | None:
        labelnames: Final = (
            metric.kept_labelnames()
            if isinstance(metric, _LabeledMetric)
            else tuple(self.get_labels_for_metric(metric_name=metric_name))
        )
        if not labelnames:
            return None
        return tuple(str(labels.get(name)) for name in labelnames)

    @staticmethod
    def _retract_stale_gauge_series(
        metric: _MetricLike[Gauge],
        prior_series: frozenset[tuple[str, ...]],
        seen_series: frozenset[tuple[str, ...]],
    ) -> None:
        from prometheus_client import Gauge

        if not prior_series or (
            os.environ.get("PROMETHEUS_MULTIPROC_DIR") or os.environ.get("prometheus_multiproc_dir")
        ):
            return
        stale_series: Final = prior_series - seen_series
        if not stale_series:
            return
        if isinstance(metric, _LabeledMetric):
            for label_values in stale_series:
                metric.remove_kept_series(label_values)
            return
        if isinstance(metric, Gauge):
            for label_values in stale_series:
                try:
                    metric.remove(*label_values)
                except KeyError:
                    pass

    def _set_key_budget_metrics(self, user_api_key_dict: UserAPIKeyAuth):
        """
        Set virtual key budget metrics

        - Remaining Budget
        - Max Budget
        - Budget Reset At
        """
        self._set_key_budget_metrics_with_series(user_api_key_dict)

    def _set_key_budget_gauge(
        self,
        metric: _MetricLike[Gauge],
        metric_name: DEFINED_PROMETHEUS_METRICS,
        enum_values: UserAPIKeyLabelValues,
        value: float,
    ) -> tuple[str, ...] | None:
        labels: Final = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(metric_name=metric_name),
            enum_values=enum_values,
        )
        child: Final = metric.labels(**labels)
        if isinstance(child, NoOpMetric):
            return None
        child.set(value)
        return self._gauge_series_key(metric, metric_name, labels)

    def _set_key_budget_metrics_with_series(
        self, user_api_key_dict: UserAPIKeyAuth
    ) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None, tuple[str, ...] | None]:
        enum_values: Final = UserAPIKeyLabelValues(
            hashed_api_key=user_api_key_dict.token,
            api_key_alias=user_api_key_dict.key_alias or "",
        )
        remaining_key: Final = self._set_key_budget_gauge(
            self.litellm_remaining_api_key_budget_metric,
            "litellm_remaining_api_key_budget_metric",
            enum_values,
            self._safe_get_remaining_budget(
                max_budget=user_api_key_dict.max_budget,
                spend=user_api_key_dict.spend,
            ),
        )
        max_key: Final = (
            self._set_key_budget_gauge(
                self.litellm_api_key_max_budget_metric,
                "litellm_api_key_max_budget_metric",
                enum_values,
                user_api_key_dict.max_budget,
            )
            if user_api_key_dict.max_budget is not None
            else None
        )
        hours_key: Final = (
            self._set_key_budget_gauge(
                self.litellm_api_key_budget_remaining_hours_metric,
                "litellm_api_key_budget_remaining_hours_metric",
                enum_values,
                self._get_remaining_hours_for_budget_reset(budget_reset_at=user_api_key_dict.budget_reset_at),
            )
            if user_api_key_dict.budget_reset_at is not None
            else None
        )
        return remaining_key, max_key, hours_key

    async def _set_api_key_budget_metrics_after_api_request(
        self,
        user_api_key: str | None,
        user_api_key_alias: str | None,
        response_cost: float,
        key_max_budget: float | None,
        key_spend: float | None,
        carried: KeyBudgetSnapshot | None = None,
    ):
        if isinstance(self.litellm_remaining_api_key_budget_metric, NoOpMetric):
            return

        if user_api_key:
            user_api_key_dict: Final = await self._assemble_key_object(
                user_api_key=user_api_key,
                user_api_key_alias=user_api_key_alias or "",
                key_max_budget=key_max_budget,
                key_spend=key_spend,
                response_cost=response_cost,
                carried=carried,
            )
            self._set_key_budget_metrics(user_api_key_dict)

    async def _assemble_key_object(
        self,
        user_api_key: str,
        user_api_key_alias: str,
        key_max_budget: float | None,
        key_spend: float | None,
        response_cost: float,
        carried: KeyBudgetSnapshot | None = None,
    ) -> UserAPIKeyAuth:
        """
        Assemble a UserAPIKeyAuth object
        """
        from litellm.proxy.auth.auth_checks import get_key_object
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        _total_key_spend: Final = (key_spend or 0) + response_cost
        if carried is not None:
            return UserAPIKeyAuth(
                token=user_api_key,
                key_alias=user_api_key_alias,
                max_budget=key_max_budget,
                spend=_total_key_spend,
                budget_reset_at=carried.budget_reset_at,
            )
        user_api_key_dict: Final = UserAPIKeyAuth(
            token=user_api_key,
            key_alias=user_api_key_alias,
            max_budget=key_max_budget,
            spend=_total_key_spend,
        )
        try:
            if user_api_key_dict.token:
                key_object: Final = await get_key_object(
                    hashed_token=user_api_key_dict.token,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    check_cache_only=True,
                )
                if key_object:
                    user_api_key_dict.budget_reset_at = key_object.budget_reset_at
        except Exception as e:
            verbose_logger.debug("[Non-Blocking] Prometheus: Error getting key info: %s", e)

        return user_api_key_dict

    async def _set_user_budget_metrics_after_api_request(
        self,
        user_id: str | None,
        user_spend: float | None,
        user_max_budget: float | None,
        response_cost: float,
        carried: UserBudgetSnapshot | None = None,
        user_email: str | None = None,
    ):
        """
        Set user budget metrics after an LLM API request

        - Assemble a LiteLLM_UserTable object
            - looks up user info from db if not available in metadata
        - Set user budget metrics
        """
        if isinstance(self.litellm_remaining_user_budget_metric, NoOpMetric):
            return

        if user_id:
            user_object: Final = await self._assemble_user_object(
                user_id=user_id,
                spend=user_spend,
                max_budget=user_max_budget,
                response_cost=response_cost,
                carried=carried,
                user_email=user_email,
            )

            self._set_user_budget_metrics(user_object)

    async def _assemble_user_object(
        self,
        user_id: str,
        spend: float | None,
        max_budget: float | None,
        response_cost: float,
        carried: UserBudgetSnapshot | None = None,
        user_email: str | None = None,
    ) -> LiteLLM_UserTable:
        """
        Assemble a LiteLLM_UserTable object

        ``budget_reset_at`` and ``user_alias`` come from the auth-carried snapshot when the
        request has one, otherwise from the user lookup
        """
        from litellm.proxy.auth.auth_checks import get_user_object
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        _total_user_spend: Final = (spend or 0) + response_cost
        if carried is not None:
            return LiteLLM_UserTable(
                user_id=user_id,
                spend=_total_user_spend,
                max_budget=max_budget if max_budget is not None else carried.max_budget,
                budget_reset_at=carried.budget_reset_at,
                user_alias=carried.user_alias,
                user_email=user_email,
            )
        user_object: Final = LiteLLM_UserTable(
            user_id=user_id,
            spend=_total_user_spend,
            max_budget=max_budget,
        )
        try:
            # Note: Setting check_db_only=True bypasses cache and hits DB on every request,
            # causing huge latency increase and CPU spikes. Keep check_db_only=False.
            user_info: Final = await get_user_object(
                user_id=user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_id_upsert=False,
                check_db_only=False,
            )
        except Exception as e:
            verbose_logger.debug("[Non-Blocking] Prometheus: Error getting user info: %s", e)
            return user_object

        if user_info:
            user_object.budget_reset_at = user_info.budget_reset_at
            if user_object.max_budget is None and user_info.max_budget is not None:
                user_object.max_budget = user_info.max_budget
            if user_info.user_email is not None:
                user_object.user_email = user_info.user_email
            if user_info.user_alias is not None:
                user_object.user_alias = user_info.user_alias

        return user_object

    def _set_user_budget_metrics(
        self,
        user: LiteLLM_UserTable,
    ):
        """
        Set user budget metrics for a single user

        - Remaining Budget
        - Max Budget
        - Budget Reset At
        """
        enum_values: Final = UserAPIKeyLabelValues(
            user=user.user_id,
            user_email=user.user_email or "",
            user_alias=user.user_alias or "",
        )

        _labels = prometheus_label_factory(
            supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_remaining_user_budget_metric"),
            enum_values=enum_values,
        )
        self.litellm_remaining_user_budget_metric.labels(**_labels).set(
            self._safe_get_remaining_budget(
                max_budget=user.max_budget,
                spend=user.spend,
            )
        )

        if user.max_budget is not None:
            _labels = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(metric_name="litellm_user_max_budget_metric"),
                enum_values=enum_values,
            )
            self.litellm_user_max_budget_metric.labels(**_labels).set(user.max_budget)

        if user.budget_reset_at is not None:
            _labels = prometheus_label_factory(
                supported_enum_labels=self.get_labels_for_metric(
                    metric_name="litellm_user_budget_remaining_hours_metric"
                ),
                enum_values=enum_values,
            )
            self.litellm_user_budget_remaining_hours_metric.labels(**_labels).set(
                self._get_remaining_hours_for_budget_reset(budget_reset_at=user.budget_reset_at)
            )

    def _get_remaining_hours_for_budget_reset(self, budget_reset_at: datetime) -> float:
        """
        Get remaining hours for budget reset
        """
        return (budget_reset_at - datetime.now(budget_reset_at.tzinfo)).total_seconds() / 3600

    def _safe_duration_seconds(
        self,
        start_time: object,
        end_time: object,
    ) -> float | None:
        """
        Compute the duration in seconds between two objects.

        Returns the duration as a float if both start and end are instances of datetime,
        otherwise returns None.
        """
        if isinstance(start_time, datetime) and isinstance(end_time, datetime):
            return end_time.timestamp() - start_time.timestamp()
        return None

    @staticmethod
    def initialize_budget_metrics_cron_job(scheduler: AsyncIOScheduler):
        """
        Initialize budget metrics as a cron job. This job runs every `PROMETHEUS_BUDGET_METRICS_REFRESH_INTERVAL_MINUTES` minutes.

        It emits the current remaining budget metrics for all Keys and Teams.
        """
        from litellm.constants import PROMETHEUS_BUDGET_METRICS_REFRESH_INTERVAL_MINUTES

        prometheus_loggers: Final[list[CustomLogger]] = litellm.logging_callback_manager.get_custom_loggers_for_type(
            callback_type=PrometheusLogger
        )
        # we need to get the initialized prometheus logger instance(s) and call logger.initialize_remaining_budget_metrics() on them
        verbose_logger.debug("found %s prometheus loggers", len(prometheus_loggers))
        if len(prometheus_loggers) > 0:
            prometheus_logger: Final = cast(PrometheusLogger, prometheus_loggers[0])
            verbose_logger.debug(
                "Initializing remaining budget metrics as a cron job executing every %s minutes"
                % PROMETHEUS_BUDGET_METRICS_REFRESH_INTERVAL_MINUTES
            )
            scheduler.add_job(
                prometheus_logger.initialize_remaining_budget_metrics,
                "interval",
                minutes=PROMETHEUS_BUDGET_METRICS_REFRESH_INTERVAL_MINUTES,
                # REMOVED jitter parameter - major cause of memory leak
                id="prometheus_budget_metrics_job",
                replace_existing=True,
            )

    @staticmethod
    def _mount_metrics_endpoint():
        """
        Mount the Prometheus metrics endpoint with optional authentication.

        Args:
            require_auth (bool, optional): Whether to require authentication for the metrics endpoint.
                                        Defaults to False.
        """
        from prometheus_client import REGISTRY

        from litellm._logging import verbose_proxy_logger

        if metrics_export_mode(litellm.prometheus_metrics_export_mode) == "otlp":
            verbose_proxy_logger.debug("Operational metrics are pushed over OTLP, /metrics is not mounted")
            return

        from litellm.integrations.prometheus_metrics_endpoint import make_metrics_asgi_app, mount_metrics_app
        from litellm.proxy.proxy_server import app

        if "PROMETHEUS_MULTIPROC_DIR" in os.environ:
            from prometheus_client import CollectorRegistry, multiprocess

            registry: Final = CollectorRegistry()
            multiprocess.MultiProcessCollector(registry)
            mount_metrics_app(app, make_metrics_asgi_app(registry))
        else:
            mount_metrics_app(app, make_metrics_asgi_app(REGISTRY))

        verbose_proxy_logger.debug("Starting Prometheus Metrics on /metrics (no authentication)")


def _label_source(enum_values: UserAPIKeyLabelValues) -> Mapping[str, object]:
    """Flatten the label values into the opaque name/value mapping the label filters read."""
    return enum_values.model_dump()


def _prometheus_labels_from_context(
    supported_enum_labels: list[str],
    ctx: PrometheusLabelFactoryContext,
) -> dict[str, str | None]:
    filtered_labels: Final[dict[str, str | None]] = {
        label: ctx.sanitized_enum[label] for label in supported_enum_labels if label in ctx.sanitized_enum
    }

    if UserAPIKeyLabelNames.END_USER.value in filtered_labels:
        filtered_labels[UserAPIKeyLabelNames.END_USER.value] = ctx.get_resolved_end_user()

    for sk, val in ctx.custom_by_sanitized_key.items():
        if sk in supported_enum_labels:
            filtered_labels[sk] = val

    for k, v in ctx.tag_labels.items():
        if k in supported_enum_labels:
            filtered_labels[k] = v

    for label in supported_enum_labels:
        if label not in filtered_labels:
            filtered_labels[label] = None

    return filtered_labels


def prometheus_label_factory(
    supported_enum_labels: list[str],
    enum_values: UserAPIKeyLabelValues,
    tag: str | None = None,
    *,
    label_context: PrometheusLabelFactoryContext | None = None,
) -> dict[str, str | None]:
    """
    Returns a dictionary of label + values for prometheus.

    Ensures end_user param is not sent to prometheus if it is not supported.

    When ``label_context`` is provided, it must have been built from the same
    ``enum_values`` object; work is amortized (single model_dump, tag map, etc.).
    """
    if label_context is not None:
        if label_context.enum_values is not enum_values:
            raise ValueError("label_context.enum_values must be the same object as enum_values")
        return _prometheus_labels_from_context(supported_enum_labels, label_context)

    # Extract dictionary from Pydantic object
    enum_dict: Final = _label_source(enum_values)

    # Filter supported labels and sanitize values to prevent breaking
    # the Prometheus text format (e.g. U+2028 Line Separator in label values)
    filtered_labels: Final = {
        label: sanitize_prometheus_label_value(value)
        for label, value in enum_dict.items()
        if label in supported_enum_labels
    }

    if UserAPIKeyLabelNames.END_USER.value in filtered_labels:
        get_end_user_id_for_cost_tracking: Final = get_cached_end_user_id_for_cost_tracking()

        filtered_labels["end_user"] = get_end_user_id_for_cost_tracking(
            litellm_params={"user_api_key_end_user_id": enum_values.end_user},
            service_type="prometheus",
        )

    if enum_values.custom_metadata_labels is not None:
        for key, value in enum_values.custom_metadata_labels.items():
            # check sanitized key
            sanitized_key = sanitize_prometheus_label_name(key)
            if sanitized_key in supported_enum_labels:
                filtered_labels[sanitized_key] = sanitize_prometheus_label_value(value)

    # Add custom tags if configured
    if enum_values.tags is not None:
        custom_tag_labels: Final = get_custom_labels_from_tags(enum_values.tags)
        for key, value in custom_tag_labels.items():
            if key in supported_enum_labels:
                filtered_labels[key] = sanitize_prometheus_label_value(value)

    for label in supported_enum_labels:
        if label not in filtered_labels:
            filtered_labels[label] = None

    return filtered_labels


def get_custom_labels_from_metadata(metadata: Mapping[str, object]) -> dict[str, str]:
    """
    Get custom labels from metadata
    """
    keys: Final = litellm.custom_prometheus_metadata_labels
    if keys is None or len(keys) == 0:
        return {}

    result: Final[dict[str, str]] = {}

    for key in keys:
        # Split the dot notation key into parts
        original_key = key
        key = key.replace("metadata.", "", 1) if key.startswith("metadata.") else key

        keys_parts = key.split(".")
        # Traverse through the dictionary using the parts
        value: object = metadata
        for part in keys_parts:
            if isinstance(value, dict):
                value = value.get(part, None)  # Get the value, return None if not found
            else:
                value = None
            if value is None:
                break

        if value is not None and isinstance(value, str):
            result[original_key.replace(".", "_")] = value

    return result


def _opted_out_of_logging(request_data: Mapping[str, object]) -> bool:
    return request_data.get("no-log") is True and not litellm.global_disable_no_log_param


def _get_combined_custom_metadata_from_standard_logging_payload(
    standard_logging_payload: object,
    include_router_record: bool = True,
) -> dict[str, object]:
    """
    Combine the metadata sources that can supply custom Prometheus labels.

    Includes top-level scalar fields from the standard logging metadata (e.g.
    user_api_key_project_alias, user_api_key_team_alias) so they are accessible
    via custom_prometheus_metadata_labels configuration. routing_decision is the
    router's record of this request, minus the fields that quote the prompt,
    else the key or team metadata of that name. Gauges, which hold one value per
    series rather than counting requests, pass include_router_record=False.
    """
    if not isinstance(standard_logging_payload, dict):
        return {}

    logged_payload: Final = _LOGGED_FIELDS.validate_python(standard_logging_payload)
    standard_logging_metadata: Final = _logged_fields(logged_payload.get("metadata"))
    if not standard_logging_metadata:
        return {}

    requester_metadata: Final = standard_logging_metadata.get("requester_metadata")
    user_api_key_auth_metadata: Final = standard_logging_metadata.get("user_api_key_auth_metadata")
    spend_logs_metadata: Final = standard_logging_metadata.get("spend_logs_metadata")
    routing_decision: Final = standard_logging_metadata.get("routing_decision")
    operator_routing_decision: Final = (
        user_api_key_auth_metadata.get("routing_decision") if isinstance(user_api_key_auth_metadata, dict) else None
    )

    return {
        **{k: v for k, v in standard_logging_metadata.items() if not isinstance(v, dict)},
        **(requester_metadata if isinstance(requester_metadata, dict) else {}),
        **(user_api_key_auth_metadata if isinstance(user_api_key_auth_metadata, dict) else {}),
        **(spend_logs_metadata if isinstance(spend_logs_metadata, dict) else {}),
        "is_silent_experiment": (
            "true"
            if "is_silent_experiment" in standard_logging_metadata
            and standard_logging_metadata["is_silent_experiment"] is True
            else None
        ),
        "routing_decision": (
            without(_logged_fields(routing_decision), *PROMPT_QUOTING_ROUTING_DECISION_FIELDS)
            if include_router_record and routing_decision
            else operator_routing_decision
        ),
    }


def _tag_matches_wildcard_configured_pattern(tags: Sequence[str], configured_tag: str) -> bool:
    """
    Check if any of the request tags matches a wildcard configured pattern

    Args:
        tags: List[str] - The request tags
        configured_tag: str - The configured tag

    Returns:
        bool - True if any of the request tags matches the configured tag, False otherwise

    e.g.
    tags = ["User-Agent: curl/7.68.0", "User-Agent: python-requests/2.28.1", "prod"]
    configured_tag = "User-Agent: curl/*"
    _tag_matches_wildcard_configured_pattern(tags=tags, configured_tag=configured_tag) # True

    configured_tag = "User-Agent: python-requests/*"
    _tag_matches_wildcard_configured_pattern(tags=tags, configured_tag=configured_tag) # True

    configured_tag = "gm"
    _tag_matches_wildcard_configured_pattern(tags=tags, configured_tag=configured_tag) # False
    """
    import re

    from litellm.litellm_core_utils.pattern_match_deployments import PatternMatchRouter

    pattern_router: Final = PatternMatchRouter()
    regex_pattern: Final = pattern_router.pattern_to_regex(configured_tag)
    return any(re.match(pattern=regex_pattern, string=tag) for tag in tags)


def get_custom_labels_from_tags(tags: Sequence[str]) -> dict[str, str]:
    """
    Get custom labels from tags based on admin configuration.

    Supports both exact matches and wildcard patterns:
    - Exact match: "prod" matches "prod" exactly
    - Wildcard pattern: "User-Agent: curl/*" matches "User-Agent: curl/7.68.0"

    Reuses PatternMatchRouter for wildcard pattern matching.

    Returns dict of label_name: "true" if the tag matches the configured tag, "false" otherwise

    {
        "tag_User-Agent_curl": "true",
        "tag_User-Agent_python_requests": "false",
        "tag_Environment_prod": "true",
        "tag_Environment_dev": "false",
        "tag_Service_api_gateway_v2": "true",
        "tag_Service_web_app_v1": "false",
    }
    """

    from litellm.types.integrations.prometheus import sanitize_prometheus_label_name

    configured_tags: Final = litellm.custom_prometheus_tags
    if configured_tags is None or len(configured_tags) == 0:
        return {}

    result: Final[dict[str, str]] = {}

    for configured_tag in configured_tags:
        label_name = sanitize_prometheus_label_name(f"tag_{configured_tag}")

        # Check for exact match first (backwards compatibility)
        if configured_tag in tags:
            result[label_name] = "true"
            continue

        # Use PatternMatchRouter for wildcard pattern matching
        if "*" in configured_tag and _tag_matches_wildcard_configured_pattern(tags=tags, configured_tag=configured_tag):
            result[label_name] = "true"
            continue

        # No match found
        result[label_name] = "false"

    return result
