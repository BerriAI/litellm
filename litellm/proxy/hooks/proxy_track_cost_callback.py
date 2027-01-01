import asyncio
import time
import traceback
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, Protocol, TypeAlias, cast

from pydantic import TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._internal_context import reporting_nested_tool_call_failure
from litellm._logging import verbose_proxy_logger
from litellm.caching.redis_batch import flush_post_call_redis_batches
from litellm.constants import (
    BACKGROUND_INTERACTION_COST_POLLING_ENABLED,
    BILLED_RETRY_ATTEMPT_METADATA_KEY,
    DEFAULT_IN_MEMORY_TTL,
    JWT_SESSION_KEY_PREFIX,
    PROXY_STAMPED_AGENT_METADATA_KEYS,
)
from litellm.cost.shared.guardrail_cost import (
    guardrail_entries,
    guardrail_information_cost,
    new_guardrail_entries,
    proxy_recorded_entries,
)
from litellm.cost.shared.response_usage import served_service_tier
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.batch_utils import defers_batch_cost, repeat_poll_cost
from litellm.litellm_core_utils.core_helpers import (
    budget_reservation_from_metadata,
    finite_cost,
    get_litellm_metadata_from_kwargs,
    get_metadata_variable_name_from_kwargs,
    get_parent_otel_span_from_kwargs,
)
from litellm.litellm_core_utils.litellm_logging import (
    StandardLoggingPayloadSetup,
    UsageObservation,
)
from litellm.litellm_core_utils.redact_messages import (
    MESSAGE_REDACTION_ENABLE_HEADERS,
    is_redacted_no_log_call,
    litellm_params_with_redacted_request_body,
)
from litellm.litellm_core_utils.service_tier_utils import normalize_requested_service_tier
from litellm.llms.azure.ptu_capacity import is_str_keyed_mapping
from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import (
    get_key_object,
    get_team_object,
)
from litellm.proxy.auth.auth_utils import is_authentication_failure
from litellm.proxy.auth.customer_spend import settle_customer_spend
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.proxy.db.db_spend_update_writer import (
    ACCOUNTING_LEDGER_KWARG,
    DBSpendUpdateWriter,
    debitable_model_access_groups,
    get_llm_router,
)
from litellm.proxy.hooks.search_free_tier import apply_search_free_tier
from litellm.proxy.litellm_pre_call_utils import (
    LiteLLMProxyRequestSetup,
    is_custom_guardrail_billing_prepared,
    metadata_variable_name_for_request,
)
from litellm.proxy.route_llm_request import ProxyModelNotFoundError
from litellm.proxy.spend_tracking.committed_spend import committed_spend_tracked, warm_committed_counter_keys
from litellm.proxy.spend_tracking.customer_cost_margin import (
    apply_callback_customer_cost_margin,
    failed_request_customer_attribution,
    request_customer_cost_margin,
    snapshotless_cost_with_customer_margin,
)
from litellm.proxy.spend_tracking.spend_counter_batch import (
    excludes_logged_team_spend_from_user,
    excludes_team_spend_from_user,
    mcp_header_team_marker,
    post_call_counter_keys,
    spend_counter_batch_scope,
)
from litellm.proxy.spend_tracking.spend_event import (
    ObjectMapping,
    SpendEventBuildError,
    SpendEventDecodeError,
    build_spend_event,
    decode_spend_event,
    is_offloadable_success,
    spend_event_callback_args,
)
from litellm.proxy.spend_tracking.spend_event_producer import SpendEventProducer
from litellm.proxy.spend_tracking.spend_log_error_logger import (
    should_suppress_spend_log_tracebacks,
    spend_log_error,
)
from litellm.proxy.spend_tracking.spend_tracking_utils import (  # noqa: F401  # legacy module exports
    SNAPSHOTLESS_COST_BREAKDOWN_KEY,
    _sanitize_error_information_for_spend_logs,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    deployment_params_provider,
    get_request_model_access_groups,
    sanitize_error_information_for_spend_logs,  # pyright: ignore[reportUnusedImport]  # backwards-compatible package export
    should_store_prompts_for_call,
)
from litellm.proxy.spend_tracking.tag_spend_start import tags_counting_spend
from litellm.proxy.utils import (
    FAILURE_ROW_ALREADY_WRITTEN,
    FAILURE_ROW_ALREADY_WRITTEN_KEY,
    GUARDRAIL_ENDPOINT_FAILURE,
    GUARDRAIL_ENDPOINT_FAILURE_KEY,
    REJECTED_BEFORE_REQUEST_SETUP,
    REJECTED_BEFORE_REQUEST_SETUP_KEY,
    STREAM_SUCCESS_BILLS_THE_FAILURE,
    STREAM_SUCCESS_BILLS_THE_FAILURE_KEY,
    BilledFailedAttempt,
    ProxyUpdateSpend,
)
from litellm.types.proxy.auth.customer_hierarchy import (
    customer_budget_scopes_from_request,
    customer_hierarchy_ids_from_request,
)
from litellm.types.proxy.auth.user_api_key_auth import committed_budget_spend_of_row
from litellm.types.proxy.carried_budget_state import EntitySpendCounterKeys
from litellm.types.router import Deployment
from litellm.types.utils import (
    CallTypes,
    StandardLoggingPayload,
)
from litellm.utils import get_end_user_id_for_cost_tracking

if TYPE_CHECKING:
    from litellm.proxy.spend_tracking.budget_reservation import BudgetCounter
    from litellm.proxy.utils import ProxyLogging


class BatchAccountingOutcome:
    def __init__(self, call_id: str) -> None:
        self.call_id: Final = call_id
        self.write_started = False
        self.failed = False

    @property
    def retryable_failure(self) -> bool:
        return self.failed and not self.write_started


_BATCH_ACCOUNTING: Final[ContextVar[BatchAccountingOutcome | None]] = ContextVar("batch_accounting", default=None)
_BATCH_CALLBACK_FIELDS: Final = TypeAdapter(dict[str, object])


class _CustomerCounterOptions(TypedDict, total=False):
    customer_counters: ReadOnly["Sequence[BudgetCounter]"]


def _customer_counter_options(counters: "Sequence[BudgetCounter]") -> _CustomerCounterOptions:
    return {"customer_counters": counters} if counters else {}


@contextmanager
def track_batch_accounting(call_id: str) -> Generator[BatchAccountingOutcome, None, None]:
    outcome: Final = BatchAccountingOutcome(call_id)
    token: Final = _BATCH_ACCOUNTING.set(outcome)
    try:
        yield outcome
    finally:
        _BATCH_ACCOUNTING.reset(token)


def _batch_accounting_for(call_id: object) -> BatchAccountingOutcome | None:
    outcome: Final = _BATCH_ACCOUNTING.get()
    return outcome if outcome is not None and call_id == outcome.call_id else None


_UNATTRIBUTED_TRACKABLE_CALL_TYPES: Final[frozenset[str]] = frozenset(
    {
        CallTypes.pass_through.value,
        CallTypes.llm_passthrough_route.value,
        CallTypes.allm_passthrough_route.value,
        CallTypes.call_mcp_tool.value,
        # CheckBatchCost's synthetic logging_obj for a completed managed batch carries
        # whatever LiteLLM_ManagedObjectTable stored at create time, and all of it is
        # None for a batch created before those columns were persisted, or by the master
        # key. The batch already incurred real provider cost, so track it regardless.
        CallTypes.aretrieve_batch.value,
    }
)

_PAYLOADLESS_CALL_TYPES: Final[frozenset[str]] = frozenset(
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
    )
)

# Both spellings, because call_type reaches the callback as str(...) of either the
# enum member or its value.
_CAPTURED_IDENTITY_CALL_TYPES: Final[frozenset[str]] = frozenset(
    (
        CallTypes.aretrieve_batch.value,
        str(CallTypes.aretrieve_batch),
    )
)

FAILURE_SPEND_COUNTER_WAIT_SECONDS: Final = 1.0

_KEYS_MISSING_FROM_DB: Final[OrderedDict[str, float]] = OrderedDict()  # mutable-ok: per-process cache of lookup misses


def _key_recently_missing_from_db(api_key_hash: str | None, ttl: float) -> bool:
    missed_at: Final = None if api_key_hash is None else _KEYS_MISSING_FROM_DB.get(api_key_hash)
    return missed_at is not None and time.monotonic() - missed_at < ttl


def _remember_key_missing_from_db(api_key_hash: str | None, max_size: int) -> None:
    if api_key_hash is None:
        return
    _KEYS_MISSING_FROM_DB[api_key_hash] = time.monotonic()
    _KEYS_MISSING_FROM_DB.move_to_end(api_key_hash)
    while len(_KEYS_MISSING_FROM_DB) > max_size:
        _ = _KEYS_MISSING_FROM_DB.popitem(last=False)


_OBJECT_MAPPING: Final = TypeAdapter(ObjectMapping)


def _proxy_stamped_metadata(request_data: Mapping[str, object], request_route: str | None) -> Mapping[str, object]:
    proxy_bucket: Final = (
        get_metadata_variable_name_from_kwargs(request_data)
        if request_route is None
        else metadata_variable_name_for_request(request_route, request_data)
    )
    return _str_keyed_fields(request_data.get(proxy_bucket))


def _proxy_stamped_used_client_oauth_token(
    request_data: Mapping[str, object], request_route: str | None
) -> bool | None:
    stamped: Final = _proxy_stamped_metadata(request_data, request_route).get("used_client_oauth_token")
    return stamped if isinstance(stamped, bool) else None


_PROXY_STAMPED_REQUEST_FIELDS: Final = ("requester_ip_address", "user_agent", "session_id")


def _proxy_stamped_request_fields(
    request_data: Mapping[str, object], request_route: str | None
) -> Mapping[str, object]:
    if request_route is None:
        return {}
    proxy_metadata: Final = _proxy_stamped_metadata(request_data, request_route)
    return {field: proxy_metadata[field] for field in _PROXY_STAMPED_REQUEST_FIELDS if field in proxy_metadata}


def _str_keyed_fields(value: object) -> Mapping[str, object]:
    return value if is_str_keyed_mapping(value) else {}


def _is_model_group(value: object) -> bool:
    return isinstance(value, str) and bool(value)


_TAG_LIST: Final = TypeAdapter(list[str])


def _is_tag_list(value: object) -> bool:
    try:
        return bool(_TAG_LIST.validate_python(value, strict=True))
    except ValidationError:
        return False


_ROUTED_METADATA_FIELD_CHECKS: Final = MappingProxyType({"model_group": _is_model_group, "tags": _is_tag_list})


def _routed_metadata_fallback(request_data: Mapping[str, object]) -> Mapping[str, object]:
    caller_metadata: Final = _str_keyed_fields(request_data.get("metadata"))
    routed_metadata: Final = _str_keyed_fields(request_data.get("litellm_metadata"))
    return {
        field: routed_metadata[field]
        for field, is_valid in _ROUTED_METADATA_FIELD_CHECKS.items()
        if not caller_metadata.get(field) and is_valid(routed_metadata.get(field))
    }


def _failure_spend_snapshot(
    failure_snapshot: object, billed: tuple[Mapping[str, object], ...]
) -> Mapping[str, object] | None:
    if not is_str_keyed_mapping(failure_snapshot):
        return None
    previous: Final = guardrail_entries(failure_snapshot.get("guardrail_information"))
    if not previous and not billed:
        return None
    # Keep historical verdicts for observability. Only the entries included in
    # the final charge can contribute prices to the daily usage rollup.
    report_only: Final = (
        {**entry, "guardrail_cost_in_spend": False}
        for entry in new_guardrail_entries(billed, previous)
        if is_str_keyed_mapping(entry)
    )
    return {**failure_snapshot, "guardrail_information": [*report_only, *billed]}


def _guardrail_info_lifted_from_litellm_metadata(
    litellm_metadata: ObjectMapping, *, guardrail_info_already_set: bool
) -> ObjectMapping:
    guardrail_info: Final = litellm_metadata.get("standard_logging_guardrail_information")
    if guardrail_info is None or guardrail_info_already_set:
        return {}
    return {"standard_logging_guardrail_information": guardrail_info}


_GUARDRAIL_INFORMATION_KEY: Final = "standard_logging_guardrail_information"


def _failure_guardrail_metadata_update(
    metadata: Mapping[str, object], litellm_metadata: Mapping[str, object]
) -> Mapping[str, object]:
    secondary_info: Final = _guardrail_info_lifted_from_litellm_metadata(
        litellm_metadata,
        guardrail_info_already_set=_GUARDRAIL_INFORMATION_KEY in metadata,
    )
    return {"metadata": {**metadata, **secondary_info}} if secondary_info else {}


def _billable_guardrail_entries(fields: Mapping[str, object], include_custom: bool) -> tuple[Mapping[str, object], ...]:
    allow_custom: Final = include_custom and is_custom_guardrail_billing_prepared(fields)
    for bucket in ("metadata", "litellm_metadata"):
        raw = _str_keyed_fields(fields.get(bucket)).get(_GUARDRAIL_INFORMATION_KEY)
        entries = (
            tuple(entry for entry in guardrail_entries(raw) if is_str_keyed_mapping(entry))
            if allow_custom
            else proxy_recorded_entries(raw)
        )
        if entries:
            return entries
    return ()


def _with_guardrail_information(
    metadata: Mapping[str, object], entries: tuple[Mapping[str, object], ...]
) -> Mapping[str, object]:
    others: Final = {key: value for key, value in metadata.items() if key != _GUARDRAIL_INFORMATION_KEY}
    return {**others, _GUARDRAIL_INFORMATION_KEY: list(entries)} if entries else others


_MCP_HEADER_TEAM_MARKER: Final = "user_api_key_team_from_mcp_header"
_PROXY_STAMPED_FAILURE_METADATA_KEYS: Final = (*PROXY_STAMPED_AGENT_METADATA_KEYS, _MCP_HEADER_TEAM_MARKER)


def _billed_litellm_metadata_update(
    metadata: object, entries: tuple[Mapping[str, object], ...]
) -> Mapping[str, object]:
    if not is_str_keyed_mapping(metadata):
        return {}
    unstamped: Final = {key: value for key, value in metadata.items() if key != _MCP_HEADER_TEAM_MARKER}
    return {"litellm_metadata": _with_guardrail_information(unstamped, entries)}


def _bills_all_guardrail_entries_on_failure() -> bool:
    from litellm.proxy.proxy_server import general_settings_view

    return general_settings_view().get("bill_all_guardrail_entries_on_failure") is True


def failure_row_response_cost(
    request_data: Mapping[str, object],
    *,
    billable_entries: tuple[Mapping[str, object], ...] | None = None,
) -> float:
    stashed_cost: Final = request_data.get("response_cost")
    recovered_stream_cost: Final = (
        max(float(stashed_cost), 0.0)
        if isinstance(request_data.get("combined_usage_object"), litellm.Usage)
        and isinstance(stashed_cost, (int, float))
        else 0.0
    )
    finalized_failure: Final = _str_keyed_fields(request_data.get("standard_logging_object"))
    finalized_amount: Final = finalized_failure.get("response_cost")
    if finalized_failure.get("cost_finalized") is True and isinstance(finalized_amount, (int, float)):
        return float(finalized_amount)
    entries: Final = (
        _billable_guardrail_entries(
            request_data,
            include_custom=_bills_all_guardrail_entries_on_failure(),
        )
        if billable_entries is None
        else billable_entries
    )
    return recovered_stream_cost + guardrail_information_cost(entries)


def _call_metadata(kwargs: Mapping[str, object]) -> Mapping[str, object]:
    return _OBJECT_MAPPING.validate_python(get_litellm_metadata_from_kwargs(kwargs=dict(kwargs)))


def _is_billed_health_probe_failure(kwargs: Mapping[str, object]) -> bool:
    probe_key: Final = LiteLLMProxyRequestSetup.get_logged_api_key(
        UserAPIKeyAuth.get_litellm_internal_health_check_user_api_key_auth()
    )
    return _call_metadata(kwargs).get("user_api_key") == probe_key and failure_row_response_cost(kwargs) > 0


def _health_probe_failure_request(
    kwargs: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: both failure spend writers stamp the row onto the request dict
    litellm_params: Final = _str_keyed_fields(kwargs.get("litellm_params"))
    return {
        **kwargs,
        "metadata": dict(_call_metadata(kwargs)),
        "litellm_params": {name: value for name, value in litellm_params.items() if name != "litellm_metadata"},
    }


def _redaction_opt_in_lifted_from_litellm_metadata(
    litellm_metadata: ObjectMapping, *, caller_set_headers: bool
) -> ObjectMapping:
    request_headers: Final = litellm_metadata.get("headers")
    if caller_set_headers or not isinstance(request_headers, dict):
        return {}
    headers: Final = _OBJECT_MAPPING.validate_python(request_headers)
    opt_in_headers: Final = {name: headers[name] for name in MESSAGE_REDACTION_ENABLE_HEADERS if name in headers}
    return {"headers": opt_in_headers} if opt_in_headers else {}


def _no_log_redaction(request_fields: ObjectMapping) -> ObjectMapping:
    if not is_redacted_no_log_call(request_fields):
        return {}
    params: Final = request_fields.get("litellm_params")
    return {
        "standard_callback_dynamic_params": {"turn_off_message_logging": True},
        **(
            {"litellm_params": litellm_params_with_redacted_request_body(params)}
            if is_str_keyed_mapping(params)
            else {}
        ),
    }


def _proxy_spend_writer() -> DBSpendUpdateWriter:
    from litellm.proxy.proxy_server import proxy_logging_obj

    return proxy_logging_obj.db_spend_update_writer


def _committed_spend_scope(user_api_key_dict: UserAPIKeyAuth) -> EntitySpendCounterKeys:
    committed: Final = user_api_key_dict.committed_budget_spend
    return committed.counter_keys if committed is not None else EntitySpendCounterKeys()


def _proxy_spend_counters() -> "_IncrementSpendCounters":
    from litellm.proxy.proxy_server import increment_spend_counters

    return increment_spend_counters


DeploymentLookup: TypeAlias = Callable[[str], Deployment | None]


def _proxy_deployment(model_id: str) -> Deployment | None:
    router: Final = get_llm_router()
    return None if router is None else router.registry().deployment(model_id)


def _billed_failed_attempts(request_data: Mapping[str, object]) -> tuple[BilledFailedAttempt, ...]:
    """The earlier billed attempts ``_failure_fields_to_lift`` stashed on the request, if any."""
    attempts: Final = request_data.get("billed_failed_attempts")
    if not isinstance(attempts, tuple):
        return ()
    lifted: Final = cast("tuple[object, ...]", attempts)  # cast-ok: lifted by _failure_fields_to_lift, checked below
    return tuple(attempt for attempt in lifted if isinstance(attempt, BilledFailedAttempt))


def _failure_row_with_customer_surcharge(
    row_cost: float, row_kwargs: Mapping[str, object]
) -> tuple[float, Mapping[str, object]]:
    """A failure row the provider billed is charged to the customer like a completed request, surcharge included."""
    margin: Final = request_customer_cost_margin(failed_request_customer_attribution(row_kwargs))
    if margin is None or row_cost <= 0:
        return row_cost, row_kwargs
    snapshot: Final = row_kwargs.get("standard_logging_object")
    if not isinstance(snapshot, dict):
        cost: Final = snapshotless_cost_with_customer_margin(row_cost, margin)
        return cost.amount, {**row_kwargs, SNAPSHOTLESS_COST_BREAKDOWN_KEY: cost.logging_breakdown()}
    payload: Final = cast("StandardLoggingPayload", {**snapshot})  # cast-ok: a copy of the failure snapshot dict
    surcharged_cost: Final = apply_callback_customer_cost_margin(payload, row_cost, margin)
    return (
        surcharged_cost if surcharged_cost is not None else row_cost,
        {**row_kwargs, "standard_logging_object": payload},
    )


def _failure_spend_rows(
    request_data: Mapping[str, object],
    final_cost: float,
    late_guardrails_snapshot: object,
    deployment_lookup: DeploymentLookup,
) -> tuple[tuple[float, Mapping[str, object]], ...]:
    """One ``(response_cost, kwargs)`` per spend row a failure writes: the final attempt under the
    request id, then every earlier attempt the provider also billed under its own row.
    """
    request: Final[Mapping[str, object]] = {**request_data, **_no_log_redaction(request_data)}
    final_row: Final[Mapping[str, object]] = (
        request
        if late_guardrails_snapshot is None
        else {**request, "standard_logging_object": late_guardrails_snapshot}
    )
    return (
        (final_cost, final_row),
        *(
            (
                attempt.response_cost,
                _attempt_spend_row_kwargs(request, attempt, position, _attempt_deployment(attempt, deployment_lookup)),
            )
            for position, attempt in enumerate(_billed_failed_attempts(request))
        ),
    )


def _attempt_deployment(attempt: BilledFailedAttempt, deployment_lookup: DeploymentLookup) -> Deployment | None:
    return None if attempt.deployment_id is None else deployment_lookup(attempt.deployment_id)


def deployment_attribution(deployment: Deployment) -> Mapping[str, object]:
    """The spend-log attribution fields of the deployment that served an attempt: the model string it
    was called with, its provider, its configured ``api_base`` and its model group."""
    return MappingProxyType(
        {
            "model": deployment.litellm_params.model,
            "custom_llm_provider": deployment_params_provider(deployment.litellm_params),
            "api_base": deployment.litellm_params.api_base,
            "model_group": deployment.model_name,
        }
    )


_NO_ATTRIBUTION: Final[Mapping[str, object]] = MappingProxyType({})


def _attempt_spend_row_kwargs(
    request_data: Mapping[str, object], attempt: BilledFailedAttempt, position: int, deployment: Deployment | None
) -> Mapping[str, object]:
    """The final attempt's row kwargs re-keyed for one earlier billed attempt: its own
    ``request_id`` (``<id>-attempt-<position>``, since ``request_id`` is the spend-log primary key
    and the retry count restarts after a fallback hop), its estimated usage and cost, its retry
    count under ``attempted_retries``, the deployment that billed it under ``model_info.id`` and,
    when the router still knows that deployment, its model, provider, ``api_base`` and model group.
    The row is stamped ``billed_retry_attempt`` so the daily spend tables keep its spend, tokens
    and model usage without counting it as a request the caller sent."""
    suffix: Final = f"-attempt-{position}"
    attribution: Final = _NO_ATTRIBUTION if deployment is None else deployment_attribution(deployment)
    raw_params: Final = cast("Mapping[str, object]", request_data.get("litellm_params") or {})  # cast-ok: request dict
    litellm_params: Final = {
        **raw_params,
        **({} if deployment is None else {"api_base": attribution["api_base"]}),
    }
    metadata: Final = {
        **cast("Mapping[str, object]", litellm_params.get("metadata") or {}),  # cast-ok: request dict
        "attempted_retries": attempt.attempted_retries,
        BILLED_RETRY_ATTEMPT_METADATA_KEY: True,
        **({} if deployment is None else {"model_group": attribution["model_group"]}),
    }
    metadata.pop("previous_models", None)
    if attempt.deployment_id is not None:
        metadata["model_info"] = {
            **cast("Mapping[str, object]", metadata.get("model_info") or {}),  # cast-ok: router dict
            "id": attempt.deployment_id,
        }
    litellm_params["metadata"] = metadata
    row: Final = {
        **request_data,
        **({} if deployment is None else {k: attribution[k] for k in ("model", "custom_llm_provider")}),
        "litellm_params": litellm_params,
        "combined_usage_object": attempt.usage,
        "response_cost": attempt.response_cost,
        "_accounting_usage_observed": UsageObservation.ESTIMATED,
    }
    row.pop("billed_failed_attempts", None)
    call_id: Final = request_data.get("litellm_call_id") or litellm_params.get("litellm_call_id")
    if isinstance(call_id, str):
        row["litellm_call_id"] = f"{call_id}{suffix}"
        row["parent_request_id"] = call_id
        metadata["parent_request_id"] = call_id
    standard_logging_object: Final = request_data.get("standard_logging_object")
    if isinstance(standard_logging_object, dict):
        payload: Final = cast("Mapping[str, object]", standard_logging_object)  # cast-ok: StandardLoggingPayload dict
        if isinstance(payload.get("id"), str):
            row["standard_logging_object"] = {
                **payload,
                "id": f"{payload['id']}{suffix}",
                **({} if deployment is None else {**attribution, "model_id": attempt.deployment_id}),
            }
    return row


def _failure_route_is_trackable(request_route: str | None, request_fields: Mapping[str, object]) -> bool:
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import InitPassThroughEndpointHelpers

    return (
        request_route is None
        or RouteChecks.runs_inference_checks(request_route)
        or RouteChecks.is_info_route(route=request_route)
        or InitPassThroughEndpointHelpers.has_configured_route_ignoring_trailing_slash(route=request_route)
        or request_fields.get(GUARDRAIL_ENDPOINT_FAILURE_KEY) is GUARDRAIL_ENDPOINT_FAILURE
    )


def _failure_billed_the_provider(request_data: Mapping[str, object]) -> bool:
    return failure_row_response_cost(request_data) > 0 or any(
        attempt.response_cost > 0 for attempt in _billed_failed_attempts(request_data)
    )


def tracks_failure_spend(
    request_data: Mapping[str, object],
    original_exception: Exception,
    user_api_key_dict: UserAPIKeyAuth,
    completed_cost: bool,
) -> bool:
    if is_authentication_failure(original_exception):
        return False
    request_route: Final = user_api_key_dict.request_route
    request_fields: Final = _str_keyed_fields(request_data)
    # The endpoint already wrote its own failure row.
    if request_fields.get(FAILURE_ROW_ALREADY_WRITTEN_KEY) is FAILURE_ROW_ALREADY_WRITTEN:
        return False
    if request_fields.get(STREAM_SUCCESS_BILLS_THE_FAILURE_KEY) is STREAM_SUCCESS_BILLS_THE_FAILURE:
        return False
    # Error rows are off and the failure billed nothing.
    if (
        ProxyDBLogger._should_track_errors_in_db() is False  # pyright: ignore[reportPrivateUsage]  # the failure writer's own setting read
        and not completed_cost
        and not _failure_billed_the_provider(request_data)
    ):
        return False
    if ProxyDBLogger._skips_pre_routing_rejections() and is_pre_routing_rejection(  # pyright: ignore[reportPrivateUsage]  # the failure writer's own setting read
        original_exception, _REQUEST_DATA.validate_python(request_data)
    ):
        return False
    if not _failure_route_is_trackable(request_route, request_fields):
        return False
    return request_route is None or not RouteChecks.is_dashboard_session_info_route(
        request_route, user_api_key_dict.team_id
    )


def _apply_failure_metadata(target: object, updates: Mapping[str, object]) -> None:
    if not isinstance(target, dict):
        return
    fields: Final = cast(dict[object, object], target)  # cast-ok: isinstance(target, dict) verified immediately above
    for key in _PROXY_STAMPED_FAILURE_METADATA_KEYS:
        fields.pop(key, None)
    fields.update(updates)


def _failure_metadata(
    user_api_key_dict: UserAPIKeyAuth, original_exception: Exception, traceback_str: str | None
) -> Mapping[str, object]:
    error_information: Final = StandardLoggingPayloadSetup.get_error_information(
        original_exception=original_exception, traceback_str=traceback_str
    )
    return {
        **LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict=user_api_key_dict),
        **mcp_header_team_marker(user_api_key_dict),
        "user_api_key": LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict),
        **LiteLLMProxyRequestSetup.get_tenant_logging_metadata(user_api_key_dict),
        **LiteLLMProxyRequestSetup.proxy_stamped_agent_fields(user_api_key_dict),
        "status": "failure",
        "error_information": {
            key: value
            for key, value in error_information.items()
            if key != "traceback" or not should_suppress_spend_log_tracebacks()
        },
    }


def _failure_spend_request(
    request_data: Mapping[str, object],
    metadata: Mapping[str, object],
    request_route: str | None,
    billable_entries: tuple[Mapping[str, object], ...],
) -> Mapping[str, object]:
    litellm_metadata: Final = _str_keyed_fields(request_data.get("litellm_metadata"))
    stamped: Final = {
        **{
            k: v
            for k, v in _str_keyed_fields(request_data.get("metadata")).items()
            if k not in _PROXY_STAMPED_FAILURE_METADATA_KEYS
        },
        **_routed_metadata_fallback(request_data),
        **_proxy_stamped_request_fields(request_data, request_route),
        **metadata,
        "used_client_oauth_token": _proxy_stamped_used_client_oauth_token(request_data, request_route),
    }
    with_guardrails: Final = {
        **stamped,
        **_guardrail_info_lifted_from_litellm_metadata(
            litellm_metadata, guardrail_info_already_set="standard_logging_guardrail_information" in stamped
        ),
    }
    params: Final = _str_keyed_fields(request_data.get("litellm_params"))
    params_metadata: Final = _str_keyed_fields(params.get("metadata"))
    existing: Final = {**with_guardrails, **({"tags": params_metadata["tags"]} if params_metadata.get("tags") else {})}
    held: Final = request_data.get("metadata")
    _apply_failure_metadata(held, existing)
    logging_obj: Final = request_data.get("litellm_logging_obj")
    return {
        **request_data,
        "litellm_params": {
            **params,
            "proxy_server_request": request_data.get("proxy_server_request")
            or params.get("proxy_server_request")
            or {},
            "metadata": _with_guardrail_information(
                {
                    **existing,
                    **_redaction_opt_in_lifted_from_litellm_metadata(
                        litellm_metadata, caller_set_headers="headers" in existing
                    ),
                },
                billable_entries,
            ),
            **_billed_litellm_metadata_update(params.get("litellm_metadata") or None, billable_entries),
        },
        "metadata": existing,
        "model": request_data["model"] if "model" in request_data else params.get("model") or "",
        "custom_llm_provider": request_data["custom_llm_provider"]
        if "custom_llm_provider" in request_data
        else params.get("custom_llm_provider") or "",
        "standard_logging_object": request_data.get("standard_logging_object")
        or (
            None
            if logging_obj is None
            else _str_keyed_fields(getattr(logging_obj, "model_call_details", {})).get("standard_logging_object")
        ),
        "litellm_trace_id": request_data.get("litellm_trace_id")
        if request_data.get("litellm_trace_id") is not None or logging_obj is None
        else getattr(logging_obj, "litellm_trace_id", None),
    }


def failure_spend_start_time(request_data: Mapping[str, object]) -> datetime:
    lifted: Final = request_data.get("start_time")
    if isinstance(lifted, datetime):
        return lifted
    return getattr(request_data.get("litellm_logging_obj"), "start_time", None) or datetime.now()


def _priced_failure_spend_rows(
    request_data: Mapping[str, object],
    original_exception: Exception,
    user_api_key_dict: UserAPIKeyAuth,
    traceback_str: str | None,
) -> tuple[tuple[float, Mapping[str, object]], ...]:
    billable_entries: Final = _billable_guardrail_entries(request_data, _bills_all_guardrail_entries_on_failure())
    built: Final = _failure_spend_request(
        request_data,
        _failure_metadata(user_api_key_dict, original_exception, traceback_str),
        user_api_key_dict.request_route,
        billable_entries,
    )
    return _failure_spend_rows(
        built,
        failure_row_response_cost(built, billable_entries=billable_entries),
        _failure_spend_snapshot(built.get("standard_logging_object"), billable_entries),
        _proxy_deployment,
    )


def failure_spend_rows(
    request_data: Mapping[str, object],
    original_exception: Exception,
    user_api_key_dict: UserAPIKeyAuth,
    traceback_str: str | None,
) -> tuple[Mapping[str, object], ...]:
    return tuple(
        row for _, row in _priced_failure_spend_rows(request_data, original_exception, user_api_key_dict, traceback_str)
    )


def failure_row_served_model_id(row: Mapping[str, object]) -> object:
    metadata: Final = _str_keyed_fields(_str_keyed_fields(row.get("litellm_params")).get("metadata"))
    return _str_keyed_fields(metadata.get("model_info")).get("id") or _str_keyed_fields(
        row.get("standard_logging_object")
    ).get("model_id")


@dataclass(frozen=True, slots=True)
class ChargedFailureRow:
    cost: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    served_model_id: str | None
    service_tier: str | None
    logged: Mapping[str, object]


def _logged_token_count(value: object) -> int:
    return int(value) if isinstance(value, int | float) else 0


def _billed_service_tier(served: str | None, logged: Mapping[str, object]) -> str | None:
    return served or normalize_requested_service_tier(
        _str_keyed_fields(logged.get("model_parameters")).get("service_tier")
    )


def _logged_served_service_tier(logged: Mapping[str, object]) -> str | None:
    usage_tier: Final = _str_keyed_fields(_str_keyed_fields(logged.get("metadata")).get("usage_object")).get(
        "service_tier"
    )
    return served_service_tier(logged.get("response"), None) or (
        usage_tier if isinstance(usage_tier, str) and usage_tier else None
    )


def _charged_failure_row(cost: float, row: Mapping[str, object]) -> ChargedFailureRow:
    logged: Final = _str_keyed_fields(row.get("standard_logging_object"))
    served: Final = failure_row_served_model_id(row)
    served_model_id: Final = served if isinstance(served, str) else None
    usage: Final = row.get("combined_usage_object")
    if isinstance(usage, litellm.Usage):
        return ChargedFailureRow(
            cost,
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
            served_model_id,
            _billed_service_tier(served_service_tier(None, usage), logged),
            logged,
        )
    return ChargedFailureRow(
        cost,
        _logged_token_count(logged.get("prompt_tokens")),
        _logged_token_count(logged.get("completion_tokens")),
        _logged_token_count(logged.get("total_tokens")),
        served_model_id,
        _billed_service_tier(_logged_served_service_tier(logged), logged),
        logged,
    )


def charged_failure_rows(
    request_data: Mapping[str, object], original_exception: Exception, user_api_key_dict: UserAPIKeyAuth
) -> tuple[ChargedFailureRow, ...]:
    logged: Final = _str_keyed_fields(request_data.get("standard_logging_object"))
    if logged.get("status") == "success":
        return ()
    if not _failure_billed_the_provider(request_data) or not tracks_failure_spend(
        request_data, original_exception, user_api_key_dict, logged.get("cost_finalized") is True
    ):
        return ()
    unshared_request: Final = {**request_data, "metadata": dict(_str_keyed_fields(request_data.get("metadata")))}
    surcharged: Final = tuple(
        _failure_row_with_customer_surcharge(cost, row)
        for cost, row in _priced_failure_spend_rows(unshared_request, original_exception, user_api_key_dict, None)
    )
    return tuple(_charged_failure_row(cost, row) for cost, row in surcharged if cost > 0)


class _ProxyDBLogger(CustomLogger):
    runs_on_no_log_requests: ClassVar[bool] = True

    def __init__(
        self,
        spend_event_producer: SpendEventProducer | None = None,
        *,
        turn_off_message_logging: bool = False,
        message_logging: bool = True,
        spend_writer: Callable[[], DBSpendUpdateWriter] = _proxy_spend_writer,
        deployment_lookup: DeploymentLookup = _proxy_deployment,
        spend_counters: Callable[[], "_IncrementSpendCounters"] = _proxy_spend_counters,
        failure_counter_wait_seconds: float = FAILURE_SPEND_COUNTER_WAIT_SECONDS,
    ) -> None:
        super().__init__(turn_off_message_logging=turn_off_message_logging, message_logging=message_logging)
        self.spend_event_producer = spend_event_producer
        self._spend_writer: Final = spend_writer
        self._deployment_lookup: Final = deployment_lookup
        self._spend_counters: Final = spend_counters
        self._failure_counter_wait_seconds: Final = failure_counter_wait_seconds
        self._pending_increments: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: tasks leave when done

    async def async_log_success_event(
        self, kwargs: ObjectMapping, response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        if self.spend_event_producer is None or not is_offloadable_success(response_obj, kwargs):
            await self._PROXY_track_cost_callback(dict(kwargs), response_obj, start_time, end_time)
            return
        event: Final = build_spend_event(
            kwargs,
            response_obj,
            start_time,
            end_time,
            store_bodies=should_store_prompts_for_call(kwargs),
        )
        if isinstance(event, SpendEventBuildError):
            verbose_proxy_logger.warning("collector: tracking cost in-process, event not buildable: %s", event.reason)
            await self._PROXY_track_cost_callback(dict(kwargs), response_obj, start_time, end_time)
            return
        await self.spend_event_producer.publish(event)

    async def run_spend_event(self, line: bytes) -> None:
        """Run the unchanged cost pipeline on a serialized spend event (sidecar consumer and in-process fallback)."""
        event: Final = decode_spend_event(line)
        if isinstance(event, SpendEventDecodeError):
            verbose_proxy_logger.error("collector: discarding undecodable spend event: %s", event.reason)
            return
        args: Final = spend_event_callback_args(event)
        await self._PROXY_track_cost_callback(args.kwargs, args.response_obj, args.start_time, args.end_time)

    async def async_post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        finished_at: Final = datetime.now(timezone.utc)
        completed_cost: Final = (
            _str_keyed_fields(request_data.get("standard_logging_object")).get("cost_finalized") is True
        )
        tracking_disabled: Final = ProxyUpdateSpend.disable_spend_updates()
        try:
            if (not completed_cost or tracking_disabled) and not reporting_nested_tool_call_failure():
                await _release_budget_reservation(budget_reservation=user_api_key_dict.budget_reservation)
        except Exception:
            verbose_proxy_logger.exception("Failed to release budget reservation during failure handling")
            try:
                await _invalidate_budget_reservation_counters(budget_reservation=user_api_key_dict.budget_reservation)
                if user_api_key_dict.budget_reservation is not None:
                    user_api_key_dict.budget_reservation["finalized"] = True
            except Exception:
                verbose_proxy_logger.exception(
                    "Failed to invalidate budget reservation counters after failure release failed"
                )

        if completed_cost and tracking_disabled:
            return

        request_route: Final = user_api_key_dict.request_route
        request_fields: Final = _str_keyed_fields(request_data)
        if not tracks_failure_spend(
            request_data,  # pyright: ignore[reportUnknownArgumentType]  # untyped legacy request dict
            original_exception,
            user_api_key_dict,
            completed_cost,
        ):
            return

        _metadata = dict(
            LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict=user_api_key_dict)
        )
        _metadata.update(mcp_header_team_marker(user_api_key_dict))
        _metadata["user_api_key"] = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict)
        _metadata.update(LiteLLMProxyRequestSetup.get_tenant_logging_metadata(user_api_key_dict))
        _metadata.update(LiteLLMProxyRequestSetup.proxy_stamped_agent_fields(user_api_key_dict))
        _metadata["status"] = "failure"
        _error_information = StandardLoggingPayloadSetup.get_error_information(
            original_exception=original_exception,
            traceback_str=traceback_str,
        )
        if should_suppress_spend_log_tracebacks():
            # Drop the traceback key entirely so the per-row Metadata pane in
            # the UI (which renders the JSON blob verbatim) doesn't show a
            # noisy ``"traceback": ""`` line. Downstream consumers all use
            # ``.get("traceback")`` / truthy checks, and the TypedDict marks
            # the field as optional, so omitting is type-safe.
            _error_information.pop("traceback", None)
        _metadata["error_information"] = _error_information

        _metadata = (  # rebind-ok: enrich identity before building failure spend rows
            await ProxyDBLogger._enrich_failure_metadata_unless_db_stalled(
                metadata=_metadata, original_exception=original_exception
            )
        )

        _metadata["used_client_oauth_token"] = _proxy_stamped_used_client_oauth_token(request_fields, request_route)

        request_view: Final = cast("Mapping[str, object]", request_data)  # cast-ok: read-only view of the hook input
        fields: Final = _str_keyed_fields(request_view)
        billable_entries: Final = _billable_guardrail_entries(
            fields,
            include_custom=_bills_all_guardrail_entries_on_failure(),
        )

        existing_metadata: Final = cast(  # cast-ok: the hook updates the request metadata dictionary in place
            "dict[str, object]", request_view.get("metadata") or {}
        )
        _apply_failure_metadata(
            existing_metadata,
            {
                **_routed_metadata_fallback(request_fields),
                **_proxy_stamped_request_fields(request_fields, request_route),
                **_metadata,
            },
        )

        if "litellm_params" not in request_data:
            request_data["litellm_params"] = {}

        existing_litellm_params: Final = _str_keyed_fields(request_data.get("litellm_params"))
        existing_litellm_metadata: Final = _str_keyed_fields(existing_litellm_params.get("metadata"))

        # Preserve tags from existing metadata
        if existing_litellm_metadata.get("tags"):
            existing_metadata["tags"] = existing_litellm_metadata.get("tags")

        # Other failure callbacks consume the full verdict list. Mirror it into
        # a plain bucket so this copy never acquires custom billing provenance.
        request_data.update(
            _failure_guardrail_metadata_update(existing_metadata, _str_keyed_fields(fields.get("litellm_metadata")))
        )

        request_data["litellm_params"]["proxy_server_request"] = (
            request_data.get("proxy_server_request") or existing_litellm_params.get("proxy_server_request") or {}
        )
        request_data["litellm_params"]["metadata"] = _with_guardrail_information(  # rebind-ok: persist billed entries
            {
                **_str_keyed_fields(existing_metadata),
                **_redaction_opt_in_lifted_from_litellm_metadata(
                    _str_keyed_fields(fields.get("litellm_metadata")), caller_set_headers="headers" in existing_metadata
                ),
            },
            billable_entries,
        )
        request_data["litellm_params"].update(
            _billed_litellm_metadata_update(
                _str_keyed_fields(fields.get("litellm_params")).get("litellm_metadata"), billable_entries
            )
        )

        # Preserve model name and custom_llm_provider
        if "model" not in request_data:
            request_data["model"] = existing_litellm_params.get("model") or request_data.get("model", "")
        if "custom_llm_provider" not in request_data:
            request_data["custom_llm_provider"] = existing_litellm_params.get(
                "custom_llm_provider"
            ) or request_data.get("custom_llm_provider", "")

        # Propagate standard_logging_object and litellm_trace_id from the Logging
        # instance so the failure row carries the same trace_id Langfuse received.
        _litellm_logging_obj: Final = request_view.get("litellm_logging_obj")
        if _litellm_logging_obj is not None:
            if not request_data.get("standard_logging_object"):
                request_data["standard_logging_object"] = getattr(_litellm_logging_obj, "model_call_details", {}).get(
                    "standard_logging_object"
                )
            if request_data.get("litellm_trace_id") is None:
                request_data["litellm_trace_id"] = getattr(_litellm_logging_obj, "litellm_trace_id", None)

        actual_start_time: Final = failure_spend_start_time(request_data)  # pyright: ignore[reportUnknownArgumentType]  # untyped legacy request dict

        # A stream that broke mid-flight still billed the provider for the
        # chunks already delivered. ``post_call_failure_hook`` lifts that
        # recovered cost onto request_data (the usage rides along in
        # ``combined_usage_object`` for the token columns), so attribute the
        # real partial spend to this failure row instead of zero.
        recovered_response_cost: Final = failure_row_response_cost(request_view, billable_entries=billable_entries)

        failure_snapshot_with_late_guardrails: Final = _failure_spend_snapshot(
            request_data.get("standard_logging_object"),
            billable_entries,
        )

        await self._write_failure_spend_rows(
            completed_cost=completed_cost,
            request_tags=_get_request_tags_for_cost_tracking(
                cast(  # cast-ok: ProxyLogging lifts its built failure payload onto the request
                    StandardLoggingPayload | None, request_data.get("standard_logging_object")
                ),
                existing_metadata,
            ),
            user_api_key_dict=user_api_key_dict,
            original_exception=original_exception,
            start_time=actual_start_time,
            finished_at=finished_at,
            spend_rows=tuple(
                _failure_row_with_customer_surcharge(row_cost, row_kwargs)
                for row_cost, row_kwargs in _failure_spend_rows(
                    cast("Mapping[str, object]", request_data),  # cast-ok: request dict, copied per row below
                    recovered_response_cost,
                    failure_snapshot_with_late_guardrails,
                    self._deployment_lookup,
                )
            ),
        )

    async def _write_failure_spend_rows(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        original_exception: Exception,
        start_time: datetime,
        spend_rows: Sequence[tuple[float, Mapping[str, object]]],
        completed_cost: bool = False,
        request_tags: list[str] | None = None,
        finished_at: datetime | None = None,
    ) -> None:
        """One spend row (and one key/team/user spend deduction) per ``(response_cost, kwargs)`` pair, then the
        live spend counters raised by every charged row that cost something. A completed cost settles through the
        success path's write, which raises the counters against the kept reservation. ``finished_at`` is when the
        request failed, so a tag created while this accounting runs is not charged."""
        failed_at: Final = finished_at or datetime.now(timezone.utc)
        exclude_user_spend: Final = excludes_team_spend_from_user(user_api_key_dict.team_id)
        if completed_cost:
            for row_cost, row_kwargs in spend_rows:
                from litellm.proxy.proxy_server import increment_spend_counters, proxy_logging_obj

                await _update_database_and_spend_counters(
                    proxy_logging_obj=proxy_logging_obj,
                    spend_writer=self._spend_writer(),
                    increment_spend_counters=increment_spend_counters,
                    user_api_key=LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict),
                    response_cost=row_cost,
                    user_id=user_api_key_dict.user_id,
                    end_user_id=None if litellm.disable_end_user_cost_tracking else user_api_key_dict.end_user_id,
                    team_id=user_api_key_dict.team_id,
                    org_id=user_api_key_dict.org_id,
                    project_id=user_api_key_dict.project_id,
                    committed_spend_scope=_committed_spend_scope(user_api_key_dict),
                    kwargs=dict(row_kwargs),
                    completion_response=original_exception,
                    start_time=start_time,
                    end_time=failed_at,
                    budget_reservation=user_api_key_dict.budget_reservation,
                    request_tags=await tags_counting_spend(request_tags, failed_at),
                    model_access_groups=debitable_model_access_groups(
                        attributed=get_request_model_access_groups(row_kwargs),
                        served_model_id=model_id
                        if isinstance(
                            model_id := _str_keyed_fields(row_kwargs.get("standard_logging_object")).get("model_id"),
                            str,
                        )
                        else None,
                        router=get_llm_router(),
                    ),
                    exclude_user_spend=exclude_user_spend,
                )
            return

        token: Final = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict)
        end_user_id: Final = None if litellm.disable_end_user_cost_tracking else user_api_key_dict.end_user_id
        from litellm.proxy.proxy_server import customer_accounting_counters

        customer_counters: Final = (
            await customer_accounting_counters(
                customer_hierarchy_ids_from_request(spend_rows[0][1]),
                customer_budget_scopes_from_request(spend_rows[0][1]),
                started_at=start_time,
            )
            if any(cost > 0 for cost, _ in spend_rows)
            else ()
        )
        accounting_rows: Final = tuple((cost, dict(row)) for cost, row in spend_rows)
        charged: Final = [
            await self._spend_writer().update_database(
                token=token,
                response_cost=row_cost,
                user_id=user_api_key_dict.user_id,
                end_user_id=end_user_id,
                team_id=user_api_key_dict.team_id,
                kwargs=row_kwargs,
                completion_response=original_exception,
                start_time=start_time,
                end_time=failed_at.astimezone().replace(tzinfo=None),  # naive local, like the row's start time
                org_id=user_api_key_dict.org_id,
                project_id=user_api_key_dict.project_id,
                exclude_user_spend=exclude_user_spend,
                **_customer_counter_options(customer_counters),
            )
            for row_cost, row_kwargs in accounting_rows
        ]
        counted_rows: Final = tuple(
            row for row, row_charged in zip(accounting_rows, charged, strict=True) if row_charged and row[0] > 0
        )
        if counted_rows and not ProxyUpdateSpend.disable_spend_updates():
            await self._increment_failure_spend_counters(
                user_api_key_dict, token, end_user_id, counted_rows, start_time, customer_counters, failed_at
            )

    async def _increment_failure_spend_counters(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        token: str | None,
        end_user_id: str | None,
        counted_rows: Sequence[tuple[float, Mapping[str, object]]],
        start_time: datetime,
        customer_counters: "Sequence[BudgetCounter]" = (),
        finished_at: datetime | None = None,
    ) -> None:
        """The counters the success path raises for the same spend, sent before the client sees the error. A
        counter store slower than ``failure_counter_wait_seconds`` finishes them in the background instead of
        holding the error back. The reservation was already released, so every counter takes the full row cost.
        """
        increment: Final = asyncio.create_task(
            self._raise_failure_spend_counters(
                user_api_key_dict, token, end_user_id, counted_rows, start_time, customer_counters, finished_at
            )
        )
        self._pending_increments.add(increment)
        increment.add_done_callback(self._pending_increments.discard)
        finished, _ = await asyncio.wait((increment,), timeout=self._failure_counter_wait_seconds)
        if not finished:
            verbose_proxy_logger.warning(
                "Spend counters for failure spend rows took over %ss, finishing them in the background",
                self._failure_counter_wait_seconds,
            )

    async def _raise_failure_spend_counters(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        token: str | None,
        end_user_id: str | None,
        counted_rows: Sequence[tuple[float, Mapping[str, object]]],
        start_time: datetime,
        customer_counters: "Sequence[BudgetCounter]" = (),
        finished_at: datetime | None = None,
    ) -> None:
        for row_cost, row_kwargs in counted_rows:
            await self._raise_row_spend_counters(
                user_api_key_dict, token, end_user_id, row_cost, row_kwargs, start_time, customer_counters, finished_at
            )
        await flush_post_call_redis_batches()

    async def _raise_row_spend_counters(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        token: str | None,
        end_user_id: str | None,
        row_cost: float,
        row_kwargs: Mapping[str, object],
        start_time: datetime,
        customer_counters: "Sequence[BudgetCounter]" = (),
        finished_at: datetime | None = None,
    ) -> None:
        standard_logging_object: Final = row_kwargs.get("standard_logging_object")
        sl_object: Final = (
            cast("StandardLoggingPayload", standard_logging_object)  # cast-ok: the failure snapshot dict
            if isinstance(standard_logging_object, dict)
            else None
        )
        metadata: Final = _str_keyed_fields(_str_keyed_fields(row_kwargs.get("litellm_params")).get("metadata"))
        served_model_id: Final = _str_keyed_fields(metadata.get("model_info")).get("id") or _str_keyed_fields(
            standard_logging_object
        ).get("model_id")
        try:
            await self._spend_counters()(
                token=token,
                team_id=user_api_key_dict.team_id,
                user_id=user_api_key_dict.user_id,
                response_cost=row_cost,
                org_id=user_api_key_dict.org_id,
                end_user_id=end_user_id,
                tags=await tags_counting_spend(
                    _get_request_tags_for_cost_tracking(sl_object=sl_object, metadata=dict(metadata)),
                    finished_at or datetime.now(timezone.utc),
                ),
                request_started_at=start_time,
                model_access_groups=debitable_model_access_groups(
                    attributed=get_request_model_access_groups(row_kwargs),
                    served_model_id=served_model_id if isinstance(served_model_id, str) else None,
                    router=get_llm_router(),
                ),
                project_id=user_api_key_dict.project_id,
                committed_spend_scope=_committed_spend_scope(user_api_key_dict),
                exclude_user_spend=excludes_team_spend_from_user(user_api_key_dict.team_id),
                **_customer_counter_options(customer_counters),
                **_ledger_counter_options(row_kwargs.get(ACCOUNTING_LEDGER_KWARG)),
            )
        except Exception:  # noqa: BLE001  # one row's counter failure must not keep the other rows' counters from landing
            verbose_proxy_logger.exception("Failed to raise spend counters for a failure spend row")

    async def _PROXY_track_cost_callback(
        self,
        kwargs,  # kwargs to completion
        completion_response: (litellm.ModelResponse | object | None),  # response from completion
        start_time: datetime | None = None,
        end_time: datetime | None = None,  # start/end time for completion
    ) -> None:
        from litellm.proxy.proxy_server import (
            increment_spend_counters,
            proxy_logging_obj,
            update_cache,
        )

        accounting: Final = (
            _batch_accounting_for(_BATCH_CALLBACK_FIELDS.validate_python(kwargs).get("litellm_call_id"))
            if _BATCH_ACCOUNTING.get() is not None
            else None
        )
        verbose_proxy_logger.debug("INSIDE _PROXY_track_cost_callback")
        try:
            verbose_proxy_logger.debug(
                "kwargs stream: %s + complete streaming response: %s",
                kwargs.get("stream", None),
                kwargs.get("complete_streaming_response", None),
            )
            parent_otel_span: Final = get_parent_otel_span_from_kwargs(kwargs=kwargs)
            litellm_params: Final = kwargs.get("litellm_params", {}) or {}
            end_user_id: Final = get_end_user_id_for_cost_tracking(litellm_params)
            metadata = get_litellm_metadata_from_kwargs(kwargs=kwargs)
            # Only fetch key details when user_id wasn't already populated (e.g. direct MCP REST calls).
            # Avoids a cache/DB lookup on every normal LLM request.
            if metadata.get("user_api_key") and not metadata.get("user_api_key_user_id"):
                metadata = await ProxyDBLogger._enrich_failure_metadata_with_key_info(  # rebind-ok: enriched metadata replaces the original
                    metadata=metadata,
                    resolve_missing_key_identity=str(kwargs.get("call_type")) not in _CAPTURED_IDENTITY_CALL_TYPES,
                )
                _write_spend_metadata_to_kwargs(kwargs=kwargs, metadata=metadata)
            budget_reservation: Final = _get_budget_reservation_from_metadata(metadata=metadata)
            if accounting is not None and (budget_reservation is not None or litellm.apply_search_free_tier):
                accounting.write_started = True
            if defers_batch_cost(kwargs, completion_response):
                verbose_proxy_logger.debug("Cost tracking deferred for a batch whose cost is not final yet")
                await _release_budget_reservation(budget_reservation=budget_reservation)
                return
            user_id: Final = cast(str | None, metadata.get("user_api_key_user_id", None))
            team_id: Final = cast(str | None, metadata.get("user_api_key_team_id", None))
            org_id: Final = cast(str | None, metadata.get("user_api_key_org_id", None))
            project_id: Final = (
                project_id_value
                if isinstance(project_id_value := metadata.get("user_api_key_project_id"), str)
                else None
            )
            callback_metadata: Final = _BATCH_CALLBACK_FIELDS.validate_python(metadata)
            exclude_user_spend: Final = excludes_logged_team_spend_from_user(
                team_id, callback_metadata.get("user_api_key_team_from_mcp_header")
            )
            key_alias: Final = cast(str | None, metadata.get("user_api_key_alias", None))
            end_user_max_budget: Final = metadata.get("user_api_end_user_max_budget", None)
            sl_object: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object", None)
            raw_cost: Final = _str_keyed_fields(
                sl_object if sl_object is not None else kwargs  # pyright: ignore[reportUnknownArgumentType]  # untyped success-callback payload
            ).get("response_cost")
            priced_cost: Final = finite_cost(raw_cost)
            allowance_adjusted_cost: Final = (
                await apply_search_free_tier(
                    kwargs=kwargs,  # pyright: ignore[reportUnknownArgumentType]  # untyped success-callback payload
                    sl_object=sl_object,  # pyright: ignore[reportUnknownArgumentType]  # payload carries untyped lists
                    response_cost=priced_cost,
                    completion_response=completion_response,
                    counter=proxy_logging_obj.internal_usage_cache.dual_cache.redis_cache,
                    now=datetime.now(timezone.utc),
                )
                if litellm.apply_search_free_tier
                and sl_object is not None
                and priced_cost is not None
                and not sl_object.get("cost_finalized", False)
                else priced_cost
            )
            margin_payload: Final = cast(StandardLoggingPayload | None, sl_object)  # cast-ok: callback payload contract
            response_cost: Final = apply_callback_customer_cost_margin(
                margin_payload,
                allowance_adjusted_cost,
                request_customer_cost_margin(callback_metadata),
            )
            tags: Final = _get_request_tags_for_cost_tracking(
                sl_object=sl_object,
                metadata=metadata,
            )
            counted_tags: Final = await tags_counting_spend(tags, end_time)
            model_access_groups: Final = debitable_model_access_groups(
                attributed=get_request_model_access_groups(kwargs),
                served_model_id=sl_object.get("model_id") if sl_object is not None else None,
                router=get_llm_router(),
            )

            if response_cost is not None:
                user_api_key: Final = metadata.get("user_api_key", None)
                verbose_proxy_logger.debug(
                    "user_api_key %s, user_id %s, team_id %s, end_user_id %s",
                    user_api_key,
                    user_id,
                    team_id,
                    end_user_id,
                )
                call_type: str | None = kwargs.get("call_type")
                if _should_track_cost_callback(
                    user_api_key=user_api_key,
                    user_id=user_id,
                    team_id=team_id,
                    end_user_id=end_user_id,
                    call_type=call_type,
                    agent_id=metadata.get("billing_agent_id") or metadata.get("agent_id"),
                    app_id=_tracked_app_id(
                        metadata,  # pyright: ignore[reportUnknownArgumentType]  # validated legacy callback metadata
                    ),
                ):
                    ## UPDATE DATABASE
                    charged_cost: Final = await _charge_request_cost(
                        partial(
                            _update_database_and_spend_counters,
                            proxy_logging_obj=proxy_logging_obj,
                            increment_spend_counters=increment_spend_counters,
                            user_api_key=user_api_key,
                            user_id=user_id,
                            end_user_id=end_user_id,
                            team_id=team_id,
                            org_id=org_id,
                            completion_response=completion_response,
                            start_time=start_time,
                            end_time=end_time,
                            request_tags=counted_tags,
                            model_access_groups=model_access_groups,
                            project_id=project_id,
                            exclude_user_spend=exclude_user_spend,
                        ),
                        kwargs=kwargs,
                        response_cost=response_cost,
                        budget_reservation=budget_reservation,
                    )
                    if charged_cost is None:
                        return

                    # update cache (fire-and-forget for backward compat:
                    # cached object fields, soft budget alerts, etc.)
                    asyncio.create_task(
                        update_cache(
                            token=user_api_key,
                            user_id=user_id,
                            end_user_id=end_user_id,
                            response_cost=charged_cost,
                            team_id=team_id,
                            parent_otel_span=parent_otel_span,
                            tags=counted_tags,
                            exclude_user_spend=exclude_user_spend,
                        )
                    )

                    await proxy_logging_obj.slack_alerting_instance.customer_spend_alert(
                        token=user_api_key,
                        key_alias=key_alias,
                        end_user_id=end_user_id,
                        response_cost=charged_cost,
                        max_budget=end_user_max_budget,
                    )
                elif budget_reservation is not None:
                    await _release_budget_reservation(budget_reservation=budget_reservation)
            else:
                if _is_unbilled_interaction_response(completion_response):
                    if BACKGROUND_INTERACTION_COST_POLLING_ENABLED and _is_unbilled_in_progress_interaction(
                        completion_response
                    ):
                        verbose_proxy_logger.debug(
                            "Cost tracking deferred for in-progress background interaction; "
                            "the budget reservation stays open until the poll task logs the final usage"
                        )
                        return
                    await _release_budget_reservation(budget_reservation=budget_reservation)
                    verbose_proxy_logger.debug(
                        "Released the budget reservation for an interaction create with no usage "
                        "that no poll task will settle"
                    )
                    return
                await _release_budget_reservation(budget_reservation=budget_reservation)
                # Non-model call types (health checks, afile_delete) have no model or standard_logging_object.
                # Use .get() for "stream" to avoid KeyError on health checks.
                if sl_object is None and (
                    not kwargs.get("model") or kwargs.get("call_type") in _PAYLOADLESS_CALL_TYPES
                ):
                    verbose_proxy_logger.warning(
                        "Cost tracking - skipping, no standard_logging_object for call_type=%s",
                        kwargs.get("call_type", "unknown"),
                    )
                    return
                if kwargs.get("stream") is not True or (
                    kwargs.get("stream") is True and "complete_streaming_response" in kwargs
                ):
                    if sl_object is not None:
                        cost_tracking_failure_debug_info: dict | str = (
                            sl_object["response_cost_failure_debug_info"]
                            or "response_cost_failure_debug_info is None in standard_logging_object"
                        )
                    else:
                        cost_tracking_failure_debug_info = "standard_logging_object not found"
                    model = kwargs.get("model")
                    raise Exception(
                        f"Cost tracking failed for model={model}.\nDebug info - {cost_tracking_failure_debug_info}\nAdd custom pricing - https://docs.litellm.ai/docs/proxy/custom_pricing"
                    )
        except Exception as e:
            if accounting is not None:
                accounting.failed = True
            failing_model: Final = kwargs.get("model", "")
            failing_call_type: Final = kwargs.get("call_type", "")
            error_msg: Final = (
                f"Error in tracking cost callback - {e}\n Traceback:{traceback.format_exc()}\n"
                f" Args to _PROXY_track_cost_callback\n model: {failing_model}\n call_type: {failing_call_type}\n"
            )
            failing_litellm_params: Final = kwargs.get("litellm_params") or {}
            verbose_proxy_logger.debug(
                "Cost tracking callback failed for model=%s call_type=%s;"
                " chosen_metadata keys=%s litellm_metadata keys=%s old_metadata keys=%s",
                failing_model,
                failing_call_type,
                _metadata_keys(get_litellm_metadata_from_kwargs(kwargs=kwargs)),
                _metadata_keys(failing_litellm_params.get("litellm_metadata")),
                _metadata_keys(failing_litellm_params.get("metadata")),
            )
            asyncio.create_task(
                proxy_logging_obj.failed_tracking_alert(
                    error_message=error_msg,
                    failing_model=failing_model,
                )
            )

            spend_log_error("Error in tracking cost callback - %s", str(e), exc=e)

    @staticmethod
    async def _enrich_failure_metadata_unless_db_stalled(
        metadata: dict[str, object], original_exception: Exception, resolve_missing_key_identity: bool = True
    ) -> dict[str, object]:
        if isinstance(original_exception, DBLookupDeadlineExceeded):
            return metadata
        return await ProxyDBLogger._enrich_failure_metadata_with_key_info(
            metadata=metadata, resolve_missing_key_identity=resolve_missing_key_identity
        )

    @staticmethod
    async def _enrich_failure_metadata_with_key_info(metadata: dict, resolve_missing_key_identity: bool = True) -> dict:
        """
        Enriches failure spend log metadata by looking up the key object (and team object)
        from cache/DB when key fields are missing.

        This handles two scenarios:
        1. Auth errors (401): UserAPIKeyAuth is created with only api_key set, all other
           fields are null. We look up the full key object to fill in alias, user_id,
           team_id, etc.
        2. Post-auth failures (provider errors, rate limits): key fields are populated
           but team_alias is missing because LiteLLM_VerificationTokenView SQL view
           doesn't include it. We look up the team object to fill in team_alias.

        Scenario 1 reads the key's identity as it stands right now, so it is only correct
        for a log emitted within the request it describes. Callers that log after a delay,
        against an identity captured earlier, pass resolve_missing_key_identity=False and
        keep their own user_id, team_id and org_id.
        """
        api_key_hash: Final = metadata.get("user_api_key")
        if not api_key_hash:
            return metadata

        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        key_hash_text: Final = api_key_hash if isinstance(api_key_hash, str) else None
        is_jwt_session: Final = key_hash_text is not None and key_hash_text.startswith(f"{JWT_SESSION_KEY_PREFIX}-")

        # Step 1: If key fields are missing, look up the full key object
        if resolve_missing_key_identity and not is_jwt_session and metadata.get("user_api_key_alias") is None:
            try:
                key_obj: Final = await get_key_object(
                    hashed_token=api_key_hash,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    proxy_logging_obj=proxy_logging_obj,
                    check_cache_only=_key_recently_missing_from_db(
                        key_hash_text,
                        DEFAULT_IN_MEMORY_TTL
                        if user_api_key_cache.default_in_memory_ttl is None
                        else user_api_key_cache.default_in_memory_ttl,
                    ),
                )
                if metadata.get("user_api_key_alias") is None:
                    metadata["user_api_key_alias"] = key_obj.key_alias
                if metadata.get("user_api_key_user_id") is None:
                    metadata["user_api_key_user_id"] = key_obj.user_id
                if metadata.get("user_api_key_team_id") is None:
                    metadata["user_api_key_team_id"] = key_obj.team_id
                if metadata.get("user_api_key_org_id") is None:
                    metadata["user_api_key_org_id"] = key_obj.org_id
                if metadata.get("user_api_key_project_id") is None:
                    metadata["user_api_key_project_id"] = key_obj.project_id
            except Exception as e:
                if isinstance(e, ProxyException) and e.type == ProxyErrorTypes.token_not_found_in_db:
                    _remember_key_missing_from_db(key_hash_text, user_api_key_cache.max_size_in_memory)
                verbose_proxy_logger.debug(
                    "Failed to enrich failure metadata with key info for api_key=%s",
                    api_key_hash,
                )

        # Step 2: If team_id is known but team_alias is missing, look up the team object
        team_id: Final = metadata.get("user_api_key_team_id")
        if team_id and metadata.get("user_api_key_team_alias") is None:
            try:
                team_obj: Final = await get_team_object(
                    team_id=team_id,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    proxy_logging_obj=proxy_logging_obj,
                    for_auth=True,
                )
                if team_obj.team_alias is not None:
                    metadata["user_api_key_team_alias"] = team_obj.team_alias
            except Exception:
                verbose_proxy_logger.debug(
                    "Failed to enrich failure metadata with team_alias for team_id=%s",
                    team_id,
                )
        return metadata

    @staticmethod
    def _should_track_errors_in_db():
        """
        Returns True if errors should be tracked in the database

        By default, errors are tracked in the database

        If users want to disable error tracking, they can set the disable_error_logs flag in the general_settings
        """
        if _general_setting_enabled("disable_error_logs"):
            return False
        return

    @staticmethod
    def _skips_pre_routing_rejections() -> bool:
        """``general_settings.disable_pre_routing_error_logs`` keeps requests the proxy rejected before
        selecting a deployment out of the spend logs, so a client retrying a bad key or an exhausted
        budget cannot flood ``LiteLLM_SpendLogs`` with zero-spend rows."""
        return _general_setting_enabled("disable_pre_routing_error_logs")


def _general_setting_enabled(name: str) -> bool:
    from litellm.proxy.proxy_server import general_settings

    return name in general_settings and general_settings[name] is True


ProxyDBLogger: Final = _ProxyDBLogger

FailureBilling: TypeAlias = Callable[[UserAPIKeyAuth, Exception, dict[str, object]], Awaitable[None]]


async def bill_failure_on_spend_logs(
    user_api_key_dict: UserAPIKeyAuth,
    exception: Exception,
    request_data: dict[str, object],  # mutable-ok: the spend loggers stamp the failure row on the request dict
) -> None:
    from litellm.proxy.hooks.rust_spend_logger import bill_failure_in_rust

    for callback in litellm.callbacks:
        if isinstance(callback, _ProxyDBLogger):
            await callback.async_post_call_failure_hook(
                request_data=request_data, original_exception=exception, user_api_key_dict=user_api_key_dict
            )
    await bill_failure_in_rust(user_api_key_dict, exception, request_data)


class HealthProbeFailureBiller(CustomLogger):
    def __init__(self, bill: FailureBilling = bill_failure_on_spend_logs) -> None:
        super().__init__()
        self._bill: Final = bill

    async def async_log_failure_event(
        self, kwargs: ObjectMapping, response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        exception: Final = kwargs.get("exception")
        if not isinstance(exception, Exception) or not _is_billed_health_probe_failure(kwargs):
            return
        await self._bill(
            UserAPIKeyAuth.get_litellm_internal_health_check_user_api_key_auth(),
            exception,
            _health_probe_failure_request(kwargs),
        )


_REQUEST_DATA: Final = TypeAdapter(dict[str, object])


def is_pre_routing_rejection(exception: Exception, request_data: Mapping[str, object]) -> bool:
    """The pipeline sets up the logging object only after auth, body parsing and model resolution succeed, and
    before guardrails or routing run. ``ProxyLogging._handle_logging_proxy_only_error`` marks a failure that
    arrives without one with the ``REJECTED_BEFORE_REQUEST_SETUP`` sentinel, so that request never had a provider
    considered. An unknown model is the one later rejection that still never reached a provider.
    """
    return request_data.get(REJECTED_BEFORE_REQUEST_SETUP_KEY) is REJECTED_BEFORE_REQUEST_SETUP or isinstance(
        exception, ProxyModelNotFoundError
    )


def _write_spend_metadata_to_kwargs(kwargs: dict, metadata: Mapping[str, object]) -> None:
    patch = {k: v for k, v in metadata.items() if (k.startswith("user_api_key") or k == "tags") and v is not None}
    if not patch:
        return

    litellm_params: Final = kwargs.setdefault("litellm_params", {})
    for bucket_name in ("litellm_metadata", "metadata"):
        bucket = litellm_params.get(bucket_name)
        if isinstance(bucket, dict):
            for key, value in patch.items():
                if bucket.get(key) is None:
                    bucket[key] = value


async def run_spend_event(line: bytes) -> None:
    await ProxyDBLogger().run_spend_event(line)


def _is_unbilled_interaction_response(completion_response: object) -> bool:
    from litellm.interactions.background_cost_polling import missing_usage_is_expected
    from litellm.types.interactions import InteractionsAPIResponse

    if not isinstance(completion_response, InteractionsAPIResponse):
        return False
    return completion_response.usage is None and missing_usage_is_expected(completion_response)


def _is_unbilled_in_progress_interaction(completion_response: object) -> bool:
    from litellm.interactions.background_cost_polling import is_pollable_background_interaction
    from litellm.types.interactions import InteractionsAPIResponse

    if not isinstance(completion_response, InteractionsAPIResponse):
        return False
    return completion_response.usage is None and is_pollable_background_interaction(completion_response)


def _tracked_app_id(metadata: object) -> str | None:
    value: Final = _str_keyed_fields(metadata).get("user_api_key_app_id")
    return value if isinstance(value, str) and value else None


def _should_track_cost_callback(
    user_api_key: str | None,
    user_id: str | None,
    team_id: str | None,
    end_user_id: str | None,
    call_type: str | None = None,
    agent_id: str | None = None,
    app_id: str | None = None,
) -> bool:
    """
    Determine if the cost callback should be tracked based on the kwargs

    Pass-through endpoints can be configured with ``auth=false``, which leaves
    the request with no key/user/team/end-user to attribute spend to. Those
    requests still forward real provider traffic that operators expect to see
    in request/usage logs, so they are tracked even when unauthenticated.
    The same reasoning applies to a completed managed batch's cost event
    (see _UNATTRIBUTED_TRACKABLE_CALL_TYPES).
    """

    # don't run track cost callback if user opted into disabling spend
    if ProxyUpdateSpend.disable_spend_updates() is True:
        return False

    if (
        agent_id is not None
        or app_id is not None
        or user_api_key is not None
        or user_id is not None
        or team_id is not None
        or end_user_id is not None
    ):
        return True
    return call_type in _UNATTRIBUTED_TRACKABLE_CALL_TYPES


def _metadata_keys(metadata: object) -> tuple[str, ...]:
    if not isinstance(metadata, Mapping):
        return ()
    return tuple(sorted(str(key) for key in metadata))


def _get_budget_reservation_from_metadata(metadata: Mapping[str, object]) -> dict[str, object] | None:
    return budget_reservation_from_metadata(metadata)


def _get_request_tags_for_cost_tracking(
    sl_object: StandardLoggingPayload | None,
    metadata: Mapping[str, object],
) -> list[str] | None:
    if sl_object is not None:
        request_tags: Final = sl_object.get("request_tags", None)
        if isinstance(request_tags, list):
            return request_tags

    metadata_tags: Final = metadata.get("tags", None)
    if isinstance(metadata_tags, list):
        return metadata_tags

    return None


class _LedgerCounterOptions(TypedDict):
    windows_from_ledger: ReadOnly[NotRequired[bool]]


def _ledger_counter_options(ledger: object) -> _LedgerCounterOptions:
    return {"windows_from_ledger": True} if ledger is True else {}


class _CustomerHierarchyOptions(TypedDict):
    customer_hierarchy: ReadOnly[NotRequired[object]]


def _customer_hierarchy_options(
    ledger: _LedgerCounterOptions, metadata: Mapping[str, object]
) -> _CustomerHierarchyOptions:
    """With the ledger the Rust counter step settles the customer hierarchy itself, in the same step."""
    return {"customer_hierarchy": metadata.get("user_api_key_customer_hierarchy")} if ledger else {}


class _ChargeSpend(Protocol):
    async def __call__(
        self,
        *,
        kwargs: dict[str, object],  # mutable-ok: update_database takes the logging kwargs dict itself
        response_cost: float,
        budget_reservation: dict[str, object] | None,  # mutable-ok: reconcile stamps the shared reservation dict
    ) -> bool: ...


async def _charge_request_cost(
    charge_spend: _ChargeSpend,
    kwargs: dict[str, object],  # mutable-ok: the first charge passes the caller's logging kwargs dict on unchanged
    response_cost: float,
    budget_reservation: dict[str, object] | None,  # mutable-ok: reconcile stamps the shared reservation dict
) -> float | None:
    """What the request charged, since a poll of a job an earlier poll charged still pays for its own guardrails."""
    if await charge_spend(kwargs=kwargs, response_cost=response_cost, budget_reservation=budget_reservation):
        return response_cost
    standard_logging_payload: Final = kwargs.get("standard_logging_object")
    cost_after_job: Final = repeat_poll_cost(kwargs.get("call_type"), response_cost, standard_logging_payload)
    if cost_after_job <= 0:
        return None
    charged: Final = await charge_spend(
        kwargs={
            **kwargs,
            "response_cost": cost_after_job,
            **(
                {
                    "standard_logging_object": {
                        **_OBJECT_MAPPING.validate_python(standard_logging_payload),
                        "response_cost": cost_after_job,
                    }
                }
                if isinstance(standard_logging_payload, Mapping)
                else {}
            ),
        },
        response_cost=cost_after_job,
        budget_reservation=None,
    )
    return cost_after_job if charged else None


class _IncrementSpendCounters(Protocol):
    """The ``increment_spend_counters`` coroutine :func:`_update_database_and_spend_counters` awaits."""

    async def __call__(
        self,
        token: str | None,
        team_id: str | None,
        user_id: str | None,
        response_cost: float | None,
        org_id: str | None = None,
        budget_reservation: dict[str, object] | None = None,
        end_user_id: str | None = None,
        tags: list[str] | None = None,
        request_started_at: datetime | None = None,
        model_access_groups: Sequence[str] | None = None,
        project_id: str | None = None,
        committed_spend_scope: EntitySpendCounterKeys | None = None,
        windows_from_ledger: bool = False,
        customer_counters: "Sequence[BudgetCounter]" = (),
        customer_hierarchy: object = None,
        exclude_user_spend: bool = False,
    ) -> None: ...


async def _committed_spend_scope_of_row(
    kwargs: Mapping[str, object],
    response_cost: float,
    token: str | None,
    team_id: str | None,
    user_id: str | None,
    org_id: str | None,
    end_user_id: str | None,
    exclude_user_spend: bool,
) -> EntitySpendCounterKeys:
    metadata: Final = _OBJECT_MAPPING.validate_python(get_litellm_metadata_from_kwargs(kwargs=dict(kwargs)))
    carried: Final = committed_budget_spend_of_row(
        metadata, _OBJECT_MAPPING.validate_python(kwargs.get("litellm_params") or {})
    )
    if carried is not None:
        return carried.counter_keys
    if response_cost <= 0 or not committed_spend_tracked():
        return EntitySpendCounterKeys()
    from litellm.proxy.proxy_server import spend_counter_store

    return await warm_committed_counter_keys(
        spend_counter_store,
        EntitySpendCounterKeys.of(
            token=token,
            team_id=team_id,
            user_id=None if exclude_user_spend else user_id,
            org_id=org_id,
            end_user_id=end_user_id,
        ),
    )


async def _update_database_and_spend_counters(
    proxy_logging_obj: "ProxyLogging",
    increment_spend_counters: _IncrementSpendCounters,
    user_api_key: str | None,
    user_id: str | None,
    end_user_id: str | None,
    team_id: str | None,
    org_id: str | None,
    kwargs: dict[str, object],
    completion_response: object,
    start_time: datetime | None,
    end_time: datetime | None,
    response_cost: float,
    budget_reservation: dict[str, object] | None,
    request_tags: list[str] | None = None,
    model_access_groups: Sequence[str] | None = None,
    project_id: str | None = None,
    spend_writer: DBSpendUpdateWriter | None = None,
    committed_spend_scope: EntitySpendCounterKeys | None = None,
    exclude_user_spend: bool = False,
) -> bool:
    """The reservation is reconciled before the spend is persisted, from its own read. One spend counter batch then
    spans the database write and the counter update, so the post-call counters are read with a single MGET after the
    write and their increments leave in a single pipeline."""
    from litellm.proxy.proxy_server import customer_accounting_counters, spend_counter_store
    from litellm.proxy.spend_tracking.budget_reservation import get_reserved_counter_keys

    request_fields: Final = _OBJECT_MAPPING.validate_python(kwargs)
    customer_counters: Final = (
        await customer_accounting_counters(
            customer_hierarchy_ids_from_request(request_fields),
            customer_budget_scopes_from_request(request_fields),
            started_at=start_time,
        )
        if response_cost
        else ()
    )
    if budget_reservation is not None:
        await _reconcile_budget_reservation_before_db_update(
            budget_reservation=budget_reservation, response_cost=response_cost
        )
    counter_keys: Final = (
        frozenset(counter.counter_key for counter in customer_counters)
        | frozenset(get_reserved_counter_keys(budget_reservation=budget_reservation))
        | post_call_counter_keys(
            token=user_api_key,
            team_id=team_id,
            user_id=user_id,
            org_id=org_id,
            end_user_id=end_user_id,
            tags=request_tags,
            model_access_groups=model_access_groups,
            project_id=project_id,
        )
    )
    with spend_counter_batch_scope(spend_counter_store, counter_keys=counter_keys):
        return await _update_database_and_spend_counters_in_batch(
            proxy_logging_obj=proxy_logging_obj,
            spend_writer=spend_writer,
            increment_spend_counters=increment_spend_counters,
            user_api_key=user_api_key,
            user_id=user_id,
            end_user_id=end_user_id,
            team_id=team_id,
            org_id=org_id,
            kwargs=kwargs,
            completion_response=completion_response,
            start_time=start_time,
            end_time=end_time,
            response_cost=response_cost,
            budget_reservation=budget_reservation,
            request_tags=request_tags,
            model_access_groups=model_access_groups,
            project_id=project_id,
            committed_spend_scope=committed_spend_scope,
            customer_counters=customer_counters,
            exclude_user_spend=exclude_user_spend,
        )


async def _update_database_and_spend_counters_in_batch(
    proxy_logging_obj: "ProxyLogging",
    increment_spend_counters: _IncrementSpendCounters,
    user_api_key: str | None,
    user_id: str | None,
    end_user_id: str | None,
    team_id: str | None,
    org_id: str | None,
    kwargs: dict[str, object],
    completion_response: object,
    start_time: datetime | None,
    end_time: datetime | None,
    response_cost: float,
    budget_reservation: dict[str, object] | None,
    request_tags: list[str] | None,
    model_access_groups: Sequence[str] | None,
    project_id: str | None,
    spend_writer: DBSpendUpdateWriter | None = None,
    committed_spend_scope: EntitySpendCounterKeys | None = None,
    customer_counters: "Sequence[BudgetCounter]" = (),
    exclude_user_spend: bool = False,
) -> bool:
    try:
        writer: Final = spend_writer if spend_writer is not None else proxy_logging_obj.db_spend_update_writer
        accounting: Final = (
            _batch_accounting_for(_BATCH_CALLBACK_FIELDS.validate_python(kwargs).get("litellm_call_id"))
            if _BATCH_ACCOUNTING.get() is not None
            else None
        )
        if accounting is not None:
            accounting.write_started = True
        charged: Final = await writer.update_database(
            token=user_api_key,
            response_cost=response_cost,
            user_id=user_id,
            end_user_id=end_user_id,
            team_id=team_id,
            kwargs=kwargs,
            completion_response=completion_response,
            start_time=start_time,
            end_time=end_time,
            org_id=org_id,
            project_id=project_id,
            exclude_user_spend=exclude_user_spend,
            **_customer_counter_options(customer_counters),
        )
    except Exception:
        if budget_reservation is not None:
            try:
                await _release_budget_reservation(budget_reservation=budget_reservation)
            except Exception:
                verbose_proxy_logger.exception("Failed to release budget reservation after database update failed")
                try:
                    await _invalidate_budget_reservation_counters(budget_reservation=budget_reservation)
                except Exception:
                    verbose_proxy_logger.exception(
                        "Failed to invalidate budget reservation counters after release failed"
                    )
        raise
    if not charged:
        await _release_budget_reservation(budget_reservation=budget_reservation)
        return False

    from litellm.proxy.proxy_server import spend_counter_store

    try:
        ledger_options: Final = _ledger_counter_options(
            _BATCH_CALLBACK_FIELDS.validate_python(kwargs).get(ACCOUNTING_LEDGER_KWARG)
        )
        metadata: Final = _OBJECT_MAPPING.validate_python(get_litellm_metadata_from_kwargs(kwargs=kwargs))
        if not ledger_options:
            await settle_customer_spend(metadata, response_cost, spend_counter_store)
        await increment_spend_counters(
            token=user_api_key,
            team_id=team_id,
            user_id=user_id,
            response_cost=response_cost,
            org_id=org_id,
            budget_reservation=budget_reservation,
            end_user_id=end_user_id,
            tags=request_tags,
            request_started_at=start_time,
            model_access_groups=model_access_groups,
            project_id=project_id,
            committed_spend_scope=(
                committed_spend_scope
                if committed_spend_scope is not None
                else await _committed_spend_scope_of_row(
                    kwargs=kwargs,
                    response_cost=response_cost,
                    token=user_api_key,
                    team_id=team_id,
                    user_id=user_id,
                    org_id=org_id,
                    end_user_id=end_user_id,
                    exclude_user_spend=exclude_user_spend,
                )
            ),
            exclude_user_spend=exclude_user_spend,
            **ledger_options,
            **_customer_counter_options(customer_counters),
            **_customer_hierarchy_options(ledger_options, metadata),
        )
    except Exception:
        if budget_reservation is not None:
            try:
                await _invalidate_budget_reservation_counters(budget_reservation=budget_reservation)
            except Exception:
                verbose_proxy_logger.exception(
                    "Failed to invalidate budget reservation counters after spend counter update failed"
                )
            finally:
                budget_reservation["finalized"] = True
        raise
    return True


async def _reconcile_budget_reservation_before_db_update(
    budget_reservation: dict,  # mutable-ok: reconcile_budget_reservation stamps applied_adjustment on the caller's shared reservation dict
    response_cost: float,
) -> None:
    """Reseeds the reserved counters that were flushed since reservation; the adjustments themselves are written by ``increment_spend_counters`` in the same pipeline as its increments, or by
    the release / invalidation that runs when the spend write fails."""
    from litellm.proxy.spend_tracking.budget_reservation import reconcile_budget_reservation

    try:
        _ = await reconcile_budget_reservation(
            budget_reservation=budget_reservation, actual_cost=response_cost, finalize=False, apply_consistent=False
        )
    except Exception:  # noqa: BLE001  # a failed reconcile must not block the spend write; the counters are dropped instead
        verbose_proxy_logger.warning(
            "Failed to reconcile budget reservation before persisting spend; invalidating reserved counters"
        )
        try:
            await _invalidate_budget_reservation_counters(budget_reservation=budget_reservation)
        except Exception:  # noqa: BLE001  # nothing left to try; the finalized stamp below keeps it from being reprocessed
            verbose_proxy_logger.exception(
                "Failed to invalidate budget reservation counters after pre-persist reconcile failed"
            )
        finally:
            budget_reservation["finalized"] = True  # rebind-ok: stamps the caller's shared dict for the counter update


async def _release_budget_reservation(budget_reservation: dict[str, object] | None) -> None:
    if budget_reservation is None:
        return

    from litellm.proxy.spend_tracking.budget_reservation import (
        release_budget_reservation,
    )

    await release_budget_reservation(
        budget_reservation=budget_reservation,
    )


async def _invalidate_budget_reservation_counters(
    budget_reservation: dict[str, object] | None,
) -> None:
    if budget_reservation is None:
        return

    from litellm.proxy.spend_tracking.budget_reservation import (
        invalidate_budget_reservation_counters,
    )

    await invalidate_budget_reservation_counters(
        budget_reservation=budget_reservation,
    )
