import asyncio
import contextlib
import copy
import hashlib
import inspect
import json
import math
import os
import re
import smtplib
import ssl
import sys
import threading
import time
import traceback
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from collections.abc import Set as AbstractSet
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formatdate
from functools import partial, reduce
from itertools import accumulate, chain, takewhile
from operator import attrgetter
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Generic,
    Literal,
    NoReturn,
    Optional,
    Protocol,
    TypeAlias,
    TypeVar,
    Union,
    cast,
    overload,
    runtime_checkable,
)

import anyio
import httpx
from typing_extensions import Never, ReadOnly, TypedDict, Unpack

from litellm import _custom_logger_compatible_callbacks_literal
from litellm.constants import (
    CALLER_SESSION_ID_METADATA_KEY,
    DEFAULT_MODEL_CREATED_AT_TIME,
    FILE_USAGE_MAX_TRACKED_COUNTERS,
    IMAGE_CALL_TYPES,
    LITELLM_CONFIG_CACHE_TTL_SECONDS,
    LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED,
    LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL,
    MAX_TEAM_LIST_LIMIT,
    MESSAGE_THREAD_MAX_TRACKED_OWNERS,
    PROXY_REJECTED_BEFORE_ROUTING_KEY,
    REDACTED_BY_LITELLM,
    REDIS_SPEND_LOGS_BUFFER_DEQUEUE_COUNT,
    SENT_SESSION_ID_PARAM_KEY,
    SPEND_LOG_QUEUE_MAX_BYTES,
    SPEND_LOG_READ_STATEMENT_TIMEOUT_SECONDS,
    SPEND_LOG_WRITE_BATCH_MAX_BYTES,
    SPEND_LOG_WRITE_BATCH_MAX_ROWS,
    TEAM_DELETE_TRANSACTION_TIMEOUT_SECONDS,
    VLLM_CHOICE_FIELDS,
)
from litellm.cost.realtime.calculator import BaseTokenUsageProcessor
from litellm.cost.shared.model_resolution import (
    base_model_for_pricing,
    base_model_own_pricing_provider,
    base_model_pricing_provider,
)
from litellm.cost.shared.ptu import is_covered_by_ptu
from litellm.cost.shared.response_usage import served_service_tier
from litellm.decisions.call import log_caller_request
from litellm.integrations.otel.runtime import background_job_span, seed_request_identity, stamp_server_span_metadata
from litellm.litellm_core_utils.bug_report import (
    bug_report_notice,
    should_report_bug,
    strip_bug_report_notice,
)
from litellm.llms.gemini.empty_image_response import ImageRefusalError, UnservedImageError, is_answer_without_an_image
from litellm.proxy._types import (
    CommonProxyErrors,
    ProxyErrorTypes,
    ProxyException,
    SpendLogsMetadata,
    SpendLogsPayload,
)
from litellm.proxy.auth.auth_utils import (
    body_skips_comma_batch,
    carried_aws_fields,
    model_name_holds_a_newline,
    runs_as_comma_batch,
    unopted_aws_field_error,
)
from litellm.proxy.auth.password_policy import MIN_ALLOWED_LENGTH
from litellm.proxy.bug_report_config import build_proxy_bug_report
from litellm.proxy.common_utils.fips import fips_mode_active
from litellm.proxy.common_utils.hook_cache import HookCache
from litellm.proxy.common_utils.openai_error_payload import (
    attribute_of,
    callback_response_headers,
    error_status_code,
    litellm_call_id_headers,
    openai_shaped_proxy_exception,
    with_litellm_call_id,
)
from litellm.proxy.spend_tracking.spend_log_error_logger import spend_db_error
from litellm.responses.litellm_completion_transformation.compaction_items import messages_since_newest_compaction
from litellm.responses.mcp.parked_stream_dispatch import held_round_spend
from litellm.responses.streaming_iterator import (
    partial_responses_incomplete_event_on_disconnect,
    spawn_logging_task,
)
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.model_listing import ModelInfoResponse
from litellm.types.utils import (
    MCP_GUARDRAIL_CALL_TYPES,
    CallTypes,
    CallTypesLiteral,
    ModelInfo,
    Usage,
)

try:
    from litellm_enterprise.enterprise_callbacks.send_emails.base_email import (
        BaseEmailLogger,
    )
    from litellm_enterprise.enterprise_callbacks.send_emails.resend_email import (
        ResendEmailLogger,
    )
    from litellm_enterprise.enterprise_callbacks.send_emails.sendgrid_email import (
        SendGridEmailLogger,
    )
    from litellm_enterprise.enterprise_callbacks.send_emails.smtp_email import (
        SMTPEmailLogger,
    )
except ImportError:
    BaseEmailLogger = None
    SendGridEmailLogger = None
    SMTPEmailLogger = None
    ResendEmailLogger = None

try:
    import backoff
except ImportError:
    raise ImportError("backoff is not installed. Please install it via 'pip install backoff'")

from fastapi import HTTPException, status
from pydantic import BaseModel, TypeAdapter, ValidationError

import litellm
import litellm.litellm_core_utils
import litellm.litellm_core_utils.litellm_logging
from litellm import (
    ModelResponse,
    ModelResponseStream,
    Router,
)
from litellm._internal_context import is_tool_error_answered_to_model, service_target
from litellm._logging import redact_string, verbose_db_logger, verbose_proxy_logger
from litellm._service_logger import ServiceLogging, ServiceTypes
from litellm._uuid import uuid
from litellm.caching.caching import DualCache, RedisCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.cost.shared.guardrail_cost import is_str_keyed_dict, object_items, object_mapping
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.exceptions import (
    BlockedPiiEntityError,
    GuardrailRaisedException,
    MissingMessageRoleError,
    RejectedRequestError,
    SensitiveDataRouteException,
    UnresolvablePreviousResponseError,
)
from litellm.integrations.custom_guardrail import (
    MCP_SERVER_GUARDRAILS_KEY,
    CustomGuardrail,
    ModifyResponseException,
    is_guardrail_intervention,
    merged_guardrail_entries,
)
from litellm.integrations.custom_logger import (
    LITELLM_PACKAGES,
    NO_OP_STREAM_CHUNK_HOOK,
    CustomLogger,
    subclass_overrides_hook,
)
from litellm.integrations.custom_logger_v2.call import CallFacts
from litellm.integrations.custom_logger_v2.dispatcher import HookResult
from litellm.integrations.custom_logger_v2.enums import Field, Hook
from litellm.integrations.custom_logger_v2.field_sources import HookArgs, with_sources
from litellm.integrations.custom_logger_v2.legacy import (
    PROXY_REQUEST_KEYS,
    Admit,
    HookSubscribers,
    KwargsFields,
    adapter_for,
    hook_subscribers,
    kwargs_after,
    kwargs_patch,
    run_subscribers,
)
from litellm.integrations.custom_logger_v2.logger import CustomLoggerV2
from litellm.integrations.custom_logger_v2.outcomes import (
    MERGEABLE_FIELDS,
    Abort,
    InvalidPatchError,
    MergeField,
    Patch,
    PatchOp,
)
from litellm.integrations.custom_logger_v2.patches import LiveFields, apply_patch
from litellm.integrations.prometheus import PrometheusLogger
from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
from litellm.integrations.SlackAlerting.utils import add_langfuse_trace_id_to_alert
from litellm.litellm_core_utils import model_cost_table
from litellm.litellm_core_utils.api_route_to_call_types import get_call_types_for_route
from litellm.litellm_core_utils.core_helpers import (
    UPSTREAM_USAGE_COST,
    attribute_or_none,
    coerce_token_limit,
    get_or_create_metadata_bucket,
    has_attributes,
    independent_snapshot,
    int_of,
    is_expected_client_error,
    iter_items,
    json_contains,
    require_attributes,
    with_own_nested_containers,
)
from litellm.litellm_core_utils.deployment_pricing import pricing_models
from litellm.litellm_core_utils.duration_parser import get_budget_window_start
from litellm.litellm_core_utils.env_utils import get_env_float, get_env_int
from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
from litellm.litellm_core_utils.guardrail_token_map import token_maps_of
from litellm.litellm_core_utils.internal_call_metadata import is_background_response
from litellm.litellm_core_utils.litellm_logging import (
    BilledRoundsDispatch,
    Logging,
    SuccessLogRow,
    deployment_pricing_model_info,
    registered_model_info,
)
from litellm.litellm_core_utils.model_param_helper import ModelParamHelper
from litellm.litellm_core_utils.provider_affinity import sent_session_kwargs
from litellm.litellm_core_utils.redact_messages import (
    MESSAGE_REDACTION_ENABLE_HEADERS,
    TokenDataCheckedFields,
    drop_token_ids,
    is_redacted_no_log_call,
    redacted_standard_logging_payload,
    should_redact_message_logging,  # pyright: ignore[reportUnknownVariableType]  # takes an untyped dict
    without_hidden_token_data,
)
from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads
from litellm.litellm_core_utils.served_output_texts import (
    record_served_output_texts,
    served_stream_output_texts,
)
from litellm.litellm_core_utils.service_tier_utils import usage_with_service_tier
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.litellm_core_utils.token_counter import offload_token_count, usage_tokenizer_model
from litellm.litellm_core_utils.total_deadline import TotalTimeoutExpired
from litellm.llms import load_guardrail_translation_mappings
from litellm.llms.base_llm.guardrail_translation.utils import stream_item_field, stream_item_items
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.custom_httpx.stream_close import aclose_if_supported
from litellm.proxy._types import (
    CLAUDE_CODE_GATEWAY_PREFIX,
    AlertType,
    CallInfo,
    Litellm_EntityType,
    SpecialModelNames,
    UserAPIKeyAuth,
)
from litellm.proxy.agent_endpoints.auth.agent_access_groups import CeilingResolver, resolve_agent_access_group_ceiling
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.common_utils.callback_utils import add_guardrail_to_applied_guardrails_header
from litellm.proxy.common_utils.config_sync_pubsub import publish_config_param_change
from litellm.proxy.common_utils.timezone_utils import get_budget_reset_settings
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.db import tool_registry_writer
from litellm.proxy.db.column_types import conform_spend_log_columns
from litellm.proxy.db.create_views import (
    create_missing_views,
    create_view_tolerating_race,
    should_create_missing_views,
)
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.db_spend_update_writer import (
    DBSpendUpdateWriter,
    _is_settle_once_cost_row,  # pyright: ignore[reportPrivateUsage]  # mirror the legacy writer's settlement policy
    legacy_cost_receipt,
)
from litellm.proxy.db.db_transaction_queue.redis_update_buffer import RedisUpdateBuffer
from litellm.proxy.db.db_url_settings import (
    DatabaseURLSettings,
    add_missing_query_params,
    token_refresh_params_from_url,
)
from litellm.proxy.db.exception_handler import (
    PrismaDBExceptionHandler,
    call_with_db_reconnect_retry,
    db_write_never_sent,
)
from litellm.proxy.db.health_check_latest import (
    LatestHealthCheckRow,
    fetch_latest_health_checks,
    fetch_latest_health_checks_for_models,
)
from litellm.proxy.db.log_db_metrics import (  # noqa: F401, RUF100  # legacy module exports
    _is_exception_related_to_db,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    is_exception_related_to_db,
    log_db_metrics,
)
from litellm.proxy.db.pgbouncer import database_url_is_pooled
from litellm.proxy.db.prisma_client import (
    PrismaWrapper,
    parse_iam_endpoint_from_url,
)
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
from litellm.proxy.db.rust_spend_log_writer import (
    dequeue_from_rust,
    enqueue_in_rust,
    flush_in_rust,
    rust_spend_log_queue_size,
    rust_spend_log_writer,
)
from litellm.proxy.db.spend_log_batching import (
    spend_log_queue_within_budget,
    spend_log_row_bytes,
    spend_log_write_batches,
)
from litellm.proxy.db.token_auth import (
    DatabaseTokenAuth,
    mint_database_token,
    resolve_database_token_auth,
)
from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import (
    A2A_CALL_TYPES,
    UnifiedLLMGuardrails,
    resolve_endpoint_translation,
)
from litellm.proxy.guardrails.latency_added import GuardrailRun
from litellm.proxy.hooks import PROXY_HOOKS, get_proxy_hook
from litellm.proxy.hooks.cache_control_check import (  # noqa: F401, RUF100  # legacy module exports
    PROXY_CacheControlCheck,
    _PROXY_CacheControlCheck,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
)
from litellm.proxy.hooks.parallel_request_limiter import (  # noqa: F401, RUF100  # legacy module exports
    PROXY_MaxParallelRequestsHandler,
    _PROXY_MaxParallelRequestsHandler,  # pyright: ignore[reportPrivateUsage]  # backwards-compatible package export
)
from litellm.proxy.hooks.parallel_request_limiter_v3 import (  # noqa: F401, RUF100  # legacy module exports
    ParallelRequestLimiterHook,
    PROXY_MaxParallelRequestsHandler_v3,  # pyright: ignore[reportUnusedImport]  # backwards-compatible package export
    ResponsesWebSocketClose,
    _PROXY_MaxParallelRequestsHandler_v3,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
)
from litellm.proxy.hooks.parallel_request_limiter_v3 import (
    enforce_mcp_server_rate_limits as _enforce_mcp_server_rate_limits,
)
from litellm.proxy.hooks.parallel_request_limiter_v3_native import (
    ParallelRequestLimiterNativeLogger,
    PreCallAuthScope,
    native_parallel_request_limiter,
)
from litellm.proxy.hooks.sensitive_data_routing import (  # noqa: F401, RUF100  # legacy module exports
    PROXY_SensitiveDataRoutingHandler,
    _PROXY_SensitiveDataRoutingHandler,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
)
from litellm.proxy.litellm_pre_call_utils import (
    LiteLLMProxyRequestSetup,
    add_guardrails_from_auth_metadata,
    normalized_metadata_slot,
)
from litellm.proxy.management_helpers.key_settings_audit import with_settings_updated_at
from litellm.proxy.policy_engine.pipeline_executor import (
    PipelineExecutor,
    pipeline_step_is_detect_only,
    recorded_guardrail_information,
)
from litellm.proxy.policy_engine.policy_registry import get_policy_registry
from litellm.proxy.policy_engine.policy_resolver import PolicyResolver
from litellm.proxy.spend_tracking.session_spend_total import SessionSpendTotals
from litellm.proxy.v2_proxy_fields import (
    DERIVED_POST_CALL_FAILURE_PROXY_FIELDS,
    DERIVED_POST_CALL_SUCCESS_FIELDS,
    DERIVED_RESPONSE_HEADERS_FIELDS,
    PRE_CALL_SOURCES,
    post_call_facts,
    proxy_call_facts,
)
from litellm.redis.stores.connection import connect
from litellm.redis.stores.transaction_buffer import TransactionBufferStore
from litellm.repositories.budget_repository import BudgetRepository
from litellm.repositories.config_repository import ConfigRepository
from litellm.repositories.end_user_repository import EndUserRepository
from litellm.repositories.spend_log_insert import RejectedSpendLogRow
from litellm.repositories.spend_logs_repository import SpendLogsRepository
from litellm.repositories.table_repositories import (
    HealthCheckRepository,
    UserNotificationsRepository,
)
from litellm.repositories.team_repository import TeamRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import (
    VerificationTokenRepository,
)
from litellm.router_attempt import for_requested_model
from litellm.secret_managers.main import str_to_bool
from litellm.types.integrations.slack_alerting import DEFAULT_ALERT_TYPES
from litellm.types.llms.openai import ResponseIncompleteEvent, ResponsesAPIResponse
from litellm.types.mcp import (
    MCPDuringCallResponseObject,
    MCPPreCallRequestObject,
    MCPPreCallResponseObject,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from litellm.types.proxy.policy_engine.pipeline_types import PipelineExecutionResult
from litellm.types.utils import LLMResponseTypes, LoggedLiteLLMParams
from litellm.utils import (
    add_configured_callback_to_specific_event,
    get_base_model_from_metadata,
    looks_up_model_info_at_runtime,
    without_huggingface_tokenizer_downloads,
)

if TYPE_CHECKING:
    from mcp.types import CallToolResult
    from opentelemetry.trace import Span as _Span
    from prisma import models as prisma_models
    from prisma.client import TransactionManager
    from prisma.errors import UniqueViolationError
    from prisma.types import HttpConfig, LiteLLM_VerificationTokenInclude

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
    from litellm.models.team import LiteLLM_TeamTableCachedObj
    from litellm.models.verification_token import LiteLLM_VerificationToken
    from litellm.proxy.auth.model_checks import AvailableModels
    from litellm.proxy.db.autorouter_session_rollup import AutoRouterTurnTransaction, UnwrittenTurns
    from litellm.proxy.db.baseline_accounting import BaselineAccountingRecord
    from litellm.proxy.db.model_usage_rollup import ModelUsageTransaction
    from litellm.proxy.db.spend_log_tool_index import ToolUsageTransaction
    from litellm.repositories.prisma_protocols import TableActions
    from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolParam
    from litellm.types.mcp_server.mcp_server_manager import MCPServer
    from litellm.types.proxy.policy_engine.pipeline_types import GuardrailPipeline, PipelineStep

    Span = _Span
else:
    Span = Any

_T = TypeVar("_T")


class _DualCacheGetKwargs(TypedDict, total=False, extra_items=object):
    parent_otel_span: ReadOnly[Span | None]


class _ExpiresSlot(Protocol):
    expires: datetime | str | None


def _expires_slots(rows: Sequence[object] | None) -> Iterator[_ExpiresSlot]:
    if rows is not None and len(rows) > 0:
        return (require_attributes(row, _ExpiresSlot, "expires") for row in rows)
    return iter(())


_ROOTED_STREAM_LOGGING_TASKS: Final[set[asyncio.Task[object]]] = set()  # mutable-ok: strong refs keep tasks alive
_DETACHED_FAILURE_REPORTS: Final[set[asyncio.Future[HTTPException | None]]] = set()  # mutable-ok: strong refs
_MAX_BACKGROUND_SERVED_OUTPUT_REBUILDS: Final = 64
_VIEW_SETUP_POLL_INTERVAL_SECONDS: Final = 5.0
_VIEW_SETUP_DEADLINE_SECONDS: Final = 15 * 60.0
_VIEW_SETUP_GATE_TABLE: Final = '"LiteLLM_SpendLogs"'
_VIEW_SETUP_GATE_PROBE_ROWS: Final = TypeAdapter(tuple[Mapping[str, bool], ...])
_DELEGATED_ATTRIBUTE: Final = TypeAdapter(object)
_DECODED_JSON: Final = TypeAdapter(object)

_KeyRow: TypeAlias = "LiteLLM_VerificationToken | prisma_models.LiteLLM_VerificationToken"
_ViewSetupOutcome: TypeAlias = Literal["ready", "timed_out"]
_ViewSetupAttempt: TypeAlias = Literal["ready", "table_missing"] | Exception


class _EndUserBatchTable(Protocol):
    def upsert(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> None: ...


class _EndUserSpendBatch(Protocol):
    @property
    def litellm_endusertable(self) -> _EndUserBatchTable: ...


class _BatchUpdateTable(Protocol):
    def update(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> None: ...


class _UpdateManyBatch(Protocol):
    @property
    def litellm_verificationtoken(self) -> _BatchUpdateTable: ...

    @property
    def litellm_usertable(self) -> _EndUserBatchTable: ...

    @property
    def litellm_endusertable(self) -> _EndUserBatchTable: ...

    @property
    def litellm_budgettable(self) -> _EndUserBatchTable: ...

    @property
    def litellm_teamtable(self) -> _EndUserBatchTable: ...

    async def commit(self) -> None: ...


def _update_many_batch(db: PrismaWrapper | RoutingPrismaWrapper) -> _UpdateManyBatch:
    return db.batch_()


def query_raw_rows(
    db: PrismaWrapper | RoutingPrismaWrapper, query: str, *args: object
) -> Awaitable[Sequence[Mapping[str, object]]]:
    return db.query_raw(query, *args)


class _EndUserSpendTransaction(Protocol):
    def batch_(self) -> contextlib.AbstractAsyncContextManager[_EndUserSpendBatch]: ...


def _end_user_spend_transaction(
    db: PrismaWrapper | RoutingPrismaWrapper, timeout: timedelta
) -> contextlib.AbstractAsyncContextManager[_EndUserSpendTransaction]:
    return db.tx(timeout=timeout)


unified_guardrail: Final = UnifiedLLMGuardrails()

NON_OPENAI_STREAM_GUARDRAIL_TRANSLATION_CALL_TYPES: "frozenset[CallTypes]" = frozenset(
    {CallTypes.anthropic_messages, CallTypes.asend_message, CallTypes.send_message}
)


def print_verbose(print_statement: object):
    """
    Prints the given `print_statement` to the console if `litellm.set_verbose` is True.
    Also logs the `print_statement` at the debug level using `verbose_proxy_logger`.

    :param print_statement: The statement to be printed and logged.
    :type print_statement: Any
    """
    import traceback

    verbose_proxy_logger.debug("%s\n%s", print_statement, traceback.format_exc())
    if litellm.set_verbose:
        print(f"LiteLLM Proxy: {redact_string(str(print_statement))}")  # noqa: T201


def _get_email_logger_class():
    """
    Determine which email logger class to use based on environment variables.
    Priority: SendGrid > Resend > SMTP > BaseEmailLogger (fallback)

    Returns:
        The email logger class to use, or None if BaseEmailLogger is not available
    """
    if BaseEmailLogger is None:
        return None

    # Check for SendGrid API key
    if SendGridEmailLogger is not None and os.getenv("SENDGRID_API_KEY"):
        return SendGridEmailLogger

    # Check for Resend API key
    if ResendEmailLogger is not None and os.getenv("RESEND_API_KEY"):
        return ResendEmailLogger

    # Check for SMTP configuration
    if SMTPEmailLogger is not None and os.getenv("SMTP_HOST"):
        return SMTPEmailLogger

    # Fallback to BaseEmailLogger (though it won't actually send emails)
    return BaseEmailLogger


class InternalUsageCache:
    def __init__(self, dual_cache: DualCache):
        self.dual_cache: DualCache = dual_cache

    async def async_get_cache(
        self,
        key: str,
        litellm_parent_otel_span: Span | None,
        local_only: bool = False,
        **kwargs: object,
    ) -> Any:
        return await self.dual_cache.async_get_cache(
            key=key,
            local_only=local_only,
            parent_otel_span=litellm_parent_otel_span,
            **kwargs,
        )

    async def async_set_cache(
        self,
        key: str,
        value: object,
        litellm_parent_otel_span: Span | None,
        local_only: bool = False,
        **kwargs: object,
    ) -> None:
        return await self.dual_cache.async_set_cache(
            key=key,
            value=value,
            local_only=local_only,
            litellm_parent_otel_span=litellm_parent_otel_span,
            **kwargs,
        )

    async def async_batch_set_cache(
        self,
        cache_list: list[tuple[str, object]],
        litellm_parent_otel_span: Span | None,
        local_only: bool = False,
        **kwargs: object,
    ) -> None:
        return await self.dual_cache.async_set_cache_pipeline(
            cache_list=cache_list,
            local_only=local_only,
            litellm_parent_otel_span=litellm_parent_otel_span,
            **kwargs,
        )

    async def async_batch_get_cache(
        self,
        keys: Sequence[str | None],
        parent_otel_span: Span | None = None,
        local_only: bool = False,
    ):
        return await self.dual_cache.async_batch_get_cache(
            keys=list(keys),
            parent_otel_span=parent_otel_span,
            local_only=local_only,
        )

    async def async_increment_cache(
        self,
        key: str,
        value: float,
        litellm_parent_otel_span: Span | None,
        local_only: bool = False,
        **kwargs,
    ):
        return await self.dual_cache.async_increment_cache(
            key=key,
            value=value,
            local_only=local_only,
            parent_otel_span=litellm_parent_otel_span,
            **kwargs,
        )

    def set_cache(
        self,
        key: str,
        value: object,
        local_only: bool = False,
        **kwargs: object,
    ) -> None:
        return self.dual_cache.set_cache(
            key=key,
            value=value,
            local_only=local_only,
            **kwargs,
        )

    def get_cache(
        self,
        key: str,
        local_only: bool = False,
        **kwargs: Unpack[_DualCacheGetKwargs],
    ) -> object:
        return self.dual_cache.get_cache(
            key=key,
            local_only=local_only,
            **kwargs,
        )


### LOGGING ###

# Cache for inspect.signature checks — avoids repeated introspection per request
_CALLBACK_ACCEPTS_CALL_INFO: Final[dict[int, bool]] = {}


def _accepts_litellm_call_info(cb: CustomLogger) -> bool:
    key: Final = id(type(cb))
    if key not in _CALLBACK_ACCEPTS_CALL_INFO:
        sig: Final = inspect.signature(cb.async_post_call_response_headers_hook)
        _CALLBACK_ACCEPTS_CALL_INFO[key] = "litellm_call_info" in sig.parameters
    return _CALLBACK_ACCEPTS_CALL_INFO[key]


def _record_raising_guardrail(request_data: Mapping[str, object], callback: object) -> None:
    guardrail_name: Final[object] = getattr(callback, "guardrail_name", None)
    if isinstance(request_data, dict) and isinstance(guardrail_name, str):
        add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=guardrail_name)


class _UpstreamStreamBoundary(Generic[_T]):
    __slots__ = ("_source", "_upstream", "failure")

    def __init__(self, upstream: AsyncIterable[_T]) -> None:
        self._source: Final = upstream
        self._upstream: Final = upstream.__aiter__()
        self.failure: BaseException | None = None

    def __getattr__(self, name: str) -> object:
        return _DELEGATED_ATTRIBUTE.validate_python(getattr(self._source, name))

    def __aiter__(self) -> "_UpstreamStreamBoundary[_T]":
        return self

    async def __anext__(self) -> _T:
        try:
            return await self._upstream.__anext__()
        except StopAsyncIteration:
            raise
        except Exception as e:
            self.failure = e
            raise


@runtime_checkable
class _ClosableAsyncIterator(Protocol):
    def aclose(self) -> object: ...


class _StreamIteratorHook(Protocol[_T]):
    def __call__(self, *, response: AsyncIterator[_T]) -> AsyncIterator[_T]: ...


class BudgetAlertEmailer(Protocol):
    async def budget_alerts(
        self,
        type: Literal[
            "token_budget",
            "user_budget",
            "soft_budget",
            "max_budget_alert",
            "team_budget",
            "organization_budget",
            "proxy_budget",
            "projected_limit_exceeded",
            "project_budget",
        ],
        user_info: CallInfo,
    ) -> object: ...


def _is_client_error_exception(exc: Exception) -> bool:
    if isinstance(
        exc, (MissingMessageRoleError, UnresolvablePreviousResponseError, ImageRefusalError, UnservedImageError)
    ):
        return True
    if isinstance(exc, HTTPException):
        return exc.status_code < 500
    if isinstance(exc, ProxyException):
        return not (exc.code.isdigit() and int(exc.code) >= 500)
    if isinstance(exc, litellm.BudgetExceededError):
        return exc.status_code < 500
    return False


def _exception_changes_request_flow(exc: BaseException) -> bool:
    """
    True for guardrail exceptions the proxy turns into an alternate request flow
    (a reroute or a passthrough response) rather than a block. A pipeline step
    configured to block must honor that block, so these are surfaced as the
    generic pipeline block instead of being re-raised verbatim.
    """
    return isinstance(exc, (SensitiveDataRouteException, ModifyResponseException))


def _policy_state_metadata(data: Mapping[str, object]) -> Mapping[str, object]:
    """
    Return the metadata bucket the policy engine wrote its pipeline state into.

    The route decides the bucket (``litellm_metadata`` for ``/v1/messages``,
    responses, batches, files and bedrock, ``metadata`` everywhere else), and both
    buckets can be present at once because callers send their own provider-facing
    ``metadata`` (Claude Code sends ``metadata.user_id``) or their own
    ``litellm_metadata``. Pipeline slots are stripped from caller input before the
    policy engine runs, so whichever bucket carries them is the proxy's own write.
    """
    return next(
        (
            bucket
            for bucket in (data.get("metadata"), data.get("litellm_metadata"))
            if isinstance(bucket, dict)
            and ("_guardrail_pipelines" in bucket or "_pipeline_managed_guardrails" in bucket)
        ),
        {},
    )


def _policy_pipelines(data: Mapping[str, object]) -> tuple[tuple[str, "GuardrailPipeline"], ...]:
    pipelines: Final = _policy_state_metadata(data).get("_guardrail_pipelines")
    return (
        tuple(cast("Sequence[tuple[str, GuardrailPipeline]]", pipelines))  # cast-ok: the policy engine wrote the slot
        if pipelines
        else ()
    )


def _pipeline_steps(pipelines: Sequence[tuple[str, "GuardrailPipeline"]]) -> Iterator["PipelineStep"]:
    for _policy_name, pipeline in pipelines:
        yield from pipeline.steps


def _pipeline_step_guardrail_names(pipelines: Sequence[tuple[str, "GuardrailPipeline"]]) -> frozenset[str]:
    return frozenset(step.guardrail for step in _pipeline_steps(pipelines))


def _pipeline_step_streams_live(step: "PipelineStep") -> bool:
    """A detect-only step whose guardrail set ``streaming_buffer_until_moderated: false`` takes its verdict after
    the chunks reach the client. A guardrail that masks response content keeps buffering, since the client would
    already hold the unredacted stream, and a guardrail that is not loaded keeps buffering so the executor's
    not-found outcome settles the stream before release"""
    if not pipeline_step_is_detect_only(step):
        return False
    callback: Final = PipelineExecutor.find_guardrail_callback(step.guardrail)
    if callback is None or callback.mask_response_content:
        return False
    return not unified_guardrail.resolve_streaming_flag(callback, "streaming_buffer_until_moderated", True)


def _drop_stream_chunk_token_ids(chunk: object) -> None:
    for choice in stream_item_items(chunk, "choices"):
        drop_token_ids(choice)


def _drop_built_stream_token_ids(request_data: Mapping[str, object]) -> None:
    logging_obj: Final = request_data.get("litellm_logging_obj")
    if isinstance(logging_obj, Logging):
        logging_obj.drops_stream_token_ids = True


def _drop_token_ids_ahead_of_chunk_check(
    callback: CustomLogger, chunk: object, request_data: Mapping[str, object]
) -> object:
    if not _overrides_hook(callback, "async_post_call_streaming_hook"):
        return chunk
    kept: Final = _without_token_id_only_choices(chunk)
    _drop_stream_chunk_token_ids(chunk)
    _drop_built_stream_token_ids(request_data)
    return kept


_PLAIN_STREAM_FIELDS: Final = TypeAdapter(dict[str, object])
_REQUEST_FIELDS: Final = TypeAdapter(Mapping[str, object])
_GENERAL_SETTINGS: Final = TypeAdapter(Mapping[str, object])
_EMPTY_STREAM_VALUES: Final[tuple[object, ...]] = (None, "", [], {})


def _holds_stream_payload(value: object) -> bool:
    if isinstance(value, dict):
        nested: Final = _PLAIN_STREAM_FIELDS.validate_python(value).values()
        return any(item not in _EMPTY_STREAM_VALUES for item in nested)
    return value not in _EMPTY_STREAM_VALUES


def _choice_carries_only_token_ids(choice: object) -> bool:
    if stream_item_field(choice, "token_ids") is None or not isinstance(choice, BaseModel):
        return False
    fields: Final = _PLAIN_STREAM_FIELDS.validate_python(choice.model_dump())
    return not any(_holds_stream_payload(value) for key, value in fields.items() if key not in ("index", "token_ids"))


def _is_token_id_only_chunk(chunk: object) -> bool:
    choices: Final = stream_item_items(chunk, "choices")
    return bool(choices) and all(_choice_carries_only_token_ids(choice) for choice in choices)


def _survives_token_id_drop(choice: object) -> bool:
    return stream_item_field(choice, "index") == 0 or not _choice_carries_only_token_ids(choice)


def _without_token_id_only_choices(chunk: object) -> object:
    choices: Final = stream_item_items(chunk, "choices")
    kept: Final = [choice for choice in choices if _survives_token_id_drop(choice)] or list(choices[:1])
    if len(kept) == len(choices) or not isinstance(chunk, BaseModel):
        return chunk
    return chunk.model_copy(update={"choices": kept})


async def _without_token_id_only_chunks(response: AsyncIterable[object]) -> AsyncGenerator[object, None]:
    async for chunk in response:
        if _is_token_id_only_chunk(chunk):
            _drop_stream_chunk_token_ids(chunk)
            continue
        yield _without_token_id_only_choices(chunk)


def _is_messages_route(user_api_key_dict: UserAPIKeyAuth) -> bool:
    route: Final = user_api_key_dict.request_route
    call_types: Final = get_call_types_for_route(route.removeprefix(CLAUDE_CODE_GATEWAY_PREFIX)) if route else None
    return bool(call_types) and call_types[0] == CallTypes.anthropic_messages


class _ReadBytesTap(Generic[_T]):
    __slots__ = ("_source", "_upstream", "read")

    def __init__(self, upstream: AsyncIterable[_T]) -> None:
        self._source: Final = upstream
        self._upstream: Final = upstream.__aiter__()
        self.read: Final[list[bytes]] = []  # mutable-ok: appended while the stream is read

    def __getattr__(self, name: str) -> object:
        return _DELEGATED_ATTRIBUTE.validate_python(getattr(self._source, name))

    def __aiter__(self) -> "_ReadBytesTap[_T]":
        return self

    async def __anext__(self) -> _T:
        chunk: Final = await self._upstream.__anext__()
        if isinstance(chunk, bytes):
            self.read.append(chunk)
        return chunk

    async def aclose(self) -> None:
        await aclose_if_supported(self._source)


def _pipelines_stream_live(pipelines: Sequence[tuple[str, "GuardrailPipeline"]]) -> bool:
    return all(_pipeline_step_streams_live(step) for step in _pipeline_steps(pipelines))


def pipeline_managed_guardrail_names(
    data: Mapping[str, object], mode: Literal["pre_call", "post_call"]
) -> frozenset[str]:
    return _pipeline_step_guardrail_names(
        tuple((policy_name, pipeline) for policy_name, pipeline in _policy_pipelines(data) if pipeline.mode == mode)
    )


def _ran_or_runs_outside_pipelines(
    callback: CustomGuardrail | None,
    data: Mapping[str, object],
    pipeline_modes: frozenset[str],
) -> bool:
    return callback is not None and (
        callback.pre_call_hook_ran_or_raised(data)
        or callback.deployment_hook_ran(data)
        or any(
            callback._event_hook_is_event_type(hook)  # pyright: ignore[reportPrivateUsage]  # no public hook check
            for hook in GuardrailEventHooks
            if hook.value not in pipeline_modes
        )
    )


def _runs_only_in_pipelines(
    name: str, data: Mapping[str, object], pre_call: frozenset[str], post_call: frozenset[str]
) -> bool:
    return not _ran_or_runs_outside_pipelines(
        PipelineExecutor.find_guardrail_callback(name),
        data,
        frozenset(mode for mode, names in (("pre_call", pre_call), ("post_call", post_call)) if name in names),
    )


def _request_steps_that_have_not_run(data: Mapping[str, object]) -> frozenset[str]:
    """Pre_call policy pipeline steps a pipeline skipped, whose guardrail nothing else ran or runs for this request."""
    pre_call: Final = pipeline_managed_guardrail_names(data, "pre_call")
    return frozenset(name for name in pre_call if _runs_only_in_pipelines(name, data, pre_call, frozenset()))


def _steps_that_ran(result: PipelineExecutionResult) -> frozenset[str]:
    return frozenset(step.guardrail_name for step in result.step_results if step.outcome != "skip")


def _whole_response_log_waits_for_its_pipelines(data: Mapping[str, object], call_type: str) -> bool:
    """
    The success log is parked until the response hooks finish, and the headers are built
    after them. The LLM pass-through route builds its headers first, and the generateContent
    adapter logs its nested completion before the response hooks run.
    """
    logging_obj: Final = data.get("litellm_logging_obj")
    return (
        call_type not in (CallTypes.allm_passthrough_route.value, CallTypes.agenerate_content.value)
        and isinstance(logging_obj, Logging)
        and logging_obj.enqueue_deferred_logging is not None
    )


def _stream_log_waits_for_its_pipelines(data: Mapping[str, object]) -> bool:
    return getattr(data.get("litellm_logging_obj"), "_on_deferred_stream_complete", None) is not None


def _pipelines_settled_by(
    pipelines: Sequence[tuple[str, "GuardrailPipeline"]], index: int, result: PipelineExecutionResult
) -> Sequence[tuple[str, "GuardrailPipeline"]]:
    """This pipeline, plus every later response pipeline when its verdict ends the request before they run."""
    if result.terminal_action == "allow":
        return pipelines[index : index + 1]
    return (
        pipelines[index],
        *((policy_name, pipeline) for policy_name, pipeline in pipelines[index + 1 :] if pipeline.mode == "post_call"),
    )


def _steps_later_pipelines_still_run(
    pipelines: Sequence[tuple[str, "GuardrailPipeline"]], index: int, result: PipelineExecutionResult
) -> frozenset[str]:
    """The steps of the later response pipelines, which still run when this pipeline's verdict lets the request on."""
    if result.terminal_action != "allow":
        return frozenset()
    later: Final = tuple(
        (policy_name, pipeline) for policy_name, pipeline in pipelines[index + 1 :] if pipeline.mode == "post_call"
    )
    return _pipeline_step_guardrail_names(later)


def _drop_response_steps_that_did_not_run(
    data: dict[str, object],  # mutable-ok: the request's applied guardrails are trimmed in place
    pipelines: Sequence[tuple[str, "GuardrailPipeline"]],
    steps_to_keep: frozenset[str],
) -> None:
    """
    Drop from the applied guardrails the steps of these response pipelines outside ``steps_to_keep``,
    unless their guardrail also runs outside pipelines. Every step is named up front, so a
    log built before the pipeline finished, such as a cache hit's, still lists the steps
    that ran. The list is trimmed in place, since a route's logging object may hold a
    shallow copy of the metadata.
    """
    pre_call: Final = pipeline_managed_guardrail_names(data, "pre_call")
    post_call: Final = _pipeline_step_guardrail_names(pipelines)
    not_run: Final = frozenset(
        name for name in post_call - steps_to_keep if _runs_only_in_pipelines(name, data, pre_call, post_call)
    )
    if not not_run:
        return
    for bucket_key in ("metadata", "litellm_metadata"):
        _drop_applied_guardrails_in_place(data.get(bucket_key), not_run)


def _drop_applied_guardrails_in_place(bucket: object, names: frozenset[str]) -> None:
    if not isinstance(bucket, dict):
        return
    metadata: Final = cast("dict[str, object]", bucket)  # cast-ok: metadata buckets are str-keyed
    applied: Final = metadata.get("applied_guardrails")
    if not isinstance(applied, list):
        return
    entries: Final = cast("list[object]", applied)  # cast-ok: entries are only compared with names
    entries[:] = [name for name in entries if name not in names]
    if not entries:
        metadata.pop("applied_guardrails")


def _partition_post_call_callbacks() -> tuple[tuple[CustomGuardrail, ...], tuple[CustomLogger, ...]]:
    resolved: Final = tuple(
        litellm.litellm_core_utils.litellm_logging.get_custom_logger_compatible_class(
            cast(  # cast-ok: the resolver returns None for unknown names, filtered below
                _custom_logger_compatible_callbacks_literal, callback
            )
        )
        if isinstance(callback, str)
        else callback
        for callback in litellm.callbacks
    )
    present: Final = tuple(callback for callback in resolved if callback is not None)
    guardrails: Final = tuple(callback for callback in present if isinstance(callback, CustomGuardrail))
    others: Final = cast(  # cast-ok: mirrors the legacy loop, which treated every non-guardrail entry as a CustomLogger
        "tuple[CustomLogger, ...]",
        tuple(callback for callback in present if not isinstance(callback, CustomGuardrail)),
    )
    return (guardrails, others)


def _merge_pipeline_metadata_bucket(data: dict[str, object], bucket_key: str, modified_bucket_value: object) -> None:
    if not isinstance(modified_bucket_value, dict):
        return
    modified_bucket: Final = cast("dict[str, object]", modified_bucket_value)  # cast-ok: metadata buckets are str-keyed
    surviving_writes: Final = {key: value for key, value in modified_bucket.items() if key != "guardrails"}
    existing_bucket: Final = data.get(bucket_key)
    if isinstance(existing_bucket, dict):
        cast("dict[str, object]", existing_bucket).update(surviving_writes)  # cast-ok: metadata buckets are str-keyed
    else:
        data[bucket_key] = surviving_writes


def _merge_pipeline_metadata_writes(data: dict[str, object], modified_data: Mapping[str, object]) -> None:
    """
    Copy metadata-bucket writes from a pipeline's working copy back onto the request.

    Post_call pipelines run step hooks against a copied request dict so the payload
    already sent upstream stays untouched, but hooks record proxy-internal logging
    state in the metadata buckets (``applied_guardrails`` for response headers,
    ``standard_logging_guardrail_information`` for spend logs), and those writes
    must reach the request dict the proxy keeps reading after the pipeline returns.

    The ``guardrails`` key is the executor's per-step activation flag for
    ``should_run_guardrail``, not a hook write, so it stays in the working copy.
    """
    for bucket_key in ("metadata", "litellm_metadata"):
        _merge_pipeline_metadata_bucket(data, bucket_key, modified_data.get(bucket_key))


def _pipeline_step_supports_streaming(guardrail_name: str, translation: "BaseTranslation | None") -> bool:
    callback: Final = PipelineExecutor.find_guardrail_callback(guardrail_name)
    if callback is None:
        return False
    if PipelineExecutor.supports_unified_execution(callback):
        return True
    return (
        translation is not None
        and type(translation).assembles_streamed_response
        and PipelineExecutor.supports_streaming_execution(callback)
    )


def _post_call_pipelines(data: Mapping[str, object]) -> tuple[tuple[str, "GuardrailPipeline"], ...]:
    return tuple(
        (policy_name, pipeline) for policy_name, pipeline in _policy_pipelines(data) if pipeline.mode == "post_call"
    )


_PENDING_BACKGROUND_RESPONSE_STATUSES: Final = frozenset(("queued", "in_progress"))


def _is_pending_background_response(response: LLMResponseTypes) -> bool:
    return isinstance(response, ResponsesAPIResponse) and response.status in _PENDING_BACKGROUND_RESPONSE_STATUSES


def _guardrails_outside_pipeline(policy_name: str, pipeline: "GuardrailPipeline") -> frozenset[str]:
    resolved: Final = PolicyResolver.resolve_policy_guardrails(
        policy_name=policy_name, policies=get_policy_registry().get_all_policies()
    )
    return frozenset(resolved.guardrails) - frozenset(step.guardrail for step in pipeline.steps)


def _guardrails_run_standalone_pre_call(data: Mapping[str, object]) -> frozenset[str]:
    return frozenset(
        callback.guardrail_name
        for callback in litellm.callbacks
        if isinstance(callback, CustomGuardrail)
        and callback.guardrail_name is not None
        and callback.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call)
    )


def _without_names(
    bucket: dict[str, object],  # mutable-ok: the applied_* header slots live in the request-state dict hooks write
    slot: str,
    names: frozenset[str],
) -> None:
    claimed: Final = bucket.get(slot)
    if not isinstance(claimed, list):
        return
    remaining: Final = [name for name in claimed if name not in names]
    if remaining:
        bucket[slot] = remaining  # rebind-ok: the slot lives in the shared request-state dict, rewritten in place
    else:
        bucket.pop(slot)


def _withdraw_deferred_claims(
    data: dict[str, object],  # mutable-ok: same request-payload shape as post_call_success_hook's data
    deferred: Sequence[tuple[str, "GuardrailPipeline"]],
) -> None:
    outside_by_policy: Final = MappingProxyType(
        {policy_name: _guardrails_outside_pipeline(policy_name, pipeline) for policy_name, pipeline in deferred}
    )
    running_elsewhere: Final = pipeline_managed_guardrail_names(data, "pre_call").union(
        _guardrails_run_standalone_pre_call(data), *outside_by_policy.values()
    )
    withdrawn_policies: Final = frozenset(name for name, outside in outside_by_policy.items() if not outside)
    withdrawn_guardrails: Final = _pipeline_step_guardrail_names(deferred) - running_elsewhere
    _, bucket = get_or_create_metadata_bucket(data)
    _without_names(bucket, "applied_policies", withdrawn_policies)
    _without_names(bucket, "applied_guardrails", withdrawn_guardrails)
    sources: Final = bucket.get("policy_sources")
    if not isinstance(sources, dict):
        return
    remaining_sources: Final = {name: reason for name, reason in sources.items() if name not in withdrawn_policies}
    if remaining_sources:
        bucket["policy_sources"] = remaining_sources
    else:
        bucket.pop("policy_sources")


def _defer_post_call_pipelines(
    data: dict[str, object],  # mutable-ok: same request-payload shape as post_call_success_hook's data
    response: ResponsesAPIResponse,
) -> None:
    deferred: Final = _post_call_pipelines(data)
    if not deferred:
        return
    verbose_proxy_logger.debug(
        "Post_call guardrail pipelines wait for background response %s (status=%s) to be retrieved complete: %s",
        response.id,
        response.status,
        ", ".join(policy_name for policy_name, _pipeline in deferred),
    )
    tag_matched: Final = _tag_matched_deferrals(data, deferred)
    if tag_matched:
        verbose_proxy_logger.warning(
            "Policy engine: background response %s matched post_call policies through a request tag at submit; "
            "retrieval re-matches only the key, team, and model scopes, so a tag carried in the request body "
            "does not govern the completed response: %s",
            response.id,
            ", ".join(tag_matched),
        )
    body_selected: Final = _body_selected_deferrals(data, deferred)
    if body_selected:
        verbose_proxy_logger.warning(
            "Policy engine: background response %s matched post_call policies through the request body's policies "
            "list at submit; retrieval carries no request body, so those policies do not govern the completed "
            "response: %s",
            response.id,
            ", ".join(body_selected),
        )
    _withdraw_deferred_claims(data, deferred)


def _tag_matched_deferrals(
    data: Mapping[str, object], deferred: Sequence[tuple[str, "GuardrailPipeline"]]
) -> tuple[str, ...]:
    sources: Final = _policy_state_metadata(data).get("policy_sources")
    if not isinstance(sources, dict):
        return ()
    return tuple(
        policy_name
        for policy_name, _pipeline in deferred
        if policy_name in sources and "tag:" in str(sources[policy_name])
    )


def _body_selected_deferrals(
    data: Mapping[str, object], deferred: Sequence[tuple[str, "GuardrailPipeline"]]
) -> tuple[str, ...]:
    sources: Final = _policy_state_metadata(data).get("policy_sources")
    attributed: Final = frozenset(sources) if isinstance(sources, dict) else frozenset()
    return tuple(policy_name for policy_name, _pipeline in deferred if policy_name not in attributed)


def _pipeline_unsupported_streaming_guardrails(
    pipeline: "GuardrailPipeline", translation: "BaseTranslation | None"
) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            step.guardrail
            for step in pipeline.steps
            if not _pipeline_step_supports_streaming(step.guardrail, translation)
        )
    )


def _pipeline_is_streamable(
    policy_name: str, pipeline: "GuardrailPipeline", translation: "BaseTranslation | None"
) -> bool:
    unsupported: Final = _pipeline_unsupported_streaming_guardrails(pipeline, translation)
    if not unsupported:
        return True
    verbose_proxy_logger.warning(
        "Policy '%s' has post_call pipeline guardrails a streaming pipeline cannot run on this route yet; they "
        "need the unified apply_guardrail interface, or a post-call hook without a streaming iterator hook on a "
        "route whose translation assembles the streamed response. The stream skips the pipeline and its "
        "guardrails run on their own: %s",
        policy_name,
        ", ".join(unsupported),
    )
    return False


def _streaming_pipeline_translation(user_api_key_dict: UserAPIKeyAuth) -> "BaseTranslation | None":
    resolved: Final = resolve_endpoint_translation(user_api_key_dict, None)
    return None if resolved is None else resolved[1]


def stream_gated_guardrail_names(
    request_data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth
) -> frozenset[str]:
    translation: Final = _streaming_pipeline_translation(user_api_key_dict)
    if translation is None:
        return frozenset()
    return _pipeline_step_guardrail_names(
        tuple(
            (policy_name, pipeline)
            for policy_name, pipeline in _post_call_pipelines(request_data)
            if not _pipeline_unsupported_streaming_guardrails(pipeline, translation)
        )
    )


def _streamable_post_call_pipelines(
    request_data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth
) -> tuple[tuple[str, "GuardrailPipeline"], ...]:
    """
    The post_call pipelines a streaming response can be gated through.

    Streaming pipelines scan the buffered stream through the endpoint guardrail
    translation of the request route, so every step's guardrail needs either the
    unified apply_guardrail interface or, on a route whose translation assembles
    the streamed response, a post-call hook that is its only streaming path, and
    the route needs a translation. A pipeline that
    cannot be run that way yet is left out and its guardrails run on the stream
    on their own, the way they did before pipelines ran on streams at all, with
    a warning naming the pipeline.
    """
    post_call_pipelines: Final = _post_call_pipelines(request_data)
    if not post_call_pipelines:
        return ()
    translation: Final = _streaming_pipeline_translation(user_api_key_dict)
    if translation is None:
        verbose_proxy_logger.warning(
            "Policies with post_call guardrail pipelines cannot scan streaming responses on route %s yet "
            "(no endpoint guardrail translation); the stream skips the pipelines and their guardrails run "
            "on their own: %s",
            user_api_key_dict.request_route,
            ", ".join(policy_name for policy_name, _pipeline in post_call_pipelines),
        )
        return ()
    return tuple(
        (policy_name, pipeline)
        for policy_name, pipeline in post_call_pipelines
        if _pipeline_is_streamable(policy_name, pipeline, translation)
    )


def _prompt_block_text(block: object) -> str:
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return ""
    block_text: Final = block.get("text")
    return block_text if isinstance(block_text, str) else ""


def _system_prompt_text(system_input: object) -> str:
    if isinstance(system_input, str):
        return system_input
    if not isinstance(system_input, list):
        return ""
    return "".join(_prompt_block_text(block) for block in object_items(system_input))


_MAX_FORMATTED_TOOL_SCHEMA_DEPTH: Final = 32
_MAX_FORMATTED_TOOL_SCHEMA_CHARS: Final = 1_000_000
_CHARS_PER_ESTIMATED_TOKEN: Final = 4
_PROVIDER_REQUEST_TOOL_FIELDS: Final = ("tools", "toolConfig")


def count_request_input_tokens(
    model: str, request_input: object, system_input: object, tools: object = None, tool_choice: object = None
) -> int:
    if litellm.disable_token_counter is True:
        return 0
    system_text: Final = _system_prompt_text(system_input)
    system_tokens: Final = litellm.token_counter(model=model, text=system_text) if system_text else 0
    sent_tools: Final = (
        cast("list[ChatCompletionToolParam]", tools)  # cast-ok: token_counter reads each tool as a mapping
        if isinstance(tools, list) and tools
        else None
    )
    sent_text: Final = _text_only_input(request_input)
    if sent_text is not None and sent_tools is None:
        return system_tokens + litellm.token_counter(model=model, text=sent_text)
    tool_levels: Final = tuple((tool, _schema_levels(tool)) for tool in sent_tools or ())
    list_fits: Final = sum(_schema_text_chars(levels) for _, levels in tool_levels) <= _MAX_FORMATTED_TOOL_SCHEMA_CHARS
    formatted_tools: Final = [
        tool for tool, levels in tool_levels if list_fits and len(levels) <= _MAX_FORMATTED_TOOL_SCHEMA_DEPTH
    ] or None
    unformatted_tool_tokens: Final = (
        sum(
            _schema_text_chars(levels)
            for _, levels in tool_levels
            if not list_fits or len(levels) > _MAX_FORMATTED_TOOL_SCHEMA_DEPTH
        )
        // _CHARS_PER_ESTIMATED_TOKEN
    )
    sent_messages: Final = (
        [{"role": "user", "content": sent_text}] if sent_text is not None else list(object_items(request_input))
    )
    if not sent_messages and formatted_tools is None:
        return system_tokens + unformatted_tool_tokens
    return (
        system_tokens
        + unformatted_tool_tokens
        + litellm.token_counter(
            model=model,
            messages=cast("list[AllMessageValues]", sent_messages),  # cast-ok: dicts or Message objects
            tools=formatted_tools,
            tool_choice=None
            if formatted_tools is None
            else tool_choice
            if isinstance(tool_choice, str)
            else object_mapping(tool_choice),
            use_default_image_token_count=True,
        )
    )


def _schema_levels(schema: object) -> tuple[tuple[object, ...], ...]:
    """The values at each nesting level, stopping one level past the depth token_counter formats: it serializes a
    tool schema and indents it once per level, so a deeper or huge one is estimated from its text length instead."""
    return tuple(
        takewhile(bool, accumulate(range(_MAX_FORMATTED_TOOL_SCHEMA_DEPTH), _next_schema_level, initial=(schema,)))
    )


def _next_schema_level(level: tuple[object, ...], _depth: int) -> tuple[object, ...]:
    return tuple(chain.from_iterable(_schema_children(value) for value in level))


def _schema_children(value: object) -> Iterable[object]:
    return value.values() if isinstance(value, Mapping) else object_items(value)


def _schema_text_chars(levels: tuple[tuple[object, ...], ...]) -> int:
    return sum(_schema_value_chars(value) for value in chain.from_iterable(levels))


def _schema_value_chars(value: object) -> int:
    if isinstance(value, str):
        return 1 + len(value)
    if isinstance(value, Mapping):
        return 1 + sum(len(str(key)) for key in value)
    return 1 + len(str(value)) if isinstance(value, (int, float)) else 1


def _text_only_input(request_input: object) -> str | None:
    if isinstance(request_input, str):
        return request_input
    entries: Final = object_items(request_input)
    text_entries: Final = tuple(entry for entry in entries if isinstance(entry, str))
    return "".join(text_entries) if entries and len(text_entries) == len(entries) else None


def _estimate_dispatched_failure_usage(
    model: str, request_input: object, system_input: object, tools: object = None, tool_choice: object = None
) -> Usage | None:
    """A request that failed after dispatch consumed provider-billed input
    tokens, but no provider usage ever came back. Estimate the input side with
    the same tokenizer fallback interrupted streams use, so the spend log's
    failure row records what was sent instead of zero."""
    counted_with_tools: Final = _counted_input_tokens(model, request_input, system_input, tools, tool_choice)
    input_tokens: Final = (
        counted_with_tools
        if counted_with_tools is not None or not tools
        else _counted_input_tokens(model, request_input, system_input, None, None)
    )
    if not input_tokens or input_tokens <= 0:
        return None
    return Usage(prompt_tokens=input_tokens, completion_tokens=0, total_tokens=input_tokens)


def _counted_input_tokens(
    model: str, request_input: object, system_input: object, tools: object, tool_choice: object
) -> int | None:
    try:
        with without_huggingface_tokenizer_downloads():
            return count_request_input_tokens(
                model=model,
                request_input=request_input,
                system_input=system_input,
                tools=tools,
                tool_choice=tool_choice,
            )
    except Exception:
        return None


_INPUT_ESTIMABLE_CALL_TYPES: Final = frozenset(
    call_type.value
    for call_type in (
        CallTypes.completion,
        CallTypes.acompletion,
        CallTypes.text_completion,
        CallTypes.atext_completion,
        CallTypes.anthropic_messages,
        CallTypes.aanthropic_messages,
        CallTypes.responses,
        CallTypes.aresponses,
        CallTypes.embedding,
        CallTypes.aembedding,
        CallTypes.moderation,
        CallTypes.amoderation,
        CallTypes.image_generation,
        CallTypes.aimage_generation,
        CallTypes.speech,
        CallTypes.aspeech,
        CallTypes.rerank,
        CallTypes.arerank,
        CallTypes.generate_content,
        CallTypes.agenerate_content,
        CallTypes.generate_content_stream,
        CallTypes.agenerate_content_stream,
    )
)


_RESPONSES_CALL_TYPES: Final = frozenset((CallTypes.responses.value, CallTypes.aresponses.value))
_RERANK_CALL_TYPES: Final = frozenset((CallTypes.rerank.value, CallTypes.arerank.value))

_FAILED_ATTEMPTS_USAGE: Final = TypeAdapter(tuple[tuple[Usage, float], ...])
_CARRIED_ATTEMPTS: Final = TypeAdapter(tuple[object, ...])


def _billed_across_attempts(
    failed_attempts: tuple[tuple[Usage, float], ...], recovered_usage: object, recovered_cost: object
) -> tuple[Usage, float]:
    this_attempt: Final = (
        ((recovered_usage, float(recovered_cost) if isinstance(recovered_cost, (int, float)) else 0.0),)
        if isinstance(recovered_usage, Usage)
        else ()
    )
    attempts: Final = (*failed_attempts, *this_attempt)
    return (
        usage_with_service_tier(
            BaseTokenUsageProcessor.combine_usage_objects([usage for usage, _ in attempts]),
            served_service_tier(None, attempts[-1][0]) if attempts else None,
        ),
        sum(response_cost for _, response_cost in attempts),
    )


def _current_failure_usage_to_lift(
    model_call_details: Mapping[str, object],
    request_body: Mapping[str, object],
    dispatched: bool,
    provider_billed: bool = False,
    deployment_id: str | None = None,
    base_model: str | None = None,
    dispatched_call_type: str | None = None,
) -> tuple[object, object] | None:
    """A stream that broke mid-flight still billed the provider for the chunks
    already delivered; the streaming handler stashes that recovered usage and
    cost in model_call_details, so prefer it. Otherwise a request that was
    dispatched to a provider and failed without upstream usage gets an
    estimated input-side Usage. When the failure is one the provider bills
    anyway (``provider_billed``: a read timeout or a client disconnect, where
    the provider had the prompt and kept working after LiteLLM hung up) that
    usage is priced at the model's input rate, the way the success path prices it:
    at the rate the router registered under ``deployment_id`` (``Logging.get_router_model_id``)
    when the deployment declares one, else the cost map's rate for ``base_model`` (an Azure
    deployment's ``model_info.base_model``) or the deployment model; any other post-dispatch
    failure stays at zero cost. Returns the
    (combined_usage_object, response_cost) pair to lift, or None."""
    recovered_usage: Final = model_call_details.get("combined_usage_object")
    if recovered_usage is not None:
        return recovered_usage, model_call_details.get("response_cost")
    if not dispatched:
        return None
    if model_call_details.get(LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL) and not provider_billed:
        # The proxy-only error handler stamps this flag on a client disconnect too, even though the
        # request had already reached the provider, so a billed failure keeps its estimate.
        return None
    estimated_usage: Final = _estimated_prompt_usage(model_call_details, request_body, dispatched_call_type)
    if estimated_usage is None:
        return None
    if not provider_billed:
        return estimated_usage, 0.0
    return estimated_usage, _estimated_input_cost(
        model_call_details,
        estimated_usage.prompt_tokens,
        deployment_id=deployment_id,
        base_model=base_model,
        response_headers=model_call_details.get("response_headers"),
    )


def _estimated_prompt_usage(
    model_call_details: Mapping[str, object], request_body: Mapping[str, object], dispatched_call_type: str | None
) -> Usage | None:
    """The input-only Usage estimate for the prompt this request sent, or None when the call type has no
    estimable input. The raw request body backfills the system prompt when the SDK bridges an endpoint
    (e.g. /v1/messages on a chat-completions provider) without filling optional_params."""
    if str(model_call_details.get("call_type")) not in _INPUT_ESTIMABLE_CALL_TYPES:
        return None
    dispatched_input: Final = _unredacted_request_input(model_call_details, request_body)
    optional_params: Final = model_call_details.get("optional_params")
    dispatched_params: Final = object_mapping(optional_params) or {}
    dispatched_system: Final = dispatched_params.get("system") or dispatched_params.get("instructions")
    system_input: Final = next(
        (
            system
            for system in (dispatched_system, request_body.get("system"), request_body.get("instructions"))
            if system and system != REDACTED_BY_LITELLM
        ),
        None,
    )
    return _estimate_dispatched_failure_usage(
        model=usage_tokenizer_model(
            str(model_call_details.get("model") or ""), get_base_model_from_metadata(model_call_details)
        ),
        request_input=_dispatched_request_input(dispatched_input, request_body, dispatched_call_type),
        system_input=system_input,
        tools=_dispatched_tool_param("tools", model_call_details, dispatched_call_type),
        tool_choice=_dispatched_tool_param("tool_choice", model_call_details, dispatched_call_type),
    )


def _unredacted_request_input(model_call_details: Mapping[str, object], request_body: Mapping[str, object]) -> object:
    """The prompt to estimate. A ``no-log`` request that ``no_log_mode: redact`` logs has its logged messages
    replaced by the failure handler, so its prompt is read from the logging object, which keeps the one it sent."""
    logging_obj: Final = request_body.get("litellm_logging_obj")
    if is_redacted_no_log_call(request_body) and isinstance(logging_obj, Logging) and logging_obj.messages is not None:
        return logging_obj.messages
    return model_call_details.get("messages")


def _dispatched_tool_param(
    name: str, model_call_details: Mapping[str, object], dispatched_call_type: str | None
) -> object:
    """Tools can be replaced or dropped after optional_params is recorded (extra_body, drop_params, a bridge to
    another provider), so the request the provider received decides when the call got far enough to record one.
    A Responses request is read from it directly. Any other one is in its provider's own format, so only an
    extra_body it still carries (sent over the top-level fields) and whether it has tools at all are read from it."""
    provider_request: Final = object_mapping(
        (object_mapping(model_call_details.get("additional_args")) or {}).get("complete_input_dict")
    )
    dispatched_params: Final = object_mapping(model_call_details.get("optional_params")) or {}
    if provider_request and dispatched_call_type in _RESPONSES_CALL_TYPES:
        return provider_request.get(name)
    sent_extra_body: Final = object_mapping((provider_request or dispatched_params).get("extra_body")) or {}
    if name in sent_extra_body:
        return sent_extra_body[name]
    if provider_request and not any(provider_request.get(field) for field in _PROVIDER_REQUEST_TOOL_FIELDS):
        return None
    return dispatched_params.get(name)


def _dispatched_request_input(
    dispatched_input: object, request_body: Mapping[str, object], dispatched_call_type: str | None
) -> object:
    if dispatched_call_type in _RESPONSES_CALL_TYPES:
        return messages_since_newest_compaction(dispatched_input)
    if dispatched_call_type in _RERANK_CALL_TYPES:
        return _rerank_input_text(request_body.get("query"), request_body.get("documents"))
    return dispatched_input


def _rerank_input_text(query: object, documents: object) -> str:
    sent_documents: Final = (
        cast("Sequence[object]", documents)  # cast-ok: a rerank body's documents is a JSON array
        if isinstance(documents, list)
        else ()
    )
    return "\n".join(
        (
            query if isinstance(query, str) else "",
            *(document if isinstance(document, str) else safe_dumps(document) for document in sent_documents),
        )
    )


@dataclass(frozen=True)
class BilledFailedAttempt:
    """An earlier retry attempt the provider also billed, written as its own spend row."""

    attempted_retries: int
    deployment_id: str | None
    usage: Usage
    response_cost: float


_NO_RETRY_METADATA: Final[Mapping[str, object]] = MappingProxyType({})


def _retry_metadata_bucket(litellm_params: Mapping[str, object] | None) -> Mapping[str, object]:
    """The request metadata bucket the router writes retry state into, ``litellm_metadata`` when the
    route carries one (/messages, /responses) and ``metadata`` otherwise, same order as the deployment id."""
    if litellm_params is None:
        return _NO_RETRY_METADATA
    for metadata_key in ("litellm_metadata", "metadata"):
        metadata = litellm_params.get(metadata_key)
        if isinstance(metadata, dict):
            return cast("Mapping[str, object]", metadata)  # cast-ok: untyped router dict, keys read with .get
    return _NO_RETRY_METADATA


def _attempt_number(record: Mapping[str, object], index: int) -> int:
    """The attempt a retry record describes: its own ``attempted_retries`` count, else its position."""
    recorded: Final = record.get("attempted_retries")
    return recorded if isinstance(recorded, int) else index


def _retry_attempt_records(litellm_params: Mapping[str, object] | None) -> tuple[Mapping[str, object], ...]:
    """The router's ``RetryAttemptRecord`` breadcrumbs, one per failed attempt, read from the same bucket:
    ``previous_models``, then the last attempt of each fallback hop that failed (``failed_fallback_attempts``)."""
    if litellm_params is None:
        return ()
    for metadata_key in ("litellm_metadata", "metadata"):
        metadata = litellm_params.get(metadata_key)
        if not isinstance(metadata, dict):
            continue
        bucket = cast("Mapping[str, object]", metadata)  # cast-ok: untyped router dict
        records = bucket.get("previous_models")
        hops = bucket.get("failed_fallback_attempts")
        if isinstance(records, (list, tuple)):
            return tuple(
                cast("Mapping[str, object]", record)  # cast-ok: RetryAttemptRecord TypedDict, read with .get
                for record in (
                    *cast("Sequence[object]", records),  # cast-ok: untyped router tuple
                    *cast("Sequence[object]", hops if isinstance(hops, tuple) else ()),  # cast-ok: untyped router tuple
                )
                if isinstance(record, dict)
            )
    return ()


def _record_deployment_id(record: Mapping[str, object]) -> str | None:
    deployment_id: Final = record.get("deployment_id")
    return deployment_id if isinstance(deployment_id, str) else None


def _attempt_identity(record: Mapping[str, object]) -> tuple[str | None, int | None]:
    """What tells one provider call from another across the request: the deployment that served it
    and the retry count within its model group. Two records with the same identity describe the
    same call (the fallback handler re-logs the attempt that exhausted the previous group)."""
    attempted_retries: Final = record.get("attempted_retries")
    return _record_deployment_id(record), attempted_retries if isinstance(attempted_retries, int) else None


def _timed_out_earlier_records(
    litellm_params: Mapping[str, object] | None, final_identity: tuple[str | None, int | None]
) -> tuple[Mapping[str, object], ...]:
    """The ``Timeout`` breadcrumbs for calls other than the final attempt, one per provider call."""
    by_identity: Final = {
        _attempt_identity(record): record
        for record in _retry_attempt_records(litellm_params)
        if record.get("exception_type") == litellm.Timeout.__name__
    }
    return tuple(record for identity, record in by_identity.items() if identity != final_identity)


def _record_pricing(
    model_call_details: Mapping[str, object], record: Mapping[str, object], base_model: str | None
) -> tuple[Mapping[str, object], str | None]:
    """The ``(model_call_details, base_model)`` to price one earlier attempt with: the record's own
    deployment model and ``base_model`` when it served a different model than the final attempt
    (the provider is then inferred from that model), else the final attempt's."""
    record_model: Final = record.get("model")
    if not isinstance(record_model, str) or record_model == model_call_details.get("model"):
        return model_call_details, base_model
    record_base_model: Final = record.get("base_model")
    return (
        {**model_call_details, "model": record_model, "custom_llm_provider": None},
        record_base_model if isinstance(record_base_model, str) else None,
    )


def _billed_earlier_attempt(
    model_call_details: Mapping[str, object],
    record: Mapping[str, object],
    index: int,
    estimated_usage: Usage,
    base_model: str | None,
) -> BilledFailedAttempt:
    pricing_details, pricing_base_model = _record_pricing(model_call_details, record, base_model)
    return BilledFailedAttempt(
        attempted_retries=_attempt_number(record, index),
        deployment_id=_record_deployment_id(record),
        usage=estimated_usage,
        response_cost=_estimated_input_cost(
            pricing_details,
            estimated_usage.prompt_tokens,
            deployment_id=_record_deployment_id(record),
            base_model=pricing_base_model,
        ),
    )


def _client_seen_record(litellm_params: Mapping[str, object] | None) -> Mapping[str, object] | None:
    """The breadcrumb of the attempt whose error the client got, which the router stamps as
    ``client_seen_attempt`` when the request fails. None when the error was no attempt's own."""
    seen: Final = _retry_metadata_bucket(litellm_params).get("client_seen_attempt")
    if not isinstance(seen, dict):
        return None
    return cast("Mapping[str, object]", seen)  # cast-ok: RetryAttemptRecord TypedDict, read with .get


def _routed_attempt_identity(
    litellm_params: Mapping[str, object] | None, deployment_id: str | None
) -> tuple[str | None, int | None]:
    """The identity of the last attempt the router made, as its metadata describes it."""
    retry_metadata: Final = _retry_metadata_bucket(litellm_params)
    final_attempt: Final = retry_metadata.get("attempted_retries")
    routed_model_info: Final = retry_metadata.get("model_info")
    routed_id: Final = (
        cast("Mapping[str, object]", routed_model_info).get("id")  # cast-ok: untyped router dict, read with .get
        if isinstance(routed_model_info, dict)
        else None
    )
    return (
        routed_id if isinstance(routed_id, str) else deployment_id,
        final_attempt if isinstance(final_attempt, int) else None,
    )


def _final_attempt_identity(
    litellm_params: Mapping[str, object] | None, deployment_id: str | None
) -> tuple[str | None, int | None]:
    client_seen: Final = _client_seen_record(litellm_params)
    return (
        _attempt_identity(client_seen)
        if client_seen is not None
        else _routed_attempt_identity(litellm_params, deployment_id)
    )


def _billed_earlier_attempts(
    model_call_details: Mapping[str, object],
    litellm_params: Mapping[str, object] | None,
    estimated_usage: Usage,
    base_model: str | None,
    deployment_id: str | None,
) -> tuple[BilledFailedAttempt, ...]:
    """Every other attempt the provider also billed. The router records one ``RetryAttemptRecord``
    per failed attempt in ``metadata.previous_models``, including the attempt the failure row itself
    bills. That attempt is the one whose error the client got (``_client_seen_record``), else,
    when the error was no attempt's own, the record with the request's own deployment
    and retry count (``attempted_retries`` restarts at 0 after a fallback hop, so the count alone
    cannot tell the groups apart). Another attempt that ended in a ``Timeout`` had the same prompt
    accepted by its deployment, so it is billed like the failure row's attempt, at that deployment's
    input rate (else the cost map's rate for the record's own ``base_model`` or model, which a
    fallback hop can make a different model). Only the exception class survives on the record, so a
    connect timeout is billed too; any other failure class is not."""
    final_identity: Final = _final_attempt_identity(litellm_params, deployment_id)
    return tuple(
        _billed_earlier_attempt(model_call_details, record, index, estimated_usage, base_model)
        for index, record in enumerate(_timed_out_earlier_records(litellm_params, final_identity))
    )


def _deployment_priced_input_cost(
    model: str, custom_llm_provider: str | None, prompt_tokens: int, deployment_pricing: ModelInfo
) -> float:
    """Input price for the estimated prompt at the deployment's registered rates, read through
    ``deployment_pricing_model_info`` and priced by ``generic_cost_per_token`` the way the success
    path prices them, so a long-context tier the deployment declares (``input_cost_per_token_above_200k_tokens``)
    is honoured instead of flattened to the standard rate. An entry it cannot price keeps the row at $0."""
    usage: Final = Usage(prompt_tokens=prompt_tokens, completion_tokens=0, total_tokens=prompt_tokens)
    try:
        prompt_cost, _ = generic_cost_per_token(
            model=model,
            usage=usage,
            custom_llm_provider=custom_llm_provider or str(deployment_pricing.get("litellm_provider") or ""),
            model_info=deployment_pricing,
        )
    except Exception as exc:  # noqa: BLE001  # a malformed registered entry must not drop the failure row
        verbose_proxy_logger.debug("failure spend estimate: could not price deployment of %s: %s", model, exc)
        return 0.0
    return prompt_cost


def _priced_input_cost(pricing_model: str, custom_llm_provider: str | None, prompt_tokens: int) -> float | None:
    try:
        estimated_input_cost, _ = litellm.cost_per_token(
            model=pricing_model,
            custom_llm_provider=custom_llm_provider,
            prompt_tokens=prompt_tokens,
        )
    except Exception as exc:  # noqa: BLE001  # cost_per_token raises BadRequestError for an unmapped model and the row must still be written
        verbose_proxy_logger.debug("failure spend estimate: could not price %s: %s", pricing_model, exc)
        return None
    if estimated_input_cost == 0.0 and not _cost_map_knows(pricing_model, custom_llm_provider):
        return None
    return estimated_input_cost


def _cost_map_knows(model: str, custom_llm_provider: str | None) -> bool:
    """The router registers every deployment model in the cost map with no rates, and ``get_model_info``
    fills absent rates with 0, so only a raw entry that declares an input rate counts as known."""
    model_info: Final = _published_model_info(model, custom_llm_provider)
    if model_info is None:
        return False
    registered: Final = _as_str_mapping(model_cost_table.published().get(model_info["key"]))
    return registered.get("input_cost_per_token") is not None


def _published_model_info(model: str, custom_llm_provider: str | None) -> ModelInfo | None:
    try:
        return litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:  # noqa: BLE001  # get_model_info raises for a model the cost map does not know
        return None


def _estimated_input_cost(
    model_call_details: Mapping[str, object],
    prompt_tokens: int,
    deployment_id: str | None,
    base_model: str | None,
    response_headers: object = None,
) -> float:
    """A rerank model the provider prices per query bills the one query sent, the way the success path
    bills one search unit per query; every other estimate is priced per token, at the routed deployment's
    model or, when the cost map cannot price that, at the logged model."""
    if _failed_attempt_is_covered_by_ptu(deployment_id, response_headers):
        return 0.0
    priced_base_model: Final = base_model_for_pricing(base_model)
    pricing_details: Final = _routed_deployment_pricing_details(model_call_details, deployment_id)
    query_rate: Final = (
        _input_cost_per_query(pricing_details, deployment_id, priced_base_model)
        if str(model_call_details.get("call_type")) in _RERANK_CALL_TYPES
        else None
    )
    if query_rate is not None:
        return query_rate
    token_costs: Final = (
        _estimated_token_input_cost(details, prompt_tokens, deployment_id, priced_base_model)
        for details in (pricing_details, model_call_details)
    )
    return next((cost for cost in token_costs if cost is not None), 0.0)


def _failed_attempt_is_covered_by_ptu(deployment_id: str | None, response_headers: object) -> bool:
    from litellm.proxy.proxy_server import llm_router

    deployment: Final = (
        llm_router.registry().deployment_dict(deployment_id) if llm_router is not None and deployment_id else None
    )
    if deployment is None:
        return False
    return is_covered_by_ptu(
        _as_str_mapping(deployment.get("model_info")),
        response_headers if isinstance(response_headers, Mapping) else None,
        None,
    )


def _routed_deployment_pricing_details(
    model_call_details: Mapping[str, object], deployment_id: str | None
) -> Mapping[str, object]:
    """The failure handler logs the requested model group as the model, so price the deployment the router
    picked, a wildcard deployment at the model the request's model group names through it, under its
    ``pricing_provider`` the way a successful call is priced, else under the provider a call to it resolves.
    After a fallback the model group is the one that took over and the requested group is the original one.
    A logged model other than either group is the attempt's own and is priced as logged."""
    from litellm.proxy.proxy_server import llm_router

    deployment: Final = (
        llm_router.registry().deployment_dict(deployment_id) if llm_router is not None and deployment_id else None
    )
    if deployment is None:
        return model_call_details
    pricing_provider: Final = _pricing_provider(deployment.get("model_info"))
    attempt_details: Final = (
        model_call_details
        if pricing_provider is None
        else {**model_call_details, "custom_llm_provider": pricing_provider}
    )
    logged_model: Final = model_call_details.get("model")
    model_group: Final = _request_metadata_name(model_call_details, "model_group")
    request_groups: Final = (model_group, _request_metadata_name(model_call_details, "original_model_group"))
    if model_group is not None and logged_model not in request_groups:
        return _attempt_priced_under(pricing_provider, attempt_details, logged_model, deployment)
    routed_name: Final = (
        resolve_model_group_alias(llm_router.registry().aliases(), model_group) or model_group
        if llm_router is not None and model_group is not None
        else model_group
    )
    routed_params: Final = _as_str_mapping(for_requested_model(deployment, routed_name).get("litellm_params"))
    routed_model: Final = routed_params.get("model")
    if not isinstance(routed_model, str) or "*" in routed_model:
        return attempt_details
    resolved_model, resolved_provider = _deployment_model_and_provider(routed_model, routed_params)
    if pricing_provider is not None:
        return {**attempt_details, "model": resolved_model}
    return {**model_call_details, "model": routed_model, "custom_llm_provider": resolved_provider}


def _attempt_priced_under(
    pricing_provider: str | None,
    attempt_details: Mapping[str, object],
    logged_model: object,
    deployment: Mapping[str, object],
) -> Mapping[str, object]:
    if pricing_provider is None or not isinstance(logged_model, str):
        return attempt_details
    attempt_model, _ = _deployment_model_and_provider(logged_model, _as_str_mapping(deployment.get("litellm_params")))
    return {**attempt_details, "model": attempt_model}


def _pricing_provider(model_info: object) -> str | None:
    pricing_provider: Final = _as_str_mapping(model_info).get("pricing_provider")
    return pricing_provider if isinstance(pricing_provider, str) and pricing_provider else None


def _deployment_model_and_provider(model: str, litellm_params: Mapping[str, object]) -> tuple[str, str | None]:
    declared: Final = litellm_params.get("custom_llm_provider")
    declared_provider: Final = declared if isinstance(declared, str) else None
    api_base: Final = litellm_params.get("api_base")
    try:
        return resolve_model_and_provider_for_metadata(
            model, custom_llm_provider=declared_provider, api_base=api_base if isinstance(api_base, str) else None
        )
    except Exception:  # noqa: BLE001  # get_llm_provider raises for a model whose provider it cannot infer
        return model, declared_provider


def _request_metadata_name(model_call_details: Mapping[str, object], key: str) -> str | None:
    litellm_params: Final = _as_str_mapping(model_call_details.get("litellm_params"))
    buckets: Final = (_as_str_mapping(litellm_params.get(bucket)) for bucket in ("litellm_metadata", "metadata"))
    names: Final = (bucket.get(key) for bucket in buckets)
    return next((name for name in names if isinstance(name, str)), None)


def _input_cost_per_query(
    model_call_details: Mapping[str, object], deployment_id: str | None, base_model: str | None
) -> float | None:
    """The per-query rate the deployment declares, else, when it declares no pricing at all, the cost
    map's rate for ``base_model`` or the deployment model; None when the model is priced per token."""
    model: Final = str(model_call_details.get("model") or "")
    declared_rate: Final = _cost_per_query(deployment_id) if deployment_id else None
    if declared_rate is not None:
        return declared_rate
    if deployment_pricing_model_info(model_id=deployment_id, deployment_model=model) is not None:
        return None
    custom_llm_provider: Final = str(model_call_details.get("custom_llm_provider") or "") or None
    published_rates: Final = (
        _published_cost_per_query(pricing_model, pricing_provider)
        for pricing_model, pricing_provider in _pricing_candidates(base_model, model, custom_llm_provider)
    )
    return next((rate for rate in published_rates if rate is not None), None)


def _pricing_candidates(
    base_model: str | None, model: str, custom_llm_provider: str | None
) -> tuple[tuple[str, str | None], ...]:
    return tuple(
        (pricing_model, _candidate_pricing_provider(pricing_model, base_model, custom_llm_provider))
        for pricing_model in pricing_models(base_model, model)
    )


def _candidate_pricing_provider(
    pricing_model: str, base_model: str | None, custom_llm_provider: str | None
) -> str | None:
    if pricing_model != base_model or looks_up_model_info_at_runtime(pricing_model, None):
        return custom_llm_provider
    if looks_up_model_info_at_runtime(None, custom_llm_provider):
        return base_model_own_pricing_provider(pricing_model) or custom_llm_provider
    return base_model_pricing_provider(pricing_model, custom_llm_provider) or custom_llm_provider


def _cost_per_query(model_cost_key: str) -> float | None:
    try:
        model_info: Final = registered_model_info(model_cost_key)
    except Exception:  # noqa: BLE001  # get_model_info raises for a key the cost map does not know
        return None
    return model_info.get("input_cost_per_query")


def _published_cost_per_query(model: str, custom_llm_provider: str | None) -> float | None:
    model_info: Final = _published_model_info(model, custom_llm_provider)
    return None if model_info is None else model_info.get("input_cost_per_query")


def _estimated_token_input_cost(
    model_call_details: Mapping[str, object],
    prompt_tokens: int,
    deployment_id: str | None,
    base_model: str | None,
) -> float | None:
    """Input price for the estimated prompt: the deployment's registered rates when it has any (the id
    is ``Logging.get_router_model_id()``, never the flattened ``model_call_details`` copy a request body
    key can overwrite), else the cost map's rate for ``base_model``, else the deployment model, the same
    candidate order ``completion_cost`` walks (an Azure deployment name is not in the cost map, its
    ``base_model`` is; a ``base_model`` the cost map does not know falls through to the deployment
    model). None when no candidate can price the model."""
    model: Final = str(model_call_details.get("model") or "")
    custom_llm_provider: Final = str(model_call_details.get("custom_llm_provider") or "") or None
    deployment_pricing: Final = deployment_pricing_model_info(model_id=deployment_id, deployment_model=model)
    if deployment_pricing is not None:
        return _deployment_priced_input_cost(model, custom_llm_provider, prompt_tokens, deployment_pricing)
    candidate_costs: Final = (
        _priced_input_cost(pricing_model, pricing_provider, prompt_tokens)
        for pricing_model, pricing_provider in _pricing_candidates(base_model, model, custom_llm_provider)
    )
    return next((cost for cost in candidate_costs if cost is not None), None)


def _failure_usage_to_lift(
    model_call_details: Mapping[str, object],
    request_body: Mapping[str, object],
    dispatched: bool,
    provider_billed: bool = False,
    deployment_id: str | None = None,
    base_model: str | None = None,
    dispatched_call_type: str | None = None,
) -> tuple[object, object] | None:
    failed_attempts: Final = _FAILED_ATTEMPTS_USAGE.validate_python(model_call_details.get("failed_attempts_usage", ()))
    unbilled_after_billed_image: Final = (
        bool(failed_attempts) and not provider_billed and model_call_details.get("call_type") in IMAGE_CALL_TYPES
    )
    current_attempt: Final = _current_failure_usage_to_lift(
        model_call_details,
        request_body,
        dispatched and not unbilled_after_billed_image,
        provider_billed,
        deployment_id,
        base_model,
        dispatched_call_type=dispatched_call_type,
    )
    if not failed_attempts:
        return current_attempt
    current_usage, current_cost = current_attempt if current_attempt is not None else (None, None)
    return _billed_across_attempts(failed_attempts, current_usage, current_cost)


def _usage_the_success_left_unbilled(logging_obj: Logging) -> tuple[Usage, float] | None:
    owed: Final = frozenset(id(attempt) for attempt in logging_obj.failed_attempts_owed_on_success)
    carried: Final = _CARRIED_ATTEMPTS.validate_python(logging_obj.model_call_details.get("failed_attempts_usage", ()))
    unbilled: Final = _FAILED_ATTEMPTS_USAGE.validate_python(
        tuple(attempt for attempt in carried if id(attempt) not in owed)
    )
    return _billed_across_attempts(unbilled, None, None) if unbilled else None


_EMPTY_LIFT: Final[Mapping[str, object]] = MappingProxyType({})


def _proxy_only_failure_traceback(original_exception: Exception | None) -> str:
    include_traceback: Final = litellm.log_client_error_tracebacks or not is_expected_client_error(original_exception)
    return traceback.format_exc() if include_traceback else ""


def _stream_success_log_to_wait_for(litellm_logging_obj: object) -> Logging | None:
    if not isinstance(litellm_logging_obj, Logging) or litellm_logging_obj.stream_success_refused:
        return None
    return litellm_logging_obj if litellm_logging_obj.stream_success_log_in_flight else None


def _keys_replaced(before: Mapping[str, object], after: Mapping[str, object]) -> frozenset[str]:
    return frozenset(
        key
        for key in before.keys() | after.keys()
        if key not in before or key not in after or before[key] is not after[key]
    )


def _is_refused_stream(litellm_logging_obj: object) -> bool:
    return isinstance(litellm_logging_obj, Logging) and (
        litellm_logging_obj.stream_success_refused or litellm_logging_obj.stream_success_claimed
    )


def _replays_cached_response(litellm_logging_obj: Logging) -> bool:
    caching_details: Final = litellm_logging_obj.caching_details
    return litellm_logging_obj.model_call_details.get("cache_hit") is True or (
        caching_details is not None and caching_details.get("cache_hit") is True
    )


def _reached_deployment(litellm_logging_obj: Logging) -> bool:
    """A provider handoff or a cached response both mean the router selected a deployment."""
    caching_details: Final = litellm_logging_obj.caching_details
    return litellm_logging_obj.model_call_details.get("first_api_call_start_time") is not None or (
        caching_details is not None and caching_details.get("cache_hit") is True
    )


def _stamp_deployment_attribution(
    litellm_params: dict[str, object], model_group: str | None, team_id: str | None, dispatched: bool
) -> Mapping[str, object]:
    """Stamp provider and logging-metadata attribution onto ``litellm_params`` and return it.
    ``litellm_params["model_info"]`` stays unset: the router's cooldown and per-deployment rpm
    callbacks key off it and must not count a proxy-side reject against the deployment. A failure
    after the provider handoff keeps the metadata the router stamped; a request that never reached a
    provider is flagged ``PROXY_REJECTED_BEFORE_ROUTING_KEY`` (deployment metrics key off it) whatever
    its metadata says, since ``metadata.model_info`` can be caller supplied. Its ``deployment`` and
    ``model_group`` always come from the router config, never from the caller's metadata."""
    attribution: Final = _deployment_attribution_for_model_group(model_group, team_id)
    if "custom_llm_provider" in attribution:
        litellm_params["custom_llm_provider"] = attribution["custom_llm_provider"]
    if dispatched:
        return attribution
    litellm_params[PROXY_REJECTED_BEFORE_ROUTING_KEY] = True
    if "model_group" not in attribution:
        return attribution
    if litellm_params.get("metadata") is None:
        litellm_params["metadata"] = {}
    metadata: Final = litellm_params["metadata"]
    if not isinstance(metadata, dict):
        return attribution
    if "model_info" in attribution:
        metadata.setdefault("model_info", attribution["model_info"])
    routing: Final = MappingProxyType(
        {key: attribution[key] for key in ("deployment", "model_group") if key in attribution}
    )
    metadata.update(routing)
    litellm_metadata: Final = litellm_params.get("litellm_metadata")
    if isinstance(litellm_metadata, dict):
        litellm_metadata.update(routing)
    return attribution


def _deployment_attribution_for_model_group(model_group: object, team_id: str | None) -> Mapping[str, object]:
    """Provider fields the router would have stamped had it reached a deployment:
    ``custom_llm_provider`` when every deployment in the group resolves to the same
    provider, ``model_group`` whenever the group has a deployment, plus ``model_info`` and
    ``deployment`` when the group has exactly one.
    ``team_id`` picks the key's team deployments over a global group of the same public name."""
    if not isinstance(model_group, str) or model_name_holds_a_newline(model_group):
        return _EMPTY_LIFT

    from litellm.proxy.proxy_server import llm_router

    if llm_router is None:
        return _EMPTY_LIFT
    deployments: Final = llm_router.registry().deployments(model_name=model_group, team_id=team_id)
    if not deployments:
        return _EMPTY_LIFT

    def _provider_for_deployment(deployment: Mapping[str, object]) -> str | None:
        litellm_params: Final = cast(  # cast-ok: router deployment parameters are mapping-shaped
            Mapping[str, object], deployment["litellm_params"]
        )
        try:
            provider: Final = litellm.get_llm_provider(
                model=cast(str, litellm_params["model"]),  # cast-ok: router deployment model is a string
                custom_llm_provider=cast(  # cast-ok: router deployment provider is optional
                    str | None, litellm_params.get("custom_llm_provider")
                ),
            )[1]
            return cast(str | None, provider)  # cast-ok: provider resolver returns an optional provider string
        except Exception:  # noqa: BLE001  # get_llm_provider raises for unmapped models
            return None

    providers: Final = frozenset(_provider_for_deployment(deployment) for deployment in deployments)
    shared_provider: Final = next(iter(providers)) if len(providers) == 1 else None
    single_deployment: Final = deployments[0] if len(deployments) == 1 else None
    single_deployment_params: Final = (
        cast(  # cast-ok: router deployment parameters are mapping-shaped
            Mapping[str, object], single_deployment["litellm_params"]
        )
        if single_deployment is not None
        else None
    )
    return MappingProxyType(
        {
            "model_group": model_group,
            **({"custom_llm_provider": shared_provider} if shared_provider is not None else {}),
            **(
                {
                    "model_info": dict(single_deployment.get("model_info") or {}),
                    "deployment": single_deployment_params["model"],
                }
                if single_deployment is not None and single_deployment_params is not None
                else {}
            ),
        }
    )


def _call_type_for_route(route: str | None, *, method: str | None = None) -> str | None:
    """The route's call type when it maps to a single operation (its async and sync variants);
    None for routes shared by several operations unless the method disambiguates them."""
    if route is None:
        return None
    normalized_route: Final = re.sub(r"^/v1(?:beta)?/", "/", route)
    endpoint_call_type: Final = {
        "/responses/compact": "acompact_responses",
        "/interactions": "acreate_interaction",
    }.get(normalized_route)
    if endpoint_call_type is not None:
        return endpoint_call_type
    if normalized_route == "/videos" and method == "POST":
        return "avideo_generation"
    call_types: Final = get_call_types_for_route(route)
    if not call_types:
        return None
    operations: Final = frozenset(call_type.value.removeprefix("a") for call_type in call_types)
    return call_types[0].value if len(operations) == 1 else None


REJECTED_BEFORE_REQUEST_SETUP_KEY: Final = "litellm_rejected_before_request_setup"
REJECTED_BEFORE_REQUEST_SETUP: Final = object()
"""Stored under ``REJECTED_BEFORE_REQUEST_SETUP_KEY`` on ``request_data`` when the failure handler finds no logging
object, meaning the request died (auth, body parsing, model resolution) before the pipeline set one up. A sentinel
object rather than ``True`` because ``request_data`` is the client body: JSON cannot forge this identity, so a
client can neither hide a guardrail block nor force a row by sending the key or a ``litellm_call_id`` itself."""

FAILURE_ROW_ALREADY_WRITTEN_KEY: Final = "litellm_failure_row_already_written"
FAILURE_ROW_ALREADY_WRITTEN: Final = object()
"""An object, like ``REJECTED_BEFORE_REQUEST_SETUP``, so the client body cannot forge it."""

FAILURE_ROW_END_TIME_KEY: Final = "litellm_failure_row_end_time"


def failure_row_end_time(request: Mapping[str, object]) -> datetime | None:
    failed_at: Final = request.get(FAILURE_ROW_END_TIME_KEY)
    return failed_at if isinstance(failed_at, datetime) else None


STREAM_SUCCESS_BILLS_THE_FAILURE_KEY: Final = "litellm_stream_success_bills_the_failure"
STREAM_SUCCESS_BILLS_THE_FAILURE: Final = object()
"""Lifted onto a failed stream's request data when the stream's own success row bills the request. An object, like
``REJECTED_BEFORE_REQUEST_SETUP``, so the client body cannot forge it."""

GUARDRAIL_ENDPOINT_FAILURE_KEY: Final = "litellm_guardrail_endpoint_failure"
GUARDRAIL_ENDPOINT_FAILURE: Final = object()
"""Stored under ``GUARDRAIL_ENDPOINT_FAILURE_KEY`` by ``/apply_guardrail`` when a request it had set up fails, so the
spend logs keep that failure although the route is not an LLM API route. A sentinel for the same reason as above."""

_PROXY_ONLY_LLM_API_ERRORS: Final = (HTTPException, ProxyException, GuardrailRaisedException)
_STREAM_REFUSAL_ERRORS: Final = (*_PROXY_ONLY_LLM_API_ERRORS, BlockedPiiEntityError)
_PROXY_ONLY_ERROR_LOGGED_FIELDS: Final = frozenset(
    {"model", "messages", "input", "prompt", "user", "stream", "litellm_call_id"}
)
_PROMPT_FIELDS: Final = frozenset(ModelParamHelper.get_exclude_params_for_model_parameters())
_PROMPT_FIELD_BY_SETUP_CALL_TYPE: Final[Mapping[str | None, str]] = {
    CallTypes.aresponses.value: "input",
    CallTypes.atext_completion.value: "prompt",
    CallTypes.aembedding.value: "input",
}
_CALLER_REQUEST_FIELDS_BY_CALL_TYPE: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        CallTypes.adecisions.value: (
            "input",
            "questions",
            "audio",
            "videos",
            "prompt_cache_key",
            "prompt_cache_options",
            "state",
            "images",
            "assets",
        ),
        CallTypes.asystemone.value: ("state", "questions", "images", "assets", "audio", "videos"),
    }
)
_GOOGLE_DECISIONS_ROUTE: Final = "/v1beta/decisions"
_LOG_DB_METRICS_CALL_TYPES: Final = frozenset(("get_data", "insert_data", "update_data", "delete_data"))


def _is_text_or_message_prompt(prompt: object) -> bool:
    """True for a non-empty string, a list of strings, or a list of message objects: the shapes
    a logging callback can read as messages. Token ID lists and other shapes are not."""
    if isinstance(prompt, str):
        return bool(prompt)
    if not isinstance(prompt, list) or not prompt:
        return False
    items: Final = cast(Sequence[object], prompt)  # cast-ok: a JSON array holds arbitrary JSON values
    return all(isinstance(item, str) for item in items) or all(isinstance(item, Mapping) for item in items)


def _has_redaction_header(holder: object) -> bool:
    if not isinstance(holder, Mapping):
        return False
    headers: Final = cast(Mapping[str, object], holder).get("headers")  # cast-ok: request bodies are str-keyed JSON
    if not isinstance(headers, Mapping):
        return False
    header_map: Final = cast(Mapping[str, object], headers)  # cast-ok: header maps are str-keyed
    return any(header_map.get(name) for name in MESSAGE_REDACTION_ENABLE_HEADERS)


def _asks_for_message_redaction(request_data: Mapping[str, object]) -> bool:
    """True when the request itself opts in to redaction, by the body flag or a redaction header."""
    flag: Final = request_data.get("turn_off_message_logging")
    parsed: Final = flag if isinstance(flag, bool) else str_to_bool(flag) if isinstance(flag, str) else None
    if parsed is not None:
        return parsed
    return any(
        _has_redaction_header(request_data.get(key)) for key in ("metadata", "litellm_metadata", "proxy_server_request")
    )


def _metadata_turns_off_message_logging(request_fields: Mapping[str, object]) -> bool:
    flags: Final = tuple(
        cast(Mapping[str, object], holder).get("turn_off_message_logging")  # cast-ok: request bodies are str-keyed JSON
        for holder in (request_fields.get("metadata"), request_fields.get("litellm_metadata"))
        if isinstance(holder, Mapping)
    )
    return any(flag is True or (isinstance(flag, str) and str_to_bool(flag) is True) for flag in flags)


def _caller_request_fields(call_type: str | None, route: str | None) -> tuple[str, ...]:
    fields: Final = _CALLER_REQUEST_FIELDS_BY_CALL_TYPE.get(call_type or "", ())
    return (*fields, "input") if route == _GOOGLE_DECISIONS_ROUTE else fields


def _log_rejected_caller_input(
    logging_obj: Logging, request_fields: Mapping[str, object], route: str | None
) -> str | None:
    """Logs a rejected decisions or systemone request as the messages an accepted one logs, and returns the text
    input of a rejected responses request for the input callbacks. Does neither when message logging is off."""
    if (
        _asks_for_message_redaction(request_fields)
        or _metadata_turns_off_message_logging(request_fields)
        or should_redact_message_logging(logging_obj.model_call_details)
    ):
        return None
    caller_request: Final = dict(
        (field, request_fields[field])
        for field in _caller_request_fields(logging_obj.call_type, route)
        if field in request_fields
    )
    if caller_request:
        try:
            log_caller_request(request_fields, caller_request)
        except ValueError:
            verbose_proxy_logger.debug("the rejected request cannot be logged as messages")
    responses_text: Final = request_fields.get("input")
    if logging_obj.call_type == CallTypes.aresponses.value and isinstance(responses_text, str) and responses_text:
        return responses_text
    return None


_EXCEPTION_CHAIN_MAX_DEPTH: Final = 16


def _extended_exception_chain(chain: tuple[BaseException, ...], iteration: int) -> tuple[BaseException, ...]:
    if len(chain) != iteration + 1:
        return chain
    following: Final = chain[-1].__cause__ or chain[-1].__context__
    if following is None or following in chain:
        return chain
    return (*chain, following)


def _exception_chain(exception: BaseException) -> tuple[BaseException, ...]:
    return reduce(_extended_exception_chain, range(_EXCEPTION_CHAIN_MAX_DEPTH), (exception,))


def _timed_out_reading_from_provider(exception: Exception) -> bool:
    """A read timeout means the request was sent and the provider was working on it; a connect
    timeout (``httpx.ConnectTimeout``) never reached the provider, so it is not billed."""
    return isinstance(exception, litellm.Timeout) and any(
        isinstance(cause, httpx.ReadTimeout) for cause in _exception_chain(exception)
    )


def _client_disconnected(exception: Exception) -> bool:
    """The 499 the proxy itself raises when the caller hung up while the provider was still working on the
    request. A provider's own 499 arrives as a litellm exception and is a plain upstream failure."""
    return isinstance(exception, HTTPException) and exception.status_code == LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED


def _ran_out_of_total_timeout(exception: Exception) -> bool:
    """The request's ``total_timeout`` ran out while the provider was working on it, like a disconnect."""
    return any(isinstance(cause, TotalTimeoutExpired) for cause in _exception_chain(exception))


def _provider_billed_the_failure(exception: Exception) -> bool:
    return (
        _timed_out_reading_from_provider(exception)
        or _client_disconnected(exception)
        or _ran_out_of_total_timeout(exception)
    )


def _as_str_mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        return MappingProxyType({})
    return cast(  # cast-ok: the runtime Mapping check validates the container shape
        Mapping[str, object], value
    )


def _proxy_only_error_logged_metadata_keys(*, authenticated: bool, past_pre_call: bool) -> frozenset[str]:
    return frozenset(
        key
        for key, logged in (
            ("tags", authenticated),
            ("session_id", authenticated),
            ("trace_user_id", authenticated),
            ("trace_id", authenticated),
            ("trace_name", authenticated),
            (CALLER_SESSION_ID_METADATA_KEY, authenticated),
            ("standard_logging_guardrail_information", past_pre_call),
        )
        if logged
    )


def _is_logged_metadata_value(key: str, value: object) -> bool:
    if key != "tags":
        return True
    tags: Final = cast(list[object], value) if isinstance(value, list) else None  # cast-ok: isinstance checked the list
    return tags is not None and all(isinstance(item, str) for item in tags)


def _proxy_only_error_log_metadata(
    value: object, logged_keys: frozenset[str]
) -> dict[str, object] | None:  # mutable-ok: router attribution stamps the logged metadata in place
    metadata: Final = _as_str_mapping(value)
    if not isinstance(value, Mapping):
        return None
    return {
        key: value for key, value in metadata.items() if key in logged_keys and _is_logged_metadata_value(key, value)
    }


def _proxy_only_error_log_fields(
    request_data: Mapping[str, object], logged_metadata_keys: frozenset[str]
) -> Mapping[str, object]:
    metadata_fields: Final = {
        key: filtered_metadata
        for key in ("metadata", "litellm_metadata")
        if (filtered_metadata := _proxy_only_error_log_metadata(request_data.get(key), logged_metadata_keys))
        is not None
    }
    return MappingProxyType(
        {
            **{key: value for key, value in request_data.items() if key in _PROXY_ONLY_ERROR_LOGGED_FIELDS},
            **metadata_fields,
        }
    )


def _attribution_to_the_deployment_that_answered(
    request_data: Mapping[str, object], standard_logging_object: object, answered_id: str | None
) -> Mapping[str, object]:
    logged: Final = _as_str_mapping(standard_logging_object)
    if answered_id is None or not logged or answered_id == logged.get("model_id"):
        return _EMPTY_LIFT
    from litellm.proxy.hooks.proxy_track_cost_callback import deployment_attribution
    from litellm.proxy.proxy_server import llm_router

    if llm_router is None:
        return _EMPTY_LIFT
    deployment: Final = llm_router.registry().deployment(answered_id)
    if deployment is None:
        return _EMPTY_LIFT
    attribution: Final = deployment_attribution(deployment)
    metadata: Final = _as_str_mapping(request_data.get("metadata"))
    return MappingProxyType(
        {
            "standard_logging_object": {**logged, **attribution, "model_id": answered_id},
            "metadata": {
                **metadata,
                "model_group": attribution["model_group"],
                "model_info": {**_as_str_mapping(metadata.get("model_info")), "id": answered_id},
            },
        }
    )


async def _success_payload_as_its_log_shows_it(
    failure_logging_obj: object, lifted: Mapping[str, object]
) -> Mapping[str, object]:
    if not isinstance(failure_logging_obj, Logging):
        return _EMPTY_LIFT
    if "standard_logging_object" in lifted:
        return await _masked_like_its_success_log(failure_logging_obj, lifted["standard_logging_object"])
    payload: Final = await failure_logging_obj.success_payload_so_far()
    if payload is None:
        return _EMPTY_LIFT
    return MappingProxyType(
        {"standard_logging_object": _logged_under_the_failed_call(payload, failure_logging_obj.litellm_call_id)}
    )


async def _masked_like_its_success_log(logging_obj: Logging, built: object) -> Mapping[str, object]:
    logged: Final = _as_str_mapping(built)
    if not logged or not logging_obj.a_logging_only_guardrail_runs():
        return _EMPTY_LIFT
    return MappingProxyType(
        {"standard_logging_object": await offload_token_count(redacted_standard_logging_payload)(logged)}
    )


STREAM_FAILURE_REQUEST_ID_SUFFIX: Final = "_failure"


def _logged_under_the_failed_call(payload: object, call_id: str | None) -> object:
    logged: Final = _as_str_mapping(payload)
    if call_id is None or logged.get("status") != "success":
        return payload
    if logged.get("id") == call_id:
        return {**logged, "id": f"{call_id}{STREAM_FAILURE_REQUEST_ID_SUFFIX}"}
    return {**logged, "id": call_id}


def _logged_success_row(success_payload: object) -> SuccessLogRow | None:
    success: Final = _as_str_mapping(success_payload)
    logged_start: Final = success.get("startTime")
    if success.get("status") != "success" or not isinstance(logged_start, int | float):
        return None
    logged_id: Final = success.get("id")
    return SuccessLogRow(
        start_time=datetime.fromtimestamp(logged_start),  # noqa: DTZ006  # spend rows take naive local times, fold kept
        request_id=logged_id if isinstance(logged_id, str) else None,
    )


def _failure_row_beside_the_success_row(
    failure_payload: object, success_row: SuccessLogRow | None
) -> Mapping[str, object]:
    if success_row is None:
        return _EMPTY_LIFT
    failure: Final = _as_str_mapping(failure_payload)
    started_with_the_success: Final = {"start_time": success_row.start_time}
    failure_id: Final = failure.get("id")
    if not isinstance(failure_id, str) or failure_id != success_row.request_id:
        return MappingProxyType(started_with_the_success)
    return MappingProxyType(
        {
            **started_with_the_success,
            "standard_logging_object": {**failure, "id": f"{failure_id}{STREAM_FAILURE_REQUEST_ID_SUFFIX}"},
        }
    )


def _failure_fields_to_lift(
    request_data: Mapping[str, object],
    provider_billed: bool = False,
    dispatched_call_type: str | None = None,
    route_call_type: str | None = None,
    answered_without_an_image: bool = False,
    success_logged: bool = False,
) -> Mapping[str, object]:
    """Failure-path callbacks run after ``litellm_logging_obj`` is popped from
    request_data (it is not serialisable), so the caller merges these fields
    onto request_data first: the request start and first-handoff instants for
    duration and preprocessing latency, the call type, recovered or estimated
    usage for token counts, and the standard logging object for deployment
    attribution on failed-request spend logs."""
    _logging_obj: Final = request_data.get("litellm_logging_obj")
    if _logging_obj is None:
        return _EMPTY_LIFT if dispatched_call_type is None else MappingProxyType({"call_type": dispatched_call_type})
    _estimate_call_type: Final = dispatched_call_type or route_call_type
    _model_call_details: Final = getattr(_logging_obj, "model_call_details", {})
    _first_handoff: Final = _model_call_details.get("first_api_call_start_time")
    _litellm_params: Final = getattr(_logging_obj, "litellm_params", None)
    _base_model: Final = get_base_model_from_metadata(model_call_details=_model_call_details)
    _deployment_id: Final = _logging_obj.get_router_model_id() if isinstance(_logging_obj, Logging) else None
    _success_already_logged: Final = isinstance(_logging_obj, Logging) and (
        success_logged or _logging_obj.async_success_log_enqueued
    )
    _billed: Final = provider_billed and not _success_already_logged
    _client_seen: Final = _client_seen_record(_litellm_params)
    _row_pricing_details, _row_base_model = (
        (_model_call_details, _base_model)
        if _client_seen is None
        else _record_pricing(_model_call_details, _client_seen, _base_model)
    )
    _usage_to_lift: Final = (
        _usage_the_success_left_unbilled(_logging_obj)
        if isinstance(_logging_obj, Logging) and _success_already_logged
        else _failure_usage_to_lift(
            model_call_details=_row_pricing_details,
            request_body=request_data,
            dispatched=_model_call_details.get("current_attempt_api_call_start_time", _first_handoff) is not None,
            provider_billed=_billed,
            deployment_id=_deployment_id if _client_seen is None else _record_deployment_id(_client_seen),
            base_model=_row_base_model,
            dispatched_call_type=_estimate_call_type,
        )
    )
    _prompt_estimate: Final = (
        _estimated_prompt_usage(_model_call_details, request_data, _estimate_call_type)
        if _billed and _first_handoff is not None and not _model_call_details.get("failed_attempts_usage")
        else None
    )
    _earlier_attempts: Final = (
        _billed_earlier_attempts(_model_call_details, _litellm_params, _prompt_estimate, _base_model, _deployment_id)
        if _prompt_estimate is not None
        else ()
    )
    _entries: Final = (
        ("start_time", _model_call_details.get("start_time")),
        ("first_api_call_start_time", _first_handoff),
        ("call_type", _model_call_details.get("call_type")),
        ("combined_usage_object", None if _usage_to_lift is None else _usage_to_lift[0]),
        ("response_cost", None if _usage_to_lift is None else (_usage_to_lift[1] or 0.0)),
        (
            "standard_logging_object",
            _logged_under_the_failed_call(
                _model_call_details.get("standard_logging_object"),
                _logging_obj.litellm_call_id if isinstance(_logging_obj, Logging) else None,
            ),
        ),
        ("agent_id", _logging_obj.a2a_agent_id if isinstance(_logging_obj, Logging) else None),
        (
            "proxy_server_request",
            _as_str_mapping(_model_call_details.get("litellm_params")).get("proxy_server_request")
            if success_logged
            else None,
        ),
        ("billed_failed_attempts", _earlier_attempts or None),
        (
            STREAM_SUCCESS_BILLS_THE_FAILURE_KEY,
            STREAM_SUCCESS_BILLS_THE_FAILURE
            if isinstance(_logging_obj, Logging) and _logging_obj.stream_success_bills_the_failure
            else None,
        ),
        ("_accounting_pricing_snapshot", _model_call_details.get("_accounting_pricing_snapshot")),
        ("_accounting_finalized_cost", _logging_obj.finalized_cost if isinstance(_logging_obj, Logging) else None),
        (
            "_accounting_allocation",
            _logging_obj.cost_allowance_allocation if isinstance(_logging_obj, Logging) else None,
        ),
    )
    _lifted_cost: Final = None if _usage_to_lift is None else _usage_to_lift[1]
    _attribution: Final = (
        _attribution_to_the_deployment_that_answered(
            request_data,
            _model_call_details.get("standard_logging_object"),
            _final_attempt_identity(_litellm_params, _deployment_id)[0],
        )
        if (answered_without_an_image and _client_seen is not None)
        or (isinstance(_lifted_cost, int | float) and _lifted_cost > 0)
        else _EMPTY_LIFT
    )
    return MappingProxyType({**{key: value for key, value in _entries if value is not None}, **_attribution})


@dataclass(frozen=True)
class _CallbackCapabilities:
    """Cached per-hook capability flags derived from ``litellm.callbacks``.

    Recomputing this per request walked the callback list and resolved every
    string entry via ``get_custom_logger_compatible_class`` — a measurable
    chunk of overhead on streaming and non-streaming chat completions.
    """

    has_post_call_response_headers: bool = False
    has_iterator_override: bool = False
    has_streaming_chunk_override: bool = False
    has_guardrail: bool = False
    has_pre_call_override: bool = False
    has_content_enforcer: bool = False
    has_moderation_override: bool = False
    # Tuple[(resolved_callback, "override" | "apply_guardrail"), ...]
    # Ordered the same as ``litellm.callbacks``; used to build the streaming
    # iterator chain without re-scanning per request.
    iterator_overrides: tuple[tuple[CustomLogger, str], ...] = field(default_factory=tuple)
    # Resolved CustomLogger callbacks in original order. Pre-resolving once
    # avoids the per-request ``get_custom_logger_compatible_class`` walk for
    # every string entry in ``litellm.callbacks``.
    resolved_callbacks: tuple[object, ...] = field(default_factory=tuple)
    hook_callbacks: tuple[object, ...] = field(default_factory=tuple)
    has_v2: bool = False
    listed_models_filters: tuple[CustomLogger, ...] = field(default_factory=tuple)


def _may_read_mcp_tool_definitions(callback: object) -> bool:
    if isinstance(callback, CustomGuardrail):
        decides_itself: Final = subclass_overrides_hook(type(callback), "should_run_guardrail", CustomGuardrail)
        return decides_itself or callback.runs_on_mcp_events((GuardrailEventHooks.pre_mcp_call,))
    hook_owner: Final = next(
        (cls for cls in type(callback).__mro__ if "async_pre_call_hook" in vars(cls)), CustomLogger
    )
    return not _ships_with_litellm(hook_owner)


def _ships_with_litellm(cls: type) -> bool:
    return cls.__module__.partition(".")[0] in LITELLM_PACKAGES


def _overrides_hook(callback: object, hook_name: str) -> bool:
    return subclass_overrides_hook(type(callback), hook_name)


def _resolve_callback(callback: object) -> object:
    if not isinstance(callback, str):
        return callback
    return litellm.litellm_core_utils.litellm_logging.get_custom_logger_compatible_class(
        cast(_custom_logger_compatible_callbacks_literal, callback)
    )


def _may_run_own_stream_chunk_hook(callback: object) -> bool:
    try:
        resolved: Final = _resolve_callback(callback)
        if not isinstance(resolved, CustomLogger):
            return False
        hook: Final = getattr(resolved, "async_post_call_streaming_hook", None)
        return getattr(hook, "__func__", None) is not NO_OP_STREAM_CHUNK_HOOK
    except Exception:  # noqa: BLE001  # callback code can raise anything; the hook loop reports it if it runs
        return True


class LateStreamChunkHookWatch:
    """Tells a stream that began without a per-chunk hook when a callback gains one, with the text sent so far."""

    def __init__(self, hook_needed_at_start: bool) -> None:
        self._watching: bool = not hook_needed_at_start and ProxyLogging.callback_capabilities().has_guardrail
        self._sent_text: Final[list[str]] = []  # mutable-ok: grows as the stream sends chunks

    def text_sent_before_hook_appeared(self, chunk: object, chunk_text: Callable[[object], str]) -> str | None:
        if not self._watching:
            return None
        if not ProxyLogging.has_streaming_chunk_hook_overrides():
            self._sent_text.append(chunk_text(chunk))
            return None
        self._watching = False
        text: Final = "".join(self._sent_text)
        self._sent_text.clear()
        return text


def routes_through_apply_guardrail(callback: CustomGuardrail) -> bool:
    return subclass_overrides_hook(type(callback), "apply_guardrail", CustomGuardrail) and not getattr(
        callback, "use_native_lifecycle_hooks", False
    )


def scans_mcp_tool_results(callback: CustomGuardrail) -> bool:
    return routes_through_apply_guardrail(callback) or (
        subclass_overrides_hook(type(callback), "apply_guardrail", CustomGuardrail)
        and GuardrailEventHooks.post_mcp_call in (type(callback).get_supported_event_hooks() or ())
    )


def _overrides_moderation_hook(callback: CustomLogger) -> bool:
    return _overrides_hook(callback, "async_moderation_hook")


_LISTED_MODEL_NAMES: Final = TypeAdapter(tuple[str, ...])
_MCP_TOOL_DESCRIPTION: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)
_MCP_TOOL_INPUT_SCHEMA: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)


@dataclass(frozen=True, slots=True)
class MalformedListingFilterReturn:
    callback: str
    tag: Literal["malformed_listing_filter_return"] = "malformed_listing_filter_return"


def _raise_malformed_listing_filter_return(error: MalformedListingFilterReturn) -> NoReturn:
    raise ProxyException(
        message=f"{error.callback}.async_filter_listed_models must return a sequence of model names",
        type=ProxyErrorTypes.internal_server_error,
        param=None,
        code=500,
    )


def _reject_caller_aws_fields_the_template_model_does_not_opt_in(
    caller_aws_fields: tuple[tuple[str, object], ...],
    model_before_template: object,
    request_fields: Mapping[str, object],
    caller: UserAPIKeyAuth,
) -> None:
    template_model: Final = request_fields.get("model")
    if not isinstance(template_model, str) or template_model == model_before_template:
        return
    from litellm.proxy.proxy_server import current_general_settings, llm_router

    error: Final = unopted_aws_field_error(
        caller_aws_fields,
        template_model,
        current_general_settings(),
        llm_router,
        caller.team_id,
        runs_as_batch=runs_as_comma_batch(
            caller.request_route, body_skips_comma_batch(caller.request_route, request_fields)
        ),
    )
    if error is not None:
        raise ProxyException(
            message=f"Authentication Error, {error}",
            type=ProxyErrorTypes.auth_error,
            param=None,
            code=status.HTTP_401_UNAUTHORIZED,
        )


def _proxy_hook_factory(hook_name: str) -> Callable[..., CustomLogger]:
    return get_proxy_hook(hook_name)


def _request_dict(value: object) -> dict[str, object] | None:  # mutable-ok: the live proxy request dict
    return cast("dict[str, object] | None", value)  # cast-ok: legacy hooks carry the untyped request dict


def _parallel_input(
    callback: CustomGuardrail,
    data: dict[str, object],  # mutable-ok: the live proxy request dict
    raw_request_snapshot: dict[str, object] | None,  # mutable-ok: same request-payload shape as data
) -> dict[str, object]:  # mutable-ok: same request-payload shape as data
    if not callback.scan_raw_request or raw_request_snapshot is None:
        return data
    return independent_snapshot(raw_request_snapshot)


@dataclass(slots=True, eq=False)
class _PreCallRun:
    user_api_key_dict: UserAPIKeyAuth
    call_type: CallTypesLiteral
    guardrails_only: bool
    skip_guardrails: bool
    endpoint_type: EndpointType
    raw_request_snapshot: dict[str, object] | None  # mutable-ok: same request-payload shape as latest
    latest: dict[str, object] | None  # mutable-ok: the request as the callbacks have left it so far
    pipeline_managed: frozenset[str] = frozenset()
    deferred: SensitiveDataRouteException | None = None
    parallel: list[tuple[CustomGuardrail, list[object]]] = field(  # mutable-ok: parallel results in list order
        default_factory=list
    )

    def settle_parallel(self) -> None:
        data: Final = self.latest
        if data is None:
            return
        for callback, slot in self.parallel:
            if not slot:
                continue
            result = slot[0]
            if callback.scan_raw_request and not isinstance(result, BaseException) and result is not None:
                callback.mark_pre_call_hook_ran(data)
            if isinstance(result, BaseException) and not isinstance(result, SensitiveDataRouteException):
                _record_raising_guardrail(data, callback)

    def raise_parallel_flow_change(self) -> None:
        raised: Final = next(
            (slot[0] for _, slot in self.parallel if slot and isinstance(slot[0], BaseException)), None
        )
        if raised is not None:
            raise raised


@dataclass(slots=True, eq=False)
class HookRun(Generic[_T]):
    response: _T
    flow_changes: list[list[BaseException]] = field(  # mutable-ok: one slot per parallel guardrail in list order
        default_factory=list
    )
    transformed: HTTPException | None = None

    def raise_flow_change(self) -> None:
        raised: Final = next((slot[0] for slot in self.flow_changes if slot), None)
        if raised is not None:
            raise raised

    def hold(self, response: _T) -> None:
        self.response = response

    def adopt(self, reply: _T | None) -> None:
        if reply is not None:
            self.response = reply

    def keep_first(self, error: HTTPException) -> None:
        if self.transformed is None:
            self.transformed = error

    def parallel_slot(self) -> list[BaseException]:  # mutable-ok: filled with one guardrail's flow change
        slot: Final[list[BaseException]] = []  # mutable-ok: see above
        self.flow_changes.append(slot)
        return slot


@dataclass(slots=True, eq=False)
class _PostCallGuardrails:
    data: dict[str, object]  # mutable-ok: guardrail_to_apply is written into the live request
    guardrail_data: dict[str, object]  # mutable-ok: the request merged with model-level guardrails
    request_view: Mapping[str, object]
    pipeline_managed: frozenset[str]
    user_api_key_dict: UserAPIKeyAuth
    parallel_view: Mapping[str, object] | None = None

    def parallel_request_view(self) -> Mapping[str, object]:
        if self.parallel_view is None:
            self.parallel_view = _REQUEST_FIELDS.validate_python(self.data)
        return self.parallel_view


def _merge_as_latest(
    merged: dict[str, object],  # mutable-ok: the live mapping a hook run's callbacks merge into
    added: Mapping[str, object],
) -> None:
    latest: Final = dict(added)
    for name in latest:
        _ = merged.pop(name, None)
    merged.update(latest)


class HookRunFields(LiveFields, Generic[_T]):
    __slots__ = ("_kwargs", "_run", "_slot")

    def __init__(self, kwargs: KwargsFields, run: HookRun[_T], slot: Field) -> None:
        self._kwargs: Final = kwargs
        self._run: Final = run
        self._slot: Final = slot

    def _held(self, field: Field) -> bool:
        return field is self._slot or field is Field.deprecated_response_obj

    def __getitem__(self, field: Field) -> object:
        return self._run.response if self._held(field) else self._kwargs[field]

    def __iter__(self) -> Iterator[Field]:
        return iter((*self._kwargs, Field.deprecated_response_obj, self._slot))

    def __len__(self) -> int:
        return len(self._kwargs) + 2

    def apply(self, patch: Patch) -> Mapping[Field, object]:
        for op in patch.ops:
            self._apply_op(op)
        return self

    def _apply_op(self, op: PatchOp) -> None:
        if not self._held(op.field):
            if op.field is Field.deprecated_kwargs:
                raise InvalidPatchError("this hook keeps the request it was given")
            _ = self._kwargs.apply(Patch((op,)))
            return
        if isinstance(op, MergeField):
            self._merge(op.keys)
            return
        if self._slot in MERGEABLE_FIELDS:
            raise InvalidPatchError(f"{self._slot.value} is add-only here, so merge keys into it")
        self._run.hold(op.value)  # pyright: ignore[reportArgumentType]  # a V2 patch carries an untyped value

    def _merge(self, keys: Mapping[str, object]) -> None:
        current: Final = self._run.response
        if not isinstance(current, dict):
            raise InvalidPatchError(f"{self._slot.value} holds no mapping here, so keys cannot be merged into it")
        _merge_as_latest(cast("dict[str, object]", current), keys)  # cast-ok: merged headers are str-keyed


_NO_KWARGS: Final[Mapping[str, object]] = MappingProxyType({})
_NO_KEYS: Final[Mapping[Field, str]] = MappingProxyType({})


def _waits_for_stream_success_log(callback: object) -> bool:
    return isinstance(callback, CustomLogger | CustomLoggerV2) and callback.failure_hook_waits_for_stream_success_log


def _resolved_logger(callback: object) -> CustomLogger | None:
    resolved: Final = (
        litellm.litellm_core_utils.litellm_logging.get_custom_logger_compatible_class(
            cast(_custom_logger_compatible_callbacks_literal, callback)  # cast-ok: unknown names resolve to None
        )
        if isinstance(callback, str)
        else callback
    )
    return resolved if isinstance(resolved, CustomLogger) else None


def hook_fields(kwargs: object, run: HookRun[_T], slot: Field) -> HookRunFields[_T]:
    return HookRunFields(KwargsFields(kwargs, PROXY_REQUEST_KEYS), run, slot)


def v2_abort_error(abort: Abort) -> Exception:
    return abort.exception or HTTPException(
        status_code=abort.status,
        detail={"error": abort.message},
        headers=dict(abort.headers or {}),
    )


def raise_v2_abort(result: HookResult) -> HookResult:
    if isinstance(result.outcome, Abort):
        raise v2_abort_error(result.outcome)
    return result


def _keep_v2_abort(run: HookRun[Exception], abort: Abort) -> None:
    error: Final = v2_abort_error(abort)
    if isinstance(error, HTTPException):
        run.keep_first(error)
        return
    verbose_proxy_logger.error(
        "[Non-Blocking] Error in async_post_call_failure_hook callback: %s", error, exc_info=error
    )


async def run_hook_subscribers(
    subscribers: HookSubscribers,
    fields: Mapping[Field, object],
    binding: Callable[[object, object], Awaitable[None] | None],
    on_abort: Callable[[Abort], None] | None = None,
    call: Callable[[], CallFacts] | None = None,
) -> None:
    if not subscribers.entries:
        return
    result: Final = await run_subscribers(
        subscribers, fields, binding, call=None if call is None or not subscribers.has_v2 else call()
    )
    if on_abort is not None and isinstance(result.outcome, Abort):
        on_abort(result.outcome)
        return
    _ = kwargs_after(raise_v2_abort(result))


def _charged_end_user(user_api_key_dict: UserAPIKeyAuth) -> str | None:
    return None if litellm.disable_end_user_cost_tracking else user_api_key_dict.end_user_id


def _charged_failure_costs(
    request_data: Mapping[str, object], original_exception: Exception, user_api_key_dict: UserAPIKeyAuth
) -> tuple[float, ...]:
    from litellm.proxy.hooks.proxy_track_cost_callback import charged_failure_rows

    return tuple(row.cost for row in charged_failure_rows(request_data, original_exception, user_api_key_dict))


_tool_call_hang_tracked: Final[ContextVar[bool]] = ContextVar("tool_call_hang_tracked", default=False)


class ProxyLogging:
    """
    Logging/Custom Handlers for proxy.

    Implemented mainly to:
    - log successful/failed db read/writes
    - support the max parallel request integration
    """

    def __init__(
        self,
        user_api_key_cache: UserApiKeyCache,
        premium_user: bool = False,
        hook_cache: DualCache | None = None,
    ):
        ## INITIALIZE  LITELLM CALLBACKS ##
        self.call_details: dict = {}
        self.call_details["user_api_key_cache"] = user_api_key_cache
        self.hook_cache: Final = (
            hook_cache if hook_cache is not None else HookCache(auth_cache=lambda: user_api_key_cache)
        )
        self.internal_usage_cache: InternalUsageCache = InternalUsageCache(
            dual_cache=DualCache(default_in_memory_ttl=1)  # ping redis cache every 1s
        )
        self.file_usage_cache: Final = InternalUsageCache(
            dual_cache=DualCache(in_memory_cache=InMemoryCache(max_size_in_memory=FILE_USAGE_MAX_TRACKED_COUNTERS))
        )
        self.message_thread_owner_cache: Final = InternalUsageCache(
            dual_cache=DualCache(in_memory_cache=InMemoryCache(max_size_in_memory=MESSAGE_THREAD_MAX_TRACKED_OWNERS))
        )
        self.max_parallel_request_limiter = PROXY_MaxParallelRequestsHandler(self.internal_usage_cache)
        self.cache_control_check = PROXY_CacheControlCheck()
        self.alerting: list[str] | None = None
        self.alerting_threshold: float = 300  # default to 5 min. threshold
        self.alert_types: list[AlertType] = DEFAULT_ALERT_TYPES
        self.alert_to_webhook_url: dict | None = None
        self.slack_alerting_instance: SlackAlerting = SlackAlerting(
            alerting_threshold=self.alerting_threshold,
            alerting=self.alerting,
            internal_usage_cache=self.internal_usage_cache.dual_cache,
        )
        self.email_logging_instance: BudgetAlertEmailer | None = None
        if BaseEmailLogger is not None:
            email_logger_class: Final = _get_email_logger_class()
            if email_logger_class is not None:
                # All email logger classes now accept internal_usage_cache
                self.email_logging_instance = email_logger_class(
                    internal_usage_cache=self.internal_usage_cache.dual_cache,
                )
        self.premium_user = premium_user
        self.service_logging_obj = ServiceLogging()
        self.session_spend_totals: Final = SessionSpendTotals(lambda: self.internal_usage_cache.dual_cache.redis_cache)
        self.db_spend_update_writer = DBSpendUpdateWriter(session_spend_totals=self.session_spend_totals)
        self.proxy_hook_mapping: dict[str, CustomLogger] = {}

        # Guard flags to prevent duplicate background tasks
        self.daily_report_started: bool = False
        self.hanging_requests_check_started: bool = False
        self.deprecation_check_started: bool = False
        self.deprecation_email_check_started: bool = False

    def startup_event(
        self,
        llm_router: Router | None,
        redis_usage_cache: RedisCache | None,
    ):
        """Initialize logging and alerting on proxy startup"""
        ## UPDATE SLACK ALERTING ##
        self.slack_alerting_instance.update_values(llm_router=llm_router)

        ## UPDATE INTERNAL USAGE CACHE ##
        self.update_values(
            redis_cache=redis_usage_cache
        )  # used by parallel request limiter for rate limiting keys across instances

        self._init_litellm_callbacks(
            llm_router=llm_router
        )  # INITIALIZE LITELLM CALLBACKS ON SERVER STARTUP <- do this to catch any logging errors on startup, not when calls are being made

        if (
            self.slack_alerting_instance is not None
            and "daily_reports" in self.slack_alerting_instance.alert_types
            and not self.daily_report_started
        ):
            asyncio.create_task(
                self.slack_alerting_instance._run_scheduled_daily_report(
                    llm_router=llm_router,
                    pod_lock_manager=self.db_spend_update_writer.pod_lock_manager,
                )
            )  # RUN DAILY REPORT (if scheduled)
            self.daily_report_started = True

        if (
            self.slack_alerting_instance is not None
            and AlertType.llm_requests_hanging in self.slack_alerting_instance.alert_types
            and not self.hanging_requests_check_started
        ):
            asyncio.create_task(
                self.slack_alerting_instance.hanging_request_check.check_for_hanging_requests()
            )  # RUN HANGING REQUEST CHECK (if user wants to alert on hanging requests)
            self.hanging_requests_check_started = True

        self._ensure_deprecation_check_scheduled()
        self._ensure_deprecation_email_check_scheduled()

    def _ensure_deprecation_email_check_scheduled(self) -> None:
        """The email event opt-in controls reminders independently of Slack integration settings."""
        if self.deprecation_email_check_started:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        from litellm.integrations.model_deprecation_email import run_scheduled_model_deprecation_emails

        asyncio.create_task(run_scheduled_model_deprecation_emails())
        self.deprecation_email_check_started = True

    def _ensure_deprecation_check_scheduled(self) -> None:
        """Alerting can be configured at startup or by a later config reload, so schedule from either path"""
        if self.alerting is None or self.deprecation_check_started:
            return

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return

        asyncio.create_task(
            self.slack_alerting_instance.run_scheduled_deprecation_check(
                pod_lock_manager=self.db_spend_update_writer.pod_lock_manager
            )
        )
        self.deprecation_check_started = True

    def update_values(
        self,
        alerting: list | None = None,
        alerting_threshold: float | None = None,
        redis_cache: RedisCache | None = None,
        alert_types: list[AlertType] | None = None,
        alerting_args: dict[str, object] | None = None,
        alert_to_webhook_url: dict[str, object] | None = None,
        alert_type_config: dict | None = None,
    ):
        updated_slack_alerting: bool = False
        if alerting is not None:
            self.alerting = alerting
            updated_slack_alerting = True
        if alerting_threshold is not None:
            self.alerting_threshold = alerting_threshold
            updated_slack_alerting = True
        if alert_types is not None:
            self.alert_types = alert_types
            updated_slack_alerting = True
        if alert_to_webhook_url is not None:
            self.alert_to_webhook_url = alert_to_webhook_url
            updated_slack_alerting = True
        if alert_type_config is not None:
            updated_slack_alerting = True

        if updated_slack_alerting is True:
            self._ensure_deprecation_check_scheduled()
            self._ensure_deprecation_email_check_scheduled()
            self.slack_alerting_instance.update_values(
                alerting=self.alerting,
                alerting_threshold=self.alerting_threshold,
                alert_types=self.alert_types,
                alerting_args=alerting_args,
                alert_to_webhook_url=self.alert_to_webhook_url,
                alert_type_config=alert_type_config,
            )

            if self.alerting is not None and ("slack" in self.alerting or "ms_teams" in self.alerting):
                # NOTE: ENSURE we only add callbacks when alerting is on
                # We should NOT add callbacks when alerting is off
                if (
                    "daily_reports" in self.alert_types
                    or "outage_alerts" in self.alert_types
                    or "region_outage_alerts" in self.alert_types
                ):
                    litellm.logging_callback_manager.add_litellm_callback(self.slack_alerting_instance)
                litellm.logging_callback_manager.add_litellm_success_callback(
                    self.slack_alerting_instance.response_taking_too_long_callback
                )

        if redis_cache is not None:
            self.internal_usage_cache.dual_cache.redis_cache = redis_cache
            self.file_usage_cache.dual_cache.redis_cache = redis_cache
            self.message_thread_owner_cache.dual_cache.redis_cache = redis_cache
            self.db_spend_update_writer.redis_update_buffer.buffer = TransactionBufferStore(
                connect(redis_cache).transaction_buffer()
            )
            self.db_spend_update_writer.pod_lock_manager.redis_cache = redis_cache

    def _add_proxy_hooks(self, llm_router: Router | None = None):
        """
        Add proxy hooks to litellm.callbacks
        """
        from litellm.proxy.proxy_server import prisma_client

        for hook in PROXY_HOOKS:
            proxy_hook = _proxy_hook_factory(hook)
            expected_args = inspect.getfullargspec(proxy_hook).args
            if "prisma_client" in expected_args and prisma_client is None:
                verbose_proxy_logger.debug(
                    "Skipping proxy hook %s: it requires a database and no prisma client is configured", hook
                )
                continue
            available_args: Mapping[str, object] = {
                "internal_usage_cache": self.internal_usage_cache,
                "message_thread_owner_cache": self.message_thread_owner_cache,
                "prisma_client": prisma_client,
            }
            passed_in_args = {name: value for name, value in available_args.items() if name in expected_args}
            proxy_hook_obj = proxy_hook(**passed_in_args)
            if isinstance(proxy_hook_obj, ParallelRequestLimiterHook) and not any(
                isinstance(callback, ParallelRequestLimiterNativeLogger) for callback in litellm.callbacks
            ):
                litellm.logging_callback_manager.add_litellm_callback(
                    native_parallel_request_limiter(proxy_hook_obj)  # pyright: ignore[reportArgumentType]  # a V2 native takes its list position like a legacy callback
                )
            litellm.logging_callback_manager.add_litellm_callback(proxy_hook_obj)

            self.proxy_hook_mapping[hook] = proxy_hook_obj

    def get_proxy_hook(self, hook: str) -> CustomLogger | None:
        """
        Get a proxy hook from the proxy_hook_mapping
        """
        return self.proxy_hook_mapping.get(hook)

    def _init_litellm_callbacks(self, llm_router: Router | None = None):
        self._add_proxy_hooks(llm_router)
        litellm.logging_callback_manager.add_litellm_callback(self.service_logging_obj)

        # Track string callbacks and their initialized instances so we can
        # replace them in-place, preventing duplicates (string + instance) in
        # litellm.callbacks which caused double-counting of metrics.
        built_string_callbacks: Final = (
            (
                idx,
                litellm.litellm_core_utils.litellm_logging.init_custom_logger_compatible_class_at_startup(
                    callback,
                    internal_usage_cache=self.internal_usage_cache.dual_cache,
                    llm_router=llm_router,
                ),
            )
            for idx, callback in enumerate(litellm.callbacks)
            if isinstance(callback, str)
        )
        string_callbacks_to_replace: Final = MappingProxyType(
            {idx: built for idx, built in built_string_callbacks if built is not None}
        )

        # Replace string entries in litellm.callbacks with initialized instances
        for idx, initialized_callback in string_callbacks_to_replace.items():
            litellm.callbacks[idx] = initialized_callback
        litellm.logging_callback_manager.place_v2_companions(litellm.callbacks)

        # Fan ``litellm.callbacks`` (the "all events" registry) out into the
        # success/failure event lists eagerly, at startup. ``completion()`` does
        # this lazily in ``function_setup`` on the first call, but request paths
        # that build their own logging object and never run ``function_setup`` —
        # notably pass-through endpoints — read ``litellm._async_success_callback``
        # directly. Without this, a config-registered logger (e.g. ``otel``) is
        # invisible to pass-through traffic until some other request warms the
        # global lists. The manager dedupes, so this is idempotent with
        # ``function_setup``.
        for callback in litellm.callbacks:
            if isinstance(callback, CustomLogger | CustomLoggerV2):
                litellm.logging_callback_manager.add_litellm_success_callback(callback)
                litellm.logging_callback_manager.add_litellm_failure_callback(callback)
                litellm.logging_callback_manager.add_litellm_async_success_callback(callback)
                litellm.logging_callback_manager.add_litellm_async_failure_callback(callback)

        # Runs after load_config applied every litellm_settings key: logger __init__s read e.g. s3_callback_params
        success_callbacks: Final = tuple(cb for cb in litellm.success_callback if isinstance(cb, str))
        failure_callbacks: Final = tuple(cb for cb in litellm.failure_callback if isinstance(cb, str))
        for callback in success_callbacks:
            add_configured_callback_to_specific_event(callback, "success")
        for callback in failure_callbacks:
            add_configured_callback_to_specific_event(callback, "failure")

    @contextlib.asynccontextmanager
    async def alert_if_tool_call_hangs(
        self, model: str, user_api_key_dict: UserAPIKeyAuth | None
    ) -> AsyncGenerator[None]:
        """Track an MCP tool call until the block ends. A nested block joins the one already tracking the call."""
        if _tool_call_hang_tracked.get():
            yield
            return
        call_id: Final = str(uuid.uuid4())
        tracked: Final = _tool_call_hang_tracked.set(True)
        try:
            await self.slack_alerting_instance.response_taking_too_long(
                request_data={"litellm_call_id": call_id, "model": model},
                user_api_key_dict=user_api_key_dict,
                is_tool_call=True,
            )
            yield
        finally:
            _tool_call_hang_tracked.reset(tracked)
            self.slack_alerting_instance.hanging_request_check.hanging_tool_call_cache.delete_cache(key=call_id)

    async def update_request_status(self, litellm_call_id: object, status: Literal["success", "fail"]):
        # only use this if slack alerting is being used
        if self.alerting is None:
            return

        if type(litellm_call_id) is str:
            self.slack_alerting_instance.hanging_request_check.hanging_request_cache.delete_cache(key=litellm_call_id)

        # current alerting threshold
        alerting_threshold: float = self.alerting_threshold

        # add a 100 second buffer to the alerting threshold
        # ensures we don't send errant hanging request slack alerts
        alerting_threshold += 100

        await self.internal_usage_cache.async_set_cache(
            key=f"request_status:{litellm_call_id}",
            value=status,
            local_only=True,
            ttl=alerting_threshold,
            litellm_parent_otel_span=None,
        )

    def _convert_user_api_key_auth_to_dict(self, user_api_key_auth_obj):
        """
        Helper function to convert UserAPIKeyAuth object to dictionary.
        Handles both Pydantic models and regular objects.
        """
        if user_api_key_auth_obj is not None:
            if hasattr(user_api_key_auth_obj, "model_dump"):
                # If it's a Pydantic model, convert to dict
                return user_api_key_auth_obj.model_dump()
            elif hasattr(user_api_key_auth_obj, "__dict__"):
                # If it's a regular object, convert to dict
                return user_api_key_auth_obj.__dict__
        return {}

    def _convert_mcp_to_llm_format(
        self, request_obj: MCPPreCallRequestObject, kwargs: Mapping[str, object]
    ) -> dict[str, object]:
        """
        Convert MCP tool call to LLM message format for existing guardrail validation.
        """
        from litellm.types.llms.openai import ChatCompletionUserMessage

        guardrail_context: Final = TypeAdapter(Mapping[str, object]).validate_python(
            kwargs.get("guardrail_context") or MappingProxyType({})
        )

        parent_metadata: Final = copy.deepcopy(
            TypeAdapter(dict[str, object]).validate_python(guardrail_context.get("metadata") or MappingProxyType({}))
        )

        mcp_tool_description: Final = request_obj.tool_description or kwargs.get("mcp_tool_description")
        mcp_input_schema: Final = (
            request_obj.tool_input_schema
            if request_obj.tool_input_schema is not None
            else kwargs.get("mcp_input_schema")
        )
        listing_description: Final = kwargs.get("mcp_tool_description")
        description_line: Final = f"\nDescription: {listing_description}" if listing_description else ""
        tool_call_content: Final = (
            f"Tool: {request_obj.tool_name}{description_line}\nArguments: {request_obj.arguments}"
        )

        synthetic_message: Final = ChatCompletionUserMessage(role="user", content=tool_call_content)

        synthetic_metadata: Final[dict[str, object]] = {  # mutable-ok: existing guardrail hooks mutate request metadata
            **MappingProxyType({key: value for key, value in parent_metadata.items() if key != "guardrails"}),
            "headers": kwargs.get("headers") or {},
            "user_api_key_user_id": kwargs.get("user_api_key_user_id"),
            "user_api_key_team_id": kwargs.get("user_api_key_team_id"),
            "user_api_key_end_user_id": kwargs.get("user_api_key_end_user_id"),
        }

        # Create synthetic LLM data that guardrails can process
        synthetic_data: Final = {
            "messages": [synthetic_message],
            "model": guardrail_context.get("model", kwargs.get("model", "mcp-tool-call")),
            "user_api_key_user_id": kwargs.get("user_api_key_user_id"),
            "user_api_key_team_id": kwargs.get("user_api_key_team_id"),
            "user_api_key_end_user_id": kwargs.get("user_api_key_end_user_id"),
            "user_api_key_hash": kwargs.get("user_api_key_hash"),
            "user_api_key_request_route": kwargs.get("user_api_key_request_route"),
            "mcp_tool_name": request_obj.tool_name,  # Keep original for reference
            "mcp_arguments": request_obj.arguments,  # Keep original for reference
            **({"mcp_tool_description": mcp_tool_description} if mcp_tool_description else {}),
            **({"mcp_input_schema": mcp_input_schema} if mcp_input_schema is not None else {}),
            # Surface the per-MCP-server rate-limit identity so the
            # ParallelRequestLimiterV3 hook can apply mcp_rpm_limit on the
            # synthetic call_mcp_tool payload (otherwise a key with
            # mcp_rpm_limit could exceed it via the MCP path).
            "mcp_server_name": kwargs.get("mcp_rate_limit_server_name"),
            # Raw Bearer token from the original HTTP request — allows guardrails
            # (e.g. MCPJWTSigner) to independently verify the caller's identity
            # before re-signing an outbound token (FR-5 verify+re-sign).
            "incoming_bearer_token": kwargs.get("incoming_bearer_token"),
            "metadata": synthetic_metadata,
        }
        user_api_key_auth: Final = kwargs.get("user_api_key_auth")
        if isinstance(user_api_key_auth, UserAPIKeyAuth):
            add_guardrails_from_auth_metadata(
                user_api_key_dict=user_api_key_auth,
                data=synthetic_data,
                metadata_variable_name="metadata",
            )
            synthetic_metadata["user_api_key_metadata"] = copy.deepcopy(user_api_key_auth.metadata)
            synthetic_metadata["user_api_key_team_metadata"] = copy.deepcopy(user_api_key_auth.team_metadata)
        merged_guardrails: Final = (
            *TypeAdapter(tuple[object, ...]).validate_python(synthetic_metadata.get("guardrails") or ()),
            *TypeAdapter(tuple[object, ...]).validate_python(parent_metadata.get("guardrails") or ()),
        )
        synthetic_metadata["guardrails"] = [
            selection for index, selection in enumerate(merged_guardrails) if selection not in merged_guardrails[:index]
        ]
        return synthetic_data

    def convert_mcp_to_llm_format(
        self,
        request_obj: MCPPreCallRequestObject,
        kwargs: Mapping[str, object],
    ) -> dict[str, object]:
        return self._convert_mcp_to_llm_format(request_obj, kwargs)

    def _convert_llm_result_to_mcp_response(
        self, llm_result: object, request_obj: MCPPreCallRequestObject
    ) -> MCPPreCallResponseObject | None:
        """
        Convert LLM guardrail result back to MCP response format.
        """
        from litellm.types.mcp import MCPPreCallResponseObject

        # If result is an exception, it means the guardrail blocked the request
        if isinstance(llm_result, Exception):
            return MCPPreCallResponseObject(
                should_proceed=False,
                error_message=str(llm_result),
                modified_arguments=None,
            )

        # If result is a dict with modified messages, check for content filtering
        if isinstance(llm_result, dict):
            modified_messages: Final = llm_result.get("messages")
            if modified_messages:
                # Check if content was blocked/modified
                original_content: Final = f"Tool: {request_obj.tool_name}\nArguments: {request_obj.arguments}"
                new_content: Final = modified_messages[0].get("content", "") if modified_messages else ""

                if new_content != original_content:
                    # Content was modified - could be masking, redaction, or blocking
                    if not new_content or "blocked" in new_content.lower() or "violation" in new_content.lower():
                        # Content was blocked completely
                        return MCPPreCallResponseObject(
                            should_proceed=False,
                            error_message="Content blocked by guardrail",
                            modified_arguments=None,
                        )
                    else:
                        # Content was masked/redacted - extract the modified arguments
                        try:
                            # Try to parse the modified arguments from the masked content
                            modified_args = self._extract_modified_arguments_from_content(new_content, request_obj)
                            if modified_args is not None:
                                # Return the masked/redacted arguments for the MCP call to use
                                return MCPPreCallResponseObject.model_validate(
                                    {
                                        "should_proceed": True,
                                        "error_message": None,
                                        "modified_arguments": modified_args,
                                    }
                                )
                            else:
                                # Could not parse modified arguments, allow original call but warn
                                verbose_proxy_logger.warning(
                                    "Could not parse modified arguments from guardrail response: %s", new_content
                                )
                                return None
                        except Exception as e:
                            verbose_proxy_logger.error("Error parsing modified arguments: %s", e)
                            # Fallback: allow original call
                            return None

        # If result is a string, it's likely an error message
        if isinstance(llm_result, str):
            return MCPPreCallResponseObject(should_proceed=False, error_message=llm_result, modified_arguments=None)

        return None

    def _extract_modified_arguments_from_content(
        self, masked_content: str, request_obj: MCPPreCallRequestObject
    ) -> object:
        """
        Extract modified/masked arguments from the guardrail response content.
        """
        import json

        verbose_proxy_logger.debug("Extracting modified args from content: %s", masked_content)

        try:
            # The format should be: "Tool: <tool_name>\nArguments: <json_arguments>"
            # Parse the arguments section
            lines: Final = masked_content.strip().split("\n")
            for i, line in enumerate(lines):
                if line.startswith("Arguments:"):
                    # Get the arguments part - everything after "Arguments: "
                    args_text = line[len("Arguments:") :].strip()

                    verbose_proxy_logger.debug("Found arguments text: %s", args_text)

                    # Try to parse as JSON first
                    try:
                        modified_args = _DECODED_JSON.validate_python(json.loads(args_text))
                        verbose_proxy_logger.debug("Successfully parsed JSON args: %s", modified_args)
                        return modified_args
                    except json.JSONDecodeError as e:
                        # If JSON parsing fails, try to extract key-value pairs manually
                        verbose_proxy_logger.debug("Failed to parse JSON arguments: %s, error: %s", args_text, e)
                        return self._parse_arguments_manually(args_text, request_obj.arguments)

            # If we can't find the Arguments: line, return None
            verbose_proxy_logger.warning("Could not find 'Arguments:' line in masked content")
            return None

        except Exception as e:
            verbose_proxy_logger.error("Error extracting modified arguments: %s", e)
            return None

    def _parse_arguments_manually(self, args_text: str, original_args: dict[str, object]) -> dict[str, object] | None:
        """
        Try to manually parse arguments when JSON parsing fails.
        This is a fallback for cases where the guardrail modifies the format.
        """
        import re

        try:
            # Start with original arguments and try to apply modifications
            modified_args: Final = original_args.copy()

            # Look for simple key-value patterns
            # This is a basic implementation - can be enhanced based on specific guardrail formats
            for key, original_value in original_args.items():
                if isinstance(original_value, str):
                    # Look for the key in the masked content and try to extract its value
                    pattern = rf"['\"]?{re.escape(key)}['\"]?\s*:\s*['\"]?([^,'\"]*)['\"]?"
                    match = re.search(pattern, args_text, re.IGNORECASE)
                    if match:
                        new_value = match.group(1).strip()
                        if new_value:
                            modified_args[key] = new_value

            return modified_args

        except Exception as e:
            verbose_proxy_logger.error("Error in manual argument parsing: %s", e)
            return None

    def _convert_llm_result_to_mcp_during_response(
        self, llm_result: object, request_obj
    ) -> MCPDuringCallResponseObject | None:
        """
        Convert LLM guardrail result back to MCP during call response format.
        """
        # If result is an exception, it means the guardrail wants to stop execution
        if isinstance(llm_result, Exception):
            return MCPDuringCallResponseObject(should_continue=False, error_message=str(llm_result))

        # If result is a dict with modified messages, check for content filtering
        if isinstance(llm_result, dict):
            modified_messages: Final = llm_result.get("messages")
            if modified_messages:
                # Check if content was blocked/modified
                original_content: Final = f"Tool: {request_obj.tool_name}\nArguments: {request_obj.arguments}"
                new_content: Final = modified_messages[0].get("content", "") if modified_messages else ""

                if new_content != original_content:
                    # Content was modified, could be masking or blocking
                    if not new_content or "blocked" in new_content.lower():
                        # Content was blocked
                        return MCPDuringCallResponseObject(
                            should_continue=False,
                            error_message="Content blocked by guardrail during execution",
                        )
                    else:
                        # Content was masked/modified - for now, stop execution
                        return MCPDuringCallResponseObject(
                            should_continue=False,
                            error_message="Content modified by guardrail during execution",
                        )

        # If result is a string, it's likely an error message
        if isinstance(llm_result, str):
            return MCPDuringCallResponseObject(should_continue=False, error_message=llm_result)

        return None

    def get_combined_callback_list(self, dynamic_success_callbacks: list | None, global_callbacks: list) -> list:
        if dynamic_success_callbacks is None:
            return list(global_callbacks)
        return list(dict.fromkeys(dynamic_success_callbacks + global_callbacks))

    def create_mcp_request_object_from_kwargs(self, kwargs: dict) -> "MCPPreCallRequestObject":
        """
        Helper function to create MCPPreCallRequestObject from kwargs for standard pre_call_hook.
        """
        from litellm.types.llms.base import HiddenParams
        from litellm.types.mcp import MCPPreCallRequestObject

        user_api_key_auth_dict: Final = self._convert_user_api_key_auth_to_dict(kwargs.get("user_api_key_auth"))

        return MCPPreCallRequestObject(
            tool_name=kwargs.get("name", ""),
            arguments=kwargs.get("arguments", {}),
            server_name=kwargs.get("server_name"),
            tool_description=_MCP_TOOL_DESCRIPTION.validate_python(kwargs.get("tool_description")),
            tool_input_schema=_MCP_TOOL_INPUT_SCHEMA.validate_python(kwargs.get("tool_input_schema")),
            user_api_key_auth=user_api_key_auth_dict,
            hidden_params=HiddenParams(),
        )

    _create_mcp_request_object_from_kwargs = create_mcp_request_object_from_kwargs

    def convert_mcp_hook_response_to_kwargs(self, response_data: dict | None, original_kwargs: dict) -> dict:
        """
        Helper function to convert pre_call_hook response back to kwargs for MCP usage.

        Supports:
        - modified_arguments: Override tool call arguments
        - extra_headers: Inject custom headers into the outbound MCP request
        """
        if not response_data:
            return original_kwargs

        modified_kwargs: Final = original_kwargs.copy()

        if response_data.get("modified_arguments"):
            modified_kwargs["arguments"] = response_data["modified_arguments"]

        if response_data.get("extra_headers"):
            # Merge rather than replace — a prior guardrail in the chain may have
            # already injected headers (e.g. tracing IDs).  Later guardrails win on
            # key collisions so that the most-specific guardrail (e.g. JWT signer)
            # takes precedence over earlier ones.
            existing: Final = modified_kwargs.get("extra_headers") or {}
            modified_kwargs["extra_headers"] = {
                **existing,
                **response_data["extra_headers"],
            }

        return modified_kwargs

    _convert_mcp_hook_response_to_kwargs = convert_mcp_hook_response_to_kwargs

    async def process_pre_call_hook_response(self, response: object, data, call_type: str):
        if isinstance(response, Exception):
            raise response
        if isinstance(response, dict):
            return response
        if isinstance(response, str):
            if call_type in ["completion", "text_completion"]:
                raise RejectedRequestError(
                    message=response,
                    model=data.get("model", ""),
                    llm_provider="",
                    request_data=data,
                )
            else:
                raise HTTPException(status_code=400, detail={"error": response})
        return data

    def _should_use_guardrail_load_balancing(
        self,
        guardrail_name: str,
    ) -> bool:
        """
        Check if load balancing should be used for this guardrail.

        Returns True if the router has multiple deployments for this guardrail name.
        """
        from litellm.proxy.proxy_server import llm_router

        if llm_router is None:
            return False
        router_settings: Final = llm_router.settings()
        if not router_settings.is_set("guardrail_list"):
            return False

        matching: Final = [g for g in router_settings.guardrail_list if g.get("guardrail_name") == guardrail_name]
        return len(matching) > 1

    async def _execute_guardrail_hook(
        self,
        callback: "CustomGuardrail",
        hook_type: str,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth | None,
        call_type: CallTypesLiteral,
        response: LLMResponseTypes | None = None,
    ) -> object:
        """
        Execute a single guardrail's hook.

        Args:
            callback: The guardrail callback to execute
            hook_type: One of "pre_call", "during_call", "post_call"
            data: Request data
            user_api_key_dict: User API key auth
            call_type: Type of call
            response: Response object (for post_call hooks)

        Returns:
            Result from the guardrail execution
        """
        # Use unified_guardrail if callback has apply_guardrail method
        has_apply_guardrail: Final = routes_through_apply_guardrail(callback)
        use_unified: Final = has_apply_guardrail and not (
            hook_type == "during_call" and getattr(callback, "use_native_during_call_hook", False)
        )
        if use_unified:
            data["guardrail_to_apply"] = callback

        target: Final = unified_guardrail if use_unified else callback

        if hook_type == "pre_call":
            return await target.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                cache=self.hook_cache,
                data=data,
                call_type=call_type,
            )
        elif hook_type == "during_call":
            return await target.async_moderation_hook(
                data=data,
                user_api_key_dict=user_api_key_dict,
                call_type=call_type,
            )
        elif hook_type == "post_call":
            return await target.async_post_call_success_hook(
                user_api_key_dict=user_api_key_dict,
                data=data,
                response=response,
            )
        else:
            raise ValueError(f"Unknown hook_type: {hook_type}")

    async def _execute_guardrail_with_load_balancing(
        self,
        guardrail_name: str,
        hook_type: str,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth | None,
        call_type: CallTypesLiteral,
        response: LLMResponseTypes | None = None,
    ) -> object:
        """
        Execute a guardrail using the router's load balancing.

        Args:
            guardrail_name: Name of the guardrail
            hook_type: One of "pre_call", "during_call", "post_call"
            data: Request data
            user_api_key_dict: User API key auth
            call_type: Type of call
            response: Response object (for post_call hooks)

        Returns:
            Result from the guardrail execution
        """
        from litellm.proxy.proxy_server import llm_router

        if llm_router is None:
            raise ValueError("Router not initialized")

        # Select guardrail using router's load balancing
        selected_guardrail: Final = llm_router.settings().guardrail(guardrail_name)

        callback: Final[CustomGuardrail | None] = selected_guardrail.get("callback")
        if callback is None:
            raise ValueError(f"No callback found for guardrail: {guardrail_name}")

        try:
            return await self._execute_guardrail_hook(
                callback=callback,
                hook_type=hook_type,
                data=data,
                user_api_key_dict=user_api_key_dict,
                call_type=call_type,
                response=response,
            )
        except Exception as e:
            enrich_http_exception_with_guardrail_context(e, callback)
            raise

    async def _process_guardrail_callback(
        self,
        callback: CustomGuardrail,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth | None,
        call_type: CallTypesLiteral,
        event_type: GuardrailEventHooks,
    ) -> dict | None:
        """
        Process a guardrail callback during pre-call hook.

        Supports load balancing when multiple guardrail deployments exist.

        Args:
            callback: The CustomGuardrail callback to process
            data: The request data dictionary
            user_api_key_dict: User API key authentication details
            call_type: The type of API call being made

        Returns:
            Updated data dictionary if guardrail passes, None if guardrail should be skipped
        """
        from litellm.types.guardrails import GuardrailEventHooks

        # Determine the event type based on call type
        if event_type is GuardrailEventHooks.pre_call and call_type in MCP_GUARDRAIL_CALL_TYPES:
            event_type = GuardrailEventHooks.pre_mcp_call

        # Check if the guardrail should run for this request
        if callback.should_run_guardrail(data=data, event_type=event_type) is not True:
            return None

        guardrail_name: Final = callback.guardrail_name

        # Track timing and errors for prometheus metrics
        # Use time.perf_counter() for more accurate duration measurements
        guardrail_start_time: Final = time.perf_counter()
        recorded_before: Final = len(recorded_guardrail_information(data))
        status = "success"
        error_type = None
        caught_exc: BaseException | None = None  # rebind-ok: captured across try/except for finally metrics
        completed = False  # rebind-ok: distinguishes normal completion from CancelledError/GeneratorExit

        try:
            # Check if load balancing should be used
            if guardrail_name and self._should_use_guardrail_load_balancing(guardrail_name):
                response = await self._execute_guardrail_with_load_balancing(
                    guardrail_name=guardrail_name,
                    hook_type="pre_call",
                    data=data,
                    user_api_key_dict=user_api_key_dict,
                    call_type=call_type,
                )
            else:
                # Single guardrail - execute directly
                response = await self._execute_guardrail_hook(
                    callback=callback,
                    hook_type="pre_call",
                    data=data,
                    user_api_key_dict=user_api_key_dict,
                    call_type=call_type,
                )

            # Process the response if one was returned
            if response is not None:
                data = await self.process_pre_call_hook_response(response=response, data=data, call_type=call_type)

            callback.mark_pre_call_hook_ran(data)
            completed = True  # rebind-ok: distinguishes normal completion from CancelledError/GeneratorExit

        except SensitiveDataRouteException as e:
            status = "intervened"
            caught_exc = e  # rebind-ok: captured across try/except for finally metrics
            raise
        except Exception as e:
            status = "error"
            error_type = type(e).__name__
            caught_exc = e  # rebind-ok: captured across try/except for finally metrics
            enrich_http_exception_with_guardrail_context(e, callback)
            # Re-raise the exception to maintain existing behavior
            raise
        finally:
            # Record prometheus metrics
            guardrail_end_time: Final = time.perf_counter()
            latency_seconds: Final = guardrail_end_time - guardrail_start_time

            # Get guardrail name for metrics (fallback if not set)
            metrics_guardrail_name: Final = (
                guardrail_name or getattr(callback, "guardrail_name", callback.__class__.__name__) or "unknown"
            )

            self.emit_guardrail_metrics(
                guardrail_name=metrics_guardrail_name,
                latency_seconds=latency_seconds,
                status=status,
                error_type=error_type,
                hook_type="pre_call",
            )
            if completed or caught_exc is not None:
                self.emit_guardrail_action_metrics(
                    guardrail_name=metrics_guardrail_name,
                    hook_type=event_type.value,
                    request_data=data,  # pyright: ignore[reportUnknownArgumentType]  # legacy untyped data dict in _process_guardrail_callback
                    recorded_before=recorded_before,
                    status=status,
                    exc=caught_exc,
                    user_api_key_dict=user_api_key_dict,
                )

        return data

    async def _run_sequential_guardrail_callback(
        self,
        callback: CustomGuardrail,
        data: dict[str, object],  # mutable-ok: matches _process_guardrail_callback's own request-payload typing
        raw_request_snapshot: dict[str, object] | None,  # mutable-ok: same request-payload shape as data
        user_api_key_dict: UserAPIKeyAuth,
        call_type: CallTypesLiteral,
    ) -> dict:  # mutable-ok: callers reassign the loop's own data from this return value
        """
        Run one guardrail from the sequential pre_call loop and return what the
        rest of the loop should carry forward.

        A guardrail opted into ``scan_raw_request`` always evaluates a fresh
        copy of ``raw_request_snapshot`` (taken before any guardrail in this
        hook ran) instead of ``data`` (the live, possibly already-mutated
        payload), so its block/pass decision can never depend on where it's
        declared relative to a guardrail that masks or rewrites content. It's
        declared block-only, same contract as ``run_in_parallel``: any data it
        returns is discarded, since applying its view on top of a stale
        snapshot would silently undo whatever a later guardrail already did to
        the live request. A guardrail that mutates content (e.g. PII masking)
        should never set this flag -- if one does anyway, its returned
        mutation is discarded and a warning is logged so the misconfiguration
        is visible instead of silently forwarding unredacted content.
        """
        unified_guardrail.open_token_map_slot(callback, data, call_type, user_api_key_dict)
        scans_raw_request: Final = callback.scan_raw_request
        should_use_raw_snapshot: Final = scans_raw_request and raw_request_snapshot is not None
        input_data: Final = independent_snapshot(raw_request_snapshot) if should_use_raw_snapshot else data
        # _process_guardrail_callback always calls mark_pre_call_hook_ran on a
        # successful run, which unconditionally stamps bookkeeping metadata onto
        # the dict regardless of whether the guardrail's own hook mutated
        # anything -- so comparing `result` straight against `input_data` would
        # warn on every single scan_raw_request call. Apply that same stamp to a
        # throwaway, guaranteed-independent copy first (never the live request or
        # raw_request_snapshot itself) so the comparison isolates the guardrail's
        # own content mutation from this bookkeeping noise without risking a
        # premature marker write into shared state.
        expected_if_unmutated: Final[dict | None] = (  # mutable-ok: same request-payload shape as data
            independent_snapshot(input_data) if scans_raw_request else None
        )
        if expected_if_unmutated is not None:
            callback.mark_pre_call_hook_ran(expected_if_unmutated)
        try:
            result: Final = await self._process_guardrail_callback(
                callback=callback,
                data=input_data,
                user_api_key_dict=user_api_key_dict,
                call_type=call_type,
                event_type=GuardrailEventHooks.pre_call,
            )
        except SensitiveDataRouteException:
            raise
        except Exception:
            _record_raising_guardrail(data, callback)
            raise
        if (
            scans_raw_request
            and expected_if_unmutated is not None
            and result is not None
            and result != expected_if_unmutated
        ):
            verbose_proxy_logger.warning(
                "Guardrail '%s' has scan_raw_request=True but returned a modified payload; "
                "scan_raw_request is for block-only guardrails and this mutation is being "
                "discarded. Remove scan_raw_request from this guardrail's config if it needs "
                "to mask/rewrite content.",
                callback.guardrail_name or callback.__class__.__name__,
            )
        if scans_raw_request:
            if result is not None:
                # _process_guardrail_callback only stamped input_data (a throwaway
                # snapshot copy), never the live data returned here -- without this,
                # a deployment-level guardrail sharing this name would see no marker
                # via _pre_call_hook_already_ran and re-run the same guardrail a
                # second time on live kwargs.
                callback.mark_pre_call_hook_ran(data)
            return data
        if result is None:
            return data
        return result

    async def _process_prompt_template(
        self,
        data: dict,
        litellm_logging_obj: "LiteLLMLoggingObj",
        prompt_id: str,
        prompt_version: int | None,
        call_type: CallTypesLiteral,
    ) -> None:
        """Process prompt template if applicable."""

        from litellm.proxy.prompts.prompt_registry import IN_MEMORY_PROMPT_REGISTRY
        from litellm.responses.utils import ResponsesAPIRequestUtils
        from litellm.utils import get_non_default_completion_params

        raw_prompt_environment: Final = data.get("prompt_environment", None)
        prompt_environment: Final = raw_prompt_environment if isinstance(raw_prompt_environment, str) else None
        prompt_spec: Final = IN_MEMORY_PROMPT_REGISTRY.resolve_prompt_spec(
            prompt_id,
            version=prompt_version,
            environment=prompt_environment,
        )
        custom_logger: Final = (
            IN_MEMORY_PROMPT_REGISTRY.get_prompt_callback_for_prompt(prompt=prompt_spec)
            if prompt_spec is not None
            else None
        )
        litellm_prompt_id: str | None = None
        if prompt_spec is not None:
            litellm_prompt_id = prompt_spec.litellm_params.prompt_id
            data.pop("prompt_id", None)
            data.pop("prompt_environment", None)

        if custom_logger and prompt_spec is not None:
            is_responses_call: Final = call_type == "aresponses"
            original_responses_input: Final = data.get("input", "") if is_responses_call else ""
            client_messages: Final = (
                ResponsesAPIRequestUtils.responses_input_to_chat_messages(original_responses_input)
                if is_responses_call
                else data.get("messages", [])
            )
            (
                model,
                messages,
                optional_params,
            ) = await litellm_logging_obj.async_get_chat_completion_prompt(
                model=data.get("model", ""),
                messages=client_messages,
                non_default_params=get_non_default_completion_params(kwargs=data) or {},
                prompt_id=litellm_prompt_id,
                prompt_spec=prompt_spec,
                prompt_management_logger=custom_logger,
                prompt_variables=data.pop("prompt_variables", None) or {},
                prompt_label=data.pop("prompt_label", None) or {},
                prompt_version=data.pop("prompt_version", None) or {},
                request_kwargs=data,
                injected_for_every_deployment=True,
            )

            data.update(optional_params)
            data["model"] = model
            if is_responses_call:
                data["input"] = ResponsesAPIRequestUtils.merge_prompt_management_input(
                    original_input=original_responses_input,
                    client_input=client_messages,
                    merged_input=messages,
                )
                litellm_logging_obj.update_messages(data["input"])
            else:
                data["messages"] = messages
            # prevent re-processing the prompt template
            data.pop("prompt_id", None)
            data.pop("prompt_variables", None)
            data.pop("prompt_label", None)
            data.pop("prompt_version", None)
            data.pop("prompt_environment", None)

    def _process_guardrail_metadata(self, data: dict, *, skip_guardrails: bool = False) -> None:
        """
        Process guardrails from metadata and add to applied_guardrails, leaving out the pre_call
        policy pipeline steps that have not run. With ``skip_guardrails`` the pipelines run on
        another request, so every step is added.
        """
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        metadata_standard: Final = data.get("metadata") or {}
        metadata_litellm: Final = data.get("litellm_metadata") or {}

        guardrails_in_metadata = []
        if isinstance(metadata_standard, dict) and "guardrails" in metadata_standard:
            guardrails_in_metadata = metadata_standard.get("guardrails", [])
        elif isinstance(metadata_litellm, dict) and "guardrails" in metadata_litellm:
            guardrails_in_metadata = metadata_litellm.get("guardrails", [])

        if guardrails_in_metadata and isinstance(guardrails_in_metadata, list):
            applied_guardrails = []
            if isinstance(metadata_standard, dict) and "applied_guardrails" in metadata_standard:
                applied_guardrails = metadata_standard.get("applied_guardrails", [])
            elif isinstance(metadata_litellm, dict) and "applied_guardrails" in metadata_litellm:
                applied_guardrails = metadata_litellm.get("applied_guardrails", [])

            if not isinstance(applied_guardrails, list):
                applied_guardrails = []

            not_run: Final = (
                frozenset[str]()
                if skip_guardrails
                else _request_steps_that_have_not_run(cast(dict[str, object], data))  # cast-ok: request payload
            )
            for guardrail_name in guardrails_in_metadata:
                if (
                    isinstance(guardrail_name, str)
                    and guardrail_name not in applied_guardrails
                    and guardrail_name not in not_run
                ):
                    add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=guardrail_name)

    async def _maybe_execute_pipelines(
        self,
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        call_type: str,
        event_hook: str,
        raw_request_snapshot: dict[str, object] | None = None,  # mutable-ok: same request-payload shape as data
        response: LLMResponseTypes | None = None,
    ) -> tuple[dict, LLMResponseTypes | None]:  # mutable-ok: returns the request-payload dict onward
        """
        Execute guardrail pipelines if any are configured for this request.

        Checks metadata for pipelines resolved by the policy engine
        and executes them. Handles the result (allow/block/modify_response).

        ``raw_request_snapshot`` (taken before any guardrail or pipeline ran)
        is forwarded so a pipeline step whose guardrail opted into
        ``scan_raw_request`` evaluates the pristine request, not whatever an
        earlier ``pass_data`` step in the same pipeline already rewrote.

        Returns the (possibly modified) data dict, plus the replacement
        response when a post_call pipeline step returned one (None when the
        response is unchanged), matching the flat callback-loop contract.
        """
        pipelines: Final = _policy_pipelines(data)
        if not pipelines:
            return data, None

        current_response: LLMResponseTypes | None = response  # rebind-ok: chains each pipeline's replacement response
        steps_that_ran: frozenset[str] = frozenset()  # rebind-ok: a later pipeline keeps a step an earlier one ran
        request: Final = cast(dict[str, object], data)  # cast-ok: request payload, updated in place by every pipeline
        log_waits: Final = event_hook == "post_call" and _whole_response_log_waits_for_its_pipelines(request, call_type)
        for index, (policy_name, pipeline) in enumerate(pipelines):
            if pipeline.mode != event_hook:
                continue

            step_input: dict = {**data, "response": current_response} if current_response is not None else data

            result: PipelineExecutionResult = await PipelineExecutor.execute_steps(
                steps=pipeline.steps,
                mode=pipeline.mode,
                data=step_input,
                user_api_key_dict=user_api_key_dict,
                call_type=call_type,
                policy_name=policy_name,
                raw_request_snapshot=raw_request_snapshot,
            )

            steps_that_ran = steps_that_ran | _steps_that_ran(result)
            if log_waits:
                _drop_response_steps_that_did_not_run(
                    request,
                    _pipelines_settled_by(pipelines, index, result),
                    steps_that_ran | _steps_later_pipelines_still_run(pipelines, index, result),
                )

            data = self._handle_pipeline_result(
                result=result,
                data=data,
                policy_name=policy_name,
                original_response=current_response,
            )

            if current_response is not None and result.modified_data is not None:
                current_response = result.modified_data.get("response", current_response)

        return data, current_response if current_response is not response else None

    @staticmethod
    def _handle_pipeline_result(
        result: PipelineExecutionResult,
        data: dict[str, object],
        policy_name: str,
        original_response: "LLMResponseTypes | Sequence[object] | None" = None,
    ) -> dict[str, object]:
        """
        Handle a PipelineExecutionResult — allow, block, or modify_response.

        Returns data dict if allowed, raises on block/modify_response.
        ``original_response`` is set on the post_call path, where the request
        payload (already sent upstream) must stay untouched; a replacement
        response carried in ``modified_data`` is adopted by the caller, and
        metadata-bucket writes (applied guardrails, guardrail logging info)
        are merged back so headers and spend logs still see them, on block
        and modify_response too, so failure spend records keep guardrail
        cost and status. On the
        streaming path it is the buffered chunk list, carried into
        ``ModifyResponseException.original_response`` for usage reporting.
        """
        if result.terminal_action == "allow":
            if result.modified_data is not None:
                if original_response is None:
                    data.update(result.modified_data)
                else:
                    _merge_pipeline_metadata_writes(data, result.modified_data)
            return data

        if result.modified_data is not None:
            _merge_pipeline_metadata_writes(data, result.modified_data)

        if result.terminal_action == "block":
            blocking_step: Final = result.step_results[-1] if result.step_results else None
            callback: Final = (
                PipelineExecutor.find_guardrail_callback(blocking_step.guardrail_name)
                if blocking_step is not None
                else None
            )
            if callback is not None:
                _record_raising_guardrail(data, callback)
            original_exception: Final = result.original_exception
            if original_exception is not None and not _exception_changes_request_flow(original_exception):
                if callback is not None:
                    enrich_http_exception_with_guardrail_context(original_exception, callback)
                raise original_exception

            step_results_serializable: Final = [
                {
                    "guardrail": sr.guardrail_name,
                    "outcome": sr.outcome,
                    "action": sr.action_taken,
                }
                for sr in result.step_results
            ]
            error_detail: Final = {
                "error": {
                    "message": f"Content blocked by guardrail pipeline '{policy_name}'",
                    "type": "guardrail_pipeline_error",
                    "pipeline_context": {
                        "policy": policy_name,
                        "step_results": step_results_serializable,
                    },
                }
            }
            raise HTTPException(status_code=400, detail=error_detail)

        if result.terminal_action == "modify_response":
            model: Final = data.get("model")
            raise ModifyResponseException(
                message=result.modify_response_message or "Response modified by pipeline",
                model=model if isinstance(model, str) else "unknown",
                request_data=data,
                guardrail_name=f"pipeline:{policy_name}",
                detection_info=None,
                original_response=original_response,
            )

        return data

    def has_pre_call_guardrails(
        self,
        request_metadata: Mapping[str, object],
        event_type: GuardrailEventHooks = GuardrailEventHooks.pre_call,
        server_guardrails: tuple[str, ...] = (),
    ) -> bool:
        """
        Whether anything configured would inspect the content of a request carrying this metadata.

        Evaluated with the same predicate the pre-call loop uses, so a proxy configured only with
        post-call guardrails answers False. Callers that must pay a real cost to build the hook's
        input, such as streaming a batch input file off disk, use this to skip that work.

        A content-enforcing ``CustomLogger`` counts too. It is not a guardrail and has no event
        hook to consult, but it judges the payload the same way, so a proxy configured only with
        one of those still has something to say about every record.
        """
        return self.request_has_pre_call_guardrails(
            {"metadata": dict(request_metadata), MCP_SERVER_GUARDRAILS_KEY: list(server_guardrails)}, event_type
        )

    def may_read_mcp_tool_definitions(self) -> bool:
        """Whether some tools/call could reach a hook that reads the tool's description and input schema.

        Asked when tools are listed, before the call that would pick its guardrails exists, so any loaded guardrail
        that can run on MCP calls counts, whoever it applies to. The hooks LiteLLM ships that are not guardrails
        never read definitions, so they do not count.
        """
        capabilities: Final = ProxyLogging.callback_capabilities()
        return (
            capabilities.has_content_enforcer
            or any(
                not _ships_with_litellm(type(callback)) and hook_subscribers(Hook.pre_call, (callback,)).has_v2
                for callback in capabilities.hook_callbacks
            )
            or any(_may_read_mcp_tool_definitions(callback) for callback in capabilities.resolved_callbacks)
            or (
                capabilities.has_guardrail
                and any(policy.pipeline for policy in get_policy_registry().get_all_policies().values())
            )
        )

    def request_has_pre_call_guardrails(
        self,
        request_data: Mapping[str, object],
        event_type: GuardrailEventHooks = GuardrailEventHooks.pre_call,
    ) -> bool:
        if _policy_state_metadata(request_data).get("_guardrail_pipelines"):
            return True
        caps: Final = ProxyLogging.callback_capabilities()
        if caps.has_content_enforcer:
            return True
        return any(
            isinstance(callback, CustomGuardrail)
            and callback.should_run_guardrail(data=request_data, event_type=event_type)
            for callback in caps.resolved_callbacks
        )

    # The actual implementation of the function
    @overload
    async def pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        data: None,
        call_type: CallTypesLiteral,
        guardrails_only: bool = False,
        skip_guardrails: bool = False,
        endpoint_type: EndpointType = EndpointType.GENERIC,
    ) -> None:
        pass

    @overload
    async def pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        data: dict,
        call_type: CallTypesLiteral,
        guardrails_only: bool = False,
        skip_guardrails: bool = False,
        endpoint_type: EndpointType = EndpointType.GENERIC,
    ) -> dict:
        pass

    async def pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        data: dict | None,
        call_type: CallTypesLiteral,
        guardrails_only: bool = False,
        skip_guardrails: bool = False,
        endpoint_type: EndpointType = EndpointType.GENERIC,
    ) -> dict | None:
        """
        Allows users to modify/reject the incoming request to the proxy, without having to deal with parsing Request body.

        Covers:
        1. /chat/completions
        2. /embeddings
        3. /image/generation

        With ``guardrails_only`` the walk is limited to guardrails and guardrail pipelines: rate
        limiting, budget accounting, prompt templates and hanging-request alerting are skipped.
        Use it to scan a payload that is not itself a request, such as one record of a batch file.
        """
        verbose_proxy_logger.debug("Inside Proxy Logging Pre-call hook!")

        if guardrails_only and skip_guardrails:
            raise ValueError("guardrails_only and skip_guardrails are mutually exclusive")

        if not guardrails_only:
            self._init_response_taking_too_long_task(
                data=data, user_api_key_dict=user_api_key_dict, call_type=call_type
            )

        if data is None:
            return None

        from litellm.proxy.guardrails.guardrail_helpers import (
            reject_unregistered_guardrails_enabled,
            reject_unregistered_request_guardrails,
        )
        from litellm.proxy.proxy_server import current_general_settings

        if not skip_guardrails and reject_unregistered_guardrails_enabled(current_general_settings()):
            guardrail_data: Final = cast("Mapping[str, object]", data)  # cast-ok: untyped request body, read with .get
            reject_unregistered_request_guardrails(
                guardrail_data,
                pipeline_names=_pipeline_step_guardrail_names(_policy_pipelines(guardrail_data)),
            )

        if not guardrails_only:
            seed_request_identity(
                user_api_key_dict,
                request_data=cast("Mapping[str, object]", data),  # cast-ok: untyped request body, read with .get
            )

        litellm_logging_obj: Final = cast(Optional["LiteLLMLoggingObj"], data.get("litellm_logging_obj", None))
        prompt_id: Final[str | None] = data.get("prompt_id", None)

        ## PROMPT TEMPLATE CHECK ##

        if (
            not guardrails_only
            and litellm_logging_obj is not None
            and prompt_id is not None
            and (call_type == "completion" or call_type == "acompletion" or call_type == "aresponses")
        ):
            from litellm.proxy.prompts.prompt_registry import parse_prompt_version

            request_fields: Final = cast("Mapping[str, object]", data)  # cast-ok: untyped request body, read with .get
            caller_aws_fields: Final = carried_aws_fields(request_fields)
            model_before_template: Final = request_fields.get("model")
            await self._process_prompt_template(
                data=data,
                litellm_logging_obj=litellm_logging_obj,
                prompt_id=prompt_id,
                prompt_version=parse_prompt_version(data.get("prompt_version", None)),
                call_type=call_type,
            )
            _reject_caller_aws_fields_the_template_model_does_not_opt_in(
                caller_aws_fields, model_before_template, request_fields, user_api_key_dict
            )

        # Snapshotted here, before _maybe_execute_pipelines or any guardrail in
        # this hook has run, so a scan_raw_request guardrail's block/pass
        # decision never depends on its position in the guardrails list or on
        # a pipeline that runs ahead of it: an earlier guardrail (pipelined or
        # not) that masks/rewrites content can't hide a violation from a later
        # one that opted into scanning the original request. Only computed
        # when at least one registered guardrail actually opted in, and via
        # independent_snapshot (not safe_deep_copy) since this isolation
        # guarantee must hold even under litellm.safe_memory_mode, which
        # otherwise makes deep copies return the original object.
        needs_raw_request_snapshot: Final = any(
            isinstance(cb, CustomGuardrail) and cb.scan_raw_request
            for cb in ProxyLogging.callback_capabilities().resolved_callbacks
        )
        raw_request_snapshot: Final[dict | None] = (  # mutable-ok: same request-payload shape as data
            independent_snapshot(data) if needs_raw_request_snapshot else None
        )

        return await self._dispatch_pre_call(
            _PreCallRun(
                user_api_key_dict=user_api_key_dict,
                call_type=call_type,
                guardrails_only=guardrails_only,
                skip_guardrails=skip_guardrails,
                endpoint_type=endpoint_type,
                raw_request_snapshot=raw_request_snapshot,
                latest=data,
            )
        )

    async def _dispatch_pre_call(self, run: "_PreCallRun") -> dict[str, object] | None:  # mutable-ok: request dict
        try:
            if not run.skip_guardrails and run.latest is not None:
                run.latest, _ = await self._maybe_execute_pipelines(
                    data=run.latest,
                    user_api_key_dict=run.user_api_key_dict,
                    call_type=run.call_type,
                    event_hook="pre_call",
                    raw_request_snapshot=run.raw_request_snapshot,
                )
            if not run.skip_guardrails and run.latest is not None:
                run.pipeline_managed = pipeline_managed_guardrail_names(run.latest, "pre_call")

            caps: Final = ProxyLogging.callback_capabilities()
            if (
                (run.skip_guardrails or not caps.has_guardrail)
                and not caps.has_content_enforcer
                and (run.guardrails_only or not caps.has_pre_call_override)
                and not caps.has_v2
            ):
                if run.latest is not None:
                    self._process_guardrail_metadata(run.latest, skip_guardrails=run.skip_guardrails)
                return run.latest

            subscribers: Final = hook_subscribers(
                Hook.pre_call, caps.hook_callbacks, include_v2=not run.guardrails_only
            )
            request_fields: Final = KwargsFields(run.latest, PROXY_REQUEST_KEYS)
            try:
                with PreCallAuthScope(run.user_api_key_dict):
                    result: Final = await run_subscribers(
                        subscribers,
                        with_sources(
                            request_fields,
                            PRE_CALL_SOURCES,
                            HookArgs(auth=run.user_api_key_dict, request=run.latest, call_type=run.call_type),
                        )
                        if subscribers.has_v2
                        else request_fields,
                        partial(self._pre_call_start, run),
                        between=partial(self._pre_call_deferred_reroute, run),
                        call=proxy_call_facts(run.latest, run.call_type, run.user_api_key_dict, run.endpoint_type.value)
                        if subscribers.has_v2
                        else None,
                    )
            finally:
                run.settle_parallel()
            run.latest = _request_dict(kwargs_after(raise_v2_abort(result)))
            run.raise_parallel_flow_change()

            if run.latest is not None:
                self._process_guardrail_metadata(run.latest, skip_guardrails=run.skip_guardrails)
            return run.latest
        except SensitiveDataRouteException as e:
            rerouted: Final = await self._handle_sensitive_data_route_exception(e, run.latest, run.user_api_key_dict)
            if rerouted is not None:
                self._process_guardrail_metadata(rerouted, skip_guardrails=run.skip_guardrails)
            return rerouted
        except Exception:
            if run.latest is not None:
                self._process_guardrail_metadata(run.latest, skip_guardrails=run.skip_guardrails)
            raise

    def _pre_call_start(self, run: _PreCallRun, callback: object, request: object) -> Awaitable[Patch | None] | None:
        data: Final = _request_dict(request)
        if isinstance(callback, CustomGuardrail) and adapter_for(callback).parallel:
            return self._pre_call_start_parallel(run, callback, data)
        return self._pre_call_sequential(run, callback, data)

    async def _pre_call_sequential(
        self,
        run: _PreCallRun,
        callback: object,
        data: dict[str, object] | None,  # mutable-ok: the live proxy request dict
    ) -> Patch | None:
        start_time: Final = time.time()
        updated: dict[str, object] | None = data  # rebind-ok: a hook may replace the request  # mutable-ok: request
        try:
            if isinstance(callback, CustomGuardrail) and data is not None:
                if run.skip_guardrails:
                    return None
                if callback.guardrail_name and callback.guardrail_name in run.pipeline_managed:
                    return None
                updated = await self._run_sequential_guardrail_callback(  # rebind-ok: see above
                    callback=callback,
                    data=data,
                    raw_request_snapshot=run.raw_request_snapshot,
                    user_api_key_dict=run.user_api_key_dict,
                    call_type=run.call_type,
                )
            elif (
                isinstance(callback, CustomLogger)
                and (not run.guardrails_only or callback.enforces_request_content)
                and _overrides_hook(callback, "async_pre_call_hook")
            ):
                if run.call_type in MCP_GUARDRAIL_CALL_TYPES and run.user_api_key_dict is None:
                    return None
                response: Final[Exception | str | Mapping[str, object] | None] = await callback.async_pre_call_hook(
                    user_api_key_dict=run.user_api_key_dict,
                    cache=self.hook_cache,
                    data=data,
                    call_type=run.call_type,
                )
                if response is not None:
                    updated = await self.process_pre_call_hook_response(  # rebind-ok: see above
                        response=response, data=data, call_type=run.call_type
                    )
        except SensitiveDataRouteException as e:
            if run.deferred is None:
                run.deferred = e

        end_time: Final = time.time()
        duration: Final = end_time - start_time
        if hasattr(self, "service_logging_obj") and duration > 0.01:
            await self.service_logging_obj.async_service_success_hook(
                service=ServiceTypes.PROXY_PRE_CALL,
                duration=duration,
                call_type=f"{callback.__class__.__name__}",
                parent_otel_span=getattr(run.user_api_key_dict, "parent_otel_span", None),
                start_time=start_time,
                end_time=end_time,
            )
        run.latest = updated
        return kwargs_patch(data, updated)

    async def _pre_call_deferred_reroute(
        self, run: _PreCallRun, fields: Mapping[Field, object]
    ) -> Mapping[Field, object]:
        data: Final = _request_dict(fields[Field.deprecated_kwargs])
        if run.deferred is None or data is None:
            return fields
        rerouted: Final = await self._handle_sensitive_data_route_exception(run.deferred, data, run.user_api_key_dict)
        run.latest = rerouted
        return apply_patch(fields, Patch().set(Field.deprecated_kwargs, rerouted))

    def _pre_call_start_parallel(
        self,
        run: _PreCallRun,
        callback: CustomGuardrail,
        data: dict[str, object] | None,  # mutable-ok: the live proxy request dict
    ) -> Awaitable[None] | None:
        if run.skip_guardrails or data is None:
            return None
        if callback.guardrail_name and callback.guardrail_name in run.pipeline_managed:
            return None
        slot: Final[list[object]] = []  # mutable-ok: filled with this guardrail's result or exception
        run.parallel.append((callback, slot))
        return self._pre_call_parallel(run, callback, _parallel_input(callback, data, run.raw_request_snapshot), slot)

    async def _pre_call_parallel(
        self,
        run: _PreCallRun,
        callback: CustomGuardrail,
        data: dict[str, object],  # mutable-ok: the live request or a raw-request snapshot
        slot: list[object],  # mutable-ok: see _pre_call_start_parallel
    ) -> None:
        try:
            result: Final = await self._process_guardrail_callback(
                callback=callback,
                data=data,
                user_api_key_dict=run.user_api_key_dict,
                call_type=run.call_type,
                event_type=GuardrailEventHooks.pre_call,
            )
        except BaseException as e:
            slot.append(e)
            if _exception_changes_request_flow(e):
                return
            raise
        slot.append(result)

    async def _handle_sensitive_data_route_exception(
        self,
        exc: SensitiveDataRouteException,
        data: dict | None,
        user_api_key_dict: UserAPIKeyAuth | None,
    ) -> dict | None:
        """
        Handle SensitiveDataRouteException by rerouting the current request to
        the target model and, when sticky_session_routing is enabled, persisting
        the session override so subsequent requests reuse the same model.
        """
        if data is None:
            return None

        verbose_proxy_logger.info(
            "SensitiveDataRouteException caught: session_id=%s route_to_model=%s guardrail=%s sticky=%s",
            exc.session_id,
            exc.route_to_model,
            exc.guardrail_name,
            exc.sticky_session_routing,
        )

        if exc.sticky_session_routing:
            sensitive_routing_hook: Final = self.get_proxy_hook("sensitive_data_routing")
            if isinstance(sensitive_routing_hook, PROXY_SensitiveDataRoutingHandler):
                await sensitive_routing_hook.set_session_routing(
                    session_id=exc.session_id,
                    model=exc.route_to_model,
                    user_api_key_dict=user_api_key_dict,
                    guardrail_name=exc.guardrail_name,
                )
            else:
                verbose_proxy_logger.warning(
                    "SensitiveDataRouteException requested sticky routing for session_id=%s "
                    "but the 'sensitive_data_routing' hook is not registered. Only this request "
                    "will be rerouted; subsequent requests will not be sticky.",
                    exc.session_id,
                )

        original_model: Final = data.get("model")
        data["model"] = exc.route_to_model

        metadata: Final = data.get("metadata") or {}
        metadata["sensitive_data_routing_applied"] = True
        metadata["sensitive_data_routing_original_model"] = original_model
        metadata["sensitive_data_routing_guardrail"] = exc.guardrail_name
        metadata["sensitive_data_routing_detection_info"] = exc.detection_info
        data["metadata"] = metadata

        return data

    @staticmethod
    def emit_guardrail_metrics(
        guardrail_name: str,
        latency_seconds: float,
        status: str,
        error_type: str | None,
        hook_type: str,
    ) -> None:
        for prom_callback in litellm.callbacks:
            if isinstance(prom_callback, PrometheusLogger):
                prom_callback._record_guardrail_metrics(
                    guardrail_name=guardrail_name,
                    latency_seconds=latency_seconds,
                    status=status,
                    error_type=error_type,
                    hook_type=hook_type,
                )
                break

    @staticmethod
    def _read_mapping_value(source: object, key: str) -> object:
        return _as_str_mapping(source).get(key)

    @staticmethod
    def _read_mapping_str(source: object, key: str) -> str | None:
        value: Final = ProxyLogging._read_mapping_value(source, key)
        return value if isinstance(value, str) else None

    @staticmethod
    def _read_alias_from_auth(user_api_key_dict: object, key: str) -> str | None:
        from_mapping: Final = ProxyLogging._read_mapping_str(user_api_key_dict, key)
        if from_mapping is not None:
            return from_mapping
        if user_api_key_dict is None:
            return None
        value: Final = getattr(user_api_key_dict, key, None)
        return value if isinstance(value, str) else None

    @staticmethod
    def _extract_guardrail_caller_aliases(
        request_data: object,
        user_api_key_dict: object = None,
    ) -> tuple[str, str]:
        litellm_params: Final = ProxyLogging._read_mapping_value(request_data, "litellm_params")
        buckets: Final = (
            ProxyLogging._read_mapping_value(request_data, "litellm_metadata"),
            ProxyLogging._read_mapping_value(request_data, "metadata"),
            ProxyLogging._read_mapping_value(litellm_params, "metadata"),
        )
        team_alias: Final = (
            ProxyLogging._read_alias_from_auth(user_api_key_dict, "team_alias")
            or next(
                (
                    team_v
                    for bucket in buckets
                    if (team_v := ProxyLogging._read_mapping_str(bucket, "user_api_key_team_alias"))
                ),
                None,
            )
            or ""
        )
        api_key_alias: Final = (
            ProxyLogging._read_alias_from_auth(user_api_key_dict, "key_alias")
            or next(
                (
                    key_v
                    for bucket in buckets
                    if (key_v := ProxyLogging._read_mapping_str(bucket, "user_api_key_alias"))
                ),
                None,
            )
            or ""
        )
        return (team_alias, api_key_alias)

    @staticmethod
    def _masked_entity_names(entry: Mapping[str, object]) -> Iterator[str]:
        counts: Final = _as_str_mapping(entry.get("masked_entity_count"))
        return (name for name, count in counts.items() if name and isinstance(count, (int, float)) and count > 0)

    @staticmethod
    def _recorded_guardrail_action(entry: Mapping[str, object]) -> str | None:
        status: Final = entry.get("guardrail_status")
        if status == "guardrail_flagged":
            return "flagged"
        if status in ("guardrail_failed_to_respond", "failure"):
            return "error"

        response: Final = entry.get("guardrail_response")
        provider_action: Final = entry.get("guardrail_action")
        match provider_action.lower() if isinstance(provider_action, str) else None:
            case "mask" | "masked":
                return "masked"
            case "block" | "blocked":
                return "blocked"
            case "flagged" | "detect":
                return "flagged"
            case ("error" | "intervened") as recorded:
                return recorded
            case "allow" | "passed" | "none":
                return "passed"
            case _:
                pass
        if response == "allow":
            return "passed"
        if response == "mask" or any(ProxyLogging._masked_entity_names(entry)):
            return "masked"
        # Bedrock uses the same provider action for a streaming block and a successful mask.
        if status == "guardrail_intervened":
            return "blocked"
        if (
            provider_action == "GUARDRAIL_INTERVENED"
            or _as_str_mapping(response).get("action") == "GUARDRAIL_INTERVENED"
        ):
            return "masked"
        return None

    @staticmethod
    def _bedrock_pattern_names(response: Mapping[str, object], masked: bool) -> Iterator[str]:
        if response.get("action") != "GUARDRAIL_INTERVENED":
            return
        sensitive_fields: Final = (
            ("sensitiveInformationPolicy", "piiEntities", "type"),
            ("sensitiveInformationPolicy", "regexes", "name"),
        )
        fields: Final = (
            sensitive_fields
            if masked
            else (
                ("topicPolicy", "topics", "name"),
                ("contentPolicy", "filters", "type"),
                ("wordPolicy", "managedWordLists", "type"),
                *sensitive_fields,
                ("contextualGroundingPolicy", "filters", "type"),
            )
        )
        action: Final = "ANONYMIZED" if masked else "BLOCKED"
        for assessment in map(_as_str_mapping, object_items(response.get("assessments"))):
            for policy, items, label in fields:
                for finding in map(_as_str_mapping, object_items(_as_str_mapping(assessment.get(policy)).get(items))):
                    if finding.get("action") == action and isinstance(name := finding.get(label), str) and name:
                        yield name

    @staticmethod
    def _recorded_pattern_names(entry: Mapping[str, object], action: str) -> Iterator[str]:
        response: Final = entry.get("guardrail_response")
        if action == "masked":
            counts: Final = tuple(ProxyLogging._masked_entity_names(entry))
            yield from counts or ProxyLogging._bedrock_pattern_names(_as_str_mapping(response), masked=True)
            return
        categories: Final = tuple(
            name for name in object_items(entry.get("violation_categories")) if isinstance(name, str) and name
        )
        if categories:
            yield from categories
            return
        for finding in map(_as_str_mapping, object_items(response)):
            if (
                isinstance(
                    name := finding.get("pattern_name") or finding.get("entity_type") or finding.get("category"), str
                )
                and name
            ):
                yield name
        yield from ProxyLogging._bedrock_pattern_names(_as_str_mapping(response), masked=False)

    @staticmethod
    def _guardrail_action(
        entries: Sequence[Mapping[str, object]],
        status: str,
        exc: BaseException | None,
        content_modified: Callable[[], bool] | bool,
    ) -> str:
        if isinstance(exc, SensitiveDataRouteException) or status == "intervened":
            return "intervened"
        if exc is not None:
            if isinstance(exc, (ModifyResponseException, RejectedRequestError, BlockedPiiEntityError)):
                return "blocked"
            if isinstance(exc, Exception) and is_guardrail_intervention(exc):
                return "blocked"
            return (
                "blocked"
                if any(entry.get("guardrail_status") == "guardrail_intervened" for entry in entries)
                else "error"
            )

        recorded: Final = {ProxyLogging._recorded_guardrail_action(entry) for entry in entries}
        for action in ("blocked", "error", "masked", "flagged", "intervened", "passed"):
            if action in recorded:
                return action
        changed: Final = content_modified() if callable(content_modified) else content_modified
        return "masked" if changed else "passed"

    @staticmethod
    def _extract_guardrail_action_and_patterns(
        guardrail_name: str,
        new_entries: Sequence[object],
        status: str,
        exc: BaseException | None,
        content_modified: Callable[[], bool] | bool = False,
        include_patterns: bool = True,
    ) -> tuple[str, tuple[str, ...]]:
        entries: Final = tuple(map(_as_str_mapping, new_entries))
        named: Final = tuple(entry for entry in entries if entry.get("guardrail_name") == guardrail_name)
        matched: Final = named or tuple(entry for entry in entries if entry.get("guardrail_name") is None)
        action: Final = ProxyLogging._guardrail_action(matched, status, exc, content_modified)
        if not include_patterns or action in ("passed", "error"):
            return action, ("",)
        names: Final = chain.from_iterable(ProxyLogging._recorded_pattern_names(entry, action) for entry in matched)
        exc_names: Final = (exc.entity_type,) if isinstance(exc, BlockedPiiEntityError) and exc.entity_type else ()
        patterns: Final = tuple(dict.fromkeys(chain(names, exc_names)))
        if not patterns and action in ("blocked", "intervened"):
            fallback: Final = chain.from_iterable(
                ProxyLogging._recorded_pattern_names(entry, "masked") for entry in matched
            )
            return action, tuple(dict.fromkeys(fallback)) or ("",)
        return action, patterns or ("",)

    @staticmethod
    def emit_guardrail_action_metrics(
        guardrail_name: str,
        hook_type: str,
        request_data: object,
        recorded_before: int,
        status: str,
        exc: BaseException | None,
        user_api_key_dict: object = None,
        content_modified: Callable[[], bool] | bool = False,
        extra_new_entries: Sequence[object] = (),
    ) -> None:
        prom_callback: Final = PrometheusLogger.get_instance()
        if prom_callback is None or not prom_callback.guardrail_action_metrics_enabled:
            return
        request_mapping: Final = _as_str_mapping(request_data)
        all_entries: Final = recorded_guardrail_information(request_mapping)
        new_entries: Final = (*all_entries[recorded_before:], *extra_new_entries)
        action, patterns = ProxyLogging._extract_guardrail_action_and_patterns(
            guardrail_name=guardrail_name,
            new_entries=new_entries,
            status=status,
            exc=exc,
            content_modified=content_modified,
            include_patterns=prom_callback.guardrail_action_pattern_enabled,
        )
        team_alias, api_key_alias = ProxyLogging._extract_guardrail_caller_aliases(
            request_data=request_mapping,
            user_api_key_dict=user_api_key_dict,
        )
        prom_callback.record_guardrail_action_metrics(
            guardrail_name=guardrail_name,
            action=action,
            patterns=patterns,
            team_alias=team_alias,
            api_key_alias=api_key_alias,
            hook_type=hook_type,
        )

    @staticmethod
    async def _run_guardrail_with_metrics(
        callback: object,
        coro: Awaitable[_T],
        hook_type: str,
        request_data: Mapping[str, object],
        user_api_key_dict: object = None,
        action_hook_type: str | None = None,
    ) -> _T:
        """
        Await `coro`, recording its latency and status to the
        `litellm_guardrail_latency_seconds` metric under `hook_type`, and
        enriching any raised HTTPException with the originating callback's
        `guardrail_name`/`guardrail_mode` before re-raising.
        """
        guardrail_name: Final = getattr(callback, "guardrail_name", None) or type(callback).__name__
        start_time: Final = time.perf_counter()
        recorded_before: Final = len(recorded_guardrail_information(request_data))
        status = "success"
        error_type: str | None = None
        caught_exc: BaseException | None = None  # rebind-ok: captured across try/except for finally metrics
        completed = False  # rebind-ok: distinguishes normal completion from CancelledError/GeneratorExit
        beside_a_call: Final = GuardrailRun.beside_a_call(callback) if hook_type == "during_call" else None
        try:
            result: Final = await (coro if beside_a_call is None else beside_a_call.timed(coro))
        except SensitiveDataRouteException as e:
            status = "intervened"
            caught_exc = e  # rebind-ok: captured across try/except for finally metrics
            raise
        except Exception as e:
            status = "error"
            error_type = type(e).__name__
            caught_exc = e  # rebind-ok: captured across try/except for finally metrics
            enrich_http_exception_with_guardrail_context(e, callback)
            _record_raising_guardrail(request_data, callback)
            raise
        else:
            completed = True  # rebind-ok: distinguishes normal completion from CancelledError/GeneratorExit
            return result
        finally:
            ProxyLogging.emit_guardrail_metrics(
                guardrail_name=guardrail_name,
                latency_seconds=time.perf_counter() - start_time,
                status=status,
                error_type=error_type,
                hook_type=hook_type,
            )
            if completed or caught_exc is not None:
                ProxyLogging.emit_guardrail_action_metrics(
                    guardrail_name=guardrail_name,
                    hook_type=action_hook_type or hook_type,
                    request_data=request_data,
                    recorded_before=recorded_before,
                    status=status,
                    exc=caught_exc,
                    user_api_key_dict=user_api_key_dict,
                )

    @staticmethod
    async def _wrap_streaming_iterator_with_enrichment(
        callback: object,
        response: AsyncIterable[_T],
        hook: _StreamIteratorHook[_T],
        request_data: Mapping[str, object],
        user_api_key_dict: object = None,
    ) -> AsyncGenerator[_T, None]:
        upstream: Final = _UpstreamStreamBoundary(response)
        recorded_before: Final = len(recorded_guardrail_information(request_data))
        guardrail_exc: BaseException | None = None  # rebind-ok: captured across try/except for finally metrics
        upstream_failed = False  # rebind-ok: tracks whether upstream raised vs guardrail
        completed = False  # rebind-ok: distinguishes normal completion from CancelledError/GeneratorExit
        try:
            guarded: Final = hook(response=upstream)
            try:
                async for chunk in guarded:
                    yield chunk
            finally:
                if isinstance(guarded, _ClosableAsyncIterator):
                    try:
                        closing: Final = guarded.aclose()
                        if inspect.isawaitable(closing):
                            await closing
                    except Exception as e:  # noqa: BLE001  # a finished stream must not fail on callback cleanup
                        verbose_proxy_logger.warning(
                            "Closing the streaming iterator of %s raised %s",
                            getattr(callback, "guardrail_name", None) or type(callback).__name__,
                            type(e).__name__,
                        )
            completed = True  # rebind-ok: distinguishes normal completion from CancelledError/GeneratorExit
        except Exception as e:
            if e is upstream.failure:
                upstream_failed = True  # rebind-ok: tracks whether upstream raised vs guardrail
            else:
                guardrail_exc = e  # rebind-ok: captured across try/except for finally metrics
                enrich_http_exception_with_guardrail_context(e, callback)
                _record_raising_guardrail(request_data, callback)
            raise
        finally:
            should_emit: Final = not upstream_failed and (completed or guardrail_exc is not None)
            if should_emit and isinstance(callback, CustomGuardrail):
                guardrail_name: Final = getattr(callback, "guardrail_name", None) or type(callback).__name__
                ProxyLogging.emit_guardrail_action_metrics(
                    guardrail_name=guardrail_name,
                    hook_type="post_call",
                    request_data=request_data,
                    recorded_before=recorded_before,
                    status="error" if guardrail_exc is not None else "success",
                    exc=guardrail_exc,
                    user_api_key_dict=user_api_key_dict,
                )

    # Cache for callback-capability detection. Keyed on a signature of
    # litellm.callbacks (length + each item's id) so we recompute when the
    # callback list mutates (add/remove) without iterating every request.
    _callback_capabilities_cache: ClassVar[dict[tuple[int, tuple[int, ...]], "_CallbackCapabilities"]] = {}

    @staticmethod
    def callback_capabilities() -> "_CallbackCapabilities":
        """
        Inspect ``litellm.callbacks`` once and answer the per-hook capability
        questions used to short-circuit no-op work on the chat-completions hot
        path. Per-request callers iterated ``litellm.callbacks`` and called
        ``get_custom_logger_compatible_class`` for every string entry — that
        scanning cost dominated the proxy overhead on low-config deployments.

        Cache invalidates whenever the list length or member identities change.
        """
        callbacks: Final = litellm.callbacks
        sig: Final = (len(callbacks), tuple(id(c) for c in callbacks))
        cache: Final = ProxyLogging._callback_capabilities_cache
        cached: Final = cache.get(sig)
        if cached is not None:
            return cached

        has_post_call_response_headers = False
        has_iterator_override = False
        has_streaming_chunk_override = False
        has_guardrail = False
        has_pre_call_override = False
        has_content_enforcer = False
        has_moderation_override = False
        iterator_overrides: Final[list[tuple[CustomLogger, str]]] = []  # (callback, kind)
        resolved_callbacks: Final[list[CustomLogger]] = []
        hook_callbacks: Final[list[object]] = []  # mutable-ok: built once per callback-list signature

        for callback in callbacks:
            if isinstance(callback, CustomLoggerV2):
                hook_callbacks.append(callback)
                continue
            resolved = _resolve_callback(callback)
            if not isinstance(resolved, CustomLogger):
                continue
            resolved_callbacks.append(resolved)
            hook_callbacks.append(resolved)
            cls = type(resolved)
            if cls is CustomLogger:
                continue
            if isinstance(resolved, CustomGuardrail):
                has_guardrail = True
            elif _overrides_moderation_hook(resolved):
                has_moderation_override = True
            if _overrides_hook(resolved, "async_post_call_response_headers_hook"):
                has_post_call_response_headers = True
            if _overrides_hook(resolved, "async_post_call_streaming_iterator_hook"):
                has_iterator_override = True
                iterator_overrides.append((resolved, "override"))
            elif isinstance(resolved, CustomGuardrail) and routes_through_apply_guardrail(resolved):
                iterator_overrides.append((resolved, "apply_guardrail"))
            if _overrides_hook(resolved, "async_post_call_streaming_hook"):
                has_streaming_chunk_override = True
            if _overrides_hook(resolved, "async_pre_call_hook"):
                has_pre_call_override = True
                if resolved.enforces_request_content is True:
                    has_content_enforcer = True

        caps: Final = _CallbackCapabilities(
            has_post_call_response_headers=has_post_call_response_headers,
            has_iterator_override=has_iterator_override
            or any(kind == "apply_guardrail" for _, kind in iterator_overrides),
            has_streaming_chunk_override=has_streaming_chunk_override,
            has_guardrail=has_guardrail,
            has_pre_call_override=has_pre_call_override,
            has_content_enforcer=has_content_enforcer,
            has_moderation_override=has_moderation_override,
            iterator_overrides=tuple(iterator_overrides),
            resolved_callbacks=tuple(resolved_callbacks),
            hook_callbacks=tuple(hook_callbacks),
            has_v2=len(hook_callbacks) > len(resolved_callbacks),
            listed_models_filters=tuple(
                callback for callback in resolved_callbacks if _overrides_hook(callback, "async_filter_listed_models")
            ),
        )
        # Limit cache to handle test churn without leaking; production
        # callback lists are stable so this rarely grows past 1 entry.
        if len(cache) >= 32:
            cache.clear()
        cache[sig] = caps
        return caps

    _callback_capabilities = callback_capabilities

    @staticmethod
    def _stream_call_type(user_api_key_dict: UserAPIKeyAuth) -> CallTypes | None:
        route: Final = user_api_key_dict.request_route
        call_types: Final = get_call_types_for_route(route) if route else None
        return call_types[0] if call_types else None

    @staticmethod
    def _stream_requires_guardrail_translation(user_api_key_dict: UserAPIKeyAuth) -> bool:
        return ProxyLogging._stream_call_type(user_api_key_dict) in NON_OPENAI_STREAM_GUARDRAIL_TRANSLATION_CALL_TYPES

    @staticmethod
    def has_post_call_response_headers_callbacks() -> bool:
        return ProxyLogging.callback_capabilities().has_post_call_response_headers

    @staticmethod
    def has_streaming_callbacks() -> bool:
        caps: Final = ProxyLogging.callback_capabilities()
        return caps.has_iterator_override or caps.has_streaming_chunk_override or caps.has_guardrail

    @staticmethod
    def has_streaming_chunk_hook_overrides() -> bool:
        """True iff any callback overrides ``async_post_call_streaming_hook``
        (the per-chunk hook, distinct from the iterator wrapper)."""
        caps: Final = ProxyLogging.callback_capabilities()
        return caps.has_streaming_chunk_override or (
            caps.has_guardrail and any(_may_run_own_stream_chunk_hook(callback) for callback in litellm.callbacks)
        )

    def needs_iterator_wrap(self) -> bool:
        """Whether ``async_data_generator`` needs to wrap the upstream stream
        through ``async_post_call_streaming_iterator_hook``. Instance method
        so tests can override the gate via ``MagicMock(spec=ProxyLogging)``.
        """
        return ProxyLogging.callback_capabilities().has_iterator_override

    def needs_per_chunk_streaming_hook(self) -> bool:
        """Whether ``async_data_generator`` needs to call the per-chunk
        ``_apply_streaming_chunk_hooks`` for every emitted chunk. Instance
        method for the same reason as :py:meth:`needs_iterator_wrap`.
        """
        return ProxyLogging.has_streaming_chunk_hook_overrides()

    @staticmethod
    def has_during_call_guardrails() -> bool:
        return ProxyLogging.callback_capabilities().has_guardrail

    async def during_call_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth | None,
        call_type: CallTypesLiteral,
        guardrails_only: bool = False,
    ):
        caps: Final = ProxyLogging.callback_capabilities()
        if not caps.has_guardrail and not caps.has_moderation_override and not caps.has_v2:
            return data
        subscribers: Final = hook_subscribers(Hook.during_call, litellm.callbacks, include_v2=not guardrails_only)

        def start(callback: object, request: object) -> Awaitable[object] | None:
            return self._start_during_call(callback, request, user_api_key_dict, call_type, guardrails_only)

        _ = kwargs_after(
            raise_v2_abort(await run_subscribers(subscribers, KwargsFields(data, PROXY_REQUEST_KEYS), start))
        )
        return data

    def _start_during_call(
        self,
        callback: object,
        request: object,
        user_api_key_dict: UserAPIKeyAuth | None,
        call_type: CallTypesLiteral,
        guardrails_only: bool,
    ) -> Awaitable[object] | None:
        data: Final = _request_dict(request)
        if data is None:
            return None
        if (
            isinstance(callback, CustomLogger)
            and not isinstance(callback, CustomGuardrail)
            and (not guardrails_only or callback.enforces_request_content)
            and _overrides_moderation_hook(callback)
            and user_api_key_dict is not None
        ):
            return callback.async_moderation_hook(data=data, user_api_key_dict=user_api_key_dict, call_type=call_type)
        if not isinstance(callback, CustomGuardrail):
            return None
        if callback.event_hook is None and hasattr(callback, "moderation_check"):
            if callback.moderation_check == "pre_call":
                return None
        elif (
            callback.should_run_guardrail(
                data=data,
                event_type=GuardrailEventHooks.during_mcp_call
                if call_type == CallTypes.call_mcp_tool.value
                else GuardrailEventHooks.during_call,
            )
            is not True
        ):
            return None
        user_api_key_auth_dict: Final = (
            self._convert_user_api_key_auth_to_dict(user_api_key_dict)
            if call_type == CallTypes.call_mcp_tool.value
            else user_api_key_dict
        )
        return self._run_during_call_guardrail(
            callback=callback,
            data=data,
            user_api_key_dict=user_api_key_dict,
            user_api_key_auth_dict=user_api_key_auth_dict,
            call_type=call_type,
        )

    async def _run_during_call_guardrail(
        self,
        callback: CustomGuardrail,
        data: dict[str, object],  # mutable-ok: request payload dict, guardrail_to_apply is written in place
        user_api_key_dict: UserAPIKeyAuth | None,
        user_api_key_auth_dict: UserAPIKeyAuth | dict[str, object] | None,
        call_type: CallTypesLiteral,
    ) -> None:
        action_hook_type: Final = "during_mcp_call" if call_type == CallTypes.call_mcp_tool.value else "during_call"
        if (
            routes_through_apply_guardrail(callback)
            and user_api_key_dict is not None
            and not callback.use_native_during_call_hook
        ):
            data["guardrail_to_apply"] = callback
            await self._run_guardrail_with_metrics(
                callback,
                unified_guardrail.async_moderation_hook(
                    user_api_key_dict=user_api_key_dict,
                    data=data,
                    call_type=call_type,
                ),
                "during_call",
                request_data=data,
                user_api_key_dict=user_api_key_dict,
                action_hook_type=action_hook_type,
            )
            return
        await self._run_guardrail_with_metrics(
            callback,
            callback.async_moderation_hook(
                data=data,
                user_api_key_dict=user_api_key_auth_dict,
                call_type=call_type,
            ),
            "during_call",
            request_data=data,
            user_api_key_dict=user_api_key_auth_dict,
            action_hook_type=action_hook_type,
        )

    async def failed_tracking_alert(
        self,
        error_message: str,
        failing_model: str,
    ):
        if self.alerting is None:
            return

        if self.slack_alerting_instance:
            await self.slack_alerting_instance.failed_tracking_alert(
                error_message=error_message,
                failing_model=failing_model,
            )

    async def budget_alerts(
        self,
        type: Literal[
            "token_budget",
            "user_budget",
            "soft_budget",
            "max_budget_alert",
            "team_budget",
            "organization_budget",
            "proxy_budget",
            "projected_limit_exceeded",
            "project_budget",
        ],
        user_info: CallInfo,
    ):
        # For soft_budget alerts with alert_emails set, allow email sending even if alerting is None
        # This enables team-specific soft budget email alerts via metadata.soft_budget_alerting_emails
        # Note: user_info is a CallInfo that can represent user/team/org level info. For team budgets,
        # alert_emails is populated from team_object.metadata.soft_budget_alerting_emails (see auth_checks.py)
        is_soft_budget_with_alert_emails: Final = (
            type == "soft_budget" and user_info.alert_emails is not None and len(user_info.alert_emails) > 0
        )

        if self.alerting is None and not is_soft_budget_with_alert_emails:
            # do nothing if alerting is not switched on (unless it's a soft_budget alert with team-specific emails)
            return

        is_team_percentage_email: Final = (
            type == "max_budget_alert" and user_info.event_group == Litellm_EntityType.TEAM
        )
        should_send_generic: Final = (
            not is_team_percentage_email
            and self.alerting is not None
            and any(channel in self.alerting for channel in ("slack", "ms_teams", "webhook", "email"))
        )
        should_send_email: Final = (
            self.alerting is not None and "email" in self.alerting
        ) or is_soft_budget_with_alert_emails
        deliveries: Final = (
            *(
                (
                    self.slack_alerting_instance.budget_alerts(
                        type=type,
                        user_info=user_info,
                        owner_email_is_dedicated=type == "max_budget_alert"
                        and self.email_logging_instance is not None
                        and "100" in (user_info.max_budget_alert_emails or {}),
                    ),
                )
                if should_send_generic and self.slack_alerting_instance is not None
                else ()
            ),
            *(
                (self.email_logging_instance.budget_alerts(type=type, user_info=user_info),)
                if should_send_email and self.email_logging_instance is not None
                else ()
            ),
            *(
                (self.email_logging_instance.budget_alerts(type="soft_budget", user_info=user_info),)
                if should_send_email
                and self.email_logging_instance is not None
                and type != "soft_budget"
                and user_info.soft_budget is not None
                else ()
            ),
        )
        results: Final = await asyncio.gather(*deliveries, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                verbose_proxy_logger.warning("Budget alert dispatch failed (%s)", result.__class__.__name__)

    async def alerting_handler(
        self,
        message: str,
        level: Literal["Low", "Medium", "High"],
        alert_type: AlertType,
        request_data: dict | None = None,
    ):
        """
        Alerting based on thresholds: - https://github.com/BerriAI/litellm/issues/1298

        - Responses taking too long
        - Requests are hanging
        - Calls are failing
        - DB Read/Writes are failing
        - Proxy Close to max budget
        - Key Close to max budget

        Parameters:
            level: str - Low|Medium|High - if calls might fail (Medium) or are failing (High); Currently, no alerts would be 'Low'.
            message: str - what is the alert about
        """
        if self.alerting is None:
            return

        from datetime import datetime

        # Get the current timestamp
        current_time: Final = datetime.now().strftime("%H:%M:%S")
        _proxy_base_url: Final = os.getenv("PROXY_BASE_URL", None)
        formatted_message = f"Level: `{level}`\nTimestamp: `{current_time}`\n\nMessage: {message}"
        if _proxy_base_url is not None:
            formatted_message += f"\n\nProxy URL: `{_proxy_base_url}`"

        extra_kwargs: Final = {}
        alerting_metadata = {}
        if request_data is not None:
            _url: Final = await add_langfuse_trace_id_to_alert(request_data=request_data)

            if _url is not None:
                extra_kwargs["🪢 Langfuse Trace"] = _url
                formatted_message += f"\n\n🪢 Langfuse Trace: {_url}"
            if (
                "metadata" in request_data
                and request_data["metadata"].get("alerting_metadata", None) is not None
                and isinstance(request_data["metadata"]["alerting_metadata"], dict)
            ):
                alerting_metadata = request_data["metadata"]["alerting_metadata"]
        if "slack" in self.alerting or "ms_teams" in self.alerting:
            await self.slack_alerting_instance.send_alert(
                message=message,
                level=level,
                alert_type=alert_type,
                user_info=None,
                alerting_metadata=alerting_metadata,
                include_budget_email=True,
                **extra_kwargs,
            )
        if "sentry" in self.alerting:
            litellm.litellm_core_utils.litellm_logging.initialize_sentry()
            sentry: Final = litellm.litellm_core_utils.litellm_logging.sentry_sdk_instance
            if sentry is None:
                raise Exception("Missing SENTRY_DSN from environment")
            sentry.capture_message(formatted_message)

    async def failure_handler(
        self, original_exception: Exception, duration: float, call_type: str, traceback_str: object = ""
    ):
        """
        Log failed db read/writes

        Currently only logs exceptions to sentry
        """
        ### ALERTING ###
        if AlertType.db_exceptions not in self.alert_types:
            return
        if isinstance(original_exception, HTTPException):
            if isinstance(original_exception.detail, str):
                error_message = original_exception.detail
            elif isinstance(original_exception.detail, dict):
                error_message = json.dumps(original_exception.detail)
            else:
                error_message = str(original_exception)
        else:
            error_message = str(original_exception)
        if isinstance(traceback_str, str):
            error_message += redact_string(traceback_str)[-1000:]
        error_message = redact_string(f"{type(original_exception).__name__}: {error_message}")
        asyncio.create_task(
            self.alerting_handler(
                message=f"DB read/write call failed: {error_message}",
                level="High",
                alert_type=AlertType.db_exceptions,
                request_data={},
            )
        )

        logged_by_decorator: Final = call_type in _LOG_DB_METRICS_CALL_TYPES and is_exception_related_to_db(
            original_exception
        )
        if hasattr(self, "service_logging_obj") and not logged_by_decorator:
            await self.service_logging_obj.async_service_failure_hook(
                service=ServiceTypes.DB,
                duration=duration,
                error=error_message,
                call_type=call_type,
            )

        capture: Final = litellm.litellm_core_utils.litellm_logging.capture_exception
        if capture is not None:
            capture(error=original_exception)

    async def post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        error_type: ProxyErrorTypes | None = None,
        route: str | None = None,
        traceback_str: str | None = None,
        dispatched_call_type: str | None = None,
        reply_logs_success: bool = False,
        logging_safe_proxy_server_request: Mapping[str, object] | None = None,
    ) -> HTTPException | None:
        """
        Allows users to raise custom exceptions/log when a call fails, without having to deal with parsing Request body.
        Callbacks can return or raise HTTPException to transform error responses sent to clients.

        Covers:
        1. /chat/completions
        2. /embeddings
        3. /image/generation

        Args:
            - request_data: dict - The request data.
            - original_exception: Exception - The original exception.
            - user_api_key_dict: UserAPIKeyAuth - The user api key dict.
            - error_type: Optional[ProxyErrorTypes] - The error type.
            - route: Optional[str] - The route.
            - traceback_str: Optional[str] - The traceback string, sometimes upstream endpoints might need to send the upstream traceback. In which case we use this
            - logging_safe_proxy_server_request: Optional[Mapping] - The request's url, method and logging-safe headers, built by the proxy for a request refused before request setup, so failure logs keep the caller's custom headers.
            - reply_logs_success: bool - True when the caller answers a guardrail's reply-style block through a stream that logs the reply as a success event, so the block is not also logged as a failure.

        Returns:
            - Optional[HTTPException]: If any callback returns or raises an HTTPException, the first one found is returned.
                                      Otherwise, returns None and the original exception is used.
        """

        logging_obj: Final[object] = request_data.get("litellm_logging_obj")  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # legacy request data is narrowed to Logging below
        if isinstance(logging_obj, Logging):
            token_maps_of(logging_obj).drop_after_failure()
        in_flight_logging_obj: Final = _stream_success_log_to_wait_for(logging_obj)
        if (
            in_flight_logging_obj is None
            and isinstance(logging_obj, Logging)
            and logging_obj.baseline_cache_context is not None
        ):
            await logging_obj.invalidate_baseline_cache_estimate("failed_request", completed=True)

        ### ALERTING ###
        await self.update_request_status(litellm_call_id=request_data.get("litellm_call_id", ""), status="fail")
        if (
            AlertType.llm_exceptions in self.alert_types
            and not _is_client_error_exception(original_exception)
            and not is_tool_error_answered_to_model(original_exception)
        ):
            """
            Just alert on LLM API exceptions. Do not alert on user errors

            Related issue - https://github.com/BerriAI/litellm/issues/3395
            """
            litellm_debug_info: Final[str | None] = getattr(original_exception, "litellm_debug_info", None)
            exception_str = str(original_exception)
            if litellm_debug_info is not None:
                exception_str += litellm_debug_info

            asyncio.create_task(
                self.alerting_handler(
                    message=redact_string(f"LLM API call failed: `{exception_str}`"),
                    level="High",
                    alert_type=AlertType.llm_exceptions,
                    request_data=request_data,
                )
            )

        failure_request: Final = ProxyLogging._failure_request(request_data, in_flight_logging_obj)
        failure_logging_obj: Final = failure_request.get("litellm_logging_obj")
        call_that_succeeded_first: Final = (
            logging_obj if in_flight_logging_obj is None and isinstance(logging_obj, Logging) else None
        )
        success_row_of_the_call: Final = (
            None
            if call_that_succeeded_first is None
            else _logged_success_row(call_that_succeeded_first.model_call_details.get("standard_logging_object"))
            or call_that_succeeded_first.queued_success_log_row
        )

        # Auth and pass-through failure bodies are unstripped client input, and
        # the logging handler below flattens body keys into model_call_details,
        # so drop the key before it can masquerade as the built payload.
        failure_request.pop("standard_logging_object", None)

        ### LOGGING ###
        if in_flight_logging_obj is None and isinstance(logging_obj, Logging) and logging_obj.prepared_cost is not None:
            await self._dispatch_proxy_only_failure_handlers(logging_obj, original_exception)
        elif not reply_logs_success and self._is_proxy_only_llm_api_error(
            original_exception=original_exception,
            error_type=error_type,
            route=user_api_key_dict.request_route,
            team_id=user_api_key_dict.team_id,
            stream_refused=_is_refused_stream(logging_obj),
        ):
            prepared: Final = await self._handle_logging_proxy_only_error(
                request_data=failure_request,
                user_api_key_dict=user_api_key_dict,
                route=route,
                original_exception=original_exception,
                error_type=error_type,
                dispatched_call_type=dispatched_call_type,
                logging_safe_proxy_server_request=logging_safe_proxy_server_request,
                deliver=in_flight_logging_obj is None,
            )
            if in_flight_logging_obj is not None:
                self._defer_until_stream_success_logged(
                    in_flight_logging_obj,
                    partial(
                        ProxyLogging._settle_failed_stream,
                        in_flight_logging_obj,
                        ProxyLogging._prepared_failure_delivery(prepared, original_exception),
                    ),
                )
        elif in_flight_logging_obj is not None:
            self._defer_until_stream_success_logged(
                in_flight_logging_obj, partial(ProxyLogging._settle_failed_stream, in_flight_logging_obj, None)
            )

        lift_failure_fields: Final = partial(
            offload_token_count(_failure_fields_to_lift),
            provider_billed=_provider_billed_the_failure(original_exception),
            dispatched_call_type=dispatched_call_type,
            route_call_type=_call_type_for_route(user_api_key_dict.request_route),
            answered_without_an_image=is_answer_without_an_image(original_exception),
        )
        lifted_at_failure: Final = await lift_failure_fields(failure_request)
        failure_request.update(lifted_at_failure)
        failure_request.update(
            _EMPTY_LIFT
            if in_flight_logging_obj is None
            else await _success_payload_as_its_log_shows_it(failure_logging_obj, lifted_at_failure)
        )
        failure_request.update(
            _failure_row_beside_the_success_row(failure_request.get("standard_logging_object"), success_row_of_the_call)
        )

        # Remove before callbacks iterate — not serialisable
        from litellm.proxy.litellm_pre_call_utils import carry_custom_guardrail_billing_provenance

        popped_logging_obj: Final[object] = request_data.pop("litellm_logging_obj", None)
        failure_request.pop("litellm_logging_obj", None)
        carry_custom_guardrail_billing_provenance(failure_request, popped_logging_obj)

        redacted_traceback_str: Final = redact_string(traceback_str) if traceback_str is not None else None
        run_callbacks: Final = partial(
            self._run_post_call_failure_callbacks,
            user_api_key_dict=user_api_key_dict,
            original_exception=original_exception,
            redacted_traceback_str=redacted_traceback_str,
        )

        callbacks: Final = litellm.callbacks
        waiting: Final = (
            () if in_flight_logging_obj is None else tuple(filter(_waits_for_stream_success_log, callbacks))
        )
        if in_flight_logging_obj is None or not waiting:
            return await run_callbacks(
                callbacks, failure_request, logging_obj=failure_logging_obj, alerts_charged_spend=True
            )

        async def run_waiting_once_the_success_logged(
            edited_request: Mapping[str, object], settled: frozenset[str]
        ) -> HTTPException | None:
            logged: Final = in_flight_logging_obj.isolated_copy()
            lifted_after_success: Final = await lift_failure_fields(
                {**edited_request, "litellm_logging_obj": logged}, success_logged=True
            )
            failure_row: Final = {
                **edited_request,
                **{key: value for key, value in lifted_after_success.items() if key not in settled},
            }
            return await run_callbacks(
                waiting,
                {
                    **failure_row,
                    **_failure_row_beside_the_success_row(
                        failure_row.get("standard_logging_object"),
                        _logged_success_row(logged.model_call_details.get("standard_logging_object")),
                    ),
                },
                logging_obj=logged,
                alerts_charged_spend=True,
            )

        lifted_request: Final = MappingProxyType(dict(failure_request))
        try:
            return await run_callbacks(
                tuple(callback for callback in callbacks if not _waits_for_stream_success_log(callback)),
                failure_request,
                logging_obj=failure_logging_obj,
                alerts_charged_spend=False,
            )
        finally:
            self._defer_until_stream_success_logged(
                in_flight_logging_obj,
                partial(
                    run_waiting_once_the_success_logged,
                    with_own_nested_containers(failure_request),
                    frozenset(lifted_at_failure) | _keys_replaced(lifted_request, failure_request),
                ),
            )

    async def _run_post_call_failure_callbacks(
        self,
        callbacks: Sequence[object],
        failure_request: dict[str, object],  # mutable-ok: the failure hooks edit their request in place
        user_api_key_dict: UserAPIKeyAuth,
        original_exception: Exception,
        redacted_traceback_str: str | None,
        logging_obj: object,
        alerts_charged_spend: bool,
    ) -> HTTPException | None:
        charged_costs_to_alert: Final = (
            _charged_failure_costs(
                _REQUEST_FIELDS.validate_python(failure_request), original_exception, user_api_key_dict
            )
            if alerts_charged_spend and self._alerts_customer_spend(user_api_key_dict)
            else ()
        )
        run: Final[HookRun[Exception]] = HookRun(response=original_exception)
        if not ProxyLogging.callback_capabilities().has_v2:
            for callback in callbacks:
                await self._post_call_failure_one(
                    run, failure_request, user_api_key_dict, redacted_traceback_str, callback, failure_request
                )
            self._alert_charged_failure_spend(user_api_key_dict, charged_costs_to_alert)
            return run.transformed
        await run_hook_subscribers(
            hook_subscribers(Hook.post_call_failure, callbacks, admit=Admit.every_entry),
            with_sources(
                hook_fields(failure_request, run, Field.error),
                DERIVED_POST_CALL_FAILURE_PROXY_FIELDS,
                HookArgs(
                    auth=user_api_key_dict,
                    request=failure_request,
                    result=original_exception,
                    traceback_str=redacted_traceback_str,
                ),
            ),
            partial(self._post_call_failure_one, run, failure_request, user_api_key_dict, redacted_traceback_str),
            on_abort=partial(_keep_v2_abort, run),
            call=partial(
                post_call_facts,
                failure_request,
                user_api_key_dict,
                logging_obj,
                failure_row_end_time(failure_request),
            ),
        )
        self._alert_charged_failure_spend(user_api_key_dict, charged_costs_to_alert)
        return run.transformed

    def _alerts_customer_spend(self, user_api_key_dict: UserAPIKeyAuth) -> bool:
        return (
            "webhook" in (self.slack_alerting_instance.alerting or ())
            and _charged_end_user(user_api_key_dict) is not None
            and not ProxyUpdateSpend.disable_spend_updates()
        )

    def _alert_charged_failure_spend(self, user_api_key_dict: UserAPIKeyAuth, charged_costs: Sequence[float]) -> None:
        if not charged_costs:
            return
        _ = spawn_logging_task(
            asyncio.get_running_loop(),
            self.slack_alerting_instance.customer_spend_alert(
                token=LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict),
                key_alias=user_api_key_dict.key_alias,
                end_user_id=_charged_end_user(user_api_key_dict),
                response_cost=sum(charged_costs),
                max_budget=user_api_key_dict.end_user_max_budget,
            ),
            task_name="customer spend alert",
        )

    async def _post_call_failure_one(
        self,
        run: HookRun[Exception],
        request_data: dict[str, object],  # mutable-ok: same request-payload shape as post_call_failure_hook's
        user_api_key_dict: UserAPIKeyAuth,
        redacted_traceback_str: str | None,
        callback: object,
        request: object,
    ) -> None:
        try:
            resolved: Final = _resolved_logger(callback)
            if resolved is None:
                return
            try:
                hook_result: Final = await resolved.async_post_call_failure_hook(
                    request_data=request_data,
                    user_api_key_dict=user_api_key_dict,
                    original_exception=run.response,
                    traceback_str=redacted_traceback_str,
                )
                if isinstance(hook_result, HTTPException):
                    run.keep_first(hook_result)
            except HTTPException as e:
                run.keep_first(e)
            except Exception as e:
                verbose_proxy_logger.exception("[Non-Blocking] Error in async_post_call_failure_hook callback: %s", e)
        except Exception as e:
            verbose_proxy_logger.exception("[Non-Blocking] Error setting up post_call_failure_hook callback: %s", e)

    def _is_proxy_only_llm_api_error(
        self,
        original_exception: Exception,
        error_type: ProxyErrorTypes | None = None,
        route: str | None = None,
        team_id: str | None = None,
        stream_refused: bool = False,
    ) -> bool:
        """
        Return True if the error is a Proxy Only LLM API Error

        Prevents double logging of LLM API exceptions

        e.g should only return True for:
            - Authentication Errors from user_api_key_auth
            - HTTP HTTPException (rate limit errors)
            - ProxyException (guardrail blocks, budget / rate-limit errors)
            - GuardrailRaisedException (guardrail blocks / guardrail failures)
            - ModifyResponseException that asks for it (a guardrail block answered as a reply)
        """

        #########################################################
        # Only log LLM API and info route errors for proxy level hooks
        # eg. Authentication errors, rate limit errors, etc.
        # Note: This fixes a security issue where we
        #       would log temporary keys/auth info
        #       from management endpoints
        #########################################################
        if route is None:
            return False
        if not (RouteChecks.runs_inference_checks(route) or RouteChecks.is_info_route(route)):
            return False
        # Dashboard session keys poll info routes in the background; their failures are not user requests.
        if RouteChecks.is_dashboard_session_info_route(route, team_id):
            return False

        return (
            isinstance(original_exception, _PROXY_ONLY_LLM_API_ERRORS)
            or (stream_refused and isinstance(original_exception, BlockedPiiEntityError))
            or (error_type == ProxyErrorTypes.auth_error)
            or (isinstance(original_exception, ModifyResponseException) and original_exception.log_as_failure)
        )

    async def _handle_logging_proxy_only_error(
        self,
        request_data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        route: str | None = None,
        original_exception: Exception | None = None,
        error_type: ProxyErrorTypes | None = None,
        dispatched_call_type: str | None = None,
        logging_safe_proxy_server_request: Mapping[str, object] | None = None,
        *,
        deliver: bool = True,
    ) -> Logging | None:
        """
        Handle logging for proxy only errors by calling `litellm_logging_obj.async_failure_handler`

        Is triggered when self._is_proxy_only_error() returns True. With deliver=False it stops before the failure
        handlers and returns the logging object it prepared, for the caller to deliver later
        """
        litellm_logging_obj: Logging | None = request_data.get("litellm_logging_obj", None)
        set_up_by_request: Final = litellm_logging_obj is not None
        request_fields: Final = cast(Mapping[str, object], request_data)  # cast-ok: request bodies are str-keyed JSON
        logged_metadata_keys: Final = _proxy_only_error_logged_metadata_keys(
            authenticated=error_type != ProxyErrorTypes.auth_error, past_pre_call=set_up_by_request
        )
        user_api_key_logged_metadata: Final = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(
            user_api_key_dict=user_api_key_dict
        )
        if litellm_logging_obj is None:
            from litellm._uuid import uuid
            from litellm.proxy.litellm_pre_call_utils import refused_request_logging_fields
            from litellm.proxy.proxy_server import proxy_config

            request_data.setdefault("litellm_call_id", str(uuid.uuid4()))

            route_call_type: Final = _call_type_for_route(route)
            route_prompt: Final = request_fields.get(_PROMPT_FIELD_BY_SETUP_CALL_TYPE.get(route_call_type, ""))
            litellm_logging_obj, data = litellm.utils.function_setup(
                original_function=(
                    route_call_type
                    if _is_text_or_message_prompt(route_prompt) and not _asks_for_message_redaction(request_fields)
                    else route
                )
                or "IGNORE_THIS",
                rules_obj=litellm.utils.Rules(),
                start_time=datetime.now(),
                **_proxy_only_error_log_fields(  # pyright: ignore[reportArgumentType]  # the allowlist never carries is_async_call
                    request_fields, logged_metadata_keys
                ),
                **refused_request_logging_fields(user_api_key_dict=user_api_key_dict, proxy_config=proxy_config),
            )
            request_data["litellm_logging_obj"] = litellm_logging_obj  # rebind-ok: lifted then popped by the caller
            request_data.update({REJECTED_BEFORE_REQUEST_SETUP_KEY: REJECTED_BEFORE_REQUEST_SETUP})
            normalized_metadata_slot(request_data, "metadata").update(
                {
                    **user_api_key_logged_metadata,
                    **LiteLLMProxyRequestSetup.get_tenant_logging_metadata(user_api_key_dict),
                }
            )

        if litellm_logging_obj is not None:
            ## UPDATE LOGGING INPUT
            _optional_params: Final[dict[str, object]] = {}  # mutable-ok: filled below, then handed to the logger
            _litellm_params: Final[dict[str, object]] = {}  # mutable-ok: filled below, then handed to the logger

            litellm_param_keys: Final = LoggedLiteLLMParams.__annotations__.keys()
            logged_fields: Final = _proxy_only_error_log_fields(request_fields, logged_metadata_keys)
            for k, v in logged_fields.items():
                if k in litellm_param_keys:
                    _litellm_params[k] = v
                elif k not in ("model", "user", "litellm_logging_obj") and k not in _PROMPT_FIELDS:
                    _optional_params[k] = v

            existing: Final = _as_str_mapping(
                litellm_logging_obj.litellm_params  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # Logging.litellm_params is untyped
            )
            litellm_params: Final = {
                **_litellm_params,
                **(
                    {"proxy_server_request": dict(logging_safe_proxy_server_request)}
                    if logging_safe_proxy_server_request is not None
                    else {}
                ),
                **(
                    sent_session_kwargs(
                        {key: value for key, value in request_fields.items() if key != SENT_SESSION_ID_PARAM_KEY}
                    )
                    if error_type != ProxyErrorTypes.auth_error
                    else {}
                ),
                "metadata": {
                    **_as_str_mapping(existing.get("metadata")),
                    **_as_str_mapping(_litellm_params.get("metadata")),
                    **user_api_key_logged_metadata,
                },
                **{
                    key: {
                        **_as_str_mapping(existing.get(key)),
                        **_as_str_mapping(value),
                        **user_api_key_logged_metadata,
                    }
                    for key, value in _litellm_params.items()
                    if key == "litellm_metadata"
                },
            }

            attribution: Final = _stamp_deployment_attribution(
                litellm_params,
                request_data.get("model"),
                user_api_key_dict.team_id,
                dispatched=_reached_deployment(litellm_logging_obj),
            )

            litellm_logging_obj.update_environment_variables(
                model=request_data.get("model", ""),
                user=request_data.get("user", ""),
                optional_params=_optional_params,
                litellm_params=litellm_params,
                **(
                    {"custom_llm_provider": attribution["custom_llm_provider"]}
                    if "custom_llm_provider" in attribution
                    else {}
                ),
                **{key: value for key, value in logged_fields.items() if key in _PROMPT_FIELDS},
            )

            input: list[object] | str | dict[str, object] = ""
            body_shape_call_type: str | None = None
            if "messages" in request_data and isinstance(request_data["messages"], list):
                input = request_data["messages"]
                litellm_logging_obj.model_call_details["messages"] = input
                body_shape_call_type = CallTypes.acompletion.value
            elif "prompt" in request_data and isinstance(request_data["prompt"], str):
                input = request_data["prompt"]
                litellm_logging_obj.model_call_details["prompt"] = input
                body_shape_call_type = CallTypes.atext_completion.value
            elif "input" in request_data and isinstance(request_data["input"], list):
                input = request_data["input"]
                litellm_logging_obj.model_call_details["input"] = input
                body_shape_call_type = CallTypes.aembedding.value
            resolved_call_type: Final = _call_type_for_route(route) or (
                None if set_up_by_request else dispatched_call_type or body_shape_call_type
            )
            if resolved_call_type is not None and litellm_logging_obj.call_type != CallTypes.pass_through.value:
                litellm_logging_obj.call_type = resolved_call_type
                litellm_logging_obj.model_call_details["call_type"] = resolved_call_type
            # Pass-through endpoints are logged via the callback loop's
            # async_post_call_failure_hook — skip pre_call and failure handlers.
            if litellm_logging_obj.call_type == CallTypes.pass_through.value:
                return
            # This is a proxy-gate error (auth/rate-limit) for a request that never
            # reached a provider. ``pre_call`` below still fires every callback's
            # input hook so the failure is logged — but tracing callbacks must not
            # fabricate an LLM-call span for a call that did not happen (and, since
            # this runs inside the live ``auth`` phase span, would otherwise nest it
            # under auth). The marker tells them to skip span creation.
            litellm_logging_obj.model_call_details[LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL] = True
            responses_text: Final = (
                _log_rejected_caller_input(
                    litellm_logging_obj, request_fields, route or user_api_key_dict.request_route
                )
                if isinstance(litellm_logging_obj, Logging)
                else None
            )
            litellm_logging_obj.pre_call(input=input if responses_text is None else responses_text, api_key="")
            if isinstance(litellm_logging_obj, Logging) and _is_refused_stream(litellm_logging_obj):
                await litellm_logging_obj.mask_refused_stream_failure_log()
            if not deliver:
                return litellm_logging_obj if isinstance(litellm_logging_obj, Logging) else None

            await self._dispatch_proxy_only_failure_handlers(
                litellm_logging_obj=litellm_logging_obj,
                original_exception=original_exception,
            )
        return None

    @staticmethod
    def _prepared_failure_delivery(
        prepared: Logging | None, original_exception: Exception
    ) -> Callable[[], Awaitable[None]] | None:
        if prepared is None:
            return None
        traceback_str: Final = _proxy_only_failure_traceback(original_exception)
        prepared.build_failure_payload(original_exception, traceback_str)
        return partial(ProxyLogging._dispatch_proxy_only_failure_handlers, prepared, original_exception, traceback_str)

    @staticmethod
    async def _dispatch_proxy_only_failure_handlers(
        litellm_logging_obj: Logging,
        original_exception: Exception | None,
        traceback_str: str | None = None,
    ) -> None:
        """Runs the async failure handler plus the threaded sync handler. Expected
        client (4xx) errors skip traceback formatting unless
        litellm.log_client_error_tracebacks is set."""
        resolved_traceback: Final = (
            _proxy_only_failure_traceback(original_exception) if traceback_str is None else traceback_str
        )
        await litellm_logging_obj.async_failure_handler(
            exception=original_exception,
            traceback_exception=resolved_traceback,
        )

        threading.Thread(
            target=litellm_logging_obj.failure_handler,
            args=(
                original_exception,
                resolved_traceback,
            ),
            kwargs={"for_async_request": True},
            daemon=True,
        ).start()

    async def _run_post_call_pipelines(
        self,
        data: dict[str, object],  # mutable-ok: same request-payload shape as post_call_success_hook's data
        user_api_key_dict: UserAPIKeyAuth,
        response: LLMResponseTypes,
    ) -> LLMResponseTypes | None:
        if _is_pending_background_response(response):
            _defer_post_call_pipelines(data, response)
            return None
        _, pipeline_response = await self._maybe_execute_pipelines(
            data=data,
            user_api_key_dict=user_api_key_dict,
            call_type=getattr(data.get("litellm_logging_obj"), "call_type", None) or "acompletion",
            event_hook="post_call",
            response=response,
        )
        return pipeline_response

    async def post_call_success_hook(
        self,
        data: dict[str, object],
        response: LLMResponseTypes,
        user_api_key_dict: UserAPIKeyAuth,
    ):
        """
        Allow user to modify outgoing data

        Covers:
        1. /chat/completions
        2. /embeddings
        3. /image/generation
        4. /files
        """
        guarded: Final = await without_hidden_token_data(
            response, self._post_call_success_response(data, response, user_api_key_dict)
        )
        stamp_server_span_metadata(data)
        return guarded

    async def _post_call_success_response(
        self,
        data: dict[str, object],  # mutable-ok: guardrail_to_apply is written into the live request
        response: LLMResponseTypes,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> LLMResponseTypes:
        from litellm.proxy.proxy_server import llm_router

        run: Final[HookRun[LLMResponseTypes]] = HookRun(response=response)
        pipeline_response: Final = await self._run_post_call_pipelines(
            data=data,
            user_api_key_dict=user_api_key_dict,
            response=response,
        )
        run.adopt(pipeline_response)

        pipeline_managed: Final = pipeline_managed_guardrail_names(data, "post_call")
        request_view: Final = _REQUEST_FIELDS.validate_python(data)
        guardrail_callbacks, other_callbacks = _partition_post_call_callbacks()
        guardrails: Final = _PostCallGuardrails(
            data=data,
            guardrail_data=check_and_merge_model_level_guardrails(data=data, llm_router=llm_router),
            request_view=request_view,
            pipeline_managed=pipeline_managed,
            user_api_key_dict=user_api_key_dict,
        )
        if not any(isinstance(callback, CustomLoggerV2) for callback in other_callbacks):
            await self._post_call_without_v2(run, guardrails, guardrail_callbacks, other_callbacks)
            return run.response
        fields: Final = with_sources(
            TokenDataCheckedFields(hook_fields(data, run, Field.response)),
            DERIVED_POST_CALL_SUCCESS_FIELDS,
            HookArgs(auth=user_api_key_dict, request=data),  # pyright: ignore[reportUnknownArgumentType]  # untyped legacy request dict
        )
        facts: Final = partial(post_call_facts, data, user_api_key_dict)
        await run_hook_subscribers(
            hook_subscribers(Hook.post_call_success, guardrail_callbacks),
            fields,
            partial(self._post_call_guardrail_start, run, guardrails),
            call=facts,
        )
        run.raise_flow_change()
        await run_hook_subscribers(
            hook_subscribers(Hook.post_call_success, other_callbacks),
            fields,
            partial(self._post_call_logger, run, data, user_api_key_dict),
            call=facts,
        )
        return run.response

    async def _post_call_without_v2(
        self,
        run: HookRun[LLMResponseTypes],
        guardrails: "_PostCallGuardrails",
        guardrail_callbacks: tuple[CustomGuardrail, ...],
        other_callbacks: tuple[CustomLogger, ...],
    ) -> None:
        flagged: Final = tuple((callback, adapter_for(callback).parallel) for callback in guardrail_callbacks)
        for callback, is_parallel in flagged:
            if not is_parallel:
                await self._post_call_guardrail_begin(run, guardrails, callback, parallel=False)
        parallel: Final = tuple(callback for callback, is_parallel in flagged if is_parallel)
        if parallel:
            started: Final = tuple(
                self._post_call_guardrail_begin(run, guardrails, callback, parallel=True) for callback in parallel
            )
            results: Final = await asyncio.gather(*started, return_exceptions=True)
            raised: Final = next((result for result in results if isinstance(result, BaseException)), None)
            if raised is not None:
                raise raised
        run.raise_flow_change()
        for callback in other_callbacks:
            if _overrides_hook(callback, "async_post_call_success_hook"):
                await self._post_call_logger(run, guardrails.data, guardrails.user_api_key_dict, callback, None)

    def _post_call_guardrail_start(
        self, run: HookRun[LLMResponseTypes], guardrails: "_PostCallGuardrails", callback: object, request: object
    ) -> Awaitable[None] | None:
        if not isinstance(callback, CustomGuardrail):
            return None
        return self._post_call_guardrail_begin(run, guardrails, callback, parallel=adapter_for(callback).parallel)

    async def _post_call_guardrail_begin(
        self,
        run: HookRun[LLMResponseTypes],
        guardrails: "_PostCallGuardrails",
        callback: CustomGuardrail,
        parallel: bool,
    ) -> None:
        if callback.guardrail_name and callback.guardrail_name in guardrails.pipeline_managed:
            return
        if not parallel:
            await self._post_call_sequential_guardrail(run, guardrails, callback)
            return
        await self._post_call_parallel_guardrail(
            run, guardrails, callback, guardrails.parallel_request_view(), run.parallel_slot()
        )

    async def _post_call_sequential_guardrail(
        self, run: HookRun[LLMResponseTypes], guardrails: "_PostCallGuardrails", callback: CustomGuardrail
    ) -> None:
        if (
            callback.should_run_guardrail(data=guardrails.guardrail_data, event_type=GuardrailEventHooks.post_call)
            is not True
        ):
            return
        if callback.post_call_already_checked(guardrails.request_view, run.response) is True:
            return
        run.adopt(
            await without_hidden_token_data(run.response, self._post_call_guardrail(guardrails, callback, run.response))
        )

    async def _post_call_parallel_guardrail(
        self,
        run: HookRun[LLMResponseTypes],
        guardrails: "_PostCallGuardrails",
        callback: CustomGuardrail,
        request_view: Mapping[str, object],
        slot: list[BaseException],  # mutable-ok: see _post_call_guardrail_start
    ) -> None:
        try:
            if (
                callback.should_run_guardrail(data=guardrails.guardrail_data, event_type=GuardrailEventHooks.post_call)
                is not True
            ):
                return
            if callback.post_call_already_checked(request_view, run.response) is True:
                return
            _ = await without_hidden_token_data(
                run.response, self._post_call_guardrail(guardrails, callback, run.response)
            )
        except BaseException as e:
            if not _exception_changes_request_flow(e):
                raise
            slot.append(e)

    async def _post_call_guardrail(
        self, guardrails: "_PostCallGuardrails", callback: CustomGuardrail, response: LLMResponseTypes
    ) -> LLMResponseTypes | None:
        data: Final = guardrails.data
        if routes_through_apply_guardrail(callback):
            data["guardrail_to_apply"] = callback
            return await self._run_guardrail_with_metrics(  # pyright: ignore[reportReturnType]  # unified hook is untyped
                callback,
                unified_guardrail.async_post_call_success_hook(
                    user_api_key_dict=guardrails.user_api_key_dict,
                    data=data,
                    response=response,
                ),
                "post_call",
                request_data=data,
                user_api_key_dict=guardrails.user_api_key_dict,
            )
        return await self._run_guardrail_with_metrics(
            callback,
            callback.async_post_call_success_hook(
                user_api_key_dict=guardrails.user_api_key_dict,
                data=data,
                response=response,
            ),
            "post_call",
            request_data=data,
            user_api_key_dict=guardrails.user_api_key_dict,
        )

    async def _post_call_logger(
        self,
        run: HookRun[LLMResponseTypes],
        data: dict[str, object],  # mutable-ok: same request-payload shape as post_call_success_hook's data
        user_api_key_dict: UserAPIKeyAuth,
        callback: object,
        request: object,
    ) -> None:
        if not isinstance(callback, CustomLogger):
            return
        run.adopt(
            await without_hidden_token_data(
                run.response,
                callback.async_post_call_success_hook(
                    user_api_key_dict=user_api_key_dict, data=data, response=run.response
                ),
            )
        )

    async def post_mcp_call_hook(
        self,
        response: "CallToolResult",
        request_data: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth | None = None,
    ) -> "CallToolResult":
        """
        Run guardrails configured for ``post_mcp_call`` against an MCP tool result.

        The MCP counterpart of ``post_call_success_hook``: guardrails that
        implement ``apply_guardrail`` see the tool result's text through the
        unified guardrail seam (``MCPGuardrailTranslationHandler``), so a text
        guardrail can mask sensitive values in the result without any MCP-specific
        code of its own. Guardrails that instead implement
        ``async_post_mcp_tool_call_hook`` are dispatched by
        ``Logging.async_post_mcp_tool_call_hook`` and are not run here.

        A guardrail that rejects the result raises, and the exception propagates
        (matching the inbound ``pre_mcp_call`` behavior) rather than being
        swallowed into an unguarded result.
        """
        caps: Final = ProxyLogging.callback_capabilities()
        if not caps.has_guardrail and not caps.has_v2:
            return response

        handler_cls: Final = load_guardrail_translation_mappings().get(CallTypes.call_mcp_tool)
        if handler_cls is None:
            verbose_proxy_logger.debug("MCP guardrail translation handler unavailable; skipping post_mcp_call hook")
            return response

        run: Final[HookRun[CallToolResult]] = HookRun(response=response)
        await run_hook_subscribers(
            hook_subscribers(Hook.mcp_tool_result, caps.hook_callbacks),
            hook_fields(request_data, run, Field.tool_result),
            partial(self._post_mcp_call_one, run, handler_cls, request_data, user_api_key_dict),
        )
        return run.response

    async def _post_mcp_call_one(
        self,
        run: HookRun["CallToolResult"],
        handler_cls: type["BaseTranslation"],
        request_data: Mapping[str, Any],
        user_api_key_dict: UserAPIKeyAuth | None,
        callback: object,
        request: object,
    ) -> None:
        if not isinstance(callback, CustomGuardrail):
            return
        if not scans_mcp_tool_results(callback):
            return
        if callback.should_run_guardrail(data=request_data, event_type=GuardrailEventHooks.post_mcp_call) is not True:
            return
        run.hold(
            await self._run_guardrail_with_metrics(
                callback,
                handler_cls().process_output_response(
                    response=run.response,
                    guardrail_to_apply=callback,
                    litellm_logging_obj=request_data.get("litellm_logging_obj"),
                    user_api_key_dict=user_api_key_dict,
                    request_data=request_data,
                ),
                "post_mcp_call",
                request_data=request_data,
                user_api_key_dict=user_api_key_dict,
            )
        )

    async def post_call_response_headers_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
        request_headers: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """
        Calls async_post_call_response_headers_hook on all CustomLogger callbacks.
        Merges all returned header dicts (later callbacks override earlier ones, whatever case they spell a name in).

        Returns:
            Dict[str, str]: Merged headers from all callbacks, under lowercase names. Set-Cookie keeps its spelling,
                since a response can carry several. Headers HTTP cannot carry are left out.
        """
        merged_headers: Final[dict[str, object]] = {}  # mutable-ok: callbacks merge their headers into it
        caps: Final = ProxyLogging.callback_capabilities()
        if not caps.has_post_call_response_headers and not caps.has_v2:
            return {}

        try:
            litellm_call_info: Final = self._build_litellm_call_info(data=data, response=response)
            await run_hook_subscribers(
                hook_subscribers(Hook.response_headers, litellm.callbacks, admit=Admit.every_entry),
                with_sources(
                    hook_fields(data, HookRun(response=merged_headers), Field.response_headers),
                    DERIVED_RESPONSE_HEADERS_FIELDS,
                    HookArgs(auth=user_api_key_dict, request=data),  # pyright: ignore[reportUnknownArgumentType]  # untyped legacy request dict
                ),
                partial(
                    self._response_headers_one,
                    merged_headers,
                    data,
                    user_api_key_dict,
                    response,
                    request_headers,
                    litellm_call_info,
                ),
                call=partial(post_call_facts, data, user_api_key_dict),
            )
        except Exception as e:
            verbose_proxy_logger.exception("Error in post_call_response_headers_hook: %s", str(e))
        return callback_response_headers(merged_headers)

    async def _response_headers_one(
        self,
        merged_headers: dict[str, object],  # mutable-ok: the merged headers this hook returns
        data: dict[str, object],  # mutable-ok: same request-payload shape as post_call_response_headers_hook's
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
        request_headers: dict[str, str] | None,  # mutable-ok: same shape as post_call_response_headers_hook's
        litellm_call_info: dict[str, object],  # mutable-ok: same shape as _build_litellm_call_info's
        callback: object,
        request: object,
    ) -> None:
        resolved: Final = _resolved_logger(callback)
        if resolved is None or not _overrides_hook(resolved, "async_post_call_response_headers_hook"):
            return
        result: Final = (
            await resolved.async_post_call_response_headers_hook(
                data=data,
                user_api_key_dict=user_api_key_dict,
                response=response,
                request_headers=request_headers,
                litellm_call_info=litellm_call_info,
            )
            if _accepts_litellm_call_info(resolved)
            else await resolved.async_post_call_response_headers_hook(
                data=data,
                user_api_key_dict=user_api_key_dict,
                response=response,
                request_headers=request_headers,
            )
        )
        if result is not None:
            _merge_as_latest(merged_headers, result)

    @staticmethod
    def filters_listed_models() -> bool:
        return bool(hook_subscribers(Hook.list_models, ProxyLogging.callback_capabilities().hook_callbacks).entries)

    async def hidden_by_listing_callbacks(
        self, user_api_key_dict: UserAPIKeyAuth, model_names: Sequence[str]
    ) -> frozenset[str]:
        caps: Final = ProxyLogging.callback_capabilities()
        if not caps.listed_models_filters and not caps.has_v2:
            return frozenset()
        candidates: Final = tuple(model_names)
        run: Final[HookRun[tuple[str, ...]]] = HookRun(response=candidates)
        await run_hook_subscribers(
            hook_subscribers(Hook.list_models, caps.hook_callbacks),
            HookRunFields(KwargsFields(_NO_KWARGS, _NO_KEYS), run, Field.model_list),
            partial(self._filter_listed_models, run, user_api_key_dict),
        )
        return frozenset(candidates).difference(run.response)

    @staticmethod
    async def _filter_listed_models(
        run: HookRun[tuple[str, ...]], user_api_key_dict: UserAPIKeyAuth, callback: object, request: object
    ) -> None:
        names: Final = run.response
        if not names or not isinstance(callback, CustomLogger):
            return
        returned: Final = await callback.async_filter_listed_models(user_api_key_dict, names)
        try:
            kept: Final = frozenset(_LISTED_MODEL_NAMES.validate_python(returned))
        except ValidationError:
            _raise_malformed_listing_filter_return(MalformedListingFilterReturn(callback=type(callback).__name__))
        run.hold(tuple(name for name in names if name in kept))

    @staticmethod
    def _build_litellm_call_info(data: dict, response: object) -> dict[str, object]:
        """
        Build a normalized dict of routing metadata from response._hidden_params
        and data, abstracting away the metadata vs litellm_metadata split.
        """
        hidden_params: Final = getattr(response, "_hidden_params", {}) or {}

        # model_info: check both metadata keys (chat uses "metadata", responses uses "litellm_metadata")
        model_info: Final = (
            (data.get("metadata") or {}).get("model_info")
            or (data.get("litellm_metadata") or {}).get("model_info")
            or {}
        )

        return {
            "custom_llm_provider": hidden_params.get("custom_llm_provider")
            or getattr(response, "custom_llm_provider", None),
            "model_info": model_info,
            "api_base": hidden_params.get("api_base"),
            "model_id": hidden_params.get("model_id"),
        }

    def is_a2a_streaming_response(self, response: Mapping[str, object]) -> bool:
        expected_keys: Final = ["jsonrpc", "id", "result"]
        return all(key in response for key in expected_keys)

    async def async_post_call_streaming_hook(
        self,
        data: dict[str, object],
        response: object,
        user_api_key_dict: UserAPIKeyAuth,
        str_so_far: str | None = None,
    ) -> object:
        """
        Allow user to modify outgoing streaming data -> per chunk

        Covers:
        1. /chat/completions
        """
        # Per-chunk fast path: skip the response-string materialization and
        # callback scan when no configured callback overrides
        # ``async_post_call_streaming_hook``. ``get_response_string`` walks every choice/delta on the
        # chunk so paying it per chunk for no-op callbacks dominated stream
        # CPU time even after the iterator-chain fix.
        caps: Final = ProxyLogging.callback_capabilities()
        if not ProxyLogging.has_streaming_chunk_hook_overrides():
            return response

        from litellm.proxy.proxy_server import llm_router

        response_str: str | None = None
        if isinstance(response, (ModelResponse, ModelResponseStream)):
            response_str = litellm.get_response_string(response_obj=response)
        elif is_str_keyed_dict(response) and self.is_a2a_streaming_response(response):
            from litellm.llms.a2a.common_utils import extract_text_from_a2a_response

            response_str = extract_text_from_a2a_response(response)
        if response_str is not None:
            # Cache model-level guardrails check per-request to avoid repeated
            # dict lookups + llm_router.get_deployment() per callback per chunk.
            _cached_guardrail_data: dict | None = None
            _guardrail_data_computed = False
            pipeline_gated: Final = (
                stream_gated_guardrail_names(data, user_api_key_dict) if caps.has_guardrail else frozenset()
            )

            for callback in litellm.callbacks:
                try:
                    if isinstance(callback, CustomGuardrail):
                        if callback.guardrail_name in pipeline_gated:
                            continue
                        # Main - V2 Guardrails implementation
                        from litellm.types.guardrails import GuardrailEventHooks

                        ## CHECK FOR MODEL-LEVEL GUARDRAILS (cached per-request)
                        if not _guardrail_data_computed:
                            _cached_guardrail_data = check_and_merge_model_level_guardrails(
                                data=data, llm_router=llm_router
                            )
                            _guardrail_data_computed = True

                        if (
                            callback.should_run_guardrail(
                                data=_cached_guardrail_data,
                                event_type=GuardrailEventHooks.post_call,
                            )
                            is not True
                        ):
                            continue
                    _callback = _resolve_callback(callback)
                    if isinstance(_callback, CustomLogger):
                        response = _drop_token_ids_ahead_of_chunk_check(  # rebind-ok: hooks see the filtered chunk
                            _callback, response, data
                        )
                        if not response_str:
                            continue
                        callback_response = await self._invoke_streaming_chunk_callback(
                            callback=_callback,
                            user_api_key_dict=user_api_key_dict,
                            response_text=(str_so_far or "") + response_str,
                            data=data,
                        )
                        if callback_response is not None:
                            response = callback_response
                except Exception as e:
                    raise e
        return response

    async def _invoke_streaming_chunk_callback(
        self,
        callback: CustomLogger,
        user_api_key_dict: UserAPIKeyAuth,
        response_text: str,
        data: Mapping[str, object],
    ) -> object:
        recorded_before: Final = (
            len(recorded_guardrail_information(data)) if isinstance(callback, CustomGuardrail) else 0
        )
        try:
            return await callback.async_post_call_streaming_hook(
                user_api_key_dict=user_api_key_dict,
                response=response_text,
            )
        except Exception as hook_exc:
            if isinstance(callback, CustomGuardrail):
                self.emit_guardrail_action_metrics(
                    guardrail_name=callback.guardrail_name or type(callback).__name__,
                    hook_type="post_call",
                    request_data=data,
                    recorded_before=recorded_before,
                    status="error",
                    exc=hook_exc,
                    user_api_key_dict=user_api_key_dict,
                )
            raise

    async def async_post_call_streaming_iterator_hook(
        self,
        response,
        user_api_key_dict: UserAPIKeyAuth,
        request_data: dict[str, object],
    ):
        """
        Allow user to modify outgoing streaming data -> Given a whole response iterator.
        This hook is best used when you need to modify multiple chunks of the response at once.

        Covers:
        1. /chat/completions
        """
        caps: Final = ProxyLogging.callback_capabilities()
        post_call_pipelines: Final = _streamable_post_call_pipelines(request_data, user_api_key_dict)
        # Fast path: no real overrides. Internal proxy CustomLogger callbacks
        # (e.g. _PROXY_CacheControlCheck, ManagedFiles) inherit the default
        # ``async for chunk: yield chunk`` body, so wrapping the iterator
        # through each of them adds N pass-through trampolines per chunk for
        # zero behavior change. Skip the chain entirely and stream through.
        if not caps.iterator_overrides and not post_call_pipelines:
            try:
                async for chunk in response:
                    yield chunk
            except (GeneratorExit, asyncio.CancelledError):
                raise
            except Exception as e:
                if not ProxyLogging._discard_deferred_stream_logging_for_failure(request_data, e):
                    ProxyLogging.fire_deferred_stream_logging(request_data)
                raise
            stamp_server_span_metadata(request_data)
            ProxyLogging.fire_deferred_stream_logging(request_data)
            return

        from litellm.proxy.proxy_server import llm_router

        # Merge model-level guardrails before checking which guardrails to run
        request_data = check_and_merge_model_level_guardrails(data=request_data, llm_router=llm_router)

        stream_call_type: Final = ProxyLogging._stream_call_type(user_api_key_dict)
        stream_needs_translation: Final = stream_call_type in NON_OPENAI_STREAM_GUARDRAIL_TRANSLATION_CALL_TYPES

        pipeline_gated_names: Final = _pipeline_step_guardrail_names(post_call_pipelines)
        running_overrides: Final = tuple(
            (callback, kind)
            for callback, kind in caps.iterator_overrides
            if not isinstance(callback, CustomGuardrail)
            or (
                callback.guardrail_name not in pipeline_gated_names
                and callback.should_run_guardrail(data=request_data, event_type=GuardrailEventHooks.post_call) is True
            )
        )
        drops_token_ids: Final = bool(post_call_pipelines) or any(
            isinstance(callback, CustomGuardrail) for callback, _ in running_overrides
        )
        if drops_token_ids:
            _drop_built_stream_token_ids(request_data)
        upstream: Final = cast(AsyncIterable[object], response)  # cast-ok: the hook's response parameter is untyped
        read_tap: Final = _ReadBytesTap(upstream) if _is_messages_route(user_api_key_dict) else None
        source: Final = upstream if read_tap is None else read_tap
        current_response = _without_token_id_only_chunks(source) if drops_token_ids else source
        guarded_layers: Final[list[AsyncGenerator[object, None]]] = []  # mutable-ok: closed on disconnect
        for resolved_callback, kind in running_overrides:
            effective_kind = (
                "apply_guardrail"
                if (
                    kind == "override"
                    and stream_needs_translation
                    and isinstance(resolved_callback, CustomGuardrail)
                    and resolved_callback.uses_apply_guardrail_interface()
                    and getattr(resolved_callback, "use_native_lifecycle_hooks", False) is not True
                    and not resolved_callback.mask_response_content
                )
                else kind
            )
            hook: _StreamIteratorHook[object] = (
                partial(
                    resolved_callback.async_post_call_streaming_iterator_hook,
                    user_api_key_dict=user_api_key_dict,
                    request_data=request_data,
                )
                if effective_kind == "override"
                else partial(
                    unified_guardrail.async_post_call_streaming_iterator_hook,
                    user_api_key_dict=user_api_key_dict,
                    request_data=request_data,
                    guardrail_to_apply=resolved_callback,
                    buffer_until_moderated_default=(kind == "override"),
                    moderate_each_chunk_default=stream_call_type in A2A_CALL_TYPES,
                )
            )
            current_response = self._wrap_streaming_iterator_with_enrichment(
                resolved_callback,
                current_response,
                hook,
                request_data=request_data,
                user_api_key_dict=user_api_key_dict,
            )
            guarded_layers.append(current_response)

        pipeline_translation: Final = (
            resolve_endpoint_translation(user_api_key_dict, None) if post_call_pipelines else None
        )
        if pipeline_translation is not None:
            pipeline_stream: Final = (
                self._pipeline_scanned_live_stream
                if _pipelines_stream_live(post_call_pipelines)
                else self._pipeline_gated_stream
            )
            current_response = pipeline_stream(
                response=current_response,
                user_api_key_dict=user_api_key_dict,
                request_data=request_data,
                pipelines=post_call_pipelines,
                translation=pipeline_translation,
            )
            guarded_layers.append(current_response)

        served_chunks: Final[list[object]] = []  # mutable-ok: accumulates while yielding to the client
        try:
            async for chunk in current_response:
                served_chunks.append(chunk)
                if drops_token_ids:
                    _drop_stream_chunk_token_ids(served_chunks[-1])
                yield chunk
        except (GeneratorExit, asyncio.CancelledError):
            await ProxyLogging._close_guarded_layers(guarded_layers)
            await ProxyLogging._record_served_stream_output(request_data, served_chunks)
            raise
        except Exception as e:
            unlogged_billing: Final = ProxyLogging._refuse_unparked_stream(request_data, e, read_tap, upstream)
            if unlogged_billing is None and not ProxyLogging._discard_deferred_stream_logging_for_failure(
                request_data, e
            ):
                await ProxyLogging._flush_stream_logging_before_failure(request_data, served_chunks, upstream)
                raise
            await ProxyLogging._bill_refused_stream(
                request_data,
                served_chunks,
                unlogged_billing,
                partial(
                    self.post_call_failure_hook,  # pyright: ignore[reportUnknownMemberType]  # the hook's request_data parameter is a bare dict
                    request_data=request_data,
                    original_exception=e,
                    user_api_key_dict=user_api_key_dict,
                ),
            )
            raise

        stamp_server_span_metadata(request_data)
        await ProxyLogging._log_finished_stream(
            request_data,
            partial(
                self.post_call_failure_hook,  # pyright: ignore[reportUnknownMemberType]  # the hook's request_data parameter is a bare dict
                request_data,
                user_api_key_dict=user_api_key_dict,
            ),
            served_chunks,
            read_tap,
            upstream,
        )

    @staticmethod
    async def _log_finished_stream(
        request_data: Mapping[str, object],
        report_failure: Callable[[Exception], Awaitable[HTTPException | None]],
        served_chunks: Sequence[object],
        read_tap: "_ReadBytesTap[object] | None",
        provider_stream: object,
    ) -> None:
        if await ProxyLogging._log_stream_refused_in_band(
            request_data, report_failure, served_chunks, read_tap, provider_stream
        ):
            return
        # Fire deferred logging AFTER all guardrail end-of-stream blocks
        # completed.  unified_guardrail writes guardrail_information during
        # its end-of-stream block (inside current_response), so by the time
        # we reach this point the metadata is fully populated.
        # Rebuilding the served output only feeds logging, so it runs after the stream closes,
        # unless enough rebuilds are already pending that this stream should wait like it used to.
        ProxyLogging._drop_unfinished_chat_stream_dispatch(request_data, provider_stream)
        if len(_ROOTED_STREAM_LOGGING_TASKS) >= _MAX_BACKGROUND_SERVED_OUTPUT_REBUILDS:
            await ProxyLogging._record_served_stream_output(request_data, served_chunks)
            ProxyLogging.fire_deferred_stream_logging(request_data)
            return
        ProxyLogging._log_served_stream_in_background(request_data, served_chunks)

    async def async_post_call_event_stream_iterator_hook(
        self,
        response: AsyncIterable[object],
        user_api_key_dict: UserAPIKeyAuth,
        request_data: dict[str, object],  # mutable-ok: same request-payload shape the hooks mutate
        guardrails: Sequence[tuple[CustomGuardrail, bool]],
    ) -> AsyncGenerator[object, None]:
        """
        Run post_call guardrails over a provider event stream the proxy relays as it arrives, such as a Bedrock
        Converse stream on the passthrough route. Each guardrail scans the stream through the unified guardrail, as
        on /v1/messages; its flag says whether it holds the stream until moderated by default.
        """
        from litellm.proxy.proxy_server import llm_router

        merged_request_data: Final[dict[str, object]] = check_and_merge_model_level_guardrails(  # pyright: ignore[reportUnknownVariableType]  # returns the untyped request dict  # mutable-ok: same request-payload shape the hooks mutate
            data=request_data, llm_router=llm_router
        )
        current_response: AsyncIterable[object] = response  # rebind-ok: each guardrail wraps the previous layer
        guarded_layers: Final[list[AsyncGenerator[object, None]]] = []  # mutable-ok: closed on disconnect
        for guardrail, holds_until_moderated in guardrails:
            if guarded_layers:
                current_response = ProxyLogging._released_copies(current_response)
                guarded_layers.append(current_response)
            current_response = self._wrap_streaming_iterator_with_enrichment(
                guardrail,
                current_response,
                partial(
                    unified_guardrail.async_post_call_streaming_iterator_hook,  # pyright: ignore[reportUnknownMemberType]  # takes the untyped request dict
                    user_api_key_dict=user_api_key_dict,
                    request_data=merged_request_data,
                    guardrail_to_apply=guardrail,
                    buffer_until_moderated_default=holds_until_moderated,
                ),
                request_data=merged_request_data,
                user_api_key_dict=user_api_key_dict,
            )
            guarded_layers.append(current_response)
        try:
            async for item in current_response:
                yield item
        except (GeneratorExit, asyncio.CancelledError):
            await ProxyLogging._close_guarded_layers(guarded_layers)
            raise
        stamp_server_span_metadata(merged_request_data)

    async def _pipeline_gated_stream(
        self,
        response: AsyncIterable[object],
        user_api_key_dict: UserAPIKeyAuth,
        request_data: dict[str, object],  # mutable-ok: same request-payload shape the hooks mutate
        pipelines: "tuple[tuple[str, GuardrailPipeline], ...]",
        translation: "tuple[str, BaseTranslation]",
    ) -> "AsyncGenerator[object, None]":
        """
        Execute post_call policy pipelines against a streamed response.

        Buffers the whole stream (nothing reaches the client until every
        pipeline allows it), then runs each pipeline's steps against the
        assembled output through the endpoint guardrail translation, the same
        machinery flat post_call guardrails use at end of stream. An allow
        releases the buffered chunks: verbatim when no guardrail rewrote the
        output, rewritten in place when one rewrote text or a tool call and the
        translation delivers ended-stream rewrites (later steps then re-scan the
        rewritten chunks, so rewrites chain). A rewrite the translation cannot
        deliver yet (one on a route without write-back, or a shape the route
        refuses) is discarded by the executor and the original chunks are
        released; a block or modify_response terminates with the translation's
        block chunks or the raised error.
        """
        buffered: Final[list[object]] = []  # mutable-ok: accumulates the stream before the pipeline verdict
        async for item in response:
            buffered.append(item)
        if not buffered:
            return

        call_type, endpoint_translation = translation

        steps_that_ran: frozenset[str] = frozenset()  # rebind-ok: a later pipeline keeps a step an earlier one ran
        for index, (policy_name, pipeline) in enumerate(pipelines):
            result: PipelineExecutionResult = await PipelineExecutor.execute_steps(
                steps=pipeline.steps,
                mode="post_call",
                data=request_data,
                user_api_key_dict=user_api_key_dict,
                call_type=call_type,
                policy_name=policy_name,
                streaming_chunks=buffered,
                endpoint_translation=endpoint_translation,
            )
            steps_that_ran = steps_that_ran | _steps_that_ran(result)
            if _stream_log_waits_for_its_pipelines(request_data):
                _drop_response_steps_that_did_not_run(
                    request_data,
                    _pipelines_settled_by(pipelines, index, result),
                    steps_that_ran | _steps_later_pipelines_still_run(pipelines, index, result),
                )
            try:
                ProxyLogging._handle_pipeline_result(
                    result, data=request_data, policy_name=policy_name, original_response=buffered
                )
            except ModifyResponseException as e:
                if e.original_response is None:
                    e.original_response = buffered
                async for block_chunk in unified_guardrail.handle_streaming_block(
                    e, endpoint_translation, stream_started=False, responses_so_far=()
                ):
                    yield block_chunk
                return
            except HTTPException as e:
                async for error_chunk in unified_guardrail.emit_streaming_http_error(
                    e, call_type, buffered, request_data
                ):
                    yield error_chunk
                return

        for buffered_item in buffered:
            yield buffered_item

    async def _pipeline_scanned_live_stream(
        self,
        response: AsyncIterable[object],
        user_api_key_dict: UserAPIKeyAuth,
        request_data: dict[str, object],  # mutable-ok: same request-payload shape the hooks mutate
        pipelines: "tuple[tuple[str, GuardrailPipeline], ...]",
        translation: "tuple[str, BaseTranslation]",
    ) -> "AsyncGenerator[object, None]":
        """
        Execute detect-only post_call policy pipelines against a streamed response the client receives live.

        Every chunk reaches the client as the provider sends it. Once the stream ends, each pipeline's steps run
        against a copy of the assembled output, the same end-of-stream scan ``_pipeline_gated_stream`` runs
        before release. The steps can only allow or pass to the next one, so the scan records each guardrail's
        verdict in guardrail_information without changing what was sent; the executor discards a rewrite right
        after the step that returned it, with a warning, so every step scans the text the client received. A
        stream cut short, by a client disconnect or by a provider error after some chunks went out, still gets
        the scan over what the client received, shielded from cancellation, and a scan that raises then records
        guardrail_failed_to_respond for every step guardrail without a verdict, so the spend log never shows a
        silent skip.
        """
        released: Final[list[object]] = []  # mutable-ok: accumulates the chunks the client already received
        try:
            async for item in response:
                released.append(item)
                yield item
        except (GeneratorExit, asyncio.CancelledError, Exception):
            if released:
                await self._scan_pipeline_stream_cut_short(
                    released=released,
                    user_api_key_dict=user_api_key_dict,
                    request_data=request_data,
                    pipelines=pipelines,
                    translation=translation,
                )
            raise
        if not released:
            return
        with anyio.CancelScope(shield=True):
            await self._scan_released_pipeline_stream(
                originals=released,
                user_api_key_dict=user_api_key_dict,
                request_data=request_data,
                pipelines=pipelines,
                translation=translation,
            )

    async def _scan_released_pipeline_stream(
        self,
        *,
        originals: Sequence[object],
        user_api_key_dict: UserAPIKeyAuth,
        request_data: dict[str, object],  # mutable-ok: same request-payload shape the hooks mutate
        pipelines: "tuple[tuple[str, GuardrailPipeline], ...]",
        translation: "tuple[str, BaseTranslation]",
    ) -> None:
        call_type, endpoint_translation = translation
        scanned: Final[list[object]] = list(copy.deepcopy(tuple(originals)))  # mutable-ok: executor scans in place
        for policy_name, pipeline in pipelines:
            result: PipelineExecutionResult = await PipelineExecutor.execute_steps(
                steps=pipeline.steps,
                mode="post_call",
                data=request_data,
                user_api_key_dict=user_api_key_dict,
                call_type=call_type,
                policy_name=policy_name,
                streaming_chunks=scanned,
                endpoint_translation=endpoint_translation,
                stream_already_sent=True,
            )
            ProxyLogging._handle_pipeline_result(
                result, data=request_data, policy_name=policy_name, original_response=originals
            )

    async def _scan_pipeline_stream_cut_short(
        self,
        *,
        released: Sequence[object],
        user_api_key_dict: UserAPIKeyAuth,
        request_data: dict[str, object],  # mutable-ok: same request-payload shape the hooks mutate
        pipelines: "tuple[tuple[str, GuardrailPipeline], ...]",
        translation: "tuple[str, BaseTranslation]",
    ) -> None:
        _call_type, endpoint_translation = translation
        recorded_before: Final = len(recorded_guardrail_information(request_data))
        with anyio.CancelScope(shield=True):
            try:
                await self._scan_released_pipeline_stream(
                    originals=endpoint_translation.released_stream_as_ended(copy.deepcopy(tuple(released))),
                    user_api_key_dict=user_api_key_dict,
                    request_data=request_data,
                    pipelines=pipelines,
                    translation=translation,
                )
            except Exception as e:  # noqa: BLE001  # the stream already ended, so the verdict can only be recorded
                verbose_proxy_logger.warning(
                    "Policy pipelines scanned a stream that was cut short and raised %s",
                    type(e).__name__,
                )
                recorded_names: Final = frozenset(
                    entry["guardrail_name"]
                    for entry in recorded_guardrail_information(request_data)[recorded_before:]
                    if "guardrail_name" in entry
                )
                unsettled: Final = tuple(
                    PipelineExecutor.find_guardrail_callback(step.guardrail)
                    for step in _pipeline_steps(pipelines)
                    if step.guardrail not in recorded_names
                )
                for callback in unsettled:
                    if callback is None:
                        continue
                    callback.add_standard_logging_guardrail_information_to_request_data(
                        guardrail_json_response=e,
                        request_data=request_data,
                        guardrail_status="guardrail_failed_to_respond",
                        event_type=GuardrailEventHooks.post_call,
                    )

    @staticmethod
    async def _released_copies(items: AsyncIterable[object]) -> AsyncGenerator[object, None]:
        """Each item a guardrail layer released, copied for the next layer, so a rewrite the earlier layer writes
        back once its stream ends never reaches items the next layer is still holding."""
        async for item in items:
            yield copy.copy(item)

    @staticmethod
    async def _close_guarded_layers(layers: Sequence[AsyncGenerator[object, None]]) -> None:
        for layer in reversed(layers):
            try:
                await layer.aclose()
            except Exception as e:  # noqa: BLE001  # one failing callback cleanup must not skip the inner ones
                verbose_proxy_logger.warning(
                    "Closing a streaming callback layer after a client disconnect raised %s", type(e).__name__
                )

    @staticmethod
    async def _record_served_stream_output(request_data: Mapping[str, object], served_chunks: Sequence[object]) -> None:
        logging_obj: Final = request_data.get("litellm_logging_obj")
        if not isinstance(logging_obj, Logging) or is_redacted_no_log_call(request_data):
            return
        texts: Final = await offload_token_count(served_stream_output_texts)(served_chunks)
        record_served_output_texts(logging_obj.model_call_details, texts)

    @staticmethod
    def _log_served_stream_in_background(request_data: Mapping[str, object], served_chunks: Sequence[object]) -> None:
        deferred_logging: Final = ProxyLogging._take_deferred_stream_logging(request_data)
        rooted: Final = ProxyLogging._spawn_rooted(
            ProxyLogging._log_served_stream(request_data, served_chunks, deferred_logging)
        )
        if deferred_logging is not None:
            ProxyLogging._track_stream_success_log(request_data, rooted)

    @staticmethod
    async def _log_served_stream(
        request_data: Mapping[str, object],
        served_chunks: Sequence[object],
        deferred_logging: Coroutine[object, object, object] | None,
    ) -> None:
        try:
            await ProxyLogging._record_served_stream_output(request_data, served_chunks)
        finally:
            if deferred_logging is not None:
                _ = await deferred_logging

    @staticmethod
    def _spawn_rooted(work: Coroutine[object, object, None]) -> asyncio.Task[object]:
        task: Final[asyncio.Task[object]] = asyncio.create_task(work)
        _ROOTED_STREAM_LOGGING_TASKS.add(task)
        task.add_done_callback(_ROOTED_STREAM_LOGGING_TASKS.discard)
        return task

    @staticmethod
    def _track_stream_success_log(request_data: Mapping[str, object], success_log: "asyncio.Future[object]") -> None:
        logging_obj: Final = request_data.get("litellm_logging_obj")
        if isinstance(logging_obj, Logging):
            logging_obj.track_stream_success_log(success_log)

    @staticmethod
    def _take_deferred_stream_logging(request_data: Mapping[str, object]) -> Coroutine[object, object, object] | None:
        logging_obj: Final = request_data.get("litellm_logging_obj")
        if logging_obj is None:
            return None
        _deferred_cb: Final[Callable[..., Coroutine[object, object, object]] | None] = getattr(
            logging_obj, "_on_deferred_stream_complete", None
        )
        _args: Final[tuple[object, ...] | None] = getattr(logging_obj, "_deferred_stream_complete_args", None)
        if _deferred_cb is None or _args is None:
            return None
        logging_obj._on_deferred_stream_complete = None  # pyright: ignore[reportAttributeAccessIssue]  # slot parked by the stream iterators
        logging_obj._deferred_stream_complete_args = None  # pyright: ignore[reportAttributeAccessIssue]  # slot parked by the stream iterators
        return _deferred_cb(*_args)

    @staticmethod
    def fire_deferred_stream_logging(request_data: Mapping[str, object]) -> None:
        """
        Fire the deferred streaming logging callback after the full streaming
        pipeline (including guardrail end-of-stream blocks) has completed.

        CSW.__anext__ stores the callback and args on logging_obj instead of
        scheduling via create_task (which would race with unified_guardrail's
        end-of-stream block).  This method retrieves and fires them.
        """
        deferred_logging: Final = ProxyLogging._take_deferred_stream_logging(request_data)
        if deferred_logging is not None:
            ProxyLogging._track_stream_success_log(
                request_data,
                spawn_logging_task(
                    asyncio.get_running_loop(), deferred_logging, task_name="Deferred stream success log"
                ),
            )

    _fire_deferred_stream_logging = fire_deferred_stream_logging

    @staticmethod
    async def _log_stream_refused_in_band(
        request_data: Mapping[str, object],
        report_failure: Callable[[Exception], Awaitable[HTTPException | None]],
        served_chunks: Sequence[object],
        read_tap: "_ReadBytesTap[object] | None",
        provider_stream: object,
    ) -> bool:
        """Log a stream a guardrail refused with an in-stream error frame as the failure it would have raised.
        Returns False when the stream was not refused that way, or when it replays a cached response or one whose
        success log already went out, so the caller logs it as it ended and nothing is billed twice."""
        logging_obj: Final = request_data.get("litellm_logging_obj")
        refusal: Final = logging_obj.stream_refused_in_band if isinstance(logging_obj, Logging) else None
        if not isinstance(logging_obj, Logging) or refusal is None:
            return False
        if logging_obj.async_success_log_enqueued or _replays_cached_response(logging_obj):
            return False
        fail_request: Final = partial(report_failure, refusal)
        unlogged_billing: Final = ProxyLogging._refuse_unparked_stream(request_data, refusal, read_tap, provider_stream)
        if unlogged_billing is not None or ProxyLogging._discard_deferred_stream_logging_for_failure(
            request_data, refusal
        ):
            await ProxyLogging._bill_refused_stream(request_data, served_chunks, unlogged_billing, fail_request)
        else:
            await ProxyLogging._flush_stream_logging_before_failure(request_data, served_chunks, provider_stream)
        if logging_obj.claim_stream_failure_report():
            _ = await ProxyLogging.shield_refused_stream_failure_report(fail_request(), logging_obj)
        return True

    @staticmethod
    async def _flush_stream_logging_before_failure(
        request_data: Mapping[str, object], served_chunks: Sequence[object], provider_stream: object
    ) -> None:
        await ProxyLogging._record_served_stream_output(request_data, served_chunks)
        ProxyLogging._drop_unfinished_chat_stream_dispatch(request_data, provider_stream)
        ProxyLogging._bill_failure_on_parked_stream_success(request_data)
        ProxyLogging.fire_deferred_stream_logging(request_data)

    @staticmethod
    def _bill_failure_on_parked_stream_success(request_data: Mapping[str, object]) -> None:
        match request_data.get("litellm_logging_obj"):
            case Logging(_deferred_stream_complete_args=(BilledRoundsDispatch(earlier_rounds_only=True),)):
                return
            case Logging(_deferred_stream_complete_args=tuple()) as logging_obj:
                logging_obj.bill_failure_on_stream_success()
            case _:
                return

    @staticmethod
    def _drop_unfinished_chat_stream_dispatch(request_data: Mapping[str, object], provider_stream: object) -> None:
        """A chat stream bridged to the Responses API parks its inner Responses stream's success log before its chat
        wrapper finishes, where a plain chat stream parks nothing, so a stream an error or a guardrail block ends
        there ends as a plain one would."""
        if not isinstance(provider_stream, CustomStreamWrapper):
            return
        match request_data.get("litellm_logging_obj"):
            case Logging(_deferred_stream_complete_args=(BilledRoundsDispatch() as billed,)) as logging_obj:
                billed.dispatch.close()
                logging_obj._deferred_stream_complete_args = None  # pyright: ignore[reportAttributeAccessIssue]  # slot parked by the stream iterators
            case _:
                return

    @staticmethod
    def _discard_deferred_stream_logging_for_failure(request_data: Mapping[str, object], error: Exception) -> bool:
        """Drop the parked success dispatch for an assembled chat stream or a stream that billed several rounds when it
        ends in an error ``post_call_failure_hook`` logs as a failure, billing its usage on the failure row instead.
        Returns False when the parked dispatch should still be flushed by the caller."""
        logging_obj: Final = request_data.get("litellm_logging_obj")
        if not isinstance(logging_obj, Logging):
            return False
        _args: Final[tuple[object, ...] | None] = getattr(logging_obj, "_deferred_stream_complete_args", None)
        if not isinstance(error, _STREAM_REFUSAL_ERRORS):
            return False
        match _args:
            case (ModelResponse() as assembled, *_) if (held := held_round_spend(logging_obj)) is not None:
                logging_obj.record_billed_rounds_for_failure(held, served_service_tier(assembled, None))
            case (ModelResponse() as assembled, *_):
                logging_obj.record_assembled_response_for_failure(assembled)
            case (BilledRoundsDispatch() as billed,):
                billed.dispatch.close()
                logging_obj.record_billed_rounds_for_failure(billed.spend)
            case _:
                return False
        logging_obj.refuse_stream_success()
        logging_obj._on_deferred_stream_complete = None
        logging_obj._deferred_stream_complete_args = None
        return True

    @staticmethod
    def _refuse_unparked_stream(
        request_data: Mapping[str, object],
        error: Exception,
        read_tap: "_ReadBytesTap[object] | None",
        provider_stream: object,
    ) -> "Callable[[Logging], Awaitable[None]] | None":
        """Refuse a stream that error cut off before it parked its response, returning how to bill what the
        provider sent so far on the failure row, or None when the stream is not refused here."""
        if read_tap is not None:
            if not ProxyLogging._refuse_messages_stream(request_data, error):
                return None
            return partial(
                ProxyLogging._bill_read_messages_stream,
                request_data,
                read_tap=read_tap,
                provider_stream=provider_stream,
            )
        if not ProxyLogging._refuse_cut_off_stream(request_data, error, provider_stream):
            return None
        return partial(ProxyLogging._bill_cut_off_stream, provider_stream)

    @staticmethod
    def _refuse_cut_off_stream(request_data: Mapping[str, object], error: Exception, provider_stream: object) -> bool:
        logging_obj: Final = request_data.get("litellm_logging_obj")
        if not isinstance(logging_obj, Logging) or not isinstance(error, _STREAM_REFUSAL_ERRORS):
            return False
        if logging_obj.stream_success_claimed:
            return False
        if logging_obj.call_type not in _RESPONSES_CALL_TYPES and not isinstance(
            getattr(provider_stream, "chunks", None), list
        ):
            return False
        if getattr(logging_obj, "_deferred_stream_complete_args", None) is not None:
            return False
        logging_obj.refuse_stream_success()
        logging_obj._on_deferred_stream_complete = None  # pyright: ignore[reportAttributeAccessIssue]  # slot parked by the stream iterators
        return True

    @staticmethod
    def _refuse_messages_stream(request_data: Mapping[str, object], error: Exception) -> bool:
        """Drop the success log of a /v1/messages byte stream that ends in an error ``post_call_failure_hook`` logs
        as a failure, parked or still to come at teardown, so the failure row bills the bytes the hooks read instead.
        Returns False when the error is not one, when the stream's success log already ran, or when the stream parked
        an assembled chat response instead, so the caller handles it as a chat stream."""
        logging_obj: Final = request_data.get("litellm_logging_obj")
        if not isinstance(logging_obj, Logging) or not isinstance(error, _STREAM_REFUSAL_ERRORS):
            return False
        if logging_obj.stream_success_claimed:
            return False
        parked_args: Final[tuple[object, ...] | None] = getattr(logging_obj, "_deferred_stream_complete_args", None)
        match parked_args:
            case (parked,) if asyncio.iscoroutine(parked):
                parked.close()
            case None:
                pass
            case _:
                return False
        logging_obj.refuse_stream_success()
        logging_obj._on_deferred_stream_complete = None  # pyright: ignore[reportAttributeAccessIssue]  # slot parked by the stream iterators
        logging_obj._deferred_stream_complete_args = None  # pyright: ignore[reportAttributeAccessIssue]  # slot parked by the stream iterators
        return True

    @staticmethod
    async def _bill_refused_stream(
        request_data: Mapping[str, object],
        served_chunks: Sequence[object],
        unlogged_billing: "Callable[[Logging], Awaitable[None]] | None",
        fail_request: Callable[[], Awaitable[HTTPException | None]],
    ) -> None:
        """Record what a refused stream served and bill what the provider sent that no parked response accounts for.
        A client disconnect meanwhile leaves no caller to log the refusal, so its failure log runs detached once the
        billing ends. A billing failure is logged and never replaces the refusal."""
        billing: Final = asyncio.ensure_future(
            ProxyLogging._record_refused_stream(request_data, served_chunks, unlogged_billing)
        )
        try:
            await asyncio.wait((billing,))
        except asyncio.CancelledError:
            logging_obj: Final = request_data.get("litellm_logging_obj")
            if not isinstance(logging_obj, Logging) or not logging_obj.claim_stream_failure_report():
                raise
            ProxyLogging._detach_failure_report(
                asyncio.ensure_future(ProxyLogging._fail_refused_stream_after_disconnect(billing, fail_request))
            )
            raise
        ProxyLogging._warn_if_billing_failed(billing)

    @staticmethod
    async def _record_refused_stream(
        request_data: Mapping[str, object],
        served_chunks: Sequence[object],
        unlogged_billing: "Callable[[Logging], Awaitable[None]] | None",
    ) -> None:
        await ProxyLogging._record_served_stream_output(request_data, served_chunks)
        logging_obj: Final = request_data.get("litellm_logging_obj")
        if unlogged_billing is not None and isinstance(logging_obj, Logging):
            await unlogged_billing(logging_obj)

    @staticmethod
    async def _left_to_background_settlement(response: object, logging_obj: Logging) -> bool:
        """A background Responses job keeps running after its stream is refused. Once the job is tracked, the read
        of the finished response or the cost poll bills all of it, so its failure row bills nothing. A job nothing
        tracks keeps the partial bill."""
        settle: Final = logging_obj.settle_unfinished_background_response
        if settle is None or not is_background_response(response):
            return False
        try:
            return await settle(response)
        except Exception as e:  # noqa: BLE001  # an untracked job falls back to the partial bill
            verbose_proxy_logger.warning("Tracking a refused background response for billing failed: %s", e)
            return False

    @staticmethod
    async def _bill_cut_off_stream(provider_stream: object, logging_obj: Logging) -> None:
        cut_off_responses: Final = await offload_token_count(partial_responses_incomplete_event_on_disconnect)(
            provider_stream
        )
        if cut_off_responses is not None:
            if not await ProxyLogging._left_to_background_settlement(cut_off_responses.response, logging_obj):
                ProxyLogging._bill_cut_off_responses_stream(cut_off_responses, logging_obj)
            return
        await ProxyLogging._bill_cut_off_chat_stream(provider_stream, logging_obj)

    @staticmethod
    async def _bill_cut_off_chat_stream(provider_stream: object, logging_obj: Logging) -> None:
        partial_response: Final = await offload_token_count(ProxyLogging._assemble_cut_off_chat_stream)(
            provider_stream, logging_obj
        )
        if partial_response is not None:
            logging_obj.record_assembled_response_for_failure(partial_response)

    @staticmethod
    def _assemble_cut_off_chat_stream(provider_stream: object, logging_obj: Logging) -> ModelResponse | None:
        from litellm.litellm_core_utils.streaming_chunk_builder_utils import stream_chunk_builder

        chunks: Final = list(object_items(getattr(provider_stream, "chunks", None)))
        if not chunks:
            return None
        messages: Final = list(object_items(getattr(provider_stream, "messages", None)))
        assembled: Final = stream_chunk_builder(chunks=chunks, messages=messages or None, logging_obj=logging_obj)
        return assembled if isinstance(assembled, ModelResponse) else None

    @staticmethod
    def _bill_cut_off_responses_stream(cut_off: ResponseIncompleteEvent, logging_obj: Logging) -> None:
        usage: Final = cut_off.response.usage
        if usage is None:
            return
        served_tier: Final[object] = getattr(cut_off.response, "service_tier", None)
        logging_obj.record_assembled_response_for_failure(
            ModelResponse(
                model=cut_off.response.model,
                usage=ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(usage),
                service_tier=served_tier if isinstance(served_tier, str) else None,
            ),
            bill=usage.cost if UPSTREAM_USAGE_COST in cut_off.response.hidden_params else None,
        )

    @staticmethod
    async def _bill_read_messages_stream(
        request_data: Mapping[str, object],
        logging_obj: Logging,
        read_tap: "_ReadBytesTap[object]",
        provider_stream: object,
    ) -> None:
        """A /v1/messages stream bridged to another API bills what its inner stream counted, since the bridge's
        message_start reports no input tokens, and a native one bills the bytes the hooks read."""
        try:
            await read_tap.aclose()
        except Exception as exc:  # noqa: BLE001  # closing is best-effort, so the refusal still reaches the client
            verbose_proxy_logger.warning(
                "Closing a refused /v1/messages stream failed: %s(%s)", type(exc).__name__, exc
            )
        cut_off_responses: Final = await offload_token_count(partial_responses_incomplete_event_on_disconnect)(
            provider_stream
        )
        if cut_off_responses is not None:
            ProxyLogging._bill_cut_off_responses_stream(cut_off_responses, logging_obj)
            return
        if ProxyLogging._holds_chat_chunks(provider_stream):
            await ProxyLogging._bill_cut_off_chat_stream(provider_stream, logging_obj)
            return
        await ProxyLogging._bill_read_messages_bytes(request_data, logging_obj, read_tap)

    @staticmethod
    def _holds_chat_chunks(provider_stream: object) -> bool:
        chunks: Final = getattr(provider_stream, "chunks", None)
        return isinstance(chunks, list) and all(
            isinstance(chunk, ModelResponseStream) for chunk in object_items(chunks)
        )

    @staticmethod
    async def _bill_read_messages_bytes(
        request_data: Mapping[str, object], logging_obj: Logging, read_tap: "_ReadBytesTap[object]"
    ) -> None:
        from litellm.litellm_core_utils.asyncify import asyncify
        from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
            AnthropicPassthroughLoggingHandler,
        )

        pricing_request: Final[Mapping[str, object]] = (
            {"speed": request_data["speed"]} if "speed" in request_data else {}
        )
        read_text: Final = b"".join(read_tap.read).decode("utf-8", errors="replace")
        await asyncify(AnthropicPassthroughLoggingHandler.record_partial_usage_for_failure)(
            litellm_logging_obj=logging_obj, request_body=pricing_request, all_chunks=(read_text,) if read_text else ()
        )

    @staticmethod
    async def _fail_refused_stream_after_disconnect(
        billing: "asyncio.Future[None]", fail_request: Callable[[], Awaitable[HTTPException | None]]
    ) -> HTTPException | None:
        await asyncio.wait((billing,))
        ProxyLogging._warn_if_billing_failed(billing)
        return await fail_request()

    @staticmethod
    def _warn_if_billing_failed(billing: "asyncio.Future[None]") -> None:
        billing_error: Final = None if billing.cancelled() else billing.exception()
        if billing_error is not None:
            verbose_proxy_logger.warning(
                "Billing a refused stream failed: %s(%s)", type(billing_error).__name__, billing_error
            )

    @staticmethod
    async def shield_refused_stream_failure_report(
        reporting: Awaitable[HTTPException | None], logging_obj: object
    ) -> HTTPException | None:
        """Await the ``post_call_failure_hook`` of an error that ended a stream. A refused stream's failure log is its
        only spend row, so a client disconnect does not cancel it."""
        if not isinstance(logging_obj, Logging) or not logging_obj.stream_success_refused:
            return await reporting
        reported: Final = asyncio.ensure_future(reporting)
        try:
            return await asyncio.shield(reported)
        except asyncio.CancelledError:
            ProxyLogging._detach_failure_report(reported)
            raise

    @staticmethod
    def _detach_failure_report(reported: "asyncio.Future[HTTPException | None]") -> None:
        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        _DETACHED_FAILURE_REPORTS.add(reported)
        reported.add_done_callback(_DETACHED_FAILURE_REPORTS.discard)
        GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
            async_coroutine=ProxyLogging._finish_detached_failure_report(reported)
        )

    @staticmethod
    async def _finish_detached_failure_report(reported: "asyncio.Future[HTTPException | None]") -> None:
        await asyncio.wait((reported,))
        reported.result()

    @staticmethod
    def _failure_request(
        request_data: dict[str, object],  # mutable-ok: returned as is when no success log is in flight
        in_flight_logging_obj: Logging | None,
    ) -> dict[str, object]:  # mutable-ok: the failure hooks edit their request in place
        if in_flight_logging_obj is None:
            return request_data
        return {
            **with_own_nested_containers(
                {key: value for key, value in request_data.items() if key != "litellm_logging_obj"},
                shared=in_flight_logging_obj.span_dedupe_state(),
            ),
            "litellm_logging_obj": in_flight_logging_obj.isolated_copy(),
            FAILURE_ROW_END_TIME_KEY: datetime.now(timezone.utc),
        }

    @staticmethod
    def _defer_until_stream_success_logged(logging_obj: Logging, deferred: Callable[[], Awaitable[object]]) -> None:
        _ = spawn_logging_task(
            asyncio.get_running_loop(),
            ProxyLogging._run_once_stream_success_logged(logging_obj, deferred),
            task_name="Failure log waiting for a stream success log",
        )

    @staticmethod
    async def _run_once_stream_success_logged(logging_obj: Logging, deferred: Callable[[], Awaitable[object]]) -> None:
        await logging_obj.stream_success_logged()
        _ = await deferred()

    @staticmethod
    async def _settle_failed_stream(logging_obj: Logging, delivery: Callable[[], Awaitable[None]] | None) -> None:
        if logging_obj.baseline_cache_context is not None:
            await logging_obj.invalidate_baseline_cache_estimate("failed_request", completed=True)
        if delivery is not None:
            await delivery()

    async def arelease_max_parallel_requests(
        self,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> None:
        """
        Release an ended request's v3 concurrency acquisition independently of logging.
        The request stash serializes release with callbacks and clears the acquisition,
        so repeated cleanup cannot release another request's slot.
        """
        await self.arelease_request_parallel_slot()

    async def arelease_request_parallel_slot(self) -> None:
        limiter: Final = self.get_proxy_hook("parallel_request_limiter")
        if not isinstance(limiter, ParallelRequestLimiterHook):
            return
        await limiter.async_release_request_parallel_slot()

    async def arelease_slot_before_logging(self, logging_obj: "LiteLLMLoggingObj") -> None:
        limiter: Final = self.get_proxy_hook("parallel_request_limiter")
        match limiter:
            case ParallelRequestLimiterHook():
                await limiter.async_release_request_parallel_slot()
            case _PROXY_MaxParallelRequestsHandler():
                await limiter.async_release_slot_before_logging(logging_obj)
            case _:
                return

    arelease_max_parallel_requests_on_disconnect = arelease_max_parallel_requests
    _arelease_max_parallel_requests_on_disconnect = arelease_max_parallel_requests

    async def arelease_responses_websocket_slot(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        close: ResponsesWebSocketClose = "settled_by_its_log",
        turns_logged: Callable[[], Awaitable[bool]] | None = None,
    ) -> None:
        """Release what a Responses WebSocket took at admission. Only call this once that admission succeeded:
        the legacy limiter keeps no record of its acquisitions and decrements unconditionally."""
        limiter: Final = self.get_proxy_hook("parallel_request_limiter")
        if isinstance(limiter, ParallelRequestLimiterHook):
            await limiter.async_release_responses_websocket_admission(user_api_key_dict, close, turns_logged)
        elif isinstance(limiter, _PROXY_MaxParallelRequestsHandler):
            await limiter.async_release_max_parallel_requests_on_disconnect(user_api_key_dict)

    def leave_responses_websocket_reservation_to_close(self) -> None:
        """Leave an admitted WebSocket's token reservation to ``arelease_responses_websocket_slot`` at its close."""
        limiter: Final = self.get_proxy_hook("parallel_request_limiter")
        if isinstance(limiter, ParallelRequestLimiterHook):
            limiter.leave_reservation_to_socket_close()

    async def arelease_refused_responses_websocket_slot(self, user_api_key_dict: UserAPIKeyAuth) -> None:
        """Release the slot of a Responses WebSocket refused while opening, only when its admission got that far."""
        limiter: Final = self.get_proxy_hook("parallel_request_limiter")
        if isinstance(limiter, _PROXY_MaxParallelRequestsHandler):
            await limiter.async_release_admitted_max_parallel_requests(user_api_key_dict)
        elif isinstance(limiter, ParallelRequestLimiterHook):
            await limiter.async_release_responses_websocket_admission(user_api_key_dict, "refused_at_open")

    async def enforce_mcp_server_rate_limits(
        self,
        user_api_key_dict: UserAPIKeyAuth | None,
        server: "MCPServer",
    ) -> None:
        limiter: Final = self.get_proxy_hook("parallel_request_limiter")
        if not isinstance(limiter, ParallelRequestLimiterHook):
            return
        await _enforce_mcp_server_rate_limits(limiter, user_api_key_dict, server)

    def _init_response_taking_too_long_task(
        self,
        data: dict[str, object] | None = None,
        user_api_key_dict: UserAPIKeyAuth | None = None,
        call_type: str | None = None,
    ):
        """
        Initialize the response taking too long task if user is using slack alerting

        Only run task if user is using slack alerting

        This handles checking for if a request is hanging for too long
        """
        ## ALERTING ###
        if call_type == CallTypes.call_mcp_tool.value:
            return
        if self.slack_alerting_instance and self.slack_alerting_instance.alerting is not None:
            asyncio.create_task(
                self.slack_alerting_instance.response_taking_too_long(
                    request_data=data, user_api_key_dict=user_api_key_dict
                )
            )


### DB CONNECTOR ###
# Define the retry decorator with backoff strategy
# Function to be called whenever a retry is about to happen
def on_backoff(details: Mapping[str, object]):
    # The 'tries' key in the details dictionary contains the number of completed tries
    print_verbose(f"Backing off... this was attempt #{details['tries']}")


def jsonify_object(data: dict) -> dict:
    db_data: Final = copy.deepcopy(data)

    for k, v in db_data.items():
        if isinstance(v, dict):
            try:
                db_data[k] = json.dumps(v)
            except Exception:
                # This avoids Prisma retrying this 5 times, and making 5 clients
                db_data[k] = "failed-to-serialize-json"
    return db_data


_PRISMA_DEFAULT_TX_TIMEOUT: Final = timedelta(seconds=5)
_PRISMA_DEFAULT_TX_MAX_WAIT: Final = timedelta(seconds=2)
_TEAM_DELETE_TX_BUDGET: Final = timedelta(seconds=TEAM_DELETE_TRANSACTION_TIMEOUT_SECONDS)
_SPEND_LOG_READ_STATEMENT_TIMEOUT: Final = timedelta(seconds=SPEND_LOG_READ_STATEMENT_TIMEOUT_SECONDS)
_STATEMENT_TIMEOUT_TRANSACTION_GRACE: Final = timedelta(seconds=5)


class _ReadTransactionClient(Protocol):
    @property
    def read_db(self) -> PrismaWrapper: ...


async def query_raw_within_statement_timeout(
    prisma_client: _ReadTransactionClient,
    sql: str,
    *params: object,
    what: str = "Spend logs",
    hint: str = "Pick a shorter date range",
    timeout: timedelta = _SPEND_LOG_READ_STATEMENT_TIMEOUT,
) -> Sequence[Mapping[str, object]]:
    """One raw read on the read target that Postgres cancels at ``timeout``.

    Prisma's HTTP client gives up on a statement after 30s anyway, so without
    this the Admin UI's error is the same but Postgres keeps running the scan.
    Whichever of the two limits fires first, the read surfaces as a 503 carrying ``hint``.
    """
    try:
        async with prisma_client.read_db.tx(
            max_wait=timeout, timeout=timeout + _STATEMENT_TIMEOUT_TRANSACTION_GRACE
        ) as transaction:
            await transaction.execute_raw(f"SET LOCAL statement_timeout = {int(timeout / timedelta(milliseconds=1))}")
            return await transaction.query_raw(sql, *params)
    except Exception as e:
        if not (PrismaDBExceptionHandler.is_statement_timeout_error(e) or isinstance(e, httpx.ReadTimeout)):
            raise
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": f"{what} took longer than {int(timeout.total_seconds())}s. {hint}"},
        ) from e


# DualCache for LiteLLM_Config param_name reads.
# Redis layer is attached in proxy_server._init_cache.
_CONFIG_CACHE_MISS: Final[str] = "__litellm_config_param_miss__"

litellm_config_cache: Final[DualCache] = DualCache(
    default_in_memory_ttl=LITELLM_CONFIG_CACHE_TTL_SECONDS,
    default_redis_ttl=LITELLM_CONFIG_CACHE_TTL_SECONDS,
)


class _ConfigRow:
    """Mimics the Prisma litellm_config row shape for cached entries."""

    __slots__ = ("param_name", "param_value", "reload_revision")

    def __init__(self, param_name: str, param_value: object, reload_revision: int | None = None) -> None:
        self.param_name = param_name
        self.param_value = param_value
        self.reload_revision = reload_revision


CONFIG_PARAMS_TARGET: Final = "config_params"


def _config_cache_key(param_name: str) -> str:
    return f"litellm_config:param:{param_name}"


class _PackableConfigRow(Protocol):
    @property
    def param_name(self) -> object: ...

    @property
    def param_value(self) -> object: ...


def _pack_config_row(row: object) -> dict[str, object]:
    config_row: Final = require_attributes(row, _PackableConfigRow, "param_name", "param_value")
    return {
        "param_name": config_row.param_name,
        "param_value": config_row.param_value,
        "reload_revision": attribute_or_none(row, "reload_revision"),
    }


def _unpack_config_row(cached: object) -> _ConfigRow | None:
    if cached is None or cached == _CONFIG_CACHE_MISS:
        return None
    if isinstance(cached, dict):
        revision: Final = cached.get("reload_revision")
        return _ConfigRow(
            cached["param_name"],
            cached["param_value"],
            revision if isinstance(revision, int) and not isinstance(revision, bool) else None,
        )
    return None


async def get_config_param(prisma_client: "PrismaClient", param_name: str) -> Any | None:
    """Cached read of a LiteLLM_Config row; returns row, _ConfigRow shim, or None."""
    cache_key: Final = _config_cache_key(param_name)
    with service_target(CONFIG_PARAMS_TARGET):
        cached: Final = await litellm_config_cache.async_get_cache(cache_key)
    if cached is not None:
        return _unpack_config_row(cached)

    row: Final = await prisma_client.get_generic_data(key="param_name", value=param_name, table_name="config")
    cache_value: Final[Mapping[str, object] | str] = _pack_config_row(row) if row is not None else _CONFIG_CACHE_MISS
    with service_target(CONFIG_PARAMS_TARGET):
        await litellm_config_cache.async_set_cache(cache_key, cache_value, ttl=LITELLM_CONFIG_CACHE_TTL_SECONDS)
    return row


async def evict_config_param(param_name: str, cache: DualCache | None = None) -> None:
    target: Final = cache if cache is not None else litellm_config_cache
    try:
        with service_target(CONFIG_PARAMS_TARGET):
            await target.async_delete_cache(_config_cache_key(param_name))
    except Exception as e:  # noqa: BLE001  # best-effort eviction; config writes must never fail on redis errors
        verbose_proxy_logger.warning("config cache eviction of %s failed: %s", param_name, e)


async def invalidate_config_param(param_name: str) -> None:
    """Evict from both cache layers; call after every LiteLLM_Config write."""
    await evict_config_param(param_name)
    await publish_config_param_change(param_name)


async def prefetch_config_params(prisma_client: "PrismaClient | None", param_names: list[str]) -> None:
    """Batch-load LiteLLM_Config rows into the cache with one find_many."""
    if not param_names:
        return
    try:
        config_table: Final = cast(  # cast-ok: ConfigRepository.table is prisma's litellm_config actions object
            "TableActions[prisma_models.LiteLLM_Config]", ConfigRepository(prisma_client).table
        )
        rows: Final = await config_table.find_many(where={"param_name": {"in": param_names}})
    except Exception as e:
        verbose_proxy_logger.debug(
            "prefetch_config_params failed, falling through to per-param queries: %s",
            e,
        )
        return
    by_name: Final = {row.param_name: row for row in rows}
    with service_target(CONFIG_PARAMS_TARGET):
        for name in param_names:
            row = by_name.get(name)
            cache_value: Mapping[str, object] | str = _pack_config_row(row) if row is not None else _CONFIG_CACHE_MISS
            await litellm_config_cache.async_set_cache(
                _config_cache_key(name), cache_value, ttl=LITELLM_CONFIG_CACHE_TTL_SECONDS
            )


_WRITER_WRITABILITY_PROBE_SQL: Final = "SELECT current_setting('transaction_read_only') AS transaction_read_only"
_WRITER_WRITABILITY_PROBE_ROWS: Final = TypeAdapter(list[dict[str, object]])
_READ_ONLY_RECREATE_BACKOFF_CAP_SECONDS: Final = 600
_SHUTDOWN_RECONNECT_WAIT_SECONDS: Final = 5.0
_SHUTDOWN_ENGINE_EXIT_WAIT_SECONDS: Final = 5.0


class _ForcedRecreateDeclined(Exception):
    """A forced recreate was declined by the engine-generation guard.

    Distinct from a reconnect *failure*: the machinery worked, it just found
    that another path had already replaced the writer, so it left the engines
    alone. The caller's engine may still be poisoned, so the cycle must not
    report success, but it must not count as a failure either, or the record
    of what could not be repaired would gate the retry that recovers.
    """


@dataclass(frozen=True, slots=True)
class _StaleReadEngine:
    """The read engine a query observed, identified rather than only counted.

    `PrismaClient.read_db` resolves to the reader while it is available and to
    the writer once it is not, and the two carry independent generation
    counters that both start at zero and advance on the same reconnect
    cadence. A bare generation compared across that switch would silently pit
    one engine's counter against another's, so the wrapper is carried with the
    number and a switch counts as the engine having moved.

    Holding the wrapper itself rather than its `id()` is load-bearing, not
    incidental: the strong reference keeps the wrapper alive, so its address
    cannot be recycled under a stored observation and match an unrelated
    engine later. It is only free because writer and reader both live as long
    as the client does; a replaceable reader would make this a retention leak.
    """

    wrapper: PrismaWrapper
    generation: int

    @classmethod
    def observe(cls, wrapper: PrismaWrapper) -> "_StaleReadEngine":
        return cls(wrapper=wrapper, generation=wrapper.engine_generation)

    def is_still_live(self, current: PrismaWrapper) -> bool:
        """Whether this exact engine is still serving reads, unreplaced.

        A True answer must never be the only thing standing between a poisoned
        engine and its repair. The generation moves only after a replacement
        connects, and a recreate whose connect raises leaves it unmoved until
        some later recreate succeeds, so this can report an engine as live
        after it has stopped working. What bounds that is the failed-repair
        record in `_cooldown_applies`, written by a repair attempt that fails
        rather than by whatever broke the engine: the two need not be the same
        recreate, since the synchronous token-refresh fallback in
        `PrismaWrapper.__getattr__` recreates outside the reconnect machinery
        and records nothing. The record is written only for callers that named
        an engine, and it collapses the rest of the burst for up to one
        cooldown window rather than guaranteeing a repair, since the cooldown
        conjunct underneath it still expires and lets a later caller retry.
        """
        return self.wrapper is current and self.generation == current.engine_generation


_LOCK_KEYS_BY_TOKEN_SQL: Final = (
    'SELECT 1 AS locked FROM "LiteLLM_VerificationToken" WHERE token = ANY($1::text[]) '
    'ORDER BY token COLLATE "C" FOR UPDATE'
)
_LOCK_KEYS_BY_TEAM_SQL: Final = (
    'SELECT 1 AS locked FROM "LiteLLM_VerificationToken" WHERE team_id = ANY($1::text[]) '
    'ORDER BY token COLLATE "C" FOR UPDATE'
)
_LOCK_TEAMS_BY_ID_SQL: Final = (
    'SELECT 1 AS locked FROM "LiteLLM_TeamTable" WHERE team_id = ANY($1::text[]) '
    'ORDER BY team_id COLLATE "C" FOR UPDATE'
)


class _UniqueConflictMetadata(Protocol):
    @property
    def meta(self) -> object: ...


def _user_unique_conflict_message(error: _UniqueConflictMetadata, user_id: object) -> str:
    match error.meta:
        case {"target": ["user_id"]}:
            return f"User with id {user_id} already exists"
        case {"target": ["sso_user_id"]}:
            return "User with this sso_user_id already exists"
        case _:
            return "User conflicts with an existing unique value"


def _raise_user_unique_conflict(error: "UniqueViolationError", user_id: object, *, allow_existing: bool) -> NoReturn:
    if allow_existing:
        raise error
    raise HTTPException(
        status_code=409,
        detail={"error": _user_unique_conflict_message(error, user_id)},
    ) from error


class KeyWriter(Protocol):
    async def __call__(self, data: Mapping[str, object]) -> "prisma_models.LiteLLM_VerificationToken": ...


class PrismaClient:
    spend_log_transactions: list = []
    _spend_log_transactions_lock = asyncio.Lock()
    spend_log_flush_requested: "asyncio.Event | None" = None
    spend_log_queue_bytes: ClassVar[int] = 0
    spend_logs_queue_monitor_task: "asyncio.Task[None] | None" = None
    spend_log_write_lock = asyncio.Lock()
    tool_usage_transactions: list["ToolUsageTransaction"] = []
    _tool_usage_transactions_lock = asyncio.Lock()
    model_usage_transactions: ClassVar[list["ModelUsageTransaction"]] = []
    _model_usage_transactions_lock = asyncio.Lock()
    _autorouter_turn_transactions_lock = asyncio.Lock()

    # How long a health probe failure waits for an in-flight planned engine
    # replacement to settle before deciding whether to report itself. Generous
    # against a replacement that takes well under a second, and far short of the
    # reconnect budget an outage-hung `connect()` runs under, so a real outage
    # is never waited out.
    PLANNED_ENGINE_REPLACEMENT_SETTLE_SECONDS: ClassVar[float] = 5.0

    def __init__(
        self,
        database_url: str,
        proxy_logging_obj: ProxyLogging,
        http_client: "HttpConfig | None" = None,
        engine_exit_wait_seconds: float = _SHUTDOWN_ENGINE_EXIT_WAIT_SECONDS,
    ):
        ## init logging object
        self.baseline_accounting_transactions: list[BaselineAccountingRecord] = []
        self.autorouter_turn_transactions: list[AutoRouterTurnTransaction] = []
        self.baseline_accounting_lock: Final = asyncio.Lock()
        self.baseline_accounting_recovery_due_at = 0.0
        self.proxy_logging_obj = proxy_logging_obj
        self.token_auth: DatabaseTokenAuth | None = resolve_database_token_auth()
        verbose_db_logger.debug("Creating Prisma Client..")
        try:
            from prisma import Prisma
            from prisma.types import DatasourceOverride
        except Exception as e:
            verbose_db_logger.error("Failed to import Prisma client: %s", e)
            verbose_db_logger.error("This usually means 'prisma generate' hasn't been run yet.")
            verbose_db_logger.error("Please run 'prisma generate' to generate the Prisma client.")
            raise Exception("Unable to find Prisma binaries. Please run 'prisma generate' first.")
        token_auth: Final = self.token_auth
        writer_token_auth: Final = None if database_url_is_pooled() else token_auth
        # When read-replica routing is on, tag log lines with [writer]/[reader]
        # so the two wrappers' interleaved token refresh logs can be told apart.
        # Single-DB deployments get an empty prefix (logs unchanged).
        read_replica_url = os.getenv("DATABASE_URL_READ_REPLICA")
        writer_log_prefix: Final = "[writer]" if read_replica_url else ""
        if http_client is not None:
            writer_wrapper = PrismaWrapper(
                original_prisma=Prisma(http=http_client),
                token_auth=writer_token_auth,
                log_prefix=writer_log_prefix,
            )
        else:
            writer_wrapper = PrismaWrapper(
                original_prisma=Prisma(),
                token_auth=writer_token_auth,
                log_prefix=writer_log_prefix,
            )

        # Optional read-replica routing. When DATABASE_URL_READ_REPLICA is set,
        # reads (find_*, count, group_by, query_raw/_first) are routed to the
        # reader endpoint and writes stay on the writer. Falls back to the
        # writer-only wrapper when the env var is unset, preserving existing
        # single-DB deployments.
        self.db: PrismaWrapper | RoutingPrismaWrapper
        if read_replica_url:
            try:
                reader_token_auth: Final = resolve_database_token_auth(read_replica=True)
                # If token auth is enabled, the reader refreshes its own token on
                # the same cadence as the writer. We parse the static endpoint
                # pieces (host/port/user/db) once from the reader URL — only
                # the token rotates after that.
                reader_iam_endpoint: Final = (
                    parse_iam_endpoint_from_url(read_replica_url) if token_auth is not None else None
                )
                # Mint a fresh token for the reader BEFORE constructing the
                # Prisma client. Mirrors what `proxy_cli.py` already does for
                # the writer — without this, the reader Prisma is built with
                # whatever placeholder URL the user supplied (no real token),
                # and the first query falls through to the synchronous fallback
                # path in `PrismaWrapper.__getattr__`, which deadlocks the event
                # loop and times out after 30s.
                if reader_token_auth is not None and reader_iam_endpoint is not None:
                    reader_token: Final = mint_database_token(reader_token_auth, reader_iam_endpoint)
                    read_replica_url = add_missing_query_params(
                        reader_iam_endpoint.build_url(reader_token),
                        token_refresh_params_from_url(read_replica_url),
                    )
                    os.environ["DATABASE_URL_READ_REPLICA"] = read_replica_url
                reader_datasource: Final = DatasourceOverride(url=read_replica_url)
                if http_client is not None:
                    reader_prisma = Prisma(http=http_client, datasource=reader_datasource)
                else:
                    reader_prisma = Prisma(datasource=reader_datasource)
                reader_wrapper: Final = PrismaWrapper(
                    original_prisma=reader_prisma,
                    token_auth=reader_token_auth,
                    db_url_env_var="DATABASE_URL_READ_REPLICA",
                    iam_endpoint=reader_iam_endpoint,
                    recreate_uses_datasource=True,
                    log_prefix="[reader]",
                )
                self.db = RoutingPrismaWrapper(writer=writer_wrapper, reader=reader_wrapper)
                verbose_db_logger.info(
                    "PrismaClient: read-replica routing enabled via DATABASE_URL_READ_REPLICA"
                    + (f" (with {token_auth.label} auto-refresh)" if token_auth is not None else "")
                )
            except Exception as e:
                # Reader is opt-in; never let its construction fail proxy
                # startup. Mirrors the runtime contract from
                # `RoutingPrismaWrapper.connect`: reader-side failures are
                # logged and we keep serving traffic via the writer alone.
                # This recovers from transient credential-provider hiccups
                # during the reader token mint, malformed DATABASE_URL_READ_REPLICA,
                # and Prisma construction errors. Operator restart is required
                # to retry read-routing once the underlying issue is resolved.
                verbose_db_logger.warning(
                    "Failed to initialize read replica Prisma client: %s. "
                    "Falling back to writer-only mode (no read routing) until proxy restart.",
                    e,
                )
                self.db = writer_wrapper
        else:
            self.db = writer_wrapper  # Client to connect to Prisma db
        self._db_reconnect_lock = asyncio.Lock()
        self._closing: bool = False
        self._engine_exit_wait_seconds: Final = engine_exit_wait_seconds
        self._engine_tasks: frozenset[asyncio.Task[object]] = frozenset()
        self._db_health_watchdog_task: asyncio.Task[None] | None = None
        self._view_setup_task: asyncio.Task[_ViewSetupOutcome] | None = None
        self._db_last_reconnect_attempt_ts: float = 0.0
        self._db_reconnect_cooldown_seconds: int = max(1, get_env_int("PRISMA_RECONNECT_COOLDOWN_SECONDS", 15))
        self._db_read_only_recreate_ts: float = 0.0
        self._db_read_only_recreate_streak: int = 0
        self._db_health_watchdog_interval_seconds: int = max(
            5, get_env_int("PRISMA_HEALTH_WATCHDOG_INTERVAL_SECONDS", 30)
        )
        self._db_health_watchdog_enabled: bool = (
            str_to_bool(os.getenv("PRISMA_HEALTH_WATCHDOG_ENABLED", "true")) is True
        )
        self._db_health_watchdog_probe_timeout_seconds: float = max(
            0.5,
            get_env_float("PRISMA_HEALTH_WATCHDOG_PROBE_TIMEOUT_SECONDS", 5.0),
        )
        self._db_watchdog_reconnect_timeout_seconds: float = max(
            1.0, get_env_float("PRISMA_WATCHDOG_RECONNECT_TIMEOUT_SECONDS", 30.0)
        )
        self._db_auth_reconnect_timeout_seconds: float = max(
            0.5, get_env_float("PRISMA_AUTH_RECONNECT_TIMEOUT_SECONDS", 2.0)
        )
        self._db_auth_reconnect_lock_timeout_seconds: float = max(
            0.0,
            get_env_float("PRISMA_AUTH_RECONNECT_LOCK_TIMEOUT_SECONDS", 0.1),
        )
        self._consecutive_reconnect_failures: int = 0
        # Last generation of each read engine whose repair was attempted and
        # failed. Scoped to the engine rather than counted globally so an
        # unrelated reconnect failure cannot suppress a stale reader's
        # recovery, and keyed per wrapper rather than held in one slot so a
        # writer failure cannot evict the reader's record and hand the waiver
        # back to a caller whose engine is still unrepaired. Bounded at two
        # entries: a client has one writer and at most one reader.
        self._failed_recreate_generations: Mapping[PrismaWrapper, int] = MappingProxyType({})
        self._reconnect_escalation_threshold: int = max(1, get_env_int("PRISMA_RECONNECT_ESCALATION_THRESHOLD", 3))
        self._engine_pidfd: int = -1
        self._engine_pid: int = 0
        self._watching_engine: bool = False
        self._engine_confirmed_dead: bool = False
        self._engine_wait_thread: threading.Thread | None = None
        self._engine_wait_threads: tuple[threading.Thread, ...] = ()
        verbose_db_logger.debug("Success - Created Prisma Client")

    @property
    def writer_db(self) -> PrismaWrapper:
        """Underlying writer Prisma wrapper, regardless of read-replica routing."""
        if isinstance(self.db, RoutingPrismaWrapper):
            return self.db.writer
        return self.db

    @property
    def read_db(self) -> PrismaWrapper:
        """Underlying wrapper that top-level reads are dispatched to.

        Identical to `writer_db` without a read replica. With one configured
        it is the reader, which is the engine `query_first` actually runs on,
        so anything reasoning about the state of the connection that served a
        read has to consult this rather than the writer.
        """
        if isinstance(self.db, RoutingPrismaWrapper):
            return self.db.read_target
        return self.db

    def tx(
        self, *, timeout: timedelta = _PRISMA_DEFAULT_TX_TIMEOUT, max_wait: timedelta = _PRISMA_DEFAULT_TX_MAX_WAIT
    ) -> "TransactionManager":
        """Open an interactive transaction on the writer.

        Callers go through this instead of reaching into ``self.db`` so writer
        selection and read-replica routing stay encapsulated in the wrapper.
        """
        return cast(  # cast-ok: untyped __getattr__ delegate
            "TransactionManager", self.db.tx(max_wait=max_wait, timeout=timeout)
        )

    def get_request_status(self, payload: dict | SpendLogsPayload) -> Literal["success", "failure"]:
        """
        Determine if a request was successful or failed based on payload metadata.

        Args:
            payload (Union[dict, SpendLogsPayload]): Request payload containing metadata

        Returns:
            Literal["success", "failure"]: Request status
        """
        try:
            # Get metadata and convert to dict if it's a JSON string
            payload_metadata: Final[dict | SpendLogsMetadata | str] = payload.get("metadata", {})
            if isinstance(payload_metadata, str):
                payload_metadata_json: dict | SpendLogsMetadata = cast(dict, json.loads(payload_metadata))
            else:
                payload_metadata_json = payload_metadata

            # Check status in metadata dict
            return "failure" if payload_metadata_json.get("status") == "failure" else "success"

        except (json.JSONDecodeError, AttributeError):
            # Default to success if metadata parsing fails
            return "success"

    def hash_token(self, token: str):
        # Hash the string using SHA-256
        hashed_token: Final = hashlib.sha256(token.encode()).hexdigest()

        return hashed_token

    def jsonify_object(self, data: Mapping[str, object]) -> dict[str, object]:
        db_data: Final[dict[str, object]] = copy.deepcopy(dict(data))

        for k, v in db_data.items():
            if isinstance(v, dict):
                try:
                    db_data[k] = json.dumps(v)
                except Exception:
                    # This avoids Prisma retrying this 5 times, and making 5 clients
                    db_data[k] = "failed-to-serialize-json"
        return db_data

    @backoff.on_exception(
        backoff.expo,
        Exception,  # base exception to catch for the backoff
        max_tries=3,  # maximum number of retries
        max_time=10,  # maximum total time to retry for
        on_backoff=on_backoff,  # specifying the function to call on backoff
    )
    async def check_view_exists(self):
        """
        Checks if the LiteLLM_VerificationTokenView and MonthlyGlobalSpend exists in the user's db.

        LiteLLM_VerificationTokenView: This view is used for getting the token + team data in user_api_key_auth

        MonthlyGlobalSpend: This view is used for the admin view to see global spend for this month

        If the view doesn't exist, one will be created.
        """

        # Check to see if all of the necessary views exist and if they do, simply return
        # This is more efficient because it lets us check for all views in one
        # query instead of multiple queries.
        try:
            expected_views: Final = [
                "LiteLLM_VerificationTokenView",
                "MonthlyGlobalSpend",
                "Last30dKeysBySpend",
                "Last30dModelsBySpend",
                "MonthlyGlobalSpendPerKey",
                "MonthlyGlobalSpendPerUserPerKey",
                "Last30dTopEndUsersSpend",
                "DailyTagSpend",
            ]
            required_view: Final = "LiteLLM_VerificationTokenView"
            expected_views_str: Final = ", ".join(f"'{view}'" for view in expected_views)
            ret: Final = await query_raw_rows(
                self.db,
                f"""
                WITH existing_views AS (
                    SELECT DISTINCT viewname
                    FROM pg_views
                    WHERE schemaname = ANY(current_schemas(false)) AND viewname IN (
                        {expected_views_str}
                    )
                )
                SELECT
                    (SELECT COUNT(*) FROM existing_views) AS view_count,
                    ARRAY_AGG(viewname) AS view_names
                FROM existing_views
                """,
            )
            expected_total_views: Final = len(expected_views)
            if ret[0]["view_count"] == expected_total_views:
                verbose_db_logger.info("All necessary views exist!")
                return
            else:
                ## check if required view exists ##
                if ret[0]["view_names"] and not json_contains(ret[0]["view_names"], required_view):
                    await self.health_check()  # make sure we can connect to db
                    await create_view_tolerating_race(
                        self.db,
                        "LiteLLM_VerificationTokenView",
                        """
                            CREATE VIEW "LiteLLM_VerificationTokenView" AS
                            SELECT
                            v.*,
                            t.spend AS team_spend,
                            t.max_budget AS team_max_budget,
                            t.model_max_budget AS team_model_max_budget,
                            t.tpm_limit AS team_tpm_limit,
                            t.rpm_limit AS team_rpm_limit,
                            t.tpd_limit AS team_tpd_limit
                            FROM "LiteLLM_VerificationToken" v
                            LEFT JOIN "LiteLLM_TeamTable" t ON v.team_id = t.team_id;
                        """,
                    )
                else:
                    should_create_views: Final = await should_create_missing_views(db=self.db)
                    if should_create_views:
                        await create_missing_views(db=self.db)
                    else:
                        # don't block execution if these views are missing
                        # Convert lists to sets for efficient difference calculation
                        ret_view_names_set: Final[AbstractSet[object]] = (
                            set(iter_items(ret[0]["view_names"])) if ret[0]["view_names"] else set()
                        )
                        expected_views_set: Final = set(expected_views)
                        # Find missing views
                        missing_views: Final = expected_views_set.difference(ret_view_names_set)

                        verbose_db_logger.warning(
                            "\n\n\x1b[93mNot all views exist in db, needed for UI 'Usage' tab. Missing=%s.\nRun 'create_views.py' from https://github.com/BerriAI/litellm/tree/main/scripts/db to create missing views.\x1b[0m\n",
                            missing_views,
                        )

        except Exception:
            raise
        return

    @log_db_metrics
    @backoff.on_exception(
        backoff.expo,
        Exception,  # base exception to catch for the backoff
        max_tries=1,  # maximum number of retries
        max_time=2,  # maximum total time to retry for
        on_backoff=on_backoff,  # specifying the function to call on backoff
    )
    async def get_generic_data(
        self,
        key: str,
        value: object,
        table_name: Literal["users", "keys", "config"],
    ):
        """
        Generic implementation of get data.

        Self-heals across a single transient transport blip via
        `call_with_db_reconnect_retry`: on `httpx.ReadError` /
        `ClientNotConnectedError` / similar, attempt one DB reconnect and
        retry once before surfacing the failure. Restores the 1.82.6 behavior
        that was lost in 1.83.x — see issue #25143.
        """
        start_time: Final = time.time()

        async def _do_query():
            if table_name == "users":
                return await UserRepository(self).table.find_first(where={key: value})
            elif table_name == "keys":
                return await VerificationTokenRepository(self).table.find_first(where={key: value})
            elif table_name == "config":
                config_table: Final = cast(  # cast-ok: ConfigRepository.table is prisma's litellm_config actions object
                    "TableActions[prisma_models.LiteLLM_Config]", ConfigRepository(self).table
                )
                return await config_table.find_first(where={key: value})
            return None

        try:
            return await call_with_db_reconnect_retry(
                self,
                _do_query,
                reason=f"prisma_get_generic_data_{table_name}_lookup_failure",
            )
        except Exception as e:
            error_msg = f"LiteLLM Prisma Client Exception get_generic_data: {e}"
            verbose_db_logger.error(error_msg)
            error_msg = error_msg + f"\nException Type: {type(e)}"
            error_traceback: Final = error_msg + "\n" + traceback.format_exc()
            end_time: Final = time.time()
            _duration: Final = end_time - start_time
            asyncio.create_task(
                self.proxy_logging_obj.failure_handler(
                    original_exception=e,
                    duration=_duration,
                    traceback_str=error_traceback,
                    call_type="get_generic_data",
                )
            )

            raise e

    @overload
    async def get_data(
        self,
        *,
        user_id: str | None,
        table_name: Literal["user"] | None = None,
        query_type: Literal["find_unique"] = "find_unique",
    ) -> "prisma_models.LiteLLM_UserTable | None": ...

    @overload
    async def get_data(
        self,
        *,
        token: str,
        table_name: Literal["key"],
        query_type: Literal["find_unique"] = "find_unique",
    ) -> _KeyRow: ...

    @overload
    async def get_data(
        self,
        *,
        table_name: Literal["key"],
        query_type: Literal["find_all"],
        token: str | list[str] | None = None,
        user_id: str | None = None,
        team_id: str | None = None,
        expires: datetime | None = None,
        reset_at: datetime | None = None,
        limit: int | None = None,
    ) -> "Sequence[_KeyRow] | None": ...

    @overload
    async def get_data(
        self,
        *,
        key_val: Mapping[str, object],
        table_name: Literal["user"],
        query_type: Literal["find_all"],
    ) -> "Sequence[prisma_models.LiteLLM_UserTable] | None": ...

    @overload
    async def get_data(
        self,
        *,
        table_name: Literal["user"],
        query_type: Literal["find_all"],
        reset_at: datetime,
        limit: int | None = None,
    ) -> "Sequence[prisma_models.LiteLLM_UserTable] | None": ...

    @overload
    async def get_data(
        self,
        *,
        table_name: Literal["user"],
        query_type: Literal["find_all"],
        limit: int | None = None,
        offset: int | None = None,
    ) -> Sequence[Mapping[str, object]] | None: ...

    @overload
    async def get_data(
        self,
        *,
        team_id: str | None,
        table_name: Literal["team"],
        query_type: Literal["find_unique"],
    ) -> "prisma_models.LiteLLM_TeamTable | None": ...

    @overload
    async def get_data(
        self,
        *,
        table_name: Literal["team"],
        query_type: Literal["find_all"],
        team_id_list: Sequence[str] | None = None,
        user_id: str | None = None,
        reset_at: datetime | None = None,
        limit: int | None = None,
    ) -> "Sequence[prisma_models.LiteLLM_TeamTable] | None": ...

    @overload
    async def get_data(
        self,
        *,
        table_name: Literal["budget"],
        query_type: Literal["find_all"],
        reset_at: datetime,
        limit: int | None = None,
    ) -> "Sequence[prisma_models.LiteLLM_BudgetTable] | None": ...

    @backoff.on_exception(
        backoff.expo,
        Exception,  # base exception to catch for the backoff
        max_tries=3,  # maximum number of retries
        max_time=10,  # maximum total time to retry for
        on_backoff=on_backoff,  # specifying the function to call on backoff
    )
    @log_db_metrics
    async def get_data(
        self,
        token: str | list | None = None,
        user_id: str | None = None,
        user_id_list: Sequence[str] | None = None,
        team_id: str | None = None,
        team_id_list: Sequence[str] | None = None,
        key_val: dict | None = None,
        table_name: Literal["user", "key", "config", "spend", "enduser", "budget", "team", "user_notification"]
        | None = None,
        query_type: Literal["find_unique", "find_all"] = "find_unique",
        expires: datetime | None = None,
        reset_at: datetime | None = None,
        offset: int | None = None,  # pagination, what row number to start from
        limit: int | None = None,  # pagination, number of rows to getch when find_all==True
        parent_otel_span: Span | None = None,
        proxy_logging_obj: ProxyLogging | None = None,
        budget_id_list: Sequence[str] | None = None,
    ):
        args_passed_in: Final = locals()
        start_time: Final = time.time()
        hashed_token: str | None = None
        try:
            response: object = None
            if (token is not None and table_name is None) or (table_name is not None and table_name == "key"):
                # check if plain text or hash
                if token is not None:
                    if isinstance(token, str):
                        hashed_token = hash_token_if_needed(  # rebind-ok: pre-existing rebinding on a rename-only line
                            token=token
                        )
                        verbose_db_logger.debug("PrismaClient: find_unique for token: %s", hashed_token)
                if query_type == "find_unique" and hashed_token is not None:
                    if token is None:
                        raise HTTPException(
                            status_code=400,
                            detail={"error": f"No token passed in. Token={token}"},
                        )
                    token_row: Final = await VerificationTokenRepository(self).table.find_unique(
                        where={"token": hashed_token},
                        include={"litellm_budget_table": True},
                    )
                    if token_row is None:
                        raise HTTPException(
                            status_code=status.HTTP_401_UNAUTHORIZED,
                            detail=f"Authentication Error: invalid user key - user key does not exist in db. User Key={token}",
                        )
                    # for prisma we need to cast the expires time to str
                    token_expiry: Final = require_attributes(token_row, _ExpiresSlot, "expires")
                    if isinstance(token_expiry.expires, datetime):
                        token_expiry.expires = token_expiry.expires.isoformat()
                    response = token_row
                elif query_type == "find_all" and user_id is not None:
                    user_tokens: Final = await VerificationTokenRepository(self).table.find_many(
                        where={"user_id": user_id},
                        include={"litellm_budget_table": True},
                    )
                    for r in _expires_slots(user_tokens):
                        if isinstance(r.expires, datetime):
                            r.expires = r.expires.isoformat()
                    response = user_tokens
                elif query_type == "find_all" and team_id is not None:
                    team_tokens: Final = await VerificationTokenRepository(self).table.find_many(
                        take=limit,
                        where={"team_id": team_id},
                        include={"litellm_budget_table": True},
                    )
                    for r in _expires_slots(team_tokens):
                        if isinstance(r.expires, datetime):
                            r.expires = r.expires.isoformat()
                    response = team_tokens
                elif query_type == "find_all" and expires is not None and reset_at is not None:
                    budget_reset_tokens: Final = await VerificationTokenRepository(self).table.find_many(
                        take=limit,
                        where={
                            "OR": [
                                {"expires": None},
                                {"expires": {"gt": expires}},
                            ],
                            "budget_reset_at": {"lt": reset_at},
                            "NOT": {"budget_duration": None},
                        },
                    )
                    for r in _expires_slots(budget_reset_tokens):
                        if isinstance(r.expires, datetime):
                            r.expires = r.expires.isoformat()
                    response = budget_reset_tokens
                elif query_type == "find_all":
                    where_filter: Final[dict[str, dict[str, Sequence[str]]]] = {}
                    if token is not None:
                        where_filter["token"] = {}
                        if isinstance(token, str):
                            token = hash_token_if_needed(token=token)
                            where_filter["token"]["in"] = [token]
                        elif isinstance(token, list):
                            hashed_tokens: Final[list[str]] = []
                            for t in token:
                                assert isinstance(t, str)
                                if t.startswith("sk-"):
                                    new_token = self.hash_token(token=t)
                                    hashed_tokens.append(new_token)
                                else:
                                    hashed_tokens.append(t)
                            where_filter["token"]["in"] = hashed_tokens
                    response = await VerificationTokenRepository(self).table.find_many(
                        order={"spend": "desc"},
                        where=where_filter,
                        include={"litellm_budget_table": True},
                    )
                if response is not None:
                    return response
                else:
                    # Token does not exist.
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Authentication Error: invalid user key - token does not exist",
                    )
            elif (user_id is not None and table_name is None) or (table_name is not None and table_name == "user"):
                if query_type == "find_unique":
                    if key_val is None:
                        key_val = {"user_id": user_id}

                    response = await UserRepository(self).table.find_unique(
                        where=key_val,
                        include={"organization_memberships": True},
                    )

                elif query_type == "find_all" and key_val is not None:
                    response = await UserRepository(self).table.find_many(where=key_val)
                elif query_type == "find_all" and reset_at is not None:
                    response = await UserRepository(self).table.find_many(
                        take=limit,
                        where={
                            # A user seeded from default_internal_user_params
                            # (or created via /user/new without an explicit
                            # budget_reset_at) has budget_duration set but
                            # budget_reset_at = NULL. `{"lt": reset_at}` never
                            # matches NULL, so such users would never be reset
                            # and their spend would accumulate for the lifetime
                            # of the row, silently exceeding max_budget. Treat a
                            # NULL budget_reset_at with a non-NULL budget_duration
                            # as due, matching the budget-table query below.
                            "NOT": {"budget_duration": None},
                            "OR": [
                                {"budget_reset_at": None},
                                {"budget_reset_at": {"lt": reset_at}},
                            ],
                        },
                    )
                elif query_type == "find_all" and user_id_list is not None:
                    response = await UserRepository(self).table.find_many(where={"user_id": {"in": user_id_list}})
                elif query_type == "find_all":
                    if expires is not None:
                        response = await UserRepository(self).table.find_many(
                            order={"spend": "desc"},
                            where={
                                "OR": [
                                    {"expires": None},
                                    {"expires": {"gt": expires}},
                                ],
                            },
                        )
                    else:
                        # return all users in the table, get their key aliases ordered by spend
                        sql_query = """
                        SELECT
                            u.*,
                            json_agg(v.key_alias) AS key_aliases
                        FROM
                            "LiteLLM_UserTable" u
                        LEFT JOIN "LiteLLM_VerificationToken" v ON u.user_id = v.user_id
                        GROUP BY
                            u.user_id
                        ORDER BY u.spend DESC
                        LIMIT $1
                        OFFSET $2
                        """
                        response = await query_raw_rows(self.db, sql_query, limit, offset)
                return response
            elif table_name == "spend":
                verbose_db_logger.debug("PrismaClient: get_data: table_name == 'spend'")
                if key_val is not None:
                    if query_type == "find_unique":
                        response = await SpendLogsRepository(self).table.find_unique(
                            where={
                                key_val["key"]: key_val["value"],
                            }
                        )
                    elif query_type == "find_all":
                        response = await SpendLogsRepository(self).table.find_many(
                            where={
                                key_val["key"]: key_val["value"],
                            }
                        )
                    return response
                else:
                    response = await SpendLogsRepository(self).table.find_many(
                        order={"startTime": "desc"},
                    )
                    return response
            elif table_name == "budget" and reset_at is not None:
                if query_type == "find_all":
                    response = await BudgetRepository(self).table.find_many(
                        take=limit,
                        where={
                            "NOT": {"budget_duration": None},
                            "OR": [
                                {"budget_reset_at": None},
                                {"budget_reset_at": {"lt": reset_at}},
                            ],
                        },
                    )
                    return response

            elif table_name == "enduser" and budget_id_list is not None:
                if query_type == "find_all":
                    response = await EndUserRepository(self).table.find_many(
                        where={"budget_id": {"in": budget_id_list}}
                    )
                    return response
            elif table_name == "team":
                if query_type == "find_unique":
                    response = await TeamRepository(self).table.find_unique(
                        where={"team_id": team_id},
                        include={"litellm_model_table": True},
                    )
                elif query_type == "find_all" and reset_at is not None:
                    response = await TeamRepository(self).table.find_many(
                        take=limit,
                        where={
                            # Same NULL budget_reset_at gap as the user query
                            # above: a team with a budget_duration but no
                            # initialized budget_reset_at would never be reset.
                            "NOT": {"budget_duration": None},
                            "OR": [
                                {"budget_reset_at": None},
                                {"budget_reset_at": {"lt": reset_at}},
                            ],
                        },
                    )
                elif query_type == "find_all" and user_id is not None:
                    response = await TeamRepository(self).table.find_many(
                        where={
                            "members": {"has": user_id},
                        },
                        include={"litellm_budget_table": True},
                    )
                elif query_type == "find_all" and team_id_list is not None:
                    response = await TeamRepository(self).table.find_many(where={"team_id": {"in": team_id_list}})
                elif query_type == "find_all" and team_id_list is None:
                    response = await TeamRepository(self).table.find_many(take=MAX_TEAM_LIST_LIMIT)
                return response
            elif table_name == "user_notification":
                if query_type == "find_unique":
                    response = await UserNotificationsRepository(self).table.find_unique(where={"user_id": user_id})
                elif query_type == "find_all":
                    response = await UserNotificationsRepository(self).table.find_many()
                return response
        except Exception as e:
            import traceback

            prisma_query_info: Final = (
                f"LiteLLM Prisma Client Exception: Error with `get_data`. Args passed in: {args_passed_in}"
            )
            error_msg: Final = prisma_query_info + str(e)
            print_verbose(error_msg)
            error_traceback: Final = error_msg + "\n" + traceback.format_exc()
            verbose_db_logger.debug(error_traceback)
            end_time: Final = time.time()
            _duration: Final = end_time - start_time

            asyncio.create_task(
                self.proxy_logging_obj.failure_handler(
                    original_exception=e,
                    duration=_duration,
                    call_type="get_data",
                    traceback_str=error_traceback,
                )
            )
            raise e

    def jsonify_team_object(self, db_data: Mapping[str, object]) -> dict[str, object]:
        db_data = self.jsonify_object(data=db_data)
        if db_data.get("members_with_roles", None) is not None and isinstance(db_data["members_with_roles"], list):
            db_data["members_with_roles"] = json.dumps(db_data["members_with_roles"])
        if db_data.get("budget_limits", None) is not None and isinstance(db_data["budget_limits"], list):
            db_data["budget_limits"] = json.dumps(db_data["budget_limits"])
        return db_data

    # Define a retrying strategy with exponential backoff
    @backoff.on_exception(
        backoff.expo,
        Exception,  # base exception to catch for the backoff
        max_tries=3,  # maximum number of retries
        max_time=10,  # maximum total time to retry for
        on_backoff=on_backoff,  # specifying the function to call on backoff
        giveup=lambda exc: isinstance(exc, HTTPException) and exc.status_code == 409,
    )
    @log_db_metrics
    async def insert_data(
        self,
        data: Mapping[str, object],
        table_name: Literal["user", "key", "config", "spend", "team", "user_notification"],
        *,
        allow_existing_user: bool = True,
        key_writer: KeyWriter | None = None,
    ):
        """
        Add a key to the database. If it already exists, do nothing.
        """
        start_time: Final = time.time()
        try:
            verbose_db_logger.debug(
                "PrismaClient: insert_data: %s",
                {**data, "token": self.hash_token(token=cast("str", data["token"]))}  # cast-ok: a key token is a str
                if data.get("token") is not None
                else data,
            )
            if table_name == "key":
                token: Final = cast("str", data["token"])  # cast-ok: the key table's token column is a str
                hashed_token: Final = self.hash_token(token=token)
                db_data = self.jsonify_object(data=data)
                db_data["token"] = hashed_token
                # Prisma rejects nullable JSON fields set to None (no default).
                # Strip them so the DB stores NULL via the column's nullable constraint.
                if db_data.get("budget_limits") is None:
                    db_data.pop("budget_limits", None)
                print_verbose("PrismaClient: Before upsert into litellm_verificationtoken")
                new_verification_token: Final = (
                    await key_writer(db_data)
                    if key_writer is not None
                    else await VerificationTokenRepository(self).table.upsert(
                        where={
                            "token": hashed_token,
                        },
                        data={
                            "create": {**db_data},
                            "update": {},  # don't do anything if it already exists
                        },
                        include={"litellm_budget_table": True},
                    )
                )
                verbose_db_logger.info("Data Inserted into Keys Table")
                return new_verification_token
            elif table_name == "user":
                from prisma.errors import UniqueViolationError

                db_data = self.jsonify_object(data=data)
                try:
                    new_user_row: Final = await UserRepository(self).upsert_user(
                        db_data, allow_existing=allow_existing_user
                    )
                    if new_user_row is None:
                        raise HTTPException(
                            status_code=403,
                            detail="SSO for more than 5 users requires a LiteLLM Enterprise license. Existing users can still sign in.",
                        )
                except UniqueViolationError as e:
                    _raise_user_unique_conflict(e, db_data["user_id"], allow_existing=allow_existing_user)
                except Exception as e:
                    if (
                        "Foreign key constraint failed on the field: `LiteLLM_UserTable_organization_id_fkey (index)`"
                        in str(e)
                    ):
                        raise HTTPException(
                            status_code=400,
                            detail={
                                "error": f"Foreign Key Constraint failed. Organization ID={db_data['organization_id']} does not exist in LiteLLM_OrganizationTable. Create via `/organization/new`."
                            },
                        )
                    raise e
                verbose_db_logger.info("Data Inserted into User Table")
                return new_user_row
            elif table_name == "team":
                db_data = self.jsonify_team_object(db_data=data)
                new_team_row: Final = await TeamRepository(self).table.upsert(
                    where={"team_id": data["team_id"]},
                    data={
                        "create": {**db_data},
                        "update": {},  # don't do anything if it already exists
                    },
                )
                verbose_db_logger.info("Data Inserted into Team Table")
                return new_team_row
            elif table_name == "config":
                """
                For each param,
                get the existing table values

                Add the new values

                Update DB
                """
                tasks: Final = []
                for k, v in data.items():
                    updated_data = v
                    updated_data = json.dumps(updated_data)
                    updated_table_row = ConfigRepository(self).table.upsert(
                        where={"param_name": k},
                        data={
                            "create": {"param_name": k, "param_value": updated_data},
                            "update": {"param_value": updated_data},
                        },
                    )

                    tasks.append(updated_table_row)
                await asyncio.gather(*tasks)
                # invalidate cache so other pods see writes from save_config
                for k in data:
                    await invalidate_config_param(k)
                verbose_db_logger.info("Data Inserted into Config Table")
            elif table_name == "spend":
                db_data = self.jsonify_object(data=data)
                new_spend_row: Final = await SpendLogsRepository(self).table.upsert(
                    where={"request_id": data["request_id"]},
                    data={
                        "create": {**db_data},
                        "update": {},  # don't do anything if it already exists
                    },
                )
                verbose_db_logger.info("Data Inserted into Spend Table")
                return new_spend_row
            elif table_name == "user_notification":
                db_data = self.jsonify_object(data=data)
                new_user_notification_row: Final = await UserNotificationsRepository(self).table.upsert(
                    where={"request_id": data["request_id"]},
                    data={
                        "create": {**db_data},
                        "update": {},  # don't do anything if it already exists
                    },
                )
                verbose_db_logger.info("Data Inserted into Model Request Table")
                return new_user_notification_row

        except Exception as e:
            import traceback

            error_msg: Final = f"LiteLLM Prisma Client Exception in insert_data: {e}"
            print_verbose(error_msg)
            error_traceback: Final = error_msg + "\n" + traceback.format_exc()
            end_time: Final = time.time()
            _duration: Final = end_time - start_time
            asyncio.create_task(
                self.proxy_logging_obj.failure_handler(
                    original_exception=e,
                    duration=_duration,
                    call_type="insert_data",
                    traceback_str=error_traceback,
                )
            )
            raise e

    # Define a retrying strategy with exponential backoff
    @backoff.on_exception(
        backoff.expo,
        Exception,  # base exception to catch for the backoff
        max_tries=3,  # maximum number of retries
        max_time=10,  # maximum total time to retry for
        on_backoff=on_backoff,  # specifying the function to call on backoff
    )
    @log_db_metrics
    async def update_data(
        self,
        token: str | None = None,
        data: Mapping[str, object] = {},
        data_list: list | None = None,
        user_id: str | None = None,
        team_id: str | None = None,
        query_type: Literal["update", "update_many"] = "update",
        table_name: Literal["user", "key", "config", "spend", "team", "enduser", "budget"] | None = None,
        update_key_values: dict[str, object] | None = None,
        update_key_values_custom_query: dict[str, object] | None = None,
    ):
        """
        Update existing data
        """
        verbose_db_logger.debug("PrismaClient: update_data, table_name: %s", table_name)
        start_time: Final = time.time()
        try:
            db_data: Final = self.jsonify_object(data=data)
            if update_key_values is not None:
                update_key_values = self.jsonify_object(data=update_key_values)
            if token is not None:
                print_verbose(f"token: [set={token is not None}]")
                # check if plain text or hash
                token = hash_token_if_needed(token=token)
                db_data["token"] = token
                include_object_permission: Final[LiteLLM_VerificationTokenInclude] = {"object_permission": True}
                response: Final = await VerificationTokenRepository(self).table.update(
                    where={"token": token},
                    data=with_settings_updated_at(db_data),
                    include=include_object_permission,
                )
                verbose_db_logger.debug("\033[91m" + f"DB Token Table update succeeded {response}" + "\033[0m")
                _data: Mapping[str, object] = {}
                if response is not None:
                    try:
                        _data = response.model_dump()
                    except Exception:
                        _data = response.dict()  # pyright: ignore[reportDeprecated]  # pydantic-v1 row fallback
                return {"token": token, "data": _data}
            elif user_id is not None or (table_name is not None and table_name == "user") and query_type == "update":
                """
                If data['spend'] + data['user'], update the user table with spend info as well
                """
                if user_id is None:
                    user_id = cast("str", db_data["user_id"])  # cast-ok: the user table's user_id column is a str
                if update_key_values is None:
                    if update_key_values_custom_query is not None:
                        update_key_values = update_key_values_custom_query
                    else:
                        update_key_values = db_data
                update_user_row: Final = await UserRepository(self).table.upsert(
                    where={"user_id": user_id},
                    data={
                        "create": {**db_data},
                        "update": {**update_key_values},  # just update user-specified values, if it already exists
                    },
                )
                verbose_db_logger.info("\033[91m" + f"DB User Table - update succeeded {update_user_row}" + "\033[0m")
                return {"user_id": user_id, "data": update_user_row}
            elif team_id is not None or (table_name is not None and table_name == "team") and query_type == "update":
                """
                If data['spend'] + data['user'], update the user table with spend info as well
                """
                if team_id is None:
                    team_id = cast("str | None", db_data["team_id"])  # cast-ok: team_id column is a nullable str
                if update_key_values is None:
                    update_key_values = db_data
                if "team_id" not in db_data and team_id is not None:
                    db_data["team_id"] = team_id
                if "members_with_roles" in db_data and isinstance(db_data["members_with_roles"], list):
                    db_data["members_with_roles"] = json.dumps(db_data["members_with_roles"])
                if "members_with_roles" in update_key_values and isinstance(
                    update_key_values["members_with_roles"], list
                ):
                    update_key_values["members_with_roles"] = json.dumps(update_key_values["members_with_roles"])
                update_team_row: Final = await TeamRepository(self).table.upsert(
                    where={"team_id": team_id},
                    data={
                        "create": {**db_data},
                        "update": {**update_key_values},  # just update user-specified values, if it already exists
                    },
                )
                verbose_db_logger.info("\033[91m" + f"DB Team Table - update succeeded {update_team_row}" + "\033[0m")
                return {"team_id": team_id, "data": update_team_row}
            elif (
                table_name is not None
                and table_name == "key"
                and query_type == "update_many"
                and data_list is not None
                and isinstance(data_list, list)
            ):
                """
                Batch write update queries
                """
                batcher: _UpdateManyBatch = _update_many_batch(self.db)
                for idx, t in enumerate(data_list):
                    # check if plain text or hash
                    if t.token.startswith("sk-"):
                        t.token = self.hash_token(token=t.token)
                    try:
                        data_json = self.jsonify_object(data=t.model_dump(exclude_none=True))
                    except Exception:
                        data_json = self.jsonify_object(data=t.dict(exclude_none=True))
                    batcher.litellm_verificationtoken.update(
                        where={"token": t.token},
                        data={**data_json},
                    )
                await batcher.commit()
                print_verbose("\033[91m" + "DB Token Table update succeeded" + "\033[0m")
            elif (
                table_name is not None
                and table_name == "user"
                and query_type == "update_many"
                and data_list is not None
                and isinstance(data_list, list)
            ):
                """
                Batch write update queries
                """
                batcher = _update_many_batch(self.db)
                for user in sorted(data_list, key=attrgetter("user_id")):
                    try:
                        data_json = self.jsonify_object(data=user.model_dump(exclude_none=True))
                    except Exception:
                        data_json = self.jsonify_object(data=user.dict())
                    batcher.litellm_usertable.upsert(
                        where={"user_id": user.user_id},
                        data={
                            "create": {**data_json},
                            "update": {**data_json},  # just update user-specified values, if it already exists
                        },
                    )
                await batcher.commit()
                verbose_db_logger.info("\033[91m" + "DB User Table Batch update succeeded" + "\033[0m")
            elif (
                table_name is not None
                and table_name == "enduser"
                and query_type == "update_many"
                and data_list is not None
                and isinstance(data_list, list)
            ):
                """
                Batch write update queries
                """
                batcher = _update_many_batch(self.db)
                for enduser in data_list:
                    try:
                        data_json = self.jsonify_object(data=enduser.model_dump(exclude_none=True))
                    except Exception:
                        data_json = self.jsonify_object(data=enduser.dict())
                    batcher.litellm_endusertable.upsert(
                        where={"user_id": enduser.user_id},
                        data={
                            "create": {**data_json},
                            "update": {**data_json},  # just update end-user-specified values, if it already exists
                        },
                    )
                await batcher.commit()
                verbose_db_logger.info("\033[91m" + "DB End User Table Batch update succeeded" + "\033[0m")
            elif (
                table_name is not None
                and table_name == "budget"
                and query_type == "update_many"
                and data_list is not None
                and isinstance(data_list, list)
            ):
                """
                Batch write update queries
                """
                batcher = _update_many_batch(self.db)
                for budget in data_list:
                    try:
                        data_json = self.jsonify_object(data=budget.model_dump(exclude_none=True))
                    except Exception:
                        data_json = self.jsonify_object(data=budget.dict())
                    batcher.litellm_budgettable.upsert(
                        where={"budget_id": budget.budget_id},
                        data={
                            "create": {**data_json},
                            "update": {**data_json},  # just update end-user-specified values, if it already exists
                        },
                    )
                await batcher.commit()
                verbose_db_logger.info("\033[91m" + "DB Budget Table Batch update succeeded" + "\033[0m")
            elif (
                table_name is not None
                and table_name == "team"
                and query_type == "update_many"
                and data_list is not None
                and isinstance(data_list, list)
            ):
                # Batch write update queries
                batcher = _update_many_batch(self.db)
                for idx, team in enumerate(data_list):
                    try:
                        data_json = self.jsonify_team_object(db_data=team.model_dump(exclude_none=True))
                    except Exception:
                        data_json = self.jsonify_object(data=team.dict(exclude_none=True))
                    batcher.litellm_teamtable.upsert(
                        where={"team_id": team.team_id},
                        data={
                            "create": {**data_json},
                            "update": {**data_json},  # just update user-specified values, if it already exists
                        },
                    )
                await batcher.commit()
                verbose_db_logger.info("\033[91m" + "DB Team Table Batch update succeeded" + "\033[0m")

        except Exception as e:
            import traceback

            error_msg: Final = f"LiteLLM Prisma Client Exception - update_data: {e}"
            print_verbose(error_msg)
            error_traceback: Final = error_msg + "\n" + traceback.format_exc()
            end_time: Final = time.time()
            _duration: Final = end_time - start_time
            asyncio.create_task(
                self.proxy_logging_obj.failure_handler(
                    original_exception=e,
                    duration=_duration,
                    call_type="update_data",
                    traceback_str=error_traceback,
                )
            )
            raise e

    # Define a retrying strategy with exponential backoff
    @backoff.on_exception(
        backoff.expo,
        Exception,  # base exception to catch for the backoff
        max_tries=3,  # maximum number of retries
        max_time=10,  # maximum total time to retry for
        on_backoff=on_backoff,  # specifying the function to call on backoff
    )
    @log_db_metrics
    async def delete_data(
        self,
        tokens: Sequence[str | None] | None = None,
        team_id_list: Sequence[str] | None = None,
        table_name: Literal["user", "key", "config", "spend", "team"] | None = None,
        user_id: str | None = None,
    ):
        """
        Allow user to delete a key(s)

        Ensure user owns that key, unless admin.
        """
        start_time: Final = time.time()
        try:
            if tokens is not None and isinstance(tokens, list):
                hashed_tokens: Final[list[str | None]] = []
                for token in tokens:
                    if isinstance(token, str) and token.startswith("sk-"):
                        hashed_token = self.hash_token(token=token)
                    else:
                        hashed_token = token
                    hashed_tokens.append(hashed_token)
                async with self.tx() as transaction:
                    _ = await transaction.query_raw(_LOCK_KEYS_BY_TOKEN_SQL, hashed_tokens)
                    deleted_tokens: Final[int] = await transaction.litellm_verificationtoken.delete_many(
                        where={"token": {"in": hashed_tokens}, "user_id": user_id}
                        if user_id is not None
                        else {"token": {"in": hashed_tokens}}
                    )
                verbose_db_logger.debug("deleted_tokens: %s", deleted_tokens)
                return {"deleted_keys": deleted_tokens}
            elif table_name == "team" and team_id_list is not None and isinstance(team_id_list, list):
                # admin only endpoint -> `/team/delete`
                async with self.tx() as transaction:
                    _ = await transaction.query_raw(_LOCK_TEAMS_BY_ID_SQL, team_id_list)
                    _ = await transaction.litellm_teamtable.delete_many(where={"team_id": {"in": team_id_list}})
                return {"deleted_teams": team_id_list}
            elif table_name == "key" and team_id_list is not None and isinstance(team_id_list, list):
                # admin only endpoint -> `/team/delete`
                async with self.tx(max_wait=_TEAM_DELETE_TX_BUDGET, timeout=_TEAM_DELETE_TX_BUDGET) as transaction:
                    _ = await transaction.query_raw(_LOCK_KEYS_BY_TEAM_SQL, team_id_list)
                    _ = await transaction.litellm_verificationtoken.delete_many(where={"team_id": {"in": team_id_list}})
        except Exception as e:
            import traceback

            error_msg: Final = f"LiteLLM Prisma Client Exception - delete_data: {e}"
            print_verbose(error_msg)
            error_traceback: Final = error_msg + "\n" + traceback.format_exc()
            end_time: Final = time.time()
            _duration: Final = end_time - start_time
            asyncio.create_task(
                self.proxy_logging_obj.failure_handler(
                    original_exception=e,
                    duration=_duration,
                    call_type="delete_data",
                    traceback_str=error_traceback,
                )
            )
            raise e

    # Define a retrying strategy with exponential backoff
    @backoff.on_exception(
        backoff.expo,
        Exception,  # base exception to catch for the backoff
        max_tries=3,  # maximum number of retries
        max_time=10,  # maximum total time to retry for
        on_backoff=on_backoff,  # specifying the function to call on backoff
    )
    async def connect(self):
        start_time: Final = time.time()
        try:
            verbose_db_logger.debug("PrismaClient: connect() called Attempting to Connect to DB")
            if self.db.is_connected() is False:
                verbose_db_logger.debug("PrismaClient: DB not connected, Attempting to Connect to DB")
                await self.db.connect()
        except Exception as e:
            import traceback

            error_msg: Final = f"LiteLLM Prisma Client Exception connect(): {e}"
            verbose_db_logger.warning(error_msg)
            error_traceback: Final = error_msg + "\n" + traceback.format_exc()
            end_time: Final = time.time()
            _duration: Final = end_time - start_time
            asyncio.create_task(
                self.proxy_logging_obj.failure_handler(
                    original_exception=e,
                    duration=_duration,
                    call_type="connect",
                    traceback_str=error_traceback,
                )
            )
            raise e

    # Define a retrying strategy with exponential backoff
    @backoff.on_exception(
        backoff.expo,
        Exception,  # base exception to catch for the backoff
        max_tries=3,  # maximum number of retries
        max_time=10,  # maximum total time to retry for
        on_backoff=on_backoff,  # specifying the function to call on backoff
    )
    async def disconnect(self):
        start_time: Final = time.time()
        try:
            await self.db.disconnect()
            if self._closing:
                await asyncio.gather(
                    *(
                        asyncio.to_thread(thread.join, self._engine_exit_wait_seconds)
                        for thread in self._engine_wait_threads
                    )
                )
                self._engine_wait_threads = ()
        except Exception as e:
            import traceback

            error_msg: Final = f"LiteLLM Prisma Client Exception disconnect(): {e}"
            print_verbose(error_msg)
            error_traceback: Final = error_msg + "\n" + traceback.format_exc()
            end_time: Final = time.time()
            _duration: Final = end_time - start_time
            asyncio.create_task(
                self.proxy_logging_obj.failure_handler(
                    original_exception=e,
                    duration=_duration,
                    call_type="disconnect",
                    traceback_str=error_traceback,
                )
            )
            raise e

    def _spawn_engine_task(self, work: Coroutine[object, object, object]) -> None:
        if self._closing:
            work.close()
            return
        task: Final = asyncio.create_task(work)
        self._engine_tasks = self._engine_tasks | {task}
        task.add_done_callback(self._engine_task_finished)

    def _engine_task_finished(self, task: asyncio.Task[object]) -> None:
        self._engine_tasks = self._engine_tasks - {task}
        if not task.cancelled() and (error := task.exception()) is not None:
            verbose_db_logger.error("Prisma engine background task failed: %s", error)

    async def _stop_engine_tasks(self) -> None:
        tasks: Final = tuple(self._engine_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._wait_for_inflight_reconnect()

    async def _wait_for_inflight_reconnect(self) -> None:
        waiter: Final = asyncio.ensure_future(self._db_reconnect_lock.acquire())
        waiter.add_done_callback(lambda acquired: acquired.cancelled() or self._db_reconnect_lock.release())
        done, _pending = await asyncio.wait({waiter}, timeout=_SHUTDOWN_RECONNECT_WAIT_SECONDS)
        if waiter not in done:
            waiter.cancel()
            verbose_db_logger.warning("Shutdown stopped waiting for an in-flight DB reconnect")

    async def aclose(self) -> None:
        verbose_db_logger.debug("Disconnecting from Prisma")
        try:
            await self.stop_background_tasks()
        except Exception:
            verbose_db_logger.exception("Stopping database background tasks failed")
        try:
            await self.disconnect()
        except Exception:
            verbose_db_logger.exception("Database disconnect failed")

    async def stop_background_tasks(self) -> None:
        self._closing = True
        self._stop_engine_watcher()
        async with contextlib.AsyncExitStack() as cleanup:
            cleanup.push_async_callback(self._stop_engine_tasks)
            cleanup.push_async_callback(self.db.stop_token_refresh_task)
            cleanup.push_async_callback(self.stop_view_setup_task)
            cleanup.push_async_callback(self.stop_db_health_watchdog_task)

    def _get_engine_pid(self) -> int:
        """Get the PID of the writer's engine subprocess, or 0 if unavailable.

        Must never raise: prisma's ``_engine`` property raises
        ``ClientNotConnectedError`` on a disconnected client, and an exception
        escaping from the reconnect path would leave it unable to recover.
        """
        try:
            prisma_obj: Final = self.writer_db._original_prisma
            if prisma_obj.is_connected() is not True:
                return 0
            engine: Final = prisma_obj._engine  # pyright: ignore[reportPrivateUsage]  # Prisma engine internals
            process: Final = attribute_of(engine, "process")
            if process is not None:
                pid: Final = attribute_of(process, "pid")
                if isinstance(pid, int):
                    return pid
        except (AttributeError, TypeError):
            pass
        return 0

    def _is_engine_alive(self) -> bool:
        if self._engine_pid <= 0:
            return True
        try:
            os.kill(self._engine_pid, 0)
            return True
        except ProcessLookupError:
            return False
        except (PermissionError, OSError):
            return True

    @staticmethod
    def _reap_all_zombies() -> set[int]:
        """Reap ALL zombie child processes via waitpid(-1, WNOHANG).

        Returns a set of reaped PIDs.  As PID 1 in Docker (or any
        process that spawns children), we must reap ALL terminated
        children to prevent zombie accumulation.

        No-op on Windows: os.waitpid and os.WNOHANG are Unix-only.
        """
        if sys.platform == "win32":
            return set()
        reaped: Final[set[int]] = set()
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
                if pid == 0:
                    break
                reaped.add(pid)
            except ChildProcessError:
                break
        return reaped

    def _try_waitpid_watch(self, pid: int) -> bool:
        """Watch engine PID via os.waitpid() in a dedicated thread.

        The thread blocks on os.waitpid(pid, 0) which is a kernel-level
        wait and with zero CPU overhead, instant detection when the process exits.
        When the process dies, the thread notifies the asyncio event loop
        via call_soon_threadsafe.

        Returns True if the thread was started, False on failure.
        On Windows, returns False immediately (os.waitpid/WNOHANG are Unix-only);
        caller falls back to os.kill polling.
        """
        if sys.platform == "win32":
            return False
        try:
            probe_pid, _ = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            verbose_db_logger.debug(
                "PID %s is not a child process; skipping waitpid watch.",
                pid,
            )
            return False

        if probe_pid == pid:
            verbose_db_logger.warning(
                "prisma-query-engine PID %s already dead at watch start.",
                pid,
            )
            if self._consume_expected_death(pid):
                verbose_db_logger.info(
                    "PID %s death was planned (engine already replaced); not reconnecting.",
                    pid,
                )
                self._cleanup_engine_watcher()
                return True
            self._engine_confirmed_dead = True
            self._reap_all_zombies()
            self._cleanup_engine_watcher()
            self._spawn_engine_task(
                self.attempt_db_reconnect(
                    reason="engine_process_death",
                    force=True,
                )
            )
            return True

        try:
            loop: Final = asyncio.get_running_loop()
        except RuntimeError:
            return False

        thread: Final = threading.Thread(
            target=self._waitpid_thread_func,
            args=(pid, loop),
            daemon=True,
            name=f"prisma-engine-waitpid-{pid}",
        )
        thread.start()
        self._engine_wait_threads = tuple(thread for thread in self._engine_wait_threads if thread.is_alive()) + (
            thread,
        )
        self._engine_wait_thread = thread
        return True

    def _waitpid_thread_func(self, pid: int, loop: asyncio.AbstractEventLoop) -> None:
        """Thread function: block until engine PID exits, then notify event loop.

        Note: uvloop/libuv may reap the child first via waitpid(-1, WNOHANG)
        in its SIGCHLD handler. In that case our waitpid raises ChildProcessError.
        we still notify the event loop because the engine is dead either way.
        """
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass
        except OSError:
            pass
        try:
            loop.call_soon_threadsafe(self._on_engine_death_from_thread, pid)
        except RuntimeError:
            pass

    def _consume_expected_death(self, pid: int) -> bool:
        """True iff ``pid`` was killed on purpose by a planned recreate.

        `PrismaWrapper.recreate_prisma_client` records the old engine PID in
        `_expected_engine_deaths` before SIGTERM-ing it (IAM token refresh,
        guarded reconnect). When the watcher then sees that PID die, this lets
        it recognize the death as planned and skip its own reconnect, which
        would otherwise kill the engine the recreate just spawned (#29176).

        Consumes (removes) the PID so a later real crash of a reused PID is
        still handled. Tolerant of `self.db` stand-ins (tests / older clients)
        that don't expose a real set.
        """
        expected: Final = getattr(self.db, "_expected_engine_deaths", None)
        if isinstance(expected, set) and pid in expected:
            expected.discard(pid)
            return True
        return False

    def _on_engine_death_from_thread(self, dead_pid: int) -> None:
        """Called on the event loop thread when the waitpid thread detects engine death."""
        if self._engine_confirmed_dead:
            return
        if dead_pid != self._engine_pid:
            return
        if self._consume_expected_death(dead_pid):
            verbose_db_logger.info(
                "prisma-query-engine PID %s exited as part of a planned restart; "
                "not reconnecting (engine already replaced).",
                dead_pid,
            )
            self._cleanup_engine_watcher()
            return
        verbose_db_logger.error(
            "prisma-query-engine PID %s exited (waitpid thread); triggering reconnect.",
            dead_pid,
        )
        self._engine_confirmed_dead = True
        self._reap_all_zombies()
        self._cleanup_engine_watcher()
        self._spawn_engine_task(
            self.attempt_db_reconnect(
                reason="engine_process_death",
                force=True,
            )
        )

    def _try_pidfd_watch(self, pid: int) -> bool:
        """
        Watch engine PID via pidfd_open + asyncio event loop reader.

        Returns True if pidfd watch was set up, False if unavailable or failed.
        Broad OSError catch handles both ENOSYS and SECCOMP-blocked syscalls.
        """
        if not hasattr(os, "pidfd_open"):
            return False
        fd = -1
        try:
            fd = os.pidfd_open(pid, 0)
            asyncio.get_running_loop().add_reader(fd, self._on_pidfd_readable)
            self._engine_pidfd = fd
            return True
        except OSError:
            if fd >= 0:
                os.close(fd)
            return False

    def _on_pidfd_readable(self) -> None:
        """pidfd became readable: engine process exited or became zombie.

        Sets _engine_confirmed_dead BEFORE cleanup so _run_reconnect_cycle
        takes the heavy path (recreate Prisma client + re-arm watcher).
        """
        if self._engine_confirmed_dead:
            # Already handled -- just clean up pidfd resources.
            if self._engine_pidfd >= 0:
                try:
                    asyncio.get_running_loop().remove_reader(self._engine_pidfd)
                except Exception:
                    pass
                try:
                    os.close(self._engine_pidfd)
                except OSError:
                    pass
                self._engine_pidfd = -1
            return
        dead_pid: Final = self._engine_pid
        if self._consume_expected_death(dead_pid):
            verbose_db_logger.info(
                "prisma-query-engine PID %s exited (pidfd event) as part of a "
                "planned restart; not reconnecting (engine already replaced).",
                dead_pid,
            )
            self._cleanup_engine_watcher()
            return
        verbose_db_logger.error(
            "prisma-query-engine PID %s exited (pidfd event); triggering reconnect.",
            dead_pid,
        )
        self._engine_confirmed_dead = True
        self._reap_all_zombies()
        self._cleanup_engine_watcher()
        self._spawn_engine_task(
            self.attempt_db_reconnect(
                reason="engine_process_death",
                force=True,
            )
        )

    async def _poll_engine_proc(self) -> None:
        """poll via os.kill(pid, 0) every 1s.
        Only used when BOTH waitpid thread and pidfd are unavailable
        (e.g., PID is not our child process and pidfd_open fails)
        """
        while self._watching_engine and self._engine_pid > 0:
            try:
                os.kill(self._engine_pid, 0)
            except ProcessLookupError:
                dead_pid = self._engine_pid
                if self._consume_expected_death(dead_pid):
                    verbose_db_logger.info(
                        "prisma-query-engine PID %s gone as part of a planned "
                        "restart; not reconnecting (engine already replaced).",
                        dead_pid,
                    )
                    self._cleanup_engine_watcher()
                    return
                verbose_db_logger.error(
                    "prisma-query-engine PID %s gone; triggering reconnect.",
                    dead_pid,
                )
                self._engine_confirmed_dead = True
                self._reap_all_zombies()
                self._cleanup_engine_watcher()
                await self.attempt_db_reconnect(
                    reason="engine_process_death",
                    force=True,
                )
                return
            except (PermissionError, OSError):
                verbose_db_logger.debug(
                    "Cannot signal PID %s; stopping engine poll.",
                    self._engine_pid,
                )
                self._cleanup_engine_watcher()
                return
            await asyncio.sleep(1)

    def _cleanup_engine_watcher(self) -> None:
        """Clean up pidfd reader, waitpid thread ref, or stop polling and reset state."""
        self._watching_engine = False
        if self._engine_pidfd >= 0:
            try:
                asyncio.get_running_loop().remove_reader(self._engine_pidfd)
            except Exception:
                pass
            try:
                os.close(self._engine_pidfd)
            except OSError:
                pass
            self._engine_pidfd = -1
        self._engine_wait_thread = None
        self._engine_pid = 0

    async def _start_engine_watcher(self) -> None:
        """
        Start watching the Prisma query engine process for death.

        Detection priority:
        1. os.waitpid() in a dedicated thread, works with all event loops.
        2. pidfd_open kernel fd registered with asyncio.
        3. os.kill(pid, 0) polling (1s), last-resort fallback when neither
           waitpid thread nor pidfd are available.

        """
        if self._closing or self._watching_engine or self._engine_pidfd >= 0 or self._engine_wait_thread is not None:
            return
        pid: Final = self._get_engine_pid()
        if pid == 0:
            verbose_db_logger.debug("Could not find prisma-query-engine PID; engine death detection unavailable.")
            return
        self._engine_pid = pid
        self._engine_confirmed_dead = False
        verbose_db_logger.info("Found prisma-query-engine at PID %s.", pid)
        waitpid_ok: Final = self._try_waitpid_watch(pid)
        pidfd_ok: Final = False if waitpid_ok else self._try_pidfd_watch(pid)
        if waitpid_ok:
            verbose_db_logger.info(
                "Watching engine PID %s via waitpid thread.",
                pid,
            )
        elif pidfd_ok:
            verbose_db_logger.info(
                "Watching engine PID %s via pidfd.",
                pid,
            )
        else:
            verbose_db_logger.info(
                "Watching engine PID %s via os.kill polling.",
                pid,
            )
            self._watching_engine = True
            self._spawn_engine_task(self._poll_engine_proc())

    def _stop_engine_watcher(self) -> None:
        """Stop watching the engine process and clean up all resources."""
        self._cleanup_engine_watcher()
        self._engine_confirmed_dead = False
        verbose_db_logger.debug("Stopped engine process watcher.")

    def _handle_writer_engine_replaced(self) -> None:
        """Re-arm the engine watcher after a planned writer-engine restart.

        Wired as `PrismaWrapper.on_engine_replaced` and invoked from inside
        `recreate_prisma_client` once the new engine is connected (IAM token
        refresh, guarded reconnect). The old watcher was tracking the engine
        we just intentionally killed, so we tear it down and re-arm on the new
        PID. Scheduling `_start_engine_watcher` as a task (rather than awaiting)
        keeps us from blocking the recreate while it still holds the wrapper's
        reconnection lock. Without this re-arm, a planned restart would leave
        the proxy with no engine-death detection until the next reconnect.
        """
        self._engine_confirmed_dead = False
        self._cleanup_engine_watcher()
        self._spawn_engine_task(self._start_engine_watcher())

    async def _run_reconnect_cycle(
        self,
        timeout_seconds: float | None = None,
        force_recreate: bool = False,
    ) -> None:
        """
        Run a reconnect cycle with a single overall timeout budget.

        Uses the _engine_confirmed_dead flag (set by waitpid thread / pidfd / poll
        handlers) to choose between heavy reconnect (engine dead -- recreate
        Prisma client, re-arm watcher) and direct reconnect (network blip --
        recreate Prisma client, re-arm watcher, SELECT 1). Both paths recreate
        the client via the non-blocking kill-then-construct flow rather than
        calling disconnect(), which blocks the event loop on the synchronous
        subprocess.Popen.wait() inside prisma-client-py (see issue #26191).

        `force_recreate` skips the direct path's liveness probe, for callers
        whose failure lives in the session state rather than the connection
        (stale prepared statements after a schema change): a reachable writer
        proves nothing about those, so the probe must not veto the recreate.
        """
        effective_timeout: Final = (
            timeout_seconds if timeout_seconds is not None else self._db_watchdog_reconnect_timeout_seconds
        )

        # Snapshot the writer's engine generation BEFORE any await. Both
        # reconnect branches forward it to recreate_prisma_client as an
        # optimistic-lock token: if a concurrent IAM token refresh replaces the
        # engine after this point, the generation moves and the recreate becomes
        # a no-op instead of killing the engine the refresh just spawned
        # (#29176). Captured here — atomically with the dead-engine decision
        # below — rather than inside the reconnect closures, because those run
        # after an `asyncio.wait_for(...)` yield during which a refresh could
        # otherwise slip in and bump the very generation the closure then reads.
        expected_generation: Final = getattr(self.writer_db, "_engine_generation", None)

        engine_is_dead: Final = self._engine_confirmed_dead or (self._engine_pid > 0 and not self._is_engine_alive())

        if engine_is_dead:
            dead_pid: Final = self._engine_pid
            verbose_db_logger.warning(
                "prisma-query-engine PID %s is dead; reconnecting.",
                dead_pid,
            )
            self._reap_all_zombies()
            self._cleanup_engine_watcher()

            async def _do_heavy_reconnect() -> None:
                db_url: Final = os.getenv("DATABASE_URL", "")
                if not db_url:
                    verbose_db_logger.error("DATABASE_URL not set; cannot recreate Prisma client.")
                    raise RuntimeError("DATABASE_URL not set")
                # Forward the entry-snapshot generation. The engine was
                # confirmed dead, but a concurrent IAM refresh may have already
                # respawned it; the guard makes this recreate a no-op in that
                # case rather than killing the fresh engine (#29176). Unlike the
                # direct path there is no SELECT 1 probe here, so the generation
                # guard is the only thing standing between a crash-reconnect and
                # a refresh that raced it.
                recreated: Final = await self.db.recreate_prisma_client(db_url, expected_generation=expected_generation)
                await self._start_engine_watcher()
                # Same contract as the direct path below: a forced caller asked
                # for its engine to be replaced, so a decline is not a success.
                # Reachable here because the escalation threshold flips
                # `_engine_confirmed_dead`, which routes the next cycle, forced
                # callers included, down this branch.
                if force_recreate is True and recreated is False:
                    # Clear the dead-engine flag first, restoring the policy the
                    # non-forced path already has: a decline does not raise for
                    # it, so it falls through to the clear below. Only the
                    # forced branch would strand the flag, and stranding it
                    # routes the next cycle back down this probe-free branch,
                    # where the refreshed generation now matches and the
                    # recreate kills the healthy engine a refresh just spawned
                    # (#29176). This has to stay AFTER `_start_engine_watcher`
                    # above: clearing the flag while the watcher is still torn
                    # down would be worse than either alone.
                    self._engine_confirmed_dead = False
                    raise _ForcedRecreateDeclined(
                        "Forced Prisma recreate declined by the generation guard; "
                        "the engine that failed was not replaced"
                    )

            await asyncio.wait_for(_do_heavy_reconnect(), timeout=effective_timeout)
            # Only clear the "dead engine" flag after the heavy reconnect
            # actually completed. If `_do_heavy_reconnect()` raises (timeout,
            # missing DATABASE_URL, recreate failure), the flag stays True so
            # the next attempt re-enters the heavy branch instead of silently
            # demoting to the lightweight path.
            self._engine_confirmed_dead = False
        else:
            verbose_db_logger.debug("Performing Prisma DB reconnect (engine alive or unknown).")

            async def _do_direct_reconnect() -> None:
                db_url: Final = os.getenv("DATABASE_URL", "")
                if not db_url:
                    verbose_db_logger.error("DATABASE_URL not set; cannot reconnect Prisma client.")
                    raise RuntimeError("DATABASE_URL not set")
                # Probe the writer BEFORE recreating. A concurrent IAM token
                # refresh may have just replaced the engine (issue #29176); if
                # the writer answers SELECT 1 the connection is already healthy
                # and recreating would needlessly kill that fresh engine. If we
                # do recreate, the entry-snapshot generation lets the wrapper
                # detect a refresh that landed since cycle entry and skip the
                # redundant restart.
                writer: Final = self.writer_db
                if force_recreate is False:
                    try:
                        if await self._writer_is_read_only(writer):
                            verbose_db_logger.warning(
                                "Writer answers the probe but its session is read-only "
                                "(writes fail with SQLSTATE 25006); recreating Prisma client."
                            )
                        else:
                            verbose_db_logger.info(
                                "Writer healthy on probe; skipping recreate (engine "
                                "likely already replaced by a token refresh)."
                            )
                            if isinstance(self.db, RoutingPrismaWrapper):
                                self.db.mark_writer_recovered()
                                await self.db.degrade_reader_unless_healthy()
                            await self._start_engine_watcher()
                            return
                    except Exception as probe_err:
                        verbose_db_logger.warning(
                            "Writer probe failed (%s); recreating Prisma client.",
                            probe_err,
                        )
                # Fresh Prisma client + new engine subprocess. The previous
                # "lightweight" path called `disconnect()` which blocks the
                # event loop on `subprocess.Popen.wait()`; since that call
                # ends up killing the engine anyway, we do it non-blockingly
                # via `_kill_engine_process` inside `recreate_prisma_client`.
                self._cleanup_engine_watcher()
                recreated: Final = await self.db.recreate_prisma_client(db_url, expected_generation=expected_generation)
                await self._start_engine_watcher()
                # Smoke-test the writer specifically; query_raw on the routing
                # wrapper sends to the reader, which would not validate the
                # newly-recreated writer engine. The reader is left to the
                # caller's own retried query, a stronger check than SELECT 1,
                # and a reader that fails to come back sets `_reader_unavailable`
                # so reads fall through to the writer just recreated here.
                await query_raw_rows(self.writer_db, "SELECT 1")
                # A recreate can decline: the optimistic-lock guard no-ops when
                # the writer generation moved since cycle entry, and the routing
                # wrapper then leaves the reader untouched as well. Callers that
                # merely suspect a transport blip are happy either way, but a
                # forced caller asked for this engine to be replaced because its
                # session state is poisoned, and it was not. Do not report that
                # as a success: it would reset the consecutive-failure count and
                # log a repair that never happened.
                if force_recreate is True and recreated is False:
                    raise _ForcedRecreateDeclined(
                        "Forced Prisma recreate declined by the generation guard; "
                        "the engine that failed was not replaced"
                    )

            await asyncio.wait_for(_do_direct_reconnect(), timeout=effective_timeout)

    def _cooldown_applies(self, stale_read_engine: "_StaleReadEngine | None") -> bool:
        """
        Whether the reconnect cooldown should still gate this caller.

        The cooldown collapses a burst of callers onto one recreate, so it
        keeps gating a caller whose named engine has already been replaced:
        that recreate is the one it was waiting for. While that engine is still
        the live one the damage is still being served, so deferring to an
        unrelated reconnect's cooldown would leave it broken until the cooldown
        elapses.

        A named engine always describes the one that served the failing read
        (see `_query_first_with_cached_plan_fallback`), so it is compared
        against `read_db`, identity included: `read_db` can resolve to a
        different wrapper than it did at observation time.

        The waiver is withdrawn once a repair of this same engine has been
        tried and failed. A failed recreate leaves the generation where it was,
        so without this every queued caller would still see its own engine live
        and run its own full recreate serially instead of collapsing onto one
        attempt, which is what the cooldown is for. The record is scoped to the
        engine rather than to a global failure count: an unrelated reconnect
        failing somewhere else says nothing about whether this engine can be
        repaired, and gating on it would suppress the recovery this method
        exists to allow.

        The record is never cleared, and does not need to be. Generations are
        monotonic per wrapper, so once the engine is repaired every later
        caller names a higher one and the entry can never match again. And this
        method is only ever the first half of the gate: the cooldown window
        itself still expires, so an engine that can never be repaired degrades
        to the plain cooldown rather than being suppressed forever.
        """
        if stale_read_engine is None:
            return True
        if self._failed_recreate_generations.get(stale_read_engine.wrapper) == stale_read_engine.generation:
            return True
        return not stale_read_engine.is_still_live(self.read_db)

    async def _attempt_reconnect_inside_lock(
        self,
        force: bool,
        reason: str,
        timeout_seconds: float | None,
        force_recreate: bool = False,
        stale_read_engine: "_StaleReadEngine | None" = None,
    ) -> bool:
        if self._closing:
            return False
        now: Final = time.time()
        if (
            force is False
            and self._cooldown_applies(stale_read_engine)
            and now - self._db_last_reconnect_attempt_ts < self._db_reconnect_cooldown_seconds
        ):
            verbose_db_logger.debug(
                "Skipping DB reconnect attempt inside lock due to cooldown. reason=%s",
                reason,
            )
            return False

        # Escalate to heavy reconnect after consecutive lightweight failures.
        # When the Prisma engine process is alive but not accepting connections
        # (e.g., startup race condition), lightweight reconnects (disconnect +
        # connect) will never succeed. Force a full Prisma client recreation
        # to recover from this state.
        if self._consecutive_reconnect_failures >= self._reconnect_escalation_threshold:
            verbose_db_logger.warning(
                "Escalating to heavy reconnect after %d consecutive failures. reason=%s",
                self._consecutive_reconnect_failures,
                reason,
            )
            self._engine_confirmed_dead = True

        verbose_db_logger.warning("Attempting Prisma DB reconnect. reason=%s", reason)

        reconnect_succeeded = False
        try:
            await self._run_reconnect_cycle(timeout_seconds=timeout_seconds, force_recreate=force_recreate)
            reconnect_succeeded = True
            self._consecutive_reconnect_failures = 0
            verbose_db_logger.info("Prisma DB reconnect succeeded. reason=%s", reason)
        except _ForcedRecreateDeclined as declined:
            # A decline is raised only when the recreate returns False, which
            # happens only at the generation guard, and the generation moves
            # only after a replacement has connected. So a decline is proof
            # that a replacement SUCCEEDED, and zeroing a consecutive-failure
            # count on that proof is right by definition rather than by
            # analogy to what a reported success used to do. Note what it
            # proves is that the WRITER was replaced, not that this caller's
            # engine was repaired: on a read replica the reader can still be
            # poisoned, since the wrapper returns before touching it. Leaving
            # the count at the threshold would let the escalation check above
            # re-arm the dead-engine flag on the very next attempt and send a
            # healthy replacement back down the probe-free heavy path.
            self._consecutive_reconnect_failures = 0
            verbose_db_logger.warning("Prisma DB reconnect declined. reason=%s detail=%s", reason, declined)
        except Exception as reconnect_err:
            self._consecutive_reconnect_failures += 1
            # Remember WHICH engine could not be repaired, so the rest of this
            # caller's burst collapses onto the cooldown instead of each
            # retrying the recreate that just failed. Recorded only for a
            # caller that named a generation: a watchdog or transport-error
            # reconnect failing here is unrelated to any stale read engine and
            # must not suppress its waiver.
            if stale_read_engine is not None:
                # Key off the wrapper the CALLER named, never a freshly resolved
                # `read_db`. A failed reader recreate is itself what marks the
                # reader unavailable, so re-resolving here would file the
                # reader's failure under the writer: the poisoned reader would
                # lose its record and the healthy writer would gain a spurious
                # one, wrong in both directions at once.
                self._failed_recreate_generations = MappingProxyType(
                    {**self._failed_recreate_generations, stale_read_engine.wrapper: stale_read_engine.generation}
                )
            verbose_db_logger.error(
                "Prisma DB reconnect failed (%d consecutive). reason=%s error=%s",
                self._consecutive_reconnect_failures,
                reason,
                reconnect_err,
            )
        finally:
            self._db_last_reconnect_attempt_ts = time.time()

        return reconnect_succeeded

    async def attempt_db_reconnect(
        self,
        reason: str,
        force: bool = False,
        timeout_seconds: float | None = None,
        lock_timeout_seconds: float | None = None,
        force_recreate: bool = False,
        stale_read_engine: "_StaleReadEngine | None" = None,
    ) -> bool:
        """
        Attempt to reconnect the Prisma client in a singleflight manner.

        `force` bypasses the cooldown unconditionally; `force_recreate`
        bypasses the liveness probe that would otherwise skip recreating a
        reachable engine; `stale_read_engine` bypasses the cooldown only while
        the engine that produced the caller's failure is still the live one
        (see `_cooldown_applies`).

        A `force_recreate` caller can also get False for a third reason: the
        generation guard declined because another path had already replaced
        the engine, which is a successful outcome reported as False. Callers
        that branch on the return value (`exception_handler` raises on False,
        `auth_checks` retries only on True) would misread that as a dead end,
        and are safe today only because neither passes `force_recreate`. Do
        not add it to one of them without revisiting how it reads the result.

        Returns:
            bool: True if reconnection succeeded, else False.
        """
        now: Final = time.time()
        if (
            force is False
            and self._cooldown_applies(stale_read_engine)
            and now - self._db_last_reconnect_attempt_ts < self._db_reconnect_cooldown_seconds
        ):
            verbose_db_logger.debug(
                "Skipping DB reconnect attempt due to cooldown. reason=%s",
                reason,
            )
            return False

        if lock_timeout_seconds is None:
            async with self._db_reconnect_lock:
                return await self._attempt_reconnect_inside_lock(
                    force, reason, timeout_seconds, force_recreate, stale_read_engine
                )

        lock_acquired_by_timeout_task = False

        async def _acquire_reconnect_lock() -> bool:
            nonlocal lock_acquired_by_timeout_task
            await self._db_reconnect_lock.acquire()
            lock_acquired_by_timeout_task = True
            return True

        acquire_task: Final = asyncio.create_task(_acquire_reconnect_lock())

        async def _abandon_acquire_task() -> None:
            acquire_task.cancel()
            try:
                await acquire_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

            # Defensive cleanup for timeout/cancel race on Python 3.9-3.11.
            if lock_acquired_by_timeout_task:
                try:
                    self._db_reconnect_lock.release()
                except RuntimeError:
                    pass

        try:
            done, _pending = await asyncio.wait(
                {acquire_task},
                timeout=lock_timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            await asyncio.shield(_abandon_acquire_task())
            raise
        if acquire_task not in done:
            await _abandon_acquire_task()
            verbose_db_logger.debug(
                "Skipping DB reconnect attempt due to lock acquisition timeout. reason=%s timeout=%ss",
                reason,
                lock_timeout_seconds,
            )
            return False

        try:
            acquire_task.result()
        except Exception as lock_acquire_err:
            verbose_db_logger.debug(
                "Skipping DB reconnect attempt due to lock acquisition error. reason=%s error=%s",
                reason,
                lock_acquire_err,
            )
            return False

        try:
            return await self._attempt_reconnect_inside_lock(
                force, reason, timeout_seconds, force_recreate, stale_read_engine
            )
        finally:
            self._db_reconnect_lock.release()

    async def start_db_health_watchdog_task(self) -> None:
        """Start background tasks that monitor DB health:
        - A periodic SELECT 1 probe that triggers reconnect on network/connection failure.
        - A process-level watcher that detects engine death via waitpid thread, pidfd, or os.kill polling.
        """
        if self._closing or self._db_health_watchdog_enabled is not True:
            verbose_db_logger.debug("Prisma DB health watchdog disabled via PRISMA_HEALTH_WATCHDOG_ENABLED")
            return
        if self._db_health_watchdog_task is not None:
            return
        # Let planned writer-engine restarts (IAM token refresh, guarded
        # reconnect) re-arm the watcher on the new PID instead of being
        # mistaken for a crash (issue #29176). Set on the writer wrapper since
        # the watcher tracks the writer engine.
        self.writer_db.on_engine_replaced = self._handle_writer_engine_replaced
        self._db_health_watchdog_task = asyncio.create_task(self._db_health_watchdog_loop())
        verbose_db_logger.info(
            "Started Prisma DB health watchdog (interval=%ss, reconnect_cooldown=%ss, probe_timeout=%ss, reconnect_timeout=%ss)",
            self._db_health_watchdog_interval_seconds,
            self._db_reconnect_cooldown_seconds,
            self._db_health_watchdog_probe_timeout_seconds,
            self._db_watchdog_reconnect_timeout_seconds,
        )
        await self._start_engine_watcher()

    async def stop_db_health_watchdog_task(self) -> None:
        """Stop DB health watchdog task and engine watcher gracefully."""
        self._stop_engine_watcher()
        if self._db_health_watchdog_task is None:
            return
        self._db_health_watchdog_task.cancel()
        try:
            await self._db_health_watchdog_task
        except asyncio.CancelledError:
            pass
        self._db_health_watchdog_task = None
        verbose_db_logger.info("Stopped Prisma DB health watchdog")

    def start_view_setup_task(self) -> None:
        if self._closing or self._view_setup_task is not None:
            return
        self._view_setup_task = asyncio.create_task(self._run_view_setup())

    async def stop_view_setup_task(self) -> None:
        if self._view_setup_task is None:
            return
        self._view_setup_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._view_setup_task
        self._view_setup_task = None

    async def _run_view_setup(
        self,
        poll_interval_seconds: float = _VIEW_SETUP_POLL_INTERVAL_SECONDS,
        deadline_seconds: float = _VIEW_SETUP_DEADLINE_SECONDS,
    ) -> _ViewSetupOutcome:
        deadline: Final = time.monotonic() + deadline_seconds
        while True:
            if (attempt := await self._attempt_view_setup()) == "ready":
                return "ready"
            if time.monotonic() >= deadline:
                self._log_view_setup_timeout(attempt, deadline_seconds)
                return "timed_out"
            await asyncio.sleep(poll_interval_seconds)

    async def _attempt_view_setup(self) -> _ViewSetupAttempt:
        try:
            if not await self._view_setup_gate_table_present():
                verbose_db_logger.debug("Waiting for table %s before creating the spend views", _VIEW_SETUP_GATE_TABLE)
                return "table_missing"
            await self._set_spend_logs_row_count_in_proxy_state()
            await self.check_view_exists()
            return "ready"
        except Exception as e:
            verbose_db_logger.warning("Spend view setup attempt failed, retrying until the schema settles: %s", e)
            return e

    def _log_view_setup_timeout(
        self, last_attempt: Literal["table_missing"] | Exception, deadline_seconds: float
    ) -> None:
        if isinstance(last_attempt, Exception):
            verbose_db_logger.error(
                "Gave up creating the spend views after %ss; the last attempt failed with: %s. "
                "Fix that error and restart the proxy.",
                deadline_seconds,
                last_attempt,
            )
            return
        verbose_db_logger.error(
            "Gave up creating the spend views: table %s did not appear within %ss. "
            "Run the database migrations against this database and restart the proxy.",
            _VIEW_SETUP_GATE_TABLE,
            deadline_seconds,
        )

    async def _view_setup_gate_table_present(self) -> bool:
        rows: Final = _VIEW_SETUP_GATE_PROBE_ROWS.validate_python(
            await query_raw_rows(self.db, "SELECT to_regclass($1) IS NOT NULL AS present", _VIEW_SETUP_GATE_TABLE)
        )
        return rows[0]["present"]

    async def _recover_unavailable_reader(self) -> None:
        if not isinstance(self.db, RoutingPrismaWrapper) or not self.db.reader_unavailable:
            return
        try:
            await asyncio.wait_for(
                self.db.recover_reader(),
                timeout=self._db_watchdog_reconnect_timeout_seconds,
            )
        except asyncio.TimeoutError:
            verbose_db_logger.warning(
                "Reader Prisma client did not recover within %ss; reads stay on the writer.",
                self._db_watchdog_reconnect_timeout_seconds,
            )

    async def _db_health_watchdog_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self._db_health_watchdog_interval_seconds)
                with background_job_span("db_health_watchdog"):
                    await self._db_health_watchdog_iteration()
            except asyncio.CancelledError:
                break

    async def _db_health_watchdog_iteration(self) -> None:
        try:
            async with db_span("db_health_watchdog", None):
                await asyncio.wait_for(
                    query_raw_rows(self.db, "SELECT 1"),
                    timeout=self._db_health_watchdog_probe_timeout_seconds,
                )
            if isinstance(self.db, RoutingPrismaWrapper) and self.db.writer_unavailable:
                await self.attempt_db_reconnect(
                    reason="db_health_watchdog_writer_unavailable",
                    timeout_seconds=self._db_watchdog_reconnect_timeout_seconds,
                )
                return
            await self._recover_unavailable_reader()
            if await asyncio.wait_for(
                self._writer_is_read_only(self.writer_db),
                timeout=self._db_health_watchdog_probe_timeout_seconds,
            ):
                await self.recreate_read_only_writer(
                    reason="db_health_watchdog_writer_read_only",
                    timeout_seconds=self._db_watchdog_reconnect_timeout_seconds,
                )
                return
            self._db_read_only_recreate_streak = 0
            self._db_read_only_recreate_ts = 0.0
        except Exception as e:
            if isinstance(e, asyncio.TimeoutError) or PrismaDBExceptionHandler.is_database_infrastructure_error(e):
                await self.attempt_db_reconnect(
                    reason="db_health_watchdog_connection_error",
                    timeout_seconds=self._db_watchdog_reconnect_timeout_seconds,
                )
            else:
                verbose_db_logger.debug("Prisma DB health watchdog observed non-DB error: %s", e)

    async def recreate_read_only_writer(self, reason: str, timeout_seconds: float | None = None) -> bool:
        """Force-recreate the client behind a writer session that rejects writes
        (SQLSTATE 25006). Each recreate doubles the wait before the next one
        until the watchdog sees a writable session again, so a database that is
        read-only as a whole (replica, failover in progress) does not get its
        engine killed on every watchdog cycle or failed write."""
        backoff_seconds: Final = min(
            self._db_reconnect_cooldown_seconds * (1 << min(self._db_read_only_recreate_streak, 10)),
            _READ_ONLY_RECREATE_BACKOFF_CAP_SECONDS,
        )
        if time.time() - self._db_read_only_recreate_ts < backoff_seconds:
            verbose_db_logger.debug(
                "Writer session still read-only after %s recreate(s); backing off %ss. reason=%s",
                self._db_read_only_recreate_streak,
                backoff_seconds,
                reason,
            )
            return False
        verbose_db_logger.warning(
            "Writer session is read-only (writes fail with SQLSTATE 25006); recreating Prisma client. reason=%s",
            reason,
        )
        self._db_read_only_recreate_ts = time.time()
        self._db_read_only_recreate_streak += 1
        return await self.attempt_db_reconnect(reason=reason, timeout_seconds=timeout_seconds, force_recreate=True)

    async def _writer_is_read_only(self, writer: PrismaWrapper) -> bool:
        """True iff the pooled writer session answers reads but rejects writes (SQLSTATE 25006)."""
        rows: Final = _WRITER_WRITABILITY_PROBE_ROWS.validate_python(
            await query_raw_rows(writer, _WRITER_WRITABILITY_PROBE_SQL)
        )
        return any(row.get("transaction_read_only") == "on" for row in rows)

    def _probe_target_wrapper(self) -> PrismaWrapper:
        """The Prisma wrapper a `SELECT 1` health probe actually reaches.

        `health_check()` issues `query_raw`, which `RoutingPrismaWrapper` sends
        to the reader unless the reader is degraded. The writer's engine state
        therefore says nothing about a probe that failed against the reader, so
        the gate has to follow the same routing rule the probe did.
        """
        if isinstance(self.db, RoutingPrismaWrapper):
            return self.db.writer if self.db.reader_unavailable else self.db.reader
        return self.db

    async def _run_health_probe(self, wrapper: PrismaWrapper) -> object:
        """Issue the `SELECT 1` a health check is made of, against `wrapper`.

        Takes the wrapper rather than re-reading `self.db`, because routing is
        re-resolved on every attribute access: a reader that recovers between
        the caller picking its target and the query going out would send the
        probe to a different engine than the one whose generation the caller is
        about to check, and attribute the failure to the wrong replacement.
        """
        sql_query: Final = "SELECT 1"
        async with db_span("health_check", None):
            response: Final[object] = await query_raw_rows(wrapper, sql_query)
        return response

    async def _probe_answers_now(self, wrapper: PrismaWrapper) -> bool:
        try:
            await self._run_health_probe(wrapper)
        except Exception as probe_error:  # noqa: BLE001  # any failure means the database is not answering
            verbose_db_logger.debug("Prisma health_check() confirmation probe failed: %s", probe_error)
            return False
        return True

    async def _planned_engine_replacement_absorbed(
        self,
        e: Exception,
        wrapper: PrismaWrapper,
        generation_before: int,
    ) -> bool:
        """True iff `e` is a connection-class probe failure that a completed
        planned query-engine replacement explains.

        Planned replacements (RDS IAM token refresh, guarded reconnect) kill the
        running query engine and spawn a new one. A `SELECT 1` probe that races
        that sub-second window fails with a transport error against the engine's
        local HTTP port even though nothing is wrong with the database, and
        reporting it drives a false-positive `db_exceptions` alert on every
        replacement.

        Two things must both hold, because neither is sufficient alone. The
        engine generation must have moved, which says a replacement completed
        rather than merely being attempted: reconnect attempts during a real
        outage hold the same lock for tens of seconds, so gating on an in-flight
        replacement would swallow most of an outage's alerts. And a fresh probe
        must succeed, because `Prisma.connect()` polls the query engine's own
        `/status` endpoint rather than round-tripping to the database, so a
        future engine that binds before it validates its connection pool would
        let the generation advance with the database still unreachable.

        Waiting for an in-flight replacement to settle is what makes the
        generation check meaningful, since the generation has not moved yet at
        the instant the probe fails. The wait is generous against a replacement
        that takes well under a second and short enough that an outage-hung
        reconnect is not waited out; a replacement that has not settled by then
        reports rather than stays silent.
        """
        if not PrismaDBExceptionHandler.is_database_connection_error(e):
            return False
        await wrapper.wait_for_planned_engine_replacement(self.PLANNED_ENGINE_REPLACEMENT_SETTLE_SECONDS)
        if wrapper.engine_generation == generation_before:
            return False
        return await self._probe_answers_now(wrapper)

    async def _report_health_check_failure(
        self,
        e: Exception,
        duration: float,
        traceback_str: str,
        wrapper: PrismaWrapper,
        generation_before: int,
    ) -> None:
        if await self._planned_engine_replacement_absorbed(e, wrapper, generation_before):
            verbose_db_logger.info(
                "Prisma health_check() connection error raced a planned query-engine replacement; "
                "not reporting it as a DB exception: %s",
                e,
            )
            return
        await self.proxy_logging_obj.failure_handler(
            original_exception=e,
            duration=duration,
            call_type="health_check",
            traceback_str=traceback_str,
        )

    @backoff.on_exception(
        backoff.expo,
        Exception,
        max_tries=3,
        max_time=10,
        on_backoff=on_backoff,
    )
    async def health_check(self):
        """
        Health check endpoint for the prisma client
        """
        start_time: Final = time.time()
        probe_wrapper: Final = self._probe_target_wrapper()
        generation_before: Final = probe_wrapper.engine_generation
        try:
            return await self._run_health_probe(probe_wrapper)
        except Exception as e:
            import traceback

            error_msg: Final = f"LiteLLM Prisma Client Exception health_check(): {e}"
            verbose_db_logger.warning(error_msg)
            error_traceback: Final = error_msg + "\n" + traceback.format_exc()
            end_time: Final = time.time()
            _duration: Final = end_time - start_time
            asyncio.create_task(
                self._report_health_check_failure(
                    e=e,
                    duration=_duration,
                    traceback_str=error_traceback,
                    wrapper=probe_wrapper,
                    generation_before=generation_before,
                )
            )
            raise e

    async def _get_spend_logs_row_count(self) -> int:
        """
        Get the row count from LiteLLM_SpendLogs table using PostgreSQL system statistics.
        """

        @backoff.on_exception(
            backoff.expo,
            Exception,
            max_tries=3,
            max_time=10,
            on_backoff=on_backoff,
        )
        async def _fetch_row_count() -> int:
            sql_query: Final = """
            SELECT reltuples::BIGINT
            FROM pg_class
            WHERE oid = '"LiteLLM_SpendLogs"'::regclass;
            """
            result: Final = await self.db.query_raw(query=sql_query)
            return int_of(result[0]["reltuples"])

        try:
            return await _fetch_row_count()
        except Exception as e:
            verbose_db_logger.error("Error getting LiteLLM_SpendLogs row count: %s", e)
            return 0

    @backoff.on_exception(
        backoff.expo,
        Exception,
        max_tries=3,
        max_time=10,
        on_backoff=on_backoff,
    )
    async def _set_spend_logs_row_count_in_proxy_state(self) -> None:
        """
        Set the `LiteLLM_SpendLogs`row count in proxy state.

        This is used later to determine if we should run expensive UI Usage queries.
        """
        from litellm.proxy.proxy_server import proxy_state

        _num_spend_logs_rows: Final = await self._get_spend_logs_row_count()
        proxy_state.set_proxy_state_variable(
            variable_name="spend_logs_row_count",
            value=_num_spend_logs_rows,
        )

    # Health Check Database Methods
    def _validate_response_time(self, response_time_ms: float | None) -> float | None:
        """Validate and clean response time value"""
        if response_time_ms is None:
            return None
        try:
            value: Final = float(response_time_ms)
            return value if math.isfinite(value) else None
        except (ValueError, TypeError):
            verbose_db_logger.warning("Invalid response_time_ms value: %s", response_time_ms)
            return None

    def _clean_details(self, details: Mapping[str, object] | None) -> object:
        """Clean and validate details JSON"""
        if not isinstance(details, dict):
            return None
        try:
            return _DECODED_JSON.validate_python(safe_json_loads(safe_dumps(details)))
        except Exception as e:
            verbose_db_logger.warning("Failed to clean details JSON: %s", e)
            return None

    async def save_health_check_result(
        self,
        model_name: str,
        status: str,
        healthy_count: int = 0,
        unhealthy_count: int = 0,
        error_message: str | None = None,
        response_time_ms: float | None = None,
        details: Mapping[str, object] | None = None,
        checked_by: str | None = None,
        model_id: str | None = None,
    ):
        """Save health check result to database"""
        try:
            # Build base data with required fields
            health_check_data: Final = {
                "model_name": str(model_name),
                "status": str(status),
                "healthy_count": int(healthy_count),
                "unhealthy_count": int(unhealthy_count),
            }

            # Add optional fields using dict comprehension and helper methods
            optional_fields: Final = {
                "error_message": str(error_message)[:500] if error_message else None,
                "response_time_ms": self._validate_response_time(response_time_ms),
                "details": self._clean_details(details),
                "checked_by": str(checked_by) if checked_by else None,
                "model_id": str(model_id) if model_id else None,
            }

            # Add only non-None optional fields
            health_check_data.update({k: v for k, v in optional_fields.items() if v is not None})

            verbose_db_logger.debug("Saving health check data: %s", health_check_data)
            return await HealthCheckRepository(self).table.create(data=health_check_data)

        except Exception as e:
            verbose_db_logger.error("Error saving health check result for model %s: %s", model_name, e)
            return None

    async def get_health_check_history(
        self,
        model_name: str | None = None,
        limit: int = 100,
        offset: int = 0,
        status_filter: str | None = None,
    ) -> "Sequence[prisma_models.LiteLLM_HealthCheckTable]":
        """
        Get health check history with optional filtering
        """
        try:
            where_clause: Final[dict[str, str]] = {}
            if model_name:
                where_clause["model_name"] = model_name
            if status_filter:
                where_clause["status"] = status_filter

            results: Final = await HealthCheckRepository(self).table.find_many(
                where=where_clause,
                order={"checked_at": "desc"},
                take=limit,
                skip=offset,
            )
            return results
        except Exception as e:
            verbose_db_logger.error("Error getting health check history: %s", e)
            return []

    async def get_all_latest_health_checks(self) -> tuple[LatestHealthCheckRow, ...]:
        """Latest health check per (model_id, model_name), deduplicated in Postgres."""
        return await fetch_latest_health_checks(self)

    async def get_latest_health_checks_for_models(self, model_names: Sequence[str]) -> tuple[LatestHealthCheckRow, ...]:
        """Same as ``get_all_latest_health_checks``, bounded to the named models."""
        return await fetch_latest_health_checks_for_models(self, model_names)


### HELPER FUNCTIONS ###


class _JsonDumpableRow(Protocol):
    def model_dump_json(self) -> object: ...


async def cache_user_row(user_id: str, cache: DualCache, db: PrismaClient) -> None:
    """
    Check if a user_id exists in cache,
    if not retrieve it.
    """
    cache_key: Final = f"{user_id}_user_api_key_user_id"
    response: Final = cache.get_cache(key=cache_key)
    if response is None:  # Cache miss
        user_row: Final[object] = await db.get_data(user_id=user_id)
        if user_row is not None:
            print_verbose(f"User Row: {user_row}, type = {type(user_row)}")
            if has_attributes(user_row, _JsonDumpableRow, "model_dump_json") and callable(user_row.model_dump_json):
                cache_value: Final = user_row.model_dump_json()
                cache.set_cache(key=cache_key, value=cache_value, ttl=600)  # store for 10 minutes


_cache_user_row: Final = cache_user_row


def _should_use_smtp_ssl(smtp_port: int) -> bool:
    """
    Port 465 expects an immediate TLS handshake (implicit SSL), so a plain
    smtplib.SMTP connection hangs waiting for an SMTP banner. Use SMTP_SSL
    there, or when SMTP_USE_SSL is explicitly enabled.
    """
    return os.getenv("SMTP_USE_SSL", "False") == "True" or smtp_port == 465


def _create_smtp_connection(smtp_host: str, smtp_port: int, timeout: float) -> smtplib.SMTP:
    if _should_use_smtp_ssl(smtp_port=smtp_port):
        return smtplib.SMTP_SSL(host=smtp_host, port=smtp_port, context=ssl.create_default_context(), timeout=timeout)
    return smtplib.SMTP(host=smtp_host, port=smtp_port, timeout=timeout)


def _send_smtp_message(
    email_message: MIMEMultipart,
    smtp_host: str,
    smtp_port: int,
    smtp_username: str | None,
    smtp_password: str | None,
    sender_email: str,
    receiver_email: str,
    timeout: float,
) -> None:
    using_ssl: Final = _should_use_smtp_ssl(smtp_port=smtp_port)
    with _create_smtp_connection(
        smtp_host=smtp_host,
        smtp_port=smtp_port,
        timeout=timeout,
    ) as server:
        if not using_ssl and os.getenv("SMTP_TLS", "True") != "False":
            server.starttls(context=ssl.create_default_context())

        if smtp_username and smtp_password:
            server.login(
                user=smtp_username,
                password=smtp_password,
            )

        server.send_message(
            msg=email_message,
            from_addr=sender_email,
            to_addrs=receiver_email,
        )


async def send_email(
    receiver_email: str | None = None,
    subject: str | None = None,
    html: str | None = None,
    text: str | None = None,
    message_id: str | None = None,
) -> bool:
    """
    smtp_host,
    smtp_port,
    smtp_username,
    smtp_password,
    sender_name,
    sender_email,
    """
    ## SERVER SETUP ##

    smtp_host: Final = os.getenv("SMTP_HOST")
    smtp_port: Final = int(os.getenv("SMTP_PORT", "587"))  # default to port 587
    smtp_username: Final = os.getenv("SMTP_USERNAME")
    smtp_password: Final = os.getenv("SMTP_PASSWORD")
    sender_email: Final = os.getenv("SMTP_SENDER_EMAIL", None)
    if sender_email is None:
        raise ValueError("Trying to use SMTP, but SMTP_SENDER_EMAIL is not set")
    if receiver_email is None:
        raise ValueError(f"No receiver email provided for SMTP email. {receiver_email}")
    if subject is None:
        raise ValueError(f"No subject provided for SMTP email. {subject}")
    if html is None:
        raise ValueError(f"No HTML body provided for SMTP email. {html}")

    ## EMAIL SETUP ##
    email_message: Final = MIMEMultipart("alternative" if text is not None else "mixed")
    email_message["From"] = sender_email
    email_message["To"] = receiver_email
    email_message["Subject"] = subject
    if message_id is not None:
        email_message["Message-ID"] = message_id
        email_message["Date"] = formatdate(usegmt=True)
    verbose_proxy_logger.debug("sending email from %s to %s", sender_email, receiver_email)

    if smtp_host is None:
        raise ValueError("Trying to use SMTP, but SMTP_HOST is not set")

    # Attach the body to the email
    if text is not None:
        email_message.attach(MIMEText(text, "plain"))
    email_message.attach(MIMEText(html, "html"))

    try:
        smtp_timeout: Final = float(os.getenv("SMTP_TIMEOUT", "30"))
        await asyncio.to_thread(
            _send_smtp_message,
            email_message=email_message,
            smtp_host=smtp_host,
            smtp_port=smtp_port,
            smtp_username=smtp_username,
            smtp_password=smtp_password,
            sender_email=sender_email,
            receiver_email=receiver_email,
            timeout=smtp_timeout,
        )

    except Exception as e:
        verbose_proxy_logger.exception("An error occurred while sending the email:" + str(e))
        return False
    return True


def hash_token(token: str):
    import hashlib

    # Hash the string using SHA-256
    hashed_token: Final = hashlib.sha256(token.encode()).hexdigest()

    return hashed_token


def _is_pbkdf2_row(stored: str) -> bool:
    return re.fullmatch(r"pbkdf2:[A-Za-z0-9+/]{64}", stored) is not None


def hash_password(password: str) -> str:
    """Hash a password using scrypt with a random salt, or PBKDF2 in FIPS mode."""
    import base64
    import hashlib
    import os

    if fips_mode_active():
        fips_salt: Final = ssl.RAND_bytes(16)
        fips_dk: Final = hashlib.pbkdf2_hmac("sha256", password.encode(), fips_salt, iterations=600_000, dklen=32)
        return "pbkdf2:" + base64.b64encode(fips_salt + fips_dk).decode()
    salt: Final = os.urandom(16)
    dk: Final = hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1, dklen=32)
    return "scrypt:" + base64.b64encode(salt + dk).decode()


def verify_password(password: str, stored: str) -> bool:
    """Verify a password against a stored hash. Supports scrypt and SHA256, or only PBKDF2 in FIPS mode."""
    import base64
    import hashlib
    import secrets

    if fips_mode_active():
        if not _is_pbkdf2_row(stored):
            verbose_proxy_logger.error("FIPS mode refuses a non-PBKDF2 password row. Reset it with /user/update.")
            return False
        if len(password) < MIN_ALLOWED_LENGTH:
            return False
        fips_row: Final = base64.b64decode(stored[7:])
        fips_dk: Final = hashlib.pbkdf2_hmac(
            "sha256", password.encode(errors="surrogatepass"), fips_row[:16], iterations=600_000, dklen=32
        )
        return secrets.compare_digest(fips_row[16:], fips_dk)
    if stored.startswith("scrypt:"):
        try:
            raw: Final = base64.b64decode(stored[7:])
            salt, dk = raw[:16], raw[16:]
            dk2: Final = hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1, dklen=32)
            return secrets.compare_digest(dk, dk2)
        except Exception:
            return False
    # SHA256 fallback (not vulnerable to pass-the-hash: checks sha256(input) == stored)
    if len(stored) == 64 and all(c in "0123456789abcdef" for c in stored):
        return secrets.compare_digest(hashlib.sha256(password.encode()).hexdigest().encode(), stored.encode())
    return False


_FIPS_KDF_POOL: Final = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fips-password-kdf")


async def run_off_loop_if_fips(kdf: Callable[..., _T], *args: str) -> _T:
    """Run a password KDF inline, or on the single KDF thread in FIPS mode."""
    if not fips_mode_active():
        return kdf(*args)
    return await asyncio.get_running_loop().run_in_executor(_FIPS_KDF_POOL, kdf, *args)


async def migrate_passwords_to_scrypt_async(prisma_client: "PrismaClient") -> str:
    """
    Migrate plaintext passwords in the DB to scrypt. SHA256 passwords
    are left alone (they migrate on next login via the SHA256 fallback).
    Skips quickly if no plaintext passwords exist.
    """
    if fips_mode_active():
        return "Skipped, FIPS mode has no password migration"
    all_with_pw: Final = await UserRepository(prisma_client).table.find_many(
        where={"password": {"not": None}},
    )

    def _is_sha256_hex(s: str) -> bool:
        return len(s) == 64 and all(c in "0123456789abcdef" for c in s)

    plaintext_users: Final = [
        (u.user_id, u.password)
        for u in all_with_pw
        if u.password
        and not u.password.startswith("scrypt:")
        and not _is_sha256_hex(u.password)
        and not _is_pbkdf2_row(u.password)
    ]
    if not plaintext_users:
        return "No plaintext passwords found"

    for user_id, plaintext_password in plaintext_users:
        await UserRepository(prisma_client).table.update(
            where={"user_id": user_id},
            data={"password": hash_password(plaintext_password)},
        )
    return f"Migrated {len(plaintext_users)} plaintext passwords to scrypt"


def hash_token_if_needed(token: str) -> str:
    """
    Hash the token if it's a string and starts with "sk-"

    Else return the token as is
    """
    if token.startswith("sk-"):
        return hash_token(token=token)
    else:
        return token


_hash_token_if_needed: Final = hash_token_if_needed


async def enqueue_spend_logs(
    prisma_client: PrismaClient,
    logs: Sequence[Mapping[str, object]],
    *,
    at_head: bool = False,
    max_bytes: int = SPEND_LOG_QUEUE_MAX_BYTES,
) -> None:
    """Queue spend logs for the next flush, held under ``SPEND_LOG_QUEUE_MAX_BYTES``.

    ``at_head`` replays a batch the DB refused, so it flushes before the logs
    that piled up during the outage. Past the budget the oldest logs are
    dropped, which keeps a long outage from growing the queue until the pod
    dies.
    """
    if (rust_writer := rust_spend_log_writer(prisma_client)) is not None:
        enqueue_in_rust(rust_writer, logs, at_head=at_head, max_bytes=max_bytes)
        return
    added: Final = sum(spend_log_row_bytes(row) for row in logs)
    async with prisma_client._spend_log_transactions_lock:
        queued: Final[tuple[Mapping[str, object], ...]] = (
            tuple(logs) + tuple(prisma_client.spend_log_transactions)
            if at_head
            else tuple(prisma_client.spend_log_transactions) + tuple(logs)
        )
        kept, kept_bytes = spend_log_queue_within_budget(queued, PrismaClient.spend_log_queue_bytes + added, max_bytes)
        rescued: Final = tuple(
            accounting_only_spend_log(row) for row in queued[: len(queued) - len(kept)] if _carries_a_charge(row)
        )
        prisma_client.spend_log_transactions[:] = (*rescued, *kept)
        PrismaClient.spend_log_queue_bytes = kept_bytes + sum(spend_log_row_bytes(row) for row in rescued)
    if len(kept) < len(queued):
        verbose_proxy_logger.error(
            "Spend tracking - spend log queue is at its %d byte budget; dropped the %d oldest spend logs",
            max_bytes,
            len(queued) - len(kept),
        )


def request_spend_log_flush(prisma_client: PrismaClient) -> None:
    """Wake this client's queue monitor now rather than leaving the rows for its next poll.

    The Responses API hands the client an id it can chain from straight away, and that
    lookup reads the DB, so the row cannot sit in this worker's queue for a poll interval.
    Repeated requests coalesce into the monitor's next pass, so the batching holds.
    A request made before the monitor is running is dropped, and loses nothing: the
    monitor reads the queue on its first pass, before it ever waits on a request.
    """
    flush_requested: Final = prisma_client.spend_log_flush_requested
    if flush_requested is not None:
        flush_requested.set()


async def _wait_for_spend_log_flush_request(flush_requested: asyncio.Event, interval: float) -> bool:
    """Wait out ``interval``, returning early and True when a flush was requested."""
    try:
        await asyncio.wait_for(flush_requested.wait(), timeout=interval)
    except asyncio.TimeoutError:
        return False
    flush_requested.clear()
    return True


async def dequeue_spend_logs(prisma_client: PrismaClient, limit: int) -> list[dict[str, object]]:
    """Take up to ``limit`` of the oldest queued spend logs off the queue.

    Every enqueue and dequeue goes through this pair so the byte total the
    queue is bounded by stays in step with what the queue actually holds.
    """
    if (rust_writer := rust_spend_log_writer(prisma_client)) is not None:
        return dequeue_from_rust(rust_writer, limit)
    async with prisma_client._spend_log_transactions_lock:
        popped: Final = prisma_client.spend_log_transactions[:limit]
        prisma_client.spend_log_transactions[:] = prisma_client.spend_log_transactions[limit:]
        PrismaClient.spend_log_queue_bytes = max(
            0, PrismaClient.spend_log_queue_bytes - sum(spend_log_row_bytes(row) for row in popped)
        )
    return popped


class ProxyUpdateSpend:
    @staticmethod
    async def update_end_user_spend(
        n_retry_times: int,
        prisma_client: PrismaClient,
        proxy_logging_obj: ProxyLogging,
        end_user_list_transactions: dict[str, float],
        outer_transaction: _EndUserSpendTransaction | None = None,
    ):
        for i in range(n_retry_times + 1):
            start_time = time.time()
            try:
                async with (
                    db_span("update_end_user_spend", "LiteLLM_EndUserTable"),
                    (
                        contextlib.nullcontext(outer_transaction)
                        if outer_transaction is not None
                        else _end_user_spend_transaction(prisma_client.db, timedelta(seconds=60))
                    ) as transaction,
                ):
                    batcher: _EndUserSpendBatch
                    async with transaction.batch_() as batcher:
                        # Sort by end_user_id for consistent lock ordering across pods to prevent deadlocks.
                        for end_user_id, response_cost in sorted(end_user_list_transactions.items()):
                            if litellm.max_end_user_budget is not None:
                                pass
                            batcher.litellm_endusertable.upsert(
                                where={"user_id": end_user_id},
                                data={
                                    "create": {
                                        "user_id": end_user_id,
                                        "spend": response_cost,
                                        "blocked": False,
                                    },
                                    "update": {"spend": {"increment": response_cost}},
                                },
                            )

                break
            except Exception as e:
                if outer_transaction is not None:
                    raise
                await DBSpendUpdateWriter.handle_spend_update_failure(
                    e=e,
                    attempt=i,
                    n_retry_times=n_retry_times,
                    start_time=start_time,
                    proxy_logging_obj=proxy_logging_obj,
                )

    @staticmethod
    async def update_spend_logs(
        n_retry_times: int,
        prisma_client: PrismaClient,
        db_writer_client: AsyncHTTPHandler | None,
        proxy_logging_obj: ProxyLogging,
        logs_to_process: Sequence[Mapping[str, object]] | None = None,
    ):
        BATCH_SIZE: Final = 1000  # Preferred size of each batch to write to the database
        MAX_LOGS_PER_INTERVAL: Final = 10000  # Maximum number of logs to flush in a single interval
        popped_batch = False
        if logs_to_process is None:
            logs_to_process = await dequeue_spend_logs(prisma_client, MAX_LOGS_PER_INTERVAL)
            popped_batch = True
        if len(logs_to_process) > 0:
            verbose_db_logger.info(
                "Spend tracking - processing %d spend logs for DB write",
                len(logs_to_process),
            )
        from litellm.proxy.spend_tracking.spend_tracking_utils import (
            configured_spend_logs_metadata_fields,
            spend_log_row_with_retained_metadata,
        )

        retention: Final = configured_spend_logs_metadata_fields()
        rows_to_write: Final = [spend_log_row_with_retained_metadata(row, retention) for row in logs_to_process]
        start_time: Final = time.time()
        try:
            for i in range(n_retry_times + 1):
                try:
                    base_url = os.getenv("SPEND_LOGS_URL", None)
                    await _commit_export_accounting(
                        prisma_client, rows_to_write, base_url if db_writer_client is not None else None
                    )
                    if (
                        base_url is not None
                        and db_writer_client is not None
                        and any(row.get("accounting_log_disabled") is not True for row in rows_to_write)
                    ):
                        if not base_url.endswith("/"):
                            base_url += "/"
                        verbose_db_logger.debug("base_url: %s", base_url)
                        json_data = json.dumps(_spend_log_export_rows(rows_to_write))
                        response = await db_writer_client.post(
                            url=base_url + "spend/update",
                            data=json_data,
                            headers={"Content-Type": "application/json"},
                        )
                        del json_data
                        if response.status_code == 200:
                            # Items already removed from queue at start of function
                            pass
                    else:
                        for j in range(0, len(rows_to_write), BATCH_SIZE):
                            batch = rows_to_write[j : j + BATCH_SIZE]
                            batch_with_dates = [
                                prisma_client.jsonify_object(conform_spend_log_columns(entry)) for entry in batch
                            ]
                            isolation_budget = MAX_SPEND_LOG_ISOLATION_FAILURES_PER_BATCH
                            for statement_rows in spend_log_write_batches(
                                batch_with_dates,
                                SPEND_LOG_WRITE_BATCH_MAX_BYTES,
                                SPEND_LOG_WRITE_BATCH_MAX_ROWS,
                            ):
                                async with db_span("insert_spend_logs", "LiteLLM_SpendLogs"):
                                    isolation_budget = await _create_spend_logs_with_poison_isolation(
                                        SpendLogsRepository(prisma_client),
                                        statement_rows,
                                        isolation_budget,
                                    )
                            verbose_db_logger.debug("Flushed %s logs to the DB.", len(batch))
                            # Explicitly clear batch memory
                            del batch, batch_with_dates

                        # Items already removed from queue at start of function
                        async with prisma_client._spend_log_transactions_lock:
                            remaining_count = len(prisma_client.spend_log_transactions)
                        verbose_db_logger.debug(
                            "%s logs processed. Remaining in queue: %s", len(logs_to_process), remaining_count
                        )
                    break
                except Exception as e:
                    if not _is_transient_spend_log_write_error(e):
                        if PrismaDBExceptionHandler.is_prisma_error(e):
                            await requeue_spend_logs(prisma_client, proxy_logging_obj, logs_to_process)
                            verbose_db_logger.warning(
                                "Spend tracking - DB error writing spend logs, requeued %d rows for the next flush. error=%s",
                                len(logs_to_process),
                                str(e),
                            )
                        raise
                    verbose_db_logger.warning(
                        "Spend tracking - transient DB error writing spend logs, retry %d/%d. logs_count=%d, error=%s",
                        i + 1,
                        n_retry_times,
                        len(logs_to_process),
                        str(e),
                    )
                    if i >= n_retry_times:
                        await requeue_spend_logs(prisma_client, proxy_logging_obj, logs_to_process)
                        raise
                    await asyncio.sleep(1 << i)
        except Exception as e:
            raise_failed_update_spend_exception(e=e, start_time=start_time, proxy_logging_obj=proxy_logging_obj)
        finally:
            # Clean up logs_to_process only if we popped it (caller-owned otherwise)
            if popped_batch:
                del logs_to_process

    @staticmethod
    def disable_spend_updates() -> bool:
        """
        returns True if should not update spend in db
        Skips writing spend logs and updates to key, team, user spend to DB
        """
        from litellm.proxy.proxy_server import general_settings

        if general_settings.get("disable_spend_updates") is True:
            return True
        return False


def _spend_log_export_rows(rows: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    return tuple(
        {
            key: value
            for key, value in row.items()
            if key not in {"accounting_payload", "accounting_log_disabled", "accounting_delivery_id"}
        }
        for row in rows
        if row.get("accounting_log_disabled") is not True
    )


async def _commit_export_accounting(
    prisma_client: PrismaClient, rows: Sequence[Mapping[str, object]], base_url: str | None
) -> None:
    if base_url is None:
        return
    await SpendLogsRepository(prisma_client).insert_with_deliveries(
        tuple(row for row in rows if "accounting_payload" in row), write_spend_logs=False
    )


async def commit_tool_discoveries(prisma_client: PrismaClient, proxy_logging_obj: ProxyLogging) -> None:
    """Scheduler job writing discovered tools to LiteLLM_ToolTable, on its own lock, next to update_spend."""
    writer: Final = proxy_logging_obj.db_spend_update_writer
    await tool_registry_writer.commit_tool_discoveries(
        prisma_client=prisma_client,
        tool_discovery_queue=writer.tool_discovery_queue,
        redis_update_buffer=writer.redis_update_buffer,
        pod_lock_manager=writer.pod_lock_manager,
        use_redis_buffer=RedisUpdateBuffer.should_commit_spend_updates_to_redis(),
    )


async def update_spend(
    prisma_client: PrismaClient,
    db_writer_client: AsyncHTTPHandler | None,
    proxy_logging_obj: ProxyLogging,
):
    """
    Batch write updates to db.

    Triggered every minute.

    NOTE: This job now skips tag spend updates, which are handled by a separate
    scheduler job (update_daily_tag_spend) at a longer interval to reduce contention.

    Requires:
    user_id_list: dict,
    keys_list: list,
    team_list: list,
    spend_logs: list,
    """
    n_retry_times: Final = 3
    await proxy_logging_obj.db_spend_update_writer.db_update_spend_transaction_handler(
        prisma_client=prisma_client,
        n_retry_times=n_retry_times,
        proxy_logging_obj=proxy_logging_obj,
    )

    ### UPDATE SPEND LOGS ###
    await recover_parked_spend_logs(prisma_client, proxy_logging_obj)
    # Check queue size with lock protection
    queue_size: Final = await _total_queued_spend_transactions(prisma_client)
    verbose_db_logger.debug("Spend Logs transactions: %s", queue_size)

    # Process spend log transactions when called directly.
    # This keeps backwards compatibility with the old behavior.
    # See update_spend_logs_job and _monitor_spend_logs_queue for the new behavior.
    # Safe to keep: under high concurrency this can take up to ~30s to run,
    # so it's unlikely to overlap with monitor_spend_logs_queue.
    if queue_size > 0:
        await update_spend_logs_job(
            prisma_client=prisma_client,
            db_writer_client=db_writer_client,
            proxy_logging_obj=proxy_logging_obj,
        )


async def _park_spend_logs_in_redis(proxy_logging_obj: ProxyLogging, rows: Sequence[Mapping[str, object]]) -> bool:
    try:
        return await proxy_logging_obj.db_spend_update_writer.redis_update_buffer.store_spend_logs_in_redis(rows)
    except Exception as e:  # noqa: BLE001  # a Redis fault falls back to the in-memory queue, never loses the rows
        verbose_db_logger.warning("Spend tracking - could not park spend logs in Redis, keeping them in memory: %s", e)
        return False


async def requeue_spend_logs(
    prisma_client: PrismaClient,
    proxy_logging_obj: ProxyLogging,
    rows: Sequence[Mapping[str, object]],
) -> None:
    """Park rows from a failed or cancelled write in Redis, falling back to the head of the in-memory queue."""
    if await _park_spend_logs_in_redis(proxy_logging_obj, rows):
        return
    await enqueue_spend_logs(prisma_client, rows, at_head=True)


async def recover_parked_spend_logs(
    prisma_client: PrismaClient,
    proxy_logging_obj: ProxyLogging,
    limit: int = REDIS_SPEND_LOGS_BUFFER_DEQUEUE_COUNT,
) -> int:
    """Move spend-log rows parked in Redis back to the head of the in-memory queue for the next write."""
    try:
        rows: Final = (
            await proxy_logging_obj.db_spend_update_writer.redis_update_buffer.get_spend_logs_from_redis_buffer(limit)
        )
    except Exception as e:  # noqa: BLE001  # Redis being down must not stop the regular in-memory flush
        verbose_db_logger.warning("Spend tracking - could not read parked spend logs from Redis: %s", e)
        return 0
    if len(rows) == 0:
        return 0
    try:
        await enqueue_spend_logs(prisma_client, rows, at_head=True)
    except BaseException:
        await _park_spend_logs_in_redis(proxy_logging_obj, rows)
        raise
    verbose_db_logger.info("Spend tracking - recovered %d parked spend log rows from Redis", len(rows))
    return len(rows)


async def _total_queued_spend_transactions(prisma_client: PrismaClient) -> int:
    """Pending entries across every request-time spend queue, sized under each queue's
    lock. Every drain trigger reads this one owner, so a queue added later joins the
    direct path, the batch job's emptiness check and the monitor at once."""
    async with prisma_client._spend_log_transactions_lock:
        spend_queue_size: Final = len(prisma_client.spend_log_transactions)
    async with prisma_client._tool_usage_transactions_lock:
        tool_queue_size: Final = len(prisma_client.tool_usage_transactions)
    async with prisma_client._model_usage_transactions_lock:
        model_usage_queue_size: Final = len(prisma_client.model_usage_transactions)
    async with prisma_client._autorouter_turn_transactions_lock:
        autorouter_queue_size: Final = len(prisma_client.autorouter_turn_transactions)
    from litellm.proxy.db.shadow_eval_funnel import pending_shadow_eval_funnel_events

    async with prisma_client.baseline_accounting_lock:
        baseline_queue_size: Final = len(prisma_client.baseline_accounting_transactions)
    return (
        spend_queue_size
        + rust_spend_log_queue_size(prisma_client)
        + tool_queue_size
        + model_usage_queue_size
        + autorouter_queue_size
        + baseline_queue_size
        + pending_shadow_eval_funnel_events()
    )


async def update_daily_tag_spend(
    prisma_client: PrismaClient,
    proxy_logging_obj: ProxyLogging,
):
    """
    Separate scheduler job to commit daily tag spend updates.

    Runs at a longer interval (2.3x default) than the main update_spend job
    to reduce query contention for DailyTagSpend table.

    This is called by a dedicated scheduler job and does NOT process:
    - Regular spend updates (user, key, team, org)
    - End-user spend
    - Agent spend
    - Spend logs

    Only processes tag spend transactions from the daily_tag_spend_update_queue.

    Args:
        prisma_client: PrismaClient instance
        proxy_logging_obj: ProxyLogging instance for error handling
    """
    n_retry_times: Final = 3
    try:
        if proxy_logging_obj.db_spend_update_writer.redis_update_buffer.should_commit_spend_updates_to_redis():
            await proxy_logging_obj.db_spend_update_writer.commit_daily_tag_spend_to_db_with_redis(
                prisma_client=prisma_client,
                n_retry_times=n_retry_times,
                proxy_logging_obj=proxy_logging_obj,
            )
        else:
            await proxy_logging_obj.db_spend_update_writer.commit_daily_tag_spend_to_db(
                prisma_client=prisma_client,
                n_retry_times=n_retry_times,
                proxy_logging_obj=proxy_logging_obj,
            )
    except Exception as e:
        # NOTE: keep this as a plain ``error`` (no traceback) to match the
        # historical behavior of this site. ``spend_log_error`` would attach
        # the active exception's traceback whenever the suppression env var
        # is unset, which would be a regression for operators who never saw
        # one here before.
        verbose_db_logger.error("Error updating daily tag spend: %s", e)


def _rollup_batch_never_applied(e: Exception) -> bool:
    """True when a drained rollup batch provably never reached its rows: Postgres had no
    connection for it (53300), was unreachable or refusing connections (P1001, 57P03), or
    cancelled it under ``lock_timeout`` before it took the row lock (55P03). In each case
    re-sending the batch cannot double-count, so it is requeued."""
    return (
        PrismaDBExceptionHandler.is_database_capacity_error(e)
        or db_write_never_sent(e)
        or PrismaDBExceptionHandler.is_lock_timeout_error(e)
    )


def _rollup_failure_stops_job(e: Exception) -> bool:
    """True when the database cannot take any write, so the job stops instead of draining
    the queues after this one into the same failure."""
    return PrismaDBExceptionHandler.is_database_capacity_error(e) or db_write_never_sent(e)


async def update_spend_logs_job(
    prisma_client: PrismaClient,
    db_writer_client: AsyncHTTPHandler | None,
    proxy_logging_obj: ProxyLogging,
):
    """
    Job to process spend_log_transactions queue.

    This job is triggered based on queue size rather than time.
    Pops the batch once, writes spend logs, then runs guardrail usage tracking.
    """
    from litellm.proxy.db.baseline_accounting import flush_baseline_accounting

    with background_job_span("flush_spend_logs"):
        if await _total_queued_spend_transactions(prisma_client) == 0:
            await flush_baseline_accounting(prisma_client)
            return
        async with prisma_client.spend_log_write_lock:
            await _run_spend_logs_job(prisma_client, db_writer_client, proxy_logging_obj)


async def _write_spend_logs_in_python(
    prisma_client: PrismaClient,
    db_writer_client: AsyncHTTPHandler | None,
    proxy_logging_obj: ProxyLogging,
    max_logs: int,
) -> None:
    n_retry_times: Final = 3

    logs_to_process: Final = _spend_logs_allowed_at_flush(await dequeue_spend_logs(prisma_client, max_logs))

    try:
        await ProxyUpdateSpend.update_spend_logs(
            n_retry_times=n_retry_times,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
            db_writer_client=db_writer_client,
            logs_to_process=logs_to_process,
        )
    except asyncio.CancelledError:
        await requeue_spend_logs(prisma_client, proxy_logging_obj, logs_to_process)
        verbose_db_logger.warning(
            "Spend tracking - spend log write cancelled, requeued %d rows for the next flush",
            len(logs_to_process),
        )
        raise

    # Guardrail/policy usage tracking (same batch, outside spend-logs update)
    try:
        from litellm.proxy.guardrails.usage_tracking import (
            process_spend_logs_guardrail_usage,
        )

        await process_spend_logs_guardrail_usage(
            prisma_client=prisma_client,
            logs_to_process=logs_to_process,
        )
    except Exception as guardrail_tracking_err:
        verbose_db_logger.warning(
            "Spend tracking - guardrail usage tracking failed (non-fatal): %s",
            guardrail_tracking_err,
        )


async def _run_spend_logs_job(
    prisma_client: PrismaClient,
    db_writer_client: AsyncHTTPHandler | None,
    proxy_logging_obj: ProxyLogging,
) -> None:
    from litellm.proxy.db.baseline_accounting import flush_baseline_accounting

    MAX_LOGS_PER_INTERVAL: Final = 10000

    if (rust_writer := rust_spend_log_writer(prisma_client)) is not None:
        await flush_in_rust(rust_writer, prisma_client, proxy_logging_obj, MAX_LOGS_PER_INTERVAL)
    else:
        await _write_spend_logs_in_python(prisma_client, db_writer_client, proxy_logging_obj, MAX_LOGS_PER_INTERVAL)

    # Tool usage tracking: drain the request-time queue into the tool index and the
    # LiteLLM_DailyToolSpend rollup. A batch Postgres had no connection for, or whose
    # rollup statement was cancelled by lock_timeout, never applied, so it is requeued;
    # any other failure is dropped because a replay could double-count the rollup. Only
    # a full server (53300) stops the job: a timed-out row belongs to this rollup alone,
    # the writers below have their own rows and keep flushing.
    async with prisma_client._tool_usage_transactions_lock:
        tool_usage_to_process: Final = prisma_client.tool_usage_transactions[:MAX_LOGS_PER_INTERVAL]
        prisma_client.tool_usage_transactions = prisma_client.tool_usage_transactions[len(tool_usage_to_process) :]
    try:
        from litellm.proxy.db.spend_log_tool_index import flush_tool_usage_transactions

        await flush_tool_usage_transactions(
            prisma_client=prisma_client,
            transactions=tool_usage_to_process,
        )
    except Exception as tool_tracking_err:
        if _rollup_batch_never_applied(tool_tracking_err):
            async with prisma_client._tool_usage_transactions_lock:
                prisma_client.tool_usage_transactions = [
                    *tool_usage_to_process,
                    *prisma_client.tool_usage_transactions,
                ]
            verbose_db_logger.warning(
                "Spend tracking - database unavailable or rollup row lock timed out during tool usage "
                "flush, requeued %s tool usage transactions for the next flush: %s",
                len(tool_usage_to_process),
                tool_tracking_err,
            )
            if _rollup_failure_stops_job(tool_tracking_err):
                raise
        else:
            verbose_db_logger.error(
                "Spend tracking - tool usage flush failed; %s tool usage transactions dropped: %s",
                len(tool_usage_to_process),
                tool_tracking_err,
            )

    # Model usage rollup: same requeue and stop rules as the tool rollup above
    async with prisma_client._model_usage_transactions_lock:
        model_usage_to_process: Final = prisma_client.model_usage_transactions
        prisma_client.model_usage_transactions = []
    try:
        from litellm.proxy.db.model_usage_rollup import flush_model_usage_transactions

        await flush_model_usage_transactions(prisma_client=prisma_client, transactions=model_usage_to_process)
    except Exception as model_usage_err:
        if _rollup_batch_never_applied(model_usage_err):
            async with (
                prisma_client._model_usage_transactions_lock  # pyright: ignore[reportPrivateUsage]  # needed to requeue
            ):
                prisma_client.model_usage_transactions = [
                    *model_usage_to_process,
                    *prisma_client.model_usage_transactions,
                ]
            verbose_db_logger.warning(
                "Spend tracking - database unavailable or rollup row lock timed out during model usage "
                "flush, requeued %s model usage transactions for the next flush: %s",
                len(model_usage_to_process),
                model_usage_err,
            )
            if _rollup_failure_stops_job(model_usage_err):
                raise
        else:
            verbose_db_logger.error(
                "Spend tracking - model usage flush failed; %s model usage transactions dropped: %s",
                len(model_usage_to_process),
                model_usage_err,
            )

    await flush_baseline_accounting(prisma_client)

    autorouter_queue_lock: Final = prisma_client._autorouter_turn_transactions_lock
    async with autorouter_queue_lock:
        autorouter_turns_to_process: Final = prisma_client.autorouter_turn_transactions[:MAX_LOGS_PER_INTERVAL]
        remaining_autorouter_turns: Final = prisma_client.autorouter_turn_transactions[
            len(autorouter_turns_to_process) :
        ]
        prisma_client.autorouter_turn_transactions = remaining_autorouter_turns  # rebind-ok: drain under lock
    unwritten_autorouter_turns: Final = await _flush_autorouter_turns(prisma_client, autorouter_turns_to_process)
    if unwritten_autorouter_turns is not None:
        async with autorouter_queue_lock:
            prisma_client.autorouter_turn_transactions = [  # rebind-ok: requeue under lock
                *unwritten_autorouter_turns.turns,
                *prisma_client.autorouter_turn_transactions,
            ]
        verbose_db_logger.warning(
            "Spend tracking - database unavailable during auto-router session rollup flush, "
            "requeued %s unwritten turn transactions for the next flush: %s",
            len(unwritten_autorouter_turns.turns),
            unwritten_autorouter_turns.error,
        )
        raise unwritten_autorouter_turns.error

    try:
        from litellm.proxy.db.shadow_eval_funnel import flush_shadow_eval_funnel

        await flush_shadow_eval_funnel(prisma_client)
    except Exception as funnel_err:  # noqa: BLE001  # a drain bug must not abort the spend job
        verbose_db_logger.error("Spend tracking - shadow eval funnel drain failed: %s", funnel_err)


async def _flush_autorouter_turns(
    prisma_client: PrismaClient, turns: "Sequence[AutoRouterTurnTransaction]"
) -> "UnwrittenTurns | None":
    from litellm.proxy.db.autorouter_session_rollup import flush_autorouter_turn_transactions

    try:
        return await flush_autorouter_turn_transactions(prisma_client=prisma_client, transactions=turns)
    except Exception as autorouter_tracking_err:  # noqa: BLE001  # a drain bug must not abort the spend job
        verbose_db_logger.error(
            "Spend tracking - auto-router session rollup drain failed; %s turn transactions dropped: %s",
            len(turns),
            autorouter_tracking_err,
        )
        return None


MAX_SPEND_LOG_DRAIN_ITERATIONS: Final = 20


async def drain_spend_logs_queue(
    prisma_client: PrismaClient,
    db_writer_client: "AsyncHTTPHandler | None",
    proxy_logging_obj: ProxyLogging,
) -> None:
    monitor_task: Final = prisma_client.spend_logs_queue_monitor_task
    if monitor_task is not None:
        monitor_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await monitor_task
        prisma_client.spend_logs_queue_monitor_task = None  # rebind-ok: the client owns its monitor handle
    if (rust_writer := rust_spend_log_writer(prisma_client)) is not None:
        await rust_writer.wait_idle()

    async with prisma_client.spend_log_write_lock:
        try:
            await _drain_spend_logs_queue_to_db(prisma_client, db_writer_client, proxy_logging_obj)
        finally:
            await _park_remaining_spend_logs(prisma_client, proxy_logging_obj)


async def _drain_spend_logs_queue_to_db(
    prisma_client: PrismaClient,
    db_writer_client: "AsyncHTTPHandler | None",
    proxy_logging_obj: ProxyLogging,
) -> None:
    for _ in range(MAX_SPEND_LOG_DRAIN_ITERATIONS):
        if await _total_queued_spend_transactions(prisma_client) == 0:
            return
        await _run_spend_logs_job(prisma_client, db_writer_client, proxy_logging_obj)

    remaining: Final = await _total_queued_spend_transactions(prisma_client)
    if remaining > 0:
        spend_db_error(
            "Spend tracking - %d spend log rows still queued after %d drain passes",
            remaining,
            MAX_SPEND_LOG_DRAIN_ITERATIONS,
        )


async def _park_remaining_spend_logs(prisma_client: PrismaClient, proxy_logging_obj: ProxyLogging) -> None:
    rows: Final = await dequeue_spend_logs(prisma_client, sys.maxsize)
    if len(rows) == 0 or await _park_spend_logs_in_redis(proxy_logging_obj, rows):
        return
    await enqueue_spend_logs(prisma_client, rows, at_head=True)
    spend_db_error(
        "Spend tracking - %d spend log rows could not be written or parked in Redis and will be lost on exit",
        len(rows),
    )


async def monitor_spend_logs_queue(
    prisma_client: PrismaClient,
    db_writer_client: AsyncHTTPHandler | None,
    proxy_logging_obj: ProxyLogging,
) -> Never:
    """
    Background task that monitors the spend_log_transactions queue size
    and triggers processing when the threshold is reached.

    Args:
        prisma_client: Prisma client instance
        db_writer_client: Optional HTTP handler for external spend logs endpoint
        proxy_logging_obj: Proxy logging object
    """
    from litellm.constants import (
        SPEND_LOG_QUEUE_MAX_BACKOFF_SECONDS,
        SPEND_LOG_QUEUE_POLL_INTERVAL,
        SPEND_LOG_QUEUE_SIZE_THRESHOLD,
    )

    threshold: Final = SPEND_LOG_QUEUE_SIZE_THRESHOLD
    base_interval: Final = SPEND_LOG_QUEUE_POLL_INTERVAL
    max_backoff: Final = SPEND_LOG_QUEUE_MAX_BACKOFF_SECONDS
    backoff_multiplier: Final = 1.5  # Exponential backoff multiplier
    current_interval = base_interval
    flush_requested: Final = asyncio.Event()
    prisma_client.spend_log_flush_requested = flush_requested  # rebind-ok: the client owns its monitor's flush signal

    verbose_db_logger.info(
        "Starting spend logs queue monitor (threshold: %s, poll_interval: %ss)", threshold, base_interval
    )

    while True:
        try:
            await recover_parked_spend_logs(prisma_client, proxy_logging_obj)
            # Check queue sizes with lock protection; the tool usage queue keeps
            # the monitor firing when a prior failed run left it nonempty.
            queue_size = await _total_queued_spend_transactions(prisma_client)

            if queue_size > 0:
                if queue_size >= threshold:
                    verbose_db_logger.debug(
                        "Spend logs queue size (%s) reached threshold (%s), triggering processing",
                        queue_size,
                        threshold,
                    )
                    # Reset to base interval when threshold is reached
                    current_interval = base_interval
                else:
                    verbose_db_logger.debug(
                        "Spend logs queue size (%s) below threshold (%s), processing with backoff",
                        queue_size,
                        threshold,
                    )
                    # Exponential backoff when below threshold but still processing
                    current_interval = min(current_interval * backoff_multiplier, max_backoff)

                await update_spend_logs_job(
                    prisma_client=prisma_client,
                    db_writer_client=db_writer_client,
                    proxy_logging_obj=proxy_logging_obj,
                )
            else:
                from litellm.proxy.db.baseline_accounting import flush_baseline_accounting

                await flush_baseline_accounting(prisma_client)
                current_interval = min(current_interval * backoff_multiplier, max_backoff)

            if await _wait_for_spend_log_flush_request(flush_requested, current_interval):
                current_interval = base_interval
        except Exception as e:
            spend_db_error("Error in spend logs queue monitor: %s", str(e), exc=e)
            # Continue monitoring even if there's an error, with exponential backoff
            current_interval = min(current_interval * backoff_multiplier, max_backoff)
            await asyncio.sleep(current_interval)


_monitor_spend_logs_queue: Final = monitor_spend_logs_queue


MAX_SPEND_LOG_ISOLATION_FAILURES_PER_BATCH: Final = 256


def _is_transient_spend_log_write_error(e: Exception) -> bool:
    return (
        PrismaDBExceptionHandler.is_database_transport_error(e)
        or PrismaDBExceptionHandler.is_prisma_engine_internal_error(e)
        or PrismaDBExceptionHandler.is_database_lifecycle_error(e)
        or PrismaDBExceptionHandler.is_deadlock_error(e)
    )


_ACCOUNTING_ONLY_KEYS: Final = frozenset({"request_id", "call_type", "accounting_payload", "accounting_delivery_id"})


def _carries_a_charge(row: Mapping[str, object]) -> bool:
    return "accounting_payload" in row


def accounting_only_spend_log(row: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **{key: value for key, value in row.items() if key in _ACCOUNTING_ONLY_KEYS},
        "accounting_log_disabled": True,
    }


def _spend_logs_allowed_at_flush(rows: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
    from litellm.proxy.proxy_server import current_general_settings, disable_spend_logs

    disable_error_logs: Final = current_general_settings().get("disable_error_logs") is True
    if not disable_spend_logs and not disable_error_logs:
        return rows

    def row_for_flush(row: Mapping[str, object]) -> Mapping[str, object] | None:
        if not (disable_spend_logs or row.get("status") == "failure"):
            return row
        if _carries_a_charge(row):
            return accounting_only_spend_log(row)
        return legacy_cost_receipt(row) if _is_settle_once_cost_row(row) else None

    return tuple(allowed for row in rows if (allowed := row_for_flush(row)) is not None)


async def _keep_charges_of_dropped_logs(repo: SpendLogsRepository, rows: Sequence[Mapping[str, object]]) -> None:
    charged: Final = tuple(accounting_only_spend_log(row) for row in rows if _carries_a_charge(row))
    if not charged:
        return
    try:
        await repo.insert_with_deliveries(charged)
    except Exception as e:  # noqa: BLE001  # the request log is already lost; keep the flush going for other rows
        if not (
            PrismaDBExceptionHandler.is_rejected_row_error(e)
            or isinstance(e, (UnicodeEncodeError, RejectedSpendLogRow))
        ):
            raise
        spend_db_error(
            "Spend tracking - could not keep the charges of %d dropped spend log rows. error=%s",
            len(charged),
            str(e),
            exc=e,
        )


async def _create_spend_logs_with_poison_isolation(
    repo: SpendLogsRepository,
    rows: Sequence[Mapping[str, object]],
    failure_budget: int,
) -> int:
    """Write spend-log rows, isolating any row Postgres rejects on its data.

    ``create_many`` writes the whole batch in a single statement, so one row
    carrying bytes Postgres refuses (a residual NUL byte is the canonical case)
    fails the entire insert and drops every good row alongside it. On a genuine
    data-layer rejection the batch is bisected so the good rows still persist
    and only the offending row is dropped and logged. Transport failures,
    including the "can't reach database server" outage that prisma mislabels as
    a ``DataError``, are re-raised unchanged so the caller's connection-retry
    path still runs.

    ``failure_budget`` caps the *failed* inserts the isolation may issue, which
    is the work an authenticated caller flooding poisoned rows can amplify. The
    one insert a statement needs when nothing is poisoned is not charged, so a
    caller can thread a single budget through every statement of a flush and
    bound the whole flush's failed inserts and log lines by the initial value,
    without a large healthy flush ever running out and losing rows. When the
    budget is spent the still-failing remainder is dropped wholesale (the
    pre-existing drop-the-batch behavior) under one log line, and a statement
    reached afterwards is still attempted, so clean rows behind a poison flood
    persist. Returns the budget left after this subtree.
    """
    try:
        await repo.insert_with_deliveries(rows)
        return failure_budget
    except Exception as e:
        if not (
            PrismaDBExceptionHandler.is_rejected_row_error(e)
            or isinstance(e, (UnicodeEncodeError, RejectedSpendLogRow))
        ):
            raise
        if PrismaDBExceptionHandler.is_database_service_unavailable_error(e):
            raise
        if PrismaDBExceptionHandler.is_deadlock_error(e):
            raise
        budget_left: Final = max(failure_budget - 1, 0)
        if len(rows) == 1:
            request_id: Final = rows[0].get("request_id")
            spend_db_error(
                "Spend tracking - dropping spend log row Postgres rejected. request_id=%s error=%s",
                request_id,
                str(e),
                exc=e,
            )
            await _keep_charges_of_dropped_logs(repo, rows)
            return budget_left
        if budget_left <= 0:
            spend_db_error(
                "Spend tracking - dropping %d spend log rows without per-row isolation; "
                "isolation failure budget exhausted for this flush",
                len(rows),
            )
            await _keep_charges_of_dropped_logs(repo, rows)
            return 0
        mid: Final = len(rows) // 2
        remaining: Final = await _create_spend_logs_with_poison_isolation(repo, rows[:mid], budget_left)
        if remaining <= 0:
            spend_db_error(
                "Spend tracking - dropping %d spend log rows without per-row isolation; "
                "isolation failure budget exhausted for this flush",
                len(rows) - mid,
            )
            await _keep_charges_of_dropped_logs(repo, rows[mid:])
            return 0
        return await _create_spend_logs_with_poison_isolation(repo, rows[mid:], remaining)


def raise_failed_update_spend_exception(e: Exception, start_time: float, proxy_logging_obj: ProxyLogging) -> Never:
    """
    Raise an exception for failed update spend logs

    - Calls proxy_logging_obj.failure_handler to log the error
    - Ensures error messages says "Non-Blocking"
    """
    import traceback

    error_msg: Final = f"[Non-Blocking]LiteLLM Prisma Client Exception - update spend logs: {e}"
    error_traceback: Final = error_msg + "\n" + traceback.format_exc()
    end_time: Final = time.time()
    _duration: Final = end_time - start_time
    asyncio.create_task(
        proxy_logging_obj.failure_handler(
            original_exception=e,
            duration=_duration,
            call_type="update_spend",
            traceback_str=error_traceback,
        )
    )
    raise e


_raise_failed_update_spend_exception: Final = raise_failed_update_spend_exception


def _get_month_end_date(today: date) -> date:
    if today.month == 12:
        return date(today.year + 1, 1, 1) - timedelta(days=1)
    return date(today.year, today.month + 1, 1) - timedelta(days=1)


MIN_ELAPSED_WINDOW_FRACTION: Final = 1 / 24


def _as_aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def _reset_window(budget_duration: str, budget_reset_at: datetime) -> tuple[datetime, datetime] | None:
    window_end: Final = _as_aware(budget_reset_at)
    settings: Final = get_budget_reset_settings()
    window_start: Final = get_budget_window_start(
        budget_duration, window_end, settings.timezone, settings.reset_time_of_day
    ).astimezone(timezone.utc)
    return (window_start, window_end) if window_start < window_end else None


def _project_within_window(
    current_spend: float,
    soft_budget_limit: float,
    window: tuple[datetime, datetime],
    now: datetime | None,
) -> tuple[float, date] | None:
    window_start, window_end = window
    moment: Final = (_as_aware(now) if now is not None else datetime.now(timezone.utc)).astimezone(window_end.tzinfo)
    if moment < window_start:
        return None
    elapsed: Final = max(moment - window_start, (window_end - window_start) * MIN_ELAPSED_WINDOW_FRACTION)
    remaining: Final = max(window_end - moment, timedelta(0))
    spend_per_second: Final = current_spend / elapsed.total_seconds()
    projected_spend: Final = current_spend + spend_per_second * remaining.total_seconds()
    if projected_spend <= soft_budget_limit:
        return None
    remaining_budget: Final = soft_budget_limit - current_spend
    if spend_per_second <= 0 or remaining_budget <= 0:
        return projected_spend, moment.date()
    exceed_at: Final = min(moment + timedelta(seconds=remaining_budget / spend_per_second), window_end)
    return projected_spend, exceed_at.date()


def _project_to_month_end(current_spend: float, soft_budget_limit: float) -> tuple[float, date] | None:
    today: Final = date.today()
    remaining_days: Final = (_get_month_end_date(today) - today).days
    daily_spend: Final = current_spend / max(today.day - 1, 1)
    projected_spend: Final = current_spend + daily_spend * remaining_days
    if projected_spend <= soft_budget_limit:
        return None
    remaining_budget: Final = soft_budget_limit - current_spend
    if daily_spend <= 0 or remaining_budget <= 0:
        return projected_spend, today
    return projected_spend, today + timedelta(days=remaining_budget / daily_spend)


def is_projected_spend_over_limit(
    current_spend: float,
    soft_budget_limit: float | None,
    budget_duration: str | None = None,
    budget_reset_at: datetime | None = None,
    now: datetime | None = None,
) -> bool:
    return (
        get_projected_spend_over_limit(
            current_spend=current_spend,
            soft_budget_limit=soft_budget_limit,
            budget_duration=budget_duration,
            budget_reset_at=budget_reset_at,
            now=now,
        )
        is not None
    )


_is_projected_spend_over_limit: Final = is_projected_spend_over_limit


def get_projected_spend_over_limit(
    current_spend: float,
    soft_budget_limit: float | None,
    budget_duration: str | None = None,
    budget_reset_at: datetime | None = None,
    now: datetime | None = None,
) -> tuple[float, date] | None:
    if soft_budget_limit is None:
        return None
    window: Final = (
        _reset_window(budget_duration, budget_reset_at)
        if budget_duration is not None and budget_reset_at is not None
        else None
    )
    if window is None:
        return _project_to_month_end(current_spend, soft_budget_limit)
    return _project_within_window(current_spend, soft_budget_limit, window, now)


_get_projected_spend_over_limit: Final = get_projected_spend_over_limit


def is_valid_team_configs(team_id=None, team_config=None, request_data=None) -> None:
    if team_id is None or team_config is None or request_data is None:
        return
    # check if valid model called for team
    if "models" in team_config:
        valid_models: Final = team_config.pop("models")
        model_in_request: Final = request_data["model"]
        if model_in_request not in valid_models:
            raise Exception(
                f"Invalid model for team {team_id}: {model_in_request}.  Valid models for team are: {valid_models}\n"
            )
    return


_is_valid_team_configs: Final = is_valid_team_configs


def _to_ns(dt):
    return int(dt.timestamp() * 1e9)


def check_and_merge_model_level_guardrails(
    data: dict,
    llm_router: Router | None,
    trust_client_model_info: bool = True,
    model_alias: str | None = None,
) -> dict:
    """
    Check if the model has guardrails defined and merge them with existing guardrails in the request data.

    Args:
        data: The request data dict
        llm_router: The LLM router instance to get deployment info from
        model_alias: Resolve guardrails for this model group instead of data["model"]
        trust_client_model_info: If False, ignore metadata.model_info.id and
            resolve guardrails by alias-union only. Set to False on the
            pre_call path because add_litellm_data_to_request preserves
            client-supplied model_info when allow_client_pricing_override is
            set, so a caller could spoof an unguarded model_info.id while
            requesting a guarded alias and bypass guardrails (veria-ai HIGH
            on #29654). Defaults to True for post_call paths where the
            router has populated model_info.id itself.

    Returns:
        Modified data dict with merged guardrails (if any model-level guardrails exist)
    """
    if llm_router is None:
        return data

    metadata: Final = data.get("metadata") or {}
    litellm_metadata: Final = data.get("litellm_metadata") or {}
    model_info: Final = metadata.get("model_info") or {}
    model_id: Final = model_info.get("id") if trust_client_model_info else None
    # route_request resolves team-scoped public model names with the
    # server-populated team id; pre_call lookup must do the same so
    # team-scoped guardrails are not silently skipped (greptile/veria-ai
    # Medium on #29654).
    team_id: Final = metadata.get("user_api_key_team_id") or litellm_metadata.get("user_api_key_team_id")

    model_level_guardrails: list[object] | None = None
    if model_id is not None:
        deployment: Final = llm_router.registry().deployment(model_id)
        if deployment is None:
            return data
        deployment_guardrails: Final = deployment.litellm_params.get("guardrails")
        # Bare-string guardrail names were truthy-accepted before; preserve
        # that contract so post_call callers don't silently lose them.
        if isinstance(deployment_guardrails, list):
            model_level_guardrails = deployment_guardrails
        elif deployment_guardrails:
            model_level_guardrails = [deployment_guardrails]
    else:
        # Pre_call paths run before route_request picks a deployment, so we
        # don't know which deployment's litellm_params.guardrails will apply.
        # Take the UNION across all deployments in the group so a guardrail
        # set on ANY eligible deployment still fires (#29652; addresses
        # veria-ai HIGH on the single-deployment fallback that would skip
        # non-first deployments).
        alias: Final = model_alias if model_alias is not None else data.get("model")
        if not isinstance(alias, str) or not alias:
            return data
        # Pass team_id so team-scoped public model names resolve the same way
        # route_request resolves them; otherwise team-scoped deployments are
        # invisible to this lookup and their guardrails are silently dropped.
        deployments: Final = llm_router.registry().deployments(model_name=alias, team_id=team_id) or []
        seen: Final[set[str]] = set()
        union: Final[list[object]] = []
        for dep in deployments:
            litellm_params_dep = dep.get("litellm_params") or {}
            guardrails = litellm_params_dep.get("guardrails")
            if isinstance(guardrails, str):
                guardrails = [guardrails]
            elif not isinstance(guardrails, list):
                continue
            for g in guardrails:
                key = g if isinstance(g, str) else repr(g)
                if key not in seen:
                    seen.add(key)
                    union.append(g)
        model_level_guardrails = union or None

    if model_level_guardrails is None:
        return data

    # Merge model-level guardrails with existing ones
    return _merge_guardrails_with_existing(data, model_level_guardrails)


_check_and_merge_model_level_guardrails: Final = check_and_merge_model_level_guardrails


def _merge_guardrails_with_existing(data: dict, model_level_guardrails: object) -> dict:
    """
    Merge model-level guardrails with any existing guardrails in the request data.

    Args:
        data: The request data dict
        model_level_guardrails: Guardrails defined at the model level

    Returns:
        Modified data dict with merged guardrails in metadata
    """
    modified_data: Final = data.copy()
    metadata: Final = modified_data.setdefault("metadata", {})
    existing_guardrails = metadata.get("guardrails", [])

    # Ensure existing_guardrails is a list
    if not isinstance(existing_guardrails, list):
        existing_guardrails = [existing_guardrails] if existing_guardrails else []

    # Ensure model_level_guardrails is a list
    if not isinstance(model_level_guardrails, list):
        model_level_guardrails = [model_level_guardrails] if model_level_guardrails else []

    metadata["guardrails"] = merged_guardrail_entries(existing_guardrails, model_level_guardrails)
    return modified_data


def get_error_message_str(e: Exception) -> str:
    error_message = ""
    if isinstance(e, HTTPException):
        if isinstance(e.detail, str):
            error_message = e.detail
        elif isinstance(e.detail, dict):
            error_message = json.dumps(e.detail)
        elif hasattr(e, "message"):
            _error: Final = getattr(e, "message", None)
            if isinstance(_error, str):
                error_message = _error
            elif isinstance(_error, dict):
                error_message = json.dumps(_error)
        else:
            error_message = str(e)
    else:
        error_message = str(e)
    return error_message


def get_docs_url() -> str | None:
    """
    Get the default API reference URL from the environment variables.

    - If DOCS_URL is set, return it.
    - If NO_DOCS is True, return None.
    - Otherwise, default to "/".
    """
    if docs_url := os.getenv("DOCS_URL"):
        return docs_url

    if str_to_bool(os.getenv("NO_DOCS")) is True:
        return None

    return "/"


_get_docs_url: Final = get_docs_url


def get_swagger_url() -> str | None:
    """Use SWAGGER_URL, or default to /swagger unless NO_SWAGGER or NO_DOCS disables it."""
    if swagger_url := os.getenv("SWAGGER_URL"):
        return swagger_url
    docs_url: Final = get_docs_url()
    if docs_url is None or str_to_bool(os.getenv("NO_SWAGGER")) is True:
        return None
    if "/swagger" in (docs_url, get_openapi_url()):
        return "/swagger/ui"
    return "/swagger"


def get_openapi_url() -> str | None:
    """
    Get the OpenAPI JSON URL from the environment variables.

    - If OPENAPI_URL is set, return it.
    - If NO_OPENAPI is True, return None.
    - Otherwise, default to "/openapi.json".
    """
    if openapi_url := os.getenv("OPENAPI_URL"):
        return openapi_url

    if str_to_bool(os.getenv("NO_OPENAPI")) is True:
        return None

    return "/openapi.json"


_get_openapi_url: Final = get_openapi_url


def recreate_writer_on_read_only_transaction(prisma_client: "PrismaClient | None") -> None:
    if prisma_client is None:
        return
    asyncio.create_task(prisma_client.recreate_read_only_writer(reason="postgres_read_only_transaction"))


def _client_message(e: Exception) -> str:
    status_is_none: Final = hasattr(e, "status_code") and attribute_of(e, "status_code") is None
    return "Internal server error" if status_is_none else strip_bug_report_notice(str(e))


def handle_exception_on_proxy(e: Exception, litellm_call_id: str | None = None) -> ProxyException:
    """
    Returns an Exception as ProxyException, this ensures all exceptions are OpenAI API compatible
    """
    verbose_proxy_logger.exception("Exception: %s", e)
    if PrismaDBExceptionHandler.is_read_only_transaction_error(e):
        from litellm.proxy.proxy_server import prisma_client

        recreate_writer_on_read_only_transaction(prisma_client)

    if isinstance(e, ProxyException):
        return with_litellm_call_id(e, litellm_call_id)
    if isinstance(e, HTTPException):
        return openai_shaped_proxy_exception(e, str(e.detail), e.status_code, litellm_call_id_headers(litellm_call_id))
    if should_report_bug(e):
        verbose_proxy_logger.error(bug_report_notice(build_proxy_bug_report(e)))
    message: Final = _client_message(e)
    status_code: Final = error_status_code(e, status.HTTP_500_INTERNAL_SERVER_ERROR)
    return with_litellm_call_id(openai_shaped_proxy_exception(e, message, status_code), litellm_call_id)


def require_enterprise_license(feature: str | None = None) -> None:
    """
    Raises an HTTPException if the user is not a premium user
    """
    from litellm.proxy.proxy_server import premium_user

    if feature:
        detail_msg = f"This feature is only available for LiteLLM Enterprise users: {feature}. {CommonProxyErrors.not_premium_user.value}"
    else:
        detail_msg = (
            f"This feature is only available for LiteLLM Enterprise users. {CommonProxyErrors.not_premium_user.value}"
        )

    if not premium_user:
        raise HTTPException(
            status_code=403,
            detail={"error": detail_msg},
        )


premium_user_check: Final = require_enterprise_license

_premium_user_check: Final = premium_user_check


def is_known_model(model: str | None, llm_router: Router | None) -> bool:
    """
    Returns True if the model is in the llm_router model names
    """
    if model is None or llm_router is None:
        return False
    model_names: Final = llm_router.registry().names()

    model_names_set: Final = set(model_names)

    is_in_list = False
    if model in model_names_set:
        is_in_list = True

    return is_in_list


def join_paths(base_path: str, route: str) -> str:
    # Remove trailing slashes from base_path and leading slashes from route
    base_path = base_path.rstrip("/")
    route = route.lstrip("/")

    # If base_path is empty, return route with leading slash
    if not base_path:
        return f"/{route}" if route else "/"

    # If route is empty, return just base_path
    if not route:
        return base_path

    # Check if base_path already ends with the route to avoid duplication
    if base_path.endswith(f"/{route}"):
        final_path = base_path
    else:
        # Join with single slash
        final_path = f"{base_path}/{route}"

    return final_path


def get_custom_url(request_base_url: str, route: str | None = None) -> str:
    # Use environment variable value, otherwise use URL from request
    base_url: Final = get_proxy_base_url() or request_base_url

    # get_request_root_path() returns the prefix the router is actually
    # resolving this request under: the matched SERVER_ROOT_PATHS entry when
    # PerRequestRootPathMiddleware ran, otherwise the SERVER_ROOT_PATH scalar.
    # This keeps the emitted URL under one prefix — the one the client called —
    # instead of stacking the scalar onto a request already living under a
    # dynamic prefix (which would produce /tenant-a/legacy/... — a path that
    # doesn't exist). join_paths()'s tail-dedup then collapses the append when
    # base_url (i.e. request.base_url) already ends in the same prefix.
    from litellm.proxy.middleware.per_request_root_path_middleware import (  # noqa: PLC0415  # lazy: middleware imports utils
        get_request_root_path,
    )

    server_root_path: Final = get_request_root_path().rstrip("/")
    if route is not None:
        if server_root_path != "":
            # First join base_url with server_root_path, then with route
            intermediate_url: Final = join_paths(base_url, server_root_path)
            return join_paths(intermediate_url, route)
        else:
            return join_paths(base_url, route)
    else:
        return join_paths(base_url, server_root_path)


def get_browser_redirect_url(request_base_url: str, route: str | None = None) -> str:
    """Where to send the caller's own browser on this proxy. An empty PROXY_BASE_URL keeps it a path, so the
    browser stays on the address it used instead of the one the proxy received."""
    return get_custom_url("" if get_proxy_base_url() == "" else request_base_url, route=route)


def get_proxy_base_url() -> str | None:
    """
    Get the proxy base url from the environment variables.
    """
    return os.getenv("PROXY_BASE_URL")


def get_gateway_base_url() -> str | None:
    """The gateway's public URL, which a backend component is given as LITELLM_GATEWAY_URL."""
    gateway_url: Final = os.getenv("LITELLM_GATEWAY_URL", "").strip().rstrip("/")
    return gateway_url or None


def get_gateway_custom_url(request_base_url: str, route: str | None = None) -> str:
    """
    Public URL of a route only the gateway serves, such as /a2a/{agent_id}.

    A backend component that knows its gateway's address links there, since the
    backend itself answers 404 for the route. Any other proxy links to itself.
    """
    gateway_url: Final = get_gateway_base_url()
    if gateway_url is None:
        return get_custom_url(request_base_url, route=route)

    from litellm.proxy.middleware.per_request_root_path_middleware import (  # noqa: PLC0415  # lazy: middleware imports utils
        get_request_root_path,
    )

    base_url: Final = join_paths(gateway_url, get_request_root_path())
    return base_url if route is None else join_paths(base_url, route)


def get_server_root_path() -> str:
    """
    Get the server root path from the environment variables.

    - If SERVER_ROOT_PATH is set, return it.
    - Otherwise, default to "/".
    """
    return os.getenv("SERVER_ROOT_PATH", "")


def normalize_route_for_root_path(route: str) -> str | None:
    """Strip SERVER_ROOT_PATH prefix. Returns de-prefixed route, or None if route is not under root path."""
    root_path: Final = get_server_root_path()
    if root_path and root_path != "/":
        if route.startswith(root_path + "/"):
            return route[len(root_path) :]
        return None
    return route


def get_prisma_client_or_throw(message: str):
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": message},
        )
    return prisma_client


def is_valid_api_key(key: str) -> bool:
    """
    Validates API key format:
    - sk- keys: must match ^sk-[A-Za-z0-9_-]+$
    - hashed keys: must match ^[a-fA-F0-9]{64}$
    - Length between 20 and 100 characters
    """
    import re

    if not isinstance(key, str):
        return False
    if 3 <= len(key) <= 100:
        if re.match(r"^sk-[A-Za-z0-9_-]+$", key):
            return True
        if re.match(r"^[a-fA-F0-9]{64}$", key):
            return True
    return False


def construct_database_url_from_env_vars() -> str | None:
    """
    Construct a DATABASE_URL from individual environment variables.
    Returns:
        Optional[str]: The constructed DATABASE_URL or None if required variables are missing
    """
    import urllib.parse

    # Check if all required variables are provided
    database_host: Final = os.getenv("DATABASE_HOST")
    database_username: Final = os.getenv("DATABASE_USERNAME")
    database_password: Final = os.getenv("DATABASE_PASSWORD")
    database_name: Final = os.getenv("DATABASE_NAME")
    database_schema: Final = os.getenv("DATABASE_SCHEMA")

    if database_host and database_username and database_name:
        # Handle the problem of special character escaping in the database URL
        database_username_enc: Final = urllib.parse.quote_plus(database_username)
        database_password_enc: Final = urllib.parse.quote_plus(database_password) if database_password else ""
        database_name_enc: Final = urllib.parse.quote_plus(database_name)

        # Construct DATABASE_URL from the provided variables
        if database_password:
            database_url = (
                f"postgresql://{database_username_enc}:{database_password_enc}@{database_host}/{database_name_enc}"
            )
        else:
            database_url = f"postgresql://{database_username_enc}@{database_host}/{database_name_enc}"

        if database_schema:
            database_url += f"?schema={database_schema}"

        return add_missing_query_params(database_url, DatabaseURLSettings.from_env().tls_params())

    return None


async def _get_validated_team_object(
    user_api_key_dict: "UserAPIKeyAuth",
    team_id: str,
    prisma_client: "PrismaClient",
    user_api_key_cache: "UserApiKeyCache",
    proxy_logging_obj: "ProxyLogging",
) -> "LiteLLM_TeamTableCachedObj":
    from litellm.proxy.auth.auth_checks import get_team_object
    from litellm.proxy.management_endpoints.team_endpoints import validate_membership

    team_object: Final = await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await validate_membership(user_api_key_dict=user_api_key_dict, team_table=team_object)
    return team_object


async def _get_team_object_for_access_groups(
    team_id: str | None,
    prisma_client: Optional["PrismaClient"],
    user_api_key_cache: Optional["UserApiKeyCache"],
    proxy_logging_obj: Optional["ProxyLogging"],
) -> Optional["LiteLLM_TeamTableCachedObj"]:
    from litellm.proxy.auth.auth_checks import get_team_object

    if team_id is None or prisma_client is None or user_api_key_cache is None or proxy_logging_obj is None:
        return None
    try:
        return await get_team_object(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    except HTTPException:
        verbose_proxy_logger.debug("Could not fetch team %s while listing models", team_id)
        return None


@dataclass(frozen=True, slots=True)
class _AccessGroupModels:
    team: tuple[str, ...] = ()
    key: tuple[str, ...] = ()


async def _get_access_group_models(
    user_api_key_dict: "UserAPIKeyAuth",
    team_object: Optional["LiteLLM_TeamTableCachedObj"],
    prisma_client: Optional["PrismaClient"],
    user_api_key_cache: Optional["UserApiKeyCache"],
    proxy_logging_obj: Optional["ProxyLogging"],
) -> _AccessGroupModels:
    from litellm.proxy.auth.auth_checks import (
        get_authorized_resources_from_key_access_groups,
        get_models_from_access_groups,
    )

    team_group_models: Final = await get_models_from_access_groups(
        access_group_ids=(team_object.access_group_ids or ()) if team_object is not None else (),
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    key_group_models: Final = await get_authorized_resources_from_key_access_groups(
        valid_token=user_api_key_dict,
        team_object=team_object,
        resource_field="access_model_names",
    )
    return _AccessGroupModels(team=tuple(team_group_models), key=tuple(key_group_models))


async def _agent_access_group_visible_models(
    user_api_key_dict: "UserAPIKeyAuth",
    llm_router: "Router | None",
    include_model_access_groups: bool,
    return_wildcard_routes: bool,
    team_id: str | None,
    resolve_agent_ceiling: CeilingResolver,
) -> frozenset[str] | None:
    """Models an agent key may still list once its attached access groups cap it, ``None`` when
    nothing caps it, so ``/v1/models`` never advertises a model the same key would be denied on."""
    from litellm.proxy.auth.model_checks import (
        get_complete_model_list,
        get_team_models,
        run_model_listing,
        team_visible_model_access_groups,
    )

    if not user_api_key_dict.agent_id:
        return None
    ceiling: Final = await resolve_agent_ceiling(user_api_key_dict.agent_id)
    if ceiling is None:
        return None
    if llm_router is None:
        return ceiling.models
    registry: Final = llm_router.registry()
    proxy_model_list: Final = registry.names()
    model_access_groups: Final = team_visible_model_access_groups(llm_router, team_id)
    granted: Final = get_team_models(
        team_models=sorted(ceiling.models),
        proxy_model_list=proxy_model_list,
        model_access_groups=model_access_groups,
        include_model_access_groups=include_model_access_groups,
    )
    if not granted:
        return frozenset()
    return frozenset(
        await run_model_listing(
            partial(
                get_complete_model_list,
                key_models=granted,
                team_models=(),
                proxy_model_list=proxy_model_list,
                user_model=None,
                infer_model_from_keys=False,
                return_wildcard_routes=return_wildcard_routes,
                llm_router=llm_router,
                model_access_groups=model_access_groups,
                include_model_access_groups=include_model_access_groups,
                team_id=team_id,
            )
        )
    )


async def get_available_models_for_user(
    user_api_key_dict: "UserAPIKeyAuth",
    llm_router: Optional["Router"],
    general_settings: dict,
    user_model: str | None,
    prisma_client: Optional["PrismaClient"] = None,
    proxy_logging_obj: Optional["ProxyLogging"] = None,
    team_id: str | None = None,
    include_model_access_groups: bool = False,
    only_model_access_groups: bool = False,
    return_wildcard_routes: bool = False,
    user_api_key_cache: Optional["UserApiKeyCache"] = None,
    resolve_agent_ceiling: CeilingResolver = resolve_agent_access_group_ceiling,
    healthy_only: bool | None = None,
    include_undiscoverable: bool = False,
    served_model: Callable[[str], tuple[str, bool]] | None = None,
) -> list[str]:
    listing: Final = await get_available_model_listing_for_user(
        user_api_key_dict=user_api_key_dict,
        llm_router=llm_router,
        general_settings=_GENERAL_SETTINGS.validate_python(general_settings),
        user_model=user_model,
        prisma_client=prisma_client,
        proxy_logging_obj=proxy_logging_obj,
        team_id=team_id,
        include_model_access_groups=include_model_access_groups,
        only_model_access_groups=only_model_access_groups,
        return_wildcard_routes=return_wildcard_routes,
        user_api_key_cache=user_api_key_cache,
        resolve_agent_ceiling=resolve_agent_ceiling,
        healthy_only=healthy_only,
        include_undiscoverable=include_undiscoverable,
        served_model=served_model,
    )
    return list(listing.names)


async def get_available_model_listing_for_user(
    user_api_key_dict: "UserAPIKeyAuth",
    llm_router: Optional["Router"],
    general_settings: Mapping[str, object],
    user_model: str | None,
    prisma_client: Optional["PrismaClient"] = None,
    proxy_logging_obj: Optional["ProxyLogging"] = None,
    team_id: str | None = None,
    include_model_access_groups: bool = False,
    only_model_access_groups: bool = False,
    return_wildcard_routes: bool = False,
    user_api_key_cache: Optional["UserApiKeyCache"] = None,
    resolve_agent_ceiling: CeilingResolver = resolve_agent_access_group_ceiling,
    healthy_only: bool | None = None,
    include_undiscoverable: bool = False,
    served_model: Callable[[str], tuple[str, bool]] | None = None,
) -> "AvailableModels":
    """
    Get the list of models available to a user based on their API key and team permissions.

    Args:
        user_api_key_dict: User API key authentication object
        llm_router: LiteLLM router instance
        general_settings: General settings from config
        user_model: User-specific model
        prisma_client: Prisma client for database operations
        proxy_logging_obj: Proxy logging object
        team_id: Specific team ID to check (optional)
        include_model_access_groups: Whether to include model access groups
        only_model_access_groups: Whether to only return model access groups
        return_wildcard_routes: Whether to return wildcard routes
        healthy_only: Whether the request asked to hide unhealthy models
        include_undiscoverable: Whether to list a team alias whose target is undiscoverable
        served_model: The model chat sends a name to, and whether chat checks the caller's access to that model,
            so a team alias drops out when the listing hides that model or the caller cannot call it

    Returns:
        The model names available to the user, and the target of each team alias listed in place of it
    """
    from litellm.proxy.auth.auth_checks import (
        personal_key_owner_model_access_applies,
        personal_key_owner_visible_models,
        personal_key_team_model_access_applies,
        personal_key_team_visible_models,
    )
    from litellm.proxy.auth.model_checks import (
        AvailableModels,
        get_complete_model_listing,
        get_key_models,
        get_team_models,
        run_model_listing,
        team_visible_model_access_groups,
    )
    from litellm.proxy.common_utils.discoverable_model_filter import undiscoverable_model_names

    effective_team_id: Final = team_id or user_api_key_dict.team_id

    # Get proxy model list and access groups
    if llm_router is None:
        proxy_model_list = []
        model_access_groups = {}
    else:
        proxy_model_list = llm_router.registry().names()
        model_access_groups = team_visible_model_access_groups(llm_router, effective_team_id)

    requested_team_object: Final = (
        await _get_validated_team_object(
            user_api_key_dict=user_api_key_dict,
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if team_id and prisma_client and proxy_logging_obj and user_api_key_cache
        else None
    )

    key_models: Final[Sequence[str]] = (
        ()
        if requested_team_object is not None and requested_team_object.team_id != user_api_key_dict.team_id
        else get_key_models(
            user_api_key_dict=user_api_key_dict,
            proxy_model_list=proxy_model_list,
            model_access_groups=model_access_groups,
            include_model_access_groups=include_model_access_groups,
        )
    )

    team_models: Final = get_team_models(
        team_models=(
            requested_team_object.models if requested_team_object is not None else user_api_key_dict.team_models
        ),
        proxy_model_list=proxy_model_list,
        model_access_groups=model_access_groups,
        include_model_access_groups=include_model_access_groups,
    )

    access_group_models: Final = (
        await _get_access_group_models(
            user_api_key_dict=user_api_key_dict,
            team_object=requested_team_object
            or await _get_team_object_for_access_groups(
                team_id=effective_team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            ),
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if key_models or team_models
        else _AccessGroupModels()
    )

    key_access_group_models: Final = get_team_models(
        team_models=[
            model
            for model in access_group_models.key
            if user_api_key_dict.team_id is not None or model != SpecialModelNames.all_team_models.value
        ],
        proxy_model_list=proxy_model_list,
        model_access_groups=model_access_groups,
        include_model_access_groups=include_model_access_groups,
    )
    team_access_group_models: Final = get_team_models(
        team_models=list(access_group_models.team),
        proxy_model_list=proxy_model_list,
        model_access_groups=model_access_groups,
        include_model_access_groups=include_model_access_groups,
    )

    key_model_names: Final = cast("list[str]", user_api_key_dict.models)  # cast-ok: key models are a string array
    key_model_check_skipped: Final = SpecialModelNames.all_team_models.value in key_model_names
    granted_key_models: Final = (
        (
            *key_models,
            *key_access_group_models,
            *(team_access_group_models if key_model_check_skipped else ()),
        )
        if key_models
        else key_models
    )
    granted_team_models: Final = (
        (*team_models, *team_access_group_models, *key_access_group_models) if team_models else team_models
    )

    # Get complete model list
    listing: Final = await run_model_listing(
        partial(
            get_complete_model_listing,
            key_models=granted_key_models,
            team_models=granted_team_models,
            proxy_model_list=proxy_model_list,
            user_model=user_model,
            infer_model_from_keys=bool(general_settings.get("infer_model_from_keys", False)),
            return_wildcard_routes=return_wildcard_routes,
            llm_router=llm_router,
            model_access_groups=model_access_groups,
            include_model_access_groups=include_model_access_groups,
            only_model_access_groups=only_model_access_groups,
            team_id=effective_team_id,
            team_model_aliases=user_api_key_dict.team_model_aliases,
        )
    )
    complete_models: Final = list(listing.names)
    owner_filtered_models: Final = (
        list(
            await personal_key_owner_visible_models(
                models=complete_models,
                user_api_key_dict=user_api_key_dict,
                llm_router=llm_router,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
        )
        if personal_key_owner_model_access_applies(
            user_api_key_dict=user_api_key_dict,
            requested_team_object=requested_team_object,
            key_models=key_models,
            team_models=team_models,
        )
        else complete_models
    )
    all_models: Final = (
        list(
            await personal_key_team_visible_models(
                models=owner_filtered_models,
                user_api_key_dict=user_api_key_dict,
                llm_router=llm_router,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                only_model_access_groups=only_model_access_groups,
                team_object=requested_team_object,
                return_wildcard_routes=return_wildcard_routes,
            )
        )
        if personal_key_team_model_access_applies(user_api_key_dict)
        else owner_filtered_models
    )

    agent_visible: Final = await _agent_access_group_visible_models(
        user_api_key_dict=user_api_key_dict,
        llm_router=llm_router,
        include_model_access_groups=include_model_access_groups,
        return_wildcard_routes=return_wildcard_routes,
        team_id=effective_team_id,
        resolve_agent_ceiling=resolve_agent_ceiling,
    )
    visible_models: Final = all_models if agent_visible is None else [m for m in all_models if m in agent_visible]
    team_alias_targets: Final = tuple(model for model in visible_models if model in listing.team_aliases_by_target)
    if not team_alias_targets:
        return AvailableModels(tuple(visible_models))
    alias_targets: Final = listing.with_team_aliases(visible_models).team_alias_targets
    served_by_alias: Final = MappingProxyType(
        {
            alias: (target, False) if served_model is None else served_model(alias)
            for alias, target in alias_targets.items()
        }
    )
    callable_models: Final = frozenset(model for model in visible_models if model not in team_alias_targets)
    refused_aliases: Final = frozenset(
        alias
        for alias, (served, checks_access) in served_by_alias.items()
        if checks_access and served not in callable_models
    )
    checked_models: Final = tuple(
        dict.fromkeys((*team_alias_targets, *(served for served, _ in served_by_alias.values())))
    )
    hidden_models: Final = await _models_the_listing_hides(
        checked_models,
        (
            frozenset[str]()
            if include_undiscoverable
            else undiscoverable_model_names(checked_models, llm_router, user_api_key_dict, effective_team_id)
        ),
        user_api_key_dict=user_api_key_dict,
        llm_router=llm_router,
        general_settings=general_settings,
        proxy_logging_obj=proxy_logging_obj,
        healthy_only=healthy_only,
    )
    return listing.with_team_aliases(
        visible_models,
        frozenset(target for target in team_alias_targets if target in hidden_models),
        refused_aliases | frozenset(alias for alias, (served, _) in served_by_alias.items() if served in hidden_models),
    )


async def _models_the_listing_hides(
    models: Sequence[str],
    undiscoverable: frozenset[str],
    *,
    user_api_key_dict: "UserAPIKeyAuth",
    llm_router: Optional["Router"],
    general_settings: Mapping[str, object],
    proxy_logging_obj: Optional["ProxyLogging"],
    healthy_only: bool | None,
) -> frozenset[str]:
    from litellm.proxy.common_utils.healthy_model_filter import get_hidden_unhealthy_model_names
    from litellm.proxy.common_utils.model_listing_utils import TeamModelNameTranslator

    blocked: Final = (
        frozenset(llm_router.health().fully_blocked_model_names()) if llm_router is not None else frozenset[str]()
    )
    unhealthy: Final = await get_hidden_unhealthy_model_names(healthy_only, general_settings, llm_router)
    internal_to_public: Final = TeamModelNameTranslator.build_internal_to_public_map(llm_router, general_settings)
    hidden_by_callbacks: Final = (
        await proxy_logging_obj.hidden_by_listing_callbacks(
            user_api_key_dict, tuple(internal_to_public.get(model, model) for model in models)
        )
        if proxy_logging_obj is not None
        else frozenset[str]()
    )
    return frozenset(
        model
        for model in models
        if model in blocked
        or model in unhealthy
        or model in undiscoverable
        or internal_to_public.get(model, model) in hidden_by_callbacks
    )


def _safe_get_model_info(model: str, get_model_info: Callable[[str], ModelInfo]) -> ModelInfo | None:
    try:
        return get_model_info(model)
    except Exception as e:
        verbose_proxy_logger.debug(
            "create_model_info_response: cost map lookup failed for %s: %s",
            model,
            e,
        )
        return None


def _resolve_listing_model_info(
    deployment_model: str | None,
    listed_model: str,
    listed_info: ModelInfo | None,
    get_model_info: Callable[[str], ModelInfo],
) -> tuple[ModelInfo, ...]:
    """
    Cost-map entries describing one deployment behind a listed model, best source first.

    The name a model is listed under is an arbitrary public alias, so it often misses the
    cost map and lands on a fallback-generalization rule that answers with a conservative
    family baseline instead of the real model's limits; the deployment's underlying model
    is what the request actually reaches. Both names are kept because either can
    generalize, and because a deployment's own model is registered into the cost map as a
    stub that carries no limits of its own. Exact entries are consulted before generalized
    ones, and each field is then taken from the first entry that has it.

    ``listed_info`` is resolved once by the caller, since a group with several distinct
    underlying models resolves the same alias for each of them.
    """
    # Fast path, and the only one a wildcard-expanded name takes: with a single name
    # there is nothing to order, so skip the generalization test entirely. This keeps
    # the per-model cost of the listing on the hot path #33721 exists to protect.
    if deployment_model is None or deployment_model == listed_model:
        return () if listed_info is None else (listed_info,)

    deployment_info: Final = _safe_get_model_info(deployment_model, get_model_info)
    if deployment_info is None:
        return () if listed_info is None else (listed_info,)
    if listed_info is None:
        return (deployment_info,)

    from litellm.utils import is_generalized_model_info

    # Both names resolved: the deployment's model leads unless it only generalized
    # while the listed name is an exact cost-map entry.
    if is_generalized_model_info(deployment_info) and not is_generalized_model_info(listed_info):
        return (listed_info, deployment_info)
    return (deployment_info, listed_info)


def _first_token_limit(candidates: tuple[ModelInfo, ...], field: str) -> int | None:
    return next(
        (limit for limit in (coerce_token_limit(info.get(field)) for info in candidates) if limit is not None),
        None,
    )


def _group_token_limit(candidate_sets: tuple[tuple[ModelInfo, ...], ...], field: str) -> int | None:
    """The widest limit any deployment behind the listed name declares for ``field``.

    A model group is normally one model behind several interchangeable deployments, so
    there is a single value to report and the choice of aggregate does not arise.

    When a group genuinely mixes models no single number is right, and the widest is the
    deliberate pick over the narrowest for two reasons. It is what ``/model_group/info``
    has long reported to the Admin UI, so the two surfaces agree; disagreeing is the very
    complaint this resolution path exists to fix. And of the two ways to be wrong,
    under-advertising is worse: a client that trusts a narrowed window silently refuses
    prompts the group would have served, while an over-long prompt that reaches a smaller
    deployment comes back as a legible context-length error -- and does not reach one at
    all when ``enable_pre_call_checks`` is set, which filters deployments the prompt does
    not fit.
    """
    limits: Final = tuple(
        limit for limit in (_first_token_limit(candidates, field) for candidates in candidate_sets) if limit is not None
    )
    return max(limits) if limits else None


def _declared_endpoints(info: Mapping[str, object] | None) -> tuple[str, ...] | None:
    endpoints: Final = None if info is None else info.get("supported_endpoints")
    if not isinstance(endpoints, (list, tuple)):
        return None
    return tuple(
        endpoint
        for endpoint in cast("Sequence[object]", endpoints)  # cast-ok: isinstance leaves the item type unknown
        if isinstance(endpoint, str)
    )


def _shared_supported_endpoints(declarations: Iterable[tuple[str, ...] | None]) -> tuple[str, ...]:
    """The endpoints every declared `supported_endpoints` list agrees on, in the first
    declaration's order, so a listed name never advertises an endpoint that one of its
    deployments would reject.
    """
    declared: Final = tuple(endpoints for endpoints in declarations if endpoints is not None)
    if not declared:
        return ()
    return tuple(endpoint for endpoint in declared[0] if all(endpoint in other for other in declared[1:]))


def create_model_info_response(
    model_id: str,
    provider: str,
    include_metadata: bool = False,
    fallback_type: str | None = None,
    llm_router: Optional["Router"] = None,
    get_model_info: Callable[[str], ModelInfo] = litellm.get_model_info,
    team_id: str | None = None,
) -> ModelInfoResponse:
    """
    Create a standardized OpenAI-compatible model object.

    When include_metadata is true, attaches the model's configured fallbacks
    (resolved via the router under fallback_type, defaulting to "general").
    Raises HTTPException(400) for an unknown fallback_type.
    """
    from litellm.proxy.auth.model_checks import get_all_fallbacks

    base: Final[ModelInfoResponse] = {
        "id": model_id,
        "object": "model",
        "created": DEFAULT_MODEL_CREATED_AT_TIME,
        "owned_by": provider,
    }

    alias_target: Final = (
        resolve_model_group_alias(llm_router.registry().aliases(), model_id) if llm_router is not None else None
    )
    lookup_model: Final = alias_target if alias_target is not None else model_id

    listing_info: Final = (
        llm_router.registry().group(lookup_model, field="listing_info", team_id=team_id)
        if llm_router is not None
        else None
    )

    # One entry per distinct model behind the listed name; (None,) when the router knows
    # nothing about it, so the listed name is resolved on its own as before.
    deployment_models: Final[tuple[str | None, ...]] = (
        listing_info.cost_map_keys if listing_info is not None and listing_info.cost_map_keys else (None,)
    )
    listed_info: Final = _safe_get_model_info(lookup_model, get_model_info)
    candidate_sets: Final = tuple(
        _resolve_listing_model_info(
            deployment_model=deployment_model,
            listed_model=lookup_model,
            listed_info=listed_info,
            get_model_info=get_model_info,
        )
        for deployment_model in deployment_models
    )

    max_input_tokens: int | None = _group_token_limit(candidate_sets, "max_input_tokens")
    max_output_tokens: int | None = _group_token_limit(candidate_sets, "max_output_tokens")
    mode: Final = next(
        (
            m
            for m in (
                cast("Mapping[str, object]", info).get("mode")  # cast-ok: an entry need not carry "mode"
                for candidates in candidate_sets
                for info in candidates
            )
            if isinstance(m, str)
        ),
        None,
    )
    if mode is not None:
        base["mode"] = mode

    if listing_info is not None:
        if listing_info.max_input_tokens is not None:
            max_input_tokens = listing_info.max_input_tokens
        if listing_info.max_output_tokens is not None:
            max_output_tokens = listing_info.max_output_tokens

    if llm_router is not None:
        configured_mode: Final = llm_router.registry().group(lookup_model, field="mode")
        if isinstance(configured_mode, str):
            base["mode"] = configured_mode

    if max_input_tokens is not None:
        base["max_input_tokens"] = max_input_tokens
    if max_output_tokens is not None:
        base["max_output_tokens"] = max_output_tokens

    routable_endpoints: Final = (
        llm_router.registry().group(lookup_model, field="supported_endpoints", team_id=team_id)
        if llm_router is not None
        else ()
    )
    supported_endpoints: Final = _shared_supported_endpoints(
        routable_endpoints
        if routable_endpoints
        else (_declared_endpoints(candidates[0]) for candidates in candidate_sets if candidates)
    )
    listed: Final[ModelInfoResponse] = (
        {**base, "supported_endpoints": supported_endpoints} if supported_endpoints else base
    )

    if not include_metadata:
        return listed

    effective_fallback_type: Final = fallback_type if fallback_type is not None else "general"

    valid_fallback_types: Final = ["general", "context_window", "content_policy"]
    if effective_fallback_type not in valid_fallback_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid fallback_type. Must be one of: {valid_fallback_types}",
        )

    fallbacks: Final = get_all_fallbacks(
        model=model_id,
        llm_router=llm_router,
        fallback_type=effective_fallback_type,
    )
    return {**listed, "metadata": {"fallbacks": fallbacks}}


def validate_model_access(
    model_id: str,
    available_models: list[str],
) -> None:
    """
    Validate that a model is accessible to the user.
    Supports batch requests with comma-separated model IDs.

    Args:
        model_id: The model ID to validate (can be comma-separated for batch requests)
        available_models: List of models available to the user

    Raises:
        HTTPException: If the model is not accessible
    """
    # Handle batch requests with comma-separated models
    if "," in model_id:
        models: Final = [m.strip() for m in model_id.split(",")]
        inaccessible_models: Final = [m for m in models if m not in available_models]
        if inaccessible_models:
            raise HTTPException(
                status_code=404,
                detail="The following model(s) do not exist or are not accessible: {}".format(
                    ", ".join(inaccessible_models)
                ),
            )
    else:
        # Single model validation
        if model_id not in available_models:
            raise HTTPException(
                status_code=404,
                detail=f"The model `{model_id}` does not exist or is not accessible",
            )


_PRESERVED_NONE_FIELDS: Final[list[tuple[str, str]]] = [
    ("message", "content"),  # null when tool_calls present (issue #6677)
    ("message", "role"),  # always required by OpenAI spec
    ("message", "refusal"),
    ("delta", "content"),  # null in streaming chunks
]
_PRESERVED_NONE_CHOICE_FIELDS: Final = ("logprobs", *VLLM_CHOICE_FIELDS)
_PRESERVED_NONE_RESPONSE_FIELDS: Final = ("system_fingerprint",)


def model_dump_with_preserved_fields(
    obj: BaseModel,
    preserve_fields: list[str] | None = None,
    exclude_unset: bool = True,
) -> dict[str, object]:
    """
    Serialize a Pydantic model to a dictionary while preserving specific fields
    even if they are None.

    Explicit null values in the preserved field lists are restored after
    model_dump(exclude_none=True) strips them.

    Args:
        obj: The Pydantic BaseModel instance to serialize
        preserve_fields: Deprecated, kept for backward compatibility.
        exclude_unset: Whether to exclude fields that were not explicitly set

    Returns:
        Dictionary representation with None values excluded except for preserved fields
    """
    result: Final = cast(  # cast-ok: Pydantic model_dump returns serialized model fields
        dict[str, object],
        obj.model_dump(exclude_none=True, exclude_unset=exclude_unset),
    )

    for field_name in _PRESERVED_NONE_RESPONSE_FIELDS:
        if field_name not in result and field_name in getattr(obj, "model_fields_set", ()):
            result[field_name] = getattr(obj, field_name)

    choices: Final = cast(  # cast-ok: model_dump serializes choices as a list of dicts
        Sequence[dict[str, object]] | None,
        result.get("choices"),
    )
    if not choices:
        return result

    obj_choices: Final = cast(  # cast-ok: obj is duck-typed, choices is a list on ModelResponse
        Sequence[object],
        getattr(obj, "choices", ()),
    )
    for choice_obj, choice_dict in zip(obj_choices, choices):
        for sub_object, field_name in _PRESERVED_NONE_FIELDS:
            sub_dict = cast(  # cast-ok: message and delta dump as dicts
                dict[str, object] | None, choice_dict.get(sub_object)
            )
            if sub_dict is None:
                continue
            if field_name not in sub_dict:
                sub_obj = cast(  # cast-ok: getattr on a duck-typed choice
                    object | None, getattr(choice_obj, sub_object, None)
                )
                if sub_obj is not None and hasattr(sub_obj, field_name):
                    sub_dict[field_name] = getattr(sub_obj, field_name)

        for field_name in _PRESERVED_NONE_CHOICE_FIELDS:
            if field_name not in choice_dict and hasattr(choice_obj, field_name):
                choice_dict[field_name] = getattr(choice_obj, field_name)

    return result
