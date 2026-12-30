"""
Batch Rate Limiter Hook

This hook implements rate limiting for batch API requests by:
1. Reading batch input files to count requests and estimate tokens at submission
2. Validating actual usage from output files when batches complete
3. Integrating with the existing parallel request limiter infrastructure

## Integration & Calling
This hook is automatically registered and called by the proxy system.
See BATCH_RATE_LIMITER_INTEGRATION.md for complete integration details.

Quick summary:
- Add to PROXY_HOOKS in litellm/proxy/hooks/__init__.py
- Gets auto-instantiated on proxy startup via _add_proxy_hooks()
- async_pre_call_hook() fires on POST /v1/batches (batch submission)
- async_log_success_event() fires on GET /v1/batches/{id} (batch completion)
"""

import itertools
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, NoReturn, TypeAlias
from urllib.parse import parse_qs, urlsplit

import openai
from fastapi import HTTPException
from pydantic import Field, TypeAdapter, ValidationError
from typing_extensions import TypedDict

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.batches.batch_utils import extract_file_access_credentials
from litellm.constants import BATCH_TPD_DESCRIPTOR_SUFFIX, BATCH_TPD_WINDOW_SECONDS
from litellm.exceptions import RateLimitErrorCategory
from litellm.files.types import FileContentStreamingResult
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.file_id_codec import decode_model_from_file_id
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.managed_resources.isolation import can_access_resource
from litellm.models.managed_files import BatchInputFileSummary, LiteLLM_ManagedFileTable
from litellm.proxy._types import (
    ProxyErrorTypes,
    ProxyException,
    SpecialModelNames,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_utils import get_model_rate_limit_from_metadata
from litellm.proxy.common_utils.proxy_rate_limit_error import (
    ProxyRateLimitError,
    map_v3_rate_limit_type,
)
from litellm.proxy.hooks.batch_enqueued_tokens import (
    NO_BATCH_ENQUEUED_TOKEN_POOLS,
    BatchEnqueuedTokenLimits,
    BatchEnqueuedTokenOverLimit,
    BatchEnqueuedTokenPlan,
    BatchEnqueuedTokenReservation,
    BatchEnqueuedTokenScope,
    batch_enqueued_token_limits_apply,
    model_batch_enqueued_token_pools,
    plan_batch_enqueued_tokens,
    resolve_batch_enqueued_token_scopes,
)
from litellm.proxy.hooks.batch_input_file_summary import (
    MAX_BATCH_ROW_MODEL_CHARS,
    MAX_BATCH_ROW_MODELS,
    UploadReadability,
    copy_readabilities,
    run_batch_create_count,
    size_estimate_summary,
    summarize_batch_input,
    uploaded_file_readability,
)
from litellm.proxy.hooks.parallel_request_limiter_v3 import (
    ITPM_DESCRIPTOR_KEYS,
    OTPM_DESCRIPTOR_KEYS,
    ReservationWindowIdentity,
    WindowGuardedIncrement,
    atomic_check_and_increment_by_n,
    batch_rate_limit_descriptors,
    coalesce_rate_limit_descriptors,
    get_or_create_request_stash,
    no_max_tokens_output_floor,
    project_io_token_rate_limit_descriptors,
    resolve_model_group_alias_via_proxy_router,
    resolve_rate_limited_model,
)
from litellm.proxy.hooks.rate_limiter_utils import io_limit_entries, resolve_llm_provider_for_rate_limit
from litellm.redis.stores.rate_limits import RATE_LIMITS_TARGET, CounterIncrement, RateLimitScope
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import BatchInputFormat, HttpxBinaryResponseContent
from litellm.types.passthrough_endpoints.managed_id_rewriter import ManagedFileIdReader, ManagedFileRowsBySpelling
from litellm.types.utils import LlmProvidersSet

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    from litellm.caching.caching import DualCache
    from litellm.proxy.hooks.parallel_request_limiter_v3 import (
        ParallelRequestLimiterHook as _ParallelRequestLimiter,
    )
    from litellm.proxy.hooks.parallel_request_limiter_v3 import (
        RateLimitDescriptor as _RateLimitDescriptor,
    )
    from litellm.proxy.hooks.parallel_request_limiter_v3 import (
        RateLimitStatus as _RateLimitStatus,
    )
    from litellm.proxy.utils import InternalUsageCache as _InternalUsageCache
    from litellm.router import Router as _Router

    Span = _Span
    InternalUsageCache = _InternalUsageCache
    Router = _Router
    ParallelRequestLimiter = _ParallelRequestLimiter
    RateLimitStatus = _RateLimitStatus
    RateLimitDescriptor = _RateLimitDescriptor
else:
    Span = Any
    InternalUsageCache = Any
    Router = Any
    ParallelRequestLimiter = Any
    RateLimitStatus = dict[str, Any]
    RateLimitDescriptor = dict[str, Any]


_BATCH_BODY_ADAPTER: Final = TypeAdapter(dict[str, object])
_WINDOW_START_ADAPTER: Final[TypeAdapter[int | float | str | None]] = TypeAdapter(int | float | str | None)


class _FileContentFetchKwargs(TypedDict, total=False, extra_items=object):
    pass


def _batch_create_routing_model(data: Mapping[str, object]) -> str | None:
    body_model: Final = data.get("model")
    if isinstance(body_model, str) and body_model:
        return body_model
    proxy_server_request: Final = data.get("proxy_server_request")
    if not isinstance(proxy_server_request, Mapping):
        return None
    request_line: Final = _BATCH_BODY_ADAPTER.validate_python(proxy_server_request)
    url: Final = request_line.get("url")
    query_model: Final = (
        parse_qs(urlsplit(url).query, keep_blank_values=True).get("model", [None])[-1] if isinstance(url, str) else None
    )
    if query_model:
        return query_model
    headers: Final = request_line.get("headers")
    header_model: Final = (
        _BATCH_BODY_ADAPTER.validate_python(headers).get("x-litellm-model") if isinstance(headers, Mapping) else None
    )
    return header_model if isinstance(header_model, str) and header_model else None


async def _model_less_alias_by_row_model(
    user_api_key_dict: UserAPIKeyAuth | None,
    custom_llm_provider: str,
    data: Mapping[str, object],
    summary: BatchInputFileSummary,
) -> Mapping[str, str]:
    from litellm.proxy.openai_files_endpoints.common_utils import model_less_alias_by_row_model
    from litellm.proxy.proxy_server import llm_router

    if user_api_key_dict is None:
        return MappingProxyType({})
    return await model_less_alias_by_row_model(
        llm_router,
        user_api_key_dict,
        custom_llm_provider,
        data,
        tuple(group.row_model for group in summary.row_groups if group.row_model is not None),
    )


def _batch_create_provider(data: Mapping[str, object]) -> str:
    """The provider a model-less batch create goes to, which the batches endpoint resolves into the body first."""
    provider: Final = data.get("custom_llm_provider")
    return provider if isinstance(provider, str) and provider in LlmProvidersSet else "openai"


IncrementAmounts: TypeAlias = dict[Literal["requests", "tokens"], int]


class BatchFileUsage(LiteLLMBaseModel):
    """
    Internal model for batch file usage tracking, used for batch rate limiting
    """

    total_tokens: int
    request_count: int
    output_tokens: int = 0
    # Keyed by the models each row is charged to (its own `body.model`, and the
    # alias a model-routed upload routed by), distinct from `total_tokens`/
    # `output_tokens` (the whole-file totals charged to the file-bound/
    # top-level routing model's key/team/model limits). A batch's rows can
    # each target a different model, so the project's per-model ITPM/OTPM
    # quota for a row's actual model must be charged with that row's own
    # tokens -- see `_create_project_io_descriptors_for_models`.
    per_model_usage: dict[tuple[str, ...], dict[str, int]] = Field(default_factory=dict)


def _rows_were_rewritten_on_upload(input_file_id: str) -> bool:
    from litellm.proxy.openai_files_endpoints.common_utils import is_base64_encoded_unified_file_id

    return bool(is_base64_encoded_unified_file_id(input_file_id))


def _usage_of(
    file_id: str,
    summary: BatchInputFileSummary,
    routing_alias_by_row_model: Mapping[str, str],
    output_floor: int,
) -> tuple[BatchFileUsage, frozenset[tuple[str, ...]]]:
    """The batch's usage under this caller's limits, and the names each row's model can be allowed by, read from a row
    count."""
    if summary.too_many_row_models:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Batch input file {file_id} names more than {MAX_BATCH_ROW_MODELS} different models, or a model "
                f"name longer than {MAX_BATCH_ROW_MODEL_CHARS} characters, so LiteLLM did not create the batch. Split "
                "its rows into files that each name fewer models."
            ),
        )
    named: Final = tuple(
        (
            tuple(dict.fromkeys((routing_alias_by_row_model.get(group.row_model, group.row_model), group.row_model))),
            group,
        )
        for group in summary.row_groups
        if group.row_model is not None
    )
    return (
        BatchFileUsage(
            total_tokens=sum(group.input_tokens for group in summary.row_groups),
            request_count=sum(group.request_count for group in summary.row_groups),
            output_tokens=sum(
                group.capped_output_tokens + output_floor * group.uncapped_outputs for group in summary.row_groups
            ),
            per_model_usage={
                charged_to: {
                    "total_tokens": group.input_tokens,
                    "output_tokens": group.capped_output_tokens + output_floor * group.uncapped_outputs,
                    "request_count": group.request_count,
                }
                for charged_to, group in named
            },
        ),
        frozenset(charged_to for charged_to, _ in named),
    )


def _summary_of_content(file_id: str, file_content: object) -> BatchInputFileSummary:
    content: Final = getattr(file_content, "content", None)
    if not isinstance(content, bytes):
        raise ValueError(f"Expected bytes content from file retrieval for {file_id}, got {type(content)}")
    return summarize_batch_input(
        content,
        file_content.batch_input_format
        if isinstance(file_content, HttpxBinaryResponseContent)
        else BatchInputFormat.UNKNOWN,
    )


def _canonical_file_id(file_id: str) -> str:
    from litellm.proxy.openai_files_endpoints.common_utils import encode_file_id_with_model, get_original_file_id

    model: Final = decode_model_from_file_id(file_id)
    return file_id if model is None else encode_file_id_with_model(get_original_file_id(file_id), model)


def _file_access_denied(file_id: str, user_api_key_dict: UserAPIKeyAuth) -> HTTPException:
    return HTTPException(
        status_code=403,
        detail=f"User {user_api_key_dict.user_id} does not have access to the file {file_id}",
    )


def _ensure_recorded_owner(
    row: LiteLLM_ManagedFileTable | None, file_id: str, user_api_key_dict: UserAPIKeyAuth | None
) -> None:
    if row is None or user_api_key_dict is None:
        return
    if not can_access_resource(
        user_api_key_dict=user_api_key_dict, created_by=row.created_by, resource_team_id=row.team_id
    ):
        raise _file_access_denied(file_id, user_api_key_dict)


async def _recorded_rows(file_id: str, parent_otel_span: "Span | None") -> Sequence[LiteLLM_ManagedFileTable]:
    from litellm.proxy.proxy_server import proxy_logging_obj

    exact: Final = await _managed_file_row(_canonical_file_id(file_id), parent_otel_span)
    if exact is not None:
        return (exact,)
    managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files") if proxy_logging_obj else None
    if not isinstance(managed_files_obj, ManagedFileRowsBySpelling):
        return ()
    return await managed_files_obj.managed_file_rows_for_provider_file_id(file_id)


async def _recorded_rows_if_reachable(
    file_id: str, parent_otel_span: "Span | None"
) -> Sequence[LiteLLM_ManagedFileTable]:
    """The ownership rows of a file its provider serves back, or none when the file table cannot be read, since such
    a file is counted from the provider and never needed the table."""
    try:
        return await _recorded_rows(file_id, parent_otel_span)
    except Exception as e:  # noqa: BLE001  # an unreachable file table must not refuse a file the provider serves
        verbose_proxy_logger.warning("Could not read the recorded owner of batch input file %s: %s", file_id, e)
        return ()


def _estimated_when_unread(readabilities: Sequence[UploadReadability]) -> bool:
    return bool(readabilities) and "served" not in readabilities


async def _managed_file_row(file_id: str, parent_otel_span: "Span | None") -> LiteLLM_ManagedFileTable | None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files") if proxy_logging_obj else None
    if not isinstance(managed_files_obj, ManagedFileIdReader):
        return None
    return await managed_files_obj.get_unified_file_id(file_id, parent_otel_span)


def _answered_status(raised: BaseException | None) -> int | None:
    match raised:
        case openai.APIStatusError():
            return raised.status_code
        case BaseLLMException(status_code_is_synthesized=False):
            return raised.status_code
        case _:
            return None


def _provider_status(error: Exception) -> int | None:
    return next(
        (status for status in (_answered_status(error), _answered_status(error.__cause__)) if status is not None),
        None,
    )


_REUPLOAD_ADVICE: Final = (
    "A provider that never serves back an uploaded file, such as Gemini, can only be checked when the file is "
    "uploaded through LiteLLM, so upload it through LiteLLM again and create the batch again."
)
_CHECK_FILE_ADVICE: Final = "Check that the file still exists at the provider and that this key can use it."
_PROVIDER_BACK_ADVICE: Final = "Create the batch again once the provider serves the file."
_RETRY_ADVICE: Final = "Create the batch again, and check the proxy logs if it keeps failing."


class UnreadableBatchInputFile(HTTPException):
    pass


def _read_through_the_batch_deployment(input_file_id: str, data: Mapping[str, object]) -> bool:
    from litellm.proxy.proxy_server import llm_router

    model: Final = decode_model_from_file_id(input_file_id) or _batch_create_routing_model(data)
    return (
        model is not None
        and llm_router is not None
        and llm_router.registry().credentials(model, form="with_provider") is not None
    )


def _raise_if_the_named_provider_is_not_a_string(input_file_id: str, data: Mapping[str, object]) -> None:
    provider: Final = data.get("custom_llm_provider")
    if provider is None or isinstance(provider, str):
        return
    if decode_model_from_file_id(input_file_id) is None and _batch_create_routing_model(data) is None:
        raise HTTPException(
            status_code=400, detail=f"custom_llm_provider must be a string, got {type(provider).__name__}"
        )


def _raise_if_the_routing_model_is_unknown(input_file_id: str, data: Mapping[str, object]) -> None:
    from litellm.proxy.openai_files_endpoints.common_utils import get_credentials_for_model
    from litellm.proxy.proxy_server import llm_router

    if decode_model_from_file_id(input_file_id) is not None:
        return
    routing_model: Final = _batch_create_routing_model(data)
    if routing_model is not None and llm_router is not None:
        get_credentials_for_model(llm_router=llm_router, model_id=routing_model, operation_context="batch creation")


def _unreadable_batch_input_file(
    file_id: str, status_code: int, advice: str, provider_status: int | None = None
) -> UnreadableBatchInputFile:
    provider_answer: Final = f" The provider answered {provider_status}." if provider_status is not None else ""
    return UnreadableBatchInputFile(
        status_code=status_code,
        detail=(
            f"LiteLLM could not read batch input file {file_id} to check it against the batch limits and model "
            f"access rules that apply to this request, so it did not create the batch.{provider_answer} {advice}"
        ),
    )


def _refused_before_reaching_the_provider(error: Exception) -> bool:
    """The provider SDK refused the read before calling the provider, such as for missing credentials, which the batch
    create would meet too, so the caller gets that refusal instead of advice to retry."""
    return isinstance(error, openai.OpenAIError) and not isinstance(error, openai.APIError)


def _sdk_refusal(error: Exception) -> HTTPException:
    return HTTPException(status_code=500, detail=str(error))


def _raise_read_refusal(file_id: str, error: Exception, reupload: bool) -> NoReturn:
    if _refused_before_reaching_the_provider(error):
        raise _sdk_refusal(error) from error
    raise _provider_read_refusal(file_id, error, reupload) from error


def _provider_read_refusal(file_id: str, error: Exception, reupload: bool) -> UnreadableBatchInputFile:
    provider_status: Final = _provider_status(error)
    refused_by_provider: Final = provider_status is not None and 400 <= provider_status < 500 and provider_status != 429
    return _unreadable_batch_input_file(
        file_id,
        400 if refused_by_provider else 503,
        (_REUPLOAD_ADVICE if reupload else _CHECK_FILE_ADVICE) if refused_by_provider else _PROVIDER_BACK_ADVICE,
        provider_status,
    )


def _recorded_size(row: LiteLLM_ManagedFileTable | None) -> int:
    return row.file_object.bytes if row is not None and row.file_object is not None else 0


def _size_estimate(file_id: str, size_bytes: int, row_model: str | None) -> BatchInputFileSummary:
    if not size_bytes:
        raise _unreadable_batch_input_file(file_id, 400, _REUPLOAD_ADVICE)
    return size_estimate_summary(size_bytes, row_model)


async def _provider_file_size(file_id: str, provider_file_id: str, fetch_kwargs: Mapping[str, object]) -> int:
    try:
        file_object: Final = await litellm.afile_retrieve(
            file_id=provider_file_id, **_FileContentFetchKwargs(**fetch_kwargs)
        )
    except Exception as e:  # noqa: BLE001  # any failed lookup refuses the batch, with the provider's status kind
        _raise_read_refusal(file_id, e, reupload=True)
    return file_object.bytes or 0


async def _downloaded_batch_input(
    provider_file_id: str, fetch_kwargs: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth | None
) -> HttpxBinaryResponseContent | FileContentStreamingResult | Exception:
    try:
        return await litellm.afile_content(
            file_id=provider_file_id,
            user_api_key_dict=user_api_key_dict,
            **_FileContentFetchKwargs(**fetch_kwargs),
        )
    except Exception as e:  # noqa: BLE001  # the caller decides whether a failed read refuses or estimates
        return e


def _key_and_team_io_token_limits(
    user_api_key_dict: UserAPIKeyAuth, limit: Literal["model_itpm_limit", "model_otpm_limit"]
) -> tuple[int, ...]:
    own: Final = io_limit_entries(
        user_api_key_dict.metadata,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # UserAPIKeyAuth.metadata is a bare dict
        limit,
    )
    inherited: Final = io_limit_entries(
        user_api_key_dict.team_metadata if user_api_key_dict.team_id is not None else None, limit
    )
    return (*own.values(), *(value for model, value in inherited.items() if model not in own))


def _deployment_model_name_via_proxy_router(model: str) -> str | None:
    from litellm.proxy.proxy_server import llm_router

    deployment: Final = None if llm_router is None else llm_router.registry().deployment(model)
    return None if deployment is None else deployment.model_name


def model_batch_enqueued_token_pools_via_proxy_router() -> Mapping[str, int]:
    from litellm.proxy.proxy_server import llm_router

    if llm_router is None:
        return NO_BATCH_ENQUEUED_TOKEN_POOLS
    return model_batch_enqueued_token_pools(llm_router.registry().all())


def batch_model_group_of(
    model: str,
    deployment_model_name: Callable[[str], str | None],
    model_group_resolver: Callable[[str], str | None],
) -> str:
    named_model: Final = deployment_model_name(model) or model
    rate_limited: Final = resolve_rate_limited_model(named_model, model_group_resolver)
    return rate_limited.group if rate_limited is not None else named_model


def batch_model_group_via_proxy_router(model: str) -> str:
    return batch_model_group_of(
        model, _deployment_model_name_via_proxy_router, resolve_model_group_alias_via_proxy_router
    )


def _row_tokens_by_serving_model(
    row_usage: Iterable[tuple[tuple[str, ...], Mapping[str, int]]],
) -> Mapping[str, int]:
    charged: Final = tuple((serving_model, usage.get("total_tokens", 0)) for (serving_model, *_), usage in row_usage)
    return MappingProxyType({model: sum(tokens for m, tokens in charged if m == model) for model, _ in charged})


def wildcard_route_of(router: "Router", model: str) -> str | None:
    if router.registry().deployments(model, source="all"):
        return None
    routes: Final = router.registry().deployments(model, source="wildcard")
    return next((name for name in (route.get("model_name") for route in routes) if isinstance(name, str)), None)


def _wildcard_route_via_proxy_router(model: str) -> str | None:
    from litellm.proxy.proxy_server import llm_router

    return None if llm_router is None else wildcard_route_of(llm_router, model)


def batch_pool_group_of(
    model: str, model_group_of: Callable[[str], str], wildcard_route: Callable[[str], str | None]
) -> str:
    group: Final = model_group_of(model)
    return wildcard_route(group) or group


def batch_pool_group_via_proxy_router(model: str) -> str:
    return batch_pool_group_of(model, batch_model_group_via_proxy_router, _wildcard_route_via_proxy_router)


class _PROXY_BatchRateLimiter(CustomLogger):
    """
    Rate limiter for batch API requests.

    Handles rate limiting at two points:
    1. Batch submission - reads input file and reserves capacity
    2. Batch completion - reads output file and adjusts for actual usage
    """

    def __init__(
        self,
        internal_usage_cache: InternalUsageCache,
        parallel_request_limiter: ParallelRequestLimiter,
        time_provider: Callable[[], datetime] | None = None,
        deployment_model_name: Callable[[str], str | None] = _deployment_model_name_via_proxy_router,
        model_batch_enqueued_token_pools: Callable[[], Mapping[str, int]] = (
            model_batch_enqueued_token_pools_via_proxy_router
        ),
        wildcard_route: Callable[[str], str | None] = _wildcard_route_via_proxy_router,
    ):
        """
        Initialize the batch rate limiter.

        Note: These dependencies are automatically injected by ProxyLogging._add_proxy_hooks()
        when this hook is registered in PROXY_HOOKS. See BATCH_RATE_LIMITER_INTEGRATION.md.

        Args:
            internal_usage_cache: Cache for storing rate limit data (auto-injected)
            parallel_request_limiter: Existing rate limiter to integrate with (needs custom injection)
            time_provider: Clock used for rate limit reset times (defaults to ``datetime.now``)
            deployment_model_name: Model name of the deployment a batch names by id, else None
            model_batch_enqueued_token_pools: Each model group's shared enqueued-token pool
            wildcard_route: Name of the wildcard route serving a model no named deployment serves, else None
        """
        self.internal_usage_cache = internal_usage_cache
        self.parallel_request_limiter = parallel_request_limiter
        self._time_provider: Final = time_provider or datetime.now
        self._deployment_model_name: Final = deployment_model_name
        self._model_batch_enqueued_token_pools: Final = model_batch_enqueued_token_pools
        self._wildcard_route: Final = wildcard_route
        self._warned_unsupported_model_skip = False
        self._warned_opt_out_skips_pools = False

    def _get_file_bound_batch_model(self, data: Mapping[str, object]) -> str | None:
        """Resolve the model bound to the batch input file ID.

        ``create_batch`` routes a file-bound id (model-embedded ``file-...`` or
        unified managed file) on that bound model and ignores the top-level
        ``model``, so this is the authoritative routing model whenever the file
        binds one. The provider is then read from that deployment's trusted
        credentials for the provider-level skip decision.
        """
        input_file_id: Final = data.get("input_file_id")
        if not isinstance(input_file_id, str) or not input_file_id:
            return None

        from litellm.proxy.openai_files_endpoints.common_utils import (
            decode_model_from_file_id,
            get_models_from_unified_file_id,
            is_base64_encoded_unified_file_id,
        )

        model_from_file_id: Final = decode_model_from_file_id(input_file_id)
        if model_from_file_id:
            return model_from_file_id

        unified_file_id: Final = is_base64_encoded_unified_file_id(input_file_id)
        if unified_file_id:
            target_model_names: Final = get_models_from_unified_file_id(unified_file_id)
            if target_model_names:
                return target_model_names[0]

        return None

    def _get_batch_routing_model(self, data: Mapping[str, object]) -> str | None:
        """Resolve the deployment/model used for this batch from request data.

        Mirrors ``create_batch`` routing precedence: a model bound to the input
        file id wins over the top-level ``model``, because the batch endpoint
        ignores the top-level model for file-bound ids. Resolving the provider
        skip from the top-level model first would let a caller point ``model``
        at a skip-listed provider while the file routes a rate-limited one.
        """
        file_bound_model: Final = self._get_file_bound_batch_model(data)
        if file_bound_model:
            return file_bound_model

        return _batch_create_routing_model(_BATCH_BODY_ADAPTER.validate_python(data))

    def _routing_alias_by_row_model(self, routing_alias: str | None) -> Mapping[str, str]:
        """Map the model a model-routed upload writes into its rows back to the alias it routed by.

        A key's allowlist and project quotas name the proxy alias, while the uploaded
        rows name the deployment's model. A row that maps here runs on the alias's own
        deployment, so the alias is what the key has to be granted. Its project quota is
        charged to the alias and to the model the row names, since the uploaded file no
        longer says which of the two the caller wrote.
        """
        from litellm.proxy.openai_files_endpoints.common_utils import (
            batch_row_model_for_deployment,
            get_credentials_for_model,
        )
        from litellm.proxy.proxy_server import llm_router

        if routing_alias is None or llm_router is None:
            return MappingProxyType({})
        try:
            credentials: Final = get_credentials_for_model(
                llm_router=llm_router,
                model_id=routing_alias,
                operation_context="batch input file read (rate limiting)",
            )
        except HTTPException:
            return MappingProxyType({})
        deployment_model: Final = credentials.get("model")
        provider: Final = credentials.get("custom_llm_provider")
        if not isinstance(deployment_model, str) or not isinstance(provider, str):
            return MappingProxyType({})
        return MappingProxyType({batch_row_model_for_deployment(deployment_model, provider): routing_alias})

    def _resolve_batch_provider(self, batch_model: str | None) -> str | None:
        """Resolve the provider from the deployment that serves ``batch_model``.

        The provider is read from trusted router credentials rather than the
        user-supplied ``custom_llm_provider`` request field, so a caller cannot
        spoof a skip-listed provider to bypass batch rate limiting.
        """
        if not batch_model:
            return None

        from litellm.proxy.openai_files_endpoints.common_utils import (
            get_credentials_for_model,
        )
        from litellm.proxy.proxy_server import llm_router

        if llm_router is None:
            return None

        try:
            credentials: Final = get_credentials_for_model(
                llm_router=llm_router,
                model_id=batch_model,
                operation_context="batch input file read (rate limiting)",
            )
        except HTTPException:
            return None

        provider: Final = credentials.get("custom_llm_provider")
        return provider if isinstance(provider, str) and provider else None

    async def _create_batch_rate_limit_descriptors(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        data: Mapping[str, object],
    ) -> list["RateLimitDescriptor"]:
        """Build the standard key/user/team/model descriptor list a batch is charged against.

        Deliberately excludes the project-scoped ITPM/OTPM descriptors: those
        are charged per the JSONL row's own `body.model` once the file is
        parsed (`_create_project_io_descriptors_for_models`), not the
        file-bound/top-level routing model this function resolves. Charging
        project quotas here would let a caller bind the file to a model
        without a quota while rows execute against a quota-limited model.

        Scopes with a ``tpd_limit`` (key, team, end user) are charged against a
        daily token descriptor instead of their per-minute RPM/TPM descriptor,
        because a batch's rows are scheduled by the provider and never share a
        minute with the submission. The daily descriptor uses its own key so
        its 24h window never collides with the online limiter's counters.
        """
        return await batch_rate_limit_descriptors(self.parallel_request_limiter, user_api_key_dict, data)

    @staticmethod
    def _project_has_any_io_token_limits(user_api_key_dict: UserAPIKeyAuth) -> bool:
        """True when the project has any per-model ITPM/OTPM quota configured.

        Used to stop the "skip batch input file processing" fast path from
        bypassing a project quota configured for a model other than the
        batch's file-bound/top-level routing model: the row models that
        actually drive execution and billing aren't known until the JSONL
        is parsed, so the file must be read whenever *any* model could be
        quota-limited, not only when the routing model itself is.
        """
        return bool(
            user_api_key_dict.project_id is not None
            and (
                get_model_rate_limit_from_metadata(user_api_key_dict, "project_metadata", "model_itpm_limit")
                or get_model_rate_limit_from_metadata(user_api_key_dict, "project_metadata", "model_otpm_limit")
            )
            or _key_and_team_io_token_limits(user_api_key_dict, "model_itpm_limit")
            or _key_and_team_io_token_limits(user_api_key_dict, "model_otpm_limit")
        )

    async def _create_project_io_descriptors_for_models(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        per_model_usage: Mapping[tuple[str, ...], Mapping[str, int]],
        *,
        include_project_io_limits: bool,
    ) -> tuple[list["RateLimitDescriptor"], list[IncrementAmounts]]:  # mutable-ok: callers extend these lists
        """Build key, team and project ITPM/OTPM descriptors charged against each row's own model.

        One descriptor pair per distinct project counter the JSONL's rows are
        charged to, incremented by the usage of every row charged to it -- never
        the whole-batch total -- so a quota-limited model can't hide behind an
        unlimited routing model, an unrelated model's rows can't inflate a
        different model's counter, and rows whose names share one counter add
        to it once, held to the lowest limit any of those names sets.
        include_project_io_limits=False leaves project metadata unread.
        """
        scoped: Final = (
            user_api_key_dict
            if include_project_io_limits
            else user_api_key_dict.model_copy(update={"project_id": None, "project_metadata": None})
        )
        charges: Final = tuple(
            itertools.chain.from_iterable(
                [await self._project_io_charges(scoped, models, usage) for models, usage in per_model_usage.items()]
            )
        )
        descriptors: Final = coalesce_rate_limit_descriptors(tuple(descriptor for descriptor, _ in charges))
        return (
            list(descriptors),
            [
                {
                    "requests": 0,
                    "tokens": sum(
                        tokens
                        for charged, tokens in charges
                        if (charged["key"], charged["value"]) == (descriptor["key"], descriptor["value"])
                    ),
                }
                for descriptor in descriptors
            ],
        )

    async def _project_io_charges(
        self, user_api_key_dict: UserAPIKeyAuth, models: Sequence[str], usage: Mapping[str, int]
    ) -> tuple[tuple["RateLimitDescriptor", int], ...]:
        # Each name's quotas come from the limiter on their own, so a counter the alias and the row's model
        # share is merged here and charged with the row's usage once.
        model_descriptors: Final = coalesce_rate_limit_descriptors(
            tuple(
                itertools.chain.from_iterable(
                    [
                        await project_io_token_rate_limit_descriptors(
                            self.parallel_request_limiter, user_api_key_dict, model
                        )
                        for model in models
                    ]
                )
            )
        )
        return tuple(
            (
                descriptor,
                usage.get("output_tokens", 0)
                if descriptor["key"] in OTPM_DESCRIPTOR_KEYS
                else usage.get("total_tokens", 0),
            )
            for descriptor in model_descriptors
        )

    async def _should_skip_batch_input_file_processing(
        self,
        data: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        has_enqueued_scopes: bool = False,
    ) -> tuple[bool, list["RateLimitDescriptor"] | None]:
        """
        Skip downloading batch input files when the operator disabled batch
        input-file rate limiting, when the batch runs entirely on a skip-listed
        provider, or when there is nothing to enforce (no applicable rate
        limits).

        A skip is only honored for keys with unrestricted model access. When
        the key has a model allowlist, the JSONL must still be downloaded so
        ``_enforce_batch_file_model_access`` can validate every ``body.model``
        entry, otherwise a restricted key could smuggle unauthorized models
        into the file via an admin-configured skip.

        The skip is never keyed on a specific model name. The models a batch
        actually runs are its JSONL ``body.model`` entries, and any model
        identifier the caller can influence (the top-level ``model`` or the
        unsigned model embedded in a ``file-...`` id) can be pointed at a
        skip-listed deployment while the file routes a different, rate-limited
        model. The provider skip is safe because the provider is read from the
        routing deployment's trusted credentials and the batch is constrained
        to run on that provider.

        The no-limits check also treats any project-configured ITPM/OTPM
        quota as an applicable limit, even when it isn't scoped to the
        routing model: a row can target a different, quota-limited model,
        and that isn't knowable without parsing the JSONL.

        Returns ``(should_skip, descriptors)`` where ``descriptors`` is the
        rate-limit descriptor list computed for the no-limits check, so the
        caller can reuse it for counter enforcement without recomputing.
        """
        from litellm.proxy.proxy_server import general_settings

        self._warn_if_unsupported_model_skip_configured(general_settings)

        if self._key_requires_batch_model_access_check(user_api_key_dict):
            return (
                await self._only_the_managed_file_target_check_applies(data, user_api_key_dict, has_enqueued_scopes),
                None,
            )

        if general_settings.get("disable_batch_input_file_rate_limiting") is True:
            self._warn_once_that_an_opt_out_skips_pools("disable_batch_input_file_rate_limiting")
            return True, None

        skip_providers: Final = general_settings.get("skip_batch_input_file_rate_limiting_for_providers") or []
        if skip_providers:
            batch_provider: Final = self._resolve_batch_provider(self._get_batch_routing_model(data))
            if batch_provider and batch_provider in skip_providers:
                verbose_proxy_logger.debug("Skipping batch input file processing for provider=%s", batch_provider)
                self._warn_once_that_an_opt_out_skips_pools("skip_batch_input_file_rate_limiting_for_providers")
                return True, None

        descriptors: Final = await self._create_batch_rate_limit_descriptors(
            user_api_key_dict=user_api_key_dict,
            data=data,
        )
        if (
            not has_enqueued_scopes
            and not self._has_applicable_batch_rate_limits(descriptors)
            and not self._project_has_any_io_token_limits(user_api_key_dict)
        ):
            verbose_proxy_logger.debug("Skipping batch input file processing: no rate limits configured")
            return True, None

        return False, descriptors

    async def _only_the_managed_file_target_check_applies(
        self, data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth, has_enqueued_scopes: bool
    ) -> bool:
        """
        Check a managed batch file's allowed models without reading it, when a model list is the key's only batch rule.

        A managed file's allowed models come from its id, never from its rows, so with no limit to charge the file
        never needs reading, and a provider that cannot serve it back never blocks the batch.
        """
        from litellm.llms.base_llm.files.transformation import BaseFileEndpoints
        from litellm.proxy.openai_files_endpoints.common_utils import (
            get_models_from_unified_file_id,
            is_base64_encoded_unified_file_id,
        )
        from litellm.proxy.proxy_server import proxy_logging_obj

        input_file_id: Final = data.get("input_file_id")
        decoded_file_id: Final = (
            is_base64_encoded_unified_file_id(input_file_id) if isinstance(input_file_id, str) else False
        )
        target_model_names: Final = get_models_from_unified_file_id(decoded_file_id) if decoded_file_id else []
        managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files") if proxy_logging_obj else None
        if not isinstance(input_file_id, str) or not target_model_names:
            return False
        if not isinstance(managed_files_obj, BaseFileEndpoints):
            return False
        if has_enqueued_scopes or self._project_has_any_io_token_limits(user_api_key_dict):
            return False
        if self._has_applicable_batch_rate_limits(
            await self._create_batch_rate_limit_descriptors(user_api_key_dict=user_api_key_dict, data=data)
        ):
            return False
        await self._check_managed_file_ownership(managed_files_obj, input_file_id, user_api_key_dict)
        await self._enforce_batch_file_model_access(
            user_api_key_dict=user_api_key_dict, target_model_names=target_model_names
        )
        return True

    def _warn_once_that_an_opt_out_skips_pools(self, setting: str) -> None:
        if self._warned_opt_out_skips_pools or not self._model_batch_enqueued_token_pools():
            return
        self._warned_opt_out_skips_pools = True
        verbose_proxy_logger.warning(
            "general_settings.%s skips reading batch input files, so the batches it skips are not counted "
            "against any model_info.batch_enqueued_token_limit pool.",
            setting,
        )

    def _warn_if_unsupported_model_skip_configured(self, general_settings: Mapping[str, object]) -> None:
        """Warn once that ``skip_batch_input_file_rate_limiting_for_models`` is a no-op.

        A per-model skip is intentionally not honored because the model a batch
        runs on is caller-influenced and can be pointed at a skip-listed
        deployment while the JSONL routes a different, rate-limited model.
        """
        if self._warned_unsupported_model_skip:
            return
        if general_settings.get("skip_batch_input_file_rate_limiting_for_models"):
            self._warned_unsupported_model_skip = True
            verbose_proxy_logger.warning(
                "general_settings.skip_batch_input_file_rate_limiting_for_models is not "
                "supported and has no effect. Use "
                "skip_batch_input_file_rate_limiting_for_providers or "
                "disable_batch_input_file_rate_limiting instead."
            )

    @staticmethod
    def _key_requires_batch_model_access_check(
        user_api_key_dict: UserAPIKeyAuth,
    ) -> bool:
        """True when the key may only call a subset of models (JSONL must be checked)."""
        models: Final = user_api_key_dict.models or []
        if "*" in models:
            return False
        if SpecialModelNames.all_proxy_models.value in models:
            return False
        if user_api_key_dict.access_group_ids:
            return True
        if not models:
            return False
        return True

    @staticmethod
    def _has_applicable_batch_rate_limits(
        descriptors: list["RateLimitDescriptor"],
    ) -> bool:
        for descriptor in descriptors:
            rate_limit = descriptor.get("rate_limit") or {}
            if (
                rate_limit.get("requests_per_unit") is not None
                or rate_limit.get("tokens_per_unit") is not None
                or rate_limit.get("max_parallel_requests") is not None
            ):
                return True
        return False

    async def _resolve_batch_input_file_fetch_params(
        self,
        file_id: str,
        custom_llm_provider: str,
        data: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth | None = None,
    ) -> tuple[str, dict[str, object]]:
        """
        Map proxy-facing file IDs to provider file IDs and credentials.

        Model-embedded IDs (``file-<base64>``) are not unified managed-file IDs;
        without decoding them, ``afile_content`` is called with the encoded ID
        and the upstream provider returns 404.
        """
        from litellm.proxy.openai_files_endpoints.common_utils import (
            decode_model_from_file_id,
            explicit_request_credentials,
            get_credentials_for_model,
            get_original_file_id,
            model_less_provider_credentials,
        )
        from litellm.proxy.proxy_server import llm_router

        fetch_kwargs: Final[dict[str, object]] = {
            "custom_llm_provider": custom_llm_provider,
        }

        model_from_file_id: Final = decode_model_from_file_id(file_id)
        if model_from_file_id:
            if llm_router is not None:
                file_model_credentials: Final = get_credentials_for_model(
                    llm_router=llm_router, model_id=model_from_file_id, operation_context="batch creation"
                )
                fetch_kwargs.update(extract_file_access_credentials(file_model_credentials))
                fetch_kwargs["model"] = model_from_file_id
                file_model_provider: Final = file_model_credentials.get("custom_llm_provider")
                if file_model_provider:
                    fetch_kwargs["custom_llm_provider"] = file_model_provider
            return get_original_file_id(file_id), fetch_kwargs

        request_model: Final = _batch_create_routing_model(data)
        if request_model is not None:
            if llm_router is not None:
                try:
                    credentials = get_credentials_for_model(
                        llm_router=llm_router,
                        model_id=request_model,
                        operation_context="batch input file read (rate limiting)",
                    )
                    fetch_kwargs.update(extract_file_access_credentials(credentials))
                    fetch_kwargs["model"] = request_model
                    provider = credentials.get("custom_llm_provider")
                    if provider:
                        fetch_kwargs["custom_llm_provider"] = provider
                except HTTPException:
                    pass
            return file_id, fetch_kwargs

        team_credentials: Final = (
            await model_less_provider_credentials(llm_router, user_api_key_dict, custom_llm_provider)
            if user_api_key_dict is not None
            else None
        )
        fetch_kwargs.update(
            extract_file_access_credentials({**(team_credentials or {}), **explicit_request_credentials(data)})
        )
        return file_id, fetch_kwargs

    async def _reserve_batch_enqueued_tokens(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        data: Mapping[str, object],
        batch_usage: BatchFileUsage,
        scopes: tuple[BatchEnqueuedTokenScope, ...],
    ) -> None:
        """Reserve the batch's estimated tokens against the caller's enqueued-token allowance.

        Runs instead of the per-minute counter charge when the key or team opted
        in via ``batch_enqueued_token_limit`` metadata, or the project limits the
        batch's routing model via ``model_batch_enqueued_token_limit``; otherwise it
        runs alongside the normal counters. The reservation
        is stashed on the request so the v3 limiter's post-call hooks can
        persist it (keyed by the provider batch id) and refund it when the
        batch reaches a terminal state.
        """
        outcome: Final = await self.parallel_request_limiter.batch_enqueued_token_store.reserve(
            tokens=batch_usage.total_tokens,
            scopes=scopes,
            litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
        )
        match outcome:
            case BatchEnqueuedTokenOverLimit():
                self._raise_enqueued_limit_error(over_limit=outcome, data=data, batch_usage=batch_usage)
            case BatchEnqueuedTokenReservation():
                get_or_create_request_stash().batch_enqueued_reservation = outcome

    async def _refund_enqueued_reservation_if_rejected(
        self, user_api_key_dict: UserAPIKeyAuth, check: Awaitable[None]
    ) -> None:
        """Run a check that follows the enqueued-token reservation, refunding the reservation if it rejects the batch."""
        try:
            await check
        except HTTPException:
            stash: Final = get_or_create_request_stash()
            if stash.batch_enqueued_reservation is not None:
                await self.parallel_request_limiter.batch_enqueued_token_store.refund(
                    reservation=stash.batch_enqueued_reservation,
                    litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                )
                stash.batch_enqueued_reservation = None
            raise

    def _model_group_of(self, model: str) -> str:
        return batch_model_group_of(
            model, self._deployment_model_name, self.parallel_request_limiter.model_group_resolver
        )

    def _pool_group_of(self, model: str) -> str:
        return batch_pool_group_of(model, self._model_group_of, self._wildcard_route)

    def _batch_enqueued_token_limits(self, user_api_key_dict: UserAPIKeyAuth) -> BatchEnqueuedTokenLimits:
        return BatchEnqueuedTokenLimits(
            key_and_team_scopes=resolve_batch_enqueued_token_scopes(user_api_key_dict),
            pools=self._model_batch_enqueued_token_pools(),
        )

    def _batch_enqueued_token_plan(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        data: Mapping[str, object],
        batch_usage: BatchFileUsage,
        limits: BatchEnqueuedTokenLimits,
    ) -> BatchEnqueuedTokenPlan:
        input_file_id: Final = data.get("input_file_id")
        rows_were_rewritten: Final = isinstance(input_file_id, str) and _rows_were_rewritten_on_upload(input_file_id)
        row_usage: Final = () if rows_were_rewritten else tuple(batch_usage.per_model_usage.items())
        return plan_batch_enqueued_tokens(
            user_api_key_dict,
            limits=limits,
            row_tokens_by_model=MappingProxyType(
                {row_model: usage.get("total_tokens", 0) for (*_, row_model), usage in row_usage}
            ),
            row_tokens_by_serving_model=_row_tokens_by_serving_model(row_usage),
            routing_model=self._get_batch_routing_model(data),
            batch_tokens=batch_usage.total_tokens,
            model_group_of=self._model_group_of,
            pool_group_of=self._pool_group_of,
        )

    def _raise_enqueued_limit_error(
        self,
        over_limit: BatchEnqueuedTokenOverLimit,
        data: Mapping[str, object],
        batch_usage: BatchFileUsage,
    ) -> NoReturn:
        scope: Final = over_limit.scope
        remaining: Final = max(0, scope.limit - over_limit.enqueued)
        detail: Final = (
            f"Batch enqueued token limit exceeded for {scope.key}: {scope.value}. "
            f"Batch requires {scope.charge(batch_usage.total_tokens)} tokens "
            f"but only {remaining} enqueued tokens remaining "
            f"out of {scope.limit} enqueued token limit. "
            f"Tokens free up as running batches complete or are cancelled."
        )
        raw_model: Final = data.get("model")
        resolved_model, llm_provider = resolve_llm_provider_for_rate_limit(
            raw_model if isinstance(raw_model, str) else None
        )
        raise ProxyRateLimitError(
            detail=detail,
            headers=MappingProxyType({"rate_limit_type": "tokens"}),
            category=RateLimitErrorCategory.LITELLM_BATCH_RATE_LIMIT,
            rate_limit_type=map_v3_rate_limit_type("tokens"),
            model=resolved_model,
            llm_provider=llm_provider,
        )

    def _raise_rate_limit_error(
        self,
        status: "RateLimitStatus",
        descriptors: list["RateLimitDescriptor"],
        batch_usage: BatchFileUsage,
        limit_type: str,
        requested_model: str | None = None,
        window_start: int | None = None,
    ) -> NoReturn:
        """Raise :class:`ProxyRateLimitError` (a 429) for batch rate limit exceeded.

        ``window_start`` is the active counter window's start (unix seconds) when
        known, so the reset time reflects that window's actual end rather than a
        full window from now.
        """

        # Find the descriptor for this status. Matching on (key, value) is
        # required, not key alone: a batch can carry several project ITPM/OTPM
        # descriptors sharing one key (e.g. `model_per_project_otpm`) but
        # scoped to different models via `value`
        # ("{project_id}:{model}") -- key-only matching would always resolve
        # to the first same-keyed descriptor regardless of which one was
        # actually over its limit. Falls back to key-only matching for
        # statuses that predate `descriptor_value` (e.g. from should_rate_limit).
        status_descriptor_value: Final = status.get("descriptor_value")
        descriptor_index: Final = next(
            (
                i
                for i, d in enumerate(descriptors)
                if d.get("key") == status.get("descriptor_key")
                and (status_descriptor_value is None or d.get("value") == status_descriptor_value)
            ),
            0,
        )
        descriptor: Final[RateLimitDescriptor] = (
            descriptors[descriptor_index] if descriptors else {"key": "", "value": "", "rate_limit": None}
        )

        now: Final = self._time_provider().timestamp()
        window_size: Final = (descriptor.get("rate_limit") or {}).get(
            "window_size"
        ) or self.parallel_request_limiter.window_size
        reset_time: Final = now + window_size if window_start is None else window_start + window_size
        retry_after: Final = max(0, int(reset_time - now))
        reset_time_formatted: Final = datetime.fromtimestamp(reset_time, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )

        remaining_display: Final = max(0, status["limit_remaining"])
        current_limit: Final = status["current_limit"]

        if limit_type == "requests":
            detail = (
                f"Batch rate limit exceeded for {descriptor.get('key', 'unknown')}: {descriptor.get('value', 'unknown')}. "
                f"Batch contains {batch_usage.request_count} requests but only {remaining_display} requests remaining "
                f"out of {current_limit} RPM limit. "
                f"Limit resets at: {reset_time_formatted}"
            )
        else:  # tokens
            # Project ITPM/OTPM descriptors are keyed "{project_id}:{model}" and
            # charged with that model's own rows (see
            # `_create_project_io_descriptors_for_models`), not the whole
            # batch's totals -- report the matching per-model figure when one
            # is available so the error reflects what was actually charged.
            descriptor_model: Final = (
                descriptor.get("value", "").split(":", 1)[-1]
                if descriptor.get("key") in ITPM_DESCRIPTOR_KEYS | OTPM_DESCRIPTOR_KEYS
                else None
            )
            charged_usage: Final = tuple(
                usage for models, usage in batch_usage.per_model_usage.items() if descriptor_model in models
            )
            batch_token_count: Final = (
                (
                    sum(usage.get("output_tokens", 0) for usage in charged_usage)
                    if charged_usage
                    else batch_usage.output_tokens
                )
                if descriptor.get("key") in OTPM_DESCRIPTOR_KEYS
                else (
                    sum(usage.get("total_tokens", 0) for usage in charged_usage)
                    if charged_usage
                    else batch_usage.total_tokens
                )
                if descriptor.get("key") in ITPM_DESCRIPTOR_KEYS
                else batch_usage.total_tokens
            )
            token_limit_label: Final = (
                "TPD"
                if descriptor.get("key", "").endswith(BATCH_TPD_DESCRIPTOR_SUFFIX)
                else "OTPM"
                if descriptor.get("key") in OTPM_DESCRIPTOR_KEYS
                else "ITPM"
                if descriptor.get("key") in ITPM_DESCRIPTOR_KEYS
                else "TPM"
            )
            detail = (
                f"Batch rate limit exceeded for {descriptor.get('key', 'unknown')}: {descriptor.get('value', 'unknown')}. "
                f"Batch contains {batch_token_count} tokens but only {remaining_display} tokens remaining "
                f"out of {current_limit} {token_limit_label} limit. "
                f"Limit resets at: {reset_time_formatted}"
            )

        resolved_model, llm_provider = resolve_llm_provider_for_rate_limit(requested_model)
        raise ProxyRateLimitError(
            detail=detail,
            headers={
                "retry-after": str(retry_after),
                "rate_limit_type": limit_type,
                "reset_at": reset_time_formatted,
            },
            category=RateLimitErrorCategory.LITELLM_BATCH_RATE_LIMIT,
            rate_limit_type=map_v3_rate_limit_type(limit_type),
            model=resolved_model,
            llm_provider=llm_provider,
        )

    async def _check_and_increment_batch_counters(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        data: dict,
        batch_usage: BatchFileUsage,
        descriptors: list["RateLimitDescriptor"] | None = None,
        include_project_io_limits: bool = True,
    ) -> None:
        """
        Atomically check + increment rate-limit counters by the batch amounts.

        Raises HTTPException if any descriptor would exceed its limit; in that
        case no counter is modified. Backed by `atomic_check_and_increment_by_n`
        which uses a Redis Lua script when available (multi-process atomic) and
        falls back to a per-process asyncio.Lock + in-memory operation.

        ``descriptors`` may be passed in by the pre-call hook to reuse the list
        already computed when deciding whether to skip file processing. It
        never contains project ITPM/OTPM descriptors (those are model-specific
        and only knowable once ``batch_usage.per_model_usage`` is populated by
        parsing the JSONL), so they are built here, and the project ones are
        left out when ``include_project_io_limits`` is false.
        """
        if descriptors is None:
            descriptors = await self._create_batch_rate_limit_descriptors(
                user_api_key_dict=user_api_key_dict,
                data=data,
            )

        increments: list[IncrementAmounts] = [  # mutable-ok: reassigned below to append project IO increments
            {
                "requests": batch_usage.request_count,
                "tokens": batch_usage.total_tokens,
            }
            for _d in descriptors
        ]

        io_descriptors, io_increments = await self._create_project_io_descriptors_for_models(
            user_api_key_dict=user_api_key_dict,
            per_model_usage=batch_usage.per_model_usage,
            include_project_io_limits=include_project_io_limits,
        )
        descriptors = [*descriptors, *io_descriptors]
        increments = [*increments, *io_increments]

        rate_limit_response: Final = await atomic_check_and_increment_by_n(
            self.parallel_request_limiter,
            descriptors=descriptors,
            increments=increments,
            parent_otel_span=user_api_key_dict.parent_otel_span,
        )

        stash: Final = get_or_create_request_stash()
        stash.batch_tpd_refund_ops = ()
        if rate_limit_response["overall_code"] == "OVER_LIMIT":
            requested_model: Final = data.get("model") if data else None
            for status in rate_limit_response["statuses"]:
                if status["code"] == "OVER_LIMIT":
                    self._raise_rate_limit_error(
                        status,
                        descriptors,
                        batch_usage,
                        status["rate_limit_type"],
                        requested_model=requested_model,
                        window_start=await self._read_tpd_window_start(
                            status=status, parent_otel_span=user_api_key_dict.parent_otel_span
                        ),
                    )

        stash.batch_tpd_refund_ops = self._build_tpd_refund_ops(
            descriptors=descriptors,
            tokens=batch_usage.total_tokens,
            reservation_windows=rate_limit_response.get("reservation_windows", frozenset()),
        )

    async def _read_tpd_window_start(self, status: "RateLimitStatus", parent_otel_span: "Span | None") -> int | None:
        descriptor_key: Final = status.get("descriptor_key") or ""
        if not descriptor_key.endswith(BATCH_TPD_DESCRIPTOR_SUFFIX):
            return None
        try:
            window_start: Final = _WINDOW_START_ADAPTER.validate_python(
                await self.parallel_request_limiter.rate_limits.get(
                    RateLimitScope(descriptor_key, status.get("descriptor_value") or "").window
                ),
                strict=True,
            )
            return None if window_start is None else int(float(window_start))
        except (ValidationError, ValueError):
            return None

    def _build_tpd_refund_ops(
        self,
        descriptors: Sequence["RateLimitDescriptor"],
        tokens: int,
        reservation_windows: frozenset[ReservationWindowIdentity],
    ) -> tuple[WindowGuardedIncrement, ...]:
        """Refund operations for the daily token counters this batch charged.

        The v3 limiter's failure hook applies them when the submission fails
        after the counters were incremented. Each operation carries the window
        identity the charge landed in, so the refund is skipped once that
        window has rolled over.
        """
        if tokens <= 0 or not reservation_windows:
            return ()
        tpd_counters: Final = frozenset(
            RateLimitScope(descriptor["key"], descriptor["value"]).counter("tokens")
            for descriptor in descriptors
            if descriptor["key"].endswith(BATCH_TPD_DESCRIPTOR_SUFFIX)
        )
        return tuple(
            WindowGuardedIncrement(
                increment=CounterIncrement(counter=counter, amount=-tokens, ttl=BATCH_TPD_WINDOW_SECONDS),
                expected_window_start=window_start,
                reservation_backend=backend,
            )
            for counter, window_start, backend in sorted(reservation_windows)
            if counter in tpd_counters
        )

    @with_service_target(RATE_LIMITS_TARGET)
    async def count_input_file_usage(
        self,
        file_id: str,
        custom_llm_provider: Literal["openai", "azure", "vertex_ai"] = "openai",
        user_api_key_dict: UserAPIKeyAuth | None = None,
        data: Mapping[str, object] | None = None,
        descriptors: Sequence["RateLimitDescriptor"] | None = None,
    ) -> BatchFileUsage:
        """
        Count number of requests and tokens in a batch input file.

        Args:
            file_id: The file ID to read
            custom_llm_provider: The custom LLM provider to use for token encoding
            user_api_key_dict: User authentication information for file access (required for managed files)
            descriptors: Rate limit descriptors already computed for this batch, so the
                configured project OTPM limit can scale the no-``max_tokens`` output floor

        Returns:
            BatchFileUsage with total_tokens, output_tokens, request_count, and
            per_model_usage (each row's own totals, keyed by the models it is charged to)
        """
        descriptor_otpm_limits: Final = tuple(
            int(v)
            for d in (descriptors or ())
            if d.get("key") in OTPM_DESCRIPTOR_KEYS
            for rate_limit in (d.get("rate_limit"),)
            for v in (rate_limit.get("tokens_per_unit") if rate_limit is not None else None,)
            if v is not None
        )
        # `descriptors` only ever carries the routing model's own OTPM limit
        # (see `_create_batch_rate_limit_descriptors`), but a row can target
        # any project-configured model. Folding in every configured model's
        # OTPM limit keeps the no-`max_tokens` floor from drifting wide just
        # because a row's specific model isn't known until parsed below.
        project_otpm_limits: Final = (
            (
                *(
                    int(v)
                    for v in (
                        get_model_rate_limit_from_metadata(user_api_key_dict, "project_metadata", "model_otpm_limit")
                        or {}
                    ).values()
                ),
                *_key_and_team_io_token_limits(user_api_key_dict, "model_otpm_limit"),
            )
            if user_api_key_dict is not None
            else ()
        )
        min_configured_otpm_limit: Final = min((*descriptor_otpm_limits, *project_otpm_limits), default=None)
        try:
            # Check if this is a managed file (base64 encoded unified file ID)
            from litellm.proxy.openai_files_endpoints.common_utils import (
                get_models_from_unified_file_id,
                is_base64_encoded_unified_file_id,
            )

            # Managed files require bypassing the HTTP endpoint (which runs access-check hooks)
            # and calling the managed files hook directly with the user's credentials.
            is_managed_file: Final = is_base64_encoded_unified_file_id(file_id)
            # For managed files the unified file id encodes the proxy model
            # alias(es) the file was uploaded for; auth validates against those.
            target_model_names: Final = get_models_from_unified_file_id(is_managed_file) if is_managed_file else []
            routing_model: Final = (
                (self._get_file_bound_batch_model(data) or _batch_create_routing_model(data)) if data else None
            )
            alias_by_deployment_row_model: Final = self._routing_alias_by_row_model(routing_model)
            summary: Final = await self._batch_input_summary(
                file_id=file_id,
                is_managed_file=bool(is_managed_file),
                custom_llm_provider=custom_llm_provider,
                user_api_key_dict=user_api_key_dict,
                data=data or {},
                estimate_row_model=next(iter(alias_by_deployment_row_model), routing_model),
            )
            routing_alias_by_row_model: Final[Mapping[str, str]] = (
                MappingProxyType({})
                if is_managed_file
                else alias_by_deployment_row_model
                if routing_model is not None
                else await _model_less_alias_by_row_model(user_api_key_dict, custom_llm_provider, data or {}, summary)
            )
            usage, model_choices = _usage_of(
                file_id, summary, routing_alias_by_row_model, no_max_tokens_output_floor(min_configured_otpm_limit)
            )

            # Validate every model named in the batch JSONL against the
            # caller's per-key model allowlist. Without this, a caller
            # could smuggle restricted/expensive models inside the file
            # and the upstream provider would execute the batch under
            # the proxy's shared API key.
            if user_api_key_dict is not None and target_model_names:
                await self._enforce_batch_file_model_access(
                    user_api_key_dict=user_api_key_dict, target_model_names=target_model_names
                )
            elif user_api_key_dict is not None:
                for names in model_choices:
                    await self._enforce_one_of_batch_file_models(user_api_key_dict, names)

        except HTTPException as e:
            # Distinguish intentional 403s from `_enforce_batch_file_model_access`
            # from genuine I/O failures so security-relevant rejections show up
            # in the access log instead of getting buried in error noise.
            if e.status_code == 403:
                verbose_proxy_logger.warning(
                    "Batch rejected: caller not authorized for a model named in %s: %s", file_id, e.detail
                )
            else:
                verbose_proxy_logger.error(
                    "Batch input file rejected for %s: status=%s detail=%s", file_id, e.status_code, e.detail
                )
            raise
        except Exception as e:
            if _refused_before_reaching_the_provider(e):
                raise _sdk_refusal(e) from e
            verbose_proxy_logger.error("Error counting input file usage for %s: %s", file_id, e)
            raise _unreadable_batch_input_file(file_id, 503, _RETRY_ADVICE) from e
        else:
            return usage

    async def _batch_input_summary(
        self,
        file_id: str,
        is_managed_file: bool,
        custom_llm_provider: str,
        user_api_key_dict: UserAPIKeyAuth | None,
        data: Mapping[str, object],
        estimate_row_model: str | None = None,
    ) -> BatchInputFileSummary:
        if is_managed_file and user_api_key_dict is not None:
            return await self._managed_file_summary(
                file_id=file_id, user_api_key_dict=user_api_key_dict, estimate_row_model=estimate_row_model
            )
        provider_file_id, fetch_kwargs = await self._resolve_batch_input_file_fetch_params(
            file_id=file_id,
            custom_llm_provider=custom_llm_provider,
            data=data,
            user_api_key_dict=user_api_key_dict,
        )
        fetch_provider: Final = fetch_kwargs.get("custom_llm_provider")
        readability: Final = uploaded_file_readability(fetch_provider if isinstance(fetch_provider, str) else None)
        parent_span: Final = user_api_key_dict.parent_otel_span if user_api_key_dict else None
        rows: Final = (
            await _recorded_rows_if_reachable(file_id, parent_span)
            if readability == "served"
            else await _recorded_rows(file_id, parent_span)
        )
        for recorded in rows:
            _ensure_recorded_owner(recorded, file_id, user_api_key_dict)
        row: Final = next((recorded for recorded in rows if recorded.batch_input_summary is not None), None) or next(
            iter(rows), None
        )
        if readability != "never_served":
            downloaded: Final = await _downloaded_batch_input(provider_file_id, fetch_kwargs, user_api_key_dict)
            if not isinstance(downloaded, Exception):
                return await run_batch_create_count(_summary_of_content, file_id, downloaded)
            if readability == "served":
                _raise_read_refusal(file_id, downloaded, reupload=False)
        if row is not None and row.batch_input_summary is not None:
            return row.batch_input_summary
        if (
            estimate_row_model is None
            and user_api_key_dict is not None
            and self._key_requires_batch_model_access_check(user_api_key_dict)
        ):
            raise _unreadable_batch_input_file(file_id, 400, _REUPLOAD_ADVICE)
        return _size_estimate(
            file_id,
            _recorded_size(row) or await _provider_file_size(file_id, provider_file_id, fetch_kwargs),
            estimate_row_model,
        )

    async def _enforce_one_of_batch_file_models(
        self, user_api_key_dict: UserAPIKeyAuth, names: tuple[str, ...]
    ) -> None:
        """Allow a row the caller may run by any of its names: the deployment name it runs on, or its own model."""
        for name in names[:-1]:
            try:
                await self._enforce_batch_file_model_access(user_api_key_dict=user_api_key_dict, models=(name,))
            except HTTPException:
                continue
            return
        await self._enforce_batch_file_model_access(user_api_key_dict=user_api_key_dict, models=names[-1:])

    async def _enforce_batch_file_model_access(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        models: Iterable[str] | None = None,
        target_model_names: list[str] | None = None,
    ) -> None:
        """Reject the batch if the caller is not authorized for the upload target.

        For managed files, ``target_model_names`` (from the unified file id) is
        the proxy alias the file was uploaded for and is checked directly.
        Otherwise the ``body.model`` values collected from the JSONL (``models``)
        are checked.

        Reuses standard auth helpers so the same model access rules the proxy
        enforces on `/chat/completions` apply here.
        """
        from litellm.proxy.auth.auth_checks import (
            can_key_call_model,
            can_team_access_model,
            check_team_member_model_access,
            get_team_object,
            key_access_group_grants_model,
        )
        from litellm.proxy.proxy_server import llm_router, prisma_client, proxy_logging_obj, user_api_key_cache

        if target_model_names:
            models = target_model_names

        if not models:
            return

        team_object = None
        if (
            SpecialModelNames.all_team_models.value in (user_api_key_dict.models or [])
            and user_api_key_dict.team_id is not None
            and prisma_client is not None
        ):
            try:
                team_object = await get_team_object(
                    team_id=user_api_key_dict.team_id,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    parent_otel_span=user_api_key_dict.parent_otel_span,
                    proxy_logging_obj=proxy_logging_obj,
                )
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(
                    status_code=403,
                    detail={
                        "error": ("Batch input file model access could not be validated against the current team.")
                    },
                ) from e

        llm_model_list: Final = llm_router.registry().all() if llm_router is not None else None
        for model in models:
            model_to_check = model
            try:
                if team_object is not None:
                    try:
                        await can_team_access_model(
                            model=model_to_check,
                            team_object=team_object,
                            llm_router=llm_router,
                            team_model_aliases=user_api_key_dict.team_model_aliases,
                        )
                    except ProxyException as team_denial:
                        if team_denial.type != ProxyErrorTypes.team_model_access_denied:
                            raise
                        if not await key_access_group_grants_model(
                            model=model_to_check,
                            valid_token=user_api_key_dict,
                            team_object=team_object,
                            llm_router=llm_router,
                        ):
                            raise
                    await check_team_member_model_access(
                        model=model_to_check,
                        team_object=team_object,
                        valid_token=user_api_key_dict,
                        llm_router=llm_router,
                        prisma_client=prisma_client,
                        user_api_key_cache=user_api_key_cache,
                        proxy_logging_obj=proxy_logging_obj,
                    )
                else:
                    await can_key_call_model(
                        model=model_to_check,
                        llm_model_list=llm_model_list,
                        valid_token=user_api_key_dict,
                        llm_router=llm_router,
                    )
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(
                    status_code=403,
                    detail={
                        "error": (
                            "Batch input file references a model the caller is "
                            f"not authorized to use: model={model_to_check}, reason={e}"
                        )
                    },
                )

    @staticmethod
    async def _check_managed_file_ownership(
        managed_files_obj: object,
        file_id: str,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> None:
        """Deny before the input file is read, so a caller cannot make the proxy
        download, count, or charge its own limits for another tenant's file."""
        from litellm.proxy.openai_files_endpoints.common_utils import ManagedResourceAccessChecker

        if not isinstance(managed_files_obj, ManagedResourceAccessChecker):
            raise HTTPException(status_code=500, detail="Managed resource ownership validation is unavailable.")
        if not await managed_files_obj.can_user_call_unified_file_id(file_id, user_api_key_dict):
            raise _file_access_denied(file_id, user_api_key_dict)

    async def _managed_file_summary(
        self,
        file_id: str,
        user_api_key_dict: UserAPIKeyAuth,
        estimate_row_model: str | None = None,
    ) -> BatchInputFileSummary:
        """
        Count a managed file through the managed files hook, which holds its owner and its provider copies.

        The owner is checked before anything about the file is read. A count taken at upload, kept for a file whose
        provider will not serve it back, is used as is; otherwise the hook reads the file from a provider that has it.
        """
        from litellm.llms.base_llm.files.transformation import BaseFileEndpoints

        # Import proxy_server dependencies at runtime to avoid circular imports
        try:
            from litellm.proxy.proxy_server import llm_router, proxy_logging_obj
        except ImportError as e:
            raise ValueError(
                f"Cannot import proxy_server dependencies: {e}. Managed files require proxy_server to be initialized."
            )

        if proxy_logging_obj is None:
            raise ValueError("proxy_logging_obj not available. Cannot access managed files hook.")

        managed_files_obj: Final = proxy_logging_obj.get_proxy_hook("managed_files")
        if managed_files_obj is None:
            raise ValueError("Managed files hook not found. Cannot access managed file.")

        if not isinstance(managed_files_obj, BaseFileEndpoints):
            raise ValueError("Managed files hook is not a BaseFileEndpoints instance.")

        if llm_router is None:
            raise ValueError("llm_router not available. Cannot access managed files.")

        await self._check_managed_file_ownership(managed_files_obj, file_id, user_api_key_dict)

        row: Final = await _managed_file_row(file_id, user_api_key_dict.parent_otel_span)
        readabilities: Final = (
            copy_readabilities(llm_router, tuple(row.model_mappings))
            if row is not None and not row.storage_backend
            else ()
        )
        stored: Final = row.batch_input_summary if row is not None else None
        if stored is not None and (not readabilities or all(r == "never_served" for r in readabilities)):
            return stored
        if readabilities and all(readability == "never_served" for readability in readabilities):
            return _size_estimate(file_id, _recorded_size(row), estimate_row_model)

        try:
            file_content: Final = await managed_files_obj.afile_content(
                file_id=file_id,
                litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
                llm_router=llm_router,
            )
        except Exception as e:  # noqa: BLE001  # any failed read refuses the batch or, for copies no provider surely serves, estimates
            if stored is not None:
                return stored
            if _estimated_when_unread(readabilities):
                return _size_estimate(file_id, _recorded_size(row), estimate_row_model)
            _raise_read_refusal(file_id, e, reupload=False)
        return await run_batch_create_count(_summary_of_content, file_id, file_content)

    async def _batch_limits_apply(
        self,
        data: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        has_enqueued_scopes: bool,
        descriptors: list["RateLimitDescriptor"] | None,
    ) -> bool:
        if has_enqueued_scopes or self._project_has_any_io_token_limits(user_api_key_dict):
            return True
        return self._has_applicable_batch_rate_limits(
            descriptors
            if descriptors is not None
            else await self._create_batch_rate_limit_descriptors(user_api_key_dict=user_api_key_dict, data=data)
        )

    async def batch_usage_under_limits(
        self,
        input_file_id: str,
        data: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        has_enqueued_scopes: bool,
        descriptors: list["RateLimitDescriptor"] | None,
    ) -> BatchFileUsage | None:
        """The batch file's usage, or None to let the batch through uncounted.

        A file LiteLLM cannot read refuses the batch when a batch limit or pool applies to it. With no limit, which
        leaves a key whose only batch rule is a model list, a file the provider refused when it was read through the
        deployment the batch is created at (the model its id binds or the request names) goes ahead, since that
        provider will refuse the batch too. Any other file is still refused, since its rows' models are unchecked,
        and so is a read that failed on a rate limit, an outage, or a LiteLLM error, which a retry may get past.
        """
        try:
            return await self.count_input_file_usage(
                file_id=input_file_id,
                custom_llm_provider=_batch_create_provider(data),  # pyright: ignore[reportArgumentType]  # any provider name the batches endpoint accepts
                user_api_key_dict=user_api_key_dict,
                data=data,
                descriptors=descriptors,
            )
        except UnreadableBatchInputFile as unreadable:
            if (
                unreadable.status_code != 400
                or not _read_through_the_batch_deployment(input_file_id, data)
                or await self._batch_limits_apply(data, user_api_key_dict, has_enqueued_scopes, descriptors)
            ):
                _raise_if_the_named_provider_is_not_a_string(input_file_id, data)
                _raise_if_the_routing_model_is_unknown(input_file_id, data)
                raise
            verbose_proxy_logger.warning(
                "Batch input file %s could not be read, so its rows' models were not checked; no batch limit "
                "applies to this request, so the batch goes ahead",
                input_file_id,
            )
            return None

    @with_service_target(RATE_LIMITS_TARGET)
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: "DualCache",
        data: dict,
        call_type: str,
    ) -> Exception | str | dict | None:
        """
        Pre-call hook for batch operations.

        Only handles batch creation (acreate_batch):
        - Reads input file
        - Counts tokens and requests
        - Reserves rate limit capacity via parallel_request_limiter

        Args:
            user_api_key_dict: User authentication information
            cache: Cache instance (not used directly)
            data: Request data
            call_type: Type of call being made

        Returns:
            Modified data dict or None

        Raises:
            HTTPException: 429 if rate limit would be exceeded
        """
        # Only handle batch creation
        if call_type != "acreate_batch":
            verbose_proxy_logger.debug(
                "Batch rate limiter: Not handling batch creation rate limiting for call type: %s", call_type
            )
            return data

        verbose_proxy_logger.debug("Batch rate limiter: Handling batch creation rate limiting")

        try:
            # Extract input_file_id from data
            input_file_id: Final = data.get("input_file_id")
            if not input_file_id:
                verbose_proxy_logger.debug("No input_file_id in batch request, skipping rate limiting")
                return data

            enqueued_limits: Final = self._batch_enqueued_token_limits(user_api_key_dict)
            has_enqueued_scopes: Final = batch_enqueued_token_limits_apply(user_api_key_dict, enqueued_limits)
            should_skip, batch_rate_limit_descriptors = await self._should_skip_batch_input_file_processing(
                data=data,
                user_api_key_dict=user_api_key_dict,
                has_enqueued_scopes=has_enqueued_scopes,
            )
            if should_skip:
                return data

            verbose_proxy_logger.debug("Counting tokens from batch input file: %s", input_file_id)
            batch_usage: Final = await self.batch_usage_under_limits(
                input_file_id=input_file_id,
                data=data,
                user_api_key_dict=user_api_key_dict,
                has_enqueued_scopes=has_enqueued_scopes,
                descriptors=batch_rate_limit_descriptors,
            )
            if batch_usage is None:
                return data  # pyright: ignore[reportUnknownVariableType]  # hook data is the untyped proxy request dict

            verbose_proxy_logger.debug(
                "Batch input file usage - Tokens: %s, Requests: %s", batch_usage.total_tokens, batch_usage.request_count
            )

            # Store batch usage in data for later reference
            data["_batch_token_count"] = batch_usage.total_tokens
            data["_batch_request_count"] = batch_usage.request_count

            plan: Final = self._batch_enqueued_token_plan(
                user_api_key_dict,
                data,  # pyright: ignore[reportUnknownArgumentType]  # hook data is the untyped proxy request dict
                batch_usage,
                enqueued_limits,
            )
            if plan.scopes:
                await self._reserve_batch_enqueued_tokens(
                    user_api_key_dict=user_api_key_dict,
                    data=data,
                    batch_usage=batch_usage,
                    scopes=plan.scopes,
                )
                if not plan.lifts_all:
                    remaining_descriptors: Final = [
                        descriptor
                        for descriptor in (
                            batch_rate_limit_descriptors
                            if batch_rate_limit_descriptors is not None
                            else await self._create_batch_rate_limit_descriptors(  # pyright: ignore[reportUnknownMemberType]  # hook data is the untyped proxy request dict
                                user_api_key_dict=user_api_key_dict, data=data
                            )
                        )
                        if not plan.project_covers_batch or descriptor["key"].endswith(BATCH_TPD_DESCRIPTOR_SUFFIX)
                    ]
                    await self._refund_enqueued_reservation_if_rejected(
                        user_api_key_dict,
                        self._check_and_increment_batch_counters(  # pyright: ignore[reportUnknownMemberType]  # hook data is the untyped proxy request dict
                            user_api_key_dict=user_api_key_dict,
                            data=data,
                            batch_usage=batch_usage,
                            descriptors=remaining_descriptors,
                            include_project_io_limits=not plan.project_covers_batch,
                        ),
                    )
                verbose_proxy_logger.debug("Batch enqueued-token reservation succeeded")
                return data

            # Directly increment counters by batch amounts (check happens atomically)
            # This will raise HTTPException if limits are exceeded
            await self._check_and_increment_batch_counters(
                user_api_key_dict=user_api_key_dict,
                data=data,
                batch_usage=batch_usage,
                descriptors=batch_rate_limit_descriptors,
            )

            verbose_proxy_logger.debug("Batch rate limit check passed, counters incremented")
            return data

        except HTTPException:
            # Re-raise HTTP exceptions (rate limit exceeded)
            raise
        except Exception as e:
            verbose_proxy_logger.error("Error in batch rate limiting: %s", e, exc_info=True)
            # Don't block the request if rate limiting fails
            return data


PROXY_BatchRateLimiter = _PROXY_BatchRateLimiter
