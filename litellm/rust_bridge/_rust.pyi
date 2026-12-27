from asyncio import Future
from collections.abc import Callable, Container, Mapping, Sequence
from datetime import datetime
from typing import (
    ClassVar,
    Final,
    Generic,
    Literal,
    Never,
    NotRequired,
    Protocol,
    SupportsIndex,
    TypedDict,
    TypeVar,
    final,
)

import httpx
from pydantic import JsonValue
from typing_extensions import disjoint_base

from litellm.integrations.custom_logger_v2.rust import RustHandle
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.models.team import LiteLLM_TeamTable, LiteLLM_TeamTableCachedObj
from litellm.models.team_membership import LiteLLM_TeamMembership
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import LiteLLM_JWTAuth, LiteLLM_OrganizationTable, LiteLLM_ProjectTableCachedObj
from litellm.proxy.auth.host.facts import EndUserRow
from litellm.redis.store_settings import RedisBreakerSettings, RedisStoreSettings
from litellm.redis.stores.auth_cache.handle import TeamRoster
from litellm.redis.stores.router_session_pins.keys import PinKey
from litellm.rust_bridge.database import NativeClientIdentity, NativeDatabaseEvents
from litellm.rust_bridge.execution import Execution
from litellm.rust_bridge.public_call import NativeCall
from litellm.types.integrations.custom_logger_v2 import BudgetPlan, BudgetReservation
from litellm.types.proxy.agent_identity import ManagedAgentContext
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.native_budgets import BudgetCheck
from litellm.types.proxy.spend_log_rows import LedgerColumns, NativeSpendLogRow

_T_co = TypeVar("_T_co", covariant=True)

class RustBridgeDeclined(Exception): ...
class RustUpstreamError(Exception): ...
class RustDocumentFetchError(ValueError): ...
class ForkedAfterRustRuntimeStarted(RuntimeError): ...
class ProcessReservedForForking(RuntimeError): ...
class RedisStoreError(Exception): ...

@final
class StsFailure:
    def __new__(cls, kind: str, operation: str, code: str, message: str) -> StsFailure: ...
    @property
    def kind(self) -> str: ...
    @property
    def operation(self) -> str: ...
    @property
    def code(self) -> str: ...
    @property
    def message(self) -> str: ...

class RustDatabaseFailure(Exception):
    kind: str
    unavailable: bool
    requeue_safe: bool
    tls_rejected: bool

def trace_encode_error(message: str) -> bytes: ...
def bundled_model_cost_map() -> bytes: ...
def redis_breaker_states() -> list[str]: ...
def unsupported_tls_settings(ssl_security_level: str | None = None, ssl_ecdh_curve: str | None = None) -> list[str]: ...
def drain_post_call_redis_batches() -> Future[None]: ...

@final
class CostMapSource:
    def __new__(cls, url: str, *, use_http_settings: bool) -> CostMapSource: ...
    @staticmethod
    def remote(url: str, *, local_only: bool, offline: bool, use_http_settings: bool) -> CostMapSource | None: ...
    @property
    def shown_url(self) -> str: ...
    @property
    def reads_a_local_file(self) -> bool: ...
    def fetch_blocking(self, policy: FetchPolicy) -> RustFetched | RustFetchFailed: ...

@final
class FetchPolicy:
    def __new__(
        cls,
        *,
        max_attempts: int | None = None,
        max_wait_seconds: float | None = None,
        timeout_seconds: float | None = None,
        min_delay_seconds: float | None = None,
    ) -> FetchPolicy: ...
    @property
    def max_attempts(self) -> int: ...

@final
class RustFetched:
    @property
    def body(self) -> bytes: ...
    @property
    def etag(self) -> str | None: ...

@final
class RustFetchFailed:
    @property
    def reason(self) -> str: ...
    @property
    def retryable(self) -> bool: ...
    @property
    def retry_after(self) -> float | None: ...

@final
class RustInstalled:
    @property
    def rows(self) -> dict[str, dict[str, object]]: ...
    @property
    def model_count(self) -> int: ...
    @property
    def fallback_generalizations(self) -> JsonValue: ...

@final
class RustRegistered:
    @property
    def unmatched(self) -> dict[str, Mapping[str, object]]: ...

@final
class RustTableSwapped: ...

@final
class RustRejected:
    @property
    def reason(self) -> str: ...
    @property
    def integrity(self) -> bool: ...

@final
class CostMapRefreshed: ...

@final
class CostMapKept:
    @property
    def detail(self) -> str: ...
    @property
    def reason(self) -> str: ...
    @property
    def fallback_reason(self) -> str: ...
    @property
    def retryable(self) -> bool: ...

@final
class CostMapRefreshStop:
    def __new__(cls) -> CostMapRefreshStop: ...
    def stop(self) -> None: ...

@final
class RustProvenance:
    @property
    def revision(self) -> str: ...
    @property
    def etag(self) -> str | None: ...

@final
class RustPrices:
    @staticmethod
    def is_unit_price(value: object) -> bool: ...
    @staticmethod
    def token_tiers_price_input(tiers: tuple[Mapping[str, object], ...]) -> bool: ...
    def __new__(cls, row: Mapping[str, object], provider: str | None) -> RustPrices: ...
    def calculate(self, usage: RustTokenUsage, call: RustCallContext) -> RustPriced: ...
    def quote(self, prompt_tokens: int, call: RustCallContext) -> RustQuote: ...

@final
class RustTokenUsage:
    def __new__(cls, quantities: Mapping[str, object]) -> RustTokenUsage: ...

@final
class RustCallContext:
    def __new__(
        cls,
        *,
        service_tier: str | None,
        data_residency: str | None,
        vertex_location: str | None,
        at: datetime,
        completion_window: str | None = None,
    ) -> RustCallContext: ...

@final
class RustPriced:
    @property
    def prompt_cost(self) -> float: ...
    @property
    def completion_cost(self) -> float: ...

@final
class RustQuote:
    @property
    def input(self) -> float: ...
    @property
    def output(self) -> float: ...
    @property
    def reasoning(self) -> float: ...
    @property
    def cache_read(self) -> float: ...
    @property
    def explicit_cache_read(self) -> float: ...
    @property
    def cache_read_audio(self) -> float | None: ...
    @property
    def cache_read_image(self) -> float | None: ...
    @property
    def cache_write(self) -> float: ...
    @property
    def cache_write_1h(self) -> float: ...
    @property
    def cache_write_12h(self) -> float: ...
    @property
    def uplift(self) -> float: ...

@final
class BilledRates:
    @property
    def input(self) -> float: ...
    @property
    def output(self) -> float: ...
    @property
    def cache_read(self) -> float: ...
    @property
    def cache_read_audio(self) -> float: ...
    @property
    def cache_read_image(self) -> float | None: ...
    @property
    def cache_write(self) -> float: ...
    @property
    def cache_write_1h(self) -> float: ...
    @property
    def cache_write_12h(self) -> float: ...
    @property
    def reasoning(self) -> float: ...

@final
class RustReceipt:
    @property
    def model(self) -> str | None: ...
    @property
    def prompt_cost(self) -> float: ...
    @property
    def completion_cost(self) -> float: ...
    @property
    def tools_cost(self) -> float: ...
    @property
    def original_cost(self) -> float: ...
    @property
    def discount_percent(self) -> float: ...
    @property
    def discount_amount(self) -> float: ...
    @property
    def margin_percent(self) -> float: ...
    @property
    def margin_fixed_amount(self) -> float: ...
    @property
    def margin_total_amount(self) -> float: ...
    @property
    def cache_read_cost(self) -> float: ...
    @property
    def cache_creation_cost(self) -> float: ...
    @property
    def reasoning_cost(self) -> float: ...
    @property
    def rates(self) -> BilledRates | None: ...
    @property
    def cache_savings(self) -> float | None: ...
    @property
    def total(self) -> float: ...

@final
class AdjustedCost:
    @property
    def cost(self) -> float: ...
    @property
    def discount_percent(self) -> float: ...
    @property
    def discount_amount(self) -> float: ...
    @property
    def margin_percent(self) -> float: ...
    @property
    def margin_fixed_amount(self) -> float: ...
    @property
    def margin_total_amount(self) -> float: ...

@final
class RateCard:
    @property
    def pricing(self) -> Literal["priced", "explicitly_free", "unpriced"]: ...
    @property
    def input_cost_per_token(self) -> float | None: ...
    @property
    def output_cost_per_token(self) -> float | None: ...
    @property
    def token_rate_key(self) -> bool: ...
    @property
    def positive_cost_per_key(self) -> bool: ...
    @property
    def cost_per_key(self) -> bool: ...
    @property
    def ptu_flat_cost(self) -> bool: ...

@final
class ModelCostMap:
    @staticmethod
    def from_bundled(min_model_count: int | None = None, max_shrink_ratio: float | None = None) -> ModelCostMap: ...
    @property
    def min_model_count(self) -> int: ...
    @property
    def max_shrink_ratio(self) -> float: ...
    def install(self, body: bytes, etag: str | None = None) -> RustInstalled | RustRejected: ...
    def install_bundled(self) -> RustInstalled: ...
    def refresh_blocking(
        self, source: CostMapSource, policy: FetchPolicy, stop: CostMapRefreshStop
    ) -> CostMapRefreshed | CostMapKept | None: ...
    def refresh(self, source: CostMapSource, policy: FetchPolicy) -> Future[CostMapRefreshed | CostMapKept]: ...
    def install_refreshed(self, refreshed: CostMapRefreshed) -> RustInstalled: ...
    @staticmethod
    def finalize(body: bytes) -> RustInstalled | RustRejected: ...
    def register(
        self,
        rows: dict[str, dict[str, object]] | None,
        entries: Mapping[str, Mapping[str, object]],
        persist: bool,
        custom_llm_provider: str | None = None,
        trust_index: bool = False,
    ) -> RustRegistered | RustTableSwapped: ...
    def reapply(self, rows: dict[str, dict[str, object]]) -> RustRegistered | RustTableSwapped: ...
    def registered_row(self, key: str) -> dict[str, object] | None: ...
    def registered_keys(self) -> list[str]: ...
    def installed_table(self) -> dict[str, dict[str, object]]: ...
    def find_key(self, rows: dict[str, dict[str, object]], name: str) -> str | None: ...
    def keys_in(self, rows: dict[str, dict[str, object]], provider: str) -> list[str]: ...
    def invalidate(self) -> None: ...
    def snapshot(self) -> ModelCostMapState: ...
    def restore(self, state: ModelCostMapState) -> None: ...
    @property
    def provenance(self) -> RustProvenance: ...
    def price(self, document: Mapping[str, object], row: Mapping[str, object] | None = None) -> RustReceipt | None: ...
    def bound(
        self, document: Mapping[str, object], rows: Sequence[Mapping[str, object]]
    ) -> tuple[float | None, float | None]: ...
    def rates(self, key: str) -> RateCard | None: ...
    def adjust(
        self, cost: float, provider: str | None, model: str | None = None, region: str | None = None
    ) -> AdjustedCost: ...

@final
class ModelCostMapState: ...

class _S3LogHost(Protocol):
    def callback_failed(self) -> None: ...
    def web_identity_token(self, reference: str) -> str: ...

@final
class S3Log:
    def __new__(
        cls,
        params: dict[str, object],
        constants: Mapping[str, object],
        host: _S3LogHost,
        cold_storage_is_s3_v2: bool,
        region_from_environment: str | None,
    ) -> S3Log: ...
    @property
    def s3_path(self) -> str | None: ...
    @property
    def s3_bucket_name(self) -> str | None: ...
    @property
    def strip_base64_files(self) -> bool: ...
    def callback(self) -> RustHandle: ...
    def held_count(self) -> int: ...
    def partition_granularity(self) -> Literal["day", "hour"]: ...
    def queued_keys(self) -> list[str]: ...
    def submit_audit(self, audit_log: dict[str, object], id: str) -> Future[tuple[int, int, int] | None]: ...
    def upload_line_items(self, key: str, body: str, download_name: str) -> Future[bool]: ...
    def download(self, key: str) -> Future[str | None]: ...
    def flush(self) -> Future[tuple[int, int, int] | None]: ...

@final
class ClickHouseSpendConfig:
    def __new__(cls, database: str, url: str, retention_days: int) -> ClickHouseSpendConfig: ...

@final
class RustClickHouseSpendStorage:
    def __new__(cls, config: ClickHouseSpendConfig) -> RustClickHouseSpendStorage: ...
    def ensure_schema(self) -> Future[None]: ...
    def insert_rows(self, rows: Sequence[Mapping[str, object]]) -> Future[None]: ...

class _NativeHealthState(TypedDict):
    is_healthy: bool
    timestamp: float
    reason: str

class _NativeCooldown(TypedDict):
    exception_received: str
    status_code: str
    timestamp: float
    cooldown_time: float

@final
class RustAdmission:
    def __new__(cls, _uninstantiable: Never, /) -> Never: ...
    def record_success(self) -> None: ...
    def record_failure(self, timeout: bool) -> None: ...

@final
class RedisBreaker:
    def __new__(cls, settings: RedisBreakerSettings) -> RedisBreaker: ...
    @staticmethod
    def for_server(redis_kwargs: Mapping[str, object], settings: RedisBreakerSettings) -> RedisBreaker: ...
    def admit(self) -> RustAdmission | None: ...
    def record_failure(self, timeout: bool) -> None: ...
    @property
    def state(self) -> Literal["closed", "open", "half_open"]: ...

@final
class RedisClient:
    def __new__(cls, _uninstantiable: Never, /) -> Never: ...
    @staticmethod
    def connect(settings: RedisStoreSettings) -> RedisClient | None: ...
    @property
    def default_ttl_seconds(self) -> float: ...

@final
class RequestRedis:
    def __new__(cls, post_call_deadline_seconds: float) -> RequestRedis: ...
    def flush_pre(self) -> Future[None]: ...
    def flush_post(self) -> Future[None]: ...
    @property
    def tracked_writes_settled(self) -> bool: ...

@final
class RustPending(Generic[_T_co]):
    def resolve(self) -> Future[_T_co]: ...

@disjoint_base
class RustSend:
    @final
    class Now(RustSend):
        __match_args__: tuple[()] = ()

        def __new__(cls) -> RustSend.Now: ...

    @final
    class PreCall(RustSend):
        __match_args__: tuple[Literal["_0"]] = ("_0",)

        def __new__(cls, _0: RequestRedis) -> RustSend.PreCall: ...

    @final
    class PostCall(RustSend):
        __match_args__: tuple[Literal["_0"]] = ("_0",)

        def __new__(cls, _0: RequestRedis) -> RustSend.PostCall: ...

@final
class RustRouterCooldowns:
    def __new__(cls, client: RedisClient | None) -> RustRouterCooldowns: ...
    def attach(self, client: RedisClient) -> bool: ...
    @property
    def has_redis(self) -> bool: ...
    def put(self, model_id: str, cooldown: Mapping[str, object], ttl_seconds: float) -> None: ...
    def increment_allowed_fails(self, model_id: str, suffix: str | None, ttl_seconds: float) -> int: ...
    def async_put(self, model_id: str, cooldown: Mapping[str, object], ttl_seconds: float) -> Future[None]: ...
    def async_increment_allowed_fails(self, model_id: str, suffix: str | None, ttl_seconds: float) -> Future[int]: ...
    def active(self, model_ids: Sequence[str], send: RustSend) -> RustPending[list[tuple[str, _NativeCooldown]]]: ...
    def active_sync(self, model_ids: Sequence[str]) -> list[tuple[str, _NativeCooldown]]: ...
    def get_min_cooldown(self, model_ids: Sequence[str]) -> float | None: ...
    def delete_local(self, model_id: str) -> None: ...
    def flush_local_counters(self) -> None: ...
    def snapshot(self) -> dict[str, _NativeCooldown]: ...
    def flush_local(self) -> None: ...

@final
class DeploymentHealth:
    def __new__(cls, client: RedisClient | None) -> DeploymentHealth: ...
    @property
    def has_redis(self) -> bool: ...
    def attach(self, client: RedisClient) -> bool: ...
    def get(self) -> Future[dict[str, _NativeHealthState] | None]: ...
    def get_sync(self) -> dict[str, _NativeHealthState] | None: ...
    def get_shared_sync(self) -> dict[str, _NativeHealthState] | None: ...
    def set_sync(self, states: Mapping[str, object], ttl_seconds: float) -> None: ...
    def flush_local(self) -> None: ...

@final
@final
class ActiveMember:
    @property
    def member(self) -> str: ...
    @property
    def priority_class(self) -> str: ...

@final
class ActiveTeams:
    def __new__(cls, client: RedisClient | None, clock: Callable[[], float] | None = None) -> ActiveTeams: ...
    @property
    def has_redis(self) -> bool: ...
    def touch(
        self, model: str, member: str, priority_class: str, window_seconds: int
    ) -> Future[list[ActiveMember]]: ...
    def touch_local(self, model: str, member: str, priority_class: str, window_seconds: int) -> list[ActiveMember]: ...
    def flush_local(self) -> None: ...

@final
class TransactionBuffer:
    def __new__(cls, client: RedisClient | None) -> TransactionBuffer: ...
    def push(self, queue: str, values: Sequence[str]) -> Future[int]: ...
    def push_trimmed(self, queue: str, values: Sequence[str], max_len: int, ttl: int = 0) -> Future[int]: ...
    def push_all(
        self, entries: Sequence[tuple[str, Sequence[str]]], max_len: int = 0, ttl: int = 0
    ) -> Future[list[int]]: ...
    def lengths(self, queues: Sequence[str]) -> Future[list[int]]: ...
    def pop(self, queue: str, count: int) -> Future[list[str]]: ...
    def pop_all(self, takes: Sequence[tuple[str, int]]) -> Future[list[list[str]]]: ...

@final
class SensitiveRoutePins:
    def __new__(cls, client: RedisClient | None) -> SensitiveRoutePins: ...
    def get(self, tenant: str, session_id: str, default_ttl_seconds: float) -> Future[str | None]: ...
    def set(self, tenant: str, session_id: str, model: str, ttl_seconds: float) -> Future[None]: ...
    def flush_local(self) -> None: ...

class _UsageCounter(Protocol):
    @property
    def scope(self) -> Literal["global_router", "deployment"]: ...
    @property
    def deployment_id(self) -> str: ...
    @property
    def model(self) -> str | None: ...
    @property
    def window(self) -> str: ...
    @property
    def kind(self) -> Literal["tpm", "rpm", "itpm", "otpm", "tpd", "rpd"]: ...

class _CounterIncrement(Protocol):
    @property
    def counter(self) -> _UsageCounter: ...
    @property
    def amount(self) -> float: ...
    @property
    def ttl(self) -> float | None: ...

@final
class RustUsageRead:
    @property
    def read(self) -> RustPending[list[float | None]]: ...
    def release(self) -> None: ...

@final
class RouterSessionPins:
    def __new__(cls, client: RedisClient | None, clock: Callable[[], float] | None = None) -> RouterSessionPins: ...
    def attach(self, client: RedisClient) -> bool: ...
    @property
    def has_redis(self) -> bool: ...
    def get(self, key: PinKey) -> Future[object]: ...
    def get_local(self, key: PinKey) -> object: ...
    def set_local(self, key: PinKey, value: object, ttl_seconds: float) -> None: ...
    def delete_local(self, key: PinKey) -> None: ...
    def set(self, key: PinKey, value: object, ttl_seconds: float) -> Future[None]: ...
    def get_shared(self, key: PinKey) -> Future[object]: ...
    def read(self, key: PinKey, ttl_seconds: float, send: RustSend) -> RustPending[object]: ...
    def claim(
        self,
        key: PinKey,
        value: object,
        ttl_seconds: float,
        eligible_values: Sequence[object] | None,
        preserve_legacy_model_ids: bool,
    ) -> Future[object]: ...
    def claim_local(
        self,
        key: PinKey,
        value: object,
        ttl_seconds: float,
        eligible_values: Sequence[object] | None,
        preserve_legacy_model_ids: bool,
    ) -> object: ...
    def flush_local(self) -> None: ...

@final
class RustRouterUsage:
    def __new__(cls, client: RedisClient | None) -> RustRouterUsage: ...
    def attach(self, client: RedisClient) -> bool: ...
    @property
    def has_redis(self) -> bool: ...
    def increment(self, counter: _UsageCounter, value: float, ttl_seconds: int) -> Future[float | None]: ...
    def increment_deployment(
        self,
        deployment_id: str,
        model: str | None,
        minute: str,
        tokens: float,
        requests: int,
    ) -> Future[None]: ...
    def get_many(self, counters: Sequence[_UsageCounter]) -> Future[list[float | None]]: ...
    def increment_sync(self, counter: _UsageCounter, value: float, ttl_seconds: int) -> float | None: ...
    def increment_deployment_sync(
        self,
        deployment_id: str,
        model: str | None,
        minute: str,
        tokens: float,
        requests: int,
    ) -> None: ...
    def get_many_sync(self, counters: Sequence[_UsageCounter]) -> list[float | None]: ...
    def usage(self, counters: Sequence[_UsageCounter], send: RustSend) -> RustUsageRead: ...
    def increment_pipeline(self, increments: Sequence[_CounterIncrement]) -> Future[list[float] | None]: ...
    def increment_post_call(self, request: RequestRedis, increments: Sequence[_CounterIncrement]) -> None: ...
    def increment_remote(self, increments: Sequence[_CounterIncrement]) -> Future[list[float] | None]: ...
    def increment_local(self, increment: _CounterIncrement) -> float: ...
    def get_local(self, counter: _UsageCounter) -> float | None: ...
    def get_local_many(self, counters: Sequence[_UsageCounter]) -> list[float | None]: ...
    def set_local(self, counter: _UsageCounter, value: float) -> None: ...
    def current(self, counter: _UsageCounter, limit: float) -> Future[float | None]: ...
    def current_sync(self, counter: _UsageCounter, limit: float) -> float | None: ...
    def shared_or_local(self, counter: _UsageCounter) -> Future[float | None]: ...
    def flush_local_counters(self) -> None: ...
    def flush_local(self) -> None: ...
    def snapshot(self) -> dict[str, float]: ...

class _RateLimitScope(Protocol):
    @property
    def descriptor_key(self) -> str: ...
    @property
    def descriptor_value(self) -> str: ...

class _RateLimitCounter(Protocol):
    @property
    def scope(self) -> _RateLimitScope: ...
    @property
    def kind(self) -> Literal["requests", "tokens"]: ...

class _RateLimitEntry(Protocol):
    @property
    def scope(self) -> _RateLimitScope: ...
    @property
    def suffix(self) -> str: ...

class _RateLimitIncrement(Protocol):
    @property
    def counter(self) -> _RateLimitCounter: ...
    @property
    def amount(self) -> int | float: ...
    @property
    def ttl(self) -> int | None: ...

class _RateLimitAtomicCounter(Protocol):
    @property
    def counter(self) -> _RateLimitCounter: ...
    @property
    def limit(self) -> int: ...
    @property
    def increment(self) -> int: ...
    @property
    def ttl(self) -> int: ...
    @property
    def window_size(self) -> int: ...

_RateLimitLocal = int | float | str | dict[str, float]

@final
class WindowCount:
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]  # PyO3 `eq` without `hash` sets it to None
    def __new__(cls, window_start: str, count: int) -> WindowCount: ...
    @property
    def window_start(self) -> str: ...
    @property
    def count(self) -> int: ...

@final
class AtomicApplied:
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]  # PyO3 `eq` without `hash` sets it to None
    def __new__(cls, counters: Sequence[tuple[int, int]]) -> AtomicApplied: ...
    @property
    def counters(self) -> list[tuple[int, int]]: ...

@final
class AtomicOverLimit:
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]  # PyO3 `eq` without `hash` sets it to None
    def __new__(cls, index: int, current: int, limit: int) -> AtomicOverLimit: ...
    @property
    def index(self) -> int: ...
    @property
    def current(self) -> int: ...
    @property
    def limit(self) -> int: ...

@final
class GuardedReply:
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]  # PyO3 `eq` without `hash` sets it to None
    def __new__(cls, applied: bool, count: int) -> GuardedReply: ...
    @property
    def applied(self) -> bool: ...
    @property
    def count(self) -> int: ...

@final
class GaugesAcquired:
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]  # PyO3 `eq` without `hash` sets it to None
    def __new__(cls, in_flight: Sequence[int]) -> GaugesAcquired: ...
    @property
    def in_flight(self) -> list[int]: ...

@final
class GaugeOverLimit:
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]  # PyO3 `eq` without `hash` sets it to None
    def __new__(cls, index: int, in_flight: int, limit: int) -> GaugeOverLimit: ...
    @property
    def index(self) -> int: ...
    @property
    def in_flight(self) -> int: ...
    @property
    def limit(self) -> int: ...

@final
class RateLimits:
    def __new__(
        cls,
        client: RedisClient | None,
        backfill_ttl_seconds: float | None = None,
    ) -> RateLimits: ...
    @property
    def has_redis(self) -> bool: ...
    def slot_groups(self, scopes: Sequence[_RateLimitScope], force: bool) -> list[list[int]]: ...
    def get_local(self, entry: _RateLimitEntry) -> _RateLimitLocal | None: ...
    def set_local(self, entry: _RateLimitEntry, value: _RateLimitLocal, ttl_seconds: float | None) -> None: ...
    def get(
        self,
        entry: _RateLimitEntry,
        *,
        backfill_ttl_seconds: float | None = None,
        request: RequestRedis | None = None,
    ) -> Future[_RateLimitLocal | None]: ...
    def sliding_window(
        self, counters: Sequence[_RateLimitCounter], now: int, window_size: int, send: RustSend
    ) -> RustPending[list[WindowCount]] | None: ...
    def read_counters(
        self, counters: Sequence[_RateLimitCounter], send: RustSend
    ) -> RustPending[list[str | None]] | None: ...
    def check_and_increment(
        self, counters: Sequence[_RateLimitAtomicCounter], send: RustSend
    ) -> RustPending[AtomicApplied | AtomicOverLimit] | None: ...
    def guarded_increment(
        self,
        counter: _RateLimitCounter,
        expected_window_start: str,
        amount: float,
        ttl_seconds: int | None,
        send: RustSend,
    ) -> RustPending[GuardedReply] | None: ...
    def parallel_acquire(
        self, gauges: Sequence[tuple[_RateLimitScope, int]], slot_ttl_seconds: int, slot_id: str, send: RustSend
    ) -> RustPending[GaugesAcquired | GaugeOverLimit] | None: ...
    def parallel_release(
        self, gauges: Sequence[_RateLimitScope], slot_id: str, send: RustSend
    ) -> RustPending[list[int]] | None: ...
    def parallel_count(
        self, gauges: Sequence[_RateLimitScope], slot_ttl_seconds: int, send: RustSend
    ) -> RustPending[list[int]] | None: ...
    def token_increment(
        self, increments: Sequence[_RateLimitIncrement], send: RustSend
    ) -> RustPending[list[float]] | None: ...
    def token_increment_post_call(self, request: RequestRedis, increments: Sequence[_RateLimitIncrement]) -> bool: ...
    def parallel_release_post_call(
        self, request: RequestRedis, gauges: Sequence[_RateLimitScope], slot_id: str
    ) -> bool: ...
    def increment(self, increment: _RateLimitIncrement) -> Future[int | float]: ...
    def increment_many(self, increments: Sequence[_RateLimitIncrement]) -> Future[None]: ...
    def increment_many_post_call(self, request: RequestRedis, increments: Sequence[_RateLimitIncrement]) -> None: ...
    def flush_local(self) -> None: ...

@final
class LocalSizes:
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]  # PyO3 `eq` without `hash` sets it to None
    def __new__(cls, objects: int, key_objects: int) -> LocalSizes: ...
    @property
    def objects(self) -> int: ...
    @property
    def key_objects(self) -> int: ...

class _AuthRequest(Protocol):
    @property
    def route(self) -> str: ...
    @property
    def method(self) -> str | None: ...
    @property
    def token(self) -> str | None: ...
    @property
    def model(self) -> str | None: ...
    @property
    def end_user_id(self) -> str | None: ...
    @property
    def team_header(self) -> str | None: ...
    @property
    def is_llm_api_route(self) -> bool: ...
    @property
    def runs_inference_checks(self) -> bool: ...
    @property
    def auth_enforced_pass_through(self) -> bool: ...
    @property
    def forwarded_routes(self) -> Sequence[str]: ...
    @property
    def is_info_route(self) -> bool: ...
    @property
    def pass_through_open(self) -> bool: ...
    @property
    def from_custom_auth(self) -> bool: ...
    @property
    def now(self) -> float: ...

class _BudgetExceeded(Protocol):
    @property
    def current_cost(self) -> float: ...
    @property
    def max_budget(self) -> float: ...
    @property
    def message(self) -> str: ...
    @property
    def entity_type(self) -> str | None: ...
    @property
    def entity_id(self) -> str | None: ...

class _KeyFacts(Protocol):
    @property
    def token(self) -> str | None: ...
    @property
    def blocked(self) -> bool: ...
    @property
    def expires(self) -> float | None: ...
    @property
    def is_proxy_admin(self) -> bool: ...
    @property
    def user_id(self) -> str | None: ...
    @property
    def team_id(self) -> str | None: ...
    @property
    def team_object_permission_id(self) -> str | None: ...
    @property
    def org_id(self) -> str | None: ...
    @property
    def project_id(self) -> str | None: ...
    @property
    def last_refreshed_at(self) -> float | None: ...

class _TeamFacts(Protocol):
    @property
    def team_id(self) -> str: ...
    @property
    def models(self) -> Sequence[str] | None: ...
    @property
    def allowed_passthrough_routes(self) -> object: ...
    @property
    def denied_passthrough_routes(self) -> object: ...
    @property
    def members(self) -> Sequence[str]: ...
    @property
    def roster(self) -> object: ...

class _UserFacts(Protocol):
    @property
    def user_id(self) -> str: ...
    @property
    def user_email(self) -> str | None: ...
    @property
    def user_role(self) -> str | None: ...
    @property
    def teams(self) -> Sequence[str]: ...
    @property
    def deactivated(self) -> bool: ...

class _ManagedAgent(Protocol):
    @property
    def mode(self) -> str: ...
    @property
    def agent_id(self) -> str: ...
    @property
    def user_id(self) -> str | None: ...

class _AgentFailure(Protocol):
    @property
    def code(self) -> str: ...
    @property
    def message(self) -> str: ...

class _RegisteredAgent(Protocol):
    @property
    def agent_id(self) -> str: ...
    @property
    def identity_managed(self) -> bool: ...
    @property
    def has_identity(self) -> bool: ...
    @property
    def has_legacy_identity(self) -> bool: ...

class _HostFacts(Protocol):
    @property
    def master_key(self) -> str | None: ...
    @property
    def premium(self) -> bool: ...
    @property
    def has_db(self) -> bool: ...
    @property
    def db_configured(self) -> bool: ...
    @property
    def ui_login(self) -> bool: ...
    @property
    def proxy_budget(self) -> bool: ...
    @property
    def metrics_require_auth(self) -> bool: ...

@final
class RustAuthSettings:
    def __new__(
        cls, general_settings: Mapping[str, object], litellm_jwtauth: LiteLLM_JWTAuth | None, facts: _HostFacts
    ) -> RustAuthSettings: ...
    @property
    def jwt_leeway_seconds(self) -> int: ...

@final
class RustPlan:
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]  # PyO3 `eq` without `hash` sets it to None
    Public: ClassVar[RustPlan]
    OAuth2Introspection: ClassVar[RustPlan]
    OAuth2Proxy: ClassVar[RustPlan]
    JwtWithOperatorCode: ClassVar[RustPlan]
    Jwt: ClassVar[RustPlan]
    PassThroughOpen: ClassVar[RustPlan]
    Key: ClassVar[RustPlan]

@final
class RustJwtMapping:
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]  # PyO3 `eq` without `hash` sets it to None
    Key: ClassVar[RustJwtMapping]
    Pending: ClassVar[RustJwtMapping]
    Unmapped: ClassVar[RustJwtMapping]

@final
class RustClaimIdentity:
    @property
    def is_proxy_admin(self) -> bool: ...
    @property
    def user_id(self) -> str | None: ...
    @property
    def agent_id(self) -> str | None: ...
    @property
    def user(self) -> LiteLLM_UserTable | None: ...

@final
class RustMappedClaims:
    @property
    def customer_org_alias(self) -> str | None: ...
    @property
    def customer_member_id(self) -> str | None: ...
    @property
    def customer_team_id(self) -> str | None: ...
    @property
    def user_id(self) -> str | None: ...
    @property
    def effective_user_id(self) -> str | None: ...
    @property
    def claim_user_id(self) -> str | None: ...
    @property
    def user_email(self) -> str | None: ...
    @property
    def valid_user_email(self) -> bool | None: ...
    @property
    def team_id(self) -> str | None: ...
    @property
    def team_ids(self) -> list[str]: ...
    @property
    def all_team_ids(self) -> list[str]: ...
    @property
    def team_alias(self) -> str | None: ...
    @property
    def org_id(self) -> str | None: ...
    @property
    def org_alias(self) -> str | None: ...
    @property
    def end_user_id(self) -> str | None: ...
    @property
    def object_id(self) -> str | None: ...
    @property
    def agent_claim(self) -> str | None: ...
    @property
    def litellm_role(self) -> str | None: ...

@disjoint_base
class RustIdentity:
    @final
    class NoMasterKey(RustIdentity):
        __match_args__: tuple[Literal["token"]] = ("token",)
        def __new__(cls, token: str | None) -> RustIdentity.NoMasterKey: ...
        @property
        def token(self) -> str | None: ...

    @final
    class UserAuthRoute(RustIdentity):
        __match_args__: tuple[()] = ()

    @final
    class CachedAdmin(RustIdentity):
        __match_args__: tuple[Literal["key"], Literal["end_user"]] = ("key", "end_user")
        def __new__(cls, key: UserAPIKeyAuth, end_user: EndUserRow) -> RustIdentity.CachedAdmin: ...
        @property
        def key(self) -> UserAPIKeyAuth: ...
        @property
        def end_user(self) -> EndUserRow: ...

    @final
    class MasterKey(RustIdentity):
        __match_args__: tuple[Literal["hash"], Literal["end_user"]] = ("hash", "end_user")
        def __new__(cls, hash: str, end_user: EndUserRow) -> RustIdentity.MasterKey: ...
        @property
        def hash(self) -> str: ...
        @property
        def end_user(self) -> EndUserRow: ...

    @final
    class VirtualKey(RustIdentity):
        __match_args__: tuple[Literal["context"]] = ("context",)
        def __new__(cls, context: RustKeyContext) -> RustIdentity.VirtualKey: ...
        @property
        def context(self) -> RustKeyContext: ...

    @final
    class MappedJwtKey(RustIdentity):
        __match_args__: tuple[Literal["claims"], Literal["end_user_id"], Literal["user_email"], Literal["context"]] = (
            "claims",
            "end_user_id",
            "user_email",
            "context",
        )
        def __new__(
            cls,
            claims: dict[str, object],
            end_user_id: str | None,
            user_email: str | None,
            context: RustKeyContext,
        ) -> RustIdentity.MappedJwtKey: ...
        @property
        def claims(self) -> dict[str, object]: ...
        @property
        def end_user_id(self) -> str | None: ...
        @property
        def user_email(self) -> str | None: ...
        @property
        def context(self) -> RustKeyContext: ...

    @final
    class AutoRegisteredJwtKey(RustIdentity):
        """`org_id` is the JWT's and is set only for a key created for it."""

        __match_args__: tuple[
            Literal["claims"],
            Literal["end_user_id"],
            Literal["user_email"],
            Literal["org_id"],
            Literal["user"],
            Literal["context"],
        ] = ("claims", "end_user_id", "user_email", "org_id", "user", "context")
        def __new__(
            cls,
            claims: dict[str, object],
            end_user_id: str | None,
            user_email: str | None,
            org_id: str | None,
            user: LiteLLM_UserTable | None,
            context: RustKeyContext,
        ) -> RustIdentity.AutoRegisteredJwtKey: ...
        @property
        def claims(self) -> dict[str, object]: ...
        @property
        def end_user_id(self) -> str | None: ...
        @property
        def user_email(self) -> str | None: ...
        @property
        def org_id(self) -> str | None: ...
        @property
        def user(self) -> LiteLLM_UserTable | None: ...
        @property
        def context(self) -> RustKeyContext: ...

    @final
    class AutoRegisteredJwt(RustIdentity):
        """`org_id` is the JWT's and is set only for a key created for it."""

        __match_args__: tuple[
            Literal["claims"],
            Literal["end_user_id"],
            Literal["user_email"],
            Literal["org_id"],
            Literal["user"],
            Literal["key"],
            Literal["project"],
        ] = ("claims", "end_user_id", "user_email", "org_id", "user", "key", "project")
        def __new__(
            cls,
            claims: dict[str, object],
            end_user_id: str | None,
            user_email: str | None,
            org_id: str | None,
            user: LiteLLM_UserTable | None,
            key: UserAPIKeyAuth,
            project: LiteLLM_ProjectTableCachedObj | None,
        ) -> RustIdentity.AutoRegisteredJwt: ...
        @property
        def claims(self) -> dict[str, object]: ...
        @property
        def end_user_id(self) -> str | None: ...
        @property
        def user_email(self) -> str | None: ...
        @property
        def org_id(self) -> str | None: ...
        @property
        def user(self) -> LiteLLM_UserTable | None: ...
        @property
        def key(self) -> UserAPIKeyAuth: ...
        @property
        def project(self) -> LiteLLM_ProjectTableCachedObj | None: ...

    @final
    class Jwt(RustIdentity):
        __match_args__: tuple[
            Literal["claims"],
            Literal["is_proxy_admin"],
            Literal["user_id"],
            Literal["user_email"],
            Literal["team_id"],
            Literal["org_id"],
            Literal["end_user_id"],
            Literal["agent_id"],
            Literal["managed_agent"],
            Literal["user"],
            Literal["team"],
            Literal["membership"],
            Literal["org"],
            Literal["end_user"],
        ] = (
            "claims",
            "is_proxy_admin",
            "user_id",
            "user_email",
            "team_id",
            "org_id",
            "end_user_id",
            "agent_id",
            "managed_agent",
            "user",
            "team",
            "membership",
            "org",
            "end_user",
        )
        def __new__(
            cls,
            claims: dict[str, object],
            is_proxy_admin: bool,
            user_id: str | None,
            user_email: str | None,
            team_id: str | None,
            org_id: str | None,
            end_user_id: str | None,
            agent_id: str | None,
            managed_agent: ManagedAgentContext | None,
            user: LiteLLM_UserTable | None,
            team: LiteLLM_TeamTable | None,
            membership: LiteLLM_TeamMembership | None,
            org: LiteLLM_OrganizationTable | None,
            end_user: EndUserRow | None,
        ) -> RustIdentity.Jwt: ...
        @property
        def claims(self) -> dict[str, object]: ...
        @property
        def is_proxy_admin(self) -> bool: ...
        @property
        def user_id(self) -> str | None: ...
        @property
        def user_email(self) -> str | None: ...
        @property
        def team_id(self) -> str | None: ...
        @property
        def org_id(self) -> str | None: ...
        @property
        def end_user_id(self) -> str | None: ...
        @property
        def agent_id(self) -> str | None: ...
        @property
        def managed_agent(self) -> ManagedAgentContext | None: ...
        @property
        def user(self) -> LiteLLM_UserTable | None: ...
        @property
        def team(self) -> LiteLLM_TeamTable | None: ...
        @property
        def membership(self) -> LiteLLM_TeamMembership | None: ...
        @property
        def org(self) -> LiteLLM_OrganizationTable | None: ...
        @property
        def end_user(self) -> EndUserRow | None: ...

_AuthenticatedIdentity = (
    RustIdentity.NoMasterKey
    | RustIdentity.UserAuthRoute
    | RustIdentity.CachedAdmin
    | RustIdentity.MasterKey
    | RustIdentity.VirtualKey
    | RustIdentity.MappedJwtKey
    | RustIdentity.AutoRegisteredJwtKey
    | RustIdentity.AutoRegisteredJwt
    | RustIdentity.Jwt
)

@disjoint_base
class RustTeamGrant:
    @final
    class NoTeam(RustTeamGrant):
        __match_args__: tuple[()] = ()

    @final
    class Loaded(RustTeamGrant):
        __match_args__: tuple[Literal["team"]] = ("team",)
        def __new__(cls, team: LiteLLM_TeamTableCachedObj) -> RustTeamGrant.Loaded: ...
        @property
        def team(self) -> LiteLLM_TeamTableCachedObj: ...

    @final
    class KeyCopy(RustTeamGrant):
        __match_args__: tuple[Literal["object_permission"]] = ("object_permission",)
        def __new__(cls, object_permission: LiteLLM_ObjectPermissionTable | None) -> RustTeamGrant.KeyCopy: ...
        @property
        def object_permission(self) -> LiteLLM_ObjectPermissionTable | None: ...

@final
class RustKeyContext:
    def __new__(
        cls,
        key: UserAPIKeyAuth,
        end_user: EndUserRow,
        *,
        owner: LiteLLM_UserTable | None = None,
        team: RustTeamGrant,
        project: LiteLLM_ProjectTableCachedObj | None = None,
    ) -> RustKeyContext: ...
    @property
    def key(self) -> UserAPIKeyAuth: ...
    @property
    def end_user(self) -> EndUserRow: ...
    @property
    def owner(self) -> LiteLLM_UserTable | None: ...
    @property
    def team(self) -> RustTeamGrant: ...
    @property
    def project(self) -> LiteLLM_ProjectTableCachedObj | None: ...

@disjoint_base
class RustDenial:
    @final
    class Proxy(RustDenial):
        __match_args__: tuple[Literal["status"], Literal["message"], Literal["error_type"], Literal["param"]] = (
            "status",
            "message",
            "error_type",
            "param",
        )
        def __new__(cls, status: int, message: str, error_type: str, param: str | None) -> RustDenial.Proxy: ...
        @property
        def status(self) -> int: ...
        @property
        def message(self) -> str: ...
        @property
        def error_type(self) -> str: ...
        @property
        def param(self) -> str | None: ...

    @final
    class Http(RustDenial):
        __match_args__: tuple[Literal["status"], Literal["detail"]] = ("status", "detail")
        def __new__(cls, status: int, detail: str) -> RustDenial.Http: ...
        @property
        def status(self) -> int: ...
        @property
        def detail(self) -> str: ...

    @final
    class InvalidVirtualKey(RustDenial):
        __match_args__: tuple[Literal["status"], Literal["detail"]] = ("status", "detail")
        def __new__(cls, status: int, detail: str) -> RustDenial.InvalidVirtualKey: ...
        @property
        def status(self) -> int: ...
        @property
        def detail(self) -> str: ...

    @final
    class ModelAccess(RustDenial):
        __match_args__: tuple[
            Literal["status"], Literal["detail"], Literal["internal_message"], Literal["error_type"]
        ] = (
            "status",
            "detail",
            "internal_message",
            "error_type",
        )
        def __new__(
            cls, status: int, detail: str, internal_message: str, error_type: str
        ) -> RustDenial.ModelAccess: ...
        @property
        def status(self) -> int: ...
        @property
        def detail(self) -> str: ...
        @property
        def internal_message(self) -> str: ...
        @property
        def error_type(self) -> str: ...

    @final
    class Plain(RustDenial):
        __match_args__: tuple[Literal["message"]] = ("message",)
        def __new__(cls, message: str) -> RustDenial.Plain: ...
        @property
        def message(self) -> str: ...

    @final
    class BudgetExceeded(RustDenial):
        __match_args__: tuple[
            Literal["current_cost"],
            Literal["max_budget"],
            Literal["message"],
            Literal["entity_type"],
            Literal["entity_id"],
        ] = ("current_cost", "max_budget", "message", "entity_type", "entity_id")
        def __new__(
            cls,
            current_cost: float,
            max_budget: float,
            message: str,
            entity_type: str | None,
            entity_id: str | None,
        ) -> RustDenial.BudgetExceeded: ...
        @property
        def current_cost(self) -> float: ...
        @property
        def max_budget(self) -> float: ...
        @property
        def message(self) -> str: ...
        @property
        def entity_type(self) -> str | None: ...
        @property
        def entity_id(self) -> str | None: ...

    @final
    class TeamNotFound(RustDenial):
        __match_args__: tuple[Literal["team_id"]] = ("team_id",)
        def __new__(cls, team_id: str) -> RustDenial.TeamNotFound: ...
        @property
        def team_id(self) -> str: ...

    @final
    class KeyNotFound(RustDenial):
        __match_args__: tuple[Literal["hash"]] = ("hash",)
        def __new__(cls, hash: str) -> RustDenial.KeyNotFound: ...
        @property
        def hash(self) -> str: ...

    @final
    class NoMatchingJwtPublicKey(RustDenial):
        __match_args__: tuple[Literal["message"]] = ("message",)
        def __new__(cls, message: str) -> RustDenial.NoMatchingJwtPublicKey: ...
        @property
        def message(self) -> str: ...

    @final
    class IdJagNotBearer(RustDenial):
        __match_args__: tuple[Literal["message"]] = ("message",)
        def __new__(cls, message: str) -> RustDenial.IdJagNotBearer: ...
        @property
        def message(self) -> str: ...

@final
class RustAuthOutcome:
    @property
    def is_denied(self) -> bool: ...
    @property
    def identity(self) -> _AuthenticatedIdentity | None: ...
    @property
    def denial(self) -> RustDenial | None: ...
    @property
    def claims(self) -> dict[str, object] | None: ...
    @property
    def assertion_rejected(self) -> bool: ...
    @property
    def claim_identity(self) -> RustClaimIdentity | None: ...
    @property
    def mapping(self) -> RustJwtMapping | None: ...
    @property
    def mapped_key(self) -> UserAPIKeyAuth | None: ...
    @property
    def failed_authentication(self) -> bool: ...
    @property
    def denied_key(self) -> UserAPIKeyAuth | None: ...

@disjoint_base
class RustAuthStep:
    @final
    class ValidatedEndUserId(RustAuthStep):
        __match_args__: tuple[Literal["end_user_id"]] = ("end_user_id",)
        def __new__(cls, end_user_id: str) -> RustAuthStep.ValidatedEndUserId: ...
        @property
        def end_user_id(self) -> str: ...

    @final
    class PrefetchIdentity(RustAuthStep):
        __match_args__: tuple[Literal["token"], Literal["end_user_id"]] = ("token", "end_user_id")
        def __new__(cls, token: str | None, end_user_id: str | None) -> RustAuthStep.PrefetchIdentity: ...
        @property
        def token(self) -> str | None: ...
        @property
        def end_user_id(self) -> str | None: ...

    @final
    class EndUser(RustAuthStep):
        __match_args__: tuple[Literal["end_user_id"]] = ("end_user_id",)
        def __new__(cls, end_user_id: str | None) -> RustAuthStep.EndUser: ...
        @property
        def end_user_id(self) -> str | None: ...

    @final
    class CachedKey(RustAuthStep):
        __match_args__: tuple[Literal["hash"]] = ("hash",)
        def __new__(cls, hash: str) -> RustAuthStep.CachedKey: ...
        @property
        def hash(self) -> str: ...

    @final
    class UiKey(RustAuthStep):
        __match_args__: tuple[Literal["token"]] = ("token",)
        def __new__(cls, token: str) -> RustAuthStep.UiKey: ...
        @property
        def token(self) -> str: ...

    @final
    class EvictKey(RustAuthStep):
        __match_args__: tuple[Literal["hash"]] = ("hash",)
        def __new__(cls, hash: str) -> RustAuthStep.EvictKey: ...
        @property
        def hash(self) -> str: ...

    @final
    class CachedTeam(RustAuthStep):
        __match_args__: tuple[Literal["team_id"]] = ("team_id",)
        def __new__(cls, team_id: str) -> RustAuthStep.CachedTeam: ...
        @property
        def team_id(self) -> str: ...

    @final
    class WithTeam(RustAuthStep):
        __match_args__: tuple[Literal["key"], Literal["team"]] = ("key", "team")
        def __new__(cls, key: UserAPIKeyAuth, team: LiteLLM_TeamTableCachedObj) -> RustAuthStep.WithTeam: ...
        @property
        def key(self) -> UserAPIKeyAuth: ...
        @property
        def team(self) -> LiteLLM_TeamTableCachedObj: ...

    @final
    class DbKey(RustAuthStep):
        __match_args__: tuple[Literal["hash"], Literal["end_user"]] = ("hash", "end_user")
        def __new__(cls, hash: str, end_user: EndUserRow) -> RustAuthStep.DbKey: ...
        @property
        def hash(self) -> str: ...
        @property
        def end_user(self) -> EndUserRow: ...

    @final
    class WithTempBudget(RustAuthStep):
        __match_args__: tuple[Literal["key"]] = ("key",)
        def __new__(cls, key: UserAPIKeyAuth) -> RustAuthStep.WithTempBudget: ...
        @property
        def key(self) -> UserAPIKeyAuth: ...

    @final
    class NormalizeModel(RustAuthStep):
        __match_args__: tuple[Literal["key"]] = ("key",)
        def __new__(cls, key: UserAPIKeyAuth) -> RustAuthStep.NormalizeModel: ...
        @property
        def key(self) -> UserAPIKeyAuth: ...

    @final
    class PrefetchAuthObjects(RustAuthStep):
        __match_args__: tuple[Literal["key"], Literal["end_user"]] = ("key", "end_user")
        def __new__(cls, key: UserAPIKeyAuth, end_user: EndUserRow) -> RustAuthStep.PrefetchAuthObjects: ...
        @property
        def key(self) -> UserAPIKeyAuth: ...
        @property
        def end_user(self) -> EndUserRow: ...

    @final
    class KeyOwner(RustAuthStep):
        __match_args__: tuple[Literal["user_id"]] = ("user_id",)
        def __new__(cls, user_id: str) -> RustAuthStep.KeyOwner: ...
        @property
        def user_id(self) -> str: ...

    @final
    class KeySkipsBudgetChecks(RustAuthStep):
        __match_args__: tuple[Literal["key"]] = ("key",)
        def __new__(cls, key: UserAPIKeyAuth) -> RustAuthStep.KeySkipsBudgetChecks: ...
        @property
        def key(self) -> UserAPIKeyAuth: ...

    @final
    class TeamMemberBudget(RustAuthStep):
        __match_args__: tuple[Literal["key"], Literal["owner"]] = ("key", "owner")
        def __new__(cls, key: UserAPIKeyAuth, owner: LiteLLM_UserTable | None) -> RustAuthStep.TeamMemberBudget: ...
        @property
        def key(self) -> UserAPIKeyAuth: ...
        @property
        def owner(self) -> LiteLLM_UserTable | None: ...

    @final
    class KeyBudgets(RustAuthStep):
        __match_args__: tuple[Literal["key"], Literal["owner"], Literal["runs_inference_checks"]] = (
            "key",
            "owner",
            "runs_inference_checks",
        )
        def __new__(
            cls,
            key: UserAPIKeyAuth,
            owner: LiteLLM_UserTable | None,
            runs_inference_checks: bool,
        ) -> RustAuthStep.KeyBudgets: ...
        @property
        def key(self) -> UserAPIKeyAuth: ...
        @property
        def owner(self) -> LiteLLM_UserTable | None: ...
        @property
        def runs_inference_checks(self) -> bool: ...

    @final
    class JwtUserModelBudget(RustAuthStep):
        __match_args__: tuple[Literal["user"], Literal["user_id"], Literal["team_id"]] = ("user", "user_id", "team_id")
        def __new__(
            cls, user: LiteLLM_UserTable, user_id: str, team_id: str | None
        ) -> RustAuthStep.JwtUserModelBudget: ...
        @property
        def user(self) -> LiteLLM_UserTable: ...
        @property
        def user_id(self) -> str: ...
        @property
        def team_id(self) -> str | None: ...

    @final
    class KeyTeam(RustAuthStep):
        __match_args__: tuple[Literal["team_id"]] = ("team_id",)
        def __new__(cls, team_id: str) -> RustAuthStep.KeyTeam: ...
        @property
        def team_id(self) -> str: ...

    @final
    class ObjectPermission(RustAuthStep):
        __match_args__: tuple[Literal["id"]] = ("id",)
        def __new__(cls, id: str) -> RustAuthStep.ObjectPermission: ...
        @property
        def id(self) -> str: ...

    @final
    class Project(RustAuthStep):
        __match_args__: tuple[Literal["project_id"]] = ("project_id",)
        def __new__(cls, project_id: str) -> RustAuthStep.Project: ...
        @property
        def project_id(self) -> str: ...

    @final
    class ProxyBudgetAlert(RustAuthStep):
        __match_args__: tuple[Literal["key"]] = ("key",)
        def __new__(cls, key: UserAPIKeyAuth) -> RustAuthStep.ProxyBudgetAlert: ...
        @property
        def key(self) -> UserAPIKeyAuth: ...

    @final
    class FetchJson(RustAuthStep):
        __match_args__: tuple[Literal["url"]] = ("url",)
        def __new__(cls, url: str) -> RustAuthStep.FetchJson: ...
        @property
        def url(self) -> str: ...

    @final
    class FetchUserinfo(RustAuthStep):
        __match_args__: tuple[Literal["endpoint"], Literal["token"]] = ("endpoint", "token")
        def __new__(cls, endpoint: str, token: str) -> RustAuthStep.FetchUserinfo: ...
        @property
        def endpoint(self) -> str: ...
        @property
        def token(self) -> str: ...

    @final
    class CachedDocument(RustAuthStep):
        __match_args__: tuple[Literal["key"]] = ("key",)
        def __new__(cls, key: str) -> RustAuthStep.CachedDocument: ...
        @property
        def key(self) -> str: ...

    @final
    class CacheDocument(RustAuthStep):
        __match_args__: tuple[Literal["key"], Literal["value"], Literal["ttl_seconds"]] = (
            "key",
            "value",
            "ttl_seconds",
        )
        def __new__(cls, key: str, value: object, ttl_seconds: float) -> RustAuthStep.CacheDocument: ...
        @property
        def key(self) -> str: ...
        @property
        def value(self) -> object: ...
        @property
        def ttl_seconds(self) -> float: ...

    @final
    class CachedKeyMapping(RustAuthStep):
        __match_args__: tuple[Literal["claim_field"], Literal["claim_value"], Literal["issuer"]] = (
            "claim_field",
            "claim_value",
            "issuer",
        )
        def __new__(cls, claim_field: str, claim_value: str, issuer: str | None) -> RustAuthStep.CachedKeyMapping: ...
        @property
        def claim_field(self) -> str: ...
        @property
        def claim_value(self) -> str: ...
        @property
        def issuer(self) -> str | None: ...

    @final
    class CacheKeyMapping(RustAuthStep):
        __match_args__: tuple[
            Literal["claim_field"], Literal["claim_value"], Literal["issuer"], Literal["value"], Literal["ttl_seconds"]
        ] = ("claim_field", "claim_value", "issuer", "value", "ttl_seconds")
        def __new__(
            cls, claim_field: str, claim_value: str, issuer: str | None, value: object, ttl_seconds: float
        ) -> RustAuthStep.CacheKeyMapping: ...
        @property
        def claim_field(self) -> str: ...
        @property
        def claim_value(self) -> str: ...
        @property
        def issuer(self) -> str | None: ...
        @property
        def value(self) -> object: ...
        @property
        def ttl_seconds(self) -> float: ...

    @final
    class ForgetKeyMapping(RustAuthStep):
        __match_args__: tuple[Literal["claim_field"], Literal["claim_value"], Literal["issuer"]] = (
            "claim_field",
            "claim_value",
            "issuer",
        )
        def __new__(cls, claim_field: str, claim_value: str, issuer: str | None) -> RustAuthStep.ForgetKeyMapping: ...
        @property
        def claim_field(self) -> str: ...
        @property
        def claim_value(self) -> str: ...
        @property
        def issuer(self) -> str | None: ...

    @final
    class Team(RustAuthStep):
        __match_args__: tuple[Literal["team_id"], Literal["upsert"]] = ("team_id", "upsert")
        def __new__(cls, team_id: str, upsert: bool) -> RustAuthStep.Team: ...
        @property
        def team_id(self) -> str: ...
        @property
        def upsert(self) -> bool: ...

    @final
    class TeamByAlias(RustAuthStep):
        __match_args__: tuple[Literal["alias"]] = ("alias",)
        def __new__(cls, alias: str) -> RustAuthStep.TeamByAlias: ...
        @property
        def alias(self) -> str: ...

    @final
    class GrantingTeam(RustAuthStep):
        __match_args__: tuple[Literal["team_id"]] = ("team_id",)
        def __new__(cls, team_id: str) -> RustAuthStep.GrantingTeam: ...
        @property
        def team_id(self) -> str: ...

    @final
    class BindTeamMember(RustAuthStep):
        __match_args__: tuple[Literal["team"], Literal["roster"], Literal["user_id"]] = ("team", "roster", "user_id")
        def __new__(cls, team: LiteLLM_TeamTable, roster: TeamRoster, user_id: str) -> RustAuthStep.BindTeamMember: ...
        @property
        def team(self) -> LiteLLM_TeamTable: ...
        @property
        def roster(self) -> TeamRoster: ...
        @property
        def user_id(self) -> str: ...

    @final
    class LoadTeamMembership(RustAuthStep):
        __match_args__: tuple[Literal["user_id"], Literal["team_id"]] = ("user_id", "team_id")
        def __new__(cls, user_id: str, team_id: str) -> RustAuthStep.LoadTeamMembership: ...
        @property
        def user_id(self) -> str: ...
        @property
        def team_id(self) -> str: ...

    @final
    class TeamModelAccess(RustAuthStep):
        __match_args__: tuple[Literal["team"], Literal["model"]] = ("team", "model")
        def __new__(cls, team: LiteLLM_TeamTable, model: str) -> RustAuthStep.TeamModelAccess: ...
        @property
        def team(self) -> LiteLLM_TeamTable: ...
        @property
        def model(self) -> str: ...

    @final
    class User(RustAuthStep):
        __match_args__: tuple[
            Literal["user_id"],
            Literal["user_email"],
            Literal["sso_user_id"],
            Literal["upsert"],
            Literal["email_verified"],
        ] = ("user_id", "user_email", "sso_user_id", "upsert", "email_verified")
        def __new__(
            cls,
            user_id: str,
            user_email: str | None,
            sso_user_id: str | None,
            upsert: bool,
            email_verified: JsonValue | None,
        ) -> RustAuthStep.User: ...
        @property
        def user_id(self) -> str: ...
        @property
        def user_email(self) -> str | None: ...
        @property
        def sso_user_id(self) -> str | None: ...
        @property
        def upsert(self) -> bool: ...
        @property
        def email_verified(self) -> JsonValue | None: ...

    @final
    class ResolveUserIdentity(RustAuthStep):
        __match_args__: tuple[
            Literal["user_id"],
            Literal["user_email"],
            Literal["sso_user_id"],
            Literal["upsert"],
            Literal["team_id"],
            Literal["email_verified"],
        ] = ("user_id", "user_email", "sso_user_id", "upsert", "team_id", "email_verified")
        def __new__(
            cls,
            user_id: str,
            user_email: str | None,
            sso_user_id: str | None,
            upsert: bool,
            team_id: str | None,
            email_verified: JsonValue | None,
        ) -> RustAuthStep.ResolveUserIdentity: ...
        @property
        def user_id(self) -> str: ...
        @property
        def user_email(self) -> str | None: ...
        @property
        def sso_user_id(self) -> str | None: ...
        @property
        def upsert(self) -> bool: ...
        @property
        def team_id(self) -> str | None: ...
        @property
        def email_verified(self) -> JsonValue | None: ...

    @final
    class SetUserRole(RustAuthStep):
        __match_args__: tuple[Literal["user"], Literal["role"]] = ("user", "role")
        def __new__(cls, user: LiteLLM_UserTable, role: str) -> RustAuthStep.SetUserRole: ...
        @property
        def user(self) -> LiteLLM_UserTable: ...
        @property
        def role(self) -> str: ...

    @final
    class PatchTeamMembership(RustAuthStep):
        __match_args__: tuple[Literal["user"], Literal["add"], Literal["remove"]] = ("user", "add", "remove")
        def __new__(
            cls,
            user: LiteLLM_UserTable,
            add: list[str],
            remove: list[str],
        ) -> RustAuthStep.PatchTeamMembership: ...
        @property
        def user(self) -> LiteLLM_UserTable: ...
        @property
        def add(self) -> list[str]: ...
        @property
        def remove(self) -> list[str]: ...

    @final
    class AddTeamMember(RustAuthStep):
        __match_args__: tuple[Literal["user_id"], Literal["team_id"]] = ("user_id", "team_id")
        def __new__(cls, user_id: str, team_id: str) -> RustAuthStep.AddTeamMember: ...
        @property
        def user_id(self) -> str: ...
        @property
        def team_id(self) -> str: ...

    @final
    class Org(RustAuthStep):
        __match_args__: tuple[Literal["org_id"]] = ("org_id",)
        def __new__(cls, org_id: str) -> RustAuthStep.Org: ...
        @property
        def org_id(self) -> str: ...

    @final
    class OrgByAlias(RustAuthStep):
        __match_args__: tuple[Literal["alias"]] = ("alias",)
        def __new__(cls, alias: str) -> RustAuthStep.OrgByAlias: ...
        @property
        def alias(self) -> str: ...

    @final
    class JwtEndUser(RustAuthStep):
        __match_args__: tuple[Literal["end_user_id"]] = ("end_user_id",)
        def __new__(cls, end_user_id: str) -> RustAuthStep.JwtEndUser: ...
        @property
        def end_user_id(self) -> str: ...

    @final
    class KeyMappingHash(RustAuthStep):
        __match_args__: tuple[Literal["claim_field"], Literal["claim_value"], Literal["issuer"]] = (
            "claim_field",
            "claim_value",
            "issuer",
        )
        def __new__(cls, claim_field: str, claim_value: str, issuer: str | None) -> RustAuthStep.KeyMappingHash: ...
        @property
        def claim_field(self) -> str: ...
        @property
        def claim_value(self) -> str: ...
        @property
        def issuer(self) -> str | None: ...

    @final
    class KeyByHash(RustAuthStep):
        __match_args__: tuple[Literal["hash"]] = ("hash",)
        def __new__(cls, hash: str) -> RustAuthStep.KeyByHash: ...
        @property
        def hash(self) -> str: ...

    @final
    class ReusableKeyHash(RustAuthStep):
        __match_args__: tuple[Literal["user_id"], Literal["team_id"]] = ("user_id", "team_id")
        def __new__(cls, user_id: str, team_id: str | None) -> RustAuthStep.ReusableKeyHash: ...
        @property
        def user_id(self) -> str: ...
        @property
        def team_id(self) -> str | None: ...

    @final
    class CreateKeyMapping(RustAuthStep):
        __match_args__: tuple[
            Literal["claim_field"],
            Literal["claim_value"],
            Literal["issuer"],
            Literal["behavior"],
            Literal["existing_hash"],
            Literal["team_id"],
            Literal["user_id"],
            Literal["org_id"],
            Literal["agent_id"],
        ] = (
            "claim_field",
            "claim_value",
            "issuer",
            "behavior",
            "existing_hash",
            "team_id",
            "user_id",
            "org_id",
            "agent_id",
        )
        def __new__(
            cls,
            claim_field: str,
            claim_value: str,
            issuer: str | None,
            behavior: str,
            existing_hash: str | None,
            team_id: str | None,
            user_id: str | None,
            org_id: str | None,
            agent_id: str | None,
        ) -> RustAuthStep.CreateKeyMapping: ...
        @property
        def claim_field(self) -> str: ...
        @property
        def claim_value(self) -> str: ...
        @property
        def issuer(self) -> str | None: ...
        @property
        def behavior(self) -> str: ...
        @property
        def existing_hash(self) -> str | None: ...
        @property
        def team_id(self) -> str | None: ...
        @property
        def user_id(self) -> str | None: ...
        @property
        def org_id(self) -> str | None: ...
        @property
        def agent_id(self) -> str | None: ...

    @final
    class ManagedAgent(RustAuthStep):
        __match_args__: tuple[Literal["claims"]] = ("claims",)
        def __new__(cls, claims: dict[str, object]) -> RustAuthStep.ManagedAgent: ...
        @property
        def claims(self) -> dict[str, object]: ...

    @final
    class RecordAgentAuthentication(RustAuthStep):
        __match_args__: tuple[Literal["agent"]] = ("agent",)
        def __new__(cls, agent: ManagedAgentContext) -> RustAuthStep.RecordAgentAuthentication: ...
        @property
        def agent(self) -> ManagedAgentContext: ...

    @final
    class RegisteredAgent(RustAuthStep):
        __match_args__: tuple[Literal["claim"]] = ("claim",)
        def __new__(cls, claim: str) -> RustAuthStep.RegisteredAgent: ...
        @property
        def claim(self) -> str: ...

    @final
    class DelegatedAgentTeam(RustAuthStep):
        __match_args__: tuple[
            Literal["user_id"],
            Literal["agent_id"],
            Literal["team_id"],
            Literal["explicit_team"],
            Literal["allowed_team_ids"],
        ] = ("user_id", "agent_id", "team_id", "explicit_team", "allowed_team_ids")
        def __new__(
            cls,
            user_id: str | None,
            agent_id: str,
            team_id: str | None,
            explicit_team: bool,
            allowed_team_ids: list[str] | None,
        ) -> RustAuthStep.DelegatedAgentTeam: ...
        @property
        def user_id(self) -> str | None: ...
        @property
        def agent_id(self) -> str: ...
        @property
        def team_id(self) -> str | None: ...
        @property
        def explicit_team(self) -> bool: ...
        @property
        def allowed_team_ids(self) -> list[str] | None: ...

    @final
    class CustomValidate(RustAuthStep):
        __match_args__: tuple[Literal["claims"]] = ("claims",)
        def __new__(cls, claims: dict[str, object]) -> RustAuthStep.CustomValidate: ...
        @property
        def claims(self) -> dict[str, object]: ...

    @final
    class Done(RustAuthStep):
        __match_args__: tuple[Literal["outcome"]] = ("outcome",)
        def __new__(cls, outcome: RustAuthOutcome) -> RustAuthStep.Done: ...
        @property
        def outcome(self) -> RustAuthOutcome: ...

@final
class RustAuth:
    @staticmethod
    def plan(request: _AuthRequest, settings: RustAuthSettings) -> RustPlan | RustDenial: ...
    @staticmethod
    def is_public_route(route: str, settings: RustAuthSettings) -> bool: ...
    @staticmethod
    def authenticate_key(request: _AuthRequest, key: str | None, settings: RustAuthSettings) -> RustAuth: ...
    @staticmethod
    def oauth2_introspection_applies(request: _AuthRequest, settings: RustAuthSettings) -> bool: ...
    @staticmethod
    def authenticate_jwt(request: _AuthRequest, settings: RustAuthSettings) -> RustAuth: ...
    @staticmethod
    def authorize_jwt(
        request: _AuthRequest,
        settings: RustAuthSettings,
        *,
        provisioning: bool,
        audience: list[str] | None = None,
    ) -> RustAuth: ...
    @staticmethod
    def resolve_jwt_identity(request: _AuthRequest, settings: RustAuthSettings) -> RustAuth: ...
    @staticmethod
    def resolve_jwt_mapping(request: _AuthRequest, settings: RustAuthSettings) -> RustAuth: ...
    @staticmethod
    def verify_jwt(
        token: str, now: float, settings: RustAuthSettings, *, audience: list[str] | None = None
    ) -> RustAuth: ...
    @staticmethod
    def verify_jwt_assertion(
        token: str, now: float, settings: RustAuthSettings, *, audience: list[str], required_claims: list[str]
    ) -> RustAuth: ...
    def resume(self) -> RustAuthStep: ...
    def fail(self) -> None: ...
    def reply_done(self) -> None: ...
    def budget_exceeded(self, error: _BudgetExceeded) -> None: ...
    def reply_bool(self, found: bool) -> None: ...
    def row(self, row: UserAPIKeyAuth | EndUserRow | LiteLLM_UserTable) -> None: ...
    def found_row(
        self,
        row: LiteLLM_TeamTableCachedObj
        | LiteLLM_ObjectPermissionTable
        | LiteLLM_ProjectTableCachedObj
        | LiteLLM_TeamMembership
        | None = None,
    ) -> None: ...
    def key(self, facts: _KeyFacts | None = None, row: UserAPIKeyAuth | None = None) -> None: ...
    def key_owner(self, row: LiteLLM_UserTable | None = None, *, deactivated: bool = False) -> None: ...
    def cached_team(
        self, row: LiteLLM_TeamTableCachedObj | None = None, *, refreshed_at: float | None = None
    ) -> None: ...
    def json(self, value: object = None) -> None: ...
    def fetch_unavailable(self, status: int) -> None: ...
    def team(self, read: _TeamFacts | str, row: LiteLLM_TeamTable | None = None) -> None: ...
    def team_alias(self, read: _TeamFacts | str, row: LiteLLM_TeamTable | None = None) -> None: ...
    def model_access(self, *, allowed: bool) -> None: ...
    def user(
        self,
        user: _UserFacts | None = None,
        row: LiteLLM_UserTable | None = None,
        *,
        membership: LiteLLM_TeamMembership | None = None,
    ) -> None: ...
    def org(self, org_id: str | None = None, row: LiteLLM_OrganizationTable | None = None) -> None: ...
    def text(self, value: str | None = None) -> None: ...
    def mapped_key(
        self, facts: _KeyFacts | None = None, row: UserAPIKeyAuth | None = None, *, user_email: str | None = None
    ) -> None: ...
    def key_mapping(self, *, token_hash: str | None, conflict: bool) -> None: ...
    def managed_agent(self, agent: _ManagedAgent | None = None) -> None: ...
    def agent_failure(self, failure: _AgentFailure | None = None) -> None: ...
    def registered_agent(self, agent: _RegisteredAgent | None = None) -> None: ...

JWT_ID_JAG_TYP: Final[str]
BOUND_DEFAULT_MAX_OUTPUT_TOKENS: Final[int]

def jwt_is_jwt(token: str | None) -> bool: ...
def jwt_unverified_claims(token: str) -> dict[str, object] | None: ...
def jwt_presents_claims(token: str, claims: dict[str, object]) -> bool: ...
def jwt_claims(claims: dict[str, object], litellm_jwtauth: LiteLLM_JWTAuth) -> RustMappedClaims: ...
def jwt_is_allowed_domain(user_email: str, litellm_jwtauth: LiteLLM_JWTAuth) -> bool: ...
def auth_database_unavailable_caller() -> tuple[str, str, str]: ...
def auth_route_matches_wildcard(route: str, pattern: str) -> bool: ...
def auth_managed_route(route: str) -> Literal["discovery", "realtime", "live", "model", "tool", "other"]: ...
def auth_managed_agent_route_allowed(route: str, method: str | None = None) -> bool: ...
def auth_route_matches_prefix(route: str, allowed_route: str) -> bool: ...
def classify_billable_route(path: str, method: str) -> tuple[Literal["llm", "mcp", "a2a"], str] | None: ...
def billable_route_passthrough_prefixes() -> list[str]: ...
def claude_code_listed_id(name: str, max_input_tokens: float | None, routes: Container[str]) -> str: ...
def claude_code_read_back(id: str, routes: Container[str]) -> str | None: ...
def claude_code_looks_listed(id: str) -> bool: ...
def claude_code_picker_accepts(name: str) -> bool: ...
def auth_route_matches_denied(route: str, denied_route: str) -> bool: ...
def auth_first_denied_route(forwarded_routes: Sequence[str], denied_sources: Sequence[object]) -> str | None: ...
def auth_jwt_team_routes_grant(route: str, team_allowed_routes: object) -> bool: ...
def auth_allowed_routes_grant(route: str, *, key: object, team: object) -> bool: ...

@final
class AuthObject:
    @staticmethod
    def virtual_key(hashed_token: str) -> AuthObject: ...
    @staticmethod
    def user(user_id: str) -> AuthObject: ...
    @staticmethod
    def lens_user_privacy(user_id: str) -> AuthObject: ...
    @staticmethod
    def team(team_id: str) -> AuthObject: ...
    @staticmethod
    def team_alias(team_alias: str) -> AuthObject: ...
    @staticmethod
    def team_membership(team_id: str, user_id: str) -> AuthObject: ...
    @staticmethod
    def team_membership_reservation(user_id: str, team_id: str) -> AuthObject: ...
    @staticmethod
    def org(org_id: str) -> AuthObject: ...
    @staticmethod
    def org_with_budget(org_id: str) -> AuthObject: ...
    @staticmethod
    def org_with_budget_last_known(org_id: str) -> AuthObject: ...
    @staticmethod
    def org_alias(org_alias: str) -> AuthObject: ...
    @staticmethod
    def project(project_id: str) -> AuthObject: ...
    @staticmethod
    def end_user(end_user_id: str) -> AuthObject: ...
    @staticmethod
    def end_user_restricted_registry() -> AuthObject: ...
    @staticmethod
    def end_user_validation(end_user_id: str) -> AuthObject: ...
    @staticmethod
    def customer_member(customer_member_id: str) -> AuthObject: ...
    @staticmethod
    def customer_org_alias(customer_org_alias: str) -> AuthObject: ...
    @staticmethod
    def customer_app_definition() -> AuthObject: ...
    @staticmethod
    def customer_app(resource_type: str, resource_id: str) -> AuthObject: ...
    @staticmethod
    def customer_app_association(scope: str, app_id: str, customer_id: str) -> AuthObject: ...
    @staticmethod
    def customer_app_budget(budget_id: str) -> AuthObject: ...
    @staticmethod
    def customer_app_key_resource(hashed_token: str) -> AuthObject: ...
    @staticmethod
    def customer_app_shared_profiles() -> AuthObject: ...
    @staticmethod
    def default_end_user_budget(budget_id: str) -> AuthObject: ...
    @staticmethod
    def team_member_default_budget(budget_id: str) -> AuthObject: ...
    @staticmethod
    def tag(tag_name: str) -> AuthObject: ...
    @staticmethod
    def tag_registry() -> AuthObject: ...
    @staticmethod
    def model_access_group(access_group_name: str) -> AuthObject: ...
    @staticmethod
    def model_access_group_registry() -> AuthObject: ...
    @staticmethod
    def access_group(access_group_id: str) -> AuthObject: ...
    @staticmethod
    def access_group_rule_name(name: str) -> AuthObject: ...
    @staticmethod
    def object_permission(object_permission_id: str) -> AuthObject: ...
    @staticmethod
    def user_object_permission(user_id: str) -> AuthObject: ...
    @staticmethod
    def agent_object_permission(agent_id: str) -> AuthObject: ...
    @staticmethod
    def managed_vector_store(vector_store_id: str) -> AuthObject: ...
    @staticmethod
    def jwt_key_mapping(claim_name: str, claim_value: str, issuer: str | None = None) -> AuthObject: ...
    @staticmethod
    def agent_identity(provider: str, tenant_id: str, client_id: str) -> AuthObject: ...
    @staticmethod
    def global_proxy_spend() -> AuthObject: ...
    @property
    def key(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...

@final
class RustTeamRoster:
    def member(self, user_id: str) -> object: ...

@final
class AuthCache:
    def __new__(
        cls,
        client: RedisClient | None,
        *,
        memory_entries: int,
        memory_ttl_seconds: float | None = None,
    ) -> AuthCache: ...
    def attach(self, client: RedisClient) -> bool: ...
    @property
    def has_redis(self) -> bool: ...
    def get(self, key: AuthObject, request: RequestRedis | None) -> Future[object]: ...
    def reconfigure(self, *, memory_entries: int, memory_ttl_seconds: float | None = None) -> None: ...
    def get_sync(self, key: AuthObject) -> object: ...
    def set(
        self, key: AuthObject, value: object, ttl_seconds: float | None, request: RequestRedis | None
    ) -> Future[None]: ...
    def set_sync(
        self, key: AuthObject, value: object, ttl_seconds: float | None, request: RequestRedis | None
    ) -> None: ...
    def lease(self, key: AuthObject) -> Future[str | None]: ...
    def set_leased(
        self,
        key: AuthObject,
        lease: str | None,
        value: object,
        ttl_seconds: float | None,
        request: RequestRedis | None,
    ) -> Future[bool]: ...
    def declare_set(
        self, key: AuthObject, value: object, ttl_seconds: float | None, send: RustSend
    ) -> RustPending[None]: ...
    def declare_delete(self, key: str, send: RustSend) -> RustPending[None]: ...
    def set_many(
        self,
        entries: Sequence[tuple[AuthObject, object]],
        ttl_seconds: float | None,
        request: RequestRedis | None,
    ) -> Future[None]: ...
    def write_back(
        self, entries: Sequence[tuple[AuthObject, object, float | None]], send: RustSend
    ) -> Future[None]: ...
    def delete(self, keys: Sequence[str]) -> Future[None]: ...
    def delete_sync(self, keys: Sequence[str]) -> None: ...
    def get_many(
        self, keys: Sequence[AuthObject], send: RustSend, *, bool_ttl_seconds: float | None = None
    ) -> RustPending[list[object]] | None: ...
    def increment_if_present(self, key: AuthObject, amount: float) -> Future[float | None]: ...
    def get_local(self, key: AuthObject) -> object: ...
    def team_snapshot(
        self, key: AuthObject, request: RequestRedis | None
    ) -> Future[tuple[object, RustTeamRoster | None] | None]: ...
    def team_fields(
        self,
        key: AuthObject,
        fields: Sequence[str] | None,
        user_id: str | None,
        request: RequestRedis | None,
    ) -> Future[object]: ...
    def local_team_fields(self, key: AuthObject, fields: Sequence[str] | None, user_id: str | None) -> object: ...
    def add_local_spend(self, key: AuthObject, delta: float) -> bool: ...
    def get_local_by_key(self, key: str) -> object: ...
    def set_local(self, key: AuthObject, value: object, ttl_seconds: float | None = None) -> None: ...
    def delete_local(self, key: str) -> None: ...
    def flush_local(self) -> None: ...
    def len_local(self) -> LocalSizes: ...

@final
class RustCacheInvalidation:
    def __new__(
        cls,
        client: RedisClient,
        namespace: str | None,
        auth_cache: AuthCache,
        spend_counters: SpendCounters,
        python_caches: object,
    ) -> RustCacheInvalidation: ...
    @property
    def channel(self) -> str: ...
    def publish(self, cache_key: str, new_value: float | None = None, ttl: float | None = None) -> bool: ...
    def broadcast_evictions(self, cache_keys: Sequence[str]) -> Future[None]: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...

@final
class SpendRead:
    __hash__: ClassVar[None]  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleMethodOverride]  # PyO3 `eq` without `hash` sets it to None
    def __new__(cls, value: float | None, from_redis: bool) -> SpendRead: ...
    @property
    def value(self) -> float | None: ...
    @property
    def from_redis(self) -> bool: ...

@final
class Budgets:
    def __new__(cls, spend_counters: SpendCounters) -> Budgets: ...
    def reserve(self, plan: BudgetPlan, observed: tuple[Mapping[str, object], ...]) -> Future[JsonValue]: ...
    def settle(
        self,
        reservation: BudgetReservation,
        window_resets: tuple[str | None, ...],
        observed: tuple[float | None, ...],
        actual: float,
        apply_consistent: bool,
    ) -> Future[JsonValue]: ...
    def charge_counters(
        self,
        step: Mapping[str, object],
        record: BudgetReservation | None,
        reservation: dict[str, object] | None,
        request: RequestRedis | None,
        host: object,
        /,
    ) -> Execution: ...

def billable_service_tier(requested: str | None, served: str | None) -> str | None: ...
def cost_per_second(
    model: str, custom_llm_provider: str | None, duration: float = 0.0, row: Mapping[str, object] | None = None
) -> tuple[float, float]: ...
def budget_check_decision(check: BudgetCheck) -> JsonValue: ...

@final
class SpendCounters:
    def __new__(cls, client: RedisClient | None) -> SpendCounters: ...
    def attach(self, client: RedisClient) -> bool: ...
    @property
    def has_redis(self) -> bool: ...
    @property
    def redis_ttl_seconds(self) -> float | None: ...
    def set_committed_ttl(self, ttl_seconds: float) -> None: ...
    def read(self, counter: str) -> Future[SpendRead]: ...
    def read_many(self, counters: Sequence[str], send: RustSend) -> RustPending[list[float | None] | None] | None: ...
    def increment(self, counter: str, amount: float) -> Future[float]: ...
    def increment_many(self, increments: Sequence[tuple[str, float]]) -> Future[list[float]]: ...
    def increment_many_post_call(self, request: RequestRedis, increments: Sequence[tuple[str, float]]) -> bool: ...
    def set_max(self, counter: str, spend: float) -> Future[float | None]: ...
    def seed(self, counter: str, spend: float, *, increment_if_lost: bool) -> Future[float]: ...
    def set(self, counter: str, spend: float, ttl_seconds: float | None = None) -> Future[None]: ...
    def delete(self, counters: Sequence[str]) -> Future[None]: ...
    def refresh_ttl(self, counter: str) -> Future[bool]: ...
    def get_local(self, counter: str) -> float | None: ...
    def set_local(self, counter: str, spend: float, ttl_seconds: float | None = None) -> None: ...
    def delete_local(self, counter: str) -> None: ...
    def increment_local(self, counter: str, amount: float) -> float: ...
    def flush_local(self) -> None: ...
    def snapshot(self) -> dict[str, float]: ...

@final
class DatabaseEndpoint:
    @staticmethod
    def resolve(
        url: str,
        max_connections: int,
        *,
        replica: bool = False,
        client_identity: NativeClientIdentity | None = None,
    ) -> Future[DatabaseEndpoint]: ...

@final
class RustDatabase:
    @staticmethod
    def connect(
        events: NativeDatabaseEvents, writer: DatabaseEndpoint, reader: DatabaseEndpoint | None = None
    ) -> Future[RustDatabase]: ...
    def set_writer_password(self, password: str) -> None: ...
    def set_reader_password(self, password: str) -> None: ...
    def health_check(self) -> Future[None]: ...
    def close(self) -> Future[None]: ...

@final
class RustSpendLogWriter:
    def __new__(
        cls,
        database: RustDatabase,
        *,
        queue_max_bytes: int,
        write_batch_max_bytes: int,
        write_batch_max_rows: int,
        on_flush_request: Callable[[], None],
    ) -> RustSpendLogWriter: ...
    def enqueue(self, rows: Sequence[str], at_head: bool, max_bytes: int) -> int: ...
    def flush(
        self,
        limit: int,
        retention: tuple[Sequence[str] | None, Sequence[str] | None] | None = None,
        *,
        disable_spend_logs: bool = False,
        disable_error_logs: bool = False,
    ) -> Future[list[dict[str, object]]]: ...
    def wait_idle(self) -> Future[None]: ...
    def dequeue(self, limit: int) -> list[str]: ...
    def dequeue_failed_pass(self, pass_id: int, /) -> list[str]: ...
    def __len__(self) -> int: ...

@final
class RustKeyRepository:
    def __new__(cls, database: RustDatabase) -> RustKeyRepository: ...
    def find(self, token: str, *, use_writer: bool = False) -> Future[object]: ...

@final
class RustKeyLookupRepository:
    def __new__(cls, database: RustDatabase) -> RustKeyLookupRepository: ...
    def alias_in_use(self, key_alias: str, *, except_token: str | None = None) -> Future[bool]: ...
    def tokens_of_user(self, user_id: str) -> Future[list[str]]: ...
    def count_of_project(self, project_id: str) -> Future[int]: ...
    def limits_of_team(self, team_id: str) -> Future[list[str]]: ...
    def newest_reusable_token(
        self, user_id: str, team_id: str | None, *, ui_session_team_id: str
    ) -> Future[str | None]: ...

@final
class RustKeyOwnersRepository:
    def __new__(cls, database: RustDatabase) -> RustKeyOwnersRepository: ...
    def find(
        self,
        *,
        user_id: str | None,
        team_id: str | None,
        membership_user_id: str | None,
        organization_id: str | None,
        project_id: str | None,
    ) -> Future[str]: ...

@final
class RustJwtKeyMappingRepository:
    def __new__(cls, database: RustDatabase) -> RustJwtKeyMappingRepository: ...
    def mapped_token(
        self, jwt_claim_name: str, jwt_claim_value: str, jwt_issuer: str | None = None
    ) -> Future[str | None]: ...
    def mapped_claims(self, tokens: Sequence[str]) -> Future[list[tuple[str, str, str]]]: ...
    def insert(
        self, jwt_claim_name: str, jwt_claim_value: str, token: str, *, jwt_issuer: str | None = None, written_by: str
    ) -> Future[tuple[bool, str | None]]: ...

@final
class RustModelAccessGroupRepository:
    def __new__(cls, database: RustDatabase) -> RustModelAccessGroupRepository: ...
    def find_names(self, limit: int) -> Future[list[str]]: ...
    def find_budgets(
        self, names: Sequence[str]
    ) -> Future[list[tuple[str, float, float | None, float | None, bool]]]: ...

@final
class RustBudgetRepository:
    def __new__(cls, database: RustDatabase) -> RustBudgetRepository: ...
    def find_end_user_default_budget(self, budget_id: str) -> Future[str | None]: ...
    def find_team_member_default_budget(self, budget_id: str, *, use_writer: bool = False) -> Future[str | None]: ...

@final
class RustBudgetWindowSpendRepository:
    def __new__(cls, database: RustDatabase) -> RustBudgetWindowSpendRepository: ...
    def find(
        self, entity_type: str, entity_id: str, window_duration: str, *, use_writer: bool = False
    ) -> Future[str | None]: ...
    def open(
        self, entity_type: str, entity_id: str, window_duration: str, start: datetime, replaces: datetime | None
    ) -> Future[None]: ...

@final
class RustCredentialRepository:
    def __new__(cls, database: RustDatabase) -> RustCredentialRepository: ...
    def find_all(self) -> Future[list[str]]: ...
    def find_by_name(
        self, credential_name: str, *, prefer_writer: bool = False, use_writer: bool = False
    ) -> Future[str | None]: ...
    def insert(
        self,
        *,
        credential_name: str,
        display_name: str | None,
        credential_values: str,
        credential_info: str,
        written_by: str,
    ) -> Future[bool]: ...
    def update(
        self,
        *,
        credential_name: str,
        display_name: str | None,
        credential_values: str,
        credential_info: str,
        written_by: str,
    ) -> Future[bool]: ...
    def delete(self, credential_name: str) -> Future[bool]: ...

@final
class RustCustomerHierarchyRepository:
    def __new__(cls, database: RustDatabase) -> RustCustomerHierarchyRepository: ...
    def member(self, customer_member_id: str) -> Future[str | None]: ...
    def team_policy(self, entity_id: str) -> Future[str | None]: ...
    def organization_policy(self, entity_id: str) -> Future[str | None]: ...
    def organizations(self, alias: str) -> Future[list[str]]: ...

@final
class RustWorkflowRepository:
    def __new__(cls, database: RustDatabase) -> RustWorkflowRepository: ...
    def create(
        self, workflow_type: str, created_by: str, input_json: str | None, metadata: str | None
    ) -> Future[str]: ...
    def find(self, run_id: str, latest: bool) -> Future[str | None]: ...
    def runs(
        self, workflow_type: str | None, statuses: list[str] | None, owner: str | None, limit: int
    ) -> Future[list[str]]: ...
    def update(
        self, run_id: str, status: str | None, output: str | None, metadata: str | None
    ) -> Future[str | None]: ...
    def append_event(
        self, run_id: str, event_type: str, step_name: str, data: str | None, status: str | None
    ) -> Future[str | None]: ...
    def append_message(self, run_id: str, role: str, content: str, session_id: str | None) -> Future[str | None]: ...
    def events(self, run_id: str, limit: int) -> Future[list[str]]: ...
    def messages(self, run_id: str, limit: int) -> Future[list[str]]: ...

@final
class RustEndUserRepository:
    def __new__(cls, database: RustDatabase) -> RustEndUserRepository: ...
    def find_with_budget_and_object_permission(self, end_user_id: str) -> Future[str | None]: ...
    def find_restricted_ids(self, limit: int) -> Future[list[str]]: ...

@final
class RustUserRepository:
    def __new__(cls, database: RustDatabase) -> RustUserRepository: ...
    def resolve(
        self,
        user_id: str,
        *,
        sso_user_id: str | None = None,
        user_email: str | None = None,
        email_verified: bool | None = None,
        links_any_user: bool,
        use_writer: bool = False,
        read_only: bool = False,
    ) -> Future[str | None]: ...
    def email_belongs_to_another_user(self, user_email: str, user_id: str) -> Future[bool]: ...
    def backfill_email(self, user_id: str, user_email: str, *, links_any_user: bool) -> Future[str | None]: ...
    def set_role(self, user_id: str, user_role: str) -> Future[str | None]: ...
    def deactivate(self, user_id: str) -> Future[str | None]: ...
    def lens_privacy(self, user_id: str) -> Future[str | None]: ...
    def set_lens_privacy(
        self, user_id: str, *, opted_out: bool | None = None, excluded: bool | None = None
    ) -> Future[str | None]: ...
    def lens_exclusions(self, cursor: str | None, limit: int) -> Future[list[str]]: ...
    def blocked_lens_owners(self, user_ids: Sequence[str]) -> Future[list[str]]: ...
    def insert(
        self,
        user_id: str,
        *,
        sso_user_id: str | None = None,
        user_email: str | None = None,
        links_any_user: bool,
        user_role: str | None = None,
        max_budget: float | None = None,
        budget_duration: str | None = None,
        budget_reset_at: float | None = None,
        models: Sequence[str] | None = None,
        budget_limits: str | None = None,
        tpm_limit: int | None = None,
        rpm_limit: int | None = None,
        max_parallel_requests: int | None = None,
        user_alias: str | None = None,
        team_id: str | None = None,
        organization_id: str | None = None,
        object_permission_id: str | None = None,
        password_reset_required: bool | None = None,
        metadata: str | None = None,
        allowed_cache_controls: Sequence[str] | None = None,
        policies: Sequence[str] | None = None,
        model_max_budget: str | None = None,
    ) -> Future[tuple[bool, str | None]]: ...

@final
class RustTeamRepository:
    def __new__(cls, database: RustDatabase) -> RustTeamRepository: ...
    def find_with_model_aliases(self, team_id: str, *, use_writer: bool = False) -> Future[str | None]: ...
    def find_up_to_two_by_alias(self, alias: str) -> Future[list[str]]: ...
    def rosters_of_organization(self, organization_id: str, *, use_writer: bool = False) -> Future[list[str]]: ...

@final
class RustTeamMembershipRepository:
    def __new__(cls, database: RustDatabase) -> RustTeamMembershipRepository: ...
    def find_with_budget(self, user_id: str, team_id: str, *, use_writer: bool = False) -> Future[str | None]: ...
    def add_member(
        self,
        user_id: str,
        team_id: str,
        *,
        budget_id: str | None = None,
        own_budget: tuple[Sequence[str], str | None, float | None, str, str] | None = None,
    ) -> Future[tuple[Literal["added", "already_member", "team_missing", "user_missing"], str | None, str | None]]: ...

@final
class RustOrganizationRepository:
    def __new__(cls, database: RustDatabase) -> RustOrganizationRepository: ...
    def find_with_optional_budget(
        self, organization_id: str, *, include_budget_table: bool = False, use_writer: bool = False
    ) -> Future[str | None]: ...
    def find_up_to_two_by_alias(self, alias: str, *, use_writer: bool = False) -> Future[list[str]]: ...

@final
class RustProjectRepository:
    def __new__(cls, database: RustDatabase) -> RustProjectRepository: ...
    def find_with_budget(self, project_id: str) -> Future[str | None]: ...

@final
class RustProxyModelRepository:
    def __new__(cls, database: RustDatabase) -> RustProxyModelRepository: ...
    def find_all(self, *, prefer_writer: bool = False) -> Future[list[str]]: ...
    def insert(
        self,
        *,
        model_id: str,
        model_name: str,
        litellm_params: str,
        model_info: str,
        blocked: bool,
        written_by: str,
    ) -> Future[str | None]: ...
    def set_blocked(self, model_id: str, *, blocked: bool, written_by: str) -> Future[str | None]: ...
    def set_model_info(self, model_id: str, model_info: str) -> Future[bool]: ...

@final
class RustSpendLogRepository:
    def __new__(cls, database: RustDatabase) -> RustSpendLogRepository: ...
    def key_window_spend(self, api_key: str, since: datetime) -> Future[float]: ...
    def team_window_spend(self, team_id: str, since: datetime) -> Future[float]: ...
    def user_window_spend(self, user_id: str, since: datetime) -> Future[float]: ...

@final
class RustTagRepository:
    def __new__(cls, database: RustDatabase) -> RustTagRepository: ...
    def find_names(self, limit: int) -> Future[list[str]]: ...
    def find_many_with_budgets(self, names: Sequence[str]) -> Future[list[str]]: ...

@final
class RustAuditLogRepository:
    def __new__(cls, database: RustDatabase) -> RustAuditLogRepository: ...
    def insert(
        self, row: tuple[str, int, str | None, str | None, str, str, str, str | None, str | None]
    ) -> Future[None]: ...
    def insert_many(
        self, rows: Sequence[tuple[str, int, str | None, str | None, str, str, str, str | None, str | None]]
    ) -> Future[None]: ...

@final
class RustAgentIdentityRepository:
    def __new__(cls, database: RustDatabase) -> RustAgentIdentityRepository: ...
    def record_authentication(self, agent_id: str, revision: str) -> Future[bool]: ...

@final
class RustAccessGroupRepository:
    def __new__(cls, database: RustDatabase) -> RustAccessGroupRepository: ...
    def find_by_access_group_id(self, access_group_id: str, *, use_writer: bool = False) -> Future[str | None]: ...

@final
class RustObjectPermissionRepository:
    def __new__(cls, database: RustDatabase) -> RustObjectPermissionRepository: ...
    def has_app_grants(self, object_permission_id: str) -> Future[bool]: ...
    def find_by_object_permission_id(
        self, object_permission_id: str, *, use_writer: bool = False
    ) -> Future[str | None]: ...

@final
class RustSpendLog:
    def __new__(
        cls,
        writer: RustSpendLogWriter,
        spend_counters: SpendCounters,
        token_redactor: TokenRedactor,
    ) -> RustSpendLog: ...
    def callback(self) -> RustHandle: ...
    def start(
        self,
        hook: str,
        fields: Mapping[str, object],
        call: Mapping[str, object] | None,
        host: object,
        request: RequestRedis | None,
        /,
    ) -> Execution: ...

@final
class TokenRedactor:
    def __new__(cls, minimum_custom_key_length: int, word_ranges: Sequence[tuple[int, int]]) -> TokenRedactor: ...
    def redact(self, text: str, replacement: str) -> str | None: ...

@final
class RustSpendLogRowBuilder:
    def __new__(cls, *, token_redactor: TokenRedactor, config: Mapping[str, bool | int]) -> RustSpendLogRowBuilder: ...
    def build_row(self, input_json: bytes) -> NativeSpendLogRow: ...
    @staticmethod
    def ledger_columns(
        row: Mapping[str, object],
        *,
        billable_cost: float | None,
        org_id: str | None,
        team_id: str | None,
        delivery_id: str,
        entities: Sequence[tuple[str, str | None]],
        model_access_groups: Sequence[str],
        windows: Sequence[Mapping[str, object]],
        savings: Mapping[str, float],
    ) -> LedgerColumns: ...

@final
class DiagnosticProcessor:
    def __new__(cls, minimum_custom_key_length: int) -> DiagnosticProcessor: ...
    def redact_text(self, text: str) -> str: ...
    def redact_structured_text(self, key: str | None, text: str) -> str: ...
    def redact_client_message(self, text: str) -> str: ...
    def process_diagnostic(
        self,
        message: str,
        exception: str | None,
        stack: str | None,
        leaves: Sequence[tuple[str | None, str]],
        policy: tuple[bool, int, int],
    ) -> tuple[str, str | None, str | None, list[str], bool]: ...
    def scrub_access_arguments(self, arguments: Sequence[str]) -> list[str]: ...

def ocr(
    call: NativeCall,
) -> Execution: ...
def aocr(
    call: NativeCall,
) -> Execution: ...
def ocr_health_check_document(model: str, custom_llm_provider: str | None) -> dict[str, object]: ...
def ocr_passthrough_response(model: str, endpoint: str, body: bytes) -> dict[str, object] | None: ...
def embedding(
    call: NativeCall,
) -> Execution: ...
def aembedding(
    call: NativeCall,
) -> Execution: ...
def transcription(
    call: NativeCall,
) -> dict[str, object]: ...
def atranscription(
    call: NativeCall,
) -> Future[dict[str, object]]: ...
def completion(
    call: NativeCall,
) -> Execution: ...
def acompletion(
    call: NativeCall,
) -> Execution: ...
def responses(
    call: NativeCall,
) -> Execution: ...
def aresponses(
    call: NativeCall,
) -> Execution: ...
def messages(
    call: NativeCall,
) -> Execution: ...
def amessages(
    call: NativeCall,
) -> Execution: ...
def messages_optional_params() -> list[str]: ...

@final
class ModelCapacityState:
    def __new__(cls, _uninstantiable: Never, /) -> Never: ...
    def take_output_cap(self) -> tuple[int, str | None] | None: ...

@final
class ModelCapacity:
    def __new__(
        cls,
        delegate: object,
        rate_limits: RateLimits,
        window_size: int,
        tpm_reservation_enabled: bool,
        now: Callable[[], float] | None = None,
    ) -> ModelCapacity: ...
    def callback(self) -> RustHandle: ...
    def request_state(self) -> ModelCapacityState: ...
    def handle(
        self,
        hook: str,
        fields: Mapping[str, object],
        call: Mapping[str, object] | None,
        state: ModelCapacityState | None,
        facts: Mapping[str, object],
        /,
        request: RequestRedis | None = None,
    ) -> Future[object]: ...
    def post_call_headers(self, key: Mapping[str, object]) -> list[list[object]]: ...
    def fallback_target_allowed(
        self,
        state: ModelCapacityState,
        key: Mapping[str, object],
        model: str,
        commit: bool,
        facts: Mapping[str, object],
        request: RequestRedis | None = None,
    ) -> Future[dict[str, object]]: ...
    def enforce_frame(
        self,
        connection: ModelCapacityState | None,
        key: Mapping[str, object],
        model: str,
        facts: Mapping[str, object],
        request: RequestRedis | None = None,
    ) -> Future[dict[str, object]]: ...
    def reserve_turn(
        self,
        connection: ModelCapacityState,
        key: Mapping[str, object],
        model: str,
        turn: str,
        history_tokens: int,
        call_type: str | None,
        facts: Mapping[str, object],
        request: RequestRedis | None = None,
    ) -> Future[dict[str, object]]: ...
    def refund_turn(
        self,
        connection: ModelCapacityState,
        turn: str,
        request: RequestRedis | None = None,
    ) -> Future[dict[str, object]]: ...
    def charge_turn(
        self,
        connection: ModelCapacityState | None,
        key: Mapping[str, object],
        model: str,
        usage: tuple[int, int, int, int],
        facts: Mapping[str, object],
        request: RequestRedis | None = None,
    ) -> Future[dict[str, object]]: ...

@final
class ResponsesWebSocketConnection:
    def __new__(cls, _uninstantiable: Never, /) -> Never: ...
    @classmethod
    def connect(
        cls,
        url: str,
        headers: Mapping[str, str] | None = None,
        timeout_seconds: float | None = None,
    ) -> Future[ResponsesWebSocketConnection]: ...
    def send_text(self, text: str) -> Future[None]: ...
    def recv_text(self) -> Future[str | None]: ...
    def close(self) -> Future[None]: ...

@final
class TokenCounter:
    @staticmethod
    def from_tokenizer(tokenizer: Tokenizer, fast: bool = False) -> TokenCounter: ...
    def acount_request(self, body: bytes) -> Future[dict[str, object]]: ...

@final
class Tokenizer:
    @staticmethod
    def from_tiktoken(encoding: str) -> Tokenizer: ...
    @staticmethod
    def from_json(tokenizer_json: str) -> Tokenizer: ...
    @staticmethod
    def from_pretrained(
        identifier: str,
        revision: str = "main",
        token: str | None = None,
    ) -> Tokenizer: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str: ...
    def count(self, text: str, fast: bool = False) -> int: ...
    # tiktoken encodings
    def encode_special(self, text: str, allowed: Sequence[str]) -> list[int]: ...
    def encode_special_strict(self, text: str, allowed: Sequence[str]) -> list[int]: ...
    def encode_with_unstable(self, text: str, allowed: Sequence[str]) -> tuple[list[int], list[list[int]]]: ...
    def encode_single_token(self, piece: bytes) -> int: ...
    def special_tokens(self) -> dict[str, int]: ...
    def max_token_value(self) -> int: ...
    def is_special_token(self, token: SupportsIndex) -> bool: ...
    def token_byte_values(self) -> list[bytes]: ...
    def decode_bytes(self, ids: Sequence[int]) -> bytes: ...
    # Hugging Face tokenizers
    def to_json(self, pretty: bool = False) -> str: ...
    def token_to_id(self, token: str) -> int | None: ...
    def id_to_token(self, id: int) -> str | None: ...
    def get_vocab(self, with_added_tokens: bool = True) -> dict[str, int]: ...
    def get_vocab_size(self, with_added_tokens: bool = True) -> int: ...
    def added_tokens_decoder(self) -> list[tuple[int, tuple[str, bool, bool, bool, bool, bool]]]: ...
    def padding(self) -> dict[str, object] | None: ...
    def truncation(self) -> dict[str, object] | None: ...
    def num_special_tokens_to_add(self, is_pair: bool) -> int: ...
    def encode_special_tokens(self) -> bool: ...
    def encode_huggingface(
        self,
        sequence: str | Sequence[str],
        pair: str | Sequence[str] | None = None,
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
        fast: bool = False,
    ) -> HuggingFaceEncoding: ...
    def encode_batch_huggingface(
        self,
        inputs: Sequence[tuple[str | Sequence[str], str | Sequence[str] | None]],
        is_pretokenized: bool = False,
        add_special_tokens: bool = True,
        fast: bool = False,
    ) -> list[HuggingFaceEncoding]: ...
    @property
    def name(self) -> str: ...

@final
class HuggingFaceEncoding:
    def __new__(cls, json: str | None = None) -> HuggingFaceEncoding: ...
    @staticmethod
    def merge(encodings: Sequence[HuggingFaceEncoding], growing_offsets: bool = True) -> HuggingFaceEncoding: ...
    def __len__(self) -> int: ...
    def __reduce__(self) -> tuple[type[HuggingFaceEncoding], tuple[str]]: ...
    def word_to_tokens(self, word_index: int, sequence_index: int = 0) -> tuple[int, int] | None: ...
    def word_to_chars(self, word_index: int, sequence_index: int = 0) -> tuple[int, int] | None: ...
    def token_to_sequence(self, token_index: int) -> int | None: ...
    def token_to_chars(self, token_index: int) -> tuple[int, int] | None: ...
    def token_to_word(self, token_index: int) -> int | None: ...
    def char_to_token(self, char_pos: int, sequence_index: int = 0) -> int | None: ...
    def char_to_word(self, char_pos: int, sequence_index: int = 0) -> int | None: ...
    def set_sequence_id(self, sequence_id: int) -> None: ...
    def pad(
        self,
        length: int,
        direction: str = "right",
        pad_id: int = 0,
        pad_type_id: int = 0,
        pad_token: str = "[PAD]",
    ) -> None: ...
    def truncate(self, max_length: int, stride: int = 0, direction: str = "right") -> None: ...
    @property
    def ids(self) -> list[int]: ...
    @property
    def tokens(self) -> list[str]: ...
    @property
    def offsets(self) -> list[tuple[int, int]]: ...
    @property
    def type_ids(self) -> list[int]: ...
    @property
    def attention_mask(self) -> list[int]: ...
    @property
    def special_tokens_mask(self) -> list[int]: ...
    @property
    def word_ids(self) -> list[int | None]: ...
    @property
    def sequence_ids(self) -> list[int | None]: ...
    @property
    def overflowing(self) -> list[HuggingFaceEncoding]: ...
    @property
    def n_sequences(self) -> int: ...

def gil_stats() -> dict[str, int]: ...
def rust_log_lines_delivered() -> Future[None]: ...
def fips_build() -> bool: ...
def process_state_started() -> bool: ...
def reserve_process_for_forking() -> None: ...

__all__ = [
    "BOUND_DEFAULT_MAX_OUTPUT_TOKENS",
    "JWT_ID_JAG_TYP",
    "ActiveMember",
    "ActiveTeams",
    "AdjustedCost",
    "AtomicApplied",
    "AtomicOverLimit",
    "AttemptShape",
    "AuthCache",
    "AuthObject",
    "BilledRates",
    "Budgets",
    "ClickHouseSpendConfig",
    "CostMapKept",
    "CostMapRefreshStop",
    "CostMapRefreshed",
    "CostMapSource",
    "DatabaseEndpoint",
    "DeploymentHealth",
    "DiagnosticProcessor",
    "FetchPolicy",
    "ForkedAfterRustRuntimeStarted",
    "GaugeOverLimit",
    "GaugesAcquired",
    "GuardedReply",
    "HuggingFaceEncoding",
    "LocalSizes",
    "ModelCapacity",
    "ModelCapacityState",
    "ModelCostMap",
    "ModelCostMapState",
    "NameServing",
    "ParallelRequestLimiter",
    "ParallelRequestLimiterState",
    "ProcessReservedForForking",
    "RateCard",
    "RateLimits",
    "RedisBreaker",
    "RedisClient",
    "RedisStoreError",
    "RequestRedis",
    "ResponsesWebSocketConnection",
    "RouterCall",
    "RouterCoreHandle",
    "RouterSessionPins",
    "RustAccessGroupRepository",
    "RustAdmission",
    "RustAgentIdentityRepository",
    "RustAuditLogRepository",
    "RustAuth",
    "RustAuthOutcome",
    "RustAuthSettings",
    "RustAuthStep",
    "RustBridgeDeclined",
    "RustBudgetRepository",
    "RustBudgetWindowSpendRepository",
    "RustCacheInvalidation",
    "RustCallContext",
    "RustClaimIdentity",
    "RustClickHouseSpendStorage",
    "RustCredentialRepository",
    "RustCustomerHierarchyRepository",
    "RustDatabase",
    "RustDatabaseFailure",
    "RustDenial",
    "RustDocumentFetchError",
    "RustEndUserRepository",
    "RustFetchFailed",
    "RustFetched",
    "RustIdentity",
    "RustInstalled",
    "RustJwtKeyMappingRepository",
    "RustJwtMapping",
    "RustKeyContext",
    "RustKeyLookupRepository",
    "RustKeyOwnersRepository",
    "RustKeyRepository",
    "RustMappedClaims",
    "RustModelAccessGroupRepository",
    "RustObjectPermissionRepository",
    "RustOrganizationRepository",
    "RustPending",
    "RustPlan",
    "RustPriced",
    "RustPrices",
    "RustProjectRepository",
    "RustProvenance",
    "RustProxyModelRepository",
    "RustQuote",
    "RustReceipt",
    "RustRegistered",
    "RustRejected",
    "RustRouterCooldowns",
    "RustRouterUsage",
    "RustSend",
    "RustSpendLog",
    "RustSpendLogRepository",
    "RustSpendLogRowBuilder",
    "RustSpendLogWriter",
    "RustTableSwapped",
    "RustTagRepository",
    "RustTeamGrant",
    "RustTeamMembershipRepository",
    "RustTeamRepository",
    "RustTeamRoster",
    "RustTokenUsage",
    "RustUpstreamError",
    "RustUsageRead",
    "RustUserRepository",
    "RustWorkflowRepository",
    "S3Log",
    "SelectorKey",
    "SensitiveRoutePins",
    "SpendCounters",
    "SpendRead",
    "StsFailure",
    "TokenCounter",
    "TokenRedactor",
    "Tokenizer",
    "TransactionBuffer",
    "WindowCount",
    "acompletion",
    "aembedding",
    "amessages",
    "aocr",
    "aresponses",
    "atranscription",
    "auth_allowed_routes_grant",
    "auth_database_unavailable_caller",
    "auth_first_denied_route",
    "auth_jwt_team_routes_grant",
    "auth_managed_agent_route_allowed",
    "auth_managed_route",
    "auth_route_matches_denied",
    "auth_route_matches_prefix",
    "auth_route_matches_wildcard",
    "billable_route_passthrough_prefixes",
    "billable_service_tier",
    "budget_check_decision",
    "bundled_model_cost_map",
    "classify_billable_route",
    "claude_code_listed_id",
    "claude_code_looks_listed",
    "claude_code_picker_accepts",
    "claude_code_read_back",
    "completion",
    "cost_per_second",
    "drain_post_call_redis_batches",
    "embedding",
    "fips_build",
    "gil_stats",
    "jwt_claims",
    "jwt_is_allowed_domain",
    "jwt_is_jwt",
    "jwt_presents_claims",
    "jwt_unverified_claims",
    "messages",
    "messages_optional_params",
    "ocr",
    "ocr_health_check_document",
    "ocr_passthrough_response",
    "process_state_started",
    "redis_breaker_states",
    "reserve_process_for_forking",
    "responses",
    "rust_log_lines_delivered",
    "trace_encode_error",
    "transcription",
    "unsupported_tls_settings",
]

@final
class _SecretManagerRuntime:
    @staticmethod
    def from_config(
        system: str,
        environment: Mapping[str, str],
        settings: Mapping[str, object] | None = None,
        enterprise_enabled: bool = False,
    ) -> _SecretManagerRuntime: ...
    @staticmethod
    def from_client(client: object) -> _SecretManagerRuntime | None: ...
    @property
    def system(self) -> str: ...
    def read_secret(self, name: str, settings: Mapping[str, object] | None = None) -> JsonValue: ...
    def read_secret_async(self, name: str, settings: Mapping[str, object] | None = None) -> Future[JsonValue]: ...
    def async_write_secret(
        self,
        secret_name: str,
        secret_value: str,
        description: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        tags: object = None,
    ) -> Future[dict[str, JsonValue]]: ...
    def async_delete_secret(
        self,
        secret_name: str,
        recovery_window_in_days: int | None = None,
        optional_params: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> Future[dict[str, JsonValue]]: ...
    def async_rotate_secret(
        self,
        current_secret_name: str,
        new_secret_name: str,
        new_secret_value: str,
        optional_params: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> Future[dict[str, JsonValue]]: ...
    def sync_read_secret(
        self,
        secret_name: str,
        optional_params: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        primary_secret_name: str | None = None,
    ) -> JsonValue: ...
    def async_read_secret(
        self,
        secret_name: str,
        optional_params: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        primary_secret_name: str | None = None,
    ) -> Future[JsonValue]: ...

# The FailureKind names an attempt outcome's `kind` takes (router-core `FailureKind`).
_FailureKind = Literal[
    "RateLimitError",
    "ContextWindowExceededError",
    "ContentPolicyViolationError",
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
    "BadRequestError",
    "Timeout",
    "APIConnectionError",
    "InternalServerError",
    "ServiceUnavailableError",
    "BadGatewayError",
    "GuardrailIntervention",
    "Declined",
    "CallerCredentialAuthenticationError",
    "CallerCredentialRateLimitError",
    "APIError",
]

# One event a call reported since the last step (router-core `RouterEvent`), carried on the next step.
class _Event(TypedDict):
    kind: str

# Every step `RouterCall.next` returns carries the events reported since the last one.
class _Step(TypedDict):
    events: list[_Event]

@final
class SelectorKey:
    @property
    def strategy(self) -> str: ...
    @property
    def scope(self) -> Literal["default", "group", "override"]: ...
    @property
    def group(self) -> str | None: ...

@final
class NameServing:
    @property
    def listed(self) -> bool: ...
    @property
    def name(self) -> str | None: ...

# router-core's decisions for the fallback-hop parts of an attempt's kwargs.
@final
class AttemptShape:
    @property
    def fallback_model_group(self) -> str | None: ...
    @property
    def is_fallback(self) -> bool: ...
    @property
    def drops_mock_timeout(self) -> bool: ...

class _AttemptStep(_Step):
    kind: Literal["attempt"]
    deployment_id: str
    # The deployment as a `model_list` entry, with its id in `model_info`.
    deployment: dict[str, JsonValue]
    # The name this attempt serves: the requested model or the fallback target.
    model: str
    model_group: str
    target_order: int | None
    candidate_ids: list[str]
    retry: int
    fallback_depth: int
    fallback_level: int
    timeout: float | None
    # Request params the fallback walk's dict targets merged in.
    params: dict[str, JsonValue] | None
    # The walk level whose request metadata the attempt carries.
    scope: int
    max_retries: int
    model_group_size: int
    shape: AttemptShape
    refused_ids: list[str]
    provider_refused_window: bool
    # The targets the fallback chain tried on the way here, this attempt's own included.
    attempted_targets: list[str | dict[str, JsonValue]]

class _SleepStep(_Step):
    kind: Literal["sleep"]
    seconds: float

class _AllowFallbackStep(_Step):
    kind: Literal["allow_fallback"]
    target: str

class _RefuseFallbacksStep(_Step):
    kind: Literal["refuse_fallbacks"]
    # The walk level whose chain the dict targets are.
    level: int
    targets: list[dict[str, JsonValue]]

class _SelectStep(_Step):
    kind: Literal["select"]
    stage: Literal[
        "plugins",
        "strategy",
        "tags",
        "pre_call",
        "text_only",
        "callback_filters",
        "routing_plugins",
        "provider_request",
    ]
    strategy: str | None
    model_group: str
    # The name the request resolved from, which strategies key their state by.
    model: str
    # Whose selector a strategy reads: "default", "group" (with `group`) or "override".
    scope: str
    group: str | None
    # The deployments the name resolved to, before health filters.
    pool: list[str]
    candidates: list[str]
    # `routing_plugins` only: whether the plugins run.
    run: NotRequired[bool]
    # `callback_filters` only: the ids the request already failed on.
    excluded_ids: NotRequired[list[str]]
    skipped_ids: NotRequired[list[str]]

# Pre-routing before a pick resolves `model`: answered with the model group to resolve instead
# (a string), a custom strategy's deployment document (a mapping), or None.
class _PreRouteStep(_Step):
    kind: Literal["pre_route"]
    model: str
    fallback_depth: int
    retry: int
    excluded_ids: list[str]
    skipped_ids: list[str]
    target_order: int | None

# One deployment's per-minute usage counters: `model` is the model its usage is counted under,
# `minute` is `HH-MM` in UTC.
class _UsageWindow(TypedDict):
    deployment_id: str
    model: str
    minute: str

# One RouterCache op, answered from the router's stores. It names the state it touches, never a
# Redis key. Fields by op: cooldowns (`ids`) -> one stored cooldown or None per id; put_cooldown
# (`id`, `cooldown`, `ttl`) -> None; increment_allowed_fails (`id`, `suffix`, `ttl`) -> the new
# count; add_usage (`window`, `tokens`, `requests`) -> None; add_request (`window`) -> None;
# usage (`window`) -> [tokens, requests], each a number or None; health_states -> each checked
# deployment's `{is_healthy: bool, timestamp: float}` by id, or None; outcomes (`id`) -> this
# worker's [successes, fails] of the current minute; count_success (`id`) and count_failure (`id`)
# -> None. `ttl` is in seconds.
class _CacheStep(_Step):
    kind: Literal["cache"]
    op: Literal[
        "cooldowns",
        "put_cooldown",
        "increment_allowed_fails",
        "add_usage",
        "add_request",
        "usage",
        "health_states",
        "outcomes",
        "count_success",
        "count_failure",
    ]
    ids: NotRequired[list[str]]
    id: NotRequired[str]
    cooldown: NotRequired[JsonValue]
    suffix: NotRequired[str | None]
    ttl: NotRequired[float]
    window: NotRequired[_UsageWindow]
    tokens: NotRequired[int | float]
    requests: NotRequired[int | float]

# One lookup of a model-info query (router-core `ModelInfoLookup`): its `lookup` name and that
# lookup's arguments, answered as the lookup documents.
class _ModelInfoStep(_Step):
    kind: Literal["model_info"]
    lookup: Literal[
        "model_info",
        "cost_entry",
        "provider",
        "pattern_models",
        "discovered",
        "user_model_info",
        "group_params",
        "group_deployment",
        "group_capabilities",
        "group_seed",
        "reasoning_intersect",
    ]
    model: NotRequired[JsonValue]
    tolerate: NotRequired[bool]
    exact: NotRequired[bool]
    key: NotRequired[str]
    process: NotRequired[bool]
    name: NotRequired[str]
    model_id: NotRequired[str]
    id: NotRequired[JsonValue]
    index: NotRequired[int]
    model_info: NotRequired[JsonValue]
    litellm_model: NotRequired[JsonValue]
    llm_provider: NotRequired[JsonValue]
    mapped: NotRequired[bool]
    info: NotRequired[dict[str, JsonValue]]
    current: NotRequired[JsonValue]
    resolved: NotRequired[JsonValue]

class _FailedStep(_Step):
    kind: Literal["failed"]
    error: str
    error_kind: Literal[
        "config",
        "unknown_model",
        "no_healthy_deployments",
        "attempt",
        "cache",
        "retired",
        "paused",
        "not_pass_through",
        "no_pass_through_deployments",
        "only_markers",
        "ptu_reserved",
        "context_window_exceeded",
        "unsupported_params",
        "routing_plugins_left_nothing",
        "routing_plugins_need_async",
        "multiple_teams",
        "multiple_model_groups",
        "reserved",
        "invalid_router_weights",
        "non_numeric_weight",
        "missing_routing_group",
        "default_deployment_raises",
        "index_out_of_range",
        "model_info",
    ]
    attempt_failed: bool
    status: int | None
    failure_kind: _FailureKind | None
    error_model: NotRequired[str]
    error_detail: NotRequired[str]
    error_params: NotRequired[list[str]]
    # `model_info` only: the builtin exception the lookup raised.
    error_exception: NotRequired[str]

# The end of a `RouterCoreHandle.start` (and the stream recovery calls).
class _DoneStep(_Step):
    kind: Literal["done"]
    deployment_id: str
    model_group: str
    attempted_retries: int
    max_retries: int
    attempted_fallbacks: int
    total_tokens: int

# The end of a `RouterCoreHandle.select`.
class _SelectedStep(_Step):
    kind: Literal["done"]
    deployment_id: str
    model_group: str
    deployment: dict[str, JsonValue]

# The end of a `RouterCoreHandle.healthy`.
class _HealthyStep(_Step):
    kind: Literal["done"]
    # The name was a deployment id.
    single: bool
    deployment_ids: list[str]
    deployments: list[dict[str, JsonValue]]

# The end of a `RouterCoreHandle.report_failure`.
class _ReportedStep(_Step):
    kind: Literal["done"]
    cooled: bool
    # The cooldown applied, in seconds; None when the deployment was not cooled down.
    cooldown_time: float | None

# The end of a `RouterCoreHandle.report_success`.
class _CountedStep(_Step):
    kind: Literal["done"]
    key: str

# The end of a `RouterCoreHandle.count_success`.
class _SuccessCountedStep(_Step):
    kind: Literal["done"]
    counted: bool

# One `os.environ/` reference a `secrets` step asks for: a top-level param (`key`), or an
# env-only `dataSources[source].parameters[key]` (`env_only`).
class _SecretRef(TypedDict):
    name: str
    key: str
    env_only: bool
    source: NotRequired[int]

# The deployment build's `os.environ/` references: answered with one value per ref, in order.
class _SecretsStep(_Step):
    kind: Literal["secrets"]
    index: int
    refs: list[_SecretRef]

# The deployment build's steps for one deployment. `validate` and `added` are answered with
# `{"entry": <model_list entry>}`, `{"skip": True}` or `{"invalid": True}`; `provider` with
# `{"provider": str | None}` or `{"invalid": True}`.
class _BuildStep(_Step):
    kind: Literal["validate", "provider", "added"]
    path: Literal["create", "add"]
    index: int
    entry: dict[str, JsonValue]
    declared_id: str | None
    duplicate_id: bool
    provider: str | None

class _BuiltDeployment(TypedDict):
    index: int
    id: str | None
    provider: str | None

# The end of a `RouterCoreHandle.build`.
class _BuiltStep(_Step):
    kind: Literal["done"]
    built: list[_BuiltDeployment]

# The end of a model-info query: `router_model_info` sets `info` (the merged map or None) and
# `user_keys`; `deployment_model_info` sets `info`; the others set `value`.
class _ModelInfoDoneStep(_Step):
    kind: Literal["done"]
    info: NotRequired[dict[str, JsonValue] | None]
    user_keys: NotRequired[list[str]]
    value: NotRequired[JsonValue]

# `RouterCoreHandle.resolve`: what a name resolves to.
class _Resolution(TypedDict):
    model_group: str
    kind: str
    ids: list[str]

# The steps each kind of `RouterCall` returns, by the handle method that starts it.
_CallSteps = (
    _AttemptStep
    | _SleepStep
    | _AllowFallbackStep
    | _RefuseFallbacksStep
    | _SelectStep
    | _PreRouteStep
    | _CacheStep
    | _DoneStep
    | _FailedStep
)
_SelectSteps = _SelectStep | _PreRouteStep | _CacheStep | _SelectedStep | _FailedStep
_HealthySteps = _SelectStep | _PreRouteStep | _CacheStep | _HealthyStep | _FailedStep
_BuildSteps = _SecretsStep | _BuildStep | _BuiltStep | _FailedStep
_ModelInfoSteps = _ModelInfoStep | _ModelInfoDoneStep | _FailedStep
_FailureReportSteps = _CacheStep | _ReportedStep | _FailedStep
_SuccessReportSteps = _CacheStep | _CountedStep | _SuccessCountedStep | _FailedStep

class _AttemptSucceeded(TypedDict):
    ok: Literal[True]
    total_tokens: NotRequired[int]
    blocked: NotRequired[Literal["content_filter", "refusal"] | None]
    # A stream whose success or failure the host reports when it ends (`report_success`,
    # `report_failure`): the attempt counts its request and `total_tokens` only.
    deferred: NotRequired[bool]
    # Whether the attempt counts against its deployment's usage; unset, its own limits decide.
    tracks_usage: NotRequired[bool | None]

class _AttemptFailed(TypedDict):
    ok: Literal[False]
    kind: _FailureKind
    status: NotRequired[int | None]
    retry_after: NotRequired[float | None]
    num_retries: NotRequired[int | None]
    # The deployment the exception names, which a retry skips over the attempt's own.
    failed_deployment_id: NotRequired[str | None]
    detail: NotRequired[str | None]
    agentic_followup: NotRequired[bool]
    # The exception has no `status_code`, which no cooldown rule reads.
    status_absent: NotRequired[bool]
    # The failure counts against no per-minute requests.
    uncounted_request: NotRequired[bool]

# Each document is a mapping or its JSON text.
_Document = Mapping[str, object] | str

@final
class RouterCoreHandle:
    def __new__(cls, config: _Document, dynamic: _Document) -> RouterCoreHandle: ...
    def start(self, op: str, request: _Document) -> RouterCall[_CallSteps]: ...
    # Driven like `start`; its `done` step is a `_SelectedStep`.
    def select(self, model: str, request: _Document) -> RouterCall[_SelectSteps]: ...
    # Driven like `select`; its `done` step is a `_HealthyStep`.
    def healthy(self, model: str, request: _Document) -> RouterCall[_HealthySteps]: ...
    # `{"replace" | "append" | "upsert": [deployments], "delete": [ids], "settings": {dynamic document}, "index": {...}}`.
    def apply(self, changes: _Document) -> int: ...
    # Build model_list entries through the host, driven like `start`: `_SecretsStep` and
    # `_BuildStep` steps, then a `_BuiltStep`. `path`: "create" (`set_model_list`) or "add";
    # `install`: "replace", "append" or "upsert".
    def build(
        self, entries: Sequence[object], path: str, resolve_secrets: bool, install: str
    ) -> RouterCall[_BuildSteps]: ...
    # Keep the providers `other`'s builds resolved for the same deployments.
    def adopt_providers(self, other: RouterCoreHandle) -> None: ...
    # `get_router_model_info`, driven like `start`: `model_info` lookup steps (a `lookup` field
    # and its arguments), then a done step with `info` (the merged map or None) and `user_keys`.
    def router_model_info(self, query: _Document) -> RouterCall[_ModelInfoSteps]: ...
    # `get_deployment_model_info`, driven like `router_model_info`; its done step has `info`.
    def deployment_model_info(self, model_id: str, model_name: object) -> RouterCall[_ModelInfoSteps]: ...
    # `_set_model_group_info` for a `GroupInfoQuery` document, driven like `router_model_info`; its
    # done step has `value`: None, or `{"assignments": {field: value}}`.
    def model_group_info(self, query: _Document) -> RouterCall[_ModelInfoSteps]: ...
    # `get_configured_token_limits`, driven like `router_model_info`; `value` is `[input, output]`.
    def configured_token_limits(self, id: object, configured: _Document) -> RouterCall[_ModelInfoSteps]: ...
    # `get_model_listing_info`, driven like `router_model_info`; `value` has `cost_map_keys`,
    # `max_input_tokens` and `max_output_tokens`.
    def model_listing_info(self, deployments: list[object]) -> RouterCall[_ModelInfoSteps]: ...
    # A configured string that is not blank (`get_configured_mode`, `get_configured_display_name`).
    @staticmethod
    def configured_text(value: object) -> str | None: ...
    # Each model_info's `service_tiers`, unvalidated.
    @staticmethod
    def configured_service_tiers(model_infos: list[object]) -> list[object]: ...
    # The routing-cache key a deployment counts `metric` (tpm, rpm, itpm, otpm) under in `minute`.
    def registry_version(self) -> int: ...
    # The version the deployments before the newest appends last changed at.
    def registry_rewritten(self) -> int: ...
    # A failure the router did not see itself, driven like `start`: cache steps, then a
    # `_ReportedStep`.
    def report_failure(
        self,
        id: str,
        failure: Mapping[str, object],
        deployment_cooldown: bool = False,
        count_only: bool = False,
        requested_group: str | None = None,
        cooldown_time: float | None = None,
        uncounted: bool = False,
        counts_request: bool = False,
        usage_model: str | None = None,
        callbacks: Mapping[str, bool] | None = None,
        batch_api: bool = False,
    ) -> RouterCall[_FailureReportSteps]: ...
    # A success a logging callback saw, driven like `report_failure`; `done` carries `key`.
    def report_success(
        self,
        id: str,
        total_tokens: float,
        requests: float,
        usage_model: str | None = None,
        tracks_usage: bool | None = None,
        callbacks: Mapping[str, bool] | None = None,
        cached_tokens: float = 0.0,
    ) -> RouterCall[_SuccessReportSteps]: ...
    # Count a success against any id, driven like `report_failure`; `done` carries `counted`.
    def count_success(
        self, id: str, callbacks: Mapping[str, bool] | None = None
    ) -> RouterCall[_SuccessReportSteps]: ...
    # Every deployment as a `model_list` entry, in config order.
    def deployments(self) -> list[dict[str, JsonValue]]: ...
    def deployments_from(self, start: int) -> list[dict[str, JsonValue]]: ...
    def deployment(self, id: str) -> dict[str, JsonValue] | None: ...
    # Lookups over the registry indexes, answering what each index holds as written.
    # Registry lookups (router-core `lookup.rs`): rows the host reads its stored entries at
    # (`{"at": position, "name"?, "group"?, "member"?}`, `{"pattern": entry, "name"}`, or a
    # `{"raw": value}` / `{"raw_positions": value}` its own read raises at).
    def lookup_all(
        self, model_name: str, team_id: str | None = None, rename: str | None = None
    ) -> list[dict[str, JsonValue]]: ...
    def lookup_across_teams(self, model: str) -> tuple[list[dict[str, JsonValue]], int]: ...
    def lookup_config(self) -> list[dict[str, JsonValue]]: ...
    def lookup_model_ids(
        self, model_name: str | None = None, exclude_team_models: bool = False
    ) -> tuple[list[str], dict[str, JsonValue] | None]: ...
    def lookup_model_list(
        self, model_name: str | None, team_id: str | None, scope: Mapping[str, object]
    ) -> list[dict[str, JsonValue]]: ...
    def lookup_model_names(
        self, team_id: str | None, scope: Mapping[str, object]
    ) -> tuple[list[str], dict[str, JsonValue] | None]: ...
    def lookup_access_groups(
        self, model_name: str | None, access_group: str | None, team_id: str | None, scope: Mapping[str, object]
    ) -> tuple[list[tuple[str, list[str]]], dict[str, JsonValue] | None]: ...
    def lookup_name_serving(
        self, model_id: str, scope: Mapping[str, object]
    ) -> tuple[NameServing, dict[str, JsonValue] | None]: ...
    def has_model_name(self, name: str) -> bool: ...
    def lookup_team_model_has_alternatives(self, id: str) -> tuple[bool, dict[str, JsonValue] | None]: ...
    def lookup_group_usable_by_team(
        self, model_group: str, team_id: str | None
    ) -> tuple[int | None, dict[str, JsonValue] | None]: ...
    def lookup_team_public_name(
        self, model_id: str, team_id: str
    ) -> tuple[int | None, dict[str, JsonValue] | None]: ...
    def lookup_routable(self, model_group: str, team_id: str | None) -> list[dict[str, JsonValue]]: ...
    def lookup_wildcard_route(
        self, model: str, team_id: str | None, requests: list[str]
    ) -> list[dict[str, JsonValue]]: ...
    def lookup_candidate_ids(
        self, resolved: str, team_id: str | None, members: list[str] | None, requests: list[str]
    ) -> tuple[list[str], dict[str, JsonValue] | None]: ...
    def has_model_id(self, id: str) -> bool: ...
    def id_position(self, id: str) -> JsonValue | None: ...
    def id_positions(self) -> list[tuple[str, JsonValue]]: ...
    def named_positions(self, name: str) -> JsonValue | None: ...
    def team_positions(self, team: str, public: str) -> JsonValue | None: ...
    def team_public_names_of(self, team: str) -> list[str]: ...
    def litellm_model_positions(self, model: str) -> list[int]: ...
    # The registry indexes the host hands out (`HostIndexes`), as JSON.
    def host_indexes(self) -> dict[str, JsonValue]: ...
    def provider_default_ids(self) -> list[str]: ...
    # `PatternMatchRouter.route` over the wildcard router, or `team`'s.
    def pattern_route(
        self, team: str | None, request: str, filtered: list[str] | None = None
    ) -> list[dict[str, JsonValue]] | None: ...
    # `get_models_by_pattern` over the wildcard router, or `team`'s.
    def models_by_pattern(self, team: str | None, requests: list[str]) -> list[str] | None: ...
    # The provider the host resolved when it built deployment `id` (its `provider` build step).
    def provider(self, id: str) -> str | None: ...
    def resolve(self, name: str, specific_deployment: bool = False) -> _Resolution | None: ...
    def routable(self, model: str, request: _Document) -> list[dict[str, JsonValue]]: ...
    # `_get_routing_context` for a pick of `model`.
    def routing_context(self, model: str, routing_strategy: str | None = None) -> SelectorKey: ...
    def retire(self) -> None: ...
    # A stream that failed before content: what may still take over it, and the retry budget for
    # a failure of `kind`: {"can_retry", "can_fall_back", "refusal_fallback", "context_window_fallback",
    # "context_window_takeover": bool, "retry_budget": int | None, "policy_applies": bool}.
    def stream_policy(
        self, request: _Document, origin: _Document, kind: str | None = None
    ) -> dict[str, bool | int | None]: ...
    # The same-group retry and the fallback walk for such a stream, driven like `start`.
    def retry_stream(
        self, op: str, request: _Document, origin: _Document, failure: Mapping[str, object]
    ) -> RouterCall[_CallSteps]: ...
    def fallback_stream(
        self, op: str, request: _Document, origin: _Document, failure: Mapping[str, object]
    ) -> RouterCall[_CallSteps]: ...
    def retry_policy_retries(self, failure: Mapping[str, object], model_group: str | None = None) -> int | None: ...
    def allowed_fails_for(self, failure: Mapping[str, object]) -> int | None: ...
    def should_retry(
        self, failure: Mapping[str, object], counts: tuple[int, int], fallbacks: tuple[bool, bool, bool]
    ) -> bool: ...

_S = TypeVar("_S", covariant=True)

@final
class RouterCall(Generic[_S]):
    # The answer to the last step, which Rust validates against it: attempt: _AttemptSucceeded |
    # _AttemptFailed; sleep: None; allow_fallback: bool; refuse_fallbacks: bool; select: the remaining
    # candidate ids, pick first; pre_route: see _PreRouteStep; cache: see _CacheStep; secrets, build and model_info:
    # see those steps; first call: None.
    def next(self, outcome: object) -> _S: ...

@final
class ParallelRequestLimiterState:
    def __new__(cls, _uninstantiable: Never, /) -> Never: ...

@final
class ParallelRequestLimiter:
    def __new__(
        cls,
        rate_limits: RateLimits,
        window_size: int,
        tpm_reservation_enabled: bool,
        now: Callable[[], float] | None = None,
        monotonic: Callable[[], float] | None = None,
        output_cap: tuple[float, int, int] | None = None,
    ) -> ParallelRequestLimiter: ...
    def manifest(self) -> str: ...
    def request_state(self) -> ParallelRequestLimiterState: ...
    def handle(
        self,
        hook: str,
        fields: Mapping[str, object],
        call: Mapping[str, object] | None,
        state: ParallelRequestLimiterState | None,
        /,
        request: RequestRedis | None = None,
        inputs: Mapping[str, object] | None = None,
    ) -> Future[object]: ...
    def start(
        self,
        hook: str,
        fields: Mapping[str, object],
        call: Mapping[str, object] | None,
        state: ParallelRequestLimiterState,
        host: object,
        /,
        request: RequestRedis | None = None,
        inputs: Mapping[str, object] | None = None,
        body: object = None,
    ) -> Execution: ...
    def lock_memory(self) -> None: ...
    def unlock_memory(self) -> None: ...
    def should_rate_limit(
        self,
        descriptors: str,
        read_only: bool,
        skip_tpm_check: bool,
        parallel_slot_id: str | None,
        skip_parallel_check: bool,
        policy: str,
        request: RequestRedis | None = None,
    ) -> Future[Mapping[str, object]]: ...
    def atomic_check_and_increment(
        self,
        descriptors: str,
        increments: Sequence[tuple[int, int]],
        policy: str,
        request: RequestRedis | None = None,
    ) -> Future[Mapping[str, object]]: ...
    def release_slots(self, slot_id: str, gauges: Sequence[tuple[str, str]]) -> Future[None]: ...
    def owner_call_id(self, state: ParallelRequestLimiterState) -> str | None: ...
    def identity(self, state: ParallelRequestLimiterState) -> str | None: ...
    def view(self, state: ParallelRequestLimiterState) -> Mapping[str, object]: ...
    def enqueued_reserve(self, tokens: int, scopes: str) -> Future[Mapping[str, object]]: ...
    def enqueued_refund(self, reservation: str) -> Future[None]: ...
    def enqueued_save(self, batch_id: str, reservation: str) -> Future[None]: ...
    def enqueued_pop(self, batch_id: str) -> Future[Mapping[str, object] | None]: ...
    def is_owned(self, state: ParallelRequestLimiterState) -> bool: ...
    def rate_limit_response(self, state: ParallelRequestLimiterState) -> Mapping[str, object] | None: ...
    def reserved_model(self, state: ParallelRequestLimiterState) -> tuple[str, str] | None: ...
    def reserved_tokens(self, state: ParallelRequestLimiterState) -> int: ...
    def holds_parallel_slot(self, state: ParallelRequestLimiterState) -> bool: ...
    def descriptors(self, state: ParallelRequestLimiterState) -> Sequence[Mapping[str, object]]: ...
    def implicit_output_cap(
        self,
        state: ParallelRequestLimiterState,
        min_configured_limit: int | None,
        configured_output_tokens: int | None = None,
        cap_applied: bool = False,
    ) -> int | None: ...
    def estimate_input_and_output_tokens(
        self,
        data: object,
        call_type: str,
        min_configured_tpm_limit: int | None,
        configured_output_tokens: int | None,
        include_media: bool = True,
    ) -> tuple[int, int] | None: ...
    def estimate_tokens_for_request(
        self,
        data: object,
        call_type: str,
        min_configured_tpm_limit: int | None,
        configured_output_tokens: int | None,
    ) -> int | None: ...
    def lend_parallel_slot(self, state: ParallelRequestLimiterState) -> bool: ...
    def return_borrowed_slot(self, state: ParallelRequestLimiterState) -> Future[None]: ...
    def take_parallel_slot(
        self, state: ParallelRequestLimiterState
    ) -> Future[tuple[str, list[tuple[str, str]]] | None]: ...
    def log_success(
        self,
        state: ParallelRequestLimiterState | None,
        kwargs: Mapping[str, object],
        response: object,
        end_time: object,
        reused_at: object,
        resolved: Mapping[str, object],
        rate_limit_type: str,
        /,
        request: RequestRedis | None = None,
        turn: bool = False,
    ) -> Future[None]: ...
    def log_failure(
        self,
        state: ParallelRequestLimiterState | None,
        kwargs: Mapping[str, object],
        resolved: Mapping[str, object],
        rate_limit_type: str,
        /,
        request: RequestRedis | None = None,
        turn: bool = False,
        provider_billed: bool = False,
    ) -> Future[None]: ...
    def log_post_call_failure(
        self,
        state: ParallelRequestLimiterState,
        request_data: Mapping[str, object],
        rate_limit_type: str,
        provider_billed: bool = False,
    ) -> Future[None]: ...
    def reservation_aware(
        self,
        operations: Sequence[tuple[str, str, str, int | float, int | None, str | None, str | None]],
    ) -> Future[None]: ...
    def release_on_disconnect(self, state: ParallelRequestLimiterState) -> Future[None]: ...
    def leave_reservation_to_socket_close(self, state: ParallelRequestLimiterState) -> None: ...
    def close_socket(
        self,
        state: ParallelRequestLimiterState,
        close: Literal["refused_at_open", "relay_failed", "turns_finished", "turn_unfinished", "settled_by_its_log"],
    ) -> Future[None]: ...
    def run_scoped(
        self,
        inputs: Mapping[str, object],
        /,
        state: ParallelRequestLimiterState | None = None,
        request: RequestRedis | None = None,
    ) -> Future[Mapping[str, object]]: ...
