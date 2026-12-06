"""ProxyClient: the shared proxy operations, DI'd into every client (composition).

A frozen-slots dataclass holding a Transport plus poll config. Clients hold a
ProxyClient and add their own route methods; the lifecycle ResourceManager uses the
ProxyClient's key/customer methods for cleanup. Read-backs are eventually consistent
(proxy_batch_write_at ~60s) so they poll to a deadline.
"""

from __future__ import annotations

import os
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import reduce
from types import MappingProxyType
from typing import Final, Literal

import pytest
from e2e_config import (
    CONTROL_PLANE_BASE_URL,
    ENV_STACK,
    MASTER_KEY,
    POLL_INTERVAL,
    POLL_TIMEOUT,
    PROXY_BASE_URL,
    PROXY_REPLICA_URLS,
    REQUEST_TIMEOUT,
    SLOW_PROVIDER_TIMEOUT_SECONDS,
    provider_edge_base,
    settle_propagation,
)
from e2e_http import (
    AnthropicHeaders,
    AuthHeaders,
    NoBody,
    ProbeResult,
    Result,
    StreamingResponse,
    Success,
    UnknownApiError,
    is_ok,
    unwrap,
)
from e2e_metadata import STEP_FRAMES, step
from models import (
    AnthropicMessagesBody,
    AnthropicMessagesResponse,
    ChatBody,
    ChatResponse,
    ConfigFieldList,
    ConfigListParams,
    CostMap,
    CostMapEntry,
    CostMapSource,
    CountTokensBody,
    CountTokensResponse,
    CredentialCreateBody,
    CredentialCreateResponse,
    CustomerDeleteBody,
    EmbedBody,
    EmbedResponse,
    FileListResponse,
    FineTuningJobsParams,
    FineTuningJobsResponse,
    KeyDeleteBody,
    KeyGenerateBody,
    KeyGenerateResponse,
    KeyInfo,
    KeyInfoParams,
    KeyInfoResponse,
    LiteLLMParamsBody,
    LoadedCostMap,
    MemorySummaryResponse,
    ModelDeleteBody,
    ModelInfoBody,
    ModelInfoEntry,
    ModelInfoPatchBody,
    ModelInfoResponse,
    ModelMode,
    ModelNewBody,
    ModelNewResponse,
    ModelsListParams,
    ModelsListResponse,
    ModelUpdateBody,
    OcrBody,
    OcrResponse,
    RerankBody,
    RerankResponse,
    ResponsesStreamBody,
    RouterCurrentValues,
    RouterSettingsResponse,
    SearchToolCreateBody,
    SearchToolCreateResponse,
    SessionSpendLogsParams,
    SpendLogRow,
    SpendLogs,
    SpendLogsPage,
    SpendLogsPageParams,
    SpendLogsParams,
    TeamDeleteBody,
    TeamNewBody,
    TeamNewResponse,
    TeamUpdateBody,
    TokenCounterBody,
    TokenCounterResponse,
    ToolsetCreateBody,
    ToolsetRow,
    ToolsetUpdateBody,
    Usage,
    UserDeleteBody,
    UserDeleteResponse,
    has_cache_tokens,
)
from provider_cache_routing import route_cache_model
from pydantic import BaseModel, JsonValue
from transport import HttpTransport, SplitTransport, Transport, is_control_plane_path

RowsPredicate = Callable[[list[SpendLogRow]], bool]

# After /model/new, poll /v1/models on every replica in PROXY_REPLICA_URLS until each
# lists the model (or fail). Bound by MODEL_SERVABLE_TIMEOUT per replica so a stuck
# reload does not burn the spend poll_timeout (120s). Return on first listing;
# settle_propagation owns the separate wait that lets the workers behind each replica
# reload before the caller uses the model.
MODEL_SERVABLE_TIMEOUT = 40.0
MODEL_SERVABLE_DB_SYNC_SECONDS = 0.0
MODEL_SERVABLE_INTERVAL = 2.0
# Cap each /v1/models poll so one slow request cannot outlast the remaining budget.
MODEL_SERVABLE_REQUEST_TIMEOUT = 5.0


@dataclass(frozen=True, slots=True)
class Servable:
    """The data plane listed the model within the deadline."""


@dataclass(frozen=True, slots=True)
class NotServable:
    """The deadline passed without the data plane listing the model.

    `last_result` is the final /v1/models read, so the caller can tell "the proxy
    answered but omitted the model" (propagation) from "the read itself failed"
    (network/auth) when reporting."""

    last_result: Result[ModelsListResponse] | None


ServableOutcome = Servable | NotServable

type ModelsPoller = Callable[[float], Result[ModelsListResponse]]


@dataclass(frozen=True, slots=True)
class NotServableOn:
    """`NotServable` labeled with the replica whose /v1/models never listed the model."""

    replica: str
    last_result: Result[ModelsListResponse] | None


@dataclass(frozen=True, slots=True)
class ModelRegistered:
    model_name: str
    model_id: str


@dataclass(frozen=True, slots=True)
class ModelNotRegistered:
    model_name: str
    reason: str


ModelRegistration = ModelRegistered | ModelNotRegistered


def await_servable(
    list_models: Callable[[float], Result[ModelsListResponse]],
    *,
    model_name: str,
    timeout: float,
    interval: float,
    request_timeout: float,
    db_sync_seconds: float,
    now: Callable[[], float],
    sleep: Callable[[float], None],
) -> ServableOutcome:
    """Poll until `model_name` is listed long enough for every worker to DB-sync.

    First listing must happen within `timeout`. After that, the model must stay
    listed continuously for `db_sync_seconds` (any miss resets the continuous
    window). `db_sync_seconds=0` returns on the first listing. Each poll's request
    timeout is clamped to the remaining budget. Sleeps only min(interval, time left)
    so a final deadline-clamped poll is never skipped just because a full interval
    does not fit. Clock and sleep are injected."""
    started = now()
    first_seen_at: float | None = None
    last_result: Result[ModelsListResponse] | None = None
    while True:
        t = now()
        phase_deadline = started + timeout if first_seen_at is None else first_seen_at + db_sync_seconds
        remaining = phase_deadline - t
        if remaining <= 0:
            if (
                last_result is not None
                and first_seen_at is not None
                and (db_sync_seconds <= 0 or t - first_seen_at >= db_sync_seconds)
            ):
                return Servable()
            return NotServable(last_result=last_result)

        poll_timeout = min(request_timeout, remaining)
        last_result = list_models(poll_timeout)
        listed = isinstance(last_result, Success) and any(entry.id == model_name for entry in last_result.data.data)
        t = now()
        if not listed:
            first_seen_at = None
        elif first_seen_at is None:
            if t > started + timeout:
                return NotServable(last_result=last_result)
            first_seen_at = t
            if db_sync_seconds <= 0:
                return Servable()
        elif t - first_seen_at >= db_sync_seconds:
            return Servable()

        phase_deadline = started + timeout if first_seen_at is None else first_seen_at + db_sync_seconds
        wait = min(interval, phase_deadline - now())
        if wait > 0:
            sleep(wait)


def await_servable_everywhere(
    pollers: Mapping[str, ModelsPoller],
    *,
    model_name: str,
    timeout: float,
    interval: float,
    request_timeout: float,
    db_sync_seconds: float,
    now: Callable[[], float],
    sleep: Callable[[float], None],
) -> Servable | NotServableOn:
    """`await_servable` against every replica in turn, each with the full budget, so
    the model is only servable once every replica has listed it."""
    for replica, list_models in pollers.items():
        match await_servable(
            list_models,
            model_name=model_name,
            timeout=timeout,
            interval=interval,
            request_timeout=request_timeout,
            db_sync_seconds=db_sync_seconds,
            now=now,
            sleep=sleep,
        ):
            case NotServable(last_result=last_result):
                return NotServableOn(replica=replica, last_result=last_result)
            case Servable():
                continue
    return Servable()


def servable_timeout_message(
    *,
    model_name: str,
    replica: str,
    timeout: float,
    db_sync_seconds: float,
    last_result: Result[ModelsListResponse] | None,
) -> str:
    last_error = (
        f"; last /v1/models poll did not succeed: {last_result}"
        if last_result is not None and not isinstance(last_result, Success)
        else ""
    )
    return (
        f"model {model_name!r} was created but never became servable on {replica} "
        f"within {timeout}s of first listing (plus {db_sync_seconds}s continuous "
        f"DB sync) after /model/new (control/data-plane propagation or "
        f"STORE_MODEL_IN_DB reload issue){last_error}"
    )


type ReplicaRead[T] = Callable[[float], T]


@dataclass(frozen=True, slots=True)
class EverywhereConverged[T]:
    """Every replica answered with something `settled` accepts, keyed by replica."""

    answers: Mapping[str, T]


@dataclass(frozen=True, slots=True)
class NeverConvergedOn[T]:
    """`replica` ran out its budget without an answer `settled` accepts; `last` is
    its final answer, so the failure can say what that replica still serves."""

    replica: str
    last: T


def _last_answer[T](
    read: ReplicaRead[T],
    *,
    settled: Callable[[T], bool],
    timeout: float,
    interval: float,
    request_timeout: float,
    now: Callable[[], float],
    sleep: Callable[[float], None],
) -> T:
    """Poll `read` until `settled` accepts its answer or `timeout` runs out, and
    return the last answer either way. Each read's request timeout is clamped to
    the budget left, and the final poll runs even when less than an interval
    remains, so a deadline never skips the read that would have settled."""
    deadline: Final = now() + timeout
    answer = read(min(request_timeout, timeout))
    while not settled(answer):
        remaining = deadline - now()
        if remaining <= 0:
            return answer
        sleep(min(interval, remaining))
        answer = read(min(request_timeout, remaining))
    return answer


def await_everywhere[T](
    reads: Mapping[str, ReplicaRead[T]],
    *,
    settled: Callable[[T], bool],
    timeout: float,
    interval: float,
    request_timeout: float,
    now: Callable[[], float],
    sleep: Callable[[float], None],
) -> EverywhereConverged[T] | NeverConvergedOn[T]:
    """`_last_answer` against every replica in turn, each with the full budget, so a
    write counts as visible only once the last replica reflects it, and stop at the
    first replica that never converges. Clock and sleep are injected."""
    def read_replica(
        outcome: EverywhereConverged[T] | NeverConvergedOn[T],
        item: tuple[str, ReplicaRead[T]],
    ) -> EverywhereConverged[T] | NeverConvergedOn[T]:
        if isinstance(outcome, NeverConvergedOn):
            return outcome
        replica, read = item
        answer: Final = _last_answer(
            read,
            settled=settled,
            timeout=timeout,
            interval=interval,
            request_timeout=request_timeout,
            now=now,
            sleep=sleep,
        )
        if not settled(answer):
            return NeverConvergedOn(replica=replica, last=answer)
        return EverywhereConverged(answers=MappingProxyType({**outcome.answers, replica: answer}))

    initial: Final[EverywhereConverged[T] | NeverConvergedOn[T]] = EverywhereConverged(answers=MappingProxyType({}))
    return reduce(read_replica, reads.items(), initial)


def _is_not_found[R: BaseModel](result: Result[R]) -> bool:
    return isinstance(result, UnknownApiError) and result.status_code == 404


def _status_of[R: BaseModel](result: Result[R]) -> int:
    match result:
        case Success(status_code=status_code) | UnknownApiError(status_code=status_code):
            return status_code
        case _:
            return -1


type Poller[T] = Callable[[], T]


@dataclass(frozen=True, slots=True)
class Converged[T]:
    result: T


@dataclass(frozen=True, slots=True)
class NotConverged[T]:
    """The deadline passed without a read satisfying the predicate; `last_result` is
    the final read, so the caller can tell a stale body from a failed request."""

    last_result: T


type ConvergeOutcome[T] = Converged[T] | NotConverged[T]


def await_converged[T](
    poll: Poller[T],
    *,
    converged: Callable[[T], bool],
    timeout: float,
    interval: float,
    now: Callable[[], float],
    sleep: Callable[[float], None],
) -> ConvergeOutcome[T]:
    """Poll until a read satisfies `converged` or `timeout` elapses.

    Polls before testing the deadline, so a zero or already-spent budget still gets one
    attempt, and sleeps only min(interval, time left), so the attempt that lands exactly
    on the deadline is taken rather than skipped. Clock and sleep are injected."""
    deadline: Final = now() + timeout
    while True:
        result = poll()
        if converged(result):
            return Converged(result=result)
        remaining = deadline - now()
        if remaining <= 0:
            return NotConverged(last_result=result)
        sleep(min(interval, remaining))


def await_converged_everywhere[T](
    pollers: Mapping[str, Poller[T]],
    *,
    converged: Callable[[T], bool],
    timeout: float,
    interval: float,
    now: Callable[[], float],
    sleep: Callable[[float], None],
) -> Mapping[str, ConvergeOutcome[T]]:
    """`await_converged` against every replica in turn, each with the full budget, so a
    replica that lags behind the one a write landed on is polled until it catches up
    rather than failing on its first stale read."""
    return MappingProxyType(
        {
            replica: await_converged(
                poll, converged=converged, timeout=timeout, interval=interval, now=now, sleep=sleep
            )
            for replica, poll in pollers.items()
        }
    )


def first_lagging_replica[T](
    outcomes: Mapping[str, ConvergeOutcome[T]],
) -> tuple[str, NotConverged[T]] | None:
    return next(
        ((replica, outcome) for replica, outcome in outcomes.items() if isinstance(outcome, NotConverged)),
        None,
    )


def converge_timeout_message(*, what: str, replica: str, timeout: float, last_result: object) -> str:
    return (
        f"{what} on {replica} never converged within {timeout}s of the write "
        f"(control/data-plane propagation issue); last read: {last_result}"
    )


CredentialKind = Literal["master", "direct_jwt", "virtual_key", "dashboard_session"]


COST_MAP_SOURCE_PATH: Final = "/model/cost_map/source"
COST_MAP_PATH: Final = "/public/litellm_model_cost_map"


@dataclass(frozen=True, slots=True)
class LoadedPrices:
    """The rows a test prices against, as a billing replica holds them in memory, and its map's source revision."""

    revision: str | None
    rows: Mapping[str, CostMapEntry]


@dataclass(frozen=True, slots=True)
class PricesUnavailable:
    reason: str


@dataclass(frozen=True, slots=True)
class PriceReadFailed:
    reason: str


type PriceObservation = LoadedPrices | PricesUnavailable | PriceReadFailed


@dataclass(frozen=True, slots=True)
class ObservedChat:
    """One chat call and the loaded prices read from every billing replica just before and just after it."""

    key: str
    response: Result[ChatResponse]
    before: PriceObservation
    after: PriceObservation


def _price_read[R: BaseModel](replica: str, path: str, read: Result[R]) -> R | PricesUnavailable | PriceReadFailed:
    match read:
        case Success(data=data):
            return data
        case UnknownApiError(status_code=404):
            return PricesUnavailable(f"billing replica {replica} does not serve {path}")
        case _:
            return PriceReadFailed(f"billing replica {replica} answered {path} with {read}")


RATE_FIELDS: Final = ("input_cost_per_token", "output_cost_per_token", "output_cost_per_reasoning_token")


def _is_rate(value: JsonValue) -> bool:
    return value is None or (isinstance(value, int | float) and not isinstance(value, bool))


def _loaded_row(raw: JsonValue) -> CostMapEntry | None:
    """The token rates of one loaded row, or None when the row or one of its rate fields is not shaped like a price.
    Only the rate fields are read, so other fields on the row never make it unreadable."""
    if not isinstance(raw, dict) or not all(_is_rate(raw.get(field)) for field in RATE_FIELDS):
        return None
    return CostMapEntry.model_validate({field: raw.get(field) for field in RATE_FIELDS})


def replica_prices(
    replica: str, source: Result[CostMapSource], cost_map: Result[LoadedCostMap], relevant: Callable[[str], bool]
) -> PriceObservation:
    """One replica's loaded rows for the keys `relevant` accepts. A 404 means the replica cannot show its prices and
    a relevant row with malformed rates cannot be priced from, which both leave the price unobservable; any other
    non-success answer, a body that is not a JSON object of rows included, is a failure to read it."""
    loaded_source: Final = _price_read(replica, COST_MAP_SOURCE_PATH, source)
    loaded_map: Final = _price_read(replica, COST_MAP_PATH, cost_map)
    if isinstance(loaded_source, PriceReadFailed):
        return loaded_source
    if isinstance(loaded_map, PriceReadFailed):
        return loaded_map
    if isinstance(loaded_source, PricesUnavailable):
        return loaded_source
    if isinstance(loaded_map, PricesUnavailable):
        return loaded_map
    rows: Final = MappingProxyType({key: _loaded_row(raw) for key, raw in loaded_map.root.items() if relevant(key)})
    malformed: Final = tuple(key for key, row in rows.items() if row is None)
    if malformed:
        return PricesUnavailable(f"billing replica {replica} holds malformed rates for {malformed}")
    return LoadedPrices(
        revision=loaded_source.source_revision,
        rows=MappingProxyType({key: row for key, row in rows.items() if row is not None}),
    )


def agreed_prices(reads: Mapping[str, PriceObservation]) -> PriceObservation:
    """The prices every billing replica agrees on. A failed read wins, then an unavailable one, and replicas that
    loaded different rows or revisions leave the price unobservable."""
    failed: Final = next((read for read in reads.values() if isinstance(read, PriceReadFailed)), None)
    if failed is not None:
        return failed
    unavailable: Final = next((read for read in reads.values() if isinstance(read, PricesUnavailable)), None)
    if unavailable is not None:
        return unavailable
    loaded: Final = tuple(read for read in reads.values() if isinstance(read, LoadedPrices))
    if not loaded:
        return PricesUnavailable("no billing replica is configured")
    if any(read != loaded[0] for read in loaded[1:]):
        return PricesUnavailable(f"billing replicas hold different prices: {dict(reads)}")
    return loaded[0]


def stable_prices(before: PriceObservation, after: PriceObservation) -> PriceObservation:
    """The prices held both before and after a call. A change across the call leaves the price it billed at
    unobservable. Equal reads do not rule out a change and change back in between."""
    if isinstance(before, PriceReadFailed):
        return before
    if isinstance(after, PriceReadFailed):
        return after
    if isinstance(before, PricesUnavailable):
        return before
    if isinstance(after, PricesUnavailable):
        return after
    if before != after:
        return PricesUnavailable(f"the loaded prices changed across the call: {before} -> {after}")
    return before


def _has_token_rates(rates: CostMapEntry) -> bool:
    return rates.input_cost_per_token is not None and rates.output_cost_per_token is not None


def loaded_rows(prices: PriceObservation) -> Mapping[str, CostMapEntry]:
    """The stable loaded rows that carry token rates, failing the test on a failed read and skipping it when the
    price is unobservable, including when no row for the route has input and output rates."""
    match prices:
        case PriceReadFailed(reason=reason):
            pytest.fail(f"could not read the loaded prices: {reason}")
        case PricesUnavailable(reason=reason):
            pytest.skip(f"the default price is unobservable: {reason}")
        case LoadedPrices(rows=rows):
            priced: Final = MappingProxyType({key: row for key, row in rows.items() if _has_token_rates(row)})
            if not priced:
                pytest.skip(f"the default price is unobservable: no loaded row for the route has token rates: {rows}")
            return priced


def selected_rates(rows: Mapping[str, CostMapEntry], selected: str | None) -> CostMapEntry:
    """The loaded row the bill was priced from, skipping the test when no loaded row with token rates matches."""
    rates: Final = rows.get(selected) if selected is not None else None
    if rates is None or not _has_token_rates(rates):
        pytest.skip(f"the default price is unobservable: no loaded token rates for {selected!r} in {dict(rows)}")
    return rates


def require_uncached_usage(usage: Usage | None) -> Usage:
    """The returned usage the default price applies to. Missing usage fails; cache tokens skip, because their
    loaded rates are not part of this check."""
    assert usage is not None, "the response carried no usage to bill"
    if has_cache_tokens(usage):
        pytest.skip(f"the default price is unobservable: the response reports cache tokens: {usage}")
    return usage


def require_standard_tier(service_tier: str | None) -> None:
    """Skip when the provider served the call on another tier, since the standard rows are then not its price."""
    if service_tier is not None:
        pytest.skip(f"the default price is unobservable: the provider served the call on tier {service_tier!r}")


@dataclass(frozen=True, slots=True)
class Caller:
    credential: str = field(repr=False)
    kind: CredentialKind
    role: str
    tenant: str | None = None


@dataclass(frozen=True, slots=True)
class ProxyClient:
    transport: Transport
    replicas: Mapping[str, Transport]
    control_replicas: Mapping[str, Transport]
    caller: Caller | None = None
    poll_timeout: float = 120.0
    poll_interval: float = 5.0
    model_servable_timeout: float = MODEL_SERVABLE_TIMEOUT
    model_servable_db_sync_seconds: float = MODEL_SERVABLE_DB_SYNC_SECONDS
    model_servable_interval: float = MODEL_SERVABLE_INTERVAL
    model_servable_request_timeout: float = MODEL_SERVABLE_REQUEST_TIMEOUT
    settle: Callable[[float], None] = settle_propagation

    def with_caller(self, caller: Caller) -> ProxyClient:
        return replace(self, caller=caller)

    def management_headers(self, caller_key: str | None = None, *, transport: Transport | None = None) -> AuthHeaders:
        selected: Final = self.transport if transport is None else transport
        if caller_key is not None:
            return selected.bearer(caller_key)
        if self.caller is not None:
            return selected.bearer(self.caller.credential)
        return selected.master

    # ---- keys / customers (satisfies lifecycle.ResourceClient) ----------

    @step("Generate a virtual key with {body}")
    def generate_key(self, body: KeyGenerateBody) -> str:
        return unwrap(
            self.transport.post(
                "/key/generate",
                headers=self.management_headers(),
                json=body,
                response_type=KeyGenerateResponse,
            )
        ).key

    @step("Delete the virtual key")
    def delete_key(self, key: str) -> None:
        _ = self.transport.post(
            "/key/delete",
            headers=self.management_headers(),
            json=KeyDeleteBody(keys=[key]),
            response_type=NoBody,
        )

    @step("Delete the end users {user_ids}")
    def delete_customers(self, user_ids: list[str]) -> None:
        if not user_ids:
            return
        _ = self.transport.post(
            "/customer/delete",
            headers=self.management_headers(),
            json=CustomerDeleteBody(user_ids=user_ids),
            response_type=NoBody,
        )

    @step("Read the key's settings back from /key/info")
    def key_info(self, key: str) -> KeyInfo:
        return unwrap(
            self.transport.get(
                "/key/info",
                headers=self.management_headers(),
                params=KeyInfoParams(key=key),
                response_type=KeyInfoResponse,
            )
        ).info

    @step("Read memory usage from /debug/memory/summary on every proxy replica")
    def memory_summary_everywhere(
        self, *, timeout: float | None = None
    ) -> Mapping[str, Result[MemorySummaryResponse]]:
        return {
            url: transport.get(
                "/debug/memory/summary",
                headers=self.management_headers(transport=transport),
                params=NoBody(),
                response_type=MemorySummaryResponse,
                timeout=timeout,
            )
            for url, transport in self.replicas.items()
        }

    @step("Read {path} on every proxy replica until they all agree")
    def read_back_everywhere[R: BaseModel](
        self,
        path: str,
        *,
        params: BaseModel,
        response_type: type[R],
        converged: Callable[[Result[R]], bool],
    ) -> Mapping[str, Result[R]]:
        """GET `path` under the master key on every replica that serves it (see
        replicas_for), polling each to poll_timeout until its read satisfies
        `converged`. Returns that read per replica, or fails naming the first replica
        that never converged and its last read. Behind a load balancer the single
        address proves one replica converged, not all of them; only per-replica
        addresses make this a fleet-wide proof."""
        outcomes: Final = await_converged_everywhere(
            {
                url: self._body_poller(transport, path, params, response_type)
                for url, transport in self.replicas_for(path).items()
            },
            converged=converged,
            timeout=self.poll_timeout,
            interval=self.poll_interval,
            now=time.monotonic,
            sleep=time.sleep,
        )
        lagging: Final = first_lagging_replica(outcomes)
        if lagging is not None:
            replica, outcome = lagging
            raise AssertionError(
                converge_timeout_message(
                    what=f"GET {path}",
                    replica=replica,
                    timeout=self.poll_timeout,
                    last_result=outcome.last_result,
                )
            )
        return MappingProxyType(
            {replica: outcome.result for replica, outcome in outcomes.items() if isinstance(outcome, Converged)}
        )

    def _body_poller[R: BaseModel](
        self, transport: Transport, path: str, params: BaseModel, response_type: type[R]
    ) -> Poller[Result[R]]:
        return lambda: transport.get(
            path, headers=self.management_headers(transport=transport), params=params, response_type=response_type
        )

    @step("List the deployments from /model/info")
    def model_info(self) -> list[ModelInfoEntry]:
        """Every configured deployment with the price the proxy resolved for it
        (config override merged over cost-map defaults)."""
        return unwrap(
            self.transport.get(
                "/model/info",
                headers=self.management_headers(),
                params=NoBody(),
                response_type=ModelInfoResponse,
            )
        ).data

    @step("Read the router settings from /router/settings")
    def router_settings(self) -> RouterCurrentValues:
        """The router knobs the proxy is running with, for a test whose behavior
        needs one of them switched on in the proxy config."""
        return unwrap(
            self.transport.get(
                "/router/settings",
                headers=self.transport.master,
                params=NoBody(),
                response_type=RouterSettingsResponse,
            )
        ).current_values

    @step("Read the model cost map")
    def model_cost_map(self) -> dict[str, CostMapEntry]:
        return unwrap(
            self.transport.get(
                "/public/litellm_model_cost_map",
                headers=self.management_headers(),
                params=NoBody(),
                response_type=CostMap,
            )
        ).root

    @step("Read the loaded prices from every billing replica")
    def observe_prices(self, relevant: Callable[[str], bool]) -> PriceObservation:
        """Each configured data-plane replica's own /model/cost_map/source and in-memory cost map, so the rows are
        what that replica bills from, whether it loaded the bundled or a downloaded map. Never raises: a failed read
        is a value the pricing check reports after the call it brackets."""
        return agreed_prices(
            MappingProxyType(
                {
                    url: replica_prices(
                        url,
                        transport.get(
                            COST_MAP_SOURCE_PATH,
                            headers=self.management_headers(transport=transport),
                            params=NoBody(),
                            response_type=CostMapSource,
                        ),
                        transport.get(
                            COST_MAP_PATH,
                            headers=self.management_headers(transport=transport),
                            params=NoBody(),
                            response_type=LoadedCostMap,
                        ),
                        relevant,
                    )
                    for url, transport in self.replicas.items()
                }
            )
        )

    @step("Send one chat call between two reads of the loaded prices")
    def observe_chat(
        self, key: str, relevant: Callable[[str], bool], send: Callable[[], Result[ChatResponse]]
    ) -> ObservedChat:
        """Raises on a failed call, so a fixture sharing it fails at setup and pytest's rerun sends it again
        instead of every test reusing one cached failure."""
        before: Final = self.observe_prices(relevant)
        response: Final = send()
        _ = unwrap(response)
        return ObservedChat(key=key, response=response, before=before, after=self.observe_prices(relevant))

    @step("List files from /v1/files")
    def list_files(self, key: str) -> Result[FileListResponse]:
        return self.transport.get(
            "/v1/files",
            headers=self.transport.bearer(key),
            params=NoBody(),
            response_type=FileListResponse,
        )

    @step("List {params.custom_llm_provider} fine-tuning jobs from /v1/fine_tuning/jobs")
    def list_fine_tuning_jobs(self, key: str, params: FineTuningJobsParams) -> Result[FineTuningJobsResponse]:
        return self.transport.get(
            "/v1/fine_tuning/jobs",
            headers=self.transport.bearer(key),
            params=params,
            response_type=FineTuningJobsResponse,
        )

    @step("Add a deployment named {model_name} that calls {litellm_params.model}")
    def create_model(
        self,
        model_name: str,
        litellm_params: LiteLLMParamsBody,
        mode: ModelMode | None = None,
        *,
        provider_live: bool = False,
    ) -> str:
        """Register a deployment under `model_name` and return its proxy-assigned
        model_id, once the model is actually servable on the data plane."""
        return self.register_model(
            ModelNewBody(
                model_name=model_name,
                litellm_params=litellm_params,
                model_info=ModelInfoBody(mode=mode),
            ),
            provider_live=provider_live,
        )

    @step("Check whether the general setting {field_name} is on")
    def general_setting_enabled(self, field_name: str) -> bool:
        """Whether the proxy is running with the named general_settings flag on, for
        a test whose behavior only exists under a config flag the stack has to carry."""
        fields = unwrap(
            self.transport.get(
                "/config/list",
                headers=self.transport.master,
                params=ConfigListParams(config_type="general_settings"),
                response_type=ConfigFieldList,
            )
        ).root
        return any(entry.field_name == field_name and entry.field_value is True for entry in fields)

    @step("Add a deployment named {body.model_name} that calls {body.litellm_params.model}")
    def register_model(
        self, body: ModelNewBody, listed_for: str | None = None, *, provider_live: bool = False
    ) -> str:
        """`create_model` for deployments that carry more than a mode: access groups,
        team scoping, a pinned id. `listed_for` is the virtual key whose /v1/models
        view must list the deployment before it counts as servable, because a
        team-scoped deployment is listed to its own team and to nobody else, master
        key included; leave it unset for a proxy-wide model. `provider_live` keeps
        the deployment on its real provider path whatever the cache setting, for a
        deployment shared across tests or workers, which no one test could own.

        /model/new is a control-plane route; the data plane (which serves /chat,
        /ocr, ...) only picks the new model up on its next DB reload, so a call
        issued the instant this returns can race the reload and 400 with "Invalid
        model name passed". We poll the data-plane /v1/models until the model
        appears, then settle for the remainder of the propagation budget.

        Both steps are needed. The poll asks every replica in PROXY_REPLICA_URLS
        directly, so behind the stack's load balancer it proves each gateway serves
        the model rather than whichever one the balancer routed the poll to. It still
        cannot see the workers behind a gateway, nor any replica when only the
        balancer address is configured (every request opens a fresh connection, so
        the caller's next request re-rolls), so waiting out PROPAGATION_TIMEOUT is
        what makes the model safe to use anywhere."""
        model_id = unwrap(self._post_model(body, provider_live=provider_live)).model_id
        written_at = time.monotonic()
        try:
            self._await_model_servable(body.model_name, listed_for)
        except BaseException:
            self.delete_model(model_id)
            raise
        self.settle(written_at)
        return model_id

    @step("Add a batch of deployments, then wait once for all of them to propagate")
    def register_models(
        self, bodies: Sequence[ModelNewBody], *, provider_live: bool = False
    ) -> tuple[ModelRegistration, ...]:
        posted: Final = tuple((body.model_name, self._post_model(body, provider_live=provider_live)) for body in bodies)
        written_at: Final = time.monotonic()
        registrations: Final = tuple(self._servable_registration(name, result) for name, result in posted)
        self.settle(written_at)
        return registrations

    def _post_model(self, body: ModelNewBody, *, provider_live: bool) -> Result[ModelNewResponse]:
        return self.transport.post(
            "/model/new",
            headers=self.management_headers(),
            json=body.model_copy(update={"litellm_params": route_cache_model(
                body.litellm_params, provider_edge_base,
                enabled=os.environ.get("E2E_PROVIDER_CACHE", "0") == "1" and not provider_live,
                mode=body.model_info.mode,
            )}),
            response_type=ModelNewResponse,
        )

    def _servable_registration(self, model_name: str, posted: Result[ModelNewResponse]) -> ModelRegistration:
        if not isinstance(posted, Success):
            return ModelNotRegistered(model_name=model_name, reason=f"/model/new failed: {posted!r}")
        match self._servable_outcome(model_name, None):
            case Servable():
                return ModelRegistered(model_name=model_name, model_id=posted.data.model_id)
            case NotServableOn() as missing:
                self.delete_model(posted.data.model_id)
                return ModelNotRegistered(model_name=model_name, reason=self._not_servable_message(model_name, missing))

    def _await_model_servable(self, model_name: str, listed_for: str | None = None) -> None:
        """Block until every replica lists `model_name`, or fail at model_servable_timeout."""
        match self._servable_outcome(model_name, listed_for):
            case Servable():
                return
            case NotServableOn() as missing:
                raise AssertionError(self._not_servable_message(model_name, missing))

    def _servable_outcome(self, model_name: str, listed_for: str | None) -> Servable | NotServableOn:
        headers: Final = self.management_headers(listed_for)
        return await_servable_everywhere(
            {url: self._models_poller(transport, headers) for url, transport in self.replicas.items()},
            model_name=model_name,
            timeout=self.model_servable_timeout,
            interval=self.model_servable_interval,
            request_timeout=self.model_servable_request_timeout,
            db_sync_seconds=self.model_servable_db_sync_seconds,
            now=time.monotonic,
            sleep=time.sleep,
        )

    def _not_servable_message(self, model_name: str, missing: NotServableOn) -> str:
        return servable_timeout_message(
            model_name=model_name,
            replica=missing.replica,
            timeout=self.model_servable_timeout,
            db_sync_seconds=self.model_servable_db_sync_seconds,
            last_result=missing.last_result,
        )

    @staticmethod
    def _models_poller(transport: Transport, headers: AuthHeaders) -> ModelsPoller:
        return lambda poll_timeout: transport.get(
            "/v1/models",
            headers=headers,
            params=ModelsListParams(),
            response_type=ModelsListResponse,
            timeout=poll_timeout,
        )

    @step("Update a deployment's settings to {litellm_params}")
    def update_model(self, model_id: str, litellm_params: LiteLLMParamsBody) -> None:
        """Merge `litellm_params` over the deployment `model_id`'s stored params via
        POST /model/update. The proxy overlays only the non-null fields and clears
        its model cache, so a later /model/info read reflects the change (eventually,
        after the reload)."""
        unwrap(
            self.transport.post(
                "/model/update",
                headers=self.management_headers(),
                json=ModelUpdateBody(
                    litellm_params=litellm_params,
                    model_info=ModelInfoBody(id=model_id),
                ),
                response_type=NoBody,
            )
        )

    @step("Remove model info keys {body.model_info_to_remove} from deployment {model_id}")
    def remove_model_info_keys(self, model_id: str, body: ModelInfoPatchBody) -> None:
        _ = unwrap(
            self.transport.patch(
                f"/model/{model_id}/update",
                headers=self.management_headers(),
                json=body,
                response_type=NoBody,
            )
        )

    @step("Delete the deployment")
    def delete_model(self, model_id: str) -> None:
        result = self.transport.post(
            "/model/delete",
            headers=self.management_headers(),
            json=ModelDeleteBody(id=model_id),
            response_type=NoBody,
        )
        if not is_ok(result):
            warnings.warn(f"delete_model({model_id!r}) failed: {result}", stacklevel=2 + STEP_FRAMES)

    # ---- replica read-back ----------------------------------------------

    def replicas_for(self, path: str) -> Mapping[str, Transport]:
        """The replicas that serve `path`: every data-plane replica for an LLM route,
        and for a management route the control-plane replicas, since the data-plane
        replicas trim management routes and answer them 404. CONTROL_PLANE_REPLICA_URLS
        names those (see e2e_config): every data-plane replica for a monolith, the
        control plane's own address for a split deployment, and the stack's own list
        when its gateway pods sit behind a shared router base. Never empty: a
        read-back against no replica would assert nothing and pass."""
        replicas: Final = self.control_replicas if is_control_plane_path(path) else self.replicas
        assert replicas, f"no replica is configured to serve {path}, so a read-back there would prove nothing"
        return replicas

    @step("Read {path} on every proxy replica until it settles")
    def read_body_back_everywhere[R: BaseModel](
        self, path: str, response_type: type[R], *, settled: Callable[[R], bool]
    ) -> Mapping[str, R]:
        """GET `path` on every replica that serves it, polling each to poll_timeout
        until `settled` accepts its body, and fail naming the first replica that
        never converged. Returns each replica's settled body, keyed by replica, so
        the caller can assert the rest of it."""
        outcome: Final = await_everywhere(
            {url: self._reader(transport, path, response_type) for url, transport in self.replicas_for(path).items()},
            settled=lambda result: isinstance(result, Success) and settled(result.data),
            timeout=self.poll_timeout,
            interval=self.poll_interval,
            request_timeout=REQUEST_TIMEOUT,
            now=time.monotonic,
            sleep=time.sleep,
        )
        match outcome:
            case EverywhereConverged(answers=answers):
                return MappingProxyType({url: unwrap(result) for url, result in answers.items()})
            case NeverConvergedOn(replica=replica, last=last):
                raise AssertionError(
                    f"GET {path} on {replica} never converged within {self.poll_timeout}s of the write; "
                    f"last read: {last}"
                )

    @step("Check that {path} returns 404 on every proxy replica")
    def gone_everywhere(self, path: str) -> Mapping[str, int]:
        """Poll GET `path` on every replica that serves it until each stops serving
        it, and fail naming the first replica that still does at poll_timeout.
        Returns each replica's final status, so the caller asserts the 404 itself."""
        outcome: Final = await_everywhere(
            {url: self._reader(transport, path, NoBody) for url, transport in self.replicas_for(path).items()},
            settled=_is_not_found,
            timeout=self.poll_timeout,
            interval=self.poll_interval,
            request_timeout=REQUEST_TIMEOUT,
            now=time.monotonic,
            sleep=time.sleep,
        )
        match outcome:
            case EverywhereConverged(answers=answers):
                return MappingProxyType({url: _status_of(result) for url, result in answers.items()})
            case NeverConvergedOn(replica=replica, last=last):
                raise AssertionError(
                    f"GET {path} on {replica} still answers {self.poll_timeout}s after the delete; last read: {last}"
                )

    def _reader[R: BaseModel](self, transport: Transport, path: str, response_type: type[R]) -> ReplicaRead[Result[R]]:
        return lambda request_timeout: transport.get(
            path,
            headers=self.management_headers(transport=transport),
            params=NoBody(),
            response_type=response_type,
            timeout=request_timeout,
        )

    # ---- mcp toolsets ---------------------------------------------------

    @step("Create an MCP toolset with the tools {body.tools}")
    def create_toolset(self, body: ToolsetCreateBody) -> ToolsetRow:
        return unwrap(
            self.transport.post(
                "/v1/mcp/toolset",
                headers=self.management_headers(),
                json=body,
                response_type=ToolsetRow,
            )
        )

    @step("Update an MCP toolset with {body}")
    def update_toolset(self, body: ToolsetUpdateBody) -> ToolsetRow:
        """PUT /v1/mcp/toolset: a partial update where a field left unset keeps its
        stored value and None clears it."""
        return unwrap(
            self.transport.put(
                "/v1/mcp/toolset",
                headers=self.management_headers(),
                json=body,
                response_type=ToolsetRow,
            )
        )

    @step("Delete the MCP toolset")
    def delete_toolset(self, toolset_id: str) -> Result[NoBody]:
        """DELETE /v1/mcp/toolset/{toolset_id}. Returns the outcome so the act phase
        can unwrap it while a deferred teardown can ignore an already-deleted row."""
        return self.transport.delete(
            f"/v1/mcp/toolset/{toolset_id}",
            headers=self.management_headers(),
            json=NoBody(),
            response_type=NoBody,
        )

    @step("Create a search tool backed by {body.search_tool.litellm_params.search_provider}")
    def create_search_tool(self, body: SearchToolCreateBody) -> str:
        """POST /search_tools: register a search tool on the running proxy and return its id
        once every worker has had a config-reload window to pick it up from the DB."""
        search_tool_id: Final = unwrap(
            self.transport.post(
                "/search_tools",
                headers=self.management_headers(),
                json=body,
                response_type=SearchToolCreateResponse,
            )
        ).search_tool_id
        settle_propagation(time.monotonic())
        return search_tool_id

    @step("Delete the search tool")
    def delete_search_tool(self, search_tool_id: str) -> None:
        result = self.transport.delete(
            f"/search_tools/{search_tool_id}",
            headers=self.management_headers(),
            json=NoBody(),
            response_type=NoBody,
        )
        if not is_ok(result):
            warnings.warn(f"delete_search_tool({search_tool_id!r}) failed: {result}", stacklevel=2 + STEP_FRAMES)

    @step("Save the provider credential {body.credential_name}")
    def create_credential(self, body: CredentialCreateBody) -> None:
        unwrap(
            self.transport.post(
                "/credentials",
                headers=self.management_headers(),
                json=body,
                response_type=CredentialCreateResponse,
            )
        )

    @step("Delete the provider credential")
    def delete_credential(self, credential_name: str) -> None:
        result = self.transport.delete(
            f"/credentials/{credential_name}",
            headers=self.management_headers(),
            json=NoBody(),
            response_type=NoBody,
        )
        if not is_ok(result):
            warnings.warn(f"delete_credential({credential_name!r}) failed: {result}", stacklevel=2 + STEP_FRAMES)

    @step("Create a team with {body}")
    def create_team(self, body: TeamNewBody) -> str:
        return unwrap(
            self.transport.post(
                "/team/new",
                headers=self.management_headers(),
                json=body,
                response_type=TeamNewResponse,
            )
        ).team_id

    @step("Update a team with {body}")
    def update_team(self, body: TeamUpdateBody) -> None:
        unwrap(
            self.transport.post(
                "/team/update",
                headers=self.transport.master,
                json=body,
                response_type=NoBody,
            )
        )

    @step("Delete the team")
    def delete_team(self, team_id: str) -> None:
        result = self.transport.post(
            "/team/delete",
            headers=self.management_headers(),
            json=TeamDeleteBody(team_ids=[team_id]),
            response_type=NoBody,
        )
        if not is_ok(result):
            warnings.warn(f"delete_team({team_id!r}) failed: {result}", stacklevel=2 + STEP_FRAMES)

    @step("Delete the internal user")
    def delete_user(self, user_id: str) -> None:
        """Best-effort teardown; a 404 is not a leak, since JWT tests defer this for
        a user the proxy only upserts after a successful auth."""
        result = self.transport.post(
            "/user/delete",
            headers=self.management_headers(),
            json=UserDeleteBody(user_ids=[user_id]),
            response_type=UserDeleteResponse,
        )
        match result:
            case Success() | UnknownApiError(status_code=404):
                return
            case _:
                warnings.warn(f"delete_user({user_id!r}) failed: {result}", stacklevel=2 + STEP_FRAMES)

    # ---- LLM calls ------------------------------------------------------

    @step("Send a /chat/completions request to {body.model}")
    def chat(self, key: str, body: ChatBody) -> Result[ChatResponse]:
        return self.transport.post(
            "/chat/completions",
            headers=self.transport.bearer(key),
            json=body,
            response_type=ChatResponse,
        )

    @step("Send a streaming /chat/completions request to {body.model}")
    def chat_stream(self, key: str, body: ChatBody) -> StreamingResponse:
        return self.transport.stream("/chat/completions", headers=self.transport.bearer(key), json=body)

    @step("Send a streaming /v1/messages request to {body.model}")
    def messages_stream(self, key: str, body: AnthropicMessagesBody) -> StreamingResponse:
        return self.transport.stream("/v1/messages", headers=self.transport.bearer(key), json=body)

    @step("Send a streaming /v1/responses request to {body.model}")
    def responses_stream(self, key: str, body: ResponsesStreamBody) -> StreamingResponse:
        return self.transport.stream("/v1/responses", headers=self.transport.bearer(key), json=body)

    @step('Send an /embeddings request to {body.model} for "{body.input}"')
    def embed(self, key: str, body: EmbedBody) -> Result[EmbedResponse]:
        return self.transport.post(
            "/embeddings",
            headers=self.transport.bearer(key),
            json=body,
            response_type=EmbedResponse,
        )

    @step("Send a /v1/ocr request to {body.model}")
    def ocr(self, key: str, body: OcrBody) -> Result[OcrResponse]:
        return self.transport.post(
            "/v1/ocr",
            headers=self.transport.bearer(key),
            json=body,
            response_type=OcrResponse,
            timeout=SLOW_PROVIDER_TIMEOUT_SECONDS,
        )

    @step('Send a /v1/rerank request to {body.model} for "{body.query}"')
    def rerank(self, key: str, body: RerankBody) -> Result[RerankResponse]:
        """POST /v1/rerank (Cohere-format). No official OpenAI/Anthropic SDK
        covers this route, so it stays on the shared typed transport."""
        return self.transport.post(
            "/v1/rerank",
            headers=self.transport.bearer(key),
            json=body,
            response_type=RerankResponse,
        )

    @step("Count tokens with /v1/messages/count_tokens for {body.model}")
    def count_tokens(self, key: str, body: CountTokensBody) -> Result[CountTokensResponse]:
        """POST /v1/messages/count_tokens (Anthropic-native). Sends the
        anthropic-version header so the native path accepts it; harmless on the
        other providers the proxy fronts."""
        return self.transport.post(
            "/v1/messages/count_tokens",
            headers=self._anthropic_headers(key),
            json=body,
            response_type=CountTokensResponse,
        )

    @step("Count tokens with /utils/token_counter for {body.model}")
    def token_counter(self, key: str, body: TokenCounterBody) -> Result[TokenCounterResponse]:
        return self.transport.post(
            "/utils/token_counter",
            headers=self.transport.bearer(key),
            json=body,
            response_type=TokenCounterResponse,
        )

    @step("Send a /v1/messages request to {body.model}")
    def messages(
        self, key: str, body: AnthropicMessagesBody, *, session_id: str | None = None
    ) -> Result[AnthropicMessagesResponse]:
        """POST /v1/messages (Anthropic-native). The response is either the
        Anthropic-shape passthrough (`content`) or the OpenAI-normalized shape
        (`choices`); AnthropicMessagesResponse models both. `session_id` goes out
        as the `x-litellm-session-id` header, the way Claude Code sends it through
        ANTHROPIC_CUSTOM_HEADERS, so every spend row the call produces shares it."""
        return self.transport.post(
            "/v1/messages",
            headers=self._anthropic_headers(key, session_id=session_id),
            json=body,
            response_type=AnthropicMessagesResponse,
        )

    def _anthropic_headers(self, key: str, *, session_id: str | None = None) -> AnthropicHeaders:
        return AnthropicHeaders(
            authorization=self.transport.bearer(key).authorization,
            x_litellm_session_id=session_id,
        )

    # ---- spend read-back ------------------------------------------------

    @step("Read /spend/logs")
    def spend_logs(self, params: SpendLogsParams) -> list[SpendLogRow]:
        result = self.transport.get(
            "/spend/logs",
            headers=self.management_headers(),
            params=params,
            response_type=SpendLogs,
        )
        match result:
            case Success(data=logs):
                return logs.root
            case _:
                return []

    @step("Read /spend/logs between {start} and {end}")
    def spend_logs_window(self, *, start: datetime, end: datetime) -> list[SpendLogRow]:
        def fetch(page: int) -> SpendLogsPage:
            return unwrap(
                self.transport.get(
                    "/spend/logs/v2",
                    headers=self.management_headers(),
                    params=SpendLogsPageParams(
                        start_date=start.strftime("%Y-%m-%d %H:%M:%S"),
                        end_date=end.strftime("%Y-%m-%d %H:%M:%S"),
                        page=page,
                        page_size=100,
                    ),
                    response_type=SpendLogsPage,
                )
            )

        first = fetch(1)
        return [
            *first.data,
            *(row for page in range(2, first.total_pages + 1) for row in fetch(page).data),
        ]

    @step("Wait for at least {min_rows} of the key's spend logs in /spend/logs")
    def poll_logs_for_key(
        self, key: str, *, min_rows: int = 1, predicate: RowsPredicate | None = None
    ) -> list[SpendLogRow]:
        return self._poll(lambda: self.spend_logs(SpendLogsParams(api_key=key)), min_rows, predicate)

    @step("Read the session's spend logs from /spend/logs/session/ui")
    def session_spend_logs(self, session_id: str) -> list[SpendLogRow]:
        """GET /spend/logs/session/ui, the per-session view the Admin UI logs page
        opens when a session id is clicked."""
        return unwrap(
            self.transport.get(
                "/spend/logs/session/ui",
                headers=self.management_headers(),
                params=SessionSpendLogsParams(session_id=session_id),
                response_type=SpendLogsPage,
            )
        ).data

    @step("Wait for at least {min_rows} of the session's spend logs in /spend/logs")
    def poll_logs_for_session(
        self,
        session_id: str,
        *,
        min_rows: int = 1,
        predicate: RowsPredicate | None = None,
    ) -> list[SpendLogRow]:
        return self._poll(lambda: self.session_spend_logs(session_id), min_rows, predicate)

    @step("Wait for the request's spend log in /spend/logs")
    def poll_logs_for_request_id(
        self,
        request_id: str,
        *,
        min_rows: int = 1,
        predicate: RowsPredicate | None = None,
    ) -> list[SpendLogRow]:
        return self._poll(
            lambda: self.spend_logs(SpendLogsParams(request_id=request_id)),
            min_rows,
            predicate,
        )

    def _poll(
        self,
        fetch: Callable[[], list[SpendLogRow]],
        min_rows: int,
        predicate: RowsPredicate | None,
    ) -> list[SpendLogRow]:
        deadline = time.monotonic() + self.poll_timeout
        rows: list[SpendLogRow] = []
        while time.monotonic() < deadline:
            rows = fetch()
            if len(rows) >= min_rows and (predicate is None or predicate(rows)):
                return rows
            time.sleep(self.poll_interval)
        return rows

    # ---- route probe ----------------------------------------------------

    @step("Call the management route {path}")
    def probe(self, path: str, *, params: NoBody) -> ProbeResult:
        return self.transport.probe(path, params=params, headers=self.management_headers())


def build_proxy_client(
    *,
    base_url: str = PROXY_BASE_URL,
    master_key: str = MASTER_KEY,
    control_plane_base_url: str = CONTROL_PLANE_BASE_URL,
    replica_urls: tuple[str, ...] = PROXY_REPLICA_URLS,
    control_replica_urls: tuple[str, ...] | None = None,
) -> ProxyClient:
    """The ProxyClient every suite's client is built from: a SplitTransport that routes
    LLM calls to the data plane (PROXY_BASE_URL) and management/admin calls to the
    control plane (CONTROL_PLANE_BASE_URL), with the shared poll budget. The two
    base URLs are the same for a monolithic proxy, so routing is then a no-op.
    ``replica_urls`` (PROXY_REPLICA_URLS) names every data-plane replica the model
    barrier polls directly; it is the data-plane URL itself unless the stack
    exports each gateway's own address. ``control_replica_urls``
    (CONTROL_PLANE_REPLICA_URLS) names the replicas a management read-back polls:
    those same replicas when the two planes share a base URL (a monolith, where
    every replica serves every route), the control plane alone when they differ (a
    split deployment, where the data-plane replicas do not serve management
    routes), or the list the stack exports when its gateway pods sit behind a
    shared router base, since a gateway pod trims management routes and its
    address cannot stand in for the control plane.

    The endpoints are injectable for callers that resolve the proxy some other
    way than ``e2e_config``'s env names (see ``claude_code/_env.py``); they pass
    the three URL parameters together, since a caller that overrides only the
    data plane would leave management calls and the replica polls pointed at the
    env defaults. An omitted ``control_replica_urls`` is derived from those three
    (``ENV_STACK.control_replica_urls_for``): the env stack's own endpoints take
    its exported list, any other proxy follows the base-URL rule above, so a
    client built for a local test server never reads management state back from
    the env proxy.

    Test-to-proxy traffic always goes over the wire, in every E2E_FIXTURE_MODE:
    record and replay scope to the proxy's provider-bound calls via the
    provider edge (see provider_edge.py), never to this transport."""
    split = SplitTransport(
        data=HttpTransport(
            base_url=base_url,
            master_key=master_key,
            request_timeout=REQUEST_TIMEOUT,
        ),
        control=HttpTransport(
            base_url=control_plane_base_url,
            master_key=master_key,
            request_timeout=REQUEST_TIMEOUT,
        ),
    )
    replicas: Final = MappingProxyType(
        {
            url: HttpTransport(base_url=url, master_key=master_key, request_timeout=REQUEST_TIMEOUT)
            for url in replica_urls
        }
    )
    control_replica_urls_named: Final = (
        control_replica_urls
        if control_replica_urls is not None
        else ENV_STACK.control_replica_urls_for(
            base_url=base_url, control_plane_base_url=control_plane_base_url, replica_urls=replica_urls
        )
    )
    control_replicas: Final = MappingProxyType(
        {
            url: HttpTransport(base_url=url, master_key=master_key, request_timeout=REQUEST_TIMEOUT)
            for url in control_replica_urls_named
        }
    )
    return ProxyClient(
        transport=split,
        replicas=replicas,
        control_replicas=control_replicas,
        poll_timeout=POLL_TIMEOUT,
        poll_interval=POLL_INTERVAL,
    )
