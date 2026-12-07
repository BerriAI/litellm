"""Meteroid's REST API, as the callback calls it: event ingestion, and the wallet and entitlement checks."""

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Final
from urllib.parse import quote

import httpx
from pydantic import ConfigDict, ValidationError

from litellm._logging import verbose_logger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.integrations.meteroid import (
    INGEST_PATH,
    INGEST_TIMEOUT_SECONDS,
    RETRYABLE_INGEST_STATUS_CODES,
    AccessVerdict,
    BalanceCheck,
    FeatureCheck,
    MeteroidEvent,
    MeteroidIngestFailure,
    MeteroidSettings,
)
from litellm.types.llms.base_model import LiteLLMBaseModel

# Meteroid takes events up to a day old as they are, older ones only with backfilling allowed.
BACKFILL_AFTER: Final = timedelta(hours=23)


class _Rejection(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    event_id: str | None = None
    message: str | None = None


class _IngestResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    rejected: tuple[_Rejection, ...] = ()


class _WalletCheck(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    allowed: bool


class _Problem(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    code: str | None = None


class _EntitlementCheck(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    allowed: bool
    near_limit: bool = False
    reason: str | None = None
    reason_type: str | None = None
    retry_at: datetime | None = None


class MeteroidIngestError(Exception):
    """A batch Meteroid could not take now. It is sent again later, with the same event ids."""


def _is_old(event: MeteroidEvent, now: datetime) -> bool:
    stamp: Final = event.get("timestamp")
    if stamp is None:
        return False
    sent_at: Final = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)
    return now - sent_at > BACKFILL_AFTER


def ingest_body(events: Sequence[MeteroidEvent], now: datetime) -> str:
    return json.dumps(
        {
            "events": list(events),
            "allow_partial_failures": True,
            "allow_backfilling": any(_is_old(event, now) for event in events),
        },
        default=dict,
    )


def _ingest_outcome(response: httpx.Response) -> MeteroidIngestFailure | None:
    """``None`` when Meteroid took the batch. Events it rejected one by one are logged, not retried."""
    status: Final = response.status_code
    if response.is_error:
        return MeteroidIngestFailure(
            detail=f"ingest returned {status}: {response.text}"[:500],
            retryable=status in RETRYABLE_INGEST_STATUS_CODES or status >= 500,
        )
    try:
        rejected: Final = _IngestResponse.model_validate_json(response.text).rejected
    except ValidationError:
        verbose_logger.warning("Meteroid: ingest answer not understood, the batch counts as taken")
        return None
    for rejection in rejected:
        verbose_logger.warning("Meteroid: rejected event %s, %s", rejection.event_id, rejection.message)
    return None


class MeteroidClient:
    """``settings`` is read on every request, so a key or base url edited in the Admin UI applies without a restart."""

    def __init__(
        self,
        settings: Callable[[], MeteroidSettings],
        http_client: AsyncHTTPHandler,
        sync_http_client: HTTPHandler,
    ) -> None:
        self.settings_source: Final = settings
        self.http_client: Final = http_client
        self.sync_http_client: Final = sync_http_client

    @property
    def settings(self) -> MeteroidSettings:
        return self.settings_source()

    @property
    def headers(self) -> Mapping[str, str]:
        return MappingProxyType(
            {"Authorization": f"Bearer {self.settings.api_key}", "Content-Type": "application/json"}
        )

    @property
    def ingest_url(self) -> str:
        return f"{self.settings.api_base.rstrip('/')}{INGEST_PATH}"

    async def ingest(self, events: Sequence[MeteroidEvent]) -> MeteroidIngestFailure | None:
        try:
            response: Final = await self.http_client.client.post(
                self.ingest_url,
                content=ingest_body(events, datetime.now(timezone.utc)),
                headers=self.headers,
                timeout=INGEST_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as error:
            return MeteroidIngestFailure(detail=f"ingest failed: {error!r}", retryable=True)
        return _ingest_outcome(response)

    def ingest_sync(self, events: Sequence[MeteroidEvent]) -> MeteroidIngestFailure | None:
        try:
            response: Final = self.sync_http_client.client.post(
                self.ingest_url,
                content=ingest_body(events, datetime.now(timezone.utc)),
                headers=self.headers,
                timeout=INGEST_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as error:
            return MeteroidIngestFailure(detail=f"ingest failed: {error!r}", retryable=True)
        return _ingest_outcome(response)

    async def check_access(self, customer: str, check: BalanceCheck | FeatureCheck) -> AccessVerdict:
        """Whether the customer may make calls now. Anything but a clear answer is ``unavailable``."""
        timeout: Final = self.settings.access_timeout
        url, params = self._check_request(customer, check)
        try:
            response: Final = await asyncio.wait_for(
                self.http_client.client.get(url, params=params, headers=self.headers, timeout=timeout),
                timeout=timeout,
            )
        except (asyncio.TimeoutError, httpx.HTTPError) as error:
            verbose_logger.warning("Meteroid: access check failed, %s", error)
            return AccessVerdict("unavailable")
        match check:
            case BalanceCheck():
                return _wallet_verdict(response)
            case FeatureCheck():
                return _entitlement_verdict(response)

    def _check_request(self, customer: str, check: BalanceCheck | FeatureCheck) -> tuple[str, Mapping[str, str]]:
        customer_url: Final = f"{self.settings.api_base.rstrip('/')}/api/v2/customers/{quote(customer, safe='')}"
        match check:
            case BalanceCheck(currency=currency):
                in_currency: Final = {"currency": currency} if currency else {}
                return f"{customer_url}/wallets/check", MappingProxyType(in_currency)
            case FeatureCheck(feature=feature):
                url: Final = f"{customer_url}/entitlements/{quote(feature, safe='')}/check"
                # No call size: Meteroid checks one unit, so calls are refused once the limit is used up, as
                # LiteLLM's own budgets are, not when this call might go past it.
                return url, MappingProxyType({})


def _not_found(response: httpx.Response) -> AccessVerdict | None:
    """A customer, or a feature, Meteroid does not know."""
    if response.status_code != 404:
        return None
    verbose_logger.warning("Meteroid: access check answered 404, %s", response.text[:300])
    return AccessVerdict("unknown")


def _problem_code(response: httpx.Response) -> str | None:
    try:
        return _Problem.model_validate_json(response.text).code
    except ValidationError:
        return None


def _undecided(response: httpx.Response, check: str) -> AccessVerdict:
    """An answer that is not a decision, such as ``feature_not_available`` from a Meteroid that does not offer the check."""
    if response.status_code == 403 and _problem_code(response) == "feature_not_available":
        verbose_logger.warning(
            "Meteroid: the %s is not available on this Meteroid, set METEROID_ACCESS_CHECK to another check or off",
            check,
        )
    else:
        verbose_logger.warning("Meteroid: %s returned %s", check, response.status_code)
    return AccessVerdict("unavailable")


def _wallet_verdict(response: httpx.Response) -> AccessVerdict:
    not_found: Final = _not_found(response)
    if not_found is not None:
        return not_found
    if response.status_code != 200:
        return _undecided(response, "wallet check")
    try:
        allowed: Final = _WalletCheck.model_validate_json(response.text).allowed
    except ValidationError:
        return AccessVerdict("unavailable")
    return AccessVerdict("allowed" if allowed else "out_of_credit")


def _entitlement_verdict(response: httpx.Response) -> AccessVerdict:
    not_found: Final = _not_found(response)
    if not_found is not None:
        return not_found
    if response.status_code != 200:
        return _undecided(response, "entitlement check")
    try:
        answer: Final = _EntitlementCheck.model_validate_json(response.text)
    except ValidationError:
        return AccessVerdict("unavailable")
    if answer.allowed:
        # Meteroid asks not to reuse an allowing answer this close to a limit.
        return AccessVerdict("allowed", cacheable=not answer.near_limit)
    match answer.reason_type, answer.reason:
        case "unavailable" | "misconfigured", reason:
            verbose_logger.warning("Meteroid: entitlement check could not decide, %s", reason)
            return AccessVerdict("unavailable")
        case _, "credit_exhausted":
            return AccessVerdict("out_of_credit", retry_at=answer.retry_at)
        case _, "limit_reached":
            return AccessVerdict("limit_reached", retry_at=answer.retry_at)
        case _:
            # not_subscribed, not_entitled, and any reason Meteroid adds later: a refusal.
            return AccessVerdict("not_on_plan")
