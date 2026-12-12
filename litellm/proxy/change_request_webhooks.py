import hmac
import time
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from ssl import SSLContext
from typing import Final, Literal, Protocol
from uuid import UUID, uuid4

import anyio
import httpx
from pydantic import BaseModel, PositiveInt, TypeAdapter

from litellm.llms.custom_httpx.http_handler import create_direct_async_httpx_client
from litellm.proxy.db.prisma_client import PrismaWrapper
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper, writer_wrapper

_MAX_ATTEMPTS: Final = 5
_SEND_TIMEOUT_SECONDS: Final = 5
_LEASE_SECONDS: Final = 30
_CLAIM: Final = """
    WITH due AS (
        SELECT event_id, delivery_attempts >= $1::integer AS expired_final_attempt
        FROM "LiteLLM_ChangeRequestOutbox"
        WHERE delivered_at IS NULL AND exhausted_at IS NULL AND available_at <= statement_timestamp()
        ORDER BY available_at, event_id
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    )
    UPDATE "LiteLLM_ChangeRequestOutbox" AS event
    SET delivery_attempts = event.delivery_attempts + (NOT due.expired_final_attempt)::integer,
        lease_id = CASE WHEN NOT due.expired_final_attempt THEN $2::text::uuid END,
        exhausted_at = CASE WHEN due.expired_final_attempt THEN statement_timestamp() END,
        available_at = statement_timestamp()
            + make_interval(secs => CASE WHEN due.expired_final_attempt THEN 0 ELSE $3::double precision END)
    FROM due WHERE event.event_id = due.event_id
    RETURNING event.event_id::text, event.request_id::text, event.revision, event.event_type,
              event.delivery_attempts, due.expired_final_attempt,
              EXTRACT(EPOCH FROM statement_timestamp() - event.created_at)::double precision AS lag_seconds
"""
_FINISH: Final = """
    UPDATE "LiteLLM_ChangeRequestOutbox"
    SET delivered_at = CASE WHEN $3::boolean THEN statement_timestamp() END,
        available_at = statement_timestamp() + make_interval(secs => $4::double precision),
        exhausted_at = CASE WHEN $5::boolean THEN statement_timestamp() END,
        lease_id = NULL
    WHERE event_id = $1::text::uuid AND lease_id = $2::text::uuid AND delivered_at IS NULL
"""
_REPLAY: Final = """
    UPDATE "LiteLLM_ChangeRequestOutbox"
    SET delivery_attempts = 0, available_at = statement_timestamp(), lease_id = NULL, exhausted_at = NULL
    WHERE event_id = $1::text::uuid AND delivered_at IS NULL AND exhausted_at IS NOT NULL
"""


class _PrimaryDatabase(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...

    async def execute_raw(self, query: str, *args: object) -> int: ...


class WebhookOutcome(Enum):
    DELIVERED = "delivered"
    RETRY_SCHEDULED = "retry_scheduled"
    EXHAUSTED = "exhausted"
    LEASE_LOST = "lease_lost"


class _EventEnvelope(BaseModel, frozen=True):
    event_id: UUID
    request_id: UUID
    revision: PositiveInt
    event_type: Literal["submitted", "applied", "rejected"]


class _ClaimedEvent(_EventEnvelope, frozen=True):
    delivery_attempts: PositiveInt
    lag_seconds: float
    expired_final_attempt: bool


_CLAIMED_EVENTS: Final = TypeAdapter(list[_ClaimedEvent])


@dataclass(frozen=True, repr=False)
class ChangeRequestWebhook:
    """Deliver committed events to one operator-provisioned HTTPS receiver. No task is started here."""

    _primary: _PrimaryDatabase
    _receiver: httpx.URL
    _secret: bytes
    _observe_delivery: Callable[[WebhookOutcome, float], None]
    _client: httpx.AsyncClient

    def __post_init__(self) -> None:
        url: Final = self._receiver
        if url.scheme != "https" or not url.host or any((url.userinfo, url.fragment, url.query)):
            raise ValueError(
                "Change request webhook requires an HTTPS receiver without credentials, query, or fragment"
            )
        if not self._secret:
            raise ValueError("Change request webhook requires a signing secret")

    @classmethod
    @asynccontextmanager
    async def from_prisma(
        cls,
        db: PrismaWrapper | RoutingPrismaWrapper,
        receiver: httpx.URL,
        secret: bytes,
        observe_delivery: Callable[[WebhookOutcome, float], None],
        tls: SSLContext,
    ) -> AsyncGenerator["ChangeRequestWebhook"]:
        """Own the worker's HTTPS pool for its lifetime; the caller owns scheduling."""
        async with create_direct_async_httpx_client(tls=tls, timeout_seconds=_LEASE_SECONDS) as client:
            yield cls(writer_wrapper(db), receiver, secret, observe_delivery, client)

    async def deliver_one(self) -> bool:
        """Process one due event and record its outcome. Return false if no event is ready."""
        lease_id: Final = str(uuid4())
        rows: Final = await self._primary.query_raw(_CLAIM, _MAX_ATTEMPTS, lease_id, _LEASE_SECONDS)
        events: Final = _CLAIMED_EVENTS.validate_python(rows)
        if not events:
            return False

        event: Final = events[0]
        if event.expired_final_attempt:
            self._observe_delivery(WebhookOutcome.EXHAUSTED, event.lag_seconds)
            return True

        outcome: Final = await self._send(event)
        delay_seconds: Final = 2**event.delivery_attempts if outcome is WebhookOutcome.RETRY_SCHEDULED else 0
        settled: Final = await self._primary.execute_raw(
            _FINISH,
            str(event.event_id),
            lease_id,
            outcome is WebhookOutcome.DELIVERED,
            delay_seconds,
            outcome is WebhookOutcome.EXHAUSTED,
        )
        self._observe_delivery(outcome if settled else WebhookOutcome.LEASE_LOST, event.lag_seconds)
        return True

    async def replay(self, event_id: UUID) -> bool:
        """Make an exhausted event eligible again without changing its identity or decision."""
        return bool(await self._primary.execute_raw(_REPLAY, str(event_id)))

    async def _send(self, event: _ClaimedEvent) -> WebhookOutcome:
        body: Final = (
            _EventEnvelope(
                event_id=event.event_id,
                request_id=event.request_id,
                revision=event.revision,
                event_type=event.event_type,
            )
            .model_dump_json()
            .encode()
        )
        timestamp: Final = str(int(time.time()))
        signature: Final = hmac.digest(self._secret, timestamp.encode() + b"." + body, "sha256").hex()
        headers: Final = {
            "Content-Type": "application/json",
            "X-LiteLLM-Event-ID": str(event.event_id),
            "X-LiteLLM-Timestamp": timestamp,
            "X-LiteLLM-Signature": f"sha256={signature}",
        }
        status: Final = await self._post(body, headers)
        if status is not None and 200 <= status < 300:
            return WebhookOutcome.DELIVERED
        if event.delivery_attempts >= _MAX_ATTEMPTS:
            return WebhookOutcome.EXHAUSTED
        if status is None or status in (408, 429) or status >= 500:
            return WebhookOutcome.RETRY_SCHEDULED
        return WebhookOutcome.EXHAUSTED

    async def _post(self, body: bytes, headers: Mapping[str, str]) -> int | None:
        try:
            with anyio.fail_after(_SEND_TIMEOUT_SECONDS):
                async with self._client.stream(
                    "POST", self._receiver, content=body, headers=headers, follow_redirects=False
                ) as response:
                    return response.status_code
        except (httpx.RequestError, TimeoutError):
            return None
