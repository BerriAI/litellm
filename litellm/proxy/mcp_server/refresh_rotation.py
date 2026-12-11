"""Recover a committed native refresh without redeeming its predecessor twice."""

import hashlib
import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from time import monotonic
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypeAlias, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from starlette.responses import JSONResponse, Response

from litellm._logging import JsonFormatter, json_logs
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper

if TYPE_CHECKING:
    from prometheus_client import Counter as RefreshCounter
    from prometheus_client import Histogram


class RefreshCache(Protocol):
    def init_async_client(self) -> object: ...
    def check_and_fix_namespace(self, key: str) -> str: ...


@runtime_checkable
class RedisCommands(Protocol):
    async def execute_command(self, *args: object) -> object: ...


def _client(cache: RefreshCache) -> RedisCommands:
    client: Final = cache.init_async_client()
    if not isinstance(client, RedisCommands):
        raise TypeError("Refresh coordination requires a Redis command client")
    return client


async def read(cache: RefreshCache, key: str) -> object:
    return await _client(cache).execute_command("GET", cache.check_and_fix_namespace(key))


_PREFIX: Final = "refresh-result-v1:"
_ATTEMPT: Final = re.compile(r"[A-Za-z0-9_-]{32,128}")
_LOGGER: Final = logging.getLogger("litellm.oauth.refresh")
_LOGGER.setLevel(logging.INFO)
_HANDLER: Final = logging.StreamHandler()
_HANDLER.setFormatter(
    JsonFormatter() if json_logs else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
)
_LOGGER.addHandler(_HANDLER)
_LOGGER.propagate = False
_WIRE_RESULT: Final = TypeAdapter(tuple[int, str])


def enabled() -> bool:
    return os.environ.get("LITELLM_ENABLE_IDEMPOTENT_REFRESH", "").lower() == "true"


def valid_attempt(value: str) -> bool:
    return _ATTEMPT.fullmatch(value) is not None


class RotationRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    attempt: str
    binding: str
    response: str = Field(repr=False)
    access_expires_at: int = Field(gt=0)


@dataclass(frozen=True, slots=True)
class RecoveredRotation:
    record: RotationRecord
    replayed: bool


RotationOutcome: TypeAlias = RecoveredRotation | Literal["replayed", "unavailable"]


async def _claim(cache: RefreshCache, key: str, value: str, ttl: int) -> tuple[int, str] | None:
    try:
        client: Final = _client(cache)
        namespaced: Final = cache.check_and_fix_namespace(key)
        committed: Final = (
            await client.execute_command("SET", namespaced, value, "EX", ttl, "NX") if enabled() else False
        )
        if committed is True:
            return (1, value)
        if committed is not None and committed is not False:
            return None
        return _WIRE_RESULT.validate_python((0, await client.execute_command("GET", namespaced)))
    except Exception:  # noqa: BLE001  # Redis faults and malformed replies never authorize another rotation.
        return None


def is_result(value: object) -> bool:
    return (isinstance(value, str) and value.startswith(_PREFIX)) or (
        isinstance(value, bytes) and value.startswith(_PREFIX.encode())
    )


async def rotate(cache: RefreshCache, key: str, record: RotationRecord, ttl: int) -> RotationOutcome:
    try:
        encrypted: Final = _PREFIX + encrypt_value_helper(record.model_dump_json())
    except Exception:  # noqa: BLE001  # Encryption must succeed before the single-use marker is committed.
        return "unavailable"
    result: Final = await _claim(cache, key, encrypted, ttl)
    if result is None:
        return "unavailable"
    first, stored = result
    if not stored.startswith(_PREFIX):
        return "replayed"
    decrypted: Final = decrypt_value_helper(stored[len(_PREFIX) :], "refresh_rotation", exception_type="debug")
    if decrypted is None:
        return "unavailable"
    try:
        previous: Final = RotationRecord.model_validate_json(decrypted)
    except ValidationError:
        return "unavailable"
    if previous.attempt != record.attempt or previous.binding != record.binding:
        return "replayed"
    return RecoveredRotation(previous, replayed=first == 0)


class _TokenResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")

    access_token: str = Field(repr=False)
    refresh_token: str = Field(repr=False)
    token_type: Literal["Bearer", "DPoP"]
    expires_in: int


def response(rotation: RecoveredRotation, now: int) -> Response:
    try:
        body: Final = _TokenResponse.model_validate_json(rotation.record.response)
    except ValidationError:
        return JSONResponse({"error": "temporarily_unavailable"}, status_code=503)
    return JSONResponse(
        {
            **body.model_dump(),
            "expires_in": max(0, rotation.record.access_expires_at - now),
            "refresh_attempt_id": rotation.record.attempt,
        },
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "X-LiteLLM-Refresh-Outcome": "recovered" if rotation.replayed else "rotated",
        },
    )


class _ErrorResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    error: str


def _outcome(result: Response) -> str:
    if result.status_code == 200:
        return result.headers.get("X-LiteLLM-Refresh-Outcome", "rotated")
    try:
        error: Final = _ErrorResponse.model_validate_json(bytes(result.body)).error
    except ValidationError:
        return "server_error"
    return (
        error
        if error in {"invalid_grant", "invalid_request", "invalid_target", "access_denied", "temporarily_unavailable"}
        else "server_error"
    )


@lru_cache(maxsize=1)
def _metrics() -> "tuple[RefreshCounter, Histogram] | None":
    try:
        from prometheus_client import Counter as RefreshCounter  # noqa: PLC0415  # Optional proxy metrics dependency.
        from prometheus_client import Histogram
    except ImportError:
        return None
    return (
        RefreshCounter("litellm_oauth_refresh_total", "Native refresh requests by outcome", ("outcome",)),
        Histogram("litellm_oauth_refresh_duration_seconds", "Native refresh request duration", ("outcome",)),
    )


def observe_response(result: Response, started: float, attempt: str | None) -> None:
    outcome: Final = _outcome(result)
    elapsed: Final = max(0.0, monotonic() - started)
    try:
        metrics: Final = _metrics()
        if metrics is not None:
            counter, duration = metrics
            counter.labels(outcome=outcome).inc()
            duration.labels(outcome=outcome).observe(elapsed)
    except Exception:  # noqa: BLE001  # Observability failures cannot change a committed authentication result.
        _LOGGER.warning("OAuth refresh metrics unavailable")
    correlation: Final = hashlib.sha256(attempt.encode()).hexdigest()[:16] if attempt else "none"
    _LOGGER.info(
        "OAuth refresh outcome=%s duration_ms=%d correlation_id=%s",
        outcome,
        int(elapsed * 1000),
        correlation,
    )
