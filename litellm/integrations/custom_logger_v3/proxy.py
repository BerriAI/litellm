from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Final

from fastapi import HTTPException

from litellm.integrations.custom_logger_v3.authoring import CallbackV3
from litellm.integrations.custom_logger_v3.capabilities import (
    CapabilityBackends,
    CapabilityHost,
    InMemoryCounterBackend,
    InMemoryKvBackend,
    InMemoryStore,
)
from litellm.integrations.custom_logger_v3.contract import Hook, Record, Surface
from litellm.integrations.custom_logger_v3.executor import HookOutcome
from litellm.integrations.custom_logger_v3.keys import HookValueKey, Key, OutputKey, RecordKey, SurfaceKey
from litellm.integrations.custom_logger_v3.legacy import (
    CALL_RESULT,
    ERROR,
    RESPONSE_BODY,
    RequestDict,
    patched_request,
    request_value,
)
from litellm.integrations.custom_logger_v3.outcomes import Abort, CallFailed, CallResult, CallSucceeded, Respond
from litellm.integrations.custom_logger_v3.planner import InvalidManifest
from litellm.integrations.custom_logger_v3.registry import Registry, load_registry
from litellm.proxy._types import UserAPIKeyAuth

REGISTRY_CACHE_SIZE: Final = 8
INVALID_CONFIG_STATUS: Final = 500
UNSUPPORTED_STATUS: Final = 501


@dataclass(frozen=True, slots=True)
class CarriedOutputs:
    call_id: object
    outputs: Mapping[OutputKey, object]


_CARRIED: Final[ContextVar[CarriedOutputs | None]] = ContextVar("callbacks_v3_outputs", default=None)
_STORE: Final = InMemoryStore()
DEFAULT_HOST: Final = CapabilityHost(
    CapabilityBackends(counters=InMemoryCounterBackend(_STORE), kv=InMemoryKvBackend(_STORE))
)


def _key_limits(auth: UserAPIKeyAuth) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "key": auth.token,
            "max_parallel_requests": auth.max_parallel_requests,
            "tpm_limit": auth.tpm_limit,
            "rpm_limit": auth.rpm_limit,
            "max_budget": auth.max_budget,
            "spend": auth.spend,
        }
    )


def _carried(data: Mapping[str, object], key: OutputKey) -> object:
    carried: Final = _CARRIED.get()
    if carried is None or carried.call_id != data.get("litellm_call_id"):
        return None
    return carried.outputs.get(key)


@dataclass(frozen=True, slots=True)
class ProxySource:
    data: Mapping[str, object]
    auth: UserAPIKeyAuth
    call_result: CallResult | None = None

    def get(self, key: Key) -> object:
        match key:
            case SurfaceKey(surface=Surface.response_body):
                return self.call_result.response if isinstance(self.call_result, CallSucceeded) else None
            case SurfaceKey():
                return request_value(self.data, key)
            case RecordKey(record=Record.model):
                return self.data.get("model")
            case RecordKey(record=Record.key_identity):
                return self.auth
            case RecordKey(record=Record.key_limits):
                return _key_limits(self.auth)
            case RecordKey(record=Record.error):
                return self.call_result.error if isinstance(self.call_result, CallFailed) else None
            case HookValueKey(name=CALL_RESULT.name):
                return self.call_result
            case OutputKey():
                return _carried(self.data, key)
            case _:
                return None


def abort_error(abort: Abort) -> Exception:
    return abort.exception or HTTPException(
        status_code=abort.status, detail={"error": abort.message}, headers=dict(abort.headers or {})
    )


def _terminal_error(terminal: Abort | Respond) -> Exception:
    match terminal:
        case Abort():
            return abort_error(terminal)
        case Respond():
            return HTTPException(
                status_code=UNSUPPORTED_STATUS, detail={"error": "callbacks v3 Respond is not wired into the proxy yet"}
            )


@lru_cache(maxsize=REGISTRY_CACHE_SIZE)
def registry_for(callbacks: tuple[CallbackV3, ...]) -> Registry | InvalidManifest:
    return load_registry(callbacks, DEFAULT_HOST)


async def _run(hook: Hook, registry: Registry | InvalidManifest, source: ProxySource) -> HookOutcome | HTTPException:
    if isinstance(registry, InvalidManifest):
        return HTTPException(
            status_code=INVALID_CONFIG_STATUS, detail={"error": f"invalid v3 callbacks: {registry.message}"}
        )
    return await registry.run(hook, source)


async def run_pre_call(
    registry: Registry | InvalidManifest, data: Mapping[str, object], auth: UserAPIKeyAuth
) -> RequestDict:
    outcome: Final = await _run(Hook.pre_call, registry, ProxySource(data, auth))
    if isinstance(outcome, HTTPException):
        raise outcome
    if outcome.terminal is not None:
        raise _terminal_error(outcome.terminal)
    _ = _CARRIED.set(CarriedOutputs(data.get("litellm_call_id"), outcome.outputs))
    patched: Final = patched_request(data, outcome.changed)
    return patched if outcome.reroute is None else {**patched, "model": outcome.reroute.model}


async def run_post_call_success(
    registry: Registry | InvalidManifest, data: Mapping[str, object], response: object, auth: UserAPIKeyAuth
) -> object:
    outcome: Final = await _run(Hook.post_call, registry, ProxySource(data, auth, CallSucceeded(response)))
    if isinstance(outcome, HTTPException):
        raise outcome
    if outcome.terminal is not None:
        raise _terminal_error(outcome.terminal)
    return outcome.changed.get(RESPONSE_BODY, response)


async def run_post_call_failure(
    registry: Registry | InvalidManifest, data: Mapping[str, object], error: Exception, auth: UserAPIKeyAuth
) -> HTTPException | None:
    outcome: Final = await _run(Hook.post_call, registry, ProxySource(data, auth, CallFailed(error)))
    if isinstance(outcome, HTTPException):
        return outcome
    if outcome.terminal is not None:
        terminal_error: Final = _terminal_error(outcome.terminal)
        return terminal_error if isinstance(terminal_error, HTTPException) else None
    replaced: Final = outcome.changed.get(ERROR)
    return replaced if isinstance(replaced, HTTPException) else None
