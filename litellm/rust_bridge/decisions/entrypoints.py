from __future__ import annotations

from collections.abc import Awaitable
from typing import Final, Generic, Protocol, TypeVar, cast  # noqa: TID251  # native callables load dynamically

from litellm.rust_bridge import execution
from litellm.rust_bridge.bindings import NativeBinding
from litellm.rust_bridge.public_call import NativeCall
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse

ResponseT_co = TypeVar("ResponseT_co", covariant=True)


class NativeDecisions(Protocol, Generic[ResponseT_co]):
    def __call__(self, request: NativeCall) -> ResponseT_co: ...


class NativeAdecisions(Protocol, Generic[ResponseT_co]):
    def __call__(self, request: NativeCall) -> Awaitable[ResponseT_co]: ...


def _decisions_binding(value: object) -> NativeDecisions[OpenAIDecisionResponse | DecisionsResponse] | None:
    if not callable(value):
        return None
    return cast(  # cast-ok: the execution adapter returns the route's result
        "NativeDecisions[OpenAIDecisionResponse | DecisionsResponse]", execution.synchronous(value)
    )


def _adecisions_binding(value: object) -> NativeAdecisions[OpenAIDecisionResponse | DecisionsResponse] | None:
    if not callable(value):
        return None
    return cast(  # cast-ok: the execution adapter returns the route's result
        "NativeAdecisions[OpenAIDecisionResponse | DecisionsResponse]", execution.asynchronous(value)
    )


def _systemone_binding(value: object) -> NativeDecisions[DecisionsResponse] | None:
    if not callable(value):
        return None
    return cast(  # cast-ok: the execution adapter returns the route's result
        "NativeDecisions[DecisionsResponse]", execution.synchronous(value)
    )


def _asystemone_binding(value: object) -> NativeAdecisions[DecisionsResponse] | None:
    if not callable(value):
        return None
    return cast(  # cast-ok: the execution adapter returns the route's result
        "NativeAdecisions[DecisionsResponse]", execution.asynchronous(value)
    )


NATIVE_DECISIONS: Final = NativeBinding("decisions", validate=_decisions_binding)
NATIVE_ADECISIONS: Final = NativeBinding("adecisions", validate=_adecisions_binding)
NATIVE_SYSTEMONE: Final = NativeBinding("systemone", validate=_systemone_binding)
NATIVE_ASYSTEMONE: Final = NativeBinding("asystemone", validate=_asystemone_binding)
