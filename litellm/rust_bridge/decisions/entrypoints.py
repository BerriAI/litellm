from __future__ import annotations

from collections.abc import Awaitable
from typing import Final, Generic, Protocol, TypeAlias, TypeVar, cast

from litellm.rust_bridge import execution
from litellm.rust_bridge.bindings import NativeBinding
from litellm.rust_bridge.public_call import NativeCall
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse

ResponseT_co = TypeVar("ResponseT_co", covariant=True)
DecisionsResult: TypeAlias = OpenAIDecisionResponse | DecisionsResponse


class NativeDecisions(Protocol, Generic[ResponseT_co]):
    def __call__(self, request: NativeCall) -> ResponseT_co: ...


class NativeAdecisions(Protocol, Generic[ResponseT_co]):
    def __call__(self, request: NativeCall) -> Awaitable[ResponseT_co]: ...


def _synchronous(value: object) -> NativeDecisions[DecisionsResponse] | None:
    if not callable(value):
        return None
    return cast(  # cast-ok: the execution adapter returns the route's result
        "NativeDecisions[DecisionsResponse]", execution.synchronous(value)
    )


def _asynchronous(value: object) -> NativeAdecisions[DecisionsResponse] | None:
    if not callable(value):
        return None
    return cast(  # cast-ok: the execution adapter returns the route's result
        "NativeAdecisions[DecisionsResponse]", execution.asynchronous(value)
    )


NATIVE_DECISIONS: Final[NativeBinding[NativeDecisions[DecisionsResult]]] = NativeBinding(
    "decisions", validate=_synchronous
)
NATIVE_ADECISIONS: Final[NativeBinding[NativeAdecisions[DecisionsResult]]] = NativeBinding(
    "adecisions", validate=_asynchronous
)
NATIVE_SYSTEMONE: Final = NativeBinding("systemone", validate=_synchronous)
NATIVE_ASYSTEMONE: Final = NativeBinding("asystemone", validate=_asynchronous)
