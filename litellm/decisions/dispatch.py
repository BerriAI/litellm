import warnings
from collections.abc import Coroutine, Mapping
from typing import Final, TypeAlias

from litellm.decisions import main
from litellm.rust_bridge.decisions.dispatch import decisions_dispatch
from litellm.rust_bridge.decisions.entrypoints import NATIVE_ADECISIONS, NATIVE_DECISIONS
from litellm.rust_bridge.public_call import AsyncFlag, native_acall_hook, native_call_hook, signature
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse

__all__ = ("adecisions", "decisions")

DecisionsResult: TypeAlias = OpenAIDecisionResponse | DecisionsResponse

_PYTHON_DECISIONS: Final = main.decisions  # noqa: TID251  # dispatch boundary owns this Python fallback
_PYTHON_ADECISIONS: Final = main.adecisions  # noqa: TID251  # dispatch boundary owns this Python fallback
_DECISIONS: Final = signature(_PYTHON_DECISIONS)
_FLAG: Final = AsyncFlag("adecisions", sync=_DECISIONS)
_DISPATCH: Final = decisions_dispatch(_DECISIONS)
_ADISPATCH: Final = decisions_dispatch(signature(_PYTHON_ADECISIONS))


def _warn_of_state(kwargs: Mapping[str, object]) -> None:
    if "state" in kwargs:
        warnings.warn(
            "litellm.decisions(state=...) is deprecated, call litellm.systemone for the System One request format",
            UserWarning,
            stacklevel=3,
        )


def decisions(
    *args: object,
    **kwargs: object,  # kwargs-ok: preserve the public call shape
) -> DecisionsResult | Coroutine[object, object, DecisionsResult]:
    if _FLAG.requested(kwargs):
        return adecisions(**_FLAG.keywords(args, kwargs))
    _warn_of_state(kwargs)
    return _DISPATCH.run(
        args,
        _FLAG.dropped(kwargs),
        python=_PYTHON_DECISIONS,
        binding=NATIVE_DECISIONS,
        native=native_call_hook,
    )


async def adecisions(*args: object, **kwargs: object) -> DecisionsResult:  # kwargs-ok: preserve the public call shape
    _warn_of_state(kwargs)
    return await _ADISPATCH.arun(
        args,
        _FLAG.dropped(kwargs),
        python=_PYTHON_ADECISIONS,
        binding=NATIVE_ADECISIONS,
        native=native_acall_hook,
    )


decisions.__doc__ = _PYTHON_DECISIONS.__doc__
decisions.__wrapped__ = _PYTHON_DECISIONS  # pyright: ignore[reportFunctionMemberAccess]  # inspect.signature follows __wrapped__ to the legacy signature
adecisions.__doc__ = _PYTHON_ADECISIONS.__doc__
adecisions.__wrapped__ = _PYTHON_ADECISIONS  # pyright: ignore[reportFunctionMemberAccess]  # inspect.signature follows __wrapped__ to the legacy signature
