from collections.abc import Coroutine
from typing import Final

from litellm.rust_bridge.decisions.dispatch import decisions_dispatch
from litellm.rust_bridge.decisions.entrypoints import NATIVE_ASYSTEMONE, NATIVE_SYSTEMONE
from litellm.rust_bridge.public_call import AsyncFlag, native_acall_hook, native_call_hook, signature
from litellm.systemone import main
from litellm.types.decisions import DecisionsResponse

__all__ = ("asystemone", "systemone")

_PYTHON_SYSTEMONE: Final = main.systemone  # noqa: TID251  # dispatch boundary owns this Python fallback
_PYTHON_ASYSTEMONE: Final = main.asystemone  # noqa: TID251  # dispatch boundary owns this Python fallback
_SYSTEMONE: Final = signature(_PYTHON_SYSTEMONE)
_FLAG: Final = AsyncFlag("asystemone", sync=_SYSTEMONE)
_DISPATCH: Final = decisions_dispatch(_SYSTEMONE)
_ADISPATCH: Final = decisions_dispatch(signature(_PYTHON_ASYSTEMONE))


def systemone(
    *args: object,
    **kwargs: object,  # kwargs-ok: preserve the public call shape
) -> DecisionsResponse | Coroutine[object, object, DecisionsResponse]:
    if _FLAG.requested(kwargs):
        return asystemone(**_FLAG.keywords(args, kwargs))
    return _DISPATCH.run(
        args,
        _FLAG.dropped(kwargs),
        python=_PYTHON_SYSTEMONE,
        binding=NATIVE_SYSTEMONE,
        native=native_call_hook,
    )


async def asystemone(*args: object, **kwargs: object) -> DecisionsResponse:  # kwargs-ok: preserve the public call shape
    return await _ADISPATCH.arun(
        args,
        _FLAG.dropped(kwargs),
        python=_PYTHON_ASYSTEMONE,
        binding=NATIVE_ASYSTEMONE,
        native=native_acall_hook,
    )


systemone.__doc__ = _PYTHON_SYSTEMONE.__doc__
systemone.__wrapped__ = _PYTHON_SYSTEMONE  # pyright: ignore[reportFunctionMemberAccess]  # inspect.signature follows __wrapped__ to the legacy signature
asystemone.__doc__ = _PYTHON_ASYSTEMONE.__doc__
asystemone.__wrapped__ = _PYTHON_ASYSTEMONE  # pyright: ignore[reportFunctionMemberAccess]  # inspect.signature follows __wrapped__ to the legacy signature
