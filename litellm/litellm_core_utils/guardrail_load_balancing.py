import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail

GUARDRAIL_PICKS_KEY: Final = "_litellm_guardrail_picks"


@dataclass(slots=True)
class GuardrailPicks:
    positions: dict[str, int] = field(default_factory=dict)  # mutable-ok: set once per shared name

    def remember(self, name: str, position: int) -> None:
        self.positions[name] = position


def proxy_load_balanced_callbacks(
    callbacks: Iterable[object],
    eligible: Callable[["CustomGuardrail"], bool],
    picks: GuardrailPicks,
    *,
    eligible_only: bool = False,
) -> tuple[object, ...]:
    proxy_server: Final = sys.modules.get("litellm.proxy.proxy_server")
    if proxy_server is None or not hasattr(proxy_server, "llm_router"):
        return tuple(callbacks)
    try:
        from litellm.proxy.utils import load_balanced_callbacks
    except ImportError:
        return tuple(callbacks)

    return load_balanced_callbacks(tuple(callbacks), eligible, eligible_only=eligible_only, picks=picks)
