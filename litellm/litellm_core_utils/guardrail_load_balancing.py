import sys
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import groupby
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.router import GuardrailTypedDict

GUARDRAIL_PICKS_KEY: Final = "_litellm_guardrail_picks"


@dataclass(slots=True)
class GuardrailPicks:
    positions: dict[str, int] = field(default_factory=dict)  # mutable-ok: set once per shared name

    def remember(self, name: str, position: int) -> None:
        self.positions[name] = position


def guardrail_names_listed_apart(guardrails: Iterable["GuardrailTypedDict"]) -> frozenset[str]:
    running: Final = (guardrail["guardrail_name"] for guardrail in guardrails if guardrail.get("callback") is not None)
    runs: Final = Counter(name for name, _run in groupby(running))
    return frozenset(name for name, count in runs.items() if count > 1)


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
