import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import groupby, takewhile
from types import MappingProxyType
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


def guardrail_pool_type(guardrail: "GuardrailTypedDict") -> str:
    kind: Final = guardrail["litellm_params"]["guardrail"]
    return "custom code" if "." in kind else kind


def guardrail_types_by_name(guardrails: Iterable["GuardrailTypedDict"]) -> Mapping[str, tuple[str, ...]]:
    kinds: Final = frozenset(
        (guardrail["guardrail_name"], guardrail_pool_type(guardrail))
        for guardrail in guardrails
        if guardrail.get("callback") is not None
    )
    names: Final = sorted({name for name, _kind in kinds})
    return MappingProxyType(
        {name: tuple(sorted(kind for kind_name, kind in kinds if kind_name == name)) for name in names}
    )


def guardrail_names_mixing_types(guardrails: Iterable["GuardrailTypedDict"]) -> frozenset[str]:
    return frozenset(name for name, kinds in guardrail_types_by_name(guardrails).items() if name and len(kinds) > 1)


LITELLM_PACKAGES: Final = frozenset({"litellm", "litellm_enterprise"})


def custom_code_overrides_hook_without_its_check(member: "CustomGuardrail", hook_name: str, check_name: str) -> bool:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.integrations.custom_logger import subclass_overrides_hook

    cls: Final = type(member)
    below_base: Final = takewhile(lambda klass: klass is not CustomGuardrail, cls.__mro__)
    hook_owner: Final = next((klass for klass in below_base if hook_name in vars(klass)), None)
    return (
        hook_owner is not None
        and hook_owner.__module__.partition(".")[0] not in LITELLM_PACKAGES
        and not subclass_overrides_hook(cls, check_name, CustomGuardrail)
    )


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
