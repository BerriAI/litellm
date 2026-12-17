from __future__ import annotations

from collections.abc import Mapping

from litellm.proxy.agent_endpoints.agent_revision import (
    FrozenJsonValue,
    ManagedAgentSnapshot,
)
from litellm.proxy.agent_endpoints.revision_policy import (
    is_protected,
)


def _retained(old: FrozenJsonValue, new: FrozenJsonValue, protected: bool = False) -> bool:
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        return any(_retained(old[k], new[k], protected or is_protected(k)) for k in old.keys() & new.keys())
    if isinstance(old, tuple) and isinstance(new, tuple):
        return any(_retained(a, b, protected) for a, b in zip(old, new, strict=False))
    return protected and old is not None and old == new


def retained_secrets(live: ManagedAgentSnapshot | None, new: ManagedAgentSnapshot) -> bool:
    return live is not None and (
        _retained(live.static_headers, new.static_headers, True)
        or _retained(live.litellm_params, new.litellm_params)
        or _retained(live.agent_card_params, new.agent_card_params)
        or bool(set(map(str.lower, live.extra_headers or ())).intersection(map(str.lower, new.extra_headers or ())))
    )
