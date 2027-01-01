from collections.abc import Mapping
from typing import Final, Protocol

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.hooks.model_max_budget_limiter import is_spend_capped_budget_entry


class LinkedBudgetLimits(Protocol):
    @property
    def max_budget(self) -> float | None: ...

    @property
    def tpd_limit(self) -> int | None: ...

    @property
    def model_max_budget(self) -> object: ...


class KeyLimits(LinkedBudgetLimits, Protocol):
    @property
    def budget_limits(self) -> object: ...


def key_has_limits_that_restart_when_regenerated(key: KeyLimits, linked_budget: LinkedBudgetLimits | None) -> bool:
    linked_models: Final = as_str_mapping(linked_budget.model_max_budget) if linked_budget is not None else None
    per_model: Final[Mapping[str, object]] = as_str_mapping(key.model_max_budget) or linked_models or {}
    sources: Final = (key,) if linked_budget is None else (key, linked_budget)
    return (
        bool(key.budget_limits)
        or any(source.max_budget is not None or source.tpd_limit is not None for source in sources)
        or any(is_spend_capped_budget_entry(entry) for entry in per_model.values())
    )
