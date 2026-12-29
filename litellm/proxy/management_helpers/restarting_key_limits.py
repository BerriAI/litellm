from collections.abc import Mapping
from typing import Final, Protocol

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.hooks.model_max_budget_limiter import is_spend_capped_budget_entry


class LinkedBudgetLimits(Protocol):
    @property
    def tpd_limit(self) -> int | None: ...

    @property
    def model_max_budget(self) -> object: ...


class KeyLimits(LinkedBudgetLimits, Protocol):
    @property
    def budget_limits(self) -> object: ...


def key_has_limits_that_restart_when_regenerated(key: KeyLimits, linked_budget: LinkedBudgetLimits | None) -> bool:
    linked_models: Final = as_str_mapping(linked_budget.model_max_budget) if linked_budget is not None else None
    linked_tpd_limit: Final = linked_budget.tpd_limit if linked_budget is not None else None
    per_model: Final[Mapping[str, object]] = as_str_mapping(key.model_max_budget) or linked_models or {}
    return (
        bool(key.budget_limits)
        or key.tpd_limit is not None
        or linked_tpd_limit is not None
        or any(is_spend_capped_budget_entry(entry) for entry in per_model.values())
    )
