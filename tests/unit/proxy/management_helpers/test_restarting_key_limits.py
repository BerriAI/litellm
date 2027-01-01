from collections.abc import Mapping
from typing import Final

import pytest

from litellm.models.budget import LiteLLM_BudgetTable
from litellm.models.verification_token import LiteLLM_VerificationToken
from litellm.proxy.management_helpers.restarting_key_limits import key_has_limits_that_restart_when_regenerated


@pytest.mark.parametrize(
    "stored, restarts",
    [
        ({"budget_limits": [{"budget_duration": "1d", "max_budget": 10}]}, True),
        ({"tpd_limit": 1000}, True),
        ({"tpd_limit": 0}, True),
        ({"max_budget": 10}, True),
        ({"max_budget": 0, "budget_duration": "1d"}, True),
        ({"model_max_budget": {"model-a": {"budget_limit": 10, "time_period": "1d"}}}, True),
        ({"model_max_budget": {"model-a": {"max_budget": 10, "budget_duration": "1d"}}}, True),
        ({"model_max_budget": {"model-a": {"budget_limit": 0, "time_period": "1d"}}}, True),
        (
            {"model_max_budget": {"model-a": {"rpm_limit": 5}, "model-b": {"budget_limit": 1, "time_period": "1d"}}},
            True,
        ),
        ({"model_max_budget": {"model-a": {"budget_limit": 10}}}, False),
        ({"model_max_budget": {"model-a": {"budget_limit": -1, "time_period": "1d"}}}, False),
        ({"model_max_budget": {"model-a": {"max_budget": None, "time_period": "1d", "rpm_limit": 5}}}, False),
        ({"model_max_budget": {"model-a": {"rpm_limit": 5, "tpm_limit": 100}}}, False),
        ({"budget_duration": "1d", "rpm_limit": 5, "tpm_limit": 100}, False),
        ({"budget_limits": []}, False),
        ({}, False),
    ],
)
def test_limits_counted_against_the_old_key_restart(stored: Mapping[str, object], restarts: bool) -> None:
    key: Final = LiteLLM_VerificationToken.model_validate(stored)
    assert key_has_limits_that_restart_when_regenerated(key, None) is restarts


_DAILY: Final = {"budget_limit": 10, "time_period": "1d"}


@pytest.mark.parametrize(
    "own, linked, restarts",
    [
        ({}, {"model_max_budget": {"model-a": _DAILY}}, True),
        ({}, {"tpd_limit": 1000}, True),
        ({}, {"max_budget": 10}, True),
        ({"tpd_limit": 1000}, {"rpm_limit": 5}, True),
        ({"max_budget": 10}, {"rpm_limit": 5}, True),
        ({}, {"model_max_budget": {"model-a": {"rpm_limit": 5}}}, False),
        ({}, {"soft_budget": 5, "budget_duration": "1d", "tpm_limit": 100}, False),
        ({"model_max_budget": {"model-b": {"rpm_limit": 5}}}, {"model_max_budget": {"model-a": _DAILY}}, False),
    ],
    ids=[
        "linked_per_model_budget",
        "linked_daily_tokens",
        "linked_total_budget",
        "own_daily_tokens",
        "own_total_budget",
        "linked_per_model_rate_limit",
        "linked_soft_budget",
        "own_entries_replace_the_linked_ones",
    ],
)
def test_a_linked_budgets_limits_restart_when_they_apply_to_the_key(
    own: Mapping[str, object], linked: Mapping[str, object], restarts: bool
) -> None:
    key: Final = LiteLLM_VerificationToken.model_validate({"budget_id": "budget-1", **own})
    budget: Final = LiteLLM_BudgetTable.model_validate({"budget_id": "budget-1", **linked})
    assert key_has_limits_that_restart_when_regenerated(key, budget) is restarts
