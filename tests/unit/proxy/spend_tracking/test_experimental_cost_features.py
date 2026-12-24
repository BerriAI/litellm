from typing import Final
from unittest.mock import Mock, call

import pytest

from litellm.proxy.spend_tracking import experimental_cost_features


def test_a_hosted_secret_manager_is_asked_for_a_flag_once_per_refresh_window(monkeypatch: pytest.MonkeyPatch) -> None:
    manager: Final = Mock(return_value=True)

    experimental_cost_features._enabled_in_secret_manager.cache_clear()
    monkeypatch.setattr(experimental_cost_features, "secret_manager_would_be_consulted", lambda name: True)
    monkeypatch.setattr(experimental_cost_features, "get_secret_bool", manager)
    monkeypatch.setattr(experimental_cost_features, "monotonic", lambda: 120.0)

    within_one_window: Final = tuple(experimental_cost_features.spend_reconciliation_flag_enabled() for _ in range(3))
    monkeypatch.setattr(experimental_cost_features, "monotonic", lambda: 181.0)
    in_the_next_window: Final = experimental_cost_features.spend_reconciliation_flag_enabled()
    experimental_cost_features._enabled_in_secret_manager.cache_clear()

    assert (within_one_window, in_the_next_window, manager.call_args_list) == (
        (True, True, True),
        True,
        [call(experimental_cost_features.SPEND_RECONCILIATION_ENV_VAR, False)] * 2,
    )
