import pytest

from tests.unit.proxy.spend_counters_ledger_twin import force_ledger_windows, ledger_scenarios
from tests.unit.proxy.spend_tracking import test_native_budgets as scenarios

globals().update(ledger_scenarios(scenarios))


@pytest.fixture(autouse=True)
def ledger_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    force_ledger_windows(monkeypatch)
    monkeypatch.setitem(proxy_server.general_settings, "apply_user_budget_to_team_keys", True)
