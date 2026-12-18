import pytest

from litellm.proxy.spend_tracking import experimental_cost_features


def test_a_hosted_secret_manager_is_asked_for_a_flag_once_per_refresh_window(monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[str] = []

    def read_from_manager(name: str, default: bool) -> bool:
        reads.append(name)
        return True

    experimental_cost_features._enabled_in_secret_manager.cache_clear()
    monkeypatch.setattr(experimental_cost_features, "secret_manager_would_be_consulted", lambda name: True)
    monkeypatch.setattr(experimental_cost_features, "get_secret_bool", read_from_manager)
    monkeypatch.setattr(experimental_cost_features, "monotonic", lambda: 120.0)

    answers = [experimental_cost_features.spend_reconciliation_flag_enabled() for _ in range(3)]
    monkeypatch.setattr(experimental_cost_features, "monotonic", lambda: 181.0)
    answers.append(experimental_cost_features.spend_reconciliation_flag_enabled())
    experimental_cost_features._enabled_in_secret_manager.cache_clear()

    assert (answers, reads) == ([True] * 4, [experimental_cost_features.SPEND_RECONCILIATION_ENV_VAR] * 2)
