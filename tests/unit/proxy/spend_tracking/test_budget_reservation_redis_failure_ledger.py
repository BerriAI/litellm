from typing import Final

import pytest

from litellm.caching import DualCache
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.redis.stores.connection import RedisStores, connect
from litellm.redis.stores.spend_counters import SpendCounterStore
from litellm.rust_bridge._rust import RedisStoreError
from tests.unit.proxy.spend_counters_ledger_twin import force_ledger_windows, ledger_scenarios
from tests.unit.proxy.spend_tracking import test_budget_reservation_redis_failure as scenarios
from tests.unit.proxy.spend_tracking.native_budgets_replica import native_reservation, refused_redis_client

# The Rust step keeps a failed charge in memory where the Python step drops the counter, so this scenario is
# redefined below under a name that says so
_PYTHON_ONLY_SCENARIOS: Final = frozenset({"test_direct_increment_runs_when_reservation_reconcile_hits_redis_failure"})

globals().update(ledger_scenarios(scenarios, lambda name: name not in _PYTHON_ONLY_SCENARIOS))


@pytest.fixture(autouse=True)
def ledger_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    force_ledger_windows(monkeypatch)


@pytest.mark.asyncio
async def test_a_charge_redis_refuses_replaces_its_hold_in_memory_and_reports_the_failure(
    monkeypatch: pytest.MonkeyPatch,
    native_budgets_on: None,
) -> None:
    counter_key: Final = "spend:key:hashed_test_token"
    spend: Final = SpendCounterStore(connect(None).spend_counters())
    spend.set_local(counter_key, 0.0)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", DualCache())
    monkeypatch.setattr(proxy_server, "spend_counter_store", spend)
    budget_reservation: Final = await native_reservation(
        spend,
        UserAPIKeyAuth(token="hashed_test_token"),
        [{"counter_key": counter_key, "entity_type": "Key", "entity_id": "hashed_test_token"}],
        0.5,
    )
    spend.attach_redis(RedisStores(refused_redis_client()))

    with pytest.raises(RedisStoreError, match="transport"):
        await proxy_server.increment_spend_counters(
            token="hashed_test_token",
            team_id=None,
            user_id=None,
            response_cost=1.0,
            budget_reservation=budget_reservation,
        )

    assert spend.get_local(counter_key) == pytest.approx(1.0), "the 0.5 hold became the 1.0 the call cost"
