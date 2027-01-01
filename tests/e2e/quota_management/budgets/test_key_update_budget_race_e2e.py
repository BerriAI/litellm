"""Live e2e: a budget added to a live key through /key/update is enforced across the proxy's workers.

Regression for #26672. A key with no budget that is already under traffic is cached on every worker.
``update_key_fn`` commits the new `max_budget` and evicts the key object everywhere, but a refill that
read the pre-update row (a miss in the middle of a request) used to write that stale, budget-less object
back with a fresh TTL, so the key kept serving at 40-2000x its cap on multi-worker deployments. The fix
takes a cache lease before the row read and refuses the write once the eviction voids it, so a refill can
never resurrect the pre-update object.

The control key is created with the same tiny cap, so it proves budgets are enforced at all on this
deployment: if only the control key blocks, the update path is the only thing keeping the update key
alive. Both keys get the same sustained parallel traffic; the update lands mid-burst, while a missed
refill could be in flight.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Thread

import pytest
from budget_client import BudgetClient, is_budget_block
from e2e_config import unique_marker
from e2e_http import StreamingResponse, require_successful_call
from e2e_metadata import Domain, Mode, Provider, Subject, meta
from lifecycle import ResourceManager
from models import KeyUpdateBody

pytestmark = pytest.mark.e2e

MODEL = "claude-haiku-4-5"
TINY_CAP = 3e-6
BURST = 8


def _chat(client: BudgetClient, key: str) -> StreamingResponse:
    return client.chat(key, MODEL, f"live update {unique_marker()}", max_tokens=16)


def _burst(client: BudgetClient, key: str, count: int) -> None:
    barrier = Barrier(min(count, BURST))

    def one(_: int) -> StreamingResponse:
        barrier.wait()
        return _chat(client, key)

    with ThreadPoolExecutor(max_workers=min(count, BURST)) as pool:
        list(pool.map(one, range(count)))


def _key_update_while_bursting(client: BudgetClient, key: str, body: KeyUpdateBody) -> None:
    """Fire a burst and land the /key/update while it is in flight.

    The update lands while requests may be mid-refill (a miss that read the pre-update row is the
    #26672 resurrection window), so the fix's lease is exercised: the eviction must void the refill's
    lease and the stale row must not be written back."""
    started = Event()

    def _run() -> None:
        barrier = Barrier(BURST)

        def one(_: int) -> StreamingResponse:
            started.set()
            barrier.wait()
            return _chat(client, key)

        with ThreadPoolExecutor(max_workers=BURST) as pool:
            list(pool.map(one, range(BURST)))

    runner = Thread(target=_run, daemon=True)
    runner.start()
    started.wait(20)
    client.proxy.update_key(body)
    # Wait for the in-flight burst to finish, so its results are consumed before teardown.
    runner.join(30)


def _assert_blocks_after(client: BudgetClient, key: str, cap: float) -> None:
    """Drive calls until one is refused for being over budget; fail if none is within the window.

    A non-budget failure is a hard fail, never a skip: if the deployment can't even enforce a
    control key's budget, the test cannot tell the update path apart from a broken budget check."""
    for _ in range(40):
        result = _chat(client, key)
        if is_budget_block(result):
            return
        require_successful_call(result)
        time.sleep(1)
    pytest.fail(
        f"key never hit its {cap} budget; budget enforcement is broken on this deployment "
        f"or the update-path bypass is serving the key indefinitely"
    )


@pytest.mark.covers("quota_management.budget.key.update_enforced_across_workers")
@meta(
    Subject(
        domain=Domain.SPEND_BUDGETS,
        providers=(Provider.ANTHROPIC,),
        models=(MODEL,),
        mode=Mode.NONSTREAM,
    )
)
def test_budget_added_to_a_live_key_through_key_update_blocks(client: BudgetClient, resources: ResourceManager) -> None:
    control_key = client.generate_key(max_budget=TINY_CAP, models=[MODEL])
    resources.defer(lambda: client.delete_key(control_key))
    # Primed before the update so every worker can hold the pre-budget object (the state the
    # #26672 race refill would resurrect).
    update_key = client.generate_key(models=[MODEL])
    resources.defer(lambda: client.delete_key(update_key))
    _burst(client, update_key, BURST)
    _burst(client, control_key, BURST)

    # The control key, capped from birth, blocks before anything else can be examined.
    _assert_blocks_after(client, control_key, TINY_CAP)

    # Land the update while a burst is in flight so a refill reading the pre-update row can race it.
    _key_update_while_bursting(
        client,
        update_key,
        KeyUpdateBody(key=update_key, max_budget=TINY_CAP),
    )

    # The update key must now block at its new cap, exactly like the control key.
    _assert_blocks_after(client, update_key, TINY_CAP)
