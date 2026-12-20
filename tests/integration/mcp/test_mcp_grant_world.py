import os
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from itertools import chain, product
from pathlib import Path
from threading import Event
from types import MappingProxyType
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, held
from integration._support.mcp_grant_plan import (
    FIXED_SEEDS,
    KEY_ALONE,
    ROUNDS,
    WITH_AGENT_AND_END_USER,
    Ask,
    random_plan,
)
from integration._support.mcp_grant_world import (
    PAIRS,
    SERVERS,
    GrantWorld,
    Level,
    Pair,
    Setting,
    grant_world,
)
from integration._support.process import OwnedState, owned_proxy

RUN_SEED: Final = int(os.environ.get("INTEGRATION_SEED", "0"))
CACHE_SECONDS: Final = 2


def _asked_once(world: GrantWorld, replica: Gateway, ask: Callable[[], Mapping[Pair, bool]]) -> int:
    earlier: Final = len(world.history()) - 1
    seen: Final = ask()
    meanwhile: Final = world.history()[earlier:]
    wrong: Final = {
        pair: answer for pair, answer in seen.items() if not any(answer in possible[pair] for possible in meanwhile)
    }
    assert not wrong, f"{replica.client.base_url} answered {wrong}\n{world}"
    return len(seen)


def _keep_asking(world: GrantWorld, replica: Gateway, ask: Callable[[], Mapping[Pair, bool]], stop: Event) -> int:
    return sum(_asked_once(world, replica, ask) for _ in iter(stop.is_set, True))


def _called(world: GrantWorld, replica: Gateway) -> Mapping[Pair, bool]:
    return {pair: world.called(replica, pair) for pair in PAIRS}


READS: Final[Mapping[Ask, Callable[[GrantWorld, Gateway], Mapping[Pair, bool]]]] = MappingProxyType(
    {"list": GrantWorld.listed, "call": _called}
)


@contextmanager
def _asked_throughout(
    world: GrantWorld, replicas: tuple[Gateway, ...], asks: tuple[Ask, ...], record: Callable[[str, object], None]
) -> Iterator[None]:
    stop: Final = Event()
    with ThreadPoolExecutor() as pool:
        watchers: Final = tuple(
            pool.submit(_keep_asking, world, replica, partial(READS[ask], world, replica), stop)
            for replica, ask in product(replicas, asks)
        )
        try:
            yield
        except Exception as failure:
            stop.set()
            for earlier in filter(None, (watcher.exception() for watcher in watchers)):
                failure.add_note(f"{type(earlier).__name__} before this: {earlier}")
            raise
        finally:
            stop.set()
        answered: Final = tuple(watcher.result() for watcher in watchers)
    record(f"answers checked in the {' and '.join(asks)} round", sum(answered))
    assert all(answered), answered


def _settled(world: GrantWorld, replicas: tuple[Gateway, ...], asks: tuple[Ask, ...]) -> None:
    expected: Final = world.final()
    for ask in dict.fromkeys((*asks, *READS)):
        held(
            lambda ask=ask: {str(replica.client.base_url): READS[ask](world, replica) for replica in replicas},
            lambda seen: all(answer == expected for answer in seen.values()),
            holding=2,
            seconds=15,
        )
    world.settle()


@pytest.fixture(scope="module")
def replicas(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, Gateway]]:
    """Two proxies that cache a permission for seconds, so any level can change at any time and still settle soon."""
    shared: Final = yaml.safe_load((Path(__file__).resolve().parents[1] / "proxy_config.yaml").read_text())
    directory: Final = tmp_path_factory.mktemp("grant-world")
    config: Final = directory / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {**shared, "general_settings": {**shared["general_settings"], "user_api_key_cache_ttl": CACHE_SECONDS}}
        )
    )
    start: Final = partial(
        owned_proxy,
        session_gateway,
        overrides={"DEFAULT_ACCESS_GROUP_CACHE_TTL": str(CACHE_SECONDS)},
        config=config,
        database_setup=(),
        state=OwnedState.SHARED_WITH_WORKER,
    )
    with start(directory=directory / "first") as first, start(directory=directory / "second") as second:
        yield first, second


@pytest.mark.parametrize(
    ("seed", "levels"),
    (
        *(pytest.param(fixed.seed, fixed.levels, id=f"{fixed.group}-{fixed.seed}") for fixed in FIXED_SEEDS),
        pytest.param(RUN_SEED, WITH_AGENT_AND_END_USER, id="agent-and-end-user-run-seed"),
        pytest.param(RUN_SEED, KEY_ALONE, id="key-alone-run-seed"),
    ),
)
def test_grant_changes_in_flight_give_only_old_or_new_answers_and_settle_the_same_on_both_replicas(
    replicas: tuple[Gateway, Gateway],
    seed: int,
    levels: tuple[Level, ...],
    record_property: Callable[[str, object], None],
) -> None:
    plan: Final = random_plan(seed, levels)
    record_property("seed", seed)
    record_property("grant changes", sum(map(len, chain.from_iterable(plan.rounds))))
    with grant_world(replicas[0], plan.start) as world:
        try:
            _settled(world, replicas, ("call",))
            for asks, bursts in zip(ROUNDS, plan.rounds, strict=True):
                with _asked_throughout(world, replicas, asks, record_property), ThreadPoolExecutor() as admins:
                    for burst in bursts:
                        tuple(
                            admins.map(
                                lambda step: world.change(step.level, step.setting, replicas[step.replica]), burst
                            )
                        )
                    _settled(world, replicas, asks)
        except Exception as failure:
            failure.add_note(f"seed {seed}\n{world}")
            raise


# Not covered: a change to an agent or an organization at the default cache lifetime.
@pytest.mark.parametrize("level", ("team", "key", "user", "end_user", "access_group"))
def test_a_grant_change_on_one_replica_reaches_the_other_before_the_cache_expires(
    gateway: Gateway, peer: Gateway, level: Level
) -> None:
    before: Final = Setting(frozenset({"a", "b"}), {"a": frozenset({"add"})})
    after: Final = Setting(frozenset({"b", "c"}), {"b": frozenset({"add"})})
    # A group adds servers, so a team holding all of them would hide its change.
    team: Final = {} if level == "access_group" else {"team": Setting(frozenset(SERVERS))}
    with grant_world(gateway, {**team, level: before}) as world:
        _settled(world, (gateway, peer), ("call",))
        old: Final = world.final()
        world.change(level, after, gateway)
        assert all(world.final()[pair] != old[pair] for pair in (("a", "add"), ("b", "multiply"), ("c", "add")))
        _settled(world, (gateway, peer), ("call",))
