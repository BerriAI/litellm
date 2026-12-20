import os
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import accumulate, chain, pairwise, product
from pathlib import Path
from random import Random
from threading import Event
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import pytest
import yaml
from integration._support.client import Gateway, held
from integration._support.mcp_grant_world import (
    LEVELS,
    PAIRS,
    SERVERS,
    TOOLS,
    GrantWorld,
    Level,
    Pair,
    Setting,
    answers,
    grant_world,
    notices,
)
from integration._support.process import OwnedState, owned_proxy

WITH_AGENT_AND_END_USER: Final[tuple[Level, ...]] = ("team", "key", "user", "end_user", "agent", "access_group")
KEY_ALONE: Final[tuple[Level, ...]] = ("team", "key", "user", "access_group")
FIXED_SEEDS: Final[tuple[tuple[str, tuple[Level, ...], tuple[int, ...]], ...]] = (
    ("agent-and-end-user", WITH_AGENT_AND_END_USER, (58, 80)),
    ("key-alone", KEY_ALONE, (979,)),
    ("org", LEVELS, (168, 219)),
)
RUN_SEED: Final = int(os.environ.get("INTEGRATION_SEED", "0"))

Ask: TypeAlias = Literal["list", "call"]
ROUNDS: Final[tuple[tuple[Ask, ...], ...]] = (("call",), ("list",), ("list", "call"))
CACHE_SECONDS: Final = 2


@dataclass(frozen=True, slots=True)
class Step:
    level: Level
    setting: Setting
    replica: int


@dataclass(frozen=True, slots=True)
class Plan:
    """A round is two bursts sent back to back, and a burst is changes to two levels sent at the same time."""

    start: Mapping[Level, Setting]
    rounds: tuple[tuple[tuple[Step, ...], ...], ...]


def _setting(rng: Random, level: Level, grantable: frozenset[str]) -> Setting:
    if rng.random() < 0.2:
        return Setting()
    servers: Final = grantable & {server for server in SERVERS if rng.random() < 0.75}
    tools: Final = {
        server: frozenset(tool for tool in TOOLS if rng.random() < 0.6) for server in SERVERS if rng.random() < 0.3
    }
    nameable: Final = servers if level == "access_group" else grantable
    return Setting(servers, {server: allowed for server, allowed in tools.items() if server in nameable})


def _grantable(level: Level, live: Mapping[Level, tuple[Setting, ...]]) -> frozenset[str]:
    """The admin API lets a key name a server only if its team names it or the key already does."""
    if level != "key":
        return frozenset(SERVERS)
    held_by_key: Final = live["key"][-1].named if "key" in live else frozenset[str]()
    return frozenset.intersection(*(team.named for team in live["team"])) | held_by_key


def _start(rng: Random, levels: tuple[Level, ...]) -> Mapping[Level, Setting]:
    start: Final[MutableMapping[Level, Setting]] = {}  # mutable-ok: a key setting depends on the team setting
    for level in levels:
        start[level] = _setting(rng, level, _grantable(level, {name: (setting,) for name, setting in start.items()}))
    return start


def _bursts(rng: Random, current: Mapping[Level, Setting]) -> Iterator[tuple[Step, ...]]:
    live: Final = {level: (setting,) for level, setting in current.items()}

    def step(level: Level) -> Step:
        setting: Final = _setting(rng, level, _grantable(level, live))
        live[level] = (*live[level], setting)
        return Step(level, setting, rng.randrange(2))

    def burst(levels: Iterable[Level]) -> tuple[Step, ...]:
        return tuple(step(level) for level in sorted(levels, key=LEVELS.index))

    yield burst(rng.sample(tuple(current), 2))
    yield burst(rng.sample(tuple(current), 2))


def _drawn(rng: Random, levels: tuple[Level, ...]) -> Plan:
    start: Final = _start(rng, levels)

    current: Final = dict(start)

    def drawn_round() -> tuple[tuple[Step, ...], ...]:
        bursts: Final = tuple(_bursts(rng, current))
        current.update({step.level: step.setting for step in chain.from_iterable(bursts)})
        return bursts

    return Plan(start, tuple(drawn_round() for _ in ROUNDS))


def _settles_on(plan: Plan) -> tuple[Mapping[Level, Setting], ...]:
    """Every level's setting at the start and after each round."""

    def after(settings: Mapping[Level, Setting], bursts: tuple[tuple[Step, ...], ...]) -> Mapping[Level, Setting]:
        return {**settings, **{step.level: step.setting for step in chain.from_iterable(bursts)}}

    start: Final = {level: plan.start.get(level, Setting()) for level in LEVELS}
    return tuple(accumulate(plan.rounds, after, initial=start))


def _every_round_matters(plan: Plan) -> bool:
    """Each round changes some answer, and the caller is allowed something and refused something after it."""
    seen: Final = tuple(
        answers({level: (setting,) for level, setting in settings.items()}) for settings in _settles_on(plan)
    )
    return all(before != after and len(frozenset(after.values())) == 2 for before, after in pairwise(seen))


def _plan(seed: int, levels: tuple[Level, ...]) -> Plan:
    rng: Final = Random(seed)
    return next(plan for plan in iter(lambda: _drawn(rng, levels), None) if _every_round_matters(plan))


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
    ("levels", "seeds"), [pytest.param(levels, seeds, id=name) for name, levels, seeds in FIXED_SEEDS]
)
def test_the_fixed_seeds_notice_the_servers_or_the_tools_of_any_one_level_being_ignored(
    levels: tuple[Level, ...], seeds: tuple[int, ...]
) -> None:
    settled: Final = tuple(chain.from_iterable(_settles_on(_plan(seed, levels)) for seed in seeds))
    unnoticed: Final = tuple(
        (level, part)
        for level, part in product(levels, ("servers", "tools"))
        if not any(notices(mix, level, part) for mix in settled)
    )
    assert not unnoticed, unnoticed


@pytest.mark.parametrize(
    ("seed", "levels"),
    (
        *(pytest.param(seed, levels, id=f"{name}-{seed}") for name, levels, seeds in FIXED_SEEDS for seed in seeds),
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
    plan: Final = _plan(seed, levels)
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
