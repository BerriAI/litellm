"""Random grant changes for one caller, drawn from a seed, and whether they would notice a level being ignored."""

from collections.abc import Iterable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass
from itertools import accumulate, chain, pairwise
from random import Random
from typing import Final, Literal, TypeAlias

from integration._support.mcp_grant_world import (
    LEVELS,
    PAIRS,
    SERVERS,
    TOOLS,
    Level,
    Setting,
    allowed_tools,
    answers,
    reached_servers,
)

WITH_AGENT_AND_END_USER: Final[tuple[Level, ...]] = ("team", "key", "user", "end_user", "agent", "access_group")
KEY_ALONE: Final[tuple[Level, ...]] = ("team", "key", "user", "access_group")
Ask: TypeAlias = Literal["list", "call"]
ROUNDS: Final[tuple[tuple[Ask, ...], ...]] = (("call",), ("list",), ("list", "call"))


@dataclass(frozen=True, slots=True)
class FixedSeed:
    group: str
    levels: tuple[Level, ...]
    seed: int


FIXED_SEEDS: Final = (
    FixedSeed("agent-and-end-user", WITH_AGENT_AND_END_USER, 58),
    FixedSeed("agent-and-end-user", WITH_AGENT_AND_END_USER, 80),
    FixedSeed("key-alone", KEY_ALONE, 979),
    FixedSeed("org", LEVELS, 168),
    FixedSeed("org", LEVELS, 219),
)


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


def settles_on(plan: Plan) -> tuple[Mapping[Level, Setting], ...]:
    """Every level's setting at the start and after each round."""

    def after(settings: Mapping[Level, Setting], bursts: tuple[tuple[Step, ...], ...]) -> Mapping[Level, Setting]:
        return {**settings, **{step.level: step.setting for step in chain.from_iterable(bursts)}}

    start: Final = {level: plan.start.get(level, Setting()) for level in LEVELS}
    return tuple(accumulate(plan.rounds, after, initial=start))


def _every_round_matters(plan: Plan) -> bool:
    """Each round changes some answer, and the caller is allowed something and refused something after it."""
    seen: Final = tuple(
        answers({level: (setting,) for level, setting in settings.items()}) for settings in settles_on(plan)
    )
    return all(before != after and len(frozenset(after.values())) == 2 for before, after in pairwise(seen))


def random_plan(seed: int, levels: tuple[Level, ...]) -> Plan:
    rng: Final = Random(seed)
    return next(plan for plan in iter(lambda: _drawn(rng, levels), None) if _every_round_matters(plan))


def notices(mix: Mapping[Level, Setting], level: Level, part: Literal["servers", "tools"]) -> bool:
    """Whether some answer for ``mix`` would change if the gateway ignored the servers, or the tools, of one level."""
    served: Final = reached_servers({**mix, level: Setting()} if part == "servers" else mix)
    limits: Final = {**mix, level: Setting(mix[level].named)} if part == "tools" else mix

    def allowed(server: str, tool: str) -> bool:
        limit: Final = allowed_tools(limits, server)
        return server in served and (limit is None or tool in limit)

    right: Final = answers({name: (setting,) for name, setting in mix.items()})
    return any(right[pair] != {allowed(*pair)} for pair in PAIRS)
