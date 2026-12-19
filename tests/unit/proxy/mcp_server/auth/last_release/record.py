"""What the last release answered, and what main has changed on purpose since.

1.114.2 has no ``access_rule.py`` yet, so its copy here is the rule as first extracted from main's resolver. Only the
rule is compared: how the resolver answers when a read fails is not, and that changed after 1.114.2.

After a minor release, one commit updates ``VERSION``, copies that release's ``access_rule.py`` here, updates the wheel
hash and the ``--exclude-newer`` date in ``test-integration.yml``, and drops the entries that shipped, here and in
``tests/integration/mcp/last_release.py``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Generic, TypeVar

from litellm.proxy.mcp_server.auth.access_rule import (
    KeyToolSources,
    ServerGrants,
    Servers,
    ToolGrants,
    Tools,
    ToolSources,
)
from tests.unit.proxy.mcp_server.auth.last_release import access_rule as released

VERSION: Final = "1.114.2"

Grants = TypeVar("Grants")
Answer = TypeVar("Answer")


@dataclass(frozen=True, slots=True)
class Declared(Generic[Grants, Answer]):
    """``when`` says which callers are affected, ``now`` what they get, given the last release's rule."""

    reason: str
    when: Callable[[Grants], bool]
    now: Callable[[Grants, Callable[[Grants], Answer]], Answer]


@dataclass(frozen=True, slots=True)
class Baseline(Generic[Grants, Answer]):
    released: Callable[[Grants], Answer]
    declared: tuple[Declared[Grants, Answer], ...] = ()

    def expected(self, grants: Grants) -> Answer:
        change: Final = next((entry for entry in self.declared if entry.when(grants)), None)
        return self.released(grants) if change is None else change.now(grants, self.released)

    def declared_once(self, grants: Grants) -> bool:
        return sum(change.when(grants) for change in self.declared) <= 1


SERVERS: Final[Baseline[ServerGrants, tuple[Servers, bool]]] = Baseline(released.reachable_servers)
TOOLS: Final[Baseline[ToolGrants, Tools]] = Baseline(released.reachable_tools)
KEY_TOOLS: Final[Baseline[KeyToolSources, Tools]] = Baseline(released.key_tools)
LEVEL_TOOLS: Final[Baseline[ToolSources, Tools]] = Baseline(released.level_tools)
