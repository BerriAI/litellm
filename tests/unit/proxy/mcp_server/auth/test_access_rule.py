from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, fields
from types import ModuleType
from typing import Final

import pytest

from litellm.proxy.mcp_server.auth import access_rule
from litellm.proxy.mcp_server.auth.access_rule import ServerGrants, reachable_servers
from tests.unit.proxy.mcp_server.auth.last_release.record import SERVERS, Baseline
from tests.unit.proxy.mcp_server.auth.rule_prover import (
    among,
    changed,
    counterexample,
    describe,
    rule_from,
    unsupported_syntax,
)

SOURCE: Final = inspect.getsource(access_rule)


@dataclass(frozen=True, slots=True)
class Fact:
    """``holds`` is true for every caller. ``broken`` edits the rule into one this fact must catch."""

    name: str
    grants: type
    holds: Callable[[ModuleType, object, str], bool]
    broken: tuple[str, str]


def _servers(name: str, holds: Callable[[ServerGrants, str, bool, bool], bool], broken: tuple[str, str]) -> Fact:
    """A fact over one server: ``holds(grants, server, reached, limited)``."""

    def claim(rule: ModuleType, g: ServerGrants, server: str) -> bool:
        if g.org_unreadable and g.org:
            return True
        servers, limited = rule.reachable_servers(g)
        return holds(g, server, among(server, servers), limited)

    return Fact(name, ServerGrants, claim, broken)


def _server_limit(level: str, broken: tuple[str, str]) -> Fact:
    return _servers(
        f"{level} is a limit",
        lambda g, s, reached, limited: not (limit := getattr(g, level)) or ((not reached or s in limit) and limited),
        broken,
    )


_LEVELS: Final = "(grants.end_user, grants.agent, grants.caller_team, grants.caller_user, grants.user)"

_NARROWING: Final = ("end_user", "agent", "caller_team", "caller_user", "user", "org")

_NOT_READ_YET: Final = {
    field.name: field.default
    for field in fields(ServerGrants)
    if field.name.startswith(("agent", "caller", "org")) or field.name == "user"
}

SERVER_FACTS: Final = (
    _servers(
        "a caller that opted out reaches nothing",
        lambda g, s, reached, limited: not g.opted_out or (not reached and limited),
        ("return grants.opted_out or (", "return ("),
    ),
    _servers(
        "an end user with no list reaches nothing when a list is required",
        lambda g, s, reached, limited: not g.end_user_must_declare or bool(g.end_user) or (not reached and limited),
        ("grants.end_user_must_declare and not grants.end_user", "False"),
    ),
    *(
        _server_limit(level, (_LEVELS, _LEVELS.replace(f"grants.{level}", "NO_SERVERS", 1)))
        for level in ("agent", "caller_team", "caller_user", "user")
    ),
    _server_limit("end_user", (_LEVELS, _LEVELS.replace("grants.end_user,", "NO_SERVERS,"))),
    _server_limit("org", ("within & grants.org if", "within if")),
    _servers(
        "a declared agent group is a limit, even when it is empty",
        lambda g, s, reached, limited: (
            not g.agent_groups_declared or ((not reached or s in g.agent_groups) and limited)
        ),
        ("if grants.agent_groups_declared else", "if grants.agent_groups else"),
    ),
    _servers(
        "a key and a team that both name servers give only the overlap, plus the key's groups",
        lambda g, s, reached, limited: (
            not (g.key and g.team) or not reached or s in g.groups or (s in g.key and s in g.team)
        ),
        ("(grants.key & grants.team)", "(grants.key | grants.team)"),
    ),
    _servers(
        "a key that must name its own servers inherits none from its team",
        lambda g, s, reached, limited: (
            not (g.key_must_declare and not g.keyless and g.team and not g.key) or not reached or s in g.groups
        ),
        ("if grants.key_must_declare and not grants.keyless:", "if False:"),
    ),
    _servers(
        "every server comes from some grant",
        lambda g, s, reached, limited: not reached or s in g.key or s in g.team or s in g.groups or s in g.org,
        ("return grants.key | grants.groups", "return grants.key | grants.groups | grants.user"),
    ),
    _servers(
        "an org's list never grants a server to a caller without a key",
        lambda g, s, reached, limited: not (g.keyless and reached) or s in g.key or s in g.team or s in g.groups,
        ("if limited or grants.keyless else", "if limited else"),
    ),
    _servers(
        "a caller without a key reaches nothing while its org cannot be read",
        lambda g, s, reached, limited: not (g.keyless and g.org_unreadable) or not reached,
        ("(NO_SERVERS if grants.keyless else within)", "within"),
    ),
    _servers(
        "a server the key or its groups name is reached when every level that names servers allows it",
        lambda g, s, reached, limited: (
            reached
            or not (s in g.groups or (s in g.key and (not g.team or s in g.team)))
            or g.opted_out
            or (g.end_user_must_declare and not g.end_user)
            or (g.keyless and g.org_unreadable)
            or (g.agent_groups_declared and s not in g.agent_groups)
            or any((named := getattr(g, level)) and s not in named for level in _NARROWING)
        ),
        ("return grants.key | grants.groups", "return grants.groups"),
    ),
    Fact(
        "an org that cannot be read takes nothing from a key",
        ServerGrants,
        lambda rule, g, s: (
            g.keyless
            or not g.org_unreadable
            or bool(g.org)
            or among(s, rule.reachable_servers(g)[0])
            == among(s, rule.reachable_servers(changed(g, org_unreadable=False))[0])
        ),
        ("(NO_SERVERS if grants.keyless else within)", "NO_SERVERS"),
    ),
    Fact(
        "once settled, nothing read later changes the answer",
        ServerGrants,
        lambda rule, g, s: (
            not rule.settled(changed(g, **_NOT_READ_YET))
            or (not among(s, (answer := rule.reachable_servers(g))[0]) and answer[1])
        ),
        ("and not grants.end_user)", "and not grants.user)"),
    ),
)


FACTS: Final = SERVER_FACTS


@pytest.mark.parametrize("fact", FACTS, ids=lambda fact: fact.name)
def test_fact_holds_for_every_caller(fact: Fact) -> None:
    found: Final = counterexample(lambda g, item: fact.holds(access_rule, g, item), fact.grants)
    assert found is None, f"{fact.name!r} is false {describe(*found)}"


@pytest.mark.parametrize("fact", FACTS, ids=lambda fact: fact.name)
def test_fact_catches_its_broken_rule(fact: Fact) -> None:
    broken: Final = rule_from(SOURCE, fact.broken)
    assert counterexample(lambda g, item: fact.holds(broken, g, item), fact.grants) is not None


def _same(new: object, old: object, item: str) -> bool:
    if isinstance(new, tuple) and isinstance(old, tuple):
        return len(new) == len(old) and all(_same(*pair, item) for pair in zip(new, old, strict=True))
    if new is None or old is None or isinstance(new, bool):
        return new is old
    return among(item, new) == among(item, old)


@pytest.mark.parametrize(
    ("rule", "baseline", "grants"),
    [
        pytest.param(reachable_servers, SERVERS, ServerGrants, id="servers"),
    ],
)
def test_rule_answers_like_the_last_release_unless_declared(
    rule: Callable[[object], object], baseline: Baseline[object, object], grants: type
) -> None:
    found: Final = counterexample(lambda g, item: _same(rule(g), baseline.expected(g), item), grants)
    assert found is None, (
        f"{describe(*found)} the last release answered {baseline.expected(found[0])} "
        f"and this code answers {rule(found[0])}. Declare it in last_release/record.py if it is intended"
    )
    overlap: Final = counterexample(lambda g, _: baseline.declared_once(g), grants)
    assert overlap is None, f"two declarations in last_release/record.py cover {describe(*overlap)}"


def test_rule_uses_only_python_the_prover_follows() -> None:
    assert unsupported_syntax(SOURCE) == ()
