from __future__ import annotations

import inspect
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import pytest

from litellm.proxy.mcp_server.auth import access_rule
from litellm.proxy.mcp_server.auth.access_rule import ServerGrants, ToolSources, reachable_servers
from tests.unit.proxy.mcp_server.auth import rule_prover
from tests.unit.proxy.mcp_server.auth.last_release.record import Baseline, Declared
from tests.unit.proxy.mcp_server.auth.rule_prover import (
    CouldNotCheck,
    among,
    changed,
    counterexample,
    describe,
    rule_from,
    unsupported_syntax,
)

SOURCE: Final = inspect.getsource(access_rule)


@dataclass(frozen=True, slots=True)
class Lists:
    one: frozenset[str] = frozenset()
    two: frozenset[str] = frozenset()
    maybe: frozenset[str] | None = None
    flag: bool = False


def test_a_list_can_hold_other_items_but_not_this_one() -> None:
    found: Final = counterexample(lambda g, item: not g.one or item in g.one, Lists)
    assert found is not None
    grants, item = found
    assert grants.one and item not in grants.one


@pytest.mark.parametrize(
    "claim",
    [
        pytest.param(lambda g, item: not (g.one and g.two) or bool(g.one & g.two), id="two-lists-need-not-overlap"),
        pytest.param(lambda g, item: g.maybe is None or bool(g.maybe), id="a-stated-list-can-be-empty"),
        pytest.param(lambda g, item: "*" not in g.one or item in g.one, id="a-constant-is-not-the-item"),
        pytest.param(lambda g, item: "*" not in g.one or item not in g.one, id="the-item-can-be-the-constant"),
        pytest.param(lambda g, item: "a" not in g.one or "b" in g.one, id="two-constants-differ"),
        pytest.param(lambda g, item: item not in g.one or "this" in g.one, id="a-constant-named-this"),
        pytest.param(lambda g, item: not g.flag, id="a-flag-can-be-set"),
        pytest.param(lambda g, item: bool(g.one | frozenset()), id="a-union-with-nothing-can-be-empty"),
        pytest.param(lambda g, item: among(item, frozenset()), id="nothing-is-in-the-empty-set"),
        pytest.param(lambda g, item: not isinstance(g.one, frozenset), id="a-list-is-a-set"),
        pytest.param(lambda g, item: not isinstance(item, str), id="the-item-is-a-string"),
    ],
)
def test_a_false_claim_is_refuted_with_real_sets(claim: Callable[[Lists, str], bool]) -> None:
    found: Final = counterexample(claim, Lists)
    assert found is not None
    assert claim(*found) is False


@pytest.mark.parametrize(
    "claim",
    [
        pytest.param(lambda g, item: item not in g.one or bool(g.one), id="a-member-makes-a-list-non-empty"),
        pytest.param(lambda g, item: bool(g.one & g.two) or not (item in g.one and item in g.two), id="empty-overlap"),
        pytest.param(lambda g, item: (item in (g.one | g.two)) == (item in g.one or item in g.two), id="union"),
        pytest.param(
            lambda g, item: (
                (item in g.one.union(g.two)) == (item in g.one or item in g.two)
                and (item in g.one.intersection(g.two)) == (item in g.one and item in g.two)
                and (item in g.one.intersection()) == (item in g.one)
            ),
            id="methods",
        ),
        pytest.param(lambda g, item: not (g.flag and not g.flag), id="a-flag-keeps-its-value"),
        pytest.param(lambda g, item: g.maybe is None or (g.maybe is not None), id="a-missing-list-stays-missing"),
    ],
)
def test_a_true_claim_is_proved(claim: Callable[[Lists, str], bool]) -> None:
    assert counterexample(claim, Lists) is None


@pytest.mark.parametrize(
    "broken",
    [None, ("named[0].union(", "named[0].intersection("), ("MCP_ALL_TOOLS_WILDCARD in sources.direct", "False")],
)
def test_the_prover_agrees_with_trying_every_small_input(broken: tuple[str, str] | None) -> None:
    rule: Final = rule_from(SOURCE, *([broken] if broken else []))
    sizes: Final = (itertools.combinations(("*", "a", "b"), size) for size in range(4))
    lists: Final = (None, *map(frozenset, itertools.chain.from_iterable(sizes)))

    def claim(g: ToolSources, tool: str) -> bool:
        new, old = rule.level_tools(g), access_rule.level_tools(g)
        return new is old if new is None or old is None else among(tool, new) == among(tool, old)

    tried: Final = all(
        claim(ToolSources(*sources), tool) for *sources, tool in itertools.product(lists, lists, lists, ("*", "a", "b"))
    )
    assert (counterexample(claim, ToolSources) is None) is tried is (broken is None)


@pytest.mark.parametrize(
    "claim",
    [
        pytest.param(lambda g, item: all(i for i in g.one), id="loop"),
        pytest.param(lambda g, item: len(g.one) > 0, id="len"),
        pytest.param(lambda g, item: g.one == g.two, id="equality"),
        pytest.param(lambda g, item: g.one <= g.two, id="subset"),
        pytest.param(lambda g, item: bool(g.one - g.two), id="difference"),
        pytest.param(lambda g, item: g.one in (g.two,), id="identity-through-a-tuple"),
        pytest.param(lambda g, item: bool({g.one}), id="hash"),
        pytest.param(lambda g, item: bool(g.one & frozenset({"a"})), id="a-literal-list"),
        pytest.param(lambda g, item: g.one.issubset(g.two), id="method"),
        pytest.param(lambda g, item: g.one, id="an-answer-that-is-not-a-bool"),
        pytest.param(lambda g, item: item != "*", id="the-item-is-not-a-written-out-value"),
        pytest.param(lambda g, item: item not in ("a", "b"), id="the-item-is-not-in-a-tuple"),
        pytest.param(lambda g, item: item not in frozenset({"a"}), id="the-item-is-not-in-a-written-out-set"),
        pytest.param(lambda g, item: not among(item, frozenset({"a"})), id="an-answer-holds-a-written-out-value"),
        pytest.param(lambda g, item: len(item) == 4, id="the-item-has-a-length"),
        pytest.param(lambda g, item: bool(item), id="the-item-is-not-empty"),
        pytest.param(lambda g, item: not item.startswith("a"), id="the-item-has-a-prefix"),
        pytest.param(lambda g, item: g != Lists(), id="the-grants-are-not-the-defaults"),
    ],
)
def test_what_the_prover_cannot_follow_fails_as_not_checked(claim: Callable[[Lists, str], bool]) -> None:
    with pytest.raises(CouldNotCheck, match="could not check"):
        counterexample(claim, Lists)


@pytest.mark.parametrize("limit", ["MAX_PATHS", "_SOLVER_STEPS"])
def test_running_out_of_budget_is_not_a_proof(monkeypatch: pytest.MonkeyPatch, limit: str) -> None:
    monkeypatch.setattr(rule_prover, limit, 1)
    with pytest.raises(CouldNotCheck, match="could not check"):
        counterexample(lambda g, item: item not in (g.one & g.two) or (item in g.one and item in g.two), Lists)


@pytest.mark.parametrize(
    ("line", "found"),
    [
        ("for x in grants.key: pass", "For"),
        ("while grants.key: pass", "While"),
        ("global seen", "Global"),
        ("return len(grants.key)", "a call to len"),
        ("return grants.key == grants.team", "Eq"),
        ("return grants.key is grants.team", "`is` with something other than None"),
        ("return grants.key.difference(grants.team)", "a call to grants.key.difference"),
        ("import os", "`import os`"),
        ("return {x for x in grants.key}", "SetComp"),
        ("return lambda: grants.key", "Lambda"),
        ("rule.seen = grants.key", "an assignment to rule.seen"),
    ],
)
def test_python_outside_the_supported_part_is_named(line: str, found: str) -> None:
    assert any(found in problem for problem in unsupported_syntax(f"def rule(grants):\n    {line}\n"))


def test_a_broken_rule_that_no_longer_applies_says_so() -> None:
    with pytest.raises(AssertionError, match="no longer applies"):
        rule_from(SOURCE, ("text that is not in the rule", ""))


def test_changing_one_field_leaves_the_others() -> None:
    assert changed(Lists(one=frozenset({"a"}), flag=True), flag=False) == Lists(one=frozenset({"a"}))
    unchanged: Final = counterexample(lambda g, item: (item in changed(g, flag=True).one) == (item in g.one), Lists)
    assert unchanged is None
    assert counterexample(lambda g, item: changed(g, flag=True).flag, Lists) is None


def test_changing_a_field_the_grants_do_not_have_is_an_error() -> None:
    with pytest.raises(TypeError, match="flagg"):
        counterexample(lambda g, item: changed(g, flagg=True).flag, Lists)


@pytest.mark.parametrize(
    "broken",
    [
        ("        return NO_SERVERS, True\n", '        return frozenset(("github",)), True\n'),
        ("(NO_SERVERS if grants.keyless else within)", '(frozenset(("github",)) if grants.keyless else within)'),
        ("NO_SERVERS: Final[Servers] = frozenset()", 'NO_SERVERS: Final[Servers] = frozenset(("github",))'),
    ],
    ids=["opted-out", "org-unreadable", "the-constant"],
)
def test_a_rule_that_answers_with_a_written_out_server_is_not_proved(broken: tuple[str, str]) -> None:
    rule: Final = rule_from(SOURCE, broken)
    with pytest.raises(CouldNotCheck, match="could not check"):
        counterexample(lambda g, s: among(s, rule.reachable_servers(g)[0]) or True, ServerGrants)


def test_a_counterexample_reads_as_a_setup() -> None:
    assert describe(Lists(one=frozenset({"b", "a"}), flag=True), "a") == (
        "asking about 'a' with {'one': ['a', 'b'], 'flag': True}"
    )


def test_a_changed_answer_passes_only_when_it_is_declared() -> None:
    """The new rule ignores agent groups. That is refused, then accepted once the record says so."""
    new: Final = rule_from(
        SOURCE, ("(*named, grants.agent_groups) if grants.agent_groups_declared else named", "named")
    )

    def same(baseline: Baseline[ServerGrants, tuple[frozenset[str], bool]]) -> bool:
        return (
            counterexample(
                lambda g, s: (
                    (answer := new.reachable_servers(g))[1] is (expected := baseline.expected(g))[1]
                    and among(s, answer[0]) == among(s, expected[0])
                ),
                ServerGrants,
            )
            is None
        )

    ignored: Final = Declared[ServerGrants, tuple[frozenset[str], bool]](
        reason="agent groups no longer limit",
        when=lambda g: g.agent_groups_declared,
        now=lambda g, released: released(changed(g, agent_groups_declared=False)),
    )
    assert not same(Baseline(reachable_servers))
    assert same(Baseline(reachable_servers, (ignored,)))
    assert counterexample(lambda g, _: Baseline(reachable_servers, (ignored, ignored)).declared_once(g), ServerGrants)
