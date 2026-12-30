from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
import yaml

WORKFLOWS: Final = Path(__file__).resolve().parents[2] / ".github" / "workflows"
SUPERSEDABLE: Final = ("test-unit.yml", "test-linting.yml", "test-merge-smoke.yml")
RELEASE_REFS: Final = ("refs/heads/rc/1.117.0", "refs/heads/stable/1.116.x", "refs/heads/lts/1.108.x")
TOKEN: Final = re.compile(r"\s*(\|\||&&|==|\(|\)|'[^']*'|[A-Za-z_][A-Za-z0-9_.-]*)")


def tokenize(expression: str, position: int = 0) -> tuple[str, ...]:
    if not expression[position:].strip():
        return ()
    match: Final = TOKEN.match(expression, position)
    assert match is not None, f"unsupported expression syntax at {expression[position:]!r}"
    return (match.group(1), *tokenize(expression, match.end()))


def lookup(parts: tuple[str, ...], value: object) -> object:
    if not parts:
        return value
    if not isinstance(value, Mapping):
        return None
    return lookup(parts[1:], value.get(parts[0]))


def truthy(value: object) -> bool:
    return value not in (None, False, "", 0)


def same(left: object, right: object) -> bool:
    if isinstance(left, str) and isinstance(right, str):
        return left.casefold() == right.casefold()
    return left == right


def parse_atom(tokens: tuple[str, ...], context: Mapping[str, object]) -> tuple[object, tuple[str, ...]]:
    token: Final = tokens[0]
    if token == "(":
        inner, rest = parse_either(tokens[1:], context)
        assert rest[:1] == (")",), f"unclosed group before {rest}"
        return inner, rest[1:]
    if token.startswith("'"):
        return token[1:-1], tokens[1:]
    return lookup(tuple(token.split(".")), context), tokens[1:]


def parse_equals(tokens: tuple[str, ...], context: Mapping[str, object]) -> tuple[object, tuple[str, ...]]:
    left, rest = parse_atom(tokens, context)
    if rest[:1] != ("==",):
        return left, rest
    right, after = parse_atom(rest[1:], context)
    return same(left, right), after


def both_tail(left: object, tokens: tuple[str, ...], context: Mapping[str, object]) -> tuple[object, tuple[str, ...]]:
    if tokens[:1] != ("&&",):
        return left, tokens
    right, rest = parse_equals(tokens[1:], context)
    return both_tail(right if truthy(left) else left, rest, context)


def either_tail(left: object, tokens: tuple[str, ...], context: Mapping[str, object]) -> tuple[object, tuple[str, ...]]:
    if tokens[:1] != ("||",):
        return left, tokens
    first, rest = parse_equals(tokens[1:], context)
    right, after = both_tail(first, rest, context)
    return either_tail(left if truthy(left) else right, after, context)


def parse_either(tokens: tuple[str, ...], context: Mapping[str, object]) -> tuple[object, tuple[str, ...]]:
    first, rest = parse_equals(tokens, context)
    left, after = both_tail(first, rest, context)
    return either_tail(left, after, context)


def evaluate(expression: str, context: Mapping[str, object]) -> object:
    value, rest = parse_either(tokenize(expression), context)
    assert not rest, f"trailing tokens {rest}"
    return value


def render(template: object, context: Mapping[str, object]) -> object:
    assert isinstance(template, (str, bool)), template
    if isinstance(template, bool):
        return template
    whole: Final = re.fullmatch(r"\$\{\{(.*)\}\}", template.strip())
    if whole is not None and "${{" not in whole.group(1):
        return evaluate(whole.group(1), context)
    return re.sub(r"\$\{\{(.*?)\}\}", lambda match: str(evaluate(match.group(1), context)), template)


def concurrency(workflow: str, context: Mapping[str, object]) -> tuple[object, object]:
    document: Final = yaml.safe_load((WORKFLOWS / workflow).read_text())
    block: Final = document["concurrency"]
    named: Final = {"github": {**context, "workflow": document["name"]}}
    return render(block["group"], named), render(block["cancel-in-progress"], named)


def run_context(event_name: str, ref: str, sha: str, run_id: str, run_attempt: str = "1") -> Mapping[str, object]:
    return {"event_name": event_name, "ref": ref, "sha": sha, "run_id": run_id, "run_attempt": run_attempt, "event": {}}


def push(ref: str, sha: str, run_id: str, run_attempt: str = "1") -> Mapping[str, object]:
    return run_context("push", ref, sha, run_id, run_attempt)


def dispatch(ref: str, sha: str, run_id: str) -> Mapping[str, object]:
    return run_context("workflow_dispatch", ref, sha, run_id)


def pull_request(number: int, sha: str, run_id: str) -> Mapping[str, object]:
    return {
        **run_context("pull_request", f"refs/pull/{number}/merge", sha, run_id),
        "event": {"pull_request": {"number": number}},
    }


@pytest.mark.parametrize("workflow", SUPERSEDABLE)
def test_main_pushes_share_one_group_that_never_cancels_a_started_run(workflow: str) -> None:
    first: Final = concurrency(workflow, push("refs/heads/main", "a" * 40, "101"))
    second: Final = concurrency(workflow, push("refs/heads/main", "b" * 40, "102"))

    assert first == second
    assert first[1] is False
    assert "refs/heads/main" in str(first[0])


@pytest.mark.parametrize("workflow", SUPERSEDABLE)
def test_a_rerun_of_an_older_main_run_never_takes_the_waiting_runs_place(workflow: str) -> None:
    waiting: Final = concurrency(workflow, push("refs/heads/main", "b" * 40, "102"))
    rerun: Final = concurrency(workflow, push("refs/heads/main", "a" * 40, "101", run_attempt="2"))
    other_rerun: Final = concurrency(workflow, push("refs/heads/main", "c" * 40, "103", run_attempt="2"))

    assert rerun[0] != waiting[0]
    assert rerun[0] != other_rerun[0]
    assert rerun[1] is False


@pytest.mark.parametrize("workflow", SUPERSEDABLE)
@pytest.mark.parametrize("ref", ("refs/heads/main", *RELEASE_REFS))
def test_dispatched_runs_keep_a_group_of_their_own(workflow: str, ref: str) -> None:
    main_group, _ = concurrency(workflow, push("refs/heads/main", "a" * 40, "101"))
    first: Final = concurrency(workflow, dispatch(ref, "c" * 40, "201"))
    second: Final = concurrency(workflow, dispatch(ref, "d" * 40, "202"))

    assert first[0] != second[0]
    assert main_group not in (first[0], second[0])
    assert first[1] is False


@pytest.mark.parametrize("workflow", SUPERSEDABLE)
@pytest.mark.parametrize("ref", (*RELEASE_REFS, "refs/heads/litellm_scratch"))
def test_a_push_to_any_other_branch_is_never_grouped_with_main(workflow: str, ref: str) -> None:
    main_group, _ = concurrency(workflow, push("refs/heads/main", "a" * 40, "101"))
    first: Final = concurrency(workflow, push(ref, "e" * 40, "301"))
    second: Final = concurrency(workflow, push(ref, "f" * 40, "302"))

    assert first[0] != second[0]
    assert main_group not in (first[0], second[0])


@pytest.mark.parametrize("workflow", SUPERSEDABLE)
def test_pull_requests_still_cancel_their_own_older_runs_only(workflow: str) -> None:
    main_group, _ = concurrency(workflow, push("refs/heads/main", "a" * 40, "101"))
    older: Final = concurrency(workflow, pull_request(61999, "1" * 40, "401"))
    newer: Final = concurrency(workflow, pull_request(61999, "2" * 40, "402"))
    other: Final = concurrency(workflow, pull_request(62000, "3" * 40, "403"))

    assert older == newer
    assert older[1] is True
    assert other[0] != older[0]
    assert main_group not in (older[0], other[0])
