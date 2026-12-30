from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
import yaml

WORKFLOWS: Final = Path(__file__).resolve().parents[2] / ".github" / "workflows"
SUPERSEDABLE: Final = ("test-unit.yml", "test-linting.yml", "test-merge-smoke.yml")
TOKEN: Final = re.compile(r"\s*(\|\||&&|==|\(|\)|'[^']*'|[A-Za-z_][A-Za-z0-9_.-]*)")


def tokenize(expression: str) -> tuple[str, ...]:
    tokens: list[str] = []
    position = 0
    while expression[position:].strip():
        match = TOKEN.match(expression, position)
        assert match is not None, f"unsupported expression syntax at {expression[position:]!r}"
        tokens.append(match.group(1))
        position = match.end()
    return tuple(tokens)


def lookup(path: str, context: Mapping[str, object]) -> object:
    value: object = context
    for part in path.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def truthy(value: object) -> bool:
    return value not in (None, False, "", 0)


def same(left: object, right: object) -> bool:
    if isinstance(left, str) and isinstance(right, str):
        return left.casefold() == right.casefold()
    return left == right


class Evaluator:
    def __init__(self, expression: str, context: Mapping[str, object]) -> None:
        self.tokens = tokenize(expression)
        self.index = 0
        self.context = context

    def peek(self) -> str | None:
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self) -> str:
        token = self.tokens[self.index]
        self.index += 1
        return token

    def evaluate(self) -> object:
        value = self.either()
        assert self.peek() is None, f"trailing tokens {self.tokens[self.index:]}"
        return value

    def either(self) -> object:
        value = self.both()
        while self.peek() == "||":
            self.take()
            right = self.both()
            value = value if truthy(value) else right
        return value

    def both(self) -> object:
        value = self.equals()
        while self.peek() == "&&":
            self.take()
            right = self.equals()
            value = right if truthy(value) else value
        return value

    def equals(self) -> object:
        value = self.atom()
        if self.peek() == "==":
            self.take()
            return same(value, self.atom())
        return value

    def atom(self) -> object:
        token = self.take()
        if token == "(":
            value = self.either()
            assert self.take() == ")"
            return value
        if token.startswith("'"):
            return token[1:-1]
        return lookup(token, self.context)


def render(template: object, context: Mapping[str, object]) -> object:
    assert isinstance(template, (str, bool)), template
    if isinstance(template, bool):
        return template
    whole = re.fullmatch(r"\$\{\{(.*)\}\}", template.strip())
    if whole is not None and "${{" not in whole.group(1):
        return Evaluator(whole.group(1), context).evaluate()
    return re.sub(
        r"\$\{\{(.*?)\}\}",
        lambda match: str(Evaluator(match.group(1), context).evaluate()),
        template,
    )


def concurrency(workflow: str, context: Mapping[str, object]) -> tuple[object, object]:
    document = yaml.safe_load((WORKFLOWS / workflow).read_text())
    block = document["concurrency"]
    named = {"github": {**context, "workflow": document["name"]}}
    return render(block["group"], named), render(block["cancel-in-progress"], named)


def push(ref: str, sha: str, run_id: str, run_attempt: str = "1") -> Mapping[str, object]:
    return {"event_name": "push", "ref": ref, "sha": sha, "run_id": run_id, "run_attempt": run_attempt, "event": {}}


def dispatch(ref: str, sha: str, run_id: str) -> Mapping[str, object]:
    return {"event_name": "workflow_dispatch", "ref": ref, "sha": sha, "run_id": run_id, "run_attempt": "1", "event": {}}


def pull_request(number: int, sha: str, run_id: str) -> Mapping[str, object]:
    return {
        "event_name": "pull_request",
        "ref": f"refs/pull/{number}/merge",
        "sha": sha,
        "run_id": run_id,
        "run_attempt": "1",
        "event": {"pull_request": {"number": number}},
    }


@pytest.mark.parametrize("workflow", SUPERSEDABLE)
def test_main_pushes_share_one_group_that_never_cancels_a_started_run(workflow: str) -> None:
    first = concurrency(workflow, push("refs/heads/main", "a" * 40, "101"))
    second = concurrency(workflow, push("refs/heads/main", "b" * 40, "102"))

    assert first == second
    assert first[1] is False
    assert "refs/heads/main" in str(first[0])


@pytest.mark.parametrize("workflow", SUPERSEDABLE)
def test_a_rerun_of_an_older_main_run_never_takes_the_waiting_runs_place(workflow: str) -> None:
    waiting = concurrency(workflow, push("refs/heads/main", "b" * 40, "102"))
    rerun = concurrency(workflow, push("refs/heads/main", "a" * 40, "101", run_attempt="2"))
    other_rerun = concurrency(workflow, push("refs/heads/main", "c" * 40, "103", run_attempt="2"))

    assert rerun[0] != waiting[0]
    assert rerun[0] != other_rerun[0]
    assert rerun[1] is False


@pytest.mark.parametrize("workflow", SUPERSEDABLE)
@pytest.mark.parametrize("ref", ["refs/heads/main", "refs/heads/rc/1.117.0", "refs/heads/stable/1.116.x", "refs/heads/lts/1.108.x"])
def test_dispatched_runs_keep_a_group_of_their_own(workflow: str, ref: str) -> None:
    main_group, _ = concurrency(workflow, push("refs/heads/main", "a" * 40, "101"))
    first = concurrency(workflow, dispatch(ref, "c" * 40, "201"))
    second = concurrency(workflow, dispatch(ref, "d" * 40, "202"))

    assert first[0] != second[0]
    assert main_group not in (first[0], second[0])
    assert first[1] is False


@pytest.mark.parametrize("workflow", SUPERSEDABLE)
@pytest.mark.parametrize("ref", ["refs/heads/rc/1.117.0", "refs/heads/stable/1.116.x", "refs/heads/lts/1.108.x", "refs/heads/litellm_scratch"])
def test_a_push_to_any_other_branch_is_never_grouped_with_main(workflow: str, ref: str) -> None:
    main_group, _ = concurrency(workflow, push("refs/heads/main", "a" * 40, "101"))
    first = concurrency(workflow, push(ref, "e" * 40, "301"))
    second = concurrency(workflow, push(ref, "f" * 40, "302"))

    assert first[0] != second[0]
    assert main_group not in (first[0], second[0])


@pytest.mark.parametrize("workflow", SUPERSEDABLE)
def test_pull_requests_still_cancel_their_own_older_runs_only(workflow: str) -> None:
    main_group, _ = concurrency(workflow, push("refs/heads/main", "a" * 40, "101"))
    older = concurrency(workflow, pull_request(61999, "1" * 40, "401"))
    newer = concurrency(workflow, pull_request(61999, "2" * 40, "402"))
    other = concurrency(workflow, pull_request(62000, "3" * 40, "403"))

    assert older == newer
    assert older[1] is True
    assert other[0] != older[0]
    assert main_group not in (older[0], other[0])
