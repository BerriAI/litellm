"""Hold a pull request that adds a model until its launch tests pass on the versions already released.

Released versions load the cost map from the default branch, so a new model reaches them as soon as it merges. When a
pull request adds a model or a provider route to tests/e2e/model_launch/launch_models.json, Buildkite runs its launch
tests on the pull request and on each open release line, and reports them together as one commit status. This waits
for that status and fails unless it is green. Every other pull request passes at once.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from itertools import chain
from typing import Final

LAUNCH_MODELS_PATH: Final = "tests/e2e/model_launch/launch_models.json"
STATUS_CONTEXT: Final = "buildkite/launch-tests"
BUILT_BRANCH_PREFIX: Final = "litellm_"
POLL_SECONDS: Final = 120
FAILED_STATES: Final = frozenset({"failure", "error"})


def added_launches(base: str, head: str) -> frozenset[tuple[str, str]]:
    return _launches(head) - _launches(base)


def _launches(launch_models: str) -> frozenset[tuple[str, str]]:
    models: Final = json.loads(launch_models)["models"] if launch_models else {}
    return frozenset(chain.from_iterable(_routes_of(model, routes) for model, routes in models.items()))


def _routes_of(model: str, routes: Sequence[str]) -> Iterator[tuple[str, str]]:
    return ((model, route) for route in routes)


def unbuilt_reason(head_ref: str, head_repo: str, repo: str) -> str | None:
    if head_repo == repo and head_ref.startswith(BUILT_BRANCH_PREFIX):
        return None
    return (
        f"Buildkite only runs launch tests for {BUILT_BRANCH_PREFIX}* branches of {repo}, so a maintainer has to "
        "reopen this pull request from one"
    )


def wait_for_status(
    read_state: Callable[[], str | None],
    *,
    timeout: float,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> str | None:
    deadline: Final = clock() + timeout
    while True:
        state = read_state()
        if state == "success":
            return None
        if state in FAILED_STATES:
            return (
                f"{STATUS_CONTEXT} failed, so this model breaks on a version users already run. Fix that version or "
                f"the model, then rerun this job once {STATUS_CONTEXT} is green"
            )
        if clock() >= deadline:
            return f"{STATUS_CONTEXT} did not finish in time. Rerun this job once it is green"
        sleep(POLL_SECONDS)


def github_state(repo: str, sha: str) -> str | None:
    result: Final = subprocess.run(
        ("gh", "api", f"repos/{repo}/commits/{sha}/status?per_page=100"), check=False, capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"could not read the commit statuses, retrying: {result.stderr.strip()}", flush=True)
        return None
    return next(
        (status["state"] for status in json.loads(result.stdout)["statuses"] if status["context"] == STATUS_CONTEXT),
        None,
    )


def _launch_list_at(revision: str) -> str:
    if not _git("ls-tree", "--name-only", revision, "--", LAUNCH_MODELS_PATH):
        return ""
    return _git("show", f"{revision}:{LAUNCH_MODELS_PATH}")


def _git(*args: str) -> str:
    return subprocess.run(("git", *args), check=True, capture_output=True, text=True).stdout


def main(argv: Sequence[str], *, read_state: Callable[[str, str], str | None] = github_state) -> int:
    parser: Final = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="merge base of the pull request")
    parser.add_argument("--head", required=True, help="head commit of the pull request")
    parser.add_argument("--head-ref", required=True, help="head branch name of the pull request")
    parser.add_argument("--head-repo", required=True, help="repository the head branch lives in")
    parser.add_argument("--repo", required=True, help="repository the pull request targets")
    parser.add_argument("--timeout-minutes", type=float, required=True)
    args: Final = parser.parse_args(argv)
    added: Final = added_launches(_launch_list_at(args.base), _launch_list_at(args.head))
    if not added:
        print("launch tests gate passed, this pull request adds no model to launch")
        return 0
    print(f"waiting for {STATUS_CONTEXT} on {', '.join(sorted(f'{m} ({r})' for m, r in added))}", flush=True)
    failure: Final = unbuilt_reason(args.head_ref, args.head_repo, args.repo) or wait_for_status(
        lambda: read_state(args.repo, args.head), timeout=args.timeout_minutes * 60
    )
    if failure is not None:
        print(f"launch tests gate failed: {failure}")
        return 1
    print("launch tests gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
