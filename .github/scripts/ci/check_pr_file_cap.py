#!/usr/bin/env python3
"""Fail an outside contributor's PR that changes more files than a reviewer can check in one pass.

Reads the `pull_request` event at the given path. A PR passes when its author is a member or
collaborator, when its branch lives in this repository (only people with write access can push one), when
a maintainer has added the override label, or when it changes at most MAX_CHANGED_FILES files.

Usage
-----
    python3 check_pr_file_cap.py
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from dataclasses import dataclass
from typing import Final

MAX_CHANGED_FILES: Final = 20
OVERRIDE_LABEL: Final = "allow-large-pr"
TRUSTED_ASSOCIATIONS: Final = frozenset(("OWNER", "MEMBER", "COLLABORATOR"))


@dataclass(frozen=True, slots=True)
class PullRequest:
    changed_files: int
    author_association: str
    head_repository: str | None
    labels: frozenset[str]

    @classmethod
    def from_event(cls, event: dict[str, object]) -> PullRequest:
        raw: Final = event["pull_request"]
        assert isinstance(raw, dict)
        head_repo: Final = (raw.get("head") or {}).get("repo") or {}
        changed_files: Final = raw["changed_files"]
        assert isinstance(changed_files, int)
        return cls(
            changed_files=changed_files,
            author_association=str(raw.get("author_association") or ""),
            head_repository=head_repo.get("full_name"),
            labels=frozenset(str(label["name"]) for label in raw.get("labels") or ()),
        )


def rejection(pull_request: PullRequest, repository: str) -> str | None:
    if (
        pull_request.author_association in TRUSTED_ASSOCIATIONS
        or pull_request.head_repository == repository
        or OVERRIDE_LABEL in pull_request.labels
        or pull_request.changed_files <= MAX_CHANGED_FILES
    ):
        return None
    return (
        f"This PR changes {pull_request.changed_files} files. Pull requests from outside contributors are capped "
        f"at {MAX_CHANGED_FILES} changed files so a reviewer can check every one. Please split it into smaller "
        f"PRs, or ask a maintainer to add the '{OVERRIDE_LABEL}' label if it cannot be split."
    )


def main(event_path: pathlib.Path, repository: str) -> int:
    event: Final = json.loads(event_path.read_text(encoding="utf-8"))
    message: Final = rejection(PullRequest.from_event(event), repository)
    if message is None:
        sys.stdout.write("PR is within the file cap or exempt from it\n")
        return 0
    sys.stdout.write(f"::error::{message}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(pathlib.Path(os.environ["GITHUB_EVENT_PATH"]), os.environ["GITHUB_REPOSITORY"]))
