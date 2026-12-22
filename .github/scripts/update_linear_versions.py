#!/usr/bin/env python3
"""Move a Linear team's supported versions forward after rc/X.Y.0 is cut.

Supported versions are the newest four plus the one whose label is described as "LTS". The issue template gets one
sub-issue per supported version, open issues gain the new version, and dropped versions nobody started are canceled.

Safe to rerun: every step only fills in what is missing. Issue contents never reach the log, because it is public.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from http.client import HTTPException
from typing import Any, Final

LINEAR_URL: Final = "https://api.linear.app/graphql"
GITHUB_URL: Final = "https://api.github.com"
RECENT_VERSIONS: Final = 4
MAIN: Final = "main"
CLOSED: Final = ("completed", "canceled", "duplicate")
UNSTARTED: Final = ("triage", "backlog", "unstarted")
NO_REPLY: Final = (OSError, HTTPException, ValueError)

Json = dict[str, Any]
Version = tuple[int, int]
Http = Callable[[str, Mapping[str, str], Json | None], Json]

SETUP_QUERY: Final = """query Setup($template: String!) { template(id: $template) { templateData team { id
  states(first: 50) { nodes { id type position } }
  labels(first: 250, filter: { parent: { name: { eq: "Version" } } }) {
    nodes { id name description color parent { id } } } } } }"""
ISSUES_QUERY: Final = """query Issues($team: ID!, $closed: [String!], $labels: [ID!], $after: String) {
  issues(first: 50, after: $after, filter: { team: { id: { eq: $team } }, labels: { some: { id: { in: $labels } } },
      parent: { team: { id: { eq: $team } }, state: { type: { nin: $closed } } } }) {
    pageInfo { hasNextPage endCursor }
    nodes { id state { type } labels(first: 20) { nodes { id } }
      attachments(first: 20) { pageInfo { hasNextPage } nodes { url } }
      parent { id assignee { id } cycle { id } } } } }"""
CREATE_LABEL: Final = """mutation Label($input: IssueLabelCreateInput!) {
  issueLabelCreate(input: $input) { issueLabel { id } } }"""
UPDATE_TEMPLATE: Final = """mutation Template($id: String!, $data: JSON!) {
  templateUpdate(id: $id, input: { templateData: $data }) { success } }"""
STATE_QUERY: Final = "query State($id: String!) { issue(id: $id) { state { type } } }"
CREATE_ISSUE: Final = "mutation Issue($input: IssueCreateInput!) { issueCreate(input: $input) { success } }"
CANCEL_ISSUE: Final = """mutation Cancel($id: String!, $state: String!) {
  issueUpdate(id: $id, input: { stateId: $state }) { success } }"""


@dataclass(frozen=True, slots=True)
class Failure:
    """Why a step stopped, in words that are safe for a public log."""

    message: str


def first_failure(results: Iterable[object]) -> Failure | None:
    return next((result for result in results if isinstance(result, Failure)), None)


def parse_version(name: str) -> Version | None:
    match: Final = re.fullmatch(r"(\d+)\.(\d+)(?:\.0)?", name)
    return (int(match[1]), int(match[2])) if match else None


def supported_versions(known: set[Version], lts: set[Version]) -> list[Version]:
    return sorted({*sorted(known - lts)[-RECENT_VERSIONS:], *lts}, reverse=True)


def http_json(url: str, headers: Mapping[str, str], body: Json | None) -> Json:
    data: Final = None if body is None else json.dumps(body).encode()
    request: Final = urllib.request.Request(url, data, {"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


@dataclass(frozen=True, slots=True)
class Linear:
    http: Http
    key: str

    def run(self, query: str, **variables: object) -> Json | Failure:
        step: Final = query.split("(")[0]
        try:
            reply: Final = self.http(LINEAR_URL, {"Authorization": self.key}, {"query": query, "variables": variables})
        except urllib.error.HTTPError as error:
            return Failure(f"Linear refused '{step}' with HTTP {error.code}")
        except NO_REPLY:
            return Failure(f"Linear could not be reached or its reply was cut short for '{step}'")
        if reply.get("errors"):
            codes: Final = {str((error.get("extensions") or {}).get("code")) for error in reply["errors"]}
            return Failure(f"Linear rejected '{step}': {', '.join(sorted(codes))}")
        if any(isinstance(result, dict) and result.get("success") is False for result in reply["data"].values()):
            return Failure(f"Linear did not apply '{step}'")
        return reply["data"]


@dataclass(frozen=True, slots=True)
class GitHub:
    http: Http
    token: str
    repository: str

    def _get(self, path: str) -> Json | Failure | None:
        """None when GitHub has no such thing."""
        headers: Final = {"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json"}
        try:
            return self.http(f"{GITHUB_URL}/repos/{self.repository}/{path}", headers, None)
        except urllib.error.HTTPError as error:
            return None if error.code == 404 else Failure(f"GitHub refused a lookup with HTTP {error.code}")
        except NO_REPLY:
            return Failure("GitHub could not be reached or its reply was cut short")

    def has_branch(self, branch: str) -> bool | Failure:
        found: Final = self._get(f"git/ref/heads/{branch}")
        return found if isinstance(found, Failure) else found is not None

    def contains_pull_request(self, branch: str, url: str) -> bool | Failure:
        """False whenever the answer isn't a clear yes, so that an unclear fix still gets a sub-issue."""
        pattern: Final = rf"https://github\.com/{re.escape(self.repository)}/pull/(\d+)"
        match: Final = re.match(pattern, url, re.IGNORECASE)
        pull: Final = self._get(f"pulls/{match[1]}") if match else None
        if isinstance(pull, Failure):
            return pull
        if pull is None or not pull["merged"] or pull["base"]["ref"] != MAIN:
            return False
        compared: Final = self._get(f"compare/{pull['merge_commit_sha']}...{branch}")
        if isinstance(compared, Failure):
            return compared
        return compared is not None and compared["status"] in ("ahead", "identical")


def name_of(version: Version) -> str:
    return "{}.{}".format(*version)


@dataclass(frozen=True, slots=True)
class Board:
    """The team's version labels and states, as they were read at the start of the run."""

    team: str
    main_label: str
    group: str
    color: str
    labels: Mapping[str, Version]
    lts: frozenset[Version]
    states: Mapping[str, str]

    @classmethod
    def from_team(cls, team: Json) -> Board | Failure:
        nodes: Final[list[Json]] = team["labels"]["nodes"]
        main_label: Final = next((label for label in nodes if label["name"] == MAIN), None)
        labels: Final = {label["id"]: version for label in nodes if (version := parse_version(label["name"]))}
        lts: Final = frozenset(labels[n["id"]] for n in nodes if n["id"] in labels and n["description"] == "LTS")
        if main_label is None or not lts:
            return Failure("The Version labels need one called main and one described as LTS")
        states: Final = sorted(team["states"]["nodes"], key=lambda state: state["position"], reverse=True)
        by_type: Final = {state["type"]: state["id"] for state in states}
        return cls(team["id"], main_label["id"], main_label["parent"]["id"], main_label["color"], labels, lts, by_type)

    def versions_on(self, issue: Json) -> set[Version]:
        return {self.labels[label["id"]] for label in issue["labels"]["nodes"] if label["id"] in self.labels}


def row_version(row: Json, labels: Mapping[str, Version]) -> Version | None:
    return next((labels[label] for label in row.get("labelIds") or () if label in labels), None)


def updated_template(data: Json, board: Board, versions: list[Version]) -> Json | Failure:
    children: Final[list[Json]] = data.get("children") or []
    backports: Final = [row for row in children if row_version(row, board.labels)]
    if not backports:
        return Failure("The template has no sub-issue with a version label, so its layout may have changed")
    ids: Final = {version: label for label, version in board.labels.items()}
    newest: Final = max(backports, key=lambda row: row_version(row, board.labels) or (0, 0))

    def new_row(version: Version) -> Json:
        name: Final = name_of(version)
        kept: Final = [label for label in newest["labelIds"] if label not in board.labels]
        fresh: Final = {"title": f"Backport to {name}", "labelIds": [ids[version], *kept]}
        return {**newest, **fresh, "localId": f"backport-{name}"}

    def rows_for(version: Version) -> list[Json]:
        return [row for row in backports if row_version(row, board.labels) == version] or [new_row(version)]

    others: Final = [row for row in children if row_version(row, board.labels) is None]
    return {**data, "children": [*others, *itertools.chain.from_iterable(map(rows_for, versions))]}


def version_issues(linear: Linear, board: Board, after: str | None = None) -> tuple[Json, ...] | Failure:
    """The version sub-issues of every open issue."""
    labels: Final = [*board.labels, board.main_label]
    found: Final = linear.run(ISSUES_QUERY, team=board.team, closed=CLOSED, labels=labels, after=after)
    if isinstance(found, Failure):
        return found
    page: Final = found["issues"]
    more: Final = page["pageInfo"]["hasNextPage"]
    rest: Final = version_issues(linear, board, page["pageInfo"]["endCursor"]) if more else ()
    return rest if isinstance(rest, Failure) else (*page["nodes"], *rest)


def needs_backport(siblings: tuple[Json, ...], board: Board, github: GitHub, branch: str) -> bool | Failure:
    """True unless every main sub-issue shows that the branch never had the bug or already has the fix."""

    def settled(main_issue: Json) -> bool | Failure:
        if main_issue["state"]["type"] != "completed":
            return main_issue["state"]["type"] == "canceled"
        links: Final = main_issue["attachments"]
        urls: Final = [link["url"] for link in links["nodes"] if "/pull/" in link["url"]]
        if not urls or links["pageInfo"]["hasNextPage"]:
            return False
        contained: Final = [github.contains_pull_request(branch, url) for url in urls]
        return first_failure(contained) or all(contained)

    mains: Final = [s for s in siblings if board.main_label in {label["id"] for label in s["labels"]["nodes"]}]
    answers: Final = [settled(issue) for issue in mains]
    return first_failure(answers) or not answers or not all(answers)


def new_sub_issue(siblings: tuple[Json, ...], board: Board, version: Version, label: str) -> Json:
    parent: Final = siblings[0]["parent"]
    own: Final = {node["id"] for node in siblings[0]["labels"]["nodes"]}
    return {
        "teamId": board.team,
        "parentId": parent["id"],
        "title": f"Backport to {name_of(version)}",
        "labelIds": [label, *sorted(own - board.labels.keys() - {board.main_label})],
        "stateId": board.states["unstarted"],
        "assigneeId": (parent["assignee"] or {}).get("id"),
        "cycleId": (parent["cycle"] or {}).get("id"),
    }


def version_label(new: Version, board: Board, linear: Linear) -> str | Failure:
    existing: Final = next((label for label, version in board.labels.items() if version == new), None)
    if existing:
        return existing
    label: Final = {"name": name_of(new), "teamId": board.team, "parentId": board.group, "color": board.color}
    created: Final = linear.run(CREATE_LABEL, input=label)
    return created if isinstance(created, Failure) else created["issueLabelCreate"]["issueLabel"]["id"]


def update_template(new: Version, template_id: str, linear: Linear) -> tuple[Board, list[Version]] | Failure:
    found: Final = linear.run(SETUP_QUERY, template=template_id)
    if isinstance(found, Failure):
        return found
    data: Final[Json] = json.loads(found["template"]["templateData"])
    before: Final = Board.from_team(found["template"]["team"])
    if isinstance(before, Failure):
        return before
    unknown_layout: Final = first_failure([updated_template(data, before, [])])
    label: Final = unknown_layout or version_label(new, before, linear)
    if isinstance(label, Failure):
        return label
    board: Final = replace(before, labels={**before.labels, label: new})
    versions: Final = supported_versions(set(board.labels.values()), set(board.lts))
    updated: Final = updated_template(data, board, versions)
    saved: Final = linear.run(UPDATE_TEMPLATE, id=template_id, data=updated) if updated != data else None
    return first_failure([updated, saved]) or (board, versions)


def cancel_unstarted(issue: Json, board: Board, linear: Linear) -> Failure | None:
    """Reads the state again first, because someone may have started it since the list was read."""
    live: Final = linear.run(STATE_QUERY, id=issue["id"])
    if isinstance(live, Failure):
        return live
    if live["issue"]["state"]["type"] not in UNSTARTED:
        return None
    return first_failure([linear.run(CANCEL_ISSUE, id=issue["id"], state=board.states["canceled"])])


def update_open_issue(
    siblings: tuple[Json, ...], new: Version, board: Board, versions: list[Version], linear: Linear, github: GitHub
) -> Failure | None:
    missing: Final = new in versions and not any(new in board.versions_on(issue) for issue in siblings)
    needed: Final = missing and needs_backport(siblings, board, github, f"rc/{name_of(new)}.0")
    if isinstance(needed, Failure):
        return needed
    # Add before canceling, or a parent whose other sub-issues are closed would close itself.
    label: Final = next(label for label, version in board.labels.items() if version == new)
    added: Final = linear.run(CREATE_ISSUE, input=new_sub_issue(siblings, board, new, label)) if needed else None
    if isinstance(added, Failure):
        return added
    unstarted: Final = [issue for issue in siblings if issue["state"]["type"] in UNSTARTED]
    dropped: Final = [issue for issue in unstarted if board.versions_on(issue) - set(versions)]
    return first_failure([cancel_unstarted(issue, board, linear) for issue in dropped])


def update(rc_version: str, template_id: str, linear: Linear, github: GitHub) -> list[Version] | Failure:
    new: Final = parse_version(rc_version)
    if new is None:
        return Failure("The version is not an X.Y.0 version")
    branch: Final = github.has_branch(f"rc/{name_of(new)}.0")
    if branch is not True:
        return branch or Failure("That version has no rc branch")
    updated: Final = update_template(new, template_id, linear)
    if isinstance(updated, Failure):
        return updated
    board, versions = updated
    issues: Final = version_issues(linear, board)
    if isinstance(issues, Failure):
        return issues

    def parent_id(issue: Json) -> str:
        return issue["parent"]["id"]

    groups: Final = [tuple(group) for _, group in itertools.groupby(sorted(issues, key=parent_id), parent_id)]
    results: Final = [update_open_issue(group, new, board, versions, linear, github) for group in groups]
    problems: Final = sorted({result.message for result in results if result})
    return Failure(f"Not everything was updated, so rerun this job. {'; '.join(problems)}") if problems else versions


def main(env: Mapping[str, str], http: Http = http_json) -> int:
    missing: Final = [name for name in ("LINEAR_VERSIONS_API_KEY", "GITHUB_TOKEN") if not env.get(name)]
    if missing:
        sys.stderr.write(f"::error::{' and '.join(missing)} not set\n")
        return 1
    github: Final = GitHub(http, env["GITHUB_TOKEN"], env["GITHUB_REPOSITORY"])
    try:
        versions: Final = update(
            env["RC_VERSION"], env["LINEAR_TEMPLATE_ID"], Linear(http, env["LINEAR_VERSIONS_API_KEY"].strip()), github
        )
    except Exception as error:  # noqa: BLE001  # a traceback could put private data in a public log
        sys.stderr.write(f"::error::Unexpected {type(error).__name__}\n")
        return 1
    if isinstance(versions, Failure):
        sys.stderr.write(f"::error::{versions.message}\n")
        return 1
    sys.stdout.write(f"Supported versions: {', '.join(map(name_of, versions))}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(os.environ))
