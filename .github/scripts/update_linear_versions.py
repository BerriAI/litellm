#!/usr/bin/env python3
"""Move a Linear team's supported versions forward after rc/X.Y.0 is cut.

Supported versions are the newest four plus the one whose label is described as "LTS". The issue template gets one
sub-issue per supported version, open issues gain the new version, and dropped versions nobody started are canceled.

Safe to rerun: every step only fills in what is missing. Issue contents never reach the log, because it is public.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Final

LINEAR_URL: Final = "https://api.linear.app/graphql"
GITHUB_URL: Final = "https://api.github.com"
RECENT_VERSIONS: Final = 4
MAIN: Final = "main"
CLOSED: Final = ("completed", "canceled", "duplicate")
UNSTARTED: Final = ("triage", "backlog", "unstarted")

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
    nodes { id state { type } labels(first: 20) { nodes { id } } attachments(first: 20) { nodes { url } }
      parent { id assignee { id } cycle { id } } } } }"""
CREATE_LABEL: Final = """mutation Label($input: IssueLabelCreateInput!) {
  issueLabelCreate(input: $input) { issueLabel { id } } }"""
UPDATE_TEMPLATE: Final = """mutation Template($id: String!, $data: JSON!) {
  templateUpdate(id: $id, input: { templateData: $data }) { success } }"""
CREATE_ISSUE: Final = "mutation Issue($input: IssueCreateInput!) { issueCreate(input: $input) { success } }"
CANCEL_ISSUE: Final = """mutation Cancel($id: String!, $state: String!) {
  issueUpdate(id: $id, input: { stateId: $state }) { success } }"""


class UpdateError(Exception):
    """A failure whose message is safe to print in a public log."""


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

    def run(self, query: str, **variables: object) -> Json:
        step: Final = query.split("(")[0]
        try:
            reply: Final = self.http(LINEAR_URL, {"Authorization": self.key}, {"query": query, "variables": variables})
        except urllib.error.HTTPError as error:
            raise UpdateError(f"Linear refused '{step}' with HTTP {error.code}") from None
        except OSError:
            raise UpdateError(f"Linear could not be reached for '{step}'") from None
        if reply.get("errors"):
            codes: Final = {str((error.get("extensions") or {}).get("code")) for error in reply["errors"]}
            raise UpdateError(f"Linear rejected '{step}': {', '.join(sorted(codes))}")
        if any(isinstance(result, dict) and result.get("success") is False for result in reply["data"].values()):
            raise UpdateError(f"Linear did not apply '{step}'")
        return reply["data"]


@dataclass(frozen=True, slots=True)
class GitHub:
    http: Http
    token: str
    repository: str

    def _get(self, path: str) -> Json | None:
        """None when GitHub has no such thing."""
        headers: Final = {"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json"}
        try:
            return self.http(f"{GITHUB_URL}/repos/{self.repository}/{path}", headers, None)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise UpdateError(f"GitHub refused a pull request lookup with HTTP {error.code}") from None
        except OSError:
            raise UpdateError("GitHub could not be reached") from None

    def contains_pull_request(self, branch: str, url: str) -> bool:
        """False whenever the answer isn't a clear yes, so that an unclear fix still gets a sub-issue."""
        match: Final = re.match(rf"https://github\.com/{re.escape(self.repository)}/pull/(\d+)", url)
        pull: Final = self._get(f"pulls/{match[1]}") if match else None
        if pull is None or not pull["merged"] or pull["base"]["ref"] != MAIN:
            return False
        compared: Final = self._get(f"compare/{pull['merge_commit_sha']}...{branch}")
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
    def from_team(cls, team: Json) -> Board:
        nodes: Final[list[Json]] = team["labels"]["nodes"]
        main_label: Final = next((label for label in nodes if label["name"] == MAIN), None)
        labels: Final = {label["id"]: version for label in nodes if (version := parse_version(label["name"]))}
        lts: Final = frozenset(labels[n["id"]] for n in nodes if n["id"] in labels and n["description"] == "LTS")
        if main_label is None or not lts:
            raise UpdateError("The Version labels need one called main and one described as LTS")
        states: Final = sorted(team["states"]["nodes"], key=lambda state: state["position"], reverse=True)
        by_type: Final = {state["type"]: state["id"] for state in states}
        return cls(team["id"], main_label["id"], main_label["parent"]["id"], main_label["color"], labels, lts, by_type)

    def versions_on(self, issue: Json) -> set[Version]:
        return {self.labels[label["id"]] for label in issue["labels"]["nodes"] if label["id"] in self.labels}


def template_rows(data: Json, labels: Mapping[str, Version]) -> dict[Version, Json]:
    rows: Final = {
        labels[i]: row for row in data.get("children") or () for i in row.get("labelIds") or () if i in labels
    }
    if not rows:
        raise UpdateError("The template has no sub-issue with a version label, so its layout may have changed")
    return rows


def updated_template(data: Json, board: Board, versions: list[Version]) -> Json:
    rows: Final = template_rows(data, board.labels)
    ids: Final = {version: label for label, version in board.labels.items()}

    def new_row(version: Version) -> Json:
        name: Final = name_of(version)
        newest: Final = rows[max(rows)]
        kept: Final = [label for label in newest["labelIds"] if label not in board.labels]
        fresh: Final = {"title": f"Backport to {name}", "labelIds": [ids[version], *kept]}
        return {**newest, **fresh, "localId": f"backport-{name}"}

    others: Final = [row for row in data["children"] if row not in rows.values()]
    return {**data, "children": [*others, *(rows.get(version) or new_row(version) for version in versions)]}


def open_issues(linear: Linear, board: Board) -> list[list[Json]]:
    """Every open issue's version sub-issues, grouped by parent."""
    by_parent: Final[dict[str, list[Json]]] = {}
    labels: Final = [*board.labels, board.main_label]
    page: Json = {"hasNextPage": True, "endCursor": None}
    while page["hasNextPage"]:
        found = linear.run(ISSUES_QUERY, team=board.team, closed=CLOSED, labels=labels, after=page["endCursor"])
        for issue in found["issues"]["nodes"]:
            by_parent.setdefault(issue["parent"]["id"], []).append(issue)
        page = found["issues"]["pageInfo"]
    return list(by_parent.values())


def needs_backport(siblings: list[Json], board: Board, github: GitHub, branch: str) -> bool:
    """True unless every main sub-issue shows that the branch never had the bug or already has the fix."""

    def settled(main_issue: Json) -> bool:
        if main_issue["state"]["type"] != "completed":
            return main_issue["state"]["type"] == "canceled"
        urls: Final = [link["url"] for link in main_issue["attachments"]["nodes"] if "/pull/" in link["url"]]
        return bool(urls) and all(github.contains_pull_request(branch, url) for url in urls)

    mains: Final = [s for s in siblings if board.main_label in {label["id"] for label in s["labels"]["nodes"]}]
    return not mains or not all(map(settled, mains))


def new_sub_issue(siblings: list[Json], board: Board, version: Version, label: str) -> Json:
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


def update_template(new: Version, template_id: str, linear: Linear) -> tuple[Board, list[Version]]:
    template: Final = linear.run(SETUP_QUERY, template=template_id)["template"]
    data: Final[Json] = json.loads(template["templateData"])
    board = Board.from_team(template["team"])
    template_rows(data, board.labels)
    if new not in board.labels.values():
        label: Final = {"name": name_of(new), "teamId": board.team, "parentId": board.group, "color": board.color}
        created: Final = linear.run(CREATE_LABEL, input=label)["issueLabelCreate"]["issueLabel"]["id"]
        board = replace(board, labels={**board.labels, created: new})
    versions: Final = supported_versions(set(board.labels.values()), set(board.lts))
    updated: Final = updated_template(data, board, versions)
    if updated != data:
        linear.run(UPDATE_TEMPLATE, id=template_id, data=updated)
    return board, versions


def update_open_issue(
    siblings: list[Json], new: Version, board: Board, versions: list[Version], linear: Linear, github: GitHub
) -> None:
    missing: Final = new in versions and not any(new in board.versions_on(issue) for issue in siblings)
    # Add before canceling, or a parent whose other sub-issues are closed would close itself.
    if missing and needs_backport(siblings, board, github, f"rc/{name_of(new)}.0"):
        label: Final = next(label for label, version in board.labels.items() if version == new)
        linear.run(CREATE_ISSUE, input=new_sub_issue(siblings, board, new, label))
    for issue in siblings:
        if issue["state"]["type"] in UNSTARTED and board.versions_on(issue) - set(versions):
            linear.run(CANCEL_ISSUE, id=issue["id"], state=board.states["canceled"])


def update(rc_version: str, template_id: str, linear: Linear, github: GitHub) -> list[Version]:
    new: Final = parse_version(rc_version)
    if new is None:
        raise UpdateError("The version is not an X.Y.0 version")
    board, versions = update_template(new, template_id, linear)
    problems: Final[set[str]] = set()
    for siblings in open_issues(linear, board):
        try:
            update_open_issue(siblings, new, board, versions, linear, github)
        except UpdateError as error:
            problems.add(str(error))
    if problems:
        raise UpdateError(f"Not everything was updated, so rerun this job. {'; '.join(sorted(problems))}")
    return versions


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
    except UpdateError as error:
        sys.stderr.write(f"::error::{error}\n")
        return 1
    except Exception as error:  # noqa: BLE001  # a traceback could put private data in a public log
        sys.stderr.write(f"::error::Unexpected {type(error).__name__}\n")
        return 1
    sys.stdout.write(f"Supported versions: {', '.join(map(name_of, versions))}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(os.environ))
