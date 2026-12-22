#!/usr/bin/env python3
"""Move a Linear team's supported versions forward after rc/X.Y.0 is cut.

Supported versions are the newest four plus the one whose label is described as "LTS". The issue template gets one
sub-issue per supported version.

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
RECENT_VERSIONS: Final = 4
MAIN: Final = "main"
NO_REPLY: Final = (OSError, HTTPException, ValueError)

Json = dict[str, Any]
Version = tuple[int, int]
Http = Callable[[str, Mapping[str, str], Json | None], Json]

SETUP_QUERY: Final = """query Setup($template: String!) { template(id: $template) { templateData team { id
  labels(first: 250, filter: { parent: { name: { eq: "Version" } } }) {
    nodes { id name description color parent { id } } } } } }"""
CREATE_LABEL: Final = """mutation Label($input: IssueLabelCreateInput!) {
  issueLabelCreate(input: $input) { issueLabel { id } } }"""
UPDATE_TEMPLATE: Final = """mutation Template($id: String!, $data: JSON!) {
  templateUpdate(id: $id, input: { templateData: $data }) { success } }"""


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


def name_of(version: Version) -> str:
    return "{}.{}".format(*version)


@dataclass(frozen=True, slots=True)
class Board:
    """The team's version labels, as they were read at the start of the run."""

    team: str
    main_label: str
    group: str
    color: str
    labels: Mapping[str, Version]
    lts: frozenset[Version]

    @classmethod
    def from_team(cls, team: Json) -> Board | Failure:
        nodes: Final[list[Json]] = team["labels"]["nodes"]
        main_label: Final = next((label for label in nodes if label["name"] == MAIN), None)
        labels: Final = {label["id"]: version for label in nodes if (version := parse_version(label["name"]))}
        lts: Final = frozenset(labels[n["id"]] for n in nodes if n["id"] in labels and n["description"] == "LTS")
        if main_label is None or not lts:
            return Failure("The Version labels need one called main and one described as LTS")
        return cls(team["id"], main_label["id"], main_label["parent"]["id"], main_label["color"], labels, lts)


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


def version_label(new: Version, board: Board, linear: Linear) -> str | Failure:
    existing: Final = next((label for label, version in board.labels.items() if version == new), None)
    if existing:
        return existing
    label: Final = {"name": name_of(new), "teamId": board.team, "parentId": board.group, "color": board.color}
    created: Final = linear.run(CREATE_LABEL, input=label)
    return created if isinstance(created, Failure) else created["issueLabelCreate"]["issueLabel"]["id"]


def update_template(new: Version, template_id: str, linear: Linear) -> list[Version] | Failure:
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
    return first_failure([updated, saved]) or versions


def update(rc_version: str, template_id: str, linear: Linear) -> list[Version] | Failure:
    new: Final = parse_version(rc_version)
    if new is None:
        return Failure("The version is not an X.Y.0 version")
    return update_template(new, template_id, linear)


def main(env: Mapping[str, str], http: Http = http_json) -> int:
    key: Final = env.get("LINEAR_VERSIONS_API_KEY", "").strip()
    if not key:
        sys.stderr.write("::error::LINEAR_VERSIONS_API_KEY not set\n")
        return 1
    try:
        versions: Final = update(env["RC_VERSION"], env["LINEAR_TEMPLATE_ID"], Linear(http, key))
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
