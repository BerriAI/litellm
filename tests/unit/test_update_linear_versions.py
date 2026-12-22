"""Tests for .github/scripts/update_linear_versions.py."""

import copy
import importlib.util
import json
import sys
import urllib.error
from email.message import Message
from http.client import IncompleteRead
from pathlib import Path
from typing import Any, Final

import pytest

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]
_MODULE_PATH: Final = _REPO_ROOT / ".github" / "scripts" / "update_linear_versions.py"
_spec: Final = importlib.util.spec_from_file_location("update_linear_versions", _MODULE_PATH)
versions_script: Final = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = versions_script
_spec.loader.exec_module(versions_script)

_REPO: Final = "BerriAI/litellm"
_ENV: Final = {
    "RC_VERSION": "1.117.0",
    "LINEAR_TEMPLATE_ID": "template",
    "LINEAR_VERSIONS_API_KEY": "<API_KEY>",
    "GITHUB_TOKEN": "<TOKEN>",
    "GITHUB_REPOSITORY": _REPO,
}
_START: Final = ("main", "1.116", "1.115", "1.114", "1.113", "1.108")


def _http_error(url: str, code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "private detail", Message(), None)


def _label(name: str) -> dict[str, Any]:
    lts: Final = "LTS" if name == "1.108" else None
    return {"id": f"L{name}", "name": name, "description": lts, "color": "#fff", "parent": {"id": "group"}}


def _row(name: str) -> dict[str, Any]:
    title: Final = "Fix in main" if name == "main" else f"Backport to {name}"
    return {"title": title, "labelIds": [f"L{name}"], "localId": f"backport-{name}", "stateId": "todo"}


class FakeServices:
    """Linear and GitHub, kept in memory behind the one function that does HTTP."""

    def __init__(self) -> None:
        self.labels: list[dict[str, Any]] = [_label(name) for name in _START]
        rows: Final = [_row(name) for name in _START]
        self.template: dict[str, Any] = {"title": "", "formFields": ["kept"], "children": rows}
        self.issues: list[dict[str, Any]] = []
        self.parents: dict[str, dict[str, Any]] = {}
        self.pulls: dict[str, tuple[bool, str, str]] = {}
        self.writes: list[str] = []
        self.fail_on: str | None = None
        self.page_size = 50
        self.branches = ["rc/1.117.0"]
        self.more_links = False

    def ticket(self, parent: str, states: dict[str, str], pulls: tuple[int, ...] = (), state: str = "started") -> None:
        self.parents[parent] = {"state": state, "assignee": {"id": "lead"}, "cycle": {"id": "cycle-1"}}
        for version, own in states.items():
            links = [{"url": f"https://github.com/{_REPO}/pull/{n}"} for n in pulls] if version == "main" else []
            self._add(parent, [f"L{version}", "Lcritical"], own, links)

    def _add(self, parent: str, labels: list[str], state: str, links: list[dict[str, str]]) -> dict[str, Any]:
        issue: Final = {
            "id": f"I{len(self.issues)}",
            "parent": parent,
            "labels": labels,
            "state": state,
            "links": links,
        }
        self.issues.append(issue)
        return issue

    def states_of(self, parent: str) -> dict[str, str]:
        return {i["labels"][0].removeprefix("L"): i["state"] for i in self.issues if i["parent"] == parent}

    def __call__(self, url: str, headers: dict[str, str], body: dict[str, Any] | None) -> dict[str, Any]:
        if body is None:
            assert headers["Authorization"] == "Bearer <TOKEN>"
            return self._github(url)
        assert (url, headers["Authorization"]) == ("https://api.linear.app/graphql", "<API_KEY>")
        operation: Final = body["query"].split()[1].split("(")[0]
        if operation == self.fail_on:
            return {"errors": [{"message": "private detail", "extensions": {"code": "FORBIDDEN"}}]}
        return {
            "data": copy.deepcopy(getattr(self, f"_{operation.lower()}")(json.loads(json.dumps(body["variables"]))))
        }

    def _github(self, url: str) -> dict[str, Any]:
        kind, _, rest = url.removeprefix(f"https://api.github.com/repos/{_REPO}/").partition("/")
        if kind == "git":
            if rest.removeprefix("ref/heads/") not in self.branches:
                raise _http_error(url, 404)
            return {}
        if kind == "pulls":
            if rest not in self.pulls:
                raise _http_error(url, 404)
            merged, base, _ = self.pulls[rest]
            return {"merged": merged, "base": {"ref": base}, "merge_commit_sha": f"sha{rest}"}
        sha, branch = rest.split("...")
        assert branch == "rc/1.117.0"
        return {"status": self.pulls[sha.removeprefix("sha")][2]}

    def _setup(self, _: dict[str, Any]) -> dict[str, Any]:
        states: Final = [
            {"id": "later", "type": "unstarted", "position": 9},
            {"id": "todo", "type": "unstarted", "position": 1},
            {"id": "latest", "type": "unstarted", "position": 12},
            {"id": "canceled", "type": "canceled", "position": 5},
        ]
        team: Final = {"id": "team", "states": {"nodes": states}, "labels": {"nodes": self.labels}}
        return {"template": {"templateData": json.dumps(self.template), "team": team}}

    def _issues(self, variables: dict[str, Any]) -> dict[str, Any]:
        found: Final = [
            i
            for i in self.issues
            if self.parents[i["parent"]]["state"] not in variables["closed"] and {*i["labels"]} & {*variables["labels"]}
        ]
        start: Final = int(variables["after"] or 0)
        end: Final = start + self.page_size
        nodes: Final = [
            {
                "id": i["id"],
                "state": {"type": i["state"]},
                "labels": {"nodes": [{"id": label} for label in i["labels"]]},
                "attachments": {"nodes": i["links"], "pageInfo": {"hasNextPage": self.more_links}},
                "parent": {"id": i["parent"], **self.parents[i["parent"]]},
            }
            for i in found[start:end]
        ]
        return {"issues": {"nodes": nodes, "pageInfo": {"hasNextPage": end < len(found), "endCursor": str(end)}}}

    def _label(self, variables: dict[str, Any]) -> dict[str, Any]:
        self.writes.append("label")
        fields: Final = variables["input"]
        assert (fields["teamId"], fields["parentId"]) == ("team", "group")
        self.labels.append(_label(fields["name"]))
        return {"issueLabelCreate": {"issueLabel": {"id": f"L{fields['name']}"}}}

    def _template(self, variables: dict[str, Any]) -> dict[str, Any]:
        self.writes.append("template")
        self.template = variables["data"]
        return {"templateUpdate": {"success": True}}

    def _issue(self, variables: dict[str, Any]) -> dict[str, Any]:
        self.writes.append("add")
        fields: Final = variables["input"]
        assert (fields["teamId"], fields["stateId"]) == ("team", "todo")
        added: Final = self._add(fields["parentId"], fields["labelIds"], "unstarted", [])
        added.update(title=fields["title"], assignee=fields["assigneeId"], cycle=fields["cycleId"])
        return {"issueCreate": {"success": True}}

    def _state(self, variables: dict[str, Any]) -> dict[str, Any]:
        issue: Final = next(i for i in self.issues if i["id"] == variables["id"])
        return {"issue": {"state": {"type": issue["state"]}}}

    def _cancel(self, variables: dict[str, Any]) -> dict[str, Any]:
        self.writes.append("cancel")
        assert variables["state"] == "canceled"
        next(i for i in self.issues if i["id"] == variables["id"])["state"] = "canceled"
        return {"issueUpdate": {"success": True}}


@pytest.fixture
def services() -> FakeServices:
    return FakeServices()


def _run(services: FakeServices, **env: str) -> int:
    return versions_script.main({**_ENV, **env}, services)


def test_a_new_version_joins_the_template_and_the_oldest_leaves_but_lts_stays(
    services: FakeServices, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(services) == 0
    titles: Final = [row["title"] for row in services.template["children"]]
    assert titles == ["Fix in main", *(f"Backport to {v}" for v in ("1.117", "1.116", "1.115", "1.114", "1.108"))]
    assert services.template["children"][1] == {
        "title": "Backport to 1.117",
        "labelIds": ["L1.117"],
        "localId": "backport-1.117",
        "stateId": "todo",
    }
    assert services.template["formFields"] == ["kept"]
    assert capsys.readouterr().out == "Supported versions: 1.117, 1.116, 1.115, 1.114, 1.108\n"


def test_an_lts_that_is_also_recent_does_not_use_up_one_of_the_four_recent_slots(
    services: FakeServices, capsys: pytest.CaptureFixture[str]
) -> None:
    for label in services.labels:
        label["description"] = "LTS" if label["name"] == "1.116" else None
    assert _run(services) == 0
    assert capsys.readouterr().out == "Supported versions: 1.117, 1.116, 1.115, 1.114, 1.113\n"


def test_an_open_ticket_gains_the_new_version_and_loses_the_dropped_one(services: FakeServices) -> None:
    services.ticket("bug", {"main": "started", "1.116": "unstarted", "1.113": "unstarted", "1.108": "unstarted"})
    assert _run(services) == 0
    assert services.states_of("bug") == {
        "main": "started",
        "1.116": "unstarted",
        "1.113": "canceled",
        "1.108": "unstarted",
        "1.117": "unstarted",
    }
    added: Final = services.issues[-1]
    assert added["labels"] == ["L1.117", "Lcritical"]
    assert (added["title"], added["assignee"], added["cycle"]) == ("Backport to 1.117", "lead", "cycle-1")
    assert services.writes == ["label", "template", "add", "cancel"]


@pytest.mark.parametrize("state", ["started", "completed", "canceled"])
def test_dropped_version_work_that_already_started_or_ended_is_left_alone(services: FakeServices, state: str) -> None:
    services.ticket("bug", {"main": "started", "1.113": state})
    assert _run(services) == 0
    assert services.states_of("bug")["1.113"] == state
    assert "cancel" not in services.writes


@pytest.mark.parametrize(
    ("main_state", "pulls", "known", "added"),
    [
        pytest.param("completed", (1,), {"1": (True, "main", "ahead")}, False, id="fix was in main at the cut"),
        pytest.param("completed", (1,), {"1": (True, "main", "identical")}, False, id="fix was the last commit"),
        pytest.param("completed", (1,), {"1": (True, "main", "diverged")}, True, id="fix merged after the cut"),
        pytest.param("completed", (1,), {"1": (False, "main", "ahead")}, True, id="pull request never merged"),
        pytest.param("completed", (1,), {"1": (True, "rc/1.116.0", "ahead")}, True, id="merged somewhere else"),
        pytest.param("completed", (1,), {}, True, id="pull request cannot be found"),
        pytest.param("completed", (), {}, True, id="no pull request linked"),
        pytest.param(
            "completed",
            (1, 2),
            {"1": (True, "main", "ahead"), "2": (True, "main", "diverged")},
            True,
            id="second half of the fix missed the cut",
        ),
        pytest.param("started", (1,), {"1": (True, "main", "ahead")}, True, id="fix still in progress"),
        pytest.param("canceled", (), {}, False, id="main does not have the bug"),
    ],
)
def test_the_new_version_is_added_unless_the_cut_surely_has_the_fix(
    services: FakeServices,
    main_state: str,
    pulls: tuple[int, ...],
    known: dict[str, tuple[bool, str, str]],
    added: bool,
) -> None:
    services.pulls = known
    services.ticket("bug", {"main": main_state, "1.116": "unstarted"}, pulls)
    assert _run(services) == 0
    assert ("1.117" in services.states_of("bug")) is added


@pytest.mark.parametrize("state", ["completed", "canceled", "duplicate"])
def test_closed_tickets_are_left_alone(services: FakeServices, state: str) -> None:
    services.ticket("bug", {"main": "started", "1.113": "unstarted"}, state=state)
    assert _run(services) == 0
    assert services.states_of("bug") == {"main": "started", "1.113": "unstarted"}


def test_every_page_of_open_tickets_is_updated_once(services: FakeServices) -> None:
    services.page_size = 3
    for number in range(4):
        services.ticket(f"bug{number}", {"main": "started", "1.116": "unstarted"})
    assert _run(services) == 0
    assert services.writes.count("add") == 4


def test_a_second_run_changes_nothing(services: FakeServices) -> None:
    services.ticket("bug", {"main": "started", "1.113": "unstarted"})
    assert _run(services) == 0
    services.writes.clear()
    assert _run(services) == 0
    assert services.writes == []


@pytest.mark.parametrize("step", ["Label", "Template", "Issues", "Issue", "Cancel"])
def test_a_run_that_failed_halfway_is_finished_by_the_next_one(
    services: FakeServices, capsys: pytest.CaptureFixture[str], step: str
) -> None:
    services.ticket("bug", {"main": "started", "1.113": "unstarted"})
    services.fail_on = step
    assert _run(services) == 1
    error: Final = capsys.readouterr().err
    assert "FORBIDDEN" in error
    assert "private detail" not in error
    services.fail_on = None
    assert _run(services) == 0
    assert services.states_of("bug") == {"main": "started", "1.113": "canceled", "1.117": "unstarted"}
    assert sorted(services.writes) == ["add", "cancel", "label", "template"]


def test_nothing_is_written_when_no_version_is_marked_lts(services: FakeServices) -> None:
    services.labels[-1]["description"] = None
    assert _run(services) == 1
    assert services.writes == []


def test_nothing_is_written_when_the_template_layout_is_unknown(services: FakeServices) -> None:
    services.template = {"somethingElse": services.template["children"]}
    assert _run(services) == 1
    assert services.writes == []


@pytest.mark.parametrize("name", ["LINEAR_VERSIONS_API_KEY", "GITHUB_TOKEN"])
def test_a_missing_key_is_named(services: FakeServices, capsys: pytest.CaptureFixture[str], name: str) -> None:
    assert _run(services, **{name: ""}) == 1
    assert capsys.readouterr().err == f"::error::{name} not set\n"


@pytest.mark.parametrize("error", [_http_error("url", 502), IncompleteRead(b"")])
@pytest.mark.parametrize("lookup", ["/git/ref/", "/pulls/", "/compare/"])
def test_a_github_outage_is_reported_instead_of_guessing(
    services: FakeServices, capsys: pytest.CaptureFixture[str], lookup: str, error: Exception
) -> None:
    services.ticket("bug", {"main": "completed"}, (1,))
    services.pulls = {"1": (True, "main", "ahead")}

    def broken(url: str, headers: dict[str, str], body: dict[str, Any] | None) -> dict[str, Any]:
        if lookup in url:
            raise error
        return services(url, headers, body)

    assert versions_script.main(_ENV, broken) == 1
    assert "1.117" not in services.states_of("bug")
    assert "Unexpected" not in capsys.readouterr().err


@pytest.mark.parametrize("state", ["triage", "backlog", "unstarted"])
def test_dropped_version_work_nobody_started_is_canceled(services: FakeServices, state: str) -> None:
    services.ticket("bug", {"main": "started", "1.113": state})
    assert _run(services) == 0
    assert services.states_of("bug")["1.113"] == "canceled"


@pytest.mark.parametrize("first", ["canceled", "completed"])
def test_a_second_unfinished_main_fix_still_needs_the_backport(services: FakeServices, first: str) -> None:
    services.pulls = {"1": (True, "main", "ahead")}
    services.ticket("bug", {"main": first}, (1,))
    services._add("bug", ["Lmain"], "started", [])
    assert _run(services) == 0
    assert "1.117" in services.states_of("bug")


def test_a_fix_linked_from_another_repository_is_not_taken_as_proof(services: FakeServices) -> None:
    services.pulls = {"1": (True, "main", "ahead")}
    services.ticket("bug", {"main": "completed"}, (1,))
    services.issues[0]["links"] = [{"url": "https://github.com/other/repo/pull/1"}]
    assert _run(services) == 0
    assert "1.117" in services.states_of("bug")


def test_a_ticket_without_an_owner_or_cycle_is_updated(services: FakeServices) -> None:
    services.ticket("bug", {"main": "started"})
    services.parents["bug"].update(assignee=None, cycle=None)
    assert _run(services) == 0
    assert (services.issues[-1]["assignee"], services.issues[-1]["cycle"]) == (None, None)


@pytest.mark.parametrize("cut_short", [False, True])
def test_one_ticket_linear_rejects_does_not_hold_up_the_others(
    services: FakeServices, capsys: pytest.CaptureFixture[str], cut_short: bool
) -> None:
    for name in ("bad", "good"):
        services.ticket(name, {"main": "started", "1.113": "unstarted"})

    def rejects_one(url: str, headers: dict[str, str], body: dict[str, Any] | None) -> dict[str, Any]:
        if body is not None and (body["variables"].get("input") or {}).get("parentId") == "bad":
            if cut_short:
                raise IncompleteRead(b"")
            return {"data": {"issueCreate": {"success": False}}}
        return services(url, headers, body)

    assert versions_script.main(_ENV, rejects_one) == 1
    assert services.states_of("good") == {"main": "started", "1.113": "canceled", "1.117": "unstarted"}
    error: Final = capsys.readouterr().err
    assert "rerun this job" in error
    assert "bad" not in error


def test_a_new_template_row_keeps_the_other_labels_and_null_fields_are_fine(services: FakeServices) -> None:
    services.template["children"][1]["labelIds"].append("Lbackport")
    services.template["children"].append({"title": "Write the advisory", "labelIds": None})
    assert _run(services) == 0
    rows: Final = services.template["children"]
    assert [row["labelIds"] for row in rows[:3]] == [["Lmain"], None, ["L1.117", "Lbackport"]]


@pytest.mark.parametrize(
    ("failure", "said"),
    [
        pytest.param(_http_error("url", 403), "HTTP 403", id="refused"),
        pytest.param(TimeoutError("private detail"), "could not be reached", id="timeout"),
        pytest.param(IncompleteRead(b"private detail"), "cut short", id="cut short"),
        pytest.param(json.JSONDecodeError("bad", "private detail", 0), "cut short", id="not json"),
        pytest.param(RuntimeError("private detail"), "Unexpected RuntimeError", id="bug"),
    ],
)
@pytest.mark.parametrize("service", ["linear", "github"])
def test_a_failure_is_reported_without_its_private_detail(
    services: FakeServices, capsys: pytest.CaptureFixture[str], service: str, failure: Exception, said: str
) -> None:
    services.ticket("bug", {"main": "completed"}, (1,))

    def fails(url: str, headers: dict[str, str], body: dict[str, Any] | None) -> dict[str, Any]:
        if (service in url) and (service == "github" or "linear" in url):
            raise failure
        return services(url, headers, body)

    assert versions_script.main(_ENV, fails) == 1
    error: Final = capsys.readouterr().err
    assert said in error
    assert "private detail" not in error
    assert "1.117" not in services.states_of("bug")


def test_a_key_pasted_with_a_newline_works(services: FakeServices) -> None:
    assert _run(services, LINEAR_VERSIONS_API_KEY="<API_KEY>\n") == 0


def test_a_version_without_an_rc_branch_changes_nothing(
    services: FakeServices, capsys: pytest.CaptureFixture[str]
) -> None:
    services.ticket("bug", {"main": "started", "1.113": "unstarted"})
    assert _run(services, RC_VERSION="1.171.0") == 1
    assert services.writes == []
    assert "no rc branch" in capsys.readouterr().err


def test_work_started_while_the_script_runs_is_not_canceled(services: FakeServices) -> None:
    services.ticket("bug", {"main": "started", "1.113": "unstarted"})

    def started_after_the_list(url: str, headers: dict[str, str], body: dict[str, Any] | None) -> dict[str, Any]:
        reply: Final = services(url, headers, body)
        if body is not None and body["query"].startswith("query Issues"):
            services.issues[1]["state"] = "started"
        return reply

    assert versions_script.main(_ENV, started_after_the_list) == 0
    assert services.states_of("bug") == {"main": "started", "1.113": "started", "1.117": "unstarted"}


def test_a_fix_with_more_links_than_were_read_still_gets_the_backport(services: FakeServices) -> None:
    services.pulls = {"1": (True, "main", "ahead")}
    services.more_links = True
    services.ticket("bug", {"main": "completed"}, (1,))
    assert _run(services) == 0
    assert "1.117" in services.states_of("bug")


def test_a_fix_linked_with_other_capitals_is_recognized(services: FakeServices) -> None:
    services.pulls = {"1": (True, "main", "ahead")}
    services.ticket("bug", {"main": "completed"})
    services.issues[0]["links"] = [{"url": f"https://github.com/{_REPO.lower()}/pull/1"}]
    assert _run(services) == 0
    assert "1.117" not in services.states_of("bug")


def test_a_second_sub_issue_for_the_same_version_is_kept(services: FakeServices) -> None:
    extra: Final = {**_row("1.116"), "title": "Release notes for 1.116", "localId": "notes"}
    services.template["children"].append(extra)
    assert _run(services) == 0
    titles: Final = [row["title"] for row in services.template["children"]]
    assert "Release notes for 1.116" in titles
    assert "Backport to 1.116" in titles
    assert titles.count("Backport to 1.117") == 1
