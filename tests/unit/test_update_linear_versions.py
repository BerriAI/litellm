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

_ENV: Final = {
    "RC_VERSION": "1.117.0",
    "LINEAR_TEMPLATE_ID": "template",
    "LINEAR_VERSIONS_API_KEY": "<API_KEY>",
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
    """Linear, kept in memory behind the one function that does HTTP."""

    def __init__(self) -> None:
        self.labels: list[dict[str, Any]] = [_label(name) for name in _START]
        rows: Final = [_row(name) for name in _START]
        self.template: dict[str, Any] = {"title": "", "formFields": ["kept"], "children": rows}
        self.writes: list[str] = []
        self.fail_on: str | None = None

    def __call__(self, url: str, headers: dict[str, str], body: dict[str, Any] | None) -> dict[str, Any]:
        assert (url, headers["Authorization"]) == ("https://api.linear.app/graphql", "<API_KEY>")
        operation: Final = body["query"].split()[1].split("(")[0]
        if operation == self.fail_on:
            return {"errors": [{"message": "private detail", "extensions": {"code": "FORBIDDEN"}}]}
        return {
            "data": copy.deepcopy(getattr(self, f"_{operation.lower()}")(json.loads(json.dumps(body["variables"]))))
        }

    def _setup(self, _: dict[str, Any]) -> dict[str, Any]:
        team: Final = {"id": "team", "labels": {"nodes": self.labels}}
        return {"template": {"templateData": json.dumps(self.template), "team": team}}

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


def test_a_second_run_changes_nothing(services: FakeServices) -> None:
    assert _run(services) == 0
    services.writes.clear()
    assert _run(services) == 0
    assert services.writes == []


@pytest.mark.parametrize("step", ["Label", "Template"])
def test_a_run_that_failed_halfway_is_finished_by_the_next_one(
    services: FakeServices, capsys: pytest.CaptureFixture[str], step: str
) -> None:
    services.fail_on = step
    assert _run(services) == 1
    error: Final = capsys.readouterr().err
    assert "FORBIDDEN" in error
    assert "private detail" not in error
    services.fail_on = None
    assert _run(services) == 0
    assert sorted(services.writes) == ["label", "template"]


def test_nothing_is_written_when_no_version_is_marked_lts(services: FakeServices) -> None:
    services.labels[-1]["description"] = None
    assert _run(services) == 1
    assert services.writes == []


def test_nothing_is_written_when_the_template_layout_is_unknown(services: FakeServices) -> None:
    services.template = {"somethingElse": services.template["children"]}
    assert _run(services) == 1
    assert services.writes == []


def test_a_missing_key_is_named(services: FakeServices, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(services, LINEAR_VERSIONS_API_KEY="") == 1
    assert capsys.readouterr().err == "::error::LINEAR_VERSIONS_API_KEY not set\n"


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
def test_a_failure_is_reported_without_its_private_detail(
    services: FakeServices, capsys: pytest.CaptureFixture[str], failure: Exception, said: str
) -> None:

    def fails(url: str, headers: dict[str, str], body: dict[str, Any] | None) -> dict[str, Any]:
        raise failure

    assert versions_script.main(_ENV, fails) == 1
    error: Final = capsys.readouterr().err
    assert said in error
    assert "private detail" not in error
    assert services.writes == []


def test_a_key_pasted_with_a_newline_works(services: FakeServices) -> None:
    assert _run(services, LINEAR_VERSIONS_API_KEY="<API_KEY>\n") == 0


def test_a_second_sub_issue_for_the_same_version_is_kept(services: FakeServices) -> None:
    extra: Final = {**_row("1.116"), "title": "Release notes for 1.116", "localId": "notes"}
    services.template["children"].append(extra)
    assert _run(services) == 0
    titles: Final = [row["title"] for row in services.template["children"]]
    assert "Release notes for 1.116" in titles
    assert "Backport to 1.116" in titles
    assert titles.count("Backport to 1.117") == 1
