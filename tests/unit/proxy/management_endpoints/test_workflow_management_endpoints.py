import json
from dataclasses import dataclass
from typing import Final

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.management_endpoints.workflow_management_endpoints import router
from litellm.repositories import rust_database, transactions
from litellm.rust_bridge._rust import RustWorkflowRepository

_BASE: Final = "/v1/workflows/runs"
_RUN: Final = _BASE + "/run"
_AT: Final = "2026-01-01T00:00:00Z"
_USER: Final = LitellmUserRoles.INTERNAL_USER
_VIEWER: Final = LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY
_ADMIN: Final = LitellmUserRoles.PROXY_ADMIN
_EVENT: Final = {"event_type": "step.started", "step_name": "process"}
_MESSAGE: Final = {"role": "user", "content": "hello"}


def _run(owner: str | None, status: str = "pending") -> str:
    return json.dumps(
        {
            "run_id": "run",
            "session_id": "session",
            "workflow_type": "sample",
            "status": status,
            "created_by": owner,
            "created_at": _AT,
            "updated_at": _AT,
            "input": None,
            "output": None,
            "metadata": None,
            "events": None,
        }
    )


def _entry(what: str, sequence: int) -> str:
    extra: Final = (
        {"event_id": "event", **_EVENT, "data": None}
        if what == "events"
        else {"message_id": "message", **_MESSAGE, "session_id": None}
    )
    return json.dumps({**extra, "run_id": "run", "sequence_number": sequence, "created_at": _AT})


@dataclass
class _Workflows:
    owner: str | None = "owner"
    status: str = "pending"
    conflicts: int = 0
    failure: bool = False

    async def create(self, kind: str, owner: str, inputs: str | None, metadata: str | None) -> str:
        return json.dumps(
            {
                **json.loads(_run(owner)),
                "workflow_type": kind,
                "input": json.loads(inputs or "null"),
                "metadata": json.loads(metadata or "null"),
            }
        )

    async def find(self, run_id: str, latest: bool) -> str | None:
        return _run(self.owner, self.status) if run_id == "run" else None

    async def runs(self, kind: str | None, statuses: list[str] | None, owner: str | None, limit: int) -> list[str]:
        if kind not in (None, "sample") or (owner is not None and owner != self.owner):
            return []
        return [
            _run(self.owner, status)
            for status in ("pending", "paused", "running")
            if statuses is None or status in statuses
        ][:limit]

    async def update(self, run_id: str, status: str | None, output: str | None, metadata: str | None) -> str:
        self.status = status or self.status
        return _run(self.owner, self.status)

    def _append(self, what: str, status: str | None = None) -> str:
        if self.failure:
            raise ConnectionError("unavailable")
        if self.conflicts > 0:
            self.conflicts -= 1
            raise transactions.UniqueViolation("Sequence already claimed")
        self.status = status or self.status
        return _entry(what, 5)

    async def append_event(self, run_id: str, event: str, step: str, data: str | None, status: str | None) -> str:
        return self._append("events", status)

    async def append_message(self, run_id: str, role: str, content: str, session: str | None) -> str:
        return self._append("messages")

    async def events(self, run_id: str, limit: int) -> list[str]:
        return [_entry("events", i) for i in range(min(limit, 3))]

    async def messages(self, run_id: str, limit: int) -> list[str]:
        return [_entry("messages", i) for i in range(min(limit, 3))]


@pytest.fixture
def workflows(monkeypatch: pytest.MonkeyPatch) -> _Workflows:
    store: Final = _Workflows()
    original: Final = rust_database.repository
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(
        rust_database, "repository", lambda kind: store if kind is RustWorkflowRepository else original(kind)
    )
    return store


def _client(role: LitellmUserRoles = _USER, *, impersonating: bool = False) -> TestClient:
    caller: Final = UserAPIKeyAuth(user_role=role).model_copy(
        update={"token": "owner", "impersonated_by": "service" if impersonating else None}
    )
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller
    return TestClient(app)


def test_created_run_preserves_the_owner_documents_and_absent_relations(workflows: _Workflows) -> None:
    body: Final = {"workflow_type": "sample", "input": {"a": [1, None]}, "metadata": {}}
    response: Final = _client().post(_BASE, json=body)
    assert response.status_code == 200
    row: Final = response.json()
    assert row["created_by"] == "owner"
    assert {key: row[key] for key in body} == body
    assert row["events"] is None and row["messages"] is None


def test_workflow_creation_requires_a_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    assert _client().post(_BASE, json={"workflow_type": "sample"}).status_code == 500


def test_an_impersonated_caller_cannot_use_the_service_keys_runs(workflows: _Workflows) -> None:
    client: Final = _client(impersonating=True)
    assert client.get(_BASE).json() == {"runs": [], "count": 0}
    assert client.post(_BASE, json={"workflow_type": "sample"}).status_code == 403
    assert client.get(_RUN).status_code == 404


@pytest.mark.parametrize(
    ("query", "expected"),
    (
        ("", ["pending", "paused", "running"]),
        ("status=paused", ["paused"]),
        ("status=running,%20paused", ["paused", "running"]),
        ("workflow_type=other", []),
        ("workflow_type=sample&limit=1", ["pending"]),
    ),
)
def test_list_filters_status_and_type_before_applying_the_limit(
    workflows: _Workflows, query: str, expected: list[str]
) -> None:
    result: Final = _client().get(f"{_BASE}?{query}").json()
    assert [run["status"] for run in result["runs"]] == expected
    assert result["count"] == len(expected)


@pytest.mark.parametrize(
    ("role", "read", "write"), ((_USER, False, False), (_VIEWER, True, False), (_ADMIN, True, True))
)
@pytest.mark.parametrize("other", ["other", None])
def test_only_administrators_can_change_other_or_unowned_runs(
    workflows: _Workflows, role: LitellmUserRoles, read: bool, write: bool, other: str | None
) -> None:
    workflows.owner = other
    client: Final = _client(role)
    assert client.get(_BASE).json()["count"] == (3 if read else 0)
    for suffix in ("", "/events", "/messages"):
        assert client.get(_RUN + suffix).status_code == (200 if read else 404)
    assert client.patch(_RUN, json={"status": "completed"}).status_code == (200 if write else 404)
    for path, body in (("events", _EVENT), ("messages", _MESSAGE)):
        assert client.post(f"{_RUN}/{path}", json=body).status_code == (200 if write else 404)
    assert workflows.status == ("running" if write else "pending")


def test_empty_patch_and_unknown_runs_are_rejected(workflows: _Workflows) -> None:
    client: Final = _client()
    assert client.patch(_RUN, json={}).status_code == 400
    assert client.patch(_RUN, json={"status": "completed"}).json()["status"] == "completed"
    for suffix in ("", "/events", "/messages"):
        assert client.get(_BASE + "/unknown" + suffix).status_code == 404
    for path, body in (("events", _EVENT), ("messages", _MESSAGE)):
        assert client.post(f"{_BASE}/unknown/{path}", json=body).status_code == 404


@pytest.mark.parametrize("what", ["events", "messages"])
@pytest.mark.parametrize(("conflicts", "status"), [(0, 200), (1, 200), (4, 200), (5, 409)])
def test_concurrent_appends_retry_only_sequence_collisions(
    workflows: _Workflows, what: str, conflicts: int, status: int
) -> None:
    client: Final = _client()
    workflows.conflicts = conflicts
    body: Final = _EVENT if what == "events" else _MESSAGE
    response: Final = client.post(f"{_RUN}/{what}", json=body)
    assert response.status_code == status
    if status == 200:
        assert response.json()["sequence_number"] == 5
        assert response.json()["run"] is None
    assert workflows.status == ("running" if what == "events" and status == 200 else "pending")
    workflows.failure = True
    assert client.post(f"{_RUN}/{what}", json=body).status_code == 500


@pytest.mark.parametrize("what", ["events", "messages"])
@pytest.mark.parametrize("limit", [1, 3])
def test_history_is_limited_and_ordered(workflows: _Workflows, what: str, limit: int) -> None:
    result: Final = _client().get(f"{_RUN}/{what}?limit={limit}").json()
    assert result["count"] == limit
    assert [entry["sequence_number"] for entry in result[what]] == list(range(limit))


@pytest.mark.parametrize(
    ("event", "status"),
    [
        ("step.started", "running"),
        ("step.failed", "failed"),
        ("hook.waiting", "paused"),
        ("hook.received", "running"),
        ("custom", "pending"),
    ],
)
def test_event_transitions_are_visible_on_the_next_read(workflows: _Workflows, event: str, status: str) -> None:
    client: Final = _client()
    assert client.post(_RUN + "/events", json={**_EVENT, "event_type": event}).status_code == 200
    assert client.get(_RUN).json()["status"] == status
