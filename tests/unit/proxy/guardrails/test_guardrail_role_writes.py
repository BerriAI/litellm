"""Creating, changing, deleting and reviewing guardrails with a role."""

import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Final
from unittest.mock import ANY

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_AuditLogs, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.guardrails import guardrail_endpoints
from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
from litellm.proxy.management.roles.authorize import widened_by_roles
from litellm.proxy.management.roles.permissions import Permission
from litellm.proxy.management_helpers import audit_logs
from litellm.types.guardrails import SupportedGuardrailIntegrations
from tests.unit.proxy.rust_auth_stores import RustAuthStores

SECRET: Final = "zqhidden"
SAVED: Final = datetime(2026, 1, 2, tzinfo=timezone.utc)
ADMIN_CAN_SEE: Final = "a proxy admin can see why"
REAL_TEAM_IDS: Final = guardrail_endpoints._get_user_team_ids
FILTER: Final = {"guardrail": "litellm_content_filter", "mode": "pre_call"}
REMOTE: Final = {"guardrail": "generic_guardrail_api", "mode": "pre_call", "api_base": f"https://{SECRET}.example.com"}
NEW: Final = {"guardrail": {"guardrail_name": "new", "litellm_params": FILTER}}


class _Row(SimpleNamespace):
    def __iter__(self):
        return iter(vars(self).items())


def _row(guardrail_id: str, params: dict[str, object], **fields: object) -> _Row:
    return _Row(
        **{
            "guardrail_id": guardrail_id,
            "guardrail_name": f"name-{guardrail_id}",
            "team_id": "team-theirs",
            "status": "active",
            "litellm_params": dict(params),
            "guardrail_info": {"description": "d", "submitted_by_user_id": "someone", "note": SECRET},
            "created_at": SAVED,
            "updated_at": SAVED,
            "submitted_at": SAVED,
            "reviewed_at": None,
            **fields,
        }
    )


def _as_stored(data: dict[str, object]) -> dict[str, object]:
    """The database hands JSON columns back parsed."""
    return {
        name: json.loads(value) if name in ("litellm_params", "guardrail_info") else value
        for name, value in data.items()
    }


def _matches(stored: object, wanted: object) -> bool:
    if isinstance(wanted, dict) and isinstance(stored, datetime):
        return stored < wanted["lt"]
    return stored == wanted


class _Table:
    def __init__(self, *rows: _Row) -> None:
        self.rows: Final = {row.guardrail_id: row for row in rows}
        self.writes: Final[list[tuple[str, dict[str, object]]]] = []
        self.broken: str | None = None

    def _fail(self, operation: str) -> None:
        if self.broken == operation:
            raise RuntimeError(f"database said {SECRET}")

    async def find_many(self, **query: object) -> list[_Row]:
        return list(self.rows.values())

    async def find_unique(self, where: dict[str, object]) -> _Row | None:
        self._fail("read")
        return next(
            (row for row in self.rows.values() if all(_matches(getattr(row, k), v) for k, v in where.items())), None
        )

    async def create(self, data: dict[str, object]) -> _Row:
        self._fail("create")
        self.writes.append(("create", {}))
        row: Final = _Row(**{"guardrail_id": "created", "status": "active", "team_id": None, **_as_stored(data)})
        self.rows[row.guardrail_id] = row
        return row

    async def update(self, where: dict[str, object], data: dict[str, object]) -> _Row | None:
        self._fail("update")
        self.writes.append(("update", where))
        row: Final = await self.find_unique(where)
        if row is not None:
            vars(row).update(_as_stored(data))
        return row

    async def delete(self, where: dict[str, object]) -> None:
        self._fail("delete")
        self.writes.append(("delete", where))
        self.rows.pop(str(where["guardrail_id"]), None)


class _Memory:
    def __init__(self) -> None:
        self.loaded: Final[list[object]] = []
        self.refuse: Callable[[], None] = lambda: None

    def load(self, guardrail: object, **_: object) -> None:  # kwargs-ok: stands in for two loaders
        self.refuse()
        self.loaded.append(guardrail)


def _client(
    monkeypatch: pytest.MonkeyPatch,
    table: _Table,
    *permissions: Permission,
    role: LitellmUserRoles = LitellmUserRoles.INTERNAL_USER,
    teams: tuple[str, ...] = (),
    memory: _Memory | None = None,
    user_id: str | None = "u",
    team_id: str | None = None,
) -> TestClient:
    database: Final = SimpleNamespace(litellm_guardrailstable=table)
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=database, writer_db=database))
    loader: Final = memory or _Memory()
    monkeypatch.setattr(IN_MEMORY_GUARDRAIL_HANDLER, "initialize_guardrail", loader.load)
    monkeypatch.setattr(IN_MEMORY_GUARDRAIL_HANDLER, "sync_guardrail_from_db", loader.load)
    monkeypatch.setattr(IN_MEMORY_GUARDRAIL_HANDLER, "delete_in_memory_guardrail", lambda guardrail_id: None)

    async def team_ids(caller: UserAPIKeyAuth, *, fresh: bool = False) -> list[str]:
        return list(teams)

    monkeypatch.setattr(guardrail_endpoints, "_get_user_team_ids", team_ids)
    signed_in: Final = UserAPIKeyAuth(user_id=user_id, team_id=team_id, key_alias="ci-bot", user_role=role)
    caller: Final = signed_in.with_role_permissions(frozenset(permissions))
    app: Final = FastAPI()
    app.include_router(guardrail_endpoints.router)
    app.dependency_overrides[user_api_key_auth] = lambda: caller
    return TestClient(app)


REVIEW: Final = (Permission.GUARDRAIL_SUBMISSION_READ, Permission.GUARDRAIL_SUBMISSION_APPROVE)
REQUESTS: Final = (
    ("POST", "/guardrails", NEW, "Admin access required to manage guardrails", Permission.GUARDRAIL_CREATE),
    ("DELETE", "/guardrails/one", None, "Admin access required to manage guardrails", Permission.GUARDRAIL_DELETE),
    (
        "PATCH",
        "/guardrails/one",
        {"litellm_params": {"default_on": True}},
        "Admin access required to manage guardrails",
        Permission.GUARDRAIL_UPDATE,
    ),
    (
        "POST",
        "/guardrails/submissions/waiting/approve",
        None,
        "Admin access required",
        Permission.GUARDRAIL_SUBMISSION_APPROVE,
    ),
    (
        "POST",
        "/guardrails/submissions/waiting/reject",
        None,
        "Admin access required",
        Permission.GUARDRAIL_SUBMISSION_APPROVE,
    ),
)


def _rows() -> _Table:
    return _Table(_row("one", FILTER), _row("waiting", REMOTE, status="pending_review"))


@pytest.mark.parametrize("method, path, body, refusal, opens", REQUESTS)
def test_each_route_opens_to_its_own_permission_and_no_other(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str, body: object, refusal: str, opens: Permission
) -> None:
    for permission in Permission:
        table: Final = _rows()
        query: Final = {"expected_updated_at": SAVED.isoformat()} if "submissions" in path else None
        # a reviewer also needs to read the submission, which opens no write by itself
        held: Final = {permission, Permission.GUARDRAIL_SUBMISSION_READ}
        response: Final = _client(monkeypatch, table, *held).request(method, path, json=body, params=query)
        if permission == opens:
            assert response.status_code == 200, (permission, response.text)
            assert table.writes
        else:
            assert (permission, response.status_code, response.json()) == (permission, 403, {"detail": refusal})
            assert table.writes == []


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_deciding_a_submission_takes_reading_it_too(monkeypatch: pytest.MonkeyPatch, decision: str) -> None:
    table: Final = _rows()
    response: Final = _client(monkeypatch, table, Permission.GUARDRAIL_SUBMISSION_APPROVE).post(
        f"/guardrails/submissions/waiting/{decision}", params={"expected_updated_at": SAVED.isoformat()}
    )
    assert response.status_code == 403
    assert "Missing: guardrail.submission.read" in response.text
    assert table.writes == []


def test_replacing_a_guardrail_whole_stays_a_proxy_admins(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Final = _client(monkeypatch, _rows(), *Permission)
    response: Final = client.put("/guardrails/one", json=NEW)
    assert response.status_code == 403


@pytest.mark.parametrize(
    "extra", [{"api_base": "https://example.com"}, {"api_key": "os.environ/X"}, {"guardrail": "generic_guardrail_api"}]
)
def test_a_role_creates_only_what_runs_inside_the_gateway(
    monkeypatch: pytest.MonkeyPatch, extra: dict[str, object]
) -> None:
    table: Final = _Table()
    body: Final = {"guardrail": {"guardrail_name": "new", "litellm_params": {**FILTER, **extra}}}
    response: Final = _client(monkeypatch, table, Permission.GUARDRAIL_CREATE).post("/guardrails", json=body)

    assert response.status_code == 403
    assert response.json() == {"detail": {"error": "Only a proxy admin can do this. No role includes it."}}
    assert table.writes == []


def test_a_role_is_answered_without_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    body: Final = {"guardrail": {"guardrail_name": "new", "litellm_params": {**FILTER, "blocked_words": []}}}
    created: Final = _client(monkeypatch, _Table(), Permission.GUARDRAIL_CREATE).post("/guardrails", json=body)
    table: Final = _Table(_row("one", {**REMOTE, "api_key": SECRET}))
    patched: Final = _client(monkeypatch, table, Permission.GUARDRAIL_UPDATE).patch(
        "/guardrails/one", json={"litellm_params": {"default_on": True}}
    )

    assert "blocked_words" not in created.json()["litellm_params"]
    assert patched.status_code == 200, patched.text
    assert SECRET not in patched.text
    assert "api_base" not in patched.json()["litellm_params"]
    assert patched.json()["litellm_params"]["default_on"] is True
    assert table.rows["one"].guardrail_info["note"] == SECRET


def test_a_role_patch_keeps_the_notes_it_was_never_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    table: Final = _Table(_row("one", FILTER))
    response: Final = _client(monkeypatch, table, Permission.GUARDRAIL_UPDATE).patch(
        "/guardrails/one", json={"guardrail_info": {"description": "new words"}}
    )

    assert response.status_code == 200, response.text
    assert table.rows["one"].guardrail_info == {
        "description": "new words",
        "submitted_by_user_id": "someone",
        "note": SECRET,
    }


@pytest.mark.parametrize(
    "body",
    [{"guardrail_name": "renamed"}, {"litellm_params": {"api_key": "k"}}],
    ids=["rename", "credential"],
)
def test_a_role_patch_beyond_behavior_is_refused(monkeypatch: pytest.MonkeyPatch, body: object) -> None:
    table: Final = _rows()
    response: Final = _client(monkeypatch, table, Permission.GUARDRAIL_UPDATE).patch("/guardrails/one", json=body)
    assert (response.status_code, table.writes) == (403, [])


def test_a_role_patch_of_a_row_with_no_save_time_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    table: Final = _Table(_row("one", FILTER, updated_at=None))
    response: Final = _client(monkeypatch, table, Permission.GUARDRAIL_UPDATE).patch(
        "/guardrails/one", json={"litellm_params": {"default_on": True}}
    )
    assert (response.status_code, table.writes) == (409, [])


def _saved_by_someone_else(table: _Table) -> None:
    table.rows["one"].updated_at = table.rows["one"].updated_at + timedelta(seconds=1)


def test_a_role_patch_that_loses_a_race_is_not_saved_or_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    table: Final = _Table(_row("one", FILTER))
    memory: Final = _Memory()
    client: Final = _client(monkeypatch, table, Permission.GUARDRAIL_UPDATE, memory=memory)
    first_read: Final = table.find_unique

    async def read_then_lose(where: dict[str, object]) -> _Row | None:
        row: Final = await first_read(where)
        if "updated_at" in where or row is None:
            return row
        before: Final = _Row(**vars(row))
        _saved_by_someone_else(table)
        monkeypatch.setattr(table, "find_unique", first_read)
        return before

    monkeypatch.setattr(table, "find_unique", read_then_lose)
    response: Final = client.patch("/guardrails/one", json={"litellm_params": {"default_on": True}})

    assert response.status_code == 409
    assert response.json() == {"detail": "This guardrail changed while you were editing it. Reload it and try again."}
    assert table.rows["one"].litellm_params == FILTER
    assert memory.loaded == []


@pytest.mark.parametrize("someone_saved_after", [False, True])
def test_a_save_that_cannot_be_loaded_is_undone_only_if_nobody_saved_after_it(
    monkeypatch: pytest.MonkeyPatch, someone_saved_after: bool
) -> None:
    table: Final = _Table(_row("one", FILTER))
    memory: Final = _Memory()

    def refuse() -> None:
        if someone_saved_after:
            _saved_by_someone_else(table)
        raise ValueError(f"bad setting {SECRET}")

    memory.refuse = refuse
    response: Final = _client(monkeypatch, table, Permission.GUARDRAIL_UPDATE, memory=memory).patch(
        "/guardrails/one", json={"litellm_params": {"default_on": True}}
    )

    assert response.status_code == 422
    assert response.json() == {"detail": f"Invalid guardrail configuration, update rejected: {ADMIN_CAN_SEE}"}
    assert table.rows["one"].litellm_params.get("default_on", False) is someone_saved_after


def test_a_role_whose_signer_update_is_rejected_is_not_shown_the_stored_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    signer: Final = {
        "guardrail": "mcp_jwt_signer",
        "mode": "pre_mcp_call",
        "end_user_token_header": f"x-litellm-{SECRET}",
    }
    table: Final = _Table(_row("one", signer))
    edit: Final = {"litellm_params": {"mode": ["pre_mcp_call"]}}

    by_role: Final = _client(monkeypatch, table, Permission.GUARDRAIL_UPDATE).patch("/guardrails/one", json=edit)
    by_admin: Final = _client(monkeypatch, table, role=LitellmUserRoles.PROXY_ADMIN).patch("/guardrails/one", json=edit)

    assert by_role.json() == {"detail": f"Invalid guardrail configuration, update rejected: {ADMIN_CAN_SEE}"}
    assert (by_admin.status_code, "end_user_token_header" in by_admin.text) == (422, True)
    assert table.writes == []


@pytest.mark.parametrize(
    "operation, method, path, body, status",
    [
        ("create", "POST", "/guardrails", NEW, 500),
        ("delete", "DELETE", "/guardrails/one", None, 500),
        ("read", "DELETE", "/guardrails/one", None, 500),
        ("update", "PATCH", "/guardrails/one", {"litellm_params": {"default_on": True}}, 500),
        ("update", "POST", "/guardrails/submissions/waiting/approve", None, 500),
        ("update", "POST", "/guardrails/submissions/waiting/reject", None, 500),
    ],
)
def test_a_role_holder_never_reads_an_exceptions_text(
    monkeypatch: pytest.MonkeyPatch, operation: str, method: str, path: str, body: object, status: int
) -> None:
    table: Final = _rows()
    table.broken = operation
    client: Final = _client(monkeypatch, table, *Permission)
    response: Final = client.request(method, path, json=body, params={"expected_updated_at": SAVED.isoformat()})

    assert (response.status_code, response.json()) == (status, {"detail": ADMIN_CAN_SEE})


@pytest.mark.parametrize(
    "path, status",
    [("/guardrails", 400), ("/guardrails/submissions/waiting/approve", 200)],
)
def test_a_role_holder_never_reads_why_a_guardrail_did_not_load(
    monkeypatch: pytest.MonkeyPatch, path: str, status: int
) -> None:
    memory: Final = _Memory()

    def refuse() -> None:
        raise ValueError(f"bad setting {SECRET}")

    memory.refuse = refuse
    client: Final = _client(monkeypatch, _rows(), *Permission, memory=memory)
    response: Final = client.post(path, json=NEW, params={"expected_updated_at": SAVED.isoformat()})

    assert response.status_code == status, response.text
    assert ADMIN_CAN_SEE in response.text
    assert SECRET not in response.text


@pytest.mark.parametrize(
    "caller",
    [{"user_id": "someone"}, {"teams": ("team-theirs",)}, {"user_id": None}],
    ids=["own", "own_team", "nobody"],
)
def test_nobody_reviews_what_could_be_their_own(monkeypatch: pytest.MonkeyPatch, caller: dict[str, object]) -> None:
    for decision in ("approve", "reject"):
        table: Final = _rows()
        client: Final = _client(monkeypatch, table, *REVIEW, **caller)
        response: Final = client.post(
            f"/guardrails/submissions/waiting/{decision}", params={"expected_updated_at": SAVED.isoformat()}
        )
        assert (response.status_code, table.writes) == (403, [])


@pytest.mark.parametrize("every_team, approved", [(False, 200), (True, 403)], ids=["own-team", "every-team"])
def test_the_all_teams_setting_leaves_approval_to_a_proxy_admin(
    monkeypatch: pytest.MonkeyPatch, every_team: bool, approved: int
) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"team_guardrails_apply_to_all_teams": every_team})
    seen: Final = {"expected_updated_at": SAVED.isoformat()}
    for decision, status in (("approve", approved), ("reject", 200)):
        client: Final = _client(monkeypatch, _rows(), *REVIEW)
        response: Final = client.post(f"/guardrails/submissions/waiting/{decision}", params=seen)
        assert response.status_code == status, response.text


def test_a_proxy_admin_approves_with_the_all_teams_setting_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {"team_guardrails_apply_to_all_teams": True})
    client: Final = _client(monkeypatch, _rows(), role=LitellmUserRoles.PROXY_ADMIN)

    assert client.post("/guardrails/submissions/waiting/approve").status_code == 200


def test_a_role_reviews_team_submissions_only(monkeypatch: pytest.MonkeyPatch) -> None:
    table: Final = _Table(_row("waiting", REMOTE, status="pending_review", team_id=None))
    response: Final = _client(monkeypatch, table, *REVIEW).post(
        "/guardrails/submissions/waiting/approve", params={"expected_updated_at": SAVED.isoformat()}
    )
    assert response.json() == {"detail": "Only team submissions can be reviewed by a role."}
    assert (response.status_code, table.writes) == (403, [])


@pytest.mark.parametrize(
    "query",
    [None, {"expected_updated_at": "2026-01-01T00:00:00+00:00"}, {"expected_updated_at": "yesterday"}],
    ids=["unsent", "stale", "unreadable"],
)
def test_a_reviewer_decides_only_the_submission_they_saw(
    monkeypatch: pytest.MonkeyPatch, query: dict[str, str] | None
) -> None:
    table: Final = _rows()
    response: Final = _client(monkeypatch, table, *REVIEW).post("/guardrails/submissions/waiting/approve", params=query)
    assert response.status_code == 409
    assert response.json() == {"detail": "This submission was changed or decided already. Reload it and try again."}
    assert table.writes == []


def test_a_decision_is_saved_only_over_the_row_that_was_read(monkeypatch: pytest.MonkeyPatch) -> None:
    table: Final = _rows()
    client: Final = _client(monkeypatch, table, *REVIEW)
    response: Final = client.post(
        "/guardrails/submissions/waiting/approve", params={"expected_updated_at": SAVED.isoformat()}
    )

    assert response.status_code == 200, response.text
    assert table.writes == [("update", {"guardrail_id": "waiting", "status": "pending_review", "updated_at": SAVED})]


@pytest.mark.parametrize(
    "method, path, body, where",
    [
        (
            "PATCH",
            "/guardrails/one",
            {"litellm_params": {"default_on": True}},
            {"guardrail_id": "one", "updated_at": {"lt": ANY}},
        ),
        ("POST", "/guardrails/submissions/waiting/approve", None, {"guardrail_id": "waiting"}),
        ("POST", "/guardrails/submissions/waiting/reject", None, {"guardrail_id": "waiting"}),
    ],
)
def test_a_proxy_admins_save_is_unconditional_and_answered_whole(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str, body: object, where: dict[str, object]
) -> None:
    table: Final = _rows()
    client: Final = _client(monkeypatch, table, role=LitellmUserRoles.PROXY_ADMIN)
    response: Final = client.request(method, path, json=body, params={"expected_updated_at": "yesterday"})

    assert response.status_code == 200, response.text
    assert table.writes == [("update", where)]
    assert "[hidden]" not in response.text


ROLE_READS: Final = ("/guardrails/one", "/guardrails/one/info", "/v2/guardrails/list", "PATCH")
SETTINGS: Final = {
    "mode": "pre_call",
    "default_on": False,
    "api_base": f"https://{SECRET}.example.com",
    "api_key": SECRET,
    "headers": {"X-Token": SECRET},
    "blocked_words": [{"keyword": SECRET, "action": "BLOCK"}],
    "violation_message_template": SECRET,
    "mask_request_content": True,
    "severity_threshold": "high",
}


def _read(client: TestClient, route: str) -> dict[str, object]:
    if route == "PATCH":
        answer: Final = client.patch("/guardrails/one", json={})
    else:
        answer = client.get(route)
    assert answer.status_code == 200, answer.text
    body: Final = answer.json()
    return next(each for each in body["guardrails"] if each["guardrail_id"] == "one") if "guardrails" in body else body


def _opened_by_role_alone(monkeypatch: pytest.MonkeyPatch, table: _Table, *permissions: Permission) -> TestClient:
    """As for someone today's rules refuse, whom only a role lets in."""
    client: Final = _client(monkeypatch, table, *permissions)
    caller: Final = UserAPIKeyAuth(user_id="u", user_role=LitellmUserRoles.INTERNAL_USER).with_role_permissions(
        frozenset(permissions)
    )

    def refuse() -> None:
        raise HTTPException(status_code=403, detail="Only proxy admin")

    async def auth(request: Request) -> UserAPIKeyAuth:
        widened_by_roles(refuse, request, caller)()
        return caller

    client.app.dependency_overrides[user_api_key_auth] = auth
    return client


@pytest.mark.parametrize("route", ROLE_READS)
@pytest.mark.parametrize("kind", sorted(kind.value for kind in SupportedGuardrailIntegrations))
def test_what_a_role_reads_can_be_sent_back_and_only_the_edit_is_saved(
    monkeypatch: pytest.MonkeyPatch, kind: str, route: str
) -> None:
    only_mode: Final = {SupportedGuardrailIntegrations.MCP_JWT_SIGNER.value: {"mode": "pre_mcp_call"}}.get(kind, {})
    table: Final = _Table(_row("one", {**SETTINGS, "guardrail": kind, **only_mode}))
    admin: Final = _client(monkeypatch, table, role=LitellmUserRoles.PROXY_ADMIN)
    assert admin.patch("/guardrails/one", json={}).status_code == 200
    before: Final = dict(table.rows["one"].litellm_params)
    notes: Final = dict(table.rows["one"].guardrail_info)
    client: Final = _opened_by_role_alone(monkeypatch, table, Permission.GUARDRAIL_READ, Permission.GUARDRAIL_UPDATE)

    read: Final = _read(client, route)
    assert SECRET not in str(read)
    same: Final = client.patch("/guardrails/one", json=read)
    assert same.status_code == 200, same.text
    assert (table.rows["one"].litellm_params, table.rows["one"].guardrail_info) == (before, notes)

    edited: Final = client.patch(
        "/guardrails/one", json={**read, "litellm_params": {**read["litellm_params"], "default_on": True}}
    )
    assert edited.status_code == 200, edited.text
    assert table.rows["one"].litellm_params == {**before, "default_on": True}
    assert table.rows["one"].guardrail_info == notes


def test_a_role_cannot_confirm_a_guess_at_a_setting_it_is_not_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    table: Final = _Table(_row("one", {**FILTER, "api_key": SECRET}))
    client: Final = _client(monkeypatch, table, Permission.GUARDRAIL_UPDATE)
    right: Final = client.patch("/guardrails/one", json={"litellm_params": {"api_key": SECRET}})
    wrong: Final = client.patch("/guardrails/one", json={"litellm_params": {"api_key": "guess"}})

    assert (right.status_code, right.json()) == (wrong.status_code, wrong.json())
    assert right.status_code == 403


def _look_teams_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reads the caller's teams from the user store, which holds no users here."""
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr(guardrail_endpoints, "_get_user_team_ids", REAL_TEAM_IDS)


@pytest.mark.parametrize("decision", ["approve", "reject"])
@pytest.mark.parametrize("key_team, status", [("team-theirs", 403), ("team-other", 200), (None, 200)])
def test_a_reviewer_with_no_user_row_counts_as_in_their_keys_team(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
    decision: str,
    key_team: str | None,
    status: int,
) -> None:
    client: Final = _client(monkeypatch, _rows(), *REVIEW, team_id=key_team)
    _look_teams_up(monkeypatch)

    response: Final = client.post(
        f"/guardrails/submissions/waiting/{decision}", params={"expected_updated_at": SAVED.isoformat()}
    )

    assert response.status_code == status, response.text


def test_a_submission_from_the_keys_own_team_needs_someone_else(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Final = _client(monkeypatch, _rows(), *REVIEW, teams=("team-other",), team_id="team-theirs")

    response: Final = client.post(
        "/guardrails/submissions/waiting/approve", params={"expected_updated_at": SAVED.isoformat()}
    )

    assert response.status_code == 403, response.text


def test_a_caller_with_no_user_row_is_in_no_team(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    client: Final = _client(monkeypatch, _rows(), team_id="team-theirs")
    _look_teams_up(monkeypatch)

    listed: Final = client.get("/guardrails/submissions")
    one: Final = client.get("/guardrails/submissions/waiting")

    assert (listed.status_code, listed.json()["submissions"]) == (200, [])
    assert one.status_code == 403


@pytest.mark.parametrize(
    "user_id, team_id, role, author",
    [
        ("u", "t", LitellmUserRoles.INTERNAL_USER, "u"),
        (None, "t", LitellmUserRoles.INTERNAL_USER, "t"),
        (None, None, LitellmUserRoles.INTERNAL_USER, "key:ci-bot"),
        (None, "t", LitellmUserRoles.PROXY_ADMIN, proxy_server.litellm_proxy_admin_name),
    ],
)
def test_a_guardrail_audit_row_records_who_made_the_change(
    monkeypatch: pytest.MonkeyPatch, user_id: str | None, team_id: str | None, role: LitellmUserRoles, author: str
) -> None:
    written: Final[list[LiteLLM_AuditLogs]] = []

    async def record(request_data: LiteLLM_AuditLogs) -> None:
        written.append(request_data)

    monkeypatch.setattr(audit_logs, "create_audit_log_for_update", record)
    monkeypatch.setattr(litellm, "store_audit_logs", True)
    # A proxy admin never carries permissions from roles.
    granted: Final = () if role == LitellmUserRoles.PROXY_ADMIN else (Permission.GUARDRAIL_DELETE,)
    client: Final = _client(monkeypatch, _rows(), *granted, user_id=user_id, team_id=team_id, role=role)

    assert client.delete("/guardrails/one").status_code == 200
    assert [row.changed_by for row in written] == [author]
