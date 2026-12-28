"""The four guardrail read routes for a caller who holds `guardrail.read` or `guardrail.submission.read`."""

import json
import sys
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.guardrails import guardrail_endpoints
from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
from litellm.proxy.management.roles.authorize import opened_by_role, widened_by_roles
from litellm.proxy.management.roles.permissions import Permission
from litellm.redis.stores.auth_cache import AuthObject

pytestmark = pytest.mark.usefixtures("row_stores")

SECRET: Final = "zqhidden"
CREATED: Final = datetime(2026, 1, 2, tzinfo=timezone.utc)


class _Row(SimpleNamespace):
    def __iter__(self) -> Iterator[tuple[str, object]]:
        return iter(vars(self).items())


def _row(guardrail_id: str, team_id: str | None, status: str = "active") -> _Row:
    return _Row(
        guardrail_id=guardrail_id,
        guardrail_name=f"name-{guardrail_id}",
        team_id=team_id,
        status=status,
        litellm_params={
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": f"https://{SECRET}-{guardrail_id}.example.com",
            "headers": {"X-Token": f"{SECRET}-{guardrail_id}"},
        },
        guardrail_info={
            "description": f"about {guardrail_id}",
            "submitted_by_email": f"{guardrail_id}@example.com",
            "submitted_by_user_id": f"user-{guardrail_id}",
            "note": f"{SECRET}-note-{guardrail_id}",
        },
        submitted_at=CREATED,
        reviewed_at=None,
        created_at=CREATED,
        updated_at=CREATED,
    )


ROWS: Final = (
    _row("mine", "team-mine"),
    _row("theirs", "team-theirs"),
    _row("waiting", "team-theirs", "pending_review"),
)


class _Table:
    async def find_many(self, where: dict[str, object], order: object = None) -> Sequence[SimpleNamespace]:
        if "status" in where:
            return [row for row in ROWS if row.status == where["status"]]
        team: Final = where["team_id"]
        return [row for row in ROWS if row.team_id is not None and ("in" not in team or row.team_id in team["in"])]

    async def find_unique(self, where: dict[str, object]) -> SimpleNamespace | None:
        return next((row for row in ROWS if row.guardrail_id == where["guardrail_id"]), None)


def _stored(row: SimpleNamespace) -> dict[str, object]:
    return {
        name: getattr(row, name)
        for name in (
            "guardrail_id",
            "guardrail_name",
            "team_id",
            "litellm_params",
            "guardrail_info",
            "created_at",
            "updated_at",
        )
    }


def _refuse() -> None:
    raise HTTPException(status_code=403, detail="Only proxy admin")


def _client(
    monkeypatch: pytest.MonkeyPatch,
    *permissions: Permission,
    main_allows_details: bool = False,
    main_allows_list: bool = True,
) -> TestClient:
    """What today's rules open. They refuse a view-only user the list, and everyone but an admin the details."""
    monkeypatch.setattr(
        proxy_server, "prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_guardrailstable=_Table()))
    )
    cache: Final = UserApiKeyCache()
    cache.set_cache(key=AuthObject.user("u"), value=LiteLLM_UserTable(user_id="u", teams=["team-mine"]).model_dump())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    # guardrails other tests left loaded in this process would be listed too
    monkeypatch.setattr(IN_MEMORY_GUARDRAIL_HANDLER, "list_in_memory_guardrails", list)

    caller: Final = UserAPIKeyAuth(user_id="u", user_role=LitellmUserRoles.INTERNAL_USER).with_role_permissions(
        frozenset(permissions)
    )

    async def auth(request: Request) -> UserAPIKeyAuth:
        path: Final = request.url.path
        allowed: Final = (
            main_allows_list
            if path == "/v2/guardrails/list"
            else main_allows_details or path.startswith("/guardrails/submissions")
        )
        widened_by_roles((lambda: True) if allowed else _refuse, request, caller)()
        return caller

    app: Final = FastAPI()
    app.include_router(guardrail_endpoints.router)
    app.dependency_overrides[user_api_key_auth] = auth
    return TestClient(app)


def test_the_list_gains_other_teams_guardrails_without_their_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    before: Final = _client(monkeypatch).get("/v2/guardrails/list").json()["guardrails"]
    after: Final = _client(monkeypatch, Permission.GUARDRAIL_READ).get("/v2/guardrails/list")
    listed: Final = after.json()["guardrails"]

    assert [each["guardrail_id"] for each in before] == ["mine"]
    assert listed[:1] == before
    assert [each["guardrail_id"] for each in listed[1:]] == ["theirs"]
    assert f"{SECRET}-theirs" not in after.text and f"{SECRET}-note-theirs" not in after.text
    assert "example.com" not in str(listed[1:])
    assert listed[1]["litellm_params"]["guardrail"] == "generic_guardrail_api"
    assert listed[1]["guardrail_info"] == {"description": "about theirs"}
    assert listed[1]["guardrail_definition_location"] == "db"


@pytest.mark.parametrize("main_allows_list, own", [(True, ["mine"]), (False, [])])
def test_a_picker_is_listed_only_what_it_was_without_the_role(
    monkeypatch: pytest.MonkeyPatch, main_allows_list: bool, own: list[str]
) -> None:
    before: Final = _client(monkeypatch).get("/v2/guardrails/list").json()["guardrails"]
    holder: Final = _client(monkeypatch, Permission.GUARDRAIL_READ, main_allows_list=main_allows_list)

    picked: Final = holder.get("/v2/guardrails/list", params={"usable_only": "true"}).json()["guardrails"]

    assert [each["guardrail_id"] for each in picked] == own
    assert picked == (before if main_allows_list else [])


@pytest.mark.parametrize("query", ["", "?usable_only=false"])
def test_a_role_still_widens_the_list_unless_only_the_usable_ones_are_asked_for(
    monkeypatch: pytest.MonkeyPatch, query: str
) -> None:
    holder: Final = _client(monkeypatch, Permission.GUARDRAIL_READ)
    listed: Final = holder.get(f"/v2/guardrails/list{query}").json()["guardrails"]
    assert [each["guardrail_id"] for each in listed] == ["mine", "theirs"]


@pytest.mark.parametrize("query", ["", "?usable_only=true", "?usable_only=false"])
def test_without_a_role_the_parameter_changes_nothing(monkeypatch: pytest.MonkeyPatch, query: str) -> None:
    client: Final = _client(monkeypatch)
    plain: Final = client.get("/v2/guardrails/list")
    asked: Final = client.get(f"/v2/guardrails/list{query}")
    assert (asked.status_code, asked.headers.items(), asked.content) == (200, plain.headers.items(), plain.content)


@pytest.mark.parametrize("value", ["zz", ""])
def test_a_value_that_is_no_boolean_is_refused(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    refused: Final = _client(monkeypatch).get(f"/v2/guardrails/list?usable_only={value}")
    assert refused.status_code == 422
    assert refused.json()["detail"][0]["loc"] == ["query", "usable_only"]


def test_the_picker_parameter_is_in_the_api_schema_as_a_boolean() -> None:
    app: Final = FastAPI()
    app.include_router(guardrail_endpoints.router)
    (parameter,) = app.openapi()["paths"]["/v2/guardrails/list"]["get"]["parameters"]
    assert (parameter["name"], parameter["in"], parameter["required"]) == ("usable_only", "query", False)
    assert (parameter["schema"]["type"], parameter["schema"]["default"]) == ("boolean", False)


def test_submissions_show_own_teams_as_before_and_others_without_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    before: Final = _client(monkeypatch).get("/guardrails/submissions").json()
    after: Final = _client(monkeypatch, Permission.GUARDRAIL_SUBMISSION_READ).get("/guardrails/submissions").json()
    seen: Final = {each["guardrail_id"]: each for each in after["submissions"]}

    assert seen["mine"] == before["submissions"][0]
    assert set(seen) == {"mine", "theirs", "waiting"}
    assert after["summary"] == {"total": 3, "pending_review": 1, "active": 2, "rejected": 0}
    assert SECRET not in str(seen["theirs"])
    assert seen["theirs"]["submitted_by_user_id"] is None
    for guardrail_id in ("theirs", "waiting"):
        assert seen[guardrail_id]["submitted_by_email"] is None
        assert seen[guardrail_id]["guardrail_info"] == {"description": f"about {guardrail_id}"}


def test_a_submission_shows_its_address_and_sender_only_until_it_is_decided(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Final = _client(monkeypatch, Permission.GUARDRAIL_SUBMISSION_READ)
    waiting: Final = client.get("/guardrails/submissions/waiting").json()
    decided: Final = client.get("/guardrails/submissions/theirs").json()

    assert waiting["litellm_params"]["api_base"] == f"https://{SECRET}-waiting.example.com"
    assert "headers" not in waiting["litellm_params"]
    assert (waiting["submitted_by_user_id"], waiting["submitted_by_email"]) == ("user-waiting", None)
    assert "api_base" not in decided["litellm_params"]
    assert decided["submitted_by_user_id"] is None


def test_a_list_only_a_role_opens_has_no_settings_at_all(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "ROWS", (_row("shared", None), *ROWS))
    client: Final = _client(monkeypatch, Permission.GUARDRAIL_READ, main_allows_list=False)
    loaded: Final = _stored(_row("from-file", None))
    monkeypatch.setattr(IN_MEMORY_GUARDRAIL_HANDLER, "list_in_memory_guardrails", lambda: [loaded])

    listed: Final = client.get("/v2/guardrails/list")

    assert [each["guardrail_id"] for each in listed.json()["guardrails"]] == ["shared", "mine", "theirs", "from-file"]
    assert SECRET not in listed.text


@pytest.mark.parametrize(
    "query, found",
    [
        ({"search": SECRET}, []),
        ({"search": "about theirs"}, ["theirs"]),
        ({"search": "name-waiting"}, ["waiting"]),
        ({"team_id": "team-theirs"}, ["theirs", "waiting"]),
        ({"status": "pending_review"}, ["waiting"]),
    ],
)
def test_filters_look_only_at_what_a_role_holder_may_see(
    monkeypatch: pytest.MonkeyPatch, query: dict[str, str], found: list[str]
) -> None:
    client: Final = _client(monkeypatch, Permission.GUARDRAIL_SUBMISSION_READ)
    response: Final = client.get("/guardrails/submissions", params=query)
    assert [each["guardrail_id"] for each in response.json()["submissions"]] == found


def test_a_search_of_unparsed_notes_reads_another_teams_description_only(monkeypatch: pytest.MonkeyPatch) -> None:
    rows: Final = (_row("mine", "team-mine"), _row("theirs", "team-theirs"))
    for row in rows:
        row.guardrail_info = json.dumps(row.guardrail_info)
    monkeypatch.setattr(sys.modules[__name__], "ROWS", rows)
    client: Final = _client(monkeypatch, Permission.GUARDRAIL_SUBMISSION_READ)

    def found(search: str) -> list[str]:
        body: Final = client.get("/guardrails/submissions", params={"search": search}).json()
        return [each["guardrail_id"] for each in body["submissions"]]

    assert found(f"{SECRET}-note") == ["mine"]
    assert found("about theirs") == ["theirs"]


def test_the_list_gains_another_teams_config_guardrail_without_its_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: Final = {
        "guardrail_id": "from-file",
        "guardrail_name": "name-from-file",
        "team_id": "team-theirs",
        "litellm_params": {"guardrail": "generic_guardrail_api", "mode": "pre_call", "api_base": f"https://{SECRET}"},
        "guardrail_info": {"description": "about the file one", "note": SECRET},
    }

    def listed(*permissions: Permission) -> list[dict[str, object]]:
        client: Final = _client(monkeypatch, *permissions)
        monkeypatch.setattr(IN_MEMORY_GUARDRAIL_HANDLER, "list_in_memory_guardrails", lambda: [loaded])
        response: Final = client.get("/v2/guardrails/list")
        return [each for each in response.json()["guardrails"] if each["guardrail_id"] == "from-file"]

    assert listed() == []
    seen = listed(Permission.GUARDRAIL_READ)
    assert [(each["guardrail_definition_location"], each["guardrail_info"]) for each in seen] == [
        ("config", {"description": "about the file one"})
    ]
    assert "api_base" not in seen[0]["litellm_params"]
    assert SECRET not in str(seen)


@pytest.mark.parametrize("path", ["/guardrails/submissions?team_id=team-theirs", "/guardrails/submissions/theirs"])
def test_no_other_permission_shows_another_teams_submissions(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    client: Final = _client(monkeypatch, *(set(Permission) - {Permission.GUARDRAIL_SUBMISSION_READ}))
    assert client.get(path).status_code == 403


def test_each_read_permission_shows_only_its_own_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    def seen(permission: Permission) -> tuple[list[str], list[str], int, int]:
        client: Final = _client(monkeypatch, permission)
        listed: Final = client.get("/v2/guardrails/list").json()["guardrails"]
        submitted: Final = client.get("/guardrails/submissions").json()["submissions"]
        return (
            [each["guardrail_id"] for each in listed],
            [each["guardrail_id"] for each in submitted],
            client.get("/guardrails/theirs/info").status_code,
            client.get("/guardrails/waiting/info").status_code,
        )

    assert seen(Permission.GUARDRAIL_READ) == (["mine", "theirs"], ["mine"], 200, 404)
    assert seen(Permission.GUARDRAIL_SUBMISSION_READ) == (["mine"], ["mine", "theirs", "waiting"], 403, 403)


@pytest.mark.parametrize("suffix", ["", "/info"])
def test_details_opened_by_a_role_have_no_settings(monkeypatch: pytest.MonkeyPatch, suffix: str) -> None:
    response: Final = _client(monkeypatch, Permission.GUARDRAIL_READ).get(f"/guardrails/theirs{suffix}")

    assert response.status_code == 200
    assert SECRET not in response.text
    assert response.json() == {
        "guardrail_id": "theirs",
        "guardrail_name": "name-theirs",
        "created_at": "2026-01-02T00:00:00+00:00",
        "updated_at": "2026-01-02T00:00:00+00:00",
        "litellm_params": {
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
        },
        "guardrail_info": {"description": "about theirs"},
        "guardrail_definition_location": "db",
    }


def test_details_that_main_already_lets_the_caller_read_are_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Final = _client(monkeypatch, Permission.GUARDRAIL_READ, main_allows_details=True)
    response: Final = client.get("/guardrails/theirs")

    assert response.json()["litellm_params"]["api_base"] == f"https://{SECRET}-theirs.example.com"


def test_only_a_refusal_that_a_role_overrides_counts_as_opened_by_role() -> None:
    caller: Final = UserAPIKeyAuth().with_role_permissions(frozenset({Permission.GUARDRAIL_READ}))
    for rule, expected in ((lambda: True, False), (_refuse, True)):
        request = Request({"type": "http", "endpoint": guardrail_endpoints.get_guardrail_info})  # rebind-ok: loop
        widened_by_roles(rule, request, caller)()
        assert opened_by_role(request) is expected
