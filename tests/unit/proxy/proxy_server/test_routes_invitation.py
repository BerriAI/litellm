"""Pin tests for proxy_server.py invitation routes (PR3).

Routes covered:
- POST /invitation/new
- GET /invitation/info
- POST /invitation/update
- POST /invitation/delete
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractContextManager, asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import MappingProxyType, SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from prisma.errors import ForeignKeyViolationError, UniqueViolationError

from .conftest import VOLATILE_KEYS, normalize

pytestmark = pytest.mark.usefixtures("row_stores")

_INVITATION_FOREIGN_KEYS: Final = (
    ("user_id", "LiteLLM_InvitationLink_user_id_fkey"),
    ("created_by", "LiteLLM_InvitationLink_created_by_fkey"),
    ("updated_by", "LiteLLM_InvitationLink_updated_by_fkey"),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_invitation(
    invitation_id: str = "inv-abc",
    user_id: str = "user-target",
    created_by: str = "test-user-id",
    is_accepted: bool = False,
    accepted_at=None,
):
    """Build an invitation row with the fields ``InvitationModel`` requires.

    FastAPI serializes the returned object against ``response_model=InvitationModel``,
    so the object must expose ``id, user_id, is_accepted, accepted_at, expires_at,
    created_at, created_by, updated_at, updated_by`` either as attributes or
    dict keys.
    """
    now = datetime.now(timezone.utc)
    return SimpleNamespace(
        id=invitation_id,
        user_id=user_id,
        is_accepted=is_accepted,
        accepted_at=accepted_at,
        expires_at=now + timedelta(days=7),
        created_at=now,
        created_by=created_by,
        updated_at=now,
        updated_by=created_by,
    )


def _foreign_key_violation(constraint: str) -> ForeignKeyViolationError:
    field_name: Final = f"{constraint} (index)"
    return ForeignKeyViolationError(
        {
            "user_facing_error": {
                "error_code": "P2003",
                "message": f"Foreign key constraint failed on the field: `{field_name}`",
                "meta": {"field_name": field_name},
            }
        }
    )


def _unique_violation(field: str) -> UniqueViolationError:
    return UniqueViolationError(
        {
            "user_facing_error": {
                "error_code": "P2002",
                "message": f"Unique constraint failed on the fields: (`{field}`)",
                "meta": {"target": [field]},
            }
        }
    )


class _UserRows:
    def __init__(self, rows: Mapping[str, Mapping[str, object]]) -> None:
        self.rows: Mapping[str, Mapping[str, object]] = MappingProxyType(dict(rows))

    def add(self, row: Mapping[str, str]) -> None:
        self.rows = MappingProxyType({**self.rows, row["user_id"]: dict(row)})

    def commit(self, staged: _UserRows) -> None:
        self.rows = staged.rows


def _invitation_database(
    starting_users: Mapping[str, Mapping[str, object]],
    users_a_concurrent_request_inserts: frozenset[str] = frozenset(),
    users_the_read_replica_has_not_seen: frozenset[str] = frozenset(),
) -> tuple[MagicMock, _UserRows]:
    from litellm.proxy._types import LiteLLM_UserTable

    committed: Final = _UserRows(starting_users)

    def tables(users: _UserRows) -> SimpleNamespace:
        async def find_unique(where: Mapping[str, str]) -> LiteLLM_UserTable | None:
            row: Final = users.rows.get(where["user_id"])
            return None if row is None else LiteLLM_UserTable(**row)

        async def create_user(data: Mapping[str, str]) -> LiteLLM_UserTable:
            user_id: Final = data["user_id"]
            if user_id in users_a_concurrent_request_inserts and user_id not in committed.rows:
                committed.add(data)
                raise _unique_violation("user_id")
            if user_id in users.rows:
                raise _unique_violation("user_id")
            users.add(data)
            return LiteLLM_UserTable(**data)

        async def count(where: Mapping[str, object] | None = None) -> int:
            return sum(
                1 for row in users.rows.values() if where is None or row.get("metadata") == {"scim_active": False}
            )

        async def create_invitation(data: Mapping[str, object]) -> SimpleNamespace:
            missing: Final = next(
                (constraint for field, constraint in _INVITATION_FOREIGN_KEYS if data[field] not in users.rows), None
            )
            if missing is not None:
                raise _foreign_key_violation(missing)
            return SimpleNamespace(id="inv-new", is_accepted=False, accepted_at=None, **data)

        return SimpleNamespace(
            litellm_usertable=SimpleNamespace(find_unique=find_unique, create=create_user, count=count),
            litellm_invitationlink=SimpleNamespace(create=create_invitation),
        )

    @asynccontextmanager
    async def transaction() -> AsyncIterator[SimpleNamespace]:
        staged: Final = _UserRows(committed.rows)
        yield tables(staged)
        committed.commit(staged)

    def read_replica() -> SimpleNamespace:
        return tables(
            _UserRows(
                {
                    user_id: row
                    for user_id, row in committed.rows.items()
                    if user_id not in users_the_read_replica_has_not_seen
                }
            )
        )

    async def replica_find_unique(where: Mapping[str, str]) -> LiteLLM_UserTable | None:
        return await read_replica().litellm_usertable.find_unique(where)

    async def replica_count(where: Mapping[str, object] | None = None) -> int:
        return await read_replica().litellm_usertable.count(where)

    outside_transaction: Final = tables(committed)
    audit_log: Final = SimpleNamespace(create=AsyncMock())
    writer: Final = SimpleNamespace(
        tx=transaction,
        litellm_usertable=outside_transaction.litellm_usertable,
        litellm_invitationlink=outside_transaction.litellm_invitationlink,
        litellm_auditlog=audit_log,
    )
    routed_reads: Final = SimpleNamespace(
        tx=transaction,
        litellm_usertable=SimpleNamespace(
            find_unique=replica_find_unique, create=outside_transaction.litellm_usertable.create, count=replica_count
        ),
        litellm_invitationlink=outside_transaction.litellm_invitationlink,
        litellm_auditlog=audit_log,
    )
    return MagicMock(db=routed_reads, writer_db=writer), committed


# ---------------------------------------------------------------------------
# POST /invitation/new
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("master_key_user_id", ["default_user_id", None])
@pytest.mark.parametrize(
    ("admin_row_before", "admin_row_after"),
    [
        (None, {"user_id": "default_user_id"}),
        (
            {"user_id": "default_user_id", "user_role": "proxy_admin"},
            {"user_id": "default_user_id", "user_role": "proxy_admin"},
        ),
    ],
    ids=["never-logged-in", "logged-in-before"],
)
def test_invitation_new_with_master_key_invites_an_existing_user(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    master_key_user_id: str | None,
    admin_row_before: dict[str, object] | None,
    admin_row_after: dict[str, object],
) -> None:
    """The master key invites a user made by /user/new whether or not the Admin UI was ever logged into."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    admin_rows: Final = {} if admin_row_before is None else {"default_user_id": admin_row_before}
    prisma, users = _invitation_database({"user-target": {"user_id": "user-target"}, **admin_rows})
    monkeypatch.setattr(ps, "prisma_client", prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN, user_id=master_key_user_id):
        response: Final = client.post("/invitation/new", json={"user_id": "user-target"})

    assert (response.status_code, normalize(response.json())) == (
        200,
        {
            "id": "<VOLATILE>",
            "user_id": "user-target",
            "is_accepted": False,
            "accepted_at": None,
            "expires_at": "<VOLATILE>",
            "created_at": "<VOLATILE>",
            "created_by": "default_user_id",
            "updated_at": "<VOLATILE>",
            "updated_by": "default_user_id",
        },
    )
    assert users.rows == {"user-target": {"user_id": "user-target"}, "default_user_id": admin_row_after}


def test_invitation_new_with_master_key_survives_a_concurrent_first_invite(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    prisma, users = _invitation_database(
        {"user-target": {"user_id": "user-target"}},
        users_a_concurrent_request_inserts=frozenset({"default_user_id"}),
    )
    monkeypatch.setattr(ps, "prisma_client", prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN, user_id="default_user_id"):
        response: Final = client.post("/invitation/new", json={"user_id": "user-target"})

    assert (response.status_code, response.json()["created_by"], users.rows) == (
        200,
        "default_user_id",
        {"user-target": {"user_id": "user-target"}, "default_user_id": {"user_id": "default_user_id"}},
    )


@pytest.mark.parametrize(
    ("max_users", "other_rows", "unseen_by_replica", "status_code", "users_after"),
    [
        (2, {}, frozenset(), 200, {"user-target", "default_user_id"}),
        (1, {}, frozenset(), 403, {"user-target"}),
        (
            1,
            {"default_user_id": {"user_id": "default_user_id"}},
            frozenset(),
            200,
            {"user-target", "default_user_id"},
        ),
        (
            2,
            {"user-gone": {"user_id": "user-gone", "metadata": {"scim_active": False}}},
            frozenset(),
            200,
            {"user-target", "user-gone", "default_user_id"},
        ),
        (2, {"user-new": {"user_id": "user-new"}}, frozenset({"user-new"}), 403, {"user-target", "user-new"}),
    ],
    ids=[
        "seat-free",
        "seats-full",
        "seats-full-but-row-exists",
        "deactivated-user-frees-a-seat",
        "seats-full-before-the-read-replica-catches-up",
    ],
)
def test_invitation_new_with_master_key_adds_its_user_only_within_the_license_seat_limit(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    max_users: int,
    other_rows: dict[str, dict[str, object]],
    unseen_by_replica: frozenset[str],
    status_code: int,
    users_after: set[str],
) -> None:
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.auth.litellm_license import LicenseCheck

    license_check: Final = LicenseCheck()
    license_check.airgapped_license_data = {"max_users": max_users}  # pyright: ignore[reportAttributeAccessIssue]  # a test license needs only the seat cap
    prisma, users = _invitation_database(
        {"user-target": {"user_id": "user-target"}, **other_rows}, users_the_read_replica_has_not_seen=unseen_by_replica
    )
    monkeypatch.setattr(ps, "prisma_client", prisma)
    monkeypatch.setattr(ps, "_license_check", license_check)

    with auth_as(LitellmUserRoles.PROXY_ADMIN, user_id="default_user_id"):
        response: Final = client.post("/invitation/new", json={"user_id": "user-target"})

    assert (response.status_code, set(users.rows)) == (status_code, users_after)


@pytest.mark.parametrize(
    ("inviter_user_id", "users", "error"),
    [
        (
            "default_user_id",
            {},
            "User id does not exist in 'LiteLLM_UserTable'. Fix this by creating user via `/user/new`.",
        ),
        (
            "admin-without-row",
            {"user-target": {"user_id": "user-target"}},
            "Inviting user id=admin-without-row does not exist in 'LiteLLM_UserTable'. "
            "Fix this by creating user via `/user/new`.",
        ),
    ],
    ids=["invited-user-missing", "inviter-missing"],
)
def test_invitation_new_names_the_user_that_does_not_exist(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    inviter_user_id: str,
    users: dict[str, dict[str, object]],
    error: str,
) -> None:
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    prisma, users_after = _invitation_database(users)
    monkeypatch.setattr(ps, "prisma_client", prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN, user_id=inviter_user_id):
        response: Final = client.post("/invitation/new", json={"user_id": "user-target"})

    assert (response.status_code, response.json(), users_after.rows) == (
        400,
        {"error": {"message": str({"error": error}), "type": "invalid_request_error", "param": None, "code": "400"}},
        users,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("admin_rows", "audited"),
    [
        ({}, [("default_user_id", "created")]),
        ({"default_user_id": {"user_id": "default_user_id", "user_role": "proxy_admin"}}, []),
    ],
    ids=["never-logged-in", "logged-in-before"],
)
async def test_invitation_new_audits_the_inviter_row_only_when_it_creates_it(
    monkeypatch: pytest.MonkeyPatch,
    admin_rows: dict[str, dict[str, object]],
    audited: list[tuple[str, str]],
) -> None:
    import litellm
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import InvitationNew, LitellmUserRoles, UserAPIKeyAuth
    from litellm.proxy.management_helpers.audit_logs import drain_audit_tasks
    from litellm.proxy.management_helpers.user_invitation import create_invitation_for_user

    prisma, _ = _invitation_database({"user-target": {"user_id": "user-target"}, **admin_rows})
    monkeypatch.setattr(ps, "prisma_client", prisma)
    monkeypatch.setattr(ps, "premium_user", True)
    monkeypatch.setattr(litellm, "store_audit_logs", True)
    monkeypatch.setattr(litellm, "audit_log_callbacks", [])

    await create_invitation_for_user(
        InvitationNew(user_id="user-target"),
        UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="default_user_id"),
    )
    await drain_audit_tasks()

    assert [
        (call.kwargs["data"]["object_id"], call.kwargs["data"]["action"])
        for call in prisma.db.litellm_auditlog.create.await_args_list
    ] == audited


def test_invitation_new_admin_happy(client, auth_as, monkeypatch, mock_prisma):
    """Proxy admin → create_invitation_for_user returns invitation → 200."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.management_helpers import user_invitation

    invitation = _make_invitation(user_id="user-target")

    async def _fake_create_invitation(data, user_api_key_dict):
        return invitation

    monkeypatch.setattr(ps, "prisma_client", mock_prisma)
    monkeypatch.setattr(
        user_invitation, "create_invitation_for_user", _fake_create_invitation
    )

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/invitation/new", json={"user_id": "user-target"})

    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "user_id": "user-target",
        "is_accepted": False,
        "accepted_at": None,
        "expires_at": "<VOLATILE>",
        "created_at": "<VOLATILE>",
        "created_by": "test-user-id",
        "updated_at": "<VOLATILE>",
        "updated_by": "test-user-id",
    }


def test_invitation_new_non_admin_forbidden(client, auth_as, monkeypatch, mock_prisma):
    """Internal user without team/org admin privileges → 400 not-allowed."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.management_endpoints import common_utils

    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    async def _no_privileges(**kwargs):
        return False

    # Patch at the proxy_server import site (used by the route).
    monkeypatch.setattr(ps, "user_has_admin_privileges", _no_privileges)
    monkeypatch.setattr(common_utils, "user_has_admin_privileges", _no_privileges)

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.post("/invitation/new", json={"user_id": "user-target"})

    assert response.status_code == 400
    err = response.json().get("error", response.json())
    err_text = str(err)
    assert "role=" in err_text or "not allowed" in err_text.lower()


def test_invitation_new_db_not_connected_400(client, auth_as, monkeypatch):
    """prisma_client is None → 400 db_not_connected_error."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(ps, "prisma_client", None)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/invitation/new", json={"user_id": "user-target"})

    assert response.status_code == 400
    body = response.json()
    err_text = str(body)
    # The handler wraps via handle_exception_on_proxy, so the error body
    # may take either the {"error": {...}} or {"detail": {...}} shape.
    assert "No connected db" in err_text or "db" in err_text.lower()


def test_invitation_new_missing_user_id_422(client, auth_as, monkeypatch, mock_prisma):
    """Body missing the required ``user_id`` field → FastAPI 422."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post("/invitation/new", json={})

    assert response.status_code == 422
    body = response.json()
    assert isinstance(body.get("detail"), list)
    assert any("user_id" in str(item) for item in body["detail"])


# ---------------------------------------------------------------------------
# GET /invitation/info
# ---------------------------------------------------------------------------


def test_invitation_info_admin_happy(client, auth_as, monkeypatch, mock_prisma):
    """Admin requesting an existing invitation id → returns the invitation."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    invitation = _make_invitation(invitation_id="inv-xyz", user_id="user-target")
    mock_prisma.db.litellm_invitationlink.find_unique.return_value = invitation
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get("/invitation/info", params={"invitation_id": "inv-xyz"})

    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "user_id": "user-target",
        "is_accepted": False,
        "accepted_at": None,
        "expires_at": "<VOLATILE>",
        "created_at": "<VOLATILE>",
        "created_by": "test-user-id",
        "updated_at": "<VOLATILE>",
        "updated_by": "test-user-id",
    }


def test_invitation_info_not_admin_forbidden(client, auth_as, monkeypatch, mock_prisma):
    """Non-admin viewer (no admin-view privileges) → 400 not-allowed."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    # _user_has_admin_view is referenced from proxy_server's import.
    monkeypatch.setattr(ps, "user_api_key_has_admin_view", lambda u: False)

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.get("/invitation/info", params={"invitation_id": "inv-xyz"})

    assert response.status_code == 400
    err_text = str(response.json())
    assert "role=" in err_text or "not allowed" in err_text.lower()


def test_invitation_info_not_found_400(client, auth_as, monkeypatch, mock_prisma):
    """Admin requesting an unknown invitation id → 400 does-not-exist."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    mock_prisma.db.litellm_invitationlink.find_unique.return_value = None
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.get(
            "/invitation/info", params={"invitation_id": "does-not-exist"}
        )

    assert response.status_code == 400
    assert response.json() == {
        "detail": {"error": "Invitation id does not exist in the database."}
    }


# ---------------------------------------------------------------------------
# POST /invitation/update
# ---------------------------------------------------------------------------


def test_invitation_update_happy(client, auth_as, monkeypatch, mock_prisma):
    """Authenticated user → invitation marked accepted → returns updated row."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    accepted = _make_invitation(
        invitation_id="inv-1",
        user_id="user-target",
        is_accepted=True,
        accepted_at=datetime.now(timezone.utc),
    )
    mock_prisma.db.litellm_invitationlink.update.return_value = accepted
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post(
            "/invitation/update",
            json={"invitation_id": "inv-1", "is_accepted": True},
        )

    assert response.status_code == 200
    # ``accepted_at`` is a fresh timestamp on each run — extend volatile set.
    extended = VOLATILE_KEYS | {"accepted_at"}
    assert normalize(response.json(), extended) == {
        "id": "<VOLATILE>",
        "user_id": "user-target",
        "is_accepted": True,
        "accepted_at": "<VOLATILE>",
        "expires_at": "<VOLATILE>",
        "created_at": "<VOLATILE>",
        "created_by": "test-user-id",
        "updated_at": "<VOLATILE>",
        "updated_by": "test-user-id",
    }


def test_invitation_update_unknown_id_400(client, auth_as, monkeypatch, mock_prisma):
    """Update against an invitation id the DB returns None for → 400."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    mock_prisma.db.litellm_invitationlink.update.return_value = None
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post(
            "/invitation/update",
            json={"invitation_id": "ghost", "is_accepted": True},
        )

    assert response.status_code == 400
    assert response.json() == {
        "detail": {"error": "Invitation id does not exist in the database."}
    }


def test_invitation_update_no_user_id_500(client, auth_as, monkeypatch, mock_prisma):
    """If the auth principal lacks a user_id, handler returns 500."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN, user_id=None):
        response = client.post(
            "/invitation/update",
            json={"invitation_id": "inv-1", "is_accepted": True},
        )

    assert response.status_code == 500
    err_text = str(response.json())
    assert "Unable to identify user id" in err_text


# ---------------------------------------------------------------------------
# POST /invitation/delete
# ---------------------------------------------------------------------------


def test_invitation_delete_admin_happy(client, auth_as, monkeypatch, mock_prisma):
    """Proxy admin deletes by invitation_id → 200 with deleted row."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    deleted = _make_invitation(invitation_id="inv-del", user_id="user-target")
    mock_prisma.db.litellm_invitationlink.delete.return_value = deleted
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post(
            "/invitation/delete", json={"invitation_id": "inv-del"}
        )

    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "user_id": "user-target",
        "is_accepted": False,
        "accepted_at": None,
        "expires_at": "<VOLATILE>",
        "created_at": "<VOLATILE>",
        "created_by": "test-user-id",
        "updated_at": "<VOLATILE>",
        "updated_by": "test-user-id",
    }


def test_invitation_delete_non_admin_forbidden(
    client, auth_as, monkeypatch, mock_prisma
):
    """Non-admin user without elevated privileges → 400 not-allowed."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    async def _no_privileges(**kwargs):
        return False

    monkeypatch.setattr(ps, "user_has_admin_privileges", _no_privileges)

    with auth_as(LitellmUserRoles.INTERNAL_USER):
        response = client.post(
            "/invitation/delete", json={"invitation_id": "inv-del"}
        )

    assert response.status_code == 400
    err_text = str(response.json())
    assert "role=" in err_text or "not allowed" in err_text.lower()


def test_invitation_delete_unknown_id_400(client, auth_as, monkeypatch, mock_prisma):
    """Delete returns None (no row) → 400 does-not-exist."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    mock_prisma.db.litellm_invitationlink.delete.return_value = None
    monkeypatch.setattr(ps, "prisma_client", mock_prisma)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post(
            "/invitation/delete", json={"invitation_id": "ghost"}
        )

    assert response.status_code == 400
    assert response.json() == {
        "detail": {"error": "Invitation id does not exist in the database."}
    }


def test_invitation_delete_db_not_connected_400(client, auth_as, monkeypatch):
    """prisma_client is None → 400 db_not_connected_error."""
    from litellm.proxy import proxy_server as ps
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(ps, "prisma_client", None)

    with auth_as(LitellmUserRoles.PROXY_ADMIN):
        response = client.post(
            "/invitation/delete", json={"invitation_id": "inv-del"}
        )

    assert response.status_code == 400
    err_text = str(response.json())
    assert "No connected db" in err_text or "db" in err_text.lower()
