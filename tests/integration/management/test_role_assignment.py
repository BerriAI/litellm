import base64
import json
import os
import re
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, LiteralString

import psycopg
import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually, object_value
from integration._support.database import read_rows, write_rows
from integration._support.mail import Delivery, Mailbox, smtp_sink
from integration._support.mcp_roles import template_role
from integration._support.process import OwnedState, owned_proxy
from integration._support.sign_in import signed_in
from integration._support.roles import roles_on
from pydantic import JsonValue

ROLES: Final = "/management/v1/roles"
MINE: Final = "/management/v1/users/me/permissions"
ASSIGN_BY_SQL: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
REFUSAL: Final = "Only a proxy admin may invite a role holder."
SESSION_WAITING: Final = """
    SELECT pid FROM pg_locks
    WHERE relation = '"LiteLLM_VerificationToken"'::regclass
      AND mode = 'RowExclusiveLock' AND NOT granted
      AND %s::int = ANY(pg_blocking_pids(pid))
"""


def _roles_of(user_id: str) -> str:
    return f"/management/v1/users/{user_id}/roles"


def _config(directory: Path, **litellm_settings: JsonValue) -> Path:
    shipped: Final = yaml.safe_load((Path(__file__).parents[1] / "proxy_config.yaml").read_text())
    settings: Final = {**shipped.get("litellm_settings", {}), **litellm_settings}
    path: Final = directory / f"config-{uuid.uuid4().hex}.yaml"
    path.write_text(yaml.safe_dump({**shipped, "litellm_settings": settings}))
    return path


@pytest.fixture(scope="module")
def two_proxies(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, ...]]:
    config: Final = _config(tmp_path_factory.mktemp("config"), store_audit_logs=True)
    with (
        owned_proxy(
            session_gateway,
            tmp_path_factory.mktemp("first"),
            {},
            config=roles_on(tmp_path_factory.mktemp("roles"), config),
            state=OwnedState.SHARED_WITH_WORKER,
        ) as first,
        owned_proxy(
            session_gateway,
            tmp_path_factory.mktemp("second"),
            {},
            config=roles_on(tmp_path_factory.mktemp("roles"), config),
            state=OwnedState.SHARED_WITH_WORKER,
        ) as second,
    ):
        yield first, second


def _give(proxy: Gateway, scenario: Scenario, user_id: str, role_id: str) -> int:
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s', (user_id,))
    return proxy.request("PUT", f"{_roles_of(user_id)}/{role_id}").status_code


def _held(proxy: Gateway, user_id: str) -> list[str]:
    response: Final = proxy.request("GET", _roles_of(user_id))
    assert response.status_code == 200, response.text
    return [str(object_value(role)["role_id"]) for role in response.json()["roles"]]


def _audited(user_id: str) -> list[str]:
    rows: Final = read_rows(
        'SELECT action FROM "LiteLLM_AuditLog" WHERE object_id = %s AND table_name = %s ORDER BY updated_at',
        (user_id, "LiteLLM_RoleAssignment"),
    )
    return [str(row["action"]) for row in rows]


@pytest.fixture
def viewer(scenario: Scenario) -> str:
    return template_role(scenario, "MCP Viewer")


def test_a_role_made_from_a_template_is_edited_and_then_deleted_once_nobody_holds_it(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(first, scenario, user_id)
    templates: Final = [object_value(each) for each in first.get(ROLES)["templates"]]
    template: Final = next(each for each in templates if each["name"] == "MCP Viewer")
    created: Final = first.request("POST", ROLES, {**template, "name": f"viewers-{uuid.uuid4().hex}"})
    assert created.status_code == 201, created.text
    role_id: Final = str(created.json()["role_id"])
    path: Final = f"{ROLES}/{role_id}"
    scenario.cleanups.callback(first.request, "DELETE", path)
    assert second.request("GET", MINE, key=key).json() == {"permissions": []}

    assert _give(first, scenario, user_id, role_id) == 204
    change: Final = {"name": f"logs-{uuid.uuid4().hex}", "permissions": ["mcp.logs.read"], "version": 1}
    assert second.request("PUT", path, change).status_code == 200
    assert second.request("GET", MINE, key=key).json() == {"permissions": ["mcp.logs.read"]}
    assert second.request("DELETE", path).status_code == 409
    assert first.request("DELETE", f"{_roles_of(user_id)}/{role_id}").status_code == 204
    assert second.request("DELETE", path).status_code == 204


def test_a_role_given_on_one_proxy_works_on_the_other_until_it_is_taken_away(
    scenario: Scenario,
    two_proxies: tuple[Gateway, ...],
    viewer: str,
) -> None:
    first, second = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = signed_in(first, scenario, user_id)
    assert second.request("GET", MINE, key=key).json() == {"permissions": []}

    assert [_give(first, scenario, user_id, viewer) for _ in range(2)] == [204, 204]
    assert second.request("GET", MINE, key=key).json() == {"permissions": ["mcp.server.read"]}
    assert _held(second, user_id) == [viewer]

    taken: Final = [first.request("DELETE", f"{_roles_of(user_id)}/{viewer}").status_code for _ in range(2)]
    assert taken == [204, 204]
    assert second.request("GET", MINE, key=key).json() == {"permissions": []}
    assert eventually(lambda: _audited(user_id), lambda found: len(found) >= 2, seconds=30) == ["created", "deleted"]


@pytest.mark.parametrize("suffix", ["with/slash", "with%2Fescape"])
def test_a_user_id_with_a_slash_or_an_escape_holds_roles(
    scenario: Scenario,
    two_proxies: tuple[Gateway, ...],
    suffix: str,
    viewer: str,
) -> None:
    first, second = two_proxies
    user_id: Final = scenario.user(user_id=f"integration-{uuid.uuid4().hex}-{suffix}", user_role="internal_user")
    path: Final = user_id.replace("%", "%25").replace("/", "%2F")

    assert _give(first, scenario, path, viewer) == 204
    assert _held(second, path) == [viewer]
    assert read_rows('SELECT user_id FROM "LiteLLM_RoleAssignment" WHERE user_id = %s', (user_id,))
    assert first.request("DELETE", f"{_roles_of(path)}/{viewer}").status_code == 204
    assert _held(second, path) == []


def test_a_demoted_admin_with_a_cached_key_can_no_longer_manage_roles(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, second = two_proxies
    admin: Final = scenario.user(user_role="proxy_admin")
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = scenario.key(user_id=admin)
    assert first.request("GET", ROLES, key=key).status_code == 200

    write_rows('UPDATE "LiteLLM_UserTable" SET user_role = %s WHERE user_id = %s', ("internal_user", admin))

    assert first.request("PUT", f"{_roles_of(user_id)}/some-role", key=key).status_code == 403
    assert _held(second, user_id) == []


_CUSTOM_AUTH: Final = """
import os

from litellm.proxy._types import UserAPIKeyAuth


async def authenticate(request, api_key):
    if api_key == os.environ["LITELLM_MASTER_KEY"]:
        return UserAPIKeyAuth(api_key=api_key, user_role="proxy_admin")
    role, user_id = api_key.split(":", 1)
    return UserAPIKeyAuth(api_key=api_key, user_id=user_id, user_role=role)
"""


def test_a_proxy_admin_by_custom_auth_manages_roles_whatever_their_user_says(
    scenario: Scenario,
    gateway: Gateway,
    tmp_path: Path,
    viewer: str,
) -> None:
    (tmp_path / "admin_auth.py").write_text(_CUSTOM_AUTH)
    shipped: Final = yaml.safe_load(_config(tmp_path).read_text())
    config: Final = tmp_path / "config.yaml"
    settings: Final = {**shipped["general_settings"], "custom_auth": "admin_auth.authenticate"}
    config.write_text(yaml.safe_dump({**shipped, "general_settings": settings}))
    admin: Final = scenario.user(user_role="internal_user")
    user_id: Final = scenario.user(user_role="internal_user")
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s', (user_id,))

    with owned_proxy(
        gateway, tmp_path, {}, config=roles_on(tmp_path, config), state=OwnedState.SHARED_WITH_WORKER
    ) as proxy:
        path: Final = f"{_roles_of(user_id)}/{viewer}"
        assert proxy.request("PUT", path, key=f"internal_user:{admin}").status_code == 403
        assert proxy.request("PUT", path, key=f"proxy_admin:{admin}").status_code == 204
        assert _held(proxy, user_id) == [viewer]


def test_a_write_that_cannot_get_its_lock_gives_up(
    scenario: Scenario,
    two_proxies: tuple[Gateway, ...],
    viewer: str,
) -> None:
    first, _ = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")

    with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
        holder.execute("SELECT pg_advisory_xact_lock(hashtext('litellm.role_grant'), hashtext(%s))", (user_id,))
        status: Final = _give(first, scenario, user_id, viewer)

    assert status == 503
    assert _held(first, user_id) == []


def test_a_bad_request_or_a_caller_who_is_no_admin_changes_nothing(
    scenario: Scenario, two_proxies: tuple[Gateway, ...]
) -> None:
    first, _ = two_proxies
    user_id: Final = scenario.user(user_role="internal_user")
    key: Final = scenario.key(user_id=user_id)
    held: Final = _roles_of(user_id)
    calls: Final = (
        ("GET", ROLES, None),
        ("POST", ROLES, {"name": "x", "permissions": ["guardrail.test"]}),
        ("PUT", f"{ROLES}/nothing", {"name": "x", "permissions": ["guardrail.test"], "version": 1}),
        ("DELETE", f"{ROLES}/nothing", None),
        ("GET", held, None),
        ("PUT", f"{held}/some-role", None),
        ("DELETE", f"{held}/some-role", None),
    )

    assert [first.request(method, path, body, key=key).status_code for method, path, body in calls] == [401] * 7
    assert first.request("POST", ROLES, {"name": "x", "permissions": []}).status_code == 422
    assert first.request("PUT", f"{ROLES}/nothing", {"name": "x"}).status_code == 422
    assert first.request("GET", _roles_of("a%00b")).status_code == 400
    assert _held(first, user_id) == []


def test_a_deleted_and_recreated_user_holds_nothing(
    scenario: Scenario,
    two_proxies: tuple[Gateway, ...],
    viewer: str,
) -> None:
    first, second = two_proxies
    user_id: Final = f"integration-{uuid.uuid4().hex}"
    first.post("/user/new", {"user_id": user_id, "auto_create_key": False})
    assert _give(first, scenario, user_id, viewer) == 204

    assert first.request("POST", "/user/delete", {"user_ids": [user_id]}).status_code == 200
    scenario.user(user_id=user_id)

    assert _held(second, user_id) == []


def _organization_with_admin(scenario: Scenario) -> tuple[str, str]:
    organization: Final = scenario.organization()
    return organization, scenario.key(user_id=scenario.org_member(organization, "org_admin"))


def _invite(proxy: Gateway, scenario: Scenario, user_id: str, key: str | None = None) -> tuple[int, str]:
    response: Final = proxy.request("POST", "/invitation/new", {"user_id": user_id}, key=key)
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_InvitationLink" WHERE user_id = %s', (user_id,))
    return response.status_code, response.text


def _claimable(proxy: Gateway, user_id: str) -> list[str]:
    """The makers of the user's invitations that someone can still use."""
    rows: Final = proxy.rows(
        'SELECT created_by FROM "LiteLLM_InvitationLink" WHERE user_id = %s AND NOT is_accepted', (user_id,)
    )
    return sorted(str(row["created_by"]) for row in rows)


def test_an_org_admin_cannot_invite_a_role_holder_and_loses_an_open_invitation_when_one_is_made(
    scenario: Scenario,
    two_proxies: tuple[Gateway, ...],
    viewer: str,
) -> None:
    first, second = two_proxies
    organization, org_admin = _organization_with_admin(scenario)
    invitee: Final = scenario.org_member(organization, "internal_user")
    other: Final = scenario.org_member(organization, "internal_user")
    status, body = _invite(first, scenario, invitee, org_admin)
    assert status == 200, body
    org_invitation: Final = object_value(
        first.request("POST", "/invitation/new", {"user_id": invitee}, key=org_admin).json()
    )
    assert _invite(first, scenario, invitee)[0] == 200

    assert _give(first, scenario, invitee, viewer) == 204

    assert _claimable(first, invitee) == ["default_user_id"]
    assert second.client.get(f"/onboarding/get_token?invite_link={org_invitation['id']}").status_code == 401
    status, body = _invite(second, scenario, invitee, org_admin)
    assert (status, REFUSAL in body) == (403, True), body
    assert _invite(second, scenario, invitee)[0] == 200
    assert _invite(second, scenario, other, org_admin)[0] == 200


def _race(
    pool: ThreadPoolExecutor,
    proxies: tuple[Gateway, ...],
    scenario: Scenario,
    invitee: str,
    org_admin: str,
    role_id: str,
) -> tuple[tuple[int, str], int]:
    first, second = proxies
    invited: Final = pool.submit(_invite, first, scenario, invitee, org_admin)
    given: Final = pool.submit(_give, second, scenario, invitee, role_id)
    return invited.result(), given.result()


def test_racing_an_invitation_against_a_role_never_leaves_both(
    scenario: Scenario,
    two_proxies: tuple[Gateway, ...],
    viewer: str,
) -> None:
    first, second = two_proxies
    organization, org_admin = _organization_with_admin(scenario)
    invitees: Final = [scenario.org_member(organization, "internal_user") for _ in range(50)]

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes: Final = tuple(_race(pool, two_proxies, scenario, invitee, org_admin, viewer) for invitee in invitees)

    assert {given for _, given in outcomes} == {204}
    assert {status for (status, _), _ in outcomes} <= {200, 403}
    assert [invitee for invitee in invitees if _claimable(first, invitee)] == []


def test_a_used_link_stays_ended_when_the_sign_up_that_used_it_fails(
    scenario: Scenario,
    two_proxies: tuple[Gateway, ...],
    viewer: str,
) -> None:
    first, second = two_proxies
    organization, org_admin = _organization_with_admin(scenario)
    invitee: Final = scenario.org_member(organization, "internal_user")
    invitation: Final = str(json.loads(_invite(first, scenario, invitee, org_admin)[1])["id"])

    with ThreadPoolExecutor(max_workers=1) as pool:
        with psycopg.connect(os.environ["DATABASE_URL"]) as holder:
            holder.execute('LOCK TABLE "LiteLLM_VerificationToken" IN EXCLUSIVE MODE')
            signed_up: Final = pool.submit(_sign_up, first, invitee, invitation)
            blocker: Final = (str(holder.info.backend_pid),)
            eventually(lambda: read_rows(SESSION_WAITING, blocker), bool, seconds=30)
            assert _give(second, scenario, invitee, viewer) == 204

            def cancel_until_done() -> bool:
                read_rows(f"SELECT pg_cancel_backend(pid) AS cancelled FROM ({SESSION_WAITING}) AS waiting", blocker)
                return signed_up.done()

            eventually(cancel_until_done, bool, seconds=30)
            status: Final = signed_up.result()

    assert status == 500
    link: Final = read_rows(
        'SELECT is_accepted, accepted_at, expires_at::text AS expires_at FROM "LiteLLM_InvitationLink" WHERE id = %s',
        (invitation,),
    )
    assert [(row["is_accepted"], row["accepted_at"], row["expires_at"]) for row in link] == [
        (False, None, "1970-01-01 00:00:00")
    ]
    assert first.client.get(f"/onboarding/get_token?invite_link={invitation}").status_code == 401


_HOLD: Final = """
CREATE SEQUENCE claim_writes;
GRANT USAGE ON SEQUENCE claim_writes TO PUBLIC;
CREATE FUNCTION hold_first_claim_write() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF nextval('claim_writes') = 1 THEN PERFORM pg_advisory_xact_lock(hashtext('first_claim')); END IF;
    RETURN NULL;
END $$;
CREATE TRIGGER hold_first_claim_write BEFORE UPDATE ON "LiteLLM_InvitationLink"
    EXECUTE FUNCTION hold_first_claim_write();
CREATE FUNCTION fail_session() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    PERFORM pg_advisory_xact_lock(hashtext('session'));
    RAISE EXCEPTION 'no session';
END $$;
CREATE TRIGGER fail_session BEFORE INSERT ON "LiteLLM_VerificationToken"
    FOR EACH ROW EXECUTE FUNCTION fail_session();
"""
_STOP_FAILING_SESSIONS: Final = 'DROP TRIGGER IF EXISTS fail_session ON "LiteLLM_VerificationToken"'
_RELEASE: Final = (
    'DROP TRIGGER IF EXISTS hold_first_claim_write ON "LiteLLM_InvitationLink"',
    _STOP_FAILING_SESSIONS,
    "DROP FUNCTION IF EXISTS hold_first_claim_write, fail_session",
    "DROP SEQUENCE IF EXISTS claim_writes",
)
_WAITING_LOCKS: Final = (
    "SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
    "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
)


@pytest.mark.parametrize(("role_given", "status"), [(True, 401), (False, 200)], ids=["role-given", "no-role"])
def test_a_second_sign_up_under_way_when_the_first_one_fails(
    scenario: Scenario,
    two_proxies: tuple[Gateway, ...],
    role_given: bool,
    status: int,
    viewer: str,
) -> None:
    first, second = two_proxies
    organization, org_admin = _organization_with_admin(scenario)
    invitee: Final = scenario.org_member(organization, "internal_user")
    invitation: Final = str(json.loads(_invite(first, scenario, invitee, org_admin)[1])["id"])
    claim, late_claim = _claim(first, invitee, invitation), _claim(second, invitee, invitation)

    with ThreadPoolExecutor(max_workers=2) as pool, psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as db:
        for statement in reversed(_RELEASE):
            scenario.cleanups.callback(write_rows, statement, ())
        db.execute(_HOLD)
        db.execute("SELECT pg_advisory_lock(hashtext('first_claim')), pg_advisory_lock(hashtext('session'))")
        late: Final = pool.submit(late_claim)
        eventually(lambda: len(read_rows(_WAITING_LOCKS, ())) == 1, bool, seconds=10)
        failing: Final = pool.submit(claim)
        eventually(lambda: len(read_rows(_WAITING_LOCKS, ())) == 2, bool, seconds=10)
        if role_given:
            assert _give(second, scenario, invitee, viewer) == 204
        db.execute("SELECT pg_advisory_unlock(hashtext('session'))")
        assert failing.result() == 500
        db.execute(_STOP_FAILING_SESSIONS)
        db.execute("SELECT pg_advisory_unlock(hashtext('first_claim'))")

        assert late.result() == status


def test_nothing_changes_while_roles_are_off(scenario: Scenario, gateway: Gateway) -> None:
    organization, org_admin = _organization_with_admin(scenario)
    invitee: Final = scenario.org_member(organization, "internal_user")
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s', (invitee,))
    write_rows(ASSIGN_BY_SQL, (invitee, "some-role", "admin"))

    for method, path in (
        ("GET", ROLES),
        ("GET", _roles_of(invitee)),
        ("PUT", f"{_roles_of(invitee)}/some-role"),
        ("DELETE", f"{_roles_of(invitee)}/some-role"),
    ):
        response = gateway.request(method, path)
        assert (response.status_code, response.json()) == (404, {"detail": "Not Found"}), (method, path)
    assert _invite(gateway, scenario, invitee, org_admin)[0] == 200


def _mailing_proxy(
    gateway: Gateway,
    directory: Path,
    mailbox: Mailbox,
    roles: bool = True,
) -> "owned_proxy":
    overrides: Final = {
        "SMTP_HOST": mailbox.host,
        "SMTP_PORT": str(mailbox.port),
        "SMTP_TLS": "False",
        "SMTP_SENDER_EMAIL": "welcome@integration.test",
    }
    shipped: Final = _config(directory, callbacks=["smtp_email"])
    config: Final = roles_on(directory, shipped) if roles else shipped
    return owned_proxy(gateway, directory, overrides, config=config)


def _link(mailbox: Mailbox, recipient: str) -> str:
    mail: Final[tuple[Delivery, ...]] = eventually(
        lambda: tuple(d for d in mailbox.deliveries() if recipient in d.recipients),
        lambda found: len(found) >= 1,
        seconds=60,
    )
    found: Final = re.search(r"ui/onboarding\?invitation_id=([0-9a-f-]+)", mail[0].html)
    return found.group(1) if found else ""


def test_a_welcome_mail_for_a_role_holder_links_only_when_a_proxy_admin_sent_it(
    scenario: Scenario,
    gateway: Gateway,
    tmp_path: Path,
) -> None:
    with smtp_sink() as mailbox:
        with _mailing_proxy(gateway, tmp_path, mailbox) as proxy, proxy.scenario() as owned:
            organization, org_admin = _organization_with_admin(owned)
            viewer: Final = template_role(owned, "MCP Viewer", database_url=proxy.database_url)
            emails: Final = [f"{uuid.uuid4().hex}@integration.test" for _ in range(2)]
            by_admin: Final = owned.user(user_email=emails[0], send_invite_email=True)
            created: Final = proxy.post(
                "/user/new",
                {
                    "user_email": emails[1],
                    "user_role": "internal_user",
                    "organizations": [organization],
                    "auto_create_key": False,
                    "send_invite_email": True,
                },
                key=org_admin,
            )
            by_org_admin: Final = str(created["user_id"])
            owned.cleanups.callback(owned.delete_user, by_org_admin)
            assert [_give(proxy, owned, user_id, viewer) for user_id in (by_admin, by_org_admin)] == [204, 204]

            admin_link: Final = _link(mailbox, emails[0])
            org_link: Final = _link(mailbox, emails[1])

            assert org_link == ""
            assert _claimable(proxy, by_org_admin) == []
            assert proxy.client.get(f"/onboarding/get_token?invite_link={admin_link}").status_code == 200
            assert proxy.request("DELETE", f"{_roles_of(by_admin)}/{viewer}").status_code == 204
            assert _give(proxy, owned, by_admin, viewer) == 204
            assert proxy.client.get(f"/onboarding/get_token?invite_link={admin_link}").status_code == 200


def _add_with_mail(proxy: Gateway, scenario: Scenario, organization: str, key: str, user_id: str) -> str:
    email: Final = f"{uuid.uuid4().hex}@integration.test"
    proxy.post(
        "/user/new",
        {
            "user_id": user_id,
            "user_email": email,
            "user_role": "internal_user",
            "organizations": [organization],
            "auto_create_key": False,
            "send_invite_email": True,
        },
        key=key,
    )
    scenario.cleanups.callback(scenario.delete_user, user_id)
    return email


def _invitations(proxy: Gateway, user_id: str) -> list[str]:
    rows: Final = proxy.rows('SELECT id FROM "LiteLLM_InvitationLink" WHERE user_id = %s', (user_id,))
    return [str(row["id"]) for row in rows]


def _claim(proxy: Gateway, user_id: str, invitation: str) -> Callable[[], int]:
    session: Final = proxy.client.get(f"/onboarding/get_token?invite_link={invitation}").json()["token"]
    claims: Final = json.loads(base64.urlsafe_b64decode(session.split(".")[1] + "=="))
    return lambda: (
        proxy.client.post(
            "/onboarding/claim_token",
            json={"invitation_link": invitation, "user_id": user_id, "password": f"Aa1!{uuid.uuid4().hex}"},
            headers={"Authorization": f"Bearer {claims['key']}"},
        ).status_code
    )


def _sign_up(proxy: Gateway, user_id: str, invitation: str) -> int:
    return _claim(proxy, user_id, invitation)()


def test_an_org_admins_mail_and_dashboard_share_one_link(gateway: Gateway, tmp_path: Path) -> None:
    with smtp_sink() as mailbox:
        with _mailing_proxy(gateway, tmp_path, mailbox) as proxy, proxy.scenario() as owned:
            organization, org_admin = _organization_with_admin(owned)
            user_id: Final = uuid.uuid4().hex
            email: Final = _add_with_mail(proxy, owned, organization, org_admin, user_id)
            status, body = _invite(proxy, owned, user_id, org_admin)
            assert status == 200, body
            shown: Final = str(json.loads(body)["id"])

            assert _link(mailbox, email) == shown
            assert _invitations(proxy, user_id) == [shown]
            assert _sign_up(proxy, user_id, shown) == 200
            assert proxy.client.get(f"/onboarding/get_token?invite_link={shown}").status_code == 401


@pytest.mark.parametrize(
    "spend",
    [
        "UPDATE \"LiteLLM_InvitationLink\" SET expires_at = created_at - interval '1 day' WHERE id = %s",
        'UPDATE "LiteLLM_InvitationLink" SET is_accepted = TRUE, accepted_at = created_at WHERE id = %s',
    ],
    ids=["expired", "used"],
)
def test_an_org_admins_mail_links_to_a_spent_newest_invitation_as_before(
    gateway: Gateway, tmp_path: Path, spend: LiteralString
) -> None:
    with smtp_sink() as mailbox:
        with _mailing_proxy(gateway, tmp_path, mailbox) as proxy, proxy.scenario() as owned:
            organization, org_admin = _organization_with_admin(owned)
            user_id: Final = uuid.uuid4().hex
            email: Final = _add_with_mail(proxy, owned, organization, org_admin, user_id)
            shown: Final = str(json.loads(_invite(proxy, owned, user_id, org_admin)[1])["id"])
            write_rows(spend, (shown,), database_url=proxy.database_url)

            assert _link(mailbox, email) == shown
            assert _invitations(proxy, user_id) == [shown]


def test_a_role_given_while_the_mail_is_being_made_is_seen(gateway: Gateway, tmp_path: Path) -> None:
    with smtp_sink() as mailbox:
        with _mailing_proxy(gateway, tmp_path, mailbox) as proxy, proxy.scenario() as owned:
            organization, org_admin = _organization_with_admin(owned)
            with psycopg.connect(proxy.database_url) as holder:
                user_id: Final = uuid.uuid4().hex
                holder.execute("SELECT pg_advisory_xact_lock(hashtext('litellm.role_grant'), hashtext(%s))", (user_id,))
                email: Final = _add_with_mail(proxy, owned, organization, org_admin, user_id)
                eventually(
                    lambda: proxy.rows("SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND NOT granted", ()),
                    bool,
                    seconds=60,
                )
                holder.execute(ASSIGN_BY_SQL, (user_id, "some-role", "admin"))
            owned.cleanups.callback(
                write_rows,
                'DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s',
                (user_id,),
                database_url=proxy.database_url,
            )

            assert _link(mailbox, email) == ""
            assert _invitations(proxy, user_id) == []


def test_a_master_keys_mailed_link_still_signs_up_a_user_given_a_role_afterwards(
    gateway: Gateway, tmp_path: Path
) -> None:
    with smtp_sink() as mailbox:
        with _mailing_proxy(gateway, tmp_path, mailbox) as proxy, proxy.scenario() as owned:
            email: Final = f"{uuid.uuid4().hex}@integration.test"
            user_id: Final = owned.user(user_email=email, send_invite_email=True)
            link: Final = _link(mailbox, email)

            assert _claimable(proxy, user_id) == ["default_user_id"]
            viewer: Final = template_role(owned, "MCP Viewer", database_url=proxy.database_url)
            assert _give(proxy, owned, user_id, viewer) == 204
            assert _sign_up(proxy, user_id, link) == 200


def test_the_welcome_mail_is_unchanged_while_roles_are_off(gateway: Gateway, tmp_path: Path) -> None:
    with smtp_sink() as mailbox:
        with _mailing_proxy(gateway, tmp_path, mailbox, roles=False) as proxy, proxy.scenario() as owned:
            email: Final = f"{uuid.uuid4().hex}@integration.test"
            user_id: Final = owned.user(user_email=email, send_invite_email=True)
            link: Final = _link(mailbox, email)

            assert link
            assert _claimable(proxy, user_id) == [user_id]
