import base64
import json
import re
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final, LiteralString

import psycopg
import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import write_rows
from integration._support.mail import Delivery, Mailbox, smtp_sink
from integration._support.process import OwnedState, owned_proxy
from pydantic import JsonValue

ROLES_ON: Final = {"LITELLM_ENABLE_ROLES": "true"}
ASSIGN_BY_SQL: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
REFUSAL: Final = "Only a proxy admin may invite a role holder."


def _config(directory: Path, **litellm_settings: JsonValue) -> Path:
    shipped: Final = yaml.safe_load((Path(__file__).parents[1] / "proxy_config.yaml").read_text())
    settings: Final = {**shipped.get("litellm_settings", {}), **litellm_settings}
    path: Final = directory / f"config-{uuid.uuid4().hex}.yaml"
    path.write_text(yaml.safe_dump({**shipped, "litellm_settings": settings}))
    return path


@pytest.fixture(scope="module")
def two_proxies(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, ...]]:
    with (
        owned_proxy(
            session_gateway, tmp_path_factory.mktemp("first"), ROLES_ON, state=OwnedState.SHARED_WITH_WORKER
        ) as first,
        owned_proxy(
            session_gateway, tmp_path_factory.mktemp("second"), ROLES_ON, state=OwnedState.SHARED_WITH_WORKER
        ) as second,
    ):
        yield first, second


def _give(proxy: Gateway, user_id: str) -> None:
    write_rows(ASSIGN_BY_SQL, (user_id, "mcp-viewer", "admin"), database_url=proxy.database_url)


def _take(proxy: Gateway, user_id: str) -> None:
    write_rows('DELETE FROM "LiteLLM_RoleAssignment" WHERE user_id = %s', (user_id,), database_url=proxy.database_url)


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


def test_only_a_proxy_admin_invites_a_role_holder(scenario: Scenario, two_proxies: tuple[Gateway, ...]) -> None:
    first, second = two_proxies
    organization, org_admin = _organization_with_admin(scenario)
    invitee: Final = scenario.org_member(organization, "internal_user")
    other: Final = scenario.org_member(organization, "internal_user")
    assert _invite(first, scenario, invitee, org_admin)[0] == 200

    scenario.cleanups.callback(_take, first, invitee)
    _give(first, invitee)

    status, body = _invite(second, scenario, invitee, org_admin)
    assert (status, REFUSAL in body) == (403, True), body
    assert _invite(second, scenario, invitee)[0] == 200
    assert _invite(second, scenario, other, org_admin)[0] == 200


def test_nothing_changes_while_roles_are_off(scenario: Scenario, gateway: Gateway) -> None:
    organization, org_admin = _organization_with_admin(scenario)
    invitee: Final = scenario.org_member(organization, "internal_user")
    scenario.cleanups.callback(_take, gateway, invitee)
    _give(gateway, invitee)

    assert _invite(gateway, scenario, invitee, org_admin)[0] == 200


def _mailing_proxy(
    gateway: Gateway, directory: Path, mailbox: Mailbox, environment: Mapping[str, str]
) -> "owned_proxy":
    overrides: Final = {
        **environment,
        "SMTP_HOST": mailbox.host,
        "SMTP_PORT": str(mailbox.port),
        "SMTP_TLS": "False",
        "SMTP_SENDER_EMAIL": "welcome@integration.test",
    }
    return owned_proxy(gateway, directory, overrides, config=_config(directory, callbacks=["smtp_email"]))


def _link(mailbox: Mailbox, recipient: str) -> str:
    mail: Final[tuple[Delivery, ...]] = eventually(
        lambda: tuple(d for d in mailbox.deliveries() if recipient in d.recipients),
        lambda found: len(found) >= 1,
        seconds=60,
    )
    found: Final = re.search(r"ui/onboarding\?invitation_id=([0-9a-f-]+)", mail[0].html)
    return found.group(1) if found else ""


def test_a_welcome_mail_for_a_role_holder_links_only_when_a_proxy_admin_sent_it(
    scenario: Scenario, gateway: Gateway, tmp_path: Path
) -> None:
    with smtp_sink() as mailbox:
        with _mailing_proxy(gateway, tmp_path, mailbox, ROLES_ON) as proxy, proxy.scenario() as owned:
            organization, org_admin = _organization_with_admin(owned)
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
            for user_id in (by_admin, by_org_admin):
                _give(proxy, user_id)

            admin_link: Final = _link(mailbox, emails[0])
            org_link: Final = _link(mailbox, emails[1])

            assert org_link == ""
            assert _claimable(proxy, by_org_admin) == []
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


def _sign_up(proxy: Gateway, user_id: str, invitation: str) -> int:
    session: Final = proxy.client.get(f"/onboarding/get_token?invite_link={invitation}").json()["token"]
    claims: Final = json.loads(base64.urlsafe_b64decode(session.split(".")[1] + "=="))
    return proxy.client.post(
        "/onboarding/claim_token",
        json={"invitation_link": invitation, "user_id": user_id, "password": f"Aa1!{uuid.uuid4().hex}"},
        headers={"Authorization": f"Bearer {claims['key']}"},
    ).status_code


def test_an_org_admins_mail_and_dashboard_share_one_link(gateway: Gateway, tmp_path: Path) -> None:
    with smtp_sink() as mailbox:
        with _mailing_proxy(gateway, tmp_path, mailbox, ROLES_ON) as proxy, proxy.scenario() as owned:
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
        with _mailing_proxy(gateway, tmp_path, mailbox, ROLES_ON) as proxy, proxy.scenario() as owned:
            organization, org_admin = _organization_with_admin(owned)
            user_id: Final = uuid.uuid4().hex
            email: Final = _add_with_mail(proxy, owned, organization, org_admin, user_id)
            shown: Final = str(json.loads(_invite(proxy, owned, user_id, org_admin)[1])["id"])
            write_rows(spend, (shown,), database_url=proxy.database_url)

            assert _link(mailbox, email) == shown
            assert _invitations(proxy, user_id) == [shown]


def test_a_role_given_while_the_mail_is_being_made_is_seen(gateway: Gateway, tmp_path: Path) -> None:
    with smtp_sink() as mailbox:
        with _mailing_proxy(gateway, tmp_path, mailbox, ROLES_ON) as proxy, proxy.scenario() as owned:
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
                holder.execute(ASSIGN_BY_SQL, (user_id, "mcp-viewer", "admin"))
            owned.cleanups.callback(_take, proxy, user_id)

            assert _link(mailbox, email) == ""
            assert _invitations(proxy, user_id) == []


def test_the_welcome_mail_is_unchanged_while_roles_are_off(gateway: Gateway, tmp_path: Path) -> None:
    with smtp_sink() as mailbox:
        with _mailing_proxy(gateway, tmp_path, mailbox, {}) as proxy, proxy.scenario() as owned:
            email: Final = f"{uuid.uuid4().hex}@integration.test"
            user_id: Final = owned.user(user_email=email, send_invite_email=True)
            link: Final = _link(mailbox, email)

            assert link
            assert _claimable(proxy, user_id) == [user_id]
