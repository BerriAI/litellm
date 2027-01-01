import os
import re
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final

import httpx
import jwt
import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment, string_value
from integration._support.mail import Mailbox, smtp_sink
from integration._support.process import owned_proxy
from integration._support.wire import wire_server
from pydantic import JsonValue

from tests.integration.management.test_sso_sign_in import CLIENT_ID, CLIENT_SECRET, _dashboard_session, _idp_reply

SCAN_SECONDS: Final = 2
ALERT_DAYS: Final = 7
SESSION_KEY_SQL: Final = """
SELECT team_id, user_id,
  expires > now() AT TIME ZONE 'utc' AND expires <= (now() AT TIME ZONE 'utc') + make_interval(days => %s::int) AS due
FROM "LiteLLM_VerificationToken" WHERE token = %s
"""
OPTED_IN: Final[Mapping[str, JsonValue]] = {"duration": "10d", "metadata": {"key_expiry_alert_days": 30}}


@dataclass(frozen=True, slots=True)
class DashboardSession:
    user_id: str
    user_email: str
    key: str


@dataclass(frozen=True, slots=True)
class AlertingProxy:
    gateway: Gateway
    mailbox: Mailbox


def _alerting_config(directory: Path) -> Path:
    base: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    path: Final = directory / "key-expiry-alerts.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **base,
                "general_settings": {
                    **base["general_settings"],
                    "key_expiry_alert_days": ALERT_DAYS,
                    "password_policy_check_breached_passwords": False,
                },
                "litellm_settings": {**base["litellm_settings"], "callbacks": ["smtp_email"]},
            }
        )
    )
    return path


def _smtp_environment(mailbox: Mailbox) -> Mapping[str, str]:
    return {
        "SMTP_HOST": mailbox.host,
        "SMTP_PORT": str(mailbox.port),
        "SMTP_TLS": "False",
        "SMTP_SENDER_EMAIL": "alerts@integration.test",
        "LITELLM_KEY_EXPIRY_ALERT_CHECK_INTERVAL_SECONDS": str(SCAN_SECONDS),
    }


def _turn_on_expiry_emails(proxy: Gateway) -> None:
    enabled: Final = proxy.request(
        "PATCH", "/email/event_settings", {"settings": [{"event": "Virtual Key Expiring", "enabled": True}]}
    )
    assert enabled.status_code == 200, enabled.text


@pytest.fixture(scope="module")
def alerting(tmp_path_factory: pytest.TempPathFactory) -> Iterator[AlertingProxy]:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: key expiry alerts are an enterprise feature"
    directory: Final = tmp_path_factory.mktemp("key_expiry_alerts")
    with gateway_from_environment() as rig, smtp_sink() as mailbox, wire_server(_idp_reply) as idp:
        environment: Final = {
            **_smtp_environment(mailbox),
            "GENERIC_CLIENT_ID": CLIENT_ID,
            "GENERIC_CLIENT_SECRET": CLIENT_SECRET,
            "GENERIC_AUTHORIZATION_ENDPOINT": f"{idp.url}/authorize",
            "GENERIC_TOKEN_ENDPOINT": f"{idp.url}/token",
            "GENERIC_USERINFO_ENDPOINT": f"{idp.url}/userinfo",
            "OAUTHLIB_INSECURE_TRANSPORT": "1",
        }
        with owned_proxy(
            rig,
            directory,
            environment,
            config=_alerting_config(directory),
            workers=2,
            remove_environment=("PROXY_BASE_URL",),
        ) as proxy:
            _turn_on_expiry_emails(proxy)
            yield AlertingProxy(proxy, mailbox)


def _alerts(mailbox: Mailbox) -> list[tuple[tuple[str, ...], str]]:
    return [
        (mail.recipients, "".join(re.findall(r'<div class="key">(.*?)</div>', mail.html)))
        for mail in mailbox.deliveries()
        if mail.subject == "LiteLLM: Virtual Key Expiring"
    ]


def _keys_alerted(mailbox: Mailbox, owner_email: str) -> list[str]:
    return [shown for recipients, shown in _alerts(mailbox) if recipients == (owner_email,)]


def _new_key_is_alerted(
    scenario: Scenario,
    mailbox: Mailbox,
    owner: str,
    owner_email: str,
    team_id: str | None = None,
    created_with: str | None = None,
) -> str:
    alias: Final = f"expiring-{uuid.uuid4().hex}"
    created: Final = scenario.gateway.post(
        "/key/generate", {"key_alias": alias, "user_id": owner, "duration": "12h", "team_id": team_id}, key=created_with
    )
    scenario.cleanups.callback(scenario.delete_key, string_value(created["key"]))
    eventually(lambda: _keys_alerted(mailbox, owner_email), lambda shown: alias in shown, seconds=30)
    return alias


def _session_key(response: httpx.Response) -> str:
    assert response.status_code == 200, response.text
    session: Final = jwt.decode(string_value(response.json()["token"]), options={"verify_signature": False})
    return string_value(session["key"])


def _session_row(proxy: Gateway, session_key: str) -> list[dict[str, JsonValue]]:
    return proxy.rows(SESSION_KEY_SQL, (str(ALERT_DAYS), sha256(session_key.encode()).hexdigest()))


def _sign_in_as_admin(proxy: Gateway, scenario: Scenario) -> DashboardSession:
    email: Final = f"admin-{uuid.uuid4().hex}@integration.test"
    proxy.post("/user/update", {"user_id": "default_user_id", "user_email": email})
    login: Final = proxy.client.post("/v2/login", json={"username": "admin", "password": proxy.key})
    return DashboardSession("default_user_id", email, _session_key(login))


def _accept_an_invitation(proxy: Gateway, scenario: Scenario) -> DashboardSession:
    email: Final = f"invited-{uuid.uuid4().hex}@integration.test"
    invited: Final = scenario.user(user_email=email, user_role="internal_user")
    invitation: Final = string_value(proxy.post("/invitation/new", {"user_id": invited})["id"])
    opened: Final = _session_key(proxy.client.get("/onboarding/get_token", params={"invite_link": invitation}))
    claimed: Final = proxy.client.post(
        "/onboarding/claim_token",
        json={"invitation_link": invitation, "user_id": invited, "password": f"Dashboard-{uuid.uuid4()}"},
        headers={"Authorization": f"Bearer {opened}"},
    )
    return DashboardSession(invited, email, _session_key(claimed))


def _sign_in_with_sso(proxy: Gateway, scenario: Scenario) -> DashboardSession:
    subject: Final = f"sso-{uuid.uuid4().hex}"
    email: Final = f"{subject}@example.com"
    scenario.user(user_id=subject, user_email=email, user_role="internal_user")
    return DashboardSession(subject, email, string_value(_dashboard_session(proxy, subject)["key"]))


def test_signing_in_to_the_dashboard_sends_no_expiry_alert_for_the_session_key(
    gateway: Gateway, tmp_path: Path
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: key expiry alerts are an enterprise feature"
    owner_email: Final = f"owner-{uuid.uuid4().hex}@integration.test"
    password: Final = f"Dashboard-{uuid.uuid4()}"
    with smtp_sink() as mailbox:
        with (
            owned_proxy(gateway, tmp_path, _smtp_environment(mailbox), config=_alerting_config(tmp_path)) as candidate,
            candidate.scenario() as scenario,
        ):
            _turn_on_expiry_emails(candidate)
            owner: Final = scenario.user(user_email=owner_email, user_role="internal_user")
            candidate.post("/user/update", {"user_id": owner, "password": password})
            before_login: Final = _new_key_is_alerted(scenario, mailbox, owner, owner_email)

            login: Final = candidate.client.post("/v2/login", json={"username": owner_email, "password": password})
            assert _session_row(candidate, _session_key(login)) == [
                {"team_id": "litellm-dashboard", "user_id": owner, "due": True}
            ]

            team_id: Final = scenario.team()
            scenario.key(user_id=owner, duration="12h", team_id=team_id, blocked=True)
            after_login: Final = _new_key_is_alerted(scenario, mailbox, owner, owner_email, team_id)
            one_scan_later: Final = _new_key_is_alerted(scenario, mailbox, owner, owner_email)

            assert _alerts(mailbox) == [
                ((owner_email,), alias) for alias in (before_login, after_login, one_scan_later)
            ]


@pytest.mark.parametrize(
    "sign_in",
    [_sign_in_as_admin, _accept_an_invitation, _sign_in_with_sso],
    ids=["env-admin", "invitation", "sso"],
)
def test_other_dashboard_sign_ins_alert_only_for_the_keys_the_session_creates(
    alerting: AlertingProxy, sign_in: Callable[[Gateway, Scenario], DashboardSession]
) -> None:
    proxy: Final = alerting.gateway
    with proxy.scenario() as scenario:
        session: Final = sign_in(proxy, scenario)
        assert _session_row(proxy, session.key) == [
            {"team_id": "litellm-dashboard", "user_id": session.user_id, "due": True}
        ]
        created: Final = [
            _new_key_is_alerted(
                scenario, alerting.mailbox, session.user_id, session.user_email, created_with=session.key
            )
            for _ in range(2)
        ]
        assert _keys_alerted(alerting.mailbox, session.user_email) == created


def test_an_opted_in_key_on_the_dashboard_team_is_alerted_only_after_it_moves_to_a_real_team(
    alerting: AlertingProxy,
) -> None:
    proxy: Final = alerting.gateway
    owner_email: Final = f"owner-{uuid.uuid4().hex}@integration.test"
    alias: Final = f"moved-{uuid.uuid4().hex}"
    with proxy.scenario() as scenario:
        owner: Final = scenario.user(user_email=owner_email, user_role="internal_user")
        team_id: Final = scenario.team(members_with_roles=[{"role": "user", "user_id": owner}])
        moved: Final = scenario.key(key_alias=alias, user_id=owner, team_id="litellm-dashboard", **OPTED_IN)
        scans: Final = [_new_key_is_alerted(scenario, alerting.mailbox, owner, owner_email) for _ in range(2)]
        assert _keys_alerted(alerting.mailbox, owner_email) == scans

        proxy.post("/key/update", {"key": moved, "team_id": team_id})
        eventually(
            lambda: _keys_alerted(alerting.mailbox, owner_email), lambda shown: shown == [*scans, alias], seconds=30
        )


def test_keys_off_the_dashboard_team_keep_their_alert_rules(alerting: AlertingProxy) -> None:
    proxy: Final = alerting.gateway
    marker: Final = uuid.uuid4().hex
    owner_email: Final = f"owner-{marker}@integration.test"
    with proxy.scenario() as scenario:
        owner: Final = scenario.user(user_email=owner_email, user_role="internal_user")
        silent: Final[Mapping[str, Mapping[str, JsonValue]]] = {
            "no-owner": OPTED_IN,
            "owner-without-email": {**OPTED_IN, "user_id": scenario.user(user_role="internal_user")},
            "blocked": {**OPTED_IN, "user_id": owner, "blocked": True},
            "before-its-own-window": {**OPTED_IN, "user_id": owner, "metadata": {"key_expiry_alert_days": 3}},
            "before-the-default-window": {"duration": "10d", "user_id": owner},
        }
        alerted: Final[Mapping[str, Mapping[str, JsonValue]]] = {
            "no-team": {**OPTED_IN, "user_id": owner},
            "real-team": {**OPTED_IN, "user_id": owner, "team_id": scenario.team()},
            "longer-team-id": {
                **OPTED_IN,
                "user_id": owner,
                "team_id": scenario.team(team_id=f"litellm-dashboard-{marker}"),
            },
            "other-case-team-id": {
                **OPTED_IN,
                "user_id": owner,
                "team_id": scenario.team(team_id="Litellm-Dashboard"),
            },
        }
        for name, fields in {**silent, **alerted}.items():
            scenario.key(key_alias=f"{name}-{marker}", **fields)
        for _ in range(2):
            _new_key_is_alerted(scenario, alerting.mailbox, owner, owner_email)

        assert sorted(alert for alert in _alerts(alerting.mailbox) if marker in alert[1]) == sorted(
            ((owner_email,), f"{name}-{marker}") for name in alerted
        )
