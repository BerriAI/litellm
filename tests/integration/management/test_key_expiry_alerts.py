import os
import re
import uuid
from hashlib import sha256
from pathlib import Path
from typing import Final

import jwt
import yaml
from integration._support.client import Gateway, Scenario, eventually, string_value
from integration._support.mail import Mailbox, smtp_sink
from integration._support.process import owned_proxy

SCAN_SECONDS: Final = 2
ALERT_DAYS: Final = 7
SESSION_KEY_SQL: Final = """
SELECT team_id, user_id,
  expires > now() AT TIME ZONE 'utc' AND expires <= (now() AT TIME ZONE 'utc') + make_interval(days => %s::int) AS due
FROM "LiteLLM_VerificationToken" WHERE token = %s
"""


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


def _keys_alerted(mailbox: Mailbox, owner_email: str) -> list[str]:
    alerts: Final = [mail for mail in mailbox.deliveries() if mail.subject == "LiteLLM: Virtual Key Expiring"]
    assert all(mail.recipients == (owner_email,) for mail in alerts), alerts
    bodies: Final = "\n".join(mail.html for mail in alerts)
    return re.findall(r'<div class="key">(.*?)</div>', bodies)


def _new_key_is_alerted(
    scenario: Scenario, mailbox: Mailbox, owner: str, owner_email: str, team_id: str | None = None
) -> str:
    alias: Final = f"expiring-{uuid.uuid4().hex}"
    scenario.key(key_alias=alias, user_id=owner, duration="12h", team_id=team_id)
    eventually(lambda: _keys_alerted(mailbox, owner_email), lambda shown: alias in shown, seconds=30)
    return alias


def test_signing_in_to_the_dashboard_sends_no_expiry_alert_for_the_session_key(
    gateway: Gateway, tmp_path: Path
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: key expiry alerts are an enterprise feature"
    owner_email: Final = f"owner-{uuid.uuid4().hex}@integration.test"
    password: Final = f"Dashboard-{uuid.uuid4()}"
    with smtp_sink() as mailbox:
        overrides: Final = {
            "SMTP_HOST": mailbox.host,
            "SMTP_PORT": str(mailbox.port),
            "SMTP_TLS": "False",
            "SMTP_SENDER_EMAIL": "alerts@integration.test",
            "LITELLM_KEY_EXPIRY_ALERT_CHECK_INTERVAL_SECONDS": str(SCAN_SECONDS),
        }
        with (
            owned_proxy(gateway, tmp_path, overrides, config=_alerting_config(tmp_path)) as candidate,
            candidate.scenario() as scenario,
        ):
            enabled: Final = candidate.request(
                "PATCH",
                "/email/event_settings",
                {"settings": [{"event": "Virtual Key Expiring", "enabled": True}]},
            )
            assert enabled.status_code == 200, enabled.text
            owner: Final = scenario.user(user_email=owner_email, user_role="internal_user")
            candidate.post("/user/update", {"user_id": owner, "password": password})
            before_login: Final = _new_key_is_alerted(scenario, mailbox, owner, owner_email)

            login: Final = candidate.client.post("/v2/login", json={"username": owner_email, "password": password})
            assert login.status_code == 200, login.text
            session: Final = jwt.decode(string_value(login.json()["token"]), options={"verify_signature": False})
            session_token: Final = sha256(string_value(session["key"]).encode()).hexdigest()
            assert candidate.rows(SESSION_KEY_SQL, (str(ALERT_DAYS), session_token)) == [
                {"team_id": "litellm-dashboard", "user_id": owner, "due": True}
            ]

            team_id: Final = scenario.team()
            scenario.key(user_id=owner, duration="12h", team_id=team_id, blocked=True)
            after_login: Final = _new_key_is_alerted(scenario, mailbox, owner, owner_email, team_id)
            one_scan_later: Final = _new_key_is_alerted(scenario, mailbox, owner, owner_email)

            assert _keys_alerted(mailbox, owner_email) == [before_login, after_login, one_scan_later]
