import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows
from integration._support.mail import Delivery, smtp_sink
from integration._support.process import owned_proxy

pytestmark: Final = pytest.mark.shares_worker_state

BUDGET: Final = 0.10
CALL_COST: Final = 20 * 0.001 + 20 * 0.002
SIGNATURE: Final = "<p>Regards,<br/>Platform Operations</p><a href='https://ops.example.com'>ops.example.com</a>"
DEFAULT_SIGN_OFF: Final = ("Best, <br />", "The LiteLLM team <br />")


@dataclass(frozen=True, slots=True)
class BudgetEmails:
    team: str
    owner: str


def _spend(table: str, column: str, identity: str) -> float:
    rows: Final = read_rows(f'SELECT spend FROM "{table}" WHERE {column} = %s', (identity,))
    return float(str(rows[0]["spend"])) if rows else 0.0


def _only(deliveries: tuple[Delivery, ...], recipient: str, marker: str) -> tuple[Delivery, ...]:
    return tuple(found for found in deliveries if found.recipients == (recipient,) and marker in found.html)


def _budget_emails(
    gateway: Gateway, tmp_path: Path, environment: Mapping[str, str], remove_environment: tuple[str, ...] = ()
) -> BudgetEmails:
    """Cross a team budget and a key budget on an owned proxy, returning the HTML each recipient got."""
    member_email: Final = f"member-{uuid.uuid4().hex}@integration.test"
    owner_email: Final = f"owner-{uuid.uuid4().hex}@integration.test"
    team_alias: Final = f"signed-team-{uuid.uuid4().hex}"
    key_alias: Final = f"signed-key-{uuid.uuid4().hex}"
    configuration: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    configuration["general_settings"]["alerting"] = ["email"]
    configuration["general_settings"]["user_api_key_cache_ttl"] = 1
    path: Final = tmp_path / "email-alerting.yaml"
    path.write_text(yaml.safe_dump(configuration))
    with smtp_sink() as mailbox:
        overrides: Final = {
            "SMTP_HOST": mailbox.host,
            "SMTP_PORT": str(mailbox.port),
            "SMTP_TLS": "False",
            "SMTP_SENDER_EMAIL": "alerts@integration.test",
            **environment,
        }
        with (
            owned_proxy(gateway, tmp_path, overrides, config=path, remove_environment=remove_environment) as candidate,
            candidate.scenario() as scenario,
        ):
            model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)

            def call(key: str) -> int:
                return candidate.request(
                    "POST",
                    "/v1/chat/completions",
                    {"model": model, "messages": [{"role": "user", "content": f"call {uuid.uuid4().hex}"}]},
                    key=key,
                ).status_code

            def spend_through(key: str, table: str, column: str, identity: str) -> None:
                for calls in (1, 2):
                    assert call(key) == 200
                    eventually(
                        lambda: _spend(table, column, identity),
                        lambda spend, calls=calls: spend == pytest.approx(calls * CALL_COST),
                        seconds=70,
                    )
                assert call(key) == 422, "two recorded calls put the spend over the budget"

            member: Final = scenario.user(user_email=member_email)
            team_id: Final = scenario.team(team_alias=team_alias, models=[model], max_budget=BUDGET)
            candidate.post("/team/member_add", {"team_id": team_id, "member": {"role": "user", "user_id": member}})
            spend_through(scenario.key(team_id=team_id), "LiteLLM_TeamTable", "team_id", team_id)
            team_mail: Final = eventually(
                lambda: _only(mailbox.deliveries(), member_email, team_alias), bool, seconds=30
            )

            owner: Final = scenario.user(user_email=owner_email)
            owner_key: Final = scenario.key(key_alias=key_alias, user_id=owner, models=[model], max_budget=BUDGET)
            spend_through(owner_key, "LiteLLM_VerificationToken", "key_alias", key_alias)
            owner_mail: Final = eventually(
                lambda: _only(mailbox.deliveries(), owner_email, f"Hi {owner}"),
                bool,
                seconds=30,
            )
            return BudgetEmails(team=team_mail[-1].html, owner=owner_mail[-1].html)


def test_licensed_budget_emails_end_with_the_configured_email_signature(gateway: Gateway, tmp_path: Path) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: EMAIL_SIGNATURE is an enterprise feature"
    emails: Final = _budget_emails(gateway, tmp_path, {"EMAIL_SIGNATURE": SIGNATURE})
    for html in (emails.team, emails.owner):
        assert html.rstrip().endswith(SIGNATURE), html
        assert not any(line in html for line in DEFAULT_SIGN_OFF), html


def test_licensed_budget_emails_drop_the_sign_off_when_the_email_signature_is_empty(
    gateway: Gateway, tmp_path: Path
) -> None:
    assert os.environ.get("LITELLM_LICENSE"), "LITELLM_LICENSE must be set: EMAIL_SIGNATURE is an enterprise feature"
    emails: Final = _budget_emails(gateway, tmp_path, {"EMAIL_SIGNATURE": ""})
    for html in (emails.team, emails.owner):
        assert "If you have any questions" in html, html
        assert not any(line in html for line in DEFAULT_SIGN_OFF), html


@pytest.mark.parametrize(
    ("environment", "remove_environment"),
    [
        pytest.param({}, ("EMAIL_SIGNATURE",), id="no-signature-configured"),
        pytest.param({"EMAIL_SIGNATURE": SIGNATURE}, ("LITELLM_LICENSE",), id="signature-without-a-license"),
    ],
)
def test_budget_emails_keep_the_default_sign_off(
    gateway: Gateway, tmp_path: Path, environment: Mapping[str, str], remove_environment: tuple[str, ...]
) -> None:
    emails: Final = _budget_emails(gateway, tmp_path, environment, remove_environment)
    for html in (emails.team, emails.owner):
        assert all(line in html for line in DEFAULT_SIGN_OFF), html
        assert SIGNATURE not in html, html
