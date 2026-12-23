from pathlib import Path
from threading import Event
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually
from integration._support.database import period_spend, write_rows
from integration._support.mail import smtp_sink
from integration._support.process import owned_proxy


@pytest.mark.parametrize("ledger", [True, False], ids=["ledger", "direct"])
def test_organization_threshold_emails_count_spend_across_teams(gateway: Gateway, tmp_path: Path, ledger: bool) -> None:
    base: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config: Final = {
        **base,
        "general_settings": {**base["general_settings"], "alerting": ["email"], "use_spend_logs_ledger": ledger},
    }
    path: Final = tmp_path / "organization-emails.yaml"
    path.write_text(yaml.safe_dump(config))
    refusals: Final = {
        address: Event()
        for address in ("removed@example.com", "retained@example.com", "cap@example.com", "pending@example.com")
    }

    def accept_recipient(recipient: str) -> bool:
        refused: Final = refusals.get(recipient)
        if refused is None or refused.is_set():
            return True
        refused.set()
        return False

    with smtp_sink(accept_recipient=accept_recipient) as inbox:
        smtp: Final = {
            "SMTP_HOST": inbox.host,
            "SMTP_PORT": str(inbox.port),
            "SMTP_TLS": "False",
            "SMTP_SENDER_EMAIL": "alerts@integration.test",
        }
        with owned_proxy(gateway, tmp_path, smtp, workers=2, config=path) as proxy, proxy.scenario() as scenario:
            model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
            org: Final = scenario.organization(
                organization_alias="Research & Design",
                max_budget=0.24,
                budget_duration="30d",
                metadata={
                    "max_budget_alert_emails": {
                        "50": ["removed@example.com", "retained@example.com", "finance@example.com"],
                        "100": ["cap@example.com"],
                    }
                },
            )
            other: Final = scenario.organization(
                max_budget=0.12,
                metadata={"max_budget_alert_emails": {"50": ["other@example.com", "pending@example.com"]}},
            )
            owner: Final = scenario.user(user_email="owner@example.com")
            first, second, unrelated = (
                scenario.key(team_id=scenario.team(organization_id=identity), user_id=owner)
                for identity in (org, org, other)
            )
            proxy.chat(model, key=first, text="First charge in Research")
            proxy.chat(model, key=unrelated, text="Independent organization")
            early: Final = eventually(inbox.deliveries, lambda mail: bool(mail), seconds=70)
            assert [item.recipients for item in early] == [("other@example.com",)]
            assert refusals["pending@example.com"].wait(timeout=70)
            # Simulate a legacy writer storing metadata that the API would reject.
            write_rows(
                'UPDATE "LiteLLM_OrganizationTable" SET metadata = %s::jsonb WHERE organization_id = %s',
                ('{"max_budget_alert_emails": {"50": []}}', other),
                database_url=proxy.database_url,
            )

            proxy.chat(model, key=second, text="Research reaches half its budget")
            half: Final = eventually(inbox.deliveries, lambda mail: len(mail) >= 2, seconds=70)[1]
            assert half.recipients == ("finance@example.com",)
            assert refusals["removed@example.com"].wait(timeout=70)
            assert refusals["retained@example.com"].wait(timeout=70)
            assert "50%" in half.subject and "Organization" in half.subject
            assert all(value in half.html for value in ("Research &amp; Design", "$0.12", "$0.24"))

            updated: Final = proxy.request(
                "PATCH",
                f"/v2/organization/{org}",
                {
                    "metadata": {
                        "max_budget_alert_emails": {
                            "50": ["late@example.com", "retained@example.com", "finance@example.com"],
                            "75": ["late@example.com"],
                            "100": ["cap@example.com"],
                        }
                    }
                },
            )
            assert updated.status_code == 200, updated.text
            proxy.chat(model, key=first, text="Third Research charge")
            org_spend_query: Final = period_spend("LiteLLM_OrganizationTable") + " WHERE organization_id=%s"
            eventually(
                lambda: proxy.rows(org_spend_query, (org,)),
                lambda rows: rows == [{"spend": pytest.approx(0.18)}],
                seconds=70,
            )
            proxy.chat(model, key=second, text="Research reaches its full budget")
            assert refusals["cap@example.com"].wait(timeout=70)
            assert proxy.rows(org_spend_query, (org,)) == [{"spend": pytest.approx(0.24)}]
            budget: Final = proxy.request(
                "PATCH", f"/v2/organization/{org}", {"max_budget": 0.48, "budget_duration": "60d"}
            )
            assert budget.status_code == 200, budget.text
            reset: Final = proxy.request("PATCH", "/organization/update", {"organization_id": org, "spend": 0})
            assert reset.status_code == 200, reset.text
            eventually(
                lambda: proxy.rows(
                    'SELECT pending FROM "LiteLLM_OrganizationBudgetEmail" '
                    "WHERE organization_id IN (%s, %s) AND next_attempt_at IS NULL",
                    (org, other),
                ),
                lambda rows: rows == [{"pending": []}] * 4,
                seconds=90,
            )
            capped: Final = inbox.deliveries()
            assert sorted(item.recipients for item in capped) == [
                ("cap@example.com",),
                ("finance@example.com",),
                ("late@example.com",),
                ("other@example.com",),
                ("retained@example.com",),
            ]
            by_recipient: Final = {item.recipients[0]: item for item in capped}
            assert "50%" in by_recipient["retained@example.com"].subject
            assert "75%" in by_recipient["late@example.com"].subject
            cap: Final = by_recipient["cap@example.com"]
            assert "100%" in cap.subject
            assert "$0.24" in cap.html and "$0.48" not in cap.html
            assert proxy.rows(org_spend_query, (org,)) == [{"spend": 0}]
