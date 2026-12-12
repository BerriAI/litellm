from pathlib import Path
from threading import Event
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually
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
    cap_refused: Final = Event()
    removed_refused: Final = Event()

    def accept_recipient(recipient: str) -> bool:
        if recipient == "removed@example.com" and not removed_refused.is_set():
            removed_refused.set()
            return False
        if recipient == "cap@example.com" and not cap_refused.is_set():
            cap_refused.set()
            return False
        return True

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
                        "50": ["removed@example.com", "finance@example.com"],
                        "100": ["cap@example.com"],
                    }
                },
            )
            other: Final = scenario.organization(
                max_budget=0.12, metadata={"max_budget_alert_emails": {"50": ["other@example.com"]}}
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

            proxy.chat(model, key=second, text="Research reaches half its budget")
            half: Final = eventually(inbox.deliveries, lambda mail: len(mail) >= 2, seconds=70)[1]
            assert half.recipients == ("finance@example.com",)
            assert removed_refused.wait(timeout=70)
            assert "50%" in half.subject and "Organization" in half.subject
            assert all(value in half.html for value in ("Research &amp; Design", "$0.12", "$0.24"))

            updated: Final = proxy.request(
                "PATCH",
                f"/v2/organization/{org}",
                {"metadata": {"max_budget_alert_emails": {"50": ["late@example.com"], "100": ["cap@example.com"]}}},
            )
            assert updated.status_code == 200, updated.text
            proxy.chat(model, key=first, text="Third Research charge")
            org_spend_query: Final = 'SELECT spend FROM "LiteLLM_OrganizationTable" WHERE organization_id=%s'
            eventually(
                lambda: proxy.rows(org_spend_query, (org,)),
                lambda rows: rows == [{"spend": pytest.approx(0.18)}],
                seconds=70,
            )
            proxy.chat(model, key=second, text="Research reaches its full budget")
            assert cap_refused.wait(timeout=70)
            assert proxy.rows(org_spend_query, (org,)) == [{"spend": pytest.approx(0.24)}]
            budget: Final = proxy.request(
                "PATCH", f"/v2/organization/{org}", {"max_budget": 0.48, "budget_duration": "60d"}
            )
            assert budget.status_code == 200, budget.text
            reset: Final = proxy.request("PATCH", "/organization/update", {"organization_id": org, "spend": 0})
            assert reset.status_code == 200, reset.text
            eventually(
                lambda: proxy.rows(
                    'SELECT pending FROM "LiteLLM_OrganizationBudgetEmail" WHERE organization_id=%s ORDER BY percentage',
                    (org,),
                ),
                lambda rows: rows == [{"pending": []}, {"pending": []}],
                seconds=90,
            )
            capped: Final = inbox.deliveries()
            assert [item.recipients for item in capped] == [
                ("other@example.com",),
                ("finance@example.com",),
                ("cap@example.com",),
            ]
            assert "100%" in capped[-1].subject
            assert "$0.24" in capped[-1].html and "$0.48" not in capped[-1].html
            assert proxy.rows(org_spend_query, (org,)) == [{"spend": 0}]
