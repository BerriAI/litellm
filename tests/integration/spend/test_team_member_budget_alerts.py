import os
import uuid
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows
from integration._support.mail import Delivery, smtp_sink
from integration._support.process import WorkerHealthcheck, owned_proxy, owned_proxy_process
from redis import Redis

pytestmark: Final = pytest.mark.shares_worker_state

MEMBER_BUDGET: Final = 0.10
CALL_COST: Final = 20 * 0.001 + 20 * 0.002


def _membership_spend(user_id: str, team_id: str) -> float:
    rows: Final = read_rows(
        'SELECT spend FROM "LiteLLM_TeamMembership" WHERE user_id = %s AND team_id = %s', (user_id, team_id)
    )
    return float(str(rows[0]["spend"])) if rows else 0.0


def test_team_member_budget_thresholds_email_member_and_configured_recipients(gateway: Gateway, tmp_path: Path) -> None:
    member_email: Final = f"member-{uuid.uuid4().hex}@integration.test"
    finance_email: Final = f"finance-{uuid.uuid4().hex}@integration.test"
    configuration: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    configuration["general_settings"]["alerting"] = ["email"]
    path: Final = tmp_path / "email-alerting.yaml"
    path.write_text(yaml.safe_dump(configuration))
    with smtp_sink() as mailbox:
        overrides: Final = {
            "SMTP_HOST": mailbox.host,
            "SMTP_PORT": str(mailbox.port),
            "SMTP_TLS": "False",
            "SMTP_SENDER_EMAIL": "alerts@integration.test",
        }
        with owned_proxy(gateway, tmp_path, overrides, config=path) as candidate, candidate.scenario() as scenario:
            model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
            user_id: Final = scenario.user(user_email=member_email)
            team_id: Final = scenario.team(
                models=[model],
                team_member_budget=MEMBER_BUDGET,
                metadata={"team_member_max_budget_alert_emails": {"50": [], "100": [finance_email]}},
            )
            candidate.post("/team/member_add", {"team_id": team_id, "member": {"user_id": user_id, "role": "user"}})
            key: Final = scenario.key(team_id=team_id, user_id=user_id)

            first: Final = candidate.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": "first call"}]},
                key=key,
            )
            assert first.status_code == 200, first.text
            assert float(first.headers["x-litellm-response-cost"]) == pytest.approx(CALL_COST)
            eventually(
                lambda: _membership_spend(user_id, team_id), lambda spend: spend == pytest.approx(CALL_COST), seconds=70
            )
            assert mailbox.deliveries() == (), "no threshold is reached before the first call is recorded"

            second: Final = candidate.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": "second call"}]},
                key=key,
            )
            assert second.status_code == 200, second.text
            halfway: Final = eventually(mailbox.deliveries, lambda found: len(found) >= 1, seconds=30)
            assert [delivery.recipients for delivery in halfway] == [(member_email,)], halfway
            assert "50%" in halfway[0].subject, halfway[0].subject
            assert f"${MEMBER_BUDGET}" in halfway[0].html, halfway[0].html
            eventually(
                lambda: _membership_spend(user_id, team_id),
                lambda spend: spend == pytest.approx(2 * CALL_COST),
                seconds=70,
            )

            third: Final = candidate.request(
                "POST",
                "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": "third call"}]},
                key=key,
            )
            assert third.status_code == 422 and third.json()["error"]["type"] == "budget_exceeded", third.text
            capped: Final = eventually(mailbox.deliveries, lambda found: len(found) >= 3, seconds=30)
            hundred: Final = capped[1:]
            assert all("100%" in delivery.subject for delivery in hundred), capped
            assert {recipient for delivery in hundred for recipient in delivery.recipients} == {
                member_email,
                finance_email,
            }, capped
            assert all(member_email in delivery.html and f"${MEMBER_BUDGET}" in delivery.html for delivery in hundred)
            assert len(capped) == 3, capped


def _router_redis_only_config(tmp_path: Path) -> Path:
    base: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    configuration: Final = {
        **base,
        "general_settings": {**base["general_settings"], "alerting": ["email"]},
        "litellm_settings": {
            name: value
            for name, value in base["litellm_settings"].items()
            if name not in ("cache", "cache_params", "enable_redis_auth_cache")
        },
        "router_settings": {
            **base["router_settings"],
            "redis_host": "os.environ/ALERT_ROUTER_REDIS_HOST",
            "redis_port": "os.environ/ALERT_ROUTER_REDIS_PORT",
        },
    }
    path: Final = tmp_path / "router-redis-email-alerting.yaml"
    path.write_text(yaml.safe_dump(configuration))
    return path


def test_team_member_threshold_email_is_sent_once_by_two_workers_sharing_only_router_redis(
    gateway: Gateway, tmp_path: Path
) -> None:
    member_email: Final = f"member-{uuid.uuid4().hex}@integration.test"
    member_budget: Final = 0.20
    with smtp_sink() as mailbox, Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"])) as redis:
        overrides: Final = {
            "SMTP_HOST": mailbox.host,
            "SMTP_PORT": str(mailbox.port),
            "SMTP_TLS": "False",
            "SMTP_SENDER_EMAIL": "alerts@integration.test",
            "ALERT_ROUTER_REDIS_HOST": os.environ["REDIS_HOST"],
            "ALERT_ROUTER_REDIS_PORT": os.environ["REDIS_PORT"],
        }
        with (
            owned_proxy_process(
                gateway,
                tmp_path,
                overrides,
                config=_router_redis_only_config(tmp_path),
                remove_environment=("REDIS_HOST", "REDIS_PORT", "REDIS_URL"),
                workers=2,
                healthcheck=WorkerHealthcheck.LENIENT,
            ) as owned,
            owned.gateway.scenario() as scenario,
        ):
            candidate: Final = owned.gateway
            model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
            user_id: Final = scenario.user(user_email=member_email)
            team_id: Final = scenario.team(
                models=[model],
                team_member_budget=member_budget,
                metadata={"team_member_max_budget_alert_emails": {"50": []}},
            )
            candidate.post("/team/member_add", {"team_id": team_id, "member": {"user_id": user_id, "role": "user"}})
            key: Final = scenario.key(team_id=team_id, user_id=user_id)

            def call(content: str) -> None:
                with httpx.Client(base_url=candidate.client.base_url, timeout=60, trust_env=False) as fresh:
                    response: Final = fresh.post(
                        "/v1/chat/completions",
                        json={"model": model, "messages": [{"role": "user", "content": content}]},
                        headers={"Authorization": f"Bearer {key}"},
                    )
                assert response.status_code == 200, response.text

            def settle(calls: int) -> None:
                eventually(
                    lambda: _membership_spend(user_id, team_id),
                    lambda spend: spend == pytest.approx(calls * CALL_COST),
                    seconds=70,
                )

            claim_key: Final = f"email_budget_alerts:max_budget_alert:50:team_member:{user_id}:{team_id}"
            counting, cold = sorted(owned.worker_pids())
            with owned.suspended(cold):
                for number in (1, 2):
                    call(f"call {number} below the threshold")
                    settle(number)
            assert mailbox.deliveries() == (), "spend is checked before each call, so 30% sends nothing"

            with owned.suspended(counting):
                call("over 50% on the worker that reads the member's spend from the database")
            eventually(mailbox.deliveries, lambda found: len(found) >= 1, seconds=30)
            with owned.suspended(cold):
                call("over 50% on the worker that counted both earlier calls")
            settle(4)

            def observed() -> tuple[tuple[Delivery, ...], bytes | None]:
                return mailbox.deliveries(), redis.get(claim_key)

            deliveries, claims = eventually(
                observed, lambda seen: len(seen[0]) >= 2 or seen[1] == b"2", seconds=30, return_last_on_timeout=True
            )
            assert [delivery.recipients for delivery in deliveries] == [(member_email,)], [
                delivery.subject for delivery in deliveries
            ]
            assert "50%" in deliveries[0].subject, deliveries[0].subject
            assert claims == b"2", "both workers must claim the 50% alert in the Redis they share"
