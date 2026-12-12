import time
from pathlib import Path
from typing import Final

import yaml
from integration._support.client import Gateway
from integration._support.process import OwnedState, owned_proxy_process
from pydantic import JsonValue


def _api_request(email: str, cost: float) -> JsonValue:
    return {
        "eventName": "claude_code.api_request",
        "timeUnixNano": str(time.time_ns()),
        "attributes": [
            {"key": "user.email", "value": {"stringValue": email}},
            {"key": "model", "value": {"stringValue": "attribution-model"}},
            {"key": "cost_usd", "value": {"doubleValue": cost}},
        ],
    }


def test_external_usage_ignores_profile_email_without_an_explicit_mapping(gateway: Gateway, tmp_path: Path) -> None:
    unclaimed_email: Final = "unmapped@example.com"
    mapped_email: Final = "mapped@example.com"
    mapped_user: Final = "mapped-user"
    config: Final = tmp_path / "external-usage.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "disable_model_info_refresh": True,
                    "external_usage_sources": {
                        "claude_code_otel": True,
                        "user_mapping": {f" {mapped_email.upper()} ": mapped_user},
                    },
                },
                "litellm_settings": {
                    "cache": True,
                    "cache_params": {
                        "type": "redis",
                        "host": "os.environ/REDIS_HOST",
                        "port": "os.environ/REDIS_PORT",
                    },
                },
            }
        )
    )
    with (
        owned_proxy_process(gateway, tmp_path, {}, config=config, state=OwnedState.PRIVATE) as owned,
        owned.gateway.scenario() as scenario,
    ):
        scenario.user(user_email=unclaimed_email)
        scenario.user(user_id=mapped_user, user_email="different-profile@example.com")
        response: Final = owned.gateway.request(
            "POST",
            "/external-usage/v1/logs",
            {
                "resourceLogs": [
                    {
                        "scopeLogs": [
                            {
                                "logRecords": [
                                    _api_request(f" {unclaimed_email.upper()} ", 1.25),
                                    _api_request(mapped_email, 2.5),
                                ],
                            },
                        ],
                    },
                ],
            },
        )
        assert response.status_code == 200, response.text
        assert owned.gateway.rows(
            'SELECT user_id, spend FROM "LiteLLM_DailyUserSpend" WHERE endpoint = %s ORDER BY spend',
            ("external_usage_otel",),
        ) == [
            {"user_id": unclaimed_email, "spend": 1.25},
            {"user_id": mapped_user, "spend": 2.5},
        ]
