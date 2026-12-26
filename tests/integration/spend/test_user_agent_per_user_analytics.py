from hashlib import sha256
from typing import Final

import httpx
import pytest

from tests.integration._support.client import Gateway, Scenario, eventually

USER_AGENT: Final = "opencode/1.2.3"
TAG_ROLLUP: Final = (
    'SELECT tag, SUM(api_requests)::int AS requests FROM "LiteLLM_DailyTagSpend" '
    "WHERE api_key = %s GROUP BY tag ORDER BY tag"
)
USER_ROLLUP: Final = 'SELECT SUM(api_requests)::int AS requests FROM "LiteLLM_DailyUserSpend" WHERE user_id = %s'


def test_per_user_analytics_counts_a_request_with_two_user_agent_tags_once(
    gateway: Gateway, scenario: Scenario
) -> None:
    model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
    user_id: Final = scenario.user(user_email="per-user-analytics@example.com")
    key: Final = scenario.key(user_id=user_id)
    responses: Final = [
        gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "per user analytics"}]},
            key=key,
            headers={"User-Agent": USER_AGENT},
        )
        for _ in range(3)
    ]
    assert [response.status_code for response in responses] == [200, 200, 200], [r.text for r in responses]
    eventually(
        lambda: (
            gateway.rows(TAG_ROLLUP, (sha256(key.encode()).hexdigest(),)),
            gateway.rows(USER_ROLLUP, (user_id,)),
        ),
        lambda rollups: (
            rollups
            == (
                [{"tag": "User-Agent: opencode", "requests": 3}, {"tag": f"User-Agent: {USER_AGENT}", "requests": 3}],
                [{"requests": 3}],
            )
        ),
        seconds=70,
    )
    expected: Final = {
        "user_id": user_id,
        "user_email": "per-user-analytics@example.com",
        "user_agent": "User-Agent: opencode",
        "successful_requests": 3,
        "failed_requests": 0,
        "total_requests": 3,
        "total_tokens": sum(response.json()["usage"]["total_tokens"] for response in responses),
        "spend": pytest.approx(sum(float(response.headers["x-litellm-response-cost"]) for response in responses)),
    }

    unfiltered: Final = gateway.request("GET", "/tag/user-agent/per-user-analytics", params={"page_size": "1000"})
    assert unfiltered.status_code == 200, unfiltered.text
    assert [row for row in unfiltered.json()["results"] if row["user_id"] == user_id] == [expected], unfiltered.text

    one_tag: Final = gateway.request(
        "GET",
        "/tag/user-agent/per-user-analytics",
        params={"page_size": "1000", "tag_filters": "User-Agent: opencode"},
    )
    assert one_tag.status_code == 200, one_tag.text
    assert [row for row in one_tag.json()["results"] if row["user_id"] == user_id] == [expected], one_tag.text


def test_per_user_analytics_lists_only_users_with_user_agent_activity(
    gateway: Gateway,
    scenario: Scenario,
) -> None:
    model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
    user_id: Final = scenario.user(user_email="no-user-agent@example.com")
    key: Final = scenario.key(user_id=user_id)
    response: Final = gateway.client.send(
        httpx.Request(
            "POST",
            gateway.client.base_url.join("/v1/chat/completions"),
            json={"model": model, "messages": [{"role": "user", "content": "no user agent"}]},
            headers={"Authorization": f"Bearer {key}"},
        )
    )
    assert response.status_code == 200, response.text
    eventually(
        lambda: gateway.rows(USER_ROLLUP, (user_id,)),
        lambda rollup: rollup == [{"requests": 1}],
        seconds=70,
    )
    assert gateway.rows(TAG_ROLLUP, (sha256(key.encode()).hexdigest(),)) == []

    unfiltered: Final = gateway.request(
        "GET",
        "/tag/user-agent/per-user-analytics",
        params={"page_size": "1000"},
    )
    assert unfiltered.status_code == 200, unfiltered.text
    assert [row for row in unfiltered.json()["results"] if row["user_id"] == user_id] == [], unfiltered.text
