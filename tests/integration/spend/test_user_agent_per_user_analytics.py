import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from typing import Final, Literal
from uuid import uuid4

import httpx
import psycopg
import pytest
from pydantic import JsonValue

from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, build_bulk_upsert, merge_by_conflict_key
from tests.integration._support.client import Gateway, Scenario, eventually, list_value, object_value, string_value

USER_AGENT: Final = "opencode/1.2.3"
TAG_ROLLUP: Final = (
    'SELECT tag, SUM(api_requests)::int AS requests FROM "LiteLLM_DailyTagSpend" '
    'WHERE api_key = %s GROUP BY tag ORDER BY tag COLLATE "C"'
)
USER_ROLLUP: Final = 'SELECT SUM(api_requests)::int AS requests FROM "LiteLLM_DailyUserSpend" WHERE user_id = %s'
TAG_ROW_OF_AN_OLDER_RELEASE: Final = """
    INSERT INTO "LiteLLM_DailyTagSpend"
        (id, tag, date, api_key, model, custom_llm_provider, mcp_namespaced_tool_name, endpoint, prompt_tokens, spend,
         api_requests, successful_requests, updated_at)
    VALUES (gen_random_uuid()::text, $1, $2, $3, 'm', 'openai', '', '', $4, $5, $6, $6, now())
"""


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


def test_per_user_analytics_lists_a_user_whose_requests_carry_only_a_custom_tag(
    gateway: Gateway,
    scenario: Scenario,
) -> None:
    model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
    user_id: Final = scenario.user(user_email="custom-tag-only@example.com")
    key: Final = scenario.key(user_id=user_id)
    tag: Final = f"custom-tag-{user_id}"
    responses: Final = [
        gateway.client.send(
            httpx.Request(
                "POST",
                gateway.client.base_url.join("/v1/chat/completions"),
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "custom tag only"}],
                    "metadata": {"tags": [tag]},
                },
                headers={"Authorization": f"Bearer {key}"},
            )
        )
        for _ in range(2)
    ]
    assert [response.status_code for response in responses] == [200, 200], [r.text for r in responses]
    eventually(
        lambda: (
            gateway.rows(TAG_ROLLUP, (sha256(key.encode()).hexdigest(),)),
            gateway.rows(USER_ROLLUP, (user_id,)),
        ),
        lambda rollups: rollups == ([{"tag": tag, "requests": 2}], [{"requests": 2}]),
        seconds=70,
    )
    expected: Final = {
        "user_id": user_id,
        "user_email": "custom-tag-only@example.com",
        "user_agent": tag,
        "successful_requests": 2,
        "failed_requests": 0,
        "total_requests": 2,
        "total_tokens": sum(response.json()["usage"]["total_tokens"] for response in responses),
        "spend": pytest.approx(sum(float(response.headers["x-litellm-response-cost"]) for response in responses)),
    }

    unfiltered: Final = gateway.request("GET", "/tag/user-agent/per-user-analytics", params={"page_size": "1000"})
    assert unfiltered.status_code == 200, unfiltered.text
    assert [row for row in unfiltered.json()["results"] if row["user_id"] == user_id] == [expected], unfiltered.text

    filtered: Final = gateway.request(
        "GET",
        "/tag/user-agent/per-user-analytics",
        params={"page_size": "1000", "tag_filters": tag},
    )
    assert filtered.status_code == 200, filtered.text
    assert [row for row in filtered.json()["results"] if row["user_id"] == user_id] == [expected], filtered.text


def test_per_user_analytics_shows_the_user_agent_tag_ahead_of_a_busier_custom_tag(
    gateway: Gateway,
    scenario: Scenario,
) -> None:
    model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
    user_id: Final = scenario.user(user_email="mixed-tags@example.com")
    key: Final = scenario.key(user_id=user_id)
    tag: Final = f"custom-tag-{user_id}"
    body: Final = {
        "model": model,
        "messages": [{"role": "user", "content": "mixed tags"}],
        "metadata": {"tags": [tag]},
    }
    with_user_agent: Final = gateway.request(
        "POST", "/v1/chat/completions", body, key=key, headers={"User-Agent": "opencode"}
    )
    without_user_agent: Final = gateway.client.send(
        httpx.Request(
            "POST",
            gateway.client.base_url.join("/v1/chat/completions"),
            json=body,
            headers={"Authorization": f"Bearer {key}"},
        )
    )
    assert (with_user_agent.status_code, without_user_agent.status_code) == (200, 200)
    eventually(
        lambda: (
            gateway.rows(TAG_ROLLUP, (sha256(key.encode()).hexdigest(),)),
            gateway.rows(USER_ROLLUP, (user_id,)),
        ),
        lambda rollups: (
            rollups
            == ([{"tag": "User-Agent: opencode", "requests": 1}, {"tag": tag, "requests": 2}], [{"requests": 2}])
        ),
        seconds=70,
    )

    unfiltered: Final = gateway.request("GET", "/tag/user-agent/per-user-analytics", params={"page_size": "1000"})
    assert unfiltered.status_code == 200, unfiltered.text
    assert [
        (row["user_agent"], row["total_requests"]) for row in unfiltered.json()["results"] if row["user_id"] == user_id
    ] == [("User-Agent: opencode", 2)], unfiltered.text


@dataclass(frozen=True, slots=True)
class _Usage:
    """Daily usage of one key, written the way the running release or an older one writes it."""

    database: psycopg.Connection
    api_key: str
    tag: str
    today: str

    def tagged_by_an_older_release(self, requests: int) -> None:
        self.database.execute(
            TAG_ROW_OF_AN_OLDER_RELEASE,
            (self.tag, self.today, self.api_key, 10 * requests, 0.25 * requests, requests),
        )

    def tagged(self, user: str, requests: int) -> None:
        self._flush("tag", {"tag": self.tag, "user_id": user}, requests)

    def of_user(self, user: str, requests: int) -> None:
        self._flush("user", {"user_id": user}, requests)

    def _flush(self, entity: Literal["tag", "user"], identity: Mapping[str, str], requests: int) -> None:
        table: Final = DAILY_SPEND_TABLES[entity]
        row: Final = {
            **identity,
            "date": self.today,
            "api_key": self.api_key,
            "model": "m",
            "custom_llm_provider": "openai",
            "prompt_tokens": 10 * requests,
            "spend": 0.25 * requests,
            "api_requests": requests,
            "successful_requests": requests,
        }
        statement, params = build_bulk_upsert(table, merge_by_conflict_key(table, (row,)))
        self.database.execute(statement, params)


@contextmanager
def _usage_of_key(api_key: str) -> Iterator[_Usage]:
    today: Final = datetime.now(UTC).strftime("%Y-%m-%d")
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True, cursor_factory=psycopg.RawCursor) as database:
        try:
            yield _Usage(database, api_key, f"User-Agent: seeded-{uuid4().hex}", today)
        finally:
            database.execute("DELETE FROM \"LiteLLM_DailyTagSpend\" WHERE api_key = $1 AND model = 'm'", (api_key,))
            database.execute("DELETE FROM \"LiteLLM_DailyUserSpend\" WHERE api_key = $1 AND model = 'm'", (api_key,))


def _requests_per_user(gateway: Gateway, users: frozenset[str], **filters: str) -> dict[JsonValue, JsonValue]:
    body: Final = gateway.get("/tag/user-agent/per-user-analytics", {"page_size": "1000", **filters})
    rows: Final = tuple(object_value(row) for row in list_value(body["results"]))
    return {row["user_id"]: row["total_requests"] for row in rows if filters or row["user_id"] in users}


def _active_users(gateway: Gateway, tag: str) -> dict[str, list[JsonValue]]:
    return {
        path: [
            object_value(row)["active_users"] for row in list_value(gateway.get(path, {"tag_filters": tag})["results"])
        ]
        for path in ("/tag/dau", "/tag/wau", "/tag/mau")
    }


def _tag_summary(gateway: Gateway, tag: str) -> Sequence[JsonValue]:
    today: Final = datetime.now(UTC)
    dates: Final = {
        "start_date": (today - timedelta(days=1)).strftime("%Y-%m-%d"),
        "end_date": (today + timedelta(days=1)).strftime("%Y-%m-%d"),
    }
    return list_value(gateway.get("/tag/summary", {"tag_filters": tag, **dates})["results"])


def _summary_row(tag: str, unique_users: int, requests: int) -> dict[str, JsonValue]:
    return {
        "tag": tag,
        "unique_users": unique_users,
        "total_requests": requests,
        "successful_requests": requests,
        "failed_requests": 0,
        "total_tokens": 10 * requests,
        "total_spend": 0.25 * requests,
    }


def test_usage_an_older_release_stored_counts_for_the_owner_of_the_key(gateway: Gateway, scenario: Scenario) -> None:
    owner: Final = scenario.user()
    users: Final = frozenset({owner})
    with _usage_of_key(sha256(scenario.key(user_id=owner).encode()).hexdigest()) as usage:
        usage.tagged_by_an_older_release(2)
        usage.of_user(owner, 2)

        assert _requests_per_user(gateway, users) == {owner: 2}
        assert _requests_per_user(gateway, users, tag_filters=usage.tag) == {owner: 2}
        assert _requests_per_user(gateway, users, tag_filter=usage.tag) == {owner: 2}
        assert _active_users(gateway, usage.tag) == {"/tag/dau": [1], "/tag/wau": [1], "/tag/mau": [1]}
        assert _tag_summary(gateway, usage.tag) == [_summary_row(usage.tag, 1, 2)]


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("key:{key}", id="batch_of_a_key_without_a_user"),
        pytest.param("key:{rotated_key}", id="batch_of_a_rotated_key"),
        pytest.param("key:hashed-jwt-{key}", id="batch_of_a_jwt_without_a_user"),
        pytest.param("key:{unhashed_key}", id="batch_of_a_key_custom_auth_did_not_hash"),
        pytest.param("__db_unavailable_fallback__", id="request_during_a_database_outage"),
    ],
)
def test_a_name_litellm_made_up_is_not_listed_as_a_person(gateway: Gateway, name: str) -> None:
    unhashed_key: Final = f"partner-{uuid4().hex}"
    api_key: Final = sha256(unhashed_key.encode()).hexdigest()
    user: Final = name.format(key=api_key, rotated_key=sha256(uuid4().bytes).hexdigest(), unhashed_key=unhashed_key)
    with _usage_of_key(api_key) as usage:
        usage.tagged(user, 2)
        usage.of_user(user, 2)

        assert _requests_per_user(gateway, frozenset({user})) == {}
        assert _requests_per_user(gateway, frozenset({user}), tag_filters=usage.tag) == {}
        assert _requests_per_user(gateway, frozenset({user}), tag_filter=usage.tag) == {}
        assert _active_users(gateway, usage.tag) == {"/tag/dau": [], "/tag/wau": [], "/tag/mau": []}
        assert _tag_summary(gateway, usage.tag) == [_summary_row(usage.tag, 0, 2)]


def test_a_person_whose_user_id_starts_like_a_key_is_listed(gateway: Gateway) -> None:
    user: Final = f"key:{uuid4().hex}"
    with _usage_of_key(f"partner-{uuid4().hex}") as usage:
        usage.tagged(user, 2)
        usage.of_user(user, 2)

        assert _requests_per_user(gateway, frozenset({user})) == {user: 2}
        assert _requests_per_user(gateway, frozenset({user}), tag_filters=usage.tag) == {user: 2}
        assert _active_users(gateway, usage.tag) == {"/tag/dau": [1], "/tag/wau": [1], "/tag/mau": [1]}
        assert _tag_summary(gateway, usage.tag) == [_summary_row(usage.tag, 1, 2)]


@pytest.mark.parametrize("owned", [pytest.param(True, id="owned_key"), pytest.param(False, id="team_key")])
def test_usage_on_a_virtual_key_counts_for_its_owner_whoever_sent_it(
    gateway: Gateway, scenario: Scenario, owned: bool
) -> None:
    owner, alice, bob = scenario.user(), scenario.user(), scenario.user()
    users: Final = frozenset({owner, alice, bob})
    key: Final = scenario.key(user_id=owner) if owned else scenario.key(team_id=scenario.team())
    with _usage_of_key(sha256(key.encode()).hexdigest()) as usage:
        for user, requests in ((alice, 3), (bob, 2)):
            usage.tagged(user, requests)
            usage.of_user(user, requests)

        listed: Final = {owner: 5} if owned else {}
        assert _requests_per_user(gateway, users) == listed
        assert _requests_per_user(gateway, users, tag_filters=usage.tag) == listed
        active: Final = [1] if owned else []
        assert _active_users(gateway, usage.tag) == {"/tag/dau": active, "/tag/wau": active, "/tag/mau": active}
        assert _tag_summary(gateway, usage.tag) == [_summary_row(usage.tag, len(active), 5)]


def test_a_key_owner_is_listed_with_the_tool_used_most_on_their_keys(gateway: Gateway, scenario: Scenario) -> None:
    owner, alice, bob = scenario.user(), scenario.user(), scenario.user()
    own_key, shared_key = (sha256(scenario.key(user_id=owner).encode()).hexdigest() for _ in range(2))
    with _usage_of_key(own_key) as own, _usage_of_key(shared_key) as shared:
        own.tagged(owner, 1)
        own.of_user(owner, 1)
        for user in (alice, bob):
            shared.tagged(user, 5)
            shared.of_user(user, 5)

        body: Final = gateway.get("/tag/user-agent/per-user-analytics", {"page_size": "1000"})

        rows: Final = tuple(object_value(row) for row in list_value(body["results"]))
        assert {
            row["user_id"]: (row["user_agent"], row["total_requests"])
            for row in rows
            if row["user_id"] in (owner, alice, bob)
        } == {owner: (shared.tag, 11)}


def test_usage_on_a_deleted_key_counts_for_nobody(gateway: Gateway, scenario: Scenario) -> None:
    owner: Final = scenario.user()
    key: Final = string_value(gateway.post("/key/generate", {"user_id": owner})["key"])
    with _usage_of_key(sha256(key.encode()).hexdigest()) as usage:
        usage.tagged(owner, 2)
        usage.of_user(owner, 2)
        assert _requests_per_user(gateway, frozenset({owner})) == {owner: 2}

        gateway.post("/key/delete", {"keys": [key]})

        assert _requests_per_user(gateway, frozenset({owner})) == {}
        assert _requests_per_user(gateway, frozenset({owner}), tag_filters=usage.tag) == {}
        assert _active_users(gateway, usage.tag) == {"/tag/dau": [], "/tag/wau": [], "/tag/mau": []}
        assert _tag_summary(gateway, usage.tag) == [_summary_row(usage.tag, 0, 2)]


def test_usage_on_the_master_key_counts_for_nobody(gateway: Gateway) -> None:
    user: Final = f"admin-{uuid4().hex}"
    with _usage_of_key(LITELLM_PROXY_MASTER_KEY_ALIAS) as usage:
        usage.tagged(user, 2)
        usage.of_user(user, 2)

        assert _requests_per_user(gateway, frozenset({user})) == {}
        assert _requests_per_user(gateway, frozenset({user}), tag_filters=usage.tag) == {}
        assert _active_users(gateway, usage.tag) == {"/tag/dau": [], "/tag/wau": [], "/tag/mau": []}
        assert _tag_summary(gateway, usage.tag) == [_summary_row(usage.tag, 0, 2)]


def test_the_next_user_of_a_shared_key_is_not_shown_the_usage_an_older_release_stored(
    gateway: Gateway, scenario: Scenario
) -> None:
    alice: Final = scenario.user()
    bob: Final = scenario.user()
    users: Final = frozenset({alice, bob})
    with _usage_of_key(f"partner-{uuid4().hex}") as usage:
        usage.tagged_by_an_older_release(5)
        usage.of_user(bob, 5)
        assert _requests_per_user(gateway, users) == {bob: 5}

        usage.tagged(alice, 1)
        usage.of_user(alice, 1)

        assert _requests_per_user(gateway, users) == {alice: 1, bob: 5}
        assert _requests_per_user(gateway, users, tag_filters=usage.tag) == {}
        assert _active_users(gateway, usage.tag) == {"/tag/dau": [], "/tag/wau": [], "/tag/mau": []}
        assert _tag_summary(gateway, usage.tag) == [_summary_row(usage.tag, 0, 6)]
