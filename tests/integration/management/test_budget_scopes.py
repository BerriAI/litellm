import os
from typing import Final

import pytest
from pydantic import JsonValue
from redis import Redis

from tests.integration._support.client import Gateway, Scenario, eventually, string_value
from tests.integration._support.database import read_rows


def test_claude_code_and_codex_share_one_team_budget(gateway: Gateway, scenario: Scenario) -> None:
    model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.001)
    team: Final = scenario.team()
    key: Final = scenario.key(team_id=team)
    budget: Final = scenario.budget(max_budget=20, budget_duration="1mo")
    created: Final = gateway.post(
        "/budget/scope/new", {"match": {"team_id": [team], "ai_tool": ["claude-code", "codex"]}, "budget_id": budget}
    )
    scope: Final = string_value(created["scope_id"])
    try:
        path: Final = "/v1/chat/completions"
        body: Final[dict[str, JsonValue]] = {"model": model, "messages": [{"role": "user", "content": "Hello"}]}
        spoofed: Final[dict[str, JsonValue]] = {**body, "metadata": {"tags": ["litellm:ai-tool:cursor", "mine"]}}
        first: Final = gateway.request("POST", path, spoofed, key=key, headers={"User-Agent": "claude-code/1.0"})
        assert first.status_code == 200, first.text
        cost: Final = float(first.headers["x-litellm-response-cost"])
        assert cost > 0
        stored: Final = eventually(
            lambda: read_rows(
                'SELECT ai_tool, request_tags FROM "LiteLLM_SpendLogs" WHERE litellm_call_id = %s',
                (first.headers["x-litellm-call-id"],),
            ),
            bool,
            seconds=70,
        )
        assert stored[0]["ai_tool"] == "claude-code"
        assert "litellm:ai-tool:claude-code" not in str(stored[0]["request_tags"])
        assert "litellm:ai-tool:cursor" not in str(stored[0]["request_tags"])
        assert "mine" in str(stored[0]["request_tags"])
        params: Final = {"scope_id": scope}
        info: Final = eventually(
            lambda: gateway.get("/budget/scope/info", params),
            lambda value: value["spend"] == cost,
            seconds=70,
        )
        assert info["spend"] == cost
        with Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]), decode_responses=True) as cache:
            live: Final = eventually(
                lambda: [cache.get(name) for name in cache.scan_iter(f"*spend:scope:{scope}:*")],
                lambda values: [float(value) for value in values if value] == [pytest.approx(cost)],
                seconds=30,
            )
        assert len(live) == 1
        gateway.post("/budget/scope/update", {"scope_id": scope, "max_budget": cost / 2})
        blocked: Final = gateway.request("POST", path, body, key=key, headers={"User-Agent": "codex_cli_rs/1.0"})
        assert blocked.status_code == 422, blocked.text
        assert scope in blocked.text
        allowed: Final = gateway.request("POST", path, body, key=key, headers={"User-Agent": "cursor/1.0"})
        assert allowed.status_code == 200, allowed.text
    finally:
        deleted: Final = gateway.request("POST", "/budget/scope/delete", {"scope_ids": [scope]})
        assert deleted.status_code == 200, deleted.text


def test_deleting_a_team_deletes_its_budget_scopes(gateway: Gateway, scenario: Scenario) -> None:
    team: Final = string_value(gateway.post("/team/new", {"team_alias": "scope-owner-to-delete"})["team_id"])
    kept_team: Final = scenario.team()
    limit: Final = {"max_budget": 1.0, "budget_duration": "1mo"}
    scope: Final = gateway.post("/budget/scope/new", {"match": {"team_id": [team], "ai_tool": ["codex"]}, **limit})
    kept: Final = gateway.post("/budget/scope/new", {"match": {"team_id": [kept_team], "ai_tool": ["codex"]}, **limit})
    scope_id: Final = string_value(scope["scope_id"])
    kept_id: Final = string_value(kept["scope_id"])
    try:
        gateway.post("/team/delete", {"team_ids": [team]})
        gone: Final = gateway.request("GET", "/budget/scope/info", params={"scope_id": scope_id})
        assert gone.status_code == 404, gone.text
        assert gateway.get("/budget/scope/info", {"scope_id": kept_id})["scope_id"] == kept_id
    finally:
        deleted: Final = gateway.request("POST", "/budget/scope/delete", {"scope_ids": [scope_id, kept_id]})
        assert deleted.status_code == 200, deleted.text


def test_changing_what_a_scope_matches_starts_new_counters(gateway: Gateway, scenario: Scenario) -> None:
    team: Final = scenario.team()
    created: Final = gateway.post(
        "/budget/scope/new",
        {"match": {"team_id": [team], "ai_tool": ["codex"]}, "max_budget": 1.0, "budget_duration": "1mo"},
    )
    scope_id: Final = string_value(created["scope_id"])
    relimited: Final = gateway.post("/budget/scope/update", {"scope_id": scope_id, "max_budget": 2.0})
    assert relimited["scope_id"] == scope_id
    rematched: Final = gateway.post(
        "/budget/scope/update", {"scope_id": scope_id, "match": {"team_id": [team], "ai_tool": ["cursor"]}}
    )
    new_id: Final = string_value(rematched["scope_id"])
    try:
        assert new_id != scope_id
        assert rematched["max_budget"] == 2.0
        old: Final = gateway.request("GET", "/budget/scope/info", params={"scope_id": scope_id})
        assert old.status_code == 404, old.text
    finally:
        deleted: Final = gateway.request("POST", "/budget/scope/delete", {"scope_ids": [scope_id, new_id]})
        assert deleted.status_code == 200, deleted.text


def _spend_once(gateway: Gateway, model: str, key: str, agent: str | None, max_tokens: int | None = None) -> float:
    body: Final[dict[str, JsonValue]] = {
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        **({} if max_tokens is None else {"max_tokens": max_tokens}),
    }
    headers: Final = {} if agent is None else {"User-Agent": agent}
    response: Final = gateway.request("POST", "/v1/chat/completions", body, key=key, headers=headers)
    assert response.status_code == 200, response.text
    return float(response.headers["x-litellm-response-cost"])


def _status(
    gateway: Gateway, model: str, key: str, agent: str | None, max_tokens: int | None = None
) -> tuple[int, str]:
    body: Final[dict[str, JsonValue]] = {
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        **({} if max_tokens is None else {"max_tokens": max_tokens}),
    }
    headers: Final = {} if agent is None else {"User-Agent": agent}
    response: Final = gateway.request("POST", "/v1/chat/completions", body, key=key, headers=headers)
    return response.status_code, response.text


def _scope_spend_reaches(gateway: Gateway, scope: str, cost: float) -> None:
    info: Final = eventually(
        lambda: gateway.get("/budget/scope/info", {"scope_id": scope}),
        lambda value: value["spend"] == pytest.approx(cost),
        seconds=70,
    )
    assert info["spend"] == pytest.approx(cost)


def test_a_team_scope_without_a_tool_blocks_every_client(gateway: Gateway, scenario: Scenario) -> None:
    model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.001)
    team: Final = scenario.team()
    other_team: Final = scenario.team()
    key: Final = scenario.key(team_id=team)
    created: Final = gateway.post(
        "/budget/scope/new", {"match": {"team_id": [team]}, "max_budget": 20, "budget_duration": "1mo"}
    )
    scope: Final = string_value(created["scope_id"])
    cost: Final = _spend_once(gateway, model, key, "some-unrecognized-script/1.0")
    _scope_spend_reaches(gateway, scope, cost)
    gateway.post("/budget/scope/update", {"scope_id": scope, "max_budget": cost / 2})
    plain: Final = _status(gateway, model, key, "python-requests/2.0")
    assert plain[0] == 422, plain[1]
    assert scope in plain[1]
    assert _status(gateway, model, key, "claude-code/1.0")[0] == 422
    assert _status(gateway, model, scenario.key(team_id=other_team), "claude-code/1.0")[0] == 200


def test_a_per_member_scope_blocks_only_the_member_who_spent(gateway: Gateway, scenario: Scenario) -> None:
    model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.001)
    spender: Final = scenario.user()
    colleague: Final = scenario.user()
    team: Final = scenario.team(
        members_with_roles=[{"role": "user", "user_id": spender}, {"role": "user", "user_id": colleague}]
    )
    spender_key: Final = scenario.key(team_id=team, user_id=spender)
    colleague_key: Final = scenario.key(team_id=team, user_id=colleague)
    created: Final = gateway.post(
        "/budget/scope/new",
        {"match": {"team_id": [team]}, "group_by": ["user_id"], "max_budget": 20, "budget_duration": "1mo"},
    )
    scope: Final = string_value(created["scope_id"])
    cost: Final = _spend_once(gateway, model, spender_key, "codex_cli_rs/1.0", max_tokens=1)
    with Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]), decode_responses=True) as cache:
        live: Final = eventually(
            lambda: [cache.get(name) for name in cache.scan_iter(f"*spend:scope:{scope}:*")],
            lambda values: [float(value) for value in values if value] == [pytest.approx(cost)],
            seconds=30,
        )
    assert len(live) == 1
    gateway.post("/budget/scope/update", {"scope_id": scope, "max_budget": cost})
    blocked: Final = _status(gateway, model, spender_key, "cursor/1.0", max_tokens=1)
    assert blocked[0] == 422, blocked[1]
    assert scope in blocked[1]
    allowed: Final = _status(gateway, model, colleague_key, "cursor/1.0", max_tokens=1)
    assert allowed[0] == 200, allowed[1]


def test_an_organization_scope_blocks_its_team(gateway: Gateway, scenario: Scenario) -> None:
    model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.001)
    organization: Final = scenario.organization()
    team: Final = scenario.team(organization_id=organization)
    sibling: Final = scenario.team(organization_id=organization)
    key: Final = scenario.key(team_id=team)
    created: Final = gateway.post(
        "/budget/scope/new",
        {
            "match": {"org_id": [organization], "team_id": [team], "ai_tool": ["claude-code"]},
            "max_budget": 20,
            "budget_duration": "1mo",
        },
    )
    scope: Final = string_value(created["scope_id"])
    cost: Final = _spend_once(gateway, model, key, "claude-code/1.0")
    _scope_spend_reaches(gateway, scope, cost)
    gateway.post("/budget/scope/update", {"scope_id": scope, "max_budget": cost / 2})
    blocked: Final = _status(gateway, model, key, "claude-code/1.0")
    assert blocked[0] == 422, blocked[1]
    assert scope in blocked[1]
    assert _status(gateway, model, scenario.key(team_id=sibling), "claude-code/1.0")[0] == 200


def test_a_scope_counter_lost_from_redis_is_rebuilt_from_daily_spend(gateway: Gateway, scenario: Scenario) -> None:
    model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.001)
    team: Final = scenario.team()
    key: Final = scenario.key(team_id=team)
    created: Final = gateway.post(
        "/budget/scope/new",
        {"match": {"team_id": [team], "ai_tool": ["codex"]}, "max_budget": 20, "budget_duration": "1mo"},
    )
    scope: Final = string_value(created["scope_id"])
    cost: Final = _spend_once(gateway, model, key, "codex_cli_rs/1.0")
    durable: Final = eventually(
        lambda: read_rows(
            'SELECT SUM(spend) AS spend FROM "LiteLLM_DailyTeamSpend" WHERE team_id = %s AND ai_tool = %s',
            (team, "codex"),
        ),
        lambda rows: rows[0]["spend"] is not None and float(str(rows[0]["spend"])) == pytest.approx(cost),
        seconds=70,
    )
    assert float(str(durable[0]["spend"])) == pytest.approx(cost)
    gateway.post("/budget/scope/update", {"scope_id": scope, "max_budget": cost / 2})
    with Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]), decode_responses=True) as cache:
        names: Final = tuple(cache.scan_iter(f"*spend:scope:{scope}:*"))
        assert names
        cache.delete(*names)
    blocked: Final = _status(gateway, model, key, "codex_cli_rs/1.0")
    assert blocked[0] == 422, blocked[1]
    assert scope in blocked[1]


def _delete_scope_counters(scope: str) -> None:
    with Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"]), decode_responses=True) as cache:
        names: Final = tuple(cache.scan_iter(f"*spend:scope:{scope}:*"))
        assert names, f"no live counter for scope {scope}"
        cache.delete(*names)


def test_a_teamless_user_claude_code_cap_spares_codex_and_project_keys(gateway: Gateway, scenario: Scenario) -> None:
    model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.001)
    user: Final = scenario.user()
    personal: Final = scenario.key(user_id=user)
    team: Final = scenario.team()
    project_key: Final = scenario.key(user_id=user, team_id=team, project_id=scenario.project(team))
    created: Final = gateway.post(
        "/budget/scope/new",
        {"match": {"user_id": [user], "ai_tool": ["claude-code"]}, "max_budget": 20, "budget_duration": "1mo"},
    )
    scope: Final = string_value(created["scope_id"])
    cost: Final = _spend_once(gateway, model, personal, "claude-code/1.0", max_tokens=11)
    project_cost: Final = _spend_once(gateway, model, project_key, "claude-code/1.0", max_tokens=12)
    codex_cost: Final = _spend_once(gateway, model, personal, "codex_cli_rs/1.0", max_tokens=13)
    assert min(cost, project_cost, codex_cost) > 0
    eventually(
        lambda: read_rows('SELECT COUNT(*) AS n FROM "LiteLLM_DailyUserSpend" WHERE user_id = %s', (user,)),
        lambda rows: int(str(rows[0]["n"])) == 3,
        seconds=70,
    )
    _scope_spend_reaches(gateway, scope, cost)

    gateway.post("/budget/scope/update", {"scope_id": scope, "max_budget": cost / 2})
    blocked: Final = _status(gateway, model, personal, "claude-code/1.0", max_tokens=21)
    assert blocked[0] == 422, blocked[1]
    assert scope in blocked[1]
    assert _status(gateway, model, personal, "codex_cli_rs/1.0", max_tokens=22)[0] == 200
    assert _status(gateway, model, project_key, "claude-code/1.0", max_tokens=23)[0] == 200

    _delete_scope_counters(scope)
    rebuilt: Final = _status(gateway, model, personal, "claude-code/1.0", max_tokens=24)
    assert rebuilt[0] == 422, rebuilt[1]

    gateway.post("/budget/scope/update", {"scope_id": scope, "max_budget": cost * 1.5})
    _delete_scope_counters(scope)
    info: Final = gateway.get("/budget/scope/info", {"scope_id": scope})
    assert info["spend"] == pytest.approx(cost)
    allowed: Final = _status(gateway, model, personal, "claude-code/1.0", max_tokens=1)
    assert allowed[0] == 200, allowed[1]


def test_a_teamless_user_scope_requires_an_existing_user(gateway: Gateway) -> None:
    response: Final = gateway.request(
        "POST",
        "/budget/scope/new",
        {"match": {"user_id": ["no-such-user"], "ai_tool": ["codex"]}, "max_budget": 1, "budget_duration": "1mo"},
    )
    assert response.status_code == 404, response.text
