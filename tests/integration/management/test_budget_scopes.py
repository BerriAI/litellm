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
        assert "litellm:ai-tool:claude-code" in str(stored[0]["request_tags"])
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
                lambda values: values == [str(cost)] or any(float(value) > cost for value in values if value),
                seconds=30,
            )
        assert [float(value) for value in live if value] == [pytest.approx(cost)]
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
