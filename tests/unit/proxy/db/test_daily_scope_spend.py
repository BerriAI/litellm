import pytest

from litellm.proxy.db.daily_scope_spend import build_scope_upsert, scope_row_id, scope_rows
from litellm.proxy.db.daily_spend_bulk_upsert import DAILY_SPEND_TABLES, merge_by_conflict_key


def _team_transaction(**overrides: object) -> dict[str, object]:
    return {
        "team_id": "team",
        "date": "2026-12-01",
        "api_key": "key",
        "model": "gpt",
        "custom_llm_provider": "openai",
        "mcp_namespaced_tool_name": "",
        "endpoint": "",
        "user_id": "alice",
        "ai_tool": "codex",
        "spend": 0.5,
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "api_requests": 1,
        "successful_requests": 1,
        "failed_requests": 0,
        **overrides,
    }


def test_members_and_tools_share_one_team_row_and_get_a_scope_row_each() -> None:
    transactions = (
        _team_transaction(),
        _team_transaction(api_key="other-key", spend=0.25),
        _team_transaction(user_id="bob", ai_tool="cursor", spend=2.0, successful_requests=0, failed_requests=1),
        _team_transaction(user_id=None, ai_tool=None, spend=8.0),
    )

    team_rows = merge_by_conflict_key(
        DAILY_SPEND_TABLES["team"], tuple(t for t in transactions if t["api_key"] == "key")
    )

    assert [(key, row["spend"]) for key, row in team_rows] == [
        (("team", "2026-12-01", "key", "gpt", "openai", "", ""), 10.5)
    ]
    assert scope_rows(transactions) == (
        (("2026-12-01", "team", "", ""), (8.0, 3, 4, 1, 1, 0)),
        (("2026-12-01", "team", "alice", "codex"), (0.75, 6, 8, 2, 2, 0)),
        (("2026-12-01", "team", "bob", "cursor"), (2.0, 3, 4, 1, 0, 1)),
    )


@pytest.mark.parametrize("team_id", [None, ""])
def test_spend_charged_to_no_team_has_no_scope_row(team_id: str | None) -> None:
    assert scope_rows((_team_transaction(team_id=team_id),)) == ()


def test_each_scope_key_has_its_own_id_and_a_value_cannot_pass_for_another_dimension() -> None:
    keys = (
        ("2026-12-01", "team", "alice", "codex"),
        ("2026-12-02", "team", "alice", "codex"),
        ("2026-12-01", "team", "codex", "alice"),
        ("2026-12-01", "team", "alice", ""),
        ("2026-12-01", "team", "", "alice"),
        ("2026-12-01", "team|user_id:5:alice", "", ""),
    )

    assert len({scope_row_id(key) for key in keys}) == len(keys)


def test_the_upsert_adds_to_the_row_its_key_hashes_to() -> None:
    rows = scope_rows((_team_transaction(), _team_transaction(user_id="bob")))

    sql, params = build_scope_upsert(rows)

    assert 'ON CONFLICT ("id") DO UPDATE' in sql
    assert '"spend" = "LiteLLM_DailyScopeSpend"."spend" + EXCLUDED."spend"' in sql
    assert params == (
        scope_row_id(("2026-12-01", "team", "alice", "codex")),
        "2026-12-01",
        "team",
        "alice",
        "codex",
        0.5,
        3,
        4,
        1,
        1,
        0,
        scope_row_id(("2026-12-01", "team", "bob", "codex")),
        "2026-12-01",
        "team",
        "bob",
        "codex",
        0.5,
        3,
        4,
        1,
        1,
        0,
    )
