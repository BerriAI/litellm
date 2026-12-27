"""Tests for the single-statement LiteLLM_ToolTable upsert (LIT-9997)."""

from litellm.proxy.db.tool_table_bulk_upsert import tool_discovery_rows


def test_discoveries_keep_the_first_caller_and_receive_independent_ids():
    first, second = tool_discovery_rows(
        [
            {"tool_name": "tool_a", "origin": "mcp_server", "created_by": None, "call_count": 4},
            {
                "tool_name": "tool_b",
                "origin": "user_defined",
                "created_by": "alice",
                "call_count": 1,
                "key_hash": "hash",
                "team_id": "team",
                "key_alias": "alias",
                "user_agent": "agent",
            },
        ]
    )
    assert first["tool_id"] != second["tool_id"]
    assert (first["origin"], first["call_count"], first["created_by"]) == ("mcp_server", 4, "system")
    assert second == {
        "tool_id": second["tool_id"],
        "tool_name": "tool_b",
        "origin": "user_defined",
        "created_by": "alice",
        "call_count": 1,
        "key_hash": "hash",
        "team_id": "team",
        "key_alias": "alias",
        "user_agent": "agent",
    }


def test_defaults_fill_origin_created_by_and_call_count():
    (row,) = tool_discovery_rows([{"tool_name": "tool_a"}])
    assert (row["tool_name"], row["origin"], row["call_count"], row["created_by"]) == (
        "tool_a",
        "user_defined",
        1,
        "system",
    )
