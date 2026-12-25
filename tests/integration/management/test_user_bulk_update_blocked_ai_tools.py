import json
from collections.abc import Iterator, Mapping
from typing import Final
from uuid import uuid4

import pytest
from integration._support.client import Gateway
from integration._support.database import write_rows
from integration._support.process import OwnedState, owned_proxy

_BLOCKS: Final = (("copilot",), ("cursor", "codex"), ("user-agent:tool-a",), ("user-agent:tool-b", "claude-code"))
_LINE_SEPARATORS: Final = ("\u0085", " ", " ")


@pytest.fixture(scope="module")
def private_proxy(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    with owned_proxy(
        session_gateway, tmp_path_factory.mktemp("bulk-update-blocked-ai-tools"), {}, state=OwnedState.PRIVATE
    ) as proxy:
        yield proxy


def _store_user(proxy: Gateway, user_id: str, metadata: Mapping[str, object]) -> None:
    write_rows(
        'INSERT INTO "LiteLLM_UserTable" (user_id, user_role, metadata, updated_at)'
        " VALUES (%s, %s, %s::jsonb, '2020-01-01T00:00:00Z')",
        (user_id, "internal_user", json.dumps(metadata)),
        database_url=proxy.database_url,
    )


def test_all_users_metadata_write_keeps_each_users_own_tool_block(private_proxy: Gateway) -> None:
    proxy: Final = private_proxy
    with proxy.scenario() as scenario:
        blocked: Final = {
            scenario.user(blocked_ai_tools=list(block), metadata={"region": "us"}): list(block) for block in _BLOCKS
        }
        unblocked: Final = scenario.user(metadata={"region": "us"})
        prefix: Final = f"integration-{uuid4().hex}"
        scenario.cleanups.callback(
            write_rows,
            'DELETE FROM "LiteLLM_UserTable" WHERE starts_with(user_id, %s)',
            (prefix,),
            database_url=proxy.database_url,
        )
        separated: Final = tuple(f"{prefix}-{separator}end" for separator in _LINE_SEPARATORS)
        for user_id in separated:
            _store_user(proxy, user_id, {"region": "us", "blocked_ai_tools": ["copilot"]})
        mixed: Final = f"{prefix}-mixed"
        _store_user(proxy, mixed, {"region": "us", "blocked_ai_tools": [1, "cursor", None]})
        not_a_list: Final = f"{prefix}-not-a-list"
        _store_user(proxy, not_a_list, {"region": "us", "blocked_ai_tools": "copilot"})

        proxy.post("/user/bulk_update", {"all_users": True, "user_updates": {"metadata": {"region": "eu"}}})

        stored: Final = {
            user_id: proxy.rows('SELECT metadata FROM "LiteLLM_UserTable" WHERE user_id = %s', (user_id,))
            for user_id in (*blocked, unblocked, *separated, mixed, not_a_list)
        }
        edited: Final = proxy.rows(
            'SELECT count(*) AS stale FROM "LiteLLM_UserTable"'
            " WHERE starts_with(user_id, %s) AND updated_at < '2021-01-01'",
            (prefix,),
        )
    assert stored == {
        **{user_id: [{"metadata": {"region": "eu", "blocked_ai_tools": block}}] for user_id, block in blocked.items()},
        unblocked: [{"metadata": {"region": "eu"}}],
        **{user_id: [{"metadata": {"region": "eu", "blocked_ai_tools": ["copilot"]}}] for user_id in separated},
        mixed: [{"metadata": {"region": "eu", "blocked_ai_tools": ["cursor"]}}],
        not_a_list: [{"metadata": {"region": "eu"}}],
    }
    assert edited == [{"stale": 0}]
