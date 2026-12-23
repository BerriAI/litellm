from collections.abc import Iterator
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.process import OwnedState, owned_proxy

_BLOCKS: Final = (("copilot",), ("cursor", "codex"), ("user-agent:tool-a",), ("user-agent:tool-b", "claude-code"))


@pytest.fixture(scope="module")
def private_proxy(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    with owned_proxy(
        session_gateway, tmp_path_factory.mktemp("bulk-update-blocked-ai-tools"), {}, state=OwnedState.PRIVATE
    ) as proxy:
        yield proxy


def test_all_users_metadata_write_keeps_each_users_own_tool_block(private_proxy: Gateway) -> None:
    proxy: Final = private_proxy
    with proxy.scenario() as scenario:
        blocked: Final = {
            scenario.user(blocked_ai_tools=list(block), metadata={"region": "us"}): list(block) for block in _BLOCKS
        }
        unblocked: Final = scenario.user(metadata={"region": "us"})

        proxy.post("/user/bulk_update", {"all_users": True, "user_updates": {"metadata": {"region": "eu"}}})

        stored: Final = {
            user_id: proxy.rows('SELECT metadata FROM "LiteLLM_UserTable" WHERE user_id = %s', (user_id,))
            for user_id in (*blocked, unblocked)
        }
    assert stored == {
        **{user_id: [{"metadata": {"region": "eu", "blocked_ai_tools": block}}] for user_id, block in blocked.items()},
        unblocked: [{"metadata": {"region": "eu"}}],
    }
