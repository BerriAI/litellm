from __future__ import annotations

from typing import Final, cast

import pytest

from litellm.proxy.agent_endpoints.agent_versions import save_version
from litellm.proxy.utils import PrismaClient
from tests.unit.proxy.agent_endpoints.change_request_switch import switch_change_requests


@pytest.fixture(autouse=True)
def _change_requests_off(monkeypatch: pytest.MonkeyPatch) -> None:
    switch_change_requests(monkeypatch, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_id", ["an-agent", None])
async def test_while_off_the_save_gets_the_callers_client_and_its_answer_comes_back(agent_id: str | None) -> None:
    client: Final = cast(PrismaClient, object())  # any use of it beyond passing it on would raise
    answer: Final = {"agent_id": "an-agent"}
    given: Final[list[PrismaClient]] = []

    async def write(passed: PrismaClient) -> dict[str, str]:
        given.append(passed)
        return answer

    assert await save_version(client, agent_id, "admin", write) is answer
    assert given == [client]


@pytest.mark.asyncio
async def test_while_off_the_saves_own_failure_comes_out_unchanged() -> None:
    failure: Final = ValueError("Agent not found, passed agent_id=an-agent")

    async def write(passed: PrismaClient) -> dict[str, str]:
        raise failure

    with pytest.raises(ValueError, match="Agent not found") as raised:
        await save_version(cast(PrismaClient, object()), "an-agent", "admin", write)
    assert raised.value is failure
