from collections.abc import Sequence
from typing import Final

import pytest

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_sessions.lifecycle import AgentSessions
from litellm.repositories.agent_session_repository import AgentSessionRepository
from tests.unit.proxy.agent_sessions.key_desk import KeyDesk
from tests.unit.proxy.agent_sessions.running_proxy import proxy  # noqa: F401  # fixture
from tests.unit.proxy.rust_auth_stores import (  # noqa: F401  # fixture
    FakeAgentSessionStore,
    RustAuthStores,
    rust_auth_stores,
)


def platform_key(teams: Sequence[str] = ("team-b",), *, agent_id: str = "moyai", marked_for: str = "moyai"):
    return UserAPIKeyAuth(
        api_key="hashed-platform-key",
        agent_id=agent_id,
        permissions={"start_agent_sessions": {"agent_id": marked_for, "act_for": {"teams": list(teams)}}},
    )


@pytest.fixture
def store(rust_auth_stores: RustAuthStores) -> FakeAgentSessionStore:  # noqa: F811  # fixture
    sessions: Final = rust_auth_stores.agent_session
    sessions.people = {("user_id", "alice"): ("alice",), ("email", "alice@example.com"): ("alice",)}
    return sessions


@pytest.fixture
def desk() -> KeyDesk:
    return KeyDesk()


@pytest.fixture
def sessions(store: FakeAgentSessionStore, desk: KeyDesk) -> AgentSessions:
    return AgentSessions(AgentSessionRepository(), desk.create, desk.evict)
