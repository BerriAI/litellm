from collections.abc import Callable
from typing import Final

import pytest

from litellm.integrations.lens.collection import CollectionSettings, CollectionState
from tests.unit.integrations.lens.collection_store import CollectionStore


@pytest.fixture
def lens_collection(monkeypatch: pytest.MonkeyPatch) -> Callable[..., CollectionState]:
    """Connects a gateway whose saved collection settings the test chooses. read=False leaves them unread."""

    def connect(
        settings: CollectionSettings | None = None, *, read: bool = True, store: CollectionStore | None = None
    ) -> CollectionState:
        from litellm.proxy import proxy_server

        database: Final = store or CollectionStore(settings)
        state: Final = CollectionState(database, lambda: None)
        if read:
            state.apply(database.settings)
        monkeypatch.setattr(proxy_server.app.state, "lens_collection", state, raising=False)
        monkeypatch.setattr(proxy_server, "prisma_client", database)
        return state

    return connect
