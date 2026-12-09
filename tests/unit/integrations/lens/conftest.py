from collections.abc import Callable
from typing import Final

import pytest

from litellm.integrations.lens.collection import CollectionSettings, CollectionState
from tests.unit.integrations.lens.collection_store import CollectionStore


@pytest.fixture
def lens_collection(monkeypatch: pytest.MonkeyPatch) -> Callable[..., CollectionState]:
    """Connects a gateway whose saved collection settings the test chooses. None leaves them unread."""

    def connect(settings: CollectionSettings | None = None, *, read: bool = True) -> CollectionState:
        from litellm.proxy import proxy_server

        state: Final = CollectionState(CollectionStore(settings), lambda: None)
        if read:
            state.apply(settings or CollectionSettings())
        monkeypatch.setattr(proxy_server.app.state, "lens_collection", state, raising=False)
        return state

    return connect
