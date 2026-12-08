from collections.abc import Callable, Mapping
from typing import Final

import pytest

from litellm.integrations.lens.collection import CollectionMode
from litellm.integrations.lens.policy import CollectionState
from tests.unit.integrations.lens.collection_database import CollectionDatabase


@pytest.fixture
def collection_database(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., CollectionDatabase]:
    """Connects a gateway database whose collection mode and per-user rule overrides the test chooses."""

    def connect(mode: CollectionMode | None, **rules: Mapping[str, object]) -> CollectionDatabase:
        from litellm.proxy import proxy_server

        database: Final = CollectionDatabase(mode, rules)
        state: Final = CollectionState(database, lambda: None)
        state.apply(database.settings())
        monkeypatch.setattr(proxy_server.app.state, "lens_collection", state, raising=False)
        return database

    return connect
