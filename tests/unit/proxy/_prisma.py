"""Prisma test doubles with an empty gateway configuration table."""

from collections.abc import Sequence
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy._types import LiteLLM_AccessGroupTable
from litellm.proxy.auth.auth_checks import cache_access_object
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache


def prisma_with_empty_config() -> MagicMock:
    database: Final = MagicMock()
    database.litellm_config.find_unique = AsyncMock(return_value=None)
    return MagicMock(db=database, writer_db=database)


# interface-ok: the seam of the auth tests whose keys carry access_group_ids
async def populate_access_group_store(monkeypatch: pytest.MonkeyPatch, group_models: Sequence[str]) -> None:
    """Seeds the proxy's access group store with ``group-a``, so the real readers resolve a key's ``access_group_ids``."""
    cache: Final = UserApiKeyCache()
    await cache_access_object(
        access_group_id="group-a",
        access_group_table=LiteLLM_AccessGroupTable(
            access_group_id="group-a",
            access_group_name="group-a",
            access_model_names=list(group_models),
            assigned_team_ids=["team-a"],
        ),
        user_api_key_cache=cache,
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_with_empty_config())
