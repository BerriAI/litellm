"""
Test that add_deployment works without master_key set.

This test verifies the fix for the bug where saving LLM spend logs
failed when master_key was None. [https://github.com/BerriAI/litellm/issues/16428]
"""

from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


import litellm
from litellm.proxy.proxy_server import ProxyConfig
from litellm.proxy.utils import PrismaClient, ProxyLogging


@pytest.mark.asyncio
@pytest.mark.parametrize("salt_key", [None, "salt-key"])
async def test_add_deployment_without_master_key(
    monkeypatch: pytest.MonkeyPatch, salt_key: str | None, row_stores: None
) -> None:
    """add_deployment logs every exception instead of raising it, so only reaching its last step shows that the
    missing master key did not stop it."""
    if salt_key is None:
        monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    else:
        monkeypatch.setenv("LITELLM_SALT_KEY", salt_key)
    prisma_client: Final = MagicMock(spec=PrismaClient)
    prisma_client.db = MagicMock()
    prisma_client.db.litellm_config.find_many = AsyncMock(return_value=[])
    prisma_client.get_generic_data = AsyncMock(return_value=None)
    proxy_config: Final = ProxyConfig()
    proxy_config._should_load_db_object = MagicMock(return_value=False)
    proxy_config._init_non_llm_objects_in_db = AsyncMock()

    with patch("litellm.proxy.proxy_server.master_key", None):
        await proxy_config.add_deployment(prisma_client=prisma_client, proxy_logging_obj=MagicMock(spec=ProxyLogging))

    proxy_config._init_non_llm_objects_in_db.assert_awaited_once()


def test_add_deployment_sync_without_master_key():
    """
    Test that _add_deployment() (sync version) works when master_key is None.

    This tests the internal method used by add_deployment().
    """
    # Set master_key to None
    with patch("litellm.proxy.proxy_server.master_key", None):
        with patch("litellm.proxy.proxy_server.llm_router", None):
            # Create ProxyConfig instance
            proxy_config = ProxyConfig()

            # Call _add_deployment with empty model list
            # This should NOT raise an exception
            try:
                result = proxy_config._add_deployment(db_models=[])
                # Should return 0 because llm_router is None
                assert result == 0
            except Exception as e:
                if "Master key is not initialized" in str(e):
                    pytest.fail(f"_add_deployment raised exception about master_key: {e}")
                raise
