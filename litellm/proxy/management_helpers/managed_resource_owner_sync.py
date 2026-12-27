"""Carry key-owned managed resources over to a regenerated key's new hash."""

from __future__ import annotations

from typing import Final

from litellm.proxy._types import LiteLLM_VerificationToken
from litellm.repositories import rows as database_rows


async def repoint_key_owned_managed_resources(
    prisma_client: object,
    existing_key_row: LiteLLM_VerificationToken,
    previous_key_token: str,
    new_key_token: str,
) -> None:
    """A key with neither a user_id nor a team_id owns its managed files, batches and
    vector stores as ``key:<hashed token>`` (``resolve_resource_owner_id``), so a
    regenerated key would otherwise be denied its own resources."""
    if existing_key_row.user_id is not None or existing_key_row.team_id is not None:
        return
    previous_owner: Final = f"key:{previous_key_token}"
    new_owner: Final = f"key:{new_key_token}"
    await database_rows.ManagedFileRowsRepository(prisma_client).repoint_file_owner(previous_owner, new_owner)
    await database_rows.ManagedObjectRowsRepository(prisma_client).repoint_object_owner(previous_owner, new_owner)
    await database_rows.ManagedVectorStoreRowsRepository(prisma_client).repoint_store_owner(previous_owner, new_owner)
