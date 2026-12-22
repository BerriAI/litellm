"""
Credentials repository for database operations on LiteLLM_CredentialsTable, all of them run by the Rust repository.

Encryption of credential values is the caller's responsibility (see ``CredentialHelperUtils``),
so reads return the stored values verbatim.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import TypeAdapter

from litellm.models.credentials import CredentialItem
from litellm.repositories import rust_database
from litellm.repositories.strict_cache_refill import strict_cache_refill
from litellm.rust_bridge._rust import RustCredentialRepository

_CREDENTIAL_ROW: Final = TypeAdapter(Mapping[str, object])


async def _publish_change() -> None:
    from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type

    await publish_config_change_for_object_type("litellm_credentialstable")


def _to_model(row: str) -> CredentialItem:
    data: Final = _CREDENTIAL_ROW.validate_json(row)
    return CredentialItem.model_validate(
        {
            "credential_name": data["credential_name"],
            "display_name": data.get("display_name"),
            "credential_values": data.get("credential_values") or {},
            "credential_info": data.get("credential_info") or {},
        }
    )


class CredentialsRepository:
    """Repository for credentials database operations, keyed by credential name."""

    async def find_all(self) -> Sequence[CredentialItem]:
        """Every stored credential, read from the writer unless it is down."""
        rows: Final = await rust_database.required_repository(RustCredentialRepository).find_all()
        return tuple(_to_model(row) for row in rows)

    async def find_by_name(
        self, credential_name: str, *, prefer_writer: bool = False, use_writer: bool = False
    ) -> CredentialItem | None:
        """Discovery and strict refills require the writer even when it is marked down."""
        row: Final = await rust_database.required_repository(RustCredentialRepository).find_by_name(
            credential_name, prefer_writer=prefer_writer, use_writer=use_writer or strict_cache_refill()
        )
        return None if row is None else _to_model(row)

    async def create(self, credential: CredentialItem, *, written_by: str) -> bool:
        """Stores ``credential``. False when its name is taken."""
        columns: Final = credential.model_dump(include={"credential_values", "credential_info"})
        created: Final = await rust_database.required_repository(RustCredentialRepository).insert(
            credential_name=credential.credential_name,
            display_name=credential.display_name,
            credential_values=json.dumps(columns["credential_values"]),
            credential_info=json.dumps(columns["credential_info"]),
            written_by=written_by,
        )
        if created:
            await _publish_change()
        return created

    async def update_by_name(self, credential: CredentialItem, *, written_by: str) -> bool:
        """Replaces what the credential of that name holds. False when there is none."""
        columns: Final = credential.model_dump(include={"credential_values", "credential_info"})
        updated: Final = await rust_database.required_repository(RustCredentialRepository).update(
            credential_name=credential.credential_name,
            display_name=credential.display_name,
            credential_values=json.dumps(columns["credential_values"]),
            credential_info=json.dumps(columns["credential_info"]),
            written_by=written_by,
        )
        if updated:
            await _publish_change()
        return updated

    async def delete_by_name(self, credential_name: str) -> bool:
        """Deletes the credential. False when there is none."""
        deleted: Final = await rust_database.required_repository(RustCredentialRepository).delete(credential_name)
        if deleted:
            await _publish_change()
        return deleted
