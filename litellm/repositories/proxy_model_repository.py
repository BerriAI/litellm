"""Reads and writes of ``LiteLLM_ProxyModelTable`` run by the Rust repository. Lookups, searches and anything inside a
Prisma transaction are in ``model_repository``."""

import json
from collections.abc import Mapping
from typing import Final

from litellm.models.model import StoredProxyModel
from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustProxyModelRepository


class ModelIdTaken(Exception):
    """A stored deployment already has the id a new one was given."""


async def _publish_written(model_id: str) -> None:
    from litellm.proxy.common_utils.config_sync_pubsub import publish_model_rows_written

    await publish_model_rows_written((model_id,))


class ProxyModelRepository:
    async def find_all(self, *, prefer_writer: bool = False) -> list[StoredProxyModel]:
        """Every stored deployment, from the writer unless it is down when ``prefer_writer`` is set, else from a
        replica."""
        return [
            StoredProxyModel.model_validate_json(row)
            for row in await rust_database.required_repository(RustProxyModelRepository).find_all(
                prefer_writer=prefer_writer
            )
        ]

    async def create(
        self,
        *,
        model_id: str,
        model_name: str,
        litellm_params: str,
        model_info: str,
        blocked: bool,
        written_by: str,
    ) -> StoredProxyModel:
        """Stores a deployment whose ``litellm_params`` and ``model_info`` are JSON objects as text, the params already
        encrypted. Raises ``ModelIdTaken`` when a stored one has its id."""
        row: Final = await rust_database.required_repository(RustProxyModelRepository).insert(
            model_id=model_id,
            model_name=model_name,
            litellm_params=litellm_params,
            model_info=model_info,
            blocked=blocked,
            written_by=written_by,
        )
        if row is None:
            raise ModelIdTaken(f"A model with id {model_id} is already stored")
        await _publish_written(model_id)
        return StoredProxyModel.model_validate_json(row)

    async def set_blocked(self, model_id: str, *, blocked: bool, written_by: str) -> StoredProxyModel | None:
        """The deployment after it was blocked or unblocked, or None when there is none."""
        row: Final = await rust_database.required_repository(RustProxyModelRepository).set_blocked(
            model_id, blocked=blocked, written_by=written_by
        )
        if row is None:
            return None
        await _publish_written(model_id)
        return StoredProxyModel.model_validate_json(row)

    async def set_model_info(self, model_id: str, model_info: Mapping[str, object]) -> bool:
        """Replaces the deployment's ``model_info``. False when there is none."""
        written: Final = await rust_database.required_repository(RustProxyModelRepository).set_model_info(
            model_id, json.dumps(model_info)
        )
        if written:
            await _publish_written(model_id)
        return written
