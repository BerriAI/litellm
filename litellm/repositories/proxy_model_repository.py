"""Reads of ``LiteLLM_ProxyModelTable`` run by the Rust repository. Everything else on the table is in ``model_repository``."""

from litellm.models.model import StoredProxyModel
from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustProxyModelRepository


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
