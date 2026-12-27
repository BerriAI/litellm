from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustProxyModelRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ProxyModelTable


class ProxyModelRowsRepository:
    async def record_by_model_id(
        self, model_id: str, *, prefer_writer: bool = False, use_writer: bool = False
    ) -> "LiteLLM_ProxyModelTable | None":
        from prisma.models import LiteLLM_ProxyModelTable

        row: Final = await rust_database.required_repository(RustProxyModelRepository).record_by_model_id(
            model_id, prefer_writer=prefer_writer, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_ProxyModelTable, row)

    async def records_by_model_name_in(
        self, model_name_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_ProxyModelTable"]:
        from prisma.models import LiteLLM_ProxyModelTable

        rows: Final = await rust_database.required_repository(RustProxyModelRepository).records_by_model_name_in(
            list(model_name_in), use_writer=use_writer
        )
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in rows]

    async def records_by_model_id_in(
        self, model_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_ProxyModelTable"]:
        from prisma.models import LiteLLM_ProxyModelTable

        rows: Final = await rust_database.required_repository(RustProxyModelRepository).records_by_model_id_in(
            list(model_id_in), use_writer=use_writer
        )
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in rows]

    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_ProxyModelTable"]:
        from prisma.models import LiteLLM_ProxyModelTable

        rows: Final = await rust_database.required_repository(RustProxyModelRepository).records(use_writer=use_writer)
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in rows]

    async def records_by_model_id_not(
        self, model_id_not: str, *, use_writer: bool = False
    ) -> list["LiteLLM_ProxyModelTable"]:
        from prisma.models import LiteLLM_ProxyModelTable

        rows: Final = await rust_database.required_repository(RustProxyModelRepository).records_by_model_id_not(
            model_id_not, use_writer=use_writer
        )
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in rows]

    async def records_by_model_name(
        self, model_name: str, *, use_writer: bool = False
    ) -> list["LiteLLM_ProxyModelTable"]:
        from prisma.models import LiteLLM_ProxyModelTable

        rows: Final = await rust_database.required_repository(RustProxyModelRepository).records_by_model_name(
            model_name, use_writer=use_writer
        )
        return [LiteLLM_ProxyModelTable.model_validate_json(row) for row in rows]
