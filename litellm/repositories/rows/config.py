from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustConfigRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_Config


class ConfigRowsRepository:
    async def record_by_param_name(self, param_name: str, *, use_writer: bool = False) -> "LiteLLM_Config | None":
        from prisma.models import LiteLLM_Config

        row: Final = await rust_database.required_repository(RustConfigRepository).record_by_param_name(
            param_name, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_Config, row)

    async def records(self, *, use_writer: bool = False) -> list["LiteLLM_Config"]:
        from prisma.models import LiteLLM_Config

        rows: Final = await rust_database.required_repository(RustConfigRepository).records(use_writer=use_writer)
        return [LiteLLM_Config.model_validate_json(row) for row in rows]

    async def first_record_by_param_name(self, param_name: str, *, use_writer: bool = False) -> "LiteLLM_Config | None":
        from prisma.models import LiteLLM_Config

        row: Final = await rust_database.required_repository(RustConfigRepository).first_record_by_param_name(
            param_name, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_Config, row)

    async def records_by_param_name_in(
        self, param_name_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_Config"]:
        from prisma.models import LiteLLM_Config

        rows: Final = await rust_database.required_repository(RustConfigRepository).records_by_param_name_in(
            list(param_name_in), use_writer=use_writer
        )
        return [LiteLLM_Config.model_validate_json(row) for row in rows]
