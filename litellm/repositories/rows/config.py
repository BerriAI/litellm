import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustConfigRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_Config


@dataclass(frozen=True, slots=True)
class PrefetchedConfig:
    param_name: str
    param_value: object
    reload_revision: int


class ConfigRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustConfigRepository, client)

    async def record_by_param_name(self, param_name: str, *, use_writer: bool = False) -> "LiteLLM_Config | None":
        from prisma.models import LiteLLM_Config

        row: Final = await self._repository.record_by_param_name(param_name, use_writer=use_writer)
        return rust_database.decode(LiteLLM_Config, row)

    async def records(self, *, use_writer: bool = False) -> Sequence["LiteLLM_Config"]:
        from prisma.models import LiteLLM_Config

        rows: Final = await self._repository.records(use_writer=use_writer)
        return [LiteLLM_Config.model_validate_json(row) for row in rows]

    async def first_record_by_param_name(self, param_name: str, *, use_writer: bool = False) -> "LiteLLM_Config | None":
        from prisma.models import LiteLLM_Config

        row: Final = await self._repository.first_record_by_param_name(param_name, use_writer=use_writer)
        return rust_database.decode(LiteLLM_Config, row)

    async def find_many(self, param_names: Sequence[str]) -> Sequence[PrefetchedConfig]:
        rows: Final = await self._repository.find_many(list(param_names))
        return tuple(
            PrefetchedConfig(name, json.loads(value) if value is not None else None, revision)
            for name, value, revision in rows
        )
