from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.row_values import encode_fields
from litellm.rust_bridge._rust import RustClaudeCodePluginDownloadRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_ClaudeCodePluginDownload


class ClaudeCodePluginDownloadRowsRepository:
    def __init__(self, client: object) -> None:
        self._repository: Final = rust_database.connected_repository(RustClaudeCodePluginDownloadRepository, client)

    async def count_records_by_plugin_id(self, plugin_id: str, *, use_writer: bool = False) -> int:
        return await self._repository.count_records_by_plugin_id(
            plugin_id, use_writer=rust_database.read_from_writer(use_writer)
        )

    async def download_history(
        self, plugin_id: str, before: int | None, take: int, *, use_writer: bool = False
    ) -> "Sequence[LiteLLM_ClaudeCodePluginDownload]":
        from prisma.models import LiteLLM_ClaudeCodePluginDownload

        stored: Final = await self._repository.download_history(
            plugin_id, before, take, use_writer=rust_database.read_from_writer(use_writer)
        )
        return [LiteLLM_ClaudeCodePluginDownload.model_validate_json(row) for row in stored]

    async def record_download(self, values: Mapping[str, object]) -> None:
        await self._repository.record_download(
            encode_fields(
                values,
                (
                    "plugin_id",
                    "version",
                    "digest",
                    "authenticated",
                    "user_id",
                    "user_email",
                    "key_alias",
                    "team_id",
                    "team_alias",
                ),
            )
        )
