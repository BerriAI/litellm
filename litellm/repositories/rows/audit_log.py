from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustAuditLogRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_AuditLog


class AuditLogRowsRepository:
    async def record_by_id(self, id_value: str, *, use_writer: bool = False) -> "LiteLLM_AuditLog | None":
        from prisma.models import LiteLLM_AuditLog

        row: Final = await rust_database.required_repository(RustAuditLogRepository).record_by_id(
            id_value, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_AuditLog, row)
