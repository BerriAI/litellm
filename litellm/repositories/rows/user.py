from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustUserRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_UserTable


class UserRowsRepository:
    async def record_by_user_id(self, user_id: str, *, use_writer: bool = False) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        row: Final = await rust_database.required_repository(RustUserRepository).record_by_user_id(
            user_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_UserTable, row)

    async def record_by_user_id_with_organization_memberships(
        self, user_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        row: Final = await rust_database.required_repository(
            RustUserRepository
        ).record_by_user_id_with_organization_memberships(user_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_UserTable, row)

    async def count_records(self, *, use_writer: bool = False) -> int:
        return await rust_database.required_repository(RustUserRepository).count_records(use_writer=use_writer)

    async def records_by_created_at_desc_take_skip(
        self, take: int, skip: int, *, use_writer: bool = False
    ) -> list["LiteLLM_UserTable"]:
        from prisma.models import LiteLLM_UserTable

        rows: Final = await rust_database.required_repository(RustUserRepository).records_by_created_at_desc_take_skip(
            take, skip, use_writer=use_writer
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in rows]

    async def records_by_user_id_in(
        self, user_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_UserTable"]:
        from prisma.models import LiteLLM_UserTable

        rows: Final = await rust_database.required_repository(RustUserRepository).records_by_user_id_in(
            list(user_id_in), use_writer=use_writer
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in rows]

    async def record_by_user_id_with_object_permission(
        self, user_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        row: Final = await rust_database.required_repository(
            RustUserRepository
        ).record_by_user_id_with_object_permission(user_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_UserTable, row)

    async def first_record_by_user_id(self, user_id: str, *, use_writer: bool = False) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        row: Final = await rust_database.required_repository(RustUserRepository).first_record_by_user_id(
            user_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_UserTable, row)

    async def first_record_by_user_email(
        self, user_email: str, *, use_writer: bool = False
    ) -> "LiteLLM_UserTable | None":
        from prisma.models import LiteLLM_UserTable

        row: Final = await rust_database.required_repository(RustUserRepository).first_record_by_user_email(
            user_email, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_UserTable, row)

    async def records_by_created_at_desc(self, *, use_writer: bool = False) -> list["LiteLLM_UserTable"]:
        from prisma.models import LiteLLM_UserTable

        rows: Final = await rust_database.required_repository(RustUserRepository).records_by_created_at_desc(
            use_writer=use_writer
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in rows]

    async def records_by_password_set(self, *, use_writer: bool = False) -> list["LiteLLM_UserTable"]:
        from prisma.models import LiteLLM_UserTable

        rows: Final = await rust_database.required_repository(RustUserRepository).records_by_password_set(
            use_writer=use_writer
        )
        return [LiteLLM_UserTable.model_validate_json(row) for row in rows]
