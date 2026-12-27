from collections.abc import Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.repositories.rust_database import utc
from litellm.rust_bridge._rust import RustKeyLookupRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_VerificationToken


class KeyLookupRowsRepository:
    async def record_by_token(self, token: str, *, use_writer: bool = False) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        row: Final = await rust_database.required_repository(RustKeyLookupRepository).record_by_token(
            token, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_VerificationToken, row)

    async def records_by_agent_id_in(
        self, agent_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_agent_id_in(
            list(agent_id_in), use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_team_id_and_expires_lt_take(
        self, team_id: str, expires_lt: datetime, take: int, *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(
            RustKeyLookupRepository
        ).records_by_team_id_and_expires_lt_take(team_id, utc(expires_lt), take, use_writer=use_writer)
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_token_in(
        self, token_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_token_in(
            list(token_in), use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_organization_id(
        self, organization_id: str, *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_organization_id(
            organization_id, use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def record_by_token_with_object_permission(
        self, token: str, *, use_writer: bool = False
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        row: Final = await rust_database.required_repository(
            RustKeyLookupRepository
        ).record_by_token_with_object_permission(token, use_writer=use_writer)
        return rust_database.decode(LiteLLM_VerificationToken, row)

    async def records_by_key_alias_take(
        self, key_alias: str, take: int, *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_key_alias_take(
            key_alias, take, use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def record_by_key_id_with_object_permission(
        self, key_id: str, *, use_writer: bool = False
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        row: Final = await rust_database.required_repository(
            RustKeyLookupRepository
        ).record_by_key_id_with_object_permission(key_id, use_writer=use_writer)
        return rust_database.decode(LiteLLM_VerificationToken, row)

    async def records_by_team_id_and_token_in(
        self, team_id: str, token_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_team_id_and_token_in(
            team_id, list(token_in), use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_key_alias_in(
        self, key_alias_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_key_alias_in(
            list(key_alias_in), use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def record_by_key_id(self, key_id: str, *, use_writer: bool = False) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        row: Final = await rust_database.required_repository(RustKeyLookupRepository).record_by_key_id(
            key_id, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_VerificationToken, row)

    async def record_by_token_with_budget(
        self, token: str, *, use_writer: bool = False
    ) -> "LiteLLM_VerificationToken | None":
        from prisma.models import LiteLLM_VerificationToken

        row: Final = await rust_database.required_repository(RustKeyLookupRepository).record_by_token_with_budget(
            token, use_writer=use_writer
        )
        return rust_database.decode(LiteLLM_VerificationToken, row)

    async def records_by_key_alias_in_with_budget(
        self, key_alias_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(
            RustKeyLookupRepository
        ).records_by_key_alias_in_with_budget(list(key_alias_in), use_writer=use_writer)
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_team_id_in(
        self, team_id_in: Sequence[str], *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_team_id_in(
            list(team_id_in), use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_team_id(self, team_id: str, *, use_writer: bool = False) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_team_id(
            team_id, use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_user_id(self, user_id: str, *, use_writer: bool = False) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_user_id(
            user_id, use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_team_id_in_by_created_at_desc_take(
        self, team_id_in: Sequence[str], take: int, *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(
            RustKeyLookupRepository
        ).records_by_team_id_in_by_created_at_desc_take(list(team_id_in), take, use_writer=use_writer)
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_created_at_desc_take(
        self, take: int, *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_created_at_desc_take(
            take, use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_user_id_with_budget(
        self, user_id: str, *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_user_id_with_budget(
            user_id, use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_team_id_with_budget_take(
        self, team_id: str, take: int, *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(
            RustKeyLookupRepository
        ).records_by_team_id_with_budget_take(team_id, take, use_writer=use_writer)
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]

    async def records_by_key_alias(
        self, key_alias: str, *, use_writer: bool = False
    ) -> list["LiteLLM_VerificationToken"]:
        from prisma.models import LiteLLM_VerificationToken

        rows: Final = await rust_database.required_repository(RustKeyLookupRepository).records_by_key_alias(
            key_alias, use_writer=use_writer
        )
        return [LiteLLM_VerificationToken.model_validate_json(row) for row in rows]
