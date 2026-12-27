from typing import TYPE_CHECKING, Final

from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustDailyTeamSpendRepository

if TYPE_CHECKING:
    from prisma.models import LiteLLM_DailyTeamSpend


class DailyTeamSpendRowsRepository:
    async def records_by_api_key_and_date(
        self, api_key: str, date: str, *, use_writer: bool = False
    ) -> list["LiteLLM_DailyTeamSpend"]:
        from prisma.models import LiteLLM_DailyTeamSpend

        rows: Final = await rust_database.required_repository(RustDailyTeamSpendRepository).records_by_api_key_and_date(
            api_key, date, use_writer=use_writer
        )
        return [LiteLLM_DailyTeamSpend.model_validate_json(row) for row in rows]
