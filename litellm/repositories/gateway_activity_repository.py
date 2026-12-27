from typing import TYPE_CHECKING, Annotated, Final

from pydantic import Field, TypeAdapter

from litellm.models.gateway_activity import GatewayActivity
from litellm.repositories import rows as database_rows

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


_ACTIVITY_ROWS_ADAPTER: Final = TypeAdapter(tuple[Annotated[GatewayActivity, Field(discriminator="kind")], ...])


class GatewayActivityRepository:
    def __init__(self, prisma_client: "PrismaClient") -> None:
        self._prisma_client = prisma_client

    async def get_activity(self, start_date: str, end_date: str) -> tuple[GatewayActivity, ...]:
        raw_rows: Final = await database_rows.DailyGatewayFailedRequestsRowsRepository(
            self._prisma_client
        ).gateway_activity(start_date, end_date)
        return _ACTIVITY_ROWS_ADAPTER.validate_python(raw_rows or ())
