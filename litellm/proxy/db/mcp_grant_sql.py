import os
from typing import Final
from urllib.parse import parse_qsl, urlsplit

from litellm.litellm_core_utils.core_helpers import as_str_mapping


def _connection_url(client: object) -> str:
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

    # Routed query_raw reads use read_target; writes already have a writer transaction.
    target: Final = client.read_target if isinstance(client, RoutingPrismaWrapper) else client
    source: Final = as_str_mapping(getattr(target, "_datasource", None))
    if source is not None and isinstance(url := source.get("url"), str):
        return url
    connected: Final = getattr(target, "_engine_db_url", None)
    if isinstance(connected, str):
        return connected
    return os.getenv("DATABASE_URL", "")


def grant_sql(client: object, statement: str) -> str:
    params: Final = parse_qsl(urlsplit(_connection_url(client)).query, keep_blank_values=True)
    schema: Final = dict(params).get("schema", "public")
    return statement.replace("{schema}", '"' + schema.replace('"', '""') + '"')
