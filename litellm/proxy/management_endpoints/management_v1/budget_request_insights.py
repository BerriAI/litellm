import asyncio
import os
import time
from collections import ChainMap
from collections.abc import Mapping
from typing import Final
from urllib.parse import quote, urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from litellm.integrations.lens.proxy.adapter import PUBLIC_CONTRACT, Connection, Identity
from litellm.integrations.lens.remote import MAX_RESPONSE_BYTES, bounded_response
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # legacy client factory has untyped options
)

from .budget_request_entities import Entity, parse_team_member_id

_TIMEOUT: Final = 3.0
_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue, config=ConfigDict(allow_inf_nan=False))
_PLURAL: Final = {
    "user": "users",
    "team": "teams",
    "team_member": "users",
    "organization": "organizations",
    "key": "keys",
}


class BudgetRequestInsights(BaseModel):
    model_config = ConfigDict(frozen=True)

    lens_connected: bool = False
    insights: JsonValue = None


def lens_http_client() -> httpx.AsyncClient:
    return get_async_httpx_client("lens-budget-insights", params={"follow_redirects": False}).client


def _headers(base_url: str, identity: Identity) -> Mapping[str, str]:
    connection: Final = Connection.from_env(ChainMap({"LITELLM_LENS_URL": base_url}, os.environ))
    token: Final = connection.identity_token(identity, int(time.time())) if connection is not None else None
    return {
        "accept": "application/json",
        "x-lens-contract": str(PUBLIC_CONTRACT),
        **({"authorization": f"Bearer {token}"} if token is not None else {}),
    }


async def fetch_budget_request_insights(
    entity: Entity, identity: Identity, client: httpx.AsyncClient
) -> BudgetRequestInsights:
    base: Final = (os.getenv("LENS_BASE_URL") or os.getenv("LITELLM_LENS_URL") or "").rstrip("/")
    try:
        url: Final = urlsplit(base)
        if url.scheme not in ("http", "https") or not url.hostname or url.username is not None:
            return BudgetRequestInsights()
        if url.query or url.fragment or entity.id in (".", ".."):
            return BudgetRequestInsights()
        lens_entity_id: Final = parse_team_member_id(entity.id)[1] if entity.type == "team_member" else entity.id
        endpoint: Final = f"{base}/lens/insights/{_PLURAL[entity.type]}/{quote(lens_entity_id, safe='')}"
        async with (
            asyncio.timeout(_TIMEOUT),
            client.stream("GET", endpoint, headers=_headers(base, identity), follow_redirects=False) as response,
        ):
            response.raise_for_status()
            insights: Final = _JSON.validate_json(await bounded_response(response, MAX_RESPONSE_BYTES))
    except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, RuntimeError, ValueError):
        return BudgetRequestInsights()
    return BudgetRequestInsights(lens_connected=True, insights=insights)
