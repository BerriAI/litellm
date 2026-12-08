from typing import Final
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

TRIPO_COST_MAP_KEY: Final = "tripo/task"
TRIPO_TERMINAL_STATUSES: Final = frozenset({"success", "failed", "cancelled", "canceled", "banned", "expired"})
TRIPO_POLLING_INTERVAL: Final = 10.0
TRIPO_MAX_POLLING_BACKOFF: Final = 60.0
TRIPO_MAX_POLLING_ATTEMPTS: Final = 180
TRIPO_MAX_CONSECUTIVE_POLL_FAILURES: Final = 10


class TripoTaskData(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str | None = None
    status: str | None = None
    credits_consumed: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class TripoResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: int
    data: TripoTaskData | None = None


def tripo_region_from_route(route: str) -> str | None:
    if route.startswith("/cn.tripo/"):
        return "cn"
    if route.startswith("/tripo/"):
        return "global"
    return None


def tripo_region_from_url(url: str) -> str:
    return "cn" if urlsplit(url).hostname == "openapi.tripo3d.com" else "global"


def tripo_api_base(api_base: str) -> httpx.URL | None:
    base: Final = httpx.URL(api_base)
    return base if base.path.rstrip("/") == "/v3" and not base.query and not base.fragment else None
