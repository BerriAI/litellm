from types import SimpleNamespace
from typing import Final

import httpx
import pytest
from fastapi import FastAPI

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.ui_crud_endpoints.wrapped_endpoints import router


def _row(
    kind: str,
    label: str | None,
    requests: int,
    tokens: int = 0,
    spend: float = 0,
    cache_savings: float = 0,
) -> dict[str, object]:
    return dict(kind=kind, label=label, requests=requests, tokens=tokens, spend=spend, cache_savings=cache_savings)


class _UsageDatabase:
    def __init__(self, rows: tuple[dict[str, object], ...]) -> None:
        self.rows = rows

    async def query_raw(self, _sql: str, start: str, end: str) -> tuple[dict[str, object], ...]:
        assert (start, end) == ("2026-01-01", "2026-12-31")
        return self.rows


async def _request(role: LitellmUserRoles, query: str = "2026") -> httpx.Response:
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=role)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.get("/wrapped/summary", params={"year": query})


@pytest.mark.asyncio
async def test_wrapped_summarizes_one_gateway_and_ranks_by_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    rows: Final = (
        _row("day", "2026-01-05", 8, 100, 1.25, 0.25),
        _row("day", "2026-03-02", 8, 80, 0.25),
        _row("day", "2026-03-03", 9, 220, 2, 0.5),
        _row("day", "2026-03-04", 0, 10, 0.5),
        _row("model", "small", 8),
        _row("model", "large", 16),
        _row("model", None, 1),
        _row("model", "internal", 0),
        _row("provider", "first", 10),
        _row("provider", "second", 12),
        _row("provider", None, 3),
    )
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=_UsageDatabase(rows)))

    response: Final = await _request(LitellmUserRoles.PROXY_ADMIN)

    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        "year": 2026,
        "total_requests": 25,
        "total_tokens": 410,
        "total_spend": 4,
        "cache_savings": 0.75,
        "top_model": "large",
        "models_used": 2,
        "providers": [
            {"name": "second", "percent": 48},
            {"name": "first", "percent": 40},
            {"name": None, "percent": 12},
        ],
        "peak_day": {"date": "2026-03-03", "requests": 9},
        "busiest_weekday": "Monday",
        "monthly_requests": [8, 0, 17, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "daily_requests": [
            {"date": "2026-01-05", "requests": 8},
            {"date": "2026-03-02", "requests": 8},
            {"date": "2026-03-03", "requests": 9},
        ],
        "gateway_level": "multi_provider",
    }


@pytest.mark.asyncio
async def test_wrapped_is_empty_without_recorded_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", SimpleNamespace(db=_UsageDatabase(())))

    response: Final = await _request(LitellmUserRoles.PROXY_ADMIN)

    assert (response.status_code, response.json()) == (200, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.INTERNAL_USER, LitellmUserRoles.ORG_ADMIN),
)
async def test_wrapped_denies_non_proxy_admins(role: LitellmUserRoles, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", None)

    response: Final = await _request(role)

    assert (response.status_code, response.json()) == (
        403,
        {"detail": "Only proxy admins can view LiteLLM Wrapped"},
    )


@pytest.mark.asyncio
async def test_wrapped_rejects_an_invalid_calendar_year() -> None:
    response: Final = await _request(LitellmUserRoles.PROXY_ADMIN, query="0")

    assert response.status_code == 422, response.text
