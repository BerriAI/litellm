from __future__ import annotations

import datetime
import re
from contextlib import asynccontextmanager
from typing import Final

import pytest
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server as ps
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth


class _SpendLogsMockDB:
    def __init__(self, logs: list[dict[str, object]]) -> None:
        self._logs: Final = logs
        self.observed_queries: Final[list[tuple[str, tuple[object, ...]]]] = []
        self.litellm_spendlogs = self

    async def execute_raw(self, _sql: str, *_params: object) -> int:
        return 0

    async def query_raw(self, sql_query: str, *params: object) -> list[dict[str, object]]:
        self.observed_queries.append((sql_query, params))
        if "mcp_tool_call_count" in sql_query:
            return []

        any_match: Final = re.search(r"request_id = ANY\(\$(\d+)::text\[\]\)", sql_query)
        single_match: Final = re.search(r"\(request_id = \$(\d+) OR litellm_call_id = \$\1\)", sql_query)

        filtered: Final = self._filter_logs(any_match=any_match, single_match=single_match, params=params)
        if "COUNT(*)" in sql_query:
            return [{"total_count": len(filtered)}]
        return filtered

    def _filter_logs(
        self,
        *,
        any_match: re.Match[str] | None,
        single_match: re.Match[str] | None,
        params: tuple[object, ...],
    ) -> list[dict[str, object]]:
        if any_match is not None:
            raw_ids: Final = params[int(any_match.group(1)) - 1]
            if not isinstance(raw_ids, list):
                return []
            allowed_ids: Final = frozenset(str(rid) for rid in raw_ids)
            return [row for row in self._logs if str(row["request_id"]) in allowed_ids]
        if single_match is not None:
            target_id: Final = params[int(single_match.group(1)) - 1]
            return [row for row in self._logs if row["request_id"] == target_id]
        return list(self._logs)

    @asynccontextmanager
    async def tx(self, **_kwargs: object):
        yield self


class _SpendLogsMockPrismaClient:
    def __init__(self, logs: list[dict[str, object]]) -> None:
        self.db: Final = _SpendLogsMockDB(logs)
        self.read_db: Final = self.db


@pytest.mark.asyncio
async def test_ui_view_spend_logs_filters_by_multiple_request_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    today: Final = datetime.datetime.now(datetime.timezone.utc)
    mock_logs: Final[list[dict[str, object]]] = [
        {"id": "log1", "request_id": "req1", "spend": 0.05, "startTime": today.isoformat()},
        {"id": "log2", "request_id": "req2", "spend": 0.10, "startTime": today.isoformat()},
        {"id": "log3", "request_id": "req3", "spend": 0.15, "startTime": today.isoformat()},
    ]
    mock_prisma: Final = _SpendLogsMockPrismaClient(mock_logs)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    start_date: Final = (today - datetime.timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    end_date: Final = today.strftime("%Y-%m-%d %H:%M:%S")
    client: Final = TestClient(ps.app)

    ps.app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    try:
        v2_response: Final = client.get(
            "/spend/logs/v2",
            params={"request_ids": "req1,req2", "start_date": start_date, "end_date": end_date},
            headers={"Authorization": "Bearer sk-test"},
        )
        assert v2_response.status_code == 200
        v2_data: Final = v2_response.json()
        assert v2_data["total"] == 2
        assert {log["request_id"] for log in v2_data["data"]} == {"req1", "req2"}

        ui_response: Final = client.get(
            "/spend/logs/ui",
            params={"request_ids": " req2 , req3 , ", "start_date": start_date, "end_date": end_date},
            headers={"Authorization": "Bearer sk-test"},
        )
        assert ui_response.status_code == 200
        ui_data: Final = ui_response.json()
        assert ui_data["total"] == 2
        assert {log["request_id"] for log in ui_data["data"]} == {"req2", "req3"}

        precedence_response: Final = client.get(
            "/spend/logs/v2",
            params={"request_id": "req1", "request_ids": "req2,req3", "start_date": start_date, "end_date": end_date},
            headers={"Authorization": "Bearer sk-test"},
        )
        assert precedence_response.status_code == 200
        precedence_data: Final = precedence_response.json()
        assert precedence_data["total"] == 1
        assert [log["request_id"] for log in precedence_data["data"]] == ["req1"]
    finally:
        ps.app.dependency_overrides.pop(ps.user_api_key_auth, None)


@pytest.mark.asyncio
async def test_ui_view_spend_logs_caps_request_ids_at_10000(monkeypatch: pytest.MonkeyPatch) -> None:
    today: Final = datetime.datetime.now(datetime.timezone.utc)
    mock_prisma: Final = _SpendLogsMockPrismaClient([])
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma)

    start_date: Final = (today - datetime.timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    end_date: Final = today.strftime("%Y-%m-%d %H:%M:%S")
    many_ids: Final = ",".join(f"req-{i}" for i in range(10005))
    client: Final = TestClient(ps.app)

    ps.app.dependency_overrides[ps.user_api_key_auth] = lambda: UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    try:
        response: Final = client.get(
            "/spend/logs/v2",
            params={"request_ids": many_ids, "start_date": start_date, "end_date": end_date},
            headers={"Authorization": "Bearer sk-test"},
        )
        assert response.status_code == 200
        any_params: Final = [
            params[int(match.group(1)) - 1]
            for sql, params in mock_prisma.db.observed_queries
            if (match := re.search(r"request_id = ANY\(\$(\d+)::text\[\]\)", sql)) is not None
        ]
        assert any_params
        first_id_list: Final = any_params[0]
        assert isinstance(first_id_list, list)
        assert len(first_id_list) == 10000
    finally:
        ps.app.dependency_overrides.pop(ps.user_api_key_auth, None)
