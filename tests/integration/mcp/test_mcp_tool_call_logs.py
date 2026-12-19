import json
import uuid
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario, eventually
from integration._support.database import write_rows
from integration._support.mcp import McpCaller, mcp_peer, register_mcp, tool_names
from integration._support.roles import Person, person, unique

LOGS: Final = "/v1/mcp/logs"
MOMENT: Final = datetime(2026, 3, 1, 12, tzinfo=timezone.utc)


def _page(gateway: Gateway, who: Person, **filters: str) -> dict[str, object]:
    response: Final = gateway.request("GET", LOGS, params=filters, key=who.key)
    assert response.status_code == 200, response.text
    return response.json()


def _window(days: float = 1, end: datetime | None = None) -> dict[str, str]:
    finish: Final = end or datetime.now(timezone.utc) + timedelta(hours=1)
    return {"start_date": (finish - timedelta(days=days)).isoformat(), "end_date": finish.isoformat()}


def _store(scenario: Scenario, server: str, seconds: int, status: str = "success", tool: str = "add") -> str:
    request_id: Final = uuid.uuid4().hex
    at: Final = (MOMENT + timedelta(seconds=seconds)).replace(tzinfo=None).isoformat()
    metadata: Final = json.dumps({"mcp_tool_call_metadata": {"name": tool, "mcp_server_name": server}})
    write_rows(
        """INSERT INTO "LiteLLM_SpendLogs" (request_id, call_type, "startTime", "endTime", status, metadata)
        VALUES (%s, 'call_mcp_tool', %s::timestamp, %s::timestamp, %s, %s::jsonb)""",
        (request_id, at, at, status, metadata),
    )
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (request_id,))
    return request_id


def test_an_auditor_sees_someone_elses_calls_and_never_their_arguments(scenario: Scenario) -> None:
    auditor: Final = person(scenario, "mcp-auditor")
    name: Final = unique("srv")
    with mcp_peer() as peer:
        server_id: Final = register_mcp(scenario, peer, name)
        caller: Final = person(scenario, object_permission={"mcp_servers": [server_id]})
        tools: Final = tool_names(scenario.gateway, caller.key, server_id)
        canary: Final = 10_000_000 + uuid.uuid4().int % 80_000_000
        client: Final = McpCaller(scenario.gateway, caller.key, "mcp")
        assert client.call(tools["add"], {"a": canary, "b": 1}).ok
        assert not client.call(tools["fail"], {}).ok

        for wanted in (name, server_id):
            page = eventually(
                partial(_page, scenario.gateway, auditor, server=wanted, **_window()),
                lambda found: len(found["calls"]) == 2,
                seconds=70,
            )
            calls = {call["tool"].rsplit("-", 1)[-1]: call for call in page["calls"]}
            assert {call["user_id"] for call in calls.values()} == {caller.user_id}
            assert {call["server_id"] for call in calls.values()} == {server_id}
            assert str(canary) not in json.dumps(page) and str(canary + 1) not in json.dumps(page)
    assert calls["add"]["status"] == "success"


def test_only_the_logs_permission_opens_the_route(scenario: Scenario) -> None:
    for who in (person(scenario), person(scenario, "mcp-viewer")):
        assert scenario.gateway.request("GET", LOGS, params=_window(), key=who.key).status_code in (401, 403)


def test_pages_neither_skip_nor_repeat_calls_made_at_the_same_moment(scenario: Scenario) -> None:
    auditor: Final = person(scenario, "mcp-auditor")
    server: Final = unique("srv")
    stored: Final = {_store(scenario, server, seconds) for seconds in (0, 0, 0, 0, 1, 2)}
    asked: Final = {"server": server, "page_size": "2", **_window(end=MOMENT + timedelta(hours=1))}

    seen: Final[list[str]] = []
    cursor: str | None = ""
    while cursor is not None:
        page = _page(scenario.gateway, auditor, **asked, **({"cursor": cursor} if cursor else {}))
        seen.extend(call["request_id"] for call in page["calls"])
        cursor = page["next_cursor"]
    assert (len(seen), set(seen)) == (6, stored)


def test_filters_narrow_the_page(scenario: Scenario) -> None:
    auditor: Final = person(scenario, "mcp-auditor")
    server: Final = unique("srv")
    failed: Final = _store(scenario, server, 0, status="failure")
    other: Final = _store(scenario, server, 1, tool="multiply")
    window: Final = _window(end=MOMENT + timedelta(hours=1))

    def found(**filters: str) -> list[str]:
        page: Final = _page(scenario.gateway, auditor, server=server, **window, **filters)
        return [call["request_id"] for call in page["calls"]]

    assert (found(), found(status="failure"), found(tool="multiply")) == ([other, failed], [failed], [other])


@pytest.mark.parametrize("asked", [_window(days=32), {**_window(), "cursor": "nonsense"}, {**_window(days=-1)}])
def test_a_window_or_cursor_that_makes_no_sense_is_refused(scenario: Scenario, asked: dict[str, str]) -> None:
    auditor: Final = person(scenario, "mcp-auditor")
    assert scenario.gateway.request("GET", LOGS, params=asked, key=auditor.key).status_code == 400
