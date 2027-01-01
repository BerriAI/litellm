import base64
import gzip
import json
import time
from email.parser import BytesParser
from email.policy import HTTP
from types import MappingProxyType
from typing import Final
from urllib.parse import parse_qs, urlsplit

import pytest

from litellm.rust_bridge._rust import ClickHouseSpendConfig, RustClickHouseSpendStorage
from litellm.rust_bridge.clickhouse import ClickHouseSpendStorage, SessionFilter, SpendLogFilter, SpendStorageConfig
from tests.test_litellm_rust.support.recording_server import RecordedRequest, RecordingServer, ResponseSpec

pytestmark = pytest.mark.requires_rust_extension


def _storage(url: str, retention_days: int = 14) -> RustClickHouseSpendStorage:
    return RustClickHouseSpendStorage(ClickHouseSpendConfig("spend_test", url, retention_days))


@pytest.mark.asyncio
async def test_native_spend_writer_preserves_python_mappings(recording_server: RecordingServer) -> None:
    recording_server.enqueue(ResponseSpec(body=""))
    storage: Final = _storage(recording_server.base_url)
    attributes: Final = MappingProxyType({"label": "雪"})
    row: Final = MappingProxyType(
        {
            "start_time": 1_234,
            "end_time": 2_345,
            "completion_start_time": None,
            "metadata": attributes,
            "request_tags": ("first", "second"),
            "EngineReceivedMs": -1,
        }
    )
    before: Final = time.time_ns() // 1_000_000
    await storage.insert_rows((row,))
    after: Final = time.time_ns() // 1_000_000
    request: Final = recording_server.requests[0]
    stored: Final = json.loads(gzip.decompress(request.raw_body))
    assert before <= stored["EngineReceivedMs"] <= after
    assert stored == {
        "start_time": "1970-01-01T00:00:01.234Z",
        "end_time": "1970-01-01T00:00:02.345Z",
        "completion_start_time": None,
        "metadata": attributes,
        "request_tags": ["first", "second"],
        "EngineReceivedMs": stored["EngineReceivedMs"],
    }
    assert row["EngineReceivedMs"] == -1
    assert parse_qs(urlsplit(request.path).query)["query"] == ["INSERT INTO `spend_test`.spend_logs FORMAT JSONEachRow"]


@pytest.mark.asyncio
async def test_native_spend_writer_rejects_python_objects_before_io(recording_server: RecordingServer) -> None:
    recording_server.expected_requests = 0
    invalid: Final = object()
    with pytest.raises(ValueError, match=type(invalid).__name__):
        await _storage(recording_server.base_url).insert_rows(({"metadata": invalid},))
    assert recording_server.requests == []


@pytest.mark.parametrize("status", (400, 503), ids=("bad-row", "unavailable"))
@pytest.mark.asyncio
async def test_native_spend_writer_maps_insert_failures(recording_server: RecordingServer, status: int) -> None:
    recording_server.enqueue(ResponseSpec(status=status, body="denied"))
    with pytest.raises(RuntimeError, match=f"insert failed with HTTP status {status}"):
        await _storage(recording_server.base_url).insert_rows(({"request_id": "request"},))


@pytest.mark.parametrize("limit", ("0", "invalid"))
@pytest.mark.asyncio
async def test_native_spend_writer_validates_configured_limit(
    recording_server: RecordingServer, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    recording_server.expected_requests = 0
    monkeypatch.setenv("CLICKHOUSE_TRACE_MAX_INSERT_BYTES", limit)
    with pytest.raises(ValueError, match="CLICKHOUSE_TRACE_MAX_INSERT_BYTES must be a positive integer"):
        await _storage(recording_server.base_url).insert_rows(({"request_id": "request"},))
    assert recording_server.requests == []


@pytest.mark.asyncio
async def test_native_spend_writer_bounds_encoded_bytes(
    recording_server: RecordingServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_server.expected_requests = 0
    monkeypatch.setenv("CLICKHOUSE_TRACE_MAX_INSERT_BYTES", "64")
    with pytest.raises(OverflowError, match="encoded size limit"):
        await _storage(recording_server.base_url).insert_rows(({"metadata": "雪" * 64},))
    assert recording_server.requests == []


@pytest.mark.asyncio
async def test_native_spend_schema_uses_writer_credentials_and_surfaces_failure(
    recording_server: RecordingServer,
) -> None:
    recording_server.expected_requests = 2
    recording_server.enqueue(ResponseSpec(body=b""))
    recording_server.enqueue(ResponseSpec(status=403, body="denied"))
    writer_url: Final = recording_server.base_url.replace("http://", "http://writer:p%40ss%2Fword%25@")
    with pytest.raises(RuntimeError, match="schema setup failed with HTTP status 403"):
        await _storage(writer_url + "?database=wrong&readonly=1", 7).ensure_schema()
    assert recording_server.requests[0].raw_body.startswith(b"CREATE DATABASE IF NOT EXISTS")
    assert recording_server.requests[1].raw_body.startswith(b"CREATE TABLE IF NOT EXISTS")
    assert "readonly" not in parse_qs(urlsplit(recording_server.requests[0].path).query)
    assert recording_server.requests[0].headers["authorization"] == (
        "Basic " + base64.b64encode(b"writer:p@ss/word%").decode()
    )


_SPEND_LOG_FILTER: Final = SpendLogFilter(
    start_ms=1_000,
    end_ms=2_000,
    has_api_key=0,
    api_key="",
    has_team_id=1,
    team_id="team' OR '1'='1",
    has_user_id=0,
    user_id="",
    request_id="",
    has_model=0,
    model="",
    has_model_id=0,
    model_id="",
    has_model_group=0,
    model_group="",
    has_end_user=0,
    end_user="",
    has_key_alias=0,
    key_alias="",
    session_id="",
    status="",
    cache_hit="",
    has_error_message=0,
    error_message="",
    has_min_spend=1,
    min_spend=0.5,
    has_max_spend=0,
    max_spend=0.0,
    excluded_api_keys=("health", "probe"),
    span_call_types=("call_mcp_tool",),
    span_excluded=1,
    has_search=1,
    search="needle",
    search_all_time=1,
    used_client_oauth_token="true",
    sort_by="spend",
)


def _sent(request: RecordedRequest) -> dict[str, list[str]]:
    """The settings in the URL and the statement and its parameters in the multipart body."""
    body: Final = BytesParser(policy=HTTP).parsebytes(
        f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode() + request.raw_body
    )
    fields: Final = {
        str(part.get_param("name", header="content-disposition")): [str(part.get_payload(decode=True), "utf-8")]
        for part in body.iter_parts()
    }
    return {**parse_qs(urlsplit(request.path).query, keep_blank_values=True), **fields}


def _read_query(recording_server: RecordingServer) -> dict[str, list[str]]:
    return _sent(recording_server.requests[0])


def _sql(recording_server: RecordingServer) -> str:
    return _read_query(recording_server)["query"][0]


@pytest.mark.parametrize(("descending", "direction"), ((True, "start_time DESC"), (False, "start_time ASC")))
@pytest.mark.asyncio
async def test_spend_log_page_is_a_readonly_parameterized_read(
    recording_server: RecordingServer, descending: bool, direction: str
) -> None:
    recording_server.enqueue(ResponseSpec(body={"data": [{"request_id": "request-1", "start_ms": "1500"}]}))
    storage: Final = ClickHouseSpendStorage(SpendStorageConfig(recording_server.base_url, "spend_test"))
    rows: Final = await storage.list_spend_logs(
        {**_SPEND_LOG_FILTER, "limit": 50, "offset": 100}, descending=descending
    )
    assert rows == [{"request_id": "request-1", "start_ms": "1500"}]
    sql: Final = _sql(recording_server)
    assert direction in sql
    assert "team'" not in sql
    assert "needle" not in sql
    query: Final = _read_query(recording_server)
    assert {
        name: query[name]
        for name in (
            "readonly",
            "database",
            "param_has_team_id",
            "param_team_id",
            "param_has_api_key",
            "param_api_key",
            "param_start_ms",
            "param_end_ms",
            "param_has_min_spend",
            "param_min_spend",
            "param_excluded_api_keys",
            "param_span_call_types",
            "param_span_excluded",
            "param_search",
            "param_used_client_oauth_token",
            "param_sort_by",
            "param_limit",
            "param_offset",
        )
    } == {
        "readonly": ["1"],
        "database": ["spend_test"],
        "param_has_team_id": ["1"],
        "param_team_id": ["team' OR '1'='1"],
        "param_has_api_key": ["0"],
        "param_api_key": [""],
        "param_start_ms": ["1000"],
        "param_end_ms": ["2000"],
        "param_has_min_spend": ["1"],
        "param_min_spend": ["0.5"],
        "param_excluded_api_keys": ["['health','probe']"],
        "param_span_call_types": ["['call_mcp_tool']"],
        "param_span_excluded": ["1"],
        "param_search": ["needle"],
        "param_used_client_oauth_token": ["true"],
        "param_sort_by": ["spend"],
        "param_limit": ["50"],
        "param_offset": ["100"],
    }


@pytest.mark.asyncio
async def test_spend_log_count_and_payload_return_clickhouse_rows(recording_server: RecordingServer) -> None:
    recording_server.expected_requests = 2
    recording_server.enqueue(ResponseSpec(body={"data": [{"total": "3"}]}))
    recording_server.enqueue(ResponseSpec(body={"data": [{"request_id": "request-1", "messages": "[]"}]}))
    storage: Final = ClickHouseSpendStorage(SpendStorageConfig(recording_server.base_url, "spend_test"))
    assert await storage.count_spend_logs({**_SPEND_LOG_FILTER, "limit": 10_001}) == [{"total": "3"}]
    assert await storage.spend_log_payload({"request_id": "request-1", "start_ms": 0, "end_ms": 9}) == [
        {"request_id": "request-1", "messages": "[]"}
    ]
    count, payload = (_sent(request) for request in recording_server.requests)
    assert (count["param_limit"], "param_offset" in count) == (["10001"], False)
    assert (payload["param_request_id"], payload["readonly"]) == (["request-1"], ["1"])


_SESSION_FILTER: Final[SessionFilter] = SessionFilter(
    **_SPEND_LOG_FILTER,
    session_status="failure",
    agent_call_types=("asend_message",),
    mcp_call_types=("call_mcp_tool",),
)


@pytest.mark.parametrize(("descending", "direction"), ((True, "session_key DESC"), (False, "session_key ASC")))
@pytest.mark.asyncio
async def test_spend_log_session_page_is_a_readonly_parameterized_read(
    recording_server: RecordingServer, descending: bool, direction: str
) -> None:
    recording_server.enqueue(ResponseSpec(body={"data": [{"request_id": "request-1", "last_activity_ms": "1500"}]}))
    storage: Final = ClickHouseSpendStorage(SpendStorageConfig(recording_server.base_url, "spend_test"))
    rows: Final = await storage.list_spend_log_sessions(
        {
            **_SESSION_FILTER,
            "has_cursor": 1,
            "cursor_ms": 1500,
            "cursor_session": "chat' OR 1",
            "cursor_api_key": "key-1",
            "limit": 51,
            "offset": 0,
        },
        descending=descending,
    )
    assert rows == [{"request_id": "request-1", "last_activity_ms": "1500"}]
    sql: Final = _sql(recording_server)
    assert direction in sql
    assert "chat'" not in sql
    query: Final = _read_query(recording_server)
    assert {
        name: query[name]
        for name in (
            "readonly",
            "param_team_id",
            "param_session_status",
            "param_agent_call_types",
            "param_mcp_call_types",
            "param_has_cursor",
            "param_cursor_ms",
            "param_cursor_session",
            "param_cursor_api_key",
            "param_limit",
            "param_offset",
        )
    } == {
        "readonly": ["1"],
        "param_team_id": ["team' OR '1'='1"],
        "param_session_status": ["failure"],
        "param_agent_call_types": ["['asend_message']"],
        "param_mcp_call_types": ["['call_mcp_tool']"],
        "param_has_cursor": ["1"],
        "param_cursor_ms": ["1500"],
        "param_cursor_session": ["chat' OR 1"],
        "param_cursor_api_key": ["key-1"],
        "param_limit": ["51"],
        "param_offset": ["0"],
    }


@pytest.mark.asyncio
async def test_picked_spend_log_sessions_are_a_readonly_read_naming_each_session_as_a_parameter(
    recording_server: RecordingServer,
) -> None:
    recording_server.enqueue(ResponseSpec(body={"data": [{"request_id": "request-1", "session_total_count": "2"}]}))
    storage: Final = ClickHouseSpendStorage(SpendStorageConfig(recording_server.base_url, "spend_test"))
    rows: Final = await storage.list_picked_spend_log_sessions(
        {
            **_SESSION_FILTER,
            "picked_sessions": ("chat' OR 1", "request-9"),
            "picked_api_keys": ("key-1", "key-2"),
            "picked_requests": ("request-9",),
        }
    )
    assert rows == [{"request_id": "request-1", "session_total_count": "2"}]
    sql: Final = _sql(recording_server)
    assert "chat'" not in sql
    assert "ORDER BY" not in sql
    query: Final = _read_query(recording_server)
    assert (
        query["readonly"],
        query["max_result_rows"],
        query["param_picked_sessions"],
        query["param_picked_api_keys"],
        query["param_picked_requests"],
        "param_limit" in query,
    ) == (["1"], ["1001"], ["['chat\\' OR 1','request-9']"], ["['key-1','key-2']"], ["['request-9']"], False)


@pytest.mark.asyncio
async def test_spend_log_session_count_returns_clickhouse_rows(recording_server: RecordingServer) -> None:
    recording_server.enqueue(ResponseSpec(body={"data": [{"total": "3"}]}))
    storage: Final = ClickHouseSpendStorage(SpendStorageConfig(recording_server.base_url, "spend_test"))
    assert await storage.count_spend_log_sessions({**_SESSION_FILTER, "limit": 10_001}) == [{"total": "3"}]
    count: Final = _read_query(recording_server)
    assert (count["param_limit"], count["param_session_status"], "param_has_cursor" in count, count["readonly"]) == (
        ["10001"],
        ["failure"],
        False,
        ["1"],
    )


@pytest.mark.asyncio
async def test_session_spend_logs_and_count_name_the_session_as_a_parameter(recording_server: RecordingServer) -> None:
    recording_server.expected_requests = 2
    recording_server.enqueue(ResponseSpec(body={"data": [{"request_id": "request-1"}]}))
    recording_server.enqueue(ResponseSpec(body={"data": [{"total": "1"}]}))
    storage: Final = ClickHouseSpendStorage(SpendStorageConfig(recording_server.base_url, "spend_test"))
    session: Final = "chat' OR 1"
    assert await storage.list_session_spend_logs(
        {"session_id": session, "start_ms": 0, "end_ms": 9, "limit": 50, "offset": 100}
    ) == [{"request_id": "request-1"}]
    assert await storage.count_session_spend_logs(
        {"session_id": session, "start_ms": 0, "end_ms": 9, "limit": 10_001}
    ) == [{"total": "1"}]
    page, count = (_sent(request) for request in recording_server.requests)
    assert [session not in sent["query"][0] for sent in (page, count)] == [True, True]
    assert (page["param_session_id"], page["param_limit"], page["param_offset"], page["readonly"]) == (
        [session],
        ["50"],
        ["100"],
        ["1"],
    )
    assert (count["param_session_id"], count["param_limit"], "param_offset" in count) == ([session], ["10001"], False)


@pytest.mark.asyncio
async def test_spend_log_read_rejects_incomplete_params_before_io(recording_server: RecordingServer) -> None:
    recording_server.expected_requests = 0
    storage: Final = _storage(recording_server.base_url)
    with pytest.raises(ValueError, match="start_ms"):
        await storage.spend_log_payload({"request_id": "request-1"})
    assert recording_server.requests == []


@pytest.mark.asyncio
async def test_spend_log_read_surfaces_clickhouse_failure(recording_server: RecordingServer) -> None:
    recording_server.enqueue(ResponseSpec(status=500, body="failed"))
    with pytest.raises(RuntimeError, match="query failed with HTTP status 500"):
        await _storage(recording_server.base_url).spend_log_payload({"request_id": "r", "start_ms": 0, "end_ms": 1})
