import gzip
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.parser import BytesParser
from email.policy import HTTP
from hashlib import sha256
from itertools import accumulate, pairwise
from pathlib import Path
from types import MappingProxyType
from typing import Final
from urllib.parse import parse_qsl, urlsplit

import pytest
import yaml
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from tests.integration._support.client import (
    Gateway,
    eventually,
    gateway_from_environment,
    object_value,
    string_value,
)
from tests.integration._support.process import graceful_stop_seconds, owned_proxy_process
from tests.integration._support.wire import Reply, Request, wire_server

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)

_PARAM: Final = MappingProxyType(
    {
        "start": "start_ms",
        "end": "end_ms",
        "team": "team_id",
        "key": "api_key",
        "request": "request_id",
        "session": "session_id",
        "limit": "limit",
        "offset": "offset",
    }
)
_URL: Final = "/spend/logs/ui"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_JSON: Final = TypeAdapter(list[JsonValue])
_TIME_COLUMNS: Final = frozenset({"start_time", "end_time", "completion_start_time"})
_ARRAY_ITEM: Final = re.compile(r"'((?:[^'\\]|\\.)*)'")
_SELECT_LIST: Final = re.compile(r"^\s*SELECT\s+(.*?)\s+FROM\s", re.IGNORECASE | re.DOTALL)
_ALIASED: Final = re.compile(r"^(.*)\s+AS\s+`?(\w+)`?$", re.IGNORECASE | re.DOTALL)
_DAY: Final = datetime(2026, 3, 10, tzinfo=UTC)
_KEY_A: Final = sha256(b"lit10593-key-a").hexdigest()
_KEY_B: Final = sha256(b"lit10593-key-b").hexdigest()
_TEAM_X: Final = "lit10593-team-x"
_TEAM_Y: Final = "lit10593-team-y"
_VIEWER: Final = "lit10593-internal-user"


@dataclass(frozen=True, slots=True)
class _Seed:
    index: int
    api_key: str
    team_id: str
    requester_ip: str
    user: str = ""
    session: str = ""
    day: int = 0

    @property
    def session_id(self) -> str:
        return self.session or f"lit10593-session-{self.index}"

    @property
    def request_id(self) -> str:
        return f"chatcmpl-lit10593-{self.index}"

    @property
    def key_alias(self) -> str:
        return "lit10593-alias-a" if self.api_key == _KEY_A else "lit10593-alias-b"

    @property
    def spend(self) -> float:
        return 0.25 * (self.index + 1)

    @property
    def started(self) -> datetime:
        return _DAY + timedelta(days=self.day, hours=12, minutes=self.index)

    @property
    def messages(self) -> list[JsonValue]:
        return [{"role": "user", "content": f"lit10593 prompt {self.index}"}]

    @property
    def response(self) -> dict[str, JsonValue]:
        return {
            "id": self.request_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": f"lit10593 answer {self.index}"}}],
        }


_SEEDS: Final = (
    _Seed(0, _KEY_A, _TEAM_X, "10.0.0.1", user=_VIEWER),
    _Seed(1, _KEY_A, _TEAM_Y, "10.0.0.2"),
    _Seed(2, _KEY_B, _TEAM_X, "10.0.0.3"),
    _Seed(3, _KEY_A, _TEAM_Y, "10.0.0.1"),
    _Seed(4, _KEY_B, _TEAM_Y, "10.0.0.4", user=_VIEWER),
)
_NEWEST_FIRST: Final = tuple(reversed(_SEEDS))
_CHAT: Final = "lit10593-chat"
_CHAT_FIRST: Final = _Seed(10, _KEY_A, _TEAM_X, "10.0.1.1", session=_CHAT, day=1)
_CHAT_LAST: Final = _Seed(11, _KEY_A, _TEAM_X, "10.0.1.2", session=_CHAT, day=1)
_CHAT_OTHER_KEY: Final = _Seed(12, _KEY_B, _TEAM_X, "10.0.1.3", session=_CHAT, day=1)
_AFTER_CHAT: Final = _Seed(13, _KEY_A, _TEAM_Y, "10.0.1.4", day=1)
_NEXT_DAY_SEEDS: Final = (_CHAT_FIRST, _CHAT_LAST, _CHAT_OTHER_KEY, _AFTER_CHAT)
_THREAD: Final = "lit10593-thread"
_THREAD_SEEDS: Final = tuple(
    _Seed(index, _KEY_A, _TEAM_X, "10.0.2.1", session=_THREAD, day=2) for index in (20, 21, 22)
)


def _milliseconds(moment: datetime) -> int:
    return round(moment.timestamp() * 1000)


def _clickhouse_row(seed: _Seed) -> dict[str, JsonValue]:
    return {
        "request_id": seed.request_id,
        "response_id": seed.request_id,
        "provider_request_id": "",
        "litellm_call_id": f"call-lit10593-{seed.index}",
        "call_type": "acompletion",
        "api_key": seed.api_key,
        "key_alias": seed.key_alias,
        "team_id": seed.team_id,
        "team_alias": "",
        "organization_id": "",
        "user": seed.user,
        "end_user": "",
        "model": "gpt-4o-mini",
        "model_group": "lit10593-model-group",
        "model_id": "lit10593-model-id",
        "custom_llm_provider": "openai",
        "api_base": "",
        "spend": seed.spend,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "start_time": _milliseconds(seed.started),
        "end_time": _milliseconds(seed.started) + 800,
        "completion_start_time": None,
        "status": "success",
        "error_str": "",
        "cache_hit": False,
        "session_id": seed.session_id,
        "trace_id": "",
        "span_id": "",
        "request_tags": [],
        "metadata": json.dumps(
            {"requester_ip_address": seed.requester_ip, "user_api_key_alias": seed.key_alias, "status": "success"}
        ),
        "messages": json.dumps(seed.messages),
        "response": json.dumps(seed.response),
    }


def _inserted_row(line: bytes) -> dict[str, JsonValue]:
    row: Final = _JSON_OBJECT.validate_json(line)
    return {
        name: _milliseconds(datetime.fromisoformat(value))
        if name in _TIME_COLUMNS and isinstance(value, str)
        else value
        for name, value in row.items()
    }


def _started(row: Mapping[str, JsonValue]) -> int:
    value: Final = row["start_time"]
    assert isinstance(value, int), row
    return value


def _matches(row: Mapping[str, JsonValue], parameters: Mapping[str, str]) -> bool:
    start: Final = parameters.get(_PARAM["start"])
    end: Final = parameters.get(_PARAM["end"])
    team: Final = parameters.get(_PARAM["team"], "")
    key: Final = parameters.get(_PARAM["key"], "")
    request: Final = parameters.get(_PARAM["request"], "")
    session: Final = parameters.get(_PARAM["session"], "")
    search: Final = parameters.get("search", "") if parameters.get("has_search") == "1" else ""
    return (
        (start is None or int(start) <= _started(row))
        and (end is None or _started(row) <= int(end))
        and team in ("", row["team_id"])
        and key in ("", row["api_key"])
        and request in ("", row["request_id"], row["litellm_call_id"])
        and session in ("", row["session_id"])
        and search in ("", row["request_id"], row["session_id"])
    )


def _session(row: Mapping[str, JsonValue]) -> tuple[str, str]:
    return string_value(row["session_id"]) or string_value(row["request_id"]), string_value(row["api_key"])


def _picked(parameters: Mapping[str, str]) -> frozenset[tuple[str, str]]:
    """The ``(session, api key)`` pairs a read of named sessions asks for."""
    return frozenset(
        zip(
            _ARRAY_ITEM.findall(parameters["picked_sessions"]),
            _ARRAY_ITEM.findall(parameters["picked_api_keys"]),
            strict=True,
        )
    )


def _session_page(
    ordered: Sequence[Mapping[str, JsonValue]], parameters: Mapping[str, str], *, newest_first: bool
) -> Sequence[Mapping[str, JsonValue]]:
    cursor: Final = (
        int(parameters["cursor_ms"]),
        parameters["cursor_session"],
        parameters["cursor_api_key"],
    )
    after_cursor: Final = tuple(
        row
        for row in ordered
        if parameters["has_cursor"] == "0"
        or (((_started(row), *_session(row)) < cursor) if newest_first else ((_started(row), *_session(row)) > cursor))
    )
    offset: Final = int(parameters["offset"])
    return after_cursor[offset : offset + int(parameters["limit"])]


def _number(row: Mapping[str, JsonValue], name: str) -> float:
    value: Final = row[name]
    return float(value) if isinstance(value, (int, float)) else 0.0


def _session_totals(requests: Sequence[Mapping[str, JsonValue]]) -> dict[str, JsonValue]:
    return {
        "session_total_count": str(len(requests)),
        "session_total_spend": sum(_number(row, "spend") for row in requests),
        "session_total_duration_ms": str(round(sum(_number(row, "end_time") - _started(row) for row in requests))),
        "mcp_tool_call_count": "0",
        "mcp_tool_call_spend": 0,
        "session_cache_hit_count": "0",
        "session_llm_count": str(len(requests)),
        "session_agent_count": "0",
        "session_total_prompt_tokens": str(round(sum(_number(row, "prompt_tokens") for row in requests))),
        "session_total_completion_tokens": str(round(sum(_number(row, "completion_tokens") for row in requests))),
        "session_total_tokens": str(round(sum(_number(row, "total_tokens") for row in requests))),
        "session_models": sorted({string_value(row["model"]) for row in requests}),
    }


def _select_items(sql: str) -> tuple[str, ...]:
    found: Final = _SELECT_LIST.match(sql)
    assert found is not None, f"The fake ClickHouse only answers SELECT: {sql!r}"
    text: Final = found.group(1)
    depths: Final = tuple(accumulate((character == "(") - (character == ")") for character in text))
    commas: Final = tuple(index for index, character in enumerate(text) if character == "," and depths[index] == 0)
    return tuple(text[before + 1 : after].strip() for before, after in pairwise((-1, *commas, len(text))))


def _name_and_expression(item: str) -> tuple[str, str]:
    aliased: Final = _ALIASED.match(item)
    return (item, item) if aliased is None else (aliased.group(2), aliased.group(1))


def _cell(item: str, row: Mapping[str, JsonValue]) -> tuple[str, JsonValue]:
    name, expression = _name_and_expression(item)
    column: Final = next((word for word in re.findall(r"\w+", expression) if word in row), None)
    assert column is not None, f"The fake ClickHouse cannot evaluate {item!r}"
    value: Final = row[column]
    if column not in _TIME_COLUMNS or not isinstance(value, int):
        return name, value
    if "toUnixTimestamp64Milli" in expression:
        return name, str(value)
    return name, datetime.fromtimestamp(value / 1000, UTC).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _form(request: Request) -> dict[str, str]:
    """The statement and its parameters, which a read sends as a multipart body."""
    content_type: Final = next(value for name, value in request.headers.items() if name.lower() == "content-type")
    body: Final = BytesParser(policy=HTTP).parsebytes(f"Content-Type: {content_type}\r\n\r\n".encode() + request.body)
    return {
        str(part.get_param("name", header="content-disposition")): str(part.get_payload(decode=True), "utf-8")
        for part in body.iter_parts()
    }


_PICKED_TIMES: Final = MappingProxyType(
    {"start_ms": "start_time", "end_ms": "end_time", "completion_start_ms": "completion_start_time"}
)
_PICKED_COLUMNS: Final = frozenset(
    {
        *_PICKED_TIMES,
        "request_id",
        "litellm_call_id",
        "call_type",
        "api_key",
        "spend",
        "total_tokens",
        "prompt_tokens",
        "completion_tokens",
        "model",
        "model_id",
        "model_group",
        "custom_llm_provider",
        "api_base",
        "user",
        "metadata",
        "cache_hit",
        "request_tags",
        "team_id",
        "organization_id",
        "end_user",
        "session_id",
        "status",
        "error_str",
    }
)


def _picked_column(name: str, row: Mapping[str, JsonValue]) -> JsonValue:
    """A column of the request that represents a session read by name, under the name the read gives it."""
    if name not in _PICKED_TIMES:
        return row[name]
    value: Final = row[_PICKED_TIMES[name]]
    return None if value is None else str(value)


@dataclass(frozen=True, slots=True)
class _Query:
    sql: str
    settings: Mapping[str, str]

    def parameter(self, name: str) -> str | None:
        return self.settings.get(f"param_{_PARAM[name]}")


@dataclass(frozen=True, slots=True)
class _FakeClickHouse:
    inserted: list[dict[str, JsonValue]]  # mutable-ok: appended by the peer's handler threads
    queries: list[_Query]  # mutable-ok: appended by the peer's handler threads

    def respond(self, request: Request) -> Reply:
        settings: Final = dict(parse_qsl(urlsplit(request.target).query, keep_blank_values=True))
        statement: Final = settings.get("query", "")
        if statement.startswith("INSERT INTO"):
            assert statement.endswith("spend_logs FORMAT JSONEachRow"), statement
            self.inserted.extend(  # mutable-ok: see above
                _inserted_row(line) for line in gzip.decompress(request.body).splitlines() if line
            )
            return Reply(body=b"")
        form: Final = _form(request)
        sql: Final = form["query"]
        assert not [name for name in settings if name.startswith("param_")], f"A parameter rode in the URL: {settings}"
        sent: Final = {**settings, **{name: value for name, value in form.items() if name != "query"}}
        self.queries.append(_Query(sql, sent))  # mutable-ok: see above
        data: Final = self._selected(sql, sent)
        return Reply(
            body=json.dumps(
                {
                    "meta": [],
                    "data": data,
                    "rows": len(data),
                    "statistics": {"elapsed": 0, "rows_read": 0, "bytes_read": 0},
                }
            ).encode()
        )

    def _selected(self, sql: str, settings: Mapping[str, str]) -> list[dict[str, JsonValue]]:
        parameters: Final = {
            name.removeprefix("param_"): value for name, value in settings.items() if name.startswith("param_")
        }
        stored: Final = (
            *(_clickhouse_row(seed) for seed in (*_SEEDS, *_NEXT_DAY_SEEDS, *_THREAD_SEEDS)),
            *tuple(self.inserted),
        )
        matching: Final = sorted(
            (row for row in stored if _matches(row, parameters)),
            key=lambda row: (_started(row), string_value(row["request_id"])),
            reverse=" DESC" in sql.upper() or "picked_sessions" in parameters,
        )
        if "GROUP BY" in sql:
            return self._sessions(sql, matching, parameters, stored)
        items: Final = _select_items(sql)
        if "count()" in sql:
            return [{_name_and_expression(items[0])[0]: str(len(matching))}]
        offset: Final = int(parameters.get(_PARAM["offset"], "0"))
        limit: Final = int(parameters.get(_PARAM["limit"], str(len(matching))))
        return [dict(_cell(item, row) for item in items) for row in matching[offset : offset + limit]]

    def _sessions(
        self,
        sql: str,
        matching: Sequence[Mapping[str, JsonValue]],
        parameters: Mapping[str, str],
        stored: Sequence[Mapping[str, JsonValue]],
    ) -> list[dict[str, JsonValue]]:
        """``matching`` is in page order, so a session's place is that of its first request, which represents it.
        A pick names each session of the page, and a read by name returns each named session whole, counting every
        request of it inside the window whatever the filter keeps."""
        representatives: Final = {_session(row): row for row in reversed(matching)}
        ordered: Final = tuple(row for row in matching if representatives[_session(row)] is row)
        if sql.startswith("SELECT count()"):
            return [{"total": str(len(ordered))}]
        if "picked_sessions" not in parameters:
            return [
                {
                    "session_key": _session(row)[0],
                    "session_api_key": _session(row)[1],
                    "last_activity_ms": str(_started(row)),
                }
                for row in _session_page(ordered, parameters, newest_first=" DESC" in sql.upper())
            ]
        window: Final = {name: parameters[_PARAM[name]] for name in ("start", "end") if _PARAM[name] in parameters}
        in_window: Final = tuple(
            row for row in stored if _matches(row, {_PARAM[name]: at for name, at in window.items()})
        )
        names: Final = tuple(_name_and_expression(item)[0] for item in _select_items(sql))
        return [
            {
                **{name: _picked_column(name, row) for name in names if name in _PICKED_COLUMNS},
                "last_activity_ms": str(_started(row)),
                **_session_totals(tuple(member for member in matching if _session(member) == _session(row))),
                "session_total_count": str(sum(_session(member) == _session(row) for member in in_window)),
            }
            for row in ordered
            if _session(row) in _picked(parameters)
        ]

    def mark(self) -> int:
        return len(self.queries)

    def reads(self, mark: int = 0) -> tuple[_Query, ...]:
        return tuple(self.queries)[mark:]

    def inserted_for(self, api_key: str) -> tuple[dict[str, JsonValue], ...]:
        return tuple(row for row in tuple(self.inserted) if row.get("api_key") == api_key)


@dataclass(frozen=True, slots=True)
class _Rig:
    proxy: Gateway
    clickhouse: _FakeClickHouse


class _Page(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[dict[str, JsonValue], ...]
    total: int
    has_more: bool
    next_session_cursor: str | None


def _config(directory: Path) -> Path:
    base: Final = _JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    path: Final = directory / "logs-page-reads-clickhouse.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **base,
                "general_settings": {
                    **object_value(base["general_settings"]),
                    "disable_spend_logs": True,
                    "read_spend_logs_from_clickhouse": True,
                },
                "litellm_settings": {**object_value(base["litellm_settings"]), "callbacks": ["clickhouse"]},
            }
        )
    )
    return path


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("logs-page-reads-clickhouse")
    clickhouse: Final = _FakeClickHouse(inserted=[], queries=[])
    with (
        wire_server(clickhouse.respond) as wire,
        gateway_from_environment() as shared,
        owned_proxy_process(
            shared,
            directory,
            {"CLICKHOUSE_URL": wire.url, "CLICKHOUSE_FLUSH_INTERVAL_SECONDS": "0.2"},
            config=_config(directory),
            workers=2,
        ) as proxy,
    ):
        yield _Rig(proxy.gateway, clickhouse)


def _dashboard_query(**changes: str) -> dict[str, str]:
    return {
        "start_date": _DAY.strftime("%Y-%m-%d %H:%M:%S"),
        "end_date": (_DAY + timedelta(hours=23, minutes=59, seconds=59)).strftime("%Y-%m-%d %H:%M:%S"),
        "page": "1",
        "page_size": "25",
        "sort_by": "startTime",
        "sort_order": "desc",
        "group_by_session": "true",
        **changes,
    }


def _page(rig: _Rig, *, key: str | None = None, **changes: str) -> _Page:
    response: Final = rig.proxy.request("GET", _URL, key=key, params=_dashboard_query(**changes))
    assert response.status_code == 200, f"GET {_URL}: {response.status_code} {response.text}"
    return _Page.model_validate_json(response.content)


def _instant(value: JsonValue) -> str:
    parsed: Final = datetime.fromisoformat(string_value(value))
    return (parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)).astimezone(UTC).isoformat()


def _shown(row: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        **{
            name: row.get(name)
            for name in (
                "request_id",
                "api_key",
                "team_id",
                "model",
                "spend",
                "requester_ip_address",
                "session_total_count",
            )
        },
        "startTime": _instant(row["startTime"]),
        "user_api_key_alias": object_value(row["metadata"]).get("user_api_key_alias"),
    }


def _stored(seed: _Seed) -> dict[str, JsonValue]:
    return {
        "request_id": seed.request_id,
        "api_key": seed.api_key,
        "team_id": seed.team_id,
        "model": "gpt-4o-mini",
        "spend": seed.spend,
        "requester_ip_address": seed.requester_ip,
        "session_total_count": 1,
        "startTime": seed.started.isoformat(),
        "user_api_key_alias": seed.key_alias,
    }


def _request_ids(rows: tuple[dict[str, JsonValue], ...]) -> list[JsonValue]:
    return [row["request_id"] for row in rows]


def _assert_read_only_with_bound_values(reads: tuple[_Query, ...], name: str, value: str) -> None:
    assert reads, "The Logs page answered without querying ClickHouse"
    assert [read.settings.get("readonly") for read in reads] == ["1"] * len(reads), reads
    assert value in [read.parameter(name) for read in reads], f"{name} filter did not reach ClickHouse: {reads}"
    assert not [read.sql for read in reads if value in read.sql], f"{name} filter was written into the SQL: {reads}"


def test_admin_logs_page_lists_requests_stored_only_in_clickhouse(rig: _Rig) -> None:
    assert (
        rig.proxy.rows('SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id LIKE %s', ("chatcmpl-lit10593-%",))
        == []
    )

    page: Final = _page(rig)

    assert [_shown(row) for row in page.data] == [_stored(seed) for seed in _NEWEST_FIRST], (
        f"The Logs page did not list the requests stored in ClickHouse: {page}"
    )
    assert (page.total, page.has_more, page.next_session_cursor) == (len(_SEEDS), False, None), page


def test_logs_page_key_and_team_filters_reach_clickhouse_as_query_parameters(rig: _Rig) -> None:
    key_mark: Final = rig.clickhouse.mark()
    by_key: Final = _page(rig, api_key=_KEY_A)
    key_reads: Final = rig.clickhouse.reads(key_mark)
    team_mark: Final = rig.clickhouse.mark()
    by_team: Final = _page(rig, team_id=_TEAM_X)
    team_reads: Final = rig.clickhouse.reads(team_mark)

    assert _request_ids(by_key.data) == [seed.request_id for seed in _NEWEST_FIRST if seed.api_key == _KEY_A], (
        f"Filtering the Logs page by key did not return that key's ClickHouse rows: {by_key}"
    )
    assert {row.get("requester_ip_address") for row in by_key.data} == {"10.0.0.1", "10.0.0.2"}, by_key
    assert by_key.total == 3, by_key
    assert _request_ids(by_team.data) == [seed.request_id for seed in _NEWEST_FIRST if seed.team_id == _TEAM_X], (
        f"Filtering the Logs page by team did not return that team's ClickHouse rows: {by_team}"
    )
    assert by_team.total == 2, by_team
    _assert_read_only_with_bound_values(key_reads, "key", _KEY_A)
    _assert_read_only_with_bound_values(team_reads, "team", _TEAM_X)


def test_logs_page_second_page_returns_the_remaining_clickhouse_rows(rig: _Rig) -> None:
    first: Final = _page(rig, page_size="3")

    assert (_request_ids(first.data), first.total, first.has_more) == (
        [seed.request_id for seed in _NEWEST_FIRST[:3]],
        len(_SEEDS),
        True,
    ), f"The first Logs page did not hold the three newest ClickHouse rows: {first}"
    assert first.next_session_cursor is not None, first

    second: Final = _page(rig, page_size="3", page="2", session_cursor=first.next_session_cursor)

    assert (_request_ids(second.data), second.total, second.has_more, second.next_session_cursor) == (
        [seed.request_id for seed in _NEWEST_FIRST[3:]],
        len(_SEEDS),
        False,
        None,
    ), second


def test_log_detail_returns_messages_and_response_from_clickhouse(rig: _Rig) -> None:
    seed: Final = _SEEDS[2]
    mark: Final = rig.clickhouse.mark()

    response: Final = rig.proxy.request(
        "GET", f"{_URL}/{seed.request_id}", params={"start_date": _dashboard_query()["start_date"]}
    )

    assert response.status_code == 200, response.text
    body: Final = response.json()
    assert isinstance(body, dict), f"The log detail has no payload for a request stored in ClickHouse: {response.text}"
    assert (body.get("messages"), body.get("response")) == (seed.messages, seed.response), response.text
    _assert_read_only_with_bound_values(rig.clickhouse.reads(mark), "request", seed.request_id)


def test_error_code_filter_is_refused_when_logs_are_read_from_clickhouse(rig: _Rig) -> None:
    response: Final = rig.proxy.request("GET", _URL, params=_dashboard_query(error_code="429"))

    assert response.status_code == 400, (
        f"error_code is not supported against ClickHouse and must be refused: {response.status_code} {response.text}"
    )
    assert "ClickHouse" in response.text, response.text


def test_session_drawer_lists_the_session_stored_only_in_clickhouse(rig: _Rig) -> None:
    seed: Final = _SEEDS[3]
    session_id: Final = f"lit10593-session-{seed.index}"
    mark: Final = rig.clickhouse.mark()

    response: Final = rig.proxy.request("GET", "/spend/logs/session/ui", params={"session_id": session_id})

    assert response.status_code == 200, response.text
    body: Final = _JSON_OBJECT.validate_json(response.content)
    rows: Final = tuple(object_value(row) for row in _JSON.validate_python(body["data"]))
    assert [_shown(row) for row in rows] == [_stored(seed)], (
        f"The session drawer did not list the session's request stored in ClickHouse: {response.text}"
    )
    assert [row.get("session_id") for row in rows] == [session_id], response.text
    assert {name: value for name, value in body.items() if name != "data"} == {
        "total": 1,
        "page": 1,
        "page_size": 50,
        "total_pages": 1,
        "total_is_capped": False,
    }, response.text
    _assert_read_only_with_bound_values(rig.clickhouse.reads(mark), "session", session_id)


def test_logs_page_groups_a_session_stored_in_clickhouse_into_one_row_with_its_totals(rig: _Rig) -> None:
    next_day: Final = {
        "start_date": (_DAY + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"),
        "end_date": (_DAY + timedelta(days=1, hours=23, minutes=59, seconds=59)).strftime("%Y-%m-%d %H:%M:%S"),
        "page_size": "2",
    }
    mark: Final = rig.clickhouse.mark()

    first: Final = _page(rig, **next_day)
    reads: Final = rig.clickhouse.reads(mark)
    assert first.next_session_cursor is not None, first
    second: Final = _page(rig, page="2", session_cursor=first.next_session_cursor, **next_day)

    assert (_request_ids(first.data), first.total, first.has_more) == (
        [_AFTER_CHAT.request_id, _CHAT_OTHER_KEY.request_id],
        3,
        True,
    ), f"The Logs page did not list each session once, newest first: {first}"
    assert (_request_ids(second.data), second.total, second.has_more, second.next_session_cursor) == (
        [_CHAT_LAST.request_id],
        3,
        False,
        None,
    ), f"The two requests of one session under one key were not shown as its newest request: {second}"
    assert {
        name: second.data[0].get(name)
        for name in ("session_id", "session_total_count", "session_total_spend", "session_total_tokens")
    } == {
        "session_id": _CHAT,
        "session_total_count": 2,
        "session_total_spend": _CHAT_FIRST.spend + _CHAT_LAST.spend,
        "session_total_tokens": 30,
    }, second
    assert [row.get("session_total_count") for row in first.data] == [1, 1], (
        f"The same session id under another key was counted into the session: {first}"
    )
    assert [read.settings.get("readonly") for read in reads] == ["1"] * len(reads), reads
    assert not [read.sql for read in reads if _CHAT in read.sql], f"A session id was written into the SQL: {reads}"


def test_search_by_session_id_shows_each_request_with_the_totals_of_its_session(rig: _Rig) -> None:
    third_day: Final = {
        "start_date": (_DAY + timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S"),
        "end_date": (_DAY + timedelta(days=2, hours=23, minutes=59, seconds=59)).strftime("%Y-%m-%d %H:%M:%S"),
    }
    mark: Final = rig.clickhouse.mark()

    response: Final = rig.proxy.request("GET", _URL, params=_dashboard_query(search=_THREAD, **third_day))
    reads: Final = rig.clickhouse.reads(mark)

    assert response.status_code == 200, response.text
    body: Final = _JSON_OBJECT.validate_json(response.content)
    rows: Final = tuple(object_value(row) for row in _JSON.validate_python(body["data"]))
    assert _request_ids(rows) == [seed.request_id for seed in reversed(_THREAD_SEEDS)], (
        f"Searching the Logs page for a session id did not list the session's requests: {response.text}"
    )
    assert [
        (row.get("session_total_count"), row.get("session_total_spend"), row.get("session_models")) for row in rows
    ] == [(3, sum(seed.spend for seed in _THREAD_SEEDS), ["gpt-4o-mini"])] * 3, (
        f"A request found by its session id did not carry its session's totals: {response.text}"
    )
    assert [read.settings.get("readonly") for read in reads] == ["1"] * len(reads), reads
    assert not [read.sql for read in reads if _THREAD in read.sql], f"A session id was written into the SQL: {reads}"


def test_internal_user_is_not_served_clickhouse_rows(rig: _Rig) -> None:
    with rig.proxy.scenario() as scenario:
        key: Final = scenario.key(user_id=scenario.user(user_id=_VIEWER, user_role="internal_user"))
        mark: Final = rig.clickhouse.mark()
        own: Final = _page(rig, key=key)
        reads_for_internal_user: Final = rig.clickhouse.reads(mark)
        _page(rig)

    assert (own.data, own.total) == ((), 0), f"An internal user was served rows outside Postgres: {own}"
    assert reads_for_internal_user == (), reads_for_internal_user
    assert rig.clickhouse.reads(mark) != (), "The admin control request never queried ClickHouse"


def test_request_logged_by_clickhouse_callback_appears_on_logs_page(rig: _Rig) -> None:
    since: Final = datetime.now(UTC)
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(input_cost_per_token=0.001, output_cost_per_token=0.002)
        key: Final = scenario.key(models=[model])
        key_hash: Final = sha256(key.encode()).hexdigest()
        request_id: Final = string_value(rig.proxy.chat(model, key=key)["id"])
        written: Final = eventually(
            lambda: rig.clickhouse.inserted_for(key_hash), lambda rows: len(rows) == 1, seconds=70
        )
        assert written[0]["request_id"] == request_id, written
        assert rig.proxy.rows('SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (request_id,)) == []

        page: Final = _page(
            rig,
            api_key=key_hash,
            start_date=(since - timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S"),
            end_date=(since + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"),
        )

    assert [(row["request_id"], row["api_key"]) for row in page.data] == [(request_id, key_hash)], (
        f"The request written by the clickhouse callback is missing from the Logs page: {page}"
    )
