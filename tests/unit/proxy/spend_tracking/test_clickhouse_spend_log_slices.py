import asyncio
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Final

import pytest

from litellm.proxy._types import ProxyException
from litellm.proxy.spend_tracking import clickhouse_spend_logs
from litellm.proxy.spend_tracking.clickhouse_spend_logs import SpendLogListRequest, list_spend_logs, slices

_MINUTE_MS: Final = 60_000
_DAY_MS: Final = 86_400_000
_END_MS: Final = 1_700_006_400_000
_START_MS: Final = _END_MS - _DAY_MS
_WHOLE: Final = (_START_MS, _END_MS)
_EPOCH: Final = datetime.fromtimestamp(0, tz=timezone.utc)
_START: Final = _EPOCH + timedelta(milliseconds=_START_MS)
_END: Final = _EPOCH + timedelta(milliseconds=_END_MS)
_AFTER_THE_WINDOW: Final = _END + timedelta(days=1)
_WIDTHS: Final = (84_375, 337_500, 1_350_000, 5_400_000, 21_600_000)
_NEWEST: Final = (*((_END_MS - width, _END_MS) for width in _WIDTHS), _WHOLE)
_OLDEST: Final = (*((_START_MS, _START_MS + width) for width in _WIDTHS), _WHOLE)
_Window = tuple[int, int]
_SESSIONS_OF_ONE_REQUEST: Final = {"request_id": "new-1", "group_by_session": True}


def _log(
    request_id: str, start_ms: int, session_id: str = "", api_key: str = "key-1", spend: float = 1.0
) -> Mapping[str, object]:
    return {
        "request_id": request_id,
        "start_ms": start_ms,
        "session_id": session_id,
        "api_key": api_key,
        "spend": spend,
        "status": "success",
    }


def _ms(value: object) -> int:
    assert isinstance(value, int)
    return value


def _window(params: Mapping[str, object]) -> _Window:
    return _ms(params["start_ms"]), _ms(params["end_ms"])


def _pair(log: Mapping[str, object]) -> tuple[str, str]:
    return str(log["session_id"] or log["request_id"]), str(log["api_key"])


def _session(members: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    return {
        **max(members, key=lambda log: (_ms(log["start_ms"]), str(log["request_id"]))),
        "last_activity_ms": max(_ms(log["start_ms"]) for log in members),
        "session_total_count": len(members),
        "session_total_spend": sum(float(str(log["spend"])) for log in members),
    }


def _position(session: Mapping[str, object]) -> tuple[int, str, str]:
    return (_ms(session["last_activity_ms"]), *_pair(session))


@dataclass
class StoredLogs:
    """Answers each read from the logs it holds as the ClickHouse statements do, and records every read's window."""

    logs: Sequence[Mapping[str, object]] = ()
    page_reads: list[_Window] = field(default_factory=list)
    count_reads: list[_Window] = field(default_factory=list)
    session_reads: list[_Window] = field(default_factory=list)
    session_count_reads: list[_Window] = field(default_factory=list)
    picked_reads: list[tuple[_Window, tuple[tuple[str, str], ...]]] = field(default_factory=list)
    vanished: Sequence[tuple[str, str]] = ()
    picked_models: list[str] = field(default_factory=list)

    def _within(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        """The logs inside the window that the ``model`` filter, the one filter this storage honors, keeps."""
        start_ms, end_ms = _window(params)
        return [
            log
            for log in self.logs
            if start_ms <= _ms(log["start_ms"]) <= end_ms and params["model"] in ("", log.get("model"))
        ]

    def _sessions(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        within: Final = self._within(params)
        return [
            _session([log for log in within if _pair(log) == pair]) for pair in sorted({_pair(log) for log in within})
        ]

    async def list_spend_logs(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        self.page_reads.append(_window(params))
        by_id: Final = sorted(self._within(params), key=lambda log: str(log["request_id"]))
        ordered: Final = sorted(by_id, key=lambda log: _ms(log["start_ms"]), reverse=descending)
        return ordered[_ms(params["offset"]) :][: _ms(params["limit"])]

    async def count_spend_logs(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        self.count_reads.append(_window(params))
        return [{"total": str(min(len(self._within(params)), _ms(params["limit"])))}]

    async def list_spend_log_sessions(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        self.session_reads.append(_window(params))
        cursor: Final = (_ms(params["cursor_ms"]), str(params["cursor_session"]), str(params["cursor_api_key"]))
        ordered: Final = sorted(self._sessions(params), key=_position, reverse=descending)
        after: Final = [
            session
            for session in ordered
            if not params["has_cursor"] or (_position(session) < cursor if descending else _position(session) > cursor)
        ]
        return after[_ms(params["offset"]) :][: _ms(params["limit"])]

    async def list_picked_spend_log_sessions(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        sessions, api_keys = params["picked_sessions"], params["picked_api_keys"]
        assert isinstance(sessions, tuple)
        assert isinstance(api_keys, tuple)
        picked: Final = tuple(zip(sessions, api_keys, strict=True))
        self.picked_reads.append((_window(params), picked))
        self.picked_models.append(str(params["model"]))
        return [
            session
            for session in reversed(self._sessions(params))
            if _pair(session) in picked and _pair(session) not in self.vanished
        ]

    async def count_spend_log_sessions(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        self.session_count_reads.append(_window(params))
        return [{"total": str(min(len(self._sessions(params)), _ms(params["limit"])))}]

    async def spend_log_payload(self, params: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
        raise AssertionError(params)


def _request(**overrides: object) -> SpendLogListRequest:
    return SpendLogListRequest(**{"page": 1, "page_size": 3, "count_cap": 5, "start": _START, "end": _END, **overrides})


def _read(stored: StoredLogs, request: SpendLogListRequest, now: datetime = _AFTER_THE_WINDOW) -> Mapping[str, object]:
    return asyncio.run(list_spend_logs(request, storage=stored, now=now))


def _ids(body: Mapping[str, object]) -> Sequence[object]:
    data: Final = body["data"]
    assert isinstance(data, list)
    return [row["request_id"] for row in data]


@pytest.mark.parametrize(
    ("span_ms", "widths"),
    [
        pytest.param(4 * _MINUTE_MS - 1, (), id="under-four-minutes-is-read-at-once"),
        pytest.param(4 * _MINUTE_MS, (_MINUTE_MS,), id="four-minutes-starts-with-its-last-minute"),
        pytest.param(16 * _MINUTE_MS, (_MINUTE_MS, 4 * _MINUTE_MS), id="each-slice-is-four-times-the-one-before"),
        pytest.param(_DAY_MS, _WIDTHS, id="a-day"),
        pytest.param(
            30 * _DAY_MS,
            (158_203, 632_812, 2_531_250, 10_125_000, 40_500_000, 162_000_000, 648_000_000),
            id="thirty-days-grow-seven-times",
        ),
        pytest.param(
            60 * _DAY_MS,
            (316_406, 1_265_625, 5_062_500, 20_250_000, 81_000_000, 324_000_000, 1_296_000_000),
            id="sixty-days-grow-seven-times-too",
        ),
        pytest.param(0, (), id="empty-window"),
        pytest.param(-_DAY_MS, (), id="window-that-ends-before-it-starts"),
    ],
)
def test_window_is_read_in_slices_that_quadruple_up_to_the_whole_window(span_ms: int, widths: Sequence[int]) -> None:
    end_ms: Final = 1_000_000_000 + span_ms
    whole: Final = (1_000_000_000, end_ms)
    assert slices(*whole, end_ms, newest_first=True) == (*((end_ms - width, end_ms) for width in widths), whole)
    assert slices(*whole, end_ms, newest_first=False) == (
        *((1_000_000_000, 1_000_000_000 + width) for width in widths),
        whole,
    )


def test_newest_slices_are_measured_back_from_where_rows_are_expected_and_keep_the_window_end() -> None:
    assert slices(0, 10 * _DAY_MS, 16 * _MINUTE_MS, newest_first=True) == (
        (15 * _MINUTE_MS, 10 * _DAY_MS),
        (12 * _MINUTE_MS, 10 * _DAY_MS),
        (0, 10 * _DAY_MS),
    )


def test_page_the_newest_slice_fills_is_read_from_that_slice_alone() -> None:
    stored: Final = StoredLogs(
        [
            _log("old", _START_MS + 5),
            *(_log(f"new-{index}", _NEWEST[0][0] + index) for index in range(6)),
        ]
    )
    body: Final = _read(stored, _request())
    assert _ids(body) == ["new-5", "new-4", "new-3"]
    assert (body["total"], body["total_is_capped"]) == (5, True)
    assert (stored.page_reads, stored.count_reads) == ([_NEWEST[0]], [_NEWEST[0]])


def test_page_grows_until_a_slice_fills_it_and_the_count_until_it_passes_the_cap() -> None:
    stored: Final = StoredLogs(
        [
            *(_log(f"first-{index}", _END_MS - index) for index in range(2)),
            _log("third", _NEWEST[2][0]),
            *(_log(f"fourth-{index}", _NEWEST[3][0] + index) for index in range(3)),
        ]
    )
    body: Final = _read(stored, _request())
    assert _ids(body) == ["first-0", "first-1", "third"]
    assert (body["total"], body["total_is_capped"]) == (5, True)
    assert (stored.page_reads, stored.count_reads) == (list(_NEWEST[:3]), list(_NEWEST[:4]))


def test_slice_holding_exactly_the_cap_does_not_settle_the_count() -> None:
    stored: Final = StoredLogs([*(_log(f"new-{index}", _END_MS - index) for index in range(5)), _log("old", _START_MS)])
    body: Final = _read(stored, _request())
    assert (body["total"], body["total_is_capped"]) == (5, True)
    assert stored.count_reads == list(_NEWEST)


def test_window_with_too_few_rows_is_read_to_its_start() -> None:
    stored: Final = StoredLogs([_log("only", _START_MS), _log("before", _START_MS - 1), _log("after", _END_MS + 1)])
    body: Final = _read(stored, _request())
    assert _ids(body) == ["only"]
    assert (body["total"], body["total_is_capped"]) == (1, False)
    assert (stored.page_reads, stored.count_reads) == (list(_NEWEST), list(_NEWEST))


def test_oldest_first_page_grows_from_the_start_of_the_window() -> None:
    stored: Final = StoredLogs(
        [_log("a", _START_MS), _log("b", _OLDEST[0][1]), _log("c", _OLDEST[1][1]), _log("d", _END_MS)]
    )
    body: Final = _read(stored, _request(sort_order="asc"))
    assert _ids(body) == ["a", "b", "c"]
    assert (stored.page_reads, stored.count_reads) == (list(_OLDEST[:2]), list(_NEWEST))


def test_later_page_needs_a_slice_that_holds_the_pages_before_it() -> None:
    stored: Final = StoredLogs(
        [*(_log(f"new-{index}", _END_MS - index) for index in range(5)), _log("old", _NEWEST[1][0])]
    )
    assert _ids(_read(stored, _request(page=2))) == ["new-3", "new-4", "old"]
    assert stored.page_reads == list(_NEWEST[:2])


def test_window_ending_in_the_future_is_sliced_back_from_now() -> None:
    now_ms: Final = _START_MS + 16 * _MINUTE_MS
    stored: Final = StoredLogs([*(_log(f"new-{index}", now_ms - index) for index in range(6)), _log("skewed", _END_MS)])
    body: Final = _read(stored, _request(), now=_EPOCH + timedelta(milliseconds=now_ms))
    assert _ids(body) == ["skewed", "new-0", "new-1"]
    assert stored.page_reads == [(now_ms - _MINUTE_MS, _END_MS)]


@pytest.mark.parametrize("grouped", [False, True], ids=["requests", "sessions"])
@pytest.mark.parametrize("overrides", [{}, {"search": "needle"}, {"team_id": "team-1"}, {"user_id": "user-1"}])
def test_filtered_page_is_read_in_slices(grouped: bool, overrides: Mapping[str, object]) -> None:
    stored: Final = StoredLogs([_log(f"new-{index}", _END_MS - index) for index in range(9)])
    _read(stored, _request(group_by_session=grouped, **overrides))
    assert stored.page_reads + stored.session_reads == [_NEWEST[0]]
    assert stored.count_reads + stored.session_count_reads == [_NEWEST[0]]


def test_sessions_of_a_window_ending_in_the_future_are_sliced_back_from_now() -> None:
    now_ms: Final = _START_MS + 16 * _MINUTE_MS
    stored: Final = StoredLogs([_log(f"new-{index}", now_ms - index) for index in range(6)])
    body: Final = _read(stored, _request(group_by_session=True), now=_EPOCH + timedelta(milliseconds=now_ms))
    assert _ids(body) == ["new-0", "new-1", "new-2"]
    assert stored.session_reads == [(now_ms - _MINUTE_MS, _END_MS)]
    assert stored.session_count_reads == [(now_ms - _MINUTE_MS, _END_MS)]


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"sort_by": "spend"}, id="another-sort"),
        pytest.param({"sort_by": "spend", "group_by_session": True}, id="sessions-in-another-sort"),
        pytest.param({"sort_order": "asc", "group_by_session": True}, id="sessions-oldest-first"),
    ],
)
def test_page_out_of_newest_first_order_reads_the_whole_window_and_its_count_is_still_sliced(
    overrides: Mapping[str, object],
) -> None:
    stored: Final = StoredLogs([_log(f"new-{index}", _END_MS - index, spend=float(index)) for index in range(9)])
    body: Final = _read(stored, _request(**overrides))
    assert body["total_is_capped"] is True
    assert stored.page_reads + stored.session_reads == [_WHOLE]
    assert stored.count_reads + stored.session_count_reads == [_NEWEST[0]]
    assert stored.picked_reads == []


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"request_id": "new-1"}, id="one-request"),
        pytest.param({"search": "new-1", "search_all_time": True}, id="search-at-any-time"),
        pytest.param({"session_id": "chat", "session_exact": True}, id="one-session"),
        pytest.param({"status_filter": "success", "group_by_session": True}, id="sessions-by-outcome"),
        pytest.param(_SESSIONS_OF_ONE_REQUEST, id="sessions-of-one-request"),
    ],
)
def test_read_no_slice_can_settle_is_one_statement_each_for_page_and_count(overrides: Mapping[str, object]) -> None:
    stored: Final = StoredLogs([_log(f"new-{index}", _END_MS - index, "chat") for index in range(9)])
    _read(stored, _request(**overrides))
    assert stored.page_reads + stored.session_reads == [_WHOLE]
    assert stored.count_reads + stored.session_count_reads == [_WHOLE]
    assert [window for window, _ in stored.picked_reads] == [_WHOLE] * (overrides == _SESSIONS_OF_ONE_REQUEST)


def test_read_without_a_window_is_not_sliced() -> None:
    stored: Final = StoredLogs([_log(f"new-{index}", _END_MS - index) for index in range(9)])
    body: Final = _read(stored, _request(start=None, end=None), now=_END)
    assert _ids(body) == ["new-0", "new-1", "new-2"]
    assert (stored.page_reads, stored.count_reads) == ([(0, _END_MS + _DAY_MS)], [(0, _END_MS + _DAY_MS)])


def test_sessions_picked_from_a_slice_are_totalled_over_the_whole_window() -> None:
    stored: Final = StoredLogs(
        [
            _log("chat-old", _START_MS, "chat", spend=2.0),
            _log("chat-new", _END_MS - 1, "chat", spend=0.5),
            _log("lone", _END_MS - 2),
            _log("other-key", _END_MS - 3, "chat", "key-2"),
            _log("agent", _END_MS - 4, "agent"),
            _log("older", _NEWEST[1][0], "older"),
        ]
    )
    body: Final = _read(stored, _request(group_by_session=True))
    data: Final = body["data"]
    assert isinstance(data, list)
    assert _ids(body) == ["chat-new", "lone", "other-key"]
    assert (data[0]["session_total_count"], data[0]["session_total_spend"]) == (2, 2.5)
    assert (body["has_more"], body["next_session_cursor"]) == (True, f"{_END_MS - 3}|key-2|chat")
    assert stored.session_reads == [_NEWEST[0]]
    assert stored.picked_reads == [
        (_WHOLE, (("chat", "key-1"), ("lone", "key-1"), ("chat", "key-2"), ("agent", "key-1")))
    ]


def test_slice_holding_exactly_a_page_of_sessions_does_not_settle_the_page() -> None:
    stored: Final = StoredLogs([*(_log(f"new-{index}", _END_MS - index) for index in range(3)), _log("old", _START_MS)])
    body: Final = _read(stored, _request(group_by_session=True))
    assert (_ids(body), body["has_more"]) == (["new-0", "new-1", "new-2"], True)
    assert stored.session_reads == list(_NEWEST)
    assert stored.picked_reads == []


def test_sessions_the_whole_window_was_read_for_are_not_read_again() -> None:
    stored: Final = StoredLogs([_log("a", _END_MS, "chat"), _log("b", _START_MS, "chat")])
    body: Final = _read(stored, _request(group_by_session=True))
    data: Final = body["data"]
    assert isinstance(data, list)
    assert (_ids(body), data[0]["session_total_count"], body["has_more"]) == (["a"], 2, False)
    assert (stored.session_reads, stored.session_count_reads) == (list(_NEWEST), list(_NEWEST))
    assert stored.picked_reads == []


def test_session_count_settles_on_the_first_slice_past_the_cap() -> None:
    stored: Final = StoredLogs([_log(f"new-{index}", _NEWEST[1][0] + index) for index in range(6)])
    body: Final = _read(stored, _request(group_by_session=True))
    assert (body["total"], body["total_is_capped"]) == (5, True)
    assert stored.session_count_reads == list(_NEWEST[:2])


def test_cursor_page_is_sliced_back_from_the_cursor_to_the_window_end() -> None:
    cursor_ms: Final = _START_MS + 16 * _MINUTE_MS
    stored: Final = StoredLogs(
        [
            _log("shown-before", _END_MS, "shown"),
            _log("shown-before-old", cursor_ms - 5, "shown"),
            _log("at-cursor", cursor_ms, "cursor"),
            *(_log(f"next-{index}", cursor_ms - 1 - index) for index in range(4)),
        ]
    )
    body: Final = _read(stored, _request(group_by_session=True, session_cursor=f"{cursor_ms}|key-1|cursor"))
    assert _ids(body) == ["next-0", "next-1", "next-2"]
    assert stored.session_reads == [(cursor_ms - _MINUTE_MS, _END_MS)]
    assert [window for window, _ in stored.picked_reads] == [_WHOLE]


def test_cursor_past_the_window_end_is_sliced_back_from_the_window_end() -> None:
    stored: Final = StoredLogs([_log(f"new-{index}", _END_MS - index) for index in range(6)])
    body: Final = _read(stored, _request(group_by_session=True, session_cursor=f"{_END_MS + 5}|key-1|zzz"))
    assert _ids(body) == ["new-0", "new-1", "new-2"]
    assert stored.session_reads == [_NEWEST[0]]


def test_picked_session_that_is_gone_when_read_whole_is_left_out() -> None:
    stored: Final = StoredLogs(
        [_log(f"new-{index}", _END_MS - index) for index in range(4)], vanished=[("new-1", "key-1")]
    )
    assert _ids(_read(stored, _request(group_by_session=True))) == ["new-0", "new-2", "new-3"]


def _chat() -> StoredLogs:
    """A session of three requests inside the window and one before it, one of them from ``gpt``."""
    return StoredLogs(
        [
            {**_log("chat-before", _START_MS - 1, "chat"), "model": "gpt"},
            {**_log("chat-1", _END_MS - 3, "chat", spend=0.5), "model": "gpt"},
            {**_log("chat-2", _END_MS - 2, "chat"), "model": "claude"},
            {**_log("chat-3", _END_MS - 1, "chat"), "model": "claude"},
            {**_log("lone", _END_MS - 4), "model": "gpt"},
        ]
    )


def test_filter_that_keeps_one_request_of_a_session_still_counts_the_session_inside_the_window() -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(group_by_session=True, model="gpt"))
    data: Final = body["data"]
    assert isinstance(data, list)
    assert [(row["request_id"], row["session_total_count"], row.get("session_total_spend")) for row in data] == [
        ("chat-1", 3, 0.5),
        ("lone", 1, None),
    ]
    assert stored.picked_reads == [(_WHOLE, (("chat", "key-1"),))]
    assert stored.picked_models == [""]


@pytest.mark.parametrize(
    "overrides",
    [{}, {"status_filter": "success"}, {"sort_by": "spend"}, {"span_call_types": {"agent": ("asend_message",)}}],
)
def test_sessions_no_request_filter_narrows_are_not_counted_again(overrides: Mapping[str, object]) -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(group_by_session=True, page_size=10, **overrides))
    data: Final = body["data"]
    assert isinstance(data, list)
    assert [row["session_total_count"] for row in data] == [3, 1]
    assert stored.picked_reads == []


def test_filtered_page_of_requests_without_sessions_is_not_counted_again() -> None:
    stored: Final = StoredLogs([{**_log("lone", _END_MS - 4), "model": "gpt"}])
    assert _ids(_read(stored, _request(group_by_session=True, model="gpt"))) == ["lone"]
    assert stored.picked_reads == []


def test_filtered_session_gone_when_counted_keeps_the_count_of_its_filtered_requests() -> None:
    stored: Final = StoredLogs(_chat().logs, vanished=[("chat", "key-1")])
    body: Final = _read(stored, _request(group_by_session=True, model="gpt"))
    data: Final = body["data"]
    assert isinstance(data, list)
    assert [row["session_total_count"] for row in data] == [1, 1]


def _counts_and_spend(body: Mapping[str, object]) -> Sequence[tuple[object, object, object]]:
    data: Final = body["data"]
    assert isinstance(data, list)
    return [(row["request_id"], row["session_total_count"], row.get("session_total_spend")) for row in data]


def test_page_of_requests_shows_each_request_with_the_totals_of_its_session_inside_the_window() -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(session_totals=True, page_size=10, model="claude", status_filter="success"))
    assert _counts_and_spend(body) == [("chat-3", 3, 2.5), ("chat-2", 3, 2.5)]
    assert stored.picked_reads == [(_WHOLE, (("chat", "key-1"),))]
    assert stored.picked_models == [""]


def test_request_without_a_session_on_a_page_of_requests_counts_as_one_with_no_totals() -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(session_totals=True, page_size=10))
    assert _counts_and_spend(body)[-1] == ("lone", 1, None)
    assert [pairs for _, pairs in stored.picked_reads] == [(("chat", "key-1"),)]


def test_search_that_reads_any_time_totals_the_sessions_of_its_requests_over_all_time() -> None:
    stored: Final = _chat()
    body: Final = _read(
        stored, _request(session_totals=True, page_size=10, search="chat", search_all_time=True), now=_END
    )
    assert _counts_and_spend(body)[0] == ("chat-3", 4, 3.5)
    assert [window for window, _ in stored.picked_reads] == [(0, _END_MS + _DAY_MS)]


def test_search_inside_the_window_totals_sessions_inside_the_window() -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(session_totals=True, page_size=10, search="chat"))
    assert _counts_and_spend(body)[0] == ("chat-3", 3, 2.5)
    assert [window for window, _ in stored.picked_reads] == [_WHOLE]


def test_page_of_requests_not_asked_for_session_totals_is_one_read() -> None:
    stored: Final = _chat()
    body: Final = _read(stored, _request(page_size=10))
    assert _counts_and_spend(body)[0] == ("chat-3", 1, None)
    assert stored.picked_reads == []


def test_page_of_requests_without_sessions_reads_no_session_totals() -> None:
    stored: Final = StoredLogs([_log("lone", _END_MS - 4)])
    assert _counts_and_spend(_read(stored, _request(session_totals=True))) == [("lone", 1, None)]
    assert stored.picked_reads == []


def test_request_whose_session_is_gone_when_totalled_counts_as_one() -> None:
    stored: Final = StoredLogs(_chat().logs, vanished=[("chat", "key-1")])
    body: Final = _read(stored, _request(session_totals=True, page_size=10))
    assert _counts_and_spend(body)[0] == ("chat-3", 1, None)


@dataclass
class NeverAnswers(StoredLogs):
    async def list_spend_logs(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        await asyncio.Event().wait()
        return await super().list_spend_logs(params, descending=descending)

    async def list_spend_log_sessions(
        self, params: Mapping[str, object], *, descending: bool
    ) -> Sequence[Mapping[str, object]]:
        await asyncio.Event().wait()
        return await super().list_spend_log_sessions(params, descending=descending)


@pytest.mark.parametrize("grouped", [False, True])
def test_read_that_outlasts_its_budget_is_a_503(monkeypatch: pytest.MonkeyPatch, grouped: bool) -> None:
    monkeypatch.setattr(clickhouse_spend_logs, "_READ_BUDGET_SECONDS", 0.01)
    with pytest.raises(ProxyException) as raised:
        _read(NeverAnswers(), _request(group_by_session=grouped))
    assert raised.value.code == "503"


def _moment(rng: random.Random) -> int:
    edge: Final = rng.choice((*(start for start, _ in _NEWEST), *(end for _, end in _OLDEST)))
    return rng.choice(
        (
            edge + rng.choice((-1, 0, 1)),
            _END_MS - rng.randrange(3 * _MINUTE_MS),
            _START_MS + rng.randrange(3 * _MINUTE_MS),
            rng.randrange(_START_MS - _MINUTE_MS, _END_MS + _MINUTE_MS),
        )
    )


def _random_logs(rng: random.Random) -> Sequence[Mapping[str, object]]:
    size: Final = rng.choice((0, 2, 9, 40, 120))
    sessions: Final = ("", "", *(f"session-{index}" for index in range(1 + size // 6)))
    return [
        _log(
            f"req-{index}",
            _moment(rng),
            rng.choice(sessions),
            rng.choice(("key-1", "key-2")),
            float(rng.randrange(8)),
        )
        for index in range(size)
    ]


def _pages(stored: StoredLogs, request: SpendLogListRequest, limit: int = 60) -> Sequence[Mapping[str, object]]:
    """The request's page and, where it names a next page, every page after it."""
    body: Final = _read(stored, request)
    following: Final = body.get("next_session_cursor")
    if not isinstance(following, str) or limit == 1:
        return [body]
    return [body, *_pages(stored, _request_after(request, following), limit - 1)]


def _request_after(request: SpendLogListRequest, cursor: str) -> SpendLogListRequest:
    return SpendLogListRequest(
        **{name: getattr(request, name) for name in SpendLogListRequest.__slots__ if name != "session_cursor"},
        session_cursor=cursor,
    )


@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("sort_order", ["desc", "asc"])
@pytest.mark.parametrize("grouped", [False, True], ids=["requests", "sessions"])
def test_sliced_read_is_the_whole_window_read(
    monkeypatch: pytest.MonkeyPatch, seed: int, sort_order: str, grouped: bool
) -> None:
    rng: Final = random.Random(seed)
    logs: Final = _random_logs(rng)
    request: Final = _request(
        page=rng.choice((1, 1, 2, 4)),
        page_size=rng.choice((1, 3, 10)),
        count_cap=rng.choice((3, 20, 1000)),
        sort_order=sort_order,
        group_by_session=grouped,
    )
    sliced: Final = StoredLogs(logs)
    in_slices: Final = _pages(sliced, request)
    monkeypatch.setattr(clickhouse_spend_logs, "_FIRST_SLICE_MS", 2 * _DAY_MS)
    at_once: Final = StoredLogs(logs)
    assert in_slices == _pages(at_once, request)
    assert set(at_once.page_reads + at_once.count_reads + at_once.session_reads) == {_WHOLE}
    assert at_once.picked_reads == []
