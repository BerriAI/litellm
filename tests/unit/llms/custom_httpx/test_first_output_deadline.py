import concurrent.futures
import contextlib
import functools
import gc
import queue
import select
import socket
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Final, TypeAlias

import h2.config
import h2.connection
import h2.errors
import h2.events
import h2.settings
import httpcore2 as httpcore
import httpx2 as httpx
import pytest
from pydantic import TypeAdapter

from litellm.llms.custom_httpx.first_output_deadline import (
    FirstOutputDue,
    call_due_by,
    first_output_deadline_hooks,
    first_output_miss_or,
    outside_first_output_deadline,
)
from litellm.llms.custom_httpx.http2_graceful_goaway import drain_http2_connections_on_graceful_goaway

_CALLERS_TIMEOUTS: Final = httpx.Timeout(connect=5, read=None, write=2000, pool=None)
_FAR_OFF: Final = 1000.0
_TIMEOUTS: Final = TypeAdapter(dict[str, float | None])

_Timeouts: TypeAlias = dict[str, float | None]


class _Missed(Exception):
    pass


def _due(at: float) -> FirstOutputDue:
    return FirstOutputDue(seconds=at - time.monotonic(), missed=_Missed)


def _timeouts_of(request: httpx.Request) -> _Timeouts:
    timeouts: Final[object] = request.extensions.get("timeout")
    return _TIMEOUTS.validate_python(timeouts)


def _send_and_read(seen: "queue.SimpleQueue[_Timeouts]") -> Callable[[], None]:
    def body(request: httpx.Request) -> Iterator[bytes]:
        seen.put(_timeouts_of(request))
        yield b"answer"

    def answer(request: httpx.Request) -> httpx.Response:
        seen.put(_timeouts_of(request))
        return httpx.Response(200, content=body(request))

    client: Final = httpx.Client(
        transport=httpx.MockTransport(answer), timeout=_CALLERS_TIMEOUTS, event_hooks=first_output_deadline_hooks()
    )

    def send_and_read() -> None:
        with client.stream("POST", "http://provider.test/v1/chat/completions") as response:
            _ = response.read()

    return send_and_read


def _timeouts_in_effect(due_at: float | None) -> tuple[_Timeouts, _Timeouts]:
    seen: Final = queue.SimpleQueue[_Timeouts]()
    send_and_read: Final = _send_and_read(seen)
    if due_at is None:
        send_and_read()
    else:
        call_due_by(_due(due_at), send_and_read)
    return seen.get_nowait(), seen.get_nowait()


def test_a_request_sent_before_its_first_output_deadline_waits_for_its_headers_no_longer_than_the_time_left() -> None:
    sent, _ = _timeouts_in_effect(time.monotonic() + _FAR_OFF)
    time_left: Final = sent["read"]
    assert time_left is not None and 0 < time_left <= _FAR_OFF
    assert sent == {"connect": 5, "read": time_left, "write": time_left, "pool": time_left}


@pytest.mark.parametrize("seconds", (1e10, 1e300))
def test_a_request_under_a_first_output_deadline_too_long_for_a_socket_wait_keeps_the_callers_unbounded_waits(
    seconds: float,
) -> None:
    sent, _ = _timeouts_in_effect(time.monotonic() + seconds)
    assert sent == _CALLERS_TIMEOUTS.as_dict()


def test_a_request_sent_before_its_first_output_deadline_reads_its_body_under_the_callers_own_timeouts() -> None:
    _, body_read = _timeouts_in_effect(time.monotonic() + _FAR_OFF)
    assert body_read == _CALLERS_TIMEOUTS.as_dict()


def test_a_request_outside_any_first_output_deadline_keeps_the_callers_own_timeouts() -> None:
    assert _timeouts_in_effect(None) == (_CALLERS_TIMEOUTS.as_dict(), _CALLERS_TIMEOUTS.as_dict())


def test_a_request_made_after_its_first_output_deadline_times_out_without_being_sent() -> None:
    seen: Final = queue.SimpleQueue[_Timeouts]()
    with pytest.raises(httpx.TimeoutException):
        call_due_by(_due(time.monotonic() - 1), _send_and_read(seen))
    assert seen.empty()


def test_a_first_output_deadline_stops_applying_once_the_call_it_bounds_returns() -> None:
    assert call_due_by(_due(time.monotonic() - 1), lambda: "answered") == "answered"
    assert _timeouts_in_effect(None) == (_CALLERS_TIMEOUTS.as_dict(), _CALLERS_TIMEOUTS.as_dict())


def test_a_failure_callback_sending_a_request_after_its_calls_first_output_deadline_sends_it_with_its_own_timeouts() -> (
    None
):
    seen: Final = queue.SimpleQueue[_Timeouts]()
    send_and_read: Final = _send_and_read(seen)

    def logged_by_a_callback() -> None:
        with outside_first_output_deadline():
            send_and_read()

    call_due_by(_due(time.monotonic() - 1), logged_by_a_callback)
    assert (seen.get_nowait(), seen.get_nowait()) == (_CALLERS_TIMEOUTS.as_dict(), _CALLERS_TIMEOUTS.as_dict())


@pytest.mark.parametrize(
    "due_at, missed",
    ((time.monotonic() - 1, True), (time.monotonic() + _FAR_OFF, False), (None, False)),
    ids=("after-the-deadline", "before-the-deadline", "outside-any-deadline"),
)
def test_a_call_failing_after_its_first_output_deadline_fails_with_the_deadlines_miss(
    due_at: float | None, missed: bool
) -> None:
    error: Final = RuntimeError("read timed out")

    def fail() -> Exception:
        return first_output_miss_or(error)

    reported: Final = fail() if due_at is None else call_due_by(_due(due_at), fail)
    assert isinstance(reported, _Missed) is missed
    assert (reported is error) is not missed


class _SocketBody(httpx.SyncByteStream):
    def __init__(self, connection: socket.socket) -> None:
        self._connection: Final = connection

    def __iter__(self) -> Iterator[bytes]:
        while chunk := self._connection.recv(65536):
            yield chunk


class _SocketStream(httpcore.NetworkStream):
    def __init__(self, connection: socket.socket) -> None:
        self._connection: Final = connection

    def get_extra_info(self, info: str) -> object:
        return self._connection if info == "socket" else None


def _client_over(connection: socket.socket) -> httpx.Client:
    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, stream=_SocketBody(connection), extensions={"network_stream": _SocketStream(connection)}
        )

    return httpx.Client(transport=httpx.MockTransport(answer), event_hooks=first_output_deadline_hooks())


def _peer_saw_the_connection_end(upstream: socket.socket) -> bool:
    readable, _, _ = select.select([upstream], [], [], 0)
    return bool(readable) and upstream.recv(1) == b""


@pytest.mark.parametrize("first_output_arrived", (False, True), ids=("cut-before-first-output", "first-output-arrived"))
def test_a_cut_shuts_down_the_connections_its_call_opened_until_its_first_output_arrives(
    first_output_arrived: bool,
) -> None:
    upstream, connection = socket.socketpair()
    due: Final = _due(time.monotonic() + _FAR_OFF)
    with upstream, connection, _client_over(connection) as client:
        response: Final = call_due_by(
            due, lambda: client.send(client.build_request("POST", "http://provider.test/stream"), stream=True)
        )
        if first_output_arrived:
            due.settle()
        due.cut()

        assert _peer_saw_the_connection_end(upstream) is not first_output_arrived
        response.close()


def _send_over(client: httpx.Client) -> httpx.Response:
    return client.send(client.build_request("POST", "http://provider.test/stream"), stream=True)


def test_a_cut_shuts_down_every_connection_its_call_left_open() -> None:
    first_upstream, first_connection = socket.socketpair()
    second_upstream, second_connection = socket.socketpair()
    due: Final = _due(time.monotonic() + _FAR_OFF)
    with (
        first_upstream,
        first_connection,
        second_upstream,
        second_connection,
        _client_over(first_connection) as first_client,
        _client_over(second_connection) as second_client,
    ):
        responses: Final = call_due_by(due, lambda: (_send_over(first_client), _send_over(second_client)))
        due.cut()

        assert (_peer_saw_the_connection_end(first_upstream), _peer_saw_the_connection_end(second_upstream)) == (
            True,
            True,
        )
        for response in responses:
            response.close()


def test_a_cut_wakes_a_read_left_waiting_on_a_silent_connection() -> None:
    upstream, connection = socket.socketpair()
    due: Final = _due(time.monotonic() + _FAR_OFF)
    with upstream, connection, _client_over(connection) as client:
        response: Final = call_due_by(due, lambda: _send_over(client))
        waiting_read: Final = threading.Thread(target=response.read, daemon=True)
        waiting_read.start()
        due.cut()
        waiting_read.join(timeout=5)

        assert not waiting_read.is_alive()


@pytest.mark.parametrize("released_by", ("settle", "cut", "close", "settled-before-it-opened"))
def test_a_first_output_deadline_holds_no_response_once_its_call_settles_or_the_response_closes(
    released_by: str,
) -> None:
    upstream, connection = socket.socketpair()
    due: Final = _due(time.monotonic() + _FAR_OFF)
    with upstream, connection, _client_over(connection) as client:

        def opened() -> "weakref.ref[httpx.Response]":
            response: Final = client.send(client.build_request("POST", "http://provider.test/stream"), stream=True)
            if released_by == "close":
                response.close()
            return weakref.ref(response)

        if released_by == "settled-before-it-opened":
            due.settle()
        held: Final = call_due_by(due, opened)
        match released_by:
            case "settle":
                due.settle()
            case "cut":
                due.cut()
            case "close":
                _ = call_due_by(due, opened)
            case _:
                pass
        _ = gc.collect()

        assert held() is None


_PROVIDER_URL: Final = "http://provider.test/stream"


class _Http2Peer:
    def __init__(
        self,
        listener: socket.socket,
        on_request: Callable[[], None],
        *,
        max_streams: int = 100,
        holding_headers_of: frozenset[int] = frozenset(),
        answering_at_once: bytes | None = None,
    ) -> None:
        self._h2: Final = h2.connection.H2Connection(h2.config.H2Configuration(client_side=False))
        self._h2.local_settings = h2.settings.Settings(
            client=False, initial_values={h2.settings.SettingCodes.MAX_CONCURRENT_STREAMS: max_streams}
        )
        self._guard: Final = threading.Lock()
        self._connection: Final = concurrent.futures.Future[socket.socket]()
        self._on_request: Final = on_request
        self._holding_headers_of: Final = holding_headers_of
        self._answering_at_once: Final = answering_at_once
        self.requests: Final = queue.SimpleQueue[int]()
        self.resets: Final = queue.SimpleQueue[tuple[int, int]]()
        self.bodies: Final = queue.SimpleQueue[tuple[int, bytes]]()
        threading.Thread(target=self._serve, args=(listener,), daemon=True).start()

    def answer(self, stream_id: int, body: bytes) -> None:
        held: Final = stream_id in self._holding_headers_of

        def respond() -> None:
            if held:
                self._h2.send_headers(stream_id, ((":status", "200"),))
            self._h2.send_data(stream_id, body, end_stream=True)

        with contextlib.suppress(OSError):
            self._send(respond)

    def hang_up(self) -> None:
        self._connection.result(timeout=5).shutdown(socket.SHUT_RDWR)

    def _send(self, change: Callable[[], None]) -> None:
        with self._guard:
            change()
            self._connection.result(timeout=5).sendall(self._h2.data_to_send())

    def _serve(self, listener: socket.socket) -> None:
        connection = listener.accept()[0]
        self._connection.set_result(connection)
        self._send(self._h2.initiate_connection)
        with connection, contextlib.suppress(OSError):
            while data := connection.recv(65536):
                with self._guard:
                    events = self._h2.receive_data(data)  # rebind-ok: one batch of frames per read
                for event in events:
                    if isinstance(event, h2.events.DataReceived):
                        self.bodies.put((event.stream_id, event.data))
                    if isinstance(event, h2.events.StreamEnded):
                        self._headers_for(event.stream_id)
                    if isinstance(event, h2.events.StreamReset):
                        self.resets.put((event.stream_id, event.error_code))
                self._send(lambda: None)

    def _headers_for(self, stream_id: int) -> None:
        self._on_request()
        self.requests.put(stream_id)
        if stream_id in self._holding_headers_of:
            return
        answer: Final = self._answering_at_once

        def respond() -> None:
            self._h2.send_headers(stream_id, ((":status", "200"),))
            if answer is not None:
                self._h2.send_data(stream_id, answer, end_stream=True)

        self._send(respond)


def _serve_http11(listener: socket.socket, on_request: Callable[[], None]) -> None:
    def serve() -> None:
        connection = listener.accept()[0]
        with connection:
            _ = connection.recv(65536)
            on_request()
            connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nanswer")

    threading.Thread(target=serve, daemon=True).start()


def _listening(path: Path) -> socket.socket:
    listener: Final = socket.socket(socket.AF_UNIX)
    listener.bind(str(path))
    listener.listen()
    return listener


def _client_at(
    path: Path, *, http2: bool, later_request_hooks: tuple[Callable[[httpx.Request], None], ...] = ()
) -> httpx.Client:
    if http2:
        drain_http2_connections_on_graceful_goaway()
    hooks: Final = first_output_deadline_hooks()
    return httpx.Client(
        transport=httpx.HTTPTransport(uds=str(path), http1=not http2, http2=http2),
        timeout=_CALLERS_TIMEOUTS,
        event_hooks={"request": [*hooks["request"], *later_request_hooks], "response": hooks["response"]},
    )


@pytest.mark.parametrize("http2", (True, False), ids=("http2", "http1.1"))
def test_a_header_wait_under_a_first_output_deadline_caps_only_a_connection_no_other_stream_shares(
    socket_dir: Path, http2: bool
) -> None:
    path: Final = socket_dir / "provider.sock"
    seen: Final = queue.SimpleQueue[_Timeouts]()
    with _listening(path) as listener, _client_at(path, http2=http2) as client:
        request: Final = client.build_request("GET", _PROVIDER_URL)

        def record_the_wait() -> None:
            seen.put(_timeouts_of(request))

        if http2:
            _ = _Http2Peer(listener, record_the_wait)
        else:
            _serve_http11(listener, record_the_wait)
        call_due_by(_due(time.monotonic() + _FAR_OFF), lambda: client.send(request, stream=True)).close()

    waited_under: Final = seen.get_nowait()
    assert (waited_under == _CALLERS_TIMEOUTS.as_dict()) is http2
    assert (waited_under["read"] is None) is http2


def test_a_cut_leaves_the_other_streams_on_its_http2_connection_whole(socket_dir: Path) -> None:
    path: Final = socket_dir / "provider.sock"
    with _listening(path) as listener, _client_at(path, http2=True) as client:
        peer: Final = _Http2Peer(listener, lambda: None)
        due: Final = _due(time.monotonic() + _FAR_OFF)
        cut: Final = call_due_by(due, lambda: client.send(client.build_request("GET", _PROVIDER_URL), stream=True))
        other: Final = client.send(client.build_request("GET", _PROVIDER_URL), stream=True)
        _, other_stream_id = peer.requests.get(timeout=5), peer.requests.get(timeout=5)
        due.cut()
        peer.answer(other_stream_id, b"whole answer")

        assert other.read() == b"whole answer"
        assert other.extensions["network_stream"] is cut.extensions["network_stream"]
        cut.close()


def _serve_two_answers_on_one_connection(listener: socket.socket, finish_second: threading.Event) -> None:
    def serve() -> None:
        connection = listener.accept()[0]
        with connection:
            _ = connection.recv(65536)
            connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nimage")
            _ = connection.recv(65536)
            connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 12\r\n\r\nwhole ")
            _ = finish_second.wait(5)
            connection.sendall(b"answer")

    threading.Thread(target=serve, daemon=True).start()


def test_a_cut_leaves_whole_a_request_reusing_a_connection_its_call_already_handed_back(socket_dir: Path) -> None:
    path: Final = socket_dir / "provider.sock"
    finish_other: Final = threading.Event()
    with (
        _listening(path) as listener,
        httpx.Client(
            transport=httpx.HTTPTransport(uds=str(path)), timeout=5, event_hooks=first_output_deadline_hooks()
        ) as client,
    ):
        _serve_two_answers_on_one_connection(listener, finish_other)
        due: Final = _due(time.monotonic() + _FAR_OFF)
        handed_back: Final = call_due_by(due, lambda: client.get(_PROVIDER_URL))
        other: Final = client.send(client.build_request("GET", _PROVIDER_URL), stream=True)
        due.cut()
        finish_other.set()

        assert other.read() == b"whole answer"
        assert other.extensions["network_stream"] is handed_back.extensions["network_stream"]


def test_a_request_left_waiting_for_a_stream_on_a_full_http2_connection_past_its_first_output_deadline_is_never_sent(
    socket_dir: Path,
) -> None:
    path: Final = socket_dir / "provider.sock"
    with _listening(path) as listener, _client_at(path, http2=True) as client:
        peer: Final = _Http2Peer(listener, lambda: None, max_streams=1)
        holding: Final = client.send(client.build_request("GET", _PROVIDER_URL), stream=True)
        holding_stream_id: Final = peer.requests.get(timeout=5)
        due: Final = _due(time.monotonic() + 0.2)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            queued: Final = pool.submit(
                call_due_by, due, lambda: client.send(client.build_request("GET", _PROVIDER_URL), stream=True)
            )
            _ = threading.Event().wait(due.at - time.monotonic() + 0.1)
            peer.answer(holding_stream_id, b"held answer")
            held_answer: Final = holding.read()
            holding.close()
            missed: Final = queued.exception(timeout=5)
        assert isinstance(missed, httpx.TimeoutException), "the request queued past its deadline was sent"
        after: Final = client.send(client.build_request("GET", _PROVIDER_URL), stream=True)
        after_stream_id: Final = peer.requests.get(timeout=5)
        peer.answer(after_stream_id, b"later answer")

        assert held_answer == b"held answer"
        assert after.read() == b"later answer"
        assert after_stream_id == holding_stream_id + 2, "the request queued past its deadline reached the provider"
        assert after.extensions["network_stream"] is holding.extensions["network_stream"]


def _drained(arrivals: "queue.SimpleQueue[tuple[int, bytes]]") -> tuple[tuple[int, bytes], ...]:
    return tuple(arrivals.get_nowait() for _ in range(arrivals.qsize()))


def _reset_within(peer: _Http2Peer, seconds: float) -> tuple[int, int] | None:
    try:
        return peer.resets.get(timeout=seconds)
    except queue.Empty:
        return None


def _held_after(held_event: str, hold: Callable[[], None]) -> Callable[[httpx.Request], None]:
    def hold_after_the_event(request: httpx.Request) -> None:
        checked: Final[object] = request.extensions.get("trace")
        if not callable(checked):
            return

        def trace(event: str, info: Mapping[str, object]) -> None:
            _ = checked(event, info)
            if event == held_event:
                hold()

        request.extensions["trace"] = trace  # rebind-ok: an httpx request hook works by editing its request

    return hold_after_the_event


def _headers_written_after(hold: Callable[[], None]) -> Callable[[httpx.Request], None]:
    return _held_after("http2.send_request_headers.started", hold)


def _past_the_deadline_of(due: FirstOutputDue) -> Callable[[], None]:
    def wait() -> None:
        _ = threading.Event().wait(due.at - time.monotonic() + 0.1)

    return wait


def _bytes_received_on_one_connection(listener: socket.socket) -> "concurrent.futures.Future[object]":
    def receive() -> bytes:
        connection, _ = listener.accept()
        with connection:
            chunks: Final = iter(functools.partial(connection.recv, 65536), b"")
            return b"".join(chunks)

    return _on_a_daemon_thread(receive)


def test_a_request_whose_http11_connection_opens_after_its_first_output_deadline_is_never_sent(
    socket_dir: Path,
) -> None:
    path: Final = socket_dir / "provider.sock"
    due: Final = _due(time.monotonic() + 0.5)
    late_connection: Final = _held_after("connection.connect_unix_socket.complete", _past_the_deadline_of(due))
    with _listening(path) as listener, _client_at(path, http2=False, later_request_hooks=(late_connection,)) as client:
        received: Final = _bytes_received_on_one_connection(listener)
        with pytest.raises(httpx.TimeoutException):
            _ = call_due_by(due, lambda: client.post(_PROVIDER_URL, content=b"the prompt"))
        sent: Final = received.result(timeout=5)

    assert sent == b"", "the request whose connection opened after its deadline was sent"


def test_a_request_whose_http2_headers_go_out_after_its_first_output_deadline_resets_its_stream_before_its_body(
    socket_dir: Path,
) -> None:
    path: Final = socket_dir / "provider.sock"
    due: Final = _due(time.monotonic() + 0.5)
    late_write: Final = _headers_written_after(_past_the_deadline_of(due))
    with _listening(path) as listener, _client_at(path, http2=True, later_request_hooks=(late_write,)) as client:
        peer: Final = _Http2Peer(listener, lambda: None, answering_at_once=b"whole answer")
        sent: Final = _on_a_daemon_thread(
            lambda: call_due_by(due, lambda: client.post(_PROVIDER_URL, content=b"the prompt").content)
        )
        outcome: Final = sent.exception(timeout=5)
        reset: Final = _reset_within(peer, 5)

    assert _drained(peer.bodies) == (), "the request whose headers went out after its deadline sent its body"
    assert reset == (1, h2.errors.ErrorCodes.CANCEL)
    assert isinstance(outcome, httpx.TransportError), outcome


def test_a_request_whose_http2_headers_go_out_after_its_first_output_deadline_streams_whole_once_its_call_ended(
    socket_dir: Path,
) -> None:
    path: Final = socket_dir / "provider.sock"
    due: Final = _due(time.monotonic() + 0.5)
    wait_past_the_deadline: Final = _past_the_deadline_of(due)

    def settle_then_wait_past_the_deadline() -> None:
        due.settle()
        wait_past_the_deadline()

    late_write: Final = _headers_written_after(settle_then_wait_past_the_deadline)
    with _listening(path) as listener, _client_at(path, http2=True, later_request_hooks=(late_write,)) as client:
        peer: Final = _Http2Peer(listener, lambda: None, answering_at_once=b"whole answer")
        answer: Final = call_due_by(due, lambda: client.post(_PROVIDER_URL, content=b"the prompt").content)
        reset: Final = _reset_within(peer, 0)

    assert answer == b"whole answer"
    assert b"".join(chunk for _, chunk in _drained(peer.bodies)) == b"the prompt"
    assert reset is None


def test_a_request_whose_first_output_deadline_restarted_after_it_passed_sends_its_http2_headers_and_streams_whole(
    socket_dir: Path,
) -> None:
    path: Final = socket_dir / "provider.sock"
    due: Final = _due(time.monotonic() + 0.5)
    wait_past_the_deadline: Final = _past_the_deadline_of(due)

    def restart_once_past_the_deadline(_: httpx.Request) -> None:
        wait_past_the_deadline()
        due.restart()

    with (
        _listening(path) as listener,
        _client_at(path, http2=True, later_request_hooks=(restart_once_past_the_deadline,)) as client,
    ):
        peer: Final = _Http2Peer(listener, lambda: None, answering_at_once=b"whole answer")
        answer: Final = call_due_by(due, lambda: client.post(_PROVIDER_URL, content=b"the prompt").content)
        reset: Final = _reset_within(peer, 0)

    assert answer == b"whole answer"
    assert b"".join(chunk for _, chunk in _drained(peer.bodies)) == b"the prompt"
    assert reset is None


def _on_a_daemon_thread(call: Callable[[], object]) -> "concurrent.futures.Future[object]":
    done: Final = concurrent.futures.Future[object]()

    def run() -> None:
        try:
            done.set_result(call())
        except Exception as error:
            done.set_exception(error)

    threading.Thread(target=run, daemon=True).start()
    return done


@pytest.mark.parametrize("cut_while", ("held", "silent"), ids=("headers-held", "silent-after-headers"))
def test_a_cut_cancels_its_http2_stream_and_frees_its_slot_on_the_connection_at_once(
    socket_dir: Path, cut_while: str
) -> None:
    path: Final = socket_dir / "provider.sock"
    with _listening(path) as listener, _client_at(path, http2=True) as client:
        first_stream: Final = frozenset({1}) if cut_while == "held" else frozenset[int]()
        peer: Final = _Http2Peer(listener, lambda: None, max_streams=1, holding_headers_of=first_stream)
        due: Final = _due(time.monotonic() + _FAR_OFF)

        def send_the_cut_one() -> httpx.Response:
            return call_due_by(due, lambda: client.send(client.build_request("GET", _PROVIDER_URL), stream=True))

        waiting: Final = (
            _on_a_daemon_thread(send_the_cut_one)
            if cut_while == "held"
            else _on_a_daemon_thread(send_the_cut_one().read)
        )
        cut_stream_id: Final = peer.requests.get(timeout=5)
        due.cut()
        abandoned: Final = waiting.exception(timeout=5)
        reset: Final = peer.resets.get(timeout=5)
        after: Final = client.send(client.build_request("GET", _PROVIDER_URL), stream=True)
        after_stream_id: Final = peer.requests.get(timeout=5)
        peer.answer(after_stream_id, b"next answer")

        assert isinstance(abandoned, httpx.RemoteProtocolError), abandoned
        assert reset == (cut_stream_id, h2.errors.ErrorCodes.CANCEL)
        assert after.read() == b"next answer"
        assert after_stream_id == cut_stream_id + 2


def test_a_cut_frees_its_http2_stream_at_once_while_other_streams_on_the_connection_wait_for_their_headers(
    socket_dir: Path,
) -> None:
    path: Final = socket_dir / "provider.sock"
    with _listening(path) as listener, _client_at(path, http2=True) as client:
        peer: Final = _Http2Peer(
            listener, lambda: None, max_streams=3, holding_headers_of=frozenset({3, 5, 7}), answering_at_once=b"answer"
        )
        earlier: Final = client.get(_PROVIDER_URL)
        _ = peer.requests.get(timeout=5)

        def held_one() -> "concurrent.futures.Future[object]":
            held: Final = _on_a_daemon_thread(
                lambda: client.send(client.build_request("GET", _PROVIDER_URL), stream=True).read()
            )
            _ = peer.requests.get(timeout=5)
            return held

        first_held: Final = held_one()
        second_held: Final = held_one()
        due: Final = _due(time.monotonic() + _FAR_OFF)
        cut: Final = _on_a_daemon_thread(
            lambda: call_due_by(due, lambda: client.send(client.build_request("GET", _PROVIDER_URL), stream=True))
        )
        _ = peer.requests.get(timeout=5)
        due.cut()
        after: Final = _on_a_daemon_thread(lambda: client.get(_PROVIDER_URL).content)
        after_answer: Final = after.result(timeout=5)
        peer.answer(3, b"first held answer")
        peer.answer(5, b"second held answer")

        assert earlier.content == b"answer"
        assert after_answer == b"answer"
        assert (first_held.result(timeout=5), second_held.result(timeout=5)) == (
            b"first held answer",
            b"second held answer",
        )
        assert isinstance(cut.exception(timeout=5), httpx.RemoteProtocolError)


def _peer_that_stops_reading(listener: socket.socket) -> "concurrent.futures.Future[socket.socket]":
    accepted: Final = concurrent.futures.Future[socket.socket]()

    def serve() -> None:
        connection: Final = listener.accept()[0]
        peer: Final = h2.connection.H2Connection(h2.config.H2Configuration(client_side=False))
        peer.local_settings = h2.settings.Settings(
            client=False, initial_values={h2.settings.SettingCodes.INITIAL_WINDOW_SIZE: 2**31 - 1}
        )
        peer.initiate_connection()
        peer.increment_flow_control_window(2**31 - 1 - 65535)
        connection.sendall(peer.data_to_send())
        accepted.set_result(connection)

    threading.Thread(target=serve, daemon=True).start()
    return accepted


def test_a_cut_returns_at_once_while_its_http2_connection_takes_no_more_writes(socket_dir: Path) -> None:
    path: Final = socket_dir / "provider.sock"
    with _listening(path) as listener, _client_at(path, http2=True) as client:
        peer: Final = _peer_that_stops_reading(listener)
        due: Final = _due(time.monotonic() + _FAR_OFF)
        _ = _on_a_daemon_thread(
            lambda: call_due_by(
                due, lambda: client.send(client.build_request("POST", _PROVIDER_URL, content=bytes(32 * 2**20)))
            )
        )
        connection: Final = peer.result(timeout=5)
        _ = threading.Event().wait(0.5)
        cut: Final = _on_a_daemon_thread(due.cut)
        cut_in_time: Final = concurrent.futures.wait((cut,), timeout=2).done
        connection.shutdown(socket.SHUT_RDWR)
        connection.close()

        assert cut_in_time == {cut}
        assert cut.exception() is None


@pytest.mark.parametrize(
    ("ended_by", "cancelled"),
    ((("cut",), True), (("settle",), False), (("cut", "settle"), True)),
    ids=("cut", "settled", "cut-then-settled"),
)
def test_a_stream_opened_after_its_call_ended_is_cancelled_only_if_the_call_was_cut_and_is_never_held(
    ended_by: tuple[str, ...], cancelled: bool
) -> None:
    due: Final = _due(time.monotonic() + _FAR_OFF)
    cancels: Final = queue.SimpleQueue[None]()
    for end in ended_by:
        _ = due.cut() if end == "cut" else due.settle()

    def cancel() -> None:
        cancels.put(None)

    held: Final = weakref.ref(cancel)
    due.record_stream(cancel)
    del cancel
    _ = gc.collect()

    assert cancels.qsize() == int(cancelled)
    assert held() is None


@pytest.mark.parametrize("before_the_cut", ("read to the end", "answered but unread", "provider hung up"))
def test_a_cut_never_fails_its_caller_and_ends_its_http2_stream_whatever_already_became_of_it(
    socket_dir: Path, before_the_cut: str
) -> None:
    path: Final = socket_dir / "provider.sock"
    with _listening(path) as listener, _client_at(path, http2=True) as client:
        answer: Final = None if before_the_cut == "provider hung up" else b"whole answer"
        peer: Final = _Http2Peer(listener, lambda: None, answering_at_once=answer)
        due: Final = _due(time.monotonic() + _FAR_OFF)
        response: Final = call_due_by(due, lambda: client.send(client.build_request("GET", _PROVIDER_URL), stream=True))
        if before_the_cut == "read to the end":
            _ = response.read()
        if before_the_cut == "provider hung up":
            peer.hang_up()

        due.cut()
        reading_after_the_cut: Final = _on_a_daemon_thread(response.read).exception(timeout=5)

        assert reading_after_the_cut is None or isinstance(reading_after_the_cut, httpx.TransportError)


def test_an_http2_stream_whose_headers_arrived_before_its_first_output_deadline_is_read_whole_after_it(
    socket_dir: Path,
) -> None:
    path: Final = socket_dir / "provider.sock"
    with _listening(path) as listener, _client_at(path, http2=True) as client:
        peer: Final = _Http2Peer(listener, lambda: None)
        due: Final = _due(time.monotonic() + 1)
        response: Final = call_due_by(due, lambda: client.send(client.build_request("GET", _PROVIDER_URL), stream=True))
        stream_id: Final = peer.requests.get(timeout=5)
        _ = threading.Event().wait(due.at - time.monotonic() + 0.1)
        peer.answer(stream_id, b"answer after the deadline")

        assert response.read() == b"answer after the deadline"
        response.close()
