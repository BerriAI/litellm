import contextlib
import json
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final, TypeAlias

import pytest

Rejects: TypeAlias = Callable[[Mapping[str, object]], bool]


@dataclass(frozen=True, slots=True)
class RejectingHost:
    url: str
    resend_arrived: threading.Event


HostThatRejectsThenHangs: TypeAlias = Callable[[Rejects, Mapping[str, object]], RejectingHost]


async def read_through(reply: object) -> None:
    if isinstance(reply, AsyncIterator):
        _ = [chunk async for chunk in reply]


def _serve(
    rejects: Rejects, rejection: Mapping[str, object], resend_arrived: threading.Event, release: threading.Event
) -> ThreadingHTTPServer:
    class Host(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            sent: Final = json.loads(self.rfile.read(int(self.headers.get("content-length", "0"))))
            if not rejects(sent):
                resend_arrived.set()
                _ = release.wait(timeout=10)
                return
            body: Final = json.dumps(rejection, default=dict).encode()
            self.send_response(400)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            _ = self.wfile.write(body)

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), Host)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def host_that_rejects_then_hangs() -> Iterator[HostThatRejectsThenHangs]:
    release: Final = threading.Event()
    with contextlib.ExitStack() as stack:

        def start(rejects: Rejects, rejection: Mapping[str, object]) -> RejectingHost:
            resend_arrived: Final = threading.Event()
            server: Final = _serve(rejects, rejection, resend_arrived, release)
            stack.callback(server.server_close)
            stack.callback(server.shutdown)
            stack.callback(release.set)
            return RejectingHost(f"http://127.0.0.1:{server.server_port}", resend_arrived)

        yield start
