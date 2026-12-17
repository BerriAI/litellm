import gzip
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final, Literal

PDF_BODY: Final = b"%PDF-1.7\n" + b"0" * 4096
PNG_BODY: Final = b"\x89PNG\r\n\x1a\n" + b"0" * 64
MEBIBYTE: Final = 1024 * 1024
LARGE_IMAGE_REPEATS: Final = 256


@dataclass(frozen=True, slots=True)
class Served:
    status: int = 200
    content_type: str | None = "application/octet-stream"
    body: bytes = PDF_BODY
    honors_range: bool = True
    barrier: threading.Barrier | None = None
    declared_length: int | None = None
    hold_open_until: threading.Event | None = None
    respond_after: threading.Event | None = None
    drip_every: float | None = None
    repeats: int = 1
    chunked: bool = False
    gzip: Literal["never", "when_accepted", "always"] = "never"
    content_encoding: str | None = None
    location: str | None = None
    finished: threading.Event | None = None


def large_chunked_image(finished: threading.Event) -> Served:
    return Served(
        content_type="image/png", body=b"0" * MEBIBYTE, repeats=LARGE_IMAGE_REPEATS, chunked=True, finished=finished
    )


@dataclass(frozen=True, slots=True)
class ProbeServer:
    base_url: str
    routes: dict[str, Served]  # mutable-ok: tests register routes after the server starts
    seen: list[tuple[str, str | None]]  # mutable-ok: handler threads record each request for the test to read
    sent: dict[str, int]  # mutable-ok: handler threads record bytes written for the test to read

    def serve(self, path: str, served: Served) -> str:
        self.routes[path] = served
        return f"{self.base_url}{path}"


@contextmanager
def running_probe_server() -> Generator[ProbeServer]:
    routes: Final[dict[str, Served]] = {}  # mutable-ok: tests register routes after the server starts
    seen: Final[list[tuple[str, str | None]]] = []  # mutable-ok: handler threads record each request
    sent: Final[dict[str, int]] = {}  # mutable-ok: handler threads record bytes written per path

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            served: Final = routes[self.path]
            requested_range: Final = self.headers.get("Range")
            seen.append((self.path, requested_range))
            if served.barrier is not None:
                served.barrier.wait()
            if served.respond_after is not None:
                served.respond_after.wait(timeout=30)
            ranged: Final = served.honors_range and requested_range == "bytes=0-1023"
            plain: Final = served.body[:1024] if ranged else served.body
            gzipped: Final = served.gzip == "always" or (
                served.gzip == "when_accepted" and "gzip" in self.headers.get("Accept-Encoding", "")
            )
            body: Final = gzip.compress(plain) if gzipped else plain
            content_encoding: Final = "gzip" if gzipped else served.content_encoding
            if served.chunked:
                self.protocol_version = "HTTP/1.1"
            self.send_response(206 if ranged and served.status == 200 else served.status)
            if served.content_type is not None:
                self.send_header("Content-Type", served.content_type)
            if content_encoding is not None:
                self.send_header("Content-Encoding", content_encoding)
            if served.location is not None:
                self.send_header("Location", served.location)
            if served.chunked:
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
            else:
                self.send_header("Content-Length", str(served.declared_length or len(body) * served.repeats))
            self.end_headers()
            try:
                sent[self.path] = self._write_body(served, body)
            finally:
                if served.finished is not None:
                    served.finished.set()
            if served.hold_open_until is not None:
                served.hold_open_until.wait(timeout=30)

        def _write_body(self, served: Served, body: bytes) -> int:
            if served.drip_every is not None:
                for byte in body:
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    time.sleep(served.drip_every)
                return len(body)
            frame: Final = f"{len(body):x}\r\n".encode() + body + b"\r\n" if served.chunked else body
            for written in range(served.repeats):
                try:
                    self.wfile.write(frame)
                except (BrokenPipeError, ConnectionResetError):
                    return written * len(body)
            if served.chunked:
                self.wfile.write(b"0\r\n\r\n")
            return served.repeats * len(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield ProbeServer(f"http://127.0.0.1:{server.server_port}", routes, seen, sent)
    finally:
        server.shutdown()
        server.server_close()
