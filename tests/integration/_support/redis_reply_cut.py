from collections.abc import Iterator
from contextlib import contextmanager
from queue import Queue
from socket import create_connection
from socketserver import StreamRequestHandler, ThreadingTCPServer
from threading import Thread
from typing import BinaryIO, Final

from redis import Redis


def _resp_frame(source: BinaryIO) -> bytes:
    header: Final = source.readline()
    if not header:
        return b""
    if header.startswith(b"*") and (count := int(header[1:-2])) >= 0:
        return header + b"".join(_resp_frame(source) for _ in range(count))
    if header.startswith(b"$") and (size := int(header[1:-2])) >= 0:
        return header + source.read(size + 2)
    return header


@contextmanager
def cut_redis_eval_reply(host: str, port: int, key: str) -> Iterator[tuple[int, Queue[bytes | None]]]:
    committed: Final[Queue[bytes | None]] = Queue()
    key_frame: Final = f"${len(key.encode())}\r\n{key}\r\n".encode()

    class Relay(StreamRequestHandler):
        def handle(self) -> None:
            with create_connection((host, port), timeout=5) as upstream, upstream.makefile("rb") as replies:
                while request := _resp_frame(self.rfile):
                    upstream.sendall(request)
                    reply: Final = _resp_frame(replies)
                    if b"\r\n$4\r\nEVAL\r\n" in request and key_frame in request and reply.startswith(b"$"):
                        with Redis(host=host, port=port, socket_timeout=5) as witness:
                            committed.put(witness.get(key))
                        return
                    if not reply:
                        return
                    self.wfile.write(reply)

    with ThreadingTCPServer(("127.0.0.1", 0), Relay) as relay:
        server: Final = Thread(target=relay.serve_forever, daemon=True)
        server.start()
        try:
            yield int(relay.server_address[1]), committed
        finally:
            relay.shutdown()
            server.join(timeout=5)
