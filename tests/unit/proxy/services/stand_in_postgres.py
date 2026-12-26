"""A database that lets anyone in, answers every query with three rows, and keeps what it was sent."""

import socket
import struct
import threading
from typing import Final

READY: Final = b"Z\0\0\0\x05I"
GREETING: Final = b"R\0\0\0\x08\0\0\0\0" + READY
THREE_ROWS: Final = b"C\0\0\0\x0dSELECT 3\0" + READY


def opening(*settings: str) -> bytes:
    body: Final = struct.pack("!I", 196608) + b"".join(setting.encode() + b"\0" for setting in settings) + b"\0"
    return struct.pack("!I", len(body) + 4) + body


def query(text: str) -> bytes:
    body: Final = text.encode() + b"\0"
    return b"Q" + struct.pack("!I", len(body) + 4) + body


class Postgres:
    def __init__(self) -> None:
        self.openings: list[bytes] = []
        self._listener: Final = socket.create_server(("127.0.0.1", 0))
        self.port: Final[int] = self._listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        self._listener.close()

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(target=self._answer, args=(client,), daemon=True).start()

    def _answer(self, client: socket.socket) -> None:
        with client:
            self.openings.append(client.recv(4096))
            client.sendall(GREETING)
            while client.recv(4096).startswith(b"Q"):
                client.sendall(THREE_ROWS)
