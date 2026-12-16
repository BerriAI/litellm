"""Accepts TCP connections and never answers (slow-upstream fault)."""
import socket
import sys

port = int(sys.argv[1])
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", port))
s.listen(256)
print(f"blackhole listening on 127.0.0.1:{port}", flush=True)
held = []
while True:
    c, _ = s.accept()
    held.append(c)
