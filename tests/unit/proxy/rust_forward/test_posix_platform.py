import os
import socket
import sys
from typing import Final

import pytest

from litellm.proxy.rust_forward.platform.posix import PosixPlatform
from litellm.proxy.server_listener import InheritedFd

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the POSIX private listener is an inherited socket")


def test_connections_python_accepts_on_the_private_listener_send_without_nagle() -> None:
    with PosixPlatform().private_listener() as private:
        assert isinstance(private.listener, InheritedFd)
        with socket.socket(fileno=os.dup(private.listener.fd)) as listener:
            listener.listen(1)
            with socket.create_connection(("127.0.0.1", private.port)):
                accepted, _ = listener.accept()
                with accepted:
                    nodelay: Final = accepted.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
    assert nodelay != 0
