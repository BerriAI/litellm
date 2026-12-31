import asyncio
import sys
from asyncio.subprocess import PIPE
from typing import Final

# The real child refuses crash dumps. A dump handler can otherwise delay an exit by seconds.
NO_DUMP: Final = "import ctypes\nctypes.CDLL(None).prctl(4, 0, 0, 0, 0)\n"


async def child(program: str):
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        NO_DUMP + "import sys, signal, time, resource\nsys.stdin.readline()\n" + program,
        stdin=PIPE,
        stdout=PIPE,
        env={},
        limit=2 * 1024 * 1024,
        close_fds=True,
    )
