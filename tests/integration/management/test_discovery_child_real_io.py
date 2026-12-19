"""Real child pipes and OS limits, without a network or cloud identity."""

import asyncio
import sys
from asyncio.subprocess import PIPE
from typing import Final

import pytest

from litellm.proxy.agent_discovery.supervisor import Dispatch, Outcome

pytestmark: Final = pytest.mark.asyncio


# The real child refuses crash dumps. A dump handler can otherwise delay an exit by seconds.
NO_DUMP: Final = "import ctypes\nctypes.CDLL(None).prctl(4, 0, 0, 0, 0)\n"


async def child(program: str):
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        NO_DUMP + "import sys, signal, time, resource\nsys.stdin.readline()\nsys.stdin.readline()\n" + program,
        stdin=PIPE,
        stdout=PIPE,
        env={},
        limit=2 * 1024 * 1024,
        close_fds=True,
    )


@pytest.mark.parametrize("frame", ["not-json", "{}", '{"agents":[{}]}', "throttled", "throttled\t90"])
async def test_invalid_page_is_classified_at_the_pipe_boundary(frame: str) -> None:
    process: Final = await child(f"print({frame!r})")
    try:
        result: Final = await Dispatch().read_page(process, b"source\nnull\n", asyncio.get_running_loop().time() + 300)
        assert result == Outcome("invalid", receipt=False)
    finally:
        await asyncio.wait_for(process.wait(), 2)
