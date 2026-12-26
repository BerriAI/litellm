import asyncio
import errno
import os
from collections.abc import Callable, Coroutine
from typing import Final

import pytest
import uvloop

from litellm.litellm_core_utils.exec_fallback import POSIX_SHELL, should_retry_through_posix_shell, through_posix_shell


def test_a_bare_command_reaches_sh_as_the_file_found_on_path(tmp_path):
    script: Final = tmp_path / "greet"
    script.write_text('echo "hello $1"\n')
    script.chmod(0o755)

    assert through_posix_shell(("greet", "world"), str(tmp_path)) == (POSIX_SHELL, str(script), "world")


@pytest.mark.parametrize(
    ("run", "error_number", "retried"),
    [
        (uvloop.run, errno.ENOEXEC, True),
        (asyncio.run, errno.ENOEXEC, False),
        (uvloop.run, errno.ENOENT, False),
        (uvloop.run, errno.EACCES, False),
    ],
)
def test_only_an_exec_format_error_on_uvloop_retries_through_sh(
    run: Callable[[Coroutine[None, None, bool]], bool], error_number: int, retried: bool
):
    async def decide() -> bool:
        return should_retry_through_posix_shell(OSError(error_number, os.strerror(error_number)))

    assert run(decide()) is retried
