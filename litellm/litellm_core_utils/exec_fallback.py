import asyncio
import errno
import shutil
from collections.abc import Sequence
from typing import Final

POSIX_SHELL: Final = "/bin/sh"


def should_retry_through_posix_shell(error: OSError) -> bool:
    # uvloop < 0.24 spawned through glibc execvp, which runs an ENOEXEC file with /bin/sh. Stdlib asyncio never did.
    return error.errno == errno.ENOEXEC and type(asyncio.get_running_loop()).__module__ == "uvloop"


def through_posix_shell(argv: Sequence[str], search_path: str | None) -> tuple[str, ...]:
    program: Final = argv[0] if "/" in argv[0] else shutil.which(argv[0], path=search_path) or argv[0]
    return (POSIX_SHELL, program, *argv[1:])
