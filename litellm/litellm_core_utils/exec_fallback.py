import errno
import shutil
from collections.abc import Sequence
from typing import Final

POSIX_SHELL: Final = "/bin/sh"


def is_exec_format_error(error: OSError) -> bool:
    return error.errno == errno.ENOEXEC


def through_posix_shell(argv: Sequence[str], search_path: str | None) -> tuple[str, ...]:
    program: Final = argv[0] if "/" in argv[0] else shutil.which(argv[0], path=search_path) or argv[0]
    return (POSIX_SHELL, program, *argv[1:])
