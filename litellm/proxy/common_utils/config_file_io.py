import contextlib
import errno
import functools
import io
import os
import sys
from collections.abc import Generator, Mapping
from typing import IO, Final

import yaml

from litellm._logging import verbose_proxy_logger

_SPACE_RESERVATION_UNSUPPORTED: Final = frozenset({errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL})


class _ConfigFileContents(io.BytesIO):
    def __init__(self, contents: bytes, name: str) -> None:
        super().__init__(contents)
        self.name: Final = name


@functools.cache
def _warn_once(path: str, reason: str) -> None:
    verbose_proxy_logger.warning("Using %s without a file lock, so saves running at once can tear it: %s", path, reason)


@contextlib.contextmanager
def _file_lock(config_file: IO[bytes], path: str, *, exclusive: bool) -> Generator[None]:
    if sys.platform == "win32":
        yield
        return
    import fcntl

    try:
        fcntl.flock(config_file.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    except OSError as lock_error:
        _warn_once(path, lock_error.strerror or str(lock_error))
        yield
        return
    try:
        yield
    finally:
        fcntl.flock(config_file.fileno(), fcntl.LOCK_UN)


def open_config_file(path: str) -> io.BufferedReader:
    with open(path, "rb") as config_file, _file_lock(config_file, path, exclusive=False):
        contents: Final = config_file.read()
    return io.BufferedReader(_ConfigFileContents(contents, path))


def write_config_file(path: str, config: Mapping[str, object]) -> None:
    data: Final = yaml.dump(dict(config), default_flow_style=False).replace("\n", os.linesep).encode()
    with (
        os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT, 0o666), "wb") as config_file,
        _file_lock(config_file, path, exclusive=True),
    ):
        old_size: Final = os.fstat(config_file.fileno()).st_size
        _reserve_space(config_file.fileno(), len(data))
        config_file.write(data + blank_padding(old_size - len(data)))
        config_file.truncate(len(data))
        config_file.flush()
        os.fsync(config_file.fileno())


def blank_padding(length: int) -> bytes:
    return b" " * max(length, 0)


def _reserve_space(fd: int, size: int) -> None:
    if size == 0 or not hasattr(os, "posix_fallocate"):
        return
    try:
        os.posix_fallocate(fd, 0, size)
    except OSError as reserve_error:
        if reserve_error.errno not in _SPACE_RESERVATION_UNSUPPORTED:
            raise
