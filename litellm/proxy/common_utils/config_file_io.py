import contextlib
import functools
import io
import os
import sys
from collections.abc import Generator, Mapping
from typing import IO, Final

import yaml

from litellm._logging import verbose_proxy_logger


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
        open(os.open(path, os.O_WRONLY | os.O_CREAT, 0o666), "wb", buffering=0) as config_file,
        _file_lock(config_file, path, exclusive=True),
    ):
        old_size: Final = os.fstat(config_file.fileno()).st_size
        _reserve_space(config_file, old_size, len(data))
        _write_at(config_file, data + blank_padding(old_size - len(data)), 0)
        config_file.truncate(len(data))
        os.fsync(config_file.fileno())


def blank_padding(length: int) -> bytes:
    return b" " * max(length, 0)


def _reserve_space(config_file: io.FileIO, old_size: int, new_size: int) -> None:
    if new_size <= old_size:
        return
    try:
        _write_at(config_file, blank_padding(new_size - old_size), old_size)
        os.fsync(config_file.fileno())
    except OSError:
        config_file.truncate(old_size)
        raise


def _write_at(config_file: io.FileIO, data: bytes, offset: int) -> None:
    config_file.seek(offset)
    view: Final = memoryview(data)
    sent: int = 0  # rebind-ok: a write to a file can land only part of the buffer, so the loop sends the rest
    while sent < len(view):
        sent += config_file.write(view[sent:])
