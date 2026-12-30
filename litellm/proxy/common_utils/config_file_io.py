import contextlib
import errno
import functools
import io
import os
import stat
import sys
import tempfile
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
def _warn_once(message: str, path: str, reason: str) -> None:
    verbose_proxy_logger.warning(message, path, reason)


@contextlib.contextmanager
def _file_lock(config_file: IO[bytes], *, exclusive: bool) -> Generator[None]:
    if sys.platform == "win32":
        yield
        return
    import fcntl

    try:
        fcntl.flock(config_file.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    except OSError as lock_error:
        _warn_once(
            "Using %s without a file lock, so saves running at once can tear it: %s",
            config_file.name,
            lock_error.strerror or str(lock_error),
        )
        yield
        return
    try:
        yield
    finally:
        fcntl.flock(config_file.fileno(), fcntl.LOCK_UN)


def open_config_file(path: str) -> io.BufferedReader:
    with open(path, "rb") as config_file, _file_lock(config_file, exclusive=False):
        contents: Final = config_file.read()
    return io.BufferedReader(_ConfigFileContents(contents, path))


def write_config_file(path: str, config: Mapping[str, object]) -> None:
    data: Final = yaml.dump(dict(config), default_flow_style=False).replace("\n", os.linesep).encode()
    target: Final = os.path.realpath(path)
    if not os.path.exists(target):
        _write_in_place(target, data)
        return
    kept_in_place: Final = _replace(target, os.stat(target), data)
    if kept_in_place is None:
        return
    _warn_once("Saving %s in place, since %s, so a crash during a save can leave it cut short", target, kept_in_place)
    _write_in_place(target, data)


def _replace(target: str, current: os.stat_result, data: bytes) -> str | None:
    blocker: Final = _replace_blocker(target, current)
    if blocker is not None:
        return blocker
    try:
        staged_fd, staged_path = tempfile.mkstemp(
            dir=os.path.dirname(target), prefix=f".{os.path.basename(target)}.", suffix=".tmp"
        )
    except OSError as staging_error:
        return f"no file can be staged beside it ({staging_error.strerror})"
    try:
        with os.fdopen(staged_fd, "wb") as staged:
            staged.write(data)
            staged.flush()
            os.fsync(staged.fileno())
    except BaseException:
        os.unlink(staged_path)
        raise
    try:
        _copy_file_attributes(target, staged_path, current)
        os.replace(staged_path, target)
    except OSError as replace_error:
        os.unlink(staged_path)
        return f"it cannot be replaced ({replace_error.strerror})"
    return None


def _replace_blocker(target: str, current: os.stat_result) -> str | None:
    if not stat.S_ISREG(current.st_mode):
        return "it is not a regular file"
    if current.st_nlink > 1:
        return "it has other hard links"
    if not os.access(target, os.W_OK):
        return "the proxy may not write it"
    if not hasattr(os, "listxattr"):
        return "this platform cannot copy its extended attributes"
    return None


def _copy_file_attributes(source: str, destination: str, current: os.stat_result) -> None:
    os.chown(destination, current.st_uid, current.st_gid)
    os.chmod(destination, stat.S_IMODE(current.st_mode))
    for name in os.listxattr(source):
        os.setxattr(destination, name, os.getxattr(source, name))


def _reserve_space(fd: int, size: int) -> None:
    if size == 0 or not hasattr(os, "posix_fallocate"):
        return
    try:
        os.posix_fallocate(fd, 0, size)
    except OSError as reserve_error:
        if reserve_error.errno not in _SPACE_RESERVATION_UNSUPPORTED:
            raise


def _write_in_place(target: str, data: bytes) -> None:
    with (
        os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT, 0o666), "wb") as config_file,
        _file_lock(config_file, exclusive=True),
    ):
        _reserve_space(config_file.fileno(), len(data))
        config_file.write(data)
        config_file.truncate()
        config_file.flush()
        os.fsync(config_file.fileno())
