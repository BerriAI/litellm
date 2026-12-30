import contextlib
import io
import os
import stat
import sys
import tempfile
from collections.abc import Generator, Mapping
from typing import IO, Final

import yaml

from litellm._logging import verbose_proxy_logger


class _ConfigFileContents(io.BytesIO):
    def __init__(self, contents: bytes, name: str) -> None:
        super().__init__(contents)
        self.name: Final = name


@contextlib.contextmanager
def _file_lock(config_file: IO[bytes] | IO[str], *, exclusive: bool) -> Generator[None]:
    if sys.platform == "win32":
        yield
        return
    import fcntl

    try:
        fcntl.flock(config_file.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
    except OSError as lock_error:
        verbose_proxy_logger.debug("Using %s without a file lock: %s", config_file.name, lock_error)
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
    rendered: Final[str] = yaml.dump(dict(config), default_flow_style=False)
    target: Final = os.path.realpath(path)
    if not _replaced_with(target, rendered):
        _write_in_place(target, rendered)


def _replaced_with(target: str, rendered: str) -> bool:
    current: Final = os.stat(target) if os.path.exists(target) else None
    if current is None or not _replaceable(target, current):
        return False
    try:
        staged_fd, staged_path = tempfile.mkstemp(
            dir=os.path.dirname(target), prefix=f".{os.path.basename(target)}.", suffix=".tmp"
        )
    except OSError as staging_error:
        verbose_proxy_logger.debug(
            "Writing %s in place, since no file can be staged beside it: %s", target, staging_error
        )
        return False
    try:
        with os.fdopen(staged_fd, "w") as staged:
            staged.write(rendered)
            staged.flush()
            os.fsync(staged.fileno())
    except BaseException:
        os.unlink(staged_path)
        raise
    try:
        _copy_file_attributes(target, staged_path, current)
        os.replace(staged_path, target)
    except OSError as replace_error:
        verbose_proxy_logger.debug("Writing %s in place, since it cannot be replaced: %s", target, replace_error)
        os.unlink(staged_path)
        return False
    return True


def _replaceable(target: str, current: os.stat_result) -> bool:
    return (
        stat.S_ISREG(current.st_mode)
        and current.st_nlink == 1
        and os.access(target, os.W_OK)
        and hasattr(os, "listxattr")
    )


def _copy_file_attributes(source: str, destination: str, current: os.stat_result) -> None:
    os.chown(destination, current.st_uid, current.st_gid)
    os.chmod(destination, stat.S_IMODE(current.st_mode))
    for name in os.listxattr(source):
        os.setxattr(destination, name, os.getxattr(source, name))


def _write_in_place(target: str, rendered: str) -> None:
    with (
        os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT, 0o666), "w") as config_file,
        _file_lock(config_file, exclusive=True),
    ):
        config_file.truncate(0)
        config_file.write(rendered)
        config_file.flush()
        os.fsync(config_file.fileno())
