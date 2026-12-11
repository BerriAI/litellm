import json
import os
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from litellm._logging import verbose_logger

PRIVATE_DIR_MODE: Final = 0o700


def ensure_private_dir(directory: Path) -> None:
    """Create directory (and parents) owner-only, tightening it if it already exists group/world readable"""
    directory.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    if stat.S_IMODE(directory.stat().st_mode) & 0o077:
        directory.chmod(PRIVATE_DIR_MODE)


def stage_private_json(path: str, data: Mapping[str, object]) -> str:
    """Write JSON to a private temp file beside `path`, ready for `commit_staged_json`.

    Staging is the half that can fail on a read-only or full directory, so callers with something
    to lose can find that out before they act on the assumption that the rewrite will land.
    """
    parent: Final = Path(path).parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(parent), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise
    return tmp_path


def stage_private_bytes(path: str, data: bytes) -> str:
    parent: Final = Path(path).parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(parent), prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise
    return tmp_path


def commit_staged_json(staged: str, path: str) -> None:
    """Move a staged file into place, replacing whatever is there in one step"""
    try:
        os.replace(staged, path)
    except OSError:
        Path(staged).unlink(missing_ok=True)
        raise


def overwrite_private_json(path: str, data: Mapping[str, object]) -> None:
    """Rewrite a file that is already there, in place, keeping the mode it was created with.

    `write_private_json` needs room for a second file and a directory that will accept it, which is
    what a full disk and a read-only `~/.litellm` respectively refuse. Shortening the file already
    in place needs neither. It is not atomic, so an interrupted write leaves a partial file, and it
    never creates one, so it cannot put a world-readable file where a private one was.
    """
    fd: Final = os.open(path, os.O_WRONLY | os.O_TRUNC)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())


def discard_staged_json(staged: str) -> None:
    """Throw a staged file away when the change it was part of is abandoned"""
    Path(staged).unlink(missing_ok=True)


def write_private_json(path: str, data: Mapping[str, object]) -> None:
    """Atomically write JSON to path with owner-only permissions (0600)"""
    commit_staged_json(stage_private_json(path, data), path)


def write_private_bytes(path: str, data: bytes) -> None:
    """Atomically write bytes to path with owner-only permissions (0600); a reader holding the old file keeps it whole"""
    commit_staged_json(stage_private_bytes(path, data), path)


def _owner_only_token_files() -> bool:
    return os.name == "posix" and os.getenv("LITELLM_TOKEN_FILES_KEEP_MODE", "").lower() != "true"


def write_private_text(path: str, text: str) -> None:
    """Atomically write UTF-8 text to path with owner-only permissions (0600) on POSIX.

    Stages a 0600 temp file beside path, fsyncs it, and replaces path via atomic rename so any
    reader holding a previously opened file descriptor never sees the new contents. If the parent
    directory is not writable or replacement fails, raises OSError and leaves the existing file
    untouched. With LITELLM_TOKEN_FILES_KEEP_MODE=true, or off POSIX, writes in place using the
    process umask or existing file mode.
    """
    if not _owner_only_token_files():
        with open(path, "w", encoding="utf-8") as f:
            _ = f.write(text)
        return
    write_private_bytes(path, text.encode("utf-8"))


def tighten_private_file(path: str) -> None:
    """On POSIX, drop group and world access from the file at path, keeping the owner's bits.

    A missing file is left alone. When the OS refuses the change, a warning is logged and the file stays
    readable, since refusing to read it would not take back access it already grants. Does nothing with
    LITELLM_TOKEN_FILES_KEEP_MODE=true.
    """
    if not _owner_only_token_files():
        return
    try:
        mode: Final = stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        return
    if not mode & 0o077:
        return
    try:
        os.chmod(path, mode & ~0o077)
    except OSError as exc:
        verbose_logger.warning("%s is readable by other accounts and its mode could not be changed: %s", path, exc)
