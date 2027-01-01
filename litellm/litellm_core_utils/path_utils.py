"""
Safe filesystem path construction for user-controlled inputs.

Use safe_join() instead of os.path.join() whenever a path component
comes from user input (request parameters, uploaded filenames, etc.)
to prevent directory traversal attacks.
"""

import os
from typing import Final


def _is_within_resolved(path: str, base: str) -> bool:
    return path == base or path.startswith(base.rstrip(os.sep) + os.sep)


def safe_join(base_dir: str, *parts: str) -> str:
    """
    Join path components and verify the result stays within base_dir.

    Resolves symlinks and '..' sequences, then checks the final path
    is a descendant of base_dir. Raises ValueError if traversal is
    detected.

    Args:
        base_dir: The trusted base directory.
        *parts: User-controlled path components to append.

    Returns:
        The resolved absolute path as a string.

    Raises:
        ValueError: If the resolved path escapes base_dir.
    """
    for part in parts:
        if "\x00" in part:
            raise ValueError("Path contains null byte")
    base: Final = os.path.realpath(base_dir)
    resolved: Final = os.path.realpath(os.path.join(base, *parts))
    if not _is_within_resolved(resolved, base):
        raise ValueError(f"Path {resolved!r} escapes base directory {base!r}")
    return resolved


def try_safe_join(base_dir: str, *parts: str) -> str | None:
    """safe_join, with None instead of ValueError when the path escapes base_dir."""
    try:
        return safe_join(base_dir, *parts)
    except ValueError:
        return None


def is_within(path: str, base_dir: str) -> bool:
    """True when path, with symlinks resolved, is base_dir or sits inside it."""
    base: Final = os.path.realpath(base_dir)
    resolved: Final = os.path.realpath(path)
    return _is_within_resolved(resolved, base)


def join_within(base_dir: str, *parts: str) -> str | None:
    """Join without following symlinks; None when the joined path leaves base_dir.

    Only the supplied components are checked (``..`` and absolute parts are
    rejected), so a symlink stored inside base_dir that points elsewhere is
    still returned. Use safe_join when the target itself must stay inside.
    """
    for part in parts:
        if "\x00" in part:
            return None
    base: Final = os.path.normpath(os.path.abspath(base_dir))
    joined: Final = os.path.normpath(os.path.join(base, *parts))
    if not _is_within_resolved(joined, base):
        return None
    return joined


def safe_filename(filename: str) -> str:
    """
    Extract a safe filename from a user-supplied path.

    Strips all directory components (both Unix and Windows separators),
    returning only the final name. Use this for uploaded file names
    before writing to disk.

    Args:
        filename: User-supplied filename (may contain path separators).

    Returns:
        The basename only, with no directory components.

    Raises:
        ValueError: If the resulting filename is empty or contains null bytes.
    """
    if "\x00" in filename:
        raise ValueError("Filename contains null byte")
    # Normalize backslash separators for cross-platform safety
    name: Final = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not name or name in (".", ".."):
        raise ValueError("Empty or unsafe filename")
    return name
