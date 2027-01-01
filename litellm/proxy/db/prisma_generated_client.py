"""Keep the generated Prisma client quick to import on Python 3.14 and later.

`prisma generate` writes a `types.py` of tens of thousands of TypedDicts without
`from __future__ import annotations`. Under PEP 649 every one of them evaluates
its annotations at class creation against a copy of the whole module namespace,
so the import grows quadratically and takes minutes. Postponed annotations stay
plain strings, which brings the import back to its Python 3.12 time.
"""

import contextlib
import importlib.machinery
import importlib.util
import os
import stat
import sys
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path
from typing import Final, TypeAlias

from typing_extensions import assert_never

from litellm._logging import print_startup_message, print_startup_warning

GENERATED_CLIENT_PACKAGE: Final = "prisma"
GENERATED_TYPES_FILE: Final = "types.py"
FIRST_PYTHON_WITH_DEFERRED_ANNOTATIONS: Final = (3, 14)
POSTPONED_ANNOTATIONS_IMPORT: Final = b"from __future__ import annotations\n"
_FUTURE_IMPORT_TOKENS: Final = (b"from", b"__future__", b"import")


@dataclass(frozen=True, slots=True)
class NotNeeded:
    pass


@dataclass(frozen=True, slots=True)
class AlreadyPostponed:
    path: Path


@dataclass(frozen=True, slots=True)
class Postponed:
    path: Path


@dataclass(frozen=True, slots=True)
class CouldNotPostpone:
    path: Path
    reason: str


PostponeOutcome: TypeAlias = NotNeeded | AlreadyPostponed | Postponed | CouldNotPostpone
SpecFinder: TypeAlias = Callable[[str], importlib.machinery.ModuleSpec | None]


def _code_tokens(line: bytes) -> tuple[bytes, ...]:
    code: Final = line.split(b"#", 1)[0]
    return tuple(code.replace(b"(", b" ").replace(b")", b" ").replace(b",", b" ").split())


def _is_blank_or_comment(line: bytes) -> bool:
    return not _code_tokens(line)


def _is_future_import(line: bytes) -> bool:
    return _code_tokens(line)[:3] == _FUTURE_IMPORT_TOKENS


def _is_preamble(line: bytes) -> bool:
    return _is_blank_or_comment(line) or _is_future_import(line)


def _postpones_annotations(line: bytes) -> bool:
    return _is_future_import(line) and b"annotations" in _code_tokens(line)[3:]


def _generated_types_path(find_spec: SpecFinder) -> Path | None:
    spec: Final = find_spec(GENERATED_CLIENT_PACKAGE)
    locations: Final = () if spec is None else spec.submodule_search_locations or ()
    candidates: Final = (Path(location) / GENERATED_TYPES_FILE for location in locations)
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _preamble(path: Path) -> tuple[bytes, ...]:
    with path.open("rb") as source:
        return tuple(takewhile(_is_preamble, source))


def _keep_owner(temp_name: str, original: os.stat_result) -> None:
    written: Final = os.stat(temp_name)
    if (written.st_uid, written.st_gid) != (original.st_uid, original.st_gid):
        os.chown(temp_name, original.st_uid, original.st_gid)


def _replace_atomically(path: Path, chunks: Iterable[bytes]) -> None:
    original: Final = path.stat()
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as temp:
            temp.writelines(chunks)
            temp.flush()
            os.fsync(temp.fileno())
        os.chmod(temp_name, stat.S_IMODE(original.st_mode))
        _keep_owner(temp_name, original)
        os.replace(temp_name, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp_name)


def _postpone(path: Path) -> AlreadyPostponed | Postponed:
    preamble: Final = _preamble(path)
    if any(_postpones_annotations(line) for line in preamble):
        return AlreadyPostponed(path=path)
    insert_at: Final = sum(len(line) for line in takewhile(_is_blank_or_comment, preamble))
    source: Final = path.read_bytes()
    _replace_atomically(path, (source[:insert_at], POSTPONED_ANNOTATIONS_IMPORT, source[insert_at:]))
    return Postponed(path=path)


def postpone_generated_client_annotations(
    python_version: tuple[int, ...] = sys.version_info[:2],
    find_spec: SpecFinder = importlib.util.find_spec,
) -> PostponeOutcome:
    if python_version < FIRST_PYTHON_WITH_DEFERRED_ANNOTATIONS:
        return NotNeeded()
    path: Final = _generated_types_path(find_spec)
    if path is None:
        return NotNeeded()
    try:
        return _postpone(path)
    except OSError as error:
        return CouldNotPostpone(path=path, reason=str(error))


def warn_generated_client_not_postponed(outcome: PostponeOutcome) -> None:
    match outcome:
        case CouldNotPostpone(path=path, reason=reason):
            print_startup_warning(
                f"\033[1;33mLiteLLM Proxy: could not make the generated Prisma client at {path} postpone annotation "
                f"evaluation ({reason}). On Python 3.14 and later the client then takes minutes to import, so workers "
                "can fail the worker health check. Run `litellm --version` once as the owner of the prisma package "
                "after `prisma generate`, or run on Python 3.13 or lower.\033[0m"
            )
        case NotNeeded() | AlreadyPostponed() | Postponed():
            pass
        case _:
            assert_never(outcome)


def report_generated_client_postponement(outcome: PostponeOutcome) -> None:
    match outcome:
        case Postponed(path=path):
            print_startup_message(
                f"LiteLLM Proxy: the generated Prisma client at {path} now postpones annotation evaluation, "
                "so it loads quickly on this Python version."
            )
        case NotNeeded() | AlreadyPostponed() | CouldNotPostpone():
            pass
        case _:
            assert_never(outcome)


def postpone_and_report_generated_client(
    python_version: tuple[int, ...] = sys.version_info[:2],
    find_spec: SpecFinder = importlib.util.find_spec,
) -> PostponeOutcome:
    outcome: Final = postpone_generated_client_annotations(python_version, find_spec)
    warn_generated_client_not_postponed(outcome)
    report_generated_client_postponement(outcome)
    return outcome
