"""Experimental: reuse compiled dataclass method code across processes (CPython 3.12 only)."""

import atexit
import dataclasses
import hashlib
import marshal
import os
import sys
from typing import Final

_PATH: Final = os.path.join(
    os.path.dirname(__file__), "__pycache__", f"_dataclass_method_codes.{sys.implementation.cache_tag}.marshal"
)
_codes: dict[bytes, bytes] = {}
_loaded_count = 0


def _load() -> None:
    global _loaded_count
    try:
        with open(_PATH, "rb") as cached:
            _codes.update(marshal.loads(cached.read()))
    except (OSError, ValueError, EOFError, TypeError):
        pass
    _loaded_count = len(_codes)


def _save() -> None:
    if len(_codes) == _loaded_count:
        return
    try:
        os.makedirs(os.path.dirname(_PATH), exist_ok=True)
        temporary: Final = f"{_PATH}.{os.getpid()}"
        with open(temporary, "wb") as out:
            out.write(marshal.dumps(_codes))
        os.replace(temporary, _PATH)
    except OSError:
        pass


def _create_fn(name, args, body, *, globals=None, locals=None, return_type=dataclasses.MISSING):  # noqa: A002
    if locals is None:
        locals = {}  # noqa: A001
    return_annotation = ""
    if return_type is not dataclasses.MISSING:
        locals["__dataclass_return_type__"] = return_type
        return_annotation = "->__dataclass_return_type__"
    joined_body: Final = "\n".join(f"  {line}" for line in body)
    inner: Final = f" def {name}({','.join(args)}){return_annotation}:\n{joined_body}"
    text: Final = f"def __create_fn__({', '.join(locals.keys())}):\n{inner}\n return {name}"
    key: Final = hashlib.blake2b(text.encode(), digest_size=16).digest()
    cached: Final = _codes.get(key)
    if cached is None:
        code = compile(text, "<string>", "exec")
        _codes[key] = marshal.dumps(code)
    else:
        code = marshal.loads(cached)
    namespace: Final[dict[str, object]] = {}
    exec(code, globals, namespace)  # noqa: S102
    return namespace["__create_fn__"](**locals)


def install() -> None:
    if sys.version_info[:2] != (3, 12) or sys.implementation.name != "cpython":
        return
    _load()
    dataclasses._create_fn = _create_fn  # pyright: ignore[reportAttributeAccessIssue]
    atexit.register(_save)
