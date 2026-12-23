"""The generated ``prisma/types.py`` is hundreds of thousands of lines of TypedDicts that only a type checker reads,
and running it costs seconds and hundreds of MB in every process that imports ``prisma``. This runs the shared head
of that file, which ``prisma`` itself imports names from, and the per-model rest on the first lookup of any other
name."""

from __future__ import annotations

import re
import sys
import threading
from collections.abc import Sequence
from importlib.machinery import ModuleSpec, PathFinder, SourceFileLoader
from itertools import takewhile
from types import ModuleType
from typing import Final, final

_PRISMA_TYPES: Final = "prisma.types"
_FIRST_MODEL_SECTION: Final = re.compile(r"# \w+ types\n")


def _shared_head(path: str) -> str | None:
    with open(path, encoding="utf-8") as source:
        head: Final = "".join(takewhile(lambda line: _FIRST_MODEL_SECTION.fullmatch(line) is None, source))
        return head if next(source, None) is not None else None


@final
class _LazyPrismaTypesLoader(SourceFileLoader):
    def exec_module(self, module: ModuleType) -> None:
        head: Final = _shared_head(self.path)
        if head is None:
            super().exec_module(module)
            return
        exec(compile(head, self.path, "exec"), module.__dict__)  # noqa: S102  # the head of the file this loader owns
        run_whole_file: Final = super().exec_module
        lock: Final = threading.RLock()
        namespace: Final = module.__dict__
        rest_started: Final = threading.Event()

        def load_rest_on_first_use(name: str) -> object:
            if name.startswith("__"):
                raise AttributeError(name)
            with lock:
                if not rest_started.is_set():
                    rest_started.set()
                    try:
                        run_whole_file(module)
                    except BaseException:
                        rest_started.clear()
                        raise
                try:
                    value: Final[object] = namespace[name]
                except KeyError:
                    raise AttributeError(f"module {module.__name__!r} has no attribute {name!r}") from None
                return value

        namespace["__getattr__"] = load_rest_on_first_use


@final
class _LazyPrismaTypesFinder:
    @staticmethod
    def find_spec(
        fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        if fullname != _PRISMA_TYPES:
            return None
        spec: Final = PathFinder.find_spec(fullname, path, target)
        if spec is not None and type(spec.loader) is SourceFileLoader:
            spec.loader = _LazyPrismaTypesLoader(spec.loader.name, spec.loader.path)
        return spec


PRISMA_CLI_WITH_DEFERRED_MODEL_TYPES: Final = (
    "import sys; from litellm_proxy_extras.lazy_prisma_types import defer_prisma_model_types; "
    "defer_prisma_model_types(); from prisma.cli import main; sys.exit(main())"
)


def defer_prisma_model_types() -> None:
    if _PRISMA_TYPES not in sys.modules and _LazyPrismaTypesFinder not in sys.meta_path:
        sys.meta_path.insert(0, _LazyPrismaTypesFinder)
