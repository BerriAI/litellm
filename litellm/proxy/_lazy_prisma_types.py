"""
Keeps the generated `prisma.types` module out of memory until something reads a generated type at runtime.

`prisma/types.py` is tens of thousands of TypedDict classes that prisma and litellm only use in annotations,
yet `import prisma` executes all of it. The stand-in below defines the few names prisma imports by value and
loads the real module on the first lookup of anything else.
"""

import datetime
import importlib.util
import sys
import threading
from collections.abc import Callable, Mapping
from importlib.machinery import ModuleSpec, PathFinder
from pathlib import Path
from types import ModuleType
from typing import Final, Literal, TypeAlias, final

import httpx
from typing_extensions import ReadOnly, TypedDict, override

from litellm._logging import verbose_proxy_logger

_MODULE_NAME: Final = "prisma.types"

SortMode: TypeAlias = Literal["default", "insensitive"]
SortOrder: TypeAlias = Literal["asc", "desc"]
MetricsFormat: TypeAlias = Literal["json", "prometheus"]


class _DatasourceOverrideOptional(TypedDict, total=False):
    env: ReadOnly[str]
    name: ReadOnly[str]


class DatasourceOverride(_DatasourceOverrideOptional):
    url: ReadOnly[str]


class HttpConfig(TypedDict, total=False):
    app: ReadOnly[Callable[[Mapping[str, object], object], object]]
    http1: ReadOnly[bool]
    http2: ReadOnly[bool]
    limits: ReadOnly[httpx.Limits]
    timeout: ReadOnly[float | httpx.Timeout | None]
    trust_env: ReadOnly[bool]
    max_redirects: ReadOnly[int]


Serializable: TypeAlias = (
    bool
    | float
    | int
    | str
    | datetime.datetime
    | list["Serializable"]
    | dict[None, "Serializable"]
    | dict[bool, "Serializable"]
    | dict[float, "Serializable"]
    | dict[int, "Serializable"]
    | dict[str, "Serializable"]
    | None
)

_EAGER_NAMES: Final[Mapping[str, object]] = {
    "SortMode": SortMode,
    "SortOrder": SortOrder,
    "MetricsFormat": MetricsFormat,
    "_DatasourceOverrideOptional": _DatasourceOverrideOptional,
    "DatasourceOverride": DatasourceOverride,
    "HttpConfig": HttpConfig,
    "Serializable": Serializable,
}


@final
class _LazyPrismaTypes(ModuleType):
    def __init__(self, spec: ModuleSpec) -> None:
        super().__init__(_MODULE_NAME)
        self.__file__ = spec.origin
        self.__package__ = "prisma"
        self.__dict__.update(_EAGER_NAMES)
        self._lazy_spec: Final = spec
        self._lazy_lock: Final = threading.Lock()
        self._lazy_real: ModuleType | None = None

    def _load_real_module(self, requested_name: str) -> ModuleType:
        with self._lazy_lock:
            if self._lazy_real is not None:
                return self._lazy_real
            loader: Final = self._lazy_spec.loader
            if loader is None:
                raise ImportError(f"no loader for {_MODULE_NAME}")
            verbose_proxy_logger.debug(
                "Loading the generated prisma.types module because %r was read at runtime", requested_name
            )
            real: Final = importlib.util.module_from_spec(self._lazy_spec)
            sys.modules[_MODULE_NAME] = real
            try:
                loader.exec_module(real)
            except BaseException:
                sys.modules[_MODULE_NAME] = self
                raise
            package: Final = sys.modules.get("prisma")
            if package is not None:
                package.__dict__["types"] = real
            self._lazy_real = real
            return real

    @override
    def __getattr__(self, name: str) -> object:
        if name.startswith("_lazy_") or (name.startswith("__") and name.endswith("__")):
            raise AttributeError(f"module {_MODULE_NAME!r} has no attribute {name!r}")
        return getattr(self._load_real_module(name), name)  # pyright: ignore[reportAny]  # generated names are untyped


def _find_generated_types_spec() -> ModuleSpec | None:
    try:
        package_spec: Final = importlib.util.find_spec("prisma")
    except (ImportError, ValueError):
        return None
    if package_spec is None or package_spec.submodule_search_locations is None:
        return None
    locations: Final = tuple(package_spec.submodule_search_locations)
    if not any((Path(location) / "types.py").is_file() for location in locations):
        return None
    return PathFinder.find_spec(_MODULE_NAME, locations)


def install_lazy_prisma_types() -> bool:
    if _MODULE_NAME in sys.modules or "prisma" in sys.modules:
        return False
    spec: Final = _find_generated_types_spec()
    if spec is None:
        return False
    sys.modules[_MODULE_NAME] = _LazyPrismaTypes(spec)
    return True
