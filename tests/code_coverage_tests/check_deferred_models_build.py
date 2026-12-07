"""Imports every litellm module and builds every pydantic model it defines.

Deferred models build on first use, so a model with a broken annotation imports fine and then fails a request."""

import importlib
import pkgutil
import sys
import warnings
from collections.abc import Iterator
from typing import Final

from pydantic import BaseModel
from pydantic.errors import PydanticUserError

import litellm

SKIPPED_PREFIXES: Final = ("litellm.scripts.", "litellm.proxy.client.cli.")


def _import_error(module: str) -> str | None:
    try:
        importlib.import_module(module)
    except ImportError as error:
        return f"{module}: {error}"
    return None


def _module_names() -> Iterator[str]:
    for module in pkgutil.walk_packages(litellm.__path__, "litellm.", onerror=lambda _: None):
        if not module.name.startswith(SKIPPED_PREFIXES) and not module.name.endswith(".__main__"):
            yield module.name


def _subclasses(model: type[BaseModel]) -> Iterator[type[BaseModel]]:
    for subclass in model.__subclasses__():
        yield subclass
        yield from _subclasses(subclass)


def build_error(model: type[BaseModel]) -> str | None:
    try:
        model.model_rebuild()
    except (PydanticUserError, NameError, TypeError) as error:
        return f"{model.__module__}.{model.__qualname__}: {error}"
    return None


def main() -> int:
    warnings.simplefilter("ignore")
    not_imported: Final = tuple(filter(None, map(_import_error, _module_names())))
    models: Final = frozenset(model for model in _subclasses(BaseModel) if model.__module__.startswith("litellm"))
    broken: Final = tuple(sorted(filter(None, map(build_error, models))))
    sys.stdout.write("".join(f"skipped {error}\n" for error in not_imported))
    sys.stdout.write(f"built {len(models) - len(broken)} of {len(models)} litellm models\n")
    if not broken:
        return 0
    sys.stderr.write("These models cannot build and would fail on first use:\n" + "\n".join(broken) + "\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
