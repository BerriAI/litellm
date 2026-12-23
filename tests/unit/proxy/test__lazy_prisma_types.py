import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from litellm.proxy._lazy_prisma_types import _LazyPrismaTypes


@pytest.fixture
def lazy_types(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _LazyPrismaTypes:
    generated = tmp_path / "types.py"
    _ = generated.write_text("import builtins\nbuiltins.generated_types_loads += 1\nKeyWhereInput = 'generated'\n")
    monkeypatch.setattr("builtins.generated_types_loads", 0, raising=False)
    spec = importlib.util.spec_from_file_location("prisma.types", generated)
    assert spec is not None
    stand_in = _LazyPrismaTypes(spec)
    monkeypatch.setitem(sys.modules, "prisma", ModuleType("prisma"))
    monkeypatch.setitem(sys.modules, "prisma.types", stand_in)
    return stand_in


def test_names_the_prisma_runtime_reads_do_not_load_the_generated_module(lazy_types: _LazyPrismaTypes) -> None:
    import builtins

    assert lazy_types.SortOrder is not None
    assert lazy_types.HttpConfig is not None
    assert lazy_types.DatasourceOverride is not None
    assert builtins.generated_types_loads == 0  # pyright: ignore[reportAttributeAccessIssue]  # set by the fixture
    assert sys.modules["prisma.types"] is lazy_types


def test_a_generated_name_loads_the_generated_module_once_and_replaces_the_stand_in(
    lazy_types: _LazyPrismaTypes,
) -> None:
    import builtins

    assert lazy_types.KeyWhereInput == "generated"
    assert lazy_types.KeyWhereInput == "generated"
    assert builtins.generated_types_loads == 1  # pyright: ignore[reportAttributeAccessIssue]  # set by the fixture
    assert sys.modules["prisma.types"].KeyWhereInput == "generated"
    assert sys.modules["prisma.types"] is not lazy_types
    assert sys.modules["prisma"].types is sys.modules["prisma.types"]


def test_a_name_the_generated_module_lacks_raises_attribute_error(lazy_types: _LazyPrismaTypes) -> None:
    with pytest.raises(AttributeError):
        _ = lazy_types.NoSuchGeneratedType
