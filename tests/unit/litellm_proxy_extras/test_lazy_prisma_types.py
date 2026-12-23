from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest

from litellm_proxy_extras.lazy_prisma_types import _LazyPrismaTypesLoader

_GENERATED = """\
Shared = "shared"
# LiteLLM_BudgetTable types
BudgetWhereInput = Shared + " budget"
# LiteLLM_UserTable types
UserWhereInput = Shared + " user"
"""


def _loaded(tmp_path: Path, source: str) -> ModuleType:
    path: Final = tmp_path / "types.py"
    path.write_text(source, encoding="utf-8")
    loader: Final = _LazyPrismaTypesLoader("generated_types", str(path))
    spec: Final = spec_from_file_location("generated_types", path, loader=loader)
    assert spec is not None
    module: Final = module_from_spec(spec)
    loader.exec_module(module)
    return module


def test_import_runs_only_the_shared_head(tmp_path: Path) -> None:
    module: Final = _loaded(tmp_path, _GENERATED)

    assert module.Shared == "shared"
    assert {"BudgetWhereInput", "UserWhereInput"}.isdisjoint(vars(module))


def test_first_model_type_lookup_runs_every_model_section(tmp_path: Path) -> None:
    module: Final = _loaded(tmp_path, _GENERATED)

    assert module.UserWhereInput == "shared user"
    assert vars(module)["BudgetWhereInput"] == "shared budget"


def test_import_machinery_probes_leave_model_sections_unloaded(tmp_path: Path) -> None:
    module: Final = _loaded(tmp_path, _GENERATED)

    assert not hasattr(module, "__path__")
    assert "BudgetWhereInput" not in vars(module)


def test_unknown_name_raises_attribute_error_after_loading(tmp_path: Path) -> None:
    module: Final = _loaded(tmp_path, _GENERATED)

    with pytest.raises(AttributeError, match="NotGenerated"):
        _ = module.NotGenerated
    assert not hasattr(module, "StillNotGenerated")


def test_file_without_model_sections_runs_whole(tmp_path: Path) -> None:
    module: Final = _loaded(tmp_path, 'Shared = "shared"\nOther = Shared + " other"\n')

    assert vars(module)["Other"] == "shared other"


def test_failed_model_section_load_is_retried_on_the_next_lookup(tmp_path: Path) -> None:
    module: Final = _loaded(tmp_path, 'Shared = "shared"\n# LiteLLM_UserTable types\nraise RuntimeError("disk hiccup")\n')

    with pytest.raises(RuntimeError, match="disk hiccup"):
        _ = module.UserWhereInput
    (tmp_path / "types.py").write_text(_GENERATED, encoding="utf-8")

    assert module.UserWhereInput == "shared user"
