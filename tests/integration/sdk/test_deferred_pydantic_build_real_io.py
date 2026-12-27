import os
import subprocess
import sys
from typing import Final

import pytest

_ROOT_PROBE: Final = """
from litellm.types.llms.base_model import LiteLLMRootModel


class Probe(LiteLLMRootModel[int]):
    pass


print(Probe.__pydantic_complete__, Probe(1).root, Probe.__pydantic_complete__)
"""

_IMPORT_PROBE: Final = """
import litellm
from litellm.types.integrations.custom_logger_v2 import KeyIdentity, UsageRecord
from pydantic import RootModel
from litellm.types.interactions import Tool, generated

roots = [
    value
    for value in vars(generated).values()
    if isinstance(value, type) and issubclass(value, RootModel) and value.__module__ == generated.__name__
]
built_at_import = [model.__name__ for model in (*roots, KeyIdentity, UsageRecord) if model.__pydantic_complete__]
tool = Tool.model_validate({"type": "google_search"})
usage = UsageRecord.model_validate({})
print(built_at_import, type(tool.root).__name__, tool.model_dump(exclude_none=True), usage == UsageRecord())
"""


def _run_probe(probe: str, defer_pydantic_build: str | None) -> str:
    env: Final = {key: value for key, value in os.environ.items() if key != "DEFER_PYDANTIC_BUILD"}
    overrides: Final = {} if defer_pydantic_build is None else {"DEFER_PYDANTIC_BUILD": defer_pydantic_build}
    result: Final = subprocess.run(
        (sys.executable, "-I", "-c", probe),
        env={**env, **overrides, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return result.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize("defer_pydantic_build", [None, "true", "1", "on"])
def test_litellm_root_models_defer_schema_build_until_first_use(defer_pydantic_build: str | None) -> None:
    assert _run_probe(_ROOT_PROBE, defer_pydantic_build) == "False 1 True"


@pytest.mark.parametrize("defer_pydantic_build", ["false", "0", "off"])
def test_litellm_root_models_build_schema_at_class_creation_when_defer_is_disabled(defer_pydantic_build: str) -> None:
    assert _run_probe(_ROOT_PROBE, defer_pydantic_build) == "True 1 True"


def test_importing_litellm_leaves_interactions_and_logger_record_schemas_for_first_use() -> None:
    assert _run_probe(_IMPORT_PROBE, None) == "[] GoogleSearch {'type': 'google_search'} True"
