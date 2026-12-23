"""Checks in these modules decide behavior, so they must not be assert statements: python -O drops those."""

import ast
import inspect
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.llms.topaz.image_variations.transformation import TopazImageVariationConfig
from litellm.proxy.guardrails.guardrail_hooks.pangea import pangea

ROOT: Final = Path(litellm.__file__).parent
CHECKED: Final = (
    "proxy/hooks/prompt_injection_detection.py",
    "proxy/guardrails/guardrail_hooks/pangea/pangea.py",
    "llms/topaz/image_variations/transformation.py",
    "litellm_core_utils/llm_cost_calc/utils.py",
    "llms/vertex_ai/cost_calculator.py",
)


@pytest.mark.parametrize("module", CHECKED)
def test_checked_module_holds_no_assert_statement(module: str) -> None:
    tree: Final = ast.parse((ROOT / module).read_text())

    assert [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)] == []


def _compiled(function: object, optimize: int) -> object:
    namespace: Final = dict(vars(inspect.getmodule(function)))
    exec(  # noqa: S102  # compiles the module's own source at this optimize level, as -O and -OO do
        compile(inspect.getsource(function), "<optimized>", "exec", optimize=optimize), namespace
    )
    return namespace


@pytest.mark.parametrize("optimize", [0, 1, 2])
def test_topaz_size_must_be_width_by_height_at_every_optimize_level(optimize: int) -> None:
    namespace: Final = _compiled(TopazImageVariationConfig, optimize)

    with pytest.raises(ValueError, match="size must be in the format of widthxheight"):
        namespace["TopazImageVariationConfig"]().map_openai_params(
            non_default_params={"size": "1x2x3"}, optional_params={}, model="topaz", drop_params=False
        )


@pytest.mark.parametrize("optimize", [0, 1, 2])
def test_pangea_refuses_more_than_one_prompt_message_at_every_optimize_level(optimize: int) -> None:
    namespace: Final = _compiled(pangea._TextCompletionRequest, optimize)
    request: Final = namespace["_TextCompletionRequest"](body={"prompt": "hi"})

    with pytest.raises(ValueError, match="expected exactly one"):
        request.update_original_body([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])
