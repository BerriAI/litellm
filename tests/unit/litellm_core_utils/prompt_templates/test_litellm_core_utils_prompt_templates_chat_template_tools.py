from typing import Final

import pytest

from litellm.litellm_core_utils.get_model_cost_map import (
    GetModelCostMap,
    ModelCostMapReloaded,
    install_model_cost_map,
)
from litellm.litellm_core_utils.prompt_templates.chat_template_tools import (
    chat_template_tool_section,
    has_host_tool_template,
)

_DESCRIBED_FUNCTION: Final = {"name": "f", "description": "é", "parameters": {}}
_BARE_FUNCTION: Final = {"name": "g", "parameters": {}}


# Tool schemas as rendered by render_tools in encoding/encoding_dsv4.py (deepseek-ai/DeepSeek-V4-Flash) and by
# chat_template.jinja (Qwen/Qwen3.5-122B-A10B), both read on Hugging Face on 2026-10-17, and by chat_template.jinja
# (deepseek-ai/DeepSeek-V4.1-Flash) read on 2026-10-29. Grok's template is closed, so its two renderings are the ones
# whose token counts left a constant preamble across seven tool shapes billed by Azure AI Foundry
# grok-4-1-fast-reasoning and xAI grok-4.3 on 2026-10-29
@pytest.mark.parametrize(
    ("model", "rendered"),
    [
        (
            "DeepSeek-V4-Flash-0731",
            '{"name": "f", "description": "é", "parameters": {}}\n{"name": "g", "parameters": {}}',
        ),
        (
            "DeepSeek-V4.1-Flash",
            '{"name": "f", "description": "é", "parameters": {}}\n{"name": "g", "parameters": {}}',
        ),
        (
            "grok-4-1-fast-reasoning",
            '{"name":"f","description":"é","parameters":{}}\n{"name":"g","parameters":{}}',
        ),
        (
            "grok-4.3",
            '{"name": "f", "description": "é", "parameters": {}}\n{"name": "g", "parameters": {}}',
        ),
        (
            "databricks-qwen35-122b-a10b",
            '\n{"type": "function", "function": {"name": "f", "description": "é", "parameters": {}}}'
            '\n{"type": "function", "function": {"name": "g", "parameters": {}}}',
        ),
    ],
)
def test_chat_template_tool_section_renders_schemas_like_the_models_template(model: str, rendered: str):
    section: Final = chat_template_tool_section(model)

    assert section is not None
    assert section.render_tool_schemas((_DESCRIBED_FUNCTION, _BARE_FUNCTION)) == rendered


@pytest.fixture
def checked_in_cost_map() -> None:
    assert isinstance(
        install_model_cost_map(GetModelCostMap.read_local_model_cost_map_bytes()), ModelCostMapReloaded
    )


# Bedrock Mantle xai.grok-4.3 billed each function tool as indented JSON of its parameters under a line with its name and
# description, 1 token over this rendering on 7 tool shapes, through /openai/v1/responses on 2026-12-28. The bare model
# id and the xAI row keep grok-4.3's own rendering
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.parametrize(
    ("model", "rendered", "rendered_by_host"),
    [
        (
            "bedrock_mantle/xai.grok-4.3",
            'f: é\nParameters: {\n  "type": "object"\n}\ng\nParameters: {}',
            True,
        ),
        (
            "bedrock_mantle/us-gov-west-1/xai.grok-4.3",
            'f: é\nParameters: {\n  "type": "object"\n}\ng\nParameters: {}',
            True,
        ),
        ("xai.grok-4.3", '{"name": "f", "description": "é", "parameters": {"type": "object"}}\n{"name": "g"}', False),
        ("xai/grok-4.3", '{"name": "f", "description": "é", "parameters": {"type": "object"}}\n{"name": "g"}', False),
    ],
)
def test_a_row_naming_a_host_tool_template_renders_tools_the_way_that_host_bills_them(
    model: str, rendered: str, rendered_by_host: bool
):
    section: Final = chat_template_tool_section(model)

    assert section is not None
    assert has_host_tool_template(model) is rendered_by_host
    assert section.rendered_by_host is rendered_by_host
    assert (
        section.render_tool_schemas(
            ({"name": "f", "description": "é", "parameters": {"type": "object"}}, {"name": "g"})
        )
        == rendered
    )
