"""The bundled Anthropic tokenizer definition, parsed when this module is first imported."""

import json
from importlib import resources
from typing import Final

from pydantic import TypeAdapter

json_data: Final = TypeAdapter(object).validate_json(
    resources.files("litellm.litellm_core_utils.tokenizers").joinpath("anthropic_tokenizer.json").read_bytes()
)
claude_json_str: Final = json.dumps(json_data)
