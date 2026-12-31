from typing import Final

from litellm.llms.openai.decisions.guardrail_translation.handler import DecisionsHandler
from litellm.types.utils import CallTypes

guardrail_translation_mappings: Final = {
    CallTypes.decisions: DecisionsHandler,
    CallTypes.adecisions: DecisionsHandler,
    CallTypes.systemone: DecisionsHandler,
    CallTypes.asystemone: DecisionsHandler,
}

__all__ = ["DecisionsHandler", "guardrail_translation_mappings"]
