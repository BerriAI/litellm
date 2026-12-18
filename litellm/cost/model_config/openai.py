from pydantic import StrictBool

from litellm.cost.model_config.base import BaseModelConfig


class OpenAIModelConfig(BaseModelConfig):
    """A cost map row's `openai_model_config`: what an OpenAI model does on every API that serves it.

    A default is what a new OpenAI model gets when its row leaves the key out. `model_fields_set` holds the keys
    the row wrote, so a row that writes `null` stays unset and a reader can prefer the row's flat value.
    """

    supports_reasoning: StrictBool | None = True

    reasoning_contexts: tuple[str, ...] | None = None
    reasoning_modes: tuple[str, ...] | None = None
