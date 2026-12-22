from pydantic import ConfigDict

from litellm.types.llms.base_model import LiteLLMBaseModel


class BaseProviderCostMapConfig(LiteLLMBaseModel):
    """What every `<provider>_provider_config` is: the keys only the API serving the model has.

    A key every provider has, such as `supports_prompt_caching` or `supports_tool_choice`, is a flat field on the row.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
