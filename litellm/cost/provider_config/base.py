from pydantic import BaseModel, ConfigDict


class BaseProviderCostMapConfig(BaseModel):
    """What every `<provider>_provider_config` is: the keys only the API serving the model has.

    A key every provider has, such as `supports_prompt_caching` or `supports_tool_choice`, is a flat field on the row.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
