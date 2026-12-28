from pydantic import BaseModel, ConfigDict


class ChatModelCostMapConfig(BaseModel):
    """What every `<provider>_chat_model_config` is: the keys only that provider's models have.

    A key every chat model has, such as `input_cost_per_token` or `supports_vision`, is a flat field on the row.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
