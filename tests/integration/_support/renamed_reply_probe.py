"""A callback that answers a request whose `user` is `RENAMES_REPLY` with a copy of the reply under another model name."""

from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel

from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth

RENAMES_REPLY: Final = "renames-reply"


class RenamedReplyProbe(CustomLogger):
    async def async_post_call_success_hook(
        self, data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth, response: object
    ) -> object:
        if data.get("user") != RENAMES_REPLY or not isinstance(response, BaseModel):
            return response
        return response.model_copy(update={"model": "named-by-the-hook"})


probe: Final = RenamedReplyProbe()
