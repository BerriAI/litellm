"""A callback that, going by the request's `user`, renames the model in a copy of the reply or blocks the reply."""

from collections.abc import Mapping
from typing import Final

from fastapi import HTTPException
from pydantic import BaseModel

from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth

RENAMES_REPLY: Final = "renames-reply"
BLOCKS_REPLY: Final = "blocks-reply"


class RenamedReplyProbe(CustomLogger):
    async def async_post_call_success_hook(
        self, data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth, response: object
    ) -> object:
        if data.get("user") == BLOCKS_REPLY:
            raise HTTPException(status_code=400, detail="blocked by the hook")
        if data.get("user") != RENAMES_REPLY or not isinstance(response, BaseModel):
            return response
        return response.model_copy(update={"model": "named-by-the-hook"})


probe: Final = RenamedReplyProbe()
