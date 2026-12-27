import json
import os
from collections.abc import Mapping
from typing import Final

import httpx2 as httpx

from litellm.integrations.custom_logger import CustomLogger


class UploadTargetProbe(CustomLogger):
    """Reports the model fields a file upload's pre-call hook receives, then lets the upload through."""

    async def async_pre_call_hook(
        self, user_api_key_dict: object, cache: object, data: Mapping[str, object], call_type: str
    ) -> None:
        if call_type != "acreate_file":
            return
        async with httpx.AsyncClient(trust_env=False) as client:
            response: Final = await client.post(
                os.environ["UPLOAD_TARGET_PROBE_URL"],
                content=json.dumps({"model": data.get("model"), "target_model_names": data.get("target_model_names")}),
            )
            response.raise_for_status()


probe: Final = UploadTargetProbe()
