import traceback
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.anthropic.completion.transformation import AnthropicTextConfig, AnthropicTextError
from litellm.types.utils import ModelResponse

_CANARY: Final = "CANARY-REPLY-TEXT"


def test_transform_response_keeps_an_unparseable_reply_out_of_the_error() -> None:
    truncated: Final = httpx.Response(
        200,
        content=f'{{"type": "completion", "completion": "{_CANARY}'.encode(),
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )
    logging_obj: Final = Logging(
        model="claude-2.1",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="call-id",
        function_id="function-id",
    )

    with pytest.raises(AnthropicTextError) as exc_info:
        AnthropicTextConfig().transform_response(
            model="claude-2.1",
            raw_response=truncated,
            model_response=ModelResponse(),
            logging_obj=logging_obj,
            request_data={},
            messages=[{"role": "user", "content": "hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

    assert exc_info.value.status_code == 200
    assert "200 response could not be parsed" in str(exc_info.value)
    assert _CANARY not in str(exc_info.value)
    assert _CANARY not in "".join(traceback.format_exception(exc_info.value))
