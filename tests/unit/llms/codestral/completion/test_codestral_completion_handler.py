import json
import traceback
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.codestral.completion.handler import CodestralTextCompletion, TextCompletionCodestralError
from litellm.utils import TextCompletionResponse

_LINE_SEPARATED_TEXT: Final = "before\u2028between\u2029after"


def _fim_stream_body(text: str) -> bytes:
    chunks: Final = (
        {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "codestral-latest",
         "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
        {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "codestral-latest",
         "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}]},
    )
    events: Final = "".join(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks)
    return f"{events}data: [DONE]\n\n".encode()


async def _streamed_texts(sync_stream: bool) -> list[str | None]:
    request: Final = {
        "model": "text-completion-codestral/codestral-latest",
        "prompt": "def f(",
        "stream": True,
        "api_key": "codestral-key",
        "max_retries": 0,
    }
    if sync_stream:
        return [chunk.choices[0].text for chunk in litellm.text_completion(**request)]
    return [chunk.choices[0].text async for chunk in await litellm.atext_completion(**request)]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_stream", [True, False])
async def test_fim_stream_keeps_unicode_line_separators_inside_a_delta(
    sync_stream: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://codestral.mistral.ai/v1/fim/completions").mock(
        return_value=httpx.Response(200, content=_fim_stream_body(_LINE_SEPARATED_TEXT))
    )

    texts: Final = await _streamed_texts(sync_stream)

    assert texts == [_LINE_SEPARATED_TEXT, None]
    assert json.loads(route.calls.last.request.content)["stream"] is True


_CANARY: Final = "CANARY-REPLY-TEXT"


def test_process_text_completion_response_keeps_an_unparseable_reply_out_of_the_error() -> None:
    truncated: Final = httpx.Response(
        200,
        content=f'{{"choices": [{{"index": 0, "message": {{"content": "{_CANARY}'.encode(),
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )
    logging_obj: Final = Logging(
        model="codestral-latest",
        messages=[],
        stream=False,
        call_type="text_completion",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="call-id",
        function_id="function-id",
    )

    with pytest.raises(TextCompletionCodestralError) as exc_info:
        CodestralTextCompletion().process_text_completion_response(
            model="codestral-latest",
            response=truncated,
            model_response=TextCompletionResponse(),
            stream=False,
            logging_obj=logging_obj,
            optional_params={},
            api_key="codestral-key",
            data={},
            messages=[],
            print_verbose=lambda _message: None,
            encoding=None,
        )

    assert exc_info.value.status_code == 422
    assert f"200 response could not be parsed (application/json, {len(truncated.content)} bytes)" in str(
        exc_info.value
    )
    assert _CANARY not in str(exc_info.value)
    assert _CANARY not in "".join(traceback.format_exception(exc_info.value))
