import copy
import json
from collections.abc import Mapping
from typing import Final

import httpx2 as httpx
import respx

import litellm

FIRST: Final = {"type": "thinking", "thinking": "Linz?", "signature": "sig-one"}
SECOND: Final = {"type": "thinking", "thinking": "Yes, Linz.", "signature": "sig-two"}
PLACED: Final = [FIRST, {**SECOND, "text_offset": 5}]
TURN: Final = {"role": "assistant", "content": "Plan.Done.", "thinking_blocks": PLACED}
FORWARDED_TURN: Final = {
    **TURN,
    "thinking_blocks": [FIRST, SECOND],
    "provider_specific_fields": {"thinking_text_offsets": [None, 5]},
}
MESSAGES: Final = [{"role": "user", "content": "q"}, TURN, {"role": "user", "content": "next"}]
WRITTEN: Final = [FIRST, {"type": "text", "text": "Plan."}, SECOND, {"type": "text", "text": "Done."}]
UPSTREAM: Final = "https://upstream.example.com"
REPLY: Final = {
    "id": "x",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "type": "message",
    "role": "assistant",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "input_tokens": 1, "output_tokens": 1},
}


def assistant_turn_sent_upstream(model: str, turn: Mapping[str, object] = TURN, **params: str) -> dict[str, object]:
    with respx.mock(assert_all_called=False) as router:
        route: Final = router.post(url__startswith=UPSTREAM).mock(return_value=httpx.Response(200, json=REPLY))
        litellm.completion(
            model=model,
            messages=copy.deepcopy([MESSAGES[0], turn, MESSAGES[2]]),
            api_base=UPSTREAM,
            num_retries=0,
            **{"api_key": "k", **params},
        )
        return json.loads(route.calls.last.request.content)["messages"][1]
