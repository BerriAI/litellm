import datetime

import httpx
import openai
import pytest
import respx
from openai._utils._json import openapi_dumps as sdk_openapi_dumps
from pydantic import BaseModel

import litellm.llms.openai.common_utils  # noqa: F401  # pyright: ignore[reportUnusedImport]  # installs the encoder


class _Detail(BaseModel):
    level: str = "high"
    unset: int = 0


_BODIES = {
    "plain_json": {
        "model": "gpt-4o",
        "temperature": 0.25,
        "stream": False,
        "stop": None,
        "messages": [{"role": "user", "content": [{"type": "text", "text": 'h\u00e9llo \U0001f600 "quoted"\n\x00'}]}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "enum": [1, 2]}}}],
    },
    "datetime": {"created": datetime.datetime(2026, 1, 2, 3, 4, 5, 6, tzinfo=datetime.timezone.utc)},
    "pydantic_model": {"detail": _Detail(level="low")},
    "integer_key": {"logit_bias": {50256: -100}},
    "integer_past_64_bits": {"seed": 2**70},
}


@pytest.mark.parametrize("body", _BODIES.values(), ids=_BODIES.keys())
def test_the_openai_client_sends_the_bytes_the_sdk_encoder_would(body: dict[str, object]) -> None:
    with respx.mock() as upstream:
        route = upstream.post("https://upstream.invalid/v1/echo").mock(return_value=httpx.Response(200, json={}))
        client = openai.OpenAI(api_key="unused", base_url="https://upstream.invalid/v1", max_retries=0)
        client.post("/echo", body=body, cast_to=httpx.Response)
    assert route.calls.last.request.content == sdk_openapi_dumps(body)
