import dataclasses
import datetime
from typing import Final

import httpx
import openai
import pytest
import respx
from openai._utils._json import openapi_dumps as sdk_openapi_dumps
from pydantic import BaseModel, ConfigDict

import litellm.llms.openai.common_utils  # noqa: F401  # pyright: ignore[reportUnusedImport]  # installs the encoder


class _Detail(BaseModel):
    model_config = ConfigDict(frozen=True)

    level: str = "high"
    unset: int = 0


@dataclasses.dataclass
class _Point:
    x: int = 1


_BODIES: Final = {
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
        route: Final = upstream.post("https://upstream.invalid/v1/echo").mock(return_value=httpx.Response(200, json={}))
        client: Final = openai.OpenAI(api_key="unused", base_url="https://upstream.invalid/v1", max_retries=0)
        client.post("/echo", body=body, cast_to=httpx.Response)
    assert route.calls.last.request.content == sdk_openapi_dumps(body)


@pytest.mark.parametrize(
    "value",
    [_Point(), datetime.date(2026, 1, 2), datetime.time(3, 4, 5), {1, 2}, b"raw"],
    ids=["dataclass", "date", "time", "set", "bytes"],
)
def test_a_value_the_sdk_encoder_rejects_is_still_rejected_before_any_request_is_sent(value: object) -> None:
    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.post("https://upstream.invalid/v1/echo").mock(return_value=httpx.Response(200, json={}))
        client: Final = openai.OpenAI(api_key="unused", base_url="https://upstream.invalid/v1", max_retries=0)
        with pytest.raises(TypeError):
            client.post("/echo", body={"value": value}, cast_to=httpx.Response)
    assert not route.called
