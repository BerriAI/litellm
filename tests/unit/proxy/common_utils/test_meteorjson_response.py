import asyncio
import json
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Final

import httpx
import numpy as np
import pytest
from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field

from litellm.proxy.common_utils.meteorjson_response import (
    MeteorJSONResponse,
    plain_endpoint,
    rendered_model_response,
    rendered_route,
)
from litellm.types.utils import ModelResponse, Usage


def test_route_response_keeps_non_string_keys_and_numpy_values() -> None:
    app: Final = FastAPI()

    @app.get("/payload", response_class=MeteorJSONResponse)
    def payload() -> MeteorJSONResponse:  # pyright: ignore[reportUnusedFunction]  # registered by the decorator
        return MeteorJSONResponse(content={1: "one", "vector": np.array([1.5, 2.5]), "text": "caf\u00e9"})

    response: Final = TestClient(app).get("/payload")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert json.loads(response.content) == {"1": "one", "vector": [1.5, 2.5], "text": "caf\u00e9"}


def _served(result: object) -> tuple[httpx.Response, httpx.Response]:
    app: Final = FastAPI()

    @app.post("/default", response_model=None)
    async def default(fastapi_response: Response) -> object:  # pyright: ignore[reportUnusedFunction]  # registered by the decorator
        fastapi_response.headers["x-litellm-model-id"] = "deployment-1"
        fastapi_response.status_code = 201
        return result

    @app.post("/rendered", response_model=None)
    async def rendered(fastapi_response: Response) -> object:  # pyright: ignore[reportUnusedFunction]  # registered by the decorator
        fastapi_response.headers["x-litellm-model-id"] = "deployment-1"
        fastapi_response.status_code = 201
        return rendered_model_response(result, fastapi_response)

    client: Final = TestClient(app)
    return client.post("/default"), client.post("/rendered")


class _Price(BaseModel):
    model_config = ConfigDict(populate_by_name=True, frozen=True)  # pyright: ignore[reportUnannotatedClassAttribute]  # pydantic config
    cost: Decimal = Field(alias="response_cost")
    created: datetime
    note: str | None = None


class _Tier(Enum):
    priority = "priority"


_CHAT_COMPLETION: Final = ModelResponse(
    id="chatcmpl-1",
    created=1700000000,
    model="gpt-4o",
    choices=[
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "caf\u00e9 \U0001f600",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": 1}'}}
                ],
            },
            "logprobs": {"content": [{"token": "caf", "logprob": -0.25, "bytes": [99, 97, 102], "top_logprobs": []}]},
        }
    ],
    usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
)


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(_CHAT_COMPLETION, id="chat completion model"),
        pytest.param(_CHAT_COMPLETION.model_dump(exclude_none=True), id="dumped chat completion"),
        pytest.param(
            _Price(cost=Decimal("0.5"), created=datetime(2026, 1, 2, 3, 4, 5, 6, tzinfo=timezone.utc)),
            id="aliased model",
        ),
        pytest.param(
            {
                "created": datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
                "cost": Decimal("0.5"),
                "tier": _Tier.priority,
                "nested": _Price(cost=Decimal("2"), created=datetime(2026, 1, 2, tzinfo=timezone.utc)),
                "blocks": ({"type": "text", "text": "hi"},),
                7: None,
            },
            id="dict with values json cannot encode on its own",
        ),
        pytest.param(
            {"logprob": -7.62939453125e-06, "temperature": 1e-05, "big": 2**70, "text": "caf\u00e9"},
            id="dict with small floats and an integer wider than 64 bits",
        ),
        pytest.param(
            _CHAT_COMPLETION.model_copy(update={"system_fingerprint": None, "created": 2**70}),
            id="model with an integer wider than 64 bits",
        ),
    ],
)
def test_rendered_model_response_sends_what_fastapi_sends_for_the_returned_value(result: object) -> None:
    expected, actual = _served(result)

    assert actual.content == expected.content
    assert actual.status_code == expected.status_code == 201
    assert dict(actual.headers) == dict(expected.headers)
    assert actual.headers["x-litellm-model-id"] == "deployment-1"


def test_rendered_model_response_refuses_nan_like_fastapi_does() -> None:
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        _served({"logprob": float("nan")})

    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        _ = rendered_model_response({"logprob": float("nan")}, Response())


def test_rendered_model_response_leaves_a_streaming_response_untouched() -> None:
    stream: Final = StreamingResponse(iter(()), media_type="text/event-stream")

    assert rendered_model_response(stream, Response()) is stream


def test_rendered_route_serves_the_fastapi_body_while_direct_callers_keep_the_plain_result() -> None:
    app: Final = FastAPI()
    served: Final = {"choices": [{"message": {"content": "hi"}}], "created": datetime(2026, 1, 2, tzinfo=timezone.utc)}

    @app.post("/default", response_model=None)
    async def default(fastapi_response: Response) -> object:  # pyright: ignore[reportUnusedFunction]  # registered by the decorator
        fastapi_response.headers["x-litellm-call-id"] = "call-1"
        return served

    @plain_endpoint
    @app.post("/rendered", response_model=None)
    @rendered_route
    async def endpoint(fastapi_response: Response) -> object:
        fastapi_response.headers["x-litellm-call-id"] = "call-1"
        return served

    client: Final = TestClient(app)
    expected: Final = client.post("/default")
    actual: Final = client.post("/rendered")

    assert actual.content == expected.content
    assert dict(actual.headers) == dict(expected.headers)
    assert asyncio.run(endpoint(fastapi_response=Response())) is served
