import json
from typing import Final

import httpx2 as httpx
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy.common_utils.meteorjson_response import MeteorJSONResponse


def test_route_response_keeps_non_string_keys_and_numpy_values() -> None:
    app: Final = FastAPI()

    @app.get("/payload", response_class=MeteorJSONResponse)
    def payload() -> MeteorJSONResponse:  # pyright: ignore[reportUnusedFunction]  # registered by the decorator
        return MeteorJSONResponse(content={1: "one", "vector": np.array([1.5, 2.5]), "text": "caf\u00e9"})

    response: Final = TestClient(app).get("/payload")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert json.loads(response.content) == {"1": "one", "vector": [1.5, 2.5], "text": "caf\u00e9"}


def _fastapi_response(result: object) -> httpx.Response:
    from fastapi import FastAPI, Response
    from fastapi.testclient import TestClient

    from litellm.proxy.common_utils.meteorjson_response import rendered_model_response

    app: Final = FastAPI()

    @app.post("/default", response_class=MeteorJSONResponse)
    async def default(fastapi_response: Response) -> object:
        fastapi_response.headers["x-litellm-model-id"] = "deployment-1"
        return result

    @app.post("/rendered", response_class=MeteorJSONResponse)
    async def rendered(fastapi_response: Response) -> object:
        fastapi_response.headers["x-litellm-model-id"] = "deployment-1"
        return rendered_model_response(result, fastapi_response)

    client: Final = TestClient(app)
    expected: Final = client.post("/default")
    actual: Final = client.post("/rendered")
    assert actual.content == expected.content
    assert actual.status_code == expected.status_code
    assert dict(actual.headers) == dict(expected.headers)
    return actual


def test_rendered_model_response_matches_what_fastapi_sends_for_an_embedding() -> None:
    from litellm.types.utils import EmbeddingResponse, Usage

    response: Final = _fastapi_response(
        EmbeddingResponse(
            model="text-embedding-3-small",
            data=[{"object": "embedding", "index": 0, "embedding": [0.25, -1.5, 3e-7, 1.0]}],
            usage=Usage(prompt_tokens=3, total_tokens=3),
        )
    )

    assert response.json()["data"][0]["embedding"] == [0.25, -1.5, 3e-7, 1.0]
    assert response.headers["x-litellm-model-id"] == "deployment-1"


def test_rendered_model_response_matches_what_fastapi_sends_for_aliased_and_unset_fields() -> None:
    from datetime import datetime, timezone

    from pydantic import BaseModel, Field

    class Aliased(BaseModel):
        model_config = {"populate_by_name": True, "frozen": True}
        relevance: float = Field(alias="relevance_score")
        created: datetime
        note: str | None = None

    response: Final = _fastapi_response(Aliased(relevance=0.5, created=datetime(2026, 1, 2, tzinfo=timezone.utc)))

    assert response.json() == {"relevance_score": 0.5, "created": "2026-01-02T00:00:00Z", "note": None}


def test_rendered_model_response_leaves_a_plain_dict_to_fastapi() -> None:
    from fastapi import Response

    from litellm.proxy.common_utils.meteorjson_response import rendered_model_response

    result: Final = {"results": [{"index": 0}]}

    assert rendered_model_response(result, Response()) is result
