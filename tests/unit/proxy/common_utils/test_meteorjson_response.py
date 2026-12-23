import json
from typing import Final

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
