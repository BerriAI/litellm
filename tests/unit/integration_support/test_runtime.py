from __future__ import annotations

import os
from typing import Final

from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy.deps.database import get_database
from tests.integration._support.runtime import worker_readiness


def test_worker_readiness_route_answers_with_the_product_readiness_body_and_worker_pid() -> None:
    app: Final = FastAPI()
    app.add_api_route("/health/integration-readiness", worker_readiness, include_in_schema=False)
    app.dependency_overrides[get_database] = lambda: None

    response: Final = TestClient(app).get("/health/integration-readiness")

    assert response.status_code == 200, response.text
    assert response.json() == {"status": "healthy", "db": "Not connected"}, response.text
    assert response.headers["x-integration-worker-pid"] == str(os.getpid())
