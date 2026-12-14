from contextlib import closing
from secrets import token_hex
from typing import Final
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from litellm.proxy.agent_discovery.api import create_app
from litellm.proxy.agent_discovery.inventory import Inventory


@pytest.mark.parametrize(
    "stored, status, detail",
    [
        ({"provider": "aws_agentcore"}, 500, "invalid stored discovery data"),
        ({"provider": "aws_agentcore", "region": "us-west-2"}, 409, "source ownership, scope or state conflict"),
    ],
)
def test_invalid_stored_source_is_distinct_from_scope_conflict(
    stored: dict[str, str], status: int, detail: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DISCOVERY_INSTALLATION", raising=False)
    token: Final = token_hex(24)
    with patch("litellm.proxy.agent_discovery.store.Connection") as driver, closing(Inventory("")) as store:
        driver.connect.return_value.execute.return_value.fetchone.return_value = {
            "managed": False,
            "installation": None,
            "config_revision": 0,
            "definition": stored,
        }
        with TestClient(create_app(store, token)) as client:
            response: Final = client.put(
                "/v1/discovery/sources/support",
                headers={"Authorization": "Bearer " + token},
                json={"provider": "aws_agentcore", "region": "us-east-1"},
            )
    assert response.status_code == status, response.text
    assert response.json() == {"detail": detail}


@pytest.mark.parametrize("collection", ["sources", "resources"])
def test_missing_publication_is_not_a_stale_page(collection: str) -> None:
    token: Final = token_hex(24)
    with patch("litellm.proxy.agent_discovery.store.Connection") as driver, closing(Inventory("")) as store:
        row: Final = driver.connect.return_value.execute.return_value.fetchone
        row.side_effect = [None, {"generation": uuid4()}]
        with TestClient(create_app(store, token), headers={"Authorization": "Bearer " + token}) as client:
            path: Final = f"/v1/discovery/{collection}"
            assert client.get(path).status_code == 503
            assert client.get(path, params={"offset": 1, "generation": str(uuid4())}).status_code == 409
