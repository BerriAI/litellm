from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final

import httpx
import pytest
from pydantic import JsonValue

from tests.integration._support.client import Gateway, Scenario, object_value
from tests.integration._support.process import OwnedState, owned_proxy

UPDATE: Final = "/update/ui_settings"
REGIONS: Final[Sequence[Mapping[str, str]]] = (
    {"name": "US", "url": "https://us.example.com"},
    {"name": "AP", "url": "https://ap.example.com/llm"},
    {"name": "EU", "url": "https://eu.example.com:8443"},
)
REPLACEMENT: Final[Mapping[str, str]] = {"name": "CA", "url": "https://ca.example.com"}


def save(gateway: Gateway, entries: Sequence[Mapping[str, str]], *, key: str | None = None) -> httpx.Response:
    return gateway.request("PATCH", UPDATE, {"gateway_urls": [dict(entry) for entry in entries]}, key=key)


def listed(gateway: Gateway) -> JsonValue:
    return object_value(gateway.get("/get/ui_settings")["values"]).get("gateway_urls")


@pytest.fixture
def saved_regions(gateway: Gateway) -> Iterator[Sequence[Mapping[str, str]]]:
    saved: Final = save(gateway, tuple({**region, "url": region["url"] + "/"} for region in REGIONS))
    assert saved.status_code == 200, saved.text
    yield [dict(region) for region in REGIONS]
    cleared: Final = save(gateway, ())
    assert cleared.status_code == 200, cleared.text


def test_admin_saved_regions_are_listed_in_order_by_every_instance(
    gateway: Gateway, peer: Gateway, saved_regions: Sequence[Mapping[str, str]]
) -> None:
    assert listed(gateway) == saved_regions
    assert listed(peer) == saved_regions


@pytest.mark.parametrize(
    ("entry", "field"),
    [
        pytest.param({"name": " ", "url": "https://us.example.com"}, "name", id="blank-name"),
        pytest.param({"name": "US", "url": "https://us.example.com,https://eu.example.com"}, "url", id="comma-joined"),
        pytest.param({"name": "US", "url": "https://user@us.example.com"}, "url", id="credentials"),
        pytest.param({"name": "US", "url": "https://us.example.com:99999"}, "url", id="port-out-of-range"),
        pytest.param({"name": "US", "url": "ftp://us.example.com"}, "url", id="not-http"),
    ],
)
def test_an_invalid_region_is_refused_and_the_saved_list_stays(
    gateway: Gateway, saved_regions: Sequence[Mapping[str, str]], entry: Mapping[str, str], field: str
) -> None:
    refused: Final = save(gateway, (REPLACEMENT, entry))

    assert refused.status_code == 422, refused.text
    assert [error["loc"] for error in refused.json()["detail"]] == [["gateway_urls", 1, field]]
    assert listed(gateway) == saved_regions


@pytest.mark.parametrize(
    ("allowed_routes", "status"),
    [pytest.param((), 401, id="ordinary-key"), pytest.param((UPDATE,), 403, id="key-scoped-to-the-route")],
)
def test_a_non_admin_key_cannot_change_the_regions(
    gateway: Gateway,
    scenario: Scenario,
    saved_regions: Sequence[Mapping[str, str]],
    allowed_routes: Sequence[str],
    status: int,
) -> None:
    key: Final = scenario.key(user_id=scenario.user(user_role="internal_user"), allowed_routes=list(allowed_routes))

    refused: Final = save(gateway, (REPLACEMENT,), key=key)

    assert refused.status_code == status, refused.text
    assert listed(gateway) == saved_regions


def test_a_comma_joined_gateway_url_variable_is_not_served_as_the_gateway_url(gateway: Gateway, tmp_path: Path) -> None:
    environment: Final = {
        "LITELLM_GATEWAY_URL": "https://us.example.com,https://eu.example.com",
        "PROXY_BASE_URL": "https://llm.example.com",
    }
    with owned_proxy(gateway, tmp_path, environment, state=OwnedState.SHARED_WITH_WORKER) as proxy:
        served: Final = proxy.get("/.well-known/litellm-ui-config")

    assert served["proxy_base_url"] == "https://llm.example.com"
    assert served["gateway_base_url"] is None
