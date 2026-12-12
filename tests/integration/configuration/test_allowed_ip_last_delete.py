import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import Gateway, JsonValue, held, object_value
from integration._support.database import read_rows, scratch_database
from integration._support.process import owned_proxy

CALLER_IP: Final = "127.0.0.1"
OTHER_IP: Final = "198.51.100.7"
WORKER_SYNC_SECONDS: Final = 60
HOLD_SECONDS: Final = 15
GATED_ROUTES: Final = ("/get/allowed_ips", "/v1/models", "/key/list")


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    database_url: str


@pytest.fixture(params=(1, 2), ids=("one-worker", "two-workers"))
def rig(gateway: Gateway, tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[Rig]:
    with (
        scratch_database() as database_url,
        owned_proxy(
            gateway,
            tmp_path,
            {"DATABASE_URL": database_url, "STORE_MODEL_IN_DB": "True"},
            remove_environment=("DATABASE_URL_READ_REPLICA",),
            workers=request.param,
        ) as proxy,
    ):
        yield Rig(proxy, database_url)


def _statuses(proxy: Gateway) -> tuple[tuple[str, int, str], ...]:
    return tuple(
        (route, response.status_code, response.text)
        for route in GATED_ROUTES
        for response in (proxy.request("GET", route),)
    )


def _allowlist(proxy: Gateway) -> tuple[int, JsonValue]:
    response: Final = proxy.request("GET", "/get/allowed_ips")
    return response.status_code, (response.json().get("data") if response.status_code == 200 else response.text)


def _stored_general_settings(database_url: str) -> Mapping[str, JsonValue]:
    rows: Final = read_rows(
        'SELECT param_value FROM "LiteLLM_Config" WHERE param_name = %s',
        ("general_settings",),
        database_url=database_url,
    )
    assert len(rows) == 1, rows
    value: Final = rows[0]["param_value"]
    return object_value(json.loads(value) if isinstance(value, str) else value)


def _listed_on_every_worker(proxy: Gateway, expected: list[str] | None) -> None:
    held(
        lambda: _allowlist(proxy),
        lambda observed: observed == (200, expected),
        holding=HOLD_SECONDS,
        seconds=WORKER_SYNC_SECONDS + HOLD_SECONDS,
    )


def _answered_on_every_worker(proxy: Gateway, expected: int) -> tuple[tuple[str, int, str], ...]:
    return held(
        lambda: _statuses(proxy),
        lambda observed: all(status == expected for _, status, _ in observed),
        holding=HOLD_SECONDS,
        seconds=WORKER_SYNC_SECONDS + HOLD_SECONDS,
    )


def test_allowlist_is_lifted_only_when_its_last_address_is_removed(rig: Rig) -> None:
    assert _allowlist(rig.proxy) == (200, None)
    assert rig.proxy.post("/add/allowed_ip", {"ip": CALLER_IP})["status"] == "success"
    _listed_on_every_worker(rig.proxy, [CALLER_IP])
    assert _stored_general_settings(rig.database_url)["allowed_ips"] == [CALLER_IP]

    removed: Final = rig.proxy.request("POST", "/delete/allowed_ip", {"ip": CALLER_IP})

    assert removed.status_code == 200, removed.text
    assert removed.json() == {"message": f"IP {CALLER_IP} deleted successfully", "status": "success"}
    _answered_on_every_worker(rig.proxy, 200)
    _listed_on_every_worker(rig.proxy, None)
    assert "allowed_ips" not in _stored_general_settings(rig.database_url)

    assert rig.proxy.post("/add/allowed_ip", {"ip": CALLER_IP})["status"] == "success"
    _listed_on_every_worker(rig.proxy, [CALLER_IP])
    assert rig.proxy.post("/add/allowed_ip", {"ip": OTHER_IP})["status"] == "success"
    _listed_on_every_worker(rig.proxy, [CALLER_IP, OTHER_IP])
    assert rig.proxy.post("/delete/allowed_ip", {"ip": CALLER_IP})["status"] == "success"

    refused: Final = _answered_on_every_worker(rig.proxy, 403)
    assert all(f"IP address {CALLER_IP} not allowed" in text for _, _, text in refused), refused
    assert _stored_general_settings(rig.database_url)["allowed_ips"] == [OTHER_IP]
