from collections.abc import Iterator
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, gateway_from_environment
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server

from litellm.types.utils import all_litellm_params

_MANAGEMENT_ROUTE: Final = "/config/pass_through_endpoint"
_SERVICE_BODY: Final = MappingProxyType(
    {
        "jsonrpc": "2.0",
        "id": 7,
        "metadata": {"source": "checkout", "tags": ["svc"]},
        "litellm_metadata": {"note": "kept"},
        "tags": ["billing"],
        "user": "u1",
        "timeout": 5,
        "order": {"sku": "a-1"},
        "params": {"q": "hi"},
    }
)
_STRIPPED_BODY: Final = MappingProxyType({k: v for k, v in _SERVICE_BODY.items() if k not in all_litellm_params})


def _echo_body(request: Request) -> Reply:
    return Reply(body=request.body)


@pytest.fixture(scope="module")
def service_proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("passthrough-strip-litellm-params")
    with gateway_from_environment() as base, wire_server(_echo_body) as upstream:
        shared: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        path: Final = directory / "strip-litellm-params.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    **shared,
                    "general_settings": {
                        **shared["general_settings"],
                        "pass_through_endpoints": [
                            {"path": "/svc-as-sent", "target": upstream.url + "/rpc", "strip_litellm_params": False},
                            {"path": "/svc-default", "target": upstream.url + "/rpc"},
                        ],
                    },
                }
            )
        )
        with owned_proxy(base, directory, {}, config=path) as proxy:
            yield Gateway(proxy.client, proxy.key, upstream.url)


def _forwarded(gateway: Gateway, route: str) -> object:
    response: Final = gateway.request("POST", route, dict(_SERVICE_BODY))
    assert response.status_code == 200, response.text
    return response.json()


def test_configured_route_forwards_the_body_as_sent_only_when_it_opts_out(service_proxy: Gateway) -> None:
    assert _forwarded(service_proxy, "/svc-as-sent") == _SERVICE_BODY
    assert _forwarded(service_proxy, "/svc-default") == _STRIPPED_BODY
    assert _STRIPPED_BODY != _SERVICE_BODY


def test_management_route_persists_the_opt_out_across_an_edit_that_omits_it(service_proxy: Gateway) -> None:
    route: Final = "/api-svc"
    payload: Final = {"path": route, "target": service_proxy.upstream_url + "/rpc"}
    created: Final = service_proxy.request("POST", _MANAGEMENT_ROUTE, {**payload, "strip_litellm_params": False})
    assert created.status_code == 200, created.text
    endpoint_id: Final = created.json()["endpoints"][0]["id"]
    assert _forwarded(service_proxy, route) == _SERVICE_BODY

    edited: Final = service_proxy.request("POST", f"{_MANAGEMENT_ROUTE}/{endpoint_id}", payload)
    assert edited.status_code == 200, edited.text
    assert _forwarded(service_proxy, route) == _SERVICE_BODY

    restored: Final = service_proxy.request(
        "POST", f"{_MANAGEMENT_ROUTE}/{endpoint_id}", {**payload, "strip_litellm_params": True}
    )
    assert restored.status_code == 200, restored.text
    assert _forwarded(service_proxy, route) == _STRIPPED_BODY
