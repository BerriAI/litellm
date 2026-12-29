import uuid
from collections.abc import Iterator
from itertools import product
from typing import Final

import httpx
import pytest
from integration._support.client import Gateway, gateway_from_environment
from integration._support.hook_counts import STREAMING_SURFACES, provider, send, write_hook_count_config
from integration._support.process import owned_proxy
from integration._support.response_headers_probe import CASE_HEADER
from integration._support.wire import wire_server

pytestmark = pytest.mark.timeout(240)

SUCCESSES: Final = tuple(
    pytest.param(surface, stream, id=f"{surface}-{'stream' if stream else 'json'}")
    for surface, stream in (
        *product(STREAMING_SURFACES, (False, True)),
        ("embedding", False),
        ("speech", False),
        ("transcription", False),
        ("image_generation", False),
    )
)


@pytest.fixture(scope="module")
def headers_proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    tmp_path: Final = tmp_path_factory.mktemp("response-headers-callback")
    with wire_server(provider) as upstream, gateway_from_environment() as rig:
        config: Final = write_hook_count_config(
            tmp_path / "response-headers.yaml",
            upstream.url,
            {
                "callbacks": [
                    "integration._support.response_headers_probe.first",
                    "integration._support.response_headers_probe.second",
                ]
            },
        )
        with owned_proxy(rig, tmp_path, {"STORE_MODEL_IN_DB": "False"}, config=config, workers=2) as proxy:
            yield proxy


def _call(proxy: Gateway, case: str, surface: str, outcome: str, stream: bool = False) -> httpx.Response:
    return send(proxy, surface, outcome, str(uuid.uuid4()), stream=stream, extra_headers={CASE_HEADER: case})


@pytest.mark.parametrize(("surface", "stream"), SUCCESSES)
def test_an_integer_header_value_does_not_fail_a_call_the_provider_answered(
    headers_proxy: Gateway, surface: str, stream: bool
) -> None:
    response: Final = _call(headers_proxy, "integer", surface, "success", stream)
    assert response.status_code == 200, response.text
    assert response.headers.get_list("x-callback-count") == ["5"]


@pytest.mark.parametrize(("surface", "stream"), SUCCESSES)
def test_a_success_carries_one_line_for_a_header_two_callbacks_spell_differently(
    headers_proxy: Gateway, surface: str, stream: bool
) -> None:
    response: Final = _call(headers_proxy, "respelled", surface, "success", stream)
    assert response.status_code == 200, response.text
    assert response.headers.get_list("retry-after") == ["60"]


@pytest.mark.parametrize("surface", ["chat", "embedding", "responses"])
def test_an_error_carries_one_line_for_a_header_two_callbacks_spell_differently(
    headers_proxy: Gateway, surface: str
) -> None:
    response: Final = _call(headers_proxy, "respelled", surface, "failure")
    assert response.status_code == 400, response.text
    assert response.headers.get_list("retry-after") == ["60"]


@pytest.mark.parametrize(("surface", "stream"), SUCCESSES)
def test_a_success_sends_the_cookie_and_browser_headers_a_callback_returns(
    headers_proxy: Gateway, surface: str, stream: bool
) -> None:
    response: Final = _call(headers_proxy, "browser", surface, "success", stream)
    assert response.status_code == 200, response.text
    assert response.headers.get_list("set-cookie") == ["affinity=pod-1"]
    assert response.headers.get_list("access-control-allow-origin") == ["https://app.example.test"]
    assert response.headers.get_list("x-frame-options") == ["SAMEORIGIN"]


@pytest.mark.parametrize("surface", STREAMING_SURFACES)
def test_a_stream_keeps_only_its_own_buffering_headers_when_a_callback_returns_them(
    headers_proxy: Gateway, surface: str
) -> None:
    response: Final = _call(headers_proxy, "stream-owned", surface, "success", stream=True)
    assert response.status_code == 200, response.text
    assert response.headers.get_list("cache-control") == ["no-cache"]
    assert response.headers.get_list("x-accel-buffering") == ["no"]


@pytest.mark.parametrize(
    ("surface", "outcome", "stream", "status"),
    [
        ("chat", "success", False, 200),
        ("chat", "success", True, 200),
        ("messages", "success", True, 200),
        ("responses", "success", True, 200),
        ("speech", "success", False, 200),
        ("chat", "failure", False, 400),
        ("responses", "failure", False, 400),
    ],
)
def test_a_callback_replaces_a_header_the_proxy_set_in_another_spelling(
    headers_proxy: Gateway, surface: str, outcome: str, stream: bool, status: int
) -> None:
    response: Final = _call(headers_proxy, "proxy-named", surface, outcome, stream)
    assert response.status_code == status, response.text
    assert response.headers.get_list("x-litellm-call-id") == ["from-callback"]
