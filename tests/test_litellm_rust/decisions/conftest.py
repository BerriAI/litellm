from collections.abc import Generator

import pytest

from litellm.rust_bridge.catalog import Route
from tests.test_litellm_rust.decisions.data import REPLIES, Format
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec
from tests.test_litellm_rust.support.routing import native_route


@pytest.fixture(params=("openai", "system_one"))
def request_format(request: pytest.FixtureRequest) -> Format:
    return "openai" if request.param == "openai" else "system_one"


@pytest.fixture
def server(recording_server: RecordingServer, request_format: Format) -> RecordingServer:
    recording_server.default_response = ResponseSpec(body=dict(REPLIES[request_format]))
    return recording_server


@pytest.fixture(autouse=True)
def native() -> Generator[None]:
    with native_route(Route.DECISIONS):
        yield
