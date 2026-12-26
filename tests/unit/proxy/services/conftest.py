from typing import Final

import pytest

from litellm.proxy.services.relay_endpoints import relay_router, service_relay, service_tunnels
from tests.unit.proxy.agent_sessions.running_proxy import Proxy, proxy  # noqa: F401  # fixture
from tests.unit.proxy.rust_auth_stores import rust_auth_stores  # noqa: F401  # fixture
from tests.unit.proxy.services.stand_in_api import EVERYTHING, HEADER, Api, grants


@pytest.fixture
def api(proxy: Proxy) -> Api:  # noqa: F811  # fixture
    running: Final = Api()
    proxy.app.router.routes.pop()
    proxy.app.include_router(relay_router)
    proxy.app.dependency_overrides[service_relay] = running.relay
    tunnels: Final = running.tunnels()
    proxy.app.dependency_overrides[service_tunnels] = lambda: tunnels
    running.services = [{"name": "stripe", "url": "https://api.example.com", "auth": [HEADER], "allow": EVERYTHING}]
    proxy.grant(services=["stripe"])
    grants(proxy, agent=["stripe"], team=["stripe"])
    return running
