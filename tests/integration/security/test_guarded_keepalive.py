from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from typing import Final

from tests.integration._support.client import Gateway
from tests.integration._support.process import owned_proxy_process


def test_guard_allows_sequential_health_checks_on_the_same_connection(gateway: Gateway, tmp_path: Path) -> None:
    config: Final = tmp_path / "config.yaml"
    config.write_text("general_settings:\n  master_key: os.environ/LITELLM_MASTER_KEY\n")
    with owned_proxy_process(
        gateway,
        tmp_path,
        {"STORE_MODEL_IN_DB": "False"},
        config=config,
        remove_environment=("DATABASE_URL", "DATABASE_URL_READ_REPLICA"),
        database_setup=(),
        extra_arguments=("--reset_pipelined_requests",),
    ) as proxy:
        url: Final = proxy.gateway.client.base_url
        with closing(HTTPConnection(url.host, url.port, timeout=10)) as client:
            client.connect()
            original: Final = client.sock
            assert original is not None
            for _ in range(3):
                client.request("GET", "/health/liveliness")
                with client.getresponse() as response:
                    assert response.status == 200
                    assert response.read()
                assert client.sock is original
