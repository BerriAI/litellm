from collections.abc import Iterator
from typing import Final

import pytest

from tests.integration._support.client import Gateway, gateway_from_environment
from tests.integration._support.process import owned_proxy
from tests.integration.spend.dec1_spend_support import proxy_config


@pytest.fixture(scope="module")
def ledger_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    """An owned proxy that puts every request on the SpendLogs ledger, which is opt-in since #58604."""
    directory: Final = tmp_path_factory.mktemp("dec1-ledger")
    config: Final = proxy_config(directory, general_settings={"use_spend_logs_ledger": True})
    with gateway_from_environment() as shared, owned_proxy(shared, directory, {}, config=config) as owned:
        yield owned
