import pytest

from litellm.proxy.agent_discovery.cloud import read_page
from litellm.proxy.agent_discovery.contracts import Source
from tests.integration.agent_discovery.emulator import emulator as emulator


@pytest.mark.usefixtures("emulator")
def test_agentcore_uses_the_sdk_to_list_an_empty_scope() -> None:
    page = read_page(Source(provider="aws_agentcore", region="us-east-1"), None)
    assert page.agents == () and page.cursor is None
