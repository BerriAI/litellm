from typing import Final
from unittest.mock import Mock, call

import pytest

from litellm.proxy.agent_discovery.cloud import _runtimes


@pytest.mark.parametrize("protocol", ["A2A", "HTTP", "AGUI", None, "changed", "absent", "empty", "null"])
def test_runtime_protocol_and_version(protocol: str | None) -> None:
    client: Final = Mock()
    support: Final = {"agentRuntimeId": "support-abcdefghij", "agentRuntimeVersion": "1"}
    tools: Final = {"agentRuntimeId": "tools-0123456789", "agentRuntimeVersion": "1"}
    client.list_agent_runtimes.return_value = {"agentRuntimes": [support, tools]}
    if protocol == "absent":
        client.list_agent_runtimes.return_value = {}
    elif protocol == "empty":
        client.list_agent_runtimes.return_value = {"agentRuntimes": []}
    client.get_agent_runtime.side_effect = [
        {
            **support,
            "agentRuntimeVersion": "2" if protocol == "changed" else "1",
            "protocolConfiguration": None if protocol == "null" else {"serverProtocol": protocol},
        }
        if protocol
        else {},
        {**tools, "protocolConfiguration": {"serverProtocol": "MCP"}},
    ]
    if protocol in (None, "changed", "absent", "null"):
        with pytest.raises(ValueError, match=r"invalid runtime|runtime changed|unknown agent runtime"):
            _runtimes(client, "next")
        assert client.get_agent_runtime.call_count == (0 if protocol == "absent" else 1)
        return
    listing: Final = _runtimes(client, "next")
    client.list_agent_runtimes.assert_called_once_with(maxResults=4, nextToken="next")
    if protocol == "empty":
        client.get_agent_runtime.assert_not_called()
        assert listing == {"agentRuntimes": [], "nextToken": None}
    else:
        assert listing == {"agentRuntimes": [{**support, "agentRuntimeName": None}], "nextToken": None}
        assert client.get_agent_runtime.call_args_list == [call(**support), call(**tools)]


@pytest.mark.parametrize(
    "row",
    [
        None,
        {},
        1,
        {"agentRuntimeId": "demo-abcdefghij"},
        {"agentRuntimeId": 2, "agentRuntimeVersion": "1"},
        {"agentRuntimeId": "demo-abcdefghij", "agentRuntimeVersion": "0"},
        {"agentRuntimeId": "demo-abcdefghij", "agentRuntimeVersion": True},
        {"agentRuntimeId": "demo-abcdefghij", "agentRuntimeVersion": "123456"},
    ],
)
def test_invalid_listing_never_starts_detail_reads(row: object) -> None:
    class Client:
        def list_agent_runtimes(self, **kwargs: object) -> object:
            return {"agentRuntimes": [{"agentRuntimeId": "demo-abcdefghij", "agentRuntimeVersion": "1"}, row]}

        def get_agent_runtime(self, **kwargs: object) -> object:
            pytest.fail("detail read before validating the full listing")

    with pytest.raises(ValueError, match=r"invalid runtime"):
        _runtimes(Client(), None)
