from typing import Final

import pytest

from litellm.proxy.common_utils.token_count_strict_tools import azure_responses_billed_tool


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "web_search"},
        {"type": "file_search", "vector_store_ids": ["vs_1"]},
        {"type": "mcp", "server_label": "docs", "server_url": "https://mcp.example.com"},
    ],
)
def test_a_hosted_tool_is_counted_as_sent(tool: dict[str, object]) -> None:
    billed: Final = azure_responses_billed_tool(tool)

    assert billed == tool
