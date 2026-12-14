import io
from unittest.mock import patch

from litellm.proxy.agent_discovery.contracts import Agent, Page
from litellm.proxy.agent_discovery.deadline import read_input


def test_non_ascii_provider_output_survives_ascii_worker_locale() -> None:
    data = io.BytesIO(b'[{"provider":"aws_agentcore","region":"us-east-1"},null]')
    result = io.BytesIO()
    page = Page(agents=(Agent(external_id="demo-abcdefghij", name="Café", version="1"),), cursor=None)
    with (
        patch("sys.stdin", io.TextIOWrapper(data, encoding="ascii")),
        patch("sys.stdout", io.TextIOWrapper(result, encoding="ascii")),
        patch("litellm.proxy.agent_discovery.deadline.read_page", return_value=page),
    ):
        assert read_input() == 0
        assert Page.model_validate_json(result.getvalue()) == page
