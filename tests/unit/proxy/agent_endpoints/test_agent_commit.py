import json
from typing import Final

from litellm.proxy.agent_endpoints.agent_commit import with_decoded_json


def test_an_agents_json_reads_the_same_whether_a_query_returns_text_or_values() -> None:
    values: Final = {
        "agent_card_params": {"name": "a"},
        "litellm_params": {"k": [1]},
        "static_headers": {},
        "object_permission": {"agents": ["b"]},
        "identity": None,
    }
    stored: Final = {"agent_name": "a", "kill_switch": None}
    as_text: Final = {name: json.dumps(value) for name, value in values.items()}
    assert with_decoded_json({**stored, **as_text}) == with_decoded_json({**stored, **values}) == {**stored, **values}
