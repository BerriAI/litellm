import uuid
from typing import Final

from tests.integration._support.client import Gateway, string_value


def test_create_rejects_a_content_filter_whose_regex_does_not_compile(gateway: Gateway) -> None:
    guardrail_name: Final = "content-filter-bad-regex-" + uuid.uuid4().hex
    created: Final = gateway.request(
        "POST",
        "/guardrails",
        {
            "guardrail": {
                "guardrail_name": guardrail_name,
                "litellm_params": {
                    "guardrail": "litellm_content_filter",
                    "mode": "pre_call",
                    "patterns": [{"pattern_type": "regex", "pattern": "([a-z", "name": "bad", "action": "MASK"}],
                },
            }
        },
    )
    stored: Final = gateway.rows(
        'SELECT guardrail_id FROM "LiteLLM_GuardrailsTable" WHERE guardrail_name = %s', (guardrail_name,)
    )
    for row in stored:
        gateway.request("DELETE", f"/guardrails/{string_value(row['guardrail_id'])}")

    assert created.status_code == 400, created.text
    assert "Invalid regex for pattern 'bad'" in created.text
    assert stored == []
