import pytest

import litellm
import litellm.proxy.policy_engine.attachment_registry as attachment_registry_module
import litellm.proxy.policy_engine.policy_registry as policy_registry_module
import litellm.proxy.policy_engine.policy_resolve_endpoints as policy_resolve_endpoints
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.policy_engine.attachment_registry import AttachmentRegistry
from litellm.proxy.policy_engine.policy_registry import PolicyRegistry
from litellm.types.proxy.policy_engine import PolicyResolveRequest


@pytest.fixture
def default_output_with_tag_input_override(monkeypatch):
    policies = PolicyRegistry()
    policies.load_policies(
        {
            "default-output": {
                "guardrails": {"add": ["output-scan"]},
                "pipeline": {"mode": "post_call", "steps": [{"guardrail": "output-scan"}]},
            },
            "custom-input": {
                "guardrails": {"add": ["custom-input-scan"]},
                "pipeline": {"mode": "pre_call", "steps": [{"guardrail": "custom-input-scan"}]},
            },
        }
    )
    attachments = AttachmentRegistry()
    attachments.load_attachments(
        [
            {"policy": "default-output", "scope": "*", "default": True},
            {"policy": "custom-input", "tags": ["custom"]},
        ]
    )
    for module in (policy_registry_module, policy_resolve_endpoints):
        monkeypatch.setattr(module, "get_policy_registry", lambda: policies)
    for module in (attachment_registry_module, policy_resolve_endpoints):
        monkeypatch.setattr(module, "get_attachment_registry", lambda: attachments)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", object())
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            CustomGuardrail(guardrail_name="output-scan", event_hook="post_call"),
            CustomGuardrail(guardrail_name="custom-input-scan", event_hook="pre_call"),
        ],
    )


async def test_resolve_keeps_default_output_pipeline_when_a_tag_overrides_input(
    default_output_with_tag_input_override,
):
    response = await policy_resolve_endpoints.resolve_policies_for_context(
        request=PolicyResolveRequest(tags=["custom"]),
        force_sync=False,
        user_api_key_dict=UserAPIKeyAuth(),
    )

    assert [(match.policy_name, match.matched_via) for match in response.matched_policies] == [
        ("default-output", "default:scope:*"),
        ("custom-input", "tag:custom"),
    ]
    assert response.effective_guardrails == ["custom-input-scan", "output-scan"]
