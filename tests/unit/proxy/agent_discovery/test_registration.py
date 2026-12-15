from typing import Final

import pytest

from litellm.proxy.agent_discovery.contracts import Source
from litellm.proxy.agent_discovery.registration import Targets, registration

AWS: Final = Source(
    provider="aws_agentcore", account="123456789012", region="us-east-1", identity_ref="qa", name="prod"
)
FOUNDRY: Final = Source(
    provider="azure_foundry", account="finance", project="Azure.Project", identity_ref="qa", name="azure"
)
VERTEX: Final = Source(
    provider="vertex_ai", region="us-east1", project="finance", project_number="123", identity_ref="qa", name="vertex"
)
ARN: Final = AWS.runtime_prefix + "Billing-abcdefghij"
ENGINE: Final = "projects/123/locations/us-east1/reasoningEngines/1"


def test_all_exact_aliases_survive_failed_scan():
    target: Final = {"model": "bedrock/agentcore/" + ARN}
    short: Final = {"model": "agentcore/" + ARN, "custom_llm_provider": "bedrock"}
    assert registration(AWS, ARN, {"Second": target, "First": short}, False) == "Registered as First, Second"


@pytest.mark.parametrize(
    "targets,fresh,expected",
    [
        (None, True, "Unknown. Registration lookup unavailable"),
        ({}, False, "Unknown. Stale source"),
        ({"Local": {}}, True, "No matching registration"),
        ({"Azure": {"model": "azure_ai/agents/Billing"}}, True, "No matching registration"),
        (
            {"Staging": {"model": "bedrock/agentcore/" + ARN.replace("us-east-1", "us-east-2")}},
            True,
            "No matching registration",
        ),
    ],
)
def test_negative_result_requires_complete_evidence(targets: Targets | None, fresh: bool, expected: str):
    assert registration(AWS, ARN, targets, fresh) == expected


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("azure_ai/agents/Billing:2", "Registered as Support (version 2)"),
        ("agents/Billing:2", "Registered as Support (version 2)"),
        ("azure_ai/agents/Billing:", "Registered as Support"),
        ("agents/Billing", "Registered as Support"),
    ],
)
@pytest.mark.parametrize("suffix", ["", "/openai/v1", "?api-version=preview"])
def test_named_foundry_reference_preserves_version_pin(model: str, expected: str, suffix: str):
    targets: Final = {
        "Support": {
            "model": model,
            "custom_llm_provider": "azure_ai",
            "api_base": "https://finance.services.ai.azure.com/api/projects/Azure.Project" + suffix,
        },
        "Classic": {"model": "azure_ai/agents/asst_Billing"},
    }
    assert registration(FOUNDRY, FOUNDRY.scope + "/Billing", targets, True) == expected
    targets["Support"]["api_base"] = "https://finance.services.ai.azure.com/api/projects/azure.project"
    assert registration(FOUNDRY, FOUNDRY.scope + "/Billing", targets, True) == "Unknown. Unresolved registration"


@pytest.mark.parametrize(
    "project,location,expected",
    [
        ("finance", "us-east1", "Registered as Billing"),
        ("123", "us-east1", "Registered as Billing"),
        (123, "us-east1", "Registered as Billing"),
        ("123", None, "Unknown. Unresolved registration"),
        ("123", "us-west1", "No matching registration"),
        ("222", "us-east1", "No matching registration"),
    ],
)
@pytest.mark.parametrize("model", ["vertex_ai/agent_engine/1", "agent_engine/1"])
def test_vertex_short_id_requires_project_and_region(
    project: int | str, location: str | None, expected: str, model: str
):
    params: Final = {
        "custom_llm_provider": "vertex_ai",
        "model": model,
        "vertex_project": project,
        "vertex_location": location,
    }
    assert registration(VERTEX, ENGINE, {"Billing": params}, True) == expected


def test_vertex_uses_first_explicit_string_location():
    params: Final = {
        "model": "vertex_ai/agent_engine/1",
        "vertex_project": "123",
        "vertex_location": 1,
        "vertex_ai_location": "us-east1",
    }
    assert registration(VERTEX, ENGINE, {"Billing": params}, True) == "Registered as Billing"
