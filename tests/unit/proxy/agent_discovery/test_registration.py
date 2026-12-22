from collections.abc import Mapping
from typing import Final
from urllib.parse import quote

import pytest

from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.registration import Target, registration

AWS: Final = DiscoverySource(
    provider="aws_agentcore", account="123456789012", region="us-east-1", identity_ref="qa", name="prod"
)
FOUNDRY: Final = DiscoverySource(
    provider="azure_foundry", account="finance", project="Azure.Project", identity_ref="qa", name="azure"
)
VERTEX: Final = DiscoverySource(
    provider="vertex_ai", region="us-east1", project="finance", project_number="123", identity_ref="qa", name="vertex"
)
ARN: Final = AWS.runtime_prefix + "Billing-abcdefghij"
FOUNDRY_URL: Final = "https://finance.services.ai.azure.com/api/projects/Azure.Project"
ENGINE: Final = "projects/123/locations/us-east1/reasoningEngines/1"


def match(
    source: DiscoverySource, external_id: str, agents: Mapping[str, Mapping[str, object]] | None, fresh: bool = True
) -> str:
    targets: Final = None if agents is None else {alias: Target(params) for alias, params in agents.items()}
    return registration(source, external_id, targets, fresh)


def test_all_exact_aliases_survive_failed_scan():
    target: Final = {"model": "bedrock/agentcore/" + ARN, "custom_llm_provider": "bedrock"}
    short: Final = {"model": "agentcore/" + ARN, "custom_llm_provider": "bedrock"}
    assert match(AWS, ARN, {"Second": target, "First": short}, False) == "Registered as First, Second"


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
def test_negative_result_requires_complete_evidence(
    targets: Mapping[str, Mapping[str, object]] | None, fresh: bool, expected: str
):
    assert match(AWS, ARN, targets, fresh) == expected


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
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", targets) == expected
    other: Final = {
        **targets["Support"],
        "api_base": "https://finance.services.ai.azure.com/api/projects/azure.project",
    }
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", {"Support": other}) == "Unknown. Unresolved registration"


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://finance.services.ai.azure.com/api/projects/Azure.Project/openai/extra",
        "https://finance.services.ai.azure.com/api/projects/Azure.Project%2Fopenai",
        "https://finance.services.ai.azure.com/api/projects//Azure.Project",
        "https://finance.services.ai.azure.com/api/projects/Azure.Project#ambiguous",
        "https://finance.services.ai.azure.com/api/projects/Azure.Project#",
        "https://finance.services.ai.azure.com:443/api/projects/Azure.Project",
        "https://finance.services.ai.azure.com:/api/projects/Azure.Project",
        "https://@finance.services.ai.azure.com/api/projects/Azure.Project",
        "http://finance.services.ai.azure.com/api/projects/Azure.Project",
        "https://finance.services.ai.azure.com/api/projects/Azure.Project/openai/api/projects/Other",
        "https://finance.services.ai.azure.com/api/projects/Other/../Azure.Project",
        "https://finance.services.ai.azure.com/api/projects/Azure.Project/./openai",
        "https://finance.services.ai.azure.com/api/projects/..",
        "https://finance.services.ai.azure.com/api/projects/Other:version",
        "https://fin_ance.services.ai.azure.com/api/projects/Azure.Project",
    ],
)
def test_ambiguous_foundry_endpoint_cannot_prove_a_match_or_a_miss(endpoint: str) -> None:
    target: Final = {"model": "azure_ai/agents/Billing", "custom_llm_provider": "azure_ai", "api_base": endpoint}
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", {"Support": target}) == "Unknown. Unresolved registration"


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
    assert match(VERTEX, ENGINE, {"Billing": params}) == expected


@pytest.mark.parametrize(
    ("source", "external_id", "url", "expected"),
    [
        (
            AWS,
            ARN,
            f"https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/{quote(ARN, safe='')}/invocations",
            None,
        ),
        (AWS, ARN, f"https://agents.example.com/{ARN.replace('Billing', 'Sales')}", "No matching registration"),
        (FOUNDRY, FOUNDRY.scope + "/Billing", FOUNDRY_URL.replace(".com/", ".com:443/"), None),
        (FOUNDRY, FOUNDRY.scope + "/Billing", "https://Finance.cognitiveservices.azure.com/agents/Billing", None),
        (FOUNDRY, FOUNDRY.scope + "/Billing", FOUNDRY_URL + "/agents/Billing", None),
        (
            FOUNDRY,
            FOUNDRY.scope + "/Billing",
            f"https://gateway.example.com/fetch?u={quote(FOUNDRY_URL, safe='')}",
            None,
        ),
        (
            FOUNDRY,
            FOUNDRY.scope + "/Billing",
            FOUNDRY_URL.replace("finance", "legal-finance"),
            "No matching registration",
        ),
        (FOUNDRY, FOUNDRY.scope + "/Billing", FOUNDRY_URL.replace("finance", "legal"), "No matching registration"),
        (VERTEX, ENGINE, f"https://us-east1-aiplatform.googleapis.com/v1/{ENGINE}:query", None),
        (VERTEX, ENGINE, "https://agents.example.com/1", "No matching registration"),
    ],
)
@pytest.mark.parametrize(
    "params",
    [{}, {"model": "gpt-4o"}, {"model": "azure_ai/agents/Sales"}, {"model": "m", "custom_llm_provider": "langgraph"}],
    ids=["url_only", "ignored_model", "ignored_cloud_model", "another_provider"],
)
def test_agent_called_by_url_on_the_same_cloud_withholds_a_negative(
    source: DiscoverySource, external_id: str, url: str, expected: str | None, params: Mapping[str, object]
) -> None:
    other: Final = "https://agents.example.com"
    for target in (
        Target({**params, "api_base": url}),
        Target(params, url),
        Target({**params, "api_base": None}, url),
        Target({**params, "api_base": other}, url),
        Target({"model": "gpt-4o", **params, "api_base": other}, url, readable=False),
    ):
        assert registration(source, external_id, {"Support": target}, True) == (
            expected or "Unknown. Unresolved registration"
        ), target


def test_model_without_a_provider_proves_nothing_because_litellm_calls_the_card_url() -> None:
    target: Final = {"model": "bedrock/agentcore/" + ARN}
    assert match(AWS, ARN, {"Support": target}) == "Unknown. Unresolved registration"
    assert match(AWS, ARN.replace("Billing", "Sales"), {"Support": target}) == "No matching registration"


def test_registered_foundry_agent_does_not_hide_its_neighbors() -> None:
    target: Final = {"model": "agents/Billing", "custom_llm_provider": "azure_ai", "api_base": FOUNDRY_URL}
    assert match(FOUNDRY, FOUNDRY.scope + "/Refunds", {"Billing": target}) == "No matching registration"


def test_endpoint_of_a_runtime_withholds_a_negative_for_that_runtime_only() -> None:
    endpoint: Final = f"bedrock/agentcore/{ARN}/runtime-endpoint/DEFAULT"
    targets: Final = {"Billing": {"model": endpoint, "custom_llm_provider": "bedrock"}}
    assert match(AWS, ARN, targets) == "Unknown. Unresolved registration"
    sales: Final = ARN.replace("Billing", "Sales")
    assert match(AWS, sales, targets) == "No matching registration"


def test_vertex_uses_first_explicit_string_location():
    params: Final = {
        "custom_llm_provider": "vertex_ai",
        "model": "vertex_ai/agent_engine/1",
        "vertex_project": "123",
        "vertex_location": 1,
        "vertex_ai_location": "us-east1",
    }
    assert match(VERTEX, ENGINE, {"Billing": params}) == "Registered as Billing"
