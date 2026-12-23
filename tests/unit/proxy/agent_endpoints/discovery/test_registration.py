from collections.abc import Mapping
from typing import Final
from urllib.parse import quote

import pytest

from litellm.proxy.agent_discovery import targets as targets_module
from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.registration import RegisteredAgent, Registration, Target, registration

AWS: Final = DiscoverySource(
    provider="aws_agentcore", account="123456789012", region="us-east-1", credential_name="qa", name="prod"
)
FOUNDRY: Final = DiscoverySource(
    provider="azure_foundry", account="finance", project="Azure.Project", credential_name="qa", name="azure"
)
VERTEX: Final = DiscoverySource(
    provider="vertex_ai",
    region="us-east1",
    project="finance",
    project_number="123",
    credential_name="qa",
    name="vertex",
)
ARN: Final = AWS.runtime_prefix + "Billing-abcdefghij"
FOUNDRY_URL: Final = "https://finance.services.ai.azure.com/api/projects/Azure.Project"
ENGINE: Final = "projects/123/locations/us-east1/reasoningEngines/1"
NOT_REGISTERED: Final = Registration(status="not_registered", agents=(), reason=None)
STALE: Final = Registration(status="unknown", agents=(), reason="stale_source")


def registered(*names: str, version: str | None = None) -> Registration:
    agents: Final = tuple(RegisteredAgent(name=name, version=version) for name in names)
    return Registration(status="registered", agents=agents, reason=None)


def unresolved(*names: str) -> Registration:
    agents: Final = tuple(RegisteredAgent(name=name, version=None) for name in names)
    return Registration(status="unknown", agents=agents, reason="unresolved_registration")


def match(
    source: DiscoverySource, external_id: str, agents: Mapping[str, Mapping[str, object]] | None, fresh: bool = True
) -> Registration:
    targets: Final = None if agents is None else {alias: Target(params) for alias, params in agents.items()}
    return registration(source, external_id, targets, fresh)


def test_all_exact_aliases_survive_failed_scan():
    target: Final = {"model": "bedrock/agentcore/" + ARN, "custom_llm_provider": "bedrock"}
    short: Final = {"model": "agentcore/" + ARN, "custom_llm_provider": "bedrock"}
    assert match(AWS, ARN, {"Second": target, "First": short}, False) == registered("First", "Second")


@pytest.mark.parametrize(
    "targets,fresh,expected",
    [
        (None, True, Registration(status="unknown", agents=(), reason="lookup_unavailable")),
        ({}, False, STALE),
        ({}, True, NOT_REGISTERED),
        ({"Local": {}}, True, NOT_REGISTERED),
        ({"Azure": {"model": "azure_ai/agents/Billing"}}, True, NOT_REGISTERED),
        (
            {"Staging": {"model": "bedrock/agentcore/" + ARN.replace("us-east-1", "us-east-2")}},
            True,
            NOT_REGISTERED,
        ),
        (
            {"Billing": {"model": "bedrock/agentcore/" + ARN, "custom_llm_provider": "bedrock"}},
            True,
            registered("Billing"),
        ),
        (
            {
                "Second": {"model": "bedrock/agentcore/" + ARN},
                "First": {"model": "bedrock/agentcore/" + ARN},
                "Elsewhere": {},
            },
            False,
            unresolved("First", "Second"),
        ),
    ],
)
def test_registration_states(
    targets: Mapping[str, Mapping[str, object]] | None, fresh: bool, expected: Registration
) -> None:
    assert match(AWS, ARN, targets, fresh) == expected


@pytest.mark.parametrize(
    ("model", "version"),
    [
        ("azure_ai/agents/Billing:2", "2"),
        ("agents/Billing:2", "2"),
        ("azure_ai/agents/Billing:", None),
        ("agents/Billing", None),
    ],
)
@pytest.mark.parametrize("suffix", ["", "/openai/v1", "?api-version=preview"])
def test_named_foundry_reference_preserves_version_pin(model: str, version: str | None, suffix: str):
    targets: Final = {
        "Support": {
            "model": model,
            "custom_llm_provider": "azure_ai",
            "api_base": "https://finance.services.ai.azure.com/api/projects/Azure.Project" + suffix,
        },
        "Classic": {"model": "azure_ai/agents/asst_Billing"},
    }
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", targets) == registered("Support", version=version)
    other: Final = {
        **targets["Support"],
        "api_base": "https://finance.services.ai.azure.com/api/projects/azure.project",
    }
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", {"Support": other}) == unresolved("Support")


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
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", {"Support": target}) == unresolved("Support")


@pytest.mark.parametrize(
    "project,location,expected",
    [
        ("finance", "us-east1", registered("Billing")),
        ("123", "us-east1", registered("Billing")),
        (123, "us-east1", registered("Billing")),
        ("123", None, unresolved("Billing")),
        ("123", "us-west1", NOT_REGISTERED),
        ("222", "us-east1", NOT_REGISTERED),
    ],
)
@pytest.mark.parametrize("model", ["vertex_ai/agent_engine/1", "agent_engine/1"])
def test_vertex_short_id_requires_project_and_region(
    project: int | str, location: str | None, expected: Registration, model: str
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
        (AWS, ARN, f"https://agents.example.com/{ARN.replace('Billing', 'Sales')}", NOT_REGISTERED),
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
            NOT_REGISTERED,
        ),
        (FOUNDRY, FOUNDRY.scope + "/Billing", FOUNDRY_URL.replace("finance", "legal"), NOT_REGISTERED),
        (VERTEX, ENGINE, f"https://us-east1-aiplatform.googleapis.com/v1/{ENGINE}:query", None),
        (VERTEX, ENGINE, "https://agents.example.com/1", NOT_REGISTERED),
    ],
)
@pytest.mark.parametrize(
    "params",
    [{}, {"model": "gpt-4o"}, {"model": "azure_ai/agents/Sales"}, {"model": "m", "custom_llm_provider": "langgraph"}],
    ids=["url_only", "ignored_model", "ignored_cloud_model", "another_provider"],
)
def test_agent_called_by_url_on_the_same_cloud_withholds_a_negative(
    source: DiscoverySource, external_id: str, url: str, expected: Registration | None, params: Mapping[str, object]
) -> None:
    other: Final = "https://agents.example.com"
    for target in (
        Target({**params, "api_base": url}),
        Target(params, url),
        Target({**params, "api_base": None}, url),
        Target({**params, "api_base": other}, url),
        Target({"model": "gpt-4o", **params, "api_base": other}, url, readable=False),
    ):
        assert registration(source, external_id, {"Support": target}, True) == (expected or unresolved("Support")), (
            target
        )


def test_model_without_a_provider_proves_nothing_because_litellm_calls_the_card_url() -> None:
    target: Final = {"model": "bedrock/agentcore/" + ARN}
    assert match(AWS, ARN, {"Support": target}) == unresolved("Support")
    assert match(AWS, ARN.replace("Billing", "Sales"), {"Support": target}) == NOT_REGISTERED


@pytest.mark.parametrize("host", ["xn--zz--.com", "xn--.com"])
def test_an_address_that_cannot_be_decoded_leaves_only_its_own_agent_unresolved(host: str) -> None:
    params: Final = {"model": "azure_ai/agents/Billing", "custom_llm_provider": "azure_ai"}
    agents: Final = {
        "Broken": {**params, "api_base": f"https://{host}"},
        "Support": {**params, "model": "azure_ai/agents/Support", "api_base": FOUNDRY_URL},
    }
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", agents) == unresolved("Broken")
    assert match(FOUNDRY, FOUNDRY.scope + "/Support", agents) == registered("Support")


A2A_PATH: Final = "/agents/{}/endpoint/protocols/a2a"
RESOURCE_URL: Final = "https://finance.openai.azure.com"


@pytest.mark.parametrize(
    "url",
    [
        FOUNDRY_URL + A2A_PATH.format("Support"),
        FOUNDRY_URL + A2A_PATH.format("Support") + "/agentCard/v0.3?api-version=v1",
        FOUNDRY_URL.replace("Azure.Project", "Other") + A2A_PATH.format("Billing"),
    ],
)
def test_the_documented_address_of_another_foundry_agent_rules_it_out(url: str) -> None:
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", {"Support": {"api_base": url}}) == NOT_REGISTERED
    assert registration(FOUNDRY, FOUNDRY.scope + "/Billing", {"Support": Target({}, url)}, True) == NOT_REGISTERED


@pytest.mark.parametrize("path", ["", "/", "/openai", "/openai/v1", "/openai/deployments/gpt-4o/chat/completions"])
def test_a_model_on_the_azure_openai_resource_is_not_a_foundry_agent(path: str) -> None:
    params: Final = {"model": "azure/gpt-4o", "custom_llm_provider": "azure", "api_base": RESOURCE_URL + path}
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", {"Support": params}) == NOT_REGISTERED


@pytest.mark.parametrize(
    "params",
    [
        {"api_base": FOUNDRY_URL + A2A_PATH.format("Billing")},
        {"api_base": FOUNDRY_URL + A2A_PATH.format("billing")},
        {"api_base": FOUNDRY_URL.replace("Azure.Project", "azure.project") + A2A_PATH.format("Billing")},
        {"api_base": FOUNDRY_URL + A2A_PATH.format("Support") + "/../../../../Billing/endpoint/protocols/a2a"},
        {"api_base": FOUNDRY_URL + A2A_PATH.format("%42illing")},
        {"api_base": FOUNDRY_URL + "/agents/Support"},
        {"api_base": FOUNDRY_URL + A2A_PATH.format("Support") + "/api/projects/Azure.Project/agents/Billing"},
        {"api_base": FOUNDRY_URL + A2A_PATH.format("Support") + "#"},
        {
            "api_base": "https://finance.services.ai.azure.com:443/api/projects/Azure.Project"
            + A2A_PATH.format("Support")
        },
        {"api_base": "http://finance.openai.azure.com"},
        {"api_base": RESOURCE_URL + "/api/projects/Azure.Project"},
        {"api_base": RESOURCE_URL + "/openai/agents/Billing"},
        {"api_base": RESOURCE_URL + "/openai/applications/x"},
        {"api_base": RESOURCE_URL + "/anything"},
        {"api_base": RESOURCE_URL, "extra_body": {"agent_reference": {"name": "Billing"}}},
        {"api_base": RESOURCE_URL, "agent_reference": {"name": "Billing"}},
        {"api_base": RESOURCE_URL, "model": "azure_ai/responses/agents/Billing", "custom_llm_provider": "azure_ai"},
    ],
)
def test_an_address_that_may_reach_the_agent_stays_unresolved(params: Mapping[str, object]) -> None:
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", {"Support": params}) == unresolved("Support")


CLOUDS: Final = (
    (AWS, ARN, "bedrock/agentcore/" + ARN),
    (FOUNDRY, FOUNDRY.scope + "/Billing", "azure_ai/agents/Billing"),
    (VERTEX, ENGINE, "vertex_ai/agent_engine/" + ENGINE),
)
OPENAI: Final = {"model": "openai/gpt-4o", "custom_llm_provider": "openai", "api_base": "https://api.openai.com"}


@pytest.mark.parametrize(("source", "external_id", "model"), CLOUDS)
@pytest.mark.parametrize(
    "key", ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks", "context_window_fallback_dict"]
)
def test_a_fallback_that_reaches_the_agent_withholds_a_negative(
    source: DiscoverySource, external_id: str, model: str, key: str
) -> None:
    for value in ([model], [{"model": model}], [{"gpt-4o": [model]}]):
        assert match(source, external_id, {"a": {**OPENAI, key: value}}) == unresolved("a")


@pytest.mark.parametrize(("source", "external_id", "model"), CLOUDS)
def test_fallbacks_to_ordinary_models_stay_a_negative(source: DiscoverySource, external_id: str, model: str) -> None:
    params: Final = {
        **OPENAI,
        "fallbacks": ["gpt-4o-mini", {"model": "anthropic/claude", "api_key": "os.environ/KEY"}],
        "model_list": [{"model_name": "a", "litellm_params": {"model": "openai/gpt-4o"}}],
        "extra_body": {"metadata": {"team": "support"}},
    }
    assert match(source, external_id, {"a": params}) == NOT_REGISTERED


@pytest.mark.parametrize("key", ["agent", "agent_reference"])
@pytest.mark.parametrize("nested", [False, True])
def test_a_request_naming_the_agent_at_another_agents_address_stays_unresolved(key: str, nested: bool) -> None:
    named: Final = {key: {"type": "agent_reference", "name": "Billing"}}
    params: Final = {
        "api_base": FOUNDRY_URL + A2A_PATH.format("Support"),
        **({"extra_body": named} if nested else named),
    }
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", {"a": params}) == unresolved("a")


@pytest.mark.parametrize(("source", "external_id", "model"), CLOUDS)
@pytest.mark.parametrize(
    "extra",
    [
        {"fallbacks": "os.environ/FALLBACKS"},
        {"api_base": "os.environ/BASE"},
        {"prompt_id": "stored"},
    ],
)
def test_what_cannot_be_followed_is_unknown_only_for_that_cloud(
    source: DiscoverySource, external_id: str, model: str, extra: Mapping[str, object]
) -> None:
    provider: Final = model.split("/")[0]
    params: Final = {"model": provider + "/another", "custom_llm_provider": provider, **extra}
    assert match(source, external_id, {"a": params}).status == "unknown"
    assert (
        match(source, external_id, {"a": {**OPENAI, **extra, "api_base": "https://api.openai.com"}}) == NOT_REGISTERED
    )


def _calls_openai(**extra: object) -> Mapping[str, object]:
    return {"model": "gpt-4o", "custom_llm_provider": "openai", **extra}


@pytest.mark.parametrize(
    ("credentials", "expected"),
    [
        ({"self": {"fallbacks": [_calls_openai(litellm_credential_name="self")]}}, NOT_REGISTERED),
        (
            {
                "self": {"fallbacks": [_calls_openai(litellm_credential_name="other")]},
                "other": {"fallbacks": [_calls_openai(litellm_credential_name="self")], "api_base": FOUNDRY_URL},
            },
            unresolved("a"),
        ),
    ],
)
def test_credentials_that_name_each_other_are_read_once(
    credentials: Mapping[str, Mapping[str, object]], expected: Registration
) -> None:
    target: Final = Target(_calls_openai(litellm_credential_name="self"), credentials=credentials)
    assert registration(FOUNDRY, FOUNDRY.scope + "/Billing", {"a": target}, True) == expected


def test_each_agent_is_walked_once_however_many_cloud_agents_are_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    walk: Final = targets_module._walk
    walked: Final[list[object]] = []
    monkeypatch.setattr(targets_module, "_walk", lambda value: walked.append(value) or walk(value))
    agents: Final = {name: Target(_calls_openai(fallbacks=["gpt-4o-mini"])) for name in ("a", "b", "c")}
    built: Final = len(walked)
    for number in range(100):
        assert registration(FOUNDRY, FOUNDRY.scope + f"/agent{number}", agents, True) == NOT_REGISTERED
    assert built and len(walked) == built


def test_registered_foundry_agent_does_not_hide_its_neighbors() -> None:
    target: Final = {"model": "agents/Billing", "custom_llm_provider": "azure_ai", "api_base": FOUNDRY_URL}
    assert match(FOUNDRY, FOUNDRY.scope + "/Refunds", {"Billing": target}) == NOT_REGISTERED


def test_endpoint_of_a_runtime_withholds_a_negative_for_that_runtime_only() -> None:
    endpoint: Final = f"bedrock/agentcore/{ARN}/runtime-endpoint/DEFAULT"
    targets: Final = {"Billing": {"model": endpoint, "custom_llm_provider": "bedrock"}}
    assert match(AWS, ARN, targets) == unresolved("Billing")
    sales: Final = ARN.replace("Billing", "Sales")
    assert match(AWS, sales, targets) == NOT_REGISTERED


CUSTOM_ENGINE: Final = "projects/123/locations/us-east1/reasoningEngines/billing-agent"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (CUSTOM_ENGINE, registered("Billing")),
        ("billing-agent", registered("Billing")),
        (CUSTOM_ENGINE.replace("billing", "sales"), NOT_REGISTERED),
        (CUSTOM_ENGINE.replace("us-east1", "us-west1"), NOT_REGISTERED),
    ],
)
def test_vertex_custom_engine_id_matches_as_registered(model: str, expected: Registration):
    params: Final = {
        "custom_llm_provider": "vertex_ai",
        "model": "vertex_ai/agent_engine/" + model,
        "vertex_project": "123",
        "vertex_location": "us-east1",
    }
    assert match(VERTEX, CUSTOM_ENGINE, {"Billing": params}) == expected


def test_vertex_uses_first_explicit_string_location():
    params: Final = {
        "custom_llm_provider": "vertex_ai",
        "model": "vertex_ai/agent_engine/1",
        "vertex_project": "123",
        "vertex_location": 1,
        "vertex_ai_location": "us-east1",
    }
    assert match(VERTEX, ENGINE, {"Billing": params}) == registered("Billing")


PROJECT_B: Final = FOUNDRY.model_copy(update={"project": "Other"})
PROJECT_B_URL: Final = "https://finance.services.ai.azure.com/api/projects/Other"
FOUNDRY_PARAMS: Final = {"model": "agents/Billing", "custom_llm_provider": "azure_ai"}
AGENTCORE_PARAMS: Final = {"model": "bedrock/agentcore/" + ARN, "custom_llm_provider": "bedrock"}
ELSEWHERE: Final = "https://gateway.example.com/v1"


@pytest.mark.parametrize(
    ("source", "external_id", "params", "card_url", "expected"),
    [
        (
            FOUNDRY,
            FOUNDRY.scope + "/Billing",
            {**FOUNDRY_PARAMS, "api_base": FOUNDRY_URL, "base_url": PROJECT_B_URL},
            None,
            NOT_REGISTERED,
        ),
        (
            PROJECT_B,
            PROJECT_B.scope + "/Billing",
            {**FOUNDRY_PARAMS, "api_base": FOUNDRY_URL, "base_url": PROJECT_B_URL},
            None,
            registered("Support"),
        ),
        (
            FOUNDRY,
            FOUNDRY.scope + "/Billing",
            {**FOUNDRY_PARAMS, "base_url": PROJECT_B_URL},
            FOUNDRY_URL,
            NOT_REGISTERED,
        ),
        (
            PROJECT_B,
            PROJECT_B.scope + "/Billing",
            {**FOUNDRY_PARAMS, "base_url": PROJECT_B_URL},
            FOUNDRY_URL,
            registered("Support"),
        ),
        (AWS, ARN, {"model": "openai/gpt-4o", "base_url": ELSEWHERE}, None, NOT_REGISTERED),
        (FOUNDRY, FOUNDRY.scope + "/Billing", {"model": "openai/gpt-4o", "base_url": ELSEWHERE}, None, NOT_REGISTERED),
        (VERTEX, ENGINE, {"model": "openai/gpt-4o", "base_url": ELSEWHERE}, None, NOT_REGISTERED),
        (
            FOUNDRY,
            FOUNDRY.scope + "/Billing",
            {**FOUNDRY_PARAMS, "api_base": FOUNDRY_URL, "base_url": None},
            None,
            registered("Support"),
        ),
        (FOUNDRY, FOUNDRY.scope + "/Billing", {**FOUNDRY_PARAMS, "base_url": None}, FOUNDRY_URL, registered("Support")),
        (AWS, ARN, {**AGENTCORE_PARAMS, "base_url": None}, None, registered("Support")),
        (AWS, ARN, {**AGENTCORE_PARAMS, "base_url": ELSEWHERE}, None, registered("Support")),
        (
            FOUNDRY,
            FOUNDRY.scope + "/Billing",
            {"model": "gpt-4o", "base_url": FOUNDRY_URL},
            None,
            unresolved("Support"),
        ),
        (
            AWS,
            ARN,
            {"base_url": f"https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/{quote(ARN, safe='')}"},
            None,
            unresolved("Support"),
        ),
        (
            VERTEX,
            ENGINE,
            {"base_url": "https://us-east1-aiplatform.googleapis.com/v1/" + ENGINE},
            None,
            unresolved("Support"),
        ),
    ],
    ids=[
        "api_base_names_a_base_url_b_in_a",
        "api_base_names_a_base_url_b_in_b",
        "card_names_a_base_url_b_in_a",
        "card_names_a_base_url_b_in_b",
        "unrelated_agentcore",
        "unrelated_foundry",
        "unrelated_vertex",
        "null_with_api_base",
        "null_with_card",
        "null_agentcore",
        "agentcore_is_matched_by_its_arn",
        "no_provider_foundry_host",
        "no_provider_agentcore_host",
        "no_provider_vertex_host",
    ],
)
def test_base_url_replaces_the_address_as_it_does_in_completion(
    source: DiscoverySource,
    external_id: str,
    params: Mapping[str, object],
    card_url: str | None,
    expected: Registration,
) -> None:
    assert registration(source, external_id, {"Support": Target(params, card_url)}, True) == expected
