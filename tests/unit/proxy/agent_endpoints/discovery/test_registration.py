import gc
import random
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final
from unittest.mock import Mock
from urllib.parse import quote

import pytest

import litellm
from litellm import Router
from litellm.a2a_protocol.litellm_completion_bridge.handler import A2ACompletionBridgeHandler
from litellm.proxy.agent_discovery import targets as targets_module
from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.registration import (
    RegisteredAgent,
    Registration,
    Target,
    registration,
)
from litellm.proxy.agent_discovery.targets import model_deployments
from litellm.router_api import ChangeSet
from litellm.router_rust.surface.replay import live_registries
from litellm.types.router import Deployment
from litellm.types.utils import CredentialItem
from litellm.utils import _named_credential_values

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


B_URL: Final = FOUNDRY_URL + "/agents/Billing/endpoint/protocols/openai"
GATEWAY: Final = "https://gateway.example.com/v1"


@pytest.mark.parametrize(
    ("params", "held", "expected"),
    [
        ({"api_base": B_URL}, {"api_base": GATEWAY}, unresolved("a")),
        ({}, {"api_base": B_URL}, unresolved("a")),
        ({"base_url": B_URL}, {"base_url": GATEWAY}, unresolved("a")),
        ({}, {"base_url": B_URL}, unresolved("a")),
        # A `responses/` model can still send these, though the agent's own value wins the first read.
        ({"base_url": None, "api_base": GATEWAY}, {"base_url": B_URL}, unresolved("a")),
        ({"base_url": GATEWAY}, {"base_url": B_URL}, unresolved("a")),
        ({"extra_body": None}, {"extra_body": {"agent": "Billing"}}, unresolved("a")),
        ({"fallbacks": ["gpt-4o"]}, {"fallbacks": [{"model": "azure_ai/agents/Billing"}]}, unresolved("a")),
        ({}, {"extra_body": {"agent": "Billing"}}, unresolved("a")),
    ],
)
def test_what_a_saved_credential_can_add_to_a_call(
    params: Mapping[str, object], held: Mapping[str, object], expected: Registration
) -> None:
    target: Final = Target(_calls_openai(litellm_credential_name="c", **params), credentials={"c": held})
    assert registration(FOUNDRY, FOUNDRY.scope + "/Billing", {"a": target}, True) == expected


def test_a_credential_does_not_replace_the_agents_vertex_project() -> None:
    params: Final = {
        "model": "vertex_ai/agent_engine/1",
        "custom_llm_provider": "vertex_ai",
        "vertex_location": "us-east1",
    }
    target: Final = Target(
        {**params, "vertex_project": "finance", "litellm_credential_name": "c"},
        credentials={"c": {"vertex_project": "other"}},
    )
    assert registration(VERTEX, ENGINE, {"a": target}, True) == registered("a")


@pytest.mark.parametrize(
    "model", ["responses/agents/Billing", "azure_ai/responses/agents/billing", "x/agents/Billing:2"]
)
def test_a_model_naming_the_agent_without_the_agents_prefix_is_unresolved(model: str) -> None:
    params: Final = {"model": model, "custom_llm_provider": "azure_ai"}
    for url in (None, GATEWAY, FOUNDRY_URL):
        assert match(FOUNDRY, FOUNDRY.scope + "/Billing", {"a": {**params, "api_base": url}}) == unresolved("a")
    other: Final = FOUNDRY_URL.replace("finance", "legal")
    assert match(FOUNDRY, FOUNDRY.scope + "/Billing", {"a": {**params, "api_base": other}}) == NOT_REGISTERED


def test_a_same_named_agent_of_another_account_stays_not_registered() -> None:
    other: Final = FOUNDRY_URL.replace("finance", "legal")
    for model in ("azure_ai/agents/Billing", "responses/agents/Billing2"):
        params = {"model": model, "custom_llm_provider": "azure_ai", "api_base": other}
        assert match(FOUNDRY, FOUNDRY.scope + "/Billing", {"a": params}) == NOT_REGISTERED


_ADDRESS_KEYS: Final = ("base_url", "vertex_project", "vertex_location", "extra_body", "fallbacks", "model_list")


@pytest.mark.parametrize("seed", range(300))
def test_target_params_are_what_the_bridge_and_its_credential_send(seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    rng: Final = random.Random(seed)

    def some(keys: tuple[str, ...], tag: str) -> dict[str, object]:
        return {key: rng.choice((None, "", f"{tag}-{key}")) for key in keys if rng.random() < 0.4}

    held: Final = some(("api_base", *_ADDRESS_KEYS), "credential")
    if rng.random() < 0.2:
        held["custom_llm_provider"] = "azure_ai"
    params: Final = {
        "model": "gpt-4o",
        "custom_llm_provider": "openai",
        "litellm_credential_name": "c",
        **some(("api_base", *_ADDRESS_KEYS), "agent"),
    }
    card: Final = rng.choice((None, "", "https://card.example.com"))
    monkeypatch.setattr(
        litellm, "credential_list", [CredentialItem(credential_name="c", credential_values=held, credential_info={})]
    )
    sent: Final = dict(
        A2ACompletionBridgeHandler._build_completion_params(
            {"message": {"role": "user", "parts": []}}, params, card, None, stream=False
        )
    )
    sent.update(_named_credential_values(sent))
    target: Final = Target(params, card, credentials={"c": held})

    assert target.api_base == (sent["base_url"] if sent.get("base_url") is not None else sent["api_base"])
    assert {key: target.params.get(key) for key in _ADDRESS_KEYS} == {key: sent.get(key) for key in _ADDRESS_KEYS}
    assert target.params["custom_llm_provider"] == sent.get("custom_llm_provider", "openai")


@pytest.mark.parametrize("moved", [{"vertex_location": "us-east1"}, {"vertex_project": "finance"}])
def test_a_vertex_fallback_can_move_the_same_engine_id_here(moved: Mapping[str, str]) -> None:
    elsewhere: Final = {"model": "vertex_ai/agent_engine/projects/9/locations/eu-west1/reasoningEngines/1"}
    params: Final = {**elsewhere, "custom_llm_provider": "vertex_ai"}
    assert match(VERTEX, ENGINE, {"a": params}) == NOT_REGISTERED
    assert match(VERTEX, ENGINE, {"a": {**params, "fallbacks": [moved]}}) == unresolved("a")
    other_engine: Final = {**params, "model": str(params["model"]) + "2", "fallbacks": [moved]}
    assert match(VERTEX, ENGINE, {"a": other_engine}) == NOT_REGISTERED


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


def models_registered(*names: str, version: str | None = None) -> Registration:
    agents: Final = tuple(RegisteredAgent(name=name, version=version, kind="model") for name in names)
    return Registration(status="registered", agents=agents, reason=None)


def possible(name: str) -> Registration:
    agents: Final = (RegisteredAgent(name=name, version=None, kind="model"),)
    return Registration(status="unknown", agents=agents, reason="unresolved_registration")


def hold(monkeypatch: pytest.MonkeyPatch, values: Mapping[str, object]) -> None:
    held: Final = CredentialItem(credential_name="c", credential_values=dict(values), credential_info={})
    monkeypatch.setattr(litellm, "credential_list", [held])


def configured(name: str, params: Mapping[str, object], **info: object) -> dict[str, object]:
    return {"model_name": name, "litellm_params": dict(params), "model_info": dict(info)}


def route(*deployments: dict[str, object]) -> Router:
    return Router(model_list=list(deployments))


def answer(
    source: DiscoverySource, external_id: str, router: Router | None, **agents: Mapping[str, object]
) -> Registration:
    targets: Final = {name: Target(params) for name, params in agents.items()}
    return registration(source, external_id, targets, True, model_deployments(router))


@dataclass(frozen=True)
class Cloud:
    source: DiscoverySource
    external_id: str
    calls_it: Mapping[str, object]
    calls_another: Mapping[str, object]
    saved: Mapping[str, object]  # what a saved credential can hold in place of the params
    provider: str


CALLED: Final = (
    Cloud(
        AWS,
        ARN,
        {"model": "bedrock/agentcore/" + ARN},
        {"model": "bedrock/agentcore/" + ARN.replace("us-east-1", "us-east-2")},
        {},
        "bedrock",
    ),
    Cloud(
        FOUNDRY,
        FOUNDRY.scope + "/Billing",
        {"model": "azure_ai/agents/Billing", "api_base": FOUNDRY_URL},
        {"model": "azure_ai/agents/Billing", "api_base": FOUNDRY_URL.replace("finance", "legal")},
        {"api_base": FOUNDRY_URL},
        "azure_ai",
    ),
    Cloud(
        VERTEX,
        ENGINE,
        {"model": "vertex_ai/agent_engine/1", "vertex_project": "123", "vertex_location": "us-east1"},
        {"model": "vertex_ai/agent_engine/1", "vertex_project": "123", "vertex_location": "us-west1"},
        {"vertex_project": "123", "vertex_location": "us-east1"},
        "vertex_ai",
    ),
)
each_cloud: Final = pytest.mark.parametrize("cloud", CALLED, ids=["aws", "foundry", "vertex"])


@each_cloud
def test_a_team_model_matches_under_its_public_name_and_one_elsewhere_does_not(cloud: Cloud) -> None:
    team: Final = configured("model_name_t1_1", cloud.calls_it, team_id="t1", team_public_model_name="billing")
    router: Final = route(team, configured("elsewhere", cloud.calls_another))
    assert answer(cloud.source, cloud.external_id, router) == models_registered("billing")


@each_cloud
def test_a_model_added_changed_and_removed_shows_on_the_next_read(cloud: Cloud) -> None:
    router: Final = route()
    assert answer(cloud.source, cloud.external_id, router) == NOT_REGISTERED
    saved: Final = Deployment.model_validate(configured("saved", cloud.calls_it, id="1", db_model=True))
    router.apply(ChangeSet(upsert=[saved]))
    assert answer(cloud.source, cloud.external_id, router) == models_registered("saved")
    elsewhere: Final = Deployment.model_validate(configured("saved", cloud.calls_another, id="1"))
    router.apply(ChangeSet(upsert=[elsewhere]))
    assert answer(cloud.source, cloud.external_id, router) == NOT_REGISTERED
    router.apply(ChangeSet(upsert=[saved]))
    assert answer(cloud.source, cloud.external_id, router) == models_registered("saved")
    router.apply(ChangeSet(delete=["1"]))
    assert answer(cloud.source, cloud.external_id, router) == NOT_REGISTERED


@pytest.mark.parametrize("cloud", CALLED[1:], ids=["foundry", "vertex"])
def test_a_saved_credential_fills_the_address_until_it_changes(cloud: Cloud, monkeypatch: pytest.MonkeyPatch) -> None:
    params: Final = {key: value for key, value in cloud.calls_it.items() if key not in cloud.saved}
    hold(monkeypatch, cloud.saved)
    router: Final = route(configured("billing", {**params, "litellm_credential_name": "c"}))
    assert answer(cloud.source, cloud.external_id, router) == models_registered("billing")
    monkeypatch.setattr(litellm, "credential_list", [])
    assert answer(cloud.source, cloud.external_id, router) == possible("billing")


def test_a_replaced_router_is_not_kept_alive() -> None:
    before: Final = live_registries()
    router = route(configured("billing", {"model": "bedrock/agentcore/" + ARN, "extra_headers": {"a": "b"}}))
    hosted: Final = weakref.ref(next(item for item in live_registries() if item not in before))
    assert list(model_deployments(router)) == ["billing"]
    gone: Final = weakref.ref(router)
    router.retire()
    del router
    gc.collect()
    assert (gone(), hosted()) == (None, None)


def test_one_router_version_is_walked_once(monkeypatch: pytest.MonkeyPatch) -> None:
    walk: Final = Mock(wraps=targets_module._calls_cloud_agent)
    monkeypatch.setattr(targets_module, "_calls_cloud_agent", walk)
    router: Final = route(configured("billing", {"model": "bedrock/agentcore/" + ARN}))
    assert model_deployments(router).keys() == model_deployments(router).keys()
    assert walk.call_count == 1


def test_a_credential_provider_takes_a_model_that_names_none_elsewhere(monkeypatch: pytest.MonkeyPatch) -> None:
    hold(monkeypatch, {"custom_llm_provider": "openai"})
    router: Final = route(configured("billing", {"model": "bedrock/agentcore/" + ARN, "litellm_credential_name": "c"}))
    sent: Final = router.completion(model="billing", messages=[{"role": "user", "content": "hi"}], mock_response="ok")
    assert sent._hidden_params["custom_llm_provider"] == "openai"
    assert answer(AWS, ARN, router) == NOT_REGISTERED


@each_cloud
def test_a_provider_named_apart_matches_and_a_saved_credential_does_not_replace_it(
    cloud: Cloud, monkeypatch: pytest.MonkeyPatch
) -> None:
    hold(monkeypatch, {"custom_llm_provider": "openai"})
    bare: Final = str(cloud.calls_it["model"]).removeprefix(cloud.provider + "/")
    params: Final = {**cloud.calls_it, "model": bare, "custom_llm_provider": cloud.provider}
    for held in ({}, {"litellm_credential_name": "c"}):
        router = route(configured("billing", {**params, **held}))
        assert answer(cloud.source, cloud.external_id, router) == models_registered("billing")


@each_cloud
def test_an_agent_and_a_model_sharing_a_name_hide_neither(cloud: Cloud) -> None:
    calling: Final = {**cloud.calls_it, "custom_llm_provider": cloud.provider}
    other: Final = {**cloud.calls_another, "custom_llm_provider": cloud.provider}
    one: Final = route(configured("billing", cloud.calls_it))
    assert answer(cloud.source, cloud.external_id, one, billing=other) == models_registered("billing")
    both: Final = answer(cloud.source, cloud.external_id, one, billing=calling)
    assert [(agent.kind, agent.name) for agent in both.agents] == [("agent", "billing"), ("model", "billing")]
    elsewhere: Final = route(configured("billing", cloud.calls_another))
    assert answer(cloud.source, cloud.external_id, elsewhere, billing=calling) == registered("billing")


@each_cloud
@pytest.mark.parametrize("order", [1, -1])
def test_deployments_under_one_name_are_listed_once(cloud: Cloud, order: int) -> None:
    deployments: Final = (
        configured("billing", cloud.calls_another),
        configured("billing", cloud.calls_it),
        configured("billing", cloud.calls_it),
    )
    router: Final = route(*deployments[::order])
    assert answer(cloud.source, cloud.external_id, router) == models_registered("billing")


@each_cloud
def test_only_cloud_agent_models_are_considered(cloud: Cloud) -> None:
    ordinary: Final = (
        {"model": "azure/gpt-4o", "api_base": "https://finance.services.ai.azure.com", "api_key": "stub"},
        {"model": "azure_ai/Billing", "api_base": FOUNDRY_URL},
        {"model": "azure_ai/gpt-4o", "api_base": FOUNDRY_URL, "litellm_credential_name": "gone"},
        {"model": "azure_ai/support-agents", "api_base": FOUNDRY_URL},
        {"model": "azure/agents-gpt-4o", "api_base": "https://finance.openai.azure.com", "api_key": "stub"},
        {"model": "bedrock/anthropic.claude-3-haiku-20240307-v1:0"},
        {"model": "vertex_ai/gemini-2.5-pro"},
    )
    without: Final = route(*(configured(f"m{index}", params) for index, params in enumerate(ordinary)))
    assert answer(cloud.source, cloud.external_id, without) == NOT_REGISTERED
    added: Final = route(*(configured(f"m{index}", p) for index, p in enumerate((*ordinary, cloud.calls_it))))
    assert answer(cloud.source, cloud.external_id, added) == models_registered(f"m{len(ordinary)}")


@pytest.mark.parametrize(
    "params",
    [
        {"model": "azure_ai/responses/agents/Billing"},
        {"model": "responses/agents/Billing", "custom_llm_provider": "azure_ai"},
    ],
)
def test_a_responses_model_of_a_foundry_agent_is_possible(params: Mapping[str, object]) -> None:
    router: Final = route(configured("billing", {**params, "api_base": FOUNDRY_URL}))
    assert answer(FOUNDRY, FOUNDRY.scope + "/Billing", router) == possible("billing")


@pytest.mark.parametrize(("second", "version"), [("2", "2"), ("3", None)])
def test_a_version_is_shown_only_when_the_deployments_agree(second: str, version: str | None) -> None:
    params: Final = {"model": "azure_ai/agents/Billing:2", "api_base": FOUNDRY_URL}
    other: Final = {**params, "model": f"azure_ai/agents/Billing:{second}"}
    router: Final = route(configured("billing", params), configured("billing", other))
    assert answer(FOUNDRY, FOUNDRY.scope + "/Billing", router) == models_registered("billing", version=version)
