"""Process-wide deployment_url caching for SAP GenAI Hub configs."""

import pytest

import litellm.llms.sap.deployment as _depl
from litellm.llms.sap.chat.transformation import GenAIHubOrchestrationConfig
from litellm.llms.sap.embed.transformation import GenAIHubEmbeddingConfig


@pytest.fixture(autouse=True)
def clear_deployment_url_cache():
    _depl._deployment_url_cache.clear()
    yield
    _depl._deployment_url_cache.clear()


EXAMPLE_BASE_URL = "https://api.example/v2"

def _chat_config(auth_url: str, resource_group: str) -> GenAIHubOrchestrationConfig:
    config = GenAIHubOrchestrationConfig()
    config._auth_url = auth_url
    config._base_url = EXAMPLE_BASE_URL
    config._resource_group = resource_group
    return config


def _embed_config(monkeypatch, auth_url: str, resource_group: str) -> GenAIHubEmbeddingConfig:
    monkeypatch.setattr(
        "litellm.llms.sap.embed.transformation.get_token_creator",
        lambda service_key=None: (lambda: "token", auth_url, EXAMPLE_BASE_URL, resource_group),
    )
    return GenAIHubEmbeddingConfig()


def _fake_fetch(auth_url: str, resource_group: str):
    sub_account = auth_url.removeprefix("https://").removesuffix(".auth.com")
    fetch_url = f"{EXAMPLE_BASE_URL}/{sub_account}/{resource_group}"
    return fetch_url

def test_chat_deployment_url_fetched_once_across_instances(monkeypatch):
    fetches = []

    def fake_fetch(self):
        fetches.append(self)
        return _fake_fetch(self.auth_url, self.resource_group)

    monkeypatch.setattr(GenAIHubOrchestrationConfig, "_fetch_deployment_url", fake_fetch)

    first = _chat_config("https://instance-1234.auth.com", "default")
    second = _chat_config("https://instance-1234.auth.com", "default")

    assert first.deployment_url == "https://api.example/v2/instance-1234/default"
    assert second.deployment_url == "https://api.example/v2/instance-1234/default"
    assert len(fetches) == 1


def test_chat_deployment_url_cache_keyed_on_auth_url_different_resource_group(monkeypatch):
    fetches = []

    def fake_fetch(self):
        fetches.append(self)
        return _fake_fetch(self.auth_url, self.resource_group)

    monkeypatch.setattr(GenAIHubOrchestrationConfig, "_fetch_deployment_url", fake_fetch)

    default_rg = _chat_config("https://instance-1234.auth.com", "default")
    other_rg = _chat_config("https://instance-1234.auth.com", "other")

    assert default_rg.deployment_url == "https://api.example/v2/instance-1234/default"
    assert other_rg.deployment_url == "https://api.example/v2/instance-1234/other"
    assert len(fetches) == 2


def test_chat_deployment_url_cache_keyed_on_resource_group_different_auth_url(monkeypatch):
    fetches = []

    def fake_fetch(self):
        fetches.append(self)
        return _fake_fetch(self.auth_url, self.resource_group)

    monkeypatch.setattr(GenAIHubOrchestrationConfig, "_fetch_deployment_url", fake_fetch)

    default_rg = _chat_config("https://instance-1234.auth.com", "default")
    other_rg = _chat_config("https://instance-5678.auth.com", "default")

    assert default_rg.deployment_url == "https://api.example/v2/instance-1234/default"
    assert other_rg.deployment_url == "https://api.example/v2/instance-5678/default"
    assert len(fetches) == 2


def test_embed_deployment_url_fetched_once_across_instances(monkeypatch):
    fetches = []

    def fake_fetch(self):
        fetches.append(self)
        return _fake_fetch(self.auth_url, self.resource_group)

    monkeypatch.setattr(GenAIHubEmbeddingConfig, "_fetch_deployment_url", fake_fetch)

    first = _embed_config(monkeypatch, "https://instance-1234.auth.com", "default")
    second = _embed_config(monkeypatch, "https://instance-1234.auth.com", "default")

    assert first.deployment_url == "https://api.example/v2/instance-1234/default"
    assert second.deployment_url == "https://api.example/v2/instance-1234/default"
    assert len(fetches) == 1


def test_embed_deployment_url_cache_keyed_on_auth_url_different_resource_group(monkeypatch):
    fetches = []

    def fake_fetch(self):
        fetches.append(self)
        return _fake_fetch(self.auth_url, self.resource_group)
    
    monkeypatch.setattr(GenAIHubEmbeddingConfig, "_fetch_deployment_url", fake_fetch)

    default_rg = _embed_config(monkeypatch, "https://instance-1234.auth.com", "default")
    other_rg = _embed_config(monkeypatch, "https://instance-1234.auth.com", "other")

    assert default_rg.deployment_url == "https://api.example/v2/instance-1234/default"
    assert other_rg.deployment_url == "https://api.example/v2/instance-1234/other"
    assert len(fetches) == 2


def test_embed_deployment_url_cache_keyed_on_resource_group_different_auth_url(monkeypatch):
    fetches = []

    def fake_fetch(self):
        fetches.append(self)
        return _fake_fetch(self.auth_url, self.resource_group)
    
    monkeypatch.setattr(GenAIHubEmbeddingConfig, "_fetch_deployment_url", fake_fetch)

    default_rg = _embed_config(monkeypatch, "https://instance-1234.auth.com", "default")
    other_rg = _embed_config(monkeypatch, "https://instance-5678.auth.com", "default")

    assert default_rg.deployment_url == "https://api.example/v2/instance-1234/default"
    assert other_rg.deployment_url == "https://api.example/v2/instance-5678/default"
    assert len(fetches) == 2


def test_chat_and_embed_share_cache(monkeypatch):
    """Chat discovery populates the shared cache so embed never fetches."""
    chat_fetches = []
    embed_fetches = []

    def fake_chat_fetch(self):
        chat_fetches.append(self)
        return _fake_fetch(self.auth_url, self.resource_group)

    def fake_embed_fetch(self):
        embed_fetches.append(self)
        return _fake_fetch(self.auth_url, self.resource_group)

    monkeypatch.setattr(GenAIHubOrchestrationConfig, "_fetch_deployment_url", fake_chat_fetch)
    monkeypatch.setattr(GenAIHubEmbeddingConfig, "_fetch_deployment_url", fake_embed_fetch)

    chat = _chat_config("https://instance-1234.auth.com", "default")
    embed = _embed_config(monkeypatch, "https://instance-1234.auth.com", "default")

    assert chat.deployment_url == "https://api.example/v2/instance-1234/default"
    assert embed.deployment_url == "https://api.example/v2/instance-1234/default"

    assert len(chat_fetches) == 1
    assert len(embed_fetches) == 0, "embed should reuse the chat cache entry, not fetch again"
    assert len(_depl._deployment_url_cache) == 1
