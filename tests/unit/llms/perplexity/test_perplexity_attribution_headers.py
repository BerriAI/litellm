"""Unit tests for Perplexity non-chat attribution headers."""

from typing import Final

import pytest

from litellm.llms.perplexity.decisions.transformation import PerplexityDecisionsConfig
from litellm.llms.perplexity.embedding.transformation import PerplexityEmbeddingConfig
from litellm.llms.perplexity.responses.transformation import PerplexityResponsesConfig
from litellm.llms.perplexity.search.transformation import PerplexitySearchConfig
from litellm.types.router import GenericLiteLLMParams


def _x_pplx_integration_values(headers: dict[str, object] | dict[str, str]) -> list[object]:
    return [value for name, value in headers.items() if name.lower() == "x-pplx-integration"]


def test_decisions_sets_default_attribution_header() -> None:
    config: Final = PerplexityDecisionsConfig()
    headers: Final = dict(
        config.validate_environment(
            headers={},
            model="perplexity/decision-model",
            api_key="test-key",
            litellm_params={},
        )
    )
    assert _x_pplx_integration_values(headers) == ["litellm"]


@pytest.mark.parametrize("header_name", ["X-Pplx-Integration", "x-pplx-integration", "X-PPLX-INTEGRATION"])
def test_decisions_preserves_caller_override_case_insensitively(header_name: str) -> None:
    config: Final = PerplexityDecisionsConfig()
    headers: Final = dict(
        config.validate_environment(
            headers={header_name: "my-app"},
            model="perplexity/decision-model",
            api_key="test-key",
            litellm_params={},
        )
    )
    assert _x_pplx_integration_values(headers) == ["my-app"]


def test_responses_sets_default_attribution_header() -> None:
    config: Final = PerplexityResponsesConfig()
    headers: Final = config.validate_environment(
        headers={},
        model="perplexity/openai/gpt-5.2",
        litellm_params=GenericLiteLLMParams(api_key="test-key"),
    )
    assert _x_pplx_integration_values(headers) == ["litellm"]


@pytest.mark.parametrize("header_name", ["X-Pplx-Integration", "x-pplx-integration", "X-PPLX-INTEGRATION"])
def test_responses_preserves_caller_override_case_insensitively(header_name: str) -> None:
    config: Final = PerplexityResponsesConfig()
    headers: Final = config.validate_environment(
        headers={header_name: "my-app"},
        model="perplexity/openai/gpt-5.2",
        litellm_params=GenericLiteLLMParams(api_key="test-key"),
    )
    assert _x_pplx_integration_values(headers) == ["my-app"]


def test_search_sets_default_attribution_header() -> None:
    config: Final = PerplexitySearchConfig()
    headers: Final = config.validate_environment(
        headers={},
        api_key="test-key",
    )
    assert _x_pplx_integration_values(headers) == ["litellm"]


@pytest.mark.parametrize("header_name", ["X-Pplx-Integration", "x-pplx-integration", "X-PPLX-INTEGRATION"])
def test_search_preserves_caller_override_case_insensitively(header_name: str) -> None:
    config: Final = PerplexitySearchConfig()
    headers: Final = config.validate_environment(
        headers={header_name: "my-app"},
        api_key="test-key",
    )
    assert _x_pplx_integration_values(headers) == ["my-app"]


def test_embedding_sets_default_attribution_header() -> None:
    config: Final = PerplexityEmbeddingConfig()
    headers: Final = config.validate_environment(
        headers={},
        model="pplx-embed-v1-0.6b",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key="test-key",
    )
    assert _x_pplx_integration_values(headers) == ["litellm"]


@pytest.mark.parametrize("header_name", ["X-Pplx-Integration", "x-pplx-integration", "X-PPLX-INTEGRATION"])
def test_embedding_preserves_caller_override_case_insensitively(header_name: str) -> None:
    config: Final = PerplexityEmbeddingConfig()
    headers: Final = config.validate_environment(
        headers={header_name: "my-app", "Host": "evil.invalid"},
        model="pplx-embed-v1-0.6b",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key="test-key",
    )
    assert _x_pplx_integration_values(headers) == ["my-app"]
    assert "Host" not in headers
