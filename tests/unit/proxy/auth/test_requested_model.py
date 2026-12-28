from collections.abc import Collection
from dataclasses import dataclass
from typing import Final

import pytest

from litellm.proxy.auth.requested_model import requested_models


@dataclass(frozen=True, slots=True)
class Groups:
    azure: frozenset[str] = frozenset({"az-group"})
    nim: frozenset[str] = frozenset({"nim", "nim/llama"})
    other: frozenset[str] = frozenset({"plain"})

    def names(self) -> Collection[str]:
        return self.azure | self.nim | self.other

    def azure_among(self, names: Collection[str]) -> Collection[str]:
        return self.azure.intersection(names)

    def nvidia_nim(self) -> Collection[str]:
        return self.nim


_VERTEX_LOCATION: Final = "/vertex_ai/v1/projects/p/locations/l"
_VERTEX_MODELS: Final = f"{_VERTEX_LOCATION}/publishers/google/models"


def _requested(route: str, *in_request: str, checks_url_model: bool = True) -> tuple[str, ...]:
    return requested_models(route, in_request, Groups(), checks_url_model=checks_url_model)


@pytest.mark.parametrize(
    ("route", "expected"),
    [
        ("/bedrock/model/anthropic.claude/converse", ("anthropic.claude",)),
        ("/BEDROCK/model/team/claude/invoke", ("team/claude",)),
        ("/bedrock/model/application-inference-profile/p1/invoke", ("application-inference-profile/p1",)),
        ("/azure/az-group/chat/completions", ("az-group",)),
        ("/azure_ai/az-group/chat/completions", ("az-group",)),
        ("/azure/openai/deployments/plain/chat/completions", ("plain",)),
        ("/azure/openai/deployments/unconfigured/chat/completions", ("unconfigured",)),
        ("/azure_ai/openai/deployments/unconfigured/embeddings", ("unconfigured",)),
        ("/azure/OpenAI/Deployments/unconfigured/chat/completions", ("unconfigured",)),
        ("/azure/deployments/unconfigured/chat/completions", ("unconfigured",)),
        ("/azure//openai//deployments//unconfigured/chat/completions", ("unconfigured",)),
        ("/azure/az-group/openai/deployments/gpt-dep/chat/completions", ("az-group",)),
        ("/nvidia_nim/nim/llama/v1/chat/completions", ("nim/llama",)),
        ("/NVIDIA_NIM/nim/llama/v1/chat/completions", ("nim/llama",)),
        ("/fal_ai/fal-ai/flux/schnell", ("fal_ai/fal-ai/flux/schnell",)),
        ("/fal_ai/fal-ai/flux/requests/job-1/status", ()),
        ("/gemini/v1beta/models/gemini:generateContent", ("gemini",)),
        ("/gemini/v1/models/gemini:generateContent", ("gemini",)),
        ("/gemini/v1alpha/models/gemini:streamGenerateContent", ("gemini",)),
        ("/gemini//v1beta//models//gemini:generateContent", ("gemini",)),
        ("/gemini/v1beta/tunedModels/t1:generateContent", ("tunedModels/t1",)),
        ("/gemini/v1/tunedModels/t1:streamGenerateContent", ("tunedModels/t1",)),
        ("/gemini//v1beta//tunedModels//t1:batchGenerateContent", ("tunedModels/t1",)),
        ("/gemini/v1beta/dynamic/d1:generateContent", ("dynamic/d1",)),
        (f"{_VERTEX_MODELS}/gemini:generateContent", ("gemini",)),
        (f"{_VERTEX_MODELS}/gemini", ("gemini",)),
        (f"{_VERTEX_LOCATION}/endpoints/123:generateContent", ("endpoints/123",)),
        (f"{_VERTEX_LOCATION}/endpoints/123:predict", ("endpoints/123",)),
        (f"{_VERTEX_LOCATION}/endpoints/123:rawPredict", ("endpoints/123",)),
        (f"{_VERTEX_LOCATION}/endpoints/123/chat/completions", ("endpoints/123",)),
        (f"{_VERTEX_LOCATION}/endpoints/123/invoke/models/other", ("endpoints/123",)),
        (f"{_VERTEX_LOCATION}/endpoints/123/invoke/endpoints/openapi/x", ("endpoints/123",)),
        (f"{_VERTEX_LOCATION}/endpoints/123/deployedModels/1/invoke/x", ("endpoints/123",)),
        (f"{_VERTEX_LOCATION}/endpoints/openapi-tuned/chat/completions", ("endpoints/openapi-tuned",)),
        (f"{_VERTEX_LOCATION}/endpoints/openapi:predict", ("endpoints/openapi",)),
        ("/vertex-ai/endpoints/123:predict", ("endpoints/123",)),
        ("/vertex-ai/v1/publishers/google/models/team/gemini:predict", ("team/gemini",)),
    ],
)
def test_a_provider_path_decides_the_model_over_the_request(route: str, expected: tuple[str, ...]) -> None:
    assert _requested(route, "body-model") == expected


@pytest.mark.parametrize(
    "route",
    [
        "/bedrock/model/anthropic.claude/count-tokens",
        "/bedrock/guardrail/g1/version/1/apply",
        "/azure/openai/v1/chat/completions",
        "/azure/openai/deployments",
        "/azure/plain/chat/completions",
        "/azure_ai/az-group",
        "/nvidia_nim/plain/v1/chat/completions",
        "/gemini/v1beta/models/gemini",
        "/gemini/v1beta/tunedModels",
        "/gemini/v1beta/tunedModels/t1",
        "/gemini/v1beta/cachedContents",
        "/gemini/v1beta/openai/chat/completions",
        f"{_VERTEX_LOCATION}/batchPredictionJobs",
        f"{_VERTEX_LOCATION}/endpoints",
        f"{_VERTEX_LOCATION}/endpoints/openapi/chat/completions",
        f"{_VERTEX_LOCATION}/endpoints/openapi/embeddings",
        f"{_VERTEX_LOCATION}/endpoints/google/science/inference",
        "/anthropic/v1/messages",
        "/v1/chat/completions",
    ],
)
def test_the_request_decides_where_the_path_names_no_model(route: str) -> None:
    assert _requested(route, "body-model", "second-model") == ("body-model", "second-model")
    assert _requested(route) == ()


@pytest.mark.parametrize(
    ("route", "expected"),
    [
        ("/openai/deployments/gpt/chat/completions", ("gpt",)),
        ("/vertex_ai/v1/projects/p/locations/l/publishers/google/models/gemini:generateContent", ("gemini",)),
        ("/gemini/v1beta/models/gemini:generateContent", ("gemini",)),
        ("/v1/models/team/gemini:countTokens", ("team/gemini",)),
        ("/models/team/gemini:streamGenerateContent", ("team/gemini",)),
    ],
)
def test_a_model_url_names_the_model_of_a_request_that_names_none(route: str, expected: tuple[str, ...]) -> None:
    assert _requested(route) == expected


@pytest.mark.parametrize(
    "route",
    [
        "/gemini/v1beta/models/allowed:countTokens/../secret:generateContent",
        "/gemini/v1beta/models/allowed:countTokens/%2e%2e/secret:generateContent",
        "/gemini/v1beta/models/allowed:countTokens/%252e%252e/secret:generateContent",
        "/gemini/v1beta/models/secret%3AgenerateContent",
        "/gemini/v1beta/models/secret%253AgenerateContent",
        "/gemini/v1beta/%6dodels/secret:generateContent",
        "/azure/openai/deployments/plain/../secret/chat/completions",
        "/azure/openai/deployments/plain/%2e%2e/secret/chat/completions",
        "/azure/openai/deployments/plain/%252e%252e/secret/chat/completions",
        "/azure/openai%2Fdeployments%2Fsecret/chat/completions",
        "/azure_ai/openai/%64eployments/secret/chat/completions",
        f"{_VERTEX_MODELS}/allowed:countTokens/../secret:generateContent",
        f"{_VERTEX_MODELS}/allowed:countTokens/%2e%2e/secret:generateContent",
        f"{_VERTEX_MODELS}/secret%3AgenerateContent",
        f"{_VERTEX_LOCATION}/publishers/google/%6dodels/secret:generateContent",
    ],
)
def test_a_path_the_upstream_reads_differently_names_the_model_it_reaches(route: str) -> None:
    assert "secret" in _requested(route, "allowed")


@pytest.mark.parametrize(
    ("route", "reached"),
    [
        ("/gemini/v1beta/models/allowed:countTokens/../../tunedModels/t1:generateContent", "tunedModels/t1"),
        ("/gemini/v1beta/models/allowed:countTokens/%252e%252e/%252e%252e/dynamic/d1:generateContent", "dynamic/d1"),
        ("/gemini/v1beta/tunedModels/t1%253AgenerateContent", "tunedModels/t1"),
        ("/gemini/v1beta/%74unedModels/t1:generateContent", "tunedModels/t1"),
        (f"{_VERTEX_MODELS}/allowed:countTokens/../../../../endpoints/123:predict", "endpoints/123"),
        (f"{_VERTEX_LOCATION}/endpoints/openapi/%2e%2e/123/chat/completions", "endpoints/123"),
        (f"{_VERTEX_LOCATION}/endpoints/openapi/%252e%252e/123/chat/completions", "endpoints/123"),
        (f"{_VERTEX_LOCATION}/%65ndpoints/123%3Apredict", "endpoints/123"),
    ],
)
def test_a_path_the_upstream_reads_differently_names_the_custom_model_it_reaches(route: str, reached: str) -> None:
    assert reached in _requested(route, "allowed")


def test_a_url_model_check_that_is_off_leaves_the_request_to_decide() -> None:
    assert _requested("/fal_ai/fal-ai/flux/schnell", "body-model", checks_url_model=False) == ("body-model",)
    assert _requested("/bedrock/model/claude/converse", "body-model", checks_url_model=False) == ("claude",)
    for prefix in ("/azure", "/azure_ai"):
        configured, unconfigured = (f"{prefix}/openai/deployments/{name}/embeddings" for name in ("plain", "other"))
        assert _requested(configured, "body-model", checks_url_model=False) == ("plain",)
        assert _requested(unconfigured, "body-model", checks_url_model=False) == ("body-model",)
        assert _requested(unconfigured, checks_url_model=False) == ()
    for route in ("/gemini/v1beta/models/gemini:generateContent", f"{_VERTEX_MODELS}/gemini:generateContent"):
        assert _requested(route, "body-model", checks_url_model=False) == ("body-model",)
        assert _requested(route, checks_url_model=False) == ("gemini",)
    for route in (
        "/gemini/v1beta/tunedModels/t1:generateContent",
        "/gemini/v1beta/dynamic/d1:generateContent",
        f"{_VERTEX_LOCATION}/endpoints/123:predict",
        f"{_VERTEX_LOCATION}/endpoints/123/chat/completions",
    ):
        assert _requested(route, "body-model", checks_url_model=False) == ("body-model",)
        assert _requested(route, checks_url_model=False) == ()
