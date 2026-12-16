"""Antigravity picks its request shape from the model name it is given, so every deployment is registered under the
provider's real model name. The credentials are `os.environ/` references the gateway resolves, the same names the
Codex table uses, and Bedrock rides the gateway's default AWS identity."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal

import pytest
from _pytest.mark.structures import ParameterSet
from cli_harness.expected_failures import with_expected_failures
from cli_harness.rate_limiter import RateBucket
from e2e_metadata import Domain, Mode, Provider, Route, Subject, meta
from models import LiteLLMParamsBody

GEMINI: Final = "gemini-4-neon"
GPT: Final = "gpt-6.2-sol"
GPT_ON_AZURE: Final = "gpt-6.1-sol"
CLAUDE: Final = "claude-sonnet-5-5"
CLAUDE_OPUS: Final = "claude-opus-5-5"
_BEDROCK_REGION: Final = "us-east-1"
_VERTEX_LOCATION: Final = "global"

type SetupId = Literal[
    "gemini", "vertex_ai", "openai", "azure_openai", "bedrock_mantle", "claude_bedrock", "claude_azure_ai"
]


@dataclass(frozen=True, slots=True)
class Deployment:
    litellm_params: LiteLLMParamsBody
    rate_bucket: RateBucket
    model_name: str


@dataclass(frozen=True, slots=True)
class ModelSetup:
    model: str
    model_id: str
    rate_bucket: RateBucket
    api_key: str = field(repr=False)


def _setup(setup_id: SetupId, provider: Provider, deployment: Deployment) -> ParameterSet:
    return pytest.param(
        deployment,
        id=setup_id,
        marks=meta(
            Subject(
                domain=Domain.LLM_TRANSLATION,
                route=Route.GOOGLE_GENAI,
                providers=(provider,),
                models=(deployment.litellm_params.model,),
                mode=Mode.STREAM,
            )
        ),
    )


SETUPS: Final = (
    _setup(
        "gemini",
        Provider.GEMINI,
        Deployment(
            LiteLLMParamsBody(model=f"gemini/{GEMINI}", api_key="os.environ/GEMINI_API_KEY"), RateBucket.GEMINI, GEMINI
        ),
    ),
    _setup(
        "vertex_ai",
        Provider.VERTEX_AI,
        Deployment(
            LiteLLMParamsBody(
                model=f"vertex_ai/{GEMINI}",
                vertex_project="os.environ/VERTEXAI_PROJECT",
                vertex_location=_VERTEX_LOCATION,
                vertex_credentials="os.environ/VERTEXAI_CREDENTIALS",
            ),
            RateBucket.VERTEX_AI,
            GEMINI,
        ),
    ),
    _setup(
        "openai",
        Provider.OPENAI,
        Deployment(
            LiteLLMParamsBody(model=f"openai/{GPT}", api_key="os.environ/OPENAI_API_KEY"), RateBucket.OPENAI, GPT
        ),
    ),
    _setup(
        "azure_openai",
        Provider.AZURE,
        Deployment(
            LiteLLMParamsBody(
                model=f"azure/{GPT_ON_AZURE}",
                api_base="os.environ/AZURE_API_BASE",
                api_key="os.environ/AZURE_API_KEY",
            ),
            RateBucket.AZURE_OPENAI,
            GPT_ON_AZURE,
        ),
    ),
    _setup(
        "bedrock_mantle",
        Provider.BEDROCK_MANTLE,
        Deployment(
            LiteLLMParamsBody(model=f"bedrock_mantle/openai.{GPT}", aws_region_name=_BEDROCK_REGION),
            RateBucket.BEDROCK_MANTLE,
            GPT,
        ),
    ),
    _setup(
        "claude_bedrock",
        Provider.BEDROCK,
        Deployment(
            LiteLLMParamsBody(model=f"bedrock/us.anthropic.{CLAUDE}", aws_region_name=_BEDROCK_REGION),
            RateBucket.BEDROCK_CONVERSE,
            CLAUDE,
        ),
    ),
    _setup(
        "claude_azure_ai",
        Provider.AZURE_AI,
        Deployment(
            LiteLLMParamsBody(
                model=f"azure_ai/{CLAUDE_OPUS}",
                api_base="os.environ/AZURE_AI_API_BASE",
                api_key="os.environ/AZURE_AI_API_KEY",
            ),
            RateBucket.AZURE,
            CLAUDE_OPUS,
        ),
    ),
)

_STRING_INTEGER_IN_TOOL_SCHEMA: Final = (
    'Antigravity writes integer keywords of its tool schemas as strings (`"maxItems": "12"`), the proto JSON form'
    " Gemini accepts, and the generateContent adapter forwards them unchanged, so the provider rejects the first"
    " request of every turn with a 400 over the schema."
)
TOOL_SCHEMA_REJECTED: Final[Mapping[SetupId, str]] = MappingProxyType(
    {
        "openai": _STRING_INTEGER_IN_TOOL_SCHEMA,
        "azure_openai": _STRING_INTEGER_IN_TOOL_SCHEMA,
        "claude_bedrock": _STRING_INTEGER_IN_TOOL_SCHEMA,
        "claude_azure_ai": _STRING_INTEGER_IN_TOOL_SCHEMA,
    }
)


_USAGE_DETAILS_DROPPED: Final = (
    "The generateContent adapter answers with only the prompt, candidate, and total token counts, so the {tokens}"
    " tokens the provider reported never reach the CLI."
)
CACHED_TOKENS_DROPPED: Final[Mapping[SetupId, str]] = MappingProxyType(
    {"bedrock_mantle": _USAGE_DETAILS_DROPPED.format(tokens="cached")}
)
EFFORT_REFUSED_BY_CLI: Final = frozenset[SetupId]({"openai", "azure_openai", "bedrock_mantle"})


def with_known_gaps(gaps: Mapping[SetupId, str] = MappingProxyType({})) -> tuple[ParameterSet, ...]:
    return with_expected_failures(SETUPS, {**TOOL_SCHEMA_REJECTED, **gaps})


def without_cli_effort_support(setups: tuple[ParameterSet, ...]) -> tuple[ParameterSet, ...]:
    refused: Final = pytest.mark.skip(reason="agy refuses --effort for a GPT model name before it sends a request")
    return tuple(
        pytest.param(*setup.values, id=setup.id, marks=(*_without_xfail(setup), refused))
        if setup.id in EFFORT_REFUSED_BY_CLI
        else setup
        for setup in setups
    )


def _without_xfail(setup: ParameterSet) -> tuple[pytest.MarkDecorator | pytest.Mark, ...]:
    return tuple(mark for mark in setup.marks if mark.name != "xfail")
