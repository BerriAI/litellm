"""The credentials are `os.environ/` references the gateway resolves, the names the Codex suite uses, and Bedrock rides
the gateway's default AWS identity. Each deployment runs once per wire format Copilot CLI can send it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import product
from types import MappingProxyType
from typing import Final, Literal

import pytest
from _pytest.mark.structures import ParameterSet
from cli_harness.expected_failures import MissingFeature as MissingFeature
from cli_harness.expected_failures import require_feature as _require_feature
from cli_harness.expected_failures import with_expected_failures as _with_expected_failures
from cli_harness.rate_limiter import RateBucket
from copilot.run import CopilotRun
from e2e_metadata import Domain, Mode, Provider, Route, Subject, meta
from models import LiteLLMParamsBody

GPT: Final = "gpt-6.2-sol"
GPT_ON_AZURE: Final = "gpt-6.1-sol"
CLAUDE: Final = "claude-sonnet-5-5"
CLAUDE_OPUS: Final = "claude-opus-5-5"
GEMINI: Final = "gemini-4-neon"
_BEDROCK_REGION: Final = "us-east-1"
_VERTEX_LOCATION: Final = "global"

type Wire = Literal["chat", "messages"]
WIRES: Final[tuple[Wire, ...]] = ("chat", "messages")
_ROUTES: Final[Mapping[Wire, Route]] = MappingProxyType({"chat": Route.CHAT_COMPLETIONS, "messages": Route.MESSAGES})


@dataclass(frozen=True, slots=True)
class Model:
    id: str
    litellm_params: LiteLLMParamsBody
    rate_bucket: RateBucket
    real_model_name: str
    provider: Provider
    skip_reason: str | None = None


@dataclass(frozen=True, slots=True)
class Deployment:
    litellm_params: LiteLLMParamsBody
    rate_bucket: RateBucket
    real_model_name: str
    wire: Wire


@dataclass(frozen=True, slots=True)
class ModelSetup:
    model: str
    model_id: str
    real_model_name: str
    wire: Wire
    rate_bucket: RateBucket
    api_key: str = field(repr=False)


MODELS: Final = (
    Model(
        "openai",
        LiteLLMParamsBody(model=f"openai/{GPT}", api_key="os.environ/OPENAI_API_KEY"),
        RateBucket.OPENAI,
        GPT,
        Provider.OPENAI,
    ),
    Model(
        "azure_openai",
        LiteLLMParamsBody(
            model=f"azure/{GPT_ON_AZURE}", api_base="os.environ/AZURE_API_BASE", api_key="os.environ/AZURE_API_KEY"
        ),
        RateBucket.AZURE_OPENAI,
        GPT_ON_AZURE,
        Provider.AZURE,
    ),
    Model(
        "bedrock_mantle",
        LiteLLMParamsBody(model=f"bedrock_mantle/openai.{GPT}", aws_region_name=_BEDROCK_REGION),
        RateBucket.BEDROCK_MANTLE,
        GPT,
        Provider.BEDROCK_MANTLE,
    ),
    Model(
        "bedrock_runtime",
        LiteLLMParamsBody(model=f"bedrock/global.openai.{GPT}", aws_region_name=_BEDROCK_REGION),
        RateBucket.BEDROCK_CONVERSE,
        GPT,
        Provider.BEDROCK,
        skip_reason="Stage IAM lacks bedrock:InvokeModel on the default Bedrock Runtime project",
    ),
    Model(
        "claude_bedrock",
        LiteLLMParamsBody(model=f"bedrock/us.anthropic.{CLAUDE}", aws_region_name=_BEDROCK_REGION),
        RateBucket.BEDROCK_CONVERSE,
        CLAUDE,
        Provider.BEDROCK,
    ),
    Model(
        "claude_azure_ai",
        LiteLLMParamsBody(
            model=f"azure_ai/{CLAUDE_OPUS}",
            api_base="os.environ/AZURE_AI_API_BASE",
            api_key="os.environ/AZURE_AI_API_KEY",
        ),
        RateBucket.AZURE,
        CLAUDE_OPUS,
        Provider.AZURE_AI,
    ),
    Model(
        "vertex_ai",
        LiteLLMParamsBody(
            model=f"vertex_ai/{GEMINI}",
            vertex_project="os.environ/VERTEXAI_PROJECT",
            vertex_location=_VERTEX_LOCATION,
            vertex_credentials="os.environ/VERTEXAI_CREDENTIALS",
        ),
        RateBucket.VERTEX_AI,
        GEMINI,
        Provider.VERTEX_AI,
    ),
)


def setup_id(model: Model, wire: Wire) -> str:
    return f"{model.id}-{wire}"


def _param(model: Model, wire: Wire) -> ParameterSet:
    subject: Final = meta(
        Subject(
            domain=Domain.LLM_TRANSLATION,
            route=_ROUTES[wire],
            providers=(model.provider,),
            models=(model.litellm_params.model,),
            mode=Mode.STREAM,
        )
    )
    skip: Final = () if model.skip_reason is None else (pytest.mark.skip(reason=model.skip_reason),)
    return pytest.param(
        Deployment(model.litellm_params, model.rate_bucket, model.real_model_name, wire),
        id=setup_id(model, wire),
        marks=(subject, *skip),
    )


SETUPS: Final = tuple(_param(model, wire) for model, wire in product(MODELS, WIRES))
SETUP_IDS: Final = frozenset(setup.id for setup in SETUPS)


def require_feature(present: bool, run: CopilotRun) -> None:
    _require_feature(present, run)


def with_expected_failures(reasons: Mapping[str, str]) -> tuple[ParameterSet, ...]:
    unknown: Final = frozenset(reasons) - SETUP_IDS
    if unknown:
        raise ValueError(f"no such Copilot setups: {sorted(unknown)}")
    return _with_expected_failures(SETUPS, reasons)
