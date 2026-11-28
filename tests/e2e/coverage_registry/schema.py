"""Registry row schema: the contract every denominator cell validates against.

A cell is one customer-noticeable behavior a single e2e test can assert pass/fail
on. `module` is the id's segment-1 prefix (eight of them); dashboard rollups can
split or merge those prefixes. The union is discriminated on `module`, so an LLM
row cannot carry a guardrail field and vice versa.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class Tier(str, Enum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"


class FailBeforeFix(str, Enum):
    proven = "proven"
    unproven = "unproven"


LlmEndpoint = Literal[
    "chat_completions",
    "completions",
    "messages",
    "responses",
    "embeddings",
    "batches",
    "files",
    "rerank",
    "images_generations",
    "images_edits",
    "audio_speech",
    "audio_transcriptions",
    "moderations",
    "realtime",
    "google_native",
    "vector_stores",
    "ocr",
    "bedrock_native",
]

LlmRoute = Literal[
    "anthropic",
    "azure_foundry",
    "azure_openai",
    "bedrock_converse",
    "bedrock_invoke",
    "bedrock_mantle",
    "cohere",
    "gemini",
    "hosted_vllm",
    "ollama",
    "ollama_chat",
    "openai",
    "sail",
    "sagemaker",
    "together_ai",
    "vertex",
    "xiaomi_mimo",
]

LlmCapability = Literal[
    "assume_role",
    "basic",
    "batch_deployment",
    "code_interpreter",
    "count_tokens",
    "govcloud_partition",
    "split_s3_credentials",
    "input_validation",
    "long_context_1m",
    "mid_conversation_system",
    "multi_turn",
    "native_passthrough",
    "pdf_input",
    "logprobs",
    "prompt_cache_1h",
    "prompt_cache_24h",
    "prompt_cache_5m",
    "response_headers",
    "service_tier",
    "structured_output",
    "thinking",
    "thinking_with_tool_use",
    "top_k",
    "tool_search",
    "tool_search_history",
    "tool_use",
    "upstream_stream_failure",
    "transcription",
    "translation",
    "vision",
    "web_search",
    "web_search_server_tool",
]


class _Base(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    tier: Tier
    assertions: tuple[str, ...]
    source: str
    rationale: str = ""
    fail_before_fix: FailBeforeFix = FailBeforeFix.unproven
    supported: bool = True


CostCheck = Literal["calculation", "attribution", "reconciliation"]
CostPricing = Literal["default", "custom"]


class LlmCell(_Base):
    module: Literal["llm"]
    subject_endpoint: LlmEndpoint
    route: LlmRoute
    capability: LlmCapability
    streaming: Literal["stream", "nonstream", "na"]
    cost_check: CostCheck | None = None
    pricing: CostPricing | None = None


class MgmtCell(_Base):
    module: Literal["mgmt"]
    surface: Literal["api", "ui"]


class McpCell(_Base):
    module: Literal["mcp"]
    operation: str
    auth_family: Literal["none", "api_key", "bearer", "oauth"]


class ReliabilityCell(_Base):
    module: Literal["reliability"]
    behavior: str
    variant: str
    exercised_on: tuple[str, ...]


class QuotaCell(_Base):
    module: Literal["quota_management"]
    behavior: Literal["ratelimit", "budget", "spend_tracking"]
    variant: str
    exercised_on: tuple[str, ...]


class LoggingCell(_Base):
    module: Literal["logging"]
    event: str
    exercised_on: tuple[str, ...]


class GuardrailCell(_Base):
    module: Literal["guardrail"]
    hook_point: str
    exercised_on: tuple[str, ...]


class OtherCell(_Base):
    module: Literal["other"]
    area: str


Cell = Annotated[
    LlmCell | MgmtCell | McpCell | ReliabilityCell | QuotaCell | LoggingCell | GuardrailCell | OtherCell,
    Field(discriminator="module"),
]

CELL_ADAPTER: TypeAdapter[Cell] = TypeAdapter(Cell)

CORE_LLM_ENDPOINTS: frozenset[str] = frozenset(
    {
        "chat_completions",
        "messages",
        "responses",
    }
)

PREFIX_ROLLUP: dict[str, str] = {
    "mcp": "MCPs",
    "mgmt": "Management/UI",
    "reliability": "Reliability & Performance",
    "quota_management": "Quota Management",
    "logging": "Logging & Guardrails",
    "guardrail": "Logging & Guardrails",
    "other": "Other",
}

MODULE_ORDER: tuple[str, ...] = (
    "Core LLMs",
    "Non-Core LLMs",
    "MCPs",
    "Management/UI",
    "Reliability & Performance",
    "Quota Management",
    "Logging & Guardrails",
    "Other",
)

LOKI_MODULE_LABELS: dict[str, str] = {
    "Core LLMs": "core_llms",
    "Non-Core LLMs": "non_core_llms",
    "MCPs": "mcp",
    "Management/UI": "management_ui",
    "Reliability & Performance": "reliability_performance",
    "Quota Management": "quota_management",
    "Logging & Guardrails": "logging_guardrails",
    "Other": "other",
}


def dashboard_module(cell: Cell) -> str:
    """Return the Grafana/reporting module for a registry cell."""
    if isinstance(cell, LlmCell):
        if cell.subject_endpoint in CORE_LLM_ENDPOINTS:
            return "Core LLMs"
        return "Non-Core LLMs"
    return PREFIX_ROLLUP[cell.module]


def loki_module_label(module: str) -> str:
    """Return the log-safe Loki label for a dashboard module."""
    return LOKI_MODULE_LABELS[module]


class CostParityNode(BaseModel):
    """One collected cost parity test node and the registry cell it covers. `execution`
    names the scenario run at one pricing variant whose single module-scoped execution
    its three checks share. `deferred_reason` is set where the user deferred the check
    for a confirmed product gap: the node carries a skip mark with that reason, so its
    expected outcome is skipped, never passed, until the skip is removed with the fix.
    `blocked_reason` is set where the check is skipped because what it would price is
    not observable, naming the missing observable; its expected outcome is skipped too."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    nodeid: str
    cell: str
    execution: str
    deferred_reason: str | None = None
    blocked_reason: str | None = None


class CostParityNodeMap(BaseModel):
    """llm_cost_parity_nodes.json: the exact pytest nodeid of every cost parity check, so a
    status join reads a node's outcome without parsing its name. Version 2 added each
    node's `execution`, `deferred_reason` and `blocked_reason`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[2]
    nodes: tuple[CostParityNode, ...]


CostParityFamily = Literal["G", "V", "BC", "BI", "BC/BI", "BM", "BU", "AZ", "AF"]
CostParityFlag = Literal["", "!S", "!C", "!D"]
CostParityDisposition = Literal["mapped", "not_billable", "deferred", "blocked"]


class CostParitySource(BaseModel):
    """One baseline translation test node in cost parity scope. `mapped` names the cost
    cells that mirror it; every other disposition carries the reason it has none.
    `verification_gap` marks a mapped node whose live run waits on something outside
    the cells, such as credentials the user deferred."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    nodeid: str
    family: CostParityFamily
    flag: CostParityFlag
    disposition: CostParityDisposition
    cells: tuple[str, ...] = ()
    reason: str | None = None
    verification_gap: str | None = None


class CostParitySources(BaseModel):
    """llm_cost_parity_sources.json: every in-scope baseline node collected at
    `baseline_sha`, the cost parity denominator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1]
    baseline_sha: str
    sources: tuple[CostParitySource, ...]
