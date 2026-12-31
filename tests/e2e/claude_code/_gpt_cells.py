"""Shared plumbing for the GPT-6 (Sol / Terra / Luna / Astra) provider columns.

The columns track the newest generally available model in each OpenAI
tier: Sol (flagship, GPT-6.2), Terra (balanced, GPT-6.1), Luna (fast,
GPT-6) and Astra (GPT-6.3), a family OpenAI added with GPT-6. Claude
Code can drive all four through a LiteLLM proxy that translates the
Anthropic Messages API to each provider's native shape. Four provider
columns cover "OpenAI plus the big three clouds":

    openai          OpenAI API             (openai/gpt-6*)
    azure_openai    Azure OpenAI           (azure/gpt-6*; Azure trails
                                            OpenAI, see test_config.yaml)
    bedrock_mantle  AWS Bedrock, Mantle    (bedrock_mantle/openai.gpt-6*,
                                            Responses API)
    vertex_ai_gpt   GCP Vertex AI          not_applicable — Vertex does
                                           not offer the closed-weight
                                           GPT-6 family; Model Garden
                                           carries only the open-weight
                                           gpt-oss MaaS models

The azure_openai column runs unconditionally when the Azure GPT
deployments exist. The openai column is opt-in via
`COMPAT_OPENAI_GPT_CELLS=1` because under the full stage suite those
cells routinely burn minutes on Claude CLI timeouts. The bedrock_mantle
column is opt-in via `COMPAT_MANTLE_CELLS=1`, which the stage pipelines
set for the scheduled main run and for a PR that selects this suite;
without the flag each Mantle cell skips and its matrix cell publishes as
`not_tested`. With the flag, a Mantle model the AWS account has no
Marketplace subscription for is left out of the cell and recorded as
`not_tested` with Bedrock's own error (see `mantle_models_with_access`),
so only a model the account can call can turn the cell red.
The `vertex_ai_gpt` column needs no flag either way: its cells report
a static `not_applicable` and never touch the network.
"""

from __future__ import annotations

import os
import warnings
from typing import Sequence

import pytest
from pydantic import BaseModel

from e2e_http import Result, UnauthorizedError, UnknownApiError
from models import AnthropicMessagesBody, ChatMessage

from claude_code.http_probe import acquire_rate_limit_token

MANTLE_CELLS_ENV = "COMPAT_MANTLE_CELLS"
MARKETPLACE_SUBSCRIBE_ACTION = "aws-marketplace:Subscribe"
OPENAI_GPT_CELLS_ENV = "COMPAT_OPENAI_GPT_CELLS"

VERTEX_AI_GPT_NOT_APPLICABLE_REASON = (
    "GCP Vertex AI does not offer OpenAI's closed-weight GPT-6 family "
    "(Sol / Terra / Luna / Astra); Model Garden carries only the open-weight "
    "gpt-oss MaaS models. Convert this column's cells to live tests if "
    "Google adds the GPT-6 models."
)


def skip_unless_mantle_cells_enabled() -> None:
    """Skip the calling test unless `COMPAT_MANTLE_CELLS` opts the
    Bedrock Mantle cells in.

    A skipped cell is recorded as `not_tested` in the published matrix
    (see the skip handling in `tests/e2e/claude_code/conftest.py`).
    """
    if os.environ.get(MANTLE_CELLS_ENV, "").strip().lower() in {"1", "true", "yes"}:
        return
    pytest.skip(f"Bedrock Mantle GPT-6 cells are opt-in; set {MANTLE_CELLS_ENV}=1 to run them")


def marketplace_denial[R: BaseModel](result: Result[R]) -> str | None:
    """Return Bedrock's error when it refused the call because the AWS account
    is not subscribed to the model, else None."""
    match result:
        case UnauthorizedError(body=body) | UnknownApiError(body=body) if MARKETPLACE_SUBSCRIBE_ACTION in body:
            return body
        case _:
            return None


def mantle_models_with_access(compat_result, models: Sequence[str]) -> list[str]:
    """Return the Mantle models this AWS account can call.

    Each model gets one `/v1/messages` request first. A model Bedrock refuses
    with an `aws-marketplace:Subscribe` denial is recorded as `not_tested`
    with that error and left out, because the Claude CLI would only retry the
    denial until it times out. Any other answer keeps the model in the cell,
    so the CLI run reports it. Skips when the account can call none of them.
    """
    from claude_code._env import require_proxy_client

    client, api_key = require_proxy_client(compat_result)
    served: list[str] = []
    for model in models:
        acquire_rate_limit_token(model)
        denial = marketplace_denial(
            client.messages(
                api_key,
                AnthropicMessagesBody(
                    model=model,
                    max_tokens=16,
                    messages=[ChatMessage(role="user", content="Reply with the single word 'pong'.")],
                ),
            )
        )
        if denial is None:
            served.append(model)
            continue
        reason = f"[{model}] AWS account is not subscribed to this Bedrock Mantle model: {denial}"
        compat_result.add({"status": "not_tested", "reason": reason})
        warnings.warn(reason, stacklevel=2)
    if not served:
        pytest.skip(f"AWS account is subscribed to none of the Bedrock Mantle models {list(models)}")
    return served


def skip_unless_openai_gpt_cells_enabled() -> None:
    """Skip OpenAI GPT-6 columns unless `COMPAT_OPENAI_GPT_CELLS` opts them in.

    Under the full stage suite these cells routinely hit 120s Claude CLI
    timeouts and rate-limit-shaped retries across Sol/Terra/Luna/Astra, burning
    ~8+ minutes per cell without a stable green. Opt in when exercising
    the OpenAI GPT translation path in isolation.
    """
    if os.environ.get(OPENAI_GPT_CELLS_ENV, "").strip().lower() in {"1", "true", "yes"}:
        return
    pytest.skip(
        f"OpenAI GPT-6 cells are opt-in; set {OPENAI_GPT_CELLS_ENV}=1 "
        "to run them (stage suite timeouts under concurrent load)"
    )
