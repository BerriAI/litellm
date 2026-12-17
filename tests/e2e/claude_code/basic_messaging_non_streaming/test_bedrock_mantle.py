"""basic_messaging_non_streaming x AWS Bedrock Mantle (GPT-6).

Drive the real `claude` CLI in headless mode against a running LiteLLM
proxy that routes Anthropic Messages requests to OpenAI's GPT-6
family (Sol, Terra, Luna, Astra) hosted on AWS Bedrock, and report the
outcome via `compat_result`.

Bedrock exposes the GPT-6 models through the Mantle endpoint, which
speaks the OpenAI Responses API rather than Converse/Invoke; LiteLLM's
`bedrock_mantle/openai.gpt-*` route signs the request with SigV4 and
translates Anthropic Messages to Responses, so this cell exercises a
translation path no other column covers.

The (feature, provider) for this cell is inferred from the file path by
`tests/e2e/claude_code/conftest.py`:

    tests/e2e/claude_code/basic_messaging_non_streaming/test_bedrock_mantle.py
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^      ^^^^^^^^^^^^^^
                       feature_id                         provider

Every GPT cell exercises the four GPT-6 models; the cell only goes
green if all four pass. Mantle cells are opt-in via
COMPAT_MANTLE_CELLS=1 (see `claude_code._gpt_cells`).
"""

from __future__ import annotations

import logging

from e2e_http import UnauthorizedError
from e2e_metadata import Domain, Mode, Provider, Route, Subject, meta
from models import AnthropicMessagesBody, ChatMessage

from claude_code._basic_messaging import run_basic_messaging_cell
from claude_code._env import require_proxy_client
from claude_code._gpt_cells import skip_unless_mantle_cells_enabled
from claude_code.http_probe import _failure_diagnostic

BEDROCK_MANTLE_MODELS = [
    "gpt-6-2-sol-bedrock-mantle",
    "gpt-6-1-terra-bedrock-mantle",
    "gpt-6-luna-bedrock-mantle",
    "gpt-6-3-astra-bedrock-mantle",
]


@meta(
    Subject(
        domain=Domain.LLM_TRANSLATION,
        route=Route.MESSAGES,
        providers=(Provider.BEDROCK_MANTLE,),
        models=tuple(BEDROCK_MANTLE_MODELS),
        mode=Mode.NONSTREAM,
    )
)
def test_basic_messaging_non_streaming_bedrock_mantle(compat_result):
    """Drive the `claude` CLI against the LiteLLM proxy and assert a
    non-empty reply from each GPT-6 model."""
    skip_unless_mantle_cells_enabled()
    proxy = require_proxy_client(compat_result)
    for model in [*BEDROCK_MANTLE_MODELS, "gpt-6-2-astra-bedrock-mantle"]:
        result = proxy.client.messages(
            proxy.api_key,
            AnthropicMessagesBody(
                model=model,
                max_tokens=64,
                messages=[ChatMessage(role="user", content="Reply with pong.")],
            ),
        )
        diagnostic = _failure_diagnostic(result, "/v1/messages")
        if isinstance(result, UnauthorizedError):
            markers = (
                "403",
                "aws-marketplace:Subscribe",
                "AccessDenied",
                "not authorized",
                "not have access",
                "not enabled",
                "not allowed",
                "not subscribed",
                "not supported",
                "model access",
                "permission",
                "subscription",
                "invalid signature",
                "invalid api key",
                "invalid model",
                "CreateInference",
                "authenticationerror",
                "forbidden",
                "expired",
                "agreement",
                "entitlement",
                "allowlist",
                "restricted",
                "use case",
                "region",
                "organization",
            )
            matches = [marker for marker in markers if marker.lower() in result.body.lower()]
            diagnostic += f" error markers: {matches}"
        logging.getLogger(__name__).warning("Mantle probe %s %s", model, diagnostic or "success")
    run_basic_messaging_cell(
        compat_result=compat_result,
        models=BEDROCK_MANTLE_MODELS,
        prompt="Reply with the single word 'pong' and nothing else.",
    )
