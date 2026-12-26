"""Run the Foundry CLI against the proxy's Azure fallback.

The daily proxy points AZURE_API_BASE at the Foundry /anthropic surface
and keeps Azure OpenAI credentials on its GPT deployments. Shared stage
proxies use the Azure OpenAI fallback unless configured separately.
"""

from __future__ import annotations

import os

import pytest
from e2e_metadata import Domain, Mode, Provider, Route, Subject, meta

from claude_code._passthrough import foundry_extra_env, run_passthrough_cell

AZURE_MODELS = [
    "claude-haiku-5-5",
    "claude-sonnet-5-6",
    "claude-opus-5-6",
    "claude-fable-5-2",
]


@pytest.mark.skipif(
    os.environ.get("COMPAT_FOUNDRY_PASSTHROUGH") != "1",
    reason="Set COMPAT_FOUNDRY_PASSTHROUGH=1 when the proxy's /azure fallback targets Foundry /anthropic",
)
@meta(
    Subject(
        domain=Domain.PASSTHROUGH,
        route=Route.PASSTHROUGH,
        providers=(Provider.AZURE,),
        models=tuple(AZURE_MODELS),
        mode=Mode.STREAM,
    )
)
def test_passthrough_azure(compat_result):
    """Drive the `claude` CLI through `{proxy}/azure` and assert a reply."""
    run_passthrough_cell(
        compat_result=compat_result,
        models=AZURE_MODELS,
        prompt="Reply with the single word 'pong' and nothing else.",
        build_extra_env=foundry_extra_env,
    )
