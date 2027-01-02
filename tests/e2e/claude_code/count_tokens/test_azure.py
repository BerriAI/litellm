"""count_tokens x Azure (Microsoft Foundry).

HTTP-probe row. Unlike the CLI-driven rows, this test never invokes
the `claude` CLI: it `POST`s directly to
`{proxy}/v1/messages/count_tokens` for each Claude tier and asserts
the response is shaped `{"input_tokens": <positive int>}`.

The (feature, provider) for this cell is inferred from the file path by
`tests/e2e/claude_code/conftest.py`:

    tests/e2e/claude_code/count_tokens/test_azure.py
                       ^^^^^^^^^^^^      ^^^^^
                       feature_id        provider

Why HTTP probe instead of CLI:

Claude Code calls `count_tokens` internally to compute budget /
context-window usage display, but the result is consumed by the CLI
in-process and never appears in stream-json events. There is no CLI
flag that emits the count to stdout in a way our existing
stream-json parser can pick up, so we can't test the endpoint round
trip through the CLI surface.

The proxy *is* expected to expose `/v1/messages/count_tokens` for
every Claude-style provider it routes to -- LiteLLM has historically
had provider-specific bugs in this endpoint (Vertex AI `count_tokens`
returned 400 to proxy gateways; see Claude Code release notes 2.1.121).
Treating it as a matrix row keeps regressions in the cron's daily
diff.

The cell goes red if *any* tier's probe fails the minimal shape
check; the matrix's per-cell aggregator handles that automatically.
Three tiers run sequentially because count_tokens is cheap (<100ms
per request typical) and the parallelization that matters for the
CLI rows isn't useful here.
"""

from __future__ import annotations

import pytest

from e2e_http import AZURE_FOUNDRY_RATE_LIMIT_MARKER, tolerate_provider_rate_limit
from e2e_metadata import Domain, Mode, Provider, Route, Subject, meta
from claude_code._env import require_proxy_client
from claude_code.http_probe import (
    assert_count_tokens_shape,
    probe_count_tokens,
)


AZURE_MODELS = [
    "claude-haiku-5-5-azure",
    "claude-sonnet-5-6-azure",
    "claude-opus-5-6-azure",
    "claude-fable-5-2-azure",
]


@pytest.mark.covers("llm.messages.azure_foundry.count_tokens.nonstream.works")
@meta(
    Subject(
        domain=Domain.LLM_TRANSLATION,
        route=Route.COUNT_TOKENS,
        providers=(Provider.AZURE_AI,),
        models=tuple(AZURE_MODELS),
        mode=Mode.NONSTREAM,
    )
)
def test_count_tokens_azure(compat_result):
    """Probe `/v1/messages/count_tokens` for each Azure (Microsoft Foundry) tier and
    assert the response shape."""
    client, api_key = require_proxy_client(compat_result)

    failures = []
    for model in AZURE_MODELS:
        # The tier's token quota is shared with the CLI rows, so Azure's own 429 is waited out, not failed on.
        result = tolerate_provider_rate_limit(
            lambda model=model: probe_count_tokens(client=client, api_key=api_key, model=model),
            marker=AZURE_FOUNDRY_RATE_LIMIT_MARKER,
        )
        shape_error = assert_count_tokens_shape(result)
        if shape_error is not None:
            error = f"[{model}] count_tokens probe failed: {shape_error}"
            compat_result.add({"status": "fail", "error": error})
            failures.append(error)
            continue

        compat_result.add({"status": "pass"})

    if failures:
        pytest.fail("; ".join(failures), pytrace=False)
