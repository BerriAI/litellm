"""tool_use_streaming x AWS Bedrock Mantle (GPT-6).

Drive the real `claude` CLI in headless `--output-format stream-json`
mode against a running LiteLLM proxy that routes Anthropic Messages
requests to OpenAI's GPT-6 family (Sol, Terra, Luna, Astra) on AWS
Bedrock's Mantle endpoint, ask the model to invoke a built-in tool
(`Bash`), and assert that the upstream (a) emitted a `tool_use`
content block and (b) streamed the tool input incrementally as
`input_json_delta` events.

Mantle streams OpenAI Responses API `function_call_arguments.delta`
events over SigV4-signed SSE; LiteLLM must re-emit them as Anthropic
`input_json_delta` deltas rather than buffering the full input into
one complete block.

Bash is restricted to the exact command `echo pong` plus
`--permission-mode dontAsk`; see `tool_use/test_anthropic.py` for the
security rationale.

Mantle cells are opt-in via COMPAT_MANTLE_CELLS=1 (see
`claude_code._gpt_cells`).

The (feature, provider) for this cell is inferred from the file path by
`tests/e2e/claude_code/conftest.py`:

    tests/e2e/claude_code/tool_use_streaming/test_bedrock_mantle.py
                       ^^^^^^^^^^^^^^^^^^      ^^^^^^^^^^^^^^
                       feature_id              provider
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pytest

from e2e_metadata import Capability, Domain, Mode, Provider, Route, Subject, meta
from claude_code._env import require_proxy
from claude_code._gpt_cells import mantle_models_with_access, skip_unless_mantle_cells_enabled
from claude_code.cli_driver import (
    ClaudeCLIError,
    failure_diagnostic,
    run_claude_models_parallel,
)

BEDROCK_MANTLE_MODELS = [
    "gpt-6-2-sol-bedrock-mantle",
    "gpt-6-1-terra-bedrock-mantle",
    "gpt-6-luna-bedrock-mantle",
    "gpt-6-3-astra-bedrock-mantle",
]

TOOL_USE_PROMPT = (
    "Use the Bash tool to run the command `echo pong` and report what it printed."
)
TOOL_USE_ARGS = [
    "--allowed-tools",
    "Bash(echo pong)",
    "--permission-mode",
    "dontAsk",
    "--include-partial-messages",
]


def _has_tool_use_event(events: Sequence[Mapping[str, Any]]) -> bool:
    for event in events:
        if event.get("type") != "assistant":
            continue
        message = event.get("message") or {}
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                return True
    return False


def _count_input_json_deltas(events: Sequence[Mapping[str, Any]]) -> int:
    """Count `input_json_delta` records among the `stream_event`
    entries. Zero means the proxy collapsed the streamed tool input
    into a single complete block instead of forwarding the incremental
    deltas the upstream emitted."""
    inner_events = (
        event.get("event") for event in events if event.get("type") == "stream_event"
    )
    return sum(
        1
        for inner in inner_events
        if isinstance(inner, Mapping)
        and inner.get("type") == "content_block_delta"
        and isinstance(inner.get("delta"), Mapping)
        and inner["delta"].get("type") == "input_json_delta"
    )


@meta(
    Subject(
        domain=Domain.LLM_TRANSLATION,
        route=Route.MESSAGES,
        providers=(Provider.BEDROCK_MANTLE,),
        models=tuple(BEDROCK_MANTLE_MODELS),
        capabilities=(Capability.FUNCTION_CALLING,),
        mode=Mode.STREAM,
    )
)
def test_tool_use_streaming_bedrock_mantle(compat_result):
    skip_unless_mantle_cells_enabled()
    proxy = require_proxy(compat_result)
    models = mantle_models_with_access(compat_result, BEDROCK_MANTLE_MODELS)

    outcomes = run_claude_models_parallel(
        models=models,
        prompt=TOOL_USE_PROMPT,
        base_url=proxy.base_url,
        api_key=proxy.api_key,
        extra_args=TOOL_USE_ARGS,
    )

    failures = []
    for model in models:
        outcome = outcomes[model]
        if isinstance(outcome, ClaudeCLIError):
            error = f"[{model}] {outcome}"
            compat_result.add({"status": "fail", "error": error})
            failures.append(error)
            continue

        if outcome.exit_code != 0:
            error = f"[{model}] claude CLI failed: {failure_diagnostic(outcome)}"
            compat_result.add({"status": "fail", "error": error})
            failures.append(error)
            continue

        if not _has_tool_use_event(outcome.events):
            error = (
                f"[{model}] no tool_use content block observed in stream-json events"
            )
            compat_result.add({"status": "fail", "error": error})
            failures.append(error)
            continue

        if _count_input_json_deltas(outcome.events) == 0:
            error = (
                f"[{model}] no input_json_delta stream events observed; proxy "
                f"likely buffered the tool input into a complete block or "
                f"stripped fine-grained tool streaming"
            )
            compat_result.add({"status": "fail", "error": error})
            failures.append(error)
            continue

        compat_result.add({"status": "pass"})

    if failures:
        pytest.fail("; ".join(failures), pytrace=False)
