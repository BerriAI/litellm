"""Only the Codex desktop app sends heartbeats, so this row sends its request by hand: the thread so far, then the
heartbeat as a `function_call_output` with a null `call_id` and a `name`, which OpenAI requires when there is no call."""

from __future__ import annotations

from typing import Final, cast

import pytest
from cli_harness.rate_limiter import get_default_limiter
from codex.setups import SETUPS, ModelSetup
from e2e_config import unique_marker
from llm_translation.sdk_clients import NO_PROXY_CACHE, build_sdk_clients
from openai.types.responses import FunctionToolParam, ResponseInputParam

pytestmark = pytest.mark.e2e

SHELL_TOOL: Final[FunctionToolParam] = {
    "type": "function",
    "name": "shell",
    "description": "Runs a shell command and returns its output.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    "strict": False,
}


def _heartbeat_thread(marker: str) -> ResponseInputParam:
    return cast(  # cast-ok: the SDK types call_id as a string, and a null call_id is the shape under test
        ResponseInputParam,
        [
            {"type": "message", "role": "user", "content": "Watch my PRs and tell me when something changes."},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]},
            {
                "type": "function_call_output",
                "call_id": None,
                "name": "heartbeat",
                "output": f"<heartbeat>Do not run any command. Reply with exactly {marker} and nothing else.</heartbeat>",
            },
        ],
    )


@pytest.mark.parametrize("deployment", SETUPS)
class TestCodexHeartbeatWithNoCallId:
    def test_answers_the_heartbeat(self, setup: ModelSetup) -> None:
        marker: Final = unique_marker()
        client: Final = build_sdk_clients().openai(setup.api_key)
        _ = get_default_limiter().acquire(setup.rate_bucket)
        with client.responses.stream(
            model=setup.model,
            instructions="You are a coding agent that watches the user's pull requests.",
            input=_heartbeat_thread(marker),
            tools=[SHELL_TOOL],
            store=False,
            extra_body=dict(NO_PROXY_CACHE),
        ) as stream:
            response: Final = stream.get_final_response()
        assert marker in response.output_text, response
