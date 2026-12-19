"""Read-only repository planning with the Throng CLI (tested with 0.5.20)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm.harness.errors import CapabilityUnsupported, HarnessError
from litellm.harness.types import Capabilities, Event, Harness, Text
from litellm.llms.base_llm.harness.transformation import (
    BaseCLIHarnessConfig,
    HarnessSessionSetup,
    HarnessTurnError,
    HarnessTurnRequest,
    HarnessTurnResponse,
    event_list,
)

if TYPE_CHECKING:
    from litellm.harness.context import SessionContext

# In 0.5.20, repository settings override THRONG_CONFIG. MCP discovery
# also starts configured servers before plan mode filters the tool list.
# Check on every turn, inside the sandbox. No prompt is evaluated by sh.
_LAUNCH: Final = """
if [ -L .throng ]; then exit 78; fi
for file in .throng/config.toml .mcp.json .throng/mcp.json; do
    if [ -e "$file" ] || [ -L "$file" ]; then exit 78; fi
done
exec "$@"
"""


@dataclass
class ThrongStreamState:
    text: str | None = None
    session: str | None = None


class ThrongHarnessConfig(BaseCLIHarnessConfig[None, ThrongStreamState]):
    harness = Harness.THRONG
    options_type = type(None)
    capabilities = Capabilities(
        structured_output=False,
        tool_approval=False,
        tool_filtering=False,
        history=False,
        custom_tools=False,
        skills=False,
        resume=False,
        permission_modes=frozenset({"read-only"}),
    )

    def get_binary(self) -> str:
        return "throng"

    def get_install_hint(self) -> str:
        return "mise use -g aqua:Mattbusel/throng@0.5.20 (requires a POSIX sandbox)"

    def validate_environment(self, ctx: SessionContext) -> None:
        super().validate_environment(ctx)
        if not ctx.model:
            raise ValueError("Harness.THRONG needs model=")
        if ctx.max_turns is not None:
            raise CapabilityUnsupported("Throng does not support max_turns")

    def transform_session_setup(self, ctx: SessionContext, private_dir: str) -> HarnessSessionSetup:
        if ctx.endpoint is None:
            raise HarnessError("Throng needs the session model endpoint")
        base_url: Final = ctx.sandbox.host_url(ctx.endpoint.port).rstrip("/") + "/v1"
        # The session endpoint supplies the actual model. Keep model aliases and
        # credentials out of the config file and process arguments.
        config: Final = (
            '[models]\nlead = "openai/litellm"\nrouting = "fixed"\n'
            '[providers.openai]\napi_key_env = "THRONG_SESSION_KEY"\n'
            f"base_url = {json.dumps(base_url)}\n"
        )
        return HarnessSessionSetup(
            files=MappingProxyType({"config.toml": config.encode()}),
            env=MappingProxyType(
                {
                    "THRONG_CONFIG": f"{private_dir}/config.toml",
                    "THRONG_HOME": f"{private_dir}/data",
                    "XDG_CONFIG_HOME": f"{private_dir}/config",
                    "XDG_DATA_HOME": f"{private_dir}/share",
                    "HOME": private_dir,
                    "THRONG_SESSION_KEY": ctx.endpoint.token,
                }
            ),
        )

    def transform_turn_request(
        self,
        ctx: SessionContext,
        setup: HarnessSessionSetup,
        private_dir: str,
        prompt: str,
        native_session_id: str | None,
    ) -> HarnessTurnRequest:
        resume: Final = ("--resume", native_session_id) if native_session_id else ()
        return HarnessTurnRequest(
            argv=(
                "sh",
                "-c",
                _LAUNCH,
                "throng-launch",
                "throng",
                "--repo",
                ".",
                "--mode",
                "plan",
                "--model",
                "openai/litellm",
                "--json",
                *resume,
                "-p",
                "-",
            ),
            env=setup.env,
            stdin=f"{ctx.instructions}\n\n{prompt}" if ctx.instructions and not native_session_id else prompt,
        )

    def create_stream_state(self) -> ThrongStreamState:
        return ThrongStreamState()

    def transform_stream_line(self, line: Mapping[str, object], state: ThrongStreamState) -> Sequence[Event]:
        # Intermediate session.turn events can contain the original prompt.
        if line.get("type") != "result" or line.get("exit_code") != 0:
            return event_list()
        outcome = line.get("outcome")
        session = line.get("session")
        if not isinstance(outcome, dict) or outcome.get("stopped") or not isinstance(session, str) or not session:
            return event_list()
        text = outcome.get("text")
        if not isinstance(text, str) or not text.strip():
            return event_list()
        state.session = session
        state.text = text
        return event_list(Text(delta=text))

    def get_native_session_id(self, state: ThrongStreamState) -> str | None:
        return state.session

    def transform_turn_response(
        self,
        ctx: SessionContext,
        state: ThrongStreamState,
        exit_code: int,
        stderr_tail: Sequence[str],
    ) -> HarnessTurnResponse:
        if exit_code == 78:
            raise HarnessTurnError(
                "Throng refuses workspace configuration (.throng/config.toml, .mcp.json, .throng/mcp.json or linked .throng)"
            )
        if exit_code or not state.text:
            raise HarnessTurnError("Throng did not return a complete plan")
        return HarnessTurnResponse(final_text=state.text)
