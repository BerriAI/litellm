from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, Field, SecretStr

from .base import GuardrailConfigModel

HEADROOM_REQUEST_CONTEXT_KEY: Final = "_headroom_request_context"

HeadroomCompressionMode: TypeAlias = Literal["lossless", "lossy_inline", "ccr"]


@dataclass(frozen=True, slots=True)
class HeadroomGatewayTurn:
    """A gateway turn Headroom may ask LiteLLM to call the model again for, and the round the next answer is.

    ``tools`` are the tools the turn was sent with, as the caller sent them and as Headroom rewrote them; a
    re-drive may offer the model only these. ``sent_tools`` are the ones the last model call had. ``is_messages_request`` says the turn was opened on an Anthropic
    Messages request, the shape Headroom then reads every answer in.
    """

    turn_id: str
    round: int = 0
    tools: tuple[Mapping[str, object], ...] = ()
    is_messages_request: bool = False
    sent_tools: tuple[Mapping[str, object], ...] = ()


@dataclass(frozen=True, slots=True)
class HeadroomRequestContext:
    issued_hashes: frozenset[str]
    affinity: str | None
    expires_at: float
    owner: str = field(repr=False)
    api_base: str = field(repr=False)
    api_key: SecretStr | None = field(repr=False)
    gateway_turn: HeadroomGatewayTurn | None = None


class HeadroomGuardrailConfigModel(GuardrailConfigModel[BaseModel]):
    api_base: str | None = Field(
        default=None,
        description="Base URL for the headroom compression service (e.g. https://api.headroom.ai). Falls back to HEADROOM_API_BASE env var.",
    )
    api_key: str | None = Field(
        default=None,
        description="API key for the headroom compression service. Falls back to HEADROOM_API_KEY env var.",
    )
    model: str | None = Field(
        default=None,
        description="Model name forwarded to the headroom /v1/compress endpoint.",
    )
    unreachable_fallback: Literal["fail_closed", "fail_open"] = Field(
        default="fail_closed",
        description=(
            "Behavior when the headroom compression service is unreachable or errors. "
            "'fail_closed' raises an error (default). 'fail_open' logs a critical error and "
            "forwards the request uncompressed instead of blocking it."
        ),
    )
    ccr_retrieval: bool = Field(
        default=True,
        description="Inject the Headroom retrieval tool for hashes declared by the compression service.",
    )
    gateway_turn: bool = Field(
        default=False,
        description=(
            "Off by default. Send Headroom the whole provider request and forward the request it returns, so the "
            "provider's prompt cache stays warm from turn to turn within a session. Headroom rewrites tool "
            "definitions, so a session's first request cannot reuse a prompt cache written without this option, "
            "which can make short sessions cost more. Requests with tools or history call Headroom, so a hung "
            "Headroom delays them by `timeout` until the call is paused. Needs headroom-ai 0.44.0 or later; an "
            "older Headroom is detected and served by per-message compression instead."
        ),
    )
    compression_mode: HeadroomCompressionMode = Field(
        default="lossless",
        description=(
            "How Headroom compresses the gateway turn. 'lossless' keeps messages and tool output as sent and only "
            "shrinks tool definitions by removing annotations such as examples, titles and deprecation flags, so it "
            "saves little and, unlike per-message compression, leaves tool output at full size. In either mode "
            "Headroom also cuts tool descriptions when its `HEADROOM_TOOL_DESC_MAX_CHARS` is set, and turn hooks "
            "installed on Headroom can defer tools or rewrite messages. 'lossy_inline' also summarizes tool output, "
            "saving far more but able to change answers, with no way for the model to get the original back. With "
            "'lossy_inline' and several Headroom replicas, route each session to one replica by the "
            "`x-headroom-affinity` header LiteLLM sends. 'ccr' also summarizes tool output but leaves a marker the "
            "model can resolve with Headroom's `headroom_retrieve` tool; it needs `gateway_turn_redrive` and, with "
            "several Headroom replicas, the same per-session routing. A request that cannot be re-driven is "
            "compressed 'lossless' instead: a Responses API request, one with no session id, a pass-through request, "
            "and one another input check reads after Headroom."
        ),
    )
    gateway_turn_redrive: bool = Field(
        default=False,
        description=(
            "Off by default. On a gateway turn, let Headroom ask LiteLLM to call the model again before the client "
            "gets an answer, for example when the model calls `headroom_retrieve` for content Headroom cut. "
            "LiteLLM sends Headroom the model's answer and runs the next call itself, up to `max_agentic_loops` "
            "rounds, and the client sees only the final answer. Covers /v1/messages and /v1/chat/completions "
            "requests that carry a session id; streamed ones only with `compression_mode: ccr`. A streamed "
            "/v1/messages turn keeps streaming until the model calls a tool, and the rest arrives "
            "once Headroom is done; a streamed chat completion Headroom may re-drive is answered in one piece. Needs "
            "headroom-ai 0.46.0 or later."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Headroom"
