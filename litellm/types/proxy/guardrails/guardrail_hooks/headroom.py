from dataclasses import dataclass
from typing import Final, Literal

from pydantic import BaseModel, Field

from .base import GuardrailConfigModel

HEADROOM_REQUEST_CONTEXT_KEY: Final = "_headroom_request_context"


@dataclass(frozen=True, slots=True)
class HeadroomRequestContext:
    issued_hashes: frozenset[str]
    affinity: str | None
    expires_at: float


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
            "forwards the request uncompressed instead of blocking it. On a gateway turn, an outage "
            "(unreachable, timed out, or HTTP 5xx) always forwards the request unchanged, since nothing "
            "was rewritten yet. Other errors there still follow this setting."
        ),
    )
    ccr_retrieval: bool = Field(
        default=True,
        description="Inject the Headroom retrieval tool for hashes declared by the compression service. Applies only when gateway_turn is false.",
    )
    gateway_turn: bool = Field(
        default=True,
        description=(
            "Headroom only. Send Headroom the whole provider request (messages, system, tools) on its gateway "
            "contract, so history stays byte-stable for the prompt cache and server-side plugins can rewrite tools "
            "and skills. On by default because it degrades on its own: when Headroom doesn't answer in the gateway "
            "shape (an older headroom-ai rejects config.mode or replies with messages only), that request falls back "
            "to compressing a subset of rows, and Headroom is asked again every 5 minutes. With false, the guardrail "
            "always compresses a subset of rows."
        ),
    )
    compression_mode: Literal["lossless", "lossy_inline", "lossless_then_lossy"] | None = Field(
        default="lossless",
        description=(
            "Headroom only. config.mode for a gateway turn. 'lossless' loses nothing and needs no retrieval tool; "
            "'lossy_inline' saves more without a way back. Null uses the Headroom server's default."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Headroom"
