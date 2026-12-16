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
            "forwards the request uncompressed instead of blocking it."
        ),
    )
    ccr_retrieval: bool = Field(
        default=True,
        description="Inject the Headroom retrieval tool for hashes declared by the compression service.",
    )
    gateway_turn: bool = Field(
        default=True,
        description=(
            "Send Headroom the whole provider request and forward the request it returns, which keeps the "
            "provider's prompt cache warm and compresses Claude Code and Codex traffic. Needs headroom-ai 0.44.0 "
            "or later; an older Headroom is detected and served by per-message compression instead."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Headroom"
