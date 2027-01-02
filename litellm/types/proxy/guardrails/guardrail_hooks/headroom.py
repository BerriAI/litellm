from dataclasses import dataclass, field
from typing import Final, Literal, TypeAlias, get_args

from pydantic import BaseModel, Field, SecretStr

from .base import GuardrailConfigModel

HEADROOM_REQUEST_CONTEXT_KEY: Final = "_headroom_request_context"

HeadroomCompressionMode: TypeAlias = Literal["lossless", "lossy_inline"]

HeadroomRequestField: TypeAlias = Literal["model", "reasoning_effort"]


@dataclass(frozen=True, slots=True)
class HeadroomRequestContext:
    issued_hashes: frozenset[str]
    affinity: str | None
    expires_at: float
    owner: str = field(repr=False)
    api_base: str = field(repr=False)
    api_key: SecretStr | None = field(repr=False)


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
            "`x-headroom-affinity` header LiteLLM sends."
        ),
    )
    gateway_turn_request_fields: tuple[HeadroomRequestField, ...] | None = Field(
        default=None,
        json_schema_extra={"ui_type": "multiselect", "options": list(get_args(HeadroomRequestField))},
        description=(
            "Off by default. Request fields the gateway turn may also change, beyond messages, system prompt and "
            "tools; any other change Headroom makes to the request is dropped. 'model' moves the request to the "
            "model Headroom returns, but only when it is a model on this proxy that the key, its team and its user "
            "may call within its per-model budgets and rate limits, with a request body that model accepts (such as a "
            "client `api_base`), and never when the guardrail's `model` is set; otherwise the request keeps its model. "
            "It also keeps its model when the returned model has guardrails or policies the requested one does not, "
            "or a per-model rate limit of the caller's, or lacks the tags tag routing needs, and then keeps the "
            "caller's effort too. A request that moves falls back to the requested model if the returned one fails, so "
            "a request with fallbacks disabled never moves, and the response names the model that ran. "
            "'reasoning_effort' "
            "sends Headroom only the effort level the caller set (`reasoning_effort`, `reasoning.effort` or "
            "`output_config.effort`) and takes a lower level Headroom returns in its place, never adding or raising one, "
            "unless the model that runs is known to refuse that level, or its levels are unknown and "
            "`fallback_on_unsupported_params` is off, and never when the guardrail's `model` is set. Spend is "
            "tracked on the model the request is sent to."
        ),
    )

    @staticmethod
    def ui_friendly_name() -> str:
        return "Headroom"
