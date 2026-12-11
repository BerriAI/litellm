from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Final, Literal, Protocol, TypeAlias

from pydantic import Field, SecretStr
from typing_extensions import ReadOnly, TypedDict

from litellm.types.llms.base import LiteLLMPydanticObjectBase

# Request.state key for programmatic pass-through callers (e.g. Bedrock proxy) that attach
# JSON without a FastAPI `custom_body` parameter (which would consume the HTTP body).
LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY: Final = "litellm_pass_through_custom_body"

# Request.state key for programmatic pass-through callers that must preserve an
# exact byte/string body, such as AWS SigV4-signed requests.
LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY: Final = "litellm_pass_through_raw_body"

# `model_info` of the router deployment a provider route (e.g. Vertex) resolved for this request.
LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_INFO_STATE_KEY: Final = "litellm_pass_through_deployment_model_info"
LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_NAME_STATE_KEY: Final = "litellm_pass_through_deployment_model_name"

# Resolves that `model_info` from the body actually forwarded, after the `custom_body` envelope and pre-call hooks.
LITELLM_PASS_THROUGH_DEPLOYMENT_PRICING_STATE_KEY: Final = "litellm_pass_through_deployment_pricing"


@dataclass(frozen=True, slots=True)
class DeploymentPricingResolver:
    resolve: Callable[[Mapping[str, object]], Mapping[str, object] | None]


# Attribute set on the FastAPI endpoint function of every user-defined pass-through
# route. Auth reads it off the dispatched endpoint (``request.scope["endpoint"]``) to
# decide whether a request body ``model`` names an upstream model rather than a
# LiteLLM-managed one. Keying off the resolved endpoint (not the request path) means a
# custom path that collides with a built-in route never suppresses model-access checks:
# on a collision FastAPI dispatches the built-in handler, which does not carry this flag.
LITELLM_PASS_THROUGH_ENDPOINT_MARKER: Final = "__litellm_pass_through_endpoint__"

SETTLES_BACKGROUND_RESPONSE_KWARG: Final = "settles_background_response"

WebsocketUpstreamFrameKind: TypeAlias = Literal[
    "starts_turn", "ends_turn", "opens_session", "updates_session", "bills_usage", "refuses_turn", "relayed"
]


class BackgroundResponseSettlement(str, Enum):
    SETTLES = "settles"


class EndpointType(str, Enum):
    VERTEX_AI = "vertex-ai"
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    TINYFISH = "tinyfish"
    GENERIC = "generic"
    DECISIONS = "decisions"


class PassthroughStandardLoggingPayload(TypedDict, total=False):
    """
    Standard logging payload for all pass through endpoints
    """

    url: str
    """
    The full url of the request
    """

    request_method: str | None
    """
    The method of the request
    "GET", "POST", "PUT", "DELETE", etc.
    """

    request_body: dict | None
    """
    The body of the request
    """
    response_body: dict | Sequence[Mapping[str, object]] | None  # only tracked for non-streaming responses
    """
    The body of the response
    """

    cost_per_request: float | None
    """
    The cost per request to the target endpoint

    Optional field, we use this for cost tracking only if it's set.
    """

    end_time: ReadOnly[datetime]


@dataclass(frozen=True, slots=True)
class WebSocketSessionUsage:
    model: str
    custom_llm_provider: str
    response_cost: float | None


class WebSocketSessionMeter(Protocol):
    def measure(self, client_text: str) -> int: ...

    def price(self, total: int) -> WebSocketSessionUsage: ...


class ConfiguredWebSocketSession(Protocol):
    @property
    def max_client_message_bytes(self) -> int | None: ...

    @property
    def deadline(self) -> float | None: ...

    @property
    def initial_message(self) -> SecretStr: ...

    @property
    def upstream_authorization(self) -> SecretStr: ...

    @property
    def provider_error(self) -> int | None: ...

    @property
    def finished(self) -> bool: ...

    def started(self) -> None: ...

    def stopped(self) -> None: ...

    def received(self, frame: str | bytes) -> None: ...

    def usage(self) -> WebSocketSessionUsage: ...


class PassThroughGuardrailSettings(LiteLLMPydanticObjectBase):
    """
    Settings for a specific guardrail on a passthrough endpoint.

    Allows field-level targeting for guardrail execution.
    """

    request_fields: list[str] | None = Field(
        default=None,
        description="JSONPath expressions for input field targeting (pre_call). Examples: 'query', 'documents[*].text', 'messages[*].content'. If not specified, guardrail runs on entire request payload.",
    )
    response_fields: list[str] | None = Field(
        default=None,
        description="JSONPath expressions for output field targeting (post_call). Examples: 'results[*].text', 'output'. If not specified, guardrail runs on entire response payload.",
    )
