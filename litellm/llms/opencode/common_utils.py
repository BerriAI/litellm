import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import provider_reported_usage_cost, set_response_cost_in_hidden_params
from litellm.litellm_core_utils.provider_affinity import add_provider_affinity_header
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import ModelResponse

OPENCODE_PROVIDER: Final = "opencode"
OPENCODE_GO_PROVIDER: Final = "opencode_go"


class OpenCodeError(BaseLLMException):
    pass


def is_opencode_api_base(api_base: str | None) -> bool:
    return bool(
        api_base
        and re.fullmatch(
            r"https://opencode\.ai/(?:zen(?:/go)?|inference(?:/(?:go|us))?(?:/(?:openai|anthropic|google))?)(?:/v1|/v1beta)?/?",
            api_base,
        )
    )


def opencode_model_info(model: str, provider: str = OPENCODE_PROVIDER) -> Mapping[str, object]:
    import litellm

    prefix: Final = f"{provider}/"
    raw: Final[object] = litellm.model_cost.get(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # legacy mutable catalog, validated below
        f"{provider}/{model.removeprefix(prefix)}", {}
    )
    return TypeAdapter(Mapping[str, object]).validate_python(raw)


def opencode_endpoint(model: str, provider: str = OPENCODE_PROVIDER) -> str:
    endpoints: Final = TypeAdapter(tuple[str, ...]).validate_python(
        opencode_model_info(model, provider).get("supported_endpoints") or ()
    )
    return next(iter(endpoints), "/v1/chat/completions")


def _opencode_family(endpoint: str) -> str:
    if endpoint == "/v1/messages":
        return "anthropic/v1"
    if endpoint == "/v1beta/models":
        return "google/v1beta"
    return "openai/v1"


_OPENCODE_SERVICE_BASE: Final = re.compile(
    r"(?P<service>https://opencode\.ai/inference(?:/(?:go|us))?)(?:/(?:openai|anthropic|google))?(?:/v1|/v1beta)?/?",
    re.IGNORECASE,
)


def _with_family(api_base: str, family: str) -> str:
    service: Final = _OPENCODE_SERVICE_BASE.fullmatch(api_base)
    return f"{service['service']}/{family}" if service else api_base


def opencode_api_base(api_base: str | None, model: str = "", provider: str = OPENCODE_PROVIDER) -> str:
    family: Final = _opencode_family(opencode_endpoint(model, provider))
    if provider == OPENCODE_GO_PROVIDER:
        configured_go: Final = api_base or get_secret_str("OPENCODE_GO_API_BASE") or "https://opencode.ai/inference/go"
        return _with_family(configured_go, family)
    return _with_family(api_base or get_secret_str("OPENCODE_API_BASE") or "https://opencode.ai/inference", family)


def opencode_api_key(api_key: str | None, provider: str = OPENCODE_PROVIDER) -> str | None:
    if provider == OPENCODE_GO_PROVIDER:
        return api_key or get_secret_str("OPENCODE_GO_API_KEY") or get_secret_str("OPENCODE_API_KEY")
    return api_key or get_secret_str("OPENCODE_API_KEY")


def opencode_headers(
    headers: Mapping[str, object],
    params: object,
    api_key: str | None,
    model: str,
    provider: str = OPENCODE_PROVIDER,
) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned request and headers
    import litellm

    resolved_key: Final = opencode_api_key(api_key, provider)
    if not resolved_key:
        error_message: Final = (
            "Set OPENCODE_API_KEY or OPENCODE_GO_API_KEY or pass api_key for OpenCode Go."
            if provider == OPENCODE_GO_PROVIDER
            else "Set OPENCODE_API_KEY or pass api_key for OpenCode."
        )
        raise litellm.AuthenticationError(
            message=error_message,
            llm_provider=provider,
            model=model,
        )
    return add_provider_affinity_header(
        {"Content-Type": "application/json", **headers, "Authorization": f"Bearer {resolved_key}"},
        params,
        "x-opencode-session",
    )


def opencode_billing_fields(usage_metadata: object) -> Mapping[str, object]:
    if not isinstance(usage_metadata, Mapping):
        return MappingProxyType({})
    fields: Final = TypeAdapter(dict[str, object]).validate_python(usage_metadata)
    billing: Final = {key: fields[key] for key in ("cost", "opencode") if key in fields}
    return MappingProxyType(billing)


def opencode_reported_cost(
    usage: object, provider: str = OPENCODE_PROVIDER, bill_provider_reported_cost: bool = False
) -> float | None:
    return provider_reported_usage_cost(usage, provider, bill_provider_reported_cost)


def attach_opencode_reported_cost(
    response: ModelResponse | ResponsesAPIResponse,
    usage: object,
    provider: str = OPENCODE_PROVIDER,
    bill_provider_reported_cost: bool = False,
) -> None:
    set_response_cost_in_hidden_params(response, opencode_reported_cost(usage, provider, bill_provider_reported_cost))


def go_model_info(model: str) -> Mapping[str, object]:
    return opencode_model_info(model, OPENCODE_GO_PROVIDER)


def go_endpoint(model: str) -> str:
    return opencode_endpoint(model, OPENCODE_GO_PROVIDER)


def go_api_base(api_base: str | None, model: str = "") -> str:
    return opencode_api_base(api_base, model=model, provider=OPENCODE_GO_PROVIDER)


def go_api_key(api_key: str | None) -> str | None:
    return opencode_api_key(api_key, OPENCODE_GO_PROVIDER)


def go_headers(
    headers: Mapping[str, object],
    params: object,
    api_key: str | None,
    model: str,
) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned request and headers
    return opencode_headers(headers, params, api_key, model, OPENCODE_GO_PROVIDER)


def go_reported_cost(usage: object) -> float | None:
    return opencode_reported_cost(usage, OPENCODE_GO_PROVIDER)


def attach_go_reported_cost(response: ModelResponse | ResponsesAPIResponse, usage: object) -> None:
    attach_opencode_reported_cost(response, usage, OPENCODE_GO_PROVIDER)
