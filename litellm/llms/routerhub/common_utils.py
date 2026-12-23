from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.secret_managers.main import get_secret_str

DEFAULT_ROUTERHUB_API_BASE: Final = "https://routerhub.si/v1"
ANTHROPIC_VERSION: Final = "2023-06-01"


class RouterHubError(BaseLLMException):
    pass


def routerhub_model_info(model: str) -> Mapping[str, object]:
    import litellm

    raw: Final[object] = litellm.model_cost.get(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # legacy mutable catalog, validated below
        f"routerhub/{model.removeprefix('routerhub/')}", {}
    )
    return TypeAdapter(Mapping[str, object]).validate_python(raw)


def routerhub_endpoint(model: str) -> str:
    endpoints: Final = TypeAdapter(tuple[str, ...]).validate_python(
        routerhub_model_info(model).get("supported_endpoints") or ()
    )
    if endpoints:
        return endpoints[0]
    bare_model: Final = model.removeprefix("routerhub/").lower()
    if bare_model.startswith("claude-"):
        return "/v1/messages"
    if bare_model.startswith("gpt-"):
        return "/v1/responses"
    return "/v1/chat/completions"


def routerhub_api_base(api_base: str | None) -> str:
    return api_base or get_secret_str("ROUTERHUB_API_BASE") or DEFAULT_ROUTERHUB_API_BASE


def routerhub_api_key(api_key: str | None) -> str | None:
    return api_key or get_secret_str("ROUTERHUB_API_KEY")


def _require_routerhub_api_key(api_key: str | None, model: str) -> str:
    import litellm

    resolved_key: Final = routerhub_api_key(api_key)
    if not resolved_key:
        raise litellm.AuthenticationError(
            message="Set ROUTERHUB_API_KEY or pass api_key for RouterHub.",
            llm_provider="routerhub",
            model=model,
        )
    return resolved_key


def routerhub_bearer_headers(
    headers: Mapping[str, object],
    api_key: str | None,
    model: str,
) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned headers
    resolved_key: Final = _require_routerhub_api_key(api_key, model)
    return {"Content-Type": "application/json", **headers, "Authorization": f"Bearer {resolved_key}"}


def routerhub_messages_headers(
    headers: Mapping[str, object],
    api_key: str | None,
    model: str,
) -> dict[str, object]:  # mutable-ok: protocol handlers mutate the returned headers
    resolved_key: Final = _require_routerhub_api_key(api_key, model)
    cleaned: Final = {key: value for key, value in headers.items() if key.lower() not in {"authorization", "x-api-key"}}
    return {
        "Content-Type": "application/json",
        "anthropic-version": ANTHROPIC_VERSION,
        **cleaned,
        "x-api-key": resolved_key,
    }
