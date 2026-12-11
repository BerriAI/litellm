from collections.abc import Mapping
from typing import Final, Literal

AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY: Final = "azure_model_router_selected_model"


def azure_ai_route(model: str) -> Literal["agents", "model_router", "default"]:
    if "agents/" in model:
        return "agents"
    model_lower: Final = model.lower()
    if "model-router" in model_lower or "model_router" in model_lower:
        return "model_router"
    return "default"


def model_router_selected_model(hidden_params: Mapping[str, object] | None) -> str | None:
    if not hidden_params:
        return None
    selected: Final = hidden_params.get(AZURE_MODEL_ROUTER_SELECTED_MODEL_KEY)
    return selected if isinstance(selected, str) and selected else None


def is_model_router_call(model: str | None = None, hidden_params: Mapping[str, object] | None = None) -> bool:
    if model_router_selected_model(hidden_params) is not None:
        return True
    deployment_model: Final = (
        hidden_params.get("litellm_model_name") or hidden_params.get("model") if hidden_params is not None else None
    )
    return any(
        isinstance(candidate, str) and azure_ai_route(candidate) == "model_router"
        for candidate in (deployment_model, model)
    )
