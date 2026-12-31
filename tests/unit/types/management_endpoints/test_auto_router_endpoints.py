from typing import Final

import pytest
from pydantic import BaseModel, ValidationError

from litellm.router_strategy.complexity_router import request_models
from litellm.types.management_endpoints import auto_router_endpoints
from litellm.types.management_endpoints.auto_router_endpoints import (
    EmissaryRouterModelsRequest,
    EmissaryRouterModelsResponse,
)

EMISSARY_RESPONSE_FIELDS: Final = {"default": "router-1", "router_models": [{"id": "router-1"}], "suggested_mapping": {}}


@pytest.mark.parametrize("name", ["RequestComplexityRouterConfig", "AutoRouterRoutingTestRequest"])
def test_old_import_path_returns_the_moved_request_models(name: str) -> None:
    assert getattr(auto_router_endpoints, name) is getattr(request_models, name)


def test_old_import_path_still_raises_for_unknown_attributes() -> None:
    with pytest.raises(AttributeError):
        getattr(auto_router_endpoints, "NotARequestModel")


@pytest.mark.parametrize(
    ("model", "fields"),
    [(EmissaryRouterModelsRequest, {"model_id": "marker-1"}), (EmissaryRouterModelsResponse, EMISSARY_RESPONSE_FIELDS)],
)
def test_emissary_router_models_types_reject_unknown_fields(model: type[BaseModel], fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        model.model_validate({**fields, "unexpected": True})


@pytest.mark.parametrize(
    ("model", "fields", "field"),
    [
        (EmissaryRouterModelsRequest, {"model_id": "marker-1"}, "model_id"),
        (EmissaryRouterModelsResponse, EMISSARY_RESPONSE_FIELDS, "default"),
    ],
)
def test_emissary_router_models_types_are_frozen(model: type[BaseModel], fields: dict[str, object], field: str) -> None:
    instance: Final = model.model_validate(fields)
    with pytest.raises(ValidationError):
        setattr(instance, field, "changed")
