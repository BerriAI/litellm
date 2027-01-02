"""
ROUTER SETTINGS MANAGEMENT

Endpoints for accessing router configuration and metadata

GET /router/settings - Get router configuration including available routing strategies
GET /router/fields - Get router settings field definitions without values (for UI rendering)
"""

import inspect
from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Final, Protocol, get_args

from fastapi import APIRouter, Depends, Request
from pydantic import ConfigDict, Field

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import ConfigYAML, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.config_resolvers import FieldSource, SettingsStore, source_for
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.router import Router
from litellm.router_api import SETTING_FIELDS
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.management_endpoints import (
    ROUTER_SETTINGS_FIELDS,
    ROUTING_STRATEGY_DESCRIPTIONS,
    RouterSettingsField,
)
from litellm.types.router import UpdateRouterConfig

router: Final = APIRouter()


class RouterSettingsResponse(LiteLLMBaseModel):
    fields: list[RouterSettingsField] = Field(description="List of all configurable router settings with metadata")
    current_values: dict[str, object] = Field(description="Current values of router settings")
    routing_strategy_descriptions: dict[str, str] = Field(description="Descriptions for each routing strategy option")
    routing_group_strategies: tuple[str, ...] = Field(
        description="Strategies supported when constructing a routing group"
    )
    source: dict[str, FieldSource] = Field(description="Source of each current router setting")


class RouterFieldsResponse(LiteLLMBaseModel):
    fields: list[RouterSettingsField] = Field(
        description="List of all configurable router settings with metadata (without field values)"
    )
    routing_strategy_descriptions: dict[str, str] = Field(description="Descriptions for each routing strategy option")
    routing_group_strategies: tuple[str, ...] = Field(
        description="Strategies supported when constructing a routing group"
    )


def _router_setting_source(
    settings: SettingsStore,
    key: str,
    current_value: object,
    field_default: object,
) -> FieldSource:
    source: Final = source_for(settings, key, field_default)
    if source != "unset":
        return source
    return "default" if current_value is not None else "unset"


class _AnnotatedParameter(Protocol):
    @property
    def annotation(self) -> object: ...


def _parameter_annotation(parameter: _AnnotatedParameter) -> object:
    return parameter.annotation


def _get_routing_strategies_from_router_class() -> list[str]:
    """
    Dynamically extract routing strategies from the Router constructor's signature.
    """
    sig: Final = inspect.signature(Router)

    # Get the routing_strategy parameter
    routing_strategy_param: Final = sig.parameters.get("routing_strategy")
    routing_strategy_annotation: Final[object] = (
        _parameter_annotation(routing_strategy_param) if routing_strategy_param else None
    )

    if routing_strategy_param and routing_strategy_annotation:
        # Extract Literal values using get_args
        literal_values: Final = get_args(routing_strategy_annotation)
        if literal_values:
            return list(literal_values)

    raise ValueError("Unable to extract routing strategies from Router class")


class RouterSettingsUpdateRequest(LiteLLMBaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    router_settings: UpdateRouterConfig = Field(description="Router settings to merge into the saved configuration")


@router.patch(
    "/router/settings",
    tags=["Router Settings"],
    operation_id="update_router_settings_router_settings_patch",
    openapi_extra={**route_category(RouteCategory.DATAPLANE_LOCAL), "x-litellm-admin-mcp": True},
)
async def update_router_settings(
    data: RouterSettingsUpdateRequest,
    request: Request,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Mapping[str, str]:
    """Update saved router settings as a proxy admin. Omitted settings stay unchanged."""
    from litellm.proxy.proxy_server import update_config

    return await update_config(
        config_info=ConfigYAML.model_validate({"router_settings": data.router_settings}),
        request=request,
        user_api_key_dict=user_api_key_dict,
    )


@router.get(
    "/router/settings",
    tags=["Router Settings"],
    openapi_extra={"x-litellm-admin-mcp": True},
    dependencies=[Depends(user_api_key_auth)],
    response_model=RouterSettingsResponse,
)
async def get_router_settings(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get router configuration and available settings.

    Returns:
    - fields: List of all configurable router settings with their metadata (type, description, default, options)
              The routing_strategy field includes available options extracted from the Router class
    - current_values: Current values of router settings from config
    """
    from litellm.proxy.proxy_server import llm_router, proxy_config

    try:
        # Get available routing strategies dynamically from Router class
        available_routing_strategies: Final = _get_routing_strategies_from_router_class()

        # Get router settings fields from types file
        router_fields: Final = [field.model_copy(deep=True) for field in ROUTER_SETTINGS_FIELDS]

        # Populate routing_strategy field with available options and descriptions
        for field in router_fields:
            if field.field_name == "routing_strategy":
                field.options = available_routing_strategies
                break

        # Try to get router settings from config
        config: Final = await proxy_config.get_config()
        router_settings_from_config: Final = config.get("router_settings", {})

        current_values: Final[dict[str, object]] = {}
        if llm_router is not None:
            # Router exposes routing groups as private `_routing_groups`; the
            # generic `hasattr` loop below would miss them.
            current_values["routing_groups"] = [
                group.model_dump(exclude=frozenset(("model_priorities",)) if group.model_priorities is None else None)
                for group in llm_router.registry().routing_groups().values()
            ]
            router_settings: Final = llm_router.settings()
            for field in router_fields:
                if field.field_name == "routing_groups":
                    continue
                if field.field_name in SETTING_FIELDS:
                    if router_settings.is_set(field.field_name):
                        current_values[field.field_name] = getattr(router_settings, field.field_name)
                elif field.field_name == "model_group_alias":
                    current_values[field.field_name] = llm_router.registry().aliases()
                elif hasattr(llm_router, field.field_name):
                    current_values[field.field_name] = getattr(llm_router, field.field_name, None)

        # Merge with config values (config takes precedence)
        current_values.update(router_settings_from_config)

        for field in router_fields:
            if field.field_name in current_values:
                field.field_value = current_values[field.field_name]

        field_defaults: Final[Mapping[str, object]] = MappingProxyType(
            {field.field_name: field.field_default for field in router_fields}
        )
        source: Final[Mapping[str, FieldSource]] = MappingProxyType(
            {
                key: _router_setting_source(
                    proxy_config.router_settings,
                    key,
                    current_values[key],
                    field_defaults.get(key),
                )
                for key in current_values
            }
        )
        return RouterSettingsResponse(
            fields=router_fields,
            current_values=current_values,
            routing_strategy_descriptions=ROUTING_STRATEGY_DESCRIPTIONS,
            routing_group_strategies=(*available_routing_strategies, "priority"),
            source=source,
        )
    except Exception as e:
        verbose_proxy_logger.error("Error fetching router settings: %s", e)
        raise


@router.get(
    "/router/fields",
    tags=["Router Settings"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=RouterFieldsResponse,
)
async def get_router_fields(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get router settings field definitions without values.

    Returns only the field metadata (type, description, default, options) without
    populating field_value. This is useful for UI components that need to know
    what fields to render, but will get the actual values from a different endpoint.

    Returns:
    - fields: List of all configurable router settings with their metadata (type, description, default, options)
              The routing_strategy field includes available options extracted from the Router class
              Note: field_value will be None for all fields
    - routing_strategy_descriptions: Descriptions for each routing strategy option
    """
    try:
        # Get available routing strategies dynamically from Router class
        available_routing_strategies: Final = _get_routing_strategies_from_router_class()

        # Get router settings fields from types file
        router_fields: Final = [field.model_copy(deep=True) for field in ROUTER_SETTINGS_FIELDS]

        # Populate routing_strategy field with available options
        for field in router_fields:
            if field.field_name == "routing_strategy":
                field.options = available_routing_strategies
                break

        # Ensure field_value is None for all fields (don't populate values)
        for field in router_fields:
            field.field_value = None

        return RouterFieldsResponse(
            fields=router_fields,
            routing_strategy_descriptions=ROUTING_STRATEGY_DESCRIPTIONS,
            routing_group_strategies=(*available_routing_strategies, "priority"),
        )
    except Exception as e:
        verbose_proxy_logger.error("Error fetching router fields: %s", e)
        raise
