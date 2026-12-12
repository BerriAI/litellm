"""
Claude Code managed settings layered per team: the global
``claude_code_gateway_managed_settings`` from ``general_settings`` is the base, and a team's
``metadata.claude_code_gateway_managed_settings`` is merged over it.
"""

from collections.abc import Mapping
from typing import Final, Protocol, TypeAlias

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import CLAUDE_CODE_GATEWAY_MANAGED_SETTINGS_KEY, UI_TEAM_ID, UserAPIKeyAuth

ManagedSettings: TypeAlias = dict[str, JsonValue]

_SETTINGS_ADAPTER: Final = TypeAdapter(ManagedSettings)
_TEAM_METADATA_ADAPTER: Final = TypeAdapter(dict[str, object])


class LoadTeamManagedSettings(Protocol):
    async def __call__(self, user_api_key_dict: UserAPIKeyAuth) -> ManagedSettings | None: ...


def parse_managed_settings(raw: object) -> ManagedSettings | None:
    if raw is None:
        return None
    try:
        return _SETTINGS_ADAPTER.validate_python(raw)
    except ValidationError:
        verbose_proxy_logger.warning(
            "Ignoring %s because it is not a JSON object", CLAUDE_CODE_GATEWAY_MANAGED_SETTINGS_KEY
        )
        return None


def _merge_values(base: JsonValue, override: JsonValue) -> JsonValue:
    if isinstance(base, dict) and isinstance(override, dict):
        return merge_managed_settings(base, override)
    if isinstance(base, list) and isinstance(override, list):
        return [*base, *(item for item in override if item not in base)]
    if isinstance(base, (dict, list)):
        return base
    return override


def merge_managed_settings(base: Mapping[str, JsonValue], override: Mapping[str, JsonValue]) -> ManagedSettings:
    """Objects merge key by key, lists keep every base entry and add the new override entries, and scalars take
    the override. A base object or list survives an override of another shape, so a team can add a deny rule or
    hook but never drop one set globally."""
    return {
        **base,
        **{key: _merge_values(base[key], value) if key in base else value for key, value in override.items()},
    }


def effective_managed_settings(
    global_settings: ManagedSettings | None, team_settings: ManagedSettings | None
) -> ManagedSettings | None:
    if global_settings is None:
        return team_settings
    if team_settings is None:
        return global_settings
    return merge_managed_settings(global_settings, team_settings)


async def load_team_managed_settings(user_api_key_dict: UserAPIKeyAuth) -> ManagedSettings | None:
    from litellm.proxy.auth.auth_checks import TeamNotFoundError, get_team_object
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    team_id: Final = user_api_key_dict.team_id
    if not team_id or team_id == UI_TEAM_ID or prisma_client is None:
        return None
    try:
        team: Final = await get_team_object(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )
    except TeamNotFoundError:
        return None
    metadata: Final = _TEAM_METADATA_ADAPTER.validate_python(
        team.metadata or {}  # pyright: ignore[reportUnknownMemberType]  # validate the untyped team metadata field
    )
    return parse_managed_settings(metadata.get(CLAUDE_CODE_GATEWAY_MANAGED_SETTINGS_KEY))
