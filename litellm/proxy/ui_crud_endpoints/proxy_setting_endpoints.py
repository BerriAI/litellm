#### CRUD ENDPOINTS for UI Settings #####
import asyncio
import json
import os
import re
from collections import Counter
from collections.abc import Callable, ItemsView, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Literal,
    NamedTuple,
    Protocol,
    cast,  # noqa: TID251  # prisma types Json columns as fields.Json but de-serializes them to plain python on read
)
from urllib.parse import urlparse

from fastapi import APIRouter, Body, Depends, File, HTTPException, UploadFile
from pydantic import (
    BaseModel,
    ConfigDict,
    HttpUrl,
    JsonValue,
    StrictBool,
    TypeAdapter,
    ValidationError,
    create_model,
    field_validator,
)
from pydantic.fields import FieldInfo, PydanticUndefined
from pydantic.json_schema import SkipJsonSchema
from typing_extensions import NotRequired, ReadOnly, TypedDict, assert_never

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.constants import UI_THEME_ASSET_MAX_SIZE_BYTES
from litellm.litellm_core_utils.sensitive_data_masker import mask_sensitive_keys
from litellm.proxy._types import *
from litellm.proxy.artifacts.domains import domain_updates
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper
from litellm.proxy.common_utils.rerank_shortlist import rerank_model_warning
from litellm.proxy.common_utils.ui_theme_asset_store import (
    StoredThemeAsset,
    ThemeAssetRejection,
    ThemeAssetStore,
    is_theme_asset_reference,
    theme_asset_store,
)
from litellm.proxy.common_utils.validation_error_body import public_validation_errors
from litellm.proxy.config_resolvers import FieldSource, SettingsStore, source_for
from litellm.proxy.config_resolvers.settings_rules import coerce_bool
from litellm.proxy.config_resolvers.settings_store import ConfigOwnedKeyError
from litellm.proxy.config_resolvers.sso import (
    SSO_FIELD_ENV_VARS,
    SSO_SECRET_FIELDS,
    resolve_sso_config,
)
from litellm.proxy.management_endpoints.team_admin_field_permissions import (
    SUPPORTED_TEAM_ADMIN_PERMISSIONS,
    TEAM_ADMIN_EDITABLE_TEAM_FIELDS_SETTING,
    TEAM_ADMIN_RAISE_MAX_BUDGET_PERMISSION,
)
from litellm.proxy.mcp_server.tool_search import MCP_TOOL_SEARCH_SETTINGS_KEY
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.proxy.spend_tracking.experimental_cost_features import (
    prompt_cache_alerts_flag_enabled,
    spend_reconciliation_flag_enabled,
)
from litellm.proxy.spend_tracking.ptu_feature_flag import (
    PTU_COST_ATTRIBUTION_ENV_VAR,
    is_ptu_cost_attribution_enabled,
)
from litellm.proxy.utils import CONFIG_PARAMS_TARGET, invalidate_config_param
from litellm.repositories.access_group_repository import AccessGroupRepository
from litellm.repositories.chunked_in import find_many_in
from litellm.repositories.config_repository import CONFIG_PARAM_LOCK_SQL, ConfigRepository
from litellm.repositories.organization_repository import OrganizationRepository
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import (
    SSOConfigRepository,
    UISettingsRepository,
)
from litellm.repositories.team_repository import TeamRepository
from litellm.secret_managers.main import get_secret
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.mcp import MCPToolSearchSettings
from litellm.types.proxy.management_endpoints.ui_sso import (
    DefaultTeamSSOParams,
    SSOConfig,
)

if TYPE_CHECKING:
    from prisma.errors import PrismaError

router: Final = APIRouter()

_DECODED_JSON: Final = TypeAdapter(object)
_ALLOWED_IPS: Final = TypeAdapter(tuple[JsonValue, ...])
_SETTINGS_ROW: Final = TypeAdapter(dict[str, JsonValue])


JsonSchemaItems: Final = TypedDict(
    "JsonSchemaItems",
    {"$ref": ReadOnly[str], "enum": ReadOnly[Sequence[JsonValue]]},
    total=False,
)


class JsonSchemaNode(TypedDict, total=False):
    type: ReadOnly[str]
    description: ReadOnly[str]
    enum: ReadOnly[Sequence[JsonValue]]
    anyOf: ReadOnly[Sequence["JsonSchemaNode"]]
    items: ReadOnly["JsonSchemaItems"]
    properties: ReadOnly[Mapping[str, "JsonSchemaNode"]]


_EMPTY_SCHEMA_DEFS: Final[Mapping[str, "JsonSchemaNode"]] = MappingProxyType({})


class JsonSchemaPropertyEntry(TypedDict):
    description: ReadOnly[str]
    type: ReadOnly[str]
    items: NotRequired[ReadOnly["JsonSchemaItems"]]


class _SsoSettingsMappingRow(Protocol):
    @property
    def sso_settings(self) -> Mapping[str, object] | None: ...


def _sso_settings_mapping_db(repo: SSOConfigRepository) -> TableActions[_SsoSettingsMappingRow]:
    return cast(  # cast-ok: prisma types Json columns as str; the client hands back the deserialized value
        "TableActions[_SsoSettingsMappingRow]", repo.table
    )


class _StoredSsoSettingsRow(Protocol):
    @property
    def sso_settings(self) -> object: ...


def _stored_sso_settings_db(repo: SSOConfigRepository) -> TableActions[_StoredSsoSettingsRow]:
    return repo.table


class _UiSettingsRow(Protocol):
    @property
    def ui_settings(self) -> str | Mapping[str, JsonValue] | None: ...


def _ui_settings_db(repo: UISettingsRepository) -> TableActions[_UiSettingsRow]:
    return cast(  # cast-ok: prisma types Json columns as str; the client hands back the deserialized value
        "TableActions[_UiSettingsRow]", repo.table
    )


class _ConfigParamRow(Protocol):
    @property
    def param_value(self) -> str | Mapping[str, object] | None: ...


def _config_param_db(repo: ConfigRepository) -> TableActions[_ConfigParamRow]:
    return cast(  # cast-ok: prisma's LiteLLM_Config actions object, whose Json column parses to a mapping
        "TableActions[_ConfigParamRow]", repo.table
    )


# Maps each UIThemeConfig field to the env var the UI branding path reads it
# from. /update/ui_theme_settings writes both the stored ui_theme_config and
# these env vars, so /get/ui_theme_settings resolves the same env vars to
# reflect a deployment branded purely through process env.
_UI_THEME_FIELD_ENV_VARS: Final[dict[str, str]] = {
    "logo_url": "UI_LOGO_PATH",
    "logo_url_dark": "UI_LOGO_PATH_DARK",
    "favicon_url": "LITELLM_FAVICON_URL",
}


def _is_public_http_url(value: str | None) -> bool:
    """Whether a value is a plain http(s) URL with a host, safe to disclose publicly."""
    if not isinstance(value, str) or not value.strip():
        return False
    parsed: Final = urlparse(value.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _resolve_ui_theme_field(stored_values: Mapping[str, object], field_name: str) -> str | None:
    """Resolve one UI theme field to the value the branding path actually uses.

    The stored ui_theme_config wins; a field absent or blank there falls back to
    the process environment. The branding path reads the env var, and stored
    settings reach it by being pushed into the environment on save, so a value
    supplied only as a process env var is live even though no stored entry exists.

    This endpoint is unauthenticated, so the env fallback only surfaces a public
    http(s) URL or an uploaded image reference: an operator can point UI_LOGO_PATH
    at a local filesystem path (the branding path serves it server-side), and that
    path must not be disclosed to anonymous callers. A stored value is already
    validated as a public URL or reference on write, so it passes through.
    """
    stored: Final = stored_values.get(field_name)
    if isinstance(stored, str) and stored.strip():
        return stored
    env_value: Final = os.environ.get(_UI_THEME_FIELD_ENV_VARS[field_name])
    return env_value if _is_public_http_url(env_value) or is_theme_asset_reference(env_value) else None


class IPAddress(LiteLLMBaseModel):
    ip: str


UI_THEME_IMAGE_UPLOADS_SETTING: Final = "enable_ui_theme_image_uploads"


class UIThemeConfig(LiteLLMBaseModel):
    """Configuration for UI theme customization"""

    # Logo configuration
    logo_url: str | None = Field(
        default=None,
        description="URL or path to custom logo image. Can be a local file path or HTTP/HTTPS URL",
    )

    logo_url_dark: str | None = Field(
        default=None,
        description=(
            "URL or path to a custom logo image for dark mode. Can be a local file path or HTTP/HTTPS URL. "
            "Leave unset to reuse logo_url in dark mode"
        ),
    )

    # Favicon configuration
    favicon_url: str | None = Field(
        default=None,
        description="URL to custom favicon image. Must be an HTTP/HTTPS URL to a .ico, .png, or .svg file",
    )


class SettingsResponse(LiteLLMBaseModel):
    """Base response model for settings with values and schema information"""

    values: dict[str, object]
    """The current configuration values"""

    field_schema: dict[str, object]
    """Schema information including descriptions and property types for UI display"""


class _SettingsWithSchema(LiteLLMBaseModel):
    values: dict[str, object]
    field_schema: dict[str, object]


class _SettingsWithSchemaPayload(TypedDict):
    values: ReadOnly[dict[str, object]]
    field_schema: ReadOnly[dict[str, object]]


class BackgroundChatSettings(LiteLLMBaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = Field(description="Enable cache-backed background Responses for Chat and API requests.")


class BackgroundChatSettingsResponse(BackgroundChatSettings):
    model_config = ConfigDict(extra="forbid", frozen=True)

    redis_configured: bool = Field(description="Whether this proxy has coordination Redis configured.")
    managed_by_config: bool = Field(description="Whether the responses configuration is owned by the config file.")
    can_save: bool = Field(description="Whether database-backed configuration updates are available.")


class SSOSettingsResponse(SettingsResponse):
    """Response model for SSO settings"""

    provenance: dict[str, str] = Field(default_factory=dict)
    """Per-field source of each value: 'db', 'env', 'default', or 'unset'."""


class InternalUserSettingsResponse(SettingsResponse):
    """Response model for internal user settings"""


class DefaultTeamSettingsResponse(SettingsResponse):
    """Response model for default team settings"""


class UIThemeSettingsResponse(SettingsResponse):
    """Response model for UI theme settings"""

    logo_url_via_proxy: bool = False
    logo_url_dark_via_proxy: bool = False
    favicon_url_via_proxy: bool = False


class UIThemeAssetUploadResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    reference: str = Field(
        description="Value to save as logo_url, logo_url_dark or favicon_url through /update/ui_theme_settings."
    )
    media_type: str
    size_bytes: int


_TEAM_ADMIN_FIELD_ENUM: Final = tuple(sorted(SUPPORTED_TEAM_ADMIN_PERMISSIONS))


def normalize_moyai_url(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("moyai_url must be a string")
    stripped: Final = value.strip()
    if not stripped:
        return None
    parsed: Final = urlparse(stripped)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("moyai_url must be an http or https URL with a host and no credentials")
    return stripped.rstrip("/")


_SINGLE_HTTP_URL: Final = re.compile(r"https?://(?:[\w.-]+|\[[\da-f:.]+\])(?::\d+)?(?:/[^\s,?#]*)?", re.IGNORECASE)
_HTTP_URL: Final = TypeAdapter(HttpUrl)


def _is_single_http_url(value: str) -> bool:
    try:
        _HTTP_URL.validate_python(value)
    except ValidationError:
        return False
    return _SINGLE_HTTP_URL.fullmatch(value) is not None


class GatewayUrl(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    name: str = Field(description="Label shown in the region selector, such as US.")
    url: str = Field(description="Base URL users send requests to in this region.")

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if not value:
            raise ValueError("Gateway URL name must not be empty")
        return value

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        if not _is_single_http_url(value):
            raise ValueError("Gateway URL must be a single http or https URL with no credentials, query, or fragment")
        return value.rstrip("/")


class UISettings(LiteLLMBaseModel):
    """Configuration for UI-specific flags"""

    model_config = ConfigDict(extra="allow")

    usage_default_time_range: Literal["today", "last_7_days", "last_30_days", "month_to_date", "year_to_date"] = Field(
        default="month_to_date",
        description="Default date range when opening Usage without an explicit URL range. Calendar ranges use the browser timezone.",
    )

    disable_model_add_for_internal_users: bool = Field(
        default=False,
        description=(
            "If true, internal users cannot create models or auto routers through the UI or API, "
            "including team admins and members with auto-router management permission. "
            "Proxy admins are exempt. Editing and deleting existing models are unchanged."
        ),
    )

    disable_team_admin_delete_team_user: bool = Field(
        default=False,
        description="Prevents Team Admins from deleting users from the teams they manage. Useful for SCIM provisioning where team membership is defined externally.",
    )

    artifacts_enabled: StrictBool = Field(
        default=False,
        description="Enable gateway artifacts for users and existing eligible MCP keys.",
    )

    allow_lens_self_opt_out: StrictBool = Field(
        default=False,
        description="Allow dashboard users to change their own Lens collection preference.",
    )

    enabled_ui_pages_internal_users: list[str] | None = Field(
        default=None,
        description="List of page keys that internal users (non-admins) can see in the UI sidebar. If not set, all pages are visible based on role permissions.",
    )

    require_auth_for_public_ai_hub: bool = Field(
        default=False,
        description="If true, requires authentication for accessing the public AI Hub.",
    )

    show_agents_and_mcp_on_public_ai_hub: StrictBool = Field(
        default=False,
        description="If true, the public AI Hub also shows Agent Hub and MCP Hub, listing the agents and MCP servers that were made public.",
    )

    allow_public_health_readiness_details: bool = Field(
        default=False,
        description="If true, returns the legacy detailed payload from the unauthenticated /health/readiness endpoint.",
    )

    forward_client_headers_to_llm_api: bool = Field(
        default=False,
        description=(
            "Forwards client headers (Authorization, anthropic-beta, and x-* "
            "custom headers) to the upstream LLM. Enable for Claude Code with a "
            "Max subscription (forwards the OAuth token) or to pass custom/tracing "
            "headers through to the provider. Independent of the BYOK toggle — "
            "enable only the one(s) you need."
        ),
    )

    forward_llm_provider_auth_headers: bool = Field(
        default=False,
        description=(
            "Forwards provider auth headers (x-api-key, x-goog-api-key, api-key, "
            "ocp-apim-subscription-key) to the upstream LLM, overriding any "
            "deployment-configured key for that request. Enable for Claude Code "
            "BYOK (clients bring their own API key). Independent of the "
            "client-headers toggle — enable only the one(s) you need."
        ),
    )

    disable_agents_for_internal_users: bool = Field(
        default=False,
        description="If true, internal users cannot access agent management endpoints or the Agents page in the UI.",
    )

    allow_agents_for_team_admins: bool = Field(
        default=False,
        description="If true, team admins are exempt from the agents disable restriction (only takes effect when disable_agents_for_internal_users is true).",
    )

    disable_vector_stores_for_internal_users: bool = Field(
        default=False,
        description="If true, internal users cannot access vector store management endpoints or the Vector Stores page in the UI.",
    )

    allow_vector_stores_for_team_admins: bool = Field(
        default=False,
        description="If true, team admins are exempt from the vector stores disable restriction (only takes effect when disable_vector_stores_for_internal_users is true).",
    )

    scope_user_search_to_org: bool = Field(
        default=False,
        description="If enabled, the user search endpoint (/user/filter/ui) restricts results by organization. When off, any authenticated user can search all users.",
    )

    disable_custom_api_keys: bool = Field(
        default=False,
        description="If true, users cannot specify custom key values. All keys must be auto-generated.",
    )

    disable_key_generate_for_org_admin: bool = Field(
        default=False,
        description="If true, org admins cannot generate API keys via /key/generate.",
    )

    enable_chat_ui: bool = Field(
        default=True,
        description="If true, shows the Chat page in the UI sidebar, letting users chat with an LLM and connect their own MCP server credentials via OAuth.",
    )

    enable_new_chat_ui: bool = Field(
        default=False,
        description="Opts into the new Chat. When on, Chat in the workspace switcher opens the standalone Chat with saved conversations, served by the /v1/litellm-chat endpoints. When off, those endpoints return 404 and Chat opens the existing Chat page.",
    )

    enable_moyai_ui: bool = Field(
        default=True,
        description="Enables the Moyai page and its connection link in Admin Settings.",
    )

    disable_aria: bool = Field(
        default=False,
        description="Hides Aria for everyone on this deployment.",
    )

    disable_blog_posts: bool = Field(
        default=False,
        description="Hides LiteLLM blog posts for everyone on this deployment.",
    )

    aria_internal_user_access: Literal["none", "own_usage", "own_and_team_usage"] = Field(
        default="own_usage",
        description="Aria access for internal users. Proxy admins and proxy-wide spend viewers are unaffected.",
    )

    enable_ui_theme_image_uploads: StrictBool = Field(
        default=False,
        description=(
            "If true, proxy admins can upload the UI Theme logo, dark-mode logo and favicon images instead of "
            "pointing at a hosted URL. Uploads are stored in the S3 bucket configured for logging (the s3_v2 "
            "callback), so this only takes effect while S3 logging is configured."
        ),
    )

    moyai_url: str | None = Field(
        default=None,
        description="URL of a connected Moyai deployment. When set, the Moyai entry in the UI navigation opens this deployment instead of the Moyai landing page, and users who sign in to this deployment with LiteLLM Gateway are returned to it without an approval prompt.",
    )

    @field_validator("moyai_url", mode="before")
    @classmethod
    def _validate_moyai_url(cls, value: object) -> object:
        return normalize_moyai_url(value)

    gateway_urls: tuple[GatewayUrl, ...] = Field(
        default=(),
        description=(
            "Gateway URLs users can pick from after they create a key, one per region. "
            "The selected URL is shown as the Gateway URL and used in the agent instructions. "
            "It does not restrict the key to that region. "
            "When empty, the dialog shows the single default gateway URL."
        ),
    )

    team_admin_editable_team_fields: Sequence[str] = Field(
        default=(),
        description=(
            "Team settings fields a team admin may change on the teams they administer. "
            "With 'max_budget' alone a team admin may keep or lower the team budget; add 'raise_max_budget' to also "
            "let them raise it. A raise is capped by the organization's max_budget when the team belongs to one, "
            "has no ceiling for teams outside an organization or in an organization without a budget, and never "
            "removes the cap. "
            "Include 'projects' to let team admins create and update projects for those teams. "
            "Include 'member_key_budgets' to let team admins update budget fields on keys owned by other members of those teams. "
            "Include 'create_member_keys' to let team admins create team keys owned by other members of those teams. "
            "Those keys can only call LLM API routes, and the member must be an internal user. "
            "Empty means team admins cannot edit team settings or manage projects at all. "
            "Proxy admins and org admins are not affected."
        ),
        json_schema_extra={
            "items": {"type": "string", "enum": [*_TEAM_ADMIN_FIELD_ENUM]},
        },
    )


def _disabled(value: object) -> bool:
    return value is False


class UISettingsResponse(SettingsResponse):
    """Response model for UI settings"""

    source: dict[str, FieldSource]
    enable_change_requests: bool = Field(default=False, description="Whether agent change requests are turned on")
    # A control plane forwards change request calls only to a dataplane that reports this. One that reports it
    # also refuses such a call itself once the switch is off, where an older one hands it to a pass-through.
    change_requests_own_route_only: SkipJsonSchema[bool] = Field(default_factory=bool, exclude_if=_disabled)
    enable_custom_roles: bool = Field(
        default=False, description="Beta. Whether `general_settings.enable_custom_roles` is on"
    )
    supports_similarity_threshold: bool = Field(
        default=False, description="Whether the active response cache supports similarity thresholds"
    )
    ui_theme_image_uploads_available: bool = Field(
        default=False,
        description="Whether UI Theme image uploads are enabled and S3 logging is configured to store them",
    )


PUBLIC_HUB_CATALOGS_SETTING: Final = "show_agents_and_mcp_on_public_ai_hub"

# Allowlist of UI settings that can be stored
ALLOWED_UI_SETTINGS_FIELDS: Final = {
    "usage_default_time_range",
    "artifacts_enabled",
    "disable_model_add_for_internal_users",
    "disable_team_admin_delete_team_user",
    "allow_lens_self_opt_out",
    "enabled_ui_pages_internal_users",
    "require_auth_for_public_ai_hub",
    PUBLIC_HUB_CATALOGS_SETTING,
    "allow_public_health_readiness_details",
    "forward_client_headers_to_llm_api",
    "forward_llm_provider_auth_headers",
    "disable_agents_for_internal_users",
    "allow_agents_for_team_admins",
    "disable_vector_stores_for_internal_users",
    "allow_vector_stores_for_team_admins",
    "scope_user_search_to_org",
    "disable_custom_api_keys",
    "disable_key_generate_for_org_admin",
    "enable_chat_ui",
    "enable_new_chat_ui",
    "enable_moyai_ui",
    "disable_aria",
    "aria_internal_user_access",
    "disable_blog_posts",
    "moyai_url",
    "gateway_urls",
    UI_THEME_IMAGE_UPLOADS_SETTING,
    TEAM_ADMIN_EDITABLE_TEAM_FIELDS_SETTING,
}

_DB_ONLY_UI_SETTINGS_FIELDS: Final = frozenset({"allow_lens_self_opt_out", "gateway_urls"})

ENABLE_PTU_COST_ATTRIBUTION_UI_SETTING: Final = "enable_ptu_cost_attribution"
APPLY_USER_BUDGET_TO_TEAM_KEYS_UI_SETTING: Final = "apply_user_budget_to_team_keys"
ENABLE_SPEND_RECONCILIATION_UI_SETTING: Final = "enable_spend_reconciliation"
ENABLE_PROMPT_CACHE_ALERTS_UI_SETTING: Final = "enable_prompt_cache_alerts"

# UI settings derived from the deployment environment. Deliberately kept out of
# ALLOWED_UI_SETTINGS_FIELDS: they are read-only, never persisted, and PATCH
# rejects them so an admin cannot flip an env-gated feature at runtime.
_DERIVED_UI_SETTINGS_FIELDS: Final[frozenset[str]] = frozenset(
    {
        ENABLE_PTU_COST_ATTRIBUTION_UI_SETTING,
        APPLY_USER_BUDGET_TO_TEAM_KEYS_UI_SETTING,
        ENABLE_SPEND_RECONCILIATION_UI_SETTING,
        ENABLE_PROMPT_CACHE_ALERTS_UI_SETTING,
    }
)


def _apply_user_budget_to_team_keys_enabled(settings: Mapping[str, object]) -> bool:
    return settings.get(APPLY_USER_BUDGET_TO_TEAM_KEYS_UI_SETTING) is True


def _derived_ui_setting_value(key: str) -> object:
    """The environment-derived value GET reports for ``key``.

    PATCH compares against this rather than rejecting the key outright, so the body GET
    hands back is still a valid PATCH body. Rejecting on presence broke read-modify-write:
    a client that edited one setting and sent the rest back unchanged got a 400 and lost
    the edit it actually wanted.
    """
    if key == ENABLE_PTU_COST_ATTRIBUTION_UI_SETTING:
        return is_ptu_cost_attribution_enabled()
    if key == ENABLE_SPEND_RECONCILIATION_UI_SETTING:
        return spend_reconciliation_flag_enabled()
    if key == ENABLE_PROMPT_CACHE_ALERTS_UI_SETTING:
        return prompt_cache_alerts_flag_enabled()
    if key == APPLY_USER_BUDGET_TO_TEAM_KEYS_UI_SETTING:
        from litellm.proxy.proxy_server import general_settings

        return _apply_user_budget_to_team_keys_enabled(
            cast(Mapping[str, object], general_settings)  # cast-ok: proxy_server declares general_settings as bare dict
        )
    return None


# Flags that must be synced from the persisted UISettings into
# general_settings at runtime (on both read and write).
# The Rust gateway keeps a copy in litellm/rust/crates/config/src/db/settings/keys.rs, which
# test_rust_gateway_copy_of_db_settings_keys_matches_python in tests/unit/proxy/test_proxy_server.py enforces.
_RUNTIME_GENERAL_SETTINGS_FLAGS: Final = [
    "artifacts_enabled",
    "disable_model_add_for_internal_users",
    "allow_public_health_readiness_details",
    "forward_client_headers_to_llm_api",
    "forward_llm_provider_auth_headers",
    "disable_agents_for_internal_users",
    "allow_agents_for_team_admins",
    "disable_vector_stores_for_internal_users",
    "allow_vector_stores_for_team_admins",
    "disable_custom_api_keys",
    "disable_key_generate_for_org_admin",
    TEAM_ADMIN_EDITABLE_TEAM_FIELDS_SETTING,
]

# Extension point: packages outside OSS (e.g. litellm_enterprise) can
# contribute additional UI settings fields at import time. Each entry
# maps a field name to a (annotation, FieldInfo) tuple in pydantic
# create_model's field-definitions format. Registering a field also
# appends it to ALLOWED_UI_SETTINGS_FIELDS so GET/PATCH pass it through.
#
# The annotation is typed ``Any`` because pydantic field annotations
# include generics like ``Optional[int]`` / ``List[str]`` that are not
# instances of ``type`` — so tightening this to ``type`` would reject
# valid inputs.
_EXTRA_UI_SETTINGS_FIELDS: Final[dict[str, tuple[object, FieldInfo]]] = {}

# Memoized effective class; invalidated on registration.
_EFFECTIVE_UI_SETTINGS_CLASS: type[UISettings] | None = None


def _get_effective_ui_settings_class() -> type[UISettings]:
    """Return UISettings with any extension-registered fields merged in.

    Memoized — pydantic ``create_model`` runs metaclass + schema work
    each call, so we cache until a new registration invalidates it.
    """
    global _EFFECTIVE_UI_SETTINGS_CLASS
    if _EFFECTIVE_UI_SETTINGS_CLASS is not None:
        return _EFFECTIVE_UI_SETTINGS_CLASS
    if not _EXTRA_UI_SETTINGS_FIELDS:
        return UISettings
    _EFFECTIVE_UI_SETTINGS_CLASS = create_model(
        "EffectiveUISettings",
        __base__=UISettings,
        __doc__=UISettings.__doc__,
        **_EXTRA_UI_SETTINGS_FIELDS,
    )
    return _EFFECTIVE_UI_SETTINGS_CLASS


class MCPSemanticFilterSettings(LiteLLMBaseModel):
    """Configuration for MCP Semantic Tool Filter"""

    enabled: bool = Field(
        default=False,
        description="Enable semantic filtering of MCP tools based on query relevance",
    )

    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="Embedding model to use for semantic similarity (e.g., 'text-embedding-3-small', 'text-embedding-ada-002')",
    )

    top_k: int = Field(
        default=10,
        description="Number of most relevant tools to return",
        ge=1,
        le=100,
    )

    similarity_threshold: float = Field(
        default=0.3,
        description="Minimum similarity score for tool inclusion (0.0 to 1.0, where 1.0 = exact match)",
        ge=0.0,
        le=1.0,
    )


class MCPSemanticFilterSettingsResponse(SettingsResponse):
    """Response model for MCP semantic filter settings"""


class MCPToolSearchSettingsResponse(SettingsResponse):
    """Response model for native MCP tool search settings"""


class WebSearchInterceptionSettings(LiteLLMBaseModel):
    """Configuration for server-side web search interception"""

    enabled: bool = Field(
        default=False,
        description="Serve web search tool calls from a configured search tool instead of passing them upstream",
    )

    enabled_providers: list[str] = Field(
        default_factory=list,
        description="LLM providers to intercept for (e.g. 'bedrock', 'vertex_ai'), or '*' for every provider. Empty intercepts Bedrock only.",
    )

    search_tool_name: str | None = Field(
        default=None,
        description="Name of the configured search tool to run searches through. Empty uses the first one available.",
    )

    max_agentic_loops: int | None = Field(
        default=None,
        ge=1,
        description="How many follow-up model calls one intercepted request may chain. Empty applies the default of 3.",
    )


class WebSearchInterceptionSettingsResponse(SettingsResponse):
    """Response model for web search interception settings"""

    active_on_this_pod: bool = Field(
        default=False,
        description=(
            "Whether the process answering this request has the interception callback "
            "registered. Read-only: it reports what is running here, while values.enabled "
            "is the cluster-wide setting, and the two disagree while a pod is still "
            "applying a change or failed to apply it."
        ),
    )


def _with_websearch_enabled_resolved(config: Mapping[str, object]) -> dict[str, object]:
    """
    Answer with the stored flag when there is one, and only otherwise with what
    this process is running.

    A stored flag is the cluster's own answer, so it is the same on every pod and
    is safe for the page to send back on save. Deriving the answer from this
    process instead would report off on a pod that has not polled yet, and the
    next save would persist that as a cluster-wide off. Without a stored flag the
    only available answer is local: litellm_settings.callbacks activates
    interception without storing one, and a write through the generic config
    endpoint can drop the flag from a block that is still live. Reporting the
    field default there would claim the feature is off while it serves.
    """
    from litellm.integrations.websearch_interception.handler import (
        WebSearchInterceptionLogger,
    )

    litellm_settings: Final[Mapping[str, object]] = _as_settings_section(config.get("litellm_settings"))
    stored: Final[Mapping[str, object]] = _as_settings_section(litellm_settings.get("websearch_interception_params"))
    if "enabled" in stored:
        return dict(config)

    resolved: Final = {
        **stored,
        "enabled": bool(litellm.logging_callback_manager.get_custom_loggers_for_type(WebSearchInterceptionLogger)),
    }
    return {
        **config,
        "litellm_settings": {**litellm_settings, "websearch_interception_params": resolved},
    }


def _as_settings_section(value: object) -> Mapping[str, object]:
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else MappingProxyType({})


@router.get(
    "/get/allowed_ips",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    include_in_schema=False,
)
async def get_allowed_ips():
    from litellm.proxy.proxy_server import general_settings

    _allowed_ip: Final = general_settings.get("allowed_ips")
    return {"data": _allowed_ip}


def _config_owned_allowed_ips(owned: ConfigOwnedKeyError) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail={
            "error": str(owned),
            "keys": (owned.key,),
            "section": owned.section,
            "stored_database_value_ignored": owned.shadows_db_value,
        },
    )


def _store_allowed_ips(general_settings: MutableMapping[str, object], allowed_ips: Sequence[str]) -> None:
    try:
        general_settings["allowed_ips"] = list(allowed_ips)
    except ConfigOwnedKeyError as owned:
        raise _config_owned_allowed_ips(owned) from owned


@dataclass(frozen=True, slots=True)
class _AllowedIpRemoval:
    row: Mapping[str, JsonValue]
    before: tuple[JsonValue, ...]
    after: tuple[JsonValue, ...]


def _allowed_ip_removal(ip: str) -> Callable[[object], tuple[object, _AllowedIpRemoval | None]]:
    def remove(stored: object) -> tuple[object, _AllowedIpRemoval | None]:
        if not isinstance(stored, Mapping):
            return None, None
        row: Final = _SETTINGS_ROW.validate_python(stored)
        before: Final = _ALLOWED_IPS.validate_python(row.get("allowed_ips") or ())
        after: Final = tuple(address for address in before if address != ip)
        kept: Final = {key: value for key, value in row.items() if key != "allowed_ips"}
        saved: Final[Mapping[str, JsonValue]] = {**kept, "allowed_ips": list(after)} if after else kept
        return (None if after == before else saved), _AllowedIpRemoval(row if after == before else saved, before, after)

    return remove


@router.post(
    "/add/allowed_ip",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
)
async def add_allowed_ip(
    ip_address: IPAddress,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    from litellm.proxy.proxy_server import (
        create_config_audit_log,
        general_settings,
        prisma_client,
        proxy_config,
        store_model_in_db,
    )

    if prisma_client is None:
        raise Exception("No DB Connected")

    _allowed_ips: Final[Sequence[str]] = general_settings.get("allowed_ips") or ()
    if ip_address.ip in _allowed_ips:
        raise HTTPException(status_code=400, detail="IP address already exists")
    _store_allowed_ips(general_settings, (*_allowed_ips, ip_address.ip))

    if store_model_in_db is not True:
        raise HTTPException(
            status_code=500,
            detail={"error": "Set `'STORE_MODEL_IN_DB='True'` in your env to enable this feature."},
        )

    # Load existing config
    config: Final = await proxy_config.get_config()
    verbose_proxy_logger.debug("Loaded config: %s", config)
    if "general_settings" not in config:
        config["general_settings"] = {}

    if "allowed_ips" not in config["general_settings"]:
        config["general_settings"]["allowed_ips"] = []

    before_allowed_ips: Final = list(config["general_settings"]["allowed_ips"])
    if ip_address.ip not in config["general_settings"]["allowed_ips"]:
        config["general_settings"]["allowed_ips"].append(ip_address.ip)

    await proxy_config.save_config(new_config=config)

    asyncio.create_task(
        create_config_audit_log(
            param_name="general_settings",
            action="updated",
            before_value={"allowed_ips": before_allowed_ips},
            after_value={"allowed_ips": config["general_settings"]["allowed_ips"]},
            user_api_key_dict=user_api_key_dict,
        )
    )

    return {
        "message": f"IP {ip_address.ip} address added successfully",
        "status": "success",
        "allowed_ips": _ALLOWED_IPS.validate_python(config["general_settings"]["allowed_ips"]),
    }


@router.post(
    "/delete/allowed_ip",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
)
async def delete_allowed_ip(
    ip_address: IPAddress,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    from litellm.proxy.proxy_server import (
        create_config_audit_log,
        general_settings,
        prisma_client,
        proxy_config,
        store_model_in_db,
    )

    _allowed_ips: Final[Sequence[str]] = general_settings.get("allowed_ips") or ()
    if ip_address.ip not in _allowed_ips:
        raise HTTPException(status_code=404, detail="IP address not found")
    if isinstance(general_settings, SettingsStore) and general_settings.owned_by_config("allowed_ips"):
        raise _config_owned_allowed_ips(
            ConfigOwnedKeyError(
                "general_settings", "allowed_ips", shadows_db_value=general_settings.shadows_db_value("allowed_ips")
            )
        )

    stores_settings: Final = store_model_in_db is True or general_settings.get("store_model_in_db") is True
    removal: Final = (
        await ConfigRepository(prisma_client, use_writer=True).edit_param(
            "general_settings", _allowed_ip_removal(ip_address.ip)
        )
        if stores_settings
        else _allowed_ip_removal(ip_address.ip)({"allowed_ips": list(_allowed_ips)})[1]
    )
    if removal is None:
        raise HTTPException(
            status_code=409,
            detail="general_settings is missing from the database or is not a JSON object there, "
            "so the allowed IP was not deleted. Fix that row and try again.",
        )
    if stores_settings:
        proxy_config.settings.apply_db_row("general_settings", removal.row)
    if "allowed_ips" in removal.row:
        general_settings["allowed_ips"] = removal.row["allowed_ips"]
    elif "allowed_ips" in general_settings:
        del general_settings["allowed_ips"]
    if stores_settings:
        await invalidate_config_param("general_settings")

    if removal.after != removal.before:
        asyncio.create_task(
            create_config_audit_log(
                param_name="general_settings",
                action="deleted",
                before_value={"allowed_ips": list(removal.before)},
                after_value={"allowed_ips": removal.row.get("allowed_ips")},
                user_api_key_dict=user_api_key_dict,
            )
        )

    return {
        "message": f"IP {ip_address.ip} deleted successfully",
        "status": "success",
        "allowed_ips": removal.row.get("allowed_ips"),
    }


def _resolve_non_null_variant(field_info: JsonSchemaNode) -> JsonSchemaNode:
    """Pydantic v2 renders Optional fields as ``anyOf: [actual_type, null]``."""
    if "anyOf" not in field_info:
        return field_info
    return next((variant for variant in field_info["anyOf"] if variant.get("type") != "null"), field_info)


def _schema_items_entry(resolved: JsonSchemaNode, defs: Mapping[str, JsonSchemaNode]) -> "JsonSchemaItems | None":
    """Items info (including enum values) for array fields, so the UI can render a multi-select dropdown."""
    if "items" not in resolved:
        return None
    items: Final = resolved["items"]
    if "$ref" not in items:
        return items
    ref_def: Final = defs.get(items["$ref"].split("/")[-1])
    if ref_def is None or "enum" not in ref_def:
        return None
    enum_items: Final[JsonSchemaItems] = {"enum": ref_def["enum"]}
    return enum_items


def _schema_property_entry(field_info: JsonSchemaNode, defs: Mapping[str, JsonSchemaNode]) -> JsonSchemaPropertyEntry:
    resolved: Final = _resolve_non_null_variant(field_info)
    items_entry: Final = _schema_items_entry(resolved, defs)
    description: Final = field_info.get("description", "")
    type_name: Final = resolved.get("type", "string")
    if items_entry is None:
        entry: Final[JsonSchemaPropertyEntry] = {"description": description, "type": type_name}
        return entry
    entry_with_items: Final[JsonSchemaPropertyEntry] = {
        "description": description,
        "type": type_name,
        "items": items_entry,
    }
    return entry_with_items


class _RootSchema(NamedTuple):
    description: str
    properties: Mapping[str, JsonSchemaNode]
    nested_defs: Mapping[str, JsonSchemaNode]
    defs: Mapping[str, JsonSchemaNode]


def _root_schema(settings_class: type[BaseModel]) -> _RootSchema:
    from pydantic import TypeAdapter

    raw_schema: Final = TypeAdapter(settings_class).json_schema(by_alias=True)
    return _RootSchema(
        description=raw_schema.get("description", ""),
        properties=raw_schema["properties"],
        nested_defs=raw_schema.get("definitions", _EMPTY_SCHEMA_DEFS),
        defs=raw_schema["$defs"] if "$defs" in raw_schema else raw_schema.get("definitions", _EMPTY_SCHEMA_DEFS),
    )


def _model_field_default(settings_class: type[BaseModel], field_name: str) -> object:
    field_info: Final = settings_class.model_fields.get(field_name)
    if field_info is None:
        return None
    default: Final = cast(object, field_info.default)  # cast-ok: Pydantic field defaults are untyped
    return None if default is PydanticUndefined else default


def _ui_setting_source(
    key: str,
    value: object,
    settings: SettingsStore,
    settings_class: type[BaseModel],
    stored: Mapping[str, object],
) -> FieldSource:
    if key in _DB_ONLY_UI_SETTINGS_FIELDS:
        return "db" if key in stored else "default"
    if key in stored and key not in settings:
        return "db"
    if key == ENABLE_PTU_COST_ATTRIBUTION_UI_SETTING:
        configured_value: Final = get_secret(PTU_COST_ATTRIBUTION_ENV_VAR, None)
        return "config" if configured_value is not None or value is True else "default"
    if key in (
        APPLY_USER_BUDGET_TO_TEAM_KEYS_UI_SETTING,
        ENABLE_SPEND_RECONCILIATION_UI_SETTING,
        ENABLE_PROMPT_CACHE_ALERTS_UI_SETTING,
    ):
        return "config" if value is True else "default"
    return source_for(settings, key, _model_field_default(settings_class, key))


async def _get_settings_with_schema(
    settings_key: str,
    settings_class: type[BaseModel],
    config: dict,
) -> _SettingsWithSchemaPayload:
    """
    Common utility function to get settings with schema information.

    Args:
        settings_key: The key in litellm_settings to get
        settings_class: The Pydantic class to use for schema
        config: The config dictionary
    """
    litellm_settings: Final = config.get("litellm_settings", {}) or {}
    settings_data: Final = litellm_settings.get(settings_key, {}) or {}

    # Create the settings object
    settings: Final = settings_class(**(settings_data))
    # Get the schema
    root_schema: Final = _root_schema(settings_class)

    # Convert to dict for response
    settings_dict: Final = settings.model_dump()

    # Add descriptions to the response
    schema_properties_out: Final[Mapping[str, JsonSchemaPropertyEntry]] = {
        field_name: _schema_property_entry(field_info, root_schema.defs)
        for field_name, field_info in root_schema.properties.items()
    }

    # Add nested object descriptions
    nested_defs_out: Final[Mapping[str, Mapping[str, object]]] = {
        def_name: {
            "description": def_schema.get("description", ""),
            "properties": {
                prop_name: {"description": prop_info.get("description", "")}
                for prop_name, prop_info in def_schema.get("properties", {}).items()
            },
        }
        for def_name, def_schema in root_schema.nested_defs.items()
    }

    return {
        "values": settings_dict,
        "field_schema": {
            "description": root_schema.description,
            "properties": schema_properties_out,
            **nested_defs_out,
        },
    }


@router.get(
    "/get/internal_user_settings",
    tags=["SSO Settings"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=InternalUserSettingsResponse,
)
async def get_internal_user_settings():
    """
    Get all SSO settings from the litellm_settings configuration.
    Returns a structured object with values and descriptions for UI display.
    """
    from litellm.proxy.proxy_server import proxy_config

    # Load existing config
    config: Final = await proxy_config.get_config()

    return await _get_settings_with_schema(
        settings_key="default_internal_user_params",
        settings_class=StoredDefaultInternalUserParams,
        config=config,
    )


@router.get(
    "/get/default_team_settings",
    tags=["SSO Settings"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=DefaultTeamSettingsResponse,
)
async def get_default_team_settings():
    """
    Get the default team parameters (litellm_settings.default_team_params).
    Returns a structured object with values and descriptions for UI display.
    """
    from litellm.proxy.proxy_server import proxy_config

    # Load existing config
    config: Final = await proxy_config.get_config()

    return await _get_settings_with_schema(
        settings_key="default_team_params",
        settings_class=DefaultTeamSSOParams,
        config=config,
    )


def _default_team_ids(teams: list[str] | list[NewUserRequestTeam]) -> tuple[str, ...]:
    return tuple(team if isinstance(team, str) else team.team_id for team in teams)


async def _validate_default_teams_exist(teams: list[str] | list[NewUserRequestTeam]) -> None:
    """Reject default teams that cannot be assigned.

    New users are added to these teams long after the settings are saved, and that
    consume path swallows the resulting 404, so an unknown team id would silently
    drop every future user's team assignment unless it is caught here.
    """
    team_ids: Final = _default_team_ids(teams)
    if not team_ids:
        return

    duplicate_ids: Final = tuple(team_id for team_id, count in Counter(team_ids).items() if count > 1)
    if duplicate_ids:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Duplicate default team id(s): {', '.join(duplicate_ids)}. List each default team only once."
            },
        )

    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected. Please connect a database."},
        )

    existing_teams: Final = await TeamRepository(prisma_client).find_many(where={"team_id": {"in": list(team_ids)}})
    existing_team_ids: Final = {team.team_id for team in existing_teams}
    missing_ids: Final = tuple(team_id for team_id in team_ids if team_id not in existing_team_ids)
    if missing_ids:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Team(s) not found: {', '.join(missing_ids)}. "
                "A team must exist before it can be set as a default team for new users."
            },
        )


async def _validate_default_organization_exists(organization_id: str) -> None:
    """Reject a default organization that cannot be assigned.

    Teams are created from these settings long after they are saved, and an unknown
    organization id would fail every future team creation instead of here, where the
    admin who typed it can still fix it.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected. Please connect a database."},
        )

    organization_exists: Final = await OrganizationRepository(prisma_client).exists(
        organization_id, id_field="organization_id"
    )
    if not organization_exists:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Organization not found: {organization_id}. "
                "An organization must exist before it can be set as the default organization for new teams."
            },
        )


async def update_default_team_member_budget(teams: list[NewUserRequestTeam], user_api_key_dict: UserAPIKeyAuth):
    """
    1. Update the max member budget for the team
    """
    from fastapi import Request

    from litellm.proxy.management_endpoints.team_endpoints import update_team

    for team in teams:
        team_id = team.team_id
        max_budget_in_team = team.max_budget_in_team
        if max_budget_in_team is None:
            continue
        try:
            await update_team(
                data=UpdateTeamRequest(
                    team_id=team_id,
                    team_member_budget=max_budget_in_team,
                ),
                user_api_key_dict=user_api_key_dict,
                http_request=Request(scope={"type": "http"}),
            )
        except Exception as e:
            verbose_proxy_logger.info(
                "Error updating team %s with team member budget %s with error: %s, skipping..",
                team_id,
                max_budget_in_team,
                e,
            )
            continue


async def _update_litellm_setting(
    settings: (
        DefaultInternalUserParams
        | DefaultTeamSSOParams
        | MCPSemanticFilterSettings
        | MCPToolSearchSettings
        | WebSearchInterceptionSettings
    ),
    settings_key: str,
    success_message: str,
    user_api_key_dict: UserAPIKeyAuth,
):
    """
    Common utility function to update `litellm_settings` in both memory and config.

    Args:
        settings: The settings object to update
        settings_key: The key in litellm_settings to update
        success_message: Message to return on success
        user_api_key_dict: The acting admin, recorded as the audit-log actor.
    """
    from litellm.proxy.proxy_server import (
        create_config_audit_log,
        proxy_config,
        store_model_in_db,
    )

    if store_model_in_db is not True:
        raise HTTPException(
            status_code=500,
            detail={"error": "Set `'STORE_MODEL_IN_DB='True'` in your env to enable this feature."},
        )

    in_memory_var: Final = settings.model_dump(mode="json", exclude_none=True)

    # Load existing config first, then set in-memory value after,
    # because get_config() may overwrite litellm.<key> with stale DB values
    # via LITELLM_SETTINGS_SAFE_DB_OVERRIDES.
    config: Final = await proxy_config.get_config()
    before_value: Final = config.get("litellm_settings", {}).get(settings_key)

    # Update the in-memory settings (after get_config to avoid stale override)
    setattr(litellm, settings_key, in_memory_var)

    # Update config with new settings
    if "litellm_settings" not in config:
        config["litellm_settings"] = {}

    config["litellm_settings"][settings_key] = in_memory_var

    # Save the updated config
    await proxy_config.save_config(new_config=config)

    # Fire-and-forget so an audit-log failure (transient DB blip, etc.)
    # never surfaces as a 500 after save_config has already committed,
    # matching the create_object_audit_log pattern used elsewhere
    # (e.g. model_management_endpoints).
    asyncio.create_task(
        create_config_audit_log(
            param_name=settings_key,
            action="updated",
            before_value=before_value,
            after_value=in_memory_var,
            user_api_key_dict=user_api_key_dict,
        )
    )

    return {
        "message": success_message,
        "status": "success",
        "settings": in_memory_var,
    }


@router.patch(
    "/update/internal_user_settings",
    tags=["SSO Settings"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_internal_user_settings(
    settings: DefaultInternalUserParams,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update the default internal user parameters for SSO users.
    These settings will be applied to new users who sign in via SSO.
    """
    if settings.teams is not None:
        await _validate_default_teams_exist(settings.teams)

    if settings.teams is not None and all(isinstance(team, NewUserRequestTeam) for team in settings.teams):
        await update_default_team_member_budget(
            settings.teams,
            user_api_key_dict=user_api_key_dict,
        )

    return await _update_litellm_setting(
        settings=settings,
        settings_key="default_internal_user_params",
        success_message="Internal user settings updated successfully",
        user_api_key_dict=user_api_key_dict,
    )


async def _validate_default_access_groups_exist(access_group_ids: Sequence[str]) -> None:
    if not access_group_ids:
        return

    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected. Please connect a database."},
        )

    existing_groups: Final = await find_many_in(
        AccessGroupRepository(prisma_client, use_writer=True).table, "access_group_id", dict.fromkeys(access_group_ids)
    )
    existing_ids: Final = {group.access_group_id for group in existing_groups}
    missing_ids: Final = tuple(dict.fromkeys(ag_id for ag_id in access_group_ids if ag_id not in existing_ids))
    if missing_ids:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Access group(s) not found: {', '.join(missing_ids)}. "
                "Create the access group first or remove it from the default team settings."
            },
        )


@router.patch(
    "/update/default_team_settings",
    tags=["SSO Settings"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_default_team_settings(
    settings: DefaultTeamSSOParams,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update the default team parameters (litellm_settings.default_team_params).
    Applied to every new team for fields not explicitly provided in the create request;
    `models` only applies to teams automatically created via SSO Groups.
    """
    if settings.organization_id is not None:
        await _validate_default_organization_exists(settings.organization_id)
    if settings.access_group_ids is not None:
        await _validate_default_access_groups_exist(settings.access_group_ids)

    return await _update_litellm_setting(
        settings=settings,
        settings_key="default_team_params",
        success_message="Default team settings updated successfully",
        user_api_key_dict=user_api_key_dict,
    )


@router.get(
    "/get/sso_settings",
    tags=["SSO Settings"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=SSOSettingsResponse,
)
async def get_sso_settings():
    """
    Get all SSO configuration settings from the dedicated SSO table.
    Returns a structured object with values and descriptions for UI display.
    """

    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected. Please connect a database."},
        )

    # Resolve the effective SSO config: the stored row wins, else the process
    # environment, else each field's default. Unlike the legacy read path this
    # does not write os.environ; a GET has no business mutating the environment.
    sso_db_record: Final = await _sso_settings_mapping_db(SSOConfigRepository(prisma_client)).find_unique(
        where={"id": "sso_config"}
    )
    sso_db_settings: Final = dict(sso_db_record.sso_settings) if sso_db_record and sso_db_record.sso_settings else None
    resolved: Final = resolve_sso_config(sso_db_settings, os.environ)

    # Get the schema for UI display
    root_schema: Final = _root_schema(SSOConfig)

    # Convert to dict for response, masking OAuth client secrets so plaintext
    # is never sent to the UI.
    sso_dict: Final = mask_sensitive_keys(resolved.config.model_dump(), set(SSO_SECRET_FIELDS))

    # Add descriptions to the response
    schema_properties_out: Final[Mapping[str, Mapping[str, str]]] = {
        field_name: {
            "description": field_info.get("description", ""),
            "type": field_info.get("type", "string"),
        }
        for field_name, field_info in root_schema.properties.items()
    }

    return {
        "values": sso_dict,
        "provenance": resolved.provenance,
        "field_schema": {
            "description": root_schema.description,
            "properties": schema_properties_out,
        },
    }


_ENVIRONMENT_VARIABLES_PARAM: Final = TypeAdapter(dict[str, object])


def _parse_environment_variables_param(param_value: str | Mapping[str, object] | None) -> Mapping[str, object]:
    if isinstance(param_value, str):
        return _ENVIRONMENT_VARIABLES_PARAM.validate_python(json.loads(param_value))
    return param_value or {}


async def _load_environment_variables_param(
    repo: ConfigRepository,
) -> "Mapping[str, object] | None | PrismaError | ValueError":
    from prisma.errors import PrismaError

    try:
        entry: Final = await _config_param_db(repo).find_unique(where={"param_name": "environment_variables"})
        param_value: Final = None if entry is None else _parse_environment_variables_param(entry.param_value)
    except (PrismaError, ValueError) as e:
        return e
    else:
        return param_value


def _submitted_sso_values(submitted: Mapping[str, object]) -> ItemsView[str, object]:
    return submitted.items()


def _environment_value(value: object) -> str:
    if isinstance(value, str):
        return value
    raise TypeError(f"str expected, not {type(value).__name__}")


def _decrypted_sso_fields(environment_variables: Mapping[str, object]) -> Mapping[str, str | None]:
    return MappingProxyType(
        {
            field_name: decrypt_value_helper(value=value, key=env_var, return_original_value=True)
            for field_name, env_var in SSO_FIELD_ENV_VARS.items()
            if isinstance(value := environment_variables.get(env_var), str)
        }
    )


@router.patch(
    "/update/sso_settings",
    tags=["SSO Settings"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_sso_settings(
    sso_config: SSOConfig,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update SSO configuration by saving to the dedicated SSO table.
    """
    import json
    import os

    from litellm.proxy.proxy_server import (
        create_config_audit_log,
        prisma_client,
        proxy_config,
        store_model_in_db,
    )

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected. Please connect a database."},
        )

    if store_model_in_db is not True:
        raise HTTPException(
            status_code=500,
            detail={"error": "Set `'STORE_MODEL_IN_DB='True'` in your env to enable this feature."},
        )

    from prisma.errors import PrismaError

    # Read the existing SSO row first so the audit log captures a real
    # before/after diff. Stored values are encrypted; decrypt them so the
    # before-snapshot has the same shape as after_value, and rely on
    # create_config_audit_log's secret-name redaction to mask the
    # *_client_secret fields before the audit row is written.
    existing_sso_record: Final = await _stored_sso_settings_db(SSOConfigRepository(prisma_client)).find_unique(
        where={"id": "sso_config"}
    )
    before_sso_data: dict[str, JsonValue] | None = None
    if existing_sso_record and existing_sso_record.sso_settings:
        stored = existing_sso_record.sso_settings
        if isinstance(stored, str):
            stored = _DECODED_JSON.validate_python(json.loads(stored))
        if isinstance(stored, dict):
            before_sso_data = (  # rebind-ok: pre-existing rebinding on a rename-only line
                proxy_config.decrypt_db_variables(stored)
            )

    # Load existing config
    config: Final = await proxy_config.get_config()

    # Update config with new environment variables
    if "environment_variables" not in config:
        config["environment_variables"] = {}

    # Update general_settings for user_email (admin email)
    if "general_settings" not in config:
        config["general_settings"] = {}

    # PATCH semantics: omitted fields keep their stored value, an explicit null clears it. SSO values that
    # still live only in the environment_variables row are carried over, since that row is stripped below
    environment_variables_param: Final = await _load_environment_variables_param(
        ConfigRepository(prisma_client, use_writer=True)
    )
    legacy_env_values: Final[Mapping[str, str | None]] = (
        _decrypted_sso_fields(environment_variables_param)
        if isinstance(environment_variables_param, Mapping)
        else MappingProxyType({})
    )
    stored_values: Final = {k: v for k, v in (before_sso_data or {}).items() if v is not None and v != ""}
    fallback_values: Final = {**legacy_env_values, **stored_values}
    submitted: Final = sso_config.model_dump(include=sso_config.model_fields_set)
    sso_data: Final = {
        field_name: submitted[field_name] if field_name in submitted else fallback_values.get(field_name)
        for field_name in SSOConfig.model_fields
    }
    for field_name, value in _submitted_sso_values(submitted):
        if field_name in SSO_FIELD_ENV_VARS:
            env_var_name = SSO_FIELD_ENV_VARS[field_name]
            if value:
                os.environ[env_var_name] = _environment_value(value)
            else:
                # Clear environment variable if value is null/empty
                os.environ.pop(env_var_name, None)

    encrypted_sso_data: Final = proxy_config.encrypt_env_variables(environment_variables=sso_data)

    # Save to dedicated SSO table
    await _stored_sso_settings_db(SSOConfigRepository(prisma_client)).upsert(
        where={"id": "sso_config"},
        data={
            "create": {
                "id": "sso_config",
                "sso_settings": json.dumps(encrypted_sso_data),
            },
            "update": {
                "sso_settings": json.dumps(encrypted_sso_data),
            },
        },
    )

    asyncio.create_task(
        create_config_audit_log(
            param_name="sso_config",
            action="updated",
            before_value=before_sso_data,
            after_value=sso_data,
            user_api_key_dict=user_api_key_dict,
            table_name=LitellmTableNames.SSO_CONFIG_TABLE_NAME,
        )
    )

    if isinstance(environment_variables_param, (PrismaError, ValueError)):
        raise HTTPException(
            status_code=500,
            detail={"error": f"Error updating environment_variables: {environment_variables_param}"},
        )

    if environment_variables_param is not None:
        try:
            env_vars_to_remove: Final = set(SSO_FIELD_ENV_VARS.values())
            filtered_env_vars: Final = {
                key: value for key, value in environment_variables_param.items() if key not in env_vars_to_remove
            }

            await _config_param_db(ConfigRepository(prisma_client)).update(
                where={"param_name": "environment_variables"},
                data={
                    "param_value": json.dumps(filtered_env_vars, default=str),
                },
            )
            await invalidate_config_param("environment_variables")
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail={"error": f"Error updating environment_variables: {e}"},
            )

    return {
        "message": "SSO settings updated successfully",
        "status": "success",
        "settings": mask_sensitive_keys(sso_data, set(SSO_SECRET_FIELDS)),
    }


@router.get(
    "/get/ui_theme_settings",
    tags=["UI Theme Settings"],
    response_model=UIThemeSettingsResponse,
)
async def get_ui_theme_settings() -> UIThemeSettingsResponse:
    """
    Get UI theme configuration from the litellm_settings.
    Returns current logo settings for UI customization.

    Note: This endpoint is public (no authentication required) so all users can see custom branding.
    Only the /update/ui_theme_settings endpoint requires authentication for admins to change settings.
    """
    from litellm.proxy.proxy_server import proxy_config

    # Load existing config
    config: Final = await proxy_config.get_config()

    result: Final = _SettingsWithSchema.model_validate(
        await _get_settings_with_schema(
            settings_key="ui_theme_config",
            settings_class=UIThemeConfig,
            config=config,
        )
    )
    values: Final = {
        **result.values,
        **{field: _resolve_ui_theme_field(result.values, field) for field in _UI_THEME_FIELD_ENV_VARS},
    }
    return UIThemeSettingsResponse(
        values=values,
        field_schema=result.field_schema,
        logo_url_via_proxy=_served_by_proxy(values["logo_url"], "UI_LOGO_PATH"),
        logo_url_dark_via_proxy=_served_by_proxy(values["logo_url_dark"], "UI_LOGO_PATH_DARK"),
        favicon_url_via_proxy=is_theme_asset_reference(values["favicon_url"]),
    )


def _served_by_proxy(resolved: object, env_var: str) -> bool:
    return is_theme_asset_reference(resolved) or (resolved is None and bool(os.getenv(env_var, "").strip()))


def _validate_public_image_url(value: str | None, field_name: str) -> None:
    """
    Reject anything that isn't a plain http(s) URL with a host. This value is
    later served via the unauthenticated /get_image endpoint, so local paths
    like "/etc/passwd" or "file://..." must not be accepted.
    """
    if value is None:
        return
    if not isinstance(value, str) or not value.strip():
        return
    if is_theme_asset_reference(value):
        return
    parsed: Final = urlparse(value.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    f"Invalid {field_name}: must be an http(s) URL with a host. "
                    "Local filesystem paths and non-http schemes are not allowed."
                )
            },
        )


@router.patch(
    "/update/ui_theme_settings",
    tags=["UI Theme Settings"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_ui_theme_settings(
    theme_config: UIThemeConfig,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update UI theme configuration.
    Updates logo settings for the admin UI.
    """
    import os

    from litellm.proxy.proxy_server import (
        create_config_audit_log,
        proxy_config,
        store_model_in_db,
    )

    _validate_public_image_url(theme_config.logo_url, "logo_url")
    _validate_public_image_url(theme_config.logo_url_dark, "logo_url_dark")
    _validate_public_image_url(theme_config.favicon_url, "favicon_url")

    if store_model_in_db is not True:
        raise HTTPException(
            status_code=500,
            detail={"error": "Set `'STORE_MODEL_IN_DB='True'` in your env to enable this feature."},
        )

    # Load existing config
    config: Final = await proxy_config.get_config()
    before_theme: Final = config.get("litellm_settings", {}).get("ui_theme_config")

    # Convert theme config to dict
    theme_data: Final = theme_config.model_dump(exclude_none=True)

    # Store UI theme config in litellm_settings (where it's retrieved from)
    if "litellm_settings" not in config:
        config["litellm_settings"] = {}
    config["litellm_settings"]["ui_theme_config"] = theme_data

    # The vars below are the only environment variables this endpoint owns, and
    # they must stay in step with _UI_THEME_FIELD_ENV_VARS. A non-empty value
    # sets the var; an empty or missing one clears it back to the default. Apply
    # to the live process immediately, then persist only those keys so an
    # unrelated env var (a YAML/OS value merged in by get_config) is never
    # snapshotted into the DB.
    def _clean(url: str | None) -> str | None:
        return url if url is not None and url.strip() else None

    env_updates: Final[dict[str, str | None]] = {
        "UI_LOGO_PATH": _clean(theme_config.logo_url),
        "UI_LOGO_PATH_DARK": _clean(theme_config.logo_url_dark),
        "LITELLM_FAVICON_URL": _clean(theme_config.favicon_url),
    }
    for env_key, env_value in env_updates.items():
        if env_value is not None:
            os.environ[env_key] = env_value
        else:
            os.environ.pop(env_key, None)

    # Persist the theme config (litellm_settings). save_config defaults to
    # include_env_vars=False, so it does not snapshot environment_variables.
    await proxy_config.save_config(new_config=config)
    # Persist only the two owned env vars, merged against the existing DB row.
    await proxy_config.save_environment_variables(env_updates)

    asyncio.create_task(
        create_config_audit_log(
            param_name="ui_theme_config",
            action="updated",
            before_value=before_theme,
            after_value=theme_data,
            user_api_key_dict=user_api_key_dict,
        )
    )

    return {
        "message": "UI theme settings updated successfully.",
        "status": "success",
        "theme_config": theme_data,
    }


@router.get(
    "/get/mcp_semantic_filter_settings",
    tags=["Settings"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=MCPSemanticFilterSettingsResponse,
)
async def get_mcp_semantic_filter_settings(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get MCP semantic filter configuration.
    Returns current settings for semantic tool filtering.
    """
    from litellm.proxy.proxy_server import prisma_client, proxy_config

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected. Please connect a database."},
        )

    config: Final = await proxy_config.get_config()

    return await _get_settings_with_schema(
        settings_key="mcp_semantic_tool_filter",
        settings_class=MCPSemanticFilterSettings,
        config=config,
    )


@router.patch(
    "/update/mcp_semantic_filter_settings",
    tags=["Settings"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_mcp_semantic_filter_settings(
    settings: MCPSemanticFilterSettings,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update MCP semantic filter settings in database.
    Settings will be picked up by all pods within approximately 10 seconds via background polling.
    """
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=403,
            detail="Only proxy admins can update MCP semantic filter settings.",
        )

    result: Final = await _update_litellm_setting(
        settings=settings,
        settings_key="mcp_semantic_tool_filter",
        success_message="MCP Semantic Filter settings updated successfully. Changes will be applied across all pods within 10 seconds.",
        user_api_key_dict=user_api_key_dict,
    )
    try:
        from litellm.proxy.proxy_server import prisma_client, proxy_config

        if prisma_client is not None:
            await proxy_config.init_semantic_filter_settings_in_db(prisma_client=prisma_client)
    except Exception as e:
        verbose_proxy_logger.warning("Failed to reinitialize MCP semantic filter settings immediately: %s", e)

    return result


@router.get(
    "/get/websearch_interception_settings",
    tags=["Settings"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=WebSearchInterceptionSettingsResponse,
)
async def get_websearch_interception_settings(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Get web search interception configuration.

    Returns the current settings plus their schema, for the Admin UI to render.
    """
    from litellm.proxy.proxy_server import prisma_client, proxy_config

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected. Please connect a database."},
        )

    config: Final = await proxy_config.get_config()

    from litellm.integrations.websearch_interception.handler import (
        WebSearchInterceptionLogger,
    )

    settings: Final = await _get_settings_with_schema(
        settings_key="websearch_interception_params",
        settings_class=WebSearchInterceptionSettings,
        config=_with_websearch_enabled_resolved(config),
    )
    return WebSearchInterceptionSettingsResponse(
        values=settings["values"],
        field_schema=settings["field_schema"],
        active_on_this_pod=bool(
            litellm.logging_callback_manager.get_custom_loggers_for_type(WebSearchInterceptionLogger)
        ),
    )


@router.patch(
    "/update/websearch_interception_settings",
    tags=["Settings"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_websearch_interception_settings(
    settings: WebSearchInterceptionSettings,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Update web search interception settings in database.

    Settings will be picked up by all pods within approximately 10 seconds via background polling.
    """
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=403,
            detail="Only proxy admins can update web search interception settings.",
        )

    result: Final = await _update_litellm_setting(
        settings=settings,
        settings_key="websearch_interception_params",
        success_message=(
            "Web search interception settings updated successfully. "
            "Changes will be applied across all pods within 10 seconds."
        ),
        user_api_key_dict=user_api_key_dict,
    )
    try:
        from litellm.proxy.proxy_server import prisma_client, proxy_config

        if prisma_client is not None:
            await proxy_config.init_websearch_interception_settings_in_db(prisma_client=prisma_client)
    except Exception as e:
        verbose_proxy_logger.warning("Failed to reinitialize web search interception settings immediately: %s", e)

    return result


@router.get(
    "/get/mcp_tool_search_settings",
    tags=["Settings"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=MCPToolSearchSettingsResponse,
)
async def get_mcp_tool_search_settings(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> Mapping[str, object]:
    """
    Get the `litellm_settings.mcp_tool_search` configuration used by the native `mcp_tool_search` virtual tool.
    """
    from litellm.proxy.proxy_server import prisma_client, proxy_config

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Database not connected. Please connect a database.")

    config: Final = await proxy_config.get_config()

    return await _get_settings_with_schema(
        settings_key=MCP_TOOL_SEARCH_SETTINGS_KEY,
        settings_class=MCPToolSearchSettings,
        config=config,
    )


@router.patch(
    "/update/mcp_tool_search_settings",
    tags=["Settings"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_mcp_tool_search_settings(
    settings: MCPToolSearchSettings,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
) -> Mapping[str, object]:
    """
    Update `litellm_settings.mcp_tool_search` in the database.
    Settings will be picked up by all pods within approximately 10 seconds via background polling.
    """
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=403,
            detail="Only proxy admins can update MCP tool search settings.",
        )

    from litellm.proxy.proxy_server import llm_router

    saved: Final = await _update_litellm_setting(
        settings=settings,
        settings_key=MCP_TOOL_SEARCH_SETTINGS_KEY,
        success_message="MCP tool search settings updated successfully. Changes will be applied across all pods within 10 seconds.",
        user_api_key_dict=user_api_key_dict,
    )
    warning: Final = None if settings.rerank_model is None else rerank_model_warning(llm_router, settings.rerank_model)
    return saved if warning is None else {**saved, "warning": warning}


UI_SETTINGS_CACHE_KEY: Final = "ui_settings:settings_dict"
UI_SETTINGS_CACHE_TTL: Final = 600  # 10 minutes


@with_service_target(CONFIG_PARAMS_TARGET)
async def ui_setting_from_primary(prisma_client: object, name: str) -> object:
    """One saved UI setting, read from the primary database on every call. For a setting that decides
    access, where a cached or replica copy must not outlive an admin's change."""
    return (await ui_settings_from_primary(prisma_client)).get(name)


@with_service_target(CONFIG_PARAMS_TARGET)
async def ui_settings_from_primary(prisma_client: object) -> Mapping[str, JsonValue]:
    record: Final = await _ui_settings_db(UISettingsRepository(prisma_client, use_writer=True)).find_unique(
        where={"id": "ui_settings"}
    )
    stored: Final = record.ui_settings if record else None
    return _UI_SETTINGS_OBJECT.validate_json(stored) if isinstance(stored, str) else stored or {}


async def _ui_setting_value(name: str, *, from_primary: bool = False) -> object:
    """A UI setting's value, from config first and saved UI settings otherwise."""
    from litellm.proxy.proxy_server import general_settings, prisma_client

    settings: Final = cast(Mapping[str, object], general_settings)  # cast-ok: bare dict
    configured: Final = settings.get(name)
    if configured is not None:
        return configured
    if not from_primary:
        return (await get_ui_settings_cached()).get(name)
    return None if prisma_client is None else await ui_setting_from_primary(prisma_client, name)


async def new_chat_ui_enabled() -> bool:
    return await _ui_setting_value("enable_new_chat_ui") is True


async def blog_posts_disabled(*, from_primary: bool = False) -> bool:
    value: Final = await _ui_setting_value("disable_blog_posts", from_primary=from_primary)
    return UISettings.model_validate({"disable_blog_posts": False if value is None else value}).disable_blog_posts


async def lens_self_opt_out_allowed(prisma_client: object) -> bool:
    return await ui_setting_from_primary(prisma_client, "allow_lens_self_opt_out") is True


@with_service_target(CONFIG_PARAMS_TARGET)
async def get_ui_settings_cached() -> dict[str, JsonValue]:
    """
    Return the persisted UI settings dict, using DualCache for reads.

    Cache hit  → return cached dict immediately.
    Cache miss → read from DB, populate cache, return dict.
    """
    from litellm.proxy.proxy_server import prisma_client, ui_settings_cache

    # 1. Try cache
    cached: Final = _DECODED_JSON.validate_python(await ui_settings_cache.async_get_cache(key=UI_SETTINGS_CACHE_KEY))
    if cached is not None and isinstance(cached, dict):
        return cached

    # 2. Fallback to DB
    if prisma_client is None:
        return {}

    db_record: Final = await _ui_settings_db(UISettingsRepository(prisma_client)).find_unique(
        where={"id": "ui_settings"}
    )
    ui_settings: dict[str, JsonValue] = {}
    if db_record and db_record.ui_settings:
        raw: Final = db_record.ui_settings
        ui_settings = json.loads(raw) if isinstance(raw, str) else dict(raw)

    # Sanitize
    ui_settings = {k: v for k, v in ui_settings.items() if k in ALLOWED_UI_SETTINGS_FIELDS}

    # 3. Populate cache with TTL
    await ui_settings_cache.async_set_cache(key=UI_SETTINGS_CACHE_KEY, value=ui_settings, ttl=UI_SETTINGS_CACHE_TTL)

    return ui_settings


def forget_cached_ui_settings() -> None:
    """Drop this worker's in-memory copy only, so a shared Redis copy written by a save survives."""
    from litellm.proxy.proxy_server import ui_settings_cache

    ui_settings_cache.in_memory_cache.delete_cache(UI_SETTINGS_CACHE_KEY)


_UI_SETTINGS_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def _json_settings(settings: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    return settings


def model_creation_disabled_for_internal_users(settings: Mapping[str, object]) -> bool:
    setting: Final = "disable_model_add_for_internal_users"
    return UISettings.model_validate({setting: settings.get(setting, False)}).disable_model_add_for_internal_users


def apply_runtime_general_settings_flags(ui_settings: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    """Copy the UI settings that gate runtime behavior into ``general_settings``. Returns what was applied."""
    from litellm.proxy.config_resolvers import SettingsStore
    from litellm.proxy.proxy_server import general_settings

    flags: Final = {k: ui_settings[k] for k in _RUNTIME_GENERAL_SETTINGS_FLAGS if k in ui_settings}
    if isinstance(general_settings, SettingsStore):
        general_settings.apply_db_row("ui_settings", flags)
    elif flags:
        general_settings.update(flags)
    return MappingProxyType(flags)


async def sync_ui_settings_to_general_settings(
    prisma_client: object, *, require_fresh: bool = False
) -> Mapping[str, JsonValue]:
    """Re-read the persisted UI settings and apply the runtime flags to ``general_settings``.

    Runs on startup and on every periodic config reload: the PATCH handler only updates the pod
    that served it, so every other pod needs its own read to pick up a change without a restart.
    Background failures retain existing flags. Authorization refreshes require the writer
    and fail closed if the current settings cannot be read.
    """
    try:
        db_record: Final = await _ui_settings_db(
            UISettingsRepository(prisma_client, use_writer=require_fresh)
        ).find_unique(where={"id": "ui_settings"})
        stored: Final = (db_record.ui_settings if db_record else None) or "{}"
        parsed: Final = (
            _UI_SETTINGS_OBJECT.validate_json(stored)
            if isinstance(stored, str)
            else _UI_SETTINGS_OBJECT.validate_python(stored)
        )
    except Exception as e:
        verbose_proxy_logger.warning("Could not refresh UI settings from the database: %s", e)
        if require_fresh:
            raise HTTPException(status_code=503, detail="Unable to verify model creation policy. Please retry.") from e
        return MappingProxyType({})
    forget_cached_ui_settings()
    return apply_runtime_general_settings_flags(parsed)


def _background_chat_settings_response(config: Mapping[str, object]) -> BackgroundChatSettingsResponse:
    from litellm.proxy import proxy_server

    settings: Final = _as_settings_section(config.get("litellm_settings"))
    responses: Final = _as_settings_section(settings.get("responses"))
    background: Final = _as_settings_section(responses.get("background_mode"))
    polling: Final = background.get("polling_via_cache", False)
    return BackgroundChatSettingsResponse(
        enabled=bool(polling),
        redis_configured=proxy_server.redis_usage_cache is not None,
        managed_by_config=proxy_server.proxy_config.litellm_settings.owned_by_config("responses"),
        can_save=proxy_server.prisma_client is not None and proxy_server.store_model_in_db is True,
    )


@router.get(
    "/get/background_chat_settings",
    tags=["Settings"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=BackgroundChatSettingsResponse,
)
async def get_background_chat_settings() -> BackgroundChatSettingsResponse:
    """Get saved background-response settings and the prerequisites for changing them."""
    from litellm.proxy.proxy_server import proxy_config

    config: Final = _as_settings_section(_DECODED_JSON.validate_python(await proxy_config.get_config()))
    return _background_chat_settings_response(config)


@router.patch(
    "/update/background_chat_settings",
    tags=["Settings"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=BackgroundChatSettingsResponse,
)
async def update_background_chat_settings(
    settings: BackgroundChatSettings,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> BackgroundChatSettingsResponse:
    """Save background-response polling settings for the proxy configuration refresh."""
    from litellm.proxy.proxy_server import (
        create_config_audit_log,
        prisma_client,
        proxy_config,
        redis_usage_cache,
        store_model_in_db,
    )

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can update background chat settings.")
    if prisma_client is None or store_model_in_db is not True:
        raise HTTPException(status_code=400, detail="Enable database-backed configuration to save this setting.")
    if settings.enabled and redis_usage_cache is None:
        raise HTTPException(status_code=400, detail="Configure coordination Redis and restart the proxy first.")

    raw_config: Final = await proxy_config.get_config()
    config: Final = _as_settings_section(_DECODED_JSON.validate_python(raw_config))
    litellm_settings: Final = _as_settings_section(config.get("litellm_settings"))
    responses: Final = _UI_SETTINGS_OBJECT.validate_python(_as_settings_section(litellm_settings.get("responses")))
    background: Final = _UI_SETTINGS_OBJECT.validate_python(_as_settings_section(responses.get("background_mode")))
    updated_responses: Final[Mapping[str, JsonValue]] = {
        **responses,
        "background_mode": {**background, "polling_via_cache": "all" if settings.enabled else False},
    }
    proxy_config.reject_config_owned_writes(
        section_name="litellm_settings", changed_keys={"responses": dict(updated_responses)}
    )
    raw_config["litellm_settings"] = {**litellm_settings, "responses": dict(updated_responses)}
    await proxy_config.save_config(new_config=config)
    asyncio.create_task(
        create_config_audit_log(
            param_name="responses.background_mode.polling_via_cache",
            action="updated",
            before_value=background.get("polling_via_cache", False),
            after_value="all" if settings.enabled else False,
            user_api_key_dict=user_api_key_dict,
        )
    )
    return _background_chat_settings_response(config)


async def _refresh_stored_ui_settings(prisma_client: object) -> Mapping[str, JsonValue]:
    db_record: Final = await _ui_settings_db(UISettingsRepository(prisma_client)).find_unique(
        where={"id": "ui_settings"}
    )

    stored: Final = (db_record.ui_settings if db_record else None) or "{}"
    parsed: Final = json.loads(stored) if isinstance(stored, str) else stored

    # Sanitize any unexpected keys from persisted config before returning
    ui_settings: Final = {k: v for k, v in parsed.items() if k in ALLOWED_UI_SETTINGS_FIELDS}

    apply_runtime_general_settings_flags(ui_settings)

    # Refresh DualCache so other code paths (e.g. /user/filter/ui) see fresh values
    from litellm.proxy.proxy_server import ui_settings_cache

    await ui_settings_cache.async_set_cache(key=UI_SETTINGS_CACHE_KEY, value=ui_settings, ttl=UI_SETTINGS_CACHE_TTL)
    return ui_settings


@router.get(
    "/get/ui_settings",
    tags=["UI Settings"],
    response_model=UISettingsResponse,
)
@with_service_target(CONFIG_PARAMS_TARGET)
async def get_ui_settings(
    theme_assets: Annotated[ThemeAssetStore | None, Depends(theme_asset_store)] = None,
):
    """
    Get UI-specific configuration flags.
    Without a configured database, answers from config.yaml and the defaults.
    """
    from litellm.proxy.agent_endpoints.change_request_flag import change_requests_enabled
    from litellm.proxy.management.roles.feature_flag import roles_enabled
    from litellm.proxy.proxy_server import database_url_configured, prisma_client, proxy_config

    if prisma_client is None and database_url_configured:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected. Please connect a database."},
        )

    ui_settings: Final[Mapping[str, JsonValue]] = (
        {} if prisma_client is None else await _refresh_stored_ui_settings(prisma_client)
    )

    effective_ui_settings: Final[Mapping[str, object]] = MappingProxyType(
        {
            **ui_settings,
            **{
                key: coerce_bool(value) if key == PUBLIC_HUB_CATALOGS_SETTING and isinstance(value, str) else value
                for key, value in proxy_config.settings.items()
                if key in ALLOWED_UI_SETTINGS_FIELDS and key not in _DB_ONLY_UI_SETTINGS_FIELDS
            },
        }
    )
    config: Final[Mapping[str, object]] = MappingProxyType(
        {"litellm_settings": MappingProxyType({"ui_settings": effective_ui_settings})}
    )
    settings_class: Final = _get_effective_ui_settings_class()
    resolved_settings: Final = _SettingsWithSchema.model_validate(
        await _get_settings_with_schema(
            settings_key="ui_settings",
            settings_class=settings_class,
            config=config,
        )
    )
    values: Final[Mapping[str, object]] = MappingProxyType(
        {
            **resolved_settings.values,
            ENABLE_PTU_COST_ATTRIBUTION_UI_SETTING: is_ptu_cost_attribution_enabled(),
            ENABLE_SPEND_RECONCILIATION_UI_SETTING: spend_reconciliation_flag_enabled(),
            ENABLE_PROMPT_CACHE_ALERTS_UI_SETTING: prompt_cache_alerts_flag_enabled(),
            APPLY_USER_BUDGET_TO_TEAM_KEYS_UI_SETTING: _derived_ui_setting_value(
                APPLY_USER_BUDGET_TO_TEAM_KEYS_UI_SETTING
            ),
        }
    )
    source: Final[Mapping[str, FieldSource]] = MappingProxyType(
        {
            key: _ui_setting_source(key, value, proxy_config.settings, settings_class, ui_settings)
            for key, value in values.items()
        }
    )
    response_cache: Final = litellm.cache
    return UISettingsResponse(
        values=values,
        field_schema=resolved_settings.field_schema,
        source=source,
        enable_change_requests=change_requests_enabled(),
        change_requests_own_route_only=change_requests_enabled(),
        enable_custom_roles=roles_enabled(),
        supports_similarity_threshold=response_cache is not None and response_cache.is_semantic_cache(),
        ui_theme_image_uploads_available=(
            values.get(UI_THEME_IMAGE_UPLOADS_SETTING) is True and theme_assets is not None
        ),
    )


@router.patch(
    "/update/ui_settings",
    tags=["UI Settings"],
    dependencies=[Depends(user_api_key_auth)],
)
@with_service_target(CONFIG_PARAMS_TARGET)
async def update_ui_settings(
    settings_body: dict[str, object] = Body(...),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update UI-specific configuration flags.
    Only proxy admins are allowed to modify these settings.
    """
    from litellm.proxy.proxy_server import (
        create_config_audit_log,
        prisma_client,
        proxy_config,
    )

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can update UI settings.")

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected. Please connect a database."},
        )

    conflicting_keys: Final = sorted(
        key
        for key, value in settings_body.items()
        if key in _DERIVED_UI_SETTINGS_FIELDS and value != _derived_ui_setting_value(key)
    )
    if conflicting_keys:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Setting(s) {conflicting_keys} are derived from the deployment environment "
                "and cannot be changed from the UI."
            ),
        )

    # Validate against the same effective class GET advertises, so
    # enterprise-registered fields are typed consistently on both sides.
    effective_cls: Final = _get_effective_ui_settings_class()
    try:
        settings: Final = effective_cls.model_validate(settings_body)
        domains: Final = domain_updates(settings_body)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=public_validation_errors(e.errors()))

    submitted_team_fields: Final = frozenset(settings.team_admin_editable_team_fields)
    unsupported_team_fields: Final = sorted(submitted_team_fields - SUPPORTED_TEAM_ADMIN_PERMISSIONS)
    if unsupported_team_fields:
        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    f"{TEAM_ADMIN_EDITABLE_TEAM_FIELDS_SETTING} does not support {unsupported_team_fields}. "
                    f"Supported fields: {sorted(SUPPORTED_TEAM_ADMIN_PERMISSIONS)}."
                )
            },
        )
    if TEAM_ADMIN_RAISE_MAX_BUDGET_PERMISSION in submitted_team_fields and "max_budget" not in submitted_team_fields:
        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    f"{TEAM_ADMIN_EDITABLE_TEAM_FIELDS_SETTING}: '{TEAM_ADMIN_RAISE_MAX_BUDGET_PERMISSION}' "
                    "requires 'max_budget' to be enabled as well."
                )
            },
        )

    # Only include fields the caller actually sent (not Pydantic defaults).
    settings_dict: Final = _json_settings(settings.model_dump(exclude_unset=True))

    # Enforce allowlist and drop anything unexpected
    incoming: Final = {k: v for k, v in settings_dict.items() if k in ALLOWED_UI_SETTINGS_FIELDS}
    proxy_config.reject_config_owned_writes(
        section_name="general_settings",
        changed_keys={
            k: v
            for k, v in incoming.items()
            if k in ("enable_moyai_ui", "artifacts_enabled", PUBLIC_HUB_CATALOGS_SETTING)
        },
    )

    if domains or incoming.get("artifacts_enabled") is True:
        from litellm.proxy.artifacts.service import load_artifact_settings
        from litellm.proxy.proxy_server import general_settings_view

        configured: Final = load_artifact_settings({**general_settings_view(), "artifacts_enabled": True})
        if configured is None:
            raise HTTPException(status_code=400, detail="Correct artifact_settings before enabling Artifacts.")
        if any(f"artifact_{field}" in domains for field in configured.viewer_domains.model_fields_set):
            raise HTTPException(status_code=409, detail="This artifact setting is managed by config.")

    async with prisma_client.tx() as transaction:
        await transaction.query_raw(CONFIG_PARAM_LOCK_SQL, "ui_settings")
        settings_table: Final = cast(  # cast-ok: generated JSON columns may already be decoded by Prisma
            "TableActions[_UiSettingsRow]", transaction.litellm_uisettings
        )
        row: Final = await settings_table.find_unique(where={"id": "ui_settings"})
        stored: Final = row.ui_settings if row is not None else None
        existing: Final = _UI_SETTINGS_OBJECT.validate_json(stored) if isinstance(stored, str) else dict(stored or {})
        ui_settings: Final = {**existing, **incoming, **domains}
        encoded: Final = json.dumps(ui_settings)
        await settings_table.upsert(
            where={"id": "ui_settings"},
            data={"create": {"id": "ui_settings", "ui_settings": encoded}, "update": {"ui_settings": encoded}},
        )
    await publish_config_change_for_object_type("litellm_uisettings")
    apply_runtime_general_settings_flags(ui_settings)

    # Invalidate + set DualCache so subsequent reads see the new values immediately
    from litellm.proxy.proxy_server import ui_settings_cache

    sanitized: Final = {k: v for k, v in ui_settings.items() if k in ALLOWED_UI_SETTINGS_FIELDS}
    await ui_settings_cache.async_set_cache(key=UI_SETTINGS_CACHE_KEY, value=sanitized, ttl=UI_SETTINGS_CACHE_TTL)

    asyncio.create_task(
        create_config_audit_log(
            param_name="ui_settings",
            action="updated",
            before_value=existing,
            after_value=ui_settings,
            user_api_key_dict=user_api_key_dict,
            table_name=LitellmTableNames.UI_SETTINGS_TABLE_NAME,
        )
    )

    return {
        "message": "UI settings updated successfully",
        "status": "success",
        "settings": ui_settings,
    }


@router.post(
    "/upload/logo",
    openapi_extra=route_category(RouteCategory.FILE_UPLOAD),
    tags=["UI Theme Settings"],
    dependencies=[Depends(user_api_key_auth)],
)
async def upload_logo(
    file: UploadFile = File(...),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Upload a custom logo for the admin UI.
    Accepts image files (PNG, JPG, JPEG, SVG) and stores them for use in the UI.
    """
    import os
    from pathlib import Path

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=403,
            detail="Only proxy admins can upload a UI logo.",
        )

    # Validate file type
    allowed_extensions: Final = {".png", ".jpg", ".jpeg", ".svg"}
    file_extension: Final = Path(file.filename or "").suffix.lower()

    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed types: {', '.join(allowed_extensions)}",
        )

    # Read bounded to one byte past the limit, so an oversized upload is never
    # fully buffered in memory before being rejected.
    max_logo_size_bytes: Final = 5 * 1024 * 1024
    file_content: Final = await file.read(max_logo_size_bytes + 1)
    if len(file_content) > max_logo_size_bytes:
        raise HTTPException(status_code=400, detail="File size too large. Maximum size is 5MB.")

    # Create uploads directory if it doesn't exist
    current_dir: Final = os.path.dirname(os.path.abspath(__file__))
    upload_dir: Final = os.path.join(current_dir, "..", "uploads")
    os.makedirs(upload_dir, exist_ok=True)

    # Generate unique filename
    from litellm._uuid import uuid

    unique_filename: Final = f"logo_{uuid.uuid4().hex}{file_extension}"
    file_path: Final = os.path.join(upload_dir, unique_filename)

    # Save the file
    with open(file_path, "wb") as buffer:
        buffer.write(file_content)

    return {
        "message": "Logo uploaded successfully",
        "status": "success",
        "file_path": file_path,
        "filename": unique_filename,
        "file_size": len(file_content),
    }


async def _ui_theme_image_uploads_enabled(prisma_client: object, config_settings: Mapping[str, object]) -> bool:
    if UI_THEME_IMAGE_UPLOADS_SETTING in config_settings:
        return config_settings[UI_THEME_IMAGE_UPLOADS_SETTING] is True
    return await ui_setting_from_primary(prisma_client, UI_THEME_IMAGE_UPLOADS_SETTING) is True


def _ui_theme_asset_upload_response(outcome: StoredThemeAsset | ThemeAssetRejection) -> UIThemeAssetUploadResponse:
    match outcome:
        case StoredThemeAsset():
            return UIThemeAssetUploadResponse(
                reference=outcome.reference, media_type=outcome.media_type, size_bytes=outcome.size_bytes
            )
        case ThemeAssetRejection.TOO_LARGE:
            raise HTTPException(
                status_code=400,
                detail={"error": f"Image is too large. Maximum size is {UI_THEME_ASSET_MAX_SIZE_BYTES // 1024} KB."},
            )
        case ThemeAssetRejection.NOT_AN_IMAGE:
            raise HTTPException(
                status_code=400,
                detail={"error": "File is not a supported image. Upload a PNG, JPEG, GIF, WEBP or ICO file."},
            )
        case ThemeAssetRejection.STORAGE_FAILED:
            raise HTTPException(
                status_code=502,
                detail={"error": "Could not store the image in the S3 logging bucket. Check the proxy logs."},
            )
        case ThemeAssetRejection.NOT_READABLE:
            raise HTTPException(
                status_code=502,
                detail={
                    "error": (
                        "The image was stored but could not be read back from the S3 logging bucket, so it was "
                        "not applied. Reads need 's3_region_name' set in 's3_callback_params' and credentials "
                        "that allow s3:GetObject."
                    )
                },
            )
        case _:
            assert_never(outcome)


@router.post(
    "/upload/ui_theme_asset",
    openapi_extra=route_category(RouteCategory.FILE_UPLOAD),
    tags=["UI Theme Settings"],
    dependencies=[Depends(user_api_key_auth)],
)
async def upload_ui_theme_asset(
    file: Annotated[UploadFile, File()],
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    store: Annotated[ThemeAssetStore | None, Depends(theme_asset_store)],
) -> UIThemeAssetUploadResponse:
    """
    Upload a logo or favicon image for the admin UI into the S3 bucket configured for logging.

    Returns a reference to save as logo_url, logo_url_dark or favicon_url through /update/ui_theme_settings.
    Requires the enable_ui_theme_image_uploads UI setting and the s3_v2 logging callback.
    """
    from litellm.proxy.proxy_server import prisma_client, proxy_config

    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Only proxy admins can upload UI theme images.")

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail={"error": "Database not connected. Please connect a database."},
        )

    if not await _ui_theme_image_uploads_enabled(prisma_client, proxy_config.settings):
        raise HTTPException(
            status_code=403,
            detail={
                "error": (
                    "UI theme image uploads are turned off. "
                    f"Turn on '{UI_THEME_IMAGE_UPLOADS_SETTING}' in the Admin UI settings to enable them."
                )
            },
        )

    if store is None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    "UI theme image uploads are stored in the S3 logging bucket, and S3 logging is not configured. "
                    "Add the 's3_v2' callback with 's3_callback_params' to enable them."
                )
            },
        )

    content: Final = await file.read(UI_THEME_ASSET_MAX_SIZE_BYTES + 1)
    return _ui_theme_asset_upload_response(await store.save(content))
