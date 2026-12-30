import hashlib
import operator
from collections.abc import Mapping
from datetime import datetime
from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,  # noqa: TID251  # moved UserAPIKeyAuth fields and the Span alias are typed Any
    Final,
    Literal,
    TypeAlias,
)

from pydantic import ConfigDict, Field, PrivateAttr, TypeAdapter, model_validator
from typing_extensions import TypeIs  # noqa: TID251  # narrows the before-validator input without copying it

from litellm.constants import (
    JWT_SESSION_KEY_HASHED_USER_ID_PREFIX,
    JWT_SESSION_KEY_MAX_USER_ID_BYTES,
    JWT_SESSION_KEY_PREFIX,
)
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.models.team import Member
from litellm.models.verification_token import LiteLLM_VerificationToken
from litellm.types.agents import AgentCaller, AgentResponse
from litellm.types.integrations.custom_logger_v2 import BudgetPlan
from litellm.types.proxy.agent_identity import ManagedAgentContext
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.carried_budget_state import (
    CommittedBudgetSpend,
    OrgBudgetSnapshot,
    TeamBudgetSnapshot,
    UserBudgetSnapshot,
)
from litellm.types.router import AllowedModelRegion
from litellm.types.semantic_cache import SemanticCacheParams

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    Span: TypeAlias = _Span
else:
    Span: TypeAlias = Any


_BILLING_FIELDS_ADAPTER: Final = TypeAdapter(Mapping[str, object])


def is_jwt(token: str | None) -> bool:
    if token is None:
        return False
    parts: Final = token.split(".")
    return len(parts) == 3


def jwt_session_key(user_id: object) -> str | None:
    """The daily rollups index this key next to the user id, so an id near Postgres's index row limit is hashed.

    An id already spelled like a hashed one is hashed too, so it never shares the longer id's key.
    """
    if not isinstance(user_id, str) or not user_id:
        return None
    raw_user_id: Final = user_id.encode("utf-8", "surrogatepass")
    if len(raw_user_id) > JWT_SESSION_KEY_MAX_USER_ID_BYTES or user_id.startswith(
        JWT_SESSION_KEY_HASHED_USER_ID_PREFIX
    ):
        hashed_user_id: Final = hashlib.sha256(raw_user_id).hexdigest()
        return f"{JWT_SESSION_KEY_PREFIX}-{JWT_SESSION_KEY_HASHED_USER_ID_PREFIX}{hashed_user_id}"
    return f"{JWT_SESSION_KEY_PREFIX}-{user_id}"


def is_own_jwt_session_key(api_key: object, user_id: object) -> bool:
    return api_key is not None and api_key == jwt_session_key(user_id)


def hash_token(token: str) -> str:
    # Hash the string using SHA-256
    hashed_token: Final = hashlib.sha256(token.encode()).hexdigest()

    return hashed_token


_UntypedDict: TypeAlias = dict[Any, Any]


def _is_str_keyed_dict(value: object) -> TypeIs[dict[str, object]]:  # guard-ok: pydantic input and JSON keys are str
    return isinstance(value, dict)


class LiteLLM_VerificationTokenView(LiteLLM_VerificationToken):
    """
    Combined view of litellm verification token + litellm team table (select values)
    """

    team_spend: float | None = None
    team_alias: str | None = None
    team_tpm_limit: int | None = None
    team_rpm_limit: int | None = None
    team_tpd_limit: int | None = None
    team_max_budget: float | None = None
    team_soft_budget: float | None = None
    team_model_max_budget: dict[str, object] | None = None
    team_models: list[Any] = []
    team_blocked: bool = False
    soft_budget: float | None = None
    team_model_aliases: _UntypedDict | None = None
    team_member: Member | None = None
    team_metadata: _UntypedDict | None = None
    team_object_permission_id: str | None = None

    # Team Member Specific Params
    team_member_spend: float | None = None
    team_member_tpm_limit: int | None = None
    team_member_rpm_limit: int | None = None

    # End User Params
    end_user_id: str | None = None
    end_user_tpm_limit: int | None = None
    end_user_rpm_limit: int | None = None
    end_user_tpd_limit: int | None = None
    end_user_max_budget: float | None = None
    end_user_model_max_budget: _UntypedDict | None = None
    end_user_model_tpm_limit: Mapping[str, int] | None = None
    end_user_model_rpm_limit: Mapping[str, int] | None = None
    customer_hierarchy: CustomerHierarchyAuth | None = None

    # Organization Params
    organization_alias: str | None = None
    organization_max_budget: float | None = None
    organization_tpm_limit: int | None = None
    organization_rpm_limit: int | None = None
    organization_metadata: _UntypedDict | None = None

    # Project Params
    project_alias: str | None = None
    project_metadata: _UntypedDict | None = None

    # Time stamps
    last_refreshed_at: float | None = None  # last time joint view was pulled from db

    def __init__(self, **kwargs: object) -> None:
        # Handle litellm_budget_table_* keys (budget table overrides when key value is None or empty)
        for key, value in list(kwargs.items()):
            if key.startswith("litellm_budget_table_") and value is not None:
                # Extract the corresponding attribute name
                attr_name = key.replace("litellm_budget_table_", "")
                # Use key's value from kwargs (from DB view), not class default
                current = kwargs.get(attr_name)
                if current is None:
                    current = getattr(self, attr_name, None)
                # Apply budget value when key has no value, or for model_max_budget when key has empty dict
                should_apply = current is None or (
                    attr_name == "model_max_budget" and _is_str_keyed_dict(current) and len(current) == 0
                )
                if should_apply:
                    kwargs[attr_name] = value
            if key == "end_user_id" and value is not None and isinstance(value, int):
                kwargs[key] = str(value)

        if kwargs.get("organization_id") is not None:
            kwargs["org_id"] = kwargs.pop("organization_id")
        # Initialize the superclass
        super().__init__(**kwargs)  # pyright: ignore[reportArgumentType, reportUnknownMemberType]  # pydantic validates raw values


class UserAPIKeyAuth(LiteLLM_VerificationTokenView):  # the expected response object for user api key auth
    """
    Return the row in the db
    """

    api_key: str | None = None
    agent_binding_revision: str | None = Field(default=None, exclude_if=partial(operator.is_, None))
    _access_group_rule_grants: frozenset[str] = PrivateAttr(default=frozenset())
    _dashboard_session_origin: "UserAPIKeyAuth | None" = PrivateAttr(default=None)
    _dashboard_session_billing_team_id: str | None = PrivateAttr(default=None)
    _dashboard_session_model: str | None = PrivateAttr(default=None)
    _catalog_key_permission: LiteLLM_ObjectPermissionTable | None = PrivateAttr(default=None)
    _catalog_key_agent_changed: bool = PrivateAttr(default=False)

    # An absent user on a service key must stay absent, even after repeated header mappings.
    _user_before_attribution: tuple[str | None] | None = PrivateAttr(default=None)

    def apply_user_attribution(self, user_id: str) -> None:
        if self._user_before_attribution is None:
            self._user_before_attribution = (self.user_id,)
        self.user_id = user_id

    @property
    def authenticated_user_id(self) -> str | None:
        return self._user_before_attribution[0] if self._user_before_attribution is not None else self.user_id

    def attach_catalog_key(self, key: "UserAPIKeyAuth") -> None:
        self.object_permission_id = key.object_permission_id
        self.object_permission = key.object_permission
        self._catalog_key_permission = key.object_permission
        self._catalog_key_agent_changed = key.agent_id != self.agent_id

    @property
    def catalog_key_agent_changed(self) -> bool:
        return self._catalog_key_agent_changed

    def take_catalog_key_permission(self) -> "UserAPIKeyAuth":
        if not self.requires_fresh_policy:
            return self
        permission: Final = self._catalog_key_permission
        self._catalog_key_permission = None
        return self.model_copy(update={"object_permission": permission})

    @property
    def dashboard_session_origin(self) -> "UserAPIKeyAuth | None":
        return self._dashboard_session_origin

    @property
    def dashboard_session_billing_team_id(self) -> str | None:
        return self._dashboard_session_billing_team_id

    @property
    def dashboard_session_model(self) -> str | None:
        return self._dashboard_session_model

    def bind_dashboard_session(self, origin: "UserAPIKeyAuth", *, model: str | None = None) -> None:
        self._dashboard_session_origin = origin
        self._dashboard_session_billing_team_id = self.team_id
        self._dashboard_session_model = model

    def dashboard_model_access_auth(self) -> "UserAPIKeyAuth":
        if self._dashboard_session_origin is None:
            return self
        origin: Final = self._dashboard_session_origin
        fields: Final = frozenset(
            name
            for name in UserAPIKeyAuth.model_fields
            if name.startswith(("team_", "organization_")) or name == "org_id"
        )
        values: Final = _BILLING_FIELDS_ADAPTER.validate_python(origin.model_dump(include=set(fields)))
        return self.model_copy(update=values)

    _role_permissions: frozenset[str] = PrivateAttr(default=frozenset())

    @property
    def role_permissions(self) -> frozenset[str]:
        """What the caller's roles grant on this request's endpoint. Never serialized."""
        return self._role_permissions

    def with_role_permissions(self, granted: frozenset[str]) -> "UserAPIKeyAuth":
        permitted: Final = self.model_copy()
        permitted._role_permissions = granted
        return permitted

    _customer_model_scopes: tuple[tuple[str, ...], ...] = PrivateAttr(default=())

    @property
    def customer_model_scopes(self) -> tuple[tuple[str, ...], ...]:
        return self._customer_model_scopes

    def with_customer_model_scopes(self, scopes: tuple[tuple[str, ...], ...]) -> "UserAPIKeyAuth":
        scoped: Final = self.model_copy()
        scoped._customer_model_scopes = scopes
        return scoped

    _object_model_scopes: tuple[tuple[str, ...], ...] = PrivateAttr(default=())
    _client_model: str | None = PrivateAttr(default=None)

    def apply_object_model_scopes(self, scopes: tuple[tuple[str, ...], ...]) -> None:
        self._object_model_scopes = scopes

    @property
    def client_model(self) -> str | None:
        """The model name the client sent, before any alias rewrote it. Never serialized."""
        return self._client_model

    def with_client_model(self, model: str) -> "UserAPIKeyAuth":
        sent: Final = self.model_copy()
        sent._client_model = model
        return sent

    @property
    def model_scopes(self) -> tuple[tuple[str, ...], ...]:
        """Every model list besides the key's and team's that the request is held to, each on its own, which routing
        reads to keep a list granting a model only through access groups to those groups' deployments. Never
        serialized."""
        hierarchy: Final = self.customer_hierarchy.scopes if self.customer_hierarchy is not None else ()
        return (
            *self._object_model_scopes,
            *self._customer_model_scopes,
            *(scope.allowed_models for scope in hierarchy if scope.allowed_models),
        )

    @property
    def access_group_rule_grants(self) -> frozenset[str]:
        return self._access_group_rule_grants

    def apply_access_group_rule_grants(self, grants: tuple[str, ...]) -> None:
        if grants:
            self._access_group_rule_grants = frozenset(grants)
            self.access_group_ids = list(dict.fromkeys((*(self.access_group_ids or ()), *grants)))

    user_role: LitellmUserRoles | None = None
    allowed_model_region: AllowedModelRegion | None = None
    parent_otel_span: Span | None = None
    rpm_limit_per_model: dict[str, int] | None = None
    tpm_limit_per_model: dict[str, int] | None = None
    user_tpm_limit: int | None = None
    user_rpm_limit: int | None = None
    user_max_parallel_requests: int | None = Field(default=None, exclude=True)
    user_email: str | None = None
    user_spend: float | None = None
    user_max_budget: float | None = None
    # Values stay `object` rather than BudgetConfig: this is the raw JSON column,
    # and validating it here would make one malformed row fail auth outright.
    # resolve_model_budget validates the single entry a request actually needs.
    user_model_max_budget: Mapping[str, object] | None = None
    team_member_model_max_budget: Mapping[str, object] | None = Field(default=None, exclude=True)
    organization_model_max_budgets: Mapping[str, Mapping[str, object]] | None = Field(default=None, exclude=True)
    project_model_max_budgets: Mapping[str, Mapping[str, object]] | None = Field(default=None, exclude=True)
    tag_model_max_budgets: Mapping[str, Mapping[str, object]] | None = Field(default=None, exclude=True)
    request_route: str | None = None
    is_session_token: bool = False
    # Server-only marker set exclusively by the MCP gateway admission path
    # (reload_admitted_user) for a keyless user-subject admitted via a gateway DCR session
    # bearer or bridge envelope. Not a DB column and never populated from caller-controlled key
    # metadata or JWT claims, so it cannot be forged to gain the team-inherited MCP grant union
    # or to escape the caller-Authorization egress scrub. exclude=True keeps it out of serialization.
    mcp_admitted_user_subject: bool = Field(default=False, exclude=True)
    requires_fresh_policy: bool = Field(default=False, exclude=True)
    mcp_explicit_grants_only: bool = Field(default=False, exclude=True)
    # One MCP grant source of this caller under mcp_user_permissions_mode: additive. None resolves normally.
    mcp_grant_source: Literal["team", "user"] | None = Field(default=None, exclude=True)
    # team_id -> that team's mcp_rpm_limit map, for a keyless admitted subject that reaches MCP
    # servers through several teams at once and therefore has no single team_id for the limiter to
    # key off. Server-only and stripped from validated input for the same reason as the marker
    # above: a forged entry would let a caller pick which team's rpm bucket it is charged against.
    mcp_source_team_rpm_limits: dict[str, dict[str, int]] | None = Field(default=None, exclude=True)
    # The single MCP server_id a gateway session bearer was scoped to at authorize time (RFC 8707
    # resource), or None for an aggregate-scope session. A RESTRICTION intersected against the live
    # grant resolution, never a grant. Server-only, set exclusively by the MCP gateway admission
    # path via post-construction assignment and stripped from validated input like the markers
    # above; a forged value could at most narrow, but the stripping keeps the field's provenance
    # single-owner so its meaning stays trustworthy.
    mcp_session_resource_server_ids: tuple[str, ...] | None = Field(default=None, exclude=True)
    # Set only by MCP admission when a legacy delegate_auth_to_upstream caller's Authorization is the
    # upstream token rather than a LiteLLM credential, so egress forwards it. Stripped from validated
    # input like the markers above: a forged value would forward a LiteLLM credential upstream.
    mcp_forwards_caller_authorization: bool = Field(default=False, exclude=True)
    mcp_passthrough_team_id: str | None = Field(default=None, exclude=True, repr=False)
    mcp_authorization_is_admission_credential: bool = Field(default=False, exclude=True)
    mcp_toolset_id: str | None = Field(default=None, exclude=True)
    authenticated_by_custom_auth: bool = Field(default=False, exclude=True)
    impersonated_by: str | None = Field(default=None, exclude=True)
    via_oauth2_introspection: bool = Field(default=False, exclude=True)
    via_trusted_header: bool = Field(default=False, exclude=True)
    via_virtual_key: bool = Field(
        default=False,
        exclude=True,
        description=(
            "Server-only marker set exclusively by the DB virtual-key and master-key auth paths via "
            "post-construction assignment. Stripped from validated input so custom auth handlers, JWT "
            "claims, or key metadata cannot forge it. Gates overwrite_user_with_key_hash stamping: only "
            "a credential the proxy itself validated as a key may be forwarded as the provider-facing "
            "user id."
        ),
    )
    invoked_agent_id: str | None = Field(default=None, exclude=True)
    invoked_agent_policy: AgentResponse | None = Field(default=None, exclude=True)
    agent_invocation_cost: float | None = Field(default=None, exclude=True)
    billing_agent_policy: AgentResponse | None = Field(default=None, exclude=True)
    _managed_delegation_verified: bool = PrivateAttr(default=False)
    managed_agent_policy: AgentResponse | None = Field(default=None, exclude=True)
    jwt_agent_id: str | None = Field(default=None, exclude=True)
    managed_agent_context: ManagedAgentContext | None = Field(default=None, exclude=True)
    agent_caller: AgentCaller | None = Field(
        default=None,
        exclude=True,
        description=(
            "Set per request from the x-litellm-user-id / x-litellm-team-id headers an agent echoes back on "
            "calls made with its own key. Every check treats it as a ceiling, so a forged value can only "
            "narrow the agent's access."
        ),
    )
    customer_hierarchy_started_at: datetime | None = Field(default=None, exclude=True)
    team_created_at: datetime | None = Field(default=None, exclude=True)
    budget_reservation: dict[str, object] | None = Field(default=None, exclude=True)
    budget_plan: BudgetPlan | None = Field(default=None, exclude=True)
    team_budget_snapshot: TeamBudgetSnapshot | None = Field(default=None, exclude=True)
    user_budget_snapshot: UserBudgetSnapshot | None = Field(default=None, exclude=True)
    org_budget_snapshot: OrgBudgetSnapshot | None = Field(default=None, exclude=True)
    committed_budget_spend: CommittedBudgetSpend | None = Field(default=None, exclude=True, repr=False)
    matched_model_access_groups: list[str] | None = Field(default=None, exclude=True)
    budget_throttle_pct: float | None = Field(default=None, exclude=True)
    user_semantic_cache_params: SemanticCacheParams | None = Field(default=None, exclude=True)
    user: object | None = None  # Expanded user object when expand=user is used
    created_by_user: object | None = None  # Expanded created_by user when expand=user is used
    end_user_object_permission: LiteLLM_ObjectPermissionTable | None = None
    # Team object_permission preloaded in auth (e.g. get_team_object) to avoid
    # per-request object_permission fetches in downstream checks (vector stores, etc.)
    team_object_permission: LiteLLM_ObjectPermissionTable | None = None
    # Decoded upstream IdP claims (groups, roles, etc.) propagated by JWT auth machinery
    # and forwarded into outbound tokens by guardrails such as MCPJWTSigner.
    jwt_claims: _UntypedDict | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def apply_user_semantic_cache_params(self, params: SemanticCacheParams | None) -> None:
        self.user_semantic_cache_params = params

    @model_validator(mode="before")
    @classmethod
    def check_api_key(cls, values: object) -> object:
        # If values is already an instance (not a dict), return it as-is
        if not _is_str_keyed_dict(values):
            return values
        # mcp_admitted_user_subject is a server-only marker, set ONLY by the MCP gateway admission
        # path via post-construction assignment. Strip it from any validated input (constructor
        # kwargs, model_validate, a JWT/key claim splat) so it can never be forged from caller data.
        values.pop("mcp_admitted_user_subject", None)
        values.pop("requires_fresh_policy", None)
        values.pop("customer_hierarchy_started_at", None)
        values.pop("team_created_at", None)
        values.pop("mcp_explicit_grants_only", None)
        values.pop("mcp_grant_source", None)
        values.pop("mcp_source_team_rpm_limits", None)
        values.pop("mcp_session_resource_server_ids", None)
        values.pop("mcp_forwards_caller_authorization", None)
        values.pop("mcp_passthrough_team_id", None)
        values.pop("mcp_authorization_is_admission_credential", None)
        values.pop("mcp_toolset_id", None)
        values.pop("via_oauth2_introspection", None)
        values.pop("via_trusted_header", None)
        values.pop("via_virtual_key", None)
        values.pop("authenticated_by_custom_auth", None)
        values.pop("impersonated_by", None)
        values.pop("agent_caller", None)
        values.pop("jwt_agent_id", None)
        values.pop("managed_agent_context", None)
        values.pop("managed_agent_policy", None)
        values.pop("invoked_agent_id", None)
        values.pop("invoked_agent_policy", None)
        values.pop("agent_invocation_cost", None)
        values.pop("billing_agent_policy", None)
        api_key: Final = values.get("api_key")
        if is_own_jwt_session_key(api_key, values.get("user_id")):
            values.update({"token": api_key})
        elif api_key is not None:
            values.update({"token": cls._safe_hash_litellm_api_key(api_key)})  # pyright: ignore[reportArgumentType]  # non-str fails in the hasher
            if isinstance(api_key, str):
                values.update({"api_key": cls._safe_hash_litellm_api_key(api_key)})
        return values

    @classmethod
    def _safe_hash_litellm_api_key(cls, api_key: str) -> str:
        """
        Helper to ensure all logged keys are hashed
        Covers:
        1. Regular API keys from LiteLLM DB
        2. JWT tokens used for connecting to LiteLLM API
        """
        normalized = api_key
        if normalized[:7].lower() == "bearer ":
            normalized = normalized[7:]
        if normalized.startswith("sk-"):
            return hash_token(normalized)
        if is_jwt(token=normalized):
            return f"hashed-jwt-{hash_token(token=normalized)}"
        return normalized

    @classmethod
    def get_litellm_internal_health_check_user_api_key_auth(cls) -> "UserAPIKeyAuth":
        """
        Returns a `UserAPIKeyAuth` object for the litellm internal health check service account.

        This is used to track number of requests/spend for health check calls.
        """
        from litellm.constants import LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME

        return cls(
            api_key=LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME,
            team_id=LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME,
            key_alias=LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME,
            team_alias=LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME,
        )

    @classmethod
    def get_litellm_internal_jobs_user_api_key_auth(cls) -> "UserAPIKeyAuth":
        """
        Returns a `UserAPIKeyAuth` object for internal LiteLLM jobs like key rotation.

        This is used to track actions performed by automated system jobs.
        """
        from litellm.constants import LITELLM_INTERNAL_JOBS_SERVICE_ACCOUNT_NAME

        return cls(
            api_key=LITELLM_INTERNAL_JOBS_SERVICE_ACCOUNT_NAME,
            team_id="system",
            key_alias=LITELLM_INTERNAL_JOBS_SERVICE_ACCOUNT_NAME,
            team_alias="system",
            user_id="system",
            user_role=LitellmUserRoles.PROXY_ADMIN,
        )

    @property
    def is_team_service_account(self) -> bool:
        return (
            self.user_id is None
            and self.team_id is not None
            and bool(self.metadata)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # untyped base field
            and self.metadata.get("service_account_id") is not None  # pyright: ignore[reportUnknownMemberType]  # untyped base field
        )


class MCPUnsignedCaller(UserAPIKeyAuth):
    """An MCP request admitted without a LiteLLM sign-in. Every such admission must return this type."""


COMMITTED_BUDGET_SPEND_PARAM: Final = "committed_budget_spend"


def committed_budget_spend_of_row(
    metadata: Mapping[str, object], litellm_params: Mapping[str, object]
) -> CommittedBudgetSpend | None:
    auth: Final = metadata.get("user_api_key_auth")
    if isinstance(auth, UserAPIKeyAuth) and auth.committed_budget_spend is not None:
        return auth.committed_budget_spend
    if "user_api_key_auth" in metadata:
        return CommittedBudgetSpend()
    carried: Final = litellm_params.get(COMMITTED_BUDGET_SPEND_PARAM)
    return carried if isinstance(carried, CommittedBudgetSpend) else None


def user_api_key_has_admin_view(user_api_key_dict: UserAPIKeyAuth) -> bool:
    """Return True if the caller's role grants unscoped read access to all
    tenant resources (managed files, batches, vector stores, spend rows, etc).

    Lives on _types.py so leaf modules (e.g. litellm.llms.base_llm.managed_resources)
    can use it without pulling in litellm.proxy.utils via management_endpoints.
    """
    return user_api_key_dict.user_role in (
        LitellmUserRoles.PROXY_ADMIN,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    )
