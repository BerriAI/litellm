from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
from json import dumps
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from litellm.models.budget import BudgetLimits, active_rollover_credit
from litellm.proxy.db.connected_apps import ConnectedAppPolicyUnavailable

if TYPE_CHECKING:
    from collections.abc import Sequence

    from prisma.models import LiteLLM_ProxyModelTable

    from litellm.proxy.db.prisma_client import PrismaTransaction


class ConnectedLimits(BaseModel):
    model_config = ConfigDict(frozen=True)

    models: tuple[str, ...] = ()
    spend: float = 0
    max_budget: float | None = None
    budget_duration: str | None = None
    rollover_max_budget: float | None = None
    rollover_credit: float | None = None
    temp_budget_increase: float | None = None
    temp_budget_expiry: datetime | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    tpd_limit: int | None = None
    budget_limits: BudgetLimits | None = None
    model_max_budget: Mapping[str, object] | None = None
    model_spend: Mapping[str, float] | None = None
    max_parallel_requests: int | None = None
    policies: tuple[str, ...] = ()
    metadata: Mapping[str, object] | None = Field(default=None, repr=False)

    @field_validator("models", mode="before")
    @classmethod
    def normalize_missing_models(cls, value: object) -> object:
        return () if value is None else value

    def effective_max_budget(self, now: datetime) -> float | None:
        if self.max_budget is None:
            return None
        credit: Final = active_rollover_credit(
            self.max_budget, self.rollover_max_budget, self.budget_duration, self.rollover_credit
        )
        expiry: Final = self.temp_budget_expiry
        increase: Final = (
            (self.temp_budget_increase or 0.0)
            if expiry is not None and (expiry if expiry.tzinfo else expiry.replace(tzinfo=timezone.utc)) > now
            else 0.0
        )
        return self.max_budget + (credit or 0.0) + increase


class ConnectedModelPolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_id: str
    team_id: str | None
    organization_id: str | None
    user: ConnectedLimits
    team: ConnectedLimits | None
    member: ConnectedLimits | None
    organization: ConnectedLimits | None
    aliases: Mapping[str, str]
    access_group_models: tuple[str, ...] = ()
    object_permission_models: tuple[tuple[str, ...], ...] = ()
    registry_generation: str = Field(repr=False)


@dataclass(frozen=True, slots=True)
class ConnectedRegistryRows:
    database_generation: str
    models: "Sequence[LiteLLM_ProxyModelTable]" = field(repr=False)
    credentials: "Sequence[Mapping[str, object]]" = field(repr=False)
    router_settings: object = field(repr=False)


def registry_input_digest(value: object) -> str:
    return sha256(dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def registry_generation(database_generation: str, startup_config_digest: str) -> str:
    return registry_input_digest((database_generation, startup_config_digest))


_REGISTRY_GENERATION: Final = """
    SELECT encode(sha256(convert_to(jsonb_build_array(
        (SELECT jsonb_agg(to_jsonb(m) ORDER BY m.model_id) FROM "LiteLLM_ProxyModelTable" m),
        (SELECT jsonb_agg(to_jsonb(c) ORDER BY c.credential_name) FROM "LiteLLM_CredentialsTable" c),
        (SELECT jsonb_agg(jsonb_build_array(param_name, param_value) ORDER BY param_name)
         FROM "LiteLLM_Config" WHERE param_name IN ('router_settings', 'model_list', 'environment_variables')),
        (SELECT jsonb_agg(jsonb_build_array(config_type, config_value) ORDER BY config_type)
         FROM "LiteLLM_ConfigOverrides")
    )::text, 'UTF8')), 'hex') AS generation
"""


async def read_registry_generation(tx: "PrismaTransaction") -> str:
    row: Final = await tx.query_first(_REGISTRY_GENERATION)
    generation: Final = row.get("generation") if row else None
    if not isinstance(generation, str):
        raise ConnectedAppPolicyUnavailable("No authoritative model registry generation")
    return generation


async def read_registry_rows(tx: "PrismaTransaction") -> ConnectedRegistryRows:
    generation: Final = await read_registry_generation(tx)
    models: Final = await tx.litellm_proxymodeltable.find_many()
    credentials: Final = await tx.query_raw(
        """SELECT credential_name, display_name, credential_values, COALESCE(credential_info, '{}'::jsonb)
                  AS credential_info FROM "LiteLLM_CredentialsTable" ORDER BY credential_name"""
    )
    settings: Final = await tx.query_first(
        """SELECT param_value FROM "LiteLLM_Config" WHERE param_name = 'router_settings'"""
    )
    return ConnectedRegistryRows(
        generation, tuple(models), tuple(credentials), settings["param_value"] if settings else None
    )


async def read_model_policy(tx: "PrismaTransaction", *, user_id: str, team_id: str | None) -> ConnectedModelPolicy:
    row: Final = await tx.query_first(
        """SELECT u.user_id, t.team_id, o.organization_id,
                  (to_jsonb(u) - ARRAY['password', 'user_email', 'sso_user_id', 'metadata'])
                      || jsonb_build_object('metadata', jsonb_build_object(
                          'cache_params', to_jsonb(u)->'metadata'->'cache_params')) AS "user",
                  to_jsonb(t) - 'members_with_roles' AS team,
                  CASE WHEN tm.user_id IS NOT NULL OR default_b.budget_id IS NOT NULL THEN
                      COALESCE(to_jsonb(b), '{}'::jsonb) || jsonb_build_object(
                          'spend', COALESCE(tm.spend, 0),
                          'models', b.allowed_models,
                          'model_max_budget', COALESCE(NULLIF(to_jsonb(b)->'model_max_budget', '{}'::jsonb),
                                                      to_jsonb(default_b)->'model_max_budget'),
                          'rollover_credit', to_jsonb(tm)->'rollover_credit',
                          'max_budget', COALESCE(b.max_budget, default_b.max_budget))
                  END AS member,
                  CASE WHEN o.organization_id IS NOT NULL THEN
                      to_jsonb(ob) || jsonb_build_object('spend', o.spend, 'model_spend', o.model_spend, 'models', o.models)
                  END AS organization,
                  COALESCE(a.aliases, '{}'::jsonb) AS aliases,
                  to_jsonb(ARRAY(
                      SELECT DISTINCT unnest(ag.access_model_names) FROM "LiteLLM_AccessGroupTable" ag
                      WHERE ag.access_group_id = ANY(t.access_group_ids) OR t.team_id = ANY(ag.assigned_team_ids)
                  )) AS access_group_models,
                  COALESCE((
                      SELECT jsonb_agg(op.models) FROM "LiteLLM_ObjectPermissionTable" op
                      WHERE op.object_permission_id IN (
                          u.object_permission_id, t.object_permission_id, o.object_permission_id)
                        AND cardinality(op.models) > 0
                  ), '[]'::jsonb) AS object_permission_models
           FROM "LiteLLM_UserTable" u
           LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id = $2
           LEFT JOIN "LiteLLM_TeamMembership" tm ON tm.team_id = t.team_id AND tm.user_id = u.user_id
           LEFT JOIN "LiteLLM_BudgetTable" b ON b.budget_id = tm.budget_id
           LEFT JOIN "LiteLLM_BudgetTable" default_b ON default_b.budget_id = t.metadata->>'team_member_budget_id'
           LEFT JOIN "LiteLLM_OrganizationTable" o ON o.organization_id = COALESCE(t.organization_id, u.organization_id)
           LEFT JOIN "LiteLLM_BudgetTable" ob ON ob.budget_id = o.budget_id
           LEFT JOIN "LiteLLM_ModelTable" a ON a.id = t.model_id
           WHERE u.user_id = $1 AND ($2::text IS NULL OR t.team_id = $2)
             AND (tm.budget_id IS NULL OR b.budget_id IS NOT NULL)
             AND (t.metadata->>'team_member_budget_id' IS NULL OR default_b.budget_id IS NOT NULL)
             AND (COALESCE(t.organization_id, u.organization_id) IS NULL OR ob.budget_id IS NOT NULL)
             AND (t.model_id IS NULL OR a.id IS NOT NULL)
             AND NOT EXISTS (
                 SELECT 1
                 FROM unnest(ARRAY[u.object_permission_id, t.object_permission_id, o.object_permission_id]) permission(id)
                 WHERE permission.id IS NOT NULL AND NOT EXISTS (
                     SELECT 1 FROM "LiteLLM_ObjectPermissionTable" op WHERE op.object_permission_id = permission.id
                 )
             )
             AND NOT EXISTS (
                 SELECT 1 FROM unnest(t.access_group_ids) group_ref(id) WHERE NOT EXISTS (
                     SELECT 1 FROM "LiteLLM_AccessGroupTable" ag WHERE ag.access_group_id = group_ref.id
                 )
             )""",
        user_id,
        team_id,
    )
    if row is None:
        raise ConnectedAppPolicyUnavailable("Incomplete primary connected model policy")
    generation: Final = await read_registry_generation(tx)
    try:
        return ConnectedModelPolicy.model_validate({**row, "registry_generation": generation})
    except ValidationError as exc:
        raise ConnectedAppPolicyUnavailable("Invalid primary connected model policy") from exc
