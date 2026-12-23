"""How an entity is named on an applied budget: its type, and its table's primary key."""

from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

from typing_extensions import LiteralString

EntityType: TypeAlias = Literal[
    "key",
    "user",
    "team",
    "team_member",
    "organization",
    "organization_member",
    "project",
    "tag",
    "model_access_group",
    "end_user",
    "agent",
    "customer_org",
    "customer_team",
    "customer_member",
    "app",
    "app_customer_org",
    "app_customer_member",
    "app_group",
    "app_group_customer_org",
]

MOVE_KEY_BUDGETS_SQL: Final[LiteralString] = """
WITH own_rule AS (
    UPDATE "LiteLLM_BudgetTable" SET budget_id = 'applied-own:key:' || $2::text
    WHERE budget_id = 'applied-own:key:' || $1::text
), window_rules AS (
    UPDATE "LiteLLM_BudgetTable"
    SET budget_id = 'applied-window:key:' || $2::text || substr(budget_id, length('applied-window:key:' || $1::text) + 1)
    WHERE starts_with(budget_id, 'applied-window:key:' || $1::text || ':')
)
UPDATE "LiteLLM_AppliedBudget"
SET entity_id = $2::text,
    id = CASE WHEN id = 'legacy-link:key:' || $1::text THEN 'legacy-link:key:' || $2::text ELSE id END,
    budget_id = CASE
        WHEN budget_id = 'applied-own:key:' || $1::text THEN 'applied-own:key:' || $2::text
        WHEN starts_with(budget_id, 'applied-window:key:' || $1::text || ':')
            THEN 'applied-window:key:' || $2::text || substr(budget_id, length('applied-window:key:' || $1::text) + 1)
        ELSE budget_id
    END
WHERE entity_type = 'key' AND entity_id = $1::text
"""


def compound_entity_id(first: str, second: str) -> str:
    """The id of an entity whose primary key has two columns. The length keeps ids that contain a separator
    apart, and SQL builds the same text with ``length(a) || ':' || a || ':' || b``."""
    return f"{len(first)}:{first}:{second}"


@dataclass(frozen=True, slots=True)
class OwnLimits:
    """The entity row holds its own limits, which are copied to a budget rule only that entity uses."""

    rule_columns: tuple[LiteralString, ...]
    progress_columns: tuple[LiteralString, ...]
    limited: LiteralString


@dataclass(frozen=True, slots=True)
class LinkedBudget:
    """The entity row points at a shared budget rule, which the applied budget points at too. A row with an
    ``override`` column points at that rule instead until ``override_expires_at`` passes, so a raised limit is the
    only one checked while it lasts, and the spend stays on the one applied budget when the link moves."""

    column: LiteralString
    override: LiteralString | None = None
    override_expires_at: LiteralString | None = None


@dataclass(frozen=True, slots=True)
class OwnOrLinked:
    """The entity row holds limits and may also point at a shared budget rule. With a limit of its own it gets a
    rule only it uses, which holds every value in effect for it, and no applied budget for the shared rule. Without
    one its applied budget points at the shared rule. ``effective`` is one SQL value per rule column of ``own``,
    over the entity row ``e`` and the shared rule ``shared``."""

    own: OwnLimits
    column: LiteralString
    effective: tuple[LiteralString, ...]


@dataclass(frozen=True, slots=True)
class EntitySpec:
    """``entity_id`` and ``limited`` are SQL over the entity row, with ``{a}`` standing for its alias."""

    entity_type: EntityType
    table: LiteralString
    keys: tuple[LiteralString, ...]
    entity_id: LiteralString
    limits: OwnLimits | LinkedBudget | OwnOrLinked
    has_total_spend: bool = True
    total_spend_starts_at_spend: bool = False
    spend_stays_on_row: bool = False
    has_windows: bool = False
    compound: tuple[LiteralString, LiteralString] | None = None


USER: Final = EntitySpec(
    entity_type="user",
    table='"LiteLLM_UserTable"',
    keys=("user_id",),
    entity_id="{a}.user_id",
    limits=OwnLimits(
        rule_columns=(
            "max_budget",
            "rollover_max_budget",
            "budget_duration",
            "tpm_limit",
            "rpm_limit",
            "max_parallel_requests",
            "model_max_budget",
        ),
        progress_columns=("budget_reset_at", "rollover_credit"),
        limited=(
            "{a}.max_budget IS NOT NULL OR {a}.budget_duration IS NOT NULL OR {a}.tpm_limit IS NOT NULL"
            " OR {a}.rpm_limit IS NOT NULL OR {a}.max_parallel_requests IS NOT NULL"
            " OR COALESCE({a}.model_max_budget, '{{}}') <> '{{}}'"
        ),
    ),
    has_windows=True,
)

TEAM: Final = EntitySpec(
    entity_type="team",
    table='"LiteLLM_TeamTable"',
    keys=("team_id",),
    entity_id="{a}.team_id",
    limits=OwnLimits(
        rule_columns=(
            "max_budget",
            "soft_budget",
            "budget_duration",
            "tpm_limit",
            "rpm_limit",
            "tpd_limit",
            "max_parallel_requests",
            "model_max_budget",
        ),
        progress_columns=("budget_reset_at",),
        limited=(
            "{a}.max_budget IS NOT NULL OR {a}.soft_budget IS NOT NULL OR {a}.budget_duration IS NOT NULL"
            " OR {a}.tpm_limit IS NOT NULL OR {a}.rpm_limit IS NOT NULL OR {a}.tpd_limit IS NOT NULL"
            " OR {a}.max_parallel_requests IS NOT NULL OR COALESCE({a}.model_max_budget, '{{}}') <> '{{}}'"
        ),
    ),
    has_windows=True,
)

KEY_HAS_OWN_LIMIT: Final[LiteralString] = (
    "{a}.max_budget IS NOT NULL OR {a}.budget_duration IS NOT NULL OR {a}.tpm_limit IS NOT NULL"
    " OR {a}.rpm_limit IS NOT NULL OR {a}.tpd_limit IS NOT NULL OR {a}.max_parallel_requests IS NOT NULL"
    " OR COALESCE({a}.model_max_budget, '{{}}') <> '{{}}'"
    " OR COALESCE({a}.budget_fallbacks, '{{}}') <> '{{}}'"
)

KEY: Final = EntitySpec(
    entity_type="key",
    table='"LiteLLM_VerificationToken"',
    keys=("token",),
    entity_id="{a}.token",
    limits=OwnOrLinked(
        own=OwnLimits(
            rule_columns=(
                "max_budget",
                "soft_budget",
                "budget_duration",
                "tpm_limit",
                "rpm_limit",
                "tpd_limit",
                "max_parallel_requests",
                "model_max_budget",
                "budget_fallbacks",
            ),
            progress_columns=("budget_reset_at", "soft_budget_cooldown"),
            limited=KEY_HAS_OWN_LIMIT,
        ),
        column="budget_id",
        effective=(
            "COALESCE(e.max_budget, shared.max_budget)",
            "shared.soft_budget",
            "e.budget_duration",
            "COALESCE(e.tpm_limit, shared.tpm_limit)",
            "COALESCE(e.rpm_limit, shared.rpm_limit)",
            "COALESCE(e.tpd_limit, shared.tpd_limit)",
            "e.max_parallel_requests",
            "CASE WHEN e.model_max_budget = '{}' THEN COALESCE(shared.model_max_budget, e.model_max_budget)"
            " ELSE e.model_max_budget END",
            "e.budget_fallbacks",
        ),
    ),
    has_windows=True,
)

TAG: Final = EntitySpec(
    entity_type="tag",
    table='"LiteLLM_TagTable"',
    keys=("tag_name",),
    entity_id="{a}.tag_name",
    limits=LinkedBudget("budget_id"),
)

TEAM_MEMBER: Final = EntitySpec(
    entity_type="team_member",
    table='"LiteLLM_TeamMembership"',
    keys=("team_id", "user_id"),
    entity_id="length({a}.user_id) || ':' || {a}.user_id || ':' || {a}.team_id",
    limits=LinkedBudget("budget_id"),
    total_spend_starts_at_spend=True,
    compound=("user_id", "team_id"),
)

ORGANIZATION: Final = EntitySpec(
    entity_type="organization",
    table='"LiteLLM_OrganizationTable"',
    keys=("organization_id",),
    entity_id="{a}.organization_id",
    limits=LinkedBudget("budget_id"),
)

ORGANIZATION_MEMBER: Final = EntitySpec(
    entity_type="organization_member",
    table='"LiteLLM_OrganizationMembership"',
    keys=("organization_id", "user_id"),
    entity_id="length({a}.user_id) || ':' || {a}.user_id || ':' || {a}.organization_id",
    limits=LinkedBudget("budget_id"),
    compound=("user_id", "organization_id"),
)

PROJECT: Final = EntitySpec(
    entity_type="project",
    table='"LiteLLM_ProjectTable"',
    keys=("project_id",),
    entity_id="{a}.project_id",
    limits=LinkedBudget("budget_id"),
)

MODEL_ACCESS_GROUP: Final = EntitySpec(
    entity_type="model_access_group",
    table='"LiteLLM_ModelAccessGroupBudgetTable"',
    keys=("access_group_name",),
    entity_id="{a}.access_group_name",
    limits=LinkedBudget("budget_id"),
)

END_USER: Final = EntitySpec(
    entity_type="end_user",
    table='"LiteLLM_EndUserTable"',
    keys=("user_id",),
    entity_id="{a}.user_id",
    limits=LinkedBudget("budget_id"),
)

AGENT: Final = EntitySpec(
    entity_type="agent",
    table='"LiteLLM_AgentsTable"',
    keys=("agent_id",),
    entity_id="{a}.agent_id",
    limits=OwnLimits(
        rule_columns=("tpm_limit", "rpm_limit"),
        progress_columns=(),
        limited="{a}.tpm_limit IS NOT NULL OR {a}.rpm_limit IS NOT NULL",
    ),
    has_total_spend=False,
    spend_stays_on_row=True,
)

# The entity types the job carries, in the order it carries them. A type joins once its load, edit, spend, and
# reset paths all follow the stored state.
CUSTOMER_ORG: Final = EntitySpec(
    entity_type="customer_org",
    table='"LiteLLM_CustomerOrganizationTable"',
    keys=("customer_org_id",),
    entity_id="{a}.customer_org_id",
    limits=LinkedBudget("budget_id"),
    has_total_spend=False,
)

CUSTOMER_TEAM: Final = EntitySpec(
    entity_type="customer_team",
    table='"LiteLLM_CustomerTeamTable"',
    keys=("customer_team_id",),
    entity_id="{a}.customer_team_id",
    limits=LinkedBudget("budget_id", override="budget_override_id", override_expires_at="budget_override_expires_at"),
    has_total_spend=False,
)

CUSTOMER_MEMBER: Final = EntitySpec(
    entity_type="customer_member",
    table='"LiteLLM_CustomerMemberTable"',
    keys=("customer_member_id",),
    entity_id="{a}.customer_member_id",
    limits=LinkedBudget("budget_id", override="budget_override_id", override_expires_at="budget_override_expires_at"),
    has_total_spend=False,
)

APP: Final = EntitySpec(
    entity_type="app",
    table='"LiteLLM_AppTable"',
    keys=("app_id",),
    entity_id="{a}.app_id",
    limits=LinkedBudget("budget_id"),
    has_total_spend=False,
)

APP_CUSTOMER_ORG: Final = EntitySpec(
    entity_type="app_customer_org",
    table='"LiteLLM_AppCustomerOrgTable"',
    keys=("app_id", "customer_org_id"),
    entity_id="length({a}.app_id) || ':' || {a}.app_id || ':' || {a}.customer_org_id",
    limits=LinkedBudget("budget_id", override="budget_override_id", override_expires_at="budget_override_expires_at"),
    has_total_spend=False,
    compound=("app_id", "customer_org_id"),
)

APP_CUSTOMER_MEMBER: Final = EntitySpec(
    entity_type="app_customer_member",
    table='"LiteLLM_AppCustomerMemberTable"',
    keys=("app_id", "customer_member_id"),
    entity_id="length({a}.app_id) || ':' || {a}.app_id || ':' || {a}.customer_member_id",
    limits=LinkedBudget("budget_id", override="budget_override_id", override_expires_at="budget_override_expires_at"),
    has_total_spend=False,
    compound=("app_id", "customer_member_id"),
)

APP_GROUP: Final = EntitySpec(
    entity_type="app_group",
    table='"LiteLLM_AppGroupTable"',
    keys=("app_group_id",),
    entity_id="{a}.app_group_id",
    limits=LinkedBudget("budget_id"),
    has_total_spend=False,
)

APP_GROUP_CUSTOMER_ORG: Final = EntitySpec(
    entity_type="app_group_customer_org",
    table='"LiteLLM_AppGroupCustomerOrgTable"',
    keys=("app_group_id", "customer_org_id"),
    entity_id="length({a}.app_group_id) || ':' || {a}.app_group_id || ':' || {a}.customer_org_id",
    limits=LinkedBudget("budget_id"),
    has_total_spend=False,
    compound=("app_group_id", "customer_org_id"),
)

MIGRATED: Final[tuple[EntitySpec, ...]] = (
    KEY,
    USER,
    TEAM,
    TEAM_MEMBER,
    ORGANIZATION,
    ORGANIZATION_MEMBER,
    PROJECT,
    TAG,
    MODEL_ACCESS_GROUP,
    END_USER,
    AGENT,
    CUSTOMER_ORG,
    CUSTOMER_TEAM,
    CUSTOMER_MEMBER,
    APP,
    APP_CUSTOMER_ORG,
    APP_CUSTOMER_MEMBER,
    APP_GROUP,
    APP_GROUP_CUSTOMER_ORG,
)
LINKED: Final[tuple[EntitySpec, ...]] = tuple(
    spec for spec in MIGRATED if isinstance(spec.limits, (LinkedBudget, OwnOrLinked))
)
