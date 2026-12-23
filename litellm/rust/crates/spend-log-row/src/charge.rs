//! What one charged request adds to each table the proxy keeps spend in: the balances of the
//! key, user, team, and the other entities the request was charged to, the daily spend tables,
//! the model usage and guardrail unit rollups, and the budget windows.
//!
//! [`project`] reads the accounting payload [`SpendLogRow::ledger_columns`](crate::SpendLogRow)
//! builds and returns one [`Contribution`] per row it touches, as `project` in
//! `litellm/accounting/projection.py` does for the Python accounting worker. [`totals`] sums the
//! contributions of several requests into one per row, as `project_deliveries` does.

use std::collections::BTreeMap;

use litellm_python_compat::{BigInt, Value, datetime, json, pydantic};
use num_traits::ToPrimitive;

use crate::py::{as_str, entries, get, get_or_none, has, to_str, truthy};
use crate::spend_endpoint::spend_endpoint;

/// `_MAX_INDEXED_TEXT_BYTES`: a longer key or value cannot sit in a Postgres index entry.
const MAX_INDEXED_TEXT_BYTES: usize = 2000;
/// `_MAX_COUNTER`: one request's counter, capped far below the range of a `bigint` column.
const MAX_COUNTER: i64 = 1 << 40;
const JWT_SESSION_KEY_PREFIX: &str = "jwt-session-";
const MODEL_INSIGHTS_DEFAULT_TASK: &str = "uncategorized";
const MODEL_INSIGHTS_TASK_TAG_PREFIX: &str = "task:";
const BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN: &str = "background_response_cost_poll";
const HEADROOM_GUARDRAIL_PROVIDER: &str = "headroom";
/// The task types of `litellm/proxy/model_insights_tasks.json`.
pub(crate) const MODEL_INSIGHT_TASKS: [&str; 20] = [
    "classification",
    "content_writing",
    "roleplay_fiction",
    "conversation",
    "research_reports",
    "qa_knowledge",
    "customer_support",
    "summarization",
    "translation",
    "workflow_execution",
    "multi_step_planning",
    "tool_dispatch",
    "code_generation",
    "debugging",
    "code_review",
    "frontend_ui",
    "file_io",
    "shell_execution",
    "data_extraction",
    "data_transformation",
];

/// A table a charge is applied to, named as Postgres names it.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, strum::IntoStaticStr, strum::Display,
)]
pub enum ChargedTable {
    #[strum(serialize = "LiteLLM_VerificationToken")]
    VerificationToken,
    #[strum(serialize = "LiteLLM_UserTable")]
    User,
    #[strum(serialize = "LiteLLM_TeamTable")]
    Team,
    #[strum(serialize = "LiteLLM_OrganizationTable")]
    Organization,
    #[strum(serialize = "LiteLLM_EndUserTable")]
    EndUser,
    #[strum(serialize = "LiteLLM_CustomerOrganizationTable")]
    CustomerOrganization,
    #[strum(serialize = "LiteLLM_CustomerTeamTable")]
    CustomerTeam,
    #[strum(serialize = "LiteLLM_CustomerMemberTable")]
    CustomerMember,
    #[strum(serialize = "LiteLLM_AgentsTable")]
    Agent,
    #[strum(serialize = "LiteLLM_ProjectTable")]
    Project,
    #[strum(serialize = "LiteLLM_TagTable")]
    Tag,
    #[strum(serialize = "LiteLLM_ModelAccessGroupBudgetTable")]
    ModelAccessGroupBudget,
    #[strum(serialize = "LiteLLM_TeamMembership")]
    TeamMembership,
    #[strum(serialize = "LiteLLM_OrganizationMembership")]
    OrganizationMembership,
    #[strum(serialize = "LiteLLM_AppTable")]
    App,
    #[strum(serialize = "LiteLLM_AppCustomerOrgTable")]
    AppCustomerOrg,
    #[strum(serialize = "LiteLLM_AppCustomerMemberTable")]
    AppCustomerMember,
    #[strum(serialize = "LiteLLM_AppGroupTable")]
    AppGroup,
    #[strum(serialize = "LiteLLM_AppGroupCustomerOrgTable")]
    AppGroupCustomerOrg,
    #[strum(serialize = "LiteLLM_DailyCustomerMemberSpend")]
    DailyCustomerMemberSpend,
    #[strum(serialize = "LiteLLM_DailyUserSpend")]
    DailyUserSpend,
    #[strum(serialize = "LiteLLM_DailyTeamSpend")]
    DailyTeamSpend,
    #[strum(serialize = "LiteLLM_DailyOrganizationSpend")]
    DailyOrganizationSpend,
    #[strum(serialize = "LiteLLM_DailyEndUserSpend")]
    DailyEndUserSpend,
    #[strum(serialize = "LiteLLM_DailyAgentSpend")]
    DailyAgentSpend,
    #[strum(serialize = "LiteLLM_DailyTagSpend")]
    DailyTagSpend,
    #[strum(serialize = "LiteLLM_DailyModelUsage")]
    DailyModelUsage,
    #[strum(serialize = "LiteLLM_DailyGuardrailUsageUnits")]
    DailyGuardrailUsageUnits,
    #[strum(serialize = "LiteLLM_BudgetWindowSpend")]
    BudgetWindowSpend,
}

/// An amount added to a column: a count stays an integer, and money is a float.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Amount {
    Count(i64),
    Money(f64),
}

impl Amount {
    pub fn as_f64(self) -> f64 {
        match self {
            Self::Count(count) => count as f64,
            Self::Money(money) => money,
        }
    }

    /// The amount as a `bigint` column takes it, a fraction cut off as Python's `int()` does.
    pub fn as_i64(self) -> i64 {
        match self {
            Self::Count(count) => count,
            Self::Money(money) if money.is_finite() => money as i64,
            Self::Money(_) => 0,
        }
    }

    fn plus(self, other: Self) -> Self {
        match (self, other) {
            (Self::Count(left), Self::Count(right)) => Self::Count(left.saturating_add(right)),
            (left, right) => Self::Money(left.as_f64() + right.as_f64()),
        }
    }

    fn capped(self) -> Self {
        match self {
            Self::Count(count) => Self::Count(count.clamp(-MAX_COUNTER, MAX_COUNTER)),
            money @ Self::Money(_) => money,
        }
    }
}

/// What one request, or several summed, add to one row: the row's `key`, the `increments` added
/// to its columns, and the `values` a new row is written with.
#[derive(Clone, Debug, PartialEq)]
pub struct Contribution {
    pub table: ChargedTable,
    pub key: Vec<(&'static str, String)>,
    pub increments: Vec<(&'static str, Amount)>,
    pub values: Vec<(&'static str, Option<String>)>,
}

impl Contribution {
    fn spend(table: ChargedTable, key: Vec<(&'static str, String)>, spend: Amount) -> Self {
        Self {
            table,
            key,
            increments: vec![("spend", spend)],
            values: Vec::new(),
        }
    }

    pub fn value(&self, column: &str) -> Option<&str> {
        self.values
            .iter()
            .find(|(name, _)| *name == column)
            .and_then(|(_, value)| value.as_deref())
    }

    pub fn key(&self, column: &str) -> Option<&str> {
        self.key
            .iter()
            .find(|(name, _)| *name == column)
            .map(|(_, value)| value.as_str())
    }

    pub fn increment(&self, column: &str) -> Amount {
        self.increments
            .iter()
            .find(|(name, _)| *name == column)
            .map_or(Amount::Count(0), |(_, amount)| *amount)
    }

    /// `hashed_row_id`: the `id` of a `LiteLLM_DailyCustomerMemberSpend` row, a hash of its key
    /// that every writer of the same row computes alike.
    pub fn hashed_row_id(&self) -> String {
        let mut pairs: Vec<&(&'static str, String)> = self.key.iter().collect();
        pairs.sort();
        let listed = Value::List(
            pairs
                .into_iter()
                .map(|(column, value)| {
                    Value::List(vec![
                        Value::Str((*column).to_owned()),
                        Value::Str(value.clone()),
                    ])
                })
                .collect(),
        );
        let text = json::dumps_compact(&listed).unwrap_or_default();
        hex::encode(aws_lc_rs::digest::digest(
            &aws_lc_rs::digest::SHA256,
            text.as_bytes(),
        ))
    }

    fn indexable(&self) -> bool {
        self.key
            .iter()
            .map(|(_, value)| value.as_str())
            .chain(self.values.iter().filter_map(|(_, value)| value.as_deref()))
            .all(|text| text.len() <= MAX_INDEXED_TEXT_BYTES)
    }

    fn capped(mut self) -> Self {
        for (_, amount) in &mut self.increments {
            *amount = amount.capped();
        }
        self
    }

    /// The row the contribution lands in: two contributions with the same destination are summed.
    /// A budget window is its own destination per window start, since a later start rolls the row.
    fn destination(&self) -> (ChargedTable, Vec<(&'static str, String)>, String) {
        let window_start = match self.table {
            ChargedTable::BudgetWindowSpend => self.value("window_start").unwrap_or_default(),
            _ => "",
        };
        (self.table, self.key.clone(), window_start.to_owned())
    }
}

/// `_fields(value)`: a dict, the dict a JSON string holds, or nothing.
fn fields(value: &Value) -> Value {
    match value {
        Value::Dict(_) => value.clone(),
        Value::Str(text) => json::loads(text)
            .ok()
            .filter(|loaded| matches!(loaded, Value::Dict(_)))
            .unwrap_or(Value::Dict(Vec::new())),
        _ => Value::Dict(Vec::new()),
    }
}

/// `_text(value)`.
fn text(value: &Value) -> String {
    match value {
        Value::None => String::new(),
        other => to_str(other),
    }
}

fn count(value: &BigInt) -> i64 {
    value
        .to_i64()
        .unwrap_or(if value.to_f64().is_some_and(|number| number < 0.0) {
            i64::MIN
        } else {
            i64::MAX
        })
}

/// `_number(value)`: an int or a float, where Python counts a bool as an int, and zero otherwise.
fn number(value: &Value) -> Amount {
    match value {
        Value::Int(number) => Amount::Count(count(number)),
        Value::Float(number) => Amount::Money(*number),
        Value::Bool(flag) => Amount::Count(i64::from(*flag)),
        _ => Amount::Count(0),
    }
}

/// `int(value)` of a number that is not a bool, or `None`.
fn whole(value: &Value) -> Option<i64> {
    match value {
        Value::Int(number) => Some(count(number)),
        Value::Float(number) if number.is_finite() => Some(*number as i64),
        _ => None,
    }
}

fn string<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    get(value, key).and_then(as_str)
}

fn owned(value: Option<&str>) -> Option<String> {
    value.map(str::to_owned)
}

/// `_tags(row)`: the strings in the row's `request_tags`, a list or the JSON text of one.
fn tags(row: &Value) -> Vec<String> {
    let listed = match get_or_none(row, "request_tags") {
        Value::Str(text) => json::loads(text).unwrap_or(Value::None),
        other => other.clone(),
    };
    match listed {
        Value::List(items) | Value::Tuple(items) => items
            .into_iter()
            .filter_map(|item| match item {
                Value::Str(tag) => Some(tag),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn start_time(row: &Value) -> Option<&str> {
    string(row, "startTime")
}

/// `date_from_start_time`: the first ten characters of the start time.
fn date(row: &Value) -> Option<String> {
    let start = start_time(row)?;
    (start.chars().count() >= 10).then(|| start.chars().take(10).collect())
}

/// `utc_date_from_start_time`: the UTC date of the start time, a naive one read as UTC.
fn utc_date(row: &Value) -> Option<String> {
    let parsed = datetime::fromisoformat(&start_time(row)?.replace('Z', "+00:00"))?;
    let utc = datetime::IsoDateTime::utc(parsed.utc_microseconds()).datetime_isoformat();
    Some(utc.chars().take(10).collect())
}

/// The customer organization, team, and member a request is charged to.
struct Customer {
    org: Option<String>,
    team: Option<String>,
    member: Option<String>,
}

impl Customer {
    const NONE: Self = Self {
        org: None,
        team: None,
        member: None,
    };

    /// `_customer_ids(metadata)`: the member the request named, else the key's attribution.
    fn of(metadata: &Value, entities: &Value) -> Self {
        if string(entities, "customer_org_id").is_some() {
            return Self {
                org: owned(string(entities, "customer_org_id")),
                team: owned(string(entities, "customer_team_id")),
                member: owned(string(entities, "customer_member_id")),
            };
        }
        let Some(attribution) = string(metadata, "user_api_key_customer_usage")
            .and_then(|serialized| json::loads(serialized).ok())
        else {
            return Self::NONE;
        };
        Self::attributed(&attribution).unwrap_or(Self::NONE)
    }

    /// `CustomerUsageAttribution.model_validate_json`: an organization, an optional team and
    /// member, each 1 to 256 characters, and no other field.
    fn attributed(attribution: &Value) -> Option<Self> {
        const FIELDS: [&str; 3] = ["customer_org_id", "customer_team_id", "customer_member_id"];
        let identifier = |key: &str| match get_or_none(attribution, key) {
            Value::None => Some(None),
            Value::Str(id) if (1..=256).contains(&id.chars().count()) => Some(Some(id.clone())),
            _ => None,
        };
        let known = entries(attribution)?
            .iter()
            .all(|(key, _)| as_str(key).is_some_and(|name| FIELDS.contains(&name)));
        if !known {
            return None;
        }
        Some(Self {
            org: Some(identifier("customer_org_id")??),
            team: identifier("customer_team_id")?,
            member: identifier("customer_member_id")?,
        })
    }
}

fn entity_contributions(
    row: &Value,
    metadata: &Value,
    entities: &Value,
    customer: &Customer,
    out: &mut Vec<Contribution>,
) {
    use ChargedTable as T;
    let spend = number(get_or_none(row, "spend"));
    let api_key =
        string(entities, "api_key").filter(|key| !key.starts_with(JWT_SESSION_KEY_PREFIX));
    let identities: [(ChargedTable, &'static str, Option<&str>); 11] = [
        (T::VerificationToken, "token", api_key),
        (T::User, "user_id", string(entities, "user")),
        (T::User, "user_id", string(entities, "proxy_budget_name")),
        (T::Team, "team_id", string(entities, "team_id")),
        (
            T::Organization,
            "organization_id",
            string(entities, "organization_id"),
        ),
        (T::EndUser, "user_id", string(entities, "end_user")),
        (
            T::CustomerOrganization,
            "customer_org_id",
            customer.org.as_deref(),
        ),
        (
            T::CustomerTeam,
            "customer_team_id",
            customer.team.as_deref(),
        ),
        (
            T::CustomerMember,
            "customer_member_id",
            customer.member.as_deref(),
        ),
        (T::Agent, "agent_id", string(entities, "agent_id")),
        (T::Project, "project_id", string(entities, "project_id")),
    ];
    for (table, column, identity) in identities {
        if let Some(identity) = identity {
            out.push(Contribution::spend(
                table,
                vec![(column, identity.to_owned())],
                spend,
            ));
        }
    }
    for tag in tags(row).into_iter().filter(|tag| !tag.is_empty()) {
        out.push(Contribution::spend(T::Tag, vec![("tag_name", tag)], spend));
    }
    if let Value::List(groups) | Value::Tuple(groups) =
        get_or_none(metadata, "accounting_model_access_groups")
    {
        for group in groups.iter().filter_map(as_str) {
            out.push(Contribution::spend(
                T::ModelAccessGroupBudget,
                vec![("access_group_name", group.to_owned())],
                spend,
            ));
        }
    }
    if let Some(user) = string(entities, "user") {
        let owners = [
            (T::TeamMembership, "team_id", string(entities, "team_id")),
            (
                T::OrganizationMembership,
                "organization_id",
                string(entities, "organization_id"),
            ),
        ];
        for (table, column, identity) in owners {
            if let Some(identity) = identity {
                out.push(Contribution::spend(
                    table,
                    vec![(column, identity.to_owned()), ("user_id", user.to_owned())],
                    spend,
                ));
            }
        }
    }
    let scopes: [Scope<'_>; 2] = [
        (
            string(entities, "app_id"),
            "app_id",
            T::App,
            &[
                (
                    T::AppCustomerOrg,
                    "customer_org_id",
                    customer.org.as_deref(),
                ),
                (
                    T::AppCustomerMember,
                    "customer_member_id",
                    customer.member.as_deref(),
                ),
            ],
        ),
        (
            string(entities, "app_group_id"),
            "app_group_id",
            T::AppGroup,
            &[(
                T::AppGroupCustomerOrg,
                "customer_org_id",
                customer.org.as_deref(),
            )],
        ),
    ];
    for (parent_id, parent_column, parent_table, associations) in scopes {
        let Some(parent_id) = parent_id.filter(|id| !id.is_empty()) else {
            continue;
        };
        out.push(Contribution::spend(
            parent_table,
            vec![(parent_column, parent_id.to_owned())],
            spend,
        ));
        for (table, column, identity) in associations {
            if let Some(identity) = identity {
                out.push(Contribution::spend(
                    *table,
                    vec![
                        (parent_column, parent_id.to_owned()),
                        (column, (*identity).to_owned()),
                    ],
                    spend,
                ));
            }
        }
    }
}

/// `extract_cache_read_tokens(usage)` or `extract_cache_creation_tokens(usage)`: the provider's
/// own count, else the first of the OpenAI-style `details` counts.
fn cache_tokens(usage: &Value, explicit: &str, details: &[&str], first_truthy: bool) -> i64 {
    let counted =
        |value: &Value| whole(value).filter(|_| matches!(value, Value::Int(_) | Value::Float(_)));
    if let Some(tokens) =
        counted(get_or_none(usage, explicit)).filter(|_| truthy(get_or_none(usage, explicit)))
    {
        return tokens;
    }
    let nested = get_or_none(usage, "prompt_tokens_details");
    if !matches!(nested, Value::Dict(_)) {
        return 0;
    }
    details
        .iter()
        .map(|key| get_or_none(nested, key))
        .find(|value| counted(value).is_some() && (!first_truthy || truthy(value)))
        .and_then(counted)
        .unwrap_or(0)
}

fn cache_read_tokens(usage: &Value) -> i64 {
    cache_tokens(usage, "cache_read_input_tokens", &["cached_tokens"], false)
}

fn cache_creation_tokens(usage: &Value) -> i64 {
    cache_tokens(
        usage,
        "cache_creation_input_tokens",
        &["cache_write_tokens", "cache_creation_tokens"],
        true,
    )
}

/// `_tokens_saved_from_stats(stats)`: a non-negative `tokens_saved`, else zero.
fn tokens_saved(stats: &Value) -> i64 {
    match get_or_none(stats, "tokens_saved") {
        saved @ (Value::Int(_) | Value::Float(_)) => whole(saved).unwrap_or(0).max(0),
        _ => 0,
    }
}

/// `extract_compression_saved_tokens(metadata)`: what compression saved, plus what each Headroom
/// guardrail entry saved.
fn compression_saved_tokens(metadata: &Value) -> i64 {
    let information = get_or_none(metadata, "guardrail_information");
    let listed: &[Value] = match information {
        Value::Dict(_) => std::slice::from_ref(information),
        Value::List(items) => items,
        _ => &[],
    };
    let headroom: i64 = listed
        .iter()
        .filter(|entry| string(entry, "guardrail_provider") == Some(HEADROOM_GUARDRAIL_PROVIDER))
        .map(|entry| tokens_saved(get_or_none(entry, "guardrail_response")))
        .sum();
    tokens_saved(get_or_none(metadata, "compression_savings")).saturating_add(headroom)
}

/// `recorded_customer_cache_cost`: the cache read and write costs the breakdown recorded, and
/// the tokens of the ones it priced.
fn customer_cache_cost(breakdown: &Value, read_tokens: i64, write_tokens: i64) -> (f64, i64) {
    if !matches!(breakdown, Value::Dict(_)) {
        return (0.0, 0);
    }
    let recorded = |key: &str| {
        match get_or_none(breakdown, key) {
            Value::Int(amount) => amount.to_f64(),
            Value::Float(amount) => Some(*amount),
            _ => None,
        }
        .filter(|amount| (0.0..=f64::MAX).contains(amount))
    };
    let read = recorded("cache_read_cost");
    let write = recorded("cache_creation_cost");
    (
        read.unwrap_or(0.0) + write.unwrap_or(0.0),
        read.map_or(0, |_| read_tokens)
            .saturating_add(write.map_or(0, |_| write_tokens)),
    )
}

fn duration_ms(row: &Value) -> Option<i64> {
    match get_or_none(row, "request_duration_ms") {
        Value::Int(duration) => Some(count(duration)).filter(|duration| *duration >= 0),
        _ => None,
    }
}

/// `_daily_counters(row, metadata)`: what a request adds to a daily spend row.
fn daily_counters(row: &Value, metadata: &Value) -> Vec<(&'static str, Amount)> {
    let usage = fields(get_or_none(metadata, "usage_object"));
    let savings = fields(get_or_none(metadata, "accounting_savings"));
    let internal = truthy(get_or_none(metadata, "internal_call_origin"));
    let caller = !internal
        && !matches!(
            get_or_none(metadata, "billed_retry_attempt"),
            Value::Bool(true)
        );
    let success = string(metadata, "status") != Some("failure");
    let duration = duration_ms(row).filter(|_| !internal && success);
    let saved = |key: &str| number(get_or_none(&savings, key));
    let flag = |on: bool| Amount::Count(i64::from(on));
    vec![
        ("spend", number(get_or_none(row, "spend"))),
        ("prompt_tokens", number(get_or_none(row, "prompt_tokens"))),
        (
            "completion_tokens",
            number(get_or_none(row, "completion_tokens")),
        ),
        ("api_requests", flag(caller)),
        ("successful_requests", flag(caller && success)),
        ("failed_requests", flag(caller && !success)),
        (
            "cache_read_input_tokens",
            Amount::Count(cache_read_tokens(&usage)),
        ),
        (
            "cache_creation_input_tokens",
            Amount::Count(cache_creation_tokens(&usage)),
        ),
        (
            "compression_saved_tokens",
            Amount::Count(compression_saved_tokens(metadata)),
        ),
        ("compression_savings_spend", saved("compression")),
        ("prompt_caching_savings_spend", saved("prompt_caching")),
        (
            "gateway_injected_caching_savings_spend",
            saved("gateway_injected_caching"),
        ),
        (
            "autorouter_savings_spend",
            if internal {
                Amount::Money(0.0)
            } else {
                saved("autorouter")
            },
        ),
        (
            "guardrail_spend",
            number(get_or_none(metadata, "accounting_guardrail_spend")),
        ),
        (
            "customer_margin_spend",
            number(get_or_none(metadata, "accounting_customer_margin_spend")),
        ),
        (
            "total_response_time_ms",
            Amount::Count(duration.unwrap_or(0)),
        ),
        ("timed_requests", flag(duration.is_some())),
    ]
}

/// One daily spend table: the column its entity is stored in, and the entities of a request.
struct DailyTable {
    table: ChargedTable,
    entity_column: &'static str,
    entities: Vec<Option<String>>,
    customer: bool,
    carries_request_id: bool,
}

fn daily_contributions(
    row: &Value,
    metadata: &Value,
    entities: &Value,
    customer: &Customer,
    out: &mut Vec<Contribution>,
) {
    use ChargedTable as T;
    let Some(date) = date(row).filter(|_| has(row, "api_key")) else {
        return;
    };
    if !has(row, "mcp_namespaced_tool_name")
        && !(has(row, "model") && has(row, "custom_llm_provider") && has(row, "model_group"))
    {
        return;
    }
    let column = |name: &str| text(get_or_none(row, name));
    let counters = daily_counters(row, metadata);
    let endpoint =
        spend_endpoint(string(metadata, "route_call_type").unwrap_or(&column("call_type")))
            .unwrap_or_default();
    let shared_key = |date: String| {
        [
            ("date", date),
            ("api_key", column("api_key")),
            ("model", column("model")),
            ("custom_llm_provider", column("custom_llm_provider")),
            (
                "mcp_namespaced_tool_name",
                column("mcp_namespaced_tool_name"),
            ),
            ("endpoint", endpoint.to_owned()),
        ]
    };
    let usage = fields(get_or_none(metadata, "usage_object"));
    let (cache_cost, priced_cache_tokens) = customer_cache_cost(
        get_or_none(metadata, "cache_cost_breakdown"),
        cache_read_tokens(&usage),
        cache_creation_tokens(&usage),
    );
    let text_entity = |name: &str, empty: bool| match get(row, name) {
        Some(Value::Str(id)) if empty || !id.is_empty() => vec![Some(id.clone())],
        _ => Vec::new(),
    };
    let customer_team = customer.team.clone().unwrap_or_default();
    let customer_member = customer.member.clone().unwrap_or_default();
    let app = |name: &str| string(entities, name).filter(|id| !id.is_empty());
    let tables = [
        DailyTable {
            table: T::DailyCustomerMemberSpend,
            entity_column: "customer_member_id",
            entities: match &customer.org {
                Some(org) if !org.is_empty() => vec![Some(customer_member.clone())],
                _ => Vec::new(),
            },
            customer: true,
            carries_request_id: false,
        },
        DailyTable {
            table: T::DailyUserSpend,
            entity_column: "user_id",
            entities: match get(row, "user") {
                Some(Value::None) => vec![None],
                _ => text_entity("user", true),
            },
            customer: false,
            carries_request_id: false,
        },
        DailyTable {
            table: T::DailyTeamSpend,
            entity_column: "team_id",
            entities: text_entity("team_id", true),
            customer: false,
            carries_request_id: false,
        },
        DailyTable {
            table: T::DailyOrganizationSpend,
            entity_column: "organization_id",
            entities: string(entities, "organization_id")
                .map(|id| Some(id.to_owned()))
                .into_iter()
                .collect(),
            customer: false,
            carries_request_id: false,
        },
        DailyTable {
            table: T::DailyEndUserSpend,
            entity_column: "end_user_id",
            entities: text_entity("end_user", false),
            customer: false,
            carries_request_id: false,
        },
        DailyTable {
            table: T::DailyAgentSpend,
            entity_column: "agent_id",
            entities: text_entity("agent_id", true),
            customer: false,
            carries_request_id: false,
        },
        DailyTable {
            table: T::DailyTagSpend,
            entity_column: "tag",
            entities: {
                let mut unique: Vec<Option<String>> = Vec::new();
                for tag in tags(row).into_iter().map(Some) {
                    if !unique.contains(&tag) {
                        unique.push(tag);
                    }
                }
                unique
            },
            customer: false,
            carries_request_id: true,
        },
    ];
    for daily in tables {
        let daily_date = if daily.customer {
            match utc_date(row) {
                Some(utc) => utc,
                None => continue,
            }
        } else {
            date.clone()
        };
        for identity in daily.entities {
            let mut key = vec![(daily.entity_column, identity.unwrap_or_default())];
            let mut increments = counters.clone();
            let mut values = Vec::new();
            if daily.customer {
                key.push(("customer_team_id", customer_team.clone()));
                key.push(("customer_org_id", customer.org.clone().unwrap_or_default()));
                for parent in ["app_id", "app_group_id"] {
                    if let Some(id) = app(parent) {
                        key.push((parent, id.to_owned()));
                    }
                }
                key.extend(shared_key(daily_date.clone()));
                key.push(("model_group", column("model_group")));
                increments.push(("cache_cost", Amount::Money(cache_cost)));
                increments.push(("priced_cache_tokens", Amount::Count(priced_cache_tokens)));
            } else {
                key.extend(shared_key(daily_date.clone()));
                values.push((
                    "model_group",
                    match get_or_none(row, "model_group") {
                        Value::None => None,
                        group => Some(text(group)),
                    },
                ));
            }
            if daily.carries_request_id {
                values.push(("request_id", Some(column("request_id"))));
            }
            out.push(Contribution {
                table: daily.table,
                key,
                increments,
                values,
            });
        }
    }
}

fn window_contributions(row: &Value, metadata: &Value, out: &mut Vec<Contribution>) {
    let (Value::List(windows) | Value::Tuple(windows)) =
        get_or_none(metadata, "accounting_windows")
    else {
        return;
    };
    for window in windows
        .iter()
        .filter(|window| matches!(window, Value::Dict(_)))
    {
        let field = |name: &str| text(get_or_none(window, name));
        out.push(Contribution {
            table: ChargedTable::BudgetWindowSpend,
            key: vec![
                ("entity_type", field("entity_type")),
                ("entity_id", field("entity_id")),
                ("window_duration", field("window_duration")),
            ],
            increments: vec![(
                "spend",
                number(get(window, "spend").unwrap_or(get_or_none(row, "spend"))),
            )],
            values: vec![
                ("window_start", Some(field("window_start"))),
                ("started_at", Some(text(get_or_none(row, "startTime")))),
                (
                    "reset_at",
                    Some(field("reset_at")).filter(|reset| !reset.is_empty()),
                ),
            ],
        });
    }
}

/// `_model_task(row)`: the first `task:` tag that names a model insights task.
fn model_task(row: &Value) -> String {
    tags(row)
        .iter()
        .filter_map(|tag| tag.strip_prefix(MODEL_INSIGHTS_TASK_TAG_PREFIX))
        .find(|task| MODEL_INSIGHT_TASKS.contains(task))
        .unwrap_or(MODEL_INSIGHTS_DEFAULT_TASK)
        .to_owned()
}

fn model_contributions(row: &Value, metadata: &Value, out: &mut Vec<Contribution>) {
    let origin = get_or_none(metadata, "internal_call_origin");
    let Some(date) = date(row) else {
        return;
    };
    if truthy(origin) && as_str(origin) != Some(BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN) {
        return;
    }
    let or = |name: &str, fallback: &str| {
        Some(text(get_or_none(row, name)))
            .filter(|found| !found.is_empty())
            .unwrap_or_else(|| fallback.to_owned())
    };
    let model = or("model", "unknown");
    let caller = !truthy(origin);
    let success = string(row, "status") == Some("success");
    let duration = duration_ms(row).filter(|_| caller && success);
    let flag = |on: bool| Amount::Count(i64::from(on));
    out.push(Contribution {
        table: ChargedTable::DailyModelUsage,
        key: vec![
            ("date", date),
            ("model_group", or("model_group", &model)),
            ("model", model),
            ("custom_llm_provider", or("custom_llm_provider", "unknown")),
            ("task_type", model_task(row)),
        ],
        increments: vec![
            ("spend", number(get_or_none(row, "spend"))),
            ("prompt_tokens", number(get_or_none(row, "prompt_tokens"))),
            (
                "completion_tokens",
                number(get_or_none(row, "completion_tokens")),
            ),
            ("request_count", flag(caller)),
            ("successful_requests", flag(caller && success)),
            ("failed_requests", flag(caller && !success)),
            (
                "total_response_time_ms",
                Amount::Count(duration.unwrap_or(0)),
            ),
            ("timed_requests", flag(duration.is_some())),
        ],
        values: Vec::new(),
    });
}

/// `_guardrail_unit_costs(entry)`: the cost per unit name the entry recorded, `None` per unit
/// with no price, or `None` for an entry whose costs are malformed or stay out of the spend.
fn guardrail_unit_costs(entry: &Value) -> Option<Vec<(String, Option<f64>)>> {
    let in_spend = match get(entry, "guardrail_cost_in_spend") {
        None => Some(true),
        Some(Value::None) => None,
        Some(flag) => Some(pydantic::validate_bool(flag)?),
    };
    let costs = match get_or_none(entry, "guardrail_cost_by_unit") {
        Value::None => None,
        Value::Dict(costs) => Some(
            costs
                .iter()
                .map(|(unit, cost)| {
                    let cost = match cost {
                        Value::None => None,
                        priced => Some(
                            pydantic::validate_float(priced)
                                .filter(|cost| cost.is_finite() && *cost >= 0.0)?,
                        ),
                    };
                    Some((as_str(unit)?.to_owned(), cost))
                })
                .collect::<Option<Vec<_>>>()?,
        ),
        _ => return None,
    };
    if in_spend == Some(false) {
        return None;
    }
    costs
}

fn guardrail_contributions(row: &Value, metadata: &Value, out: &mut Vec<Contribution>) {
    let information = match get_or_none(metadata, "guardrail_information") {
        found if truthy(found) => found,
        _ => get_or_none(metadata, "standard_logging_guardrail_information"),
    };
    let (Some(date), Value::List(recorded)) = (utc_date(row), information) else {
        return;
    };
    if !truthy(get_or_none(row, "request_id")) {
        return;
    }
    for entry in recorded
        .iter()
        .filter(|entry| matches!(entry, Value::Dict(_)))
    {
        let identity = match get_or_none(entry, "guardrail_id") {
            id if truthy(id) => text(id),
            _ => text(get_or_none(entry, "guardrail_name")),
        };
        let Some(usage) = entries(get_or_none(entry, "guardrail_usage")) else {
            continue;
        };
        if identity.is_empty() {
            continue;
        }
        let costs = guardrail_unit_costs(entry);
        for (unit, units) in usage {
            let (Some(unit), Value::Int(units)) = (as_str(unit), units) else {
                continue;
            };
            let units = count(units);
            if units <= 0 {
                continue;
            }
            let cost = costs.as_ref().and_then(|costs| {
                costs
                    .iter()
                    .rev()
                    .find(|(name, _)| name == unit)
                    .and_then(|(_, cost)| *cost)
            });
            out.push(Contribution {
                table: ChargedTable::DailyGuardrailUsageUnits,
                key: vec![
                    ("guardrail_id", identity.clone()),
                    ("date", date.clone()),
                    ("team_id", text(get_or_none(row, "team_id"))),
                    ("api_key", text(get_or_none(row, "api_key"))),
                    ("usage_unit", unit.to_owned()),
                ],
                increments: vec![
                    ("units", Amount::Count(units)),
                    ("cost", Amount::Money(cost.unwrap_or(0.0))),
                    (
                        "untracked_units",
                        Amount::Count(if cost.is_none() { units } else { 0 }),
                    ),
                ],
                values: Vec::new(),
            });
        }
    }
}

/// `project(row)`: every row the request's accounting `payload` adds to. A contribution whose
/// key or value is too long to index is left out, and a counter is capped.
pub fn project(payload: &serde_json::Value) -> Vec<Contribution> {
    let row = json::from_json(payload.clone());
    let metadata = fields(get_or_none(&row, "metadata"));
    let entities = fields(get_or_none(&metadata, "accounting_entities"));
    let customer = Customer::of(&metadata, &entities);
    let mut contributions = Vec::new();
    entity_contributions(&row, &metadata, &entities, &customer, &mut contributions);
    daily_contributions(&row, &metadata, &entities, &customer, &mut contributions);
    window_contributions(&row, &metadata, &mut contributions);
    model_contributions(&row, &metadata, &mut contributions);
    guardrail_contributions(&row, &metadata, &mut contributions);
    contributions
        .into_iter()
        .filter(Contribution::indexable)
        .map(Contribution::capped)
        .collect()
}

/// `_sum(contributions)`: one contribution for a row several requests add to. A budget window
/// keeps the earliest start time of its requests and the first reset time any of them carries.
fn sum(first: Contribution, rest: Vec<Contribution>) -> Contribution {
    let mut total = first;
    for item in rest {
        for (column, amount) in item.increments {
            match total
                .increments
                .iter_mut()
                .find(|(name, _)| *name == column)
            {
                Some((_, sum)) => *sum = sum.plus(amount),
                None => total.increments.push((column, amount)),
            }
        }
        for (column, value) in item.values {
            let Some(value) = value.filter(|value| !value.is_empty()) else {
                continue;
            };
            let Some((_, kept)) = total.values.iter_mut().find(|(name, _)| *name == column) else {
                continue;
            };
            let replaces = match column {
                "started_at" => kept
                    .as_ref()
                    .is_none_or(|kept| kept.is_empty() || value < *kept),
                "reset_at" => kept.as_ref().is_none_or(String::is_empty),
                _ => false,
            };
            if replaces {
                *kept = Some(value);
            }
        }
    }
    total
}

/// `project_deliveries(deliveries)`: the contributions of several requests summed per row, in
/// the order of the rows' keys, so every writer locks the same rows in the same order.
pub fn totals(contributions: impl IntoIterator<Item = Contribution>) -> Vec<Contribution> {
    let mut grouped: BTreeMap<_, Vec<Contribution>> = BTreeMap::new();
    for contribution in contributions {
        grouped
            .entry(contribution.destination())
            .or_default()
            .push(contribution);
    }
    grouped
        .into_values()
        .filter_map(|group| {
            let mut group = group.into_iter();
            let first = group.next()?;
            Some(sum(first, group.collect()))
        })
        .collect()
}

/// A customer's table under an app or an app group, the column naming the customer, and its id.
type Association<'a> = (ChargedTable, &'static str, Option<&'a str>);

/// An app or app group id, its column, its table, and the customer tables charged under it.
type Scope<'a> = (
    Option<&'a str>,
    &'static str,
    ChargedTable,
    &'a [Association<'a>],
);

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::MODEL_INSIGHT_TASKS;
    use crate::spend_endpoint::SPEND_ENDPOINTS;

    /// The Python tables `scripts/record_charge_goldens.py` wrote beside the projections.
    #[derive(Deserialize)]
    struct Recorded {
        spend_endpoints: Vec<(String, String)>,
        model_insight_tasks: Vec<String>,
    }

    fn recorded() -> Recorded {
        serde_json::from_str(include_str!("../tests/goldens/charges.json")).expect("goldens parse")
    }

    #[test]
    fn the_spend_endpoints_match_python() {
        let rust: Vec<(String, String)> = SPEND_ENDPOINTS
            .iter()
            .map(|(call_type, endpoint)| ((*call_type).to_owned(), (*endpoint).to_owned()))
            .collect();
        assert_eq!(rust, recorded().spend_endpoints);
    }

    #[test]
    fn the_model_insight_tasks_match_python() {
        assert_eq!(MODEL_INSIGHT_TASKS.to_vec(), recorded().model_insight_tasks);
    }
}
