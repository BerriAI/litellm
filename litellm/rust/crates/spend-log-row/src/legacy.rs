//! One request's legacy spend, shared by the Python proxy and the Rust gateway.
//!
//! A [`LegacyCharge`] names who a request is billed to and the daily row it adds. Its
//! [`entries`](LegacyCharge::entries) are the balance postings and keyed daily rows the
//! proxy's spend queues hold, so neither host decides a key or a row's columns itself.
//!
//! [`DailyRow::new`] is the one place a daily row is built. A host hands it the request as its
//! spend log records it ([`DailyRequest`]) and the columns only the host can price
//! ([`DailyPricing`]); the date, the cache tokens and the request counts follow from those here.
//! [`SpendLogRow::legacy_charge`] reads the request off a written row, beside
//! [`SpendLogRow::ledger_columns`].

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use strum::VariantArray;

use crate::{AccountingSavings, SpendLogRow, SpendLogStatus};

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    strum::IntoStaticStr,
    strum::EnumString,
    strum::VariantArray,
)]
pub enum BalanceEntity {
    #[strum(serialize = "user")]
    User,
    #[strum(serialize = "end_user")]
    EndUser,
    #[strum(serialize = "key")]
    Key,
    #[strum(serialize = "team")]
    Team,
    #[strum(serialize = "team_member")]
    TeamMember,
    #[strum(serialize = "organization")]
    Organization,
    #[strum(serialize = "organization_member")]
    OrganizationMember,
    #[strum(serialize = "project")]
    Project,
    #[strum(serialize = "tag")]
    Tag,
    #[strum(serialize = "agent")]
    Agent,
    #[strum(serialize = "model_access_group")]
    ModelAccessGroup,
    #[strum(serialize = "customer_org")]
    CustomerOrg,
    #[strum(serialize = "customer_team")]
    CustomerTeam,
    #[strum(serialize = "customer_member")]
    CustomerMember,
    #[strum(serialize = "app")]
    App,
    #[strum(serialize = "app_group")]
    AppGroup,
    #[strum(serialize = "app_group_customer_org")]
    AppGroupCustomerOrg,
    #[strum(serialize = "app_customer_org")]
    AppCustomerOrg,
    #[strum(serialize = "app_customer_member")]
    AppCustomerMember,
}

impl BalanceEntity {
    pub fn field(self) -> &'static str {
        match self {
            Self::User => "user_list_transactions",
            Self::EndUser => "end_user_list_transactions",
            Self::Key => "key_list_transactions",
            Self::Team => "team_list_transactions",
            Self::TeamMember => "team_member_list_transactions",
            Self::Organization => "org_list_transactions",
            Self::OrganizationMember => "org_member_list_transactions",
            Self::Project => "project_list_transactions",
            Self::Tag => "tag_list_transactions",
            Self::Agent => "agent_list_transactions",
            Self::ModelAccessGroup => "model_access_group_list_transactions",
            Self::CustomerOrg => "customer_org_list_transactions",
            Self::CustomerTeam => "customer_team_list_transactions",
            Self::CustomerMember => "customer_member_list_transactions",
            Self::App => "app_list_transactions",
            Self::AppGroup => "app_group_list_transactions",
            Self::AppGroupCustomerOrg => "app_group_customer_org_list_transactions",
            Self::AppCustomerOrg => "app_customer_org_list_transactions",
            Self::AppCustomerMember => "app_customer_member_list_transactions",
        }
    }

    fn is_app(self) -> bool {
        matches!(
            self,
            Self::App
                | Self::AppGroup
                | Self::AppGroupCustomerOrg
                | Self::AppCustomerOrg
                | Self::AppCustomerMember
        )
    }
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BalanceTargets {
    pub api_key: Option<String>,
    pub user: Option<String>,
    pub proxy_budget_name: Option<String>,
    pub end_user: Option<String>,
    pub team_id: Option<String>,
    pub organization_id: Option<String>,
    pub member_user: Option<String>,
    pub project_id: Option<String>,
    pub agent_id: Option<String>,
    pub tags: Vec<String>,
    pub model_access_groups: Vec<String>,
}

impl BalanceTargets {
    pub fn postings(self) -> Vec<(BalanceEntity, String)> {
        let team_member = self
            .team_id
            .as_ref()
            .zip(self.member_user.as_ref())
            .map(|(team, user)| format!("team_id::{team}::user_id::{user}"));
        let org_member = self
            .organization_id
            .as_ref()
            .zip(self.member_user.as_ref())
            .map(|(org, user)| {
                use litellm_python_compat::urllib::quote;
                format!(
                    "organization_id::{}::user_id::{}",
                    quote(org, ""),
                    quote(user, "")
                )
            });
        [
            (BalanceEntity::Key, self.api_key),
            (BalanceEntity::User, self.user),
            (BalanceEntity::User, self.proxy_budget_name),
            (BalanceEntity::EndUser, self.end_user),
            (BalanceEntity::Team, self.team_id),
            (BalanceEntity::TeamMember, team_member),
            (BalanceEntity::Organization, self.organization_id),
            (BalanceEntity::OrganizationMember, org_member),
            (BalanceEntity::Project, self.project_id),
            (BalanceEntity::Agent, self.agent_id),
        ]
        .into_iter()
        .filter_map(|(entity, id)| Some((entity, id?)))
        .chain(
            self.tags
                .into_iter()
                .filter(|tag| !tag.is_empty())
                .map(|tag| (BalanceEntity::Tag, tag)),
        )
        .chain(
            self.model_access_groups
                .into_iter()
                .map(|group| (BalanceEntity::ModelAccessGroup, group)),
        )
        .collect()
    }
}

pub type Balances = BTreeMap<&'static str, BTreeMap<String, f64>>;

/// What a queued spend update names, Python's `Litellm_EntityType`. The proxy itself is one, and
/// no balance is kept for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpendEntity {
    Balance(BalanceEntity),
    Proxy,
}

impl SpendEntity {
    pub fn balance(self) -> Option<BalanceEntity> {
        match self {
            Self::Balance(entity) => Some(entity),
            Self::Proxy => None,
        }
    }
}

impl std::str::FromStr for SpendEntity {
    type Err = strum::ParseError;

    fn from_str(kind: &str) -> Result<Self, Self::Err> {
        match kind {
            "proxy" => Ok(Self::Proxy),
            _ => kind.parse().map(Self::Balance),
        }
    }
}

pub fn balances(updates: impl IntoIterator<Item = (BalanceEntity, String, f64)>) -> Balances {
    let mut result = Balances::new();
    for (entity, id, amount) in updates {
        *result
            .entry(entity.field())
            .or_default()
            .entry(id)
            .or_default() += amount;
    }
    let apps = BalanceEntity::VARIANTS
        .iter()
        .any(|entity| entity.is_app() && result.contains_key(entity.field()));
    for entity in BalanceEntity::VARIANTS {
        if apps || !entity.is_app() {
            result.entry(entity.field()).or_default();
        }
    }
    result
}

/// The columns every daily spend table holds for one request, Python's `BaseDailySpendTransaction`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DailyRow {
    pub date: String,
    pub api_key: String,
    pub model: Option<String>,
    pub model_group: Option<String>,
    pub mcp_namespaced_tool_name: Option<String>,
    pub custom_llm_provider: Option<String>,
    pub endpoint: Option<String>,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cache_read_input_tokens: i64,
    pub cache_creation_input_tokens: i64,
    pub compression_saved_tokens: i64,
    pub compression_savings_spend: f64,
    pub prompt_caching_savings_spend: f64,
    pub gateway_injected_caching_savings_spend: f64,
    #[serde(default)]
    pub autorouter_savings_spend: f64,
    #[serde(default)]
    pub guardrail_spend: f64,
    #[serde(default)]
    pub customer_margin_spend: f64,
    pub spend: f64,
    pub api_requests: i32,
    pub successful_requests: i32,
    pub failed_requests: i32,
    #[serde(default)]
    pub total_response_time_ms: i64,
    #[serde(default)]
    pub timed_requests: i32,
}

/// Who made a billed request, which decides what its daily row counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub enum Origin {
    /// A request the caller made: counted and timed.
    #[default]
    #[serde(rename = "caller")]
    Caller,
    /// A retry attempt billed on a row of its own: timed, but the caller made one request.
    #[serde(rename = "billed_retry")]
    BilledRetry,
    /// A call the proxy made for itself, such as an auto-router classifier or a shadow eval. It
    /// bills spend and tokens, but is neither counted nor timed, and credits no auto-router
    /// savings, since no caller sent it.
    #[serde(rename = "internal")]
    Internal,
}

/// The cache token counts of a logged `usage_object`, in either shape a provider reports them:
/// top-level counts, or an OpenAI-compatible `prompt_tokens_details`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct CacheUsage {
    pub cache_read_input_tokens: Option<i64>,
    pub cache_creation_input_tokens: Option<i64>,
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(default)]
pub struct PromptTokensDetails {
    pub cached_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub cache_creation_tokens: Option<i64>,
}

impl CacheUsage {
    fn read(self) -> i64 {
        counted(self.cache_read_input_tokens)
            .or(self.prompt_tokens_details.unwrap_or_default().cached_tokens)
            .unwrap_or_default()
    }

    fn creation(self) -> i64 {
        let details = self.prompt_tokens_details.unwrap_or_default();
        counted(self.cache_creation_input_tokens)
            .or(counted(details.cache_write_tokens))
            .or(counted(details.cache_creation_tokens))
            .unwrap_or_default()
    }
}

/// A count a provider reported, when it is not the zero some write beside the real one.
fn counted(tokens: Option<i64>) -> Option<i64> {
    tokens.filter(|tokens| *tokens != 0)
}

/// One billed request as its spend log records it.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DailyRequest {
    /// When the request started, as `datetime.isoformat()`. The row is dated by its day.
    pub start_time: String,
    pub api_key: String,
    pub model: Option<String>,
    pub model_group: Option<String>,
    pub mcp_namespaced_tool_name: Option<String>,
    pub custom_llm_provider: Option<String>,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub spend: f64,
    #[serde(default)]
    pub usage: CacheUsage,
    pub origin: Origin,
    pub status: SpendLogStatus,
    pub request_duration_ms: Option<i64>,
}

/// The columns of a daily row that follow from the host's pricing instead of the request alone.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DailyPricing {
    pub endpoint: Option<String>,
    pub compression_saved_tokens: i64,
    pub savings: AccountingSavings,
    pub guardrail_spend: f64,
    pub customer_margin_spend: f64,
}

impl DailyRow {
    pub fn new(request: DailyRequest, pricing: DailyPricing) -> Self {
        let successful = request.status == SpendLogStatus::Success;
        let counted = request.origin == Origin::Caller;
        let internal = request.origin == Origin::Internal;
        let timed = request
            .request_duration_ms
            .filter(|ms| !internal && successful && *ms >= 0);
        Self {
            date: request
                .start_time
                .split('T')
                .next()
                .unwrap_or_default()
                .to_owned(),
            api_key: request.api_key,
            model: request.model,
            model_group: request.model_group,
            mcp_namespaced_tool_name: request.mcp_namespaced_tool_name,
            custom_llm_provider: request.custom_llm_provider,
            endpoint: pricing.endpoint,
            prompt_tokens: request.prompt_tokens,
            completion_tokens: request.completion_tokens,
            cache_read_input_tokens: request.usage.read(),
            cache_creation_input_tokens: request.usage.creation(),
            compression_saved_tokens: pricing.compression_saved_tokens,
            compression_savings_spend: pricing.savings.compression,
            prompt_caching_savings_spend: pricing.savings.prompt_caching,
            gateway_injected_caching_savings_spend: pricing.savings.gateway_injected_caching,
            autorouter_savings_spend: if internal {
                0.0
            } else {
                pricing.savings.autorouter
            },
            guardrail_spend: pricing.guardrail_spend,
            customer_margin_spend: pricing.customer_margin_spend,
            spend: request.spend,
            api_requests: i32::from(counted),
            successful_requests: i32::from(counted && successful),
            failed_requests: i32::from(counted && !successful),
            total_response_time_ms: timed.unwrap_or_default(),
            timed_requests: i32::from(timed.is_some()),
        }
    }

    /// Adds the counts of `other`, a row of the same key, as the proxy's daily spend queue sums
    /// two updates of one key.
    fn absorb(&mut self, other: &Self) {
        let Self {
            date: _,
            api_key: _,
            model: _,
            model_group: _,
            mcp_namespaced_tool_name: _,
            custom_llm_provider: _,
            endpoint: _,
            prompt_tokens,
            completion_tokens,
            cache_read_input_tokens,
            cache_creation_input_tokens,
            compression_saved_tokens,
            compression_savings_spend,
            prompt_caching_savings_spend,
            gateway_injected_caching_savings_spend,
            autorouter_savings_spend,
            guardrail_spend,
            customer_margin_spend,
            spend,
            api_requests,
            successful_requests,
            failed_requests,
            total_response_time_ms,
            timed_requests,
        } = other;
        self.prompt_tokens += prompt_tokens;
        self.completion_tokens += completion_tokens;
        self.cache_read_input_tokens += cache_read_input_tokens;
        self.cache_creation_input_tokens += cache_creation_input_tokens;
        self.compression_saved_tokens += compression_saved_tokens;
        self.compression_savings_spend += compression_savings_spend;
        self.prompt_caching_savings_spend += prompt_caching_savings_spend;
        self.gateway_injected_caching_savings_spend += gateway_injected_caching_savings_spend;
        self.autorouter_savings_spend += autorouter_savings_spend;
        self.guardrail_spend += guardrail_spend;
        self.customer_margin_spend += customer_margin_spend;
        self.spend += spend;
        self.api_requests += api_requests;
        self.successful_requests += successful_requests;
        self.failed_requests += failed_requests;
        self.total_response_time_ms += total_response_time_ms;
        self.timed_requests += timed_requests;
    }

    fn key(&self, attribution: &DailyAttribution) -> Result<String, litellm_python_compat::Error> {
        use litellm_python_compat::json::{dumps, from_json};
        let endpoint = self.endpoint.as_deref().unwrap_or_default();
        let flat = |id: Option<&str>| {
            format!(
                "{}_{}_{}_{}_{}_{}",
                id.unwrap_or("None"),
                self.date,
                self.api_key,
                self.model.as_deref().unwrap_or("None"),
                self.custom_llm_provider.as_deref().unwrap_or("None"),
                endpoint
            )
        };
        match attribution {
            DailyAttribution::Team { id } => dumps(&from_json(serde_json::json!([
                id,
                self.date,
                self.api_key,
                self.model,
                self.custom_llm_provider,
                self.mcp_namespaced_tool_name,
                endpoint
            ]))),
            DailyAttribution::User { id } => Ok(flat(id.as_deref())),
            DailyAttribution::Org { id }
            | DailyAttribution::EndUser { id }
            | DailyAttribution::Agent { id }
            | DailyAttribution::Tag { id, .. } => Ok(flat(Some(id))),
        }
    }
}

/// The daily table a row lands in, the id it is billed under there, and the columns only that
/// table keys on.
#[derive(Clone, Debug, PartialEq, Deserialize, strum::IntoStaticStr)]
#[serde(tag = "table", deny_unknown_fields)]
pub enum DailyAttribution {
    #[serde(rename = "user")]
    #[strum(serialize = "user")]
    User { id: Option<String> },
    #[serde(rename = "team")]
    #[strum(serialize = "team")]
    Team { id: String },
    #[serde(rename = "org")]
    #[strum(serialize = "org")]
    Org { id: String },
    #[serde(rename = "end_user")]
    #[strum(serialize = "end_user")]
    EndUser { id: String },
    #[serde(rename = "agent")]
    #[strum(serialize = "agent")]
    Agent { id: String },
    #[serde(rename = "tag")]
    #[strum(serialize = "tag")]
    Tag {
        id: String,
        request_id: Option<String>,
    },
}

impl DailyAttribution {
    fn columns(&self) -> BTreeMap<&'static str, Option<String>> {
        match self {
            Self::User { id } => BTreeMap::from([("user_id", id.clone())]),
            Self::Team { id } => BTreeMap::from([("team_id", Some(id.clone()))]),
            Self::Org { id } => BTreeMap::from([("organization_id", Some(id.clone()))]),
            Self::EndUser { id } => BTreeMap::from([("end_user_id", Some(id.clone()))]),
            Self::Agent { id } => BTreeMap::from([("agent_id", Some(id.clone()))]),
            Self::Tag { id, request_id } => BTreeMap::from([
                ("tag", Some(id.clone())),
                ("request_id", request_id.clone()),
            ]),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DailyCharge {
    pub row: DailyRow,
    pub attributions: Vec<DailyAttribution>,
}

/// Who one request is billed to and the daily row it adds to each table it is attributed in.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LegacyCharge {
    pub targets: BalanceTargets,
    pub daily: Option<DailyCharge>,
}

/// What the writer resolved for one row before it is charged on the legacy path.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LegacyInput {
    /// The spend the row is stored with.
    pub spend: f64,
    pub targets: BalanceTargets,
    pub pricing: DailyPricing,
}

/// The part of a row's metadata its daily row reads.
#[derive(Default, Deserialize)]
#[serde(default)]
struct RowMetadata {
    usage_object: Option<CacheUsage>,
}

impl SpendLogRow {
    /// The row as the legacy writer's queues hold it: its spend posted to the targets, and a
    /// daily row for its user and team and for each organization, agent, end user and tag it
    /// names.
    pub fn legacy_charge(&self, legacy: LegacyInput) -> LegacyCharge {
        let LegacyInput {
            spend,
            targets,
            pricing,
        } = legacy;
        let attributions = [
            Some(DailyAttribution::User {
                id: Some(self.user.clone()),
            }),
            Some(DailyAttribution::Team {
                id: self.team_id.clone(),
            }),
            targets
                .organization_id
                .clone()
                .map(|id| DailyAttribution::Org { id }),
            self.agent_id
                .clone()
                .filter(|id| !id.is_empty())
                .map(|id| DailyAttribution::Agent { id }),
            (!self.end_user.is_empty()).then(|| DailyAttribution::EndUser {
                id: self.end_user.clone(),
            }),
        ]
        .into_iter()
        .flatten()
        .chain(
            targets
                .tags
                .iter()
                .enumerate()
                .filter(|(seen, tag)| !targets.tags[..*seen].contains(tag))
                .map(|(_, tag)| DailyAttribution::Tag {
                    id: tag.clone(),
                    request_id: Some(self.request_id.clone()),
                }),
        )
        .collect();
        let request = DailyRequest {
            start_time: self.start_time.clone(),
            api_key: self.api_key.clone(),
            model: Some(self.model.clone()),
            model_group: Some(self.model_group.clone()),
            mcp_namespaced_tool_name: self.mcp_namespaced_tool_name.clone(),
            custom_llm_provider: Some(self.custom_llm_provider.clone()),
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            spend,
            usage: serde_json::from_str::<RowMetadata>(&self.metadata)
                .unwrap_or_default()
                .usage_object
                .unwrap_or_default(),
            origin: Origin::Caller,
            status: self.status,
            request_duration_ms: self.request_duration_ms,
        };
        LegacyCharge {
            daily: Some(DailyCharge {
                row: DailyRow::new(request, pricing),
                attributions,
            }),
            targets,
        }
    }
}

/// A [`DailyRow`] with the columns of the table it is attributed in.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AttributedRow {
    #[serde(flatten)]
    row: DailyRow,
    #[serde(flatten)]
    columns: BTreeMap<&'static str, Option<String>>,
}

impl AttributedRow {
    /// Adds the counts of `other`, a row of the same table and key.
    pub fn absorb(&mut self, other: &Self) {
        self.row.absorb(&other.row);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DailyEntry {
    pub attribution: DailyAttribution,
    pub key: String,
    pub row: AttributedRow,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LegacyEntries {
    pub balances: Vec<(BalanceEntity, String)>,
    pub daily: Vec<DailyEntry>,
}

impl LegacyCharge {
    pub fn entries(self) -> Result<LegacyEntries, litellm_python_compat::Error> {
        let daily = self
            .daily
            .map(|DailyCharge { row, attributions }| {
                attributions
                    .into_iter()
                    .map(|attribution| {
                        Ok(DailyEntry {
                            key: row.key(&attribution)?,
                            row: AttributedRow {
                                row: row.clone(),
                                columns: attribution.columns(),
                            },
                            attribution,
                        })
                    })
                    .collect::<Result<Vec<_>, litellm_python_compat::Error>>()
            })
            .transpose()?
            .unwrap_or_default();
        Ok(LegacyEntries {
            balances: self.targets.postings(),
            daily,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::{fixture, rstest};
    use serde_json::json;

    #[rstest]
    #[case::proxy("proxy", Ok(None))]
    #[case::key("key", Ok(Some(BalanceEntity::Key)))]
    #[case::unknown("workspace", Err(strum::ParseError::VariantNotFound))]
    fn a_spend_entity_names_its_balance_or_none_and_refuses_an_unknown_kind(
        #[case] kind: &str,
        #[case] balance: Result<Option<BalanceEntity>, strum::ParseError>,
    ) {
        assert_eq!(
            kind.parse::<SpendEntity>().map(SpendEntity::balance),
            balance
        );
    }

    #[fixture]
    fn request() -> DailyRequest {
        DailyRequest {
            start_time: "2026-12-07T09:30:00+00:00".to_owned(),
            api_key: "hashed".to_owned(),
            model: Some("claude".to_owned()),
            model_group: Some("group".to_owned()),
            mcp_namespaced_tool_name: None,
            custom_llm_provider: Some("anthropic".to_owned()),
            prompt_tokens: 10,
            completion_tokens: 5,
            spend: 0.25,
            usage: CacheUsage::default(),
            origin: Origin::Caller,
            status: SpendLogStatus::Success,
            request_duration_ms: Some(120),
        }
    }

    #[fixture]
    fn pricing() -> DailyPricing {
        DailyPricing {
            endpoint: Some("/v1/messages".to_owned()),
            compression_saved_tokens: 7,
            savings: AccountingSavings {
                compression: 0.01,
                prompt_caching: 0.02,
                autorouter: 0.03,
                gateway_injected_caching: 0.04,
            },
            guardrail_spend: 0.05,
            customer_margin_spend: 0.06,
        }
    }

    #[fixture]
    fn row(request: DailyRequest, pricing: DailyPricing) -> DailyRow {
        DailyRow::new(request, pricing)
    }

    #[rstest]
    fn a_daily_row_holds_the_request_and_what_the_host_priced(row: DailyRow) {
        assert_eq!(
            json!(row),
            json!({
                "date": "2026-12-07",
                "api_key": "hashed",
                "model": "claude",
                "model_group": "group",
                "mcp_namespaced_tool_name": null,
                "custom_llm_provider": "anthropic",
                "endpoint": "/v1/messages",
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "compression_saved_tokens": 7,
                "compression_savings_spend": 0.01,
                "prompt_caching_savings_spend": 0.02,
                "gateway_injected_caching_savings_spend": 0.04,
                "autorouter_savings_spend": 0.03,
                "guardrail_spend": 0.05,
                "customer_margin_spend": 0.06,
                "spend": 0.25,
                "api_requests": 1,
                "successful_requests": 1,
                "failed_requests": 0,
                "total_response_time_ms": 120,
                "timed_requests": 1,
            })
        );
    }

    #[rstest]
    #[case::top_level(
        json!({"cache_read_input_tokens": 40, "cache_creation_input_tokens": 15}),
        (40, 15)
    )]
    #[case::details_beside_a_zero(
        json!({
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 7, "cache_write_tokens": 3}
        }),
        (7, 3)
    )]
    #[case::cache_creation_details(
        json!({"prompt_tokens_details": {"cache_creation_tokens": 9}}),
        (0, 9)
    )]
    #[case::cache_creation_beside_a_zero_write(
        json!({"prompt_tokens_details": {"cache_write_tokens": 0, "cache_creation_tokens": 9}}),
        (0, 9)
    )]
    #[case::null_details(json!({"prompt_tokens": 1, "prompt_tokens_details": null}), (0, 0))]
    #[case::no_cache(json!({}), (0, 0))]
    fn a_daily_row_counts_cache_tokens_in_either_usage_shape(
        request: DailyRequest,
        pricing: DailyPricing,
        #[case] usage: serde_json::Value,
        #[case] cached: (i64, i64),
    ) {
        let usage = serde_json::from_value(usage).expect("a usage object");
        let row = DailyRow::new(DailyRequest { usage, ..request }, pricing);
        assert_eq!(
            (row.cache_read_input_tokens, row.cache_creation_input_tokens),
            cached
        );
    }

    #[rstest]
    #[case::a_success(Origin::Caller, SpendLogStatus::Success, Some(120), (1, 1, 0, 120, 1), 0.03)]
    #[case::a_failure(Origin::Caller, SpendLogStatus::Failure, Some(120), (1, 0, 1, 0, 0), 0.03)]
    #[case::an_untimed_success(Origin::Caller, SpendLogStatus::Success, None, (1, 1, 0, 0, 0), 0.03)]
    #[case::a_negative_duration(Origin::Caller, SpendLogStatus::Success, Some(-1), (1, 1, 0, 0, 0), 0.03)]
    #[case::a_billed_retry(Origin::BilledRetry, SpendLogStatus::Success, Some(120), (0, 0, 0, 120, 1), 0.03)]
    #[case::an_internal_call(Origin::Internal, SpendLogStatus::Success, Some(120), (0, 0, 0, 0, 0), 0.0)]
    fn a_daily_row_counts_and_times_a_request_by_who_made_it(
        request: DailyRequest,
        pricing: DailyPricing,
        #[case] origin: Origin,
        #[case] status: SpendLogStatus,
        #[case] request_duration_ms: Option<i64>,
        #[case] counts: (i32, i32, i32, i64, i32),
        #[case] autorouter_savings: f64,
    ) {
        let row = DailyRow::new(
            DailyRequest {
                origin,
                status,
                request_duration_ms,
                ..request
            },
            pricing,
        );
        assert_eq!(
            (
                (
                    row.api_requests,
                    row.successful_requests,
                    row.failed_requests,
                    row.total_response_time_ms,
                    row.timed_requests
                ),
                row.autorouter_savings_spend,
                row.spend
            ),
            (counts, autorouter_savings, 0.25)
        );
    }

    #[rstest]
    #[case::a_request_column(json!({"surprise": 1}), json!({}))]
    #[case::an_origin(json!({"origin": "shadow"}), json!({}))]
    #[case::a_status(json!({"status": "pending"}), json!({}))]
    #[case::a_priced_column(json!({}), json!({"cache_cost": 0.1}))]
    fn a_daily_row_refuses_input_it_has_no_column_for(
        #[case] request: serde_json::Value,
        #[case] pricing: serde_json::Value,
    ) {
        let mut document = json!({
            "start_time": "2026-12-07T09:30:00",
            "api_key": "hashed",
            "model": null,
            "model_group": null,
            "mcp_namespaced_tool_name": "server-tool",
            "custom_llm_provider": null,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "spend": 0.0,
            "origin": "caller",
            "status": "success",
            "request_duration_ms": null,
        });
        let valid = serde_json::from_value::<DailyRequest>(document.clone()).is_ok();
        document
            .as_object_mut()
            .expect("a request object")
            .extend(request.as_object().expect("an object").clone());
        let refused = serde_json::from_value::<DailyRequest>(document).is_err()
            || serde_json::from_value::<DailyPricing>(pricing).is_err();
        assert_eq!((valid, refused), (true, true));
    }

    fn entry(row: DailyRow, attribution: DailyAttribution) -> (String, serde_json::Value) {
        let charge = LegacyCharge {
            targets: BalanceTargets::default(),
            daily: Some(DailyCharge {
                row,
                attributions: vec![attribution],
            }),
        };
        let entries = charge.entries().expect("a keyed row");
        let [entry] = <[DailyEntry; 1]>::try_from(entries.daily).expect("one row");
        (entry.key, json!(entry.row))
    }

    #[rstest]
    #[case::user(
        DailyAttribution::User { id: Some("u1".to_owned()) },
        "u1_2026-12-07_hashed_claude_anthropic_/v1/messages",
        json!({"user_id": "u1"})
    )]
    #[case::user_without_an_id(
        DailyAttribution::User { id: None },
        "None_2026-12-07_hashed_claude_anthropic_/v1/messages",
        json!({"user_id": null})
    )]
    #[case::org(
        DailyAttribution::Org { id: "o1".to_owned() },
        "o1_2026-12-07_hashed_claude_anthropic_/v1/messages",
        json!({"organization_id": "o1"})
    )]
    #[case::end_user(
        DailyAttribution::EndUser { id: "e1".to_owned() },
        "e1_2026-12-07_hashed_claude_anthropic_/v1/messages",
        json!({"end_user_id": "e1"})
    )]
    #[case::agent(
        DailyAttribution::Agent { id: "a1".to_owned() },
        "a1_2026-12-07_hashed_claude_anthropic_/v1/messages",
        json!({"agent_id": "a1"})
    )]
    #[case::tag(
        DailyAttribution::Tag { id: "prod".to_owned(), request_id: Some("r1".to_owned()) },
        "prod_2026-12-07_hashed_claude_anthropic_/v1/messages",
        json!({"tag": "prod", "request_id": "r1"})
    )]
    #[case::team(
        DailyAttribution::Team { id: "t1".to_owned() },
        r#"["t1", "2026-12-07", "hashed", "claude", "anthropic", null, "/v1/messages"]"#,
        json!({"team_id": "t1"})
    )]
    fn a_daily_row_is_keyed_and_attributed_by_its_table(
        row: DailyRow,
        #[case] attribution: DailyAttribution,
        #[case] key: &str,
        #[case] columns: serde_json::Value,
    ) {
        let (found, attributed) = entry(row.clone(), attribution);
        let mut expected = json!(row);
        expected
            .as_object_mut()
            .expect("a row object")
            .extend(columns.as_object().expect("a columns object").clone());
        assert_eq!((found.as_str(), attributed), (key, expected));
    }

    #[rstest]
    fn a_row_without_an_endpoint_keys_on_an_empty_one(row: DailyRow) {
        let row = DailyRow {
            endpoint: None,
            ..row
        };
        let (key, _) = entry(
            row,
            DailyAttribution::User {
                id: Some("u1".to_owned()),
            },
        );
        assert_eq!(key, "u1_2026-12-07_hashed_claude_anthropic_");
    }

    #[rstest]
    fn a_charge_posts_each_named_target_and_no_daily_row_without_one() {
        let charge = LegacyCharge {
            targets: BalanceTargets {
                api_key: Some("hashed".to_owned()),
                team_id: Some("t1".to_owned()),
                member_user: Some("u1".to_owned()),
                tags: vec!["prod".to_owned(), String::new()],
                model_access_groups: vec!["g1".to_owned()],
                ..BalanceTargets::default()
            },
            daily: None,
        };
        assert_eq!(
            charge.entries().expect("postings"),
            LegacyEntries {
                balances: vec![
                    (BalanceEntity::Key, "hashed".to_owned()),
                    (BalanceEntity::Team, "t1".to_owned()),
                    (
                        BalanceEntity::TeamMember,
                        "team_id::t1::user_id::u1".to_owned()
                    ),
                    (BalanceEntity::Tag, "prod".to_owned()),
                    (BalanceEntity::ModelAccessGroup, "g1".to_owned()),
                ],
                daily: Vec::new(),
            }
        );
    }

    #[rstest]
    #[case::a_row_column(json!({"surprise": 1}), json!({"table": "user", "id": "u1"}))]
    #[case::a_table(json!({}), json!({"table": "customer", "id": "c1"}))]
    #[case::a_table_column(json!({}), json!({"table": "user", "id": "u1", "ai_tool": ""}))]
    fn a_daily_charge_refuses_what_no_table_holds(
        row: DailyRow,
        #[case] extra: serde_json::Value,
        #[case] attribution: serde_json::Value,
    ) {
        let mut document = json!(row);
        document
            .as_object_mut()
            .expect("a row object")
            .extend(extra.as_object().expect("an object").clone());
        let charge = json!({"row": document, "attributions": [attribution]});
        assert!(serde_json::from_value::<DailyCharge>(charge).is_err());
    }

    #[rstest]
    fn a_daily_charge_reads_the_row_it_writes(row: DailyRow) {
        let charge = json!({"row": row, "attributions": [{"table": "tag", "id": "prod", "request_id": null}]});
        assert_eq!(
            serde_json::from_value::<DailyCharge>(charge).expect("a charge"),
            DailyCharge {
                row,
                attributions: vec![DailyAttribution::Tag {
                    id: "prod".to_owned(),
                    request_id: None
                }],
            }
        );
    }

    #[rstest]
    fn rows_of_one_key_sum_their_counts_and_keep_the_first_identity(request: DailyRequest) {
        let row = DailyRow::new(request, DailyPricing::default());
        let attributed = |row: DailyRow| AttributedRow {
            row,
            columns: DailyAttribution::User { id: None }.columns(),
        };
        let other = DailyRow {
            model_group: Some("other".to_owned()),
            prompt_tokens: 1,
            completion_tokens: 2,
            cache_read_input_tokens: 3,
            cache_creation_input_tokens: 4,
            compression_saved_tokens: 5,
            compression_savings_spend: 0.5,
            prompt_caching_savings_spend: 1.5,
            gateway_injected_caching_savings_spend: 2.5,
            autorouter_savings_spend: 3.5,
            guardrail_spend: 4.5,
            customer_margin_spend: 5.5,
            spend: 0.5,
            api_requests: 1,
            successful_requests: 0,
            failed_requests: 1,
            total_response_time_ms: 0,
            timed_requests: 0,
            ..row.clone()
        };
        let mut held = attributed(row.clone());
        held.absorb(&attributed(other));
        assert_eq!(
            held,
            attributed(DailyRow {
                prompt_tokens: 11,
                completion_tokens: 7,
                cache_read_input_tokens: 3,
                cache_creation_input_tokens: 4,
                compression_saved_tokens: 5,
                compression_savings_spend: 0.5,
                prompt_caching_savings_spend: 1.5,
                gateway_injected_caching_savings_spend: 2.5,
                autorouter_savings_spend: 3.5,
                guardrail_spend: 4.5,
                customer_margin_spend: 5.5,
                spend: 0.75,
                api_requests: 2,
                successful_requests: 1,
                failed_requests: 1,
                total_response_time_ms: 120,
                timed_requests: 1,
                ..row
            })
        );
    }

    fn logged(overrides: serde_json::Value) -> SpendLogRow {
        let mut row = json!({
            "request_id": "req",
            "call_type": "anthropic_messages",
            "api_key": "hashed",
            "spend": 0.5,
            "total_tokens": 3,
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "startTime": "2026-11-02T12:00:00+00:00",
            "endTime": "2026-11-02T12:00:01+00:00",
            "completionStartTime": null,
            "model": "claude",
            "model_id": "deployment",
            "model_group": "group",
            "mcp_namespaced_tool_name": null,
            "agent_id": null,
            "billing_agent_id": null,
            "api_base": "https://example.test",
            "user": "user",
            "metadata": "{}",
            "cache_hit": "False",
            "cache_key": "Cache OFF",
            "request_tags": "[]",
            "team_id": "",
            "organization_id": "",
            "end_user": "",
            "requester_ip_address": null,
            "custom_llm_provider": "anthropic",
            "messages": "[]",
            "response": "{}",
            "proxy_server_request": "{}",
            "session_id": null,
            "request_duration_ms": 1000,
            "status": "success",
            "litellm_call_id": null,
        });
        row.as_object_mut()
            .expect("a row object")
            .extend(overrides.as_object().expect("an object").clone());
        serde_json::from_value(row).expect("a spend log row")
    }

    fn charged(row: &SpendLogRow, targets: BalanceTargets) -> LegacyCharge {
        row.legacy_charge(LegacyInput {
            spend: 0.5,
            targets,
            pricing: DailyPricing::default(),
        })
    }

    #[rstest]
    #[case::a_success(
        json!({"metadata": r#"{"usage_object": {"cache_read_input_tokens": 40, "prompt_tokens_details": {"cache_write_tokens": 3}}}"#}),
        (40, 3),
        (1, 0, 1000, 1)
    )]
    #[case::a_failure(json!({"status": "failure"}), (0, 0), (0, 1, 0, 0))]
    #[case::metadata_that_is_no_object(json!({"metadata": "[]"}), (0, 0), (1, 0, 1000, 1))]
    fn a_logged_row_is_charged_as_the_request_it_records(
        #[case] overrides: serde_json::Value,
        #[case] cached: (i64, i64),
        #[case] counts: (i32, i32, i64, i32),
    ) {
        let daily = charged(&logged(overrides), BalanceTargets::default())
            .daily
            .expect("a daily charge")
            .row;
        assert_eq!(
            (
                (daily.date.as_str(), daily.api_key.as_str(), daily.spend),
                (
                    daily.prompt_tokens,
                    daily.completion_tokens,
                    daily.api_requests
                ),
                (
                    daily.cache_read_input_tokens,
                    daily.cache_creation_input_tokens
                ),
                (
                    daily.successful_requests,
                    daily.failed_requests,
                    daily.total_response_time_ms,
                    daily.timed_requests
                )
            ),
            (("2026-11-02", "hashed", 0.5), (1, 2, 1), cached, counts)
        );
    }

    #[rstest]
    #[case::a_key_alone(json!({}), BalanceTargets::default(), &["user", "team"])]
    #[case::every_association(
        json!({"agent_id": "agent", "end_user": "customer", "team_id": "team"}),
        BalanceTargets {
            organization_id: Some("org".to_owned()),
            tags: vec!["prod".to_owned(), "canary".to_owned()],
            ..BalanceTargets::default()
        },
        &["user", "team", "org", "agent", "end_user", "tag", "tag"]
    )]
    #[case::an_unnamed_agent(json!({"agent_id": ""}), BalanceTargets::default(), &["user", "team"])]
    #[case::a_tag_named_twice(
        json!({}),
        BalanceTargets {
            tags: vec!["User-Agent: curl".to_owned(), "User-Agent: curl".to_owned()],
            ..BalanceTargets::default()
        },
        &["user", "team", "tag"]
    )]
    fn a_logged_row_is_attributed_in_the_table_of_each_association_it_names(
        #[case] overrides: serde_json::Value,
        #[case] targets: BalanceTargets,
        #[case] tables: &[&str],
    ) {
        let found: Vec<&'static str> = charged(&logged(overrides), targets)
            .entries()
            .expect("keyed rows")
            .daily
            .iter()
            .map(|entry| (&entry.attribution).into())
            .collect();
        assert_eq!(found, tables);
    }

    #[rstest]
    fn a_logged_row_posts_to_the_targets_it_was_given() {
        let targets = BalanceTargets {
            api_key: Some("hashed".to_owned()),
            project_id: Some("project".to_owned()),
            model_access_groups: vec!["group".to_owned()],
            ..BalanceTargets::default()
        };
        assert_eq!(
            charged(&logged(json!({})), targets)
                .entries()
                .expect("postings")
                .balances,
            vec![
                (BalanceEntity::Key, "hashed".to_owned()),
                (BalanceEntity::Project, "project".to_owned()),
                (BalanceEntity::ModelAccessGroup, "group".to_owned()),
            ]
        );
    }

    #[rstest]
    fn balance_targets_refuse_an_unknown_target() {
        assert!(serde_json::from_value::<BalanceTargets>(json!({"api_keys": "hashed"})).is_err());
    }
}
