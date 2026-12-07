//! One request's legacy spend, shared by the Python proxy and the Rust gateway.
//!
//! A [`LegacyCharge`] names who a request is billed to and the daily row it adds. Its
//! [`entries`](LegacyCharge::entries) are the balance postings and keyed daily rows the
//! proxy's spend queues hold, so neither host decides a key or a row's columns itself.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use strum::VariantArray;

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

impl DailyRow {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct DailyCounts {
    pub api_requests: i32,
    pub successful_requests: i32,
    pub failed_requests: i32,
    pub total_response_time_ms: i64,
    pub timed_requests: i32,
}

impl DailyCounts {
    pub fn new(caller_request: bool, successful: bool, duration_ms: Option<i64>) -> Self {
        Self {
            api_requests: i32::from(caller_request),
            successful_requests: i32::from(caller_request && successful),
            failed_requests: i32::from(caller_request && !successful),
            total_response_time_ms: duration_ms.unwrap_or_default(),
            timed_requests: i32::from(duration_ms.is_some()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::{fixture, rstest};
    use serde_json::json;

    #[fixture]
    fn row() -> DailyRow {
        let DailyCounts {
            api_requests,
            successful_requests,
            failed_requests,
            total_response_time_ms,
            timed_requests,
        } = DailyCounts::new(true, true, Some(120));
        DailyRow {
            date: "2026-12-07".to_owned(),
            api_key: "hashed".to_owned(),
            model: Some("claude".to_owned()),
            model_group: Some("group".to_owned()),
            mcp_namespaced_tool_name: None,
            custom_llm_provider: Some("anthropic".to_owned()),
            endpoint: Some("/v1/messages".to_owned()),
            prompt_tokens: 10,
            completion_tokens: 5,
            cache_read_input_tokens: 0,
            cache_creation_input_tokens: 0,
            compression_saved_tokens: 0,
            compression_savings_spend: 0.0,
            prompt_caching_savings_spend: 0.0,
            gateway_injected_caching_savings_spend: 0.0,
            autorouter_savings_spend: 0.0,
            guardrail_spend: 0.0,
            customer_margin_spend: 0.0,
            spend: 0.25,
            api_requests,
            successful_requests,
            failed_requests,
            total_response_time_ms,
            timed_requests,
        }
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
    fn rows_of_one_key_sum_their_counts_and_keep_the_first_identity(row: DailyRow) {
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

    #[rstest]
    fn balance_targets_refuse_an_unknown_target() {
        assert!(serde_json::from_value::<BalanceTargets>(json!({"api_keys": "hashed"})).is_err());
    }
}
