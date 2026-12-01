//! The gateway's answers to the spend log callback's host calls, the counterpart of the proxy's
//! `SpendLogHost` (`rust_spend_logger.py`) and the counter step's `_CounterHost`.
//!
//! A caller the gateway serves is the master key, a key that names no team, owner, project,
//! organization, budget or access group, or a JWT whose user, team and membership hold no budget or
//! access group, since `host/auth` and `admit` send any other to Python. So the caller's identity
//! is already whole and its charge debits no budget window, customer, access group or committed
//! counter. A lifetime counter's stored spend is read from its row (`Rows`), which a
//! spend reader seeds and floors a counter from too. A counter with no row of its own, as a tag's
//! is, starts from the spend the auth cache holds. The work Python does after a row is written
//! or charged, its alerts and the logging payload's cost have no counterpart here yet and are
//! answered with nothing.

use std::sync::Arc;

use chrono::DateTime;
use futures_util::future::{BoxFuture, join_all};
use litellm_auth_store::{KeyDatabase, TeamDatabase, UserDatabase};
use litellm_callbacks::{HostCall, HostFault, HostReply};
use litellm_callbacks_budgets::{CustomerWindow, RowSpend};
use litellm_callbacks_spend_log::host::{
    AccountingContext, AfterCharge, AfterWrite, BatchAccounting, EnrichKeyIdentity,
    FailedTrackingAlert, IncrementSearchFreeTier, LoggedCost,
};
use litellm_gateway_auth_core::{KeyHash, record::BudgetWindow};
use litellm_python_compat::Value as CachedValue;
use litellm_redis_store::{
    Number,
    auth_cache::{AuthCache, AuthObject},
    spend_counters::SpendCounter,
};
use litellm_repositories::{
    Database, EndUserRecord, EndUserRepository, KeyRepository, ObjectPermissionRepository,
    Organization, OrganizationRepository, Project, ProjectRepository, Side, SignIn, SpendLogOwner,
    SpendLogRepository, Team, TeamMembership, TeamMembershipRepository, TeamRepository, User,
    UserRepository,
};
use litellm_spend_log_row::AccountingWindow;
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};

use super::auth::{budget_windows, key_budget_windows};
use crate::callbacks::{hosted::HostCallHandler, windows};

/// The counter step's host calls, which `litellm-callbacks-budgets` names but does not export.
const BUDGET_WINDOWS: &str = "budget_windows";
const STORED_SPEND: &str = "stored_spend";
const CACHED_SPEND: &str = "cached_spend";

#[derive(Deserialize)]
struct KeyIdentity {
    key_alias: Option<String>,
    user_id: Option<String>,
    team_id: Option<String>,
    org_id: Option<String>,
    project_id: Option<String>,
}

/// A request that asks one answer of each of its entries.
#[derive(Deserialize)]
struct Entities {
    entities: Vec<WindowEntity>,
}

#[derive(Deserialize)]
struct WindowEntity {
    entity_type: windows::Entity,
    entity_id: String,
}

#[derive(Deserialize)]
struct AccountingRequest {
    token: Option<String>,
    team_id: Option<String>,
    user_id: Option<String>,
    charges: bool,
    built: Option<BuiltAccountingRow>,
    #[serde(default)]
    customer_windows: Vec<AccountingWindow>,
}

#[derive(Deserialize)]
struct BuiltAccountingRow {
    metadata: String,
}

#[derive(Default, Deserialize)]
struct CustomerAttribution {
    user_api_key_customer_org_id: Option<String>,
    user_api_key_customer_team_id: Option<String>,
    user_api_key_customer_member_id: Option<String>,
}

impl CustomerAttribution {
    fn entities(self) -> Vec<(String, Option<String>)> {
        [
            ("customer_org_id", self.user_api_key_customer_org_id),
            ("customer_team_id", self.user_api_key_customer_team_id),
            ("customer_member_id", self.user_api_key_customer_member_id),
        ]
        .into_iter()
        .filter(|(_, id)| id.is_some())
        .map(|(key, id)| (key.to_owned(), id))
        .collect()
    }
}
#[derive(Deserialize)]
struct Sources {
    sources: Vec<Vec<AuthObject>>,
}

#[derive(Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
enum StoredCounter {
    Entity {
        counter_key: String,
    },
    Window {
        entity_type: String,
        entity_id: String,
        window_duration: Option<String>,
        window_start: String,
    },
}

#[derive(Deserialize)]
struct StoredSpend {
    counters: Vec<StoredCounter>,
}

#[derive(Deserialize)]
struct Alert {
    error_message: String,
    failing_model: String,
}

/// `entry["spend"] or 0.0` of a cached object.
fn spend(entry: &CachedValue) -> f64 {
    let CachedValue::Dict(members) = entry else {
        return 0.0;
    };
    members
        .iter()
        .find(|(name, _)| matches!(name, CachedValue::Str(name) if name == "spend"))
        .and_then(|(_, spend)| Number::from_value(spend))
        .map_or(0.0, Number::as_f64)
}

fn parse_request<T: DeserializeOwned>(request: Value) -> Result<T, HostFault> {
    serde_json::from_value(request).map_err(|error| HostFault::Malformed(error.to_string()))
}

/// The rows a lifetime counter's spend is stored in, read as `SpendCounterReseed.from_db` and
/// `end_user_from_db` read them: the key, team, user, team member, organization, project and end
/// user rows. A budget window, a committed twin and every other counter have no row here.
pub struct Rows {
    keys: Arc<KeyRepository>,
    teams: TeamRepository,
    users: UserRepository,
    members: TeamMembershipRepository,
    orgs: OrganizationRepository,
    projects: ProjectRepository,
    end_users: EndUserRepository,
    spend_logs: SpendLogRepository,
    key_auth: KeyDatabase,
    team_auth: TeamDatabase,
    user_auth: UserDatabase,
}

impl Rows {
    pub fn new(database: Database) -> Self {
        let keys = Arc::new(KeyRepository::new(database.clone()));
        Self {
            keys: keys.clone(),
            teams: TeamRepository::new(database.clone()),
            users: UserRepository::new(database.clone()),
            members: TeamMembershipRepository::new(database.clone()),
            orgs: OrganizationRepository::new(database.clone()),
            projects: ProjectRepository::new(database.clone()),
            end_users: EndUserRepository::new(database.clone()),
            key_auth: KeyDatabase::new(
                keys,
                Arc::new(ObjectPermissionRepository::new(database.clone())),
            ),
            team_auth: TeamDatabase::new(
                Arc::new(TeamRepository::new(database.clone())),
                Arc::new(ObjectPermissionRepository::new(database.clone())),
            ),
            user_auth: UserDatabase::new(Arc::new(UserRepository::new(database.clone()))),
            spend_logs: SpendLogRepository::new(database),
        }
    }

    async fn windows(&self, entity: windows::Entity, id: &str) -> Vec<BudgetWindow> {
        let entries = match entity {
            windows::Entity::Key => {
                return match self.key_auth.find_key(&KeyHash::new(id), Side::Read).await {
                    Ok(key) => key
                        .and_then(|key| key_budget_windows(&key).ok())
                        .unwrap_or_default(),
                    Err(error) => {
                        tracing::warn!(%error, "Budget windows could not be read");
                        Vec::new()
                    }
                };
            }
            windows::Entity::Team => self
                .team_auth
                .find_with_object_permission(id, Side::Read)
                .await
                .map(|team| team.and_then(|team| team.budget_limits)),
            windows::Entity::User => self
                .user_auth
                .find_by_id(id, Side::Read)
                .await
                .map(|user| user.and_then(|user| user.budget_limits)),
        };
        let entries = match entries {
            Ok(entries) => entries,
            Err(error) => {
                tracing::warn!(%error, "Budget windows could not be read");
                return Vec::new();
            }
        };
        budget_windows(entries.as_deref()).unwrap_or_default()
    }

    /// The spend `counter`'s row holds, `None` without a row or when the read failed.
    async fn find_spend(&self, counter: &SpendCounter) -> Option<f64> {
        let read = match counter {
            SpendCounter::Key {
                token,
                window: None,
            } => self
                .keys
                .find(token, Side::Read)
                .await
                .map(|key| key.map(|key| key.view().spend)),
            SpendCounter::Team {
                team_id,
                window: None,
            } => self
                .teams
                .find_with_model_aliases(team_id, Side::Read)
                .await
                .map(|team| team.as_ref().map(Team::spend)),
            SpendCounter::User(user_id) => self
                .users
                .find(&SignIn::by_id(user_id), Side::Read)
                .await
                .map(|user| user.as_ref().map(User::spend)),
            SpendCounter::TeamMember { user_id, team_id } => self
                .members
                .find_with_budget(user_id, team_id, Side::Read)
                .await
                .map(|member| member.as_ref().map(TeamMembership::spend)),
            SpendCounter::Org(organization_id) => self
                .orgs
                .find_with_optional_budget(organization_id, false)
                .await
                .map(|org| org.as_ref().map(Organization::spend)),
            SpendCounter::Project(project_id) => self
                .projects
                .find_with_budget(project_id)
                .await
                .map(|project| project.as_ref().map(Project::spend)),
            SpendCounter::EndUser(end_user_id) => self
                .end_users
                .find_with_budget_and_object_permission(end_user_id)
                .await
                .map(|end_user| end_user.as_ref().map(EndUserRecord::spend)),
            _ => return None,
        };
        read.unwrap_or_else(|error| {
            tracing::warn!(error = %litellm_error::Report::new(&error), "a spend counter's stored spend could not be read");
            None
        })
    }
}

impl RowSpend for Rows {
    fn find_spend<'a>(&'a self, counter: &'a SpendCounter) -> BoxFuture<'a, Option<f64>> {
        Box::pin(self.find_spend(counter))
    }

    fn window<'a>(
        &'a self,
        counter: &'a SpendCounter,
        start: &'a str,
    ) -> BoxFuture<'a, Option<f64>> {
        Box::pin(async move {
            let (owner, entity, id, duration) = match counter {
                SpendCounter::Key {
                    token,
                    window: Some(window),
                } => (SpendLogOwner::Key, "key", token, window),
                SpendCounter::Team {
                    team_id,
                    window: Some(window),
                } => (SpendLogOwner::Team, "team", team_id, window),
                SpendCounter::UserWindow { user_id, window } => {
                    (SpendLogOwner::User, "user", user_id, window)
                }
                _ => return None,
            };
            self.spend_logs
                .window_seed(
                    Some(owner),
                    entity,
                    id,
                    Some(duration),
                    DateTime::parse_from_rfc3339(start).ok()?.to_utc(),
                )
                .await
                .ok()
                .flatten()
        })
    }

    fn customer_window<'a>(&'a self, window: &'a CustomerWindow) -> BoxFuture<'a, Option<f64>> {
        Box::pin(async move {
            let start = DateTime::parse_from_rfc3339(window.window_start.as_deref()?)
                .ok()?
                .to_utc();
            self.spend_logs
                .window_seed(
                    None,
                    &window.entity_type,
                    &window.entity_id,
                    window.window_duration.as_deref(),
                    start,
                )
                .await
                .ok()
                .flatten()
        })
    }
}

/// Answers the spend log callback's host calls from the gateway's database and auth cache, each
/// `None` when no database is configured.
pub struct RustSpendLogHost {
    rows: Option<Arc<Rows>>,
    cache: Option<Arc<AuthCache>>,
}

impl RustSpendLogHost {
    pub fn new(rows: Option<Arc<Rows>>, cache: Option<Arc<AuthCache>>) -> Self {
        Self { rows, cache }
    }

    /// `_get_source_cache_base_spend`: the spend on the first of `sources` the auth cache holds,
    /// and nothing when it holds none. A read that fails is a miss, as it is to Python's cache.
    async fn get_source_cache_base_spend(&self, sources: Vec<AuthObject>) -> f64 {
        let Some(cache) = &self.cache else {
            return 0.0;
        };
        for source in &sources {
            match cache.get(None, source).await {
                Ok(Some(entry)) => return spend(&entry),
                Ok(None) => {}
                Err(error) => {
                    tracing::warn!(error = %litellm_error::Report::new(&error), key = source.key(), "a cached object's spend could not be read");
                }
            }
        }
        0.0
    }

    async fn find_stored_spend(&self, counter: StoredCounter) -> Option<f64> {
        let rows = self.rows.as_ref()?;
        match counter {
            StoredCounter::Entity { counter_key } => {
                rows.find_spend(&SpendCounter::parse(&counter_key).ok()?)
                    .await
            }
            StoredCounter::Window {
                entity_type,
                entity_id,
                window_duration,
                window_start,
            } => {
                let (entity_type, owner) = match entity_type.as_str() {
                    "Key" => ("key", Some(SpendLogOwner::Key)),
                    "Team" => ("team", Some(SpendLogOwner::Team)),
                    "User" => ("user", Some(SpendLogOwner::User)),
                    "customer_org"
                    | "customer_team"
                    | "customer_member"
                    | "app"
                    | "app_customer_org"
                    | "app_customer_member"
                    | "app_group"
                    | "app_group_customer_org" => (entity_type.as_str(), None),
                    _ => return None,
                };
                rows.spend_logs
                    .window_seed(
                        owner,
                        entity_type,
                        &entity_id,
                        window_duration.as_deref(),
                        DateTime::parse_from_rfc3339(&window_start).ok()?.to_utc(),
                    )
                    .await
                    .ok()
                    .flatten()
            }
        }
    }

    async fn reply(&self, call: &'static str, request: Value) -> HostReply {
        match call {
            EnrichKeyIdentity::NAME => {
                let known: KeyIdentity = parse_request(request)?;
                Ok(json!({
                    "key_alias": known.key_alias,
                    "user_id": known.user_id,
                    "team_id": known.team_id,
                    "org_id": known.org_id,
                    "project_id": known.project_id,
                }))
            }
            AccountingContext::NAME => {
                let asked: AccountingRequest = parse_request(request)?;
                let Some(rows) = self.rows.as_ref().filter(|_| asked.charges) else {
                    return Ok(json!({}));
                };
                let now = jiff::Timestamp::now();
                let customer_entities = asked
                    .built
                    .as_ref()
                    .and_then(|row| serde_json::from_str::<CustomerAttribution>(&row.metadata).ok())
                    .unwrap_or_default()
                    .entities();
                let customer_windows = asked
                    .customer_windows
                    .iter()
                    .filter_map(|window| {
                        let scope = window.entity_type.parse().ok()?;
                        Some(CustomerWindow {
                            counter_key: SpendCounter::customer_window(
                                scope,
                                &window.entity_id,
                                &window.window_duration,
                                window.window_start.parse().ok()?,
                            ),
                            entity_type: window.entity_type.clone(),
                            entity_id: window.entity_id.clone(),
                            window_duration: Some(window.window_duration.clone()),
                            window_start: Some(window.window_start.clone()),
                        })
                    })
                    .collect::<Vec<_>>();
                let accounting = join_all(
                    [
                        (windows::Entity::Key, asked.token),
                        (windows::Entity::Team, asked.team_id),
                        (windows::Entity::User, asked.user_id),
                    ]
                    .into_iter()
                    .filter_map(|(entity, id)| Some((entity, id?)))
                    .map(|(entity, entity_id)| async move {
                        rows.windows(entity, &entity_id)
                            .await
                            .into_iter()
                            .filter_map(|window| {
                                window.reset_at?;
                                Some(AccountingWindow {
                                    entity_type: <&str>::from(entity).to_owned(),
                                    entity_id: entity_id.clone(),
                                    window_start: windows::start(&window, now)?.to_string(),
                                    window_duration: window.budget_duration,
                                    reset_at: None,
                                })
                            })
                            .collect::<Vec<_>>()
                    }),
                )
                .await
                .into_iter()
                .flatten()
                .chain(asked.customer_windows)
                .collect::<Vec<_>>();
                Ok(
                    json!({ "windows": accounting, "customer_entities": customer_entities, "customer_windows": customer_windows }),
                )
            }
            BUDGET_WINDOWS => {
                let asked: Entities = parse_request(request)?;
                let now = jiff::Timestamp::now();
                let windows = join_all(asked.entities.into_iter().map(|entity| async move {
                    let Some(rows) = &self.rows else {
                        return Vec::new();
                    };
                    rows.windows(entity.entity_type, &entity.entity_id)
                        .await
                        .into_iter()
                        .map(|window| {
                            let start = windows::start(&window, now).map(|start| start.to_string());
                            json!({
                                "budget_duration": window.budget_duration,
                                "window_start": start,
                            })
                        })
                        .collect::<Vec<_>>()
                }))
                .await;
                Ok(json!(windows))
            }
            STORED_SPEND => {
                let body: StoredSpend = parse_request(request)?;
                let stored = join_all(
                    body.counters
                        .into_iter()
                        .map(|counter| self.find_stored_spend(counter)),
                );
                Ok(json!(stored.await))
            }
            CACHED_SPEND => {
                let body: Sources = parse_request(request)?;
                let cached = join_all(
                    body.sources
                        .into_iter()
                        .map(|sources| self.get_source_cache_base_spend(sources)),
                );
                Ok(json!(cached.await))
            }
            FailedTrackingAlert::NAME => {
                let alert: Alert = parse_request(request)?;
                tracing::error!(
                    failing_model = alert.failing_model,
                    "{}",
                    alert.error_message
                );
                Ok(Value::Null)
            }
            AfterWrite::NAME
            | AfterCharge::NAME
            | LoggedCost::NAME
            | BatchAccounting::NAME
            | IncrementSearchFreeTier::NAME => Ok(Value::Null),
            other => Err(HostFault::Malformed(format!(
                "the gateway answers no {other} host call"
            ))),
        }
    }
}

impl HostCallHandler for RustSpendLogHost {
    fn handle(&self, call: &'static str, request: Value) -> BoxFuture<'_, HostReply> {
        Box::pin(self.reply(call, request))
    }
}

#[cfg(test)]
mod tests {
    use litellm_callbacks::{ErasedCallback, Field, FieldSet, FieldValues, Hook, HookInput};
    use litellm_callbacks_budgets::Budgets;
    use litellm_callbacks_spend_log::{SpendLogCallback, SpendLogParts};
    use litellm_redaction::TokenRedactor;
    use litellm_redis_store::spend_counters::SpendCounters;
    use litellm_repositories::SpendLogWrite;
    use litellm_spend_log_writer::{LedgerStore, SpendLogFlusher, SpendLogWriter, WriterSettings};
    use rstest::rstest;

    use litellm_gateway_auth_core::Token;

    use super::*;
    use crate::{callbacks::hosted, host::auth::keys::Held};

    const TOKEN: &str = "sk-stored";
    const KEY: &str = "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb";

    struct Store;

    impl LedgerStore for Store {
        async fn insert(&self, writes: &[SpendLogWrite]) -> Result<usize, litellm_db::Error> {
            Ok(writes.len())
        }
    }

    /// A served call's `spend_log_input` as the gateway builds it, for a key with no owner.
    fn served() -> Value {
        let at = json!({"raw": "2026-11-18T11:06:40", "utc": "2026-11-18T11:06:40+00:00"});
        json!({
            "kind": "success",
            "identity": {"token": KEY, "user_id": null, "key_alias": "ci"},
            "call_type": "anthropic_messages",
            "stream": false,
            "stream_complete": false,
            "row": {"row": {
                "call_type": "anthropic_messages",
                "cache_hit": false,
                "now": 1_795_000_000.0,
                "fallback_session_id": "session-1",
                "start_time": at,
                "end_time": at,
                "completion_start_time": at,
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                "metadata": {
                    "user_api_key": KEY,
                    "user_api_key_hash": KEY,
                    "user_api_key_alias": "ci",
                    "user_api_key_request_route": "/v1/messages",
                    "model_group": "claude",
                    "model_info": {"id": "claude-a"},
                    "deployment": "anthropic/claude-haiku-5-5",
                    "status": "success",
                },
                "litellm_params": {"litellm_call_id": "call-1"},
                "kwargs": {
                    "model": "anthropic/claude-haiku-5-5",
                    "custom_llm_provider": "anthropic",
                    "litellm_call_id": "call-1",
                    "litellm_trace_id": "trace-1",
                },
                "cache_key": "Cache OFF",
            }},
        })
    }

    fn input(cost: Option<f64>) -> HookInput {
        input_of(served(), cost)
    }

    fn input_of(served: Value, cost: Option<f64>) -> HookInput {
        let reads = FieldSet::of(&[
            Field::Outcome,
            Field::SpendLogInput,
            Field::SpendLogId,
            Field::Cost,
            Field::BudgetReservation,
        ]);
        let fields = FieldValues::new(reads)
            .with(Field::Outcome, json!("success"))
            .with(Field::SpendLogInput, served)
            .with(Field::SpendLogId, json!({"id": "msg_1"}));
        let fields = match cost {
            Some(cost) => fields.with(Field::Cost, json!({"response_cost": cost})),
            None => fields,
        };
        HookInput {
            hook: Hook::AttemptEnded,
            fields,
            call: None,
        }
    }

    struct Charged {
        rows: Vec<Value>,
        key_spend: Option<f64>,
    }

    /// One success through the spend log callback with this host answering it.
    async fn charge(cost: Option<f64>) -> Charged {
        let counters = Arc::new(SpendCounters::new(None));
        let rows = charged_on(&counters, &RustSpendLogHost::new(None, None), input(cost)).await;
        let counter = SpendCounter::Key {
            token: KEY.to_owned(),
            window: None,
        };
        Charged {
            rows,
            key_spend: counters.get_local(&counter).unwrap().map(Number::as_f64),
        }
    }

    /// The rows one success queues, charged on `counters` with `host` answering its host calls.
    async fn charged_on(
        counters: &Arc<SpendCounters>,
        host: &RustSpendLogHost,
        input: HookInput,
    ) -> Vec<Value> {
        let writer = Arc::new(SpendLogWriter::new(
            SpendLogFlusher::new(Store, WriterSettings::default()),
            || {},
        ));
        let callback = Arc::new(SpendLogCallback::new(SpendLogParts {
            writer: writer.clone(),
            budgets: Arc::new(Budgets::new(counters.clone())),
            tokens: Arc::new(TokenRedactor::new(0, Vec::new())),
        }));
        hosted::turn(callback as Arc<dyn ErasedCallback>, input, None, host)
            .await
            .unwrap();
        writer
            .take(10)
            .iter()
            .map(|row| serde_json::from_str(&row.to_json()).unwrap())
            .collect()
    }

    #[rstest]
    #[tokio::test]
    async fn a_priced_call_is_written_and_charged_to_its_key() {
        let charged = charge(Some(0.25)).await;
        let row = &charged.rows[0];
        assert_eq!(
            (
                charged.rows.len(),
                row["request_id"].clone(),
                row["api_key"].clone(),
                row["spend"].clone(),
                row["total_tokens"].clone(),
                charged.key_spend,
            ),
            (
                1,
                json!("msg_1"),
                json!(KEY),
                json!(0.25),
                json!(12),
                Some(0.25)
            )
        );
    }

    #[rstest]
    #[tokio::test]
    async fn an_unpriced_call_is_neither_written_nor_charged() {
        let charged = charge(None).await;
        assert_eq!((charged.rows.len(), charged.key_spend), (0, None));
    }

    /// A tag has no row the counter step reads, so its cold counter starts from the spend the auth
    /// cache holds for the tag, as the proxy's does.
    #[rstest]
    #[case::that_the_cache_does_not_hold(None, 0.25)]
    #[case::that_the_cache_holds_with_what_it_spent(Some(12.5), 12.75)]
    #[tokio::test]
    async fn a_call_is_charged_to_each_tag_it_carries(
        #[case] cached: Option<f64>,
        #[case] spent: f64,
    ) {
        let cache = crate::host::auth::keys::memory_cache();
        if let Some(spend) = cached {
            let tag =
                litellm_python_compat::json::from_json(json!({"tag_name": "paid", "spend": spend}));
            cache
                .set(None, &AuthObject::Tag("paid".to_owned()), tag, None)
                .await
                .unwrap();
        }
        let mut served = served();
        served["row"]["row"]["metadata"]["tags"] = json!(["paid", "eu"]);
        let counters = Arc::new(SpendCounters::new(None));
        let host = RustSpendLogHost::new(None, Some(cache));

        let rows = charged_on(&counters, &host, input_of(served, Some(0.25))).await;

        let spend = |tag: &str| {
            counters
                .get_local(&SpendCounter::Tag(tag.to_owned()))
                .unwrap()
                .map(Number::as_f64)
        };
        assert_eq!(
            (rows[0]["request_tags"].clone(), spend("paid"), spend("eu")),
            (json!(r#"["paid", "eu"]"#), Some(spent), Some(0.25))
        );
    }

    const ROWS: &str = r#"
        INSERT INTO "LiteLLM_TeamTable" (team_id, spend) VALUES ('team', 2.5);
        INSERT INTO "LiteLLM_UserTable" (user_id, spend) VALUES ('user', 3.5);
        INSERT INTO "LiteLLM_TeamMembership" (user_id, team_id, spend) VALUES ('user', 'team', 4.5);
        INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) VALUES ('budget', 'test', 'test');
        INSERT INTO "LiteLLM_OrganizationTable" (organization_id, organization_alias, budget_id, created_by, updated_by, spend)
            VALUES ('org', 'org', 'budget', 'test', 'test', 5.5);
        INSERT INTO "LiteLLM_ProjectTable" (project_id, created_by, updated_by, spend) VALUES ('project', 'test', 'test', 6.5);
        INSERT INTO "LiteLLM_EndUserTable" (user_id, spend) VALUES ('customer', 7.5);
    "#;

    /// Every lifetime counter starts from the spend its row holds, through the spend log's host
    /// call and a spend reader's row read alike. A budget window, a counter whose row is gone and
    /// one with no row at all start from nothing.
    #[rstest]
    #[tokio::test]
    async fn a_lifetime_counter_starts_from_the_spend_its_row_holds() {
        let held = Held::holding(TOKEN, json!({"spend": 1.5})).await;
        held.execute(ROWS).await;
        let rows = Arc::new(Rows::new(held.database()));
        let host = RustSpendLogHost::new(Some(rows.clone()), None);
        let key = Token::new(TOKEN).hash().as_str().to_owned();
        let counters = [
            format!("spend:key:{key}"),
            "spend:team:team".to_owned(),
            "spend:user:user".to_owned(),
            "spend:team_member:user:team".to_owned(),
            "spend:org:org".to_owned(),
            "spend:project:project".to_owned(),
            "spend:end_user:customer".to_owned(),
            format!("spend:key:{key}:window:1d"),
            "spend:team:gone".to_owned(),
            "spend:tag:prod".to_owned(),
        ];
        let request = json!({"counters": counters
            .iter()
            .map(|counter_key| json!({"source": "entity", "counter_key": counter_key}))
            .chain([json!({
                "source": "window",
                "entity_type": "customer_member",
                "entity_id": "missing",
                "window_duration": null,
                "window_start": "2026-01-02T00:00:00Z",
            })])
            .collect::<Vec<_>>()});
        let member = SpendCounter::parse("spend:team_member:user:team").unwrap();

        assert_eq!(
            (
                host.reply(STORED_SPEND, request).await.unwrap(),
                rows.find_spend(&member).await,
            ),
            (
                json!([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, null, null, null, null]),
                Some(4.5),
            )
        );
    }

    #[rstest]
    #[case::maintained("Team", "2026-01-02T00:00:00Z", 9.5)]
    #[case::stale("Team", "2026-01-03T00:00:00Z", 3.5)]
    #[case::missing_customer("customer_member", "2026-01-03T00:00:00Z", 0.0)]
    #[tokio::test]
    async fn a_window_reseeds_from_its_current_row_or_the_spend_logs(
        #[case] entity_type: &str,
        #[case] window_start: &str,
        #[case] spend: f64,
    ) {
        let held = Held::holding(TOKEN, json!({})).await;
        held.execute(r#"
            INSERT INTO "LiteLLM_BudgetWindowSpend"
                (entity_type, entity_id, window_duration, window_start, spend, updated_at)
            VALUES ('team', 'team', '1d', '2026-01-02', 9.5, '2026-01-02');
            INSERT INTO "LiteLLM_SpendLogs"
                (request_id, call_type, api_key, team_id, spend, "startTime", "endTime", updated_at)
            VALUES ('window', 'messages', 'key', 'team', 3.5, '2026-01-03', '2026-01-03', '2026-01-03');
        "#).await;
        let host = RustSpendLogHost::new(Some(Arc::new(Rows::new(held.database()))), None);

        let request = json!({"counters": [{
            "source": "window",
            "entity_type": entity_type,
            "entity_id": "team",
            "window_duration": "1d",
            "window_start": window_start,
        }]});

        assert_eq!(
            host.reply(STORED_SPEND, request).await.unwrap(),
            json!([spend])
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_host_call_the_gateway_does_not_know_is_refused() {
        let host = RustSpendLogHost::new(None, None);
        assert!(matches!(
            host.reply("reseed_counter", json!({})).await,
            Err(HostFault::Malformed(_))
        ));
    }
}
