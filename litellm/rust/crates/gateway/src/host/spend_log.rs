//! The gateway's answers to the spend log callback's host calls, the counterpart of the proxy's
//! `SpendLogHost` (`rust_spend_logger.py`) and the counter step's `_CounterHost`.
//!
//! A caller the gateway serves is the master key, a key or a JWT whose team, user and membership
//! hold nothing Rust does not read, with no project, organization, `budget_limits` window or
//! access group, since `host/auth` and `admit` send any other to Python. So the caller's identity
//! is already whole and its charge debits no budget window, customer, access group or committed
//! counter. A lifetime counter's stored spend is read from its row (`Rows`), which a
//! spend reader seeds and floors a counter from too. A counter with no row of its own, as a tag's
//! is, starts from the spend the auth cache holds. Once a call is charged, its cost is added to
//! this pod's cached user, end user, team and tags, as `update_cache` adds it. The rest of the work
//! Python does after a row is written or charged, its alerts and the logging payload's cost have
//! no counterpart here yet and are answered with nothing.

use std::sync::Arc;

use futures_util::future::{BoxFuture, join_all};
use litellm_callbacks::{HostCall, HostFault, HostReply};
use litellm_callbacks_budgets::RowSpend;
use litellm_callbacks_spend_log::host::{
    AccountingContext, AfterCharge, AfterWrite, BatchAccounting, EnrichKeyIdentity,
    FailedTrackingAlert, IncrementSearchFreeTier, LoggedCost,
};
use litellm_python_compat::{Value as CachedValue, dict::Dict};
use litellm_redis_store::{
    Number,
    auth_cache::{AuthCache, AuthObject},
    spend_counters::SpendCounter,
};
use litellm_repositories::{
    Database, EndUserRecord, EndUserRepository, KeyRepository, Organization,
    OrganizationRepository, Project, ProjectRepository, Side, SignIn, Team, TeamMembership,
    TeamMembershipRepository, TeamRepository, User, UserRepository,
};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};

use crate::callbacks::hosted::HostCallHandler;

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
    entities: Vec<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
struct Sources {
    sources: Vec<Vec<AuthObject>>,
}

#[derive(Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
enum StoredCounter {
    Entity { counter_key: String },
    Window {},
}

#[derive(Deserialize)]
struct StoredSpend {
    counters: Vec<StoredCounter>,
}

/// What `update_cache` reads of an `AfterCharge`.
#[derive(Deserialize)]
struct AfterChargeFields {
    /// The user charged, whose cached row gains the cost.
    user_id: Option<String>,
    /// The end user charged.
    end_user_id: Option<String>,
    /// The team charged.
    team_id: Option<String>,
    /// The tags charged, each a cached tag row.
    tags: Option<Vec<String>>,
    /// The cost added to each.
    response_cost: f64,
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
    keys: KeyRepository,
    teams: TeamRepository,
    users: UserRepository,
    members: TeamMembershipRepository,
    orgs: OrganizationRepository,
    projects: ProjectRepository,
    end_users: EndUserRepository,
}

impl Rows {
    pub fn new(database: Database) -> Self {
        Self {
            keys: KeyRepository::new(database.clone()),
            teams: TeamRepository::new(database.clone()),
            users: UserRepository::new(database.clone()),
            members: TeamMembershipRepository::new(database.clone()),
            orgs: OrganizationRepository::new(database.clone()),
            projects: ProjectRepository::new(database.clone()),
            end_users: EndUserRepository::new(database),
        }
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
        let StoredCounter::Entity { counter_key } = counter else {
            return None;
        };
        self.rows
            .as_ref()?
            .find_spend(&SpendCounter::parse(&counter_key).ok()?)
            .await
    }

    /// `update_cache` of a charged call: its cost added to this pod's copy of the user, end user,
    /// team and each tag it was charged to, where this pod holds one, for as long as a management
    /// object stays cached here. The key's projected soft budget alert and the proxy's own spend
    /// are left out, since `admit` sends a key with a soft budget and a config that sets a proxy
    /// `max_budget` or `alerting` to Python, and so is the customer spend alert.
    fn update_cache(&self, charge: AfterChargeFields) {
        let Some(cache) = &self.cache else {
            return;
        };
        let cost = charge.response_cost;
        let add = |object: AuthObject| {
            let added = match object {
                AuthObject::Team(_) => cache.add_local_team_spend(&object, cost).map(drop),
                _ => cache.get_local(&object).and_then(|cached| match cached {
                    Some(CachedValue::Dict(entries)) => {
                        let mut entry = Dict::from_entries(&entries);
                        let stored_spend = entry.get("spend").and_then(Number::from_value);
                        let spend = stored_spend.map_or(0.0, Number::as_f64) + cost;
                        entry.set("spend", CachedValue::Float(spend));
                        cache.set_local(&object, entry.into_value(), None)
                    }
                    _ => Ok(()),
                }),
            };
            if let Err(error) = added {
                tracing::warn!(error = %litellm_error::Report::new(&error), key = object.key(), response_cost = cost, "Spend tracking - failed to update a cached object's spend. Budget enforcement may use stale spend values.");
            }
        };
        let AfterChargeFields {
            user_id,
            end_user_id,
            team_id,
            tags,
            response_cost: _,
        } = charge;
        let tags = tags
            .unwrap_or_default()
            .into_iter()
            .filter(|tag| !tag.is_empty())
            .map(AuthObject::Tag);
        user_id
            .map(AuthObject::User)
            .into_iter()
            .chain(end_user_id.map(AuthObject::EndUser))
            .chain(team_id.map(AuthObject::Team))
            .chain(tags)
            .for_each(add);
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
            AccountingContext::NAME => Ok(json!({})),
            BUDGET_WINDOWS => {
                let body: Entities = parse_request(request)?;
                Ok(json!(vec![json!([]); body.entities.len()]))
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
            AfterCharge::NAME => {
                self.update_cache(parse_request(request)?);
                Ok(Value::Null)
            }
            AfterWrite::NAME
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

    /// What one charge queued and left on the key's counter.
    struct ChargeOutcome {
        rows: Vec<Value>,
        key_spend: Option<f64>,
    }

    /// One success through the spend log callback with this host answering it.
    async fn charge(cost: Option<f64>) -> ChargeOutcome {
        let counters = Arc::new(SpendCounters::new(None));
        let rows = charged_on(&counters, &RustSpendLogHost::new(None, None), input(cost)).await;
        let counter = SpendCounter::Key {
            token: KEY.to_owned(),
            window: None,
        };
        ChargeOutcome {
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

    /// `update_cache`: the cost is added to this pod's copy of the user, end user and team the
    /// call is charged to, and an object this pod does not hold stays uncached.
    #[rstest]
    #[tokio::test]
    async fn a_charge_adds_its_cost_to_the_cached_user_end_user_and_team() {
        let cache = crate::host::auth::keys::memory_cache();
        let cached = |value: Value| litellm_python_compat::json::from_json(value);
        cache
            .set(
                None,
                &AuthObject::User("u1".to_owned()),
                cached(json!({"user_id": "u1", "spend": 1.0})),
                None,
            )
            .await
            .unwrap();
        cache
            .set(
                None,
                &AuthObject::Team("t1".to_owned()),
                cached(json!({"team_id": "t1", "spend": 2.0})),
                None,
            )
            .await
            .unwrap();
        let mut served = served();
        served["identity"]["user_id"] = json!("u1");
        served["identity"]["team_id"] = json!("t1");
        served["identity"]["end_user_id"] = json!("e1");
        let host = RustSpendLogHost::new(None, Some(cache.clone()));

        charged_on(
            &Arc::new(SpendCounters::new(None)),
            &host,
            input_of(served, Some(0.25)),
        )
        .await;

        let spend = |object: AuthObject| {
            cache
                .get_local(&object)
                .unwrap()
                .map(|entry| super::spend(&entry))
        };
        assert_eq!(
            (
                spend(AuthObject::User("u1".to_owned())),
                spend(AuthObject::Team("t1".to_owned())),
                spend(AuthObject::EndUser("e1".to_owned())),
            ),
            (Some(1.25), Some(2.25), None)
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
            .chain([json!({"source": "window"})])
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
    #[tokio::test]
    async fn a_host_call_the_gateway_does_not_know_is_refused() {
        let host = RustSpendLogHost::new(None, None);
        assert!(matches!(
            host.reply("reseed_counter", json!({})).await,
            Err(HostFault::Malformed(_))
        ));
    }
}
