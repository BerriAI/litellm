use std::{
    collections::{HashMap, HashSet},
    sync::{Mutex, Once},
    time::Duration,
};

use litellm_config::LitellmRole;
use serde_json::Value;

use crate::{
    AgentIdentityFailure, AuthHost, BudgetExceeded, Error, JsonFetch, KeyHash, OperatorHooks,
    Refreshed, Rows, Token,
    authn::{
        jwt::{KeyMappingRow, KeyMappingWrite, MappedClaim, MappedKey},
        key::{KeyRecord, Keyed},
    },
    body::Params,
    identity::{
        jwt::{
            AliasRead, DelegatedTeam, IdentityRead, ManagedAgent, ModelAccess, Org,
            RegisteredAgent, Team, TeamRead, User, UserLookup, UserRead,
        },
        key::Owner,
    },
};

/// The JWT crypto provider installed once for the whole test binary, since a second install is refused.
pub(crate) fn jwt_crypto_provider() {
    static PROVIDER: Once = Once::new();
    PROVIDER.call_once(|| crate::authn::jwt::install_crypto_provider().unwrap());
}

/// Rows the scripted host labels by where they came from, so a test can tell which row an
/// identity carries.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Labels;

impl Rows for Labels {
    type Key = String;
    type User = String;
    type Team = String;
    type EndUser = String;
    type ObjectPermission = String;
    type Project = String;
    type Membership = String;
    type Org = String;
    type Agent = String;
}

#[derive(Default)]
pub(crate) struct ScriptedHost {
    /// The host drops every end-user id it is asked to validate.
    pub(crate) end_user_unknown: bool,
    pub(crate) end_user_over_budget: Option<BudgetExceeded>,
    pub(crate) cached: Option<KeyRecord>,
    pub(crate) ui: Option<KeyRecord>,
    pub(crate) db: Option<KeyRecord>,
    pub(crate) team_refreshed_at: Option<jiff::Timestamp>,
    /// The owner, and whether it is deactivated.
    pub(crate) key_owner: Option<bool>,
    pub(crate) key_skips_budget_checks: bool,
    pub(crate) team_member_over_budget: Option<BudgetExceeded>,
    pub(crate) key_over_budget: Option<BudgetExceeded>,
    pub(crate) key_team_found: bool,
    /// Host calls that fail, by the name they record under.
    pub(crate) failing: HashMap<&'static str, Error>,
    pub(crate) teams: HashMap<&'static str, Result<TeamRead<String>, Error>>,
    pub(crate) team_rosters: HashMap<&'static str, Vec<&'static str>>,
    pub(crate) aliases: HashMap<&'static str, Result<AliasRead<String>, Error>>,
    pub(crate) membership_fails: bool,
    /// Team rows whose model access the host allows.
    pub(crate) model_access: HashSet<&'static str>,
    pub(crate) jwt_user_over_budget: Option<BudgetExceeded>,
    /// Bodies by URL; `None` is a transport outage, an unscripted URL a host error.
    pub(crate) fetched: HashMap<String, Option<Value>>,
    pub(crate) unavailable: HashMap<String, u16>,
    pub(crate) userinfo: Option<Value>,
    pub(crate) json_cache: Mutex<HashMap<String, Value>>,
    /// Documents other processes wrote to the cache they share after this one cached its own copy,
    /// which only a shared read sees.
    pub(crate) shared_cache: HashMap<String, Value>,
    /// What other requests change in the cache while a fetch is in flight.
    pub(crate) cache_changes_during_fetch: Option<fn(&mut HashMap<String, Value>)>,
    /// The fetch never answers, as when the request is dropped while it waits on the IdP.
    pub(crate) fetch_hangs: bool,
    /// The document write its request never gets past, as when the shared cache is slow to confirm it.
    pub(crate) hangs_after_write: Option<(String, Value)>,
    pub(crate) custom_validate_passes: bool,
    /// The host cannot run operator code, like one that does not embed Python.
    pub(crate) no_operator_hooks: bool,
    pub(crate) users: HashMap<&'static str, User<String>>,
    pub(crate) orgs: HashMap<&'static str, Org<String>>,
    /// Mapped hashes by `"{field}={value} {issuer or -}"`.
    pub(crate) mappings: HashMap<String, String>,
    pub(crate) keys: HashMap<&'static str, MappedKey<String>>,
    pub(crate) reusable_key: Option<&'static str>,
    /// `Created("minted")` when unset.
    pub(crate) key_mapping_write: Option<KeyMappingWrite>,
    pub(crate) managed: Option<ManagedAgent<String>>,
    pub(crate) agent_failure: Option<AgentIdentityFailure>,
    pub(crate) agents: HashMap<&'static str, RegisteredAgent>,
    pub(crate) delegated_team: Option<&'static str>,
    /// Stored credentials by name.
    pub(crate) credentials: HashMap<&'static str, Params>,
    pub(crate) calls: Mutex<Vec<String>>,
}

fn or_dash(value: Option<&str>) -> &str {
    value.unwrap_or("-")
}

fn verdict(over_budget: Option<&BudgetExceeded>) -> Result<(), Error> {
    over_budget
        .cloned()
        .map_or(Ok(()), |denial| Err(denial.into()))
}

fn keyed_row(record: &KeyRecord, label: &str) -> Keyed<String> {
    Keyed {
        record: record.clone(),
        row: label.to_owned(),
    }
}

/// The key the script records a claim's mapping under.
fn mapping_key(claim: MappedClaim<'_>) -> String {
    match claim.issuer.filter(|issuer| !issuer.is_empty()) {
        None => format!("jwt_key_mapping:{}:{}", claim.field, claim.value),
        Some(issuer) => format!("jwt_key_mapping:{issuer}:{}:{}", claim.field, claim.value),
    }
}

impl ScriptedHost {
    fn record(&self, call: impl Into<String>) {
        self.calls.lock().unwrap().push(call.into());
    }

    /// Records `call` and fails it when the script says so.
    fn step(&self, name: &'static str, call: impl Into<String>) -> Result<(), Error> {
        self.record(call);
        self.failing.get(name).cloned().map_or(Ok(()), Err)
    }

    fn get_cached(&self, key: &str) -> Result<Option<Value>, Error> {
        self.record(format!("get {key}"));
        Ok(self.json_cache.lock().unwrap().get(key).cloned())
    }

    fn cache(&self, write: &str, key: &str, value: &Value, ttl: Duration) {
        self.record(format!("{write} {key} {}", ttl.as_secs_f64()));
        self.json_cache
            .lock()
            .unwrap()
            .insert(key.to_owned(), value.clone());
    }

    pub(crate) fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }
}

impl OperatorHooks for ScriptedHost {
    async fn custom_validate(&self, _: &Value) -> Result<bool, Error> {
        self.record("custom_validate");
        Ok(self.custom_validate_passes)
    }
}

impl AuthHost for ScriptedHost {
    type Rows = Labels;

    async fn validated_end_user_id(&self, end_user_id: &str) -> Result<Option<String>, Error> {
        self.step(
            "validated_end_user_id",
            format!("validated_end_user_id {end_user_id}"),
        )?;
        Ok((!self.end_user_unknown).then(|| end_user_id.to_owned()))
    }
    async fn prefetch_identity(
        &self,
        unread: Option<&Token>,
        end_user_id: Option<&str>,
    ) -> Result<(), Error> {
        let key = if unread.is_some() {
            "unread"
        } else {
            "resolved"
        };
        self.step(
            "prefetch_identity",
            format!("prefetch_identity {} {key}", or_dash(end_user_id)),
        )
    }
    async fn find_end_user(&self, end_user_id: Option<&str>) -> Result<String, Error> {
        self.step("end_user", format!("end_user {}", or_dash(end_user_id)))?;
        self.end_user_over_budget
            .clone()
            .map_or_else(|| Ok("end-user".to_owned()), |denial| Err(denial.into()))
    }
    async fn cached_key(&self, _: &KeyHash) -> Result<Option<Keyed<String>>, Error> {
        self.step("cached_key", "cached_key")?;
        Ok(self.cached.as_ref().map(|key| keyed_row(key, "cached")))
    }
    async fn ui_key(&self, _: &Token) -> Result<Option<Keyed<String>>, Error> {
        self.step("ui_key", "ui_key")?;
        Ok(self.ui.as_ref().map(|key| keyed_row(key, "ui")))
    }
    async fn evict_key(&self, hash: &KeyHash) -> Result<(), Error> {
        self.step("evict", format!("evict {hash}"))
    }
    async fn cached_team(&self, team_id: &str) -> Result<Option<Refreshed<String>>, Error> {
        self.step("cached_team", format!("cached_team {team_id}"))?;
        Ok(Some(Refreshed {
            at: self.team_refreshed_at,
            row: format!("cached-team {team_id}"),
        }))
    }
    async fn with_team(&self, key: &String, team: &String) -> Result<String, Error> {
        self.step("with_team", format!("with_team {key} {team}"))?;
        Ok(format!("{key}+team"))
    }
    async fn find_credential(&self, name: &str) -> Result<Option<Params>, Error> {
        self.step("credential", format!("credential {name}"))?;
        Ok(self.credentials.get(name).cloned())
    }
    async fn db_key(&self, _: &KeyHash, end_user: &String) -> Result<Option<Keyed<String>>, Error> {
        self.step("db_key", format!("db_key {end_user}"))?;
        Ok(self.db.as_ref().map(|key| keyed_row(key, "db")))
    }
    async fn with_temp_budget(&self, key: Keyed<String>) -> Result<Keyed<String>, Error> {
        self.step("temp_budget", format!("temp_budget {}", key.row))?;
        Ok(Keyed {
            record: key.record,
            row: format!("{}+prepared", key.row),
        })
    }
    async fn normalize_model(&self, key: &String) -> Result<(), Error> {
        self.step("normalize", format!("normalize {key}"))
    }
    async fn prefetch_auth_objects(&self, key: &String, end_user: &String) -> Result<(), Error> {
        self.step("prefetch", format!("prefetch {key} {end_user}"))
    }
    async fn find_key_owner(&self, user_id: &str) -> Result<Option<Owner<String>>, Error> {
        self.step("key_owner", format!("key_owner {user_id}"))?;
        Ok(self.key_owner.map(|deactivated| Owner {
            deactivated,
            row: format!("owner {user_id}"),
        }))
    }
    async fn key_skips_budget_checks(&self, key: &String) -> Result<bool, Error> {
        self.step(
            "key_skips_budget_checks",
            format!("key_skips_budget_checks {key}"),
        )?;
        Ok(self.key_skips_budget_checks)
    }
    async fn check_team_member_budget(
        &self,
        key: &String,
        owner: Option<&String>,
    ) -> Result<(), Error> {
        self.step(
            "team_member_budget",
            format!(
                "team_member_budget {key} {}",
                or_dash(owner.map(String::as_str))
            ),
        )?;
        verdict(self.team_member_over_budget.as_ref())
    }
    async fn check_key_budgets(
        &self,
        key: &String,
        owner: Option<&String>,
        runs_inference_checks: bool,
    ) -> Result<(), Error> {
        let route = if runs_inference_checks {
            "llm"
        } else {
            "other"
        };
        self.step(
            "key_budgets",
            format!(
                "key_budgets {key} {} {route}",
                or_dash(owner.map(String::as_str))
            ),
        )?;
        verdict(self.key_over_budget.as_ref())
    }
    async fn find_key_team(
        &self,
        team_id: &str,
    ) -> Result<Option<crate::identity::key::KeyTeam<String>>, Error> {
        self.step("key_team", format!("key_team {team_id}"))?;
        Ok(self.key_team_found.then(|| crate::identity::key::KeyTeam {
            row: format!("team {team_id}"),
            organization_id: None,
        }))
    }
    async fn find_object_permission(&self, id: &str) -> Result<Option<String>, Error> {
        self.step("object_permission", format!("object_permission {id}"))?;
        Ok(Some(format!("permission {id}")))
    }
    async fn find_project(&self, project_id: &str) -> Result<Option<String>, Error> {
        self.step("project", format!("project {project_id}"))?;
        Ok(Some(format!("project {project_id}")))
    }
    async fn check_jwt_user_model_budget(
        &self,
        user: &String,
        user_id: &str,
        team_id: Option<&str>,
    ) -> Result<(), Error> {
        self.record(format!(
            "jwt_user_model_budget {user} {user_id} {}",
            or_dash(team_id)
        ));
        verdict(self.jwt_user_over_budget.as_ref())
    }
    async fn send_proxy_budget_alert(&self, key: &String) -> Result<(), Error> {
        self.step("proxy_budget_alert", format!("proxy_budget_alert {key}"))
    }

    async fn fetch_json(&self, url: &str) -> Result<JsonFetch, Error> {
        self.record(format!("fetch {url}"));
        if let Some(change) = self.cache_changes_during_fetch {
            change(&mut self.json_cache.lock().unwrap());
        }
        if self.fetch_hangs {
            std::future::pending::<()>().await;
        }
        if let Some(status) = self.unavailable.get(url) {
            return Ok(JsonFetch::Unavailable(*status));
        }
        let body = self.fetched.get(url).cloned().ok_or(Error::HostFailed)?;
        Ok(body.map_or(JsonFetch::TransportFailed, JsonFetch::Document))
    }
    async fn fetch_userinfo(&self, endpoint: &str, token: &Token) -> Result<Option<Value>, Error> {
        self.record(format!("userinfo {endpoint} {}", token.expose()));
        Ok(self.userinfo.clone())
    }
    async fn cached_document(&self, key: &str) -> Result<Option<Value>, Error> {
        self.get_cached(key)
    }
    async fn shared_document(&self, key: &str) -> Result<Option<Value>, Error> {
        self.record(format!("shared get {key}"));
        Ok(self
            .shared_cache
            .get(key)
            .cloned()
            .or_else(|| self.json_cache.lock().unwrap().get(key).cloned()))
    }
    async fn cache_document(&self, key: &str, value: &Value, ttl: Duration) -> Result<(), Error> {
        self.cache("set", key, value, ttl);
        if self.hangs_after_write.as_ref() == Some(&(key.to_owned(), value.clone())) {
            std::future::pending::<()>().await;
        }
        Ok(())
    }
    async fn replace_document(&self, key: &str, value: &Value, ttl: Duration) -> Result<(), Error> {
        self.cache("replace", key, value, ttl);
        Ok(())
    }
    fn cache_document_detached(&self, key: &str, value: &Value, ttl: Duration) {
        self.cache("detached set", key, value, ttl);
    }
    async fn cached_key_mapping(&self, claim: MappedClaim<'_>) -> Result<Option<Value>, Error> {
        self.get_cached(&mapping_key(claim))
    }
    async fn cache_key_mapping(
        &self,
        claim: MappedClaim<'_>,
        value: &Value,
        ttl: Duration,
    ) -> Result<(), Error> {
        self.cache("set", &mapping_key(claim), value, ttl);
        Ok(())
    }
    async fn forget_key_mapping(&self, claim: MappedClaim<'_>) -> Result<(), Error> {
        let key = mapping_key(claim);
        self.record(format!("forget {key}"));
        self.json_cache.lock().unwrap().remove(&key);
        Ok(())
    }

    async fn team(&self, team_id: &str, upsert: bool) -> Result<TeamRead<String>, Error> {
        self.record(format!(
            "team {team_id}{}",
            if upsert { " upsert" } else { "" }
        ));
        self.teams
            .get(team_id)
            .cloned()
            .unwrap_or(Ok(TeamRead::Absent))
    }
    async fn find_team_by_alias(&self, alias: &str) -> Result<AliasRead<String>, Error> {
        self.record(format!("alias {alias}"));
        self.aliases
            .get(alias)
            .cloned()
            .unwrap_or(Ok(AliasRead::Absent))
    }
    async fn bind_team_member(
        &self,
        mut team: Team<String>,
        user_id: &str,
    ) -> Result<Team<String>, Error> {
        if let Some(roster) = self.team_rosters.get(team.team_id.as_str()) {
            self.record(format!("bind_team_member {} {user_id}", team.team_id));
            team.members = roster
                .iter()
                .filter(|id| **id == user_id)
                .map(ToString::to_string)
                .collect();
            team.row = format!("{} {user_id}", team.row);
        }
        Ok(team)
    }
    async fn find_granting_team(&self, team_id: &str) -> Result<TeamRead<String>, Error> {
        self.record(format!("granting_team {team_id}"));
        self.teams
            .get(team_id)
            .cloned()
            .unwrap_or(Ok(TeamRead::Absent))
    }
    async fn load_team_membership(
        &self,
        user_id: &str,
        team_id: &str,
        _: crate::AffiliationRead,
    ) -> Result<Option<String>, Error> {
        self.record(format!("membership {user_id} {team_id}"));
        if self.membership_fails {
            Err(Error::HostFailed)
        } else {
            Ok(Some(format!("membership {user_id} {team_id}")))
        }
    }

    async fn find_user(&self, lookup: &UserLookup<'_>) -> Result<UserRead<String>, Error> {
        self.record(format!(
            "user {} {}",
            lookup.user_id,
            or_dash(lookup.user_email)
        ));
        Ok(self
            .users
            .get(lookup.user_id)
            .cloned()
            .map_or(UserRead::Absent, UserRead::Found))
    }
    async fn resolve_user_identity(
        &self,
        lookup: &UserLookup<'_>,
        team_id: Option<&str>,
    ) -> Result<IdentityRead<Labels>, Error> {
        let upsert = if lookup.upsert { " upsert" } else { "" };
        self.record(format!(
            "resolve_user {} team={}{upsert}",
            lookup.user_id,
            or_dash(team_id)
        ));
        let user = self
            .users
            .get(lookup.user_id)
            .cloned()
            .map_or(UserRead::Absent, UserRead::Found);
        let membership = match (&user, team_id) {
            (UserRead::Found(_), Some(team_id)) => {
                Some(format!("membership {} {team_id}", lookup.user_id))
            }
            _ => None,
        };
        Ok(IdentityRead { user, membership })
    }
    async fn set_user_role(&self, user: &String, role: LitellmRole) -> Result<String, Error> {
        self.record(format!("set_role {user} {}", <&str>::from(role)));
        Ok(format!("{user}+role"))
    }
    async fn patch_team_membership(
        &self,
        user: &String,
        add: &[String],
        remove: &[String],
    ) -> Result<String, Error> {
        self.record(format!(
            "patch {user} +{} -{}",
            add.join(","),
            remove.join(",")
        ));
        Ok(format!("{user}+teams"))
    }
    async fn add_team_member(&self, user_id: &str, team_id: &str) -> Result<(), Error> {
        self.record(format!("add_member {user_id} {team_id}"));
        Ok(())
    }
    async fn find_org(
        &self,
        org_id: &str,
        _: crate::host::AffiliationRead,
    ) -> Result<Option<Org<String>>, Error> {
        self.record(format!("org {org_id}"));
        Ok(self.orgs.get(org_id).cloned())
    }
    async fn find_org_by_alias(&self, alias: &str) -> Result<Option<Org<String>>, Error> {
        self.record(format!("org_alias {alias}"));
        Ok(self.orgs.get(alias).cloned())
    }
    async fn find_jwt_end_user(&self, end_user_id: &str) -> Result<String, Error> {
        self.record(format!("end_user {end_user_id}"));
        Ok(format!("end-user {end_user_id}"))
    }

    async fn key_mapping_hash(
        &self,
        claim_field: &str,
        claim_value: &str,
        issuer: Option<&str>,
    ) -> Result<Option<KeyHash>, Error> {
        let scope = format!("{claim_field}={claim_value} {}", or_dash(issuer));
        self.record(format!("mapping {scope}"));
        Ok(self.mappings.get(&scope).map(KeyHash::new))
    }
    async fn key_by_hash(&self, hash: &KeyHash) -> Result<Option<MappedKey<String>>, Error> {
        self.record(format!("key_by_hash {hash}"));
        Ok(self.keys.get(hash.as_str()).cloned())
    }
    async fn reusable_key_hash(
        &self,
        user_id: &str,
        team_id: Option<&str>,
    ) -> Result<Option<KeyHash>, Error> {
        self.record(format!("reusable {user_id} {}", or_dash(team_id)));
        Ok(self.reusable_key.map(KeyHash::new))
    }
    async fn create_key_mapping(&self, row: &KeyMappingRow<'_>) -> Result<KeyMappingWrite, Error> {
        self.record(format!(
            "create_mapping {}={} existing={}",
            row.claim_field,
            row.claim_value,
            or_dash(row.existing_hash.map(KeyHash::as_str))
        ));
        Ok(self.key_mapping_write.clone().unwrap_or_else(|| {
            KeyMappingWrite::Created(
                row.existing_hash
                    .cloned()
                    .unwrap_or_else(|| KeyHash::new("minted")),
            )
        }))
    }

    async fn resolve_managed_agent(
        &self,
        _: &Value,
    ) -> Result<Option<ManagedAgent<String>>, Error> {
        self.record("managed_agent");
        Ok(self.managed.clone())
    }
    async fn record_agent_authentication(
        &self,
        agent: &String,
    ) -> Result<Option<AgentIdentityFailure>, Error> {
        self.record(format!("record_agent {agent}"));
        Ok(self.agent_failure.clone())
    }
    async fn find_registered_agent(&self, claim: &str) -> Result<Option<RegisteredAgent>, Error> {
        self.record(format!("agent {claim}"));
        Ok(self.agents.get(claim).cloned())
    }
    async fn find_delegated_agent_team(
        &self,
        delegated: &DelegatedTeam<'_>,
    ) -> Result<Option<String>, Error> {
        let allowed = delegated.allowed_team_ids.map_or("-".to_owned(), |ids| {
            ids.iter().cloned().collect::<Vec<_>>().join(",")
        });
        self.record(format!(
            "delegated {} team={} explicit={} allowed={allowed}",
            delegated.agent_id,
            or_dash(delegated.team_id),
            delegated.explicit_team
        ));
        Ok(self.delegated_team.map(str::to_owned))
    }
    fn operator_hooks(&self) -> Option<&impl OperatorHooks> {
        (!self.no_operator_hooks).then_some(self)
    }

    async fn check_team_model_access(
        &self,
        team: &String,
        model: &str,
    ) -> Result<ModelAccess, Error> {
        self.step("team_model_access", format!("model {team} {model}"))?;
        Ok(if self.model_access.contains(team.as_str()) {
            ModelAccess::Allowed
        } else {
            ModelAccess::Denied
        })
    }
}
