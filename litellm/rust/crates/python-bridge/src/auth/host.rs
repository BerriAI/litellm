use std::{fmt, sync::Arc, time::Duration};

use litellm_config::LitellmRole;
use litellm_coroutine::{Co, Reply};
use litellm_gateway_auth_core::{
    AgentIdentityFailure, AuthHost, BudgetExceeded, Error, JsonFetch, KeyHash, OperatorHooks,
    Refreshed, Rows, Token,
    authn::{
        jwt::{KeyMappingRow, KeyMappingWrite, MappedClaim, MappedKey},
        key::Keyed,
    },
    body::Params,
    identity::{
        jwt::{
            AliasRead, DelegatedTeam, IdentityRead, ManagedAgent, ModelAccess, Org,
            RegisteredAgent, Team, TeamRead, UserLookup, UserRead,
        },
        key::Owner,
    },
};
use pyo3::{Py, PyAny, Python};
use serde_json::Value;

/// A Python record the core carries without reading it: a `UserAPIKeyAuth`, a team, a user.
#[derive(Clone)]
pub(crate) struct PyRow(Arc<Py<PyAny>>, Option<Arc<Py<PyAny>>>);

impl PyRow {
    pub(crate) fn new(row: Py<PyAny>) -> Self {
        Self(Arc::new(row), None)
    }

    pub(crate) fn team(row: Py<PyAny>, roster: Option<Py<PyAny>>) -> Self {
        Self(Arc::new(row), roster.map(Arc::new))
    }

    pub(crate) fn object(&self, py: Python<'_>) -> Py<PyAny> {
        self.0.clone_ref(py)
    }
}

impl fmt::Debug for PyRow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PyRow")
    }
}

impl PartialEq for PyRow {
    fn eq(&self, other: &Self) -> bool {
        self.0.is(&*other.0)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PyRows;

impl Rows for PyRows {
    type Key = PyRow;
    type User = PyRow;
    type Team = PyRow;
    type EndUser = PyRow;
    type ObjectPermission = PyRow;
    type Project = PyRow;
    type Membership = PyRow;
    type Org = PyRow;
    type Agent = PyRow;
}

/// `UserLookup`, owned so it outlives the core's borrow.
pub(crate) struct Lookup {
    pub(crate) user_id: String,
    pub(crate) user_email: Option<String>,
    pub(crate) sso_user_id: Option<String>,
    pub(crate) upsert: bool,
    pub(crate) email_verified: Option<Value>,
}

impl From<&UserLookup<'_>> for Lookup {
    fn from(lookup: &UserLookup<'_>) -> Self {
        Self {
            user_id: lookup.user_id.to_owned(),
            user_email: lookup.user_email.map(str::to_owned),
            sso_user_id: lookup.sso_user_id.map(str::to_owned),
            upsert: lookup.upsert,
            email_verified: lookup.email_verified.cloned(),
        }
    }
}

/// `MappedClaim`, owned.
pub(crate) struct OwnedClaim {
    pub(crate) field: String,
    pub(crate) value: String,
    pub(crate) issuer: Option<String>,
}

impl From<MappedClaim<'_>> for OwnedClaim {
    fn from(claim: MappedClaim<'_>) -> Self {
        Self {
            field: claim.field.to_owned(),
            value: claim.value.to_owned(),
            issuer: claim.issuer.map(str::to_owned),
        }
    }
}

/// `KeyMappingRow`, owned.
pub(crate) struct MappingRow {
    pub(crate) claim_field: String,
    pub(crate) claim_value: String,
    pub(crate) issuer: Option<String>,
    pub(crate) behavior: &'static str,
    pub(crate) existing_hash: Option<KeyHash>,
    pub(crate) team_id: Option<String>,
    pub(crate) user_id: Option<String>,
    pub(crate) org_id: Option<String>,
    pub(crate) agent_id: Option<String>,
}

/// `DelegatedTeam`, owned.
pub(crate) struct Delegation {
    pub(crate) user_id: Option<String>,
    pub(crate) agent_id: String,
    pub(crate) team_id: Option<String>,
    pub(crate) explicit_team: bool,
    pub(crate) allowed_team_ids: Option<Vec<String>>,
}

fn to_owned_text(text: Option<&str>) -> Option<String> {
    text.map(str::to_owned)
}

/// One host question. The core never sees Python: each method of `AuthHost` becomes one of these,
/// Python answers it, and the reply wakes the core.
pub(crate) enum AuthHostCall {
    ValidatedEndUserId {
        end_user_id: String,
        reply: Reply<Option<String>>,
    },
    PrefetchIdentity {
        token: Option<Token>,
        end_user_id: Option<String>,
        reply: Reply<()>,
    },
    EndUser {
        end_user_id: Option<String>,
        reply: Reply<Result<PyRow, BudgetExceeded>>,
    },
    CachedKey {
        hash: KeyHash,
        reply: Reply<Option<Keyed<PyRow>>>,
    },
    UiKey {
        token: Token,
        reply: Reply<Option<Keyed<PyRow>>>,
    },
    EvictKey {
        hash: KeyHash,
        reply: Reply<()>,
    },
    CachedTeam {
        team_id: String,
        reply: Reply<Option<Refreshed<PyRow>>>,
    },
    WithTeam {
        key: PyRow,
        team: PyRow,
        reply: Reply<PyRow>,
    },
    DbKey {
        hash: KeyHash,
        end_user: PyRow,
        reply: Reply<Option<Keyed<PyRow>>>,
    },
    WithTempBudget {
        key: PyRow,
        reply: Reply<Keyed<PyRow>>,
    },
    NormalizeModel {
        key: PyRow,
        reply: Reply<()>,
    },
    PrefetchAuthObjects {
        key: PyRow,
        end_user: PyRow,
        reply: Reply<()>,
    },
    KeyOwner {
        user_id: String,
        reply: Reply<Option<Owner<PyRow>>>,
    },
    KeySkipsBudgetChecks {
        key: PyRow,
        reply: Reply<bool>,
    },
    TeamMemberBudget {
        key: PyRow,
        owner: Option<PyRow>,
        reply: Reply<Result<(), BudgetExceeded>>,
    },
    KeyBudgets {
        key: PyRow,
        owner: Option<PyRow>,
        runs_inference_checks: bool,
        reply: Reply<Result<(), BudgetExceeded>>,
    },
    JwtUserModelBudget {
        user: PyRow,
        user_id: String,
        team_id: Option<String>,
        reply: Reply<Result<(), BudgetExceeded>>,
    },
    KeyTeam {
        team_id: String,
        reply: Reply<Option<PyRow>>,
    },
    ObjectPermission {
        id: String,
        reply: Reply<Option<PyRow>>,
    },
    Project {
        project_id: String,
        reply: Reply<Option<PyRow>>,
    },
    ProxyBudgetAlert {
        key: PyRow,
        reply: Reply<()>,
    },

    FetchJson {
        url: String,
        reply: Reply<JsonFetch>,
    },
    FetchUserinfo {
        endpoint: String,
        token: Token,
        reply: Reply<Option<Value>>,
    },
    CachedDocument {
        key: String,
        shared: bool,
        reply: Reply<Option<Value>>,
    },
    CachedCopy {
        key: String,
        written_at_key: String,
        shared: bool,
        reply: Reply<Option<(Value, Value)>>,
    },
    CacheDocument {
        key: String,
        value: Box<Value>,
        ttl: Duration,
        replace_ttl: bool,
        reply: Reply<()>,
    },
    CachedKeyMapping {
        claim: OwnedClaim,
        reply: Reply<Option<Value>>,
    },
    CacheKeyMapping {
        claim: OwnedClaim,
        value: Box<Value>,
        ttl: Duration,
        reply: Reply<()>,
    },
    ForgetKeyMapping {
        claim: OwnedClaim,
        reply: Reply<()>,
    },

    Team {
        team_id: String,
        upsert: bool,
        reply: Reply<TeamRead<PyRow>>,
    },
    TeamByAlias {
        alias: String,
        reply: Reply<AliasRead<PyRow>>,
    },
    GrantingTeam {
        team_id: String,
        reply: Reply<TeamRead<PyRow>>,
    },
    BindTeamMember {
        team: PyRow,
        roster: Arc<Py<PyAny>>,
        user_id: String,
        reply: Reply<TeamRead<PyRow>>,
    },
    LoadTeamMembership {
        user_id: String,
        team_id: String,
        reply: Reply<Option<PyRow>>,
    },
    TeamModelAccess {
        team: PyRow,
        model: String,
        reply: Reply<ModelAccess>,
    },

    User {
        lookup: Box<Lookup>,
        reply: Reply<UserRead<PyRow>>,
    },
    ResolveUserIdentity {
        lookup: Box<Lookup>,
        team_id: Option<String>,
        reply: Reply<IdentityRead<PyRows>>,
    },
    SetUserRole {
        user: PyRow,
        role: LitellmRole,
        reply: Reply<PyRow>,
    },
    PatchTeamMembership {
        user: PyRow,
        add: Vec<String>,
        remove: Vec<String>,
        reply: Reply<PyRow>,
    },
    AddTeamMember {
        user_id: String,
        team_id: String,
        reply: Reply<()>,
    },
    Org {
        org_id: String,
        reply: Reply<Option<Org<PyRow>>>,
    },
    OrgByAlias {
        alias: String,
        reply: Reply<Option<Org<PyRow>>>,
    },
    JwtEndUser {
        end_user_id: String,
        reply: Reply<PyRow>,
    },

    KeyMappingHash {
        claim_field: String,
        claim_value: String,
        issuer: Option<String>,
        reply: Reply<Option<KeyHash>>,
    },
    KeyByHash {
        hash: KeyHash,
        reply: Reply<Option<MappedKey<PyRow>>>,
    },
    ReusableKeyHash {
        user_id: String,
        team_id: Option<String>,
        reply: Reply<Option<KeyHash>>,
    },
    CreateKeyMapping {
        row: Box<MappingRow>,
        reply: Reply<KeyMappingWrite>,
    },

    ManagedAgent {
        claims: Value,
        reply: Reply<Option<ManagedAgent<PyRow>>>,
    },
    RecordAgentAuthentication {
        agent: PyRow,
        reply: Reply<Option<AgentIdentityFailure>>,
    },
    RegisteredAgent {
        claim: String,
        reply: Reply<Option<RegisteredAgent>>,
    },
    DelegatedAgentTeam {
        delegation: Box<Delegation>,
        reply: Reply<Option<String>>,
    },
    CustomValidate {
        claims: Value,
        reply: Reply<bool>,
    },
}

pub(crate) struct PythonAuthHost {
    pub(crate) co: Co<AuthHostCall>,
}

impl PythonAuthHost {
    async fn call_host<A>(
        &self,
        host_call: impl FnOnce(Reply<A>) -> AuthHostCall,
    ) -> Result<A, Error> {
        self.co
            .yield_(host_call)
            .await
            .map_err(|_| Error::HostFailed)
    }

    async fn read_document(&self, key: &str, shared: bool) -> Result<Option<Value>, Error> {
        let key = key.to_owned();
        self.call_host(|reply| AuthHostCall::CachedDocument { key, shared, reply })
            .await
    }

    async fn read_copy(
        &self,
        key: &str,
        written_at_key: &str,
        shared: bool,
    ) -> Result<Option<(Value, Value)>, Error> {
        let (key, written_at_key) = (key.to_owned(), written_at_key.to_owned());
        self.call_host(|reply| AuthHostCall::CachedCopy {
            key,
            written_at_key,
            shared,
            reply,
        })
        .await
    }

    async fn write_document(
        &self,
        key: &str,
        value: &Value,
        ttl: Duration,
        replace_ttl: bool,
    ) -> Result<(), Error> {
        let (key, value) = (key.to_owned(), Box::new(value.clone()));
        self.call_host(|reply| AuthHostCall::CacheDocument {
            key,
            value,
            ttl,
            replace_ttl,
            reply,
        })
        .await
    }
}

impl OperatorHooks for PythonAuthHost {
    async fn custom_validate(&self, claims: &Value) -> Result<bool, Error> {
        let claims = claims.clone();
        self.call_host(|reply| AuthHostCall::CustomValidate { claims, reply })
            .await
    }
}

impl AuthHost for PythonAuthHost {
    const READ_KEY_AFFILIATIONS: bool = false;
    type Rows = PyRows;

    async fn validated_end_user_id(&self, end_user_id: &str) -> Result<Option<String>, Error> {
        let end_user_id = end_user_id.to_owned();
        self.call_host(|reply| AuthHostCall::ValidatedEndUserId { end_user_id, reply })
            .await
    }
    async fn prefetch_identity(
        &self,
        unread: Option<&Token>,
        end_user_id: Option<&str>,
    ) -> Result<(), Error> {
        let (token, end_user_id) = (unread.cloned(), to_owned_text(end_user_id));
        self.call_host(|reply| AuthHostCall::PrefetchIdentity {
            token,
            end_user_id,
            reply,
        })
        .await
    }
    async fn find_end_user(&self, end_user_id: Option<&str>) -> Result<PyRow, Error> {
        let end_user_id = to_owned_text(end_user_id);
        self.call_host(|reply| AuthHostCall::EndUser { end_user_id, reply })
            .await?
            .map_err(Error::from)
    }
    async fn cached_key(&self, hash: &KeyHash) -> Result<Option<Keyed<PyRow>>, Error> {
        let hash = hash.clone();
        self.call_host(|reply| AuthHostCall::CachedKey { hash, reply })
            .await
    }
    async fn ui_key(&self, token: &Token) -> Result<Option<Keyed<PyRow>>, Error> {
        let token = token.clone();
        self.call_host(|reply| AuthHostCall::UiKey { token, reply })
            .await
    }
    async fn evict_key(&self, hash: &KeyHash) -> Result<(), Error> {
        let hash = hash.clone();
        self.call_host(|reply| AuthHostCall::EvictKey { hash, reply })
            .await
    }
    async fn cached_team(&self, team_id: &str) -> Result<Option<Refreshed<PyRow>>, Error> {
        let team_id = team_id.to_owned();
        self.call_host(|reply| AuthHostCall::CachedTeam { team_id, reply })
            .await
    }
    async fn with_team(&self, key: &PyRow, team: &PyRow) -> Result<PyRow, Error> {
        let (key, team) = (key.clone(), team.clone());
        self.call_host(|reply| AuthHostCall::WithTeam { key, team, reply })
            .await
    }
    // TODO: declined until Python's request body check calls the Rust one, which asks Python's
    // CredentialAccessor through a `RustAuthStep` added in that change
    async fn find_credential(&self, _: &str) -> Result<Option<Params>, Error> {
        Err(Error::NeedsPython)
    }
    async fn db_key(
        &self,
        hash: &KeyHash,
        end_user: &PyRow,
    ) -> Result<Option<Keyed<PyRow>>, Error> {
        let (hash, end_user) = (hash.clone(), end_user.clone());
        self.call_host(|reply| AuthHostCall::DbKey {
            hash,
            end_user,
            reply,
        })
        .await
    }
    async fn with_temp_budget(&self, key: Keyed<PyRow>) -> Result<Keyed<PyRow>, Error> {
        let key = key.row;
        self.call_host(|reply| AuthHostCall::WithTempBudget { key, reply })
            .await
    }
    async fn normalize_model(&self, key: &PyRow) -> Result<(), Error> {
        let key = key.clone();
        self.call_host(|reply| AuthHostCall::NormalizeModel { key, reply })
            .await
    }
    async fn prefetch_auth_objects(&self, key: &PyRow, end_user: &PyRow) -> Result<(), Error> {
        let (key, end_user) = (key.clone(), end_user.clone());
        self.call_host(|reply| AuthHostCall::PrefetchAuthObjects {
            key,
            end_user,
            reply,
        })
        .await
    }
    async fn find_key_owner(&self, user_id: &str) -> Result<Option<Owner<PyRow>>, Error> {
        let user_id = user_id.to_owned();
        self.call_host(|reply| AuthHostCall::KeyOwner { user_id, reply })
            .await
    }
    async fn key_skips_budget_checks(&self, key: &PyRow) -> Result<bool, Error> {
        let key = key.clone();
        self.call_host(|reply| AuthHostCall::KeySkipsBudgetChecks { key, reply })
            .await
    }
    async fn check_team_member_budget(
        &self,
        key: &PyRow,
        owner: Option<&PyRow>,
    ) -> Result<(), Error> {
        let (key, owner) = (key.clone(), owner.cloned());
        self.call_host(|reply| AuthHostCall::TeamMemberBudget { key, owner, reply })
            .await?
            .map_err(Error::from)
    }
    async fn check_key_budgets(
        &self,
        key: &PyRow,
        owner: Option<&PyRow>,
        runs_inference_checks: bool,
    ) -> Result<(), Error> {
        let (key, owner) = (key.clone(), owner.cloned());
        self.call_host(|reply| AuthHostCall::KeyBudgets {
            key,
            owner,
            runs_inference_checks,
            reply,
        })
        .await?
        .map_err(Error::from)
    }
    async fn check_jwt_user_model_budget(
        &self,
        user: &PyRow,
        user_id: &str,
        team_id: Option<&str>,
    ) -> Result<(), Error> {
        let (user, user_id, team_id) = (user.clone(), user_id.to_owned(), to_owned_text(team_id));
        self.call_host(|reply| AuthHostCall::JwtUserModelBudget {
            user,
            user_id,
            team_id,
            reply,
        })
        .await?
        .map_err(Error::from)
    }
    async fn find_key_team(
        &self,
        team_id: &str,
    ) -> Result<Option<litellm_gateway_auth_core::identity::key::KeyTeam<PyRow>>, Error> {
        let team_id = team_id.to_owned();
        let row = self
            .call_host(|reply| AuthHostCall::KeyTeam { team_id, reply })
            .await?;
        Ok(
            row.map(|row| litellm_gateway_auth_core::identity::key::KeyTeam {
                row,
                organization_id: None,
            }),
        )
    }
    async fn find_object_permission(&self, id: &str) -> Result<Option<PyRow>, Error> {
        let id = id.to_owned();
        self.call_host(|reply| AuthHostCall::ObjectPermission { id, reply })
            .await
    }
    async fn find_project(&self, project_id: &str) -> Result<Option<PyRow>, Error> {
        let project_id = project_id.to_owned();
        self.call_host(|reply| AuthHostCall::Project { project_id, reply })
            .await
    }
    async fn send_proxy_budget_alert(&self, key: &PyRow) -> Result<(), Error> {
        let key = key.clone();
        self.call_host(|reply| AuthHostCall::ProxyBudgetAlert { key, reply })
            .await
    }

    async fn fetch_json(&self, url: &str) -> Result<JsonFetch, Error> {
        let url = url.to_owned();
        self.call_host(|reply| AuthHostCall::FetchJson { url, reply })
            .await
    }
    async fn fetch_userinfo(&self, endpoint: &str, token: &Token) -> Result<Option<Value>, Error> {
        let (endpoint, token) = (endpoint.to_owned(), token.clone());
        self.call_host(|reply| AuthHostCall::FetchUserinfo {
            endpoint,
            token,
            reply,
        })
        .await
    }
    async fn cached_document(&self, key: &str) -> Result<Option<Value>, Error> {
        self.read_document(key, false).await
    }
    async fn shared_document(&self, key: &str) -> Result<Option<Value>, Error> {
        self.read_document(key, true).await
    }
    async fn cached_copy(
        &self,
        key: &str,
        written_at_key: &str,
    ) -> Result<Option<(Value, Value)>, Error> {
        self.read_copy(key, written_at_key, false).await
    }
    async fn shared_copy(
        &self,
        key: &str,
        written_at_key: &str,
    ) -> Result<Option<(Value, Value)>, Error> {
        self.read_copy(key, written_at_key, true).await
    }
    async fn cache_document(&self, key: &str, value: &Value, ttl: Duration) -> Result<(), Error> {
        self.write_document(key, value, ttl, false).await
    }
    async fn replace_document(&self, key: &str, value: &Value, ttl: Duration) -> Result<(), Error> {
        self.write_document(key, value, ttl, true).await
    }
    /// Python only drops a call mid-step when its task is cancelled, which a client hanging up does not do.
    fn cache_document_detached(&self, _: &str, _: &Value, _: Duration) {}
    async fn cached_key_mapping(&self, claim: MappedClaim<'_>) -> Result<Option<Value>, Error> {
        let claim = OwnedClaim::from(claim);
        self.call_host(|reply| AuthHostCall::CachedKeyMapping { claim, reply })
            .await
    }
    async fn cache_key_mapping(
        &self,
        claim: MappedClaim<'_>,
        value: &Value,
        ttl: Duration,
    ) -> Result<(), Error> {
        let (claim, value) = (OwnedClaim::from(claim), Box::new(value.clone()));
        self.call_host(|reply| AuthHostCall::CacheKeyMapping {
            claim,
            value,
            ttl,
            reply,
        })
        .await
    }
    async fn forget_key_mapping(&self, claim: MappedClaim<'_>) -> Result<(), Error> {
        let claim = OwnedClaim::from(claim);
        self.call_host(|reply| AuthHostCall::ForgetKeyMapping { claim, reply })
            .await
    }

    async fn team(&self, team_id: &str, upsert: bool) -> Result<TeamRead<PyRow>, Error> {
        let team_id = team_id.to_owned();
        self.call_host(|reply| AuthHostCall::Team {
            team_id,
            upsert,
            reply,
        })
        .await
    }
    async fn find_team_by_alias(&self, alias: &str) -> Result<AliasRead<PyRow>, Error> {
        let alias = alias.to_owned();
        self.call_host(|reply| AuthHostCall::TeamByAlias { alias, reply })
            .await
    }
    async fn find_granting_team(&self, team_id: &str) -> Result<TeamRead<PyRow>, Error> {
        let team_id = team_id.to_owned();
        self.call_host(|reply| AuthHostCall::GrantingTeam { team_id, reply })
            .await
    }
    async fn bind_team_member(
        &self,
        team: Team<PyRow>,
        user_id: &str,
    ) -> Result<Team<PyRow>, Error> {
        let Some(roster) = team.row.1.clone() else {
            return Ok(team);
        };
        let read = self
            .call_host(|reply| AuthHostCall::BindTeamMember {
                team: team.row,
                roster,
                user_id: user_id.to_owned(),
                reply,
            })
            .await?;
        read.or_not_found(&team.team_id).map_err(Into::into)
    }
    async fn load_team_membership(
        &self,
        user_id: &str,
        team_id: &str,
        _: litellm_gateway_auth_core::AffiliationRead,
    ) -> Result<Option<PyRow>, Error> {
        let (user_id, team_id) = (user_id.to_owned(), team_id.to_owned());
        self.call_host(|reply| AuthHostCall::LoadTeamMembership {
            user_id,
            team_id,
            reply,
        })
        .await
    }

    async fn find_user(&self, lookup: &UserLookup<'_>) -> Result<UserRead<PyRow>, Error> {
        let lookup = Box::new(Lookup::from(lookup));
        self.call_host(|reply| AuthHostCall::User { lookup, reply })
            .await
    }
    async fn resolve_user_identity(
        &self,
        lookup: &UserLookup<'_>,
        team_id: Option<&str>,
    ) -> Result<IdentityRead<PyRows>, Error> {
        let (lookup, team_id) = (Box::new(Lookup::from(lookup)), to_owned_text(team_id));
        self.call_host(|reply| AuthHostCall::ResolveUserIdentity {
            lookup,
            team_id,
            reply,
        })
        .await
    }
    async fn set_user_role(&self, user: &PyRow, role: LitellmRole) -> Result<PyRow, Error> {
        let user = user.clone();
        self.call_host(|reply| AuthHostCall::SetUserRole { user, role, reply })
            .await
    }
    async fn patch_team_membership(
        &self,
        user: &PyRow,
        add: &[String],
        remove: &[String],
    ) -> Result<PyRow, Error> {
        let (user, add, remove) = (user.clone(), add.to_vec(), remove.to_vec());
        self.call_host(|reply| AuthHostCall::PatchTeamMembership {
            user,
            add,
            remove,
            reply,
        })
        .await
    }
    async fn add_team_member(&self, user_id: &str, team_id: &str) -> Result<(), Error> {
        let (user_id, team_id) = (user_id.to_owned(), team_id.to_owned());
        self.call_host(|reply| AuthHostCall::AddTeamMember {
            user_id,
            team_id,
            reply,
        })
        .await
    }
    async fn find_org(
        &self,
        org_id: &str,
        _: litellm_gateway_auth_core::AffiliationRead,
    ) -> Result<Option<Org<PyRow>>, Error> {
        let org_id = org_id.to_owned();
        self.call_host(|reply| AuthHostCall::Org { org_id, reply })
            .await
    }
    async fn find_org_by_alias(&self, alias: &str) -> Result<Option<Org<PyRow>>, Error> {
        let alias = alias.to_owned();
        self.call_host(|reply| AuthHostCall::OrgByAlias { alias, reply })
            .await
    }
    async fn find_jwt_end_user(&self, end_user_id: &str) -> Result<PyRow, Error> {
        let end_user_id = end_user_id.to_owned();
        self.call_host(|reply| AuthHostCall::JwtEndUser { end_user_id, reply })
            .await
    }

    async fn key_mapping_hash(
        &self,
        claim_field: &str,
        claim_value: &str,
        issuer: Option<&str>,
    ) -> Result<Option<KeyHash>, Error> {
        let (claim_field, claim_value, issuer) = (
            claim_field.to_owned(),
            claim_value.to_owned(),
            to_owned_text(issuer),
        );
        self.call_host(|reply| AuthHostCall::KeyMappingHash {
            claim_field,
            claim_value,
            issuer,
            reply,
        })
        .await
    }
    async fn key_by_hash(&self, hash: &KeyHash) -> Result<Option<MappedKey<PyRow>>, Error> {
        let hash = hash.clone();
        self.call_host(|reply| AuthHostCall::KeyByHash { hash, reply })
            .await
    }
    async fn reusable_key_hash(
        &self,
        user_id: &str,
        team_id: Option<&str>,
    ) -> Result<Option<KeyHash>, Error> {
        let (user_id, team_id) = (user_id.to_owned(), to_owned_text(team_id));
        self.call_host(|reply| AuthHostCall::ReusableKeyHash {
            user_id,
            team_id,
            reply,
        })
        .await
    }
    async fn create_key_mapping(&self, row: &KeyMappingRow<'_>) -> Result<KeyMappingWrite, Error> {
        let row = Box::new(MappingRow {
            claim_field: row.claim_field.to_owned(),
            claim_value: row.claim_value.to_owned(),
            issuer: to_owned_text(row.issuer),
            behavior: row.behavior.into(),
            existing_hash: row.existing_hash.cloned(),
            team_id: to_owned_text(row.team_id),
            user_id: to_owned_text(row.user_id),
            org_id: to_owned_text(row.org_id),
            agent_id: to_owned_text(row.agent_id),
        });
        self.call_host(|reply| AuthHostCall::CreateKeyMapping { row, reply })
            .await
    }

    async fn resolve_managed_agent(
        &self,
        claims: &Value,
    ) -> Result<Option<ManagedAgent<PyRow>>, Error> {
        let claims = claims.clone();
        self.call_host(|reply| AuthHostCall::ManagedAgent { claims, reply })
            .await
    }
    async fn record_agent_authentication(
        &self,
        agent: &PyRow,
    ) -> Result<Option<AgentIdentityFailure>, Error> {
        let agent = agent.clone();
        self.call_host(|reply| AuthHostCall::RecordAgentAuthentication { agent, reply })
            .await
    }
    async fn find_registered_agent(&self, claim: &str) -> Result<Option<RegisteredAgent>, Error> {
        let claim = claim.to_owned();
        self.call_host(|reply| AuthHostCall::RegisteredAgent { claim, reply })
            .await
    }
    async fn find_delegated_agent_team(
        &self,
        delegated: &DelegatedTeam<'_>,
    ) -> Result<Option<String>, Error> {
        let delegation = Box::new(Delegation {
            user_id: to_owned_text(delegated.user_id),
            agent_id: delegated.agent_id.to_owned(),
            team_id: to_owned_text(delegated.team_id),
            explicit_team: delegated.explicit_team,
            allowed_team_ids: delegated
                .allowed_team_ids
                .map(|ids| ids.iter().cloned().collect()),
        });
        self.call_host(|reply| AuthHostCall::DelegatedAgentTeam { delegation, reply })
            .await
    }
    fn operator_hooks(&self) -> Option<&impl OperatorHooks> {
        Some(self)
    }
    async fn check_team_model_access(
        &self,
        team: &PyRow,
        model: &str,
    ) -> Result<ModelAccess, Error> {
        let (team, model) = (team.clone(), model.to_owned());
        self.call_host(|reply| AuthHostCall::TeamModelAccess { team, model, reply })
            .await
    }
}
