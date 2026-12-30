use std::{fmt::Debug, future::Future, time::Duration};

use jiff::Timestamp;
use litellm_config::LitellmRole;
use serde_json::Value;

use crate::{
    AgentIdentityFailure, Error, KeyHash, Token,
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
        key::{KeyTeam, Owner},
    },
};

/// The start of every `cached_document` key that holds one token's UserInfo, so a host can tell those keys, one per
/// caller, from the few each identity provider has.
pub const USERINFO_DOCUMENT_PREFIX: &str = "oidc_userinfo_";

pub trait Row: Clone + Debug + PartialEq + Send + Sync + 'static {}

impl<T: Clone + Debug + PartialEq + Send + Sync + 'static> Row for T {}

/// The host's own records. The core decides on the facts a host call returns beside a row, never
/// reads the row, and hands it back in the identity for the host to convert.
pub trait Rows: Row {
    type Key: Row;
    type User: Row;
    type Team: Row;
    type EndUser: Row;
    type ObjectPermission: Row;
    type Project: Row;
    type Membership: Row;
    type Org: Row;
    /// A managed agent's context.
    type Agent: Row;
}

/// A host's row with when the host last refreshed it, if it recorded that.
#[derive(Clone, Debug, PartialEq)]
pub struct Refreshed<T> {
    pub at: Option<Timestamp>,
    pub row: T,
}

pub type KeyRow<H> = <<H as AuthHost>::Rows as Rows>::Key;
pub type UserRow<H> = <<H as AuthHost>::Rows as Rows>::User;
pub type TeamRow<H> = <<H as AuthHost>::Rows as Rows>::Team;
pub type EndUserRow<H> = <<H as AuthHost>::Rows as Rows>::EndUser;
pub type ObjectPermissionRow<H> = <<H as AuthHost>::Rows as Rows>::ObjectPermission;
pub type ProjectRow<H> = <<H as AuthHost>::Rows as Rows>::Project;
pub type MembershipRow<H> = <<H as AuthHost>::Rows as Rows>::Membership;
pub type OrgRow<H> = <<H as AuthHost>::Rows as Rows>::Org;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffiliationRead {
    Key,
    Jwt,
}
pub type AgentRow<H> = <<H as AuthHost>::Rows as Rows>::Agent;

/// Code the operator wrote, which only a host that embeds their Python can run.
pub trait OperatorHooks: Send + Sync {
    /// The operator's `custom_validate` callable. The core decides when it runs and what `false` means.
    fn custom_validate(&self, claims: &Value) -> impl Future<Output = Result<bool, Error>> + Send;
}

#[derive(Clone, Debug, PartialEq)]
pub enum JsonFetch {
    Document(Value),
    TransportFailed,
    /// The HTTP status the endpoint answered, never its reply body.
    Unavailable(u16),
}

/// Everything the core reads, writes or hands off, grouped by the stage that calls it: the
/// credential, identity reads, provisioning, admission, grants and the rows the host finishes.
/// Route policy never calls the host.
///
/// A method that a second host could only answer by re-implementing a rule is a decision, however
/// it is named, and carries a TODO naming what has to reach Rust first.
pub trait AuthHost: Send + Sync {
    const READ_KEY_AFFILIATIONS: bool = true;
    type Rows: Rows;

    // Credential: whether the presented credential is genuine and which key or claims it stands for.
    //
    // TODO: `fetch_json` and the three cache methods are generic until each document (JWKS, OIDC
    // discovery, key mapping entry) has a named method, since a host can only tell them apart by
    // matching on the URL or the key

    /// The key cached under `hash`.
    fn cached_key(
        &self,
        hash: &KeyHash,
    ) -> impl Future<Output = Result<Option<Keyed<KeyRow<Self>>>, Error>> + Send;

    // TODO: the host stamps the end user's limits onto the row until the core returns them beside
    // the key, which leaves this a plain read by hash like `key_by_hash`
    /// The key's database row, stamped with the end user's limits. `None` when no key has the hash.
    fn db_key(
        &self,
        hash: &KeyHash,
        end_user: &EndUserRow<Self>,
    ) -> impl Future<Output = Result<Option<Keyed<KeyRow<Self>>>, Error>> + Send;

    /// `IdentityStore.resolve(hashed_token)`
    fn key_by_hash(
        &self,
        hash: &KeyHash,
    ) -> impl Future<Output = Result<Option<MappedKey<KeyRow<Self>>>, Error>> + Send;

    /// `get_jwt_key_mapping_object` for one scope: the issuer's, or the global one for `None`.
    fn key_mapping_hash(
        &self,
        claim_field: &str,
        claim_value: &str,
        issuer: Option<&str>,
    ) -> impl Future<Output = Result<Option<KeyHash>, Error>> + Send;

    /// `_reusable_key_hash_for_user`
    fn reusable_key_hash(
        &self,
        user_id: &str,
        team_id: Option<&str>,
    ) -> impl Future<Output = Result<Option<KeyHash>, Error>> + Send;

    // TODO: decoded and refreshed by the host until session tokens are their own credential path
    // in Rust
    /// The UI or `lite login` session key `token` encodes. A `lite login` key carries the grants of
    /// its user's and team's current rows, and the host refuses it when either is gone.
    fn ui_key(
        &self,
        token: &Token,
    ) -> impl Future<Output = Result<Option<Keyed<KeyRow<Self>>>, Error>> + Send;

    /// Drops the cached key, after the core found it stale or unusable.
    fn evict_key(&self, hash: &KeyHash) -> impl Future<Output = Result<(), Error>> + Send;

    /// GET with the transient-failure retries. `TransportFailed` once transport failures outlast
    /// them, `Unavailable` for a 5xx or 429 reply; any other non-200 or a non-JSON reply is a host
    /// error carrying the proxy's message. Callers that fetch one URL at the same time share one
    /// request, so an expired JWKS costs the IdP one fetch.
    fn fetch_json(&self, url: &str) -> impl Future<Output = Result<JsonFetch, Error>> + Send;

    /// GET the OIDC UserInfo endpoint with `Authorization: Bearer {token}`. `None` is a JSON
    /// `null` body; any failure is a host error carrying `Failed to fetch OIDC UserInfo: ...`.
    fn fetch_userinfo(
        &self,
        endpoint: &str,
        token: &Token,
    ) -> impl Future<Output = Result<Option<Value>, Error>> + Send;

    /// A JWKS, OIDC discovery or UserInfo document cached under `key`, or the marker beside one
    /// that says when it went stale or that its URL was unreachable. These never share a cache
    /// with the auth objects, which management endpoints evict.
    fn cached_document(
        &self,
        key: &str,
    ) -> impl Future<Output = Result<Option<Value>, Error>> + Send;

    /// `cached_document` as the processes sharing this cache last wrote it, so a copy this process
    /// still keeps cannot hide a newer write from another one. A host whose cache is not shared reads its own.
    fn shared_document(
        &self,
        key: &str,
    ) -> impl Future<Output = Result<Option<Value>, Error>> + Send;

    /// The copy of a document this process holds under `key`, with the copy time stored under `written_at_key`.
    /// A host that fills its own cache from a shared one overrides both copy reads, so that a shared reply that
    /// arrives late never pairs one copy's document with another's time.
    fn cached_copy(
        &self,
        key: &str,
        written_at_key: &str,
    ) -> impl Future<Output = Result<Option<(Value, Value)>, Error>> + Send {
        async move {
            let document = self.cached_document(key).await?;
            let written_at = self.cached_document(written_at_key).await?;
            Ok(document.zip(written_at))
        }
    }

    /// `cached_copy` as the processes sharing this cache last wrote it.
    fn shared_copy(
        &self,
        key: &str,
        written_at_key: &str,
    ) -> impl Future<Output = Result<Option<(Value, Value)>, Error>> + Send {
        async move {
            let document = self.shared_document(key).await?;
            let written_at = self.shared_document(written_at_key).await?;
            Ok(document.zip(written_at))
        }
    }

    fn cache_document(
        &self,
        key: &str,
        value: &Value,
        ttl: Duration,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    /// `cache_document` whose `ttl` also replaces the expiry of a copy that is still cached,
    /// which a `cache_document` write may keep.
    fn replace_document(
        &self,
        key: &str,
        value: &Value,
        ttl: Duration,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    /// `cache_document` from a request that is being dropped and so cannot wait for the write. A
    /// host that never drops a request mid-step may skip it.
    fn cache_document_detached(&self, key: &str, value: &Value, ttl: Duration);

    /// What the auth cache holds for `claim`: the hash of the key it maps to, or a sentinel.
    /// Management endpoints evict it under the key the host caches the claim by.
    fn cached_key_mapping(
        &self,
        claim: MappedClaim<'_>,
    ) -> impl Future<Output = Result<Option<Value>, Error>> + Send;

    fn cache_key_mapping(
        &self,
        claim: MappedClaim<'_>,
        value: &Value,
        ttl: Duration,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    fn forget_key_mapping(
        &self,
        claim: MappedClaim<'_>,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    /// The operator's own code, or `None` on a host that cannot run it. Such a host hands a request
    /// planned as [`Plan::JwtWithOperatorCode`](crate::plan::Plan::JwtWithOperatorCode) to one
    /// that can, and the core refuses the request if it is asked to run the code anyway.
    fn operator_hooks(&self) -> Option<&impl OperatorHooks>;

    // Identity reads: who holds the credential. Each returns the row with the facts the core decides on.
    //
    // TODO: one reader per row, taking the read policy (cache only, cache then database, database
    // only, upsert) as an argument. Today a key has three (`cached_key`, `db_key`, `key_by_hash`),
    // a user three (`key_owner`, `user`, `resolve_user_identity`), a team four (`cached_team`,
    // `key_team`, `team`, `granting_team`) and an end user two, each with its own facts beside the
    // row, so a Rust store would answer the same read several times

    // TODO: the host reads the agent's claims, checks the binding and classifies the subject until
    // the binding, the agent and the subject are reads of their own and the core decides on them
    /// `resolve_managed_agent`
    fn resolve_managed_agent(
        &self,
        claims: &Value,
    ) -> impl Future<Output = Result<Option<ManagedAgent<AgentRow<Self>>>, Error>> + Send;

    /// The registered agent a JWT's agent claim names.
    fn find_registered_agent(
        &self,
        claim: &str,
    ) -> impl Future<Output = Result<Option<RegisteredAgent>, Error>> + Send;

    // TODO: answered by the host until the verified human's agent grants are readable from Rust,
    // which leaves the choice among the granting teams to the core
    fn find_delegated_agent_team(
        &self,
        delegated: &DelegatedTeam<'_>,
    ) -> impl Future<Output = Result<Option<String>, Error>> + Send;

    /// The key's owner and whether SCIM deactivated them.
    fn find_key_owner(
        &self,
        user_id: &str,
    ) -> impl Future<Output = Result<Option<Owner<UserRow<Self>>>, Error>> + Send;

    /// `get_user_object`
    fn find_user(
        &self,
        lookup: &UserLookup<'_>,
    ) -> impl Future<Output = Result<UserRead<UserRow<Self>>, Error>> + Send;

    /// `GrantResolver.resolve_identity`: the user and its membership of `team_id`.
    fn resolve_user_identity(
        &self,
        lookup: &UserLookup<'_>,
        team_id: Option<&str>,
    ) -> impl Future<Output = Result<IdentityRead<Self::Rows>, Error>> + Send;

    /// The cached team and when it was last refreshed, for the core to compare with the key's copy.
    fn cached_team(
        &self,
        team_id: &str,
    ) -> impl Future<Output = Result<Option<Refreshed<TeamRow<Self>>>, Error>> + Send;

    /// `get_team_object`, `None` when it reports no team.
    fn find_key_team(
        &self,
        team_id: &str,
    ) -> impl Future<Output = Result<Option<KeyTeam<TeamRow<Self>>>, Error>> + Send;

    /// `get_team_object`, with the team's facts and its pass-through grants beside the row.
    fn team(
        &self,
        team_id: &str,
        upsert: bool,
    ) -> impl Future<Output = Result<TeamRead<TeamRow<Self>>, Error>> + Send;

    /// `get_team_object(team_id, check_db_only=True)` for the team a delegated agent's grant selected.
    fn find_granting_team(
        &self,
        team_id: &str,
    ) -> impl Future<Output = Result<TeamRead<TeamRow<Self>>, Error>> + Send;

    /// `get_team_object_by_alias`
    fn find_team_by_alias(
        &self,
        alias: &str,
    ) -> impl Future<Output = Result<AliasRead<TeamRow<Self>>, Error>> + Send;

    /// Project the effective user's member from the team already read by this request.
    fn bind_team_member(
        &self,
        team: Team<TeamRow<Self>>,
        _user_id: &str,
    ) -> impl Future<Output = Result<Team<TeamRow<Self>>, Error>> + Send {
        std::future::ready(Ok(team))
    }

    /// `get_team_membership`
    fn load_team_membership(
        &self,
        user_id: &str,
        team_id: &str,
        read: AffiliationRead,
    ) -> impl Future<Output = Result<Option<MembershipRow<Self>>, Error>> + Send;

    fn find_org(
        &self,
        org_id: &str,
        read: AffiliationRead,
    ) -> impl Future<Output = Result<Option<Org<OrgRow<Self>>>, Error>> + Send;

    fn find_org_by_alias(
        &self,
        alias: &str,
    ) -> impl Future<Output = Result<Option<Org<OrgRow<Self>>>, Error>> + Send;

    /// `get_end_user_object` for the JWT's end user.
    fn find_jwt_end_user(
        &self,
        end_user_id: &str,
    ) -> impl Future<Output = Result<EndUserRow<Self>, Error>> + Send;

    // TODO: decided by the host until end-user budgets move to Rust. It also reads the default
    // end-user budget and merges the budget's limits into the row, which become a read of their
    // own and facts the core returns beside the key
    /// The end user `end_user_id` names with the limits it carries, refusing one over budget. The
    /// row is empty for `None`, a request that names no end user.
    fn find_end_user(
        &self,
        end_user_id: Option<&str>,
    ) -> impl Future<Output = Result<EndUserRow<Self>, Error>> + Send;

    // TODO: decided by the host until `validate_end_user_id_in_db` and the default end-user budget
    // are settings the core reads, which leaves a read of whether the id is known
    /// The end-user id the request keeps. That is `end_user_id` itself, or `None` when the proxy
    /// validates end-user ids, this one is unknown and no default end-user budget covers it.
    fn validated_end_user_id(
        &self,
        end_user_id: &str,
    ) -> impl Future<Output = Result<Option<String>, Error>> + Send;

    fn find_object_permission(
        &self,
        id: &str,
    ) -> impl Future<Output = Result<Option<ObjectPermissionRow<Self>>, Error>> + Send;

    fn find_project(
        &self,
        project_id: &str,
    ) -> impl Future<Output = Result<Option<ProjectRow<Self>>, Error>> + Send;

    /// Warms the cache with the rows auth reads before it knows the key's owners: the end user's,
    /// and the key under the hash of `unread`, the token whose key the caller does not hold yet.
    fn prefetch_identity(
        &self,
        unread: Option<&Token>,
        end_user_id: Option<&str>,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    /// Warms the cache with the rows the key and the end user reference, which the checks after it read.
    fn prefetch_auth_objects(
        &self,
        key: &KeyRow<Self>,
        end_user: &EndUserRow<Self>,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    // Provisioning: writes identity makes while it resolves the user, besides the `upsert` flag on
    // `user` and `team`. A user write returns the user row with the change applied.

    /// `UserRepository.update` of the role, then the user re-cached with it.
    fn set_user_role(
        &self,
        user: &UserRow<Self>,
        role: LitellmRole,
    ) -> impl Future<Output = Result<UserRow<Self>, Error>> + Send;

    /// `patch_team_membership`, then the user re-cached with its new teams.
    fn patch_team_membership(
        &self,
        user: &UserRow<Self>,
        add: &[String],
        remove: &[String],
    ) -> impl Future<Output = Result<UserRow<Self>, Error>> + Send;

    // Admission: the model the request resolves to and the budgets the host still decides, because
    // the spend counters, alerts and budget fallback rewrite are Python-owned. Each returns the
    // host's verdict, and the core renders the denial.

    // TODO: rewritten by the host until the router's model aliases are readable from router-core,
    // when the core resolves the model and returns the rewrite in its outcome. Until then the host
    // rewrites the request in place, where the budget steps and the handlers after auth read it
    /// Rewrites the request's model to the one the key's aliases and the router resolve it to, for
    /// the checks after it.
    fn normalize_model(&self, key: &KeyRow<Self>)
    -> impl Future<Output = Result<(), Error>> + Send;

    // TODO: added up by the host until the key's budget and its temporary increase are facts the
    // core reads, with the key budgets
    /// The key with an unexpired temporary budget increase added to its budget, in the row and in
    /// the facts the budget checks decide on.
    fn with_temp_budget(
        &self,
        key: Keyed<KeyRow<Self>>,
    ) -> impl Future<Output = Result<Keyed<KeyRow<Self>>, Error>> + Send;

    // TODO: decided by the host until request pricing is readable from the router
    /// Whether the request is free, so no budget applies to the key.
    fn key_skips_budget_checks(
        &self,
        key: &KeyRow<Self>,
    ) -> impl Future<Output = Result<bool, Error>> + Send;

    // TODO: answered by the host until access groups and model aliases are readable from router-core
    fn check_team_model_access(
        &self,
        team: &TeamRow<Self>,
        model: &str,
    ) -> impl Future<Output = Result<ModelAccess, Error>> + Send;

    // TODO: decided by the host until team member budgets and their spend counters move to Rust
    /// The key owner's spend in the key's team against the membership's budget, alerting on the
    /// request it refuses.
    fn check_team_member_budget(
        &self,
        key: &KeyRow<Self>,
        owner: Option<&UserRow<Self>>,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    // TODO: decided by the host until key budgets, their alerts and the model budget fallback move to Rust
    /// The key's max budget alert, max budget on LLM routes, soft budget, then its and its owner's
    /// per-model budgets. An over-budget key that opted into throttling is throttled instead.
    fn check_key_budgets(
        &self,
        key: &KeyRow<Self>,
        owner: Option<&UserRow<Self>>,
        runs_inference_checks: bool,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    // TODO: decided by the host until the user per-model budget and its spend counter move to Rust
    /// The per-model budget of the user a JWT acts as, in `team_id`, unless the request is free.
    fn check_jwt_user_model_budget(
        &self,
        user: &UserRow<Self>,
        user_id: &str,
        team_id: Option<&str>,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    // TODO: the host reads the global spend and skips the alert without one, until that is a read
    // of the spend and an alert the core asks for
    /// Sends the proxy budget alert with the proxy's global spend.
    fn send_proxy_budget_alert(
        &self,
        key: &KeyRow<Self>,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    // Grants: writes a request earns, which only `commit::apply` calls, once nothing refuses it.

    /// `AgentIdentityStore.record_authentication`
    fn record_agent_authentication(
        &self,
        agent: &AgentRow<Self>,
    ) -> impl Future<Output = Result<Option<AgentIdentityFailure>, Error>> + Send;

    // TODO: the host runs the whole `team_member_add` management endpoint as a proxy admin until
    // the membership insert is a store write of its own
    /// `team_member_add` as a `user`, an already-a-member conflict included.
    fn add_team_member(
        &self,
        user_id: &str,
        team_id: &str,
    ) -> impl Future<Output = Result<(), Error>> + Send;

    // TODO: written by the host until key generation and the mapping insert move to Rust
    /// Mints a key when the row names none, then writes the mapping with its race handling. The
    /// core has already decided whether to map, reuse or mint.
    fn create_key_mapping(
        &self,
        row: &KeyMappingRow<'_>,
    ) -> impl Future<Output = Result<KeyMappingWrite, Error>> + Send;

    // Finish: rows the host rebuilds from what the core decided.

    // TODO: rebuilt by the host until the core returns the fresher team beside the key
    /// The key with the `team_*` values of a fresher cached team.
    fn with_team(
        &self,
        key: &KeyRow<Self>,
        team: &TeamRow<Self>,
    ) -> impl Future<Output = Result<KeyRow<Self>, Error>> + Send;

    // Request body: what the body check reads before it decides.

    /// The values stored under a `litellm_credential_name`, `None` when no credential has that
    /// name.
    fn find_credential(
        &self,
        name: &str,
    ) -> impl Future<Output = Result<Option<Params>, Error>> + Send;
}
