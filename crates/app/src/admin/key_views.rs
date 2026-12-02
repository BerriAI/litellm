//! Listing, reading and editing keys (design §8.11.3; plan P10 Task 13). Reads and edits judge
//! each key by the target its own rows give; a list applies the caller's visible scope in SQL.
//! An edit never widens a key: names, models, tags and the object-permission lists only. Putting
//! a policy or a prompt on a key is the licensed `scoped_*` feature, checked like at issue.

use litellm_domain::admin::visible_scope;
use litellm_domain::admission::tags::{check_key_tags, validate_tag_name};
use litellm_domain::authz::{
    Action, AdminResource, Decision, Role, authorize, may_manage_member, role_ceiling_allows,
};
use litellm_domain::ids::{ApiKeyId, EventId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::GatedConfig;
use litellm_domain::platform::limits::{
    MAX_ALLOWED_AGENTS, MAX_ALLOWED_SEARCH_TOOLS, MAX_BOUND_POLICIES, MAX_BOUND_PROMPTS,
};
use litellm_domain::platform::policy::wire::valid_policy_name;
use litellm_domain::platform::prompt::template::valid_name as valid_prompt_name;
use litellm_domain::platform::search::valid_name as valid_search_tool_name;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey, IdempotencyLedger, RequiredPolicy};
use litellm_ports::keys::{KeyAdminRepo, KeyError, KeyOwner, KeyRepo, KeyWrite};
pub use litellm_ports::keys::{KeyListFilter, KeyPatch, KeyRow};
use litellm_ports::license::LicenseRepo;
use litellm_ports::tenancy::{Actor, TenancyRepo};

use super::failure::AdminFailure;
use super::idempotent::{principal_id, request_digest, resolve};
use super::tenancy::audit_entry;
use crate::license::{Gate, GatedObject, LicenseError};

/// What starting a bulk edit found.
#[derive(Debug, Clone, PartialEq)]
pub enum BulkStart {
    Run(IdempotencyKey),
    Replay(serde_json::Value),
}

pub struct KeyViews<A, R, T, C, G, L, I> {
    admin: A,
    idempotency: I,
    keys: R,
    tenancy: T,
    clock: C,
    ids: G,
    gate: Gate<L, G>,
}

fn invalid(why: &str) -> KeyError {
    KeyError::Validation(why.to_owned())
}

impl<A, R, T, C, G, L, I> KeyViews<A, R, T, C, G, L, I>
where
    A: KeyAdminRepo,
    I: IdempotencyLedger,
    R: KeyRepo,
    T: TenancyRepo,
    C: Clock,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    pub fn new(
        admin: A,
        idempotency: I,
        keys: R,
        tenancy: T,
        clock: C,
        ids: G,
        gate: Gate<L, G>,
    ) -> Self {
        Self {
            admin,
            idempotency,
            keys,
            tenancy,
            clock,
            ids,
            gate,
        }
    }

    /// Starts a bulk edit under the caller's idempotency key: `Fresh` to run it, `Replay` with
    /// the original reply of a finished one; the same key with another request is a mismatch and one
    /// still running is `IdempotencyInProgress`.
    pub async fn bulk_begin(
        &self,
        actor: &Actor,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<BulkStart, AdminFailure> {
        let key = resolve(RequiredPolicy::Required, Some(idem_key))?
            .ok_or(AdminFailure::IdempotencyKeyRequired)?;
        let record = IdempotencyKey {
            principal_id: principal_id(actor),
            key,
            request_sha256: request_digest("keys-bulk-update", None, request),
        };
        match self.idempotency.begin(&record).await {
            Err(error) => {
                tracing::error!(%error, "the idempotency claim of a bulk edit failed");
                Err(AdminFailure::Persistence)
            }
            Ok(IdemOutcome::Fresh) => Ok(BulkStart::Run(record)),
            Ok(IdemOutcome::Mismatch) => Err(AdminFailure::IdempotencyMismatch),
            Ok(IdemOutcome::Replay { status: 0, .. }) => Err(AdminFailure::IdempotencyInProgress),
            Ok(IdemOutcome::Replay {
                body: Some(body), ..
            }) => Ok(BulkStart::Replay(body)),
            Ok(IdemOutcome::Replay { body: None, .. }) => Err(AdminFailure::Persistence),
        }
    }

    /// Stores the reply of a finished bulk edit so a replay returns it.
    pub async fn bulk_complete(
        &self,
        record: &IdempotencyKey,
        reply: &serde_json::Value,
    ) -> Result<(), AdminFailure> {
        self.idempotency
            .complete(record, 200, reply)
            .await
            .map_err(|error| {
                tracing::error!(%error, "the idempotency record of a bulk edit was not completed");
                AdminFailure::Persistence
            })
    }

    /// Hands the key back when the request did no work.
    pub async fn bulk_abandon(&self, record: &IdempotencyKey) {
        if let Err(error) = self.idempotency.abandon(record).await {
            tracing::error!(%error, "an idempotency record could not be released");
        }
    }

    /// The keys the caller may see (`keys:read` over its visible scope), after the key `after`.
    pub async fn list(
        &self,
        actor: &Actor,
        filter: &KeyListFilter,
        after: Option<ApiKeyId>,
        limit: u32,
    ) -> Result<Vec<KeyRow>, KeyError> {
        let scope = visible_scope(&actor.subject, AdminResource::Keys);
        self.admin.list_keys(&scope, filter, after, limit).await
    }

    /// One key, if the caller may read it; a missing key and one the caller cannot see are the
    /// same `NotFound` (D3).
    pub async fn get(&self, actor: &Actor, id: ApiKeyId) -> Result<KeyRow, KeyError> {
        let stored = self.keys.load(id).await.map_err(|_| KeyError::NotFound)?;
        match authorize(
            &actor.subject,
            &Action::Read(AdminResource::Keys),
            &stored.target,
        ) {
            Decision::Allow => {}
            Decision::Deny(_) => return Err(KeyError::NotFound),
        }
        self.admin.get_key(id).await
    }

    /// Edits a key in place (`keys:write` at it, over its owner), at `expected_version`.
    pub async fn update(
        &self,
        actor: &Actor,
        id: ApiKeyId,
        expected_version: u64,
        patch: KeyPatch,
    ) -> Result<u64, KeyError> {
        validate(&patch)?;
        let stored = self.keys.load(id).await.map_err(|e| match e {
            KeyError::NotFound => KeyError::Forbidden,
            other => other,
        })?;
        match authorize(
            &actor.subject,
            &Action::Write(AdminResource::Keys),
            &stored.target,
        ) {
            Decision::Allow => {}
            Decision::Deny(_) => return Err(KeyError::Forbidden),
        }
        self.check_owner(actor, &stored.owner, &stored.target)
            .await?;
        let team = stored.target.team.ok_or(KeyError::Forbidden)?;
        if patch.disable_global_guardrails.is_some() {
            // Opting a key out of the global guardrails is guardrail governance, not key upkeep:
            // it needs the right to write teams of the key's organization, which the key's own
            // owner and a team admin do not hold.
            let org_level = litellm_domain::authz::Target {
                org: stored.target.org,
                ..litellm_domain::authz::Target::default()
            };
            if authorize(
                &actor.subject,
                &Action::Write(AdminResource::Teams),
                &org_level,
            ) != Decision::Allow
            {
                return Err(KeyError::Forbidden);
            }
        }
        let tags_changed = patch.allowed_tags.is_some() || patch.default_tags.is_some();
        if tags_changed {
            let current = self.admin.get_key(id).await?;
            let allowed = patch.allowed_tags.as_ref().unwrap_or(&current.allowed_tags);
            let default = patch.default_tags.as_ref().unwrap_or(&current.default_tags);
            if !(allowed.is_empty() && default.is_empty()) {
                let tags = self.keys.team_tags(team).await?;
                check_key_tags(allowed, default, &tags.allowed, &tags.registered).map_err(
                    |tag| {
                        KeyError::Validation(format!(
                            "tag `{tag}` is not an allowed tag of the key's team"
                        ))
                    },
                )?;
            }
        }
        for (feature, names) in [
            (FeatureId::ScopedPolicies, patch.policies.as_ref()),
            (FeatureId::ScopedPrompts, patch.allowed_prompts.as_ref()),
        ] {
            let Some(names) = names.filter(|n| !n.is_empty()) else {
                continue;
            };
            let object = GatedObject {
                kind: "api_key",
                id: id.to_string(),
                org: stored.target.org,
            };
            let after = GatedConfig::Names(names.iter().cloned().collect());
            self.gate
                .check_write(actor, feature, None, Some(&after), &object)
                .await
                .map_err(|e| match e {
                    LicenseError::LicenseRequired { feature } => {
                        KeyError::LicenseRequired { feature }
                    }
                    other => KeyError::Persistence(other.to_string()),
                })?;
        }
        self.gate_route_acl(actor, id, stored.target.org, &patch)
            .await?;
        let write = KeyWrite {
            audit: audit_entry(actor, EventId::new(self.ids.ulid())),
            event: EventId::new(self.ids.ulid()),
            now: self.clock.now(),
        };
        self.admin
            .update_key(&write, id, expected_version, &patch)
            .await
    }

    /// The passthrough route ACL is the `passthrough_route_acl` feature: without the license a
    /// first or changed list is refused, narrowing a list and clearing it back to the default pass.
    async fn gate_route_acl(
        &self,
        actor: &Actor,
        id: ApiKeyId,
        org: Option<litellm_domain::ids::OrgId>,
        patch: &KeyPatch,
    ) -> Result<(), KeyError> {
        if patch.allowed_passthrough_routes.is_none() && patch.denied_passthrough_routes.is_none() {
            return Ok(());
        }
        let (allowed, denied) = self.admin.passthrough_acl(id).await?;
        let object = GatedObject {
            kind: "api_key",
            id: id.to_string(),
            org,
        };
        let routes = |list: &Option<Vec<String>>| {
            list.as_ref()
                .map(|names| GatedConfig::Routes(names.iter().cloned().collect()))
        };
        for (change, before) in [
            (&patch.allowed_passthrough_routes, allowed),
            (&patch.denied_passthrough_routes, denied),
        ] {
            let Some(after) = change else {
                continue;
            };
            self.gate
                .check_write(
                    actor,
                    FeatureId::PassthroughRouteAcl,
                    routes(&before).as_ref(),
                    routes(after).as_ref(),
                    &object,
                )
                .await
                .map_err(|e| match e {
                    LicenseError::LicenseRequired { feature } => {
                        KeyError::LicenseRequired { feature }
                    }
                    other => KeyError::Persistence(other.to_string()),
                })?;
        }
        Ok(())
    }

    /// The actor edits a key that acts with its owner's roles: it must be that user or outrank
    /// every role the user holds there, or hold a role at or above a ServiceAccount's bound role.
    async fn check_owner(
        &self,
        actor: &Actor,
        owner: &KeyOwner,
        target: &litellm_domain::authz::Target,
    ) -> Result<(), KeyError> {
        let allowed = match owner {
            KeyOwner::User(user) => {
                let me = match actor.subject.caller {
                    litellm_domain::authz::Caller::Session { user } => Some(user),
                    litellm_domain::authz::Caller::Key { owner_user, .. } => owner_user,
                    litellm_domain::authz::Caller::External { user, .. } => user,
                    litellm_domain::authz::Caller::MasterKey => None,
                };
                if me == Some(*user) {
                    true
                } else {
                    let org = target.org.ok_or(KeyError::Forbidden)?;
                    let held = self
                        .tenancy
                        .member_grants(*user, org)
                        .await
                        .map_err(|_| KeyError::Forbidden)?;
                    may_manage_member(&actor.subject.grants, &held, target)
                }
            }
            KeyOwner::ServiceAccount(_, role) => role_ceiling_allows(
                &actor.subject.grants,
                *role,
                &litellm_domain::authz::Target {
                    project: target.project.filter(|_| *role == Role::ProjectAdmin),
                    owner_user: None,
                    key: None,
                    ..*target
                },
            ),
        };
        if allowed {
            Ok(())
        } else {
            Err(KeyError::Forbidden)
        }
    }
}

fn validate(patch: &KeyPatch) -> Result<(), KeyError> {
    if patch.name.as_ref().is_some_and(|n| n.trim().is_empty()) {
        return Err(invalid("key name is empty"));
    }
    for tag in patch
        .allowed_tags
        .iter()
        .flatten()
        .chain(patch.default_tags.iter().flatten())
    {
        validate_tag_name(tag).map_err(|e| KeyError::Validation(e.to_string()))?;
    }
    if patch
        .allowed_prompts
        .as_ref()
        .is_some_and(|p| p.len() > MAX_BOUND_PROMPTS || p.iter().any(|n| !valid_prompt_name(n)))
    {
        return Err(invalid(
            "`allowed_prompts` holds too many or invalid prompt names",
        ));
    }
    if patch.allowed_search_tools.as_ref().is_some_and(|p| {
        p.len() > MAX_ALLOWED_SEARCH_TOOLS || p.iter().any(|n| !valid_search_tool_name(n))
    }) {
        return Err(invalid(
            "`allowed_search_tools` holds too many or invalid search tool names",
        ));
    }
    if patch
        .allowed_agents
        .iter()
        .flatten()
        .flatten()
        .any(|agents| agents.len() > MAX_ALLOWED_AGENTS)
    {
        return Err(invalid("`allowed_agents` holds too many agents"));
    }
    if patch
        .policies
        .as_ref()
        .is_some_and(|p| p.len() > MAX_BOUND_POLICIES || p.iter().any(|n| !valid_policy_name(n)))
    {
        return Err(invalid("`policies` holds too many or invalid policy names"));
    }
    Ok(())
}

/// What the HTTP layer needs from key reads and edits.
pub trait KeyViewFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        filter: &KeyListFilter,
        after: Option<ApiKeyId>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<KeyRow>, KeyError>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: ApiKeyId,
    ) -> impl std::future::Future<Output = Result<KeyRow, KeyError>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: ApiKeyId,
        expected_version: u64,
        patch: KeyPatch,
    ) -> impl std::future::Future<Output = Result<u64, KeyError>> + Send;

    fn bulk_begin(
        &self,
        actor: &Actor,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> impl std::future::Future<Output = Result<BulkStart, AdminFailure>> + Send;

    fn bulk_complete(
        &self,
        record: &IdempotencyKey,
        reply: &serde_json::Value,
    ) -> impl std::future::Future<Output = Result<(), AdminFailure>> + Send;

    fn bulk_abandon(&self, record: &IdempotencyKey)
    -> impl std::future::Future<Output = ()> + Send;
}

impl<A, R, T, C, G, L, I> KeyViewFlows for KeyViews<A, R, T, C, G, L, I>
where
    A: KeyAdminRepo + 'static,
    I: IdempotencyLedger + 'static,
    R: KeyRepo + 'static,
    T: TenancyRepo + 'static,
    C: Clock + 'static,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    async fn list(
        &self,
        actor: &Actor,
        filter: &KeyListFilter,
        after: Option<ApiKeyId>,
        limit: u32,
    ) -> Result<Vec<KeyRow>, KeyError> {
        KeyViews::list(self, actor, filter, after, limit).await
    }

    async fn get(&self, actor: &Actor, id: ApiKeyId) -> Result<KeyRow, KeyError> {
        KeyViews::get(self, actor, id).await
    }

    async fn update(
        &self,
        actor: &Actor,
        id: ApiKeyId,
        expected_version: u64,
        patch: KeyPatch,
    ) -> Result<u64, KeyError> {
        KeyViews::update(self, actor, id, expected_version, patch).await
    }

    async fn bulk_begin(
        &self,
        actor: &Actor,
        idem_key: &str,
        request: &serde_json::Value,
    ) -> Result<BulkStart, AdminFailure> {
        KeyViews::bulk_begin(self, actor, idem_key, request).await
    }

    async fn bulk_complete(
        &self,
        record: &IdempotencyKey,
        reply: &serde_json::Value,
    ) -> Result<(), AdminFailure> {
        KeyViews::bulk_complete(self, record, reply).await
    }

    async fn bulk_abandon(&self, record: &IdempotencyKey) {
        KeyViews::bulk_abandon(self, record).await
    }
}
