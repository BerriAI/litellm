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
    MAX_ALLOWED_SEARCH_TOOLS, MAX_BOUND_POLICIES, MAX_BOUND_PROMPTS,
};
use litellm_domain::platform::policy::wire::valid_policy_name;
use litellm_domain::platform::prompt::template::valid_name as valid_prompt_name;
use litellm_domain::platform::search::valid_name as valid_search_tool_name;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::keys::{KeyAdminRepo, KeyError, KeyOwner, KeyRepo, KeyWrite};
pub use litellm_ports::keys::{KeyListFilter, KeyPatch, KeyRow};
use litellm_ports::license::LicenseRepo;
use litellm_ports::tenancy::{Actor, TenancyRepo};

use super::tenancy::audit_entry;
use crate::license::{Gate, GatedObject, LicenseError};

pub struct KeyViews<A, R, T, C, G, L> {
    admin: A,
    keys: R,
    tenancy: T,
    clock: C,
    ids: G,
    gate: Gate<L, G>,
}

fn invalid(why: &str) -> KeyError {
    KeyError::Validation(why.to_owned())
}

impl<A, R, T, C, G, L> KeyViews<A, R, T, C, G, L>
where
    A: KeyAdminRepo,
    R: KeyRepo,
    T: TenancyRepo,
    C: Clock,
    G: IdGen + 'static,
    L: LicenseRepo + 'static,
{
    pub fn new(admin: A, keys: R, tenancy: T, clock: C, ids: G, gate: Gate<L, G>) -> Self {
        Self {
            admin,
            keys,
            tenancy,
            clock,
            ids,
            gate,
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
        let write = KeyWrite {
            audit: audit_entry(actor, EventId::new(self.ids.ulid())),
            event: EventId::new(self.ids.ulid()),
            now: self.clock.now(),
        };
        self.admin
            .update_key(&write, id, expected_version, &patch)
            .await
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
}

impl<A, R, T, C, G, L> KeyViewFlows for KeyViews<A, R, T, C, G, L>
where
    A: KeyAdminRepo + 'static,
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
}
