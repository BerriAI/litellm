//! Which search tools a team, project or user lists, and whether an organization makes every
//! layer list its tools (design §8.23.9): who may change them and what the audit holds.

use std::future::Future;

use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{EventId, OrgId};
use litellm_domain::platform::limits::MAX_ALLOWED_SEARCH_TOOLS;
use litellm_domain::platform::search::valid_name;
use litellm_ports::clock::IdGen;
use litellm_ports::platform::{
    HolderAllowance, PolicyHolder, SearchAllowanceRepo, SearchRepoError,
};
use litellm_ports::tenancy::Actor;

use crate::admin::tenancy::audit_entry;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AllowanceError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("a tool name is not valid, or too many are listed")]
    Invalid,
    #[error("the list changed since it was read")]
    Conflict,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<SearchRepoError> for AllowanceError {
    fn from(error: SearchRepoError) -> AllowanceError {
        match error {
            SearchRepoError::NotFound => AllowanceError::NotFound,
            SearchRepoError::VersionConflict => AllowanceError::Conflict,
            other => {
                tracing::error!(event = "search_allowance_store_failed", detail = %other);
                AllowanceError::Unavailable
            }
        }
    }
}

pub struct SearchAllowances<R, G> {
    repo: R,
    ids: G,
}

fn resource(holder: PolicyHolder) -> AdminResource {
    match holder {
        PolicyHolder::Team(_) | PolicyHolder::Project(_) => AdminResource::Teams,
        PolicyHolder::User(_) => AdminResource::Users,
    }
}

fn target_of(holder: PolicyHolder, found: &HolderAllowance) -> Target {
    Target {
        org: found.org,
        team: found.team,
        owner_user: match holder {
            PolicyHolder::User(user) => Some(user),
            PolicyHolder::Team(_) | PolicyHolder::Project(_) => None,
        },
        ..Target::default()
    }
}

fn permitted(actor: &Actor, action: Action, target: &Target) -> bool {
    matches!(authorize(&actor.subject, &action, target), Decision::Allow)
}

fn org_target(org: OrgId) -> Target {
    Target {
        org: Some(org),
        ..Target::default()
    }
}

impl<R: SearchAllowanceRepo, G: IdGen> SearchAllowances<R, G> {
    pub fn new(repo: R, ids: G) -> SearchAllowances<R, G> {
        SearchAllowances { repo, ids }
    }

    async fn load(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
    ) -> Result<(HolderAllowance, Target), AllowanceError> {
        let found = self
            .repo
            .allowance(holder)
            .await?
            .ok_or(AllowanceError::NotFound)?;
        let target = target_of(holder, &found);
        if !permitted(actor, Action::Read(resource(holder)), &target) {
            return Err(AllowanceError::NotFound);
        }
        Ok((found, target))
    }

    pub async fn get(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
    ) -> Result<Vec<String>, AllowanceError> {
        Ok(self.load(actor, holder).await?.0.tools)
    }

    /// Replaces the tools `holder` lists. A tool the holder lists need not exist yet.
    pub async fn set(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
        names: Vec<String>,
    ) -> Result<(), AllowanceError> {
        let (current, target) = self.load(actor, holder).await?;
        if !permitted(actor, Action::Write(resource(holder)), &target) {
            return Err(AllowanceError::Forbidden);
        }
        let mut names = names;
        names.sort();
        names.dedup();
        if names.len() > MAX_ALLOWED_SEARCH_TOOLS || names.iter().any(|name| !valid_name(name)) {
            return Err(AllowanceError::Invalid);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .set_allowance(&audit, holder, &current.tools, &names)
            .await?)
    }

    pub async fn deny_by_default(&self, actor: &Actor, org: OrgId) -> Result<bool, AllowanceError> {
        if !permitted(
            actor,
            Action::Read(AdminResource::Organizations),
            &org_target(org),
        ) {
            return Err(AllowanceError::NotFound);
        }
        self.repo
            .deny_by_default(org)
            .await?
            .ok_or(AllowanceError::NotFound)
    }

    pub async fn set_deny_by_default(
        &self,
        actor: &Actor,
        org: OrgId,
        value: bool,
    ) -> Result<(), AllowanceError> {
        self.deny_by_default(actor, org).await?;
        if !permitted(
            actor,
            Action::Write(AdminResource::Organizations),
            &org_target(org),
        ) {
            return Err(AllowanceError::Forbidden);
        }
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self.repo.set_deny_by_default(&audit, org, value).await?)
    }
}

/// What the HTTP edge of the allowance routes calls, behind one trait so that a route group holds
/// one service type.
pub trait SearchAllowanceFlows: Send + Sync + 'static {
    fn get(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
    ) -> impl Future<Output = Result<Vec<String>, AllowanceError>> + Send;

    fn set(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
        names: Vec<String>,
    ) -> impl Future<Output = Result<(), AllowanceError>> + Send;

    fn deny_by_default(
        &self,
        actor: &Actor,
        org: OrgId,
    ) -> impl Future<Output = Result<bool, AllowanceError>> + Send;

    fn set_deny_by_default(
        &self,
        actor: &Actor,
        org: OrgId,
        value: bool,
    ) -> impl Future<Output = Result<(), AllowanceError>> + Send;
}

impl<R: SearchAllowanceRepo + 'static, G: IdGen + 'static> SearchAllowanceFlows
    for SearchAllowances<R, G>
{
    fn get(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
    ) -> impl Future<Output = Result<Vec<String>, AllowanceError>> + Send {
        SearchAllowances::get(self, actor, holder)
    }

    fn set(
        &self,
        actor: &Actor,
        holder: PolicyHolder,
        names: Vec<String>,
    ) -> impl Future<Output = Result<(), AllowanceError>> + Send {
        SearchAllowances::set(self, actor, holder, names)
    }

    fn deny_by_default(
        &self,
        actor: &Actor,
        org: OrgId,
    ) -> impl Future<Output = Result<bool, AllowanceError>> + Send {
        SearchAllowances::deny_by_default(self, actor, org)
    }

    fn set_deny_by_default(
        &self,
        actor: &Actor,
        org: OrgId,
        value: bool,
    ) -> impl Future<Output = Result<(), AllowanceError>> + Send {
        SearchAllowances::set_deny_by_default(self, actor, org, value)
    }
}
