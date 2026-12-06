//! Provider budget management (design §8.11, §8.24.8): the budget of one provider for the
//! platform or for one organization. A platform budget is written by a platform administrator,
//! an organization's by its organization administrator, both decided by the authorization
//! matrix on the row's own scope; a budget the caller cannot read does not exist for it.

use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, OrgId, ProviderBudgetId};
use litellm_domain::router::budget_window::BudgetPeriod;
pub use litellm_ports::budget_window::StoredProviderBudget;
use litellm_ports::budget_window::{
    NewProviderBudget, ProviderBudgetRepo, ProviderBudgetRepoError, ProviderBudgetSettings,
};
use litellm_ports::clock::IdGen;
use litellm_ports::tenancy::{Actor, AuditEntry};
use rust_decimal::Decimal;

use super::tenancy::audit_entry;
use crate::platform::{admin_reach, allowed};

/// The longest provider name a budget accepts.
const MAX_PROVIDER_LEN: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ProviderBudgetError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("the provider name is not valid")]
    InvalidProvider,
    #[error("budget_limit must be greater than zero")]
    InvalidLimit,
    #[error("time_period is a positive number followed by s, m, h, d or mo")]
    InvalidPeriod,
    #[error("the scope already has a budget for the provider")]
    Duplicate,
    #[error("the organization does not exist")]
    UnknownOrganization,
    #[error("the provider budget changed since it was read")]
    VersionConflict,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<ProviderBudgetRepoError> for ProviderBudgetError {
    fn from(error: ProviderBudgetRepoError) -> ProviderBudgetError {
        match error {
            ProviderBudgetRepoError::NotFound => ProviderBudgetError::NotFound,
            ProviderBudgetRepoError::Duplicate => ProviderBudgetError::Duplicate,
            ProviderBudgetRepoError::DanglingReference => ProviderBudgetError::UnknownOrganization,
            ProviderBudgetRepoError::VersionConflict => ProviderBudgetError::VersionConflict,
            ProviderBudgetRepoError::Db(detail) => {
                tracing::error!(event = "provider_budget_store_failed", %detail);
                ProviderBudgetError::Unavailable
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CreateProviderBudget {
    pub owner_org: Option<OrgId>,
    pub provider: String,
    pub budget_limit: Option<Decimal>,
    pub time_period: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderBudgetUpdate {
    pub budget_limit: Option<Decimal>,
    pub time_period: String,
}

pub struct ProviderBudgetService<R, G> {
    repo: R,
    ids: G,
}

fn valid_provider(provider: &str) -> bool {
    !provider.is_empty()
        && provider.len() <= MAX_PROVIDER_LEN
        && provider
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

fn settings(
    limit: Option<Decimal>,
    period: &str,
) -> Result<ProviderBudgetSettings, ProviderBudgetError> {
    if limit.is_some_and(|limit| limit <= Decimal::ZERO) {
        return Err(ProviderBudgetError::InvalidLimit);
    }
    let period = period
        .parse::<BudgetPeriod>()
        .map_err(|_| ProviderBudgetError::InvalidPeriod)?;
    Ok(ProviderBudgetSettings {
        budget_limit: limit,
        period,
    })
}

impl<R: ProviderBudgetRepo, G: IdGen> ProviderBudgetService<R, G> {
    pub fn new(repo: R, ids: G) -> ProviderBudgetService<R, G> {
        ProviderBudgetService { repo, ids }
    }

    fn audit(&self, actor: &Actor) -> AuditEntry {
        audit_entry(actor, EventId::new(self.ids.ulid()))
    }

    fn readable(actor: &Actor, budget: &StoredProviderBudget) -> bool {
        allowed(
            actor,
            Action::Read(AdminResource::ProviderBudgets),
            budget.owner_org,
        )
    }

    async fn load(
        &self,
        actor: &Actor,
        id: ProviderBudgetId,
    ) -> Result<StoredProviderBudget, ProviderBudgetError> {
        let found = self
            .repo
            .get(id)
            .await?
            .ok_or(ProviderBudgetError::NotFound)?;
        if Self::readable(actor, &found) {
            Ok(found)
        } else {
            Err(ProviderBudgetError::NotFound)
        }
    }

    async fn load_for_write(
        &self,
        actor: &Actor,
        id: ProviderBudgetId,
    ) -> Result<StoredProviderBudget, ProviderBudgetError> {
        let found = self.load(actor, id).await?;
        if allowed(
            actor,
            Action::Write(AdminResource::ProviderBudgets),
            found.owner_org,
        ) {
            Ok(found)
        } else {
            Err(ProviderBudgetError::Forbidden)
        }
    }

    pub async fn create(
        &self,
        actor: &Actor,
        request: CreateProviderBudget,
    ) -> Result<StoredProviderBudget, ProviderBudgetError> {
        if !allowed(
            actor,
            Action::Write(AdminResource::ProviderBudgets),
            request.owner_org,
        ) {
            return Err(ProviderBudgetError::Forbidden);
        }
        if !valid_provider(&request.provider) {
            return Err(ProviderBudgetError::InvalidProvider);
        }
        let settings = settings(request.budget_limit, &request.time_period)?;
        let new = NewProviderBudget {
            id: ProviderBudgetId::new(self.ids.ulid()),
            owner_org: request.owner_org,
            provider: request.provider,
            budget_limit: settings.budget_limit,
            period: settings.period,
        };
        Ok(self.repo.create(&self.audit(actor), &new).await?)
    }

    pub async fn get(
        &self,
        actor: &Actor,
        id: ProviderBudgetId,
    ) -> Result<StoredProviderBudget, ProviderBudgetError> {
        self.load(actor, id).await
    }

    /// The budgets the caller may read: the visible scope (`admin_reach`) in the query, then the
    /// rule that reads one as defence.
    pub async fn list(
        &self,
        actor: &Actor,
    ) -> Result<Vec<StoredProviderBudget>, ProviderBudgetError> {
        let Some(reach) = admin_reach(actor, AdminResource::ProviderBudgets) else {
            return Ok(Vec::new());
        };
        Ok(self
            .repo
            .list_in(&reach)
            .await?
            .into_iter()
            .filter(|budget| Self::readable(actor, budget))
            .collect())
    }

    pub async fn update(
        &self,
        actor: &Actor,
        id: ProviderBudgetId,
        expected_version: u64,
        update: ProviderBudgetUpdate,
    ) -> Result<u64, ProviderBudgetError> {
        self.load_for_write(actor, id).await?;
        let settings = settings(update.budget_limit, &update.time_period)?;
        Ok(self
            .repo
            .update(&self.audit(actor), id, expected_version, &settings)
            .await?)
    }

    pub async fn delete(
        &self,
        actor: &Actor,
        id: ProviderBudgetId,
    ) -> Result<(), ProviderBudgetError> {
        self.load_for_write(actor, id).await?;
        Ok(self.repo.delete(&self.audit(actor), id).await?)
    }
}

flows! {
    /// What the HTTP layer needs from provider budgets.
    ProviderBudgetFlows for ProviderBudgetService<R, G>,
    impl [R: ProviderBudgetRepo + 'static, G: IdGen + 'static]
    where [] {
        fn create(&self, actor: &Actor, request: CreateProviderBudget) -> Result<StoredProviderBudget, ProviderBudgetError>;
        fn get(&self, actor: &Actor, id: ProviderBudgetId) -> Result<StoredProviderBudget, ProviderBudgetError>;
        fn list(&self, actor: &Actor) -> Result<Vec<StoredProviderBudget>, ProviderBudgetError>;
        fn update(&self, actor: &Actor, id: ProviderBudgetId, expected_version: u64, update: ProviderBudgetUpdate) -> Result<u64, ProviderBudgetError>;
        fn delete(&self, actor: &Actor, id: ProviderBudgetId) -> Result<(), ProviderBudgetError>;
    }
}
